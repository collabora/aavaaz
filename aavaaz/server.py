"""
Aavaaz server — extends WhisperLive's TranscriptionServer with the full
plugin pipeline and extended REST API.

Uses WhisperLive's ``segment_post_processor`` hook to inject the Aavaaz
plugin pipeline without modifying WhisperLive core code.
"""

import logging
import os
import threading
from collections.abc import Sequence

from whisper_live.server import TranscriptionServer

from aavaaz.api.auth import (
    JWT_SECRET_ENV,
    MINIMUM_JWT_SECRET_BYTES,
    websocket_platform_auth,
)
from aavaaz.cuda import load_cuda_libraries
from aavaaz.features.plugins import PluginRegistry
from aavaaz.plugins import registry as default_registry

logger = logging.getLogger(__name__)


class AavaazServer:
    """High-level server that wires WhisperLive with Aavaaz plugins and API."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9090,
        backend: str = "faster_whisper",
        model: str = "large-v3",
        *,
        enable_rest_api: bool = True,
        rest_port: int = 8000,
        plugin_registry: PluginRegistry | None = None,
        api_key: str | None = None,
        rate_limit_rpm: int = 0,
        metrics_port: int = 0,
        single_model: bool = True,
        batch_inference: bool = False,
        batch_max_size: int = 16,
        batch_window_ms: int = 50,
        batch_max_queue_wait_s: float = 0.5,
        batch_max_admissions_per_s: float = 5.0,
        batch_beam_size: int = 1,
        batch_temperature_fallback: bool = False,
        max_clients: int = 4,
        max_connection_time: int = 600,
        word_timestamps: bool = False,
        hotwords: str | None = None,
        enable_diarization: bool = False,
        max_speakers: int = 10,
        enable_formatting: bool = False,
        enable_pii: bool = False,
        enable_profanity: bool = False,
        profanity_mode: str = "partial",
        profanity_words: set[str] | None = None,
        enable_filler_removal: bool = False,
        filler_aggressive: bool = False,
        enable_intelligence: bool = False,
        enable_paragraphs: bool = False,
        enable_chapters: bool = False,
        replacements: Sequence[tuple[str, str]] = (),
        regex_replacements: Sequence[tuple[str, str]] = (),
        callback_url: str | None = None,
        noise_reduction: str | None = None,
    ):
        self.host = host
        self.port = port
        self.backend = backend
        self.model = model
        self.enable_rest_api = enable_rest_api
        self.rest_port = rest_port
        self.plugin_registry = plugin_registry or default_registry
        self.api_key = api_key
        self.rate_limit_rpm = rate_limit_rpm
        self.metrics_port = metrics_port
        self.single_model = single_model
        self.batch_inference = batch_inference
        self.batch_max_size = batch_max_size
        self.batch_window_ms = batch_window_ms
        self.batch_max_queue_wait_s = batch_max_queue_wait_s
        self.batch_max_admissions_per_s = batch_max_admissions_per_s
        self.batch_beam_size = batch_beam_size
        self.batch_temperature_fallback = batch_temperature_fallback
        self.max_clients = max_clients
        self.max_connection_time = max_connection_time
        self.word_timestamps = word_timestamps
        self.hotwords = hotwords
        self.enable_diarization = enable_diarization
        self.max_speakers = max_speakers
        self.enable_formatting = enable_formatting
        self.enable_pii = enable_pii
        self.enable_profanity = enable_profanity
        self.profanity_mode = profanity_mode
        self.profanity_words = profanity_words
        self.enable_filler_removal = enable_filler_removal
        self.filler_aggressive = filler_aggressive
        self.enable_intelligence = enable_intelligence
        self.enable_paragraphs = enable_paragraphs
        self.enable_chapters = enable_chapters
        self.replacements = replacements
        self.regex_replacements = regex_replacements
        self.callback_url = callback_url
        self.noise_reduction = noise_reduction

    def _paragraph_finalizer(self, transcript: list[dict]) -> dict | None:
        """End-of-stream hook: group the transcript into paragraphs.

        Returns a payload dict (sent to the client as a final message), or None
        when there is nothing to group.
        """
        if not transcript:
            return None
        from aavaaz.features.utterance import segment_into_paragraphs

        paragraphs = segment_into_paragraphs(transcript)
        return {"paragraphs": paragraphs} if paragraphs else None

    def _intelligence_finalizer(self, transcript: list[dict]) -> dict | None:
        """End-of-stream hook: analyze the whole transcript at once.

        Returns a payload dict, or None when there is no text to analyze.
        """
        text = " ".join(segment.get("text", "") for segment in transcript).strip()
        if not text:
            return None
        from aavaaz.features.audio_intelligence import analyze_transcript

        return {"intelligence": analyze_transcript(text, highlights=True)}

    def finalize_transcript(self, transcript: list[dict]) -> dict | None:
        """Run every enabled end-of-stream step and merge what they return.

        The merged dict is sent to the client as a final message. When a
        callback URL is configured the same content plus the segments is
        POSTed from a background thread so the client socket is not held.
        """
        if not transcript:
            return None

        # whisper_live sends segment times as strings such as "1.500"
        timed_transcript = [
            {**segment, "start": float(segment["start"]), "end": float(segment["end"])}
            for segment in transcript
        ]
        payload: dict = {}
        if self.enable_paragraphs:
            payload.update(self._paragraph_finalizer(timed_transcript) or {})
        if self.enable_chapters:
            from aavaaz.features.audio_intelligence import generate_chapters

            payload["chapters"] = generate_chapters(timed_transcript)
        if self.enable_intelligence:
            payload.update(self._intelligence_finalizer(timed_transcript) or {})

        if self.callback_url:
            self._post_callback({"segments": transcript, **payload})

        return payload or None

    def _make_audio_preprocessor(self):
        """Per-frame noise reduction for the live audio hook, or None when off."""
        if not self.noise_reduction:
            return None
        from aavaaz.features.noise_reduction import NoiseReducer

        reducer = NoiseReducer(mode=self.noise_reduction)

        def preprocess(frame, sample_rate):
            reducer.sample_rate = sample_rate
            return reducer.reduce(frame)

        return preprocess

    def _websocket_auth(self):
        """The platform JWT check for the websocket, or None when it is open.

        Refuses to start on a secret too short to be worth having, rather than
        serving behind a gate that only looks like one.
        """
        secret = os.environ.get(JWT_SECRET_ENV, "")
        if not secret:
            logger.warning(
                "%s is not set: the websocket on port %d accepts any client",
                JWT_SECRET_ENV,
                self.port,
            )
            return None
        if len(secret.encode()) < MINIMUM_JWT_SECRET_BYTES:
            raise ValueError(
                f"{JWT_SECRET_ENV} is {len(secret.encode())} bytes, "
                f"needs at least {MINIMUM_JWT_SECRET_BYTES}. "
                "Generate one with: openssl rand -hex 32"
            )
        return websocket_platform_auth(secret)

    def _post_callback(self, payload: dict):
        """POST the final transcript to the callback URL in a daemon thread."""
        from aavaaz.features.webhook import send_webhook

        threading.Thread(
            target=send_webhook,
            args=(self.callback_url, payload),
            daemon=True,
        ).start()

    # built-in plugin name -> the AavaazServer flag that enables it
    _FEATURE_PLUGINS = {
        "formatting": "enable_formatting",
        "pii_redaction": "enable_pii",
        "profanity_filter": "enable_profanity",
        "filler_removal": "enable_filler_removal",
        "audio_intelligence": "enable_intelligence",
    }

    def configure_plugins(self):
        """Enable the built-in post-processing plugins selected via feature flags.

        Built-ins are registered disabled so raw transcripts are never silently
        altered; this turns on the ones the operator asked for.
        """
        from aavaaz.features.formatting import compile_replacements
        from aavaaz.plugins.builtins import (
            configure_filler_removal,
            configure_profanity,
            configure_replacements,
        )

        for plugin_name, flag in self._FEATURE_PLUGINS.items():
            if getattr(self, flag):
                self.plugin_registry.enable(plugin_name)

        if self.enable_profanity:
            configure_profanity(self.profanity_mode, self.profanity_words)
        if self.enable_filler_removal:
            configure_filler_removal(self.filler_aggressive)

        replacement_rules = compile_replacements(self.replacements, self.regex_replacements)
        if replacement_rules:
            configure_replacements(replacement_rules)
            self.plugin_registry.enable("replacements")

    def serve(self, **overrides):
        """Apply keyword overrides (e.g. word_timestamps=True) then start the server."""
        for key, value in overrides.items():
            if not hasattr(self, key):
                raise TypeError(f"serve() got an unexpected keyword argument '{key}'")
            setattr(self, key, value)
        self.run()

    def _predownload_model(self):
        """Fetch the model weights before the first client arrives.

        Otherwise the download runs inside whichever client triggered it and dies
        with that client, so a caller who gives up mid-download leaves nothing
        behind and the next one starts over.
        """
        if self.backend != "faster_whisper" or not self.model:
            return
        if "/" in self.model or os.path.exists(self.model):
            return  # a custom path or hub id, not a name faster-whisper resolves
        logger.info("Fetching model %s", self.model)
        try:
            # inside the try: faster-whisper is the [whisper] extra, so an install
            # without it should still start and leave the fetch to a client
            from faster_whisper.utils import download_model

            download_model(self.model)
        except Exception as error:
            # a client can still fetch it later, so this is not fatal
            logger.warning("Could not fetch %s up front: %s", self.model, error)
            return
        logger.info("Model %s ready", self.model)

    def run(self):
        """Start the Aavaaz server (WhisperLive + plugins + REST API)."""
        self.configure_plugins()
        # before the download: a refused secret should not cost a model fetch first
        websocket_auth = self._websocket_auth()
        self._predownload_model()
        load_cuda_libraries()
        server = TranscriptionServer()

        logger.info(
            "Starting Aavaaz server on %s:%d (backend=%s, model=%s)",
            self.host,
            self.port,
            self.backend,
            self.model,
        )

        plugins = self.plugin_registry.list_plugins()
        logger.info("Loaded %d plugins: %s", len(plugins), [p["name"] for p in plugins])

        # Use the registry's apply() as the WhisperLive segment_post_processor
        post_processor = self.plugin_registry.apply if len(self.plugin_registry) > 0 else None

        # WhisperLive's server.run() has no kwargs for these server-wide
        # defaults, but its per-client code already reads them via the
        # options dict. Wrap initialize_client so Aavaaz's flags act as
        # defaults that any client can override via its WS handshake.
        original_init_client = server.initialize_client
        is_custom_model = self.model and ("/" in self.model or os.path.exists(self.model))
        server_defaults = {
            "model": self.model,
            "language": None,
            "word_timestamps": self.word_timestamps,
            "hotwords": self.hotwords,
            "enable_diarization": self.enable_diarization,
            "max_speakers": self.max_speakers,
        }

        def initialize_client_with_defaults(websocket, options, *args, **kwargs):
            # one shared model means a client naming another one does not get it,
            # and a silent substitution is worse than a slow load
            asked_for = options.get("model")
            if self.single_model and asked_for and asked_for != self.model:
                logger.warning(
                    "client asked for model %s, serving %s: single_model is on, "
                    "start with --no-single-model to let clients choose",
                    asked_for,
                    self.model,
                )
            for key, value in server_defaults.items():
                options.setdefault(key, value)
            return original_init_client(websocket, options, *args, **kwargs)

        server.initialize_client = initialize_client_with_defaults

        needs_finalizer = bool(
            self.enable_paragraphs
            or self.enable_chapters
            or self.enable_intelligence
            or self.callback_url
        )

        server.run(
            websocket_auth=websocket_auth,
            host=self.host,
            port=self.port,
            backend=self.backend,
            # Only pass as "custom path" when the model name actually looks
            # like one (HF org/repo or local path). Canonical short names
            # like "large-v3" flow through the per-client options dict.
            faster_whisper_custom_model_path=self.model if is_custom_model else None,
            default_model=self.model,
            single_model=self.single_model,
            audio_preprocessor=self._make_audio_preprocessor(),
            enable_rest=self.enable_rest_api,
            rest_port=self.rest_port,
            segment_post_processor=post_processor,
            transcript_finalizer=(self.finalize_transcript if needs_finalizer else None),
            batch_enabled=self.batch_inference,
            batch_max_size=self.batch_max_size,
            batch_window_ms=self.batch_window_ms,
            batch_max_queue_wait_s=self.batch_max_queue_wait_s,
            batch_max_admissions_per_s=self.batch_max_admissions_per_s,
            batch_beam_size=self.batch_beam_size,
            batch_temperature_fallback=self.batch_temperature_fallback,
            max_clients=self.max_clients,
            max_connection_time=self.max_connection_time,
            metrics_port=self.metrics_port,
            api_key=self.api_key,
            rate_limit_rpm=self.rate_limit_rpm,
        )
