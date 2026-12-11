"""Tests for the shared batch enrichment pipeline (Lambda + Modal)."""

from aavaaz.features.enrichment import (
    build_pipeline,
    enrich_result,
    intelligence_options,
)


def _apply(pipeline, text):
    segment = {"text": text}
    for fn in pipeline:
        segment = fn(segment)
    return segment["text"]


def test_features_pii_redacts():
    pipeline = build_pipeline({"pii": {"enabled": True, "types": ["email"]}})
    out = _apply(pipeline, "reach me at john@example.com")
    assert "john@example.com" not in out
    assert "[EMAIL_REDACTED]" in out


def test_features_pii_drops_words_only_from_redacted_segments():
    pipeline = build_pipeline({"pii": {"enabled": True}})
    words = [{"word": " 123-45-6789", "start": 0.0, "end": 1.0, "probability": 0.9}]
    redacted = {"text": "my number is 123-45-6789", "words": words}
    clean = {"text": "see you tomorrow", "words": words}
    for fn in pipeline:
        redacted = fn(redacted)
        clean = fn(clean)
    assert "words" not in redacted
    assert clean["words"] == words


def test_features_profanity_masks():
    pipeline = build_pipeline(
        {"profanity": {"enabled": True, "mode": "partial", "extraWords": ["frobnicate"]}}
    )
    out = _apply(pipeline, "do not frobnicate the widget")
    assert "frobnicate" not in out


def test_features_disabled_is_noop():
    pipeline = build_pipeline({"pii": {"enabled": False}})
    assert pipeline == []


def test_enrich_result_adds_intelligence():
    result = {"segments": [{"text": "I love this product, it works great."}]}
    enrich_result(result, {"intelligence": {"sentiment": True}})
    assert "sentiment" in result.get("intelligence", {})


def test_features_replacements_apply_plain_and_regex():
    pipeline = build_pipeline(
        {
            "formatting": {
                "replacements": [
                    {"find": "pie torch", "replace": "PyTorch"},
                    {"find": r"v(\d)", "replace": r"version \1", "regex": True},
                ]
            }
        }
    )
    assert _apply(pipeline, "pie torch v2 is out") == "PyTorch version 2 is out"


def test_enrich_result_adds_chapters():
    segments = [
        {"start": 0.0, "end": 40.0, "text": "Kubernetes clusters schedule containers."},
        {"start": 45.0, "end": 80.0, "text": "Billing invoices go out monthly."},
    ]
    result = {"segments": segments}
    enrich_result(result, {"intelligence": {"chapters": True, "minChapterDuration": 30}})
    assert [(c["start"], c["end"]) for c in result["chapters"]] == [(0.0, 40.0), (45.0, 80.0)]
    assert all(c["title"] for c in result["chapters"])


def test_intelligence_options_off_by_default(monkeypatch):
    monkeypatch.delenv("AAVAAZ_ENABLE_INTELLIGENCE", raising=False)
    assert intelligence_options(None) is None
    # nothing selected in the features dict -> also None
    assert intelligence_options({"intelligence": {}}) is None


def test_env_default_pipeline(monkeypatch):
    monkeypatch.setenv("AAVAAZ_ENABLE_FORMAT", "1")
    monkeypatch.setenv("AAVAAZ_ENABLE_PII", "1")
    # env path builds format + pii transforms
    assert len(build_pipeline(None)) == 2
