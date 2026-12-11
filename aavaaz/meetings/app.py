import asyncio
import io
import ipaddress
import json
import logging
import os
import re
import signal
import subprocess
import sys
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from aavaaz.api.auth import JWT_SECRET_ENV, create_token, require_auth
from aavaaz.meetings.notes import MeetingNotes, NoteModel, completed_segments
from aavaaz.meetings.store import MeetingStore

logger = logging.getLogger(__name__)
PACKAGE = Path(__file__).parent
IDENTITY_COOKIE = "aavaaz_meetings"
ATTENDEE_COOKIE = "aavaaz_meeting_attendee"
LOGIN_STATE_COOKIE = "aavaaz_meetings_login"
LOGIN_STATE_SECONDS = 600
IDENTITY_SECONDS = 8 * 3600
DEVICE_SECONDS = 30 * 86400
SIGN_IN_LINK_SECONDS = 86400
ATTENDEE_LINK_SECONDS = 30 * 86400
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
# tailscale and headscale give devices addresses in this range, and wireguard encrypts their traffic
TAILNET_ADDRESSES = ipaddress.ip_network("100.64.0.0/10")


def public_url_from_env(port):
    return os.environ.get("AAVAAZ_MEETINGS_PUBLIC_URL", f"http://localhost:{port}").rstrip("/")


def database_from_env():
    return Path(os.environ.get("AAVAAZ_MEETINGS_DB", "aavaaz-meetings.sqlite3"))


@dataclass(frozen=True)
class MeetingSettings:
    public_url: str
    upstream_url: str
    sign_transcriber_connection: bool
    llm_url: str
    llm_model: str
    llm_key: str
    database: Path
    dashboard_url: str = ""
    refresh_seconds: float = 45
    input_chars: int = 48_000
    language: str | None = None

    @classmethod
    def from_env(cls, port):
        env = os.environ
        return cls(
            public_url=public_url_from_env(port),
            upstream_url=env.get("AAVAAZ_MEETINGS_TRANSCRIBER_URL", "ws://127.0.0.1:9090"),
            sign_transcriber_connection=bool(env.get(JWT_SECRET_ENV)),
            llm_url=env["AAVAAZ_MEETINGS_LLM_URL"],
            llm_model=env["AAVAAZ_MEETINGS_LLM_MODEL"],
            llm_key=env.get("AAVAAZ_MEETINGS_LLM_KEY", ""),
            database=database_from_env(),
            dashboard_url=env.get("AAVAAZ_MEETINGS_DASHBOARD_URL", "").rstrip("/"),
            refresh_seconds=float(env.get("AAVAAZ_MEETINGS_REFRESH_SECONDS", "45")),
            input_chars=int(env.get("AAVAAZ_MEETINGS_LLM_INPUT_CHARS", "48000")),
        )

    def __post_init__(self):
        for origin in filter(None, (self.public_url, self.dashboard_url)):
            url = urlsplit(origin)
            try:
                tailnet = ipaddress.ip_address(url.hostname) in TAILNET_ADDRESSES
            except ValueError:
                tailnet = False
            allow_http = url.scheme == "http" and (url.hostname in LOCAL_HOSTS or tailnet)
            if (
                not url.hostname
                or (url.scheme != "https" and not allow_http)
                or url.path
                or url.query
                or url.fragment
                or url.username is not None
            ):
                raise ValueError(
                    "Meeting and dashboard URLs must be HTTPS, or HTTP on localhost or a tailnet IP"
                )
        if urlsplit(self.upstream_url).scheme not in ("ws", "wss"):
            raise ValueError("The transcription URL must use ws or wss")
        if urlsplit(self.llm_url).scheme not in ("http", "https") or not self.llm_model.strip():
            raise ValueError("Configure a valid LLM endpoint and model")
        if not 0 < self.refresh_seconds < float("inf") or self.input_chars < 1000:
            raise ValueError("Use a positive refresh interval and at least 1000 input characters")


class Code(BaseModel):
    code: str = Field(min_length=16, max_length=128)


class Capture(BaseModel):
    token: str = Field(min_length=16, max_length=128)
    title: str = Field(min_length=1, max_length=200)


class ExtensionFailure(BaseModel):
    error: str = Field(min_length=1, max_length=300)


class CaptureError(Exception):
    pass


async def forward_audio(client, upstream):
    while True:
        message = await client.receive()
        if message["type"] == "websocket.disconnect":
            return "The extension disconnected without stopping"
        text = message.get("text")
        if text == "stop":
            return None
        if text is not None:
            return ExtensionFailure.model_validate_json(text).error
        frame = message.get("bytes")
        if not frame or len(frame) > 64_000 or len(frame) % 4:
            raise CaptureError("Invalid audio frame")
        await upstream.send(frame)


async def receive_transcript(upstream, store, meeting, changed, idle_seconds=None):
    time_limit_reached = False
    async with asyncio.timeout(idle_seconds) as deadline:
        async for message in upstream:
            if idle_seconds is not None:
                deadline.reschedule(asyncio.get_running_loop().time() + idle_seconds)
            data = json.loads(message)
            if data.get("status") == "ERROR":
                raise CaptureError("The transcription connection ended")
            # whisper_live sends DISCONNECT at its connection time limit, then the final segments
            if data.get("message") == "DISCONNECT":
                time_limit_reached = True
                continue
            segments = list(completed_segments(data))
            if segments and store.add_segments(meeting, segments):
                changed.set()
    if time_limit_reached:
        raise CaptureError(
            "Capture reached the transcription server's time limit, see --max-connection-time"
        )


FLUSH_IDLE_SECONDS = 45


async def relay_capture(client, upstream, store, meeting, changed, stop_requested):
    send = asyncio.create_task(forward_audio(client, upstream))
    receive = asyncio.create_task(receive_transcript(upstream, store, meeting, changed))
    stop = asyncio.create_task(stop_requested.wait())
    try:
        done, _ = await asyncio.wait((send, receive, stop), return_when=asyncio.FIRST_COMPLETED)
        if receive in done:
            await receive
            return "The transcription server closed the connection"
        end_reason = await send if send in done else None
        # websockets recv can be cancelled without losing a message
        send.cancel()
        receive.cancel()
        await asyncio.wait({send, receive})
        await upstream.send(b"END_OF_AUDIO")
        # whisper_live keeps sending segments while it works through queued audio, then closes
        try:
            await receive_transcript(upstream, store, meeting, changed, FLUSH_IDLE_SECONDS)
        except TimeoutError:
            raise CaptureError("Aavaaz stopped sending the final transcript") from None
        return end_reason
    finally:
        for task in (send, receive, stop):
            if not task.done():
                task.cancel()
        await asyncio.gather(send, receive, stop, return_exceptions=True)


@asynccontextmanager
async def transcriber(url, headers):
    try:
        connection = await connect(url, additional_headers=headers)
    except InvalidStatus:
        raise CaptureError(
            "The transcription server refused the connection. "
            "Run it and the meetings service with the same AAVAAZ_JWT_SECRET."
        ) from None
    except ConnectionRefusedError:
        raise CaptureError("The transcription server is not running") from None
    async with connection:
        yield connection


def create_app(settings: MeetingSettings, *, model=None):
    store = MeetingStore(settings.database)
    notes = MeetingNotes(
        store,
        model
        or NoteModel(settings.llm_url, settings.llm_model, settings.llm_key, settings.input_chars),
        settings.refresh_seconds,
    )

    stop_requests = {}

    @asynccontextmanager
    async def lifespan(_app):
        for meeting in store.interrupt_live():
            notes.start(meeting, notes.write(meeting, store.segments(meeting)))
        yield
        if notes.tasks:
            await asyncio.gather(*list(notes.tasks), return_exceptions=True)

    app = FastAPI(title="Aavaaz Meeting Notes", docs_url=None, redoc_url=None, lifespan=lifespan)
    if settings.dashboard_url:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[settings.dashboard_url],
            allow_methods=["POST"],
            allow_headers=["Authorization", "Content-Type"],
        )
    app.mount("/static", StaticFiles(directory=PACKAGE / "static"), name="static")

    @app.middleware("http")
    async def request_headers(request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method not in {"GET", "HEAD", "OPTIONS"}
            and origin
            and not origin.startswith("chrome-extension://")
            and origin != settings.public_url
            and not (request.url.path == "/api/login" and origin == settings.dashboard_url)
        ):
            return JSONResponse({"detail": f"Open Aavaaz at {settings.public_url}"}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'none'"
        )
        return response

    def identity(request):
        return store.credential(request.cookies.get(IDENTITY_COOKIE), "identity")

    def signed_in(request):
        actor = identity(request)
        if not actor:
            raise HTTPException(401, "Sign in to Aavaaz")
        return actor

    def room(meeting_id):
        meeting = store.meeting(meeting_id)
        if not meeting:
            raise HTTPException(404, "Meeting not found")
        return meeting

    def owned(meeting_id, request):
        actor = signed_in(request)
        meeting = room(meeting_id)
        if actor["subject"] != meeting["owner"]:
            raise HTTPException(403, "Only the organizer can manage access")
        return meeting

    def cookie(response, name, value, lifetime, path="/"):
        response.set_cookie(
            name,
            value,
            max_age=lifetime,
            httponly=True,
            secure=settings.public_url.startswith("https://"),
            samesite="strict",
            path=path,
        )

    @app.get("/")
    @app.get("/m/{meeting_id}")
    def view(meeting_id: str | None = None):
        return FileResponse(PACKAGE / "static" / "index.html")

    @app.get("/extension.zip")
    def extension():
        archive = io.BytesIO()
        with ZipFile(archive, "w", ZIP_DEFLATED) as zip_file:
            for path in (PACKAGE / "extension").iterdir():
                if path.is_file():
                    zip_file.write(path, path.name)
        return Response(
            archive.getvalue(),
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="aavaaz-meeting-notes.zip"',
            },
        )

    @app.get("/api/config")
    def browser_config():
        return {"dashboard_login": bool(settings.dashboard_url)}

    def login_state(response):
        state = store.issue("login-state", "", LOGIN_STATE_SECONDS)
        cookie(response, LOGIN_STATE_COOKIE, state, LOGIN_STATE_SECONDS)
        return state

    @app.get("/sign-in")
    def sign_in(meeting: str = "", present: bool = False):
        if not settings.dashboard_url:
            raise HTTPException(404, "Dashboard sign-in is unavailable")
        if meeting and not re.fullmatch(r"[\w-]{16}", meeting):
            raise HTTPException(422, "Invalid meeting link")
        response = RedirectResponse("/", status_code=303)
        params = {"state": login_state(response)}
        if meeting:
            params["meeting"] = meeting
        if present:
            params["present"] = "1"
        response.headers["Location"] = (
            f"{settings.dashboard_url}/meeting-notes/?{urlencode(params)}"
        )
        return response

    @app.post("/api/login-state")
    def new_login_state(response: Response):
        return {"code": login_state(response)}

    @app.post("/api/login")
    def login(body: Code, claims: dict = Depends(require_auth)):
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject or "key" in claims:
            raise HTTPException(403, "An Aavaaz user identity is required")
        if not store.credential(body.code, "login-state"):
            raise HTTPException(401, "Start sign-in from the meeting notes page")
        return {"code": store.issue("login", subject, 90, meeting=body.code)}

    @app.post("/api/session")
    def open_session(body: Code, request: Request, response: Response):
        state = request.cookies.get(LOGIN_STATE_COOKIE)
        if not store.credential(state, "login-state"):
            raise HTTPException(401, "Start sign-in from the meeting notes page")
        token = store.exchange(body.code, "login", "identity", IDENTITY_SECONDS, meeting=state)
        if not token:
            raise HTTPException(401, "Sign-in link has expired or was used")
        store.revoke(state, "login-state")
        response.delete_cookie(LOGIN_STATE_COOKIE)
        cookie(response, IDENTITY_COOKIE, token, IDENTITY_SECONDS)
        return {"signed_in": True}

    @app.post("/api/sign-in-link")
    def open_link_session(body: Code, response: Response):
        token = store.exchange(body.code, "sign-in-link", "identity", IDENTITY_SECONDS)
        if not token:
            raise HTTPException(401, "Sign-in link has expired or was used")
        cookie(response, IDENTITY_COOKIE, token, IDENTITY_SECONDS)
        return {"signed_in": True}

    @app.delete("/api/session", status_code=204)
    def close_session(request: Request, response: Response):
        token = request.cookies.get(IDENTITY_COOKIE)
        if token:
            store.revoke(token, "identity")
        response.delete_cookie(IDENTITY_COOKIE)

    @app.get("/api/meetings")
    def list_meetings(request: Request):
        actor = signed_in(request)
        return [dict(meeting) for meeting in store.list_for(actor["subject"])]

    @app.post("/api/pair")
    def pair(request: Request):
        actor = signed_in(request)
        return {"code": store.issue("pair", actor["subject"], 300)}

    @app.post("/api/device")
    def register_device(body: Code):
        token = store.exchange(body.code, "pair", "device", DEVICE_SECONDS)
        if not token:
            raise HTTPException(401, "Pairing code has expired or was used")
        return {"token": token}

    @app.delete("/api/device", status_code=204)
    def forget_device(request: Request):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.casefold() != "bearer" or not store.credential(token, "device"):
            raise HTTPException(401, "Pair the extension with Aavaaz")
        store.revoke(token, "device")

    @app.get("/api/meetings/{meeting_id}")
    def read_notes(meeting_id: str, request: Request):
        meeting = room(meeting_id)
        actor = identity(request)
        owner = bool(actor and actor["subject"] == meeting["owner"])
        attendee = store.credential(
            request.cookies.get(ATTENDEE_COOKIE), "attendee", meeting=meeting_id
        )
        if not owner and not attendee:
            raise HTTPException(401, "Open the attendee link from the organizer")
        return {
            "title": meeting["title"],
            "status": meeting["status"],
            "end_reason": meeting["end_reason"],
            "notes": json.loads(meeting["notes"]) if meeting["notes"] else None,
            "transcript": store.segments(meeting_id),
            "generating": meeting["status"] != "live" and meeting_id in notes.running,
            "error": meeting["error"],
            "owner": owner,
        }

    @app.post("/api/meetings/{meeting_id}/attendee-links")
    def create_attendee_link(meeting_id: str, request: Request):
        meeting = owned(meeting_id, request)
        code = store.issue("attendee", meeting["owner"], ATTENDEE_LINK_SECONDS, meeting=meeting_id)
        return {"url": f"{settings.public_url}/m/{meeting_id}#access={code}"}

    @app.delete("/api/meetings/{meeting_id}/attendee-links", status_code=204)
    def revoke_attendee_links(meeting_id: str, request: Request):
        owned(meeting_id, request)
        store.revoke_attendee_links(meeting_id)

    @app.post("/api/meetings/{meeting_id}/attendee")
    def admit_attendee(meeting_id: str, body: Code, response: Response):
        room(meeting_id)
        if not store.credential(body.code, "attendee", meeting=meeting_id):
            raise HTTPException(401, "This attendee link was revoked or has expired")
        cookie(
            response,
            ATTENDEE_COOKIE,
            body.code,
            ATTENDEE_LINK_SECONDS,
            f"/api/meetings/{meeting_id}",
        )
        return {"admitted": True}

    @app.post("/api/meetings/{meeting_id}/stop", status_code=202)
    def stop_meeting(meeting_id: str, request: Request):
        owned(meeting_id, request)
        if meeting_id not in stop_requests:
            raise HTTPException(409, "This meeting is not live")
        stop_requests[meeting_id].set()
        return {"stopping": True}

    @app.delete("/api/meetings/{meeting_id}", status_code=204)
    def delete_meeting(meeting_id: str, request: Request):
        meeting = owned(meeting_id, request)
        if meeting["status"] == "live":
            raise HTTPException(409, "Stop the meeting before deleting it")
        store.delete(meeting_id)

    @app.post("/api/meetings/{meeting_id}/retry", status_code=202)
    async def retry(meeting_id: str, request: Request):
        meeting = owned(meeting_id, request)
        if meeting["status"] == "live" or meeting_id in notes.running:
            raise HTTPException(409, "Notes are already being generated")
        store.update_notes(meeting_id)
        notes.start(meeting_id, notes.write(meeting_id, store.segments(meeting_id)))
        return {"generating": True}

    @app.websocket("/capture")
    async def capture(websocket: WebSocket):
        await websocket.accept()
        meeting = None
        finished, changed, stop_requested = asyncio.Event(), asyncio.Event(), asyncio.Event()
        end_reason = "Capture disconnected"
        try:
            hello = await asyncio.wait_for(websocket.receive_json(), timeout=10)
            options = Capture.model_validate(hello)
            device = store.credential(options.token, "device")
            if not device:
                raise CaptureError("Pair the extension with Aavaaz")
            # aavaaz serve checks the token only during the handshake
            headers = (
                {"Authorization": f"Bearer {create_token('aavaaz-meetings', expires_in=60)}"}
                if settings.sign_transcriber_connection
                else {}
            )
            async with transcriber(settings.upstream_url, headers) as upstream:
                await upstream.send(
                    json.dumps(
                        {
                            "uid": str(uuid4()),
                            "task": "transcribe",
                            "use_vad": True,
                            "language": settings.language,
                        }
                    )
                )
                ready = json.loads(await asyncio.wait_for(upstream.recv(), timeout=90))
                if ready.get("message") != "SERVER_READY":
                    raise CaptureError("Aavaaz is busy or could not start transcription")
                meeting = store.create(device["subject"], options.title.strip() or "Meeting")
                stop_requests[meeting] = stop_requested
                notes.start(meeting, notes.run(meeting, finished, changed))
                await websocket.send_json(
                    {
                        "type": "ready",
                        "url": f"{settings.public_url}/m/{meeting}",
                    }
                )
                end_reason = await relay_capture(
                    websocket, upstream, store, meeting, changed, stop_requested
                )
                await websocket.send_json(
                    {"type": "stopped" if end_reason is None else "interrupted"}
                )
        except CaptureError as error:
            end_reason = str(error)
            with suppress(Exception):
                await websocket.send_json({"type": "error", "message": end_reason})
        except Exception as error:
            logger.info("Capture session ended (%s)", type(error).__name__)
            with suppress(Exception):
                await websocket.send_json({"type": "error", "message": end_reason})
        finally:
            if meeting:
                del stop_requests[meeting]
            if meeting and end_reason is not None and not store.segments(meeting):
                store.delete(meeting)
            elif meeting:
                store.end(meeting, "complete" if end_reason is None else "interrupted", end_reason)
            finished.set()
            with suppress(RuntimeError, OSError, WebSocketDisconnect):
                await websocket.close()

    return app


def print_sign_in_link(organizer, port):
    code = MeetingStore(database_from_env()).issue("sign-in-link", organizer, SIGN_IN_LINK_SECONDS)
    print(f"{public_url_from_env(port)}/#sign-in={code}")


BUILT_IN_TRANSCRIBER_MAX_SECONDS = 12 * 3600


def run(host, port, model, language):
    try:
        settings = replace(MeetingSettings.from_env(port), language=language)
    except KeyError as error:
        raise SystemExit(f"Set {error.args[0]} to start Aavaaz meeting notes")
    except ValueError as error:
        raise SystemExit(str(error))
    transcription_server = None
    if "AAVAAZ_MEETINGS_TRANSCRIBER_URL" not in os.environ:
        transcription_server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "aavaaz.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "9090",
                "--no-rest",
                "--model",
                model,
                "--max-connection-time",
                str(BUILT_IN_TRANSCRIBER_MAX_SECONDS),
            ]
        )
    # uvicorn raises SIGTERM again after shutdown, and the default handler skips finally
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit())
    try:
        uvicorn.run(create_app(settings), host=host, port=port, ws_max_size=64_000)
    finally:
        if transcription_server:
            transcription_server.terminate()
            transcription_server.wait()
