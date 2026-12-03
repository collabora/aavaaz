import asyncio
import io
import json
import time
import zipfile
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

from aavaaz.api import auth
from aavaaz.meetings import app as meeting_app
from aavaaz.meetings.app import MeetingSettings, create_app
from aavaaz.meetings.notes import NoteModel
from aavaaz.meetings.store import MeetingStore


class TranscriptStream:
    def __init__(self):
        self.messages = asyncio.Queue()
        self.received = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        return False

    async def recv(self):
        return json.dumps({"message": "SERVER_READY"})

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.messages.get()
        if message is None:
            raise StopAsyncIteration
        return json.dumps(message)

    async def send(self, audio):
        self.received.append(audio)
        first = {"start": "1", "end": "2", "text": "Start with one team.", "completed": True}
        if audio == b"END_OF_AUDIO":
            await asyncio.sleep(0.05)
            await self.messages.put(
                {
                    "segments": [
                        first,
                        {
                            "start": "3",
                            "end": "4",
                            "text": "On Monday.",
                            "completed": True,
                        },
                    ]
                }
            )
            await self.messages.put(None)
        elif isinstance(audio, bytes):
            await self.messages.put(
                {
                    "segments": [
                        first,
                        first,
                        {
                            "start": "3",
                            "end": "4",
                            "text": "Unstable text",
                            "completed": False,
                        },
                    ],
                }
            )


class FakeNotes:
    async def write(self, segments, previous=None):
        earlier = previous["summary"] + " " if previous else ""
        return {
            "summary": earlier + " ".join(segment["text"] for segment in segments),
            "decisions": [],
            "action_items": [],
            "open_questions": [],
        }


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "_JWT_SECRET", "test-signing-key-for-meeting-notes-only")
    upstream = TranscriptStream()

    async def connect(*args, **kwargs):
        return upstream

    monkeypatch.setattr(meeting_app, "connect", connect)
    settings = MeetingSettings(
        public_url="http://localhost",
        upstream_url="ws://localhost:9090",
        sign_transcriber_connection=False,
        llm_url="http://localhost:9999/v1",
        llm_model="test-model",
        llm_key="",
        database=tmp_path / "meetings.sqlite3",
        dashboard_url="https://dashboard.example",
        refresh_seconds=0.025,
        language="en",
    )
    return create_app(settings, model=FakeNotes()), upstream


def sign_in(client, user):
    token = auth.create_token(user)
    state = client.post("/api/login-state").json()
    response = client.post("/api/login", json=state, headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    code = response.json()
    assert client.post("/api/session", json=code).status_code == 200
    assert client.post("/api/session", json=code).status_code == 401


def wait_for_summary(client, path, expected):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        response = client.get(path)
        assert response.status_code == 200
        meeting = response.json()
        if (meeting["notes"] or {}).get("summary") == expected:
            return meeting
        time.sleep(0.02)
    pytest.fail("Expected live or final notes did not arrive")


def test_capture_draft_and_final_recap(service):
    app, upstream = service
    with TestClient(app, base_url="http://localhost") as client:
        assert client.post("/api/pair").status_code == 401
        assert client.get("/api/meetings").status_code == 401
        sign_in(client, "organizer")
        pair = client.post("/api/pair").json()
        token = client.post("/api/device", json=pair).json()["token"]
        assert client.post("/api/device", json=pair).status_code == 401
        with client.websocket_connect("/capture") as capture:
            capture.send_json({"token": token, "title": "Project planning"})
            ready = capture.receive_json()
            path = "/api/meetings/" + ready["url"].rsplit("/", 1)[1]
            capture.send_bytes(b"\0" * 16)
            draft = wait_for_summary(client, path, "Start with one team.")
            assert draft["status"] == "live"
            capture.send_text("stop")
            assert capture.receive_json() == {"type": "stopped"}
        recap = wait_for_summary(client, path, "Start with one team. On Monday.")
        assert recap["status"] == "complete"
        assert [line["text"] for line in recap["transcript"]] == [
            "Start with one team.",
            "On Monday.",
        ]
        assert recap["owner"] is True
        assert upstream.received[-1] == b"END_OF_AUDIO"
        handshake = json.loads(upstream.received[0])
        assert handshake["task"] == "transcribe"
        assert handshake["language"] == "en"


def test_attendee_link_access_and_revocation(service):
    app, _ = service
    with TestClient(app, base_url="http://localhost") as owner:
        token = paired_device(owner)
        with owner.websocket_connect("/capture") as capture:
            path = open_meeting(capture, token)
            capture.send_text("stop")
            assert capture.receive_json() == {"type": "stopped"}

        attendee = TestClient(app, base_url="http://localhost")
        assert attendee.get(path).status_code == 401
        signed_in_stranger = TestClient(app, base_url="http://localhost")
        sign_in(signed_in_stranger, "another-user")
        assert signed_in_stranger.get(path).status_code == 401
        assert signed_in_stranger.post(path + "/attendee-links").status_code == 403

        link = owner.post(path + "/attendee-links").json()["url"]
        code = parse_qs(urlsplit(link).fragment)["access"][0]
        assert attendee.post(path + "/attendee", json={"code": code}).is_success
        second_attendee = TestClient(app, base_url="http://localhost")
        assert second_attendee.post(path + "/attendee", json={"code": code}).is_success
        assert attendee.get(path).json()["owner"] is False
        assert second_attendee.get(path).status_code == 200
        assert attendee.post(path + "/attendee-links").status_code == 401

        assert owner.delete(path + "/attendee-links").status_code == 204
        assert attendee.get(path).status_code == 401
        assert second_attendee.post(path + "/attendee", json={"code": code}).status_code == 401


def test_printed_sign_in_link_signs_in_once(service, tmp_path, monkeypatch, capsys):
    app, _ = service
    monkeypatch.setenv("AAVAAZ_MEETINGS_DB", str(tmp_path / "meetings.sqlite3"))
    monkeypatch.setenv("AAVAAZ_MEETINGS_PUBLIC_URL", "http://localhost")
    monkeypatch.setenv("AAVAAZ_MEETINGS_LLM_URL", "http://localhost:9999/v1")
    monkeypatch.setenv("AAVAAZ_MEETINGS_LLM_MODEL", "test-model")
    meeting_app.print_sign_in_link("organizer", 8002)
    link = capsys.readouterr().out.strip()
    code = parse_qs(urlsplit(link).fragment)["sign-in"][0]
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/meetings").status_code == 401
        assert client.post("/api/sign-in-link", json={"code": code}).is_success
        assert client.get("/api/meetings").json() == []
        stranger = TestClient(app, base_url="http://localhost")
        assert stranger.post("/api/sign-in-link", json={"code": code}).status_code == 401


def test_browser_assets_and_origin_checks(service):
    app, _ = service
    with TestClient(app, base_url="http://localhost") as client:
        sign_in(client, "organizer")
        assert (
            client.post("/api/pair", headers={"Origin": "https://other.example"}).status_code == 403
        )
        archive = client.get("/extension.zip")
        with zipfile.ZipFile(io.BytesIO(archive.content)) as extension:
            manifest = json.loads(extension.read("manifest.json"))
            assert manifest["manifest_version"] == 3
            assert "audio-worklet.js" in extension.namelist()
        assert client.get("/").status_code == 200
        assert client.get("/static/meetings.js").status_code == 200


def test_login_code_is_bound_to_the_initiating_browser(service):
    app, _ = service
    with TestClient(app, base_url="http://localhost") as client:
        start = client.get("/sign-in", follow_redirects=False)
        assert start.status_code == 303
        destination = urlsplit(start.headers["Location"])
        assert destination.netloc == "dashboard.example"
        assert destination.path == "/meeting-notes/"
        state = parse_qs(destination.query)["state"][0]
        token = auth.create_token("organizer")
        headers = {"Authorization": f"Bearer {token}", "Origin": "https://dashboard.example"}
        response = client.post("/api/login", json={"code": state}, headers=headers)
        assert response.headers["access-control-allow-origin"] == "https://dashboard.example"
        code = response.json()
        separate_browser = TestClient(app, base_url="http://localhost")
        assert separate_browser.post("/api/session", json=code).status_code == 401
        assert client.post("/api/session", json=code).status_code == 200


@pytest.mark.asyncio
async def test_model_uses_json_and_carries_notes_across_batches(monkeypatch):
    calls = []

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        assert payload["model"] == "test-model"
        assert payload["response_format"] == {"type": "json_object"}
        prompt = json.loads(payload["messages"][1]["content"])
        calls.append(prompt)
        notes = {
            "summary": f"Batch {len(calls)}",
            "decisions": [],
            "action_items": [{"text": "Send the recap", "timestamp": 1}],
            "open_questions": [],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(notes)}}]})

    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **options: client_class(transport=transport, **options)
    )
    model = NoteModel("http://localhost/v1", "test-model", "test-key", input_chars=1000)
    segments = [{"start": index, "end": index + 1, "text": "word " * 120} for index in (1, 2)]
    notes = await model.write(segments)
    assert len(calls) == 2
    assert calls[1]["previous_draft"]["summary"] == "Batch 1"
    assert notes["summary"] == "Batch 2"
    assert notes["action_items"][0]["owner"] is None


def paired_device(client):
    sign_in(client, "organizer")
    pair = client.post("/api/pair").json()
    return client.post("/api/device", json=pair).json()["token"]


def open_meeting(capture, token):
    capture.send_json({"token": token, "title": "Planning"})
    return "/api/meetings/" + capture.receive_json()["url"].rsplit("/", 1)[1]


def test_time_limit_keeps_the_final_segments(service):
    app, upstream = service
    with TestClient(app, base_url="http://localhost") as client:
        token = paired_device(client)
        with client.websocket_connect("/capture") as capture:
            path = open_meeting(capture, token)
            final = {"start": "1", "end": "2", "text": "Ship on Friday.", "completed": True}
            upstream.messages.put_nowait({"message": "DISCONNECT"})
            upstream.messages.put_nowait({"segments": [final]})
            upstream.messages.put_nowait(None)
            error = capture.receive_json()
        assert error["type"] == "error"
        assert "time limit" in error["message"]
        recap = wait_for_summary(client, path, "Ship on Friday.")
        assert recap["status"] == "interrupted"


def test_restart_writes_the_recap_of_a_capture_left_live(service, tmp_path):
    app, _ = service
    store = MeetingStore(tmp_path / "meetings.sqlite3")
    meeting = store.create("organizer", "Planning")
    store.add_segments(meeting, [(1.0, 2.0, "Ship on Friday.", None)])
    with TestClient(app, base_url="http://localhost") as client:
        sign_in(client, "organizer")
        recap = wait_for_summary(client, f"/api/meetings/{meeting}", "Ship on Friday.")
        assert recap["status"] == "interrupted"


def test_capture_closed_before_any_speech_leaves_no_meeting(service):
    app, _ = service
    with TestClient(app, base_url="http://localhost") as client:
        token = paired_device(client)
        with client.websocket_connect("/capture") as capture:
            path = open_meeting(capture, token)
        deadline = time.monotonic() + 3
        while client.get(path).status_code != 404:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert client.get("/api/meetings").json() == []


def test_owner_stops_a_live_meeting_then_deletes_it(service):
    app, upstream = service
    with TestClient(app, base_url="http://localhost") as client:
        token = paired_device(client)
        with client.websocket_connect("/capture") as capture:
            path = open_meeting(capture, token)
            capture.send_bytes(b"\0" * 16)
            wait_for_summary(client, path, "Start with one team.")
            assert client.delete(path).status_code == 409
            coworker = TestClient(app, base_url="http://localhost")
            sign_in(coworker, "another-user")
            assert coworker.post(path + "/stop").status_code == 403
            assert client.post(path + "/stop").status_code == 202
            assert capture.receive_json() == {"type": "stopped"}
        assert upstream.received[-1] == b"END_OF_AUDIO"
        recap = wait_for_summary(client, path, "Start with one team. On Monday.")
        assert recap["status"] == "complete"
        assert client.post(path + "/stop").status_code == 409
        assert coworker.delete(path).status_code == 403
        assert client.delete(path).status_code == 204
        assert client.get(path).status_code == 404
        assert client.get("/api/meetings").json() == []


def test_extension_failure_becomes_the_end_reason(service):
    app, _ = service
    with TestClient(app, base_url="http://localhost") as client:
        token = paired_device(client)
        with client.websocket_connect("/capture") as capture:
            path = open_meeting(capture, token)
            capture.send_bytes(b"\0" * 16)
            wait_for_summary(client, path, "Start with one team.")
            capture.send_json({"error": "The microphone disconnected. Capture stopped."})
            assert capture.receive_json() == {"type": "interrupted"}
        meeting = client.get(path).json()
        assert meeting["status"] == "interrupted"
        assert meeting["end_reason"] == "The microphone disconnected. Capture stopped."


@pytest.mark.parametrize(
    ("public_url", "allowed"),
    [
        ("http://localhost:8002", True),
        ("http://100.64.0.110:8002", True),
        ("http://100.127.255.1:8002", True),
        ("https://meetings.example", True),
        ("http://100.128.0.1:8002", False),
        ("http://192.168.1.5:8002", False),
        ("http://meetings.example", False),
    ],
)
def test_plain_http_only_on_localhost_and_tailnet_addresses(tmp_path, public_url, allowed):
    def settings():
        return MeetingSettings(
            public_url=public_url,
            upstream_url="ws://localhost:9090",
            sign_transcriber_connection=False,
            llm_url="http://localhost:9999/v1",
            llm_model="test-model",
            llm_key="",
            database=tmp_path / "meetings.sqlite3",
        )

    if allowed:
        assert settings().public_url == public_url
    else:
        with pytest.raises(ValueError):
            settings()
