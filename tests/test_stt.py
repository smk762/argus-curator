"""CER on argus-echo's speech-to-text (#203), against a local server speaking its ``stt`` contract."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from email import message_from_bytes
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from speech_fixtures import clip

from argus_curator import stt
from argus_curator.remote import MAX_FAILURES_WITHOUT_SUCCESS
from argus_curator.server.app import create_app

LINE = "the quick brown fox jumps over"


class _Echo:
    def __init__(self) -> None:
        self.requests: list[dict[str, Message]] = []
        self.statuses: list[int] = []  # consumed first; 200 once empty


@pytest.fixture
def echo() -> Iterator[tuple[_Echo, str]]:
    state = _Echo()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/transcribe"
            body = self.rfile.read(int(self.headers["Content-Length"]))
            form = message_from_bytes(f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + body)
            state.requests.append(
                {part.get_param("name", header="content-disposition"): part for part in form.get_payload()}
            )
            status = state.statuses.pop(0) if state.statuses else 200
            reply = json.dumps({"text": LINE, "language": "en", "duration": 2.0}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _say(url: str, language: str | None = None) -> str:
    return stt.EchoTranscriber(url).transcribe(np.zeros(1600, dtype=np.float32), 16000, language)


@pytest.mark.parametrize(
    ("label", "sent"), [("pt-BR", "pt"), ("en", "en"), ("Portuguese", None), ("yue", None), (None, None)]
)
def test_a_clip_is_sent_as_wav_with_no_file_name(echo: tuple[_Echo, str], label: str | None, sent: str | None) -> None:
    state, url = echo
    assert _say(url, label) == LINE
    (form,) = state.requests
    assert form["audio"].get_filename() == "clip.wav"
    assert form["audio"].get_payload(decode=True)[:4] == b"RIFF"
    assert (form["language"].get_payload() if "language" in form else None) == sent


def test_a_busy_server_is_asked_again(echo: tuple[_Echo, str], monkeypatch: pytest.MonkeyPatch) -> None:
    state, url = echo
    monkeypatch.setattr(stt, "RETRY_WAIT_S", 0.0)
    state.statuses = [503, 503]
    assert _say(url) == LINE and len(state.requests) == 3


def test_a_server_that_keeps_failing_is_given_up_on(echo: tuple[_Echo, str]) -> None:
    state, url = echo
    state.statuses = [500] * 100
    client = stt.EchoTranscriber(url)
    for _ in range(MAX_FAILURES_WITHOUT_SUCCESS + 3):
        with pytest.raises(stt.SttFailed):
            client.transcribe(np.zeros(160, dtype=np.float32), 16000)
    assert len(state.requests) == MAX_FAILURES_WITHOUT_SUCCESS


@pytest.fixture
def server(tmp_path: Path) -> TestClient:
    root = tmp_path / "src"
    path = clip(root / "spk" / "a.wav")
    path.with_suffix(".txt").write_text(LINE, encoding="utf-8")
    return TestClient(
        create_app(
            open_without_token=True,
            cache_dir=str(tmp_path / "cache"),
            source_root=str(root),
            export_root=str(tmp_path / "out"),
        )
    )


SCAN = {"folder": "", "target_profile": {"modality": "speech", "target_category": "voice"}, "speech": {"max_cer": 0.1}}


def test_the_server_measures_cer_when_the_url_is_set(
    echo: tuple[_Echo, str], server: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, url = echo
    assert server.get("/detectors").json()["stt"] is False
    refused = server.post("/scan/folder", json=SCAN)
    assert refused.status_code == 400, refused.text
    assert not state.requests

    monkeypatch.setenv("ARGUS_CURATOR_STT_URL", url)
    assert server.get("/detectors").json()["stt"] is True
    body = server.post("/scan/folder", json=SCAN).json()
    (row,) = body["clips"]
    assert (row["cer"], row["stt_transcript"], row["passed"]) == (0.0, LINE, True)
    assert len(state.requests) == 1


def test_a_malformed_url_is_refused_without_echoing_it(server: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_STT_URL", "ftp://user:hunter2@echo")
    resp = server.post("/scan/folder", json=SCAN)
    assert resp.status_code == 400 and "ARGUS_CURATOR_STT_URL" in resp.text
    assert "hunter2" not in resp.text
