"""argus-cortex 0.8's shared helpers: upload caps (``limits``) and the caption hand-off (``net``).

Nothing here touches the network: ``fetch`` and ``check_url`` get an injected resolver, and
``fetch`` an ``httpx.MockTransport``.
"""

from __future__ import annotations

import functools
from pathlib import Path

import argus_cortex.net as cortex_net
import httpx
import pytest
from structlog.testing import capture_logs

from argus_curator import export, scan_folder
from argus_curator.export import _post_manifest_to_lens, export_selection
from argus_curator.models import ExportRequest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from argus_curator.server import create_app  # noqa: E402

LENS = "http://lens:8100/caption"


def _png_bytes(pad: int = 0) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue() + b"\0" * pad


# --- uploads ------------------------------------------------------------------


@pytest.fixture
def capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, Path]:
    """A server with a 1 KiB upload cap and a tmp source root."""
    monkeypatch.setenv("ARGUS_CURATOR_MAX_UPLOAD_MB", str(1 / 1024))
    root = tmp_path / "mount"
    root.mkdir()
    return TestClient(
        create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root))
    ), root


def test_upload_under_the_cap_is_saved(capped: tuple[TestClient, Path]) -> None:
    client, root = capped
    resp = client.post("/upload", data={"folder": "in"}, files=[("files", ("a.png", _png_bytes(), "image/png"))])
    assert resp.status_code == 200
    assert resp.json()["saved"] == 1
    assert (root / "in" / "a.png").read_bytes() == _png_bytes()


def test_upload_over_the_cap_is_413_and_saves_nothing(capped: tuple[TestClient, Path]) -> None:
    client, root = capped
    resp = client.post(
        "/upload",
        data={"folder": "in"},
        files=[
            ("files", ("small.png", _png_bytes(), "image/png")),
            ("files", ("big.png", _png_bytes(pad=2048), "image/png")),
        ],
    )
    assert resp.status_code == 413
    assert "big.png" in resp.json()["detail"]
    assert not any((root / "in").iterdir())


def test_upload_refuses_chunked_body_and_unauthenticated_request_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from starlette.requests import Request as StarletteRequest

    monkeypatch.setenv("ARGUS_CURATOR_MAX_UPLOAD_MB", str(1 / 1024))
    monkeypatch.setenv("ARGUS_CURATOR_API_TOKEN", "secret-token")
    root = tmp_path / "mount"
    root.mkdir()
    app = create_app(cache_dir=str(tmp_path / "cache"), source_root=str(root))

    parsed = False
    real_form = StarletteRequest.form

    def spy_form(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        nonlocal parsed
        parsed = True
        return real_form(self, *args, **kwargs)

    monkeypatch.setattr(StarletteRequest, "form", spy_form)

    with TestClient(app) as client:
        # 1. Missing token is rejected with 401 before multipart parsing runs.
        resp = client.post(
            "/upload",
            data={"folder": "in"},
            files=[("files", ("a.png", _png_bytes(), "image/png"))],
        )
        assert resp.status_code == 401
        assert not parsed

        # 2. Chunked multipart (no Content-Length) is rejected with 411 before parsing.
        boundary = "----argusboundary"
        body = (
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="folder"\r\n\r\nin\r\n'
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="files"; filename="a.png"\r\n'
                "Content-Type: image/png\r\n\r\n"
            ).encode()
            + _png_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )

        def chunks():  # noqa: ANN202
            yield body

        resp = client.post(
            "/upload",
            content=chunks(),
            headers={
                "Authorization": "Bearer secret-token",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        assert resp.status_code == 411
        assert not parsed

        # 3. Declared Content-Length past the aggregate cap is rejected with 413 before parsing.
        resp = client.post(
            "/upload",
            content=b"x",
            headers={
                "Authorization": "Bearer secret-token",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(10 * 1024 * 1024),
            },
        )
        assert resp.status_code == 413
        assert not parsed


async def test_read_upload_stops_at_the_cap_when_the_size_is_unknown() -> None:
    """The guard itself, for an upload whose size the parser did not record."""
    from argus_cortex.limits import TooLarge, read_upload

    class Upload:
        size = None

        def __init__(self, data: bytes) -> None:
            self.data, self.read_total = data, 0

        async def read(self, n: int = -1) -> bytes:
            part = self.data[self.read_total : self.read_total + n]
            self.read_total += len(part)
            return part

    big = Upload(b"x" * 10_000)
    with pytest.raises(TooLarge):
        await read_upload(big, 1024)
    assert big.read_total <= 1025


def test_faces_multipart_over_the_upload_cap_is_413(capped: tuple[TestClient, Path], monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    client, _ = capped
    resp = client.post("/faces", files={"image": ("big.png", _png_bytes(pad=2048), "image/png")})
    assert resp.status_code == 413


def test_faces_multipart_without_a_content_length_is_refused_unparsed(
    capped: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    parsed: list[bool] = []
    monkeypatch.setattr("starlette.requests.Request.form", lambda *a, **k: parsed.append(True))
    client, _ = capped
    part = b'--x\r\nContent-Disposition: form-data; name="image"; filename="a.png"\r\n\r\n'
    body = part + _png_bytes(pad=2048) + b"\r\n--x--\r\n"

    def chunks():  # noqa: ANN202
        yield body  # a generator body goes chunked, with no Content-Length

    resp = client.post("/faces", content=chunks(), headers={"content-type": "multipart/form-data; boundary=x"})
    assert resp.status_code == 411 and not parsed


def test_upload_without_token_is_refused_unparsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unauthenticated /upload is refused before the multipart body is parsed or spooled."""
    monkeypatch.setenv("ARGUS_CURATOR_API_TOKEN", "secret-token")
    root = tmp_path / "mount"
    root.mkdir()
    parsed: list[bool] = []
    monkeypatch.setattr("starlette.requests.Request.form", lambda *a, **k: parsed.append(True))
    client = TestClient(create_app(cache_dir=str(tmp_path / "cache"), source_root=str(root)))
    resp = client.post("/upload", data={"folder": "in"}, files=[("files", ("a.png", _png_bytes(), "image/png"))])
    assert resp.status_code == 401 and not parsed


def test_upload_without_content_length_is_refused_unparsed(
    capped: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunked /upload without Content-Length is refused with 411 before request.form() runs."""
    parsed: list[bool] = []
    monkeypatch.setattr("starlette.requests.Request.form", lambda *a, **k: parsed.append(True))
    client, _ = capped
    part = b'--x\r\nContent-Disposition: form-data; name="files"; filename="a.png"\r\n\r\n'
    body = part + _png_bytes(pad=2048) + b"\r\n--x--\r\n"

    def chunks():  # noqa: ANN202
        yield body

    resp = client.post("/upload", content=chunks(), headers={"content-type": "multipart/form-data; boundary=x"})
    assert resp.status_code == 411 and not parsed


def test_upload_over_aggregate_cap_is_refused_unparsed(
    capped: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A /upload whose Content-Length exceeds the aggregate cap is refused with 413 before request.form() runs."""
    parsed: list[bool] = []
    monkeypatch.setattr("starlette.requests.Request.form", lambda *a, **k: parsed.append(True))
    client, _ = capped
    resp = client.post(
        "/upload",
        content=b"",
        headers={"content-type": "multipart/form-data; boundary=x", "content-length": str(10 * 1024 * 1024)},
    )
    assert resp.status_code == 413 and not parsed


@pytest.mark.parametrize("value", ["0", "-5", "lots", "inf", "nan"])
def test_a_bad_upload_cap_refuses_to_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_MAX_UPLOAD_MB", value)
    with pytest.raises(ValueError, match="ARGUS_CURATOR_MAX_UPLOAD_MB"):
        create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))


# --- the caption hand-off ------------------------------------------------------


def _lens(monkeypatch: pytest.MonkeyPatch, address: str = "10.0.0.5") -> list[httpx.Request]:
    """Point every fetch/check_url at *address* through a mock lens; returns the requests it got."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    def resolve(host: str, port: int) -> list[str]:
        return [address]

    monkeypatch.setattr(
        cortex_net,
        "fetch",
        functools.partial(cortex_net.fetch, resolve=resolve, transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr("argus_curator.server.app.check_url", functools.partial(cortex_net.check_url, resolve=resolve))
    return seen


def _manifest(tmp_path: Path) -> Path:
    path = tmp_path / export.MANIFEST_NAME
    path.write_text('{"rel_path": "a.png"}\n')
    return path


def test_caption_handoff_to_a_private_address_is_refused_without_an_allow_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _lens(monkeypatch)
    with capture_logs() as logs:
        assert _post_manifest_to_lens(_manifest(tmp_path), LENS) is False
    assert seen == []
    failed = [e for e in logs if e["event"] == "caption_handoff_failed"]
    assert failed and failed[0]["host"] == "lens" and "url" not in failed[0]


def test_caption_handoff_reaches_an_allow_listed_internal_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _lens(monkeypatch)
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", " other , lens:8100")
    assert _post_manifest_to_lens(_manifest(tmp_path), LENS) is True
    (req,) = seen
    assert req.method == "POST" and req.headers["host"] == "lens:8100"
    assert req.headers["content-type"].startswith("multipart/form-data; boundary=")
    body = req.content
    assert b'name="manifest"; filename="manifest.jsonl"' in body and b'{"rel_path": "a.png"}' in body


def test_caption_handoff_allow_list_entry_is_port_specific(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _lens(monkeypatch)
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", "lens:9999")
    assert _post_manifest_to_lens(_manifest(tmp_path), LENS) is False
    assert seen == []


def test_caption_handoff_logs_the_host_never_the_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _lens(monkeypatch)
    with capture_logs() as logs:
        assert _post_manifest_to_lens(_manifest(tmp_path), "http://user:hunter2@lens:8100/caption") is False
    assert "hunter2" not in repr(logs)
    assert [e["host"] for e in logs if e["event"] == "caption_handoff_failed"] == ["lens"]


def test_a_failed_caption_handoff_never_logs_the_url_its_error_quotes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_fetch(url: str, **_: object) -> None:
        raise httpx.ConnectError(f"could not reach {url}")

    monkeypatch.setattr(cortex_net, "fetch", failing_fetch)
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", "lens")
    with capture_logs() as logs:
        assert _post_manifest_to_lens(_manifest(tmp_path), "http://user:hunter2@lens:8100/caption?t=s3cret") is False
    assert "hunter2" not in repr(logs) and "s3cret" not in repr(logs)
    assert [e["host"] for e in logs if e["event"] == "caption_handoff_failed"] == ["lens"]


def test_caption_handoff_does_not_follow_a_redirect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(307, headers={"location": "http://lens:8100/elsewhere"})

    monkeypatch.setattr(
        cortex_net,
        "fetch",
        functools.partial(cortex_net.fetch, resolve=lambda h, p: ["10.0.0.5"], transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", "lens")
    assert _post_manifest_to_lens(_manifest(tmp_path), LENS) is False
    assert len(seen) == 1


def test_engine_export_reports_a_refused_handoff_as_not_captioned(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _lens(monkeypatch)
    summary = scan_folder(dataset)
    req = ExportRequest(scan_id=summary.scan_id, dest=str(tmp_path / "out"), min_score=0.0, caption_url=LENS)
    result = export_selection(summary, req)
    assert result.copied >= 1 and result.captioned is False


@pytest.fixture
def scanned(dataset: Path, tmp_path: Path) -> tuple[TestClient, Path, str]:
    exports = tmp_path / "exports"
    exports.mkdir()
    client = TestClient(
        create_app(
            open_without_token=True,
            cache_dir=str(tmp_path / "cache"),
            source_root=str(dataset),
            export_root=str(exports),
        )
    )
    resp = client.post(
        "/scan/folder",
        json={"folder": "", "target_profile": {"target_category": "identity"}, "faces": {"enabled": False}},
    )
    assert resp.status_code == 200
    return client, exports, resp.json()["scan_id"]


@pytest.mark.parametrize("route", ["/export", "/export/stream"])
def test_export_refuses_a_private_caption_url_up_front(
    scanned: tuple[TestClient, Path, str], monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    client, exports, scan_id = scanned
    seen = _lens(monkeypatch)
    resp = client.post(route, json={"scan_id": scan_id, "dest": "out", "min_score": 0.0, "caption_url": LENS})
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS" in detail and LENS not in detail
    assert not (exports / "out").exists() and seen == []


def test_export_hands_off_to_an_allow_listed_caption_url(
    scanned: tuple[TestClient, Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, exports, scan_id = scanned
    seen = _lens(monkeypatch)
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", "lens:8100")
    resp = client.post("/export", json={"scan_id": scan_id, "dest": "out", "min_score": 0.0, "caption_url": LENS})
    assert resp.status_code == 200
    assert resp.json()["captioned"] is True
    assert len(seen) == 1 and (exports / "out" / "manifest.jsonl").exists()


PUBLIC_LENS = "https://lens.example.com/caption"


@pytest.mark.parametrize(
    ("allowed", "url", "address"),
    [
        ("", PUBLIC_LENS, "93.184.215.14"),  # nothing configured: a public host is not enough
        ("lens:8100", PUBLIC_LENS, "93.184.215.14"),  # a public host that isn't the configured lens
        ("lens:8100", "http://nas:8100/caption", "192.168.200.20"),  # an unconfigured LAN host
        ("lens:8100", "http://lens:9000/caption", "10.0.0.5"),  # the lens host on another port
    ],
)
def test_export_refuses_a_caption_url_whose_host_is_not_configured(
    scanned: tuple[TestClient, Path, str], monkeypatch: pytest.MonkeyPatch, allowed: str, url: str, address: str
) -> None:
    client, exports, scan_id = scanned
    seen = _lens(monkeypatch, address=address)
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", allowed)
    resp = client.post("/export", json={"scan_id": scan_id, "dest": "out", "min_score": 0.0, "caption_url": url})
    assert resp.status_code == 400
    assert "ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS" in resp.json()["detail"] and url not in resp.json()["detail"]
    assert not (exports / "out").exists() and seen == []
    # The engine refuses it too, so the CLI and a direct caller can't send it either.
    assert _post_manifest_to_lens(_manifest(exports), url) is False and seen == []


def test_an_empty_caption_host_config_names_the_variable_to_set(
    scanned: tuple[TestClient, Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, scan_id = scanned
    _lens(monkeypatch)
    monkeypatch.delenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", raising=False)
    resp = client.post("/export", json={"scan_id": scan_id, "dest": "out", "min_score": 0.0, "caption_url": LENS})
    assert resp.status_code == 400
    assert "no caption host is configured: set ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS" in resp.json()["detail"]


def test_export_hands_off_to_a_configured_public_lens(
    scanned: tuple[TestClient, Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, scan_id = scanned
    seen = _lens(monkeypatch, address="93.184.215.14")
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", "lens.example.com")
    resp = client.post(
        "/export", json={"scan_id": scan_id, "dest": "out", "min_score": 0.0, "caption_url": PUBLIC_LENS}
    )
    assert resp.status_code == 200 and resp.json()["captioned"] is True
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("entry", "url", "ok"),
    [
        ("lens", "http://lens:8100/caption", True),
        ("LENS:8100", "http://lens:8100/caption", True),
        ("lens:80", "http://lens/caption", True),
        ("lens:443", "http://lens/caption", False),
        ("[::1]:8100", "http://[::1]:8100/caption", True),
        ("lens", "ftp://lens/caption", False),
    ],
)
def test_caption_host_entries(monkeypatch: pytest.MonkeyPatch, entry: str, url: str, ok: bool) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", entry)
    assert (export.caption_url_problem(url) is None) is ok
