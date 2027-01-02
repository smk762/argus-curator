"""ADR 0014: every route that isn't a read needs ``ARGUS_CURATOR_API_TOKEN`` unless the server binds loopback.

The routes are read from the app, not listed here, so a write route added later is covered without being named.
Callers' side: the lens hand-off and the puppet client send their peer's token (cortex ``peers.peer_auth_headers``).
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

import argus_cortex.net as cortex_net
import httpx
import pytest
from argus_cortex import peers
from argus_cortex.server import DEFAULT_BIND, READ_METHODS
from PIL import Image
from structlog.testing import capture_logs

from argus_curator import bodypose, declared, export

pytest.importorskip("fastapi")
from fastapi.routing import APIRoute  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.routing import Mount, Route, WebSocketRoute  # noqa: E402

from argus_curator.server import create_app  # noqa: E402
from argus_curator.server.app import API_TOKEN_ENV  # noqa: E402

TOKEN = "made-up-curator-token"  # noqa: S105 - a test value, not a credential


def _app(tmp_path: Path, **kwargs: object):
    return create_app(cache_dir=str(tmp_path / "cache"), source_root=str(tmp_path), **kwargs)


def _write_routes(app) -> list[tuple[str, str]]:
    """Every (method, path) the app serves that isn't a read, path parameters filled with a made-up id.

    Plain ``Route`` objects count (``/health`` is one). A mount, a websocket, or any other route that has a
    path and is not one of those is a failure: skipping it would hide a write endpoint from the token checks.
    """
    out = []
    for route in app.routes:
        path = getattr(route, "path", None)
        if isinstance(route, Mount):
            raise AssertionError(f"mounted app {path} is not classified as a read or a write")
        if isinstance(route, WebSocketRoute):
            raise AssertionError(f"websocket route {path} is not classified as a read or a write")
        if isinstance(route, (APIRoute, Route)):
            if route.methods is None:
                raise AssertionError(f"unclassified route {type(route).__name__} {path}")
            filled = re.sub(r"\{[^}]+\}", "no-such-id", route.path)
            out += [(method, filled) for method in sorted(route.methods - READ_METHODS)]
            continue
        if path:
            raise AssertionError(f"unclassified route {type(route).__name__} {path}")
    return out


def test_a_raw_asgi_route_with_no_methods_fails_classification_cleanly() -> None:
    """Starlette leaves ``methods`` unset on a raw ASGI ``Route``; that must fail the check, not crash it."""

    class _Raw:
        async def __call__(self, scope: object, receive: object, send: object) -> None:
            return None

    class _App:
        routes = [Route("/raw-asgi", _Raw())]

    with pytest.raises(AssertionError, match="unclassified route Route /raw-asgi"):
        _write_routes(_App())


def test_the_app_has_the_write_routes_the_adr_names(tmp_path: Path) -> None:
    app = _app(tmp_path)
    routes = _write_routes(app)
    for expected in [
        ("POST", "/scan/folder"),
        ("POST", "/scan/no-such-id/delete"),
        ("DELETE", "/scan/no-such-id"),
        ("POST", "/upload"),
        ("POST", "/export"),
        ("POST", "/export/stream"),
        ("POST", "/scans/purge"),
    ]:
        assert expected in routes
    # The filled paths above match _write_routes. The registered templates are these.
    templates = {
        (method, route.path)
        for route in app.routes
        if isinstance(route, (APIRoute, Route))
        for method in route.methods - READ_METHODS
    }
    assert ("POST", "/scan/{scan_id}/delete") in templates
    assert ("DELETE", "/scan/{scan_id}") in templates


def test_every_write_route_is_closed_without_a_token_off_loopback(tmp_path: Path) -> None:
    app = _app(tmp_path)  # open_without_token defaults to False: an embedder is closed
    with TestClient(app) as client:
        for method, path in _write_routes(app):
            resp = client.request(method, path)
            assert resp.status_code == 503, (method, path, resp.status_code)
            assert API_TOKEN_ENV in resp.text
        assert client.get("/health").json()["api_token_required"] is True


@pytest.mark.parametrize("open_without_token", [False, True])
def test_every_write_route_needs_the_token_once_it_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, open_without_token: bool
) -> None:
    """Set, the token is required on loopback too: that is how a server behind a same-host proxy closes."""
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    app = _app(tmp_path, open_without_token=open_without_token)
    with TestClient(app) as client:
        assert client.get("/health").json()["api_token_required"] is True
        for method, path in _write_routes(app):
            missing = client.request(method, path)
            wrong = client.request(method, path, headers={"Authorization": "Bearer not-the-token"})
            assert missing.status_code == wrong.status_code == 401, (method, path)
            assert TOKEN not in missing.text + wrong.text
            right = client.request(method, path, headers={"Authorization": f"Bearer {TOKEN}"})
            assert right.status_code not in (401, 503), (method, path, right.status_code)


IMAGE_READS = [("/image", {"path": "p.png"}), ("/thumb", {"path": "p.png"})]


def _image_app(tmp_path: Path, **kwargs: object):
    Image.new("RGB", (64, 64), (10, 20, 30)).save(tmp_path / "p.png")
    return _app(tmp_path, **kwargs)


def test_image_reads_are_closed_without_a_token_off_loopback(tmp_path: Path) -> None:
    """ADR 0017: a source image or its thumbnail is not served to whoever reaches the port."""
    with TestClient(_image_app(tmp_path)) as client:
        for path, params in IMAGE_READS:
            resp = client.get(path, params=params)
            assert resp.status_code == 503, (path, resp.status_code)
            assert API_TOKEN_ENV in resp.text


@pytest.mark.parametrize("open_without_token", [False, True])
def test_image_reads_need_the_token_once_it_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, open_without_token: bool
) -> None:
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    with TestClient(_image_app(tmp_path, open_without_token=open_without_token)) as client:
        for path, params in IMAGE_READS:
            missing = client.get(path, params=params)
            wrong = client.get(path, params=params, headers={"Authorization": "Bearer not-the-token"})
            assert missing.status_code == wrong.status_code == 401, path
            assert not missing.headers["content-type"].startswith("image/")
            right = client.get(path, params=params, headers={"Authorization": f"Bearer {TOKEN}"})
            assert right.status_code == 200, (path, right.text)
            assert right.headers["content-type"].startswith("image/")


def test_a_loopback_app_with_no_token_serves_images(tmp_path: Path) -> None:
    with TestClient(_image_app(tmp_path, open_without_token=True)) as client:
        for path, params in IMAGE_READS:
            assert client.get(path, params=params).status_code == 200, path


def test_other_reads_need_no_token(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        for path in ("/health", "/scans", "/detectors", "/guard/policies"):
            assert client.get(path).status_code == 200, path
        assert client.get("/scan/no-such-id").status_code == 404


def test_a_token_passes_a_real_write(tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    app = create_app(cache_dir=str(tmp_path / "cache"), source_root=str(dataset))
    with TestClient(app) as client:
        body = {"folder": str(dataset)}
        assert client.post("/scan/folder", json=body).status_code == 401
        resp = client.post("/scan/folder", json=body, headers={"Authorization": f"Bearer {TOKEN}"})
        assert resp.status_code == 200, resp.text


def test_a_loopback_app_with_no_token_is_open(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path, open_without_token=True)) as client:
        assert client.get("/health").json()["api_token_required"] is False
        assert client.post("/scan/no-such-id/cancel").status_code == 404


def test_api_token_env_matches_cortex_peer_token_and_has_no_legacy_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR 0014: curator's accepted variable is cortex's peer_token_env('curator'), with no legacy alias."""
    assert API_TOKEN_ENV == declared.API_TOKEN.name == peers.peer_token_env("curator") == "ARGUS_CURATOR_API_TOKEN"
    assert declared.API_TOKEN.aliases == ()
    monkeypatch.delenv(API_TOKEN_ENV, raising=False)
    monkeypatch.setenv("CURATOR_API_TOKEN", TOKEN)
    assert peers.peer_token("curator") is None
    with TestClient(_app(tmp_path)) as client:
        assert client.post("/scan/no-such-id/cancel", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 503
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    assert peers.peer_token("curator") == TOKEN
    with TestClient(_app(tmp_path)) as client:
        resp = client.post(
            "/scan/no-such-id/cancel", headers={"Authorization": f"Bearer {peers.peer_token('curator')}"}
        )
        assert resp.status_code == 404


# --- serve ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "status", "warned"),
    [("127.0.0.1", 404, False), ("localhost", 404, False), ("::1", 404, False), ("0.0.0.0", 503, True)],
)
def test_serve_opens_the_write_routes_without_a_token_only_on_loopback(
    monkeypatch: pytest.MonkeyPatch, host: str, status: int, warned: bool
) -> None:
    pytest.importorskip("typer")
    import uvicorn
    from typer.testing import CliRunner

    from argus_curator.cli import app as cli

    served: list[object] = []
    monkeypatch.setattr(uvicorn, "run", lambda app_, host, port: served.append(app_))
    result = CliRunner().invoke(cli, ["serve", "--host", host])
    assert result.exit_code == 0, result.output
    assert (API_TOKEN_ENV in result.output) is warned
    with TestClient(served[0]) as client:
        assert client.post("/scan/no-such-id/cancel").status_code == status


def test_serve_binds_cortexs_default_bind() -> None:
    pytest.importorskip("typer")
    import inspect

    from argus_curator.cli import serve

    assert inspect.signature(serve).parameters["host"].default.default == DEFAULT_BIND


# --- the tokens curator sends -------------------------------------------------------


def _lens(monkeypatch: pytest.MonkeyPatch, status: int = 200) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json={"ok": status == 200})

    monkeypatch.setattr(
        cortex_net,
        "fetch",
        functools.partial(
            cortex_net.fetch, resolve=lambda host, port: ["10.0.0.5"], transport=httpx.MockTransport(handler)
        ),
    )
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", "lens:8100")
    return seen


def _manifest(tmp_path: Path) -> Path:
    path = tmp_path / export.MANIFEST_NAME
    path.write_text('{"rel_path": "a.png"}\n')
    return path


@pytest.mark.parametrize("env", ["ARGUS_LENS_API_TOKEN", "LENS_API_TOKEN"])
def test_the_caption_hand_off_sends_lens_its_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: str) -> None:
    seen = _lens(monkeypatch)
    monkeypatch.setenv(env, "made-up-lens-token")
    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", "lens")
    assert export._post_manifest_to_lens(_manifest(tmp_path), "http://lens:8100/caption/manifest") is True
    (req,) = seen
    assert req.headers["authorization"] == "Bearer made-up-lens-token"


def test_the_suite_wide_lens_token_wins_over_lenss_old_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lens reads them in this order: sending the other one would be refused with 401."""
    seen = _lens(monkeypatch)
    monkeypatch.setenv("LENS_API_TOKEN", "made-up-stale-token")
    monkeypatch.setenv("ARGUS_LENS_API_TOKEN", "made-up-lens-token")
    assert export._post_manifest_to_lens(_manifest(tmp_path), "https://lens:8100/caption/manifest") is True
    assert seen[0].headers["authorization"] == "Bearer made-up-lens-token"


def test_the_caption_hand_off_keeps_the_token_off_plain_http_to_an_unlisted_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _lens(monkeypatch)
    monkeypatch.setenv("ARGUS_LENS_API_TOKEN", "made-up-lens-token")
    assert export._post_manifest_to_lens(_manifest(tmp_path), "http://lens:8100/caption/manifest") is True
    (req,) = seen
    assert "authorization" not in req.headers


def test_the_caption_hand_off_sends_no_header_without_a_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _lens(monkeypatch)
    assert export._post_manifest_to_lens(_manifest(tmp_path), "https://lens:8100/caption/manifest") is True
    assert "authorization" not in seen[0].headers


@pytest.mark.parametrize(
    ("status", "token", "cause"),
    [
        (401, "made-up-lens-token", "refused the token sent"),
        (401, None, "no token was sent"),
        (503, None, "no ARGUS_LENS_API_TOKEN of its own"),
        (500, None, "lens answered 500"),
    ],
)
def test_a_refused_hand_off_names_the_token_cause_and_never_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, token: str | None, cause: str
) -> None:
    _lens(monkeypatch, status)
    if token is not None:
        monkeypatch.setenv("ARGUS_LENS_API_TOKEN", token)
    else:
        monkeypatch.delenv("ARGUS_LENS_API_TOKEN", raising=False)
    with capture_logs() as logs:
        assert export._post_manifest_to_lens(_manifest(tmp_path), "https://lens:8100/caption/manifest") is False
    (event,) = [e for e in logs if e["event"] == "caption_handoff_failed"]
    assert cause in event["error"] and event["host"] == "lens"
    assert "made-up-lens-token" not in repr(logs) and "/caption/manifest" not in repr(logs)


def test_the_puppet_client_sends_puppets_token(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, str]] = []
    monkeypatch.setattr(bodypose, "request_json", lambda method, url, body, headers, *a: sent.append(headers) or {})
    monkeypatch.setenv("ARGUS_PUPPET_API_TOKEN", "made-up-puppet-token")
    bodypose.PuppetClient("http://127.0.0.1:8220", 5).stats(b"{}")
    assert sent[0]["Authorization"] == "Bearer made-up-puppet-token"
    assert sent[0]["X-Argus-Priority"] == bodypose.PRIORITY


def test_the_server_extra_rejects_python_multipart_before_the_upload_fix() -> None:
    """CVE-2024-53981 is fixed in 0.0.18. A lower floor on the upload extra would resolve a vulnerable parser."""
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'"python-multipart>=([0-9]+)\.([0-9]+)\.([0-9]+)"', text)
    assert match is not None
    assert tuple(int(part) for part in match.groups()) >= (0, 0, 18)
