"""Curator's declared settings (``argus_curator.declared``, cortex ADR-0010): the ``CURATOR_*`` names they replaced
still work, above all the ones that open or close a guard, and the defaults ``.env.example`` shows are the code's.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from argus_cortex.settings import Setting
from fastapi.testclient import TestClient

from argus_curator import bodypose, declared, erax, guard, guard_judge, nsfw, runtime, selection, stt, watermarks
from argus_curator.export import caption_url_problem
from argus_curator.server.app import create_app
from argus_curator.store import default_cache_dir


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache")))


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ("CURATOR_ALLOW_MOVE", "ARGUS_CURATOR_ALLOW_MOVE", "allow_move"),
        ("CURATOR_ALLOW_DELETE", "ARGUS_CURATOR_ALLOW_DELETE", "delete_any"),
        ("CURATOR_DEVMODE", "ARGUS_CURATOR_DEVMODE", "delete_any"),
    ],
)
def test_a_destructive_gate_reads_its_old_name_and_the_new_one_wins(
    old: str, new: str, field: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def opened() -> bool:
        return _client(tmp_path).get("/health").json()[field]

    assert opened() is False
    monkeypatch.setenv(old, "1")
    assert opened() is True
    monkeypatch.setenv(new, "0")  # closing it under the new name must not be undone by a stale old line
    assert opened() is False
    monkeypatch.delenv(new)
    monkeypatch.setenv(old, "enabled")  # a typo stops the start under either name
    with pytest.raises(ValueError, match=old):
        create_app(cache_dir=str(tmp_path / "cache"))


def test_trusted_hosts_and_cors_origins_read_their_old_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = {"Host": "ui.example.test"}
    assert _client(tmp_path).get("/health", headers=host).status_code == 403
    monkeypatch.setenv("CURATOR_TRUSTED_HOSTS", "ui.example.test, testserver")
    monkeypatch.setenv("CURATOR_CORS_ORIGINS", "https://studio.example.test")
    client = _client(tmp_path)
    assert client.get("/health", headers=host).status_code == 200
    reply = client.get("/health", headers={"Origin": "https://studio.example.test"})
    assert reply.headers["access-control-allow-origin"] == "https://studio.example.test"


def test_the_caption_allow_list_reads_its_old_name(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "http://lens.example.test:8100/caption/manifest"
    monkeypatch.setenv("CURATOR_CAPTION_ALLOWED_HOSTS", "lens.example.test")
    assert caption_url_problem(url) is None
    monkeypatch.setenv("ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS", "other.example.test")
    assert caption_url_problem(url) is not None


def test_the_upload_cap_reads_its_old_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CURATOR_MAX_UPLOAD_MB", "lots")
    with pytest.raises(ValueError, match="^CURATOR_MAX_UPLOAD_MB must be a positive number"):
        create_app(cache_dir=str(tmp_path / "cache"))


def test_the_roots_and_the_cache_read_their_old_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    monkeypatch.setenv("CURATOR_SOURCE_PATH", str(old))
    monkeypatch.setenv("CURATOR_EXPORT_PATH", str(old))
    health = _client(tmp_path).get("/health").json()
    assert health["source_root"] == health["export_root"] == str(old)
    monkeypatch.setenv("ARGUS_CURATOR_SCAN_ROOT", str(new))
    monkeypatch.setenv("ARGUS_CURATOR_EXPORT_ROOT", str(new))
    health = _client(tmp_path).get("/health").json()
    assert health["source_root"] == health["export_root"] == str(new)

    monkeypatch.delenv("ARGUS_CURATOR_CACHE_DIR")
    monkeypatch.setenv("CURATOR_CACHE_DIR", str(old))
    assert default_cache_dir() == old


def test_a_cache_dir_under_home_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    monkeypatch.setenv("ARGUS_CURATOR_CACHE_DIR", "~/scans")
    assert default_cache_dir() == tmp_path / "scans"


def test_the_under_18_rule_is_read_from_the_suite_file_and_still_refuses_a_typo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite_file = tmp_path / "suite.env"
    suite_file.write_text("ARGUS_CURATOR_MINOR_EXPOSED=overlap\n", encoding="utf-8")
    suite_file.chmod(0o600)
    monkeypatch.setenv("ARGUS_ENV_FILE", str(suite_file))
    assert selection.minor_exposed_mode() == "overlap"
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "frame")  # the environment wins
    assert selection.minor_exposed_mode() == "frame"
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "none")
    with pytest.raises(selection.MinorExposedConfigError):
        selection.minor_exposed_mode()


@pytest.mark.parametrize(
    ("setting", "used"),
    [
        (declared.NUDENET_TIMEOUT, nsfw.DEFAULT_TIMEOUT),
        (declared.NUDENET_WORKERS, nsfw.DEFAULT_WORKERS),
        (declared.ERAX_TIMEOUT, erax.DEFAULT_TIMEOUT),
        (declared.ERAX_WORKERS, erax.DEFAULT_WORKERS),
        (declared.WATERMARK_TIMEOUT, watermarks.DEFAULT_TIMEOUT),
        (declared.WATERMARK_WORKERS, watermarks.DEFAULT_WORKERS),
        (declared.SINGGUARD_TIMEOUT, guard.DEFAULT_TIMEOUT),
        (declared.SINGGUARD_WORKERS, guard.DEFAULT_WORKERS),
        (declared.GUARD_JUDGE_TIMEOUT, guard_judge.DEFAULT_TIMEOUT),
        (declared.PUPPET_TIMEOUT, bodypose.DEFAULT_TIMEOUT),
        (declared.PUPPET_WORKERS, bodypose.DEFAULT_WORKERS),
        (declared.PUPPET_MAX_SET, bodypose.DEFAULT_MAX_SET),
        (declared.PUPPET_MAX_JSON_BYTES, bodypose.DEFAULT_MAX_JSON_BYTES),
        (declared.STT_TIMEOUT, stt.DEFAULT_TIMEOUT),
        (declared.GPU_MEM_LIMIT_MB, runtime.DEFAULT_GPU_MEM_LIMIT_MB),
    ],
    ids=lambda value: value.name if isinstance(value, Setting) else "",
)
def test_a_declared_number_is_the_one_a_bad_value_falls_back_to(setting: Setting, used: float) -> None:
    assert float(setting.default or "") == used


def test_the_other_declared_defaults_match_the_code() -> None:
    assert declared.GUARD_JUDGE_MODEL.default == guard_judge.DEFAULT_MODEL
    assert declared.MINOR_EXPOSED.default == selection.DEFAULT_MINOR_EXPOSED
