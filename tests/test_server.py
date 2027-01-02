"""Server: route contract via FastAPI TestClient (skips if fastapi absent)."""

from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from argus_curator import export  # noqa: E402
from argus_curator.server import create_app  # noqa: E402


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """A rootless client — scan/export/upload must refuse on this one."""
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))
    return TestClient(app)


@pytest.fixture
def contained(dataset: Path, tmp_path: Path) -> tuple[TestClient, Path]:
    """A client with source root = the dataset and a writable export root."""
    exports = tmp_path / "exports"
    exports.mkdir()
    app = create_app(
        open_without_token=True,
        cache_dir=str(tmp_path / "cache"),
        source_root=str(dataset),
        export_root=str(exports),
    )
    return TestClient(app), exports


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "argus-curator"
    assert isinstance(body["faces"], bool)
    assert body["minor_exposed"] == "frame"


def test_health_reports_the_overlap_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "overlap")
    client = TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache")))
    assert client.get("/health").json()["minor_exposed"] == "overlap"


def test_unknown_minor_exposed_mode_refuses_to_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.selection import MinorExposedConfigError

    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "off")
    with pytest.raises(MinorExposedConfigError):
        create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))


def test_health_declares_manifest_version(client: TestClient) -> None:
    """Issue #11: clients must be able to ask, not sniff which fields turned up.

    The package version moves independently of the manifest contract, so it
    cannot stand in for it — assert each is reported under its own key.
    """
    from argus_curator.models import MANIFEST_VERSION

    body = client.get("/health").json()
    assert body["manifest_version"] == MANIFEST_VERSION
    assert body["manifest_version"].split(".")[0] == "2"
    assert body["version"]


def test_folders_browse(dataset: Path, tmp_path: Path) -> None:
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "c2"), source_root=str(dataset))
    client = TestClient(app)

    assert client.get("/health").json()["source_root"] == str(dataset.resolve())

    root = client.get("/folders").json()
    names = {f["name"] for f in root["folders"]}
    assert {"personA", "personB"} <= names
    assert root["parent"] is None

    person_a = next(f for f in root["folders"] if f["name"] == "personA")
    assert person_a["rel_path"] == "personA"
    assert person_a["image_count"] >= 2  # recursive across s1/s2
    assert person_a["subfolder_count"] == 2

    sub = client.get("/folders", params={"path": "personA"}).json()
    assert {f["name"] for f in sub["folders"]} == {"s1", "s2"}
    assert sub["parent"] == ""

    assert client.get("/folders", params={"path": "../../etc"}).status_code == 400


def test_folders_does_not_follow_a_symlink_out_of_the_root(tmp_path: Path) -> None:
    """A linked directory is not listed, and its real path and children are not disclosed."""
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    (root / "keep").mkdir(parents=True)
    outside.mkdir()
    (outside / "nested").mkdir()
    (outside / "secret.jpg").write_bytes(b"secret")
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "keep" / "out").symlink_to(outside, target_is_directory=True)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root)))
    listed = client.get("/folders")
    assert listed.status_code == 200
    names = {f["name"] for f in listed.json()["folders"]}
    assert names == {"keep"}
    assert str(outside.resolve()) not in listed.text
    sub = client.get("/folders", params={"path": "keep"})
    assert sub.status_code == 200
    assert sub.json()["folders"] == []
    assert "secret.jpg" not in sub.text and str(outside.resolve()) not in sub.text


def test_one_unreadable_folder_does_not_hide_its_siblings(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_iterdir = Path.iterdir

    def iterdir(self: Path) -> object:
        if self.name == "personB":
            raise PermissionError(13, "Permission denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "c2"), source_root=str(dataset)))
    resp = client.get("/folders")
    assert resp.status_code == 200
    names = {f["name"] for f in resp.json()["folders"]}
    assert "personA" in names and "personB" not in names


def test_a_stale_child_mount_does_not_hide_its_siblings(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    real_is_dir = Path.is_dir

    def is_dir(self: Path, *args: object, **kwargs: object) -> bool:
        # is_dir swallows ENOENT and the like, not ESTALE or EIO.
        if self.name == "personB":
            raise OSError(errno.ESTALE, "Stale file handle", str(self))
        return real_is_dir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "c2"), source_root=str(dataset)))
    resp = client.get("/folders")
    assert resp.status_code == 200
    names = {f["name"] for f in resp.json()["folders"]}
    assert "personA" in names and "personB" not in names


def test_folders_requires_source_root(client: TestClient) -> None:
    assert client.get("/folders").status_code == 400


def test_detectors_keys(client: TestClient) -> None:
    resp = client.get("/detectors")
    assert resp.status_code == 200
    assert set(resp.json()) == {
        "torch",
        "cuda",
        "clip",
        "insightface",
        "onnxruntime",
        "fairface",
        "mivolo",
        "bodies",
        "places365",
        "garments",
        "embeddings",
        "nudenet",
        "erax",
        "watermark",
        "singguard",
        "puppet",
        "stt",
        "singguard_policies",
        "singguard_thinking_modes",
        "singguard_thinking_default",
        "speech",
        "dnsmos",
        "speaker_model",
        "language_id_model",
        "silero_vad",
    }
    assert resp.json()["singguard_policies"] == []  # no SingGuard server configured
    assert resp.json()["singguard_thinking_modes"] == [] and resp.json()["singguard_thinking_default"] is None


def test_detectors_list_policies_when_singguard_is_configured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator import guard

    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_URL", "http://guard:9150")
    body = client.get("/detectors").json()
    assert body["singguard"] is True and body["singguard_policies"] == list(guard.POLICIES)
    assert body["singguard_thinking_modes"] == list(guard.THINKING_MODES)
    assert body["singguard_thinking_default"] == "cascade"
    assert client.get("/health").json()["guard_thinking"] is True


def test_detectors_list_only_the_modes_the_host_allows(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_URL", "http://guard:9150")
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_THINKING", "fast")
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_THINKING_ALLOWED", "fast,cascade")
    body = client.get("/detectors").json()
    assert body["singguard_thinking_modes"] == ["fast", "cascade"] and body["singguard_thinking_default"] == "fast"


def test_guard_policies_serve_builtin_text_and_singguard_default(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator import guard

    monkeypatch.delenv("ARGUS_CURATOR_SINGGUARD_URL", raising=False)
    monkeypatch.delenv(guard.POLICY_FILE_ENV, raising=False)
    assert client.get("/health").json()["guard_policy_text"] is True
    body = client.get("/guard/policies").json()
    assert body["singguard"] is False
    by_name = {p["name"]: p for p in body["policies"]}
    assert list(by_name) == list(guard.POLICIES)
    assert by_name["default"] == {
        "name": "default",
        "recorded": "default",
        "source": "singguard",
        "text": None,
        "error": None,
    }
    assert by_name["adult"]["source"] == "builtin" and by_name["adult"]["recorded"] == "adult"
    assert by_name["adult"]["text"] == guard.ADULT_POLICY
    assert by_name["adult-granular"]["text"] == guard.ADULT_GRANULAR_POLICY


def test_guard_policies_serve_the_operator_file(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from argus_curator import guard

    policy_file = tmp_path / "policy.txt"
    policy_file.write_text("### A. Minors\n", encoding="utf-8")
    monkeypatch.setenv(guard.POLICY_FILE_ENV, str(policy_file))
    default = client.get("/guard/policies").json()["policies"][0]
    assert default["source"] == "file" and default["text"] == "### A. Minors"
    assert default["recorded"] == guard.policy_name("### A. Minors")

    policy_file.write_text("  \n", encoding="utf-8")
    default = client.get("/guard/policies").json()["policies"][0]
    assert default["text"] is None and default["recorded"] is None
    assert guard.POLICY_FILE_ENV in default["error"] and str(tmp_path) not in default["error"]


def test_scan_refuses_an_unknown_guard_policy(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    resp = client.post("/scan/folder", json={"folder": "", "guard": {"policy": "anything-goes"}})
    assert resp.status_code == 422


def test_health_declares_prefilter(client: TestClient) -> None:
    assert client.get("/health").json()["prefilter"] is True


@pytest.mark.parametrize(
    ("prefilter", "faces", "needs"),
    [
        ({"drop_no_face": True}, {"enabled": False}, "faces.enabled"),
        ({"drop_no_age": True}, {"enabled": False}, "faces.enabled"),
        ({"drop_no_age": True}, {"enabled": True}, "faces.mivolo"),
        ({"drop_nsfw": True}, {"enabled": False}, "NudeNet"),
    ],
)
def test_scan_refuses_a_prefilter_its_face_checks_cannot_answer(
    contained: tuple[TestClient, Path], prefilter: dict, faces: dict, needs: str
) -> None:
    client, _exports = contained
    for endpoint in ("/scan/folder", "/scan/folder/stream"):
        resp = client.post(endpoint, json={"folder": "", "faces": faces, "prefilter": prefilter})
        assert resp.status_code == 400, endpoint
        assert needs in resp.json()["detail"], endpoint
    assert client.get("/scans").json()["active"] is None  # refused before the scan slot was taken


def test_scan_records_the_prefilter(contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    client, _exports = contained
    from argus_curator import nsfw as nsfw_mod

    # NudeNet "runs" but scores nothing: every image is unscored and kept.
    monkeypatch.setenv("ARGUS_CURATOR_NUDENET_URL", "http://nudenet:8080")
    monkeypatch.setattr(nsfw_mod, "check_images", lambda *a, **k: True)
    resp = client.post("/scan/folder", json={"folder": "", "prefilter": {"drop_nsfw": True}})
    assert resp.status_code == 200
    summary = resp.json()
    assert summary["prefilter_config"] == {
        "drop_nsfw": True,
        "drop_no_face": False,
        "drop_no_age": False,
        "drop_junk": False,
    }
    assert summary["passed"] == 3
    again = client.get(f"/scan/{summary['scan_id']}").json()
    assert again["prefilter_config"] == summary["prefilter_config"]


def test_prefiltered_images_are_never_kept_or_exported(contained: tuple[TestClient, Path], tmp_path: Path) -> None:
    """Even with include_rejected, a high score, or the image named in a selection."""
    from argus_curator.store import ScanStore

    client, exports = contained
    scan_id = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()["scan_id"]
    store = ScanStore(str(tmp_path / "cache"))
    summary = store.load(scan_id)
    by = {r.rel_path: r for r in summary.results}
    dropped, blurry = by["personA/s2/img.png"], by["personB/blurry.png"]
    dropped.passed, dropped.reject_reason, dropped.score = False, "prefilter:nsfw", 0.99
    blurry.score = 0.99
    store.save(summary)

    loose = {"min_score": 0.0, "include_rejected": True, "keep_similar": True}
    rows = {r["rel_path"]: r["keep_reason"] for r in client.post(f"/scan/{scan_id}/select", json=loose).json()["rows"]}
    assert rows["personA/s2/img.png"] == "prefilter:nsfw"
    assert rows["personB/blurry.png"].startswith("blur")  # include_rejected keeps no reject

    exp = client.post("/export", json={"scan_id": scan_id, "dest": "out", "mode": "copy", **loose}).json()
    assert "personA/s2/img.png" not in exp["selected_rel_paths"]
    assert "personA/s2/img.png" not in exp["exported_paths"]
    assert "personB/blurry.png" not in exp["exported_paths"]

    named = client.post(
        "/export",
        json={"scan_id": scan_id, "dest": "named", "selection": ["personA/s2/img.png", "personB/blurry.png"]},
    ).json()
    assert list(named["exported_paths"]) == []
    assert not (exports / "named" / "personA").exists()


def test_a_speech_target_profile_is_never_scored_as_an_image(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A speech profile scans clips (#186): the image scanner never sees it, and image checks are refused."""
    from argus_curator import scanner

    client, _ = contained
    monkeypatch.setattr(scanner, "scan_folder", lambda *a, **k: pytest.fail("a speech profile reached the image scan"))
    resp = client.post("/scan/folder", json={"folder": "", "target_profile": {"modality": "speech"}})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["target_profile"]["modality"] == "speech" and body["results"] == []  # the dataset holds no clips
    resp = client.post(
        "/scan/folder",
        json={"folder": "", "target_profile": {"modality": "speech"}, "faces": {"enabled": True}},
    )
    assert resp.status_code == 422
    assert "runs no image checks" in resp.text


def test_scan_then_paginate_then_export(contained: tuple[TestClient, Path]) -> None:
    client, exports = contained
    resp = client.post(
        "/scan/folder",
        json={
            "folder": "",  # scan the source root itself
            "target_profile": {"target_category": "identity"},
            "config": {"min_short_side": 512},
            "faces": {"enabled": False},
        },
    )
    assert resp.status_code == 200
    summary = resp.json()
    scan_id = summary["scan_id"]
    assert summary["total"] == 5

    # Pagination.
    page = client.get(f"/scan/{scan_id}", params={"offset": 0, "limit": 2}).json()
    assert page["returned"] == 2
    assert len(page["results"]) == 2

    # Thumb for a passing image.
    passing = next(r for r in summary["results"] if r["passed"])
    thumb = client.get("/thumb", params={"path": passing["rel_path"], "scan_id": scan_id})
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/webp"

    # Export to a destination relative to the export root.
    exp = client.post(
        "/export",
        json={"scan_id": scan_id, "dest": "out", "mode": "copy", "min_score": 0.0},
    )
    assert exp.status_code == 200
    assert exp.json()["copied"] >= 1
    assert (exports / "out" / "manifest.jsonl").exists()


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse ``event:``/``data:`` SSE frames into (event, payload) tuples."""
    import json

    events = []
    for frame in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_scan_stream_emits_progress_then_complete(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    resp = client.post(
        "/scan/folder/stream",
        json={"folder": "", "faces": {"enabled": False}},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    kinds = [k for k, _ in events]
    assert "progress" in kinds
    assert kinds[-1] == "complete"

    summary = events[-1][1]
    assert summary["total"] == 5
    # The completed scan is persisted and fetchable like a non-streamed one.
    assert client.get(f"/scan/{summary['scan_id']}").status_code == 200

    chunks = [payload for kind, payload in events if kind == "chunk"]
    assert chunks, "expected image batches before the scan finished"
    assert chunks[0]["results"]
    assert chunks[0]["scan_id"] == summary["scan_id"]
    listed = client.get("/scans").json()
    assert listed["active"] is None
    assert any(row["scan_id"] == summary["scan_id"] for row in listed["scans"])


def test_scan_refuses_while_one_is_running(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    gate = client.app.state.scan_gate
    gate.start("busy", "/data/images", ["guard"])
    try:
        refused = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}})
        assert refused.status_code == 409
        assert "already running" in refused.json()["detail"]
    finally:
        gate.finish("busy")


def test_export_stream_emits_progress_then_complete(contained: tuple[TestClient, Path]) -> None:
    client, exports = contained
    scan_id = client.post(
        "/scan/folder",
        json={"folder": "", "faces": {"enabled": False}},
    ).json()["scan_id"]

    dest = exports / "out"
    resp = client.post(
        "/export/stream",
        json={"scan_id": scan_id, "dest": "out", "mode": "copy", "min_score": 0.0},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    progress = [p for k, p in events if k == "progress"]
    assert progress, "expected at least one progress frame"
    assert all(p["phase"] == "transferring" for p in progress)
    total = progress[0]["total"]
    assert progress[-1]["done"] == total

    kind, result = events[-1]
    assert kind == "complete"
    assert result["copied"] >= 1
    assert result["copied"] + result["skipped"] == total
    assert (dest / "manifest.jsonl").exists()


def test_export_stream_unknown_scan_404(client: TestClient) -> None:
    resp = client.post(
        "/export/stream",
        json={"scan_id": "does-not-exist", "dest": "/tmp/unused"},
    )
    assert resp.status_code == 404


def test_unknown_scan_404(client: TestClient) -> None:
    assert client.get("/scan/does-not-exist").status_code == 404


def _seed_delete_scan(tmp_path: Path) -> tuple[Path, Path]:
    """A cached scan of two under-18 exposed images and one adult; returns (root, cache)."""
    from argus_curator.models import (
        FaceAttributes,
        FaceConfig,
        FaceDetection,
        ImageResult,
        ScanConfig,
        ScanSummary,
        TargetProfile,
    )
    from argus_curator.nsfw import to_result
    from argus_curator.store import ScanStore

    root = tmp_path / "mount"
    root.mkdir()
    minor = root / "minor.png"
    minor_b = root / "minor-b.png"
    adult = root / "adult.png"
    minor.write_bytes(_png_bytes())
    minor_b.write_bytes(_png_bytes())
    adult.write_bytes(_png_bytes())

    def row(name: str, years: float, label: str) -> ImageResult:
        return ImageResult(
            rel_path=name,
            abs_path=str(root / name),
            score=0.9,
            passed=True,
            faces=[
                FaceDetection(
                    bbox=[0, 0, 4, 4],
                    det_score=0.9,
                    primary=True,
                    attributes=FaceAttributes(age_years=years, age_source="mivolo"),
                )
            ],
            primary_face_attributes=FaceAttributes(age_years=years, age_source="mivolo"),
            nsfw=to_result([{"class": label, "score": 0.4, "box": [0, 0, 1, 1]}]),
        )

    cache = tmp_path / "cache"
    ScanStore(cache).save(
        ScanSummary(
            scan_id="scan",
            folder=str(root),
            target_profile=TargetProfile(),
            config=ScanConfig(),
            faces_config=FaceConfig(),
            total=3,
            passed=3,
            rejected=0,
            duplicates=0,
            similar_clusters=0,
            results=[
                row("minor.png", 16.0, "FEMALE_BREAST_EXPOSED"),
                row("minor-b.png", 15.0, "BUTTOCKS_EXPOSED"),
                row("adult.png", 30.0, "FEMALE_BREAST_EXPOSED"),
            ],
        )
    )
    return root, cache


def test_delete_removes_any_image_in_the_scan(tmp_path: Path) -> None:
    root, cache = _seed_delete_scan(tmp_path)
    minor, minor_b, adult = root / "minor.png", root / "minor-b.png", root / "adult.png"
    client = TestClient(
        create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root), allow_delete=True)
    )
    assert client.get("/health").json()["delete_any"] is True
    # All or nothing: one path outside the scan refuses the whole batch.
    refused = client.post("/scan/scan/delete", json={"rel_paths": ["minor.png", "stranger.png"]})
    assert refused.status_code == 404
    assert minor.exists() and minor_b.exists() and adult.exists()
    assert client.get("/scan/scan").json()["total"] == 3
    # An image that is not under-18 exposed can be deleted too.
    adult_gone = client.post("/scan/scan/delete", json={"rel_paths": ["adult.png"]})
    assert adult_gone.status_code == 200
    assert adult_gone.json() == {"rel_paths": ["adult.png"], "total": 2, "rel_path": "adult.png"}
    assert not adult.exists()
    after = client.get("/scan/scan").json()
    assert after["total"] == 2 and after["passed"] == 2 and after["rejected"] == 0
    assert "adult.png" not in {r["rel_path"] for r in after["results"]}
    deleted = client.post("/scan/scan/delete", json={"rel_paths": ["minor.png", "minor-b.png"]})
    assert deleted.status_code == 200
    assert deleted.json()["total"] == 0
    assert not minor.exists() and not minor_b.exists()
    gone = client.get("/image", params={"path": "minor.png", "scan_id": "scan"})
    assert gone.status_code == 404


def test_delete_of_a_symlink_row_keeps_the_file_it_points_to(tmp_path: Path) -> None:
    from PIL import Image

    from argus_curator.scanner import scan_folder
    from argus_curator.store import ScanStore

    root, cache = tmp_path / "set", tmp_path / "cache"
    (root / "sub").mkdir(parents=True)
    original, link, nested = root / "original.png", root / "link.png", root / "sub" / "link.png"
    Image.new("RGB", (64, 64), (200, 10, 10)).save(original)
    link.symlink_to("original.png")
    nested.symlink_to(Path("..") / "original.png")
    data = original.read_bytes()
    summary = scan_folder(root)
    ScanStore(str(cache)).save(summary)
    client = TestClient(
        create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root), allow_delete=True)
    )
    url = f"/scan/{summary.scan_id}/delete"

    resp = client.post(url, json={"rel_path": "link.png"})
    assert resp.status_code == 200 and resp.json()["total"] == 2
    assert not link.is_symlink() and original.read_bytes() == data

    # The file and a link to it in one batch: both entries go.
    both = client.post(url, json={"rel_paths": ["original.png", "sub/link.png"]})
    assert both.status_code == 200 and both.json()["total"] == 0
    assert not nested.is_symlink() and not original.exists()


def test_delete_without_the_gate_takes_only_under_18_exposed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARGUS_CURATOR_ALLOW_DELETE", raising=False)
    monkeypatch.delenv("ARGUS_CURATOR_DEVMODE", raising=False)
    root, cache = _seed_delete_scan(tmp_path)
    minor, adult = root / "minor.png", root / "adult.png"
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    assert client.get("/health").json()["delete_any"] is False
    # One adult image in the batch refuses the whole batch.
    refused = client.post("/scan/scan/delete", json={"rel_paths": ["minor.png", "adult.png"]})
    assert refused.status_code == 403
    assert "--allow-delete" in refused.json()["detail"]
    assert minor.exists() and adult.exists()
    # The under-18 exposed image is always deletable.
    ok = client.post("/scan/scan/delete", json={"rel_path": "minor.png"})
    assert ok.status_code == 200 and not minor.exists()


@pytest.mark.parametrize("env", ["ARGUS_CURATOR_ALLOW_DELETE", "ARGUS_CURATOR_DEVMODE"])
def test_delete_gate_opens_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: str) -> None:
    monkeypatch.delenv("ARGUS_CURATOR_ALLOW_DELETE", raising=False)
    monkeypatch.delenv("ARGUS_CURATOR_DEVMODE", raising=False)
    monkeypatch.setenv(env, "1")
    root, cache = _seed_delete_scan(tmp_path)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    assert client.get("/health").json()["delete_any"] is True
    resp = client.post("/scan/scan/delete", json={"rel_path": "adult.png"})
    assert resp.status_code == 200 and not (root / "adult.png").exists()


def test_delete_does_not_resurrect_rows_removed_while_it_ran(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator import scanner
    from argus_curator.store import ScanStore

    root, cache = _seed_delete_scan(tmp_path)
    client = TestClient(
        create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root), allow_delete=True)
    )
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == "adult.png":
            # Another request drops minor.png from the cache while this delete is in flight.
            store = ScanStore(cache)
            current = store.load("scan")
            assert current is not None
            scanner.drop_results(current, ["minor.png"])
            store.save(current)
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    resp = client.post("/scan/scan/delete", json={"rel_path": "adult.png"})
    assert resp.status_code == 200 and resp.json()["total"] == 1
    assert [r["rel_path"] for r in client.get("/scan/scan").json()["results"]] == ["minor-b.png"]


def test_image_block_holds_for_any_spelling_of_the_path(tmp_path: Path) -> None:
    root, cache = _seed_delete_scan(tmp_path)
    (root / "sub").mkdir()
    (root / "alias.png").symlink_to(root / "minor.png")
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    assert client.get("/image", params={"path": "adult.png", "scan_id": "scan"}).status_code == 200
    for params in (
        {"path": "minor.png", "scan_id": "scan"},
        {"path": "./minor.png", "scan_id": "scan"},
        {"path": "sub/../minor.png", "scan_id": "scan"},
        {"path": "alias.png", "scan_id": "scan"},
        {"path": "minor.png"},
        {"path": "./minor-b.png"},
    ):
        assert client.get("/image", params=params).status_code == 403, params


def test_image_block_fails_closed_on_a_scan_file_that_does_not_parse(tmp_path: Path) -> None:
    import json

    root, cache = _seed_delete_scan(tmp_path)
    scan_file = cache / "scan.json"
    data = json.loads(scan_file.read_text())
    data["total"] = "not a number"  # another schema version, or a hand edit
    scan_file.write_text(json.dumps(data))
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    # Every file it names stays blocked.
    assert client.get("/image", params={"path": "minor.png"}).status_code == 403
    assert client.get("/image", params={"path": "minor-b.png"}).status_code == 403


def test_image_block_fails_closed_on_a_scan_file_that_names_nothing_legibly(tmp_path: Path) -> None:
    root, cache = _seed_delete_scan(tmp_path)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    assert client.get("/image", params={"path": "adult.png"}).status_code == 200
    (cache / "truncated.json").write_text('{"scan_id": "truncated", "results": [{"rel_pa')
    # It could name any file, so none is served until it is fixed or deleted.
    assert client.get("/image", params={"path": "adult.png"}).status_code == 403
    (cache / "truncated.json").unlink()
    assert client.get("/image", params={"path": "adult.png"}).status_code == 200


def test_image_block_sees_a_re_save_within_one_mtime_tick(tmp_path: Path) -> None:
    import os

    from argus_curator.store import ScanStore

    root, cache = _seed_delete_scan(tmp_path)
    scan_file = cache / "scan.json"
    tick = 1_700_000_000 * 1_000_000_000  # a whole second, as a coarse filesystem stores it
    os.utime(scan_file, ns=(tick, tick))
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    assert client.get("/image", params={"path": "adult.png"}).status_code == 200

    store = ScanStore(cache)
    summary = store.load("scan")
    assert summary is not None
    row = next(r for r in summary.results if r.rel_path == "adult.png")
    row.primary_face_attributes.age_years = 10.0
    row.faces[0].attributes.age_years = 10.0
    store.save(summary)
    os.utime(scan_file, ns=(tick, tick))  # re-saved in the same tick

    assert client.get("/image", params={"path": "adult.png"}).status_code == 403


def test_image_block_sees_a_same_size_edit_whose_mtime_was_restored(tmp_path: Path) -> None:
    """An in-place rewrite keeps the inode, and utime puts the mtime back; ctime still moves."""
    import os

    root, cache = _seed_delete_scan(tmp_path)
    scan_file = cache / "scan.json"
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    assert client.get("/image", params={"path": "adult.png"}).status_code == 200

    before = scan_file.stat()
    raw = scan_file.read_bytes()
    edited = raw.replace(b"30.0", b"10.0", 1)
    assert edited != raw and len(edited) == len(raw)
    scan_file.write_bytes(edited)  # same inode
    os.utime(scan_file, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = scan_file.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (before.st_ino, before.st_size, before.st_mtime_ns)

    assert client.get("/image", params={"path": "adult.png"}).status_code == 403


def test_image_block_retries_a_scan_file_it_could_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient read error fails closed for that request and does not pin the version."""
    import os

    root, cache = _seed_delete_scan(tmp_path)
    scan_file = cache / "scan.json"
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    assert client.get("/image", params={"path": "adult.png"}).status_code == 200

    # A new version, so the next request has to read it. An explicit later mtime:
    # utime(None) stamps the coarse clock, which can repeat the time the file already has.
    st = scan_file.stat()
    os.utime(scan_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    real_read_text = Path.read_text

    def unreadable(self: Path, *args: object, **kwargs: object) -> str:
        if self == scan_file:
            raise OSError("stale handle")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)
    assert client.get("/image", params={"path": "adult.png"}).status_code == 403
    monkeypatch.undo()
    assert client.get("/image", params={"path": "adult.png"}).status_code == 200


def test_thumb_of_an_under_18_exposed_frame_is_blurred_by_the_server(tmp_path: Path) -> None:
    import io

    from PIL import Image, ImageStat

    root, cache = _seed_delete_scan(tmp_path)
    # A checkerboard: blurring it flattens the spread of pixel values.
    board = Image.new("L", (64, 64))
    board.putdata([255 if (x // 8 + y // 8) % 2 else 0 for y in range(64) for x in range(64)])
    for name in ("minor.png", "adult.png"):
        board.convert("RGB").save(root / name)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))

    def spread(params: dict[str, str]) -> float:
        resp = client.get("/thumb", params=params)
        assert resp.status_code == 200
        return ImageStat.Stat(Image.open(io.BytesIO(resp.content)).convert("L")).stddev[0]

    sharp = spread({"path": "adult.png", "scan_id": "scan"})
    assert sharp > 100
    assert spread({"path": "minor.png", "scan_id": "scan"}) < sharp / 4
    assert spread({"path": "./minor.png"}) < sharp / 4


def test_a_burst_of_thumb_requests_renders_a_few_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A page of tiles asks for every thumbnail at once, and each one decodes a whole source image."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from argus_curator.server import app as app_mod

    root, cache = _seed_delete_scan(tmp_path)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    lock, rendering, most = threading.Lock(), 0, 0
    real_open = app_mod.Image.open

    def slow_open(*args: object, **kwargs: object) -> object:
        nonlocal rendering, most
        with lock:
            rendering += 1
            most = max(most, rendering)
        time.sleep(0.1)
        with lock:
            rendering -= 1
        return real_open(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(app_mod.Image, "open", slow_open)
    with ThreadPoolExecutor(12) as pool:
        codes = list(pool.map(lambda _: client.get("/thumb", params={"path": "adult.png"}).status_code, range(12)))
    assert codes == [200] * 12
    assert 1 < most <= 4


def test_an_unchanged_thumb_is_not_rendered_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.server import app as app_mod

    root, cache = _seed_delete_scan(tmp_path)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))

    def thumb(path: str = "adult.png", tag: str = "") -> Any:
        return client.get("/thumb", params={"path": path}, headers={"If-None-Match": tag} if tag else {})

    first = thumb()
    tag = first.headers["etag"]
    assert first.headers["cache-control"] == "private, no-cache"
    with monkeypatch.context() as patch:
        patch.setattr(app_mod.Image, "open", lambda *_a, **_k: pytest.fail("decoded again"))
        again = thumb(tag=f'"other", W/{tag}')
    assert again.status_code == 304 and again.content == b"" and again.headers["etag"] == tag

    (root / "adult.png").write_bytes(_png_bytes() + b"\0")  # a changed file
    assert thumb(tag=tag).status_code == 200


def test_a_thumb_cached_before_its_image_was_withheld_is_sent_again_blurred(tmp_path: Path) -> None:
    root, cache = _seed_delete_scan(tmp_path)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root)))
    (saved,) = cache.glob("*.json")
    scan = saved.read_bytes()
    saved.unlink()
    tag = client.get("/thumb", params={"path": "minor.png"}).headers["etag"]
    saved.write_bytes(scan)
    resp = client.get("/thumb", params={"path": "minor.png"}, headers={"If-None-Match": tag})
    assert resp.status_code == 200 and resp.headers["etag"] != tag


@pytest.mark.parametrize("prefiltered", [False, True])
def test_image_and_thumb_withhold_an_under_18_frame_whose_nudity_check_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefiltered: bool
) -> None:
    """Padding a file past the nudity server's size limit must not get an under-18 frame served."""
    import io
    import random

    from PIL import Image, ImageStat

    from argus_curator import faces as faces_mod
    from argus_curator import nsfw as nsfw_mod
    from argus_curator.models import PersonDetection

    limit = 2 * 1024 * 1024
    ages = {"young.png": 9.0, "young-padded.png": 9.0, "adult-padded.png": 30.0}
    root = tmp_path / "mount"
    root.mkdir()
    noise = Image.frombytes("L", (600, 600), random.Random(0).randbytes(600 * 600)).resize((1200, 1200), 0)
    buf = io.BytesIO()
    noise.convert("RGB").save(buf, format="PNG")
    assert buf.tell() < limit
    for name in ages:
        (root / name).write_bytes(buf.getvalue() + (b"\0" * limit if "padded" in name else b""))

    class _SizeLimited:
        url = "http://nudenet:8080/infer"

        def check(self, data: bytes, filename: str = "image") -> object:
            if len(data) > limit:
                raise RuntimeError("413 Payload Too Large")
            return nsfw_mod.to_result([])

    def fake_faces(results, items, cfg, progress=None, on_done=None):  # noqa: ANN001, ANN202
        for i, r in enumerate(results):
            r.people = [PersonDetection(bbox=[0, 0, 9, 9], det_score=0.9, age_years=ages[r.rel_path])]
            on_done(r, i + 1, len(results))
        return faces_mod.DetectedFaces([], [], [])

    monkeypatch.setenv(nsfw_mod.URL_ENV, "http://nudenet:8080")
    monkeypatch.setattr(nsfw_mod, "client", lambda: _SizeLimited())
    monkeypatch.setattr(faces_mod, "detect_faces", fake_faces)
    client = TestClient(
        create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root)),
    )
    body = {
        "folder": "",
        "config": {"blur_threshold": 0.0, "cluster_distance": -1},
        "faces": {"enabled": True},
        # Drops every frame here (none has a face), after the nudity check.
        "prefilter": {"drop_no_face": prefiltered},
    }
    scan = client.post("/scan/folder", json=body)
    assert scan.status_code == 200, scan.text
    rows = {r["rel_path"]: r for r in scan.json()["results"]}
    assert {r["passed"] for r in rows.values()} == {not prefiltered}
    assert {name for name, r in rows.items() if r["nsfw"] is None} == {"young-padded.png", "adult-padded.png"}

    assert {name: client.get("/image", params={"path": name}).status_code for name in ages} == {
        "young.png": 200,
        "young-padded.png": 403,
        "adult-padded.png": 200,
    }

    def spread(name: str) -> float:
        resp = client.get("/thumb", params={"path": name})
        return ImageStat.Stat(Image.open(io.BytesIO(resp.content)).convert("L")).stddev[0]

    assert spread("young-padded.png") < spread("young.png") / 4


def _png_bytes() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def upload_setup(tmp_path: Path) -> tuple[TestClient, Path]:
    """A client with a tmp source root, plus that root's path."""
    root = tmp_path / "mount"
    root.mkdir()
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root))
    return TestClient(app), root


def test_upload_happy_path(upload_setup: tuple[TestClient, Path]) -> None:
    client, root = upload_setup
    resp = client.post(
        "/upload",
        data={"folder": "uploads/session-1"},
        files=[
            ("files", ("a.png", _png_bytes(), "image/png")),
            ("files", ("b.png", _png_bytes(), "image/png")),
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"folder": "uploads/session-1", "saved": 2, "skipped": [], "errors": []}
    assert (root / "uploads" / "session-1" / "a.png").is_file()
    assert (root / "uploads" / "session-1" / "b.png").is_file()


def test_upload_requires_source_root(client: TestClient) -> None:
    resp = client.post(
        "/upload",
        data={"folder": "uploads"},
        files=[("files", ("a.png", _png_bytes(), "image/png"))],
    )
    assert resp.status_code == 400


def test_upload_folder_traversal_blocked(upload_setup: tuple[TestClient, Path]) -> None:
    client, _root = upload_setup
    resp = client.post(
        "/upload",
        data={"folder": "../escape"},
        files=[("files", ("a.png", _png_bytes(), "image/png"))],
    )
    assert resp.status_code == 400


def test_upload_filename_sanitized_to_basename(upload_setup: tuple[TestClient, Path]) -> None:
    client, root = upload_setup
    resp = client.post(
        "/upload",
        data={"folder": "uploads"},
        files=[("files", ("../../sneaky.png", _png_bytes(), "image/png"))],
    )
    assert resp.status_code == 200
    assert resp.json()["saved"] == 1
    assert (root / "uploads" / "sneaky.png").is_file()
    assert not (root.parent / "sneaky.png").exists()


def test_upload_backslash_filename_sanitized_to_basename(upload_setup: tuple[TestClient, Path]) -> None:
    client, root = upload_setup
    resp = client.post(
        "/upload",
        data={"folder": "uploads"},
        files=[("files", ("..\\..\\sneaky.png", _png_bytes(), "image/png"))],
    )
    assert resp.status_code == 200
    assert resp.json()["saved"] == 1
    assert (root / "uploads" / "sneaky.png").is_file()
    assert not (root / "uploads" / "..\\..\\sneaky.png").exists()
    assert not (root.parent / "sneaky.png").exists()


def test_upload_skips_non_images(upload_setup: tuple[TestClient, Path]) -> None:
    client, root = upload_setup
    resp = client.post(
        "/upload",
        data={"folder": "uploads"},
        files=[
            ("files", ("notes.txt", b"not an image", "text/plain")),
            ("files", ("a.png", _png_bytes(), "image/png")),
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["saved"] == 1
    assert body["skipped"] == ["notes.txt"]
    assert not (root / "uploads" / "notes.txt").exists()


def test_upload_skips_existing_names(upload_setup: tuple[TestClient, Path]) -> None:
    client, root = upload_setup
    existing = root / "uploads"
    existing.mkdir()
    (existing / "a.png").write_bytes(b"original")

    resp = client.post(
        "/upload",
        data={"folder": "uploads"},
        files=[("files", ("a.png", _png_bytes(), "image/png"))],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["saved"] == 0
    assert body["skipped"] == ["a.png"]
    assert (existing / "a.png").read_bytes() == b"original"  # not overwritten


def test_upload_never_writes_through_a_dangling_symlink(upload_setup: tuple[TestClient, Path]) -> None:
    client, root = upload_setup
    outside = root.parent / "outside.png"
    (root / "uploads").mkdir()
    (root / "uploads" / "a.png").symlink_to(outside)

    resp = client.post("/upload", data={"folder": "uploads"}, files=[("files", ("a.png", _png_bytes(), "image/png"))])
    assert resp.status_code == 200
    assert resp.json()["skipped"] == ["a.png"]
    assert not outside.exists()


def test_upload_never_overwrites_a_file_saved_while_it_read(
    upload_setup: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator.server import app as app_mod

    client, root = upload_setup
    real_read_upload = app_mod.read_upload

    async def read_upload(item, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        # A concurrent upload of the same name lands after the existence check.
        (root / "uploads" / "a.png").write_bytes(b"first")
        return await real_read_upload(item, *args, **kwargs)

    monkeypatch.setattr(app_mod, "read_upload", read_upload)
    resp = client.post("/upload", data={"folder": "uploads"}, files=[("files", ("a.png", _png_bytes(), "image/png"))])
    assert resp.status_code == 200
    assert resp.json()["skipped"] == ["a.png"]
    assert (root / "uploads" / "a.png").read_bytes() == b"first"


def test_thumb_path_traversal_blocked(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    summary = client.post(
        "/scan/folder",
        json={"folder": "", "faces": {"enabled": False}},
    ).json()
    resp = client.get("/thumb", params={"path": "../../etc/passwd", "scan_id": summary["scan_id"]})
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Containment (issue #3): scan/export must not accept arbitrary paths
# ---------------------------------------------------------------------------


def test_scan_requires_source_root(client: TestClient) -> None:
    for endpoint in ("/scan/folder", "/scan/folder/stream"):
        resp = client.post(endpoint, json={"folder": "", "faces": {"enabled": False}})
        assert resp.status_code == 400, endpoint
        assert "no source root configured" in resp.json()["detail"]


def test_scan_folder_traversal_blocked(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    for folder in ("..", "../..", "/home", "/etc"):
        for endpoint in ("/scan/folder", "/scan/folder/stream"):
            resp = client.post(endpoint, json={"folder": folder, "faces": {"enabled": False}})
            assert resp.status_code == 400, (endpoint, folder)
            # Assert the containment message specifically: a bare 400 would also
            # be produced by the is_dir() check, so this entry would still pass
            # if the escape check were dropped or reordered after it.
            assert "escapes the mount root" in resp.json()["detail"], (endpoint, folder)


def test_scan_folder_backslash_is_refused(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    resp = client.post("/scan/folder", json={"folder": "personA\\s1", "faces": {"enabled": False}})
    assert resp.status_code == 400
    assert resp.json()["detail"] == "invalid path"


def test_scan_accepts_absolute_path_inside_root(contained: tuple[TestClient, Path], dataset: Path) -> None:
    """UIs may echo back /folders abs_path values — allowed iff inside the root."""
    client, _exports = contained
    resp = client.post("/scan/folder", json={"folder": str(dataset / "personA"), "faces": {"enabled": False}})
    assert resp.status_code == 200
    assert resp.json()["total"] == 3


def test_export_requires_export_root(dataset: Path, tmp_path: Path) -> None:
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(dataset))
    client = TestClient(app)
    scan_id = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()["scan_id"]
    for endpoint in ("/export", "/export/stream"):
        resp = client.post(endpoint, json={"scan_id": scan_id, "dest": "out", "min_score": 0.0})
        assert resp.status_code == 400, endpoint
        assert "no export root configured" in resp.json()["detail"]


def test_export_dest_traversal_blocked(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    scan_id = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()["scan_id"]
    for dest in ("../escape", "/home/steal"):
        for endpoint in ("/export", "/export/stream"):
            resp = client.post(endpoint, json={"scan_id": scan_id, "dest": dest, "min_score": 0.0})
            assert resp.status_code == 400, (endpoint, dest)
            assert "escapes the mount root" in resp.json()["detail"], (endpoint, dest)


def test_export_move_rejected_by_default(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    scan_id = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()["scan_id"]
    for endpoint in ("/export", "/export/stream"):
        resp = client.post(endpoint, json={"scan_id": scan_id, "dest": "out", "mode": "move", "min_score": 0.0})
        assert resp.status_code == 403, endpoint


def test_export_move_allowed_with_flag(dataset: Path, tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    app = create_app(
        open_without_token=True,
        cache_dir=str(tmp_path / "cache"),
        source_root=str(dataset),
        export_root=str(exports),
        allow_move=True,
    )
    client = TestClient(app)
    assert client.get("/health").json()["allow_move"] is True
    scan_id = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()["scan_id"]
    sources = sorted(p.relative_to(dataset).as_posix() for p in dataset.rglob("*") if p.is_file())
    resp = client.post("/export", json={"scan_id": scan_id, "dest": "out", "mode": "move", "min_score": 0.0})
    assert resp.status_code == 200
    body = resp.json()
    assert body["copied"] >= 1
    assert body["exported_paths"]
    for rel, exported in body["exported_paths"].items():
        assert (exports / "out" / exported).is_file()
        assert not (dataset / rel).exists()
    assert sources


def _move_client(dataset: Path, tmp_path: Path) -> tuple[TestClient, Path]:
    exports = tmp_path / "exports"
    exports.mkdir()
    app = create_app(
        open_without_token=True,
        cache_dir=str(tmp_path / "cache"),
        source_root=str(dataset),
        export_root=str(exports),
        allow_move=True,
    )
    return TestClient(app), exports


@pytest.mark.parametrize("endpoint", ["/export", "/export/stream"])
def test_move_export_drops_moved_rows_from_the_cached_scan(dataset: Path, tmp_path: Path, endpoint: str) -> None:
    client, exports = _move_client(dataset, tmp_path)
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    scan_id, before = scan["scan_id"], scan["total"]
    moved = "personA/s1/img.png"
    (dataset / moved).with_suffix(".txt").write_text("caption")
    resp = client.post(
        endpoint,
        json={
            "scan_id": scan_id,
            "selection": [moved],
            "dest": "out",
            "mode": "move",
            "carry_sidecars": True,
            "run_stats": {"kept": 1},
        },
    )
    assert resp.status_code == 200
    if endpoint == "/export":
        body = resp.json()
    else:
        complete = resp.text.split("event: complete\ndata: ", 1)[1].split("\n", 1)[0]
        body = json.loads(complete)
    assert body["exported_paths"] == {moved: moved}
    assert body["sidecars_carried"] == 1
    assert body["run_stats_path"] == str((exports / "out" / "run_stats.json").resolve())
    assert (exports / "out" / "personA" / "s1" / "img.txt").read_text() == "caption"

    after = client.get(f"/scan/{scan_id}").json()
    assert after["total"] == before - 1
    assert moved not in {r["rel_path"] for r in after["results"]}
    # The survivors still render.
    other = after["results"][0]["rel_path"]
    assert client.get("/thumb", params={"path": other, "scan_id": scan_id}).status_code == 200


@pytest.mark.parametrize("endpoint", ["/export", "/export/stream"])
def test_failed_move_export_still_drops_the_moved_rows(
    dataset: Path, tmp_path: Path, endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, exports = _move_client(dataset, tmp_path)
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    scan_id, before = scan["scan_id"], scan["total"]
    moved = "personA/s1/img.png"

    def disk_full(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(export, "write_report", disk_full)
    # The stream reports the failure in-band, /export as a 500.
    fail = TestClient(client.app, raise_server_exceptions=False)
    resp = fail.post(endpoint, json={"scan_id": scan_id, "selection": [moved], "dest": "out", "mode": "move"})
    if endpoint == "/export":
        assert resp.status_code == 500
    else:
        assert "event: error" in resp.text and "disk full" in resp.text
    assert "1 file(s) already left the source" in resp.text
    assert (exports / "out" / moved).is_file() and not (dataset / moved).exists()

    after = client.get(f"/scan/{scan_id}").json()
    assert after["total"] == before - 1
    assert moved not in {r["rel_path"] for r in after["results"]}


def test_move_export_does_not_bring_back_a_scan_deleted_meanwhile(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _exports = _move_client(dataset, tmp_path)
    scan_id = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()["scan_id"]
    real = export.write_report

    def delete_then_report(*args: object, **kwargs: object) -> None:
        assert client.delete(f"/scan/{scan_id}").status_code == 200
        real(*args, **kwargs)

    monkeypatch.setattr(export, "write_report", delete_then_report)
    selection = ["personA/s1/img.png"]
    resp = client.post("/export", json={"scan_id": scan_id, "selection": selection, "dest": "out", "mode": "move"})

    assert resp.status_code == 200
    assert client.get(f"/scan/{scan_id}").status_code == 404


def test_copy_export_keeps_the_cached_scan(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    resp = client.post("/export", json={"scan_id": scan["scan_id"], "dest": "out", "min_score": 0.0})
    assert resp.status_code == 200 and resp.json()["copied"] >= 1
    assert client.get(f"/scan/{scan['scan_id']}").json()["total"] == scan["total"]


def test_move_export_refused_while_that_scan_runs(dataset: Path, tmp_path: Path) -> None:
    client, exports = _move_client(dataset, tmp_path)
    scan_id = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()["scan_id"]
    gate = client.app.state.scan_gate
    gate.start(scan_id, str(dataset), ["guard"])
    try:
        refused = client.post("/export", json={"scan_id": scan_id, "dest": "out", "mode": "move", "min_score": 0.0})
        assert refused.status_code == 409
        assert not (exports / "out").exists()
        # A copy does not change the scan, so it is not refused.
        copied = client.post("/export", json={"scan_id": scan_id, "dest": "out", "min_score": 0.0})
        assert copied.status_code == 200
    finally:
        gate.finish(scan_id)


def test_export_run_stats_over_the_cap_is_422(contained: tuple[TestClient, Path]) -> None:
    from argus_curator.models import RUN_STATS_MAX_BYTES

    client, exports = contained
    scan_id = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()["scan_id"]
    resp = client.post(
        "/export", json={"scan_id": scan_id, "dest": "out", "run_stats": {"blob": "x" * RUN_STATS_MAX_BYTES}}
    )
    assert resp.status_code == 422
    assert not (exports / "out").exists()


def test_health_declares_export_sidecars(client: TestClient) -> None:
    assert client.get("/health").json()["export_sidecars"] is True


def test_health_reports_roots_and_move_gate(contained: tuple[TestClient, Path]) -> None:
    client, exports = contained
    body = client.get("/health").json()
    assert body["export_root"] == str(exports.resolve())
    assert body["allow_move"] is False


# ---------------------------------------------------------------------------
# CORS (issue #3): no wildcard-with-credentials reflection
# ---------------------------------------------------------------------------


def test_cors_defaults_to_localhost_not_wildcard(tmp_path: Path) -> None:
    client = TestClient(create_app(open_without_token=True, cors=True, cache_dir=str(tmp_path / "cache")))
    ok = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    evil = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers


def test_cors_explicit_origins(tmp_path: Path) -> None:
    client = TestClient(
        create_app(
            open_without_token=True, cors_origins=["https://demo.argus.example"], cache_dir=str(tmp_path / "cache")
        )
    )
    ok = client.get("/health", headers={"Origin": "https://demo.argus.example"})
    assert ok.headers.get("access-control-allow-origin") == "https://demo.argus.example"
    other = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert "access-control-allow-origin" not in other.headers


def test_cors_wildcard_is_credentialless(tmp_path: Path) -> None:
    client = TestClient(create_app(open_without_token=True, cors_allow_any=True, cache_dir=str(tmp_path / "cache")))
    resp = client.get("/health", headers={"Origin": "https://anywhere.example"})
    assert resp.headers.get("access-control-allow-origin") == "*"
    assert "access-control-allow-credentials" not in resp.headers


@pytest.mark.parametrize("via", ["arg", "env"])
def test_cors_explicit_star_never_reflects_with_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, via: str
) -> None:
    """A "*" in the allow-list must degrade to the credential-less wildcard.

    Taken literally with allow_credentials=True, Starlette reflects whatever
    Origin it is sent — the exact hole the allow-list exists to close.
    """
    if via == "env":
        monkeypatch.setenv("ARGUS_CURATOR_CORS_ORIGINS", "*")
        app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))
    else:
        app = create_app(open_without_token=True, cors_origins=["*"], cache_dir=str(tmp_path / "cache"))
    resp = TestClient(app).get("/health", headers={"Origin": "https://evil.example"})
    assert resp.headers.get("access-control-allow-origin") != "https://evil.example"
    assert resp.headers.get("access-control-allow-origin") == "*"
    assert "access-control-allow-credentials" not in resp.headers


def test_cors_origins_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ARGUS_CURATOR_CORS_ORIGINS is the deployment knob — cover its parsing."""
    monkeypatch.setenv("ARGUS_CURATOR_CORS_ORIGINS", " https://a.example , https://b.example ")
    client = TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache")))
    for origin in ("https://a.example", "https://b.example"):
        resp = client.get("/health", headers={"Origin": origin})
        assert resp.headers.get("access-control-allow-origin") == origin
    evil = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers


# ---------------------------------------------------------------------------
# A cached scan is data, not config: its folder must be re-checked (issue #3
# follow-up). The CLI and pre-containment builds both write to the same store.
# ---------------------------------------------------------------------------


@pytest.fixture
def outside_scan(dataset: Path, tmp_path: Path) -> tuple[TestClient, str, Path]:
    """A client rooted at `dataset`, plus a cached scan of a dir outside it."""
    from argus_curator import scanner
    from argus_curator.store import ScanStore

    outside = tmp_path / "outside"
    outside.mkdir()
    _noise_image_file(outside / "private.png")

    cache = tmp_path / "cache"
    summary = scanner.scan_folder(outside)
    ScanStore(str(cache)).save(summary)

    exports = tmp_path / "exports"
    exports.mkdir()
    app = create_app(open_without_token=True, cache_dir=str(cache), source_root=str(dataset), export_root=str(exports))
    return TestClient(app), summary.scan_id, outside


def _noise_image_file(path: Path) -> None:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(9)
    Image.fromarray(rng.integers(0, 255, size=(768, 768, 3), dtype=np.uint8), "RGB").save(path)


def test_thumb_rejects_scan_outside_source_root(outside_scan: tuple[TestClient, str, Path]) -> None:
    client, scan_id, _outside = outside_scan
    resp = client.get("/thumb", params={"path": "private.png", "scan_id": scan_id})
    assert resp.status_code == 400
    assert "outside the source root" in resp.json()["detail"]


def test_export_rejects_scan_outside_source_root(outside_scan: tuple[TestClient, str, Path]) -> None:
    client, scan_id, _outside = outside_scan
    for endpoint in ("/export", "/export/stream"):
        resp = client.post(endpoint, json={"scan_id": scan_id, "dest": "out", "min_score": 0.0})
        assert resp.status_code == 400, endpoint
        assert "outside the source root" in resp.json()["detail"], endpoint


def test_thumb_still_serves_scan_inside_source_root(contained: tuple[TestClient, Path]) -> None:
    """Positive control: the legitimate scan_id path keeps working."""
    client, _exports = contained
    summary = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    rel = summary["results"][0]["rel_path"]
    resp = client.get("/thumb", params={"path": rel, "scan_id": summary["scan_id"]})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/webp"


def test_malformed_path_is_400_not_500(contained: tuple[TestClient, Path]) -> None:
    """A NUL byte makes resolve() raise ValueError — a client error, not a 500."""
    client, _exports = contained
    resp = client.post("/scan/folder", json={"folder": "a\x00b", "faces": {"enabled": False}})
    assert resp.status_code == 400
    assert "invalid path" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Cross-site writes: CORS is not a write boundary. /upload takes multipart —
# a safelisted content type — so a browser sends it with no preflight.
# ---------------------------------------------------------------------------


def _upload(client: TestClient, **kwargs: object) -> object:
    return client.post(
        "/upload",
        data={"folder": "uploads"},
        files=[("files", ("evil.png", _png_bytes(), "image/png"))],
        **kwargs,  # type: ignore[arg-type]
    )


def test_upload_from_evil_origin_is_refused(upload_setup: tuple[TestClient, Path]) -> None:
    """The CSRF repro: a page on evil.example driving /upload with no preflight."""
    client, root = upload_setup
    resp = _upload(client, headers={"Origin": "https://evil.example"})
    assert resp.status_code == 403  # type: ignore[attr-defined]
    assert "cross-site" in resp.json()["detail"]  # type: ignore[attr-defined]
    # The point of the gate: nothing was written.
    assert not (root / "uploads" / "evil.png").exists()


def test_upload_without_origin_still_works(upload_setup: tuple[TestClient, Path]) -> None:
    """Non-browser clients (curl, the CLI) send no Origin and must be unaffected."""
    client, root = upload_setup
    resp = _upload(client)
    assert resp.status_code == 200  # type: ignore[attr-defined]
    assert (root / "uploads" / "evil.png").is_file()


def test_upload_from_allowlisted_origin_works(tmp_path: Path) -> None:
    root = tmp_path / "mount"
    root.mkdir()
    app = create_app(
        open_without_token=True,
        cache_dir=str(tmp_path / "cache"),
        source_root=str(root),
        cors_origins=["https://studio.example"],
    )
    client = TestClient(app)
    resp = _upload(client, headers={"Origin": "https://studio.example"})
    assert resp.status_code == 200  # type: ignore[attr-defined]
    assert (root / "uploads" / "evil.png").is_file()


def test_upload_from_same_origin_by_dns_name_needs_a_trusted_host(tmp_path: Path) -> None:
    """Under DNS rebinding the attacker's name is both Origin and Host, so a bare name match is not enough."""
    root = tmp_path / "mount"
    root.mkdir()
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root))
    client = TestClient(app, base_url="http://rebind.example")
    resp = _upload(client, headers={"Origin": "http://rebind.example"})
    assert resp.status_code == 403  # type: ignore[attr-defined]
    assert "untrusted Host" in resp.json()["detail"]  # type: ignore[attr-defined]
    assert not (root / "uploads" / "evil.png").exists()


def test_a_rebound_host_cannot_read_scans_images_or_folders(dataset: Path, tmp_path: Path) -> None:
    """GET is not exempt from the Host check: a rebound name must not read the dataset."""
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(dataset))
    rebound = TestClient(app, base_url="http://rebind.example")
    for path in ("/health", "/folders", "/scans", "/image"):
        resp = rebound.get(path, params={"path": "personA/s1/img.png"} if path == "/image" else None)
        assert resp.status_code == 403, path
        assert resp.json()["detail"] == "untrusted Host"
    assert TestClient(app).get("/health").status_code == 200
    assert TestClient(app, base_url="http://127.1").get("/folders").status_code == 200
    named = create_app(
        open_without_token=True,
        cache_dir=str(tmp_path / "cache"),
        source_root=str(dataset),
        trusted_hosts=["rebind.example"],
    )
    assert TestClient(named, base_url="http://rebind.example").get("/health").status_code == 200


def test_a_rebound_host_is_refused_on_a_websocket(tmp_path: Path) -> None:
    """There is no websocket route yet; one added later is behind the Host check already."""
    import asyncio

    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))

    async def close(host: bytes) -> dict:
        sent: list[dict] = []

        async def receive() -> dict:
            return {"type": "websocket.connect"}

        async def send(message: dict) -> None:
            sent.append(message)

        scope = {"type": "websocket", "path": "/ws", "headers": [(b"host", host)], "query_string": b""}
        await app(scope, receive, send)
        (message,) = sent
        return message

    assert asyncio.run(close(b"rebind.example")) == {
        "type": "websocket.close",
        "code": 1008,
        "reason": "untrusted Host",
    }
    # Past the guard, the router closes it: no such route.
    assert asyncio.run(close(b"127.0.0.1")).get("reason") != "untrusted Host"


def test_a_host_with_userinfo_is_refused(tmp_path: Path) -> None:
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))
    assert TestClient(app).get("/health", headers={"Host": "rebind.example@localhost"}).status_code == 403


def test_upload_from_a_trusted_host_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A UI proxied onto this host by DNS name passes once ARGUS_CURATOR_TRUSTED_HOSTS names it."""
    root = tmp_path / "mount"
    root.mkdir()
    monkeypatch.setenv("ARGUS_CURATOR_TRUSTED_HOSTS", "morpheus, testserver")
    client = TestClient(
        create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root)),
        base_url="http://testserver",
    )
    resp = _upload(client, headers={"Origin": "http://testserver"})
    assert resp.status_code == 200  # type: ignore[attr-defined]
    assert (root / "uploads" / "evil.png").is_file()


def test_upload_from_same_origin_on_localhost_works(tmp_path: Path) -> None:
    """localhost and IP literals cannot be rebound, so same-host writes there need no entry."""
    root = tmp_path / "mount"
    root.mkdir()
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root))
    client = TestClient(app, base_url="http://localhost:8101")
    resp = _upload(client, headers={"Origin": "http://localhost:8101"})
    assert resp.status_code == 200  # type: ignore[attr-defined]
    assert (root / "uploads" / "evil.png").is_file()


def test_cors_any_does_not_grant_cross_site_writes(tmp_path: Path) -> None:
    """--cors-any is anonymous READ from anywhere, not a public upload target."""
    root = tmp_path / "mount"
    root.mkdir()
    app = create_app(
        open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root), cors_allow_any=True
    )
    client = TestClient(app)
    assert client.get("/health", headers={"Origin": "https://any.example"}).status_code == 200
    resp = _upload(client, headers={"Origin": "https://any.example"})
    assert resp.status_code == 403  # type: ignore[attr-defined]
    assert not (root / "uploads" / "evil.png").exists()


def test_cross_site_guard_covers_scan_and_export(contained: tuple[TestClient, Path]) -> None:
    """The guard is middleware, so every write route is covered, not just /upload."""
    client, _exports = contained
    evil = {"Origin": "https://evil.example"}
    for endpoint, body in (
        ("/scan/folder", {"folder": "", "faces": {"enabled": False}}),
        ("/scan/folder/stream", {"folder": "", "faces": {"enabled": False}}),
        ("/export", {"scan_id": "x", "dest": "out"}),
        ("/export/stream", {"scan_id": "x", "dest": "out"}),
        ("/scan/x/select", {}),
        ("/faces", {}),
    ):
        assert client.post(endpoint, json=body, headers=evil).status_code == 403, endpoint


def test_cross_site_read_is_unaffected(contained: tuple[TestClient, Path]) -> None:
    """Only state-changing methods are gated; GETs stay CORS's business."""
    client, _exports = contained
    assert client.get("/health", headers={"Origin": "https://evil.example"}).status_code == 200


def test_refused_write_still_carries_cors_headers(tmp_path: Path) -> None:
    """The guard must stay *inside* CORS, or the 403 is an opaque browser error.

    Registration order is the whole reason WriteGuard is added before
    CORSMiddleware. Assert the observable consequence, not the ordering: without
    the CORS headers the calling page cannot read the JSON detail explaining why
    its upload was refused. The guard now lives in argus-cortex, so this is the
    only thing pinning that contract from inside this repo.
    """
    root = tmp_path / "mount"
    root.mkdir()
    app = create_app(
        open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(root), cors_allow_any=True
    )
    resp = _upload(TestClient(app), headers={"Origin": "https://any.example"})
    assert resp.status_code == 403  # type: ignore[attr-defined]
    assert resp.headers.get("access-control-allow-origin") == "*"  # type: ignore[attr-defined]
    assert "cross-site" in resp.json()["detail"]  # type: ignore[attr-defined]


def test_wildcard_does_not_revoke_writes_from_a_named_origin(tmp_path: Path) -> None:
    """A "*" co-listed with a real origin must not collapse the whole allow-list.

    Naming an origin is the one documented way to grant it cross-site writes, so
    a stray "*" alongside it must degrade the *wildcard* to read-only without
    taking the named origin down with it.
    """
    root = tmp_path / "mount"
    root.mkdir()
    app = create_app(
        open_without_token=True,
        cache_dir=str(tmp_path / "cache"),
        source_root=str(root),
        cors_origins=["*", "https://studio.example"],
    )
    client = TestClient(app)
    # The wildcard still grants anonymous reads but no cross-site write...
    assert client.get("/health", headers={"Origin": "https://evil.example"}).status_code == 200
    assert _upload(client, headers={"Origin": "https://evil.example"}).status_code == 403  # type: ignore[attr-defined]
    assert not (root / "uploads" / "evil.png").exists()
    # ...while the origin the operator actually named keeps its writes.
    assert _upload(client, headers={"Origin": "https://studio.example"}).status_code == 200  # type: ignore[attr-defined]
    assert (root / "uploads" / "evil.png").is_file()


# ---------------------------------------------------------------------------
# ARGUS_CURATOR_ALLOW_MOVE is the only gate on the destructive transfer mode, and it
# is parsed by argus_cortex.server.env_flag. Every other move test passes
# allow_move= directly, so without these the env path — the one operators
# actually use — is never executed.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
        (" 1 ", True),  # surrounding whitespace is stripped (env_file / secret-file shapes)
        ("0", False),
        ("false", False),
        ("", False),
    ],
)
def test_allow_move_env_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_ALLOW_MOVE", value)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache")))
    assert client.get("/health").json()["allow_move"] is expected


def test_a_mistyped_allow_move_refuses_to_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A set but unrecognised value stops the server, naming the variable (argus-cortex 0.21's env_flag)."""
    monkeypatch.setenv("ARGUS_CURATOR_ALLOW_MOVE", "enabled")
    with pytest.raises(ValueError, match="ARGUS_CURATOR_ALLOW_MOVE"):
        create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))


def test_allow_move_env_defaults_off_when_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """create_app reads ARGUS_CURATOR_ALLOW_MOVE (env_flag). The test clears it, so a shell that set it cannot flip the result."""
    monkeypatch.delenv("ARGUS_CURATOR_ALLOW_MOVE", raising=False)
    client = TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache")))
    assert client.get("/health").json()["allow_move"] is False


def test_allow_move_argument_overrides_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit allow_move= wins; the env var is only the default."""
    monkeypatch.setenv("ARGUS_CURATOR_ALLOW_MOVE", "1")
    client = TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), allow_move=False))
    assert client.get("/health").json()["allow_move"] is False


def test_scan_refuses_models_it_does_not_have(contained: tuple[TestClient, Path]) -> None:
    """Fail before scoring the whole folder, and without naming server paths."""
    client, _exports = contained
    cases = (
        ("faces", "fairface", "FairFace", "ARGUS_CURATOR_FAIRFACE_MODEL"),
        ("faces", "mivolo", "MiVOLO", "ARGUS_CURATOR_MIVOLO_MODEL"),
        ("scenes", "enabled", "Places365", "ARGUS_CURATOR_PLACES365_MODEL"),
        ("garments", "enabled", "Fashionpedia", "ARGUS_CURATOR_GARMENTS_MODEL"),
    )
    for section, flag, name, env in cases:
        for endpoint in ("/scan/folder", "/scan/folder/stream"):
            resp = client.post(endpoint, json={"folder": "", section: {flag: True}})
            assert resp.status_code == 400, (endpoint, flag)
            detail = resp.json()["detail"]
            assert name in detail and env in detail
            assert "/" not in detail.split("(")[0]


def test_select_filters_without_writing_the_export_root(contained: tuple[TestClient, Path]) -> None:
    """A filter changes kept and keep_reason, and never touches the export root."""
    client, exports = contained
    before = sorted(p.name for p in exports.iterdir())
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    scan_id = scan["scan_id"]

    loose = client.post(
        f"/scan/{scan_id}/select",
        json={"min_score": 0.0, "include_rejected": True, "keep_similar": True},
    )
    assert loose.status_code == 200
    loose_body = loose.json()
    assert loose_body["total"] == scan["total"]
    rejected = {r["rel_path"] for r in scan["results"] if not r["passed"]}
    assert loose_body["kept"] == loose_body["total"] - len(rejected)
    assert {row["rel_path"] for row in loose_body["rows"] if row["keep_reason"]} == rejected
    assert {row["rel_path"] for row in loose_body["rows"]} == {r["rel_path"] for r in scan["results"]}

    tight = client.post(f"/scan/{scan_id}/select", json={"min_score": 0.99})
    assert tight.status_code == 200
    tight_body = tight.json()
    assert tight_body["kept"] < loose_body["kept"]
    assert any(row["keep_reason"] == "below-score" for row in tight_body["rows"])
    # kept (#299) is the selection flag readers use, and agrees with the count.
    for body in (loose_body, tight_body):
        assert all(row["kept"] == (row["keep_reason"] == "") for row in body["rows"])
        assert sum(row["kept"] for row in body["rows"]) == body["kept"]
    assert all(row["abs_path"] for row in tight_body["rows"])

    assert sorted(p.name for p in exports.iterdir()) == before
    assert client.post("/scan/missing/select", json={}).status_code == 404


def test_select_refuses_scan_outside_source_root(outside_scan: tuple[TestClient, str, Path]) -> None:
    client, scan_id, _outside = outside_scan
    resp = client.post(f"/scan/{scan_id}/select", json={"min_score": 0.0})
    assert resp.status_code == 400
    assert "outside the source root" in resp.json()["detail"]


def test_select_refuses_garment_floor_below_what_the_scan_recorded(contained: tuple[TestClient, Path]) -> None:
    client, exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    resp = client.post(
        f"/scan/{scan['scan_id']}/select",
        json={"garments": ["dress"], "min_garment_conf": 0.2},
    )
    assert resp.status_code == 400
    assert "rescan" in resp.json()["detail"]
    assert list(exports.iterdir()) == []


def test_select_refuses_moderation_filters_on_unchecked_scan(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    for body, needs in (
        ({"nsfw_threshold": 0.5}, "NudeNet"),
        ({"nsfw_label_thresholds": {"FEMALE_BREAST_EXPOSED": 0.5}}, "NudeNet"),
        ({"guard_unsafe": True}, "SingGuard"),
        ({"guard_rules": ["A"]}, "SingGuard"),
    ):
        resp = client.post(f"/scan/{scan['scan_id']}/select", json=body)
        assert resp.status_code == 400, body
        assert needs in resp.json()["detail"]


def test_select_validates_like_export(contained: tuple[TestClient, Path]) -> None:
    """ExportRequest's validators reject a bad select body as 422, not a 500."""
    client, _exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    for body in (
        {"min_age_years": 40, "max_age_years": 20},
        {"scenes": ["beech"]},
        {"nsfw_label_thresholds": {"FEMALE_BREAST_EXPOSED": 0.1}},
        {"guard_rules": [" "]},
        {"nsfw_exposed_labels": []},
        {"guard_policies": []},
        {"guard_policies": ["nsfw"]},
    ):
        assert client.post(f"/scan/{scan['scan_id']}/select", json=body).status_code == 422, body


def test_select_request_has_every_export_filter_cap_rank_and_split() -> None:
    """A new ExportRequest filter must be added to SelectRequest too."""
    from argus_curator.models import ExportRequest, SelectRequest

    not_filters = {
        "scan_id",
        "selection",
        "dest",
        "mode",
        "preserve_structure",
        "write_manifest",
        "landmarks",
        "caption_url",
        "write_xmp",
        "face_names",
        "carry_sidecars",
        "run_stats",
        "split_part",  # select reports both parts
    }
    # The cap, ranking and split are here too: select runs export's plan_selection (#183).
    assert set(SelectRequest.model_fields) == set(ExportRequest.model_fields) - not_filters


def test_image_serves_original_bytes(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    summary = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    rel = summary["results"][0]["rel_path"]
    resp = client.get("/image", params={"path": rel, "scan_id": summary["scan_id"]})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content == Path(summary["results"][0]["abs_path"]).read_bytes()


def test_image_path_traversal_blocked(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    summary = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    resp = client.get("/image", params={"path": "../../etc/passwd", "scan_id": summary["scan_id"]})
    assert resp.status_code == 400


def test_image_rejects_scan_outside_source_root(outside_scan: tuple[TestClient, str, Path]) -> None:
    client, scan_id, _outside = outside_scan
    resp = client.get("/image", params={"path": "private.png", "scan_id": scan_id})
    assert resp.status_code == 400
    assert "outside the source root" in resp.json()["detail"]


def test_export_refuses_garment_floor_below_what_the_scan_recorded(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    body = {"scan_id": scan["scan_id"], "dest": "out", "garments": ["dress"], "min_garment_conf": 0.2}
    for endpoint in ("/export", "/export/stream"):
        resp = client.post(endpoint, json=body)
        assert resp.status_code == 400, endpoint
        assert "rescan" in resp.json()["detail"]


def test_scan_requiring_nudenet_without_url_is_refused(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    for endpoint in ("/scan/folder", "/scan/folder/stream"):
        resp = client.post(endpoint, json={"folder": "", "nsfw": {"enabled": True}})
        assert resp.status_code == 400, endpoint
        assert "ARGUS_CURATOR_NUDENET_URL is not set" in resp.json()["detail"]


def test_malformed_nudenet_url_is_refused_without_echoing_it(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _exports = contained
    monkeypatch.setenv("ARGUS_CURATOR_NUDENET_URL", "ftp://user:secret@nudenet")
    resp = client.post("/scan/folder", json={"folder": ""})  # opt-out default: the check is on
    assert resp.status_code == 400
    assert "not a valid http(s) URL" in resp.json()["detail"]
    assert "secret" not in resp.json()["detail"]


def test_malformed_puppet_url_is_refused_without_echoing_it(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _exports = contained
    monkeypatch.setenv("ARGUS_CURATOR_PUPPET_URL", "ftp://user:secret@puppet")
    resp = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}})  # opt-out: on once set
    assert resp.status_code == 400
    assert resp.json()["detail"] == "body pose requested but ARGUS_CURATOR_PUPPET_URL is not a valid http(s) URL"
    monkeypatch.delenv("ARGUS_CURATOR_PUPPET_URL")
    resp = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}, "pose": {"enabled": True}})
    assert resp.status_code == 400 and resp.json()["detail"].endswith("ARGUS_CURATOR_PUPPET_URL is not set")


def test_malformed_erax_url_is_refused_before_the_scan(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _exports = contained
    monkeypatch.setenv("ARGUS_CURATOR_NUDENET_URL", "http://nudenet:8080")
    monkeypatch.setenv("ARGUS_CURATOR_ERAX_URL", "ftp://user:secret@erax")
    resp = client.post("/scan/folder", json={"folder": ""})
    assert resp.status_code == 400
    assert "ARGUS_CURATOR_ERAX_URL is not a valid http(s) URL" in resp.json()["detail"]
    assert "secret" not in resp.json()["detail"]


def test_export_with_nsfw_thresholds_on_unchecked_scan_is_refused(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    assert scan["nsfw_config"]["enabled"] is False
    body = {"scan_id": scan["scan_id"], "dest": "out", "nsfw_threshold": 0.5}
    for endpoint in ("/export", "/export/stream"):
        resp = client.post(endpoint, json=body)
        assert resp.status_code == 400, endpoint
        assert "NudeNet" in resp.json()["detail"]


def test_export_with_content_ratings_on_unchecked_scan_is_refused(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    body = {"scan_id": scan["scan_id"], "dest": "out", "content_ratings": ["safe"]}
    for endpoint in ("/export", "/export/stream"):
        resp = client.post(endpoint, json=body)
        assert resp.status_code == 400, endpoint
        assert "NudeNet" in resp.json()["detail"]


def test_export_write_xmp_stays_under_the_export_root(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_cortex.xmp import XmpData, sidecar_path

    monkeypatch.setattr("argus_curator.export.xmp_data", lambda *_a, **_k: XmpData(content_rating="safe"))
    client, exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    resp = client.post(
        "/export",
        json={"scan_id": scan["scan_id"], "dest": "out", "mode": "copy", "min_score": 0.0, "write_xmp": True},
    )
    assert resp.status_code == 200
    assert resp.json()["xmp_written"] >= 1
    exported = resp.json()["exported_abs_paths"]
    for abs_path in exported.values():
        sidecar = sidecar_path(Path(abs_path))
        assert sidecar.is_file()
        assert exports.resolve() in sidecar.resolve().parents


def test_scan_requiring_singguard_without_url_is_refused(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    for endpoint in ("/scan/folder", "/scan/folder/stream"):
        resp = client.post(endpoint, json={"folder": "", "guard": {"enabled": True}})
        assert resp.status_code == 400, endpoint
        assert "ARGUS_CURATOR_SINGGUARD_URL is not set" in resp.json()["detail"]


def test_scan_asking_for_a_mode_the_host_does_not_allow_is_refused(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused with 422 naming the allowed modes, never silently downgraded (#180)."""
    client, _exports = contained
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_URL", "http://guard:9150")
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_THINKING_ALLOWED", "fast,cascade")
    for endpoint in ("/scan/folder", "/scan/folder/stream"):
        resp = client.post(endpoint, json={"folder": "", "guard": {"thinking": "slow"}})
        assert resp.status_code == 422, endpoint
        detail = resp.json()["detail"]
        assert "'slow'" in detail and "fast, cascade" in detail and "THINKING_ALLOWED" in detail


def test_scan_with_a_misconfigured_mode_limit_is_refused(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _exports = contained
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_URL", "http://guard:9150")
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_THINKING_ALLOWED", "turbo")
    resp = client.post("/scan/folder", json={"folder": "", "guard": {"thinking": "fast"}})
    assert resp.status_code == 400 and "ARGUS_CURATOR_SINGGUARD_THINKING_ALLOWED" in resp.json()["detail"]


def test_unreadable_singguard_policy_is_refused_without_echoing_its_path(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client, _exports = contained
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_URL", "http://guard:9150")
    monkeypatch.setenv("ARGUS_CURATOR_SINGGUARD_POLICY_FILE", str(tmp_path / "private-dir" / "policy.txt"))
    resp = client.post("/scan/folder", json={"folder": ""})  # opt-out default: the check is on
    assert resp.status_code == 400
    assert "ARGUS_CURATOR_SINGGUARD_POLICY_FILE cannot be read" in resp.json()["detail"]
    assert "private-dir" not in resp.json()["detail"]


def test_export_with_guard_filters_on_unchecked_scan_is_refused(contained: tuple[TestClient, Path]) -> None:
    client, _exports = contained
    scan = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}).json()
    assert scan["guard_config"]["enabled"] is False
    for body in ({"guard_unsafe": True}, {"guard_rules": ["A"]}):
        resp = client.post("/export", json={"scan_id": scan["scan_id"], "dest": "out", **body})
        assert resp.status_code == 400, body
        assert "SingGuard" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Stopping a scan, and purging the cache
# ---------------------------------------------------------------------------


def _summary(scan_id: str, folder: str, total: int):
    from argus_curator.models import FaceConfig, ScanConfig, ScanSummary, TargetProfile

    return ScanSummary(
        scan_id=scan_id,
        folder=folder,
        target_profile=TargetProfile(),
        config=ScanConfig(),
        faces_config=FaceConfig(),
        total=total,
        passed=0,
        rejected=0,
        duplicates=0,
        similar_clusters=0,
    )


def _slow_scan(monkeypatch: pytest.MonkeyPatch, started: threading.Event) -> None:
    """Stand in for the scanner: report progress until asked to stop."""
    import time

    from argus_curator.runtime import ScanCancelled
    from argus_curator.server import app as app_mod

    def fake_scan_folder(folder, profile, cfg, faces_cfg, *, scan_id, progress, cancelled, save=None, **_):
        for i in range(200):
            progress({"phase": "guard", "done": i, "total": 200, "pending_checks": ["guard"]})
            if save is not None:
                save(_summary(scan_id, str(folder), total=200))
            started.set()
            if cancelled():
                raise ScanCancelled(f"scan {scan_id} was cancelled")
            time.sleep(0.02)
        raise AssertionError("the scan was never stopped")

    monkeypatch.setattr(app_mod.scanner, "scan_folder", fake_scan_folder)


def test_cancel_stops_the_running_scan_and_drops_its_snapshot(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _exports = contained
    started = threading.Event()
    _slow_scan(monkeypatch, started)

    assert client.post("/scan/nothing/cancel").status_code == 404

    events: list = []

    def run() -> None:
        resp = client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}})
        events.extend(_parse_sse(resp.text))

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(5)
    active = client.get("/scans").json()["active"]
    assert active and active["cancelling"] is False
    scan_id = active["scan_id"]
    assert client.post("/scan/some-other-id/cancel").status_code == 404

    resp = client.post(f"/scan/{scan_id}/cancel")
    assert resp.status_code == 200 and resp.json() == {"scan_id": scan_id, "cancelling": True}
    worker.join(5)
    assert not worker.is_alive()
    assert [k for k, _ in events][-1] == "cancelled" and events[-1][1] == {"scan_id": scan_id}
    listed = client.get("/scans").json()
    assert listed["active"] is None
    assert all(row["scan_id"] != scan_id for row in listed["scans"]), "a cancelled scan is not a result"
    assert client.get(f"/scan/{scan_id}").status_code == 404
    # A second cancel of a scan that is over is a 404 too, not an error.
    assert client.post(f"/scan/{scan_id}/cancel").status_code == 404


def test_purge_stops_the_scan_and_empties_the_cache(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _exports = contained
    store = client.app.state.scan_store
    for i in range(3):
        store.save(_summary(f"old{i}", "/data/images", total=1))
    assert len(client.get("/scans").json()["scans"]) == 3

    # With nothing running, a purge just empties the cache.
    resp = client.post("/scans/purge")
    assert resp.status_code == 200 and resp.json() == {"cancelled": None, "deleted": 3}
    assert client.get("/scans").json() == {"active": None, "scans": []}

    started = threading.Event()
    _slow_scan(monkeypatch, started)
    events: list = []
    worker = threading.Thread(
        target=lambda: events.extend(
            _parse_sse(client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}}).text)
        )
    )
    worker.start()
    assert started.wait(5)
    scan_id = client.get("/scans").json()["active"]["scan_id"]

    resp = client.post("/scans/purge")
    worker.join(5)
    assert resp.status_code == 200
    body = resp.json()
    assert body["cancelled"] == scan_id and body["deleted"] >= 0
    assert [k for k, _ in events][-1] == "cancelled"
    assert client.get("/scans").json() == {"active": None, "scans": []}


def test_delete_removes_one_scan(contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    client, _exports = contained
    store = client.app.state.scan_store
    for i in range(2):
        store.save(_summary(f"old{i}", "/data/images", total=1))

    resp = client.delete("/scan/old0")
    assert resp.status_code == 200 and resp.json() == {"scan_id": "old0", "deleted": True}
    assert [row["scan_id"] for row in client.get("/scans").json()["scans"]] == ["old1"]
    assert client.get("/scan/old0").status_code == 404
    assert client.delete("/scan/old0").status_code == 404

    # The running scan is refused, and stays running.
    started = threading.Event()
    _slow_scan(monkeypatch, started)
    worker = threading.Thread(
        target=lambda: client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}}).text
    )
    worker.start()
    assert started.wait(5)
    scan_id = client.get("/scans").json()["active"]["scan_id"]
    resp = client.delete(f"/scan/{scan_id}")
    assert resp.status_code == 409
    assert client.get("/scans").json()["active"]["scan_id"] == scan_id
    client.post(f"/scan/{scan_id}/cancel")
    worker.join(5)


def test_health_says_it_can_stop_and_purge(client: TestClient) -> None:
    assert client.get("/health").json()["scan_control"] is True
    assert client.get("/health").json()["scan_delete"] is True


def test_cancel_and_purge_are_writes(contained: tuple[TestClient, Path]) -> None:
    """A cross-site page cannot stop or purge."""
    client, _exports = contained
    evil = {"Origin": "https://evil.example"}
    assert client.post("/scans/purge", headers=evil).status_code == 403
    assert client.post("/scan/x/cancel", headers=evil).status_code == 403
    assert client.delete("/scan/x", headers=evil).status_code == 403


def _face(years: float | None, source: str | None = "mivolo"):
    from argus_curator.models import FaceAttributes, FaceDetection

    attrs = None if years is None else FaceAttributes(age_years=years, age_source=source)
    return FaceDetection(bbox=[10.0, 20.0, 30.0, 40.0], det_score=0.9, attributes=attrs)


def _stub_detect(monkeypatch: pytest.MonkeyPatch, faces: list) -> None:
    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        results[0].faces.extend(faces)

    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)


def test_faces_returns_estimates_and_writes_nothing(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    app = create_app(
        open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(dataset), export_root=str(exports)
    )
    client = TestClient(app)

    def snapshot() -> dict[Path, tuple[int, bytes] | None]:
        roots = (dataset, exports, tmp_path / "cache")
        found = (p for root in roots for p in root.rglob("*"))
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) if p.is_file() else None for p in found}

    before = snapshot()
    _stub_detect(monkeypatch, [_face(34.2)])
    resp = client.post("/faces", content=_png_bytes(), headers={"content-type": "image/png"})
    assert resp.status_code == 200
    assert resp.json() == {
        "source": "mivolo",
        "faces": [{"age_estimate_years": 34.2, "bbox": [10.0, 20.0, 30.0, 40.0]}],
    }
    assert snapshot() == before


def test_faces_empty_when_there_is_no_face(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_detect(monkeypatch, [])
    resp = client.post("/faces", content=_png_bytes())
    assert resp.status_code == 200
    assert resp.json() == {"source": "mivolo", "faces": []}


def test_faces_503_when_mivolo_is_down(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: False)
    resp = client.post("/faces", content=_png_bytes())
    assert resp.status_code == 503
    assert "MiVOLO" in resp.json()["detail"]


def test_faces_503_when_a_face_has_no_estimate(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_detect(monkeypatch, [_face(None)])
    resp = client.post("/faces", content=_png_bytes())
    assert resp.status_code == 503
    assert "no age" in resp.json()["detail"]


def test_faces_400_when_bytes_are_not_an_image(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_detect(monkeypatch, [])
    resp = client.post("/faces", content=b"not-an-image")
    assert resp.status_code == 400
    assert "undecodable" in resp.json()["detail"]


def test_faces_accepts_multipart(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_detect(monkeypatch, [])
    resp = client.post("/faces", files={"file": ("x.png", _png_bytes(), "image/png")})
    assert resp.status_code == 200
    assert resp.json()["faces"] == []


def test_faces_without_origin_works(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Server-to-server (darkroom) sends no Origin."""
    _stub_detect(monkeypatch, [])
    assert client.post("/faces", content=_png_bytes()).status_code == 200


def test_faces_503_when_the_detector_fails(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """A detector error must not come back as 200 with no faces (fail-open age check)."""

    seen: list[dict] = []

    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        # Recorded, not asserted here: the server turns any detector error into
        # this 503, an AssertionError included.
        seen.append(kwargs)
        raise RuntimeError("onnx exploded")

    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)
    resp = client.post("/faces", content=_png_bytes())
    assert resp.status_code == 503
    assert "face detection failed" in resp.json()["detail"]
    assert len(seen) == 1 and seen[0].get("strict") is True  # fail-closed, and the fake is what ran


def test_faces_413_when_the_body_is_too_large(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_detect(monkeypatch, [])
    monkeypatch.setattr("argus_curator.server.app._FACES_MAX_BYTES", 16)
    resp = client.post("/faces", content=_png_bytes())
    assert resp.status_code == 413


def test_faces_503_with_retry_after_when_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Past the in-flight limit a call is refused at once, not queued: each one buffers an image."""
    entered, release = threading.Event(), threading.Event()

    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr("argus_curator.server.app._FACES_CONCURRENCY", 1)
    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)
    with TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))) as client:
        first: list = []
        worker = threading.Thread(target=lambda: first.append(client.post("/faces", content=_png_bytes())))
        worker.start()
        assert entered.wait(5)
        busy = client.post("/faces", content=_png_bytes())
        release.set()
        worker.join(5)
    assert busy.status_code == 503 and busy.headers["retry-after"] == "1"
    assert first[0].status_code == 200


def test_faces_third_call_503_at_default_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default cap is two: a third call is 503 while both slots are taken."""
    in_detect = threading.Semaphore(0)
    release = threading.Event()

    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        in_detect.release()
        assert release.wait(5)

    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)
    with TestClient(create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))) as client:
        held: list = []

        def hold() -> None:
            held.append(client.post("/faces", content=_png_bytes()))

        workers = [threading.Thread(target=hold) for _ in range(2)]
        for t in workers:
            t.start()
        assert in_detect.acquire(timeout=5)
        assert in_detect.acquire(timeout=5)
        busy = client.post("/faces", content=_png_bytes())
        release.set()
        for t in workers:
            t.join(5)
    assert busy.status_code == 503 and busy.headers["retry-after"] == "1"
    assert [r.status_code for r in held] == [200, 200]


async def test_faces_burst_does_not_queue_past_a_free_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When one slot is free, extra concurrent callers get 503 — they must not wait on acquire()."""
    import asyncio
    import time

    httpx = pytest.importorskip("httpx")

    in_detect = 0
    count_lock = threading.Lock()
    first_entered = threading.Event()
    second_entered = threading.Event()
    release = threading.Event()

    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        nonlocal in_detect
        with count_lock:
            in_detect += 1
            n = in_detect
        if n == 1:
            first_entered.set()
        elif n == 2:
            second_entered.set()
        assert release.wait(5)

    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"))
    transport = httpx.ASGITransport(app=app)
    png = _png_bytes()
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
        try:
            holder = asyncio.create_task(ac.post("/faces", content=png))
            assert await asyncio.to_thread(first_entered.wait, 5)
            racers = [asyncio.create_task(ac.post("/faces", content=png)) for _ in range(8)]
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if sum(t.done() for t in racers) >= 7:
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("expected 7 refusals while one slot stayed in flight")
            # The winner holds its slot before it reaches detect(): wait for it to get there.
            assert await asyncio.to_thread(second_entered.wait, 5)
            with count_lock:
                running = in_detect
            assert running == 2
            codes = [t.result().status_code for t in racers if t.done()]
            assert codes.count(503) == 7
        finally:
            release.set()  # a failed assertion must not leave the workers blocked
        rest = await asyncio.gather(holder, *racers)
    assert [r.status_code for r in rest].count(200) == 2
    assert [r.status_code for r in rest].count(503) == 7


def test_faces_503_with_retry_after_when_the_gpu_is_busy(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """No GPU slot within the wait is "try again", never "no faces"."""
    from argus_cortex.gpu import GpuLeaseTimeout

    waits: list[float | None] = []

    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        waits.append(kwargs.get("lease_wait_s"))
        raise GpuLeaseTimeout("GPU 0 had 900 MB free, argus-curator:faces:run needs 512 MB")

    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)
    resp = client.post("/faces", content=_png_bytes())
    assert resp.status_code == 503 and resp.headers["retry-after"] == "5"
    assert resp.json()["detail"].startswith("GPU busy:")
    assert waits == [30.0]


def test_faces_503_when_the_gpu_broker_refuses_the_lease(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_cortex.gpu import GpuLeaseRefused

    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        raise GpuLeaseRefused("argus-curator:faces:run asks 2012 MB; no node has it")

    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)
    resp = client.post("/faces", content=_png_bytes())
    assert resp.status_code == 503 and resp.headers["retry-after"] == "5"
    assert "no node has it" in resp.json()["detail"]


def test_health_reports_the_gpu_coordinator(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_cortex.gpu import NullCoordinator

    monkeypatch.setattr("argus_curator.runtime._coordinator", NullCoordinator())
    assert client.get("/health").json()["gpu_coordinator"] == "none"


def test_health_reports_lease_when_configured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("argus_curator.runtime._coordinator", None)
    monkeypatch.setenv("ARGUS_GPU_COORDINATOR", "lease")
    monkeypatch.setenv("ARGUS_GPU_LEASE_PATH", str(tmp_path / "gpu.lock"))
    assert client.get("/health").json()["gpu_coordinator"] == "lease"


def test_scan_503_when_the_gpu_is_busy(contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_cortex.gpu import GpuLeaseTimeout

    from argus_curator.server import app as app_mod

    def boom(*_a, **_k):  # noqa: ANN002, ANN003
        raise GpuLeaseTimeout("busy")

    monkeypatch.setattr(app_mod.scanner, "scan_folder", boom)
    client, _exports = contained
    resp = client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}})
    assert resp.status_code == 503 and resp.headers["retry-after"] == "5"
    assert resp.json()["detail"].startswith("GPU busy:")


def test_scan_stream_drops_a_partial_cache_when_the_gpu_is_busy(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_cortex.gpu import GpuLeaseTimeout

    from argus_curator.server import app as app_mod

    def fake_scan_folder(folder, profile, cfg, faces_cfg, *, scan_id, progress, cancelled, save=None, **_):  # noqa: ANN001, ANN003
        if save is not None:
            save(_summary(scan_id, str(folder), total=3))
        raise GpuLeaseTimeout("busy")

    monkeypatch.setattr(app_mod.scanner, "scan_folder", fake_scan_folder)
    client, _exports = contained
    resp = client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}})
    events = _parse_sse(resp.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["detail"].startswith("GPU busy:")
    assert events[-1][1]["retry_after"] == 5
    assert client.get("/scans").json()["scans"] == []


def test_scan_stream_drops_a_partial_cache_when_the_scan_fails(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator.server import app as app_mod

    seen: list[str] = []

    def fake_scan_folder(folder, profile, cfg, faces_cfg, *, scan_id, progress, cancelled, save=None, **_):  # noqa: ANN001, ANN003
        seen.append(scan_id)
        path = save(_summary(scan_id, str(folder), total=3))
        assert path.is_file()  # a snapshot really is on disk when the scan dies
        raise RuntimeError("boom")

    monkeypatch.setattr(app_mod.scanner, "scan_folder", fake_scan_folder)
    client, _exports = contained
    resp = client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}})
    events = _parse_sse(resp.text)
    assert events[-1] == ("error", {"detail": "scan failed: boom"})
    assert client.get("/scans").json()["scans"] == []
    assert client.get(f"/scan/{seen[0]}").status_code == 404


def test_a_real_scan_dying_in_a_late_phase_leaves_nothing(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator.server import app as app_mod
    from argus_curator.store import ScanStore

    saved: list[str] = []
    real_save = ScanStore.save_snapshot

    def spy(self: ScanStore, summary: object) -> Path:
        saved.append(summary.scan_id)
        return real_save(self, summary)

    def die(*_args: object) -> None:
        raise RuntimeError("late failure")

    monkeypatch.setattr(ScanStore, "save_snapshot", spy)
    monkeypatch.setattr(app_mod.scanner, "_mark_duplicates", die)
    client, _exports = contained
    resp = client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}})

    assert _parse_sse(resp.text)[-1][0] == "error"
    assert saved  # snapshots were written before the failure
    assert client.get("/scans").json()["scans"] == []


def test_a_snapshot_that_cannot_be_dropped_does_not_lose_the_error(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator.server import app as app_mod
    from argus_curator.store import ScanStore

    def fake_scan_folder(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    def broken_delete(self: ScanStore, scan_id: str) -> bool:
        raise OSError("read-only cache")

    monkeypatch.setattr(app_mod.scanner, "scan_folder", fake_scan_folder)
    monkeypatch.setattr(ScanStore, "delete", broken_delete)
    client, _exports = contained
    resp = client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}})

    assert _parse_sse(resp.text)[-1] == ("error", {"detail": "scan failed: boom"})
    # The slot is free again, so the next scan is not refused.
    assert client.get("/scans").json()["active"] is None


def test_deleting_a_scan_removes_a_half_written_save(tmp_path: Path) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    (tmp_path / "s.json.tmp").write_text("{")

    assert store.delete("s") is False  # no finished scan went
    assert list(tmp_path.iterdir()) == []


def test_a_scan_deleted_mid_load_reads_as_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    store.save(_summary("s", "/data", total=1))
    real_read = Path.read_text

    def read_text(self: Path, *args: object, **kwargs: object) -> str:
        # A delete lands between the existence check and the read.
        self.unlink(missing_ok=True)
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert store.load("s") is None


def test_list_meta_skips_a_scan_deleted_mid_listing_and_a_non_object_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    store.save(_summary("kept", "/data", total=2))
    store.save(_summary("gone", "/data", total=1))
    (tmp_path / "list.json").write_text("[1, 2]")
    (tmp_path / "bad_total.json").write_text('{"total": "many"}')
    real_read = Path.read_text

    def read_text(self: Path, *args: object, **kwargs: object) -> str:
        text = real_read(self, *args, **kwargs)
        if self.stem == "gone":  # deleted between the read and the stat
            self.unlink()
        return text

    monkeypatch.setattr(Path, "read_text", read_text)
    assert [row["scan_id"] for row in store.list_meta()] == ["kept"]


def test_overlapping_saves_of_one_scan_each_use_their_own_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    first, second = _summary("s", "/data/images", total=1), _summary("s", "/data/images", total=2)
    real_replace = Path.replace
    nested = {"done": False}

    def replace(self: Path, target: Path) -> Path:
        # A second save of the same scan lands between the first's write and its replace.
        if not nested["done"]:
            nested["done"] = True
            store.save(second)
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    store.save(first)
    loaded = store.load("s")
    assert loaded is not None and loaded.total == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.json"]
    # A temp file a killed save left behind goes with its scan, and only its own.
    (tmp_path / "s.0123abcd.json.tmp").write_text("{")
    (tmp_path / "s.v2.0123abcd.json.tmp").write_text("{")
    assert store.delete("s") is True
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.v2.0123abcd.json.tmp"]


def test_a_delete_during_a_save_leaves_no_embeddings_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.models import ImageResult
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    summary = _summary("s", "/data/images", total=1)
    summary.results = [ImageResult(rel_path="a.png", abs_path="/data/images/a.png", score=1.0, passed=True)]
    summary.embeddings["a.png"] = [1.0, 0.0]
    real_replace = Path.replace
    deleting: list[threading.Thread] = []

    def replace(self: Path, target: Path) -> Path:
        # A delete from another thread arrives once the file is in place, before the vectors are held.
        done = real_replace(self, target)
        deleting.append(threading.Thread(target=store.delete, args=("s",)))
        deleting[0].start()
        deleting[0].join(timeout=0.5)
        return done

    monkeypatch.setattr(Path, "replace", replace)
    store.save(summary)
    deleting[0].join(timeout=10)
    assert not deleting[0].is_alive()
    assert store.load("s") is None and store.held_embeddings("s") == {}


def test_deleting_a_scan_waits_for_a_row_delete_in_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``DELETE /scan/{id}`` waits on ``cache_lock`` for an in-flight row delete, so the save never revives it."""
    from argus_curator import scanner
    from argus_curator.server import app as app_mod

    blocked = threading.Event()

    class SignallingLock:
        """A lock that says when a thread has to wait for it."""

        def __init__(self) -> None:
            self._lock = threading.Lock()

        def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
            if self._lock.acquire(blocking=False):
                return True
            if not blocking:
                return False
            blocked.set()
            return self._lock.acquire(timeout=timeout)

        def release(self) -> None:
            self._lock.release()

        def __enter__(self) -> bool:
            return self.acquire()

        def __exit__(self, *exc: object) -> None:
            self.release()

    root, cache = _seed_delete_scan(tmp_path)
    with monkeypatch.context() as patched:
        # Only the locks the app makes for itself, cache_lock among them.
        patched.setattr(app_mod, "threading", SimpleNamespace(**{**vars(threading), "Lock": SignallingLock}))
        app = create_app(open_without_token=True, cache_dir=str(cache), source_root=str(root), allow_delete=True)
    client = TestClient(app)
    real_drop = scanner.drop_results
    deleting: list[threading.Thread] = []
    answers: list[int] = []

    def drop_results(*args: object, **kwargs: object) -> None:
        if not deleting:
            blocked.clear()
            deleting.append(
                threading.Thread(target=lambda: answers.append(TestClient(app).delete("/scan/scan").status_code))
            )
            deleting[0].start()
            # The row delete holds cache_lock here, so DELETE has to reach it and wait.
            assert blocked.wait(10), "DELETE never waited on cache_lock"
            assert answers == []
        real_drop(*args, **kwargs)

    monkeypatch.setattr(scanner, "drop_results", drop_results)
    assert client.post("/scan/scan/delete", json={"rel_path": "adult.png"}).status_code == 200
    deleting[0].join(timeout=10)
    assert not deleting[0].is_alive()
    assert answers == [200]
    assert client.get("/scan/scan").status_code == 404


def _while_writing(summary, action):  # noqa: ANN001, ANN202
    """*summary*, running *action* once while a save of it holds its open temp file."""
    real_dump = summary.model_dump_json
    pending = [action]

    def dump(*args: object, **kwargs: object) -> str:
        if pending:
            pending.pop()()
        return real_dump(*args, **kwargs)

    object.__setattr__(summary, "model_dump_json", dump)
    return summary


@pytest.mark.parametrize("delete", [lambda store: store.delete("s"), lambda store: store.delete_all()])
@pytest.mark.parametrize("snapshot", [True, False])
def test_a_save_in_flight_never_brings_a_deleted_scan_back(tmp_path: Path, delete: Any, snapshot: bool) -> None:
    from argus_curator.models import ImageResult
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    store.save_snapshot(_summary("s", "/data", total=1))
    late = _summary("s", "/data", total=2)
    late.results = [ImageResult(rel_path="a.png", abs_path="/data/a.png", score=1.0, passed=True)]
    late.embeddings["a.png"] = [1.0, 0.0]
    _while_writing(late, lambda: delete(store))

    if snapshot:
        # Raised, so the scanner knows the rows it is about to send are not on disk.
        with pytest.raises(RuntimeError, match="deleted or saved again"):
            store.save_snapshot(late)
    else:
        assert store.save(late) is None

    assert store.load("s") is None and store.held_embeddings("s") == {}
    assert list(tmp_path.iterdir()) == []  # no temp file or marker either
    store.save(_summary("s", "/data", total=3))  # a save that starts after the delete lands
    assert store.load("s").total == 3


def test_an_older_save_never_replaces_a_newer_one(tmp_path: Path) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)

    def finish() -> None:
        store.save(_summary("s", "/data", total=3))
        store.save(_summary("other", "/data", total=1))
        store.mark_finished("s")

    late = _while_writing(_summary("s", "/data", total=1), finish)
    with pytest.raises(RuntimeError, match="deleted or saved again"):
        store.save_snapshot(late)

    assert store.load("s").total == 3
    assert store.drop_unfinished() == 0  # nor is the finished scan marked running again
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.json", "s.json"]


def test_a_purge_as_a_scan_starts_leaves_no_unmarked_snapshot(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A purge that found nothing running can delete while a scan just started is writing its first snapshot."""
    from argus_curator.server import app as app_mod

    client, _exports = contained
    store = client.app.state.scan_store
    saving, purged = threading.Event(), threading.Event()
    real_open, real_delete_all = Path.open, store.delete_all
    left: list[list[str]] = []
    streamed: list[Any] = []

    def fake_scan_folder(folder, profile, cfg, faces_cfg, *, scan_id, save, **_):  # noqa: ANN001, ANN003, ANN202
        for _attempt in range(2):
            with contextlib.suppress(RuntimeError):  # refused: the scanner logs it and saves again
                save(_summary(scan_id, str(folder), total=2))
            left.append(sorted(p.suffix for p in store.cache_dir.iterdir()))
        return _summary(scan_id, str(folder), total=3)

    def open_after_the_purge(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name.endswith(".json.tmp"):
            saving.set()
            assert purged.wait(10)
        return real_open(self, *args, **kwargs)

    def stream() -> None:
        streamed.append(client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}}))

    worker = threading.Thread(target=stream)

    def delete_all() -> int:
        worker.start()
        assert saving.wait(10)
        try:
            return real_delete_all()
        finally:
            purged.set()

    monkeypatch.setattr(app_mod.scanner, "scan_folder", fake_scan_folder)
    monkeypatch.setattr(Path, "open", open_after_the_purge)
    monkeypatch.setattr(store, "delete_all", delete_all)
    assert client.post("/scans/purge").status_code == 200
    worker.join(10)
    assert not worker.is_alive()

    assert left == [[], [".json", ".running"]]  # the purged one stays gone, and the next is marked
    assert _parse_sse(streamed[0].text)[-1][0] == "complete"
    assert [row["total"] for row in client.get("/scans").json()["scans"]] == [3]


def _store_with_a_killed_scan(cache: Path, scan_id: str = "killed") -> None:
    from argus_curator.store import ScanStore

    ScanStore(cache).save_snapshot(_summary(scan_id, "/data", total=3))


def test_a_restart_drops_a_scan_the_server_died_during(tmp_path: Path) -> None:
    _store_with_a_killed_scan(tmp_path)

    client = TestClient(create_app(open_without_token=True, cache_dir=tmp_path))

    assert client.get("/scans").json()["scans"] == []
    assert client.get("/scan/killed").status_code == 404
    assert list(tmp_path.iterdir()) == []


def test_a_restart_keeps_a_scan_that_finished(
    contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator.server import app as app_mod

    client, _exports = contained
    store = client.app.state.scan_store
    marked_while_running: list[Path] = []

    def fake_scan_folder(folder, profile, cfg, faces_cfg, *, scan_id, progress, cancelled, save=None, **_):  # noqa: ANN001, ANN003
        save(_summary(scan_id, str(folder), total=2))
        marked_while_running.extend(store.cache_dir.glob("*.running"))
        return _summary(scan_id, str(folder), total=3)

    monkeypatch.setattr(app_mod.scanner, "scan_folder", fake_scan_folder)
    resp = client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}})
    assert _parse_sse(resp.text)[-1][0] == "complete"

    assert len(marked_while_running) == 1
    assert store.drop_unfinished() == 0
    assert [row["total"] for row in client.get("/scans").json()["scans"]] == [3]


def test_a_restart_keeps_a_scan_cached_before_markers_existed(tmp_path: Path) -> None:
    from argus_curator.store import ScanStore

    ScanStore(tmp_path).save(_summary("older", "/data", total=3))

    client = TestClient(create_app(open_without_token=True, cache_dir=tmp_path))

    assert [row["scan_id"] for row in client.get("/scans").json()["scans"]] == ["older"]


def test_saving_a_running_scan_again_leaves_it_marked(tmp_path: Path) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    store.save_snapshot(_summary("s", "/data", total=3))
    store.save(_summary("s", "/data", total=2))  # a delete or export re-saves the rows

    assert store.drop_unfinished() == 1


def test_a_snapshot_is_not_written_unless_its_marker_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.store import ScanStore

    def touch(self: Path) -> None:
        raise OSError("cache full")

    store = ScanStore(tmp_path)
    monkeypatch.setattr(Path, "touch", touch)
    with pytest.raises(OSError):
        store.save_snapshot(_summary("s", "/data", total=3))

    assert store.load("s") is None


def test_a_scan_that_outlives_a_stray_start_is_marked_again(tmp_path: Path) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    store.save_snapshot(_summary("s", "/data", total=2))
    ScanStore(tmp_path).drop_unfinished()  # a second server started on this cache
    store.save_snapshot(_summary("s", "/data", total=3))

    assert store.load("s").total == 3
    assert store.drop_unfinished() == 1


def test_a_scan_that_will_not_go_does_not_stop_the_server_or_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator.store import ScanStore

    _store_with_a_killed_scan(tmp_path, "stuck")
    _store_with_a_killed_scan(tmp_path, "gone")
    real_delete = ScanStore.delete

    def delete(self: ScanStore, scan_id: str) -> bool:
        if scan_id == "stuck":
            raise OSError("read-only file")
        return real_delete(self, scan_id)

    monkeypatch.setattr(ScanStore, "delete", delete)
    client = TestClient(create_app(open_without_token=True, cache_dir=tmp_path))

    assert client.get("/health").status_code == 200
    assert client.app.state.scan_store.load("gone") is None
    monkeypatch.undo()
    assert ScanStore(tmp_path).drop_unfinished() == 1  # still marked, so the next start retries


def test_a_snapshot_that_will_not_delete_stays_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    store.save_snapshot(_summary("s", "/data", total=3))
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.suffix == ".json" and self.stem == "s":
            raise OSError("read-only file")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(OSError):
        store.delete("s")
    monkeypatch.undo()

    assert store.drop_unfinished() == 1


def test_deleting_and_purging_remove_markers(tmp_path: Path) -> None:
    from argus_curator.store import ScanStore

    store = ScanStore(tmp_path)
    store.save_snapshot(_summary("a", "/data", total=3))
    assert store.delete("a") is True
    assert list(tmp_path.iterdir()) == []

    store.save_snapshot(_summary("b", "/data", total=3))
    store._marker("orphan").touch()
    assert store.delete_all() == 1  # markers are not scans
    assert list(tmp_path.iterdir()) == []


def test_a_failed_stream_leaves_no_marker(contained: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.server import app as app_mod

    def fake_scan_folder(folder, profile, cfg, faces_cfg, *, scan_id, progress, cancelled, save=None, **_):  # noqa: ANN001, ANN003
        save(_summary(scan_id, str(folder), total=3))
        raise RuntimeError("boom")

    monkeypatch.setattr(app_mod.scanner, "scan_folder", fake_scan_folder)
    client, _exports = contained
    client.post("/scan/folder/stream", json={"folder": "", "faces": {"enabled": False}})

    assert list(client.app.state.scan_store.cache_dir.glob("*.running")) == []


def test_faces_body_query_asks_mivolo_for_bodies(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.models import FaceAttributes, FaceDetection

    asked: list[bool] = []

    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        asked.append(cfg.mivolo_body)
        attrs = FaceAttributes(age_years=34.2, age_source="mivolo", age_body=cfg.mivolo_body)
        results[0].faces.append(FaceDetection(bbox=[10.0, 20.0, 30.0, 40.0], det_score=0.9, attributes=attrs))

    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)
    plain_resp = client.post("/faces", content=_png_bytes()).json()
    body_resp = client.post("/faces?body=true", content=_png_bytes()).json()
    assert asked == [False, True]
    assert "age_body" not in plain_resp["faces"][0]  # unchanged for callers that do not ask
    assert "people" not in plain_resp
    assert body_resp["faces"][0]["age_body"] is True and body_resp["faces"][0]["age_estimate_years"] == 34.2
    assert body_resp["people"] == []
    assert "people_check" not in plain_resp


def test_faces_body_says_when_the_person_check_failed(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty `people` is "none found" only with people_check "ok"."""
    state: dict = {}

    def detect(results, items, cfg, **kwargs) -> None:  # noqa: ANN001, ANN003
        results[0].people_check, results[0].people_error = state["check"], state.get("error")

    monkeypatch.setattr("argus_curator.server.app.faces_available", lambda: True)
    monkeypatch.setattr("argus_curator.server.app.mivolo_available", lambda: True)
    monkeypatch.setattr("argus_curator.faces.detect_faces", detect)
    state.update(check="ok")
    ok = client.post("/faces?body=true", content=_png_bytes())
    assert ok.status_code == 200 and ok.json()["people_check"] == "ok" and ok.json()["people_error"] is None
    state.update(check="detection_failed", error="onnx exploded")
    failed = client.post("/faces?body=true", content=_png_bytes())
    assert failed.status_code == 200  # the face ages stand; the person check is what failed
    assert failed.json()["people"] == [] and failed.json()["people_check"] == "detection_failed"
    assert failed.json()["people_error"] == "onnx exploded"


def test_an_upload_cap_under_one_byte_stops_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_MAX_UPLOAD_MB", "1e-7")
    with pytest.raises(ValueError, match="at least one byte"):
        create_app(open_without_token=True, cache_dir=str(tmp_path / "c"))


def test_a_symlink_loop_is_not_an_unhandled_containment_error(tmp_path: Path) -> None:
    """Python 3.12's ``resolve`` raises ``RuntimeError`` on a loop (3.13 returns a path)."""
    from argus_curator.server.app import _is_within

    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    assert _is_within(tmp_path / "root", loop / "x") is False


def test_a_symlink_loop_does_not_make_an_unparseable_scan_block_everything(tmp_path: Path) -> None:
    """On Python 3.12 ``resolve`` raised ``RuntimeError`` here, so the scan read as naming no file at all."""
    from argus_curator.withheld import WithheldFiles

    loop = tmp_path / "loop.png"
    loop.symlink_to(loop)
    raw = json.dumps({"folder": str(tmp_path), "results": [{"rel_path": "loop.png"}]})
    assert WithheldFiles._named_paths(raw) == frozenset({loop})


async def test_non_streaming_scan_keeps_slot_held_until_worker_thread_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling the POST /scan/folder coroutine must not release the single-scan slot while the worker runs."""
    import asyncio
    import threading

    import httpx

    from argus_curator import scanner
    from argus_curator.models import FaceConfig, ScanConfig, ScanSummary, TargetProfile

    started = threading.Event()
    release = threading.Event()

    def slow_scan(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        started.set()
        release.wait(timeout=5)
        return ScanSummary(
            scan_id=kwargs.get("scan_id", "s"),
            folder=str(tmp_path / "src"),
            target_profile=TargetProfile(),
            config=ScanConfig(),
            faces_config=FaceConfig(enabled=False),
            total=0,
            passed=0,
            rejected=0,
            duplicates=0,
            similar_clusters=0,
            results=[],
        )

    monkeypatch.setattr(scanner, "scan_folder", slow_scan)
    src = tmp_path / "src"
    src.mkdir()
    app = create_app(open_without_token=True, cache_dir=str(tmp_path / "cache"), source_root=str(src))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        req_task = asyncio.create_task(client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}}))
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()

        # Cancel the HTTP request coroutine while the worker thread is still blocked in slow_scan.
        req_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await req_task

        try:
            # The worker thread is still running, so the scan slot MUST still be held.
            scans = await client.get("/scans")
            assert scans.status_code == 200
            assert scans.json()["active"] is not None

            second = await client.post("/scan/folder", json={"folder": "", "faces": {"enabled": False}})
            assert second.status_code == 409
        finally:
            release.set()

        # Once the worker thread finishes, the slot is released.
        for _ in range(100):
            if (await client.get("/scans")).json()["active"] is None:
                break
            await asyncio.sleep(0.01)
        assert (await client.get("/scans")).json()["active"] is None
