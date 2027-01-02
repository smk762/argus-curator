"""Select and export use the same under-18 block as ``/image``, through the real scan, select, export and image routes.

Fake detectors and synthetic plain images only.
"""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from argus_curator import export as export_mod
from argus_curator import faces as faces_mod
from argus_curator import nsfw as nsfw_mod
from argus_curator.cli import app as cli_app
from argus_curator.models import ExportRequest, PersonDetection, ScanSummary
from argus_curator.server.app import create_app
from argus_curator.store import ScanStore, default_cache_dir
from argus_curator.withheld import ScansUnreadable, WithheldFiles

ALL = ["a.png", "b.png", "c.png"]
SCAN = {"folder": "", "config": {"blur_threshold": 0.0, "cluster_distance": -1}, "faces": {"enabled": True}}


class Site:
    """Three plain noise images behind a server whose fake checks flag the rel_paths in *young*."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root, self.out, self.cache = tmp_path / "set", tmp_path / "out", tmp_path / "cache"
        self.root.mkdir()
        self.out.mkdir()
        for seed, name in enumerate(ALL):
            self.noise(name, seed)
        self.young: set[str] = set()
        self.check_down = False
        self.exposed = True
        self.answer = threading.Event()  # the nudity check waits for it
        self.answer.set()
        site = self

        class _Nudity:
            url = "http://nudenet:8080/infer"

            def check(self, data: bytes, filename: str = "image") -> object:
                assert site.answer.wait(30)
                if site.check_down:
                    raise RuntimeError("down")
                hits = [{"class": "BUTTOCKS_EXPOSED", "score": 0.9, "box": [0, 0, 9, 9]}]
                return nsfw_mod.to_result(hits if site.exposed else [])

        def fake_faces(results, items, cfg, progress=None, on_done=None):  # noqa: ANN001, ANN202
            for i, r in enumerate(results):
                years = 9.0 if r.rel_path in site.young else 40.0
                r.people = [PersonDetection(bbox=[0, 0, 9, 9], det_score=0.9, age_years=years)]
                on_done(r, i + 1, len(results))
            return faces_mod.DetectedFaces([], [], [])

        monkeypatch.setenv(nsfw_mod.URL_ENV, "http://nudenet:8080")
        monkeypatch.setattr(nsfw_mod, "client", lambda: _Nudity())
        monkeypatch.setattr(faces_mod, "detect_faces", fake_faces)
        self.client = TestClient(
            create_app(
                open_without_token=True,
                allow_move=True,
                cache_dir=str(self.cache),
                source_root=str(self.root),
                export_root=str(self.out),
            )
        )

    def noise(self, name: str, seed: int) -> None:
        noise = Image.frombytes("L", (600, 600), random.Random(seed).randbytes(360_000)).resize((1200, 1200), 0)
        noise.convert("RGB").save(self.root / name)

    @contextmanager
    def rescan_waiting_for_its_check(self) -> Iterator[None]:
        """A rescan of the folder that has read the ages, and is waiting for the nudity check's answers."""
        self.answer.clear()
        rescan = threading.Thread(target=lambda: self.client.post("/scan/folder/stream", json=SCAN))
        rescan.start()
        try:
            deadline = time.monotonic() + 30
            while any(self.served(name) for name in self.young):
                assert time.monotonic() < deadline, "the rescan saved no age"
                time.sleep(0.02)
            yield
        finally:
            self.answer.set()
            rescan.join(30)

    def scan(self, *young: str, check_down: bool = False) -> str:
        self.young, self.check_down = set(young), check_down
        resp = self.client.post("/scan/folder", json=SCAN)
        assert resp.status_code == 200, resp.text
        return resp.json()["scan_id"]

    def select(self, scan_id: str, **body: Any) -> dict[str, str]:
        """``rel_path`` -> keep reason, empty for a kept row."""
        resp = self.client.post(f"/scan/{scan_id}/select", json={"min_score": 0.0, **body})
        assert resp.status_code == 200, resp.text
        rows = {r["rel_path"]: r["keep_reason"] for r in resp.json()["rows"]}
        assert resp.json()["kept"] == sum(1 for why in rows.values() if not why)
        return rows

    def export(self, scan_id: str, dest: str, **body: Any) -> dict[str, Any]:
        resp = self.client.post("/export", json={"scan_id": scan_id, "dest": dest, "min_score": 0.0, **body})
        assert resp.status_code == 200, resp.text
        return resp.json()

    def served(self, name: str) -> bool:
        return self.client.get("/image", params={"path": name}).status_code == 200

    def images(self, dest: str) -> list[str]:
        return sorted(p.name for p in (self.out / dest).glob("*.png"))

    def manifest(self, dest: str) -> list[str]:
        lines = (self.out / dest / export_mod.MANIFEST_NAME).read_text(encoding="utf-8").splitlines()
        return sorted(json.loads(line)["rel_path"] for line in lines)

    def report(self, dest: str) -> dict[str, tuple[str, str]]:
        return _report(self.out / dest / export_mod.REPORT_NAME)


def _report(path: Path) -> dict[str, tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["rel_path"]: (row["keep"], row["keep_reason"]) for row in csv.DictReader(fh)}


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Site:
    return Site(tmp_path, monkeypatch)


@pytest.mark.parametrize("mode", ["copy", "symlink", "move"])
@pytest.mark.parametrize("named", [False, True], ids=["filter", "named"])
def test_select_and_export_leave_out_what_image_refuses(site: Site, mode: str, named: bool) -> None:
    site.scan("b.png")
    scan_id = site.scan()
    assert [site.served(name) for name in ALL] == [True, False, True]
    assert site.select(scan_id) == {"a.png": "", "b.png": "minor-exposed", "c.png": ""}

    result = site.export(scan_id, "x", mode=mode, **({"selection": ALL} if named else {}))
    assert (result["copied"], result["skipped"]) == (2, 0)
    assert result["selected_rel_paths"] == ["a.png", "c.png"]
    assert site.images("x") == site.manifest("x") == ["a.png", "c.png"]
    assert site.report("x")["b.png"][1] == "minor-exposed"
    assert (site.root / "b.png").is_file()


def test_the_stream_export_uses_the_same_block(site: Site) -> None:
    site.scan("b.png")
    resp = site.client.post("/export/stream", json={"scan_id": site.scan(), "dest": "x", "min_score": 0.0})
    assert "event: complete" in resp.text
    assert site.images("x") == ["a.png", "c.png"]


def test_every_row_of_a_file_counts(site: Site) -> None:
    (site.root / "z.png").symlink_to("b.png")
    scan_id = site.scan("z.png")
    assert not site.served("b.png") and not site.served("z.png")
    assert site.select(scan_id) == {"a.png": "", "b.png": "minor-exposed", "c.png": "", "z.png": "minor-exposed"}
    site.export(scan_id, "x", selection=["b.png", "c.png", "z.png"])
    assert site.images("x") == ["c.png"]


def test_a_row_with_one_unusable_name_still_counts_by_the_other(site: Site) -> None:
    flagged, scan_id = site.scan("b.png"), site.scan()
    store = ScanStore(site.cache)
    summary = store.load(flagged)
    assert summary is not None
    next(r for r in summary.results if r.rel_path == "b.png").rel_path = "b\0.png"
    store.save(summary)
    assert not site.served("b.png")
    assert site.select(scan_id)["b.png"] == "minor-exposed"


def test_an_unchecked_file_is_left_out_as_image_does(site: Site) -> None:
    site.scan("b.png", check_down=True)
    scan_id = site.scan()
    assert not site.served("b.png")
    assert site.select(scan_id)["b.png"] == "minor-unchecked"
    site.scan("b.png")  # both kinds are saved now: the exposure is the reason given
    assert site.select(scan_id)["b.png"] == "minor-exposed"


def test_a_withheld_file_gives_its_place_to_no_other(site: Site) -> None:
    clean = site.scan()
    before = site.select(clean, max_keep=2)
    kept = min(rel for rel, why in before.items() if not why)
    site.scan(kept)
    assert site.select(clean, max_keep=2) == {**before, kept: "minor-exposed"}


def test_no_image_changes_part_when_a_rescan_starts_between_the_two_exports(site: Site) -> None:
    """Each part is exported by a request of its own, and the rescan withholds images in between."""
    for seed in range(3, 12):
        site.noise(f"{seed:02}.png", seed)
    names = sorted(p.name for p in site.root.glob("*.png"))
    site.exposed = False
    scan_id = site.scan(*names[::3])
    split = {"held_out_fraction": 0.5}
    rows = site.client.post(f"/scan/{scan_id}/select", json={"min_score": 0.0, "split": split}).json()["rows"]
    parts = {part: {r["rel_path"] for r in rows if r["split"] == part} for part in ("train", "held_out")}
    assert site.export(scan_id, "train", split=split, split_part="train")["copied"] == 6

    with site.rescan_waiting_for_its_check():
        withheld = {name for name in names if not site.served(name)}
        assert withheld == set(names[::3])
        reasons = site.select(scan_id, split=split)
        assert {rel for rel, why in reasons.items() if why == "minor-unchecked"} == withheld
        site.export(scan_id, "held_out", split=split, split_part="held_out")
    assert set(site.images("train")) == set(site.manifest("train")) == parts["train"]
    assert set(site.images("held_out")) == set(site.manifest("held_out")) == parts["held_out"] - withheld
    assert parts["held_out"] & withheld  # or the rescan changed nothing here

    # Its check has answered, so the finished rescan withholds nothing.
    assert site.export(scan_id, "again", split=split, split_part="held_out")["copied"] == 6


def test_a_part_whose_images_are_all_withheld_is_refused(site: Site) -> None:
    scan_id, split = site.scan(), {"held_out": 1}
    rows = site.client.post(f"/scan/{scan_id}/select", json={"min_score": 0.0, "split": split}).json()["rows"]
    site.scan(*(r["rel_path"] for r in rows if r["split"] == "held_out"))
    body = {"scan_id": scan_id, "dest": "x", "min_score": 0.0, "split": split, "split_part": "held_out"}
    resp = site.client.post("/export", json=body)
    assert resp.status_code == 400 and "held_out part is withheld" in resp.json()["detail"]
    assert not (site.out / "x").exists()


def _names_every_row(site: Site, scan_id: str) -> str:
    """A scan file that is JSON, but not a scan any more: it holds back the files it names."""
    data = json.loads((site.cache / f"{scan_id}.json").read_text(encoding="utf-8"))
    del data["target_profile"], data["config"]
    return json.dumps(data)


def _damage(site: Site, scan_id: str, damage: str) -> bytes:
    """What is left of *scan_id*'s file after *damage*."""
    if damage == "truncated":
        return b'{"results": ['
    if damage == "encoding":  # whole, but for one byte that is not UTF-8
        return (site.cache / f"{scan_id}.json").read_bytes().replace(b"a.png", b"\xff.png", 1)
    return _names_every_row(site, scan_id).encode()


@pytest.mark.parametrize("damage", ["truncated", "schema", "encoding"])
def test_an_unreadable_scan_file_holds_everything_back_until_it_goes(site: Site, damage: str) -> None:
    scan_id = site.scan()
    assert site.export(scan_id, "x")["copied"] == 3
    before = {p.name: p.read_bytes() for p in (site.out / "x").iterdir()}
    damaged = site.cache / "damaged.json"
    damaged.write_bytes(_damage(site, scan_id, damage))
    assert not any(site.served(name) for name in ALL)
    assert site.select(scan_id) == dict.fromkeys(ALL, "minor-unchecked")

    body = {"scan_id": scan_id, "dest": "x", "min_score": 0.0}
    for request in (body, {**body, "selection": ["a.png"]}, {**body, "split": {"held_out": 1}}):
        resp = site.client.post("/export", json=request)
        assert resp.status_code == 409 and "saved scan damaged can't be read" in resp.json()["detail"]
    stream = site.client.post("/export/stream", json=body).text
    assert "event: error" in stream and "saved scan damaged can't be read" in stream
    assert {p.name: p.read_bytes() for p in (site.out / "x").iterdir()} == before

    assert site.client.delete("/scan/damaged").status_code == 200
    assert all(site.served(name) for name in ALL)
    assert site.export(scan_id, "x")["copied"] == 3


@pytest.mark.parametrize("damage", ["truncated", "schema", "encoding"])
def test_a_request_for_an_unreadable_scan_is_refused_by_name(site: Site, damage: str) -> None:
    (site.cache / "damaged.json").write_bytes(_damage(site, site.scan(), damage))
    client = TestClient(site.client.app, raise_server_exceptions=False)
    export = {"scan_id": "damaged", "dest": "x", "min_score": 0.0}
    for resp in (
        client.get("/scan/damaged"),
        client.post("/scan/damaged/select", json={"min_score": 0.0}),
        client.post("/scan/damaged/delete", json={"rel_path": "a.png"}),
        client.get("/image", params={"path": "a.png", "scan_id": "damaged"}),
        client.get("/thumb", params={"path": "a.png", "scan_id": "damaged"}),
        client.post("/export", json=export),
        client.post("/export/stream", json=export),
    ):
        assert resp.status_code == 409, resp.request.url
        # The whole answer: nothing quoted from the file.
        why = "saved scan damaged can't be read, and holds the files back until it is fixed or deleted"
        assert resp.json() == {"detail": why}
    assert client.get("/scans").status_code == 200
    assert (site.root / "a.png").exists() and not (site.out / "x").exists()
    assert client.delete("/scan/damaged").status_code == 200


def test_a_scan_damaged_while_its_image_is_deleted_still_reports_the_delete(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_ALLOW_DELETE", "1")
    client = TestClient(create_app(open_without_token=True, cache_dir=str(site.cache), source_root=str(site.root)))
    scan_id, real = site.scan(), Path.unlink

    def unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        real(self, *args, **kwargs)
        if self.name == "a.png":
            (site.cache / f"{scan_id}.json").write_bytes(b"\xff")

    monkeypatch.setattr(Path, "unlink", unlink)
    resp = client.post(f"/scan/{scan_id}/delete", json={"rel_path": "a.png"})
    assert resp.status_code == 200 and resp.json()["total"] == 2
    assert not (site.root / "a.png").exists()


def test_a_scan_file_damaged_before_the_first_transfer_leaves_the_manifest(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_id = site.scan()
    site.export(scan_id, "x")
    before = site.manifest("x")
    real = export_mod.plan_dest_paths

    def damage(*args: Any, **kwargs: Any) -> Any:
        (site.cache / "damaged.json").write_text("{", encoding="utf-8")
        return real(*args, **kwargs)

    monkeypatch.setattr(export_mod, "plan_dest_paths", damage)
    resp = site.client.post("/export", json={"scan_id": scan_id, "dest": "x", "min_score": 0.0})
    assert resp.status_code == 409
    assert site.manifest("x") == before == ALL


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any folder")
@pytest.mark.parametrize("mode", [0o300, 0o600])
def test_an_unreadable_scan_store_holds_everything_back(site: Site, mode: int) -> None:
    scan_id = site.scan()
    summary = ScanStore(site.cache).load(scan_id)
    assert summary is not None
    site.cache.chmod(mode)
    try:
        assert not any(site.served(name) for name in ALL)
        held = WithheldFiles(site.client.app.state.scan_store)
        assert {rel: h.reason for rel, h in held.rows(summary).items()} == dict.fromkeys(ALL, "minor-unchecked")
        req = ExportRequest(scan_id=scan_id, dest=str(site.out / "x"), min_score=0.0)
        with pytest.raises(ScansUnreadable):
            export_mod.export_selection(summary, req, withheld=held)
    finally:
        site.cache.chmod(0o700)
    assert not (site.out / "x").exists()
    assert all(site.served(name) for name in ALL)


def test_a_library_export_needs_a_store_it_can_open(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    store = ScanStore(site.cache)
    summary = store.load(site.scan())
    assert summary is not None
    blocker = site.out / "file"
    blocker.touch()
    monkeypatch.setenv("ARGUS_CURATOR_CACHE_DIR", str(blocker / "scans"))
    req = ExportRequest(dest=str(site.out / "x"), min_score=0.0)
    with pytest.raises(ScansUnreadable, match="ARGUS_CURATOR_CACHE_DIR, or pass withheld="):
        export_mod.export_selection(summary, req)
    assert not (site.out / "x").exists()
    assert export_mod.export_selection(summary, req, withheld=WithheldFiles(store)).copied == 3


def _after_first_transfer(monkeypatch: pytest.MonkeyPatch, act: Any) -> None:
    real, calls = export_mod.transfer_one, []

    def transfer(*args: Any, **kwargs: Any) -> Any:
        done = real(*args, **kwargs)
        calls.append(args)
        if len(calls) == 1:
            act()
        return done

    monkeypatch.setattr(export_mod, "transfer_one", transfer)


def test_a_scan_saved_during_an_export_counts_for_the_files_left(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    flagged, scan_id = site.scan("a.png", "b.png", "c.png"), site.scan()
    saved = (site.cache / f"{flagged}.json").read_text(encoding="utf-8")
    assert site.client.delete(f"/scan/{flagged}").status_code == 200
    _after_first_transfer(monkeypatch, lambda: ScanStore(site.cache).save(ScanSummary.model_validate_json(saved)))

    result = site.export(scan_id, "x")
    assert (result["copied"], result["skipped"]) == (1, 2)
    (landed,) = site.images("x")
    assert site.manifest("x") == result["selected_rel_paths"] == list(result["exported_paths"]) == [landed]
    report = site.report("x")
    assert report.pop(landed) == ("True", "")
    assert set(report.values()) == {("False", "minor-exposed")}


@pytest.mark.parametrize("which", ["flagged", "exported"])
def test_a_scan_deleted_during_an_export_releases_nothing(
    site: Site, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    ids = {"flagged": site.scan("b.png"), "exported": site.scan()}
    _after_first_transfer(monkeypatch, lambda: ScanStore(site.cache).delete(ids[which]))
    assert site.export(ids["exported"], "x")["copied"] == 2
    assert site.images("x") == ["a.png", "c.png"]


def test_files_nothing_withholds_export_as_before(site: Site) -> None:
    scan_id = site.scan()
    result = site.export(scan_id, "x")
    assert (result["copied"], result["skipped"]) == (3, 0)
    for name in ALL:
        assert (site.out / "x" / name).read_bytes() == (site.root / name).read_bytes()
    assert site.manifest("x") == ALL


def _cli(site: Site, dest: Path, report: Path) -> Any:
    args = ["scan", str(site.root), "--blur-threshold", "0", "--keep-similar", "--copy-to", str(dest)]
    return CliRunner().invoke(cli_app, [*args, "--csv", str(report)])


def test_the_cli_export_and_its_report_use_the_same_block(site: Site, tmp_path: Path) -> None:
    flagged = site.scan("b.png")
    site.young = set()
    shutil.copy(site.cache / f"{flagged}.json", default_cache_dir())
    dest, report = tmp_path / "cli", tmp_path / "report.csv"
    result = _cli(site, dest, report)
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in dest.glob("*.png")) == ["a.png", "c.png"]
    assert _report(report)["b.png"] == _report(dest / export_mod.REPORT_NAME)["b.png"] == ("False", "minor-exposed")
    # The scan to delete, by its file.
    assert f"Held back by another saved scan: 1 image(s), {default_cache_dir() / flagged}.json" in result.output


@pytest.mark.parametrize("damaged", [b"{", b"\xff"])
def test_the_cli_refuses_when_an_unreadable_scan_holds_everything_back(
    site: Site, tmp_path: Path, damaged: bytes
) -> None:
    dest, report = tmp_path / "cli", tmp_path / "report.csv"
    assert _cli(site, dest, report).exit_code == 0
    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    (default_cache_dir() / "damaged.json").write_bytes(damaged)
    result = _cli(site, dest, report)
    assert result.exit_code == 2
    assert "saved scan damaged can't be read" in result.output and str(default_cache_dir()) in result.output
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before


def test_the_cli_report_agrees_with_the_export_when_a_scan_is_saved_meanwhile(
    site: Site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flagged = site.cache / f"{site.scan(*ALL)}.json"
    site.young = set()
    _after_first_transfer(monkeypatch, lambda: shutil.copy(flagged, default_cache_dir()))
    dest, report = tmp_path / "cli", tmp_path / "report.csv"
    assert _cli(site, dest, report).exit_code == 0
    (landed,) = [p.name for p in dest.glob("*.png")]
    assert _report(report) == _report(dest / export_mod.REPORT_NAME)
    assert {rel for rel, (keep, _) in _report(report).items() if keep == "True"} == {landed}
