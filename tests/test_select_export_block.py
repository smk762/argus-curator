"""Select and export use the same under-18 block as ``/image``, through the real scan, select, export and image routes.

Fake detectors and synthetic plain images only.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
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
from argus_curator.models import PersonDetection, ScanSummary
from argus_curator.server.app import create_app
from argus_curator.store import ScanStore, default_cache_dir

ALL = ["a.png", "b.png", "c.png"]


class Site:
    """Three plain noise images behind a server whose fake checks flag the rel_paths in *young*."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root, self.out, self.cache = tmp_path / "set", tmp_path / "out", tmp_path / "cache"
        self.root.mkdir()
        self.out.mkdir()
        for seed, name in enumerate(ALL):
            noise = Image.frombytes("L", (600, 600), random.Random(seed).randbytes(360_000)).resize((1200, 1200), 0)
            noise.convert("RGB").save(self.root / name)
        self.young: set[str] = set()
        self.check_down = False
        site = self

        class _Nudity:
            url = "http://nudenet:8080/infer"

            def check(self, data: bytes, filename: str = "image") -> object:
                if site.check_down:
                    raise RuntimeError("down")
                return nsfw_mod.to_result([{"class": "BUTTOCKS_EXPOSED", "score": 0.9, "box": [0, 0, 9, 9]}])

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

    def scan(self, *young: str, check_down: bool = False) -> str:
        self.young, self.check_down = set(young), check_down
        config = {"blur_threshold": 0.0, "cluster_distance": -1}
        resp = self.client.post("/scan/folder", json={"folder": "", "config": config, "faces": {"enabled": True}})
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


def test_max_keep_and_split_are_filled_from_what_is_left(site: Site) -> None:
    site.scan("b.png")
    scan_id = site.scan()
    assert sorted(site.select(scan_id, max_keep=2).values()) == ["", "", "minor-exposed"]
    split = {"held_out": 1}
    parts = [site.export(scan_id, part, split=split, split_part=part) for part in ("train", "held_out")]
    assert [p["copied"] for p in parts] == [1, 1]
    assert sorted(site.images("train") + site.images("held_out")) == ["a.png", "c.png"]


def test_an_unreadable_scan_file_holds_everything_back_until_it_goes(site: Site) -> None:
    scan_id = site.scan()
    damaged = site.cache / "damaged.json"
    damaged.write_text('{"results": [', encoding="utf-8")
    assert not any(site.served(name) for name in ALL)
    assert site.select(scan_id) == dict.fromkeys(ALL, "minor-unchecked")
    assert site.export(scan_id, "x")["copied"] == 0
    assert site.images("x") == []
    damaged.unlink()
    assert all(site.served(name) for name in ALL)
    assert site.export(scan_id, "x")["copied"] == 3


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


def test_the_cli_export_and_its_report_use_the_same_block(site: Site, tmp_path: Path) -> None:
    flagged = site.scan("b.png")
    default_cache_dir().mkdir(parents=True, exist_ok=True)
    shutil.copy(site.cache / f"{flagged}.json", default_cache_dir())
    dest, report = tmp_path / "cli", tmp_path / "report.csv"
    args = ["scan", str(site.root), "--blur-threshold", "0", "--keep-similar", "--copy-to", str(dest)]
    result = CliRunner().invoke(cli_app, [*args, "--csv", str(report)])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in dest.glob("*.png")) == ["a.png", "c.png"]
    assert _report(report)["b.png"] == _report(dest / export_mod.REPORT_NAME)["b.png"] == ("False", "minor-exposed")
