"""Deleting a link's row through the real scan, delete and image routes: a withheld verdict stays with the file."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from argus_curator import faces as faces_mod
from argus_curator import nsfw as nsfw_mod
from argus_curator.models import PersonDetection
from argus_curator.server.app import create_app
from argus_curator.store import ScanStore

MARK = (255, 0, 0)


class Site:
    """A source folder of one synthetic noise image and links to it, scanned with fake detectors.

    The fake nudity check reports the image by a marked strip on its left edge;
    the fake age check reads every image as young, but for the names in *no_age*.
    """

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root, self.cache = tmp_path / "set", tmp_path / "cache"
        (self.root / "sub").mkdir(parents=True)
        noise = Image.frombytes("L", (600, 600), random.Random(0).randbytes(360_000)).resize((1200, 1200), 0)
        image = noise.convert("RGB")
        image.paste(MARK, (0, 0, 50, 1200))
        self.original = self.root / "original.png"
        image.save(self.original)
        self.no_age: set[str] = set()
        self.age = 9.0
        self.nudity_down = False
        self.scan_id = ""
        site = self

        class _Nudity:
            url = "http://nudenet:8080/infer"

            def check(self, data: bytes, filename: str = "image") -> object:
                if site.nudity_down:
                    raise RuntimeError("down")
                with Image.open(io.BytesIO(data)) as img:
                    marked = img.convert("RGB").getpixel((1, 1)) == MARK
                hits = [{"class": "BUTTOCKS_EXPOSED", "score": 0.9, "box": [0, 0, 9, 9]}]
                return nsfw_mod.to_result(hits if marked else [])

        def fake_faces(results, items, cfg, progress=None, on_done=None):  # noqa: ANN001, ANN202
            for i, r in enumerate(results):
                years = None if r.rel_path in site.no_age else site.age
                r.people = [PersonDetection(bbox=[0, 0, 9, 9], det_score=0.9, age_years=years)]
                on_done(r, i + 1, len(results))
            return faces_mod.DetectedFaces([], [], [])

        monkeypatch.delenv("ARGUS_CURATOR_ALLOW_DELETE", raising=False)
        monkeypatch.delenv("ARGUS_CURATOR_DEVMODE", raising=False)
        monkeypatch.setenv(nsfw_mod.URL_ENV, "http://nudenet:8080")
        monkeypatch.setattr(nsfw_mod, "client", lambda: _Nudity())
        monkeypatch.setattr(faces_mod, "detect_faces", fake_faces)
        self.start()

    def start(self, **kwargs: Any) -> None:
        """A server over the same cache: again, for a restart."""
        kwargs = {"export_root": str(self.root.parent / "out"), **kwargs}
        self.client = TestClient(
            create_app(open_without_token=True, cache_dir=str(self.cache), source_root=str(self.root), **kwargs)
        )

    def link(self, name: str, to: str = "original.png") -> Path:
        path = self.root / name
        path.symlink_to(to)
        return path

    def scan(self, differs: str | None = None) -> dict[str, dict[str, Any]]:
        """Scan the folder. *differs*: how the original's own row comes to read clean."""
        body: dict[str, Any] = {
            "folder": "",
            "config": {"blur_threshold": 0.0, "cluster_distance": -1},
            "faces": {"enabled": True},
        }
        if differs == "crop":
            box = {"left": 60, "top": 0, "right": 1200, "bottom": 1200}
            body["crops"] = {"enabled": True, "boxes": {"original.png": box}}
        elif differs == "age":
            self.no_age = {"original.png"}
        resp = self.client.post("/scan/folder", json=body)
        assert resp.status_code == 200, resp.text
        self.scan_id = resp.json()["scan_id"]
        return {r["rel_path"]: r for r in resp.json()["results"]}

    def delete(self, *paths: str) -> Any:
        return self.client.post(f"/scan/{self.scan_id}/delete", json={"rel_paths": list(paths)})

    def image(self, name: str = "original.png") -> int:
        return self.client.get("/image", params={"path": name}).status_code

    def thumb(self, name: str = "original.png") -> bytes:
        resp = self.client.get("/thumb", params={"path": name})
        assert resp.status_code == 200
        return resp.content

    def rows(self) -> dict[str, dict[str, Any]]:
        return {r["rel_path"]: r for r in self.client.get(f"/scan/{self.scan_id}").json()["results"]}

    def kept(self) -> dict[str, str]:
        """``rel_path`` -> keep reason of the rows a named selection asks for and is refused."""
        body = {"scan_id": self.scan_id, "dest": "x", "filter": {"mode": "selection", "selection": list(self.rows())}}
        resp = self.client.post(f"/scan/{self.scan_id}/select", json=body)
        assert resp.status_code == 200, resp.text
        return {r["rel_path"]: "kept" if r["kept"] else r["keep_reason"] for r in resp.json()["rows"]}


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Site:
    return Site(tmp_path, monkeypatch)


@pytest.mark.parametrize("differs", ["crop", "age"])
def test_a_withheld_verdict_stays_with_the_file_when_its_link_row_is_deleted(site: Site, differs: str) -> None:
    link = site.link("link.png")
    site.scan(differs)
    assert site.image() == 403
    blurred = site.thumb()

    assert site.delete("link.png").status_code == 200
    assert not link.is_symlink() and site.original.exists()
    assert list(site.rows()) == ["original.png"]
    assert site.image() == 403 and site.thumb() == blurred
    assert site.kept() == {"original.png": "minor-exposed"}

    site.start()  # a restart reads it from disk
    assert site.image() == 403 and site.thumb() == blurred
    first = site.scan_id
    site.scan(differs)  # a new scan beside the saved one does not clear it
    assert site.image() == 403

    # The file can still be deleted without --allow-delete, as the link's row allowed.
    site.scan_id = first
    assert site.delete("original.png").status_code == 200
    assert not site.original.exists()


def test_every_link_and_chain_to_the_file_keeps_the_verdict(site: Site) -> None:
    site.link("a.png")
    site.link("sub/b.png", "../a.png")  # a chain: b -> a -> original
    site.link("c.png")
    site.no_age = {"original.png", "c.png"}
    site.scan()
    for name in ("a.png", "sub/b.png"):  # deleting a leaves b dangling
        site.delete(name)
        assert site.original.exists() and site.image() == 403
        assert site.kept()["original.png"] == site.kept()["c.png"] == "minor-exposed"
    assert site.delete("c.png").status_code == 200
    assert site.image() == 403
    assert site.delete("original.png").status_code == 200


def test_a_file_with_no_row_gets_the_links_row(site: Site) -> None:
    site.link("link.png")
    site.scan()
    store = ScanStore(str(site.cache))
    summary = store.load(site.scan_id)
    assert summary is not None
    summary.results = [r for r in summary.results if r.rel_path == "link.png"]
    summary.total = 1
    store.save(summary)

    resp = site.delete("link.png")
    assert resp.status_code == 200 and resp.json()["total"] == 1
    assert list(site.rows()) == ["original.png"]
    assert site.image() == 403
    assert site.delete("original.png").status_code == 200
    assert not site.original.exists() and site.rows() == {}


def test_a_failed_check_on_the_link_stays_with_the_file(site: Site) -> None:
    site.start(allow_delete=True)
    site.link("link.png")
    site.nudity_down = True
    site.scan("age")
    assert site.image() == 403
    assert site.delete("link.png").status_code == 200
    assert site.image() == 403 and site.kept() == {"original.png": "minor-unchecked"}
    # As for the link's own row: an unchecked image is deleted only with the gate.
    site.start()
    assert site.delete("original.png").status_code == 403


@pytest.mark.parametrize("fails", ["save", "unlink"])
def test_a_failure_between_the_two_writes_leaves_the_file_withheld(
    site: Site, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    link = site.link("link.png")
    site.scan("age")

    def broken(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(*((ScanStore, "save") if fails == "save" else (Path, "unlink")), broken)
        assert site.delete("link.png").status_code == (409 if fails == "save" else 400)
    assert link.is_symlink() and site.original.exists()
    assert set(site.rows()) == {"link.png", "original.png"}
    assert (site.rows()["original.png"]["carried_verdict"] is None) == (fails == "save")
    site.start()
    assert site.image() == 403


def test_deleting_a_link_since_pointed_elsewhere_keeps_both_its_files_withheld(site: Site) -> None:
    """A row withholds the file the scan read and the file its path leads to now. Deleting it releases neither."""
    link = site.link("link.png")
    site.scan("age")
    for name in ("other.png", "unrelated.png"):  # neither is in the scan
        Image.new("RGB", (64, 64)).save(site.root / name)
    link.unlink()
    link.symlink_to("other.png")
    files = ("original.png", "other.png", "unrelated.png")
    assert [site.image(name) for name in files] == [403, 403, 200]
    assert site.delete("link.png").status_code == 200
    assert [site.image(name) for name in files] == [403, 403, 200]


def test_a_link_out_of_the_root_is_refused_and_changes_nothing(site: Site, tmp_path: Path) -> None:
    link = site.link("link.png")
    site.scan("age")
    outside = tmp_path / "outside.png"
    Image.new("RGB", (64, 64)).save(outside)
    link.unlink()
    link.symlink_to(outside)
    before = site.rows()
    assert site.delete("link.png").status_code == 400
    assert link.is_symlink() and outside.exists() and site.rows() == before
    assert site.image() == 403


def test_a_link_with_no_verdict_carries_none(site: Site) -> None:
    site.link("link.png")
    site.age = 30.0
    site.start(allow_delete=True)
    site.scan()
    assert site.delete("link.png").status_code == 200
    assert site.image() == 200
    assert site.rows()["original.png"]["carried_verdict"] is None


def test_the_overlap_rule_does_not_apply_a_verdict_only_frame_gives() -> None:
    from argus_curator.models import CarriedVerdict, ImageResult
    from argus_curator.selection import minor_withheld

    row = ImageResult(rel_path="a.png", abs_path="/a.png", carried_verdict=CarriedVerdict(exposed=["frame"]))
    assert minor_withheld(row, "frame") and not minor_withheld(row, "overlap")


def test_a_carried_verdict_holds_for_select_and_export_from_every_scan(site: Site) -> None:
    """Deleting a link's row leaves the file withheld for the scan it was in, another scan, and a rescan."""
    (site.root.parent / "out").mkdir()
    site.link("link.png")
    site.scan(differs="age")
    flagged = site.scan_id
    site.no_age = {"original.png", "link.png"}
    site.scan()
    clean = site.scan_id
    site.scan_id = flagged
    assert site.delete("link.png").status_code == 200
    site.scan()
    assert site.original.exists() and site.image() == 403
    for scan_id in (flagged, clean, site.scan_id):
        rows = site.client.post(f"/scan/{scan_id}/select", json={"min_score": 0.0}).json()["rows"]
        assert {r["rel_path"]: r["keep_reason"] for r in rows}["original.png"] == "minor-exposed"
        for body in ({}, {"selection": ["original.png"]}):
            request = {"scan_id": scan_id, "dest": scan_id, "min_score": 0.0, **body}
            resp = site.client.post("/export", json=request)
            assert resp.status_code == 200 and resp.json()["copied"] == 0
