"""A scan reads each file when a phase needs it, and checks it is still the file it scored (#316)."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import pytest
from conftest import _noise_image
from PIL import Image

from argus_curator import crops, nsfw, scanner
from argus_curator.imagedata import FileData, SourceChanged
from argus_curator.models import CropBox, CropConfig, FaceConfig, NsfwConfig, ScanConfig


def _folder(tmp_path: Path, n: int = 3) -> Path:
    root = tmp_path / "set"
    root.mkdir()
    for i in range(n):
        _noise_image(seed=i).save(root / f"{i}.png")
    return root


class _FakeNudeNet:
    def __init__(self) -> None:
        self.seen: dict[str, bytes] = {}

    def check(self, data: bytes, filename: str) -> Any:
        self.seen[filename] = data
        return None


def _scan(root: Path, monkeypatch: pytest.MonkeyPatch, after_scoring: Any = None) -> tuple[Any, _FakeNudeNet]:
    """Scan *root* with a NudeNet pass, running *after_scoring* between the two phases."""
    fake = _FakeNudeNet()
    monkeypatch.setenv("ARGUS_CURATOR_NUDENET_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(nsfw, "client", lambda: fake)

    def progress(event: dict[str, Any]) -> None:
        if after_scoring and event["phase"] == "scoring" and event["done"] == event["total"]:
            after_scoring()

    summary = scanner.scan_folder(
        root, cfg=ScanConfig(), faces_cfg=FaceConfig(enabled=False), nsfw_cfg=NsfwConfig(), progress=progress
    )
    return summary, fake


def test_a_scan_holds_no_file_bytes(tmp_path: Path) -> None:
    items = scanner._collect_files(_folder(tmp_path))
    assert [type(data) for _rel, _abs, data in items] == [FileData] * 3


def test_later_phases_read_the_same_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _folder(tmp_path)
    summary, fake = _scan(root, monkeypatch)
    assert fake.seen == {p.name: p.read_bytes() for p in root.iterdir()}
    assert [r.passed for r in summary.results] == [True] * 3


@pytest.mark.parametrize("how", ["rewritten", "deleted", "linked"])
def test_a_file_changed_during_a_scan_is_rejected_and_never_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    root = _folder(tmp_path)
    target = root / "1.png"
    outside = tmp_path / "outside.png"
    outside.write_bytes(target.read_bytes())  # the same bytes: only the link itself is wrong

    def change() -> None:
        if how == "rewritten":
            _noise_image(seed=99).save(target)
            return
        target.unlink()
        if how == "linked":
            target.symlink_to(outside)

    summary, fake = _scan(root, monkeypatch, change)

    rows = {r.rel_path: r for r in summary.results}
    assert not rows["1.png"].passed
    assert rows["1.png"].reject_reason.startswith("changed:")
    assert rows["0.png"].passed and rows["2.png"].passed
    assert set(fake.seen) == {"0.png", "2.png"}
    assert (summary.passed, summary.rejected) == (2, 1)


def test_a_cropped_file_is_cropped_again_on_each_read(tmp_path: Path) -> None:
    root = _folder(tmp_path, 1)
    items = scanner._collect_files(root)
    box = CropBox(left=0, top=0, right=600, bottom=500)
    data = crops.apply(items, CropConfig(enabled=True, boxes={"0.png": box})).items[0][2]

    assert isinstance(data, FileData)
    assert Image.open(io.BytesIO(data.read())).size == (600, 500)
    (root / "0.png").write_bytes(b"other")
    with pytest.raises(SourceChanged):
        data.read()
    assert items[0][2].changed.is_set()  # the scan sees it on whichever handle it holds


def test_a_parent_folder_swapped_for_a_link_is_not_followed(tmp_path: Path) -> None:
    inside, outside = tmp_path / "scan" / "sub", tmp_path / "outside"
    for folder in (inside, outside):
        folder.mkdir(parents=True)
        (folder / "a.png").write_bytes(b"same bytes")
    path = str((inside / "a.png").resolve())
    handle = FileData.open(path)
    assert handle.read() == b"same bytes"
    (inside / "a.png").unlink()
    inside.rmdir()
    inside.symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        FileData.open(path)
    with pytest.raises(SourceChanged):
        handle.read()


def test_macos_opens_once_so_the_folders_above_need_only_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``O_NOFOLLOW_ANY`` no parent folder is opened, which would need read permission on it."""
    path = tmp_path / "a.png"
    path.write_bytes(b"bytes")
    any_link, opened, real = 0x20000000, [], os.open

    def spy(target: str, flags: int) -> int:
        opened.append((target, flags))
        return real(target, os.O_RDONLY)

    monkeypatch.setattr(os, "O_NOFOLLOW_ANY", any_link, raising=False)
    monkeypatch.setattr(os, "open", spy)
    assert FileData.open(str(path)).read() == b"bytes"
    assert opened == [(str(path), os.O_RDONLY | any_link)] * 2


def test_open_no_links_refuses_filesystem_root() -> None:
    from argus_curator.imagedata import _open_no_links

    with pytest.raises(IsADirectoryError):
        _open_no_links("/")


def test_open_no_links_windows_fallback_refuses_intermediate_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    from argus_curator.imagedata import _open_no_links

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    target = real_dir / "a.png"
    target.write_bytes(b"secret")
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir, target_is_directory=True)

    monkeypatch.setattr(os, "O_NOFOLLOW_ANY", 0, raising=False)
    monkeypatch.setattr(os, "supports_dir_fd", frozenset())
    with pytest.raises(OSError) as exc:
        _open_no_links(str(link_dir / "a.png"))
    assert exc.value.errno == errno.ELOOP
