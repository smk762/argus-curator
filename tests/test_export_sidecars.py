"""Export: carrying sidecars with their images (carry_sidecars) and the run_stats.json file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from argus_cortex.xmp import XmpData, read_xmp, sidecar_path, write_xmp
from pydantic import ValidationError

from argus_curator import export as export_mod
from argus_curator import export_io, scan_folder
from argus_curator.export import MANIFEST_NAME, RUN_STATS_NAME, export_selection
from argus_curator.export_io import plan_dest_paths
from argus_curator.models import (
    RUN_STATS_MAX_BYTES,
    ExportRequest,
    ExportResult,
    ImageResult,
    NsfwResult,
    ScanSummary,
)


def _image(path: Path, rel: str | None = None, nsfw: NsfwResult | None = None) -> ImageResult:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG not really " + path.name.encode())
    return ImageResult(
        rel_path=rel or path.name, abs_path=str(path), score=1.0, passed=True, width=100, height=100, nsfw=nsfw
    )


def _summary(tmp_path: Path, results: list[ImageResult]) -> ScanSummary:
    empty = tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    return scan_folder(empty).model_copy(update={"results": results})


def _with_sidecars(img: ImageResult) -> dict[str, Path]:
    """Write a caption, both XMP namings and a JSON sidecar beside *img*."""
    src = Path(img.abs_path)
    write_xmp(src, XmpData(keywords=["lens"], description="from lens"))
    sides = {
        "txt": src.with_suffix(".txt"),
        "file_xmp": sidecar_path(src),
        "stem_xmp": src.with_suffix(".xmp"),
        "json": src.with_suffix(".json"),
    }
    sides["txt"].write_text("a caption")
    sides["stem_xmp"].write_text(sides["file_xmp"].read_text().replace("from lens", "from lightroom"))
    sides["json"].write_text('{"k": 1}')
    return sides


@pytest.mark.parametrize("mode", ["copy", "move", "symlink"])
def test_sidecars_travel_with_their_image(tmp_path: Path, mode: str) -> None:
    img = _image(tmp_path / "src" / "sub" / "photo.png", rel="sub/photo.png")
    sides = _with_sidecars(img)
    contents = {k: p.read_bytes() for k, p in sides.items()}
    dest = tmp_path / "out"

    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), mode=mode, min_score=0.0, carry_sidecars=True),
    )

    assert result.copied == 1 and result.sidecars_carried == 4 and result.sidecars_failed == 0
    out = dest / "sub" / "photo.png"
    expected = {
        "txt": out.with_suffix(".txt"),
        "file_xmp": sidecar_path(out),
        "stem_xmp": out.with_suffix(".xmp"),
        "json": out.with_suffix(".json"),
    }
    for key, path in expected.items():
        assert path.read_bytes() == contents[key], key
        # Sidecars are copied even under symlink: they are a write path, the image is not.
        assert not path.is_symlink()
        # Under move nothing is left behind in the source folder.
        assert sides[key].exists() is (mode != "move")


def test_without_carry_sidecars_stay_put(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.png")
    sides = _with_sidecars(img)
    dest = tmp_path / "out"
    result = export_selection(
        _summary(tmp_path, [img]), ExportRequest(scan_id="s", dest=str(dest), mode="move", min_score=0.0)
    )
    assert result.copied == 1 and result.sidecars_carried == 0
    assert all(p.exists() for p in sides.values())
    assert not (dest / "photo.txt").exists()


def test_only_existing_sidecars_are_carried(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.png")
    Path(img.abs_path).with_suffix(".txt").write_text("caption only")
    dest = tmp_path / "out"
    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), min_score=0.0, carry_sidecars=True),
    )
    assert result.sidecars_carried == 1
    assert (dest / "photo.txt").read_text() == "caption only"
    assert sorted(p.name for p in dest.iterdir() if p.name.startswith("photo")) == ["photo.png", "photo.txt"]


def test_flattened_sidecars_follow_the_de_collided_name(tmp_path: Path) -> None:
    src = tmp_path / "src"
    a = _image(src / "a" / "img.png", rel="a/img.png")
    b = _image(src / "b" / "img.png", rel="b/img.png")
    for img, caption in ((a, "caption a"), (b, "caption b")):
        Path(img.abs_path).with_suffix(".txt").write_text(caption)
        sidecar_path(img.abs_path).write_text(f"<xmp {caption}>")
    dest = tmp_path / "flat"

    result = export_selection(
        _summary(tmp_path, [a, b]),
        ExportRequest(
            scan_id="s", dest=str(dest), mode="move", min_score=0.0, preserve_structure=False, carry_sidecars=True
        ),
    )

    assert result.copied == 2 and result.sidecars_carried == 4
    assert not (dest / "img.txt").exists() and not (dest / "img.png.xmp").exists()
    for rel, caption in (("a/img.png", "caption a"), ("b/img.png", "caption b")):
        out = dest / result.exported_paths[rel]
        assert out.name != "img.png"
        assert out.with_suffix(".txt").read_text() == caption
        assert sidecar_path(out).read_text() == f"<xmp {caption}>"


def test_an_existing_destination_sidecar_is_replaced_like_the_image(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.png")
    Path(img.abs_path).with_suffix(".txt").write_text("new caption")
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "photo.png").write_bytes(b"old image")
    (dest / "photo.txt").write_text("old caption")
    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), min_score=0.0, carry_sidecars=True),
    )
    assert result.sidecars_carried == 1
    assert (dest / "photo.png").read_bytes() == Path(img.abs_path).read_bytes()
    assert (dest / "photo.txt").read_text() == "new caption"


def test_copy_mode_replaces_a_differing_destination_sidecar(tmp_path: Path) -> None:
    """In copy/symlink mode a pre-existing destination sidecar is always replaced, even if it differs."""
    img = _image(tmp_path / "src" / "photo.png")
    Path(img.abs_path).with_suffix(".txt").write_text("new caption")
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "photo.png").write_bytes(b"old image")
    (dest / "photo.txt").write_text("old caption")
    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), min_score=0.0, carry_sidecars=True),
    )
    assert result.sidecars_carried == 1
    # The destination sidecar is replaced with the source's content.
    assert (dest / "photo.txt").read_text() == "new caption"


def test_move_mode_conflicts_on_a_differing_destination_sidecar(tmp_path: Path) -> None:
    """In move mode a pre-existing destination sidecar that differs from the source's causes a conflict."""
    img = _image(tmp_path / "src" / "photo.png")
    Path(img.abs_path).with_suffix(".txt").write_text("new caption")
    dest = tmp_path / "out"
    dest.mkdir()
    # Keep the destination image absent so only the differing destination sidecar can trigger the conflict.
    (dest / "photo.txt").write_text("old caption")
    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), mode="move", min_score=0.0, carry_sidecars=True),
    )
    # The move is refused: image and sidecar stay in source, reported as conflict.
    assert result.copied == 0 and result.skipped == 1
    assert len(result.conflicts) == 1
    assert result.conflicts[0].source == "photo.png"
    assert not (dest / "photo.png").exists()  # image never landed
    assert (dest / "photo.txt").read_text() == "old caption"  # destination sidecar untouched
    assert Path(img.abs_path).exists()  # image stayed in source
    assert Path(img.abs_path).with_suffix(".txt").exists()  # sidecar stayed in source
    assert (dest / "photo.txt").read_text() == "old caption"


def test_a_failed_sidecar_does_not_undo_the_image(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.png")
    Path(img.abs_path).with_suffix(".txt").write_text("caption")
    Path(img.abs_path).with_suffix(".json").write_text("{}")
    dest = tmp_path / "out"
    # A directory where the caption should land: the copy fails, the image stays.
    (dest / "photo.txt").mkdir(parents=True)
    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), min_score=0.0, carry_sidecars=True),
    )
    assert result.copied == 1 and result.exported_paths == {"photo.png": "photo.png"}
    assert result.sidecars_carried == 1 and result.sidecars_failed == 1
    assert (dest / "photo.json").exists()
    assert json.loads((dest / "manifest.jsonl").read_text())["rel_path"] == "photo.png"


def test_a_merge_that_fails_with_no_seed_leaves_no_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, dst = tmp_path / "src.png", tmp_path / "dst.png"
    src.write_bytes(b"src")
    dst.write_bytes(b"dst")

    def half_written(path: Path, data: XmpData) -> None:
        sidecar_path(path).write_text("<x:xmpmeta")  # truncated
        raise OSError("disk full")

    monkeypatch.setattr(export_mod, "write_xmp", half_written)
    with pytest.raises(OSError, match="disk full"):
        export_mod._write_export_sidecar(src, dst, XmpData(content_rating="safe"))
    assert not sidecar_path(dst).exists()


@pytest.mark.parametrize("lightroom", [False, True])
def test_write_xmp_merges_onto_the_carried_sidecar_under_move(tmp_path: Path, lightroom: bool) -> None:
    img = _image(tmp_path / "src" / "photo.png", nsfw=NsfwResult(labels={"BUTTOCKS_COVERED": 0.4}, exposed_score=0.4))
    src = Path(img.abs_path)
    write_xmp(src, XmpData(keywords=["lens"], description="from lens", rating=4))
    seed = sidecar_path(src)
    if lightroom:  # only a Lightroom-named <stem>.xmp beside the source
        seed = seed.rename(src.with_suffix(".xmp"))
    dest = tmp_path / "out"

    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), mode="move", min_score=0.0, carry_sidecars=True, write_xmp=True),
    )

    assert result.copied == 1 and result.sidecars_carried == 1 and result.xmp_written == 1
    out = read_xmp(dest / "photo.png")
    # The source sidecar's content plus curator's data, in one file.
    assert out.keywords == ["lens"] and out.description == "from lens" and out.rating == 4
    assert out.content_rating == "suggestive"
    # Nothing left behind in the source folder.
    assert not src.exists() and not seed.exists()
    assert not sidecar_path(src).exists() and not src.with_suffix(".xmp").exists()


def test_writing_a_caption_into_a_symlink_export_leaves_the_source_alone(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.png")
    sides = _with_sidecars(img)
    dest = tmp_path / "out"
    export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), mode="symlink", min_score=0.0, carry_sidecars=True),
    )
    assert (dest / "photo.png").is_symlink()
    # What argus-lens does after captioning the manifest.
    (dest / "photo.txt").write_text("new caption")
    (dest / "photo.json").write_text('{"k": 2}')
    assert sides["txt"].read_text() == "a caption"
    assert sides["json"].read_text() == '{"k": 1}'


def test_write_xmp_in_a_symlink_export_leaves_the_source_alone(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.png", nsfw=NsfwResult(labels={}, exposed_score=0.0))
    write_xmp(img.abs_path, XmpData(description="from lens"))
    before = sidecar_path(img.abs_path).read_bytes()
    dest = tmp_path / "out"
    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), mode="symlink", min_score=0.0, carry_sidecars=True, write_xmp=True),
    )
    assert result.xmp_written == 1
    merged = sidecar_path(dest / "photo.png")
    assert not merged.is_symlink()
    assert read_xmp(dest / "photo.png").content_rating == "safe"
    assert read_xmp(dest / "photo.png").description == "from lens"
    assert sidecar_path(img.abs_path).read_bytes() == before


def test_run_stats_written_beside_the_manifest(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.png")
    dest = tmp_path / "out"
    stats = {"session": "abc", "kept": 1, "nested": {"ünïcode": [1, 2]}}
    result = export_selection(
        _summary(tmp_path, [img]), ExportRequest(scan_id="s", dest=str(dest), min_score=0.0, run_stats=stats)
    )
    path = dest / RUN_STATS_NAME
    assert result.run_stats_path == str(path)
    assert json.loads(path.read_text(encoding="utf-8")) == stats
    assert "\n  " in path.read_text(encoding="utf-8")  # pretty-printed


def test_run_stats_not_written_when_nothing_was_exported(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    result = export_selection(
        _summary(tmp_path, []),
        ExportRequest(scan_id="s", dest=str(dest), min_score=0.0, write_manifest=False, run_stats={"a": 1}),
    )
    assert result.run_stats_path is None and not dest.exists()
    # With a manifest the folder exists anyway, so the stats go with it.
    result = export_selection(
        _summary(tmp_path, []), ExportRequest(scan_id="s", dest=str(dest), min_score=0.0, run_stats={"a": 1})
    )
    assert result.run_stats_path == str(dest / RUN_STATS_NAME)


def test_run_stats_absent_by_default(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.png")
    dest = tmp_path / "out"
    result = export_selection(_summary(tmp_path, [img]), ExportRequest(scan_id="s", dest=str(dest), min_score=0.0))
    assert result.run_stats_path is None and not (dest / RUN_STATS_NAME).exists()


def test_run_stats_size_is_capped() -> None:
    ExportRequest(dest="x", run_stats={"blob": "x" * (RUN_STATS_MAX_BYTES - 100)})
    with pytest.raises(ValidationError, match="run_stats"):
        ExportRequest(dest="x", run_stats={"blob": "x" * RUN_STATS_MAX_BYTES})


def test_flattened_carry_decollides_on_stem(tmp_path: Path) -> None:
    """a/IMG.jpg and b/IMG.png flatten to distinct basenames but would share IMG.txt."""
    sel = [ImageResult(rel_path=p, abs_path=str(tmp_path / p)) for p in ("a/IMG.jpg", "b/IMG.png")]
    assert plan_dest_paths(sel, preserve_structure=False) == {"a/IMG.jpg": "IMG.jpg", "b/IMG.png": "IMG.png"}
    dests = plan_dest_paths(sel, preserve_structure=False, by_stem=True)
    stems = {Path(d).stem.casefold() for d in dests.values()}
    assert len(stems) == 2


def test_structured_carry_decollides_on_stem_within_a_folder(tmp_path: Path) -> None:
    """a/IMG.jpg and a/IMG.png keep their folder but would share a/IMG.txt."""
    rels = ("a/IMG.jpg", "a/IMG.png", "b/IMG.jpg", "IMG.jpg", "img.png")
    sel = [ImageResult(rel_path=p, abs_path=str(tmp_path / p)) for p in rels]
    dests = plan_dest_paths(sel, preserve_structure=True, by_stem=True)
    # A folder's lone name keeps its rel_path; colliding ones stay in their folder.
    assert dests["b/IMG.jpg"] == "b/IMG.jpg"
    assert all(str(Path(dests[rel]).parent) == str(Path(rel).parent) for rel in rels)
    places = {(str(Path(d).parent), Path(d).stem.casefold()) for d in dests.values()}
    assert len(places) == len(rels)


def test_run_stats_rejects_nan() -> None:
    with pytest.raises(ValidationError):
        ExportRequest(dest="/tmp/x", run_stats={"ratio": float("nan")})


def _shared_pair(tmp_path: Path) -> tuple[ImageResult, ImageResult, Path]:
    """Two images in one folder that share photo.txt."""
    first = _image(tmp_path / "src" / "photo.jpg")
    second = _image(tmp_path / "src" / "photo.png")
    side = tmp_path / "src" / "photo.txt"
    side.write_text("shared caption")
    return first, second, side


def _move(tmp_path: Path, images: list[ImageResult], dest: Path) -> ExportResult:
    return export_selection(
        _summary(tmp_path, images),
        ExportRequest(
            scan_id="s",
            dest=str(dest),
            mode="move",
            min_score=0.0,
            keep_similar=True,
            preserve_structure=False,
            carry_sidecars=True,
        ),
    )


def test_move_gives_a_shared_sidecar_to_every_image(tmp_path: Path) -> None:
    first, second, side = _shared_pair(tmp_path)
    dest = tmp_path / "out"

    result = _move(tmp_path, [first, second], dest)

    assert result.copied == 2 and result.sidecars_carried == 2 and result.sidecars_failed == 0
    for exported in result.exported_paths.values():
        assert (dest / exported).with_suffix(".txt").read_text() == "shared caption"
    assert not side.exists()  # the last image took the original


@pytest.mark.parametrize("own", ["none", "different", "left behind"])
@pytest.mark.parametrize("name", ["photo.txt", "photo.json", "photo.xmp", "photo.jpg.xmp"])
def test_an_image_never_moves_beside_another_images_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, own: str
) -> None:
    """There it would read as this image's, and lens captioning or curator's XMP merge would write over it."""
    img = _image(tmp_path / "src" / "photo.jpg", nsfw=NsfwResult(labels={"BUTTOCKS_COVERED": 0.4}, exposed_score=0.4))
    other = _image(tmp_path / "src" / "other.jpg")
    mine, theirs = tmp_path / "src" / name, tmp_path / "out" / name
    theirs.parent.mkdir()
    theirs.write_text("the only copy")
    if own != "none":
        mine.write_text("this image's")
    captioned: list[str] = []
    monkeypatch.setattr(
        export_mod, "_post_manifest_to_lens", lambda path, url: bool(captioned.append(path.read_text())) or True
    )
    result = export_selection(
        _summary(tmp_path, [img, other]),
        ExportRequest(
            scan_id="s",
            dest=str(theirs.parent),
            mode="move",
            min_score=0.0,
            keep_similar=True,
            carry_sidecars=own != "left behind",
            write_xmp=True,
            caption_url="http://lens/caption/manifest",
        ),
    )

    assert list(result.exported_paths) == ["other.jpg"] and result.skipped == 1
    assert [(c.source, c.kept) for c in result.conflicts] == [("photo.jpg", name)]
    assert theirs.read_text() == "the only copy" and Path(img.abs_path).is_file()
    assert own == "none" or mine.read_text() == "this image's"
    assert len(captioned) == 1 and "photo.jpg" not in captioned[0]  # so lens never writes its caption


def test_an_image_moves_beside_a_sidecar_that_is_the_same_as_its_own(tmp_path: Path) -> None:
    img = _image(tmp_path / "src" / "photo.jpg")
    (tmp_path / "src" / "photo.txt").write_text("caption")
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "photo.txt").write_text("caption")
    result = _move(tmp_path, [img], dest)
    assert (result.copied, result.sidecars_carried, result.conflicts) == (1, 1, [])


def test_move_refuses_when_source_sidecar_links_to_destinations_sidecar(tmp_path: Path) -> None:
    """A source sidecar linking at dest's sidecar is not 'moved onto itself' and must refuse the split move."""
    img = _image(tmp_path / "src" / "photo.jpg")
    dest = tmp_path / "out"
    dest.mkdir()
    kept = dest / "photo.txt"
    kept.write_text("the only copy")
    (tmp_path / "src" / "photo.txt").symlink_to(kept)

    result = _move(tmp_path, [img], dest)
    assert (result.copied, result.skipped, result.sidecars_carried) == (0, 1, 0)
    assert [(c.source, c.kept) for c in result.conflicts] == [("photo.jpg", "photo.txt")]
    assert not (dest / "photo.jpg").exists() and Path(img.abs_path).is_file()
    assert not kept.is_symlink() and kept.read_text() == "the only copy"


@pytest.mark.parametrize("kind", ["foreign", "dangling"])
def test_move_refuses_when_destination_sidecar_is_a_symlink(tmp_path: Path, kind: str) -> None:
    """A symlink at the destination sidecar path must not bypass split-move conflict detection."""
    img = _image(tmp_path / "src" / "photo.jpg")
    (tmp_path / "src" / "photo.txt").write_text("this image's caption")
    dest = tmp_path / "out"
    dest.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    target = other / "foreign.txt"
    if kind == "foreign":
        target.write_text("foreign caption")
    (dest / "photo.txt").symlink_to(target)

    result = _move(tmp_path, [img], dest)
    assert (result.copied, result.skipped, result.sidecars_carried) == (0, 1, 0)
    assert [(c.source, c.kept) for c in result.conflicts] == [("photo.jpg", "photo.txt")]
    assert not (dest / "photo.jpg").exists() and Path(img.abs_path).is_file()
    assert (dest / "photo.txt").is_symlink()
    if kind == "foreign":
        assert target.read_text() == "foreign caption"


@pytest.mark.parametrize("name", ["photo.txt", "photo.json", "photo.xmp", "photo.jpg.xmp"])
def test_move_refuses_foreign_sidecar_beside_self_symlink(tmp_path: Path, name: str) -> None:
    """A self-symlink destination must still run sidecar conflict checks."""
    import os

    real = tmp_path / "real" / "photo.jpg"
    real.parent.mkdir()
    real.write_bytes(b"real image")
    src = tmp_path / "src" / "photo.jpg"
    src.parent.mkdir()
    src.symlink_to(real)
    img = ImageResult(rel_path="photo.jpg", abs_path=str(src), score=1.0, passed=True, width=100, height=100)
    dest = tmp_path / "out"
    dest.mkdir()
    dst = dest / "photo.jpg"
    os.link(src, dst, follow_symlinks=False)
    assert dst.is_symlink() and export_io._same_entry(src, dst)
    foreign = dest / name
    foreign.write_text("foreign sidecar")

    result = _move(tmp_path, [img], dest)
    assert (result.copied, result.skipped, result.sidecars_carried) == (0, 1, 0)
    assert [(c.source, c.kept) for c in result.conflicts] == [("photo.jpg", name)]
    assert src.is_symlink() and dst.is_symlink()
    assert foreign.read_text() == "foreign sidecar"


@pytest.mark.parametrize("kind", ["foreign", "dangling"])
def test_move_refuses_symlink_sidecar_beside_self_symlink(tmp_path: Path, kind: str) -> None:
    """A foreign or dangling symlink sidecar beside a self-symlink destination is still a conflict."""
    import os

    real = tmp_path / "real" / "photo.jpg"
    real.parent.mkdir()
    real.write_bytes(b"real image")
    src = tmp_path / "src" / "photo.jpg"
    src.parent.mkdir()
    src.symlink_to(real)
    img = ImageResult(rel_path="photo.jpg", abs_path=str(src), score=1.0, passed=True, width=100, height=100)
    dest = tmp_path / "out"
    dest.mkdir()
    dst = dest / "photo.jpg"
    os.link(src, dst, follow_symlinks=False)
    assert dst.is_symlink() and export_io._same_entry(src, dst)
    other = tmp_path / "other"
    other.mkdir()
    target = other / "foreign.txt"
    if kind == "foreign":
        target.write_text("foreign caption")
    (dest / "photo.txt").symlink_to(target)

    result = _move(tmp_path, [img], dest)
    assert (result.copied, result.skipped, result.sidecars_carried) == (0, 1, 0)
    assert [(c.source, c.kept) for c in result.conflicts] == [("photo.jpg", "photo.txt")]
    assert (dest / "photo.txt").is_symlink()
    if kind == "foreign":
        assert target.read_text() == "foreign caption"


def test_move_refuses_regular_sidecar_when_self_symlink_reached_through_parent_link(tmp_path: Path) -> None:
    """Moving a symlink onto itself through a parent symlink still refuses a regular source sidecar."""
    real = tmp_path / "real" / "photo.jpg"
    real.parent.mkdir()
    real.write_bytes(b"real image")
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src = src_dir / "photo.jpg"
    src.symlink_to(real)
    side = src_dir / "photo.txt"
    side.write_text("source caption")
    img = ImageResult(rel_path="photo.jpg", abs_path=str(src), score=1.0, passed=True, width=100, height=100)
    dest = tmp_path / "out"
    dest.symlink_to(src_dir)
    assert (dest / "photo.jpg").is_symlink() and export_io._same_entry(src, dest / "photo.jpg")

    result = _move(tmp_path, [img], dest)
    assert (result.copied, result.skipped, result.sidecars_carried) == (0, 1, 0)
    assert [(c.source, c.kept) for c in result.conflicts] == [("photo.jpg", "photo.txt")]
    assert src.is_symlink() and side.read_text() == "source caption"


def test_move_counts_down_a_sidecar_three_images_share(tmp_path: Path) -> None:
    first, second, side = _shared_pair(tmp_path)
    third = _image(tmp_path / "src" / "photo.webp")
    dest = tmp_path / "out"

    result = _move(tmp_path, [first, second, third], dest)

    assert result.sidecars_carried == 3 and not side.exists()
    for exported in result.exported_paths.values():
        assert (dest / exported).with_suffix(".txt").read_text() == "shared caption"


def test_move_leaves_a_shared_sidecar_for_an_image_that_stayed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, second, side = _shared_pair(tmp_path)
    real = export_io.transfer_one

    def stuck(src: Path, dst: Path, mode: str) -> None:
        if src.name == "photo.jpg":
            raise OSError("stuck")
        real(src, dst, mode)

    monkeypatch.setattr(export_mod, "transfer_one", stuck)
    dest = tmp_path / "out"

    result = _move(tmp_path, [first, second], dest)

    assert result.copied == 1 and result.skipped == 1
    assert Path(first.abs_path).exists() and side.read_text() == "shared caption"
    assert (dest / result.exported_paths["photo.png"]).with_suffix(".txt").read_text() == "shared caption"


def test_move_keeps_a_shared_sidecar_that_failed_to_reach_an_image(tmp_path: Path) -> None:
    first, second, side = _shared_pair(tmp_path)
    dest = tmp_path / "out"
    names = plan_dest_paths([first, second], preserve_structure=False, by_stem=True)
    (dest / names["photo.jpg"]).with_suffix(".txt").mkdir(parents=True)

    result = _move(tmp_path, [first, second], dest)

    assert result.copied == 2 and result.sidecars_carried == 1 and result.sidecars_failed == 1
    assert side.read_text() == "shared caption"


@pytest.mark.parametrize("gone", ["photo.jpg", "photo.png"])
def test_move_does_not_keep_a_shared_sidecar_for_an_image_already_gone(tmp_path: Path, gone: str) -> None:
    first, second, side = _shared_pair(tmp_path)
    (tmp_path / "src" / gone).unlink()
    dest = tmp_path / "out"

    result = _move(tmp_path, [first, second], dest)

    assert result.copied == 1 and result.skipped == 1 and result.sidecars_carried == 1
    assert not side.exists()
    (exported,) = result.exported_paths.values()
    assert (dest / exported).with_suffix(".txt").read_text() == "shared caption"


@pytest.mark.parametrize("preserve", [False, True])
def test_run_stats_does_not_overwrite_a_carried_sidecar(tmp_path: Path, preserve: bool) -> None:
    img = _image(tmp_path / "src" / "run_stats.png")
    Path(img.abs_path).with_suffix(".json").write_text('{"mine": 1}')
    dest = tmp_path / "out"

    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(
            scan_id="s",
            dest=str(dest),
            min_score=0.0,
            preserve_structure=preserve,
            carry_sidecars=True,
            run_stats={"client": True},
        ),
    )

    exported = result.exported_paths["run_stats.png"]
    assert exported != "run_stats.png" and (dest / exported).is_file()
    assert json.loads((dest / exported).with_suffix(".json").read_text()) == {"mine": 1}
    assert json.loads((dest / RUN_STATS_NAME).read_text()) == {"client": True}
    assert [json.loads(line)["exported_path"] for line in (dest / MANIFEST_NAME).read_text().splitlines()] == [exported]


@pytest.mark.parametrize("name", ["run_stats.png", "RUN_STATS.png", "manifest.png", "curation_report.png"])
def test_reserved_stems_are_suffixed_only_when_sidecars_are_carried(tmp_path: Path, name: str) -> None:
    sel = [ImageResult(rel_path=name, abs_path=str(tmp_path / name))]
    assert plan_dest_paths(sel, preserve_structure=False) == {name: name}
    assert plan_dest_paths(sel, preserve_structure=True) == {name: name}
    assert plan_dest_paths(sel, preserve_structure=False, by_stem=True)[name] != name
    assert plan_dest_paths(sel, preserve_structure=True, by_stem=True)[name] != name


def test_a_reserved_stem_in_a_subfolder_keeps_its_path(tmp_path: Path) -> None:
    sel = [ImageResult(rel_path="sub/run_stats.png", abs_path=str(tmp_path / "x"))]
    assert plan_dest_paths(sel, preserve_structure=True, by_stem=True) == {"sub/run_stats.png": "sub/run_stats.png"}


def test_moved_names_what_left_even_when_the_export_then_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img = _image(tmp_path / "src" / "a.png")
    missing = ImageResult(rel_path="gone.png", abs_path=str(tmp_path / "src" / "gone.png"), score=1.0, passed=True)

    def disk_full(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(export_mod, "write_report", disk_full)
    moved: list[str] = []
    with pytest.raises(OSError, match="disk full"):
        export_selection(
            _summary(tmp_path, [img, missing]),
            ExportRequest(scan_id="s", dest=str(tmp_path / "out"), mode="move", min_score=0.0, keep_similar=True),
            moved=moved,
        )
    assert moved == ["a.png"]


def test_moved_stays_empty_for_a_copy(tmp_path: Path) -> None:
    moved: list[str] = []
    export_selection(
        _summary(tmp_path, [_image(tmp_path / "src" / "a.png")]),
        ExportRequest(scan_id="s", dest=str(tmp_path / "out"), min_score=0.0),
        moved=moved,
    )
    assert moved == []


def test_move_leaves_a_shared_sidecar_for_an_image_not_selected(tmp_path: Path) -> None:
    first, second, side = _shared_pair(tmp_path)
    dest = tmp_path / "out"
    export_selection(
        _summary(tmp_path, [first, second]),
        ExportRequest(
            scan_id="s",
            dest=str(dest),
            mode="move",
            selection=[first.rel_path],
            preserve_structure=False,
            carry_sidecars=True,
        ),
    )
    assert (dest / Path(first.rel_path).with_suffix(".txt").name).read_text() == "shared caption"
    assert Path(second.abs_path).exists() and side.read_text() == "shared caption"


def test_a_seed_copy_that_fails_leaves_no_partial_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, dst = tmp_path / "src.png", tmp_path / "dst.png"
    src.write_bytes(b"src")
    dst.write_bytes(b"dst")
    write_xmp(src, XmpData(keywords=["lens"]))  # the seed

    def half_copied(seed: Path, target: Path) -> None:
        Path(target).write_text("<x:xmpmeta")  # truncated
        raise OSError("disk full")

    monkeypatch.setattr(export_mod.shutil, "copyfile", half_copied)
    with pytest.raises(OSError, match="disk full"):
        export_mod._write_export_sidecar(src, dst, XmpData(content_rating="safe"))
    assert not sidecar_path(dst).exists()


def test_a_move_across_filesystems_never_writes_through_a_stale_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A move copies on EXDEV; through a link left at dst that overwrote the link's target."""
    import errno
    import os

    other = tmp_path / "library" / "other.png"
    other.parent.mkdir()
    other.write_bytes(b"another original")
    src = tmp_path / "src" / "photo.png"
    src.parent.mkdir()
    src.write_bytes(b"the moved image")
    dst = tmp_path / "out" / "photo.png"
    dst.parent.mkdir()
    dst.symlink_to(other)  # an earlier symlink export's

    real_replace = os.replace

    def cross_device(a: object, b: object) -> None:
        if a == src:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_replace(a, b)

    monkeypatch.setattr(os, "replace", cross_device)
    export_io.transfer_one(src, dst, "move")
    assert other.read_bytes() == b"another original"
    assert not dst.is_symlink() and dst.read_bytes() == b"the moved image"
    assert not src.exists()


def test_copy_mode_resolves_source_link_pointing_through_dst_before_unlinking(tmp_path: Path) -> None:
    """Copy mode resolves src -> dst -> real before unlinking dst, so dst is copied without dangling src."""
    real = tmp_path / "library" / "real.png"
    real.parent.mkdir()
    real.write_bytes(b"real image bytes")
    dst = tmp_path / "out" / "photo.png"
    dst.parent.mkdir()
    dst.symlink_to(real)
    src = tmp_path / "src" / "photo.png"
    src.parent.mkdir()
    src.symlink_to(dst)

    export_io.transfer_one(src, dst, "copy")
    assert not dst.is_symlink() and dst.read_bytes() == b"real image bytes"
    assert real.read_bytes() == b"real image bytes"
    assert src.is_symlink() and src.exists() and src.read_bytes() == b"real image bytes"


def test_move_does_not_fall_back_to_copy_on_non_exdev_rename_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_move_file only falls back to copy+replace on EXDEV; non-EXDEV errors raise without copying."""
    import shutil

    src = tmp_path / "src" / "photo.png"
    src.parent.mkdir()
    src.write_bytes(b"the moved image")
    dst = tmp_path / "out" / "photo.png"
    dst.mkdir(parents=True)  # directory at dst makes os.replace raise EISDIR

    copied: list[tuple[object, object]] = []
    real_copy2 = shutil.copy2

    def spy_copy2(a: object, b: object, **kwargs: object) -> object:
        copied.append((a, b))
        return real_copy2(a, b, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(shutil, "copy2", spy_copy2)
    with pytest.raises(IsADirectoryError):
        export_io._move_file(src, dst)
    assert copied == []
    assert src.read_bytes() == b"the moved image"


def test_a_move_that_dies_across_filesystems_can_be_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial copy left at dst would read as a different file, which no retry may replace."""
    import errno
    import os
    import shutil

    name = "p" * 251 + ".png"  # as long as a name can be: the temp file must not be longer
    src, dst = tmp_path / name, tmp_path / "out" / name
    src.write_bytes(b"the moved image")

    real_replace = os.replace

    def cross_device(a: object, b: object) -> None:
        if a == src:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_replace(a, b)

    def full_disk(a: object, b: object, **kwargs: object) -> None:
        Path(str(b)).write_bytes(b"the mo")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", cross_device)
    with monkeypatch.context() as full:
        full.setattr(shutil, "copy2", full_disk)
        with pytest.raises(OSError, match="No space left"):
            export_io.transfer_one(src, dst, "move")
    assert list(dst.parent.iterdir()) == [] and src.read_bytes() == b"the moved image"
    export_io.transfer_one(src, dst, "move")
    assert dst.read_bytes() == b"the moved image" and not src.exists()
    assert list(dst.parent.iterdir()) == [dst]


def _stuck_across_filesystems(monkeypatch: pytest.MonkeyPatch, src: Path) -> None:
    """*src* is on another filesystem (EXDEV), in a folder that lets nothing be removed from it."""
    import errno
    import os

    real = {"rename": os.rename, "replace": os.replace}
    real_unlink = Path.unlink

    def cross_device(name: str):  # noqa: ANN202
        def move(a: object, b: object) -> None:
            if a == src:
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            real[name](a, b)

        return move

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self == src:
            raise PermissionError(errno.EACCES, "Permission denied")
        real_unlink(self, missing_ok=missing_ok)

    for name in real:
        monkeypatch.setattr(os, name, cross_device(name))
    monkeypatch.setattr(Path, "unlink", unlink)


@pytest.mark.parametrize("there_before", [False, True])
def test_a_move_whose_source_cannot_be_removed_leaves_nothing_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, there_before: bool
) -> None:
    src, dst = tmp_path / "photo.png", tmp_path / "out" / "photo.png"
    src.write_bytes(b"the image")
    dst.parent.mkdir()
    if there_before:  # an earlier export's copy, which this move did not make
        dst.write_bytes(b"the image")
    with monkeypatch.context() as stuck:
        _stuck_across_filesystems(stuck, src)
        with pytest.raises(PermissionError):
            export_io.transfer_one(src, dst, "move")
    assert src.read_bytes() == b"the image"
    assert list(dst.parent.iterdir()) == ([dst] if there_before else [])
    export_io.transfer_one(src, dst, "move")
    assert dst.read_bytes() == b"the image" and not src.exists()


def test_a_link_whose_source_cannot_be_removed_leaves_nothing_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "real.png").write_bytes(b"the image")
    src, dst = tmp_path / "link.png", tmp_path / "out" / "link.png"
    src.symlink_to("real.png")
    _stuck_across_filesystems(monkeypatch, src)
    with pytest.raises(PermissionError):
        export_io.transfer_one(src, dst, "move")
    assert src.is_symlink() and list(dst.parent.iterdir()) == []


def test_a_move_whose_source_is_gone_after_a_failed_unlink_has_succeeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A network mount can remove the file and still report an error."""
    import errno
    import os

    src, dst = tmp_path / "photo.png", tmp_path / "out" / "photo.png"
    src.write_bytes(b"the image")
    _stuck_across_filesystems(monkeypatch, src)

    def gone_but_failed(self: Path, missing_ok: bool = False) -> None:
        os.unlink(self)
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(Path, "unlink", gone_but_failed)
    export_io.transfer_one(src, dst, "move")
    assert dst.read_bytes() == b"the image" and not src.exists()


def test_a_move_replaces_its_own_bytes_where_rename_refuses_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows' os.rename raises for any dst that exists; only os.replace replaces one there."""
    import errno
    import os

    real_rename = os.rename

    def windows_rename(a: object, b: object) -> None:
        if os.path.lexists(b):  # type: ignore[arg-type]
            raise FileExistsError(errno.EEXIST, "Cannot create a file when that file already exists")
        real_rename(a, b)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "rename", windows_rename)
    src, dst = tmp_path / "photo.png", tmp_path / "out" / "photo.png"
    dst.parent.mkdir()
    for path in (src, dst):
        path.write_bytes(b"the image")
    export_io.transfer_one(src, dst, "move")
    assert dst.read_bytes() == b"the image" and not src.exists()


def test_two_moves_to_one_name_at_once_never_lose_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two requests exporting into one folder: each checks dst before the other's file lands there."""
    import contextlib
    import threading

    sources = [tmp_path / name / "photo.png" for name in ("a", "b")]
    for src in sources:
        src.parent.mkdir()
        src.write_bytes(src.parent.name.encode())
    dst = tmp_path / "out" / "photo.png"
    both_checked = threading.Barrier(2)
    real = export_io.refuse_replacing

    def check(a: Path, b: Path) -> None:
        real(a, b)
        # The move held back never comes, as it should be: then the wait just ends.
        with contextlib.suppress(threading.BrokenBarrierError):
            both_checked.wait(1)

    monkeypatch.setattr(export_io, "refuse_replacing", check)
    refused: list[Path] = []

    def move(src: Path) -> None:
        try:
            export_io.transfer_one(src, dst, "move")
        except export_io.MoveConflict:
            refused.append(src)

    threads = [threading.Thread(target=move, args=(src,)) for src in sources]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    (kept,) = refused
    (moved,) = set(sources) - {kept}
    assert kept.read_bytes() == kept.parent.name.encode()
    assert dst.read_bytes() == moved.parent.name.encode() and not moved.exists()


def test_a_manifest_row_that_raises_leaves_the_last_manifest_whole(tmp_path: Path) -> None:
    imgs = [_image(tmp_path / "src" / f"{n}.png") for n in ("a", "b")]
    summary = _summary(tmp_path, imgs)
    path = tmp_path / "out" / MANIFEST_NAME
    paths = {r.rel_path: r.rel_path for r in imgs}
    export_mod.write_manifest(imgs, summary, path, paths)
    before = path.read_text()
    assert len(before.splitlines()) == 2
    with pytest.raises(KeyError):
        export_mod.write_manifest(imgs, summary, path, {"a.png": "a.png"})  # b.png's lookup raises
    assert path.read_text() == before
    assert [p.name for p in path.parent.iterdir()] == [MANIFEST_NAME]  # no temp file left


def test_the_report_neutralises_formula_cells(tmp_path: Path) -> None:
    import csv

    img = _image(tmp_path / "src" / " =HYPERLINK(1).png", rel=" =HYPERLINK(1).png")
    img.duplicate_of = "+cmd.png"
    report = tmp_path / "report.csv"
    export_mod.write_report([img], {}, set(), {img.rel_path: "@x.png"}, report)
    row = next(csv.DictReader(report.open(encoding="utf-8")))
    assert row["rel_path"] == "' =HYPERLINK(1).png"  # a spreadsheet strips the leading space
    assert row["duplicate_of"] == "'+cmd.png"
    assert row["exported_path"] == "'@x.png"
    assert row["abs_path"] == img.abs_path  # an absolute path leads with "/", left as it is


def test_the_report_replaces_a_symlink_instead_of_truncating_its_target(tmp_path: Path) -> None:
    victim = tmp_path / "victim.csv"
    victim.write_text("keep me")
    img = _image(tmp_path / "src" / "a.png")
    report = tmp_path / "out" / "curation_report.csv"
    report.parent.mkdir()
    report.symlink_to(victim)
    export_mod.write_report([img], {}, set(), {}, report)
    assert victim.read_text() == "keep me"
    assert report.is_file() and not report.is_symlink()
    assert "a.png" in report.read_text(encoding="utf-8")


def test_pseudonymised_rejects_non_dict_sidecar_and_scrubs_nested_provenance(tmp_path: Path) -> None:
    """Non-dict JSON sidecars must fail closed, and nested provenance keys must be scrubbed."""
    from argus_cortex.provenance import Provenance

    list_sidecar = tmp_path / "list.json"
    list_sidecar.write_text('[{"provenance": {"kind": "consented", "source": "s", "subject": "Real Name"}}]')
    with pytest.raises(ValueError, match="object"):
        export_mod._pseudonymised(list_sidecar, None)

    nested = tmp_path / "nested.json"
    nested.write_text('{"meta": {"provenance": {"kind": "consented", "source": "s", "subject": "Real Name"}}}')
    with pytest.raises(ValueError, match="consent hold"):
        export_mod._pseudonymised(nested, None)

    pseudo = Provenance(
        kind="consented",
        source="s",
        license="CC-BY-4.0",
        subject="consent:" + "a" * 64,
        release_sha256="a" * 64,
    )
    scrubbed = export_mod._pseudonymised(nested, pseudo)
    assert "Real Name" not in scrubbed
    assert "consent:" + "a" * 64 in scrubbed


def test_move_mode_refuses_when_destination_sidecar_is_a_symlink(tmp_path: Path) -> None:
    """A symlink at a destination sidecar path must trigger a MoveConflict in move mode."""
    img = _image(tmp_path / "src" / "photo.png")
    Path(img.abs_path).with_suffix(".txt").write_text("new caption")
    foreign = tmp_path / "foreign.txt"
    foreign.write_text("other image caption")
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "photo.txt").symlink_to(foreign)

    result = export_selection(
        _summary(tmp_path, [img]),
        ExportRequest(scan_id="s", dest=str(dest), mode="move", min_score=0.0, carry_sidecars=True),
    )
    assert result.copied == 0 and result.skipped == 1
    assert len(result.conflicts) == 1
    assert result.conflicts[0].source == "photo.png"
    assert Path(img.abs_path).exists()
    assert foreign.read_text() == "other image caption"
