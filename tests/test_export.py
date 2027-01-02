"""Export: selection logic, structure-preserving transfer, and the manifest."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from argus_curator import export as export_mod
from argus_curator import export_io as export_io_mod
from argus_curator import scan_folder
from argus_curator.export import export_selection
from argus_curator.export_io import MoveConflict, plan_dest_paths, refuse_replacing, transfer_one, write_text_atomically
from argus_curator.models import MANIFEST_VERSION, ExportRequest, ExportResult, ImageResult
from argus_curator.selection import decide_selection


def _res(rel: str) -> ImageResult:
    return ImageResult(rel_path=rel, abs_path=f"/src/{rel}")


def test_copy_preserves_structure_and_writes_manifest(dataset: Path, tmp_path: Path) -> None:
    summary = scan_folder(dataset)
    dest = tmp_path / "out"
    req = ExportRequest(scan_id=summary.scan_id, dest=str(dest), mode="copy", min_score=0.0)
    result = export_selection(summary, req)

    assert result.copied >= 1
    assert (dest / "manifest.jsonl").exists()
    assert (dest / "curation_report.csv").exists()
    # Structure preserved: a copied keeper sits at its rel_path under dest,
    # and the result maps every transferred row to that same path.
    for rel in result.selected_rel_paths:
        assert (dest / rel).exists()
    assert result.exported_paths == {rel: rel for rel in result.selected_rel_paths}


def test_manifest_rows_carry_target_profile(dataset: Path, tmp_path: Path) -> None:
    summary = scan_folder(dataset)
    dest = tmp_path / "out"
    export_selection(summary, ExportRequest(scan_id=summary.scan_id, dest=str(dest), min_score=0.0))

    lines = (dest / "manifest.jsonl").read_text().strip().splitlines()
    assert lines
    row = json.loads(lines[0])
    assert set(row) == {
        "manifest_version",
        "rel_path",
        "abs_path",
        "exported_path",
        "exported_abs_path",
        "target_profile",
        "primary_face_cluster",
        "primary_face_pose",
        "score",
        "similar_group",
        "crop",
        "primary_face",
        "set_age",
        "split",
        "consent_release_sha256",
        "consent_record_sha256",
        "provenance",
        "pose_labels",
        "pose_cluster",
    }
    assert row["manifest_version"] == MANIFEST_VERSION
    assert row["target_profile"]["target_category"] == "identity"


def test_min_score_threshold_excludes_with_reason(dataset: Path, tmp_path: Path) -> None:
    summary = scan_folder(dataset)
    req = ExportRequest(scan_id=summary.scan_id, dest=str(tmp_path / "unused"), min_score=1.1)
    selected, keep_reason = decide_selection(summary.results, req, summary.config.diversity_weight)
    assert selected == []
    assert summary.results
    assert set(keep_reason) == {r.rel_path for r in summary.results}  # every row says why
    assert all(reason for reason in keep_reason.values())
    passing = [r.rel_path for r in summary.results if r.passed]
    assert passing and all(keep_reason[rel] == "below-score" for rel in passing)


def test_duplicates_excluded_unless_keep_similar(dataset: Path, tmp_path: Path) -> None:
    summary = scan_folder(dataset)
    req = ExportRequest(scan_id=summary.scan_id, dest=str(tmp_path / "unused"), min_score=0.0, keep_similar=False)
    selected, keep_reason = decide_selection(summary.results, req, summary.config.diversity_weight)
    sel_rel = {r.rel_path for r in selected}
    dup = next(r for r in summary.results if r.is_duplicate)
    assert dup.rel_path not in sel_rel
    assert keep_reason[dup.rel_path].startswith("similar-to:")

    req_keep = ExportRequest(scan_id=summary.scan_id, dest=str(tmp_path / "unused"), min_score=0.0, keep_similar=True)
    selected_keep, _ = decide_selection(summary.results, req_keep, summary.config.diversity_weight)
    assert dup.rel_path in {r.rel_path for r in selected_keep}


def test_flattened_export_decollides_basenames(dataset: Path, tmp_path: Path) -> None:
    """preserve_structure=False must not silently overwrite colliding basenames."""
    summary = scan_folder(dataset)
    dest = tmp_path / "flat"
    colliding = ["personA/s1/img.png", "personA/s2/img.png"]
    req = ExportRequest(
        selection=colliding,
        dest=str(dest),
        mode="copy",
        preserve_structure=False,
    )
    result = export_selection(summary, req)
    assert result.copied == 2

    lines = (dest / "manifest.jsonl").read_text().strip().splitlines()
    rows = {row["rel_path"]: row for row in map(json.loads, lines)}
    assert set(rows) == set(colliding)

    exported = {rows[rel]["exported_path"] for rel in colliding}
    assert len(exported) == 2, "colliding basenames must map to distinct exported paths"
    # De-collision suffixes every group member: nothing may sit at (or leak to)
    # the plain colliding basename.
    assert not (dest / "img.png").exists()
    for rel in colliding:
        out = dest / rows[rel]["exported_path"]
        assert out.exists()
        # Each exported file carries its own source's bytes — nothing was overwritten.
        assert out.read_bytes() == Path(rows[rel]["abs_path"]).read_bytes()
    assert result.exported_paths == {rel: rows[rel]["exported_path"] for rel in colliding}


def test_flattened_export_unique_basename_keeps_plain_name(dataset: Path, tmp_path: Path) -> None:
    summary = scan_folder(dataset)
    dest = tmp_path / "flat"
    req = ExportRequest(selection=["personA/s1/dup.png"], dest=str(dest), preserve_structure=False)
    export_selection(summary, req)
    assert (dest / "dup.png").exists()
    row = json.loads((dest / "manifest.jsonl").read_text().strip())
    assert row["exported_path"] == "dup.png"


def test_plan_decollides_case_insensitive_basenames() -> None:
    """Case-variant basenames are one directory entry on APFS/NTFS/exFAT dests."""
    dests = plan_dest_paths([_res("a/IMG.png"), _res("b/img.png")], preserve_structure=False)
    assert len({d.casefold() for d in dests.values()}) == 2
    # Both members of the case-folded collision group get suffixed.
    assert all(d not in {"IMG.png", "img.png"} for d in dests.values())


def test_plan_extends_digest_when_suffixed_name_is_taken() -> None:
    """A selected file already named like a generated suffix must not be clobbered."""
    taken = f"img-{hashlib.sha1(b'a/img.png').hexdigest()[:8]}.png"
    sel = [_res("a/img.png"), _res("b/img.png"), _res(f"old/{taken}")]
    dests = plan_dest_paths(sel, preserve_structure=False)
    assert len(set(dests.values())) == 3
    assert dests[f"old/{taken}"] == taken  # unique basename keeps its plain name


def test_skipped_sources_are_excluded_from_manifest(dataset: Path, tmp_path: Path) -> None:
    """Manifest rows exist only for files actually written under dest."""
    summary = scan_folder(dataset)
    (dataset / "personA" / "s2" / "img.png").unlink()  # vanishes between scan and export
    dest = tmp_path / "flat"
    req = ExportRequest(
        selection=["personA/s1/img.png", "personA/s2/img.png"],
        dest=str(dest),
        preserve_structure=False,
    )
    result = export_selection(summary, req)
    assert (result.copied, result.skipped) == (1, 1)
    assert set(result.exported_paths) == {"personA/s1/img.png"}

    rows = [json.loads(line) for line in (dest / "manifest.jsonl").read_text().strip().splitlines()]
    assert [r["rel_path"] for r in rows] == ["personA/s1/img.png"]
    assert (dest / rows[0]["exported_path"]).exists()


def test_symlink_mode(dataset: Path, tmp_path: Path) -> None:
    summary = scan_folder(dataset)
    dest = tmp_path / "linked"
    req = ExportRequest(scan_id=summary.scan_id, dest=str(dest), mode="symlink", min_score=0.0)
    result = export_selection(summary, req)
    assert result.copied >= 1
    a_link = dest / result.selected_rel_paths[0]
    assert a_link.is_symlink()


def test_symlink_export_into_the_source_folder_never_deletes_the_source(dataset: Path, tmp_path: Path) -> None:
    summary = scan_folder(dataset)
    req = ExportRequest(scan_id=summary.scan_id, dest=str(dataset), mode="symlink", min_score=0.0, write_manifest=False)
    before = {r.rel_path: (dataset / r.rel_path).read_bytes() for r in summary.results}
    result = export_selection(summary, req)
    assert result.copied == 0
    for rel, data in before.items():
        assert not (dataset / rel).is_symlink()
        assert (dataset / rel).read_bytes() == data
    # A re-export over an earlier symlink export still replaces the link.
    dest = tmp_path / "linked"
    export_selection(summary, req.model_copy(update={"dest": str(dest)}))
    again = export_selection(summary, req.model_copy(update={"dest": str(dest)}))
    assert again.copied >= 1


@pytest.mark.parametrize("mode", ["copy", "move"])
def test_a_linked_source_transferred_onto_itself_is_never_deleted(tmp_path: Path, mode: str) -> None:
    """A source that is itself a link, reached as dst through a parent symlink, keeps its link."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "real.png").write_bytes(b"png")
    link = src_dir / "link.png"
    link.symlink_to("real.png")
    (tmp_path / "dest").symlink_to(src_dir)
    if mode == "copy":
        with pytest.raises(shutil.SameFileError):
            transfer_one(link, tmp_path / "dest" / "link.png", mode)
    else:
        transfer_one(link, tmp_path / "dest" / "link.png", mode)
    assert link.is_symlink() and link.read_bytes() == b"png"


def test_moving_a_relative_link_leaves_a_link_that_still_resolves(tmp_path: Path) -> None:
    """A relative-link source moved into another folder points at the same file, never dangling."""
    (tmp_path / "originals").mkdir()
    (tmp_path / "originals" / "img.png").write_bytes(b"png")
    src = tmp_path / "src" / "img.png"
    src.parent.mkdir()
    src.symlink_to(Path("..") / "originals" / "img.png")
    dst = tmp_path / "out" / "nested" / "img.png"
    transfer_one(src, dst, "move")
    assert dst.read_bytes() == b"png"
    assert dst.resolve() == (tmp_path / "originals" / "img.png").resolve()
    assert not src.is_symlink() and not src.exists()
    assert (tmp_path / "originals" / "img.png").read_bytes() == b"png"


def test_moving_a_link_through_a_link_at_dst_keeps_the_chain_target(tmp_path: Path) -> None:
    """src -> dst -> X moved onto dst leaves dst linking X, never a link to itself."""
    (tmp_path / "x.png").write_bytes(b"png")
    dst = tmp_path / "out" / "img.png"
    dst.parent.mkdir()
    dst.symlink_to(tmp_path / "x.png")
    src = tmp_path / "src" / "img.png"
    src.parent.mkdir()
    src.symlink_to(dst)
    transfer_one(src, dst, "move")
    assert dst.resolve() == (tmp_path / "x.png").resolve()
    assert dst.read_bytes() == b"png"
    assert not src.is_symlink()


def test_moving_a_link_to_a_missing_dst_is_refused(tmp_path: Path) -> None:
    """A source linking at dst itself (nothing behind it) is refused, never made a self-link."""
    dst = tmp_path / "out" / "img.png"
    src = tmp_path / "src" / "img.png"
    src.parent.mkdir()
    src.symlink_to(dst)
    with pytest.raises(shutil.SameFileError):
        transfer_one(src, dst, "move")
    assert src.is_symlink() and not dst.is_symlink()


def test_moving_a_link_back_onto_its_own_target_keeps_the_data(tmp_path: Path) -> None:
    """A symlink export (B/x -> A/x) moved back into A is refused like copy, never renamed over A/x."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "x.png").write_bytes(b"png")
    (b / "x.png").symlink_to(a / "x.png")
    with pytest.raises(shutil.SameFileError):
        transfer_one(b / "x.png", a / "x.png", "move")
    assert not (a / "x.png").is_symlink() and (a / "x.png").read_bytes() == b"png"
    assert (b / "x.png").is_symlink()


def test_a_missing_source_is_a_move_conflict_not_file_not_found(tmp_path: Path) -> None:
    """A source already gone must raise MoveConflict, not FileNotFoundError from filecmp.

    Callers that report only MoveConflict (a move export) would otherwise miss the
    conflict, and the file at dst may be the only copy.
    """
    src, dst = tmp_path / "gone.png", tmp_path / "out" / "x.png"
    dst.parent.mkdir()
    dst.write_bytes(b"only copy")
    with pytest.raises(MoveConflict) as caught:
        refuse_replacing(src, dst)
    assert caught.value.kept == dst
    assert dst.read_bytes() == b"only copy"


def test_a_destination_that_vanishes_before_lstat_is_a_move_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = tmp_path / "src.png", tmp_path / "out" / "x.png"
    src.write_bytes(b"source")
    dst.parent.mkdir()
    dst.write_bytes(b"destination")

    real_lstat = export_io_mod.os.lstat

    def vanish_on_destination(path: Path) -> os.stat_result:
        if path == dst:
            dst.unlink()
            return real_lstat(path)
        return real_lstat(path)

    monkeypatch.setattr(export_io_mod.os, "lstat", vanish_on_destination)
    with pytest.raises(MoveConflict) as caught:
        refuse_replacing(src, dst)
    assert caught.value.kept == dst


def test_comparison_io_error_is_a_move_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, dst = tmp_path / "src.png", tmp_path / "out" / "x.png"
    src.write_bytes(b"source")
    dst.parent.mkdir()
    dst.write_bytes(b"destination")

    def deny_comparison(*args: object, **kwargs: object) -> bool:
        raise PermissionError("comparison denied")

    monkeypatch.setattr(export_io_mod.filecmp, "cmp", deny_comparison)
    with pytest.raises(MoveConflict) as caught:
        refuse_replacing(src, dst)
    assert caught.value.kept == dst


def test_a_source_that_vanishes_before_the_move_is_reported_as_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """export_selection records a conflict when the source disappears after its exists guard."""
    src = tmp_path / "src" / "photo.png"
    src.parent.mkdir()
    src.write_bytes(b"source")
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "photo.png").write_bytes(b"only copy")
    image = ImageResult(rel_path="photo.png", abs_path=str(src), score=1.0, passed=True, width=8, height=8)
    empty = tmp_path / "empty"
    empty.mkdir()
    summary = scan_folder(empty).model_copy(update={"results": [image]})
    real = export_mod._refuse_split_move

    def vanish_then_refuse(src: Path, dst: Path, rel_path: str, carry: bool, consent: object) -> None:
        src.unlink()
        real(src, dst, rel_path, carry, consent)

    monkeypatch.setattr(export_mod, "_refuse_split_move", vanish_then_refuse)
    result = export_selection(
        summary,
        ExportRequest(
            scan_id=summary.scan_id,
            dest=str(dest),
            mode="move",
            min_score=0.0,
            selection=["photo.png"],
            preserve_structure=False,
        ),
    )
    assert [(c.source, c.kept) for c in result.conflicts] == [("photo.png", "photo.png")]
    assert (dest / "photo.png").read_bytes() == b"only copy"
    assert result.copied == 0 and not src.exists()


@pytest.mark.parametrize("linked", [False, True])
def test_a_move_never_replaces_a_different_file(tmp_path: Path, linked: bool) -> None:
    """The file at dst may be the only copy of an earlier move, so it and the source both stay."""
    src, dst = tmp_path / "src.png", tmp_path / "out" / "x.png"
    dst.parent.mkdir()
    dst.write_bytes(b"first")
    if linked:
        (tmp_path / "real.png").write_bytes(b"other")
        src.symlink_to("real.png")
    else:
        src.write_bytes(b"other")  # the same size: only the bytes tell them apart
    with pytest.raises(FileExistsError):
        transfer_one(src, dst, "move")
    assert dst.read_bytes() == b"first" and src.read_bytes() == b"other"


def test_a_move_compares_the_bytes_there_now(tmp_path: Path) -> None:
    """filecmp remembers an answer by path, size and mtime; new bytes under the same three must still be refused."""
    src, dst = tmp_path / "src.png", tmp_path / "x.png"
    for path in (src, dst):
        path.write_bytes(b"same")
        os.utime(path, (1, 1))
    transfer_one(src, dst, "move")
    src.write_bytes(b"diff")
    os.utime(src, (1, 1))
    os.utime(dst, (1, 1))
    with pytest.raises(FileExistsError):
        transfer_one(src, dst, "move")
    assert dst.read_bytes() == b"same" and src.read_bytes() == b"diff"


def test_a_move_replaces_the_same_bytes_and_a_copy_replaces_anything(tmp_path: Path) -> None:
    src, dst = tmp_path / "src.png", tmp_path / "x.png"
    src.write_bytes(b"same")
    dst.write_bytes(b"old")
    transfer_one(src, dst, "copy")
    assert dst.read_bytes() == b"same" and src.exists()
    transfer_one(src, dst, "move")
    assert dst.read_bytes() == b"same" and not src.exists()


def test_a_second_move_keeps_the_first_moves_image(dataset: Path, tmp_path: Path) -> None:
    """Two scans whose files share a name, moved into one folder: the second is skipped, not written over the first."""
    other = tmp_path / "other"
    shutil.copytree(dataset, other)
    for image in other.rglob("*.*"):
        if image.is_file():
            image.write_bytes(image.read_bytes() + b"\0")  # still the same picture, no longer the same file
    dest = tmp_path / "out"

    def move(folder: Path) -> tuple[ExportResult, list[str]]:
        summary, moved = scan_folder(folder), []
        req = ExportRequest(scan_id=summary.scan_id, dest=str(dest), mode="move", min_score=0.0)
        return export_selection(summary, req, moved=moved), moved

    first, _ = move(dataset)
    assert first.copied >= 1
    before = {rel: (dest / rel).read_bytes() for rel in first.exported_paths}
    assert first.conflicts == []
    manifest = (dest / "manifest.jsonl").read_text()
    second, moved = move(other)
    assert second.copied == 0 and second.skipped == len(before) and moved == []
    assert {(c.source, c.kept) for c in second.conflicts} == {(rel, rel) for rel in before}
    # Nothing moved, so the first move's manifest still describes the folder.
    assert second.manifest_path is None and (dest / "manifest.jsonl").read_text() == manifest
    assert {rel: (dest / rel).read_bytes() for rel in before} == before
    assert all((other / rel).is_file() for rel in before)


def test_refuse_replacing_rejects_a_symlink_or_same_file_even_when_bytes_match(tmp_path: Path) -> None:
    """A symlink source (to dst or to an identical file) or hardlink must never pass the same-bytes check."""
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for folder in (a, b, c):
        folder.mkdir()
    dst = a / "x.png"
    dst.write_bytes(b"only copy")

    # Symlink pointing straight at dst (absolute and relative): os.replace would turn dst into a self-link.
    link_to_dst = b / "to_dst.png"
    link_to_dst.symlink_to(dst)
    with pytest.raises(MoveConflict) as exc_info:
        refuse_replacing(link_to_dst, dst)
    assert exc_info.value.kept == dst

    rel_link = b / "rel_to_dst.png"
    rel_link.symlink_to(Path("..") / "a" / "x.png")
    with pytest.raises(MoveConflict):
        refuse_replacing(rel_link, dst)

    # Symlink pointing at another file with the exact same bytes: replacing dst with a link would lose dst's copy.
    twin = c / "x.png"
    twin.write_bytes(b"only copy")
    link_to_twin = b / "to_twin.png"
    link_to_twin.symlink_to(twin)
    with pytest.raises(MoveConflict):
        refuse_replacing(link_to_twin, dst)
    with pytest.raises(MoveConflict):
        transfer_one(link_to_twin, dst, "move")
    assert not dst.is_symlink() and dst.read_bytes() == b"only copy"
    assert link_to_twin.is_symlink()

    # Same file / hardlink to dst: not two independent regular files.
    with pytest.raises(MoveConflict):
        refuse_replacing(dst, dst)
    hard = b / "hard.png"
    os.link(dst, hard)
    with pytest.raises(MoveConflict):
        refuse_replacing(hard, dst)


def test_move_export_of_a_symlink_source_keeps_the_destinations_only_copy_and_manifest(
    dataset: Path, tmp_path: Path
) -> None:
    """A move export whose scanned sources became links (to dest or a same-bytes twin) is refused as a conflict."""
    other = tmp_path / "other"
    twin_root = tmp_path / "twin"
    shutil.copytree(dataset, other)
    shutil.copytree(dataset, twin_root)
    dest = tmp_path / "out"

    first_summary = scan_folder(dataset)
    first = export_selection(
        first_summary,
        ExportRequest(scan_id=first_summary.scan_id, dest=str(dest), mode="move", min_score=0.0),
    )
    assert first.copied >= 2
    before = {rel: (dest / rel).read_bytes() for rel in first.exported_paths}
    manifest = (dest / "manifest.jsonl").read_text()

    second_summary = scan_folder(other)
    for idx, rel in enumerate(first.exported_paths):
        src_path = other / rel
        src_path.unlink()
        # Cover both a link pointing straight at dest's only copy and a link to a same-bytes twin.
        src_path.symlink_to((dest / rel) if idx % 2 == 0 else (twin_root / rel))

    moved: list[str] = []
    second = export_selection(
        second_summary,
        ExportRequest(scan_id=second_summary.scan_id, dest=str(dest), mode="move", min_score=0.0),
        moved=moved,
    )
    assert second.copied == 0 and second.skipped == len(before) and moved == []
    assert {(c.source, c.kept) for c in second.conflicts} == {(rel, rel) for rel in before}
    assert second.manifest_path is None and (dest / "manifest.jsonl").read_text() == manifest
    for rel, data in before.items():
        assert not (dest / rel).is_symlink() and (dest / rel).read_bytes() == data


# ---------------------------------------------------------------------------
# Manifest/result path contract (issues #9, #10, #11). The recurring failure is
# a consumer having to reconstruct the server's layout — or being handed a path
# the server already deleted.
# ---------------------------------------------------------------------------


def test_move_manifest_abs_path_points_at_the_moved_file(dataset: Path, tmp_path: Path) -> None:
    """Issue #9: under move the source is gone, so abs_path must name the destination.

    argus-lens opens rows strictly by abs_path, so writing the source there made
    a move export's manifest unusable — every row a dead path.
    """
    summary = scan_folder(dataset)
    dest = tmp_path / "moved"
    result = export_selection(
        summary,
        ExportRequest(scan_id=summary.scan_id, dest=str(dest), mode="move", min_score=0.0),
    )
    assert result.copied >= 1

    rows = [json.loads(line) for line in (dest / "manifest.jsonl").read_text().strip().splitlines()]
    assert rows
    for row in rows:
        # The whole point: every path the row hands a consumer is openable.
        assert Path(row["abs_path"]).is_file(), row["abs_path"]
        assert Path(row["exported_abs_path"]).is_file()
        assert row["abs_path"] == row["exported_abs_path"]
        # ...and it is the destination, not the source the transfer deleted.
        assert Path(row["abs_path"]).is_relative_to(dest.resolve())
        assert not Path(dataset / row["rel_path"]).exists()


def test_copy_manifest_abs_path_still_names_the_source(dataset: Path, tmp_path: Path) -> None:
    """The move fix must not disturb copy: the source survives and stays authoritative."""
    summary = scan_folder(dataset)
    dest = tmp_path / "copied"
    export_selection(
        summary,
        ExportRequest(scan_id=summary.scan_id, dest=str(dest), mode="copy", min_score=0.0),
    )
    rows = [json.loads(line) for line in (dest / "manifest.jsonl").read_text().strip().splitlines()]
    assert rows
    for row in rows:
        assert Path(row["abs_path"]).is_relative_to(dataset.resolve())
        assert Path(row["abs_path"]).is_file()
        # The copy is still reachable, just via the dedicated field.
        assert Path(row["exported_abs_path"]).is_file()
        assert Path(row["exported_abs_path"]).is_relative_to(dest.resolve())


def test_symlink_exported_abs_path_is_the_link_not_its_target(dataset: Path, tmp_path: Path) -> None:
    """Resolving the destination would follow the link back to the source.

    That would report the very location the export exists to move away from, so
    the root is resolved and the destination joined onto it.
    """
    summary = scan_folder(dataset)
    dest = tmp_path / "linked"
    result = export_selection(
        summary,
        ExportRequest(scan_id=summary.scan_id, dest=str(dest), mode="symlink", min_score=0.0),
    )
    assert result.exported_abs_paths
    for abs_path in result.exported_abs_paths.values():
        assert Path(abs_path).is_symlink()
        assert Path(abs_path).is_relative_to(dest.resolve())


def test_exported_abs_paths_survive_flattened_de_collision(dataset: Path, tmp_path: Path) -> None:
    """Issue #10: with preserve_structure=False the client cannot derive the name.

    De-collided basenames are stem-<sha1 prefix>.ext, so a client joining dest
    onto rel_path lands nowhere. The absolute mapping is the only usable answer.
    """
    summary = scan_folder(dataset)
    dest = tmp_path / "flat"
    result = export_selection(
        summary,
        ExportRequest(
            scan_id=summary.scan_id,
            dest=str(dest),
            min_score=0.0,
            preserve_structure=False,
        ),
    )
    assert result.exported_abs_paths
    assert set(result.exported_abs_paths) == set(result.exported_paths)
    for rel, abs_path in result.exported_abs_paths.items():
        assert Path(abs_path).is_file()
        assert Path(abs_path) == dest.resolve() / result.exported_paths[rel]
        # Absolute, so no client-side join against dest is needed at all.
        assert Path(abs_path).is_absolute()


def test_export_result_declares_manifest_version_even_without_a_manifest(dataset: Path, tmp_path: Path) -> None:
    """Issue #11: the version must not depend on a manifest being requested."""
    summary = scan_folder(dataset)
    result = export_selection(
        summary,
        ExportRequest(
            scan_id=summary.scan_id,
            dest=str(tmp_path / "nomanifest"),
            min_score=0.0,
            write_manifest=False,
        ),
    )
    assert result.manifest_path is None
    assert result.manifest_version == MANIFEST_VERSION
    # Still populated, which is the point of exported_paths existing at all.
    assert result.exported_abs_paths


def test_empty_export_is_distinguishable_from_a_legacy_server(dataset: Path, tmp_path: Path) -> None:
    """The sniffing failure mode #11 describes: an empty mapping is not "old server".

    A 2.x curator that transferred nothing sends {} — identical to what a
    presence check would read as legacy — so the declared version is the only
    thing that separates the two.
    """
    summary = scan_folder(dataset)
    result = export_selection(
        summary,
        ExportRequest(
            scan_id=summary.scan_id,
            dest=str(tmp_path / "none"),
            min_score=99.0,  # nothing clears this
        ),
    )
    assert result.copied == 0
    assert result.exported_paths == {}
    assert result.exported_abs_paths == {}
    assert result.manifest_version == MANIFEST_VERSION


def test_selected_rel_paths_is_not_a_record_of_what_landed(dataset: Path, tmp_path: Path) -> None:
    """The truthfulness nit in #9: selection is computed before the transfer loop.

    A source that vanishes between scan and export is still "selected" but never
    lands, so only exported_paths answers "what is on disk".
    """
    summary = scan_folder(dataset)
    doomed = summary.results[0]
    Path(doomed.abs_path).unlink()

    result = export_selection(
        summary,
        ExportRequest(scan_id=summary.scan_id, dest=str(tmp_path / "partial"), min_score=0.0),
    )
    assert doomed.rel_path in result.selected_rel_paths
    assert doomed.rel_path not in result.exported_paths
    assert doomed.rel_path not in result.exported_abs_paths
    assert result.skipped >= 1


def test_unhashed_candidates_do_not_win_the_diversity_term() -> None:
    from argus_curator.selection import select_diverse

    def row(rel: str, score: float, phash: str) -> ImageResult:
        return ImageResult(rel_path=rel, abs_path=f"/src/{rel}", score=score, phash=phash)

    candidates = [
        row("a.jpg", 1.0, "0000000000000000"),
        row("b.jpg", 0.9, ""),
        row("c.jpg", 0.9, "not-a-hash"),
        row("d.jpg", 0.5, "ffffffffffffffff"),
    ]
    picked = [r.rel_path for r in select_diverse(candidates, 2, 0.5)]
    assert picked == ["a.jpg", "d.jpg"]


def test_an_atomic_write_syncs_the_data_before_the_rename_and_the_directory_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "manifest.jsonl"
    target.write_text("old", encoding="utf-8")
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        events.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    def replace(src: object, dst: object) -> None:
        events.append("rename")
        real_replace(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    write_text_atomically(target, "new")
    assert events == ["file", "rename", "dir"]
    assert target.read_text(encoding="utf-8") == "new"


def test_refuse_replacing_text_rejects_a_symlink_at_destination(tmp_path: Path) -> None:
    from argus_curator.export_io import MoveConflict, refuse_replacing_text

    outside = tmp_path / "outside.txt"
    outside.write_text("precious", encoding="utf-8")
    dst = tmp_path / "out" / "photo.json"
    dst.parent.mkdir()
    dst.symlink_to(outside)

    with pytest.raises(MoveConflict) as exc_info:
        refuse_replacing_text("precious", dst)
    assert exc_info.value.kept == dst
    assert outside.read_text(encoding="utf-8") == "precious"

    # A dangling symlink at dst must also be refused.
    dangling = tmp_path / "out" / "dangling.json"
    dangling.symlink_to(tmp_path / "missing.txt")
    with pytest.raises(MoveConflict) as exc_info:
        refuse_replacing_text("new", dangling)
    assert exc_info.value.kept == dangling


def test_copy_mode_resolves_source_symlink_pointing_through_dst(tmp_path: Path) -> None:
    """Copy mode must resolve src before unlinking a symlink at dst, so src -> dst -> X succeeds."""
    from argus_curator.export_io import transfer_one

    real_file = tmp_path / "real.png"
    real_file.write_bytes(b"image-bytes")
    dst = tmp_path / "dst.png"
    dst.symlink_to(real_file)
    src = tmp_path / "src.png"
    src.symlink_to(dst)

    transfer_one(src, dst, "copy")
    assert not dst.is_symlink()
    assert dst.read_bytes() == b"image-bytes"
    assert src.resolve() == dst.resolve()


def test_move_file_does_not_fall_back_to_copy_on_non_exdev_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_move_file must re-raise non-EXDEV OSError from os.replace without calling shutil.copy2."""
    import errno as errno_mod

    from argus_curator.export_io import _move_file

    src = tmp_path / "src.png"
    src.write_bytes(b"data")
    dst = tmp_path / "dst.png"

    def fail_eacces(_src: object, _dst: object) -> None:
        raise OSError(errno_mod.EACCES, "permission denied")

    copied = False

    def spy_copy2(*args: object, **kwargs: object) -> None:
        nonlocal copied
        copied = True

    monkeypatch.setattr(os, "replace", fail_eacces)
    monkeypatch.setattr(shutil, "copy2", spy_copy2)

    with pytest.raises(OSError) as exc_info:
        _move_file(src, dst)
    assert exc_info.value.errno == errno_mod.EACCES
    assert not copied
    assert src.exists()
