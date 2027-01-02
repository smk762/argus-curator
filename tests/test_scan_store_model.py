"""Model-based test of the scan store (#302): hypothesis runs random sequences of snapshots, saves, finishes,
startup drops, deletes and damaged or rewritten scan files against a small model of what each should leave
behind, and after every step checks the cache folder, the held embeddings and the under-18 block list against it.

Example tests cover each path once; this checks that no order of them breaks the rules:
- a scan never marked finished does not survive ``drop_unfinished``, and a finished one does
- embeddings and voice windows are held in memory only: never in a file, pruned to the scan's rows, and gone
  with the scan on delete, delete-all and a startup drop
- a file a stored scan reads as under-18 exposed is blocked for as long as that scan file exists, including after
  the file is truncated or stops matching the schema, and a damaged scan file never unblocks anything
- with every scan file readable the block list is exact: a re-save, a rewrite in place or a delete leaves no
  stale verdict behind
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from argus_cortex.moderation.nudenet import NsfwResult
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test

from argus_curator.models import (
    ClipResult,
    FaceConfig,
    ImageResult,
    PersonDetection,
    ScanConfig,
    ScanSummary,
    SpeechTargetProfile,
    TargetProfile,
)
from argus_curator.store import ScanStore
from argus_curator.withheld import WithheldFiles

# "a.v2" sits beside "a": one scan's temp files and marker must never be taken for the other's.
IDS = ("a", "b", "a.v2")
FILES = ("x.png", "y.png", "z.png")
# A value no summary field holds, standing in for a vector: it must never turn up in the cache folder.
VECTOR = [0.271828182, 0.314159265]
SECRETS = ("271828182", "314159265")

scan_ids = st.sampled_from(IDS)
# rel_path -> whether the scan reads the file as under-18 exposed.
image_rows = st.dictionaries(st.sampled_from(FILES), st.booleans(), max_size=3)
clip_rows = st.sets(st.sampled_from(FILES), max_size=3)
held_rows = st.sets(st.sampled_from((*FILES, "not-a-row.png")), max_size=3)

# What the block list must do with one scan file: block exactly these paths, or at least these (a damaged file).
EXACT, AT_LEAST, EVERYTHING = "exact", "at-least", "everything"


class ScanCache(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.tmp = Path(tempfile.mkdtemp(prefix="scan-store-model-"))
        self.cache = self.tmp / "cache"
        self.folder = self.tmp / "src"
        self.folder.mkdir()
        self.store = ScanStore(self.cache)
        self.blocks = WithheldFiles(self.store, "frame")
        # The model: each stored scan's rows, the scans still marked running, the rel_paths whose vectors are
        # held, and what the block list owes each scan file.
        self.rows: dict[str, set[str]] = {}
        self.running: set[str] = set()
        self.embeddings: dict[str, set[str]] = {}
        self.windows: dict[str, set[str]] = {}
        self.owed: dict[str, tuple[str, set[str]]] = {}
        self.verdicts: dict[str, dict[str, bool]] = {}
        self.readable: set[str] = set()
        self.stamp = 0

    def teardown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ── building a scan ─────────────────────────────────────────────────────

    def _image(self, rel: str, minor: bool) -> ImageResult:
        return ImageResult(
            rel_path=rel,
            abs_path=str(self.folder / rel),
            score=0.9,
            passed=True,
            nsfw=NsfwResult(labels={"BUTTOCKS_EXPOSED": 0.9}, exposed_score=0.9),
            people=[PersonDetection(bbox=[0, 0, 1, 1], det_score=0.9, age_years=12.0 if minor else 30.0)],
        )

    def _summary(self, scan_id: str, images: dict[str, bool] | None, clips: set[str] | None = None) -> ScanSummary:
        speech = clips is not None
        return ScanSummary(
            scan_id=scan_id,
            folder=str(self.folder),
            target_profile=SpeechTargetProfile() if speech else TargetProfile(),
            config=ScanConfig(),
            faces_config=FaceConfig(),
            total=len(clips if speech else images),
            passed=0,
            rejected=0,
            duplicates=0,
            similar_clusters=0,
            results=[] if speech else [self._image(rel, minor) for rel, minor in sorted(images.items())],
            clips=[ClipResult(rel_path=rel, abs_path=str(self.folder / rel)) for rel in sorted(clips)]
            if speech
            else [],
        )

    def _new_tick(self) -> None:
        """Wait until the filesystem clock has moved past the last scan file written.

        Files are stamped by a clock that ticks every few milliseconds. The model writes a scan file at most once
        a tick, so every version it writes carries its own timestamps.
        """
        probe = self.tmp / "clock"
        probe.touch()
        while True:
            os.utime(probe)
            if probe.stat().st_mtime_ns > self.stamp:
                return

    def _written(self, scan_id: str) -> None:
        self.stamp = max(self.stamp, self.store._path(scan_id).stat().st_ctime_ns)

    def _stored(self, scan_id: str, summary: ScanSummary, held: set[str], windows: set[str]) -> None:
        """What a save of *summary* leaves in the model."""
        rows = {r.rel_path for r in (summary.clips if summary.is_speech else summary.results)}
        self.rows[scan_id] = rows
        self.readable.add(scan_id)
        # A summary that carries vectors replaces what is held; one without prunes it. Either way only rows keep one.
        for model, given in ((self.embeddings, held), (self.windows, windows)):
            kept = (given or model.get(scan_id, set())) & rows
            if kept:
                model[scan_id] = kept
            else:
                model.pop(scan_id, None)
        self.verdicts[scan_id] = {r.rel_path: r.people[0].age_years < 18 for r in summary.results}
        minors = {str(self.folder.resolve() / rel) for rel, minor in self.verdicts[scan_id].items() if minor}
        self.owed[scan_id] = (EXACT, minors)

    def _forget(self, scan_id: str) -> None:
        for model in (self.rows, self.embeddings, self.windows, self.owed, self.verdicts):
            model.pop(scan_id, None)
        self.running.discard(scan_id)
        self.readable.discard(scan_id)

    # ── the store's own operations ──────────────────────────────────────────

    @rule(
        scan_id=scan_ids,
        images=image_rows,
        clips=st.one_of(st.none(), clip_rows),
        held=held_rows,
        windows=held_rows,
        snapshot=st.booleans(),
    )
    def save(
        self,
        scan_id: str,
        images: dict[str, bool],
        clips: set[str] | None,
        held: set[str],
        windows: set[str],
        snapshot: bool,
    ) -> None:
        summary = self._summary(scan_id, images, clips)
        summary.embeddings.update(dict.fromkeys(held, VECTOR))
        summary.voice_windows.update(dict.fromkeys(windows, VECTOR))
        self._new_tick()
        if snapshot:
            self.store.save_snapshot(summary)
            self.running.add(scan_id)
        else:
            self.store.save(summary)
        self._written(scan_id)
        self._stored(scan_id, summary, held, windows)

    @rule(scan_id=scan_ids)
    def mark_finished(self, scan_id: str) -> None:
        self.store.mark_finished(scan_id)
        self.running.discard(scan_id)

    @rule()
    def drop_unfinished(self) -> None:
        """A server start: every scan a dead server left running goes, and nothing else does."""
        dropped = self.store.drop_unfinished()
        assert dropped == len(self.running & set(self.rows))
        for scan_id in list(self.running):
            self._forget(scan_id)

    @rule(scan_id=scan_ids)
    def delete(self, scan_id: str) -> None:
        assert self.store.delete(scan_id) == (scan_id in self.rows)
        self._forget(scan_id)

    @rule()
    def delete_all(self) -> None:
        assert self.store.delete_all() == len(self.rows)
        for scan_id in IDS:
            self._forget(scan_id)

    # ── what happens to a scan file behind the store's back ─────────────────

    @precondition(lambda self: self.rows)
    @rule(data=st.data(), keep=st.floats(0.0, 0.999))
    def truncate(self, data: st.DataObject, keep: float) -> None:
        """A write cut short: the file names nothing legibly, so nothing may be served until it is gone."""
        scan_id = data.draw(st.sampled_from(sorted(self.rows)), label="scan")
        path = self.store._path(scan_id)
        raw = path.read_text(encoding="utf-8")
        self._new_tick()
        path.write_text(raw[: int(len(raw) * keep)], encoding="utf-8")
        self._written(scan_id)
        self.owed[scan_id] = (EVERYTHING, set())
        self.readable.discard(scan_id)

    @precondition(lambda self: self.readable)
    @rule(data=st.data())
    def break_schema(self, data: st.DataObject) -> None:
        """Another schema version, or a hand edit: still JSON, no longer a summary. Every file it names stays blocked."""
        scan_id = data.draw(st.sampled_from(sorted(self.readable)), label="scan")
        path = self.store._path(scan_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["total"] = "not a number"
        self._new_tick()
        path.write_text(json.dumps(raw), encoding="utf-8")
        self._written(scan_id)
        named = {str(Path(row["abs_path"]).resolve()) for row in raw["results"]}
        self.owed[scan_id] = (AT_LEAST, self.owed[scan_id][1] | named)
        self.readable.discard(scan_id)

    @precondition(lambda self: self.rows)
    @rule(data=st.data(), images=image_rows, flip=st.booleans(), same_mtime=st.booleans())
    def rewrite_in_place(self, data: st.DataObject, images: dict[str, bool], flip: bool, same_mtime: bool) -> None:
        """The file rewritten where it is (no new inode), with its modification time put back or not.

        With *flip* the rows are the same and every verdict is the other one: a file of the same length.
        """
        scan_id = data.draw(st.sampled_from(sorted(self.rows)), label="scan")
        if flip and self.verdicts[scan_id]:
            images = {rel: not minor for rel, minor in self.verdicts[scan_id].items()}
        path = self.store._path(scan_id)
        before = path.stat()
        summary = self._summary(scan_id, images)
        self._new_tick()
        path.write_text(summary.model_dump_json(), encoding="utf-8")
        if same_mtime:
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self._written(scan_id)
        # The store was not told: what it holds in memory is unchanged.
        held, windows = self.embeddings.get(scan_id, set()), self.windows.get(scan_id, set())
        self._stored(scan_id, summary, set(), set())
        for model, was in ((self.embeddings, held), (self.windows, windows)):
            if was:
                model[scan_id] = was
            else:
                model.pop(scan_id, None)

    # ── what must hold after every step ─────────────────────────────────────

    @invariant()
    def the_cache_folder_holds_the_stored_scans_and_their_markers(self) -> None:
        assert self.store.list_ids() == sorted(self.rows)
        assert sorted(p.name for p in self.cache.glob("*.running")) == sorted(f"{i}.running" for i in self.running)
        assert self.running <= set(self.rows)
        left = [p.name for p in self.cache.iterdir() if p.suffix not in (".json", ".running")]
        assert not left, left

    @invariant()
    def a_readable_scan_loads_with_its_rows_and_held_vectors(self) -> None:
        for scan_id in IDS:
            if scan_id not in self.rows:
                assert self.store.load(scan_id) is None
            elif scan_id in self.readable:
                summary = self.store.load(scan_id)
                assert {r.rel_path for r in (summary.clips if summary.is_speech else summary.results)} == self.rows[
                    scan_id
                ]
                assert set(summary.embeddings) == self.embeddings.get(scan_id, set())
                assert set(summary.voice_windows) == self.windows.get(scan_id, set())

    @invariant()
    def vectors_are_held_in_memory_only_and_go_with_their_scan(self) -> None:
        for scan_id in IDS:
            assert set(self.store.held_embeddings(scan_id)) == self.embeddings.get(scan_id, set())
            assert set(self.store.held_voice_windows(scan_id)) == self.windows.get(scan_id, set())
        assert set(self.embeddings) | set(self.windows) <= set(self.rows)
        for path in self.cache.iterdir():
            text = path.read_text(encoding="utf-8")
            assert not [secret for secret in SECRETS if secret in text], path.name

    @invariant()
    def an_under_18_exposed_file_is_blocked_while_any_scan_file_says_so(self) -> None:
        damaged = any(kind != EXACT for kind, _ in self.owed.values())
        for rel in FILES:
            target = self.folder / rel
            blocked = self.blocks.reason(target) is not None
            owed = any(kind == EVERYTHING or str(target.resolve()) in paths for kind, paths in self.owed.values())
            if owed:
                assert blocked, rel
            elif not damaged:
                assert not blocked, rel  # nothing stale: no stored scan reads it that way any more


def test_scan_store_model() -> None:
    # The number of runs is the profile's (conftest.py), so HYPOTHESIS_PROFILE=deep hunts here too.
    run_state_machine_as_test(ScanCache, settings=settings(stateful_step_count=25, deadline=None))
