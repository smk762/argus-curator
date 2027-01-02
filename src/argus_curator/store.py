"""On-disk scan cache keyed by ``scan_id``.

Open decision #3 (resolved): scans are cached rather than recomputed, which is
what makes paginated ``GET /scan/{id}`` and export-by-id possible. The store is
a flat directory of ``<scan_id>.json`` files — no database, easy to inspect,
easy to wipe.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import threading
import uuid
from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from pydantic import ValidationError

from argus_curator import declared
from argus_curator.models import STORE_CONTEXT, ScanSummary

logger = structlog.get_logger()


def default_cache_dir() -> Path:
    if configured := declared.CACHE_DIR.get():
        return Path(configured).expanduser()  # .env and the suite file are not read by a shell
    return Path(os.path.expanduser("~/.cache/argus_curator/scans"))


class SupersededError(RuntimeError):
    """A snapshot was not stored: its scan was deleted, or saved again, while it was being written."""


class ScansUnreadable(RuntimeError):
    """A saved scan (or the store they are in) cannot be read, so what was asked of it is refused."""

    @classmethod
    def by(cls, scans: Collection[str]) -> ScansUnreadable:
        """The refusal naming *scans* (``Held.scan``; "" is the store itself)."""
        if "" in scans:
            return cls("the scan store can't be read, and holds every file back until it can")
        names = ", ".join(sorted(scans))
        return cls(f"saved scan {names} can't be read, and holds the files back until it is fixed or deleted")


class ScanStore:
    """Persist and retrieve :class:`ScanSummary` objects by ``scan_id``."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # scan_id -> {rel_path: semantic embedding, or a speech scan's speaker
        # embedding (#187)}, in memory only (#188): never
        # written to the cache dir, gone on restart, and dropped with the scan
        # or its rows by delete, delete_all and save.
        self._embeddings: dict[str, dict[str, Any]] = {}
        # scan_id -> {rel_path: a speech clip's second-voice window embeddings
        # (#217)}, held exactly as _embeddings is, under the same lock.
        self._voice_windows: dict[str, dict[str, Any]] = {}
        self._embeddings_lock = threading.Lock()
        # A save's replace-then-hold and a delete's unlink-then-drop each run whole:
        # a delete landing between a save's two steps would leave the vectors of a
        # scan that is gone. Re-entrant, and always taken before _embeddings_lock.
        self._write_lock = threading.RLock()
        # Saves still in flight, oldest first: temp file -> the scan file it is for,
        # guarded by _write_lock. A delete, or a save that started later and landed
        # first, takes a save out of here, and one no longer here must not land.
        self._in_flight: dict[Path, Path] = {}

    def _hold_embeddings(self, summary: ScanSummary) -> None:
        """Keep *summary*'s embeddings, or prune the held ones to its rows.

        A summary carrying embeddings (a finished scan) replaces what is held.
        One without (a snapshot, or a reloaded copy saved after rows were
        dropped) prunes the held set to its rows, so a deleted or moved image's
        vector goes with its row.
        """
        # A speech scan's rows are its clips, and its embeddings speaker ones (#187).
        rows = {r.rel_path for r in (summary.clips if summary.is_speech else summary.results)}
        with self._embeddings_lock:
            for held, given in ((self._embeddings, summary.embeddings), (self._voice_windows, summary.voice_windows)):
                source = given or held.get(summary.scan_id)
                if not source:
                    continue
                kept = {rel: v for rel, v in source.items() if rel in rows}
                if kept:
                    held[summary.scan_id] = kept
                else:
                    held.pop(summary.scan_id, None)

    def held_embeddings(self, scan_id: str) -> dict[str, Any]:
        """A copy of the embeddings held for *scan_id* (empty when none are)."""
        with self._embeddings_lock:
            return dict(self._embeddings.get(scan_id, {}))

    def held_voice_windows(self, scan_id: str) -> dict[str, Any]:
        """A copy of the second-voice window embeddings held for *scan_id* (empty when none are)."""
        with self._embeddings_lock:
            return dict(self._voice_windows.get(scan_id, {}))

    def _path(self, scan_id: str) -> Path:
        # Guard against path traversal via a crafted scan_id.
        safe = scan_id.replace("/", "_").replace("\\", "_").replace("..", "_")
        return self.cache_dir / f"{safe}.json"

    def _marker(self, scan_id: str) -> Path:
        return self._path(scan_id).with_suffix(".running")

    def save(self, summary: ScanSummary) -> Path | None:
        """Store *summary*; ``None`` if its scan was deleted, or a later save of it landed, meanwhile."""
        return self._save(summary, running=False)

    def _save(self, summary: ScanSummary, *, running: bool) -> Path | None:
        path = self._path(summary.scan_id)
        # Replace atomically so a reader never sees a half-written summary. Each
        # writer has its own temp file: two saves of one scan (a running scan's
        # snapshot and a delete, say) must not write into, or move, each other's.
        tmp = self.cache_dir / f"{path.stem}.{uuid.uuid4().hex}.json.tmp"
        with self._write_lock:
            self._in_flight[tmp] = path
        try:
            with tmp.open("x", encoding="utf-8") as fh:
                fh.write(summary.model_dump_json(context=STORE_CONTEXT))
            with self._write_lock:
                if landed := tmp in self._in_flight:
                    if running:
                        # Marker first: a kill between the two then leaves nothing unmarked.
                        self._marker(summary.scan_id).touch()
                    tmp.replace(path)
                    self._supersede(path, before=tmp)
                    self._hold_embeddings(summary)
            if not landed:
                tmp.unlink(missing_ok=True)
                logger.info("scan_save_superseded", scan_id=summary.scan_id)
                return None
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        finally:
            with self._write_lock:
                self._in_flight.pop(tmp, None)
        return path

    def _supersede(self, path: Path, before: Path | None = None) -> None:
        """Stop the saves of *path* in flight from landing: all, or those started before *before*'s.

        Call with ``_write_lock`` held.
        """
        for tmp, target in list(self._in_flight.items()):
            if tmp == before:
                break
            if target == path:
                del self._in_flight[tmp]

    def _temps(self, scan_id: str) -> list[Path]:
        """This scan's temp files: ``<id>.<random>.json.tmp``, and the older ``<id>.json.tmp``."""
        stem = self._path(scan_id).stem
        found = [self.cache_dir / f"{stem}.json.tmp"]
        for tmp in self.cache_dir.glob(f"{glob.escape(stem)}.*.json.tmp"):
            middle = tmp.name[len(stem) + 1 : -len(".json.tmp")]
            if "." not in middle:  # not another scan's, e.g. "<id>.v2"
                found.append(tmp)
        return found

    def save_snapshot(self, summary: ScanSummary) -> Path:
        """Save a scan still running, so a server killed mid-scan can be told from one that finished.

        The marker is a file of its own, not a field: rows are re-saved from
        loaded copies, and a stale copy must not make a finished scan look unfinished.

        Raises :class:`SupersededError` if it did not land: the scanner sends an under-18
        exposure out only once a snapshot holding it is on disk, so it must hear of that.
        """
        path = self._save(summary, running=True)
        if path is None:
            raise SupersededError(f"scan {summary.scan_id} was deleted or saved again meanwhile")
        return path

    def mark_finished(self, scan_id: str) -> None:
        """The saved summary is the result: it survives :meth:`drop_unfinished` from now on."""
        with self._write_lock:
            self._marker(scan_id).unlink(missing_ok=True)

    def drop_unfinished(self) -> int:
        """Remove scans a dead server left part-way. Returns how many had a snapshot.

        For startup only, when nothing here is running. One that cannot be
        removed is logged and left marked, so the next start tries again.
        """
        count = 0
        for marker in self.cache_dir.glob("*.running"):
            try:
                count += self.delete(marker.stem)
            except OSError as exc:
                logger.warning("unfinished_scan_drop_failed", scan_id=marker.stem, error=str(exc))
        return count

    def load(self, scan_id: str) -> ScanSummary | None:
        """The saved scan, or ``None`` when there is none; :class:`ScansUnreadable` when its file is damaged."""
        path = self._path(scan_id)
        with self._write_lock:
            try:
                raw = path.read_text(encoding="utf-8")
            except FileNotFoundError:  # never saved, or a delete got there first
                return None
            except (OSError, UnicodeDecodeError) as exc:
                raise self._unreadable(path, exc) from exc
            embeddings = self.held_embeddings(scan_id)
            voice_windows = self.held_voice_windows(scan_id)
        try:
            summary = ScanSummary.model_validate_json(raw)
        except ValidationError as exc:
            raise self._unreadable(path, exc) from exc
        summary.embeddings.update(embeddings)
        summary.voice_windows.update(voice_windows)
        return summary

    @staticmethod
    def _unreadable(path: Path, exc: Exception) -> ScansUnreadable:
        # The cause goes to the log only: a validation error quotes the file.
        logger.warning("scan_unreadable", file=path.name, error=str(exc))
        return ScansUnreadable.by([path.stem])

    def load_page(
        self,
        scan_id: str,
        offset: int = 0,
        limit: int | None = None,
    ) -> ScanSummary | None:
        """Load a scan but return only a slice of ``results`` (for the grid)."""
        summary = self.load(scan_id)
        if summary is None:
            return None
        # A speech scan's rows are its clips (#186); an image scan's, its results.
        rows = summary.clips if summary.is_speech else summary.results
        sliced = rows[offset:] if limit is None else rows[offset : offset + limit]
        if summary.is_speech:
            summary.clips = sliced
        else:
            summary.results = sliced
        summary.offset = offset
        summary.limit = limit
        summary.returned = len(sliced)
        return summary

    def list_ids(self) -> list[str]:
        return sorted(p.stem for p in self.cache_dir.glob("*.json"))

    def list_meta(self) -> list[dict[str, object]]:
        """Scan id, folder, and image count, newest first. Skips unreadable files."""
        rows: list[dict[str, object]] = []
        for path in self.cache_dir.glob("*.json"):
            # All of it inside the try: a delete can remove the file between the
            # read and the stat, and a hand-edited file need not be an object.
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                updated = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
                row = {
                    "scan_id": data.get("scan_id") or path.stem,
                    "folder": data.get("folder") or "",
                    "total": int(data.get("total") or 0),
                    "updated_at": updated,
                }
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            rows.append(row)
        rows.sort(key=lambda row: str(row["updated_at"]), reverse=True)
        return rows

    def delete(self, scan_id: str) -> bool:
        path = self._path(scan_id)
        with self._write_lock:
            # A save that failed part-way leaves this behind, and nothing else would remove it.
            # A save still in flight removes its own.
            for tmp in self._temps(scan_id):
                if tmp not in self._in_flight:
                    tmp.unlink(missing_ok=True)
            existed = path.exists()
            path.unlink(missing_ok=True)
            self._supersede(path)  # or a save in flight would bring the scan back
            with self._embeddings_lock:
                self._embeddings.pop(scan_id, None)
                self._voice_windows.pop(scan_id, None)
            # Last: if the snapshot would not go, the next start still knows to drop it.
            self._marker(scan_id).unlink(missing_ok=True)
        return existed

    def delete_all(self) -> int:
        """Remove every cached scan, half-written ones and markers included. Returns how many."""
        count = 0
        with self._write_lock:
            self._in_flight.clear()  # no save in flight may bring a scan back
            with self._embeddings_lock:
                self._embeddings.clear()
                self._voice_windows.clear()
            paths = [path for pattern in ("*.json", "*.json.tmp", "*.running") for path in self.cache_dir.glob(pattern)]
            for path in paths:
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
                    count += path.suffix == ".json"
        return count
