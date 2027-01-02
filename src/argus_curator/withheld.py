"""Which files the under-18 rule withholds: the one answer ``/image``, ``/thumb``, select and export share.

:mod:`argus_curator.selection` judges one row. :class:`WithheldFiles` answers for
the resolved file, from every saved scan. Anything that hands out or copies a
scanned image asks it, never a row alone.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import get_args

import structlog

from argus_curator import declared
from argus_curator.models import ImageResult, ScanSummary, WithheldReason
from argus_curator.selection import Held, MinorExposedMode, minor_exposed_mode, minor_withheld_reason
from argus_curator.store import ScanStore, default_cache_dir

logger = structlog.get_logger()

_Verdicts = Mapping[Path, Held]


def _unreadable(scan: str) -> Held:
    """What a scan file that cannot be read says of a file: the rule has nothing to judge, and fails closed."""
    return Held("minor-unchecked", scan, readable=False)


class ScansUnreadable(RuntimeError):
    """Nothing was exported, because a saved scan (or the store they are in) cannot be read."""

    @classmethod
    def by(cls, scans: Collection[str]) -> ScansUnreadable:
        """The refusal naming *scans* (``Held.scan``; "" is the store itself)."""
        if "" in scans:
            return cls("the scan store can't be read, and holds every file back until it can")
        names = ", ".join(sorted(scans))
        return cls(f"saved scan {names} can't be read, and holds the files back until it is fixed or deleted")


def _row_names(folder: str | None, abs_path: str | None, rel_path: str | None) -> list[str]:
    """Where the scan found a row's file, and where its path leads now."""
    return [raw for raw in (abs_path, str(Path(folder) / rel_path) if folder and rel_path else None) if raw]


def _files_of(summary: ScanSummary, row: ImageResult) -> set[Path]:
    """The resolved files *row* names. A name no file can have is left out, and the other still counts."""
    files: set[Path] = set()
    for raw in _row_names(summary.folder, row.abs_path, row.rel_path):
        # realpath answers for a path it cannot read too, and raises no RuntimeError on a 3.12 loop
        with contextlib.suppress(ValueError, OSError):
            files.add(Path(os.path.realpath(raw)))
    return files


def _first(a: Held | None, b: Held | None) -> Held | None:
    """The verdict to give of two (``Held.rank``); *a* when they rank the same."""
    if a is None or (b is not None and b.rank < a.rank):
        return b
    return a


def open_default_store() -> ScanStore:
    """The default scan store, for a caller that names none."""
    try:
        return ScanStore()
    except OSError as exc:
        raise ScansUnreadable(
            f"the scan store {default_cache_dir()} can't be opened ({exc.strerror or exc}), so the under-18 rule can't "
            f"be checked; set {declared.CACHE_DIR.name}, or pass withheld=WithheldFiles(ScanStore(path))"
        ) from exc


class WithheldFiles:
    """Resolved paths of every under-18 file any cached scan reads as exposed or could not check.

    Every reader decides from the *resolved* file, never the path a request or a
    row spells, so all of them land on the same verdict. Every cached scan
    counts, not only the one a request names. Each scan file is parsed once per
    version (device, inode, size, mtime in ns and ctime in ns). An atomic re-save
    changes the inode; an in-place rewrite of the same length whose mtime is then
    set back still changes ctime, so neither can keep a stale verdict.

    It fails closed: a scan file that does not parse blocks every file it names,
    and one that names nothing legibly (truncated, not JSON) blocks every file
    until it is fixed or deleted. ``None`` in the cache stands for that. A read
    that fails is not cached: pinning that version would block every file until
    something else touched the scan file. An unreadable scan store holds
    everything back.
    """

    def __init__(self, store: ScanStore, rule: MinorExposedMode | None = None) -> None:
        self._store = store
        self._rule = rule if rule is not None else minor_exposed_mode()
        self._lock = threading.Lock()
        self._by_file: dict[Path, tuple[tuple[int, int, int, int, int], _Verdicts | None]] = {}

    def _scan_paths(self, summary: ScanSummary, scan: str) -> dict[Path, Held]:
        blocked: dict[Path, Held] = {}
        says = {reason: Held(reason, scan) for reason in get_args(WithheldReason)}
        for r in summary.results:
            if (reason := minor_withheld_reason(r, self._rule)) is not None:
                for file in _files_of(summary, r):
                    blocked[file] = _first(blocked.get(file), says[reason]) or says[reason]
        return blocked

    @staticmethod
    def _named_paths(raw: str) -> frozenset[Path] | None:
        """Every file an unparseable scan file names, whatever its verdict; ``None`` when it names none legibly."""
        try:
            data = json.loads(raw)
            folder = data.get("folder")
            blocked: set[Path] = set()
            for row in data["results"]:
                names = _row_names(folder, row.get("abs_path"), row.get("rel_path"))
                blocked.update(Path(os.path.realpath(raw_path)) for raw_path in names)
        except Exception:
            return None
        return frozenset(blocked)

    def _verdicts(self) -> Iterator[tuple[str, _Verdicts | None]]:
        """Each saved scan and what it withholds; ``None`` for one (or a store) that withholds every file."""
        seen: set[Path] = set()
        try:
            # listdir, so that a store that cannot be read is an error here (see below).
            names = [name for name in os.listdir(self._store.cache_dir) if name.endswith(".json")]
        except FileNotFoundError:  # no store, so no saved scan
            names = []
        except OSError as exc:
            logger.warning("minor_blocklist_store_unreadable", error=str(exc))
            yield "", None
            return
        for path in (self._store.cache_dir / name for name in names):
            seen.add(path)
            try:
                st = path.stat()
            except FileNotFoundError:  # removed meanwhile
                continue
            except OSError as exc:
                logger.warning("minor_blocklist_scan_unreadable", file=path.name, error=str(exc))
                yield path.stem, None
                continue
            version = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            with self._lock:
                cached = self._by_file.get(path)
            if cached is None or cached[0] != version:
                prior: _Verdicts | None = cached[1] if cached is not None else {}
                # Parsed outside the lock: a large scan re-saved every few seconds
                # while it runs must not hold up every other reader.
                try:
                    raw = path.read_text(encoding="utf-8")
                except FileNotFoundError:  # removed meanwhile
                    continue
                except OSError as exc:
                    # Not cached: the version above is the file we failed to read,
                    # and pinning it would block every image until something else touched it.
                    logger.warning("minor_blocklist_scan_unreadable", file=path.name, error=str(exc))
                    yield path.stem, None
                    continue
                try:
                    cached = (version, self._scan_paths(ScanSummary.model_validate_json(raw), path.stem))
                except Exception as exc:
                    # Fail closed: keep what it blocked before, plus every file it still names.
                    logger.warning("minor_blocklist_scan_unreadable", file=path.name, error=str(exc))
                    named = self._named_paths(raw)
                    if named is None or prior is None:
                        cached = (version, None)
                    else:
                        cached = (version, {**dict.fromkeys(named, _unreadable(path.stem)), **prior})
                with self._lock:
                    self._by_file[path] = cached
            yield path.stem, cached[1]
        with self._lock:
            for gone in set(self._by_file) - seen:
                self._by_file.pop(gone, None)

    def held(self, target: Path) -> Held | None:
        """Why the file *target* resolves to is withheld now, or ``None``."""
        resolved = Path(os.path.realpath(target))
        found: Held | None = None
        for scan, verdicts in self._verdicts():
            found = _first(found, _unreadable(scan) if verdicts is None else verdicts.get(resolved))
            if found is not None and found.rank == 0:
                break
        return found

    def rows(self, summary: ScanSummary) -> dict[str, Held]:
        """``rel_path`` -> why its file is withheld, for the rows of *summary* whose file is.

        *summary* counts too, whether or not it is still saved.
        """
        every_file: Held | None = None
        merged = self._scan_paths(summary, summary.scan_id)
        for scan, verdicts in self._verdicts():
            if verdicts is None:
                every_file = _first(every_file, _unreadable(scan))
                continue
            for file, held in verdicts.items():
                merged[file] = _first(merged.get(file), held) or held
        if not merged and every_file is None:
            return {}
        found: dict[str, Held] = {}
        for r in summary.results:
            verdict = every_file
            for file in _files_of(summary, r):
                verdict = _first(merged.get(file), verdict)
            if verdict is not None:
                found[r.rel_path] = verdict
        if others := Counter(held.scan for held in found.values() if held.scan != summary.scan_id):
            # keep_reason has no room for the scan, and deleting it is what releases the file.
            logger.info("rows_withheld_by_other_scans", scan_id=summary.scan_id, scans=dict(others))
        return found
