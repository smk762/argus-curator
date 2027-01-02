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
from collections.abc import Iterator, Mapping
from pathlib import Path

import structlog

from argus_curator.models import ImageResult, ScanSummary, WithheldReason
from argus_curator.selection import MinorExposedMode, minor_exposed_mode, minor_withheld_reason
from argus_curator.store import ScanStore

logger = structlog.get_logger()

# What a scan file that cannot be read says of a file: the rule has nothing to judge, and fails closed.
_UNREADABLE: WithheldReason = "minor-unchecked"

_Verdicts = Mapping[Path, WithheldReason]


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


def _add(into: dict[Path, WithheldReason], file: Path, reason: WithheldReason) -> None:
    if reason == "minor-exposed" or file not in into:
        into[file] = reason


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
    something else touched the scan file.
    """

    def __init__(self, store: ScanStore, rule: MinorExposedMode | None = None) -> None:
        self._store = store
        self._rule = rule if rule is not None else minor_exposed_mode()
        self._lock = threading.Lock()
        self._by_file: dict[Path, tuple[tuple[int, int, int, int, int], _Verdicts | None]] = {}

    def _scan_paths(self, summary: ScanSummary) -> dict[Path, WithheldReason]:
        blocked: dict[Path, WithheldReason] = {}
        for r in summary.results:
            if (reason := minor_withheld_reason(r, self._rule)) is not None:
                for file in _files_of(summary, r):
                    _add(blocked, file, reason)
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

    def _verdicts(self) -> Iterator[_Verdicts | None]:
        """What each saved scan withholds, one scan at a time; ``None`` for one that withholds every file."""
        seen: set[Path] = set()
        for path in self._store.cache_dir.glob("*.json"):
            seen.add(path)
            try:
                st = path.stat()
            except OSError:  # removed meanwhile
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
                    yield None
                    continue
                try:
                    cached = (version, self._scan_paths(ScanSummary.model_validate_json(raw)))
                except Exception as exc:
                    # Fail closed: keep what it blocked before, plus every file it still names.
                    logger.warning("minor_blocklist_scan_unreadable", file=path.name, error=str(exc))
                    named = self._named_paths(raw)
                    if named is None or prior is None:
                        cached = (version, None)
                    else:
                        cached = (version, {**dict.fromkeys(named, _UNREADABLE), **prior})
                with self._lock:
                    self._by_file[path] = cached
            yield cached[1]
        with self._lock:
            for gone in set(self._by_file) - seen:
                self._by_file.pop(gone, None)

    def reason(self, target: Path) -> WithheldReason | None:
        """Why the file *target* resolves to is withheld now, or ``None``."""
        resolved = Path(os.path.realpath(target))
        found: WithheldReason | None = None
        for verdicts in self._verdicts():
            reason = _UNREADABLE if verdicts is None else verdicts.get(resolved)
            if reason == "minor-exposed":
                return reason
            found = found or reason
        return found

    def rows(self, summary: ScanSummary) -> dict[str, WithheldReason]:
        """``rel_path`` -> why its file is withheld, for the rows of *summary* whose file is.

        *summary* counts too, whether or not it is still saved.
        """
        every_file: WithheldReason | None = None
        merged = self._scan_paths(summary)
        for verdicts in self._verdicts():
            if verdicts is None:
                every_file = _UNREADABLE
                continue
            for file, reason in verdicts.items():
                _add(merged, file, reason)
        if not merged and every_file is None:
            return {}
        found: dict[str, WithheldReason] = {}
        for r in summary.results:
            reasons = {merged.get(file) for file in _files_of(summary, r)}
            if "minor-exposed" in reasons:
                found[r.rel_path] = "minor-exposed"
            elif every_file is not None or "minor-unchecked" in reasons:
                found[r.rel_path] = "minor-unchecked"
        return found
