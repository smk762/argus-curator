"""Export I/O: the modality-neutral half of an export, shared by the image and speech exports.

Destination naming (:func:`plan_dest_paths`), the file transfer that never
deletes its source (:func:`transfer_one`), atomic text writes
(:func:`write_text_atomically`), spreadsheet-safe CSV cells (:func:`text_cell`)
and the names of the export's own files. It imports neither ``export`` nor
``speech_export``, so both can import it.
"""

from __future__ import annotations

import errno
import filecmp
import hashlib
import os
import secrets
import shutil
import stat
import tempfile
import threading
import unicodedata
from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path, PurePosixPath
from typing import Any

import structlog
from argus_cortex.fs import write_atomic

from argus_curator.models import ExportConflict, ExportMode, ImageResult

logger = structlog.get_logger()

# A progress sink: called with {"phase": str, "done": int, "total": int}.
ProgressFn = Callable[[dict[str, Any]], None]

MANIFEST_NAME = "manifest.jsonl"
REPORT_NAME = "curation_report.csv"
RUN_STATS_NAME = "run_stats.json"

# Held from a move's check of its destination until the file is there. Two exports into one
# folder run on two server threads, and a rename replaces whatever landed since the check.
_MOVE_LOCK = threading.RLock()


def move_lock(mode: ExportMode) -> AbstractContextManager[object]:
    """What an export holds around one item: under ``move`` no other move in this process runs meanwhile.

    Re-entrant, so an item's checks, its sidecars and :func:`transfer_one` can share it.
    """
    return _MOVE_LOCK if mode == "move" else nullcontext()


def _norm_name(name: str) -> str:
    """Collision key for a basename.

    Destination filesystems may be case-insensitive (APFS/NTFS/exFAT/SMB) or
    Unicode-normalising, so names differing only in case or normal form must
    count as one destination entry. Unicode's canonical caseless match: folding
    case can leave combining marks out of order, so the folded name is normalised too.
    """
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


# The export's own files sit at the root of the destination. With sidecars
# carried, an image there may not take one of these stems: "run_stats.png"
# would carry a "run_stats.json" that the run stats then overwrite.
_RESERVED_STEMS = frozenset(_norm_name(PurePosixPath(n).stem) for n in (MANIFEST_NAME, REPORT_NAME, RUN_STATS_NAME))


def _suffixed(rel_path: str, digest_len: int) -> str:
    # surrogateescape keeps un-decodable filesystem bytes hashable; the hash is
    # naming-only, so opt out of FIPS restrictions on sha1.
    digest = hashlib.sha1(rel_path.encode("utf-8", "surrogateescape"), usedforsecurity=False).hexdigest()
    p = PurePosixPath(rel_path)
    return f"{p.stem}-{digest[:digest_len]}{p.suffix}"


def plan_dest_paths(selected: list[ImageResult], preserve_structure: bool, by_stem: bool = False) -> dict[str, str]:
    """Map each selected rel_path to its destination relative to the export root.

    With ``preserve_structure=False`` two rel_paths can share a basename
    (``a/IMG_0001.jpg`` + ``b/IMG_0001.jpg``); a naive flatten would silently
    overwrite one with the other. Basenames are grouped under a case-folded,
    Unicode-normalised key and every member of a colliding group is suffixed
    with a short hash of its rel_path (order-independent, so the same selection
    always yields the same names). The finished plan must then be collision-free
    as a whole: a generated name that still clashes with anything (e.g. a
    selected file literally named ``stem-<hash>.ext``) gets a longer digest, and
    the export fails loudly rather than overwrite if uniqueness is unreachable.

    With *by_stem* (carried sidecars) names collide on their stem instead:
    ``a/IMG.jpg`` and ``b/IMG.png`` would otherwise both carry to ``IMG.txt``,
    one caption overwriting the other. A name at the destination root also
    collides with :data:`_RESERVED_STEMS`, flattened or not: with
    *preserve_structure* that is the one case a file does not keep its rel_path.
    """

    def key(name: str) -> str:
        return _norm_name(PurePosixPath(name).stem if by_stem else name)

    def dest_key(dest: str) -> tuple[str, str]:
        # Collisions are per directory: a/IMG.jpg and b/IMG.jpg never meet.
        p = PurePosixPath(dest)
        return _norm_name(str(p.parent)), key(p.name)

    reserved = _RESERVED_STEMS if by_stem else frozenset()
    dests: dict[str, str] = {}
    digest_len: dict[str, int] = {}
    if preserve_structure:
        dests = {r.rel_path: r.rel_path for r in selected}
        by_key: dict[tuple[str, str], list[str]] = {}
        for rel in dests:
            by_key.setdefault(dest_key(rel), []).append(rel)
        for (parent, name), rels in by_key.items():
            # Same directory, same key: a/IMG.jpg + a/IMG.png would carry to one a/IMG.txt.
            if len(rels) > 1 or (parent == "." and name in reserved):
                logger.warning("export_basename_collision", basename=PurePosixPath(rels[0]).name, rel_paths=rels)
                digest_len.update(dict.fromkeys(rels, 8))
    else:
        by_name: dict[str, list[str]] = {}
        for r in selected:
            by_name.setdefault(key(PurePosixPath(r.rel_path).name), []).append(r.rel_path)
        for name, rels in by_name.items():
            if len(rels) == 1 and name not in reserved:
                dests[rels[0]] = PurePosixPath(rels[0]).name
            else:
                logger.warning("export_basename_collision", basename=PurePosixPath(rels[0]).name, rel_paths=rels)
                digest_len.update(dict.fromkeys(rels, 8))

    pending = set(digest_len)
    while pending:
        for rel in pending:
            name = _suffixed(rel, digest_len[rel])
            parent = PurePosixPath(rel).parent
            dests[rel] = str(parent / name) if preserve_structure and str(parent) != "." else name
        counts = Counter(dest_key(d) for d in dests.values())
        pending = {rel for rel in digest_len if counts[dest_key(dests[rel])] > 1}
        stuck = sorted(rel for rel in pending if digest_len[rel] >= 40)
        if stuck:
            raise ValueError(f"cannot de-collide flattened basenames for: {stuck}")
        for rel in pending:
            digest_len[rel] += 8
    return dests


def _same_entry(a: Path, b: Path) -> bool:
    """Whether *a* and *b* name one directory entry, a link itself rather than its target."""
    try:
        return os.path.samestat(os.lstat(a), os.lstat(b))
    except OSError:
        return False


class MoveConflict(FileExistsError):
    """A move would have replaced a different file, *kept*, at the destination."""

    def __init__(self, kept: Path) -> None:
        super().__init__(f"{kept} is already something else; a move never replaces it")
        self.kept = kept

    def report(self, source: str, dest_root: Path) -> ExportConflict:
        return ExportConflict(source=source, kept=self.kept.relative_to(dest_root).as_posix())


def refuse_replacing(src: Path, dst: Path) -> None:
    """Raise :class:`MoveConflict` when a move of *src* would replace a different file at *dst*.

    An earlier move left no source behind, so that file may be the only copy.
    A link at *dst*, or a distinct regular file with the same bytes, may be replaced.
    A missing *src* is a conflict too: it cannot be shown to be those bytes.
    """
    filecmp.clear_cache()  # it answers by path, size and mtime, so an old "same" could cover new bytes
    if dst.is_symlink() or not dst.exists():
        return
    # src or dst may already be gone, or comparison I/O may fail. Those errors
    # mean the bytes cannot be proved identical, and dst may be the only copy.
    try:
        dst_stat = os.lstat(dst)
        src_stat = os.lstat(src)
        if (
            not stat.S_ISREG(dst_stat.st_mode)
            or not stat.S_ISREG(src_stat.st_mode)
            or os.path.samestat(src_stat, dst_stat)
            or not filecmp.cmp(src, dst, shallow=False)
        ):
            raise MoveConflict(dst)
    except OSError as exc:
        raise MoveConflict(dst) from exc


def refuse_replacing_text(text: str, dst: Path) -> None:
    """:func:`refuse_replacing` for a file a move writes rather than moves: *text*, about to go to *dst*."""
    if dst.is_symlink():
        raise MoveConflict(dst)
    if not dst.exists():
        return
    if not dst.is_file() or dst.read_bytes() != text.encode("utf-8"):
        raise MoveConflict(dst)


def _drop_source(src: Path, dst: Path, created: bool) -> None:
    """End a move whose copy is at *dst* by removing *src*.

    When *src* can't be removed, the copy is taken back (unless *dst* was there before,
    not *created* by this move) and the error raised: the move failed, and a retry starts clean.
    """
    try:
        src.unlink()
    except OSError:
        if not os.path.lexists(src):
            return  # gone after all: a network mount can report a finished unlink as failed
        if created:
            dst.unlink(missing_ok=True)
        raise


def _move_file(src: Path, dst: Path) -> None:
    """Move *src* to *dst*; one that fails leaves nothing new at *dst*.

    ``shutil.move`` copies straight onto *dst* across filesystems, so a full disk left
    part of the file there, which every retry then refused to replace.
    """
    try:
        # Not os.rename: on Windows that refuses a dst that exists, on another volume too, so never says EXDEV.
        os.replace(src, dst)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise  # only EXDEV means another filesystem; other errors should fail immediately
    created = not os.path.lexists(dst)
    tmp = dst.with_name(f".{secrets.token_hex(8)}.tmp")  # no dst.name: it may already be as long as a name can be
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _drop_source(src, dst, created)


def transfer_one(src: Path, dst: Path, mode: ExportMode) -> None:
    """Put *src* at *dst* by *mode*, never deleting the source it was to copy or link.

    ``copy`` and ``symlink`` replace a file already at *dst*. ``move`` replaces only a
    link or a file with the same bytes (:func:`refuse_replacing`), and no other move
    lands between that check and the transfer (:func:`move_lock`).
    """
    with move_lock(mode):
        _transfer(src, dst, mode)


def _transfer(src: Path, dst: Path, mode: ExportMode) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    # A source that is itself a link may be dst (dest == source folder, or a parent
    # symlink): unlinking dst would delete it. Left alone, copy2 refuses it as the
    # same file and move renames it onto itself.
    if dst.is_symlink() and _same_entry(src, dst):
        if mode in ("copy", "symlink"):
            raise shutil.SameFileError(f"{dst} is the source file")
        return
    if mode == "move":
        # Resolve a link source before dst changes: a source linking through dst
        # (src -> dst -> X) would otherwise resolve to dst itself once dst is
        # unlinked, and dst would end up a link to itself.
        target = src.resolve() if src.is_symlink() else None
        if target is not None and target == dst.parent.resolve() / dst.name:
            raise shutil.SameFileError(f"{src} resolves to {dst}")
        if dst.is_symlink():
            # A link left by an earlier symlink export.
            dst.unlink()
        elif dst.exists() and os.path.samefile(src, dst):
            # src is a link to the file at dst (a symlink export moved back into its
            # source): renaming it over dst would replace the data with a link to itself.
            raise shutil.SameFileError(f"{dst} is the source file")
        refuse_replacing(src, dst)
        if target is not None:
            # Renaming the link keeps its text, and a relative target would then
            # resolve against dst's folder and dangle. Link dst to the resolved
            # target (as mode="symlink" does), then drop the source link.
            tmp = dst.with_name(f".{dst.name}.{secrets.token_hex(8)}.tmp")
            tmp.symlink_to(target)
            try:
                os.replace(tmp, dst)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            _drop_source(src, dst, created=True)  # refuse_replacing lets a link replace no file
        else:
            _move_file(src, dst)
    elif mode == "symlink":
        target = src.resolve()
        if dst.is_symlink():
            dst.unlink()  # removes only the link (e.g. an earlier symlink export's)
        elif dst.exists():
            # dst may *be* the source (dest == source folder, or a parent symlink):
            # unlinking it would delete the original, as copy refuses to do.
            if os.path.samefile(dst, target):
                raise shutil.SameFileError(f"{dst} is the source file")
            dst.unlink()
        dst.symlink_to(target)
    else:  # copy
        # Resolve a link source before dst changes: a source linking through dst
        # (src -> dst -> X) would otherwise dangle once dst is unlinked.
        real_src = src.resolve() if src.is_symlink() else src
        if src.is_symlink() and real_src == dst.parent.resolve() / dst.name:
            raise shutil.SameFileError(f"{src} resolves to {dst}")
        if dst.is_symlink():
            if src.is_symlink() and not real_src.exists():
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(src))
            # A link left by an earlier symlink export: copying through it would overwrite its target.
            dst.unlink()
        shutil.copy2(real_src, dst)


def process_umask() -> int:
    """The process umask, never changed to read it: another thread may be creating a file meanwhile."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Umask:"):
                return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass  # no /proc: see what a create is left with
    with tempfile.TemporaryDirectory(prefix="argus-umask-") as folder:
        fd = os.open(Path(folder) / "probe", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o777)
        try:
            return 0o777 & ~stat.S_IMODE(os.fstat(fd).st_mode)
        finally:
            os.close(fd)


def write_text_atomically(path: Path, text: str, *, newline: str | None = None) -> None:
    """Write *text* to *path* through a fresh temp file and a rename; a failure leaves *path* as it was.

    Delegates to :func:`argus_cortex.fs.write_atomic`, which writes bytes
    directly (no platform newline translation, matching ``newline=""``). Its temp
    file is created exclusively under a random name, so a link planted at one is never
    written through. The file gets the permissions a plain create would, not the
    temp file's ``0o600``: another user's trainer reads the export.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # write_atomic encodes str to UTF-8 and writes in binary mode ("wb"), so
    # callers passing newline="" (e.g. CSV with explicit \r\n) are never double-translated.
    payload = text if newline in (None, "") else text.replace("\n", newline)
    write_atomic(path, payload, encoding="utf-8", mode=0o666 & ~process_umask())


# A spreadsheet reads a cell starting with one of these as a formula (or DDE).
_FORMULA_LEADS = ("=", "+", "-", "@", "\t", "\r")


def text_cell(value: str) -> str:
    """*value* (a path or label from outside) made safe to open in a spreadsheet.

    A formula lead (``= + - @``, tab, CR) gets a quote, including one that sits
    behind whitespace a spreadsheet strips before it decides the cell is a formula.
    """
    lead = value.lstrip(" \t\r\n")
    if value[:1] in _FORMULA_LEADS or lead[:1] in _FORMULA_LEADS:
        return f"'{value}"
    return value
