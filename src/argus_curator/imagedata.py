"""An image's bytes, read when a phase needs them (#316).

A scan of a folder holds one :class:`FileData` per image, not its bytes, so
memory no longer grows with the dataset. Every phase must still see the same
picture: an age, nudity or policy check that read a swapped file would be
recorded against pixels the other checks never saw. So the handle pins the
content by sha256 when the file is collected, and a read that no longer matches
raises :class:`SourceChanged` and marks the handle, which the scan turns into a
rejected row.
"""

from __future__ import annotations

import errno
import os
import stat
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from argus_cortex.hashing import sha256_hex

__all__ = ["FileData", "ImageData", "SourceChanged", "load", "sha256_of"]


class SourceChanged(OSError):
    """A scanned file was modified, replaced or removed after the scan collected it."""


def _check_no_links(abs_path: Path) -> None:
    """Refuse symlinks and Windows reparse points (junctions) in any component."""
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    for cur in (*reversed(abs_path.parents[:-1]), abs_path):  # every component below the root, topmost first
        st = os.lstat(cur)
        if stat.S_ISLNK(st.st_mode) or (reparse and getattr(st, "st_file_attributes", 0) & reparse):
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(cur))


def _open_no_links(path: str) -> int:
    """A read descriptor for *path*, refusing a symlink at any component, not only the last."""
    if any_link := getattr(os, "O_NOFOLLOW_ANY", 0):  # macOS: one open, so the folders above need only search
        return os.open(path, os.O_RDONLY | any_link)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    abs_path = Path(os.path.abspath(path))
    root, *parts = abs_path.parts
    if not parts:
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
    if os.open not in os.supports_dir_fd:  # Windows: verify components before opening
        _check_no_links(abs_path)
        return os.open(path, flags)
    # O_PATH (Linux) needs only search permission on the folders above.
    folder = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY
    parent = os.open(root, folder)
    try:
        for part in parts[:-1]:
            child = os.open(part, folder | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        return os.open(parts[-1], flags, dir_fd=parent)
    finally:
        os.close(parent)


def _read(path: str) -> bytes:
    # *path* was resolved inside the scan folder: a link put there since is not followed.
    fd = _open_no_links(path)
    with os.fdopen(fd, "rb") as fh:
        return fh.read()


@dataclass(frozen=True)
class FileData:
    """One scanned file: where it is, what it held, and the crop (if any) to apply on each read."""

    path: str
    sha256: str
    transforms: tuple[Callable[[bytes], bytes], ...] = ()
    # Shared with every handle derived by then(), so the scan sees it on whichever it holds.
    changed: threading.Event = field(default_factory=threading.Event, compare=False)

    @classmethod
    def open(cls, path: str) -> FileData:
        """Pin the content *path* holds now (raises ``OSError`` when it cannot be read)."""
        return cls(path, sha256_hex(_read(path)))

    def then(self, transform: Callable[[bytes], bytes]) -> FileData:
        return replace(self, transforms=(*self.transforms, transform))

    def read(self) -> bytes:
        try:
            data = _read(self.path)
        except OSError as exc:
            self.changed.set()
            raise SourceChanged(f"cannot read the file again: {exc.strerror}") from exc
        if sha256_hex(data) != self.sha256:
            self.changed.set()
            raise SourceChanged("the file changed during the scan")
        for transform in self.transforms:
            data = transform(data)
        return data


# A library caller of scan_items may pass the bytes themselves.
ImageData = bytes | FileData


def load(data: ImageData) -> bytes:
    return data.read() if isinstance(data, FileData) else data


def sha256_of(data: ImageData) -> str:
    """The digest of *data* as collected, without reading an uncropped file again."""
    if isinstance(data, FileData) and not data.transforms:
        return data.sha256
    return sha256_hex(load(data))
