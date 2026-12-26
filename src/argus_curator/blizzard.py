"""Unpack the Blizzard Challenge 2027 training data into a folder a speech scan reads (#202).

The data is published as Hugging Face parquet with the audio embedded: NURC-SP
and NURC-RE (``nilc-nlp/nurc_tts`` or ``_24khz``) and FalAR-TTS
(``inesc-id/FalAR-TTS``). :func:`unpack` writes each clip's bytes, unchanged, to
``<accent>/<name>`` and its labels to ``blizzard.tsv`` at the top, which
``speech_corpus`` reads. Needs pyarrow (``argus-curator[blizzard]``).

What the labels mean, and don't:

* **speaker**: FalAR's ids hold across recordings. NURC's labels only within one
  (``SPEAKER 1``), so they are prefixed with the recording and their spelling is
  folded (``Inf-1-ue`` and ``Inf1-ue`` are one). The same person in two
  recordings reads as two speakers.
* **age** and **gender**: FalAR gives the speaker's. NURC gives the recording's
  (``II e II``: two informants of 36 to 55), and nothing for its interviewers.
  The age is carried verbatim; a gender that names two people is dropped.
"""

from __future__ import annotations

import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath
from typing import Any

from argus_cortex.fs import safe_join

__all__ = ["METADATA_COLUMNS", "METADATA_FILE", "BlizzardError", "Unpacked", "unpack"]

METADATA_FILE = "blizzard.tsv"
METADATA_COLUMNS = ("path", "sentence", "speaker", "accent", "language", "age", "gender")

# A NURC shard's name starts with its split, which is its accent.
_NURC_ACCENTS = ("sao_paulo", "recife")
_FALAR_ACCENT = "european"  # FalAR names none: it is the Portuguese parliament
_BATCH = 64


class BlizzardError(ValueError):
    """The source or destination cannot be used."""


@dataclass
class Unpacked:
    clips: int = 0
    skipped: int = 0  # rows with no audio that is WAV or FLAC


def _field(value: object) -> str:
    """One TSV cell: no tabs or line breaks."""
    return "" if value is None else " ".join(str(value).split())


def _nurc(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """``(name, sentence, speaker, age, gender)`` for a NURC row."""
    label = re.sub(r"[\W_]+", "", _field(row["speaker"])).lower()
    speaker = f"{_field(row['inquiry'])}/{label}" if label else ""
    gender = _field(row.get("inq_gender")).upper()
    return (
        _field(row["segment"]),
        _field(row["text"]),
        speaker,
        _field(row.get("inq_age_group")),
        gender if gender in ("F", "M") else "",
    )


def _falar(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """``(name, sentence, speaker, age, gender)`` for a FalAR row."""
    speaker = _field(row["speaker_id"])
    return (
        _field((row.get("file_name") or {}).get("path")),
        _field(row["ref_trans_clean"]),
        f"falar/{speaker}" if speaker else "",
        _field(row.get("age")),
        _field(row.get("gender")),
    )


def _safe_name(name: str, suffix: str, index: int) -> str:
    """A file name from a dataset value: its last component, in characters that are safe anywhere."""
    stem = PurePosixPath(name.replace("\\", "/")).stem
    stem = re.sub(r"[^\w.-]", "_", stem).lstrip(".")[:120] or f"clip{index}"
    return stem + suffix


def _suffix(audio: object) -> str | None:
    if not isinstance(audio, bytes):
        return None
    if audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        return ".wav"
    return ".flac" if audio[:4] == b"fLaC" else None


def _write_new(folder: Path, name: str, data: bytes) -> Path:
    """Write *data* under *name*, or ``name_2``..., never over a file that exists."""
    rel = PurePath(name)
    first = safe_join(folder, name)
    tmp = first.with_name(f".{secrets.token_hex(16)}.tmp")
    # Not mkstemp: its 0600 would stay on the linked clip, and another user's trainer reads it.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o666)
    try:
        try:
            fh = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            fh.write(data)
        n = 1
        while True:
            path = first if n == 1 else safe_join(folder, str(rel.with_name(f"{rel.stem}_{n}{rel.suffix}")))
            try:
                os.link(tmp, path)
                return path
            except FileExistsError:
                n += 1
    finally:
        tmp.unlink(missing_ok=True)


def _shards(source: Path) -> list[Path]:
    """The parquet shards at *source*, every one recognised. None is left open."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise BlizzardError("reading parquet needs pyarrow: pip install argus-curator[blizzard]") from exc
    files = [source] if source.is_file() else sorted(source.rglob("*.parquet"))
    if not files:
        raise BlizzardError(f"no .parquet file in {source}")
    for path in files:
        try:
            columns = set(pq.read_schema(path).names)
        except (OSError, ValueError) as exc:
            raise BlizzardError(f"{path.name} is not a readable parquet file: {exc}") from exc
        _layout(path, columns)
    return files


def _layout(path: Path, columns: set[str]) -> tuple[str, str, Any]:
    """``(accent, audio column, row reader)`` for a shard."""
    if {"file_name", "speaker_id", "ref_trans_clean"} <= columns:
        return _FALAR_ACCENT, "file_name", _falar
    if {"audio", "segment", "inquiry", "speaker", "text"} <= columns:
        for accent in _NURC_ACCENTS:
            if path.name.startswith(accent):
                return accent, "audio", _nurc
        raise BlizzardError(f"{path.name}: a NURC shard's name starts with {' or '.join(_NURC_ACCENTS)}")
    raise BlizzardError(f"{path.name} has neither NURC's nor FalAR-TTS's columns")


def unpack(source: str | Path, dest: str | Path) -> Unpacked:
    """Unpack the parquet shard(s) at *source* (a file, or a folder searched recursively) into *dest*.

    *dest* must be new or empty, so nothing of the caller's is mixed in or written over.
    """
    source, dest = Path(source), Path(dest)
    if not source.exists():
        raise BlizzardError(f"no such file or folder: {source}")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise BlizzardError(f"{dest} is not an empty folder")
    shards = _shards(source)  # every one is recognised before anything is written
    import pyarrow.parquet as pq

    dest.mkdir(parents=True, exist_ok=True)
    done = Unpacked()
    with (dest / METADATA_FILE).open("x", encoding="utf-8", newline="") as table:
        table.write("\t".join(METADATA_COLUMNS) + "\n")
        for path in shards:
            with pq.ParquetFile(path) as shard:  # one open at a time
                accent, audio_column, read = _layout(path, set(shard.schema_arrow.names))
                folder = dest / accent
                folder.mkdir(exist_ok=True)
                for batch in shard.iter_batches(batch_size=_BATCH):
                    for row in batch.to_pylist():
                        audio = (row.get(audio_column) or {}).get("bytes")
                        if (suffix := _suffix(audio)) is None:
                            done.skipped += 1
                            continue
                        name, sentence, speaker, age, gender = read(row)
                        written = _write_new(folder, _safe_name(name, suffix, done.clips), audio)
                        cells = (f"{accent}/{written.name}", sentence, speaker, accent, "pt", age, gender)
                        table.write("\t".join(cells) + "\n")
                        done.clips += 1
    return done
