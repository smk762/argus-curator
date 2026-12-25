"""Blizzard 2027 parquet unpacked into a folder a speech scan reads (#202)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from speech_fixtures import clip

from argus_curator.blizzard import BlizzardError, _write_new, unpack
from argus_curator.models import SpeechConfig
from argus_curator.speech import scan_speech_folder

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

LINE = "the quick brown fox jumps over"


def _wav(tmp_path: Path, seed: int = 0) -> bytes:
    return clip(tmp_path / "made" / f"{seed}.wav", seed=seed).read_bytes()


def _nurc(name: str, audio: bytes, **over: Any) -> dict[str, Any]:
    row = {
        "inquiry": "SP_D2_015",
        "segment": name,
        "speaker": "Inf-1-ue",
        "text": LINE,
        "inq_gender": "M e M",
        "inq_age_group": "II e II",
        "audio": {"bytes": audio, "path": name},
    }
    return {**row, **over}


def _falar(name: str, audio: bytes, **over: Any) -> dict[str, Any]:
    row = {
        "file_name": {"bytes": audio, "path": name},
        "speaker_id": 551,
        "ref_trans_clean": LINE,
        "age": "51",
        "gender": "M",
    }
    return {**row, **over}


def _shard(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_both_datasets_unpack_into_clips_a_scan_reads(tmp_path: Path) -> None:
    source, dest = tmp_path / "parquet", tmp_path / "clips"
    nurc_audio = _wav(tmp_path, 1)
    _shard(
        source / "nurc" / "sao_paulo-0.parquet",
        [_nurc("a.wav", nurc_audio), _nurc("b.wav", _wav(tmp_path, 2), speaker="Inf1-ue")],
    )
    _shard(source / "falar" / "train-0.parquet", [_falar("a.wav", _wav(tmp_path, 3))])

    done = unpack(source, dest)

    assert (done.clips, done.skipped) == (3, 0)
    assert (dest / "sao_paulo" / "a.wav").read_bytes() == nurc_audio
    rows = {c.rel_path: c for c in scan_speech_folder(dest).clips}
    assert set(rows) == {"sao_paulo/a.wav", "sao_paulo/b.wav", "european/a.wav"}
    sp, other, eu = rows["sao_paulo/a.wav"], rows["sao_paulo/b.wav"], rows["european/a.wav"]
    assert (sp.transcript, sp.transcript_source, sp.accent, sp.language) == (LINE, "blizzard", "sao_paulo", "pt")
    assert sp.speaker == other.speaker == "SP_D2_015/inf1ue"  # two spellings of one label
    assert (sp.age, sp.gender) == ("II e II", None)  # two people's gender is nobody's
    assert (eu.speaker, eu.accent, eu.age, eu.gender) == ("falar/551", "european", "51", "M")


@pytest.mark.parametrize("layout", ["auto", "blizzard", "sidecar"])
def test_an_under_18_age_reaches_the_scan_whatever_the_layout(tmp_path: Path, layout: str) -> None:
    dest = tmp_path / "clips"
    unpack(_shard(tmp_path / "train-0.parquet", [_falar("a.wav", _wav(tmp_path), age="16")]), dest)
    (dest / "european" / "a.txt").write_text(LINE, encoding="utf-8")

    (row,) = scan_speech_folder(dest, cfg=SpeechConfig(transcripts=layout)).clips

    assert not row.passed and row.reject_reason == "corpus_under_18"


@pytest.mark.parametrize("name", ["../../escape.wav", "/etc/passwd", "..\\..\\x", ".hidden", ""])
def test_a_name_from_the_dataset_never_leaves_the_destination(tmp_path: Path, name: str) -> None:
    dest = tmp_path / "out" / "clips"
    shard = _shard(tmp_path / "train-0.parquet", [_falar(name, _wav(tmp_path)), _falar(name, _wav(tmp_path, 2))])

    assert unpack(shard, dest).clips == 2

    written = [p for p in (tmp_path / "out").rglob("*") if p.is_file() and p.name != "blizzard.tsv"]
    assert len(written) == 2  # a repeated name is kept apart, never written over
    assert all(p.parent == dest / "european" and not p.name.startswith(".") for p in written)


def test_a_destination_holding_anything_is_refused(tmp_path: Path) -> None:
    shard = _shard(tmp_path / "train-0.parquet", [_falar("a.wav", _wav(tmp_path))])
    dest = tmp_path / "clips"
    dest.mkdir()
    (dest / "mine.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(BlizzardError, match="not an empty folder"):
        unpack(shard, dest)
    assert [p.name for p in dest.iterdir()] == ["mine.txt"]


def test_an_unknown_shard_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    _shard(source / "a-0.parquet", [_falar("a.wav", _wav(tmp_path))])
    _shard(source / "b-0.parquet", [{"something": "else"}])
    with pytest.raises(BlizzardError, match="neither"):
        unpack(source, tmp_path / "clips")
    assert not (tmp_path / "clips").exists()


def test_a_row_without_wav_or_flac_audio_is_skipped(tmp_path: Path) -> None:
    shard = _shard(tmp_path / "train-0.parquet", [_falar("a.wav", b"ID3not-a-wav")])
    done = unpack(shard, tmp_path / "clips")
    assert (done.clips, done.skipped) == (0, 1)


@pytest.mark.parametrize("name", ["../escaped.wav", "a/../../escaped.wav", "{tmp}/escaped.wav"])
def test_write_new_refuses_a_name_outside_its_folder(tmp_path: Path, name: str) -> None:
    folder = tmp_path / "out"
    folder.mkdir()
    with pytest.raises(ValueError):
        _write_new(folder, name.format(tmp=tmp_path), b"x")
    assert not (tmp_path / "escaped.wav").exists()


def test_one_parquet_shard_is_open_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "source"
    source.mkdir()
    for i in range(3):
        _shard(source / f"train-{i}.parquet", [_falar(f"{i}.wav", _wav(tmp_path, i))])
    opened: list[Any] = []
    most = 0
    real = pq.ParquetFile

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal most
        opened.append(real(*args, **kwargs))
        most = max(most, sum(not f.closed for f in opened))
        return opened[-1]

    monkeypatch.setattr(pq, "ParquetFile", counting)
    assert unpack(source, tmp_path / "out").clips == 3
    assert most == 1 and all(f.closed for f in opened)


def test_unpack_opens_and_closes_one_parquet_shard_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "parquet"
    for i in range(3):
        _shard(source / f"train-{i}.parquet", [_falar(f"c{i}.wav", _wav(tmp_path, i))])

    real_pf = pq.ParquetFile
    state = {"open_now": 0, "peak_open": 0, "opened": 0, "closed": 0}

    class _TrackedParquetFile:
        def __init__(self, path: Any, *args: Any, **kwargs: Any) -> None:
            self._inner = real_pf(path, *args, **kwargs)
            self._closed = False
            state["opened"] += 1
            state["open_now"] += 1
            state["peak_open"] = max(state["peak_open"], state["open_now"])

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __enter__(self) -> _TrackedParquetFile:
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            self.close()
            return None

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                state["open_now"] -= 1
                state["closed"] += 1
                self._inner.close()

    monkeypatch.setattr(pq, "ParquetFile", _TrackedParquetFile)
    done = unpack(source, tmp_path / "clips")
    assert (done.clips, done.skipped) == (3, 0)
    assert state == {"open_now": 0, "peak_open": 1, "opened": 3, "closed": 3}


def test_write_new_preserves_parent_directory_on_collision(tmp_path: Path) -> None:
    folder = tmp_path / "out"
    (folder / "batch").mkdir(parents=True)
    first = _write_new(folder, "batch/clip.wav", b"one")
    second = _write_new(folder, "batch/clip.wav", b"two")
    assert first == folder / "batch" / "clip.wav"
    assert second == folder / "batch" / "clip_2.wav"
    assert first.read_bytes() == b"one"
    assert second.read_bytes() == b"two"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_an_unpacked_clip_gets_the_permissions_a_plain_create_would(tmp_path: Path) -> None:
    dest, plain = tmp_path / "clips", tmp_path / "plain"
    shard = _shard(tmp_path / "train-0.parquet", [_falar("a.wav", _wav(tmp_path))])
    before = os.umask(0o027)  # not a mode either writer could have hard-coded
    try:
        plain.touch()
        assert unpack(shard, dest).clips == 1
    finally:
        os.umask(before)
    assert (dest / "european" / "a.wav").stat().st_mode == plain.stat().st_mode


def test_write_new_failed_write_leaves_no_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "out"
    folder.mkdir()
    real_fdopen = os.fdopen

    class _FailingWriter:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def write(self, data: bytes) -> int:
            self._inner.write(data[:2])
            raise OSError("disk full")

        def __enter__(self) -> _FailingWriter:
            return self

        def __exit__(self, *args: object) -> None:
            self._inner.close()

    def failing_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        return _FailingWriter(real_fdopen(fd, *args, **kwargs))

    monkeypatch.setattr(os, "fdopen", failing_fdopen)
    with pytest.raises(OSError, match="disk full"):
        _write_new(folder, "clip.wav", b"full-payload")
    assert list(folder.iterdir()) == []

    monkeypatch.undo()
    written = _write_new(folder, "clip.wav", b"full-payload")
    assert written == folder / "clip.wav"
    assert written.read_bytes() == b"full-payload"
