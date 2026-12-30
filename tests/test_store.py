"""Concurrency tests for ScanStore."""

from __future__ import annotations

from pathlib import Path

from argus_curator.models import (
    FaceConfig,
    ImageResult,
    ScanConfig,
    ScanSummary,
    TargetProfile,
)
from argus_curator.store import ScanStore


def _summary(scan_id: str, rel_paths: list[str], embeddings: dict[str, list[float]]) -> ScanSummary:
    summary = ScanSummary(
        scan_id=scan_id,
        folder="/d",
        target_profile=TargetProfile(),
        config=ScanConfig(),
        faces_config=FaceConfig(enabled=False),
        total=len(rel_paths),
        passed=len(rel_paths),
        rejected=0,
        duplicates=0,
        similar_clusters=0,
        results=[ImageResult(rel_path=p, abs_path=f"/d/{p}", passed=True) for p in rel_paths],
    )
    summary.embeddings.update(embeddings)
    return summary


def test_load_never_pairs_rows_from_one_snapshot_with_embeddings_from_another(tmp_path: Path, monkeypatch) -> None:
    """load() holds _write_lock across reading the JSON file and copying held embeddings."""
    store = ScanStore(tmp_path)
    store.save(_summary("s1", ["a.jpg"], {"a.jpg": [1.0, 0.0]}))

    # Simulate a concurrent save() landing right after load() reads the file,
    # before load() copies held_embeddings(). Without _write_lock around both,
    # load() would pair snapshot 1's rows (["a.jpg"]) with snapshot 2's embeddings ({"b.jpg": ...}).
    orig_read_text = Path.read_text
    injected = False

    def racing_read_text(self: Path, *args, **kwargs) -> str:  # noqa: ANN002, ANN003
        nonlocal injected
        raw = orig_read_text(self, *args, **kwargs)
        if not injected and self == store._path("s1"):
            injected = True
            # If load() holds _write_lock (an RLock), a second thread trying to save()
            # would block until load() finishes; verify _write_lock is held right now.
            import threading

            acquired_in_other_thread = threading.Event()

            def try_acquire() -> None:
                if store._write_lock.acquire(blocking=False):
                    acquired_in_other_thread.set()
                    store._write_lock.release()

            t = threading.Thread(target=try_acquire)
            t.start()
            t.join()
            if acquired_in_other_thread.is_set():
                # Lock was NOT held during read_text -> another thread can overwrite embeddings now!
                store.save(_summary("s1", ["b.jpg"], {"b.jpg": [0.0, 1.0]}))
        return raw

    monkeypatch.setattr(Path, "read_text", racing_read_text)
    loaded = store.load("s1")
    assert loaded is not None
    assert [r.rel_path for r in loaded.results] == ["a.jpg"]
    assert set(loaded.embeddings) == {"a.jpg"}
