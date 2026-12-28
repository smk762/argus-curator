"""Scanner: scoring, rel-path keying, dedup, and the summary contract."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from argus_curator import scan_folder
from argus_curator.models import TARGET_CATEGORIES, FaceConfig, ScanConfig, ScanSummary, TargetProfile
from argus_curator.scanner import CHUNK_SIZE, scan_items
from argus_curator.sharpness import sharpness
from argus_curator.store import ScanStore


def test_relative_path_keying_no_clobber(dataset: Path) -> None:
    summary = scan_folder(dataset)
    rels = {r.rel_path for r in summary.results}
    # Same basename in two sub-folders must produce two distinct records.
    assert "personA/s1/img.png" in rels
    assert "personA/s2/img.png" in rels
    assert len(summary.results) == 5


def test_hard_filters_reject_blurry_and_tiny(dataset: Path) -> None:
    summary = scan_folder(dataset)
    by_rel = {r.rel_path: r for r in summary.results}
    assert by_rel["personB/tiny.png"].passed is False
    assert by_rel["personB/blurry.png"].passed is False
    assert by_rel["personA/s1/img.png"].passed is True
    assert summary.rejected == 2
    assert summary.passed == 3


def _scene(side: int) -> Image.Image:
    """The same flat-shaded scene drawn at *side* pixels: a sharp picture at any size."""
    s = side / 1024
    img = Image.new("RGB", (side, side), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(1)
    for _ in range(60):
        x, y = rng.integers(0, 1024, 2)
        w, h = rng.integers(20, 200, 2)
        colour = tuple(int(v) for v in rng.integers(0, 255, 3))
        box = [x * s, y * s, (x + w) * s, (y + h) * s]
        if rng.random() < 0.5:
            draw.rectangle(box, fill=colour)
        else:
            draw.ellipse(box, fill=colour)
    return img


def test_sharpness_does_not_depend_on_resolution() -> None:
    """A sharp 4800px studio frame measured at native size scored about a
    quarter of its 2048px copy and fell under blur_threshold, so faces,
    MiVOLO ages and the quality score were never computed for it. The same
    scene must measure about the same at any size at or above 1024px."""
    at_1024 = sharpness(_scene(1024))
    at_2048 = sharpness(_scene(2048))
    at_4096 = sharpness(_scene(4096))
    assert at_1024 > 100.0
    # Every downscaled render measures alike. The native 1024px render keeps
    # ImageDraw's aliased hard edges, which LANCZOS softens on larger ones, so
    # it reads ~15% higher; the old 1px-border response (#147) masked that.
    assert abs(at_4096 - at_2048) / at_2048 < 0.05
    assert abs(at_4096 - at_1024) / at_1024 < 0.2
    # Below 1024 the image is measured as it is.
    assert sharpness(_scene(768)) > at_1024
    # The same blur, scaled with the picture, measures the same too.
    blurred_1024 = sharpness(_scene(1024).filter(ImageFilter.GaussianBlur(radius=30)))
    blurred_4096 = sharpness(_scene(4096).filter(ImageFilter.GaussianBlur(radius=120)))
    assert blurred_1024 < at_1024 / 3
    assert abs(blurred_4096 - blurred_1024) / blurred_1024 < 0.15


@pytest.mark.parametrize("level", [0, 128, 230, 255])
def test_flat_image_scores_zero_at_any_brightness(level: int) -> None:
    """PIL's edge filter answers the 1px frame with a response that grows with
    brightness; measured whole, a flat bright frame scored ~205 and passed the
    blur gate (#147)."""
    assert sharpness(Image.new("RGB", (1024, 1024), (level,) * 3)) == pytest.approx(0.0, abs=1e-6)


def test_blurred_bright_photo_is_rejected() -> None:
    """A bright-background scene blurred at r=10 scored ~194 before #147."""
    threshold = ScanConfig().blur_threshold
    sharp = _scene(1024)
    assert sharpness(sharp) > threshold * 5
    for radius in (10, 25):
        assert sharpness(sharp.filter(ImageFilter.GaussianBlur(radius=radius))) < threshold / 10


def test_sharpness_of_tiny_images() -> None:
    # Under 3px there is no interior to measure, whatever the pixels hold.
    checker = Image.new("L", (2, 2))
    checker.putdata([0, 255, 255, 0])
    assert sharpness(checker) == 0.0
    assert sharpness(Image.new("RGB", (1, 5), (200, 200, 200))) == 0.0


def test_large_sharp_images_pass_the_blur_gate(tmp_path: Path) -> None:
    _scene(4096).save(tmp_path / "large.png")
    _scene(1024).save(tmp_path / "small.png")
    by_rel = {r.rel_path: r for r in scan_folder(tmp_path).results}
    assert by_rel["large.png"].passed is True
    assert by_rel["small.png"].passed is True
    assert by_rel["large.png"].reject_reason is None
    assert by_rel["large.png"].sharpness > 100.0


def test_near_duplicate_clustering(dataset: Path) -> None:
    summary = scan_folder(dataset, cfg=ScanConfig(cluster_distance=10))
    by_rel = {r.rel_path: r for r in summary.results}
    img = by_rel["personA/s1/img.png"]
    dup = by_rel["personA/s1/dup.png"]
    # img and dup share a cluster; exactly one is the representative.
    assert img.similar_group == dup.similar_group
    assert img.group_size == 2
    assert (img.is_representative, dup.is_representative).count(True) == 1
    assert summary.duplicates == 1
    assert summary.similar_clusters == 1


def test_no_cluster_disables_grouping(dataset: Path) -> None:
    summary = scan_folder(dataset, cfg=ScanConfig(cluster_distance=-1))
    assert summary.duplicates == 0
    assert all(r.group_size == 1 for r in summary.results)


def test_scores_bounded_and_breakdown_present(dataset: Path) -> None:
    summary = scan_folder(dataset)
    for r in summary.results:
        assert 0.0 <= r.score <= 1.0
        if r.passed:
            assert r.score_breakdown
            assert "target_bonus" in r.score_breakdown


def test_pending_checks_name_the_unfinished_ones_in_order() -> None:
    from argus_curator.models import GuardConfig, NsfwConfig
    from argus_curator.scanner import pending_checks, requested_checks

    assert pending_checks(["faces", "nsfw", "guard"], set()) == ["faces", "nsfw", "guard"]
    assert pending_checks(["faces", "nsfw", "guard"], {"faces"}) == ["nsfw", "guard"]
    assert pending_checks(["nsfw", "guard"], {"nsfw"}) == ["guard"]
    assert pending_checks(["guard"], {"guard", "nsfw"}) == []
    # Nothing configured: no check is requested, whatever faces say.
    assert requested_checks(FaceConfig(enabled=False), NsfwConfig(), GuardConfig()) == []
    assert requested_checks(FaceConfig(enabled=True), NsfwConfig(), GuardConfig()) == ["faces"]


def _noise_items(n: int) -> list[tuple[str, str, bytes]]:
    rng = np.random.default_rng(0)
    items = []
    for i in range(n):
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (600, 600, 3), dtype=np.uint8)).save(buf, "PNG")
        items.append((f"{i}.png", f"/d/{i}.png", buf.getvalue()))
    return items


def test_the_store_knows_the_scan_before_its_first_chunk(dataset: Path, tmp_path: Path) -> None:
    """/thumb resolves a scan from the store, and a viewer asks as soon as it has a row."""
    store = ScanStore(tmp_path / "cache")
    known: list[bool] = []

    scan_folder(
        dataset,
        scan_id="s",
        save=store.save,
        chunk=lambda _payload: known.append(store.load("s") is not None),
    )

    assert known and all(known)


def test_a_failed_first_save_is_tried_again_at_the_next_chunk(tmp_path: Path) -> None:
    store = ScanStore(tmp_path / "cache")
    attempts: list[int] = []
    known: list[bool] = []

    def flaky(summary: ScanSummary) -> None:
        attempts.append(1)
        if len(attempts) == 1:  # the one save a first chunk tries
            raise OSError("cache unavailable")
        store.save(summary)

    scan_items(
        _noise_items(CHUNK_SIZE * 2 + 1),
        TargetProfile(),
        ScanConfig(),
        FaceConfig(enabled=False),
        scan_id="s",
        save=flaky,
        chunk=lambda _payload: known.append(store.load("s") is not None),
    )

    assert known[:2] == [False, True]


def _scan_exposed_minors(
    monkeypatch: pytest.MonkeyPatch,
    save,
    chunk,
    first: str,
    *,
    failed: bool = False,  # noqa: ANN001
) -> ScanSummary:
    """Scan frames that all read as under-18 exposed (*failed*: whose nudity check fails); *first* says whether every age or every score lands first."""
    import threading

    from argus_cortex.moderation import NsfwDetection, NsfwResult

    from argus_curator import faces as faces_mod
    from argus_curator import nsfw as nsfw_mod
    from argus_curator.models import EraxResult, FaceAttributes, FaceDetection, NsfwConfig

    first_done = threading.Event()

    def fake_faces(results, items, cfg, progress=None, on_done=None):  # noqa: ANN001, ANN202
        assert first == "ages" or first_done.wait(10)
        for i, r in enumerate(results):
            young = FaceAttributes(age_years=9.0, age_source="mivolo")
            r.faces = [FaceDetection(bbox=[0, 0, 9, 9], det_score=0.9, primary=True, attributes=young)]
            on_done(r, i + 1, len(results))
        first_done.set()
        return faces_mod.DetectedFaces([], [], [])

    def fake_nsfw(results, items, cfg, progress=None, on_done=None):  # noqa: ANN001, ANN202
        assert first == "scores" or first_done.wait(10)
        for i, r in enumerate(results):
            if not failed:
                r.nsfw = NsfwResult(
                    exposed_score=0.9,
                    labels={"FEMALE_BREAST_EXPOSED": 0.9},
                    detections=[NsfwDetection(label="FEMALE_BREAST_EXPOSED", score=0.9, bbox=[1, 1, 5, 5])],
                )
                r.erax = EraxResult(labels={"nipple": 0.9})
                r.erax_filled = True
            on_done(r, i + 1, len(results))
        first_done.set()
        return True

    monkeypatch.setattr(faces_mod, "detect_faces", fake_faces)
    monkeypatch.setattr(nsfw_mod, "check_images", fake_nsfw)
    monkeypatch.setattr(nsfw_mod, "resolve_enabled", lambda cfg: True)
    return scan_items(
        _noise_items(CHUNK_SIZE * 2 + 1),
        TargetProfile(),
        ScanConfig(cluster_distance=-1),
        FaceConfig(enabled=True),
        nsfw_cfg=NsfwConfig(),
        scan_id="s",
        save=save,
        chunk=chunk,
    )


def _exposed(rows: list[dict]) -> set[str]:
    from argus_curator.models import ImageResult
    from argus_curator.selection import minor_exposed, minor_unchecked

    seen = [ImageResult.model_validate(r) for r in rows]
    return {r.rel_path for r in seen if minor_exposed(r, "frame") or minor_unchecked(r)}


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("first", ["ages", "scores"])
def test_an_under_18_exposure_is_saved_before_its_chunk_goes_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, failed: bool
) -> None:
    """/image and /thumb block from the saved scan, so a client never hears of an exposure they still serve."""
    store = ScanStore(tmp_path / "cache")
    named: set[str] = set()
    early: set[str] = set()

    def on_chunk(payload: dict) -> None:
        exposed = _exposed(payload["results"])
        saved = store.load("s")
        on_disk = _exposed([r.model_dump(mode="json") for r in saved.results]) if saved is not None else set()
        early.update(exposed - on_disk)  # not asserted here: the scan logs what a sink raises and goes on
        named.update(exposed)

    summary = _scan_exposed_minors(monkeypatch, store.save, on_chunk, first, failed=failed)
    assert named == {r.rel_path for r in summary.results}
    assert early == set()


@pytest.mark.parametrize("first", ["ages", "scores"])
def test_an_under_18_exposure_that_could_not_be_saved_stays_back(monkeypatch: pytest.MonkeyPatch, first: str) -> None:
    """A client ends up with no score, which it keeps blurred, even over one it had before the age was read."""

    def broken(summary: ScanSummary) -> None:
        raise OSError("cache full")

    client: dict[str, dict] = {}  # as a viewer keeps them: the last row sent for a file
    named: set[str] = set()

    def on_chunk(payload: dict) -> None:
        named.update(_exposed(payload["results"]))
        client.update({r["rel_path"]: r for r in payload["results"]})

    summary = _scan_exposed_minors(monkeypatch, broken, on_chunk, first)
    assert named == set()
    assert set(client) == {r.rel_path for r in summary.results}
    assert all(r["nsfw"] is None and r["faces"] == [] and r["passed"] for r in client.values())
    # Nor does any other part of the row say why.
    assert not any(word in json.dumps(list(client.values())) for word in ("EXPOSED", "nipple", "explicit"))
    assert len(_exposed([r.model_dump(mode="json") for r in summary.results])) == len(summary.results)


def test_faces_and_nsfw_run_side_by_side_and_chunks_say_what_is_still_ahead(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A viewer needs the age and the exposed score to lift a blur. Face
    detection and NudeNet run at the same time, each ahead of scenes, garments
    and SingGuard, and every chunk names the checks still unfinished."""
    import threading

    from argus_cortex.moderation import NsfwResult

    from argus_curator import faces as faces_mod
    from argus_curator import nsfw as nsfw_mod
    from argus_curator.models import NsfwConfig

    # Each fake waits for the other to have started. Run one after the other,
    # this would hang; the timeouts turn a hang into a failure.
    faces_started = threading.Event()
    nsfw_started = threading.Event()

    def fake_faces(results, items, cfg, progress=None, on_done=None):
        faces_started.set()
        assert nsfw_started.wait(5), "NudeNet did not run alongside face detection"
        passing = [r for r in results if r.passed]
        for i, r in enumerate(passing):
            if progress is not None:
                progress(i, len(passing))
            if on_done is not None:
                on_done(r, i + 1, len(passing))
        return faces_mod.DetectedFaces([], [], [])

    def fake_nsfw(results, items, cfg, progress=None, on_done=None):
        nsfw_started.set()
        assert faces_started.wait(5), "face detection did not run alongside NudeNet"
        for i, r in enumerate(results):
            r.nsfw = NsfwResult()
            if progress is not None:
                progress(i, len(results))
            if on_done is not None:
                on_done(r, i + 1, len(results))
        return True

    monkeypatch.setattr(faces_mod, "detect_faces", fake_faces)
    monkeypatch.setattr(nsfw_mod, "check_images", fake_nsfw)
    monkeypatch.setattr(nsfw_mod, "resolve_enabled", lambda cfg: True)

    events: list[dict] = []
    chunks: list[dict] = []
    summary = scan_folder(
        dataset, faces_cfg=FaceConfig(enabled=True), nsfw_cfg=NsfwConfig(), progress=events.append, chunk=chunks.append
    )

    phases = [e["phase"] for e in events]
    first = {phase: phases.index(phase) for phase in ("scoring", "faces", "nsfw", "identities", "clustering")}
    last_check = max(len(phases) - 1 - phases[::-1].index(phase) for phase in ("faces", "nsfw"))
    assert first["scoring"] < first["faces"] and first["scoring"] < first["nsfw"]
    # Identities follow the faces at once: the set age read off them is context for the guard pass.
    assert last_check < first["identities"] < first["clustering"]
    # Progress events carry the same list the chunks do.
    assert all("pending_checks" in e for e in events if e["phase"] != "collecting")

    by_phase: dict[str, list[dict]] = {}
    for c in chunks:
        by_phase.setdefault(c["phase"], []).append(c)
    assert all(c["pending_checks"] == ["faces", "nsfw"] for c in by_phase["scoring"])
    # The chunk carrying a check's last result no longer lists that check.
    assert "faces" not in by_phase["faces"][-1]["pending_checks"]
    assert "nsfw" not in by_phase["nsfw"][-1]["pending_checks"]
    assert by_phase["identities"][-1]["pending_checks"] == []
    assert summary.nsfw_config.enabled is True
    assert all((r.nsfw is not None) == r.passed for r in summary.results)


def test_set_age_reaches_the_faceless_frames_before_the_guard_pass(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dominant identity's median age lands on the passing frames with no
    face during the identities phase, which now runs before scenes, garments
    and guard, so SingGuard can be told what the set says."""
    from argus_curator import faces as faces_mod
    from argus_curator.attributes import RawAttributes
    from argus_curator.models import FaceAttributes, FaceDetection

    same_person = np.zeros(512, dtype=np.float32)
    same_person[0] = 1.0

    def fake_faces(results, items, cfg, progress=None, on_done=None):
        detected = faces_mod.DetectedFaces([], [], [])
        passing = [r for r in results if r.passed]
        for i, r in enumerate(passing):
            if r.rel_path != "personA/s2/img.png":  # one passing frame shows no face
                age = 18.0 + i
                attrs = FaceAttributes(age_years=age, age_source="mivolo", age="10-19" if age < 20 else "20-29")
                r.faces = [FaceDetection(bbox=[0, 0, 10, 10], det_score=0.9, primary=True, attributes=attrs)]
                r.face_count = 1
                r.primary_face_attributes = attrs
                detected.embeddings.append(same_person)
                detected.meta.append((r.rel_path, 0, [0, 0, 10, 10], 0.9, 1.0, 100.0))
                detected.raws.append(RawAttributes(mivolo_age=age))
            if on_done is not None:
                on_done(r, i + 1, len(passing))
        return detected

    monkeypatch.setattr(faces_mod, "detect_faces", fake_faces)
    events: list[dict] = []
    summary = scan_folder(dataset, faces_cfg=FaceConfig(set_age=True, set_age_min_faces=2), progress=events.append)

    phases = [e["phase"] for e in events]
    assert phases.index("identities") < phases.index("clustering")
    assert summary.set_age is not None and summary.set_age_skipped is None
    assert summary.set_age.cluster_id == "face_1" and summary.set_age.faces == 2 and summary.set_age.share == 1.0
    by_rel = {r.rel_path: r for r in summary.results}
    assert by_rel["personA/s2/img.png"].set_age == summary.set_age
    assert by_rel["personA/s1/img.png"].set_age is None  # it has a face of its own
    assert by_rel["personB/blurry.png"].set_age is None  # rejected before detection

    # Not asked: nothing is said either way.
    plain = scan_folder(dataset, faces_cfg=FaceConfig(mivolo=True))
    assert plain.set_age is None and plain.set_age_skipped is None


def test_nsfw_failure_still_lets_faces_finish(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator import faces as faces_mod
    from argus_curator import nsfw as nsfw_mod
    from argus_curator.models import NsfwConfig
    from argus_curator.runtime import ModelUnavailable

    def fake_faces(results, items, cfg, progress=None, on_done=None):
        for i, r in enumerate([r for r in results if r.passed]):
            if on_done is not None:
                on_done(r, i + 1, 3)
        return faces_mod.DetectedFaces([], [], [])

    def fake_nsfw(results, items, cfg, progress=None, on_done=None):
        raise ModelUnavailable("NudeNet is down")

    monkeypatch.setattr(faces_mod, "detect_faces", fake_faces)
    monkeypatch.setattr(nsfw_mod, "check_images", fake_nsfw)
    monkeypatch.setattr(nsfw_mod, "resolve_enabled", lambda cfg: True)

    chunks: list[dict] = []
    with pytest.raises(ModelUnavailable):
        scan_folder(dataset, faces_cfg=FaceConfig(enabled=True), nsfw_cfg=NsfwConfig(), chunk=chunks.append)
    # Face detection ran to the end, and no chunk was emitted after the failure half-finished.
    assert [c["phase"] for c in chunks].count("faces") >= 1
    assert chunks[-1]["phase"] == "faces"


def test_target_profile_roundtrips_into_summary(dataset: Path) -> None:
    profile = TargetProfile(target_style="anime", target_category="wardrobe", target_backend="flux-dev-1")
    summary = scan_folder(dataset, profile=profile, faces_cfg=FaceConfig(enabled=False))
    assert summary.target_profile.target_style == "anime"
    assert summary.target_profile.target_category == "wardrobe"


def test_cancelled_scan_raises_and_drops_queued_work(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop is noticed at the next progress step; the work still queued for
    a remote server is dropped rather than waited for; nothing after the stop
    is delivered."""
    import threading

    from argus_curator import nsfw as nsfw_mod
    from argus_curator import remote
    from argus_curator.models import NsfwConfig
    from argus_curator.scanner import ScanCancelled

    stop = threading.Event()
    sent: list[str] = []
    gate = threading.Lock()

    def slow_check(data: bytes, rel_path: str) -> None:
        with gate:
            sent.append(rel_path)
        stop.set()  # the first check asks the scan to stop

    def fake_nsfw(results, items, cfg, progress=None, on_done=None):
        remote.check_all(results, items, slow_check, "nsfw", workers=1, progress=progress, on_done=on_done)
        return True

    monkeypatch.setattr(nsfw_mod, "check_images", fake_nsfw)
    monkeypatch.setattr(nsfw_mod, "resolve_enabled", lambda cfg: True)
    chunks: list[dict] = []
    with pytest.raises(ScanCancelled):
        scan_folder(
            dataset,
            faces_cfg=FaceConfig(enabled=False),
            nsfw_cfg=NsfwConfig(),
            progress=lambda payload: None,
            chunk=chunks.append,
            cancelled=stop.is_set,
        )
    # Scoring finished (the stop came during NudeNet), and the pool was drained:
    # with one worker, at most the checks before the next progress tick ran.
    assert [c["phase"] for c in chunks].count("scoring") >= 1
    assert all(c["phase"] == "scoring" for c in chunks)
    assert len(sent) < 5


def test_a_scan_nobody_stops_finishes(dataset: Path) -> None:
    summary = scan_folder(dataset, faces_cfg=FaceConfig(enabled=False), cancelled=lambda: False)
    assert summary.total == 5


def test_drop_results_regroups_when_the_representative_is_gone() -> None:
    from argus_curator.models import FaceCluster, FaceConfig, FaceDetection, ImageResult, ScanSummary
    from argus_curator.scanner import _assign_clusters, _mark_duplicates, drop_results

    phash = "0" * 16
    rows = [
        ImageResult(
            rel_path=name,
            abs_path=f"/x/{name}",
            score=score,
            passed=True,
            phash=phash,
            faces=[FaceDetection(bbox=[0, 0, 10, 10], det_score=0.9, cluster_id="face_1")],
        )
        for name, score in (("best.png", 0.9), ("b.png", 0.8), ("c.png", 0.7))
    ]
    _mark_duplicates(rows, ScanConfig())
    _assign_clusters(rows)
    assert rows[1].duplicate_of == "best.png"
    summary = ScanSummary(
        scan_id="s",
        folder="/x",
        target_profile=TargetProfile(),
        config=ScanConfig(),
        faces_config=FaceConfig(),
        total=3,
        passed=3,
        rejected=0,
        duplicates=2,
        similar_clusters=1,
        face_clusters=[FaceCluster(cluster_id="face_1", size=3, representative_rel_path="best.png")],
        results=rows,
    )
    drop_results(summary, ["best.png"])
    by = {r.rel_path: r for r in summary.results}
    assert not by["b.png"].is_duplicate and by["b.png"].is_representative
    assert by["c.png"].duplicate_of == "b.png"
    assert summary.total == 2 and summary.duplicates == 1 and summary.similar_clusters == 1
    assert summary.face_clusters[0].size == 2
    assert summary.face_clusters[0].representative_rel_path in {"b.png", "c.png"}


# ---------------------------------------------------------------------------
# Target taxonomy (#134): the categories come from argus-cortex
# ---------------------------------------------------------------------------


def _scored(category: str, *, width: int = 1024, height: int = 1024, faces: int = 1, artifact: float = 0.9):
    from argus_curator.models import ImageResult
    from argus_curator.scanner import finalize_score

    r = ImageResult(
        rel_path="a.png",
        abs_path="/a.png",
        width=width,
        height=height,
        sharpness=500.0,
        artifact_score=artifact,
        passed=True,
    )
    r.face_count = faces
    finalize_score(r, TargetProfile(target_category=category), ScanConfig(), faces_known=True)
    return r


def test_taxonomy_is_cortex_s() -> None:
    from argus_cortex import taxonomy

    from argus_curator import models

    assert models.TargetCategory is taxonomy.TargetCategory
    assert models.TARGET_CATEGORIES is taxonomy.TARGET_CATEGORIES


@pytest.mark.parametrize("category", TARGET_CATEGORIES)
def test_every_target_category_is_scored(category: str) -> None:
    from argus_curator.scanner import _FACE_PENALTIES

    assert category in _FACE_PENALTIES
    for faces in (0, 1, 3):
        r = _scored(category, faces=faces)
        assert 0.0 < r.score <= 1.0
        assert "target_bonus" in r.score_breakdown


def test_concept_ignores_faces_and_rewards_clean_high_res() -> None:
    from argus_curator.scanner import _FACE_PENALTIES

    if "concept" not in TARGET_CATEGORIES:
        pytest.skip("installed argus-cortex predates the concept category")
    assert _scored("concept", faces=0).score == _scored("concept", faces=1).score == _scored("concept", faces=4).score
    assert _FACE_PENALTIES["concept"] == (1.0, 1.0)
    clean = _scored("concept")
    noisy = _scored("concept", artifact=0.5, width=640, height=640)
    assert clean.score_breakdown["target_bonus"] > noisy.score_breakdown["target_bonus"]


def test_collect_images_skips_symlinks_that_leave_the_root(tmp_path: Path) -> None:
    from argus_curator.scanner import collect_images

    root, outside = tmp_path / "root", tmp_path / "outside"
    (root / "sub").mkdir(parents=True)
    outside.mkdir()
    Image.new("RGB", (8, 8)).save(root / "inside.png")
    Image.new("RGB", (8, 8)).save(outside / "secret.png")
    (root / "leak.png").symlink_to(outside / "secret.png")
    (root / "linked_dir").symlink_to(outside, target_is_directory=True)
    (root / "sub" / "alias.png").symlink_to(root / "inside.png")
    items = collect_images(root)
    assert [rel for rel, _abs, _data in items] == ["inside.png", "sub/alias.png"]
    assert all(Path(abs_path).is_relative_to(root.resolve()) for _rel, abs_path, _data in items)


@pytest.mark.parametrize("field", ["sharpness_ref", "resolution_ref"])
def test_a_negative_normalisation_ceiling_is_refused(field: str) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match=field):
        ScanConfig(**{field: -1})
    assert getattr(ScanConfig(**{field: 0}), field) == 0  # 0 turns the term off


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("weight_sharpness", -0.1),
        ("weight_resolution", -0.1),
        ("weight_artifact", -0.1),
        ("weight_subject", -0.1),
        ("diversity_weight", -0.1),
        ("diversity_weight", 1.1),
    ],
)
def test_a_weight_that_would_invert_the_ranking_is_refused(field: str, bad: float) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match=field):
        ScanConfig(**{field: bad})
    assert getattr(ScanConfig(**{field: 0.0}), field) == 0.0


@pytest.mark.parametrize("workers", [0, -1, 10_000])
def test_max_workers_out_of_range_is_refused(workers: int) -> None:
    from pydantic import ValidationError

    from argus_curator.models import MAX_WORKERS, SpeechConfig

    for model in (ScanConfig, SpeechConfig):
        with pytest.raises(ValidationError, match="max_workers"):
            model(max_workers=workers)
        assert model(max_workers=MAX_WORKERS).max_workers == MAX_WORKERS


def test_artifact_score_of_a_strip_averages_only_the_axis_it_measured() -> None:
    from argus_curator.scanner import _artifact_score

    # 12 px tall: only the horizontal axis can hold 8x8 block boundaries. Counting the
    # vertical one as 0 halved the blocking and read this strip as nearly clean (0.71).
    x = np.arange(2000)
    row = (40 + (x % 8) * 4 + (x // 8) * 34) % 200  # a ramp in each 8-px block, a jump at each boundary
    strip = np.stack([row + (2 if y % 2 else 0) for y in range(12)]).astype(np.uint8)
    assert _artifact_score(Image.fromarray(strip)) < 0.5
    assert _artifact_score(Image.new("L", (12, 12), 90)) == 1.0  # nothing to measure


def test_a_representative_reassigned_away_gives_way_even_if_its_image_still_counts() -> None:
    from argus_curator.models import FaceCluster, FaceDetection, ImageResult
    from argus_curator.scanner import recount_identities

    rep = FaceDetection(bbox=[0.0, 0.0, 50.0, 50.0], det_score=0.99, cluster_id="face_1")
    other = FaceDetection(bbox=[100.0, 0.0, 40.0, 40.0], det_score=0.9, cluster_id="face_1")
    r = ImageResult(rel_path="two.png", abs_path="/two.png", passed=True, faces=[rep, other], face_count=2)
    cluster = FaceCluster(cluster_id="face_1", size=2, representative_rel_path="two.png", representative_bbox=rep.bbox)

    rep.cluster_id = "face_2"  # the representative face now reads as someone else
    (kept,) = (c for c in recount_identities([cluster], [r]) if c.cluster_id == "face_1")
    assert kept.representative_rel_path == "two.png" and kept.representative_bbox == other.bbox


def test_a_nudenet_failure_stops_face_detection_at_its_next_image(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead NudeNet pass fails the scan; face detection must not run the rest of the set first."""
    import threading

    from argus_curator import faces as faces_mod
    from argus_curator import nsfw as nsfw_mod
    from argus_curator.models import NsfwConfig

    faces_started = threading.Event()
    faces_exited = threading.Event()
    reached: list[int] = []

    def fake_faces(results, items, cfg, progress=None, on_done=None):
        faces_started.set()
        try:
            row = next(r for r in results if r.passed)
            for i in range(500):  # far more images than the scan has time for
                reached.append(i)
                if on_done is not None:
                    on_done(row, i + 1, 500)
                threading.Event().wait(0.01)
            return faces_mod.DetectedFaces([], [], [])
        finally:
            faces_exited.set()

    def fake_nsfw(results, items, cfg, progress=None, on_done=None):
        assert faces_started.wait(5)
        raise RuntimeError("NudeNet answered 500")

    monkeypatch.setattr(faces_mod, "detect_faces", fake_faces)
    monkeypatch.setattr(nsfw_mod, "check_images", fake_nsfw)
    monkeypatch.setattr(nsfw_mod, "resolve_enabled", lambda cfg: True)

    with pytest.raises(RuntimeError, match="NudeNet answered 500"):
        scan_folder(dataset, faces_cfg=FaceConfig(enabled=True), nsfw_cfg=NsfwConfig())
    # Stopped, not merely unfinished: a worker left running in the background would
    # still be early in its loop here, and keep going after the scan has failed.
    assert faces_exited.is_set()
    assert len(reached) < 500


def test_a_speech_target_profile_is_refused_before_scoring(tmp_path: Path) -> None:
    """Curator scores images: a cortex speech profile never reaches the face-count rules."""
    from argus_cortex.taxonomy import TargetProfile as CortexTargetProfile
    from pydantic import ValidationError

    Image.new("RGB", (64, 64)).save(tmp_path / "a.png")
    with pytest.raises(ValidationError, match="curates images"):
        scan_folder(tmp_path, CortexTargetProfile(modality="speech"), faces_cfg=FaceConfig(enabled=False))
    with pytest.raises(ValidationError, match="curates images"):
        TargetProfile(modality="speech")


def test_a_cortex_image_profile_converts() -> None:
    from argus_cortex.taxonomy import TargetProfile as CortexTargetProfile

    profile = TargetProfile.model_validate(CortexTargetProfile(target_category="wardrobe"))
    assert isinstance(profile, TargetProfile)
    assert isinstance(profile, CortexTargetProfile)
    assert (profile.modality, profile.target_category) == ("image", "wardrobe")
