"""NudeNet over HTTP: configuration, the client against a fake server, filters, report.

The fake server speaks NudeNet's documented ``/infer`` API, so the real
urllib client, multipart encoding and response parsing are all exercised.
"""

from __future__ import annotations

import csv
import io
import json
import threading
from collections.abc import Iterator
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from argus_curator import nsfw, remote
from argus_curator.export import write_report
from argus_curator.models import (
    ExportRequest,
    FaceConfig,
    ImageResult,
    NsfwConfig,
    NsfwResult,
    ScanConfig,
    ScanSummary,
    TargetProfile,
)
from argus_curator.runtime import ModelUnavailable
from argus_curator.scanner import scan_items
from argus_curator.selection import decide_selection, nsfw_filter_problem

# Canned detections, keyed by the image's red channel (see _png).
_DETECTIONS = {
    10: [],
    20: [
        {"class": "FACE_FEMALE", "score": 0.91, "box": [10, 10, 30, 30]},
        {"class": "BELLY_EXPOSED", "score": 0.4, "box": [10, 50, 30, 20]},
    ],
    30: [
        {"class": "FEMALE_BREAST_EXPOSED", "score": 0.72, "box": [5, 5, 20, 20]},
        {"class": "FEMALE_BREAST_EXPOSED", "score": 0.66, "box": [30, 5, 20, 20]},
        {"class": "FACE_FEMALE", "score": 0.8, "box": [10, 0, 10, 10]},
    ],
}
_FAIL = 99  # this red value gets an HTTP 500


def _png(red: int, size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (red, 0, 0)).save(buf, "PNG")
    return buf.getvalue()


class _NudeNet(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def log_message(self, *args) -> None:  # keep test output quiet
        pass

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        msg = BytesParser(policy=HTTP).parsebytes(
            f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + body
        )
        parts = list(msg.iter_parts())
        part = parts[0]
        red = Image.open(io.BytesIO(part.get_content())).convert("RGB").getpixel((0, 0))[0]
        type(self).seen.append(
            {"path": self.path, "field": part.get_param("name", header="content-disposition"),
             "filename": part.get_filename(), "parts": len(parts)}
        )  # fmt: skip
        if red == _FAIL:
            self.send_response(500)
            self.end_headers()
            return
        out = json.dumps({"prediction": [_DETECTIONS.get(red, [])], "success": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture
def nudenet(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[_NudeNet]]:
    _NudeNet.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _NudeNet)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv(nsfw.URL_ENV, f"http://127.0.0.1:{server.server_port}")
    try:
        yield _NudeNet
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_endpoint_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert nsfw.endpoint() is None and not nsfw.configured()
    monkeypatch.setenv(nsfw.URL_ENV, "http://nudenet:8080/")
    assert nsfw.endpoint() == "http://nudenet:8080/infer"
    monkeypatch.setenv(nsfw.URL_ENV, "https://guard.lan/x/infer")
    assert nsfw.endpoint() == "https://guard.lan/x/infer"
    monkeypatch.setenv(nsfw.URL_ENV, "file:///etc/passwd")
    assert nsfw.configured()  # set, so a scan must not silently skip the check...
    with pytest.raises(ModelUnavailable, match="http"):
        nsfw.endpoint()  # ...and fails on use instead


@pytest.mark.parametrize(
    ("url", "enabled", "expected"),
    [(None, None, False), ("http://n:8080", None, True), ("http://n:8080", False, False), (None, True, True)],
)
def test_opt_out_semantics(monkeypatch: pytest.MonkeyPatch, url, enabled, expected) -> None:
    if url:
        monkeypatch.setenv(nsfw.URL_ENV, url)
    assert nsfw.resolve_enabled(NsfwConfig(enabled=enabled)) is expected


def test_to_result_scores_only_exposed_classes() -> None:
    r = nsfw.to_result(
        [
            {"class": "FACE_FEMALE", "score": 0.95, "box": [0, 0, 1, 1]},  # a face is not nudity
            {"class": "BUTTOCKS_EXPOSED", "score": 0.31, "box": [0, 0, 1, 1]},
            {"class": "BUTTOCKS_EXPOSED", "score": 0.6, "box": [0, 0, 1, 1]},
            {"class": "NOT_A_CLASS", "score": 0.99, "box": [0, 0, 1, 1]},
            {"class": "ANUS_EXPOSED", "score": "high", "box": [0, 0, 1, 1]},
        ]
    )
    assert r.labels == {"FACE_FEMALE": 0.95, "BUTTOCKS_EXPOSED": 0.6}
    assert list(r.labels) == ["FACE_FEMALE", "BUTTOCKS_EXPOSED"]  # highest first
    assert r.exposed_score == 0.6
    assert len(r.detections) == 3


# ---------------------------------------------------------------------------
# Client against the fake server
# ---------------------------------------------------------------------------


def test_check_images_posts_each_image_and_records_results(nudenet: type[_NudeNet]) -> None:
    items = [
        ("clean.png", "/d/clean.png", _png(10)),
        ('we"ird\r\nname.png', "/d/w", _png(20)),
        ("topless.png", "/d/t", _png(30)),
        ("broken.png", "/d/b", _png(_FAIL)),
        ("blurry.png", "/d/blurry", _png(30)),
    ]
    results = [ImageResult(rel_path=rel, abs_path=a, passed=rel != "blurry.png") for rel, a, _ in items]
    seen: list[tuple[int, int]] = []
    assert nsfw.check_images(results, items, NsfwConfig(), progress=lambda d, t: seen.append((d, t)))

    by = {r.rel_path: r for r in results}
    assert by["clean.png"].nsfw == NsfwResult()
    assert by['we"ird\r\nname.png'].nsfw.exposed_score == 0.0  # face + belly: not exposed nudity
    assert by['we"ird\r\nname.png'].nsfw.labels["BELLY_EXPOSED"] == 0.4
    assert by["topless.png"].nsfw.exposed_score == 0.72
    assert by["broken.png"].nsfw is None  # failed check: unknown, not clean
    assert by["blurry.png"].nsfw.exposed_score == 0.72  # quality rejects are checked too
    assert seen[0] == (0, 5) and seen[-1] == (5, 5)

    assert {s["path"] for s in nudenet.seen} == {"/infer"}
    assert {s["field"] for s in nudenet.seen} == {"f1"} and {s["parts"] for s in nudenet.seen} == {1}
    assert "we_ird__name.png" in {s["filename"] for s in nudenet.seen}  # header-safe


def test_disabled_check_sends_nothing(nudenet: type[_NudeNet]) -> None:
    results = [ImageResult(rel_path="a.png", abs_path="/d/a", passed=True)]
    assert not nsfw.check_images(results, [("a.png", "/d/a", _png(30))], NsfwConfig(enabled=False))
    assert nudenet.seen == [] and results[0].nsfw is None


def test_required_check_without_url_fails() -> None:
    results = [ImageResult(rel_path="a.png", abs_path="/d/a", passed=True)]
    with pytest.raises(ModelUnavailable, match=nsfw.URL_ENV):
        nsfw.check_images(results, [("a.png", "/d/a", _png(30))], NsfwConfig(enabled=True))


def test_malformed_detections_are_skipped() -> None:
    result = nsfw.to_result(
        [
            "not-a-dict",
            {"class": "BUTTOCKS_EXPOSED", "score": 0.7, "box": [0, 0, "w", None]},
            {"class": "BUTTOCKS_EXPOSED", "score": True, "box": [0, 0, 1, 1]},
            {"class": "BELLY_EXPOSED", "score": 0.5, "box": [0, 0, 1, 1]},
        ]
    )
    assert result.labels == {"BELLY_EXPOSED": 0.5} and result.exposed_score == 0.0


def test_unexpected_errors_leave_the_image_unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nsfw.URL_ENV, "http://n")

    def boom(*_args):
        raise ValueError("unexpected")

    monkeypatch.setattr(nsfw.NudeNetClient, "check", boom)
    results = [ImageResult(rel_path="a.png", abs_path="/d/a", passed=True)]
    assert nsfw.check_images(results, [("a.png", "/d/a", _png(30))], NsfwConfig()) is True
    assert results[0].nsfw is None


def test_unreachable_server_is_given_up_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nsfw.URL_ENV, "http://n")
    monkeypatch.setenv(nsfw.WORKERS_ENV, "1")
    calls = []
    given_up = threading.Event()  # set once the last failure the check allows has been handled

    def down(*_args):
        calls.append(1)
        if len(calls) > remote.MAX_FAILURES_WITHOUT_SUCCESS:
            assert given_up.wait(10)
        raise nsfw.NsfwCheckFailed("NudeNet request failed: timed out")

    monkeypatch.setattr(nsfw.NudeNetClient, "check", down)
    results = [ImageResult(rel_path=f"{i}.png", abs_path=f"/d/{i}", passed=True) for i in range(50)]
    items = [(r.rel_path, r.abs_path, b"x") for r in results]

    def on_done(_result: ImageResult, done: int, _total: int) -> None:
        if done == remote.MAX_FAILURES_WITHOUT_SUCCESS:
            given_up.set()

    assert nsfw.check_images(results, items, NsfwConfig(), on_done=on_done) is True
    # The one worker may already hold the next image when the queue is cancelled.
    assert len(calls) <= remote.MAX_FAILURES_WITHOUT_SUCCESS + 1
    assert all(r.nsfw is None for r in results)


def test_scan_runs_nudenet_when_configured(nudenet: type[_NudeNet]) -> None:
    items = [("a.png", "/d/a", _png(30, (600, 600))), ("b.png", "/d/b", _png(10, (600, 600)))]
    summary = scan_items(items, TargetProfile(), ScanConfig(blur_threshold=0.0), FaceConfig())
    assert summary.nsfw_config.enabled is True
    assert {r.rel_path: r.nsfw.exposed_score for r in summary.results} == {"a.png": 0.72, "b.png": 0.0}

    opted_out = scan_items(
        items, TargetProfile(), ScanConfig(blur_threshold=0.0), FaceConfig(), nsfw_cfg=NsfwConfig(enabled=False)
    )
    assert opted_out.nsfw_config.enabled is False
    assert all(r.nsfw is None for r in opted_out.results)


def test_a_scan_of_only_rejects_finishes(nudenet: type[_NudeNet]) -> None:
    items = [("t.png", "/d/t", _png(10, (100, 100)))]
    summary = scan_items(items, TargetProfile(), ScanConfig(), FaceConfig())
    assert summary.total == 1 and summary.passed == 0
    assert summary.results[0].nsfw is None and not nudenet.seen


def test_scan_without_url_records_check_off() -> None:
    summary = scan_items(
        [("a.png", "/d/a", _png(30, (600, 600)))], TargetProfile(), ScanConfig(blur_threshold=0.0), FaceConfig()
    )
    assert summary.nsfw_config.enabled is False


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def _img(rel: str, labels: dict[str, float] | None) -> ImageResult:
    result = (
        None
        if labels is None
        else nsfw.to_result([{"class": k, "score": v, "box": [0, 0, 1, 1]} for k, v in labels.items()])
    )
    return ImageResult(rel_path=rel, abs_path=f"/d/{rel}", score=0.9, passed=True, nsfw=result)


def test_total_and_per_class_thresholds() -> None:
    results = [
        _img("clean.jpg", {}),
        _img("portrait.jpg", {"FACE_FEMALE": 0.93}),
        _img("at-threshold.jpg", {"BUTTOCKS_EXPOSED": 0.6}),
        _img("below.jpg", {"FEMALE_BREAST_EXPOSED": 0.59}),
        _img("midriff.jpg", {"BELLY_EXPOSED": 0.85}),
        _img("unchecked.jpg", None),
    ]
    req = ExportRequest(dest="/o", min_score=0.0, nsfw_threshold=0.6, nsfw_label_thresholds={"BELLY_EXPOSED": 0.8})
    selected, why = decide_selection(results, req, 0.0)
    assert {r.rel_path for r in selected} == {"clean.jpg", "portrait.jpg", "below.jpg"}
    assert why["at-threshold.jpg"] == "nsfw-exposed"  # thresholds are inclusive
    assert why["midriff.jpg"] == "nsfw-belly-exposed"
    assert why["unchecked.jpg"] == "nsfw-unchecked"  # fails closed


def test_exposed_set_is_configurable() -> None:
    results = [_img("a.jpg", {"MALE_BREAST_EXPOSED": 0.9}), _img("b.jpg", {"BUTTOCKS_EXPOSED": 0.9})]
    req = ExportRequest(dest="/o", min_score=0.0, nsfw_threshold=0.5, nsfw_exposed_labels=["MALE_BREAST_EXPOSED"])
    selected, why = decide_selection(results, req, 0.0)
    assert [r.rel_path for r in selected] == ["b.jpg"] and why["a.jpg"] == "nsfw-exposed"


def test_under_18_with_a_reported_exposed_score_is_never_kept() -> None:
    from argus_curator.models import FaceAttributes, FaceDetection

    def aged(rel: str, labels: dict[str, float] | None, years: list[float | None]) -> ImageResult:
        image = _img(rel, labels)
        image.faces = [
            FaceDetection(
                bbox=[0, 0, 10, 10],
                det_score=0.9,
                primary=index == 0,
                attributes=None if age is None else FaceAttributes(age_years=age, age_source="mivolo"),
            )
            for index, age in enumerate(years)
        ]
        image.primary_face_attributes = image.faces[0].attributes
        return image

    results = [
        aged("minor.jpg", {"BUTTOCKS_EXPOSED": 0.2}, [17.9]),
        aged("adult.jpg", {"BUTTOCKS_EXPOSED": 0.9}, [18.0]),
        aged("covered.jpg", {"FEMALE_BREAST_COVERED": 0.95}, [12.0]),
        aged("group.jpg", {"ANUS_EXPOSED": 0.21}, [30.0, 16.2]),
        aged("unknown.jpg", {"FEMALE_BREAST_EXPOSED": 0.8}, [None]),
    ]
    selected, why = decide_selection(results, ExportRequest(dest="/o", min_score=0.0), 0.0)
    assert {r.rel_path for r in selected} == {"adult.jpg", "covered.jpg", "unknown.jpg"}
    assert why["minor.jpg"] == "minor-exposed"
    assert why["group.jpg"] == "minor-exposed"


def _young_face_beside_an_exposed_adult() -> ImageResult:
    """A 15-year-old face apart from an adult whose box holds the only exposure."""
    from argus_cortex.moderation import NsfwDetection, NsfwResult

    from argus_curator.models import FaceAttributes, FaceDetection

    young = FaceDetection(
        bbox=[0, 0, 40, 40], det_score=0.9, primary=True, attributes=FaceAttributes(age_years=15.0, age_source="mivolo")
    )
    adult = FaceDetection(
        bbox=[300, 300, 200, 200], det_score=0.9, attributes=FaceAttributes(age_years=34.0, age_source="mivolo")
    )
    return ImageResult(
        rel_path="beside.jpg",
        abs_path="/d/beside.jpg",
        score=0.9,
        passed=True,
        faces=[young, adult],
        primary_face_attributes=young.attributes,
        nsfw=NsfwResult(
            detections=[NsfwDetection(label="FEMALE_BREAST_EXPOSED", score=0.8, bbox=[350, 380, 60, 60])],
            labels={"FEMALE_BREAST_EXPOSED": 0.8},
            exposed_score=0.8,
        ),
    )


def test_minor_exposed_defaults_to_the_frame_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.selection import minor_exposed, minor_exposed_mode

    monkeypatch.delenv("ARGUS_CURATOR_MINOR_EXPOSED", raising=False)
    assert minor_exposed_mode() == "frame"
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "  ")
    assert minor_exposed_mode() == "frame"
    # The exposure is on the adult's box, nowhere near the young face: the frame rule flags it anyway.
    assert minor_exposed(_young_face_beside_an_exposed_adult()) is True


def test_overlap_rule_keeps_its_box_pairing(monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.selection import minor_exposed

    image = _young_face_beside_an_exposed_adult()
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "overlap")
    assert minor_exposed(image) is False
    assert minor_exposed(image, "frame") is True  # an explicit mode wins over the env
    image.nsfw.detections[0].bbox = [5, 5, 20, 20]  # now on the young face
    assert minor_exposed(image) is True


@pytest.mark.parametrize("mode", ["frame", "overlap"])
def test_minor_exposed_needs_a_young_mivolo_age_and_an_exposure(mode: str) -> None:
    from argus_curator.models import FaceAttributes
    from argus_curator.selection import minor_exposed

    image = _young_face_beside_an_exposed_adult()
    covered = image.model_copy(deep=True)
    covered.nsfw = nsfw.to_result([{"class": "FEMALE_BREAST_COVERED", "score": 0.9, "box": [0, 0, 40, 40]}])
    assert minor_exposed(covered, mode) is False
    bracket = image.model_copy(deep=True)  # a FairFace bracket is not an age
    bracket.faces[0].attributes = FaceAttributes(age="10-19", age_source="fairface")
    bracket.primary_face_attributes = bracket.faces[0].attributes
    assert minor_exposed(bracket, mode) is False


def test_unknown_minor_exposed_mode_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator.selection import MinorExposedConfigError, minor_exposed, minor_exposed_mode

    image = _young_face_beside_an_exposed_adult()
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "overlaps")
    with pytest.raises(MinorExposedConfigError, match="frame, overlap"):
        minor_exposed_mode()
    with pytest.raises(MinorExposedConfigError):
        minor_exposed(image)
    with pytest.raises(MinorExposedConfigError):
        decide_selection([image], ExportRequest(dest="/o", min_score=0.0), 0.0)
    with pytest.raises(MinorExposedConfigError):
        minor_exposed(image, "loose")  # type: ignore[arg-type]


@pytest.mark.parametrize(("mode", "kept"), [("frame", False), ("overlap", True)])
def test_frame_rule_is_a_hard_exclusion(monkeypatch: pytest.MonkeyPatch, mode: str, kept: bool) -> None:
    from argus_curator.selection import hard_exclusion

    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", mode)
    image = _young_face_beside_an_exposed_adult()
    # The most permissive request: no NSFW filter, no score floor.
    selected, why = decide_selection([image], ExportRequest(dest="/o", min_score=0.0), 0.0)
    assert bool(selected) is kept
    assert (hard_exclusion(image) is None) is kept
    if not kept:
        assert why["beside.jpg"] == "minor-exposed"


def _aged(rel: str, years: float, *, passed: bool = True, body_only: bool = False) -> ImageResult:
    """An image with no nudity reading and one MiVOLO age."""
    from argus_curator.models import FaceAttributes, FaceDetection, PersonDetection

    image = _img(rel, None)
    image.passed = passed
    if body_only:
        image.people = [PersonDetection(bbox=[0, 0, 10, 10], det_score=0.9, age_years=years)]
    else:
        attrs = FaceAttributes(age_years=years, age_source="mivolo")
        image.faces = [FaceDetection(bbox=[0, 0, 10, 10], det_score=0.9, primary=True, attributes=attrs)]
        image.primary_face_attributes = attrs
    return image


def _summary(results: list[ImageResult], *, nsfw_ran: bool) -> ScanSummary:
    return ScanSummary(
        scan_id="s",
        folder="/d",
        target_profile=TargetProfile(),
        config=ScanConfig(),
        faces_config=FaceConfig(),
        nsfw_config=NsfwConfig(enabled=nsfw_ran),
        total=len(results),
        passed=len(results),
        rejected=0,
        duplicates=0,
        similar_clusters=0,
        results=results,
    )


@pytest.mark.parametrize("nudenet_failed", [False, True])
@pytest.mark.parametrize("mode", ["frame", "overlap"])
def test_under_18_whose_nudity_check_failed_is_never_kept(
    monkeypatch: pytest.MonkeyPatch, mode: str, nudenet_failed: bool
) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", mode)
    rows = [_aged("young.jpg", 15.0), _aged("body.jpg", 9.0, body_only=True), _aged("adult.jpg", 30.0)]
    # Read back from JSON: both a failed check (nudenet_failed=True) and a legacy scan stored
    # before the rule (nudenet_failed=False with nsfw=None) must fail closed as minor-unchecked.
    stored = _summary(rows, nsfw_ran=True).model_dump(mode="json")
    for row in stored["results"]:
        row["nudenet_failed"] = nudenet_failed
    results = ScanSummary.model_validate(stored).results
    # The most permissive request: no NSFW filter, no score floor.
    selected, why = decide_selection(results, ExportRequest(dest="/o", min_score=0.0), 0.0)
    assert [r.rel_path for r in selected] == ["adult.jpg"]
    assert why["young.jpg"] == why["body.jpg"] == "minor-unchecked"


def test_an_erax_reading_does_not_stand_in_for_a_failed_check_on_an_under_18_frame() -> None:
    image = _aged("young.jpg", 15.0)
    image.nsfw, image.nudenet_failed = nsfw.to_result([]), True
    _, why = decide_selection([image], ExportRequest(dest="/o", min_score=0.0), 0.0)
    assert why["young.jpg"] == "minor-unchecked"


def test_only_a_failed_check_makes_an_under_18_frame_unchecked(tmp_path: Path) -> None:
    from argus_curator.export import export_selection

    # NudeNet never ran: an under-18 frame fails closed, while an adult frame stays usable.
    young, adult = _aged("young.jpg", 15.0), _aged("adult.jpg", 30.0)
    for row in (young, adult):
        src = tmp_path / "src" / row.rel_path
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(_png(10))
        row.abs_path = str(src)
    summary = _summary([young, adult], nsfw_ran=False)
    [off, kept_adult] = summary.results
    selected, why = decide_selection(summary.results, ExportRequest(dest="/o", min_score=0.0), 0.0)
    assert off.nudenet_failed is True and kept_adult.nudenet_failed is False
    assert [r.rel_path for r in selected] == ["adult.jpg"]
    assert why["young.jpg"] == "minor-unchecked"
    exported = export_selection(summary, ExportRequest(dest=str(tmp_path / "out"), min_score=0.0))
    assert exported.selected_rel_paths == ["adult.jpg"]
    # A rejected frame is never sent, so its missing reading is no failure.
    [rejected] = _summary([_aged("young.jpg", 15.0, passed=False)], nsfw_ran=True).results
    assert rejected.nudenet_failed is False


def test_no_nsfw_filter_keeps_unchecked_images() -> None:
    selected, _ = decide_selection([_img("a.jpg", None)], ExportRequest(dest="/o", min_score=0.0), 0.0)
    assert [r.rel_path for r in selected] == ["a.jpg"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nsfw_threshold": 0.1},
        {"nsfw_label_thresholds": {"FEMALE_BREAST_EXPOSED": 0.05}},
        {"nsfw_label_thresholds": {"NOT_A_CLASS": 0.5}},
        {"nsfw_exposed_labels": ["NOT_A_CLASS"]},
        {"nsfw_exposed_labels": []},  # would make nsfw_threshold pass everything
    ],
)
def test_invalid_nsfw_filters_are_rejected(kwargs) -> None:
    with pytest.raises(ValidationError):
        ExportRequest(dest="/o", **kwargs)


def test_filters_on_a_scan_without_nudenet_are_a_problem() -> None:
    req = ExportRequest(dest="/o", nsfw_threshold=0.5)
    base = {
        "scan_id": "s", "folder": "/d", "target_profile": TargetProfile().model_dump(),
        "config": ScanConfig().model_dump(), "faces_config": FaceConfig().model_dump(),
        "total": 0, "passed": 0, "rejected": 0, "duplicates": 0, "similar_clusters": 0,
    }  # fmt: skip
    legacy = ScanSummary.model_validate(base)  # cached before NudeNet existed
    assert "rescan" in nsfw_filter_problem(req, legacy)
    ran = ScanSummary.model_validate({**base, "nsfw_config": {"enabled": True}})
    assert nsfw_filter_problem(req, ran) is None
    assert nsfw_filter_problem(ExportRequest(dest="/o"), legacy) is None


def test_report_includes_nsfw_columns(tmp_path: Path) -> None:
    results = [_img("a.jpg", {"FACE_FEMALE": 0.9, "BUTTOCKS_EXPOSED": 0.61}), _img("b.jpg", None)]
    report = tmp_path / "r.csv"
    write_report(results, {}, set(), {}, report)
    rows = {r["rel_path"]: r for r in csv.DictReader(report.open())}
    assert rows["a.jpg"]["nsfw_exposed_score"] == "0.61"
    assert rows["a.jpg"]["nsfw_labels"] == "FACE_FEMALE:0.90;BUTTOCKS_EXPOSED:0.61"
    assert rows["a.jpg"]["content_rating"] == "explicit"
    assert rows["b.jpg"]["nsfw_exposed_score"] == "" and rows["b.jpg"]["nsfw_labels"] == ""
    assert rows["b.jpg"]["content_rating"] == ""
