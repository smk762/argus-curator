"""Property-based tests (#302): hypothesis generates the inputs, each test states a rule that must hold for all of them.

Example tests pin the cases someone thought of; these cover the code that decides something that matters, or reads
input it does not control, over a wide input space: the selection and its under-18 rule, export destination names,
the held-out split, the caption host allow-list, report cells, and the speech duplicate grouping and CER.

Where a test needs to know what the right answer is it carries its own small copy of the rule (an oracle), never the
code's helper. A failing example is pinned with ``@example`` next to its fix. The profiles are in ``conftest.py``.
"""

from __future__ import annotations

import hashlib
import os
import random
import string
import tempfile
import unicodedata
from pathlib import Path, PurePosixPath
from unittest import mock

import pytest
from argus_cortex.moderation.nudenet import NsfwDetection, NsfwResult
from hypothesis import assume, example, given
from hypothesis import strategies as st

from argus_curator.export import CAPTION_HOSTS_ENV, caption_url_problem, export_selection
from argus_curator.export_io import plan_dest_paths, text_cell
from argus_curator.models import (
    ClipResult,
    ExportRequest,
    FaceAttributes,
    FaceConfig,
    FaceDetection,
    FaceSourceFilter,
    ImageResult,
    PersonDetection,
    ScanConfig,
    ScanSummary,
    SplitConfig,
    TargetProfile,
)
from argus_curator.selection import (
    MINOR_EXPOSED_ENV,
    decide_selection,
    hard_exclusion,
    minor_exposed,
    plan_selection,
    rank_key,
)
from argus_curator.speech import DUPLICATE_LENGTH_TOLERANCE, cer, mark_duplicates
from argus_curator.splitting import SplitError, _allot, split_held_out

# ── selection and the under-18 rule ─────────────────────────────────────────

# The tests' own copy of the rule's constants, not the code's: the classes that count as exposed, the lowest
# score NudeNet reports, and the age under which a frame with any exposure is never kept.
EXPOSED = (
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED",
)
OTHER_LABELS = ("FACE_FEMALE", "BELLY_EXPOSED", "FEMALE_BREAST_COVERED", "MALE_BREAST_EXPOSED", "FEET_EXPOSED")
REPORTED = 0.2
ADULT = 18.0

ages = st.one_of(st.none(), st.sampled_from([4.0, 17.0, 17.99, 18.0, 31.0]))
scores = st.sampled_from([0.0, 0.1, 0.19, 0.2, 0.5, 0.9])
# Boxes on a small grid, so overlapping, touching, disjoint and empty ones all turn up.
boxes = st.lists(st.integers(0, 3).map(float), min_size=4, max_size=4)
face_attributes = st.builds(
    FaceAttributes,
    age_years=ages,
    age_source=st.sampled_from([None, "mivolo", "fairface"]),
    gender=st.sampled_from([None, "female", "male"]),
)
people = st.builds(PersonDetection, bbox=boxes, det_score=st.just(0.9), age_years=ages)
detections = st.builds(NsfwDetection, label=st.sampled_from(EXPOSED + OTHER_LABELS), score=scores, bbox=boxes)


@st.composite
def nsfw_results(draw: st.DrawFn, exposed: bool = False) -> NsfwResult:
    """NudeNet's reading of a frame; with *exposed*, one whose exposed score is always a reported one."""
    found = draw(st.lists(detections, max_size=3))
    labels = draw(st.dictionaries(st.sampled_from(EXPOSED + OTHER_LABELS), scores, max_size=2))
    for d in found:
        labels[d.label] = max(d.score, labels.get(d.label, 0.0))
    return NsfwResult(
        detections=found, labels=labels, exposed_score=draw(st.sampled_from([0.2, 0.9]) if exposed else scores)
    )


def faces_for(persons: int) -> st.SearchStrategy[FaceDetection]:
    """A face, matched to one of *persons* person boxes or to none."""
    index = st.none() if not persons else st.one_of(st.none(), st.integers(0, persons - 1))
    return st.builds(
        FaceDetection,
        bbox=boxes,
        det_score=st.just(0.9),
        attributes=st.one_of(st.none(), face_attributes),
        person_index=index,
        primary=st.booleans(),
        cluster_id=st.sampled_from([None, "face_1", "face_2"]),
        cluster_distance=st.sampled_from([None, 0.1, 0.5]),
        reference_distance=st.sampled_from([None, 0.2, 0.6]),
        yaw=st.sampled_from([None, 0.0, 40.0]),
        sharpness=st.sampled_from([None, 50.0, 400.0]),
    )


@st.composite
def image_results(draw: st.DrawFn, rel_path: str = "a.jpg", exposed: bool = False) -> ImageResult:
    persons = draw(st.lists(people, max_size=3))
    return ImageResult(
        rel_path=rel_path,
        abs_path=f"/d/{rel_path}",
        score=draw(st.sampled_from([0.0, 0.3, 0.6, 0.61, 0.9])),
        passed=draw(st.booleans()),
        reject_reason=draw(st.sampled_from([None, "", "too-small", "prefilter:nsfw"])),
        is_duplicate=draw(st.booleans()),
        duplicate_of=draw(st.sampled_from([None, "0.jpg"])),
        people=persons,
        faces=draw(st.lists(faces_for(len(persons)), max_size=3)),
        # Read apart from the faces: a stored scan is data, and the rule reads this field too.
        primary_face_attributes=draw(st.one_of(st.none(), face_attributes)),
        primary_face_cluster=draw(st.sampled_from([None, "face_1", "face_2"])),
        primary_face_pose=draw(st.sampled_from([None, "frontal", "profile"])),
        likeness_distance=draw(st.sampled_from([None, 0.1, 0.7])),
        nsfw=draw(nsfw_results(exposed=True) if exposed else st.one_of(st.none(), nsfw_results())),
        nudenet_failed=draw(st.booleans()),
        phash=draw(st.sampled_from(["", "0000000000000000", "ffffffffffffffff", "00000000ffffffff", "not-a-hash"])),
    )


def _young(attrs: FaceAttributes | None) -> bool:
    # A FairFace bracket is not an age: only a MiVOLO year value counts.
    return (
        attrs is not None
        and attrs.age_years is not None
        and attrs.age_source in (None, "mivolo")
        and attrs.age_years < ADULT
    )


def _frame_rule(r: ImageResult) -> bool:
    """The default under-18 rule, restated: an age under 18 anywhere in the frame, and any reported exposure."""
    if r.nsfw is None:
        return False
    reading = max([r.nsfw.exposed_score, *(score for label, score in r.nsfw.labels.items() if label in EXPOSED)])
    return reading >= REPORTED and _young_frame(r)


def _young_frame(r: ImageResult) -> bool:
    return (
        any(_young(face.attributes) for face in r.faces)
        or _young(r.primary_face_attributes)
        or any(p.age_years is not None and p.age_years < ADULT for p in r.people)
    )


@given(image_results())
def test_the_frame_rule_is_a_young_age_and_an_exposure_anywhere_in_the_frame(r: ImageResult) -> None:
    assert minor_exposed(r, "frame") == _frame_rule(r)
    # The default, with nothing configured, is the frame rule.
    with mock.patch.dict(os.environ):
        os.environ.pop(MINOR_EXPOSED_ENV, None)
        assert minor_exposed(r) == _frame_rule(r)


@given(image_results())
def test_the_overlap_rule_never_flags_a_frame_the_frame_rule_passes(r: ImageResult) -> None:
    if minor_exposed(r, "overlap"):
        assert minor_exposed(r, "frame")


young_ages = st.sampled_from([0.5, 9.0, 17.99])
young_people = st.builds(PersonDetection, bbox=boxes, det_score=st.just(0.9), age_years=young_ages)
young_faces = st.builds(
    FaceDetection,
    bbox=boxes,
    det_score=st.just(0.9),
    attributes=st.builds(FaceAttributes, age_years=young_ages, age_source=st.sampled_from([None, "mivolo"])),
    person_index=st.one_of(st.none(), st.integers(0, 2)),
)


@given(image_results(exposed=True), st.one_of(young_people, young_faces), st.sampled_from(["frame", "overlap"]))
def test_adding_an_under_18_face_or_person_never_turns_the_rule_off(
    r: ImageResult, extra: PersonDetection | FaceDetection, mode: str
) -> None:
    if mode == "overlap":
        # The overlap rule places each age on a box. The row's own copy of the primary face's attributes has
        # none, so here it is that face's, as the scanner writes it.
        primary = next((face for face in r.faces if face.primary), None)
        r = r.model_copy(update={"primary_face_attributes": primary.attributes if primary else None})
    assume(minor_exposed(r, mode))
    more = r.model_copy(deep=True)
    if isinstance(extra, PersonDetection):
        more.people.append(extra)
    else:
        matched = extra.person_index is not None and bool(r.people)
        index = extra.person_index % len(r.people) if matched else None
        more.faces.append(extra.model_copy(update={"person_index": index}))
    assert minor_exposed(more, mode)


@st.composite
def scans(draw: st.DrawFn) -> list[ImageResult]:
    n = draw(st.integers(0, 6))
    return [draw(image_results(rel_path=f"{i}.jpg")) for i in range(n)]


splits = st.one_of(
    st.builds(SplitConfig, held_out=st.integers(1, 4), method=st.sampled_from(["spread", "random"])),
    st.builds(
        SplitConfig,
        held_out_fraction=st.sampled_from([0.1, 0.5, 0.9]),
        group_by=st.sampled_from(["image", "face_cluster", "similar_group"]),
    ),
)
face_sources = st.builds(
    FaceSourceFilter,
    cluster=st.sampled_from([None, "face_1"]),
    single_face=st.booleans(),
    max_yaw=st.sampled_from([None, 15.0]),
    min_face_px=st.sampled_from([None, 1]),
    min_face_sharpness=st.sampled_from([None, 100.0]),
    min_eye_open=st.none(),
    max_mouth_open=st.none(),
    max_identity_distance=st.sampled_from([None, 0.4]),
    require_adult=st.booleans(),
)
requests = st.builds(
    ExportRequest,
    dest=st.just("out"),
    min_score=st.sampled_from([0.0, 0.6, 0.95]),
    include_rejected=st.booleans(),
    keep_similar=st.booleans(),
    max_keep=st.one_of(st.none(), st.integers(0, 4)),
    diversity_weight=st.sampled_from([None, 0.0, 0.5, 1.0]),
    rank=st.sampled_from(["score", "identity", "likeness"]),
    max_likeness_distance=st.sampled_from([None, 0.5]),
    exclude_references=st.booleans(),
    split=st.one_of(st.none(), splits),
    face_clusters=st.sampled_from([None, ["face_1"], ["face_1", "face_2"]]),
    face_poses=st.sampled_from([None, ["frontal"]]),
    face_genders=st.sampled_from([None, ["female"]]),
    min_age_years=st.sampled_from([None, 0.0, 18.0]),
    nsfw_threshold=st.sampled_from([None, 0.2, 0.6]),
    nsfw_label_thresholds=st.sampled_from([None, {"FEMALE_BREAST_EXPOSED": 0.5}]),
    content_ratings=st.sampled_from([None, ["safe"], ["safe", "suggestive", "explicit"]]),
    diversify_scenes=st.booleans(),
    diversify_outfits=st.booleans(),
    face_source=st.one_of(st.none(), face_sources),
)
# What the operator may have configured; a request never carries it.
modes = st.sampled_from([None, "frame", "overlap", " Overlap "])


def _configured(mode: str | None):
    """The process environment with the under-18 rule set to *mode* (``None``: unset)."""
    env = mock.patch.dict(os.environ)
    env.start()
    os.environ.pop(MINOR_EXPOSED_ENV, None)
    if mode is not None:
        os.environ[MINOR_EXPOSED_ENV] = mode
    return env


def _hard_reason(r: ImageResult, mode: str | None) -> str | None:
    """Why no request may keep *r*, restated: an under-18 exposure, any reject by its own reason, a failed check."""
    if minor_exposed(r, (mode or "frame").strip().lower()):
        return "minor-exposed"
    if not r.passed:
        return r.reject_reason or "rejected"
    if r.nudenet_failed and _young_frame(r):
        return "minor-unchecked"
    return None


@given(scans(), requests, modes, st.data())
def test_no_request_selects_a_hard_excluded_row_and_its_keep_reason_says_why(
    results: list[ImageResult], req: ExportRequest, mode: str | None, data: st.DataObject
) -> None:
    references = (
        data.draw(st.sets(st.sampled_from([r.rel_path for r in results])), label="references") if results else set()
    )
    env = _configured(mode)
    try:
        chosen, keep_reason = decide_selection(results, req, 0.5, references=references)
        hard = {r.rel_path: hard_exclusion(r) for r in results}
        try:
            plan = plan_selection(results, req, 0.5, references=references)
        except SplitError:
            plan = None
    finally:
        env.stop()

    kept = [r.rel_path for r in chosen]
    for r in results:
        want = _hard_reason(r, mode)
        assert hard[r.rel_path] == want
        if want is not None:
            assert r.rel_path not in kept
            assert keep_reason[r.rel_path] == want
            assert want  # never the empty reason, which means "kept"
    # Every row has a reason, and the kept rows are exactly the ones whose reason is empty.
    assert set(keep_reason) == {r.rel_path for r in results}
    assert sorted(kept) == sorted(rel for rel, why in keep_reason.items() if why == "")
    assert len(set(kept)) == len(kept)
    if req.max_keep is not None:
        assert len(kept) <= req.max_keep
    assert kept == [r.rel_path for r in sorted(chosen, key=rank_key(req.rank))]
    if plan is not None:
        # The split is made of the kept rows and nothing else.
        assert [r.rel_path for r in plan.chosen] == kept
        assert set(plan.split) == (set(kept) if req.split is not None else set())
        if req.split is not None:
            assert set(plan.split.values()) == {"train", "held_out"}


@given(scans(), st.data(), modes, st.booleans())
def test_a_named_selection_never_exports_a_hard_excluded_row(
    results: list[ImageResult], data: st.DataObject, mode: str | None, preserve: bool
) -> None:
    names = [r.rel_path for r in results]
    wanted = data.draw(st.lists(st.sampled_from([*names, "not-in-the-scan.jpg"]), max_size=8), label="selection")
    with tempfile.TemporaryDirectory(prefix="curator-prop-") as tmp:
        source = Path(tmp) / "src"
        source.mkdir()
        for r in results:
            r.abs_path = str(source / r.rel_path)
            Path(r.abs_path).write_bytes(b"image")
        summary = ScanSummary(
            scan_id="scan",
            folder=str(source),
            target_profile=TargetProfile(),
            config=ScanConfig(),
            faces_config=FaceConfig(),
            total=len(results),
            passed=sum(r.passed for r in results),
            rejected=sum(not r.passed for r in results),
            duplicates=0,
            similar_clusters=0,
            results=results,
        )
        req = ExportRequest(
            dest=str(Path(tmp) / "out"), selection=wanted, preserve_structure=preserve, write_manifest=False
        )
        env = _configured(mode)
        try:
            result = export_selection(summary, req)
        finally:
            env.stop()
        want = {r.rel_path for r in results if r.rel_path in wanted and _hard_reason(r, mode) is None}
        assert set(result.selected_rel_paths) == want
        assert set(result.exported_paths) == want
        out = Path(tmp) / "out"
        # exported_paths values are paths relative to the dest, for every transferred file, not basenames of JPEGs.
        written = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} if out.is_dir() else set()
        assert written == set(result.exported_paths.values())


# ── export destination names ────────────────────────────────────────────────

RESERVED = ("manifest", "curation_report", "run_stats")
# Names that meet on a case-insensitive or Unicode-normalising filesystem: case-only differences, composed and
# decomposed forms, full case folding, the export's own file stems, and a name that is not valid UTF-8 on disk.
STEMS = [
    "IMG",
    "img",
    "Img",
    "\u00e9",  # e-acute, composed
    "e\u0301",  # and decomposed
    "\u00c9",
    "stra\u00dfe",
    "STRASSE",
    "\ufb01le",  # the fi ligature folds to "fi"
    "file",
    "\u01f0\u0323",  # j-caron with a dot below: folding its case leaves the marks out of order
    "J\u0323\u030c",
    "manifest",
    "MANIFEST",
    "curation_report",
    "Run_Stats",
    "run_stats",
    "a.b",
    ".hidden",
    "x\udcff",  # a byte that is not UTF-8, as os.listdir hands it over
]
EXTS = [".jpg", ".JPG", ".png", ".jpeg", ""]
DIRS = ["", "", "a/", "A/", "b/", "a/b/", "\u00e9/", "e\u0301/"]
# Any character a name on disk can decode to: text, or a byte that was not UTF-8 (U+DC80 to U+DCFF, surrogateescape).
# No other lone surrogate: os.listdir never hands one over, and the name hash could not encode it.
name_chars = st.one_of(
    st.characters(codec="utf-8", exclude_characters="/\x00"),
    st.characters(min_codepoint=0xDC80, max_codepoint=0xDCFF),
)
free_names = st.text(name_chars, min_size=1, max_size=6).filter(lambda s: s not in (".", ".."))
names = st.one_of(st.builds(lambda stem, ext: stem + ext, st.sampled_from(STEMS), st.sampled_from(EXTS)), free_names)
rel_paths = st.builds(lambda folder, name: folder + name, st.sampled_from(DIRS), names)


def _fold(name: str) -> str:
    """Two names are one directory entry on some filesystem when these are equal (Unicode's canonical caseless match)."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _slot(dest: str, by_stem: bool) -> tuple[str, str]:
    """Where *dest* lands: its folder, and its name (its stem when sidecars are carried, since they share it)."""
    p = PurePosixPath(dest)
    return _fold(str(p.parent)), _fold(p.stem if by_stem else p.name)


def _hashed(rel: str, length: int) -> str:
    """The name a de-collided *rel* gets: its stem, a dash, and *length* hex digits of its path's SHA-1."""
    digest = hashlib.sha1(rel.encode("utf-8", "surrogateescape"), usedforsecurity=False).hexdigest()
    p = PurePosixPath(rel)
    return f"{p.stem}-{digest[:length]}{p.suffix}"


@st.composite
def selections(draw: st.DrawFn) -> list[str]:
    """Unique rel_paths, some of them named exactly as another one's de-collided name would be."""
    rels = draw(st.lists(rel_paths, max_size=8, unique=True))
    for _ in range(draw(st.integers(0, 2)) if rels else 0):
        twin = _hashed(draw(st.sampled_from(rels)), draw(st.sampled_from([8, 16, 40])))
        lookalike = draw(st.sampled_from(DIRS)) + twin
        if lookalike not in rels:
            rels.append(lookalike)
    return rels


def _rows(rels: list[str]) -> list[ImageResult]:
    return [ImageResult(rel_path=rel, abs_path=f"/d/{rel}") for rel in rels]


@given(selections(), st.booleans(), st.booleans(), st.randoms(use_true_random=False))
@example(["a/\u01f0\u0323.jpg", "b/J\u0323\u030c.jpg"], False, False, random.Random(0))
@example(
    ["a/IMG.jpg", "b/IMG.jpg", "IMG-" + hashlib.sha1(b"a/IMG.jpg").hexdigest()[:8] + ".jpg"],
    False,
    False,
    random.Random(0),
)
@example(["run_stats.png", "a/Manifest.jpg"], True, True, random.Random(0))
def test_export_names_never_collide_and_only_colliding_entries_are_renamed(
    rels: list[str], preserve: bool, by_stem: bool, rng: random.Random
) -> None:
    natural = {rel: rel if preserve else PurePosixPath(rel).name for rel in rels}
    try:
        dests = plan_dest_paths(_rows(rels), preserve, by_stem)
    except ValueError:
        # Refused, never overwritten: only when a selected file already has the longest name another would be given.
        longest = {_slot(str(PurePosixPath(natural[rel]).parent / _hashed(rel, 40)), by_stem) for rel in rels}
        assert any(_slot(natural[rel], by_stem) in longest for rel in rels)
        return

    assert set(dests) == set(rels)
    shuffled = list(rels)
    rng.shuffle(shuffled)
    assert plan_dest_paths(_rows(shuffled), preserve, by_stem) == dests

    slots = [_slot(dest, by_stem) for dest in dests.values()]
    assert len(set(slots)) == len(slots), dests
    if by_stem:
        # Carried sidecars take the image's stem, so at the root it may not be one of the export's own files.
        assert not [d for d in dests.values() if _slot(d, True)[0] == "." and _slot(d, True)[1] in RESERVED]

    crowd: dict[tuple[str, str], int] = {}
    for rel in rels:
        crowd[_slot(natural[rel], by_stem)] = crowd.get(_slot(natural[rel], by_stem), 0) + 1
    for rel in rels:
        folder, name = _slot(natural[rel], by_stem)
        if crowd[(folder, name)] == 1 and not (by_stem and folder == "." and name in RESERVED):
            assert dests[rel] == natural[rel]
            continue
        got = PurePosixPath(dests[rel])
        assert got.parent == PurePosixPath(natural[rel]).parent
        assert got.name in {_hashed(rel, length) for length in (8, 16, 24, 32, 40)}


# ── report cells ────────────────────────────────────────────────────────────

FORMULA_LEADS = ("=", "+", "-", "@", "\t", "\r")
cells = st.one_of(
    st.text(max_size=12),
    st.text(alphabet="=+-@\t\r\n '\"a1", max_size=6),
)


@given(cells)
@example("")
@example(" \t=1+1")
@example("'=1+1")
def test_a_report_cell_never_opens_as_a_formula(value: str) -> None:
    cell = text_cell(value)
    # Only ever the value itself, or the value behind one added quote.
    assert cell in (value, "'" + value)
    quoted = cell != value
    # A lead counts where it sits, and behind the whitespace a spreadsheet strips before it decides.
    leads = value[:1] in FORMULA_LEADS or value.lstrip(" \t\r\n")[:1] in FORMULA_LEADS
    assert quoted == leads
    assert cell.lstrip(" \t\r\n")[:1] not in FORMULA_LEADS
    assert cell[:1] not in FORMULA_LEADS
    assert text_cell(cell) == cell
    if quoted:
        assert cell[1:] == value


# ── caption host allow-list ─────────────────────────────────────────────────

URL_HOSTS = ["lens", "LENS", "lens.internal", "example.com", "127.0.0.1", "[::1]", "[fe80::1]"]
ports = st.one_of(st.none(), st.sampled_from([0, 1, 80, 443, 8100, 65535]))
SECRET = "s3cr3t-pw"


def _bare(host: str) -> str:
    return host.strip("[]").lower()


@st.composite
def allow_lists(draw: st.DrawFn) -> list[tuple[str, int | None, str]]:
    """Allowed entries as (host, port, the text an operator would write)."""
    entries = []
    for _ in range(draw(st.integers(0, 3))):
        host, port = draw(st.sampled_from(URL_HOSTS)), draw(ports)
        text = host if port is None else f"{host}:{port}"
        if port is None and host.startswith("[") and draw(st.booleans()):
            text = host.strip("[]")  # a bare IPv6 address, any port
        entries.append((host, port, draw(st.sampled_from(["", " "])) + text + draw(st.sampled_from(["", " "]))))
    return entries


@given(
    allow_lists(),
    st.sampled_from(["http", "https", "HTTP", "Https", "ftp", "file", "ws", "javascript", ""]),
    st.sampled_from(["", f"user:{SECRET}@", "user@"]),
    st.sampled_from(URL_HOSTS),
    ports,
    st.sampled_from(["", "/", "/caption", "/caption?x=1#y"]),
)
@example([("lens", 80, "lens:80")], "http", "", "lens", 0, "/caption")
def test_a_caption_url_passes_only_for_an_allowed_host_and_port_over_http(
    allowed: list[tuple[str, int | None, str]], scheme: str, userinfo: str, host: str, port: int | None, path: str
) -> None:
    url = f"{scheme}://{userinfo}{host}{'' if port is None else f':{port}'}{path}"
    with mock.patch.dict(os.environ, {CAPTION_HOSTS_ENV: ",".join(text for _, _, text in allowed)}):
        problem = caption_url_problem(url)
    web = scheme.lower() in ("http", "https")
    effective = port if port is not None else 443 if scheme.lower() == "https" else 80
    listed = any(_bare(h) == _bare(host) and (p is None or p == effective) for h, p, _ in allowed)
    assert (problem is None) == (web and listed), (url, allowed)
    if problem is not None:
        assert SECRET not in problem  # the URL may carry credentials: a message never repeats it


@given(st.text(max_size=40), st.lists(st.text(alphabet="lens:[]1.,aB ", max_size=8), max_size=3))
@example("http://[::1", [])
@example("http://lens:port/", ["lens"])
@example("http://lens:99999/", ["lens"])
def test_a_caption_url_check_never_raises_whatever_the_text(url: str, entries: list[str]) -> None:
    try:
        ctx = mock.patch.dict(os.environ, {CAPTION_HOSTS_ENV: ",".join(entries)})
        ctx.start()
    except ValueError:  # the environment itself refuses a NUL or a lone surrogate
        return
    try:
        problem = caption_url_problem(url)
    finally:
        ctx.stop()
    assert problem is None or (isinstance(problem, str) and problem)
    if not any(e.strip() for entry in entries for e in entry.split(",")):
        assert problem is not None  # nothing configured: the hand-off is off


# ── held-out split ──────────────────────────────────────────────────────────

split_keys = st.lists(st.one_of(st.none(), st.sampled_from(["a", "b", "c", "d", "e"])), max_size=14)
split_configs = st.one_of(
    st.builds(
        SplitConfig, held_out=st.integers(1, 16), method=st.sampled_from(["spread", "random"]), seed=st.integers(0, 5)
    ),
    st.builds(
        SplitConfig,
        held_out_fraction=st.floats(0.01, 0.99),
        method=st.sampled_from(["spread", "random"]),
        seed=st.integers(0, 5),
    ),
)


@given(split_keys, split_configs, st.data())
def test_a_split_keeps_groups_whole_fills_both_parts_and_stays_within_its_target(
    keys: list[str | None], cfg: SplitConfig, data: st.DataObject
) -> None:
    strata = data.draw(
        st.one_of(st.none(), st.lists(st.sampled_from(["x", "y", "z"]), min_size=len(keys), max_size=len(keys))),
        label="strata",
    )
    n = len(keys)
    target = cfg.held_out if cfg.held_out is not None else max(1, round(cfg.held_out_fraction * n))
    sizes = [keys.count(k) for k in set(keys) if k is not None] + [1] * keys.count(None)
    # The three ways a split cannot be made: nothing left to train on, one group, no group small enough.
    impossible = target >= n or len(sizes) < 2 or min(sizes) > target
    try:
        parts = split_held_out(keys, cfg, strata)
    except SplitError:
        assert impossible
        return
    assert not impossible
    assert len(parts) == n and set(parts) == {"train", "held_out"}
    assert 1 <= parts.count("held_out") <= target
    by_key: dict[str, set[str]] = {}
    for key, part in zip(keys, parts, strict=True):
        if key is not None:
            by_key.setdefault(key, set()).add(part)
    assert all(len(found) == 1 for found in by_key.values())
    # The same request gives the same split, every time.
    assert split_held_out(list(keys), cfg.model_copy(), strata) == parts


@given(st.integers(0, 40), st.lists(st.integers(1, 12), min_size=1, max_size=6))
def test_a_held_out_allotment_adds_up_and_never_takes_a_stratums_last_group(k: int, sizes: list[int]) -> None:
    share = _allot(k, sizes)
    caps = [size - 1 for size in sizes]
    assert len(share) == len(sizes)
    assert sum(share) == min(k, sum(caps))
    assert all(0 <= got <= cap for got, cap in zip(share, caps, strict=True))


# ── speech: near-duplicates and CER ─────────────────────────────────────────

# Fingerprints a few bits apart, so some clips are within any distance of each other and some never are.
FINGERPRINTS = [
    "",
    "0000000000000000",
    "0000000000000001",
    "0000000000000003",
    "000000000000000f",
    "ffffffffffffffff",
    "ffffffff00000000",
]


@st.composite
def clip_rows(draw: st.DrawFn) -> list[ClipResult]:
    return [
        ClipResult(
            rel_path=f"{i}.wav",
            abs_path=f"/d/{i}.wav",
            passed=draw(st.booleans()),
            score=draw(st.sampled_from([0.0, 0.5, 0.5, 0.9])),
            fingerprint=draw(st.sampled_from(FINGERPRINTS)),
            duration_s=draw(st.sampled_from([None, 0.0, 1.0, 1.05, 1.2, 9.0])),
            # Left over from an earlier pass: every row is reset first.
            is_duplicate=draw(st.booleans()),
            duplicate_of=draw(st.sampled_from([None, "0.wav", "gone.wav"])),
        )
        for i in range(draw(st.integers(0, 8)))
    ]


def _same_take(a: ClipResult, b: ClipResult, distance: int) -> bool:
    """Two clips are one take when their fingerprints are within *distance* bits and their lengths within a tenth."""
    bits = bin(int(a.fingerprint, 16) ^ int(b.fingerprint, 16)).count("1")
    la, lb = float(a.duration_s or 0.0), float(b.duration_s or 0.0)
    return bits <= distance and abs(la - lb) <= DUPLICATE_LENGTH_TOLERANCE * max(la, lb)


@given(clip_rows(), st.integers(-1, 64), st.randoms(use_true_random=False))
def test_every_duplicate_points_to_a_passing_clip_that_is_not_itself_a_duplicate(
    rows: list[ClipResult], distance: int, rng: random.Random
) -> None:
    groups = mark_duplicates(rows, distance)
    by_rel = {r.rel_path: r for r in rows}
    # The reference: best clip first, each one a duplicate of the first kept clip it is the same take as.
    kept: list[ClipResult] = []
    want: dict[str, str | None] = {r.rel_path: None for r in rows}
    if distance >= 0:
        for r in sorted((r for r in rows if r.passed and r.fingerprint), key=lambda r: (-r.score, r.rel_path)):
            match = next((k for k in kept if _same_take(k, r, distance)), None)
            if match is None:
                kept.append(r)
            else:
                want[r.rel_path] = match.rel_path
    assert {r.rel_path: r.duplicate_of for r in rows} == want
    for r in rows:
        assert r.is_duplicate == (r.duplicate_of is not None)
        if r.is_duplicate:
            rep = by_rel[r.duplicate_of]
            assert r.passed and rep.passed and not rep.is_duplicate and rep.duplicate_of is None
            assert (-rep.score, rep.rel_path) < (-r.score, r.rel_path)  # the better clip is the one kept
        head = r.duplicate_of or r.rel_path
        members = [m for m in rows if (m.duplicate_of or m.rel_path) == head]
        assert r.group_size == len(members)
        assert r.is_representative == (r.duplicate_of is None)
        assert {m.similar_group for m in members} == {r.similar_group}
    assert groups == sum(1 for r in rows if r.duplicate_of is None and r.group_size > 1)
    assert len({r.similar_group for r in rows}) == sum(1 for r in rows if r.duplicate_of is None)
    # Scan order decides nothing about who is whose duplicate.
    again = [r.model_copy() for r in rows]
    rng.shuffle(again)
    mark_duplicates(again, distance)
    assert {r.rel_path: r.duplicate_of for r in again} == want


def _edits(a: str, b: str) -> int:
    """Levenshtein distance, the plain full-table way."""
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        table[i][0] = i
    for j in range(len(b) + 1):
        table[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return table[len(a)][len(b)]


def _folded(text: str) -> str:
    """Case and punctuation folded, runs of whitespace as one space: what the CER compares."""
    kept = "".join(ch for ch in text.lower() if ch not in string.punctuation + "‘’“”«»¿¡")
    return " ".join(kept.split())


spoken = st.one_of(st.text(alphabet="abAB c.,!?'’\n", max_size=12), st.text(max_size=12))


@given(spoken, spoken)
@example("", "")
@example("", "anything")
@example("Hello, World!", "hello world")
def test_cer_agrees_with_a_reference_edit_distance(reference: str, hypothesis: str) -> None:
    ref, hyp = _folded(reference), _folded(hypothesis)
    got = cer(reference, hypothesis)
    if not ref:
        assert got == (0.0 if not hyp else 1.0)
    else:
        assert got == pytest.approx(_edits(ref, hyp) / len(ref))
        assert 0.0 <= got <= max(len(ref), len(hyp)) / len(ref)
    assert cer(reference, reference) == 0.0
    # Folding is all the CER ignores: the folded text scores the same as the raw one.
    assert cer(ref, hyp) == got
