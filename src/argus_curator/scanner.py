"""Training-suitability scanner — ported from imogen ``gallery/image_scanner.py``.

Differences from the imogen original (intentional):

  * **Relative-path keying.** Images are keyed by their path relative to the
    scanned root, not by basename. imogen's ``scan_folder`` clobbers same-named
    files across sub-folders; PR #14 fixed this for curation and we keep that.
  * **Pydantic results.** Emits :class:`argus_curator.models.ImageResult` so the
    output is the server's wire format directly.
  * **Faces, not generic subject detection.** The CLIP/YOLO/MTCNN Phase-2 is
    replaced by the dedicated InsightFace pipeline in :mod:`argus_curator.faces`.

Phase 1 (parallel CPU threads, no GPU):
    1. Resolution / aspect-ratio filter
    2. Sharpness  — Laplacian-edge variance via PIL FIND_EDGES, long side at 1024
    3. Artifact   — JPEG 8x8 block-boundary ratio
    4. pHash      — perceptual hash for near-duplicate clustering
    5. Target-aware composite score
"""

from __future__ import annotations

import contextlib
import io
import os
import threading
import time
import uuid
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import structlog
from PIL import Image

from argus_curator.imagedata import FileData, ImageData, load
from argus_curator.models import (
    SEMANTIC_DUPLICATES_NEED_EMBEDDINGS,
    SUPPORTED_EXTS,
    ZERO_SHOT_NEEDS_EMBEDDINGS,
    CarriedVerdict,
    ConsentConfig,
    CropConfig,
    EmbeddingConfig,
    EraxConfig,
    FaceCluster,
    FaceConfig,
    FaceDetection,
    GarmentConfig,
    GuardConfig,
    ImageResult,
    NsfwConfig,
    PoseConfig,
    PrefilterConfig,
    ScanConfig,
    ScanSummary,
    SceneConfig,
    TargetCategory,
    TargetProfile,
    zero_shot_asked,
)
from argus_curator.runtime import ModelUnavailable, ScanCancelled
from argus_curator.sharpness import sharpness

__all__ = ["ScanCancelled", "collect_images", "scan_folder", "scan_items"]

logger = structlog.get_logger()

# A progress sink: called with {"phase": str, "done": int, "total": int}.
# A chunk sink receives the same counts plus the images finished since the
# previous chunk, so a grid can fill before the slow checks are done.
# Kept deliberately tolerant — any raised exception is swallowed so a flaky
# consumer (e.g. a disconnected SSE client) can never abort the scan itself.
ProgressFn = Callable[[dict[str, Any]], None]
ChunkFn = Callable[[dict[str, Any]], None]
SaveFn = Callable[[ScanSummary], None]
# Asked between images and phases; True stops the scan. Work already handed to
# a model or a remote server finishes, work still queued is dropped.
CancelFn = Callable[[], bool]

# How many newly finished images to hand the client at once.
CHUNK_SIZE = 8


def _emit(progress: ProgressFn | None, phase: str, done: int, total: int, pending: list[str] | None = None) -> None:
    if progress is None:
        return
    payload: dict[str, Any] = {"phase": phase, "done": done, "total": total}
    if pending is not None:
        payload["pending_checks"] = pending
    # Never let a flaky consumer (e.g. a disconnected SSE client) break a scan.
    with contextlib.suppress(Exception):  # pragma: no cover
        progress(payload)


def _emit_chunk(chunk: ChunkFn | None, payload: dict[str, Any]) -> None:
    if chunk is None:
        return
    with contextlib.suppress(Exception):  # pragma: no cover
        chunk(payload)


# What a held row still says: the file and its phase 1 scores, nothing any check read.
_HELD_FIELDS = ("rel_path", "abs_path", "score", "passed", "sharpness", "artifact_score", "width", "height", "phash")


def _held_row(row: ImageResult) -> ImageResult:
    """*row* as if no check had reported, for a client that must not hear of its exposure yet.

    Sent rather than left out: a viewer may already hold a score from before the age was
    read, and would unblur on it. A row with no score replaces that and is kept blurred.
    """
    return ImageResult(**{name: getattr(row, name) for name in _HELD_FIELDS})


def requested_checks(faces: FaceConfig, nsfw: NsfwConfig, guard: GuardConfig) -> list[str]:
    """The checks this scan will run, in the order a scan runs them."""
    from argus_curator import guard as guard_mod
    from argus_curator import nsfw as nsfw_mod

    out: list[str] = []
    if faces.enabled:
        out.append("faces")
    if nsfw_mod.resolve_enabled(nsfw):
        out.append("nsfw")
    if guard_mod.resolve_enabled(guard):
        out.append("guard")
    return out


def pending_checks(requested: list[str], completed: Collection[str]) -> list[str]:
    """Checks a client still waits on: the requested ones not finished yet, in order.

    A check that could not run counts as finished, so a client never holds
    an image for a result that will not come.
    """
    return [name for name in requested if name not in completed]


# ---------------------------------------------------------------------------
# Per-image Phase-1 metrics
# ---------------------------------------------------------------------------


def _artifact_score(img: Image.Image) -> float:
    """Estimate JPEG block-artifact level from 8x8 boundary discontinuities.

    Returns [0, 1] where 1.0 = clean. Compares the mean absolute difference at
    every 8-pixel boundary to the overall inter-pixel variation; a high ratio
    indicates visible blocking typical of heavy JPEG compression.
    """
    gray = np.array(img.convert("L"), dtype=np.float32)
    h, w = gray.shape

    # Only an axis long enough to hold block boundaries is measured, and both terms
    # average over the same axes: an unmeasured axis counted as 0 would read as clean.
    boundaries: list[float] = []
    internals: list[float] = []
    if h > 16:
        boundaries.append(float(np.abs(gray[8::8, :] - gray[7:-1:8, :]).mean()))
        internals.append(float(np.abs(np.diff(gray, axis=0)).mean()))
    if w > 16:
        boundaries.append(float(np.abs(gray[:, 8::8] - gray[:, 7:-1:8]).mean()))
        internals.append(float(np.abs(np.diff(gray, axis=1)).mean()))
    if not boundaries:
        return 1.0  # too small to have blocks to measure
    boundary = sum(boundaries) / len(boundaries)
    internal = sum(internals) / len(internals)

    if internal < 1e-6:
        return 1.0
    ratio = boundary / (internal + 1e-6)
    return float(max(0.0, min(1.0, 1.0 - (ratio - 1.0) / 0.6)))


# ---------------------------------------------------------------------------
# Target-aware scoring
# ---------------------------------------------------------------------------


# Score multiplier for (no face, two or more faces), per target category; one
# face is always 1.0. Identity training wants exactly one prominent face; the
# other categories are progressively more tolerant. ``concept`` (a style or
# visual-concept LoRA) is about the look, not who is in frame, so face count
# never counts against it. Every value of cortex's TARGET_CATEGORIES must have
# a row (tests/test_scanner.py checks).
_FACE_PENALTIES: dict[str, tuple[float, float]] = {
    "identity": (0.5, 0.4),
    "wardrobe": (0.75, 0.6),
    "pose_composition": (0.85, 0.7),
    "setting": (1.0, 0.85),
    "concept": (1.0, 1.0),
}


def _face_penalty(face_count: int, category: TargetCategory) -> float:
    """Penalise images that have the wrong number of faces for the target.

    Ported from imogen's ``_subject_face_penalty``; see ``_FACE_PENALTIES``.
    """
    no_face, many = _FACE_PENALTIES[category]
    if face_count == 0:
        return no_face
    if face_count >= 2:
        return many
    return 1.0


def _zero_shot_terms(result: ImageResult, cfg: ScanConfig | None) -> dict[str, float]:
    """The zero-shot parts of the target bonus (#197): ``profile_fit`` up, ``junk`` down.

    Only for a score the scan computed (``result.zero_shot``); an image with
    none gets neither, so it is neither rewarded nor docked.
    """
    terms: dict[str, float] = {}
    zs = result.zero_shot
    if cfg is None or zs is None:
        return terms
    if cfg.profile_fit and zs.profile_fit is not None:
        terms["profile_fit"] = cfg.profile_fit_weight * zs.profile_fit
    if cfg.junk_check and zs.junk is not None:
        terms["junk"] = -cfg.junk_weight * zs.junk
    return terms


def _target_bonus(
    result: ImageResult, profile: TargetProfile, faces_known: bool, cfg: ScanConfig | None = None
) -> float:
    """Small additive bonus rewarding framing/composition that fits the target.

    The framing heuristics are capped at 0.15; with *cfg*'s zero-shot scores
    on (see :func:`_zero_shot_terms`), the profile fit is added and the junk
    probability taken off on top of that, so the bonus can go negative.
    """
    category = profile.target_category
    orientation = result.width / max(result.height, 1)
    bonus = 0.0

    if category == "identity":
        if faces_known and result.face_count == 1:
            bonus += 0.08
        if faces_known and result.face_count >= 1:
            bonus += 0.03
        if 0.7 <= orientation <= 1.35:
            bonus += 0.03
    elif category == "wardrobe":
        if faces_known and result.face_count >= 1:
            bonus += 0.06
        if orientation <= 0.8:
            bonus += 0.08
        elif orientation <= 1.0:
            bonus += 0.04
        if faces_known and result.face_count == 1:
            bonus += 0.02
    elif category == "pose_composition":
        if faces_known and result.face_count >= 1:
            bonus += 0.04
        if orientation <= 0.82 or orientation >= 1.18:
            bonus += 0.07
        elif orientation <= 0.95 or orientation >= 1.05:
            bonus += 0.03
    elif category == "setting":
        short_side = min(result.width, result.height)
        if orientation >= 1.15:
            bonus += 0.08
        elif orientation >= 1.0:
            bonus += 0.03
        if short_side >= int(1024 * 0.9):
            bonus += 0.03
    elif category == "concept":
        # A style set is learned from the pixels themselves: reward clean,
        # high-resolution images and take no view on framing or faces.
        short_side = min(result.width, result.height)
        if result.artifact_score >= 0.85:
            bonus += 0.06
        if short_side >= int(1024 * 0.9):
            bonus += 0.05

    if profile.target_style == "anime":
        if category in {"identity", "wardrobe"}:
            bonus += 0.01
        if result.artifact_score >= 0.85:
            bonus += 0.01

    return min(0.15, bonus) + sum(_zero_shot_terms(result, cfg).values())


def _base_score(result: ImageResult, cfg: ScanConfig) -> tuple[float, dict[str, float]]:
    short = min(result.width, result.height)
    sharp_norm = min(1.0, result.sharpness / cfg.sharpness_ref) if cfg.sharpness_ref else 0.0
    res_norm = min(1.0, short / cfg.resolution_ref) if cfg.resolution_ref else 0.0
    total_w = cfg.weight_sharpness + cfg.weight_resolution + cfg.weight_artifact
    breakdown = {
        "sharpness": cfg.weight_sharpness * sharp_norm,
        "resolution": cfg.weight_resolution * res_norm,
        "artifact": cfg.weight_artifact * result.artifact_score,
    }
    base = sum(breakdown.values()) / (total_w or 1.0)
    return base, breakdown


def finalize_score(result: ImageResult, profile: TargetProfile, cfg: ScanConfig, faces_known: bool) -> None:
    """(Re)compute the composite score in-place from stored metrics + face_count."""
    if not result.passed:
        return
    base, breakdown = _base_score(result, cfg)
    bonus = _target_bonus(result, profile, faces_known, cfg)
    breakdown["target_bonus"] = bonus
    # The zero-shot parts are already in target_bonus; listed for the reviewer.
    breakdown.update({f"zero_shot_{k}": v for k, v in _zero_shot_terms(result, cfg).items()})
    score = base + bonus
    if faces_known:
        penalty = _face_penalty(result.face_count, profile.target_category)
        breakdown["face_penalty"] = penalty
        score *= penalty
    result.score = round(min(1.0, max(0.0, score)), 4)
    result.score_breakdown = {k: round(v, 4) for k, v in breakdown.items()}


# ---------------------------------------------------------------------------
# Phase-1 single-image assessment
# ---------------------------------------------------------------------------


def _make_rejected(rel: str, abs_path: str, img: Image.Image | None, reason: str, ph: str) -> ImageResult:
    w, h = img.size if img is not None else (0, 0)
    return ImageResult(
        rel_path=rel,
        abs_path=abs_path,
        passed=False,
        reject_reason=reason,
        width=w,
        height=h,
        phash=ph,
    )


def _score_image(rel: str, abs_path: str, data: ImageData, profile: TargetProfile, cfg: ScanConfig) -> ImageResult:
    """Phase-1 assessment for one image (no GPU, thread-safe)."""
    try:
        img = Image.open(io.BytesIO(load(data)))
        img.load()
    except Exception as exc:
        logger.warning("scan_image_open_failed", rel_path=rel, error=str(exc))
        return _make_rejected(rel, abs_path, None, f"cannot open: {exc}", "")

    ph = str(imagehash.phash(img, hash_size=8))
    w, h = img.size
    short, long = min(w, h), max(w, h)
    aspect = (long / short) if short else 0.0

    if short < cfg.min_short_side:
        return _make_rejected(rel, abs_path, img, f"resolution too low ({short}px short side)", ph)
    if aspect > cfg.max_aspect_ratio:
        return _make_rejected(rel, abs_path, img, f"aspect ratio {aspect:.2f} > {cfg.max_aspect_ratio}", ph)

    sharp = sharpness(img)
    if sharp < cfg.blur_threshold:
        return _make_rejected(rel, abs_path, img, f"blurry (sharpness={sharp:.1f} < {cfg.blur_threshold})", ph)

    art = _artifact_score(img)
    result = ImageResult(
        rel_path=rel,
        abs_path=abs_path,
        passed=True,
        width=w,
        height=h,
        sharpness=round(sharp, 2),
        artifact_score=round(art, 4),
        phash=ph,
    )
    finalize_score(result, profile, cfg, faces_known=False)
    return result


# ---------------------------------------------------------------------------
# Image collection (relative-path keyed)
# ---------------------------------------------------------------------------


def contained_files(root: Path, exts: Collection[str]) -> list[tuple[str, Path]]:
    """``(rel_path, resolved path)`` for every file under *root* with one of *exts*, sorted.

    Symlinked directories are not descended into, and a file (or symlink) whose
    resolved path lies outside *root* is skipped: a link named ``x.jpg`` must not
    pull a file from elsewhere on the host into the scan.
    """
    found: list[tuple[str, Path]] = []
    root_resolved = root.resolve()
    candidates: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        candidates.extend(Path(dirpath) / name for name in filenames)
    for p in sorted(candidates):
        if p.suffix.lower() not in exts or not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        try:
            resolved = p.resolve()
        except (OSError, RuntimeError) as exc:
            logger.warning("scan_collect_read_error", path=str(p), error=str(exc))
            continue
        if not resolved.is_relative_to(root_resolved):
            logger.warning("scan_collect_outside_root", rel_path=rel)
            continue
        found.append((rel, resolved))
    return found


def collect_images(root: Path) -> list[tuple[str, str, bytes]]:
    """Load ``(rel_path, abs_path, bytes)`` for every supported image under *root* (see :func:`contained_files`)."""
    return [(rel, path, load(data)) for rel, path, data in _collect_files(root)]


def _collect_files(root: Path) -> list[tuple[str, str, ImageData]]:
    """:func:`collect_images` with a :class:`FileData` handle in place of each file's bytes."""
    items: list[tuple[str, str, ImageData]] = []
    for rel, resolved in contained_files(root, SUPPORTED_EXTS):
        try:
            items.append((rel, str(resolved), FileData.open(str(resolved))))
        except OSError as exc:
            logger.warning("scan_collect_read_error", path=str(resolved), error=str(exc))
    return items


def _reject_changed(results: list[ImageResult], items: list[tuple[str, str, ImageData]]) -> set[str]:
    """Reject every row whose file a phase found changed; return their ``rel_path``."""
    changed = {rel for rel, _abs, data in items if isinstance(data, FileData) and data.changed.is_set()}
    for row in results:
        if row.rel_path in changed and row.passed:
            row.passed = False
            row.reject_reason = "changed: the file was modified or removed during the scan"
    return changed


# ---------------------------------------------------------------------------
# Near-duplicate clustering
# ---------------------------------------------------------------------------


def _mark_duplicates(
    results: list[ImageResult],
    cfg: ScanConfig,
    embeddings: dict[str, Any] | None = None,
    semantic_links: Collection[tuple[str, str]] = (),
) -> None:
    """Tag near-duplicates in-place; keep the highest-scoring representative.

    Leader clustering, best score first: each passing image joins the first
    (highest-scoring) representative it is a near-duplicate of, else becomes a
    representative itself. An image is a near-duplicate of a representative when
    either test holds:

    - **pHash**: Hamming distance within ``cfg.cluster_distance`` (a negative
      distance turns this test off);
    - **semantic** (#196): with ``cfg.semantic_duplicates`` on, the cosine
      similarity of their unit *embeddings* is at least ``cfg.semantic_duplicate_cosine``. An image without
      an embedding has no semantic link, unless the pair is in *semantic_links*
      (``(image, representative)`` links a previous grouping recorded, for a
      regroup after the vectors are gone: see :func:`drop_results`).

    One rule over the union of both edge sets, rather than one grouping after
    the other, so a group has one representative and one keep-best rule
    whichever test found it. It is not a transitive closure: ``duplicate_of``
    always names an image the duplicate itself matched, never one reached
    through a chain (CLIP similarity chains across a whole shoot), and a
    pHash-only scan groups exactly as before. ``duplicate_kind`` says which test
    tied the image to ``duplicate_of``: "phash", "semantic" or "both".
    """
    phash_on = cfg.cluster_distance >= 0
    threshold = cfg.semantic_duplicate_cosine
    vectors = embeddings or {}
    links = set(semantic_links)
    semantic_on = cfg.semantic_duplicates and bool(vectors or links)
    if not phash_on and not semantic_on:
        return
    passing = sorted((r for r in results if r.passed), key=lambda r: -r.score)
    rep_rels: list[str] = []
    rep_hashes: list[imagehash.ImageHash | None] = []
    # Row i is representative i's unit embedding (zeros, masked out, when it has none).
    rep_vecs: np.ndarray | None = None
    rep_has_vec: list[bool] = []
    for result in passing:
        ph = imagehash.hex_to_hash(result.phash) if phash_on and result.phash else None
        vec = vectors.get(result.rel_path) if semantic_on else None
        close: list[bool] = []
        if vec is not None and rep_vecs is not None and rep_rels:
            sims = rep_vecs[: len(rep_rels)] @ np.asarray(vec, dtype=np.float32)
            close = [has and float(sim) >= threshold for has, sim in zip(rep_has_vec, sims, strict=True)]
        for i, ref_rel in enumerate(rep_rels):
            ref_hash = rep_hashes[i]
            by_phash = ph is not None and ref_hash is not None and (ph - ref_hash) <= cfg.cluster_distance
            by_semantic = semantic_on and ((bool(close) and close[i]) or (result.rel_path, ref_rel) in links)
            if by_phash or by_semantic:
                result.is_duplicate = True
                result.duplicate_of = ref_rel
                result.duplicate_kind = "both" if by_phash and by_semantic else "phash" if by_phash else "semantic"
                break
        else:
            if vec is not None and rep_vecs is None:
                rep_vecs = np.zeros((len(passing), len(vec)), dtype=np.float32)
            if vec is not None and rep_vecs is not None:
                rep_vecs[len(rep_rels)] = vec
            rep_rels.append(result.rel_path)
            rep_hashes.append(ph)
            rep_has_vec.append(vec is not None)


def _assign_clusters(results: list[ImageResult]) -> int:
    """Fill ``similar_group`` / ``group_size`` / ``is_representative`` in-place.

    Returns the number of multi-member clusters (for the summary).
    """
    rep_of = {r.rel_path: (r.duplicate_of if r.is_duplicate and r.duplicate_of else r.rel_path) for r in results}
    group_id: dict[str, int] = {}
    sizes: dict[str, int] = {}
    for rep in rep_of.values():
        sizes[rep] = sizes.get(rep, 0) + 1
        if rep not in group_id:
            group_id[rep] = len(group_id) + 1

    for r in results:
        rep = rep_of[r.rel_path]
        r.similar_group = group_id[rep]
        r.group_size = sizes[rep]
        r.is_representative = rep == r.rel_path
    return sum(1 for size in sizes.values() if size > 1)


def _tally_reasons(rejected: list[ImageResult]) -> dict[str, int]:
    tally: dict[str, int] = {}
    for r in rejected:
        key = (r.reject_reason or "unknown").split("(")[0].strip()
        tally[key] = tally.get(key, 0) + 1
    return tally


def recount_identities(clusters: list[FaceCluster], results: list[ImageResult]) -> list[FaceCluster]:
    """Bring identity sizes and representatives in line with *results*; return the ones still in use.

    A prefiltered row does not count: it is never kept or exported, so it adds
    nothing to an identity's size and is never its representative. That is the
    only row left out; a minor-exposed frame, also never kept, still counts. A
    representative that no longer counts gives way to the best face left (highest
    det_score x area), and an identity with no face left goes. Pooled attributes
    are not touched here: see :func:`faces.repool_identities`.
    """
    from argus_curator.prefilter import is_prefiltered

    members_of: dict[str, list[tuple[str, FaceDetection]]] = {}
    for r in results:
        if is_prefiltered(r) or (r.reject_reason or "").startswith("changed:"):
            continue
        for f in r.faces:
            if f.cluster_id is not None:
                members_of.setdefault(f.cluster_id, []).append((r.rel_path, f))
    kept = []
    for cluster in clusters:
        members = members_of.get(cluster.cluster_id, [])
        if not members:
            continue
        cluster.size = len(members)
        # A representative is one face, not one image: the image can hold another of this identity's faces.
        current = (cluster.representative_rel_path, tuple(cluster.representative_bbox or ()))
        if current not in {(rel, tuple(face.bbox)) for rel, face in members}:
            rel, face = max(members, key=lambda m: m[1].det_score * ((m[1].bbox[2] * m[1].bbox[3]) or 1.0))
            cluster.representative_rel_path = rel
            cluster.representative_bbox = face.bbox
        kept.append(cluster)
    kept.sort(key=lambda c: -c.size)
    return kept


def carry_withheld(summary: ScanSummary, rel_path: str, entry: Path, root: Path) -> bool:
    """Before *entry*, the file of row *rel_path*, is deleted: keep its under-18 verdict with the file it points to.

    ``/image`` and ``/thumb`` withhold a file through every row that leads to it,
    so dropping a link's row would take its verdict away from a file that stays.
    The verdict goes on every other row of that file, and a file with no row of
    its own gets the link's, so it can still be seen and deleted. True when
    *summary* changed: save it before the link goes.

    A row that is a file of its own has nothing to carry. Raises ``ValueError``
    when the file that stays is outside *root*, where no row can name it.
    """
    from argus_curator.selection import MINOR_EXPOSED_MODES, minor_exposed, minor_unchecked

    row = next((r for r in summary.results if r.rel_path == rel_path), None)
    if row is None:
        return False
    verdict = CarriedVerdict(
        exposed=[mode for mode in MINOR_EXPOSED_MODES if minor_exposed(row, mode)],  # type: ignore[arg-type]
        unchecked=minor_unchecked(row),
    )
    if not verdict.exposed and not verdict.unchecked:
        return False
    folder, base = Path(summary.folder), Path(os.path.realpath(root))

    def files_of(r: ImageResult) -> set[Path]:
        # Where the scan found the file, and where the row leads now: the two the block list reads.
        return {Path(os.path.realpath(raw)) for raw in (r.abs_path, str(folder / r.rel_path))}

    changed = False
    for target in sorted(files_of(row) - {entry}):
        if not target.exists():
            continue
        if not entry.is_symlink() and os.path.samefile(target, entry):
            continue  # the same file under another mount: it goes with the entry
        own = target.relative_to(base).as_posix()
        others = [r for r in summary.results if r is not row and target in files_of(r)]
        for other in others:
            exposed = [mode for mode in MINOR_EXPOSED_MODES if minor_exposed(other, mode)]  # type: ignore[arg-type]
            unchecked = minor_unchecked(other)
            if set(verdict.exposed) <= set(exposed) and (unchecked or not verdict.unchecked):
                continue
            had = other.carried_verdict or CarriedVerdict()
            other.carried_verdict = CarriedVerdict(
                exposed=sorted({*had.exposed, *verdict.exposed}), unchecked=had.unchecked or verdict.unchecked
            )
            changed = True
        if all(r.rel_path != own for r in summary.results):
            stand_in = row.model_copy(
                update={"rel_path": own, "abs_path": str(target), "carried_verdict": verdict}, deep=True
            )
            summary.results.append(stand_in)
            if rel_path in summary.embeddings:
                summary.embeddings[own] = summary.embeddings[rel_path]
            drop_results(summary, ())  # the counts and groups now include it
            changed = True
    return changed


def drop_results(summary: ScanSummary, gone: Collection[str]) -> None:
    """Remove *gone* rows from a finished scan and bring everything derived from them up to date.

    Near-duplicate groups are rebuilt, so a deleted representative does not leave
    its siblings marked ``similar-to`` a file that no longer exists. Semantic
    links are recomputed from the embeddings *summary* still holds; where they
    are gone (a restart) the links the rows recorded stand in for them, so a
    regroup never quietly turns a semantic group into a pHash-only one. A
    semantic duplicate whose representative was dropped then cannot be matched
    afresh, and ``semantic_groups_stale`` says so. Identities
    are recounted from the remaining faces (see :func:`recount_identities`),
    their attributes pooled again (:func:`faces.repool_identities`), and the set
    age read again.
    """
    from argus_curator import bodypose as bodypose_mod
    from argus_curator import faces as faces_mod

    gone = set(gone)
    results = [r for r in summary.results if r.rel_path not in gone]
    vectors = summary.embeddings
    semantic_links: set[tuple[str, str]] = set()
    for r in results:
        # A semantic link whose vectors are gone: keep it, as the rows recorded it.
        semantic = r.is_duplicate and r.duplicate_of and r.duplicate_kind in ("semantic", "both")
        if semantic and (r.rel_path not in vectors or r.duplicate_of not in vectors):
            semantic_links.add((r.rel_path, r.duplicate_of))
            if r.duplicate_of in gone:
                summary.semantic_groups_stale = True
        r.is_duplicate = False
        r.duplicate_of = None
        r.duplicate_kind = None
    for key in gone:
        vectors.pop(key, None)
    _mark_duplicates(results, summary.config, vectors, semantic_links)
    summary.similar_clusters = _assign_clusters(results)

    summary.face_clusters = recount_identities(summary.face_clusters, results)
    faces_mod.repool_identities(summary.face_clusters, results)
    faces_mod.reread_set_age(summary, results)
    bodypose_mod.recount(summary, results)

    rejected = [r for r in results if not r.passed]
    summary.results = results
    summary.total = len(results)
    summary.passed = summary.total - len(rejected)
    summary.rejected = len(rejected)
    summary.duplicates = sum(1 for r in results if r.passed and r.is_duplicate)
    summary.reject_reasons = _tally_reasons(rejected)
    summary.returned = len(results)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def scan_items(
    items: list[tuple[str, str, ImageData]],
    profile: TargetProfile,
    cfg: ScanConfig,
    faces_cfg: FaceConfig,
    *,
    scene_cfg: SceneConfig | None = None,
    garment_cfg: GarmentConfig | None = None,
    embed_cfg: EmbeddingConfig | None = None,
    nsfw_cfg: NsfwConfig | None = None,
    guard_cfg: GuardConfig | None = None,
    prefilter_cfg: PrefilterConfig | None = None,
    crop_cfg: CropConfig | None = None,
    pose_cfg: PoseConfig | None = None,
    folder: str = "",
    scan_id: str | None = None,
    progress: ProgressFn | None = None,
    chunk: ChunkFn | None = None,
    save: SaveFn | None = None,
    cancelled: CancelFn | None = None,
) -> ScanSummary:
    """Score, (optionally) face-cluster, and de-duplicate a batch of images.

    When *progress* is supplied it is called with ``{phase, done, total,
    pending_checks}`` dicts as the scan advances through its ``scoring`` ->
    ``faces`` + ``nsfw`` -> ``identities`` -> ``scenes`` -> ``garments`` ->
    ``embeddings`` -> ``guard`` -> ``clustering`` phases. Face detection (MiVOLO ages and
    FairFace race) and NudeNet run at the same time and their progress events
    interleave, so a viewer has what it needs to lift a blur as early as it is
    safe to. Identities follow at once, and with ``FaceConfig.set_age`` the
    frames with no face get the set's age then, before SingGuard reads it as
    context; scenes and garments come after, since nothing waits on them. A caller can drive a live progress UI (see the SSE endpoint).
    *prefilter_cfg* (opt-in) turns matching passing images into
    ``prefilter:*`` rejects right after identities, so scenes, garments and
    SingGuard never run on them; their chunk goes out under phase
    ``prefilter``. It raises ValueError when a rule needs a check the scan
    does not run (a face check *faces_cfg* leaves off, or NudeNet for ``drop_nsfw``).
    *crop_cfg* (opt-in) crops the boxed images in memory before scoring, so
    every phase sees the cropped frame (see :mod:`argus_curator.crops`); an
    image whose box cannot be applied is rejected as ``crop:<why>``.
    *pose_cfg* (opt-out, like NudeNet) sends each passing image to argus-puppet
    after the faces and before SingGuard, phase ``pose``, and clusters the
    scan's poses (see :mod:`argus_curator.bodypose`); it never fails the scan.
    *embed_cfg* (opt-in) computes each passing image's semantic embedding;
    the vectors go on the returned summary's in-memory ``embeddings`` only,
    never on a row or a snapshot.
    *chunk* receives the images finished since the previous call, and *save*
    receives a partial summary so a scan can be reopened while it is still
    running. ``pending_checks`` names the checks (``faces``, ``nsfw``,
    ``guard``) whose results have not all landed yet. *cancelled* is asked at
    every progress step and between phases; once it answers True the scan
    raises :class:`ScanCancelled` as soon as the work in flight is done.
    """
    from argus_curator import erax as erax_mod
    from argus_curator import guard as guard_mod
    from argus_curator import nsfw as nsfw_mod
    from argus_curator.selection import minor_withheld

    profile = TargetProfile.model_validate(profile)  # a cortex speech profile is refused before scoring

    scan_id = scan_id or uuid.uuid4().hex

    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise ScanCancelled(f"scan {scan_id} was cancelled")

    total = len(items)
    scene_cfg = scene_cfg or SceneConfig()
    garment_cfg = garment_cfg or GarmentConfig()
    embed_cfg = embed_cfg or EmbeddingConfig()
    nsfw_cfg = nsfw_cfg or NsfwConfig()
    guard_cfg = guard_cfg or GuardConfig()
    prefilter_cfg = prefilter_cfg or PrefilterConfig()
    crop_cfg = crop_cfg or CropConfig()
    pose_cfg = pose_cfg or PoseConfig()
    from argus_curator import bodypose as bodypose_mod
    from argus_curator import crops as crops_mod
    from argus_curator import prefilter as prefilter_mod

    # A rule whose check will not run would drop nothing (nsfw) or everything (faces).
    if (why := prefilter_mod.problem(prefilter_cfg, faces_cfg, nsfw_mod.resolve_enabled(nsfw_cfg))) is not None:
        raise ValueError(why)
    if crop_cfg.enabled and crop_cfg.detect:
        from argus_curator import watermarks as watermarks_mod

        if not watermarks_mod.configured():
            raise ValueError(f"watermark detection needs a detector: set {watermarks_mod.URL_ENV}")
        watermarks_mod.client()  # a malformed URL fails here, not after the scan has started
    pose_wanted = bodypose_mod.resolve_enabled(pose_cfg)
    if pose_wanted and bodypose_mod.client() is None:  # a malformed URL raises, naming the variable only
        raise ModelUnavailable(f"body pose requested but {bodypose_mod.URL_ENV} is not set")
    if cfg.semantic_duplicates and not embed_cfg.enabled:
        raise ValueError(SEMANTIC_DUPLICATES_NEED_EMBEDDINGS)
    # Refused, never run without: a zero-shot score needs the image vectors.
    if not embed_cfg.enabled and (zero_shot_what := zero_shot_asked(cfg, prefilter_cfg)):
        raise ValueError(ZERO_SHOT_NEEDS_EMBEDDINGS.format(what=zero_shot_what))
    from argus_curator import zeroshot as zeroshot_mod

    junk_wanted = cfg.junk_check or prefilter_cfg.drop_junk
    if cfg.profile_fit or junk_wanted:
        zeroshot_mod.prompt_vectors()  # a missing or unpinned prompt file fails here, before any work
    requested = requested_checks(faces_cfg, nsfw_cfg, guard_cfg)
    completed: set[str] = set()

    def pending() -> list[str]:
        return pending_checks(requested, completed)

    def emit(phase: str, done: int, phase_total: int) -> None:
        # Every phase reports through here and through the per-image hooks
        # below, so a stop is noticed within an image. The phase modules call
        # the hooks directly and let ScanCancelled through; the pool
        # remote.check_all holds is drained on the way out.
        check_cancelled()
        _emit(progress, phase, done, phase_total, pending())

    # Every phase reads these bytes, so cropping them here is all a check needs.
    crop = crops_mod.apply(
        items,
        crop_cfg,
        progress=(lambda done, phase_total: emit("watermarks", done, phase_total)) if progress else None,
        cancelled=check_cancelled,
        workers=cfg.max_workers,
    )
    items = crop.items

    results_by_rel: dict[str, ImageResult] = {}
    face_clusters: list[Any] = []
    saved_at = 0.0

    def ordered() -> list[ImageResult]:
        return [results_by_rel[rel] for rel, _, _ in items if rel in results_by_rel]

    # Whether each opt-out check actually ran, read when a snapshot is saved.
    ran = {"nsfw": False, "erax": False, "guard": False, "guard_fell_back": False, "pose": False}
    # The body-pose stage's scan-level findings, once it has run.
    pose_found: dict[str, Any] = {"summary": None}
    # The SingGuard mode the scan asks for (its own, else the server's), recorded with its guard_config.
    guard_mode = guard_mod.thinking(guard_cfg) if guard_mod.resolve_enabled(guard_cfg) else None
    # The set age given to the frames with no face, or why none was, and why
    # the scan's reference gave no reference distances.
    # Until the identities phase a saved snapshot says the age is still to come.
    set_age: dict[str, Any] = {
        "age": None,
        "skipped": "the identities have not been read yet" if faces_cfg.set_age else None,
        "reference_skipped": None,
    }
    # What the likeness distances were measured from, or why none were (#191).
    likeness: dict[str, Any] = {"source": None, "skipped": None}
    # Face detection and NudeNet run side by side, so chunks, saves and the
    # completed set are touched under one lock.
    lock = threading.Lock()
    # Rows whose ``nsfw`` EraX may still change: while the NudeNet pass runs,
    # the ones it has not released. See :func:`visible`.
    undecided: set[str] = set()

    def visible(row: ImageResult) -> ImageResult:
        """*row* as a client may see it. A viewer lifts a blur on a clean score,
        so an undecided one goes out as no score, which keeps the frame held."""
        return row.model_copy(update={"nsfw": None}) if row.rel_path in undecided else row

    def snapshot() -> ScanSummary:
        rows = ordered()
        nsfw_ran, erax_ran, guard_ran = ran["nsfw"], ran["erax"], ran["guard"]
        rejected = [r for r in rows if not r.passed]
        passed = [r for r in rows if r.passed]
        duplicates = [r for r in passed if r.is_duplicate]
        return ScanSummary(
            scan_id=scan_id,
            folder=folder,
            target_profile=profile,
            config=cfg,
            faces_config=faces_cfg,
            scenes_config=scene_cfg,
            garments_config=garment_cfg,
            embeddings_config=embed_cfg,
            nsfw_config=NsfwConfig(enabled=nsfw_ran),
            erax_config=EraxConfig(enabled=erax_ran),
            guard_config=guard_cfg.model_copy(
                update={
                    "enabled": guard_ran,
                    "thinking": guard_mode if guard_ran else None,
                    "fell_back": ran["guard_fell_back"] if guard_ran else None,
                }
            ),
            prefilter_config=prefilter_cfg,
            crop_config=crop_cfg,
            pose_config=PoseConfig(enabled=ran["pose"]),
            pose=pose_found["summary"],
            total=total,
            passed=len(passed),
            rejected=len(rejected),
            duplicates=len(duplicates),
            similar_clusters=0,
            reject_reasons=_tally_reasons(rejected),
            face_clusters=face_clusters,
            set_age=set_age["age"],
            set_age_skipped=set_age["skipped"],
            reference_skipped=set_age["reference_skipped"],
            likeness_source=likeness["source"],
            likeness_skipped=likeness["skipped"],
            results=[visible(r) for r in rows],
            returned=len(rows),
        )

    # Rows whose under-18 exposure a saved snapshot holds, each with whether the server's own
    # rule blocked it there: /thumb and /image block from the saved scans alone.
    blocked_on_disk: set[tuple[str, bool]] = set()

    def maybe_save(*, force: bool = False) -> bool:
        """Save a snapshot unless one landed in the last 2 s; whether one landed now."""
        nonlocal saved_at
        if save is None:
            return False
        now = time.monotonic()
        if not force and saved_at and now - saved_at < 2:
            return False
        summary = snapshot()
        # Marked only once it lands: until a save does, the next chunk tries again first.
        try:
            save(summary)
        except Exception as exc:
            saved_at = 0.0
            logger.warning("scan_snapshot_save_failed", scan_id=scan_id, error=str(exc))
            return False
        saved_at = now
        return True

    def finish(check: str) -> None:
        with lock:
            completed.add(check)

    def deliver(
        phase: str,
        done: int,
        phase_total: int,
        batch: list[ImageResult],
        *,
        finished: str | None = None,
        force: bool = False,
    ) -> None:
        """Save a snapshot and hand *batch* to the chunk sink. *finished* names
        a check this batch completes, marked before the payload is built so the
        chunk that carries the last result no longer lists it as pending."""
        check_cancelled()
        with lock:
            if finished is not None:
                completed.add(finished)
            if not batch and not face_clusters:
                return
            phase_done = phase_total > 0 and done >= phase_total
            payload: dict[str, Any] = {
                "scan_id": scan_id,
                "folder": folder,
                "phase": phase,
                "done": done,
                "total": phase_total,
                "pending_checks": pending(),
                "results": [visible(row).model_dump(mode="json") for row in batch],
                # Even when empty: the prefilter can empty the list, and a client must hear that.
                "face_clusters": [cluster.model_dump(mode="json") for cluster in face_clusters],
            }
            # A viewer asks for thumbnails as soon as it has a row, and /thumb
            # resolves the scan from the store: it must know the scan by then. It
            # must know an under-18 exposure (or failed nudity check) too, so a new one
            # is saved at once. Read after the payload, which can then hold no exposure this misses, and by
            # the wider rule. The server's own may be ``overlap``, which can come to
            # block a row later than ``frame`` does: that counts as new as well.
            exposed = {
                (row.rel_path, minor_withheld(visible(row))) for row in batch if minor_withheld(visible(row), "frame")
            }
            if maybe_save(force=force or phase_done or not exposed <= blocked_on_disk):
                blocked_on_disk.update(exposed)
            elif save is not None and (unsaved := {rel for rel, _ in exposed - blocked_on_disk}):
                # The save failed, so the server would still serve these.
                payload["results"] = [
                    _held_row(row).model_dump(mode="json") if row.rel_path in unsaved else sent
                    for row, sent in zip(batch, payload["results"], strict=True)
                ]
            _emit_chunk(chunk, payload)

    # Phase 1: per-image scoring. Batches land in the grid while later phases run.
    emit("scoring", 0, total)
    done = 0
    batch: list[ImageResult] = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
        futures = {pool.submit(_score_image, rel, abs_path, data, profile, cfg): rel for rel, abs_path, data in items}
        try:
            for fut in as_completed(futures):
                row = fut.result()
                row.watermarks = crop.watermarks.get(row.rel_path)
                if (box := crop.applied.get(row.rel_path)) is not None:
                    row.crop = box
                    row.crop_source = crop.sources.get(row.rel_path)
                elif (why := crop.errors.get(row.rel_path)) is not None:
                    # Never scanned (or exported) as if the watermark were gone.
                    row.passed = False
                    row.reject_reason = f"{crops_mod.PREFIX}{why}"
                results_by_rel[row.rel_path] = row
                done += 1
                batch.append(row)
                # Throttle: every 5 images (and the final one) is plenty for a bar.
                if done == total or done % 5 == 0:
                    emit("scoring", done, total)
                if done == total or len(batch) >= CHUNK_SIZE:
                    deliver("scoring", done, total, batch)
                    batch = []
        except BaseException:
            # Leaving the pool waits for queued work; a stopped scan should not.
            for other in futures:
                other.cancel()
            raise

    check_cancelled()

    results = ordered()

    # Face boxes, MiVOLO age, and FairFace race, on this process's CPU, and
    # NudeNet, on its own server, run side by side: a viewer needs both the age
    # and the exposed score before it can lift a blur, and neither waits on the
    # other. Each delivers its own chunks under the lock. Identities are
    # clustered after the other checks so an under-18 age is visible before
    # that work finishes.
    # Set when the NudeNet pass dies, so face detection stops at its next image
    # rather than running a failed scan to the end.
    faces_stop = threading.Event()

    def faces_check_stopped() -> None:
        if faces_stop.is_set():
            raise ScanCancelled("the NudeNet pass stopped")
        check_cancelled()

    def run_faces() -> Any:
        from argus_curator import faces as faces_mod

        face_batch: list[ImageResult] = []

        def faces_progress(done: int, phase_total: int) -> None:
            faces_check_stopped()
            if progress:
                emit("faces", done, phase_total)

        def on_face(row: ImageResult, phase_done: int, phase_total: int) -> None:
            faces_check_stopped()
            finalize_score(row, profile, cfg, faces_known=True)
            face_batch.append(row)
            last = phase_done == phase_total
            if last or len(face_batch) >= CHUNK_SIZE:
                deliver("faces", phase_done, phase_total, face_batch, finished="faces" if last else None)
                face_batch.clear()

        try:
            return faces_mod.detect_faces(
                results,
                items,
                faces_cfg,
                progress=faces_progress,
                on_done=on_face,
            )
        finally:
            # No passing image means no on_done call; the check is still over.
            finish("faces")

    # NudeNet is opt-out: on whenever a NudeNet server is configured, unless
    # this scan says otherwise. The summary records whether it actually ran.
    def run_nsfw() -> None:
        nsfw_batch: list[ImageResult] = []
        fill_in = erax_mod.resolve_enabled(nsfw_cfg)
        # NudeNet and EraX run side by side. A row goes out once it is
        # decided: straight from NudeNet when it scored the image as exposed
        # (or EraX is off), else once EraX has answered and filled it too, so
        # the first chunk carrying a row already has the score a viewer
        # unblurs on.
        with_data = {rel for rel, _abs, data in items if data is not None}
        # A rejected frame has no age, so it stops here: see selection.hard_exclusion.
        checkable = [r for r in results if r.passed]
        sendable = {r.rel_path for r in checkable if r.rel_path in with_data}
        if fill_in:
            undecided.update(sendable)
        nudenet_done: set[str] = set()
        erax_done: set[str] = set()
        sent: set[str] = set()
        decide = threading.Lock()
        # Set when the NudeNet pass dies, so EraX stops at its next image.
        abort = threading.Event()

        def erax_check_stopped() -> None:
            if abort.is_set():
                raise ScanCancelled("the NudeNet pass stopped")
            check_cancelled()

        def release(row: ImageResult) -> None:
            # Under *decide*: each row once, and chunks in order.
            if row.rel_path in sent:
                return
            sent.add(row.rel_path)
            undecided.discard(row.rel_path)
            nsfw_batch.append(row)
            sent_n, sent_total = len(sent), len(sendable)
            last = sent_n == sent_total
            if last:
                ran["nsfw"] = True
            if last or len(nsfw_batch) >= CHUNK_SIZE:
                deliver("nsfw", sent_n, sent_total, nsfw_batch, finished="nsfw" if last else None)
                nsfw_batch.clear()

        def on_nudenet(row: ImageResult, _done: int, _total: int) -> None:
            check_cancelled()
            with decide:
                # Set now, while the row still passes: a prefilter may drop it later.
                row.nudenet_failed = row.nsfw is None
                nudenet_done.add(row.rel_path)
                if not fill_in or not erax_mod.needs_fill(row):
                    release(row)
                elif row.rel_path in erax_done:
                    erax_mod.fill_one(row)
                    release(row)
                if fill_in and nsfw_batch and len(nudenet_done) == len(sendable):
                    # NudeNet is through: what is decided goes out now, not
                    # with whichever EraX answer fills the chunk.
                    deliver("nsfw", len(sent), len(sendable), nsfw_batch)
                    nsfw_batch.clear()

        def on_erax(row: ImageResult, _done: int, _total: int) -> None:
            erax_check_stopped()
            with decide:
                erax_done.add(row.rel_path)
                if row.rel_path in nudenet_done:
                    erax_mod.fill_one(row)
                    release(row)

        def erax_progress(phase_done: int, phase_total: int) -> None:
            erax_check_stopped()
            _emit(progress, "erax", phase_done, phase_total, pending())

        def run_erax() -> bool:
            return erax_mod.check_images(
                checkable,
                items,
                progress=erax_progress,
                on_done=on_erax,
            )

        try:
            if fill_in:
                # A malformed EraX URL fails here, before any image is sent.
                erax_mod.client()
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="erax") as side:
                erax_future = side.submit(run_erax) if fill_in else None
                try:
                    ran_nudenet = nsfw_mod.check_images(
                        checkable,
                        items,
                        nsfw_cfg,
                        progress=(lambda phase_done, phase_total: emit("nsfw", phase_done, phase_total))
                        if progress
                        else None,
                        on_done=on_nudenet,
                    )
                except BaseException:
                    # Stop EraX and wait it out; NudeNet's error is the one to raise.
                    abort.set()
                    if erax_future is not None:
                        with contextlib.suppress(BaseException):
                            erax_future.result()
                    raise
                # EraX's own error (a stop, a broken server config) surfaces here.
                erax_ran = erax_future.result() if erax_future is not None else False
            ran["erax"] = erax_ran
            if ran_nudenet and fill_in:
                # Rows whose EraX check failed (or was never sent) go out as NudeNet left them.
                with decide:
                    for row in results:
                        if row.rel_path in nudenet_done:
                            release(row)
            ran["nsfw"] = ran_nudenet
            # Only here: when the pass dies, its rows stay undecided, so whatever
            # the faces thread ships before faces_stop reaches it stays held.
            undecided.clear()
        finally:
            # Over whether it ran or not: a client must not wait for a result that will not come.
            finish("nsfw")

    detected_faces = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="faces") as side:
        faces_future = side.submit(run_faces) if faces_cfg.enabled else None
        try:
            run_nsfw()
        except BaseException:
            # Stop face detection and wait it out; NudeNet's error is the one to raise.
            faces_stop.set()
            if faces_future is not None:
                with contextlib.suppress(BaseException):
                    faces_future.result()
            raise
        if faces_future is not None:
            detected_faces = faces_future.result()

    # NudeNet boxes onto people (else faces), now both lists are in.
    from argus_curator import bodies as bodies_mod

    bodies_mod.associate_nsfw(results)

    # Identities, as soon as the faces are in: the clustering is quick and
    # local, and the set age read off the dominant identity is part of the
    # context SingGuard gets for a frame with no face, so it comes before
    # the guard pass. The ages themselves went out with the faces chunks.
    check_cancelled()
    if detected_faces is not None:
        from argus_curator import faces as faces_mod

        emit("identities", 0, total)
        face_clusters = faces_mod.cluster_identities(results, detected_faces, faces_cfg)
        set_age["reference_skipped"] = faces_mod.measure_reference(results, detected_faces, faces_cfg, items)
        if set_age["reference_skipped"]:
            logger.warning("reference_skipped", reason=set_age["reference_skipped"])
        if faces_cfg.set_age:
            set_age["age"], set_age["skipped"] = faces_mod.infer_set_age(results, faces_cfg)
            logger.info("set_age", years=set_age["age"].years if set_age["age"] else None, skipped=set_age["skipped"])
        emit("identities", total, total)
        deliver("identities", total, total, results, force=True)

    # Prefilter (opt-in): drop what the caller has no use for before the
    # heavy phases, SingGuard above all. Read after identities, so a frame
    # with no face counts the set's age. A dropped image stays in the results
    # as a reject; scenes, garments and SingGuard pass it by. It stops counting
    # toward its identity, though the set age above was read with it.
    dropped = prefilter_mod.apply(results, prefilter_cfg)
    if dropped:
        logger.info("prefilter", dropped=len(dropped))
        face_clusters = recount_identities(face_clusters, results)
        deliver("prefilter", total, total, dropped, force=True)

    # Places365 scene tags (optional): whole-image, independent of faces.
    if scene_cfg.enabled:
        from argus_curator import scenes as scenes_mod

        scenes_mod.tag_images(
            results,
            items,
            scene_cfg,
            progress=(lambda done, phase_total: emit("scenes", done, phase_total)) if progress else None,
        )
        deliver("scenes", total, total, results, force=True)

    # Fashionpedia garments (optional): whole-image, independent of faces.
    if garment_cfg.enabled:
        from argus_curator import garments as garments_mod

        garments_mod.detect_images(
            results,
            items,
            garment_cfg,
            progress=(lambda done, phase_total: emit("garments", done, phase_total)) if progress else None,
        )
        deliver("garments", total, total, results, force=True)

    # Semantic embeddings (optional): whole-image, for selection only. Nothing
    # lands on the rows: the vectors go on the final summary's in-memory
    # ``embeddings`` and are never saved (#188).
    vectors: dict[str, Any] = {}
    if embed_cfg.enabled:
        from argus_curator import embeddings as embeddings_mod

        vectors = embeddings_mod.embed_images(
            results,
            items,
            embed_cfg,
            progress=(lambda done, phase_total: emit("embeddings", done, phase_total)) if progress else None,
            also=embed_cfg.reference_paths,
        )
        # Each passing image's distance to the subject (#191): plain floats on
        # the rows. A rejected reference image was embedded for this only, so
        # its vector goes now; the passing ones stay in memory for selection.
        likeness["source"], likeness["skipped"] = embeddings_mod.measure_likeness(results, vectors, embed_cfg)
        if likeness["skipped"]:
            logger.warning("likeness_skipped", reason=likeness["skipped"])
        passed_rels = {r.rel_path for r in results if r.passed}
        vectors = {rel: v for rel, v in vectors.items() if rel in passed_rels}

    # Zero-shot profile fit and junk scores (opt-in, #197) from those vectors:
    # plain floats on the rows, then the scores are redone with them. The
    # junk prefilter (opt-in) drops here, so SingGuard passes those by.
    if zeroshot_mod.score_images(results, vectors, profile, cfg, junk_check=junk_wanted):
        for row in results:
            if row.zero_shot is not None:
                # Face detection ran on a row exactly when its breakdown carries a face penalty.
                finalize_score(row, profile, cfg, faces_known="face_penalty" in row.score_breakdown)
        # Only the junk rule: the others ran after identities.
        junk_dropped = prefilter_mod.apply(results, PrefilterConfig(drop_junk=True)) if prefilter_cfg.drop_junk else []
        if junk_dropped:
            logger.info("prefilter", dropped=len(junk_dropped), rule="junk")
            face_clusters = recount_identities(face_clusters, results)
            # A reject holds no vector, as above.
            vectors = {rel: v for rel, v in vectors.items() if rel not in {r.rel_path for r in junk_dropped}}
        deliver("zero_shot", total, total, results, force=True)

    # Body pose (opt-out, like NudeNet) on argus-puppet: after the faces, so
    # the primary face goes as the hint, and before SingGuard, the slow pass.
    # Labels and the scan-level cluster land on the rows; a failure leaves None
    # and never stops the scan.
    if pose_wanted:
        pose_found["summary"] = bodypose_mod.pose_images(
            [r for r in results if r.passed],
            items,
            progress=(lambda done, phase_total: emit("pose", done, phase_total)) if progress else None,
        )
        ran["pose"] = True
        deliver("pose", total, total, results, force=True)

    # SingGuard (opt-out), the same way as NudeNet. The slow GPU pass goes last
    # among the checks: its verdict can put a blur back, never lift one.
    guard_batch: list[ImageResult] = []

    def on_guard(row: ImageResult, phase_done: int, phase_total: int) -> None:
        check_cancelled()
        guard_batch.append(row)
        last = phase_done == phase_total
        if last:
            ran["guard"] = True
        if last or len(guard_batch) >= CHUNK_SIZE:
            deliver("guard", phase_done, phase_total, guard_batch, finished="guard" if last else None)
            guard_batch.clear()

    try:
        # A rejected image is not judged, a prefilter drop included.
        ran["guard"] = guard_mod.check_images(
            [r for r in results if r.passed],
            items,
            guard_cfg,
            progress=(lambda phase_done, phase_total: emit("guard", phase_done, phase_total)) if progress else None,
            on_done=on_guard,
            on_fall_back=lambda: ran.__setitem__("guard_fell_back", True),
        )
    finally:
        finish("guard")

    check_cancelled()
    # A file that changed under the scan has checks missing: never keep it.
    if changed := _reject_changed(results, items):
        logger.warning("scan_sources_changed", count=len(changed))
        face_clusters = recount_identities(face_clusters, results)
        vectors = {rel: v for rel, v in vectors.items() if rel not in changed}
        deliver("clustering", 0, total, results, force=True)
    emit("clustering", 0, total)
    _mark_duplicates(results, cfg, vectors)
    multi = _assign_clusters(results)
    emit("clustering", total, total)

    summary = snapshot()
    summary.similar_clusters = multi
    summary.embeddings.update(vectors)
    return summary


def scan_folder(
    folder: str | Path,
    profile: TargetProfile | None = None,
    cfg: ScanConfig | None = None,
    faces_cfg: FaceConfig | None = None,
    *,
    scene_cfg: SceneConfig | None = None,
    garment_cfg: GarmentConfig | None = None,
    embed_cfg: EmbeddingConfig | None = None,
    nsfw_cfg: NsfwConfig | None = None,
    guard_cfg: GuardConfig | None = None,
    prefilter_cfg: PrefilterConfig | None = None,
    crop_cfg: CropConfig | None = None,
    pose_cfg: PoseConfig | None = None,
    consent_cfg: ConsentConfig | None = None,
    scan_id: str | None = None,
    progress: ProgressFn | None = None,
    chunk: ChunkFn | None = None,
    save: SaveFn | None = None,
    cancelled: CancelFn | None = None,
) -> ScanSummary:
    """Recursively scan all supported images under *folder*.

    Pass *progress* to receive ``{phase, done, total}`` updates (used by the
    SSE endpoint to stream live scan progress to the browser). Pass *chunk*
    to receive image batches as each phase produces them, and *cancelled* to
    be able to stop the scan (see :func:`scan_items`).

    With *consent_cfg* naming a record (see :mod:`argus_curator.consent`) the
    record is read and checked first, its reference images become the
    identity reference, and every image is bound to it once the scan is done:
    ``ScanSummary.consent`` and each ``ImageResult.consent``. Raises
    ``ValueError`` when *faces_cfg* names a reference of its own as well.
    """
    # A cortex profile from a library caller converts; a speech one is refused here,
    # before scoring, which has no meaning for it.
    profile = TargetProfile.model_validate(profile) if profile is not None else TargetProfile()
    cfg = cfg or ScanConfig()
    faces_cfg = faces_cfg or FaceConfig()
    consent_cfg = consent_cfg or ConsentConfig()
    if consent_cfg.record is not None:
        from argus_curator import consent as consent_mod

        faces_cfg = consent_mod.faces_for_consent(faces_cfg)

    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    _emit(progress, "collecting", 0, 0)
    items = _collect_files(root)
    logger.info("scan_folder_start", folder=str(root), count=len(items))
    if not items:
        logger.warning("scan_folder_empty", folder=str(root))
    _emit(progress, "collecting", len(items), len(items))

    prepared = None
    if consent_cfg.record is not None:
        prepared = consent_mod.prepare(root, consent_cfg, items, faces_cfg)
        logger.info("consent_checked", eligible=prepared.check.eligible, reason=prepared.check.reason)
        if prepared.embedding is not None:
            faces_cfg = faces_cfg.model_copy(update={"reference_embedding": prepared.embedding})

    summary = scan_items(
        items,
        profile,
        cfg,
        faces_cfg,
        scene_cfg=scene_cfg,
        garment_cfg=garment_cfg,
        embed_cfg=embed_cfg,
        nsfw_cfg=nsfw_cfg,
        guard_cfg=guard_cfg,
        prefilter_cfg=prefilter_cfg,
        crop_cfg=crop_cfg,
        pose_cfg=pose_cfg,
        folder=str(root.resolve()),
        scan_id=scan_id,
        progress=progress,
        chunk=chunk,
        save=save,
        cancelled=cancelled,
    )
    if prepared is not None:
        consent_mod.bind(summary, prepared)
    return summary
