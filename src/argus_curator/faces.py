"""InsightFace detect + embed + cluster — the identity-aware differentiator (M2).

Uses InsightFace ``buffalo_l`` (RetinaFace detection + ArcFace embeddings) — the
same model family Immich uses, CPU-capable and GPU-accelerated via
``onnxruntime-gpu``. Every detected face is embedded; embeddings are clustered
across the whole dataset into stable ``face_<n>`` identities so the UI can
"show only identity X", "single-face only", or "drop unknown faces".

All heavy imports are deferred and guarded: ``import argus_curator.faces`` is
always safe; the InsightFace stack is only required when face detection is
actually enabled (``pip install argus-curator[faces]`` or ``[gpu]``).
"""

from __future__ import annotations

import io
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog

from argus_curator.attributes import RawAttributes, from_readings, pool, to_attributes, to_readings
from argus_curator.imagedata import ImageData, SourceChanged, load
from argus_curator.models import (
    FaceCluster,
    FaceConfig,
    FaceDetection,
    FaceLandmarks,
    FaceReadings,
    ImageResult,
    PersonDetection,
    ScanSummary,
    SetAge,
)
from argus_curator.runtime import gpu_lease, providers, session_providers
from argus_curator.sharpness import sharpness

logger = structlog.get_logger()

_APP_CACHE: dict[str, object] = {}
# The InsightFace models curator reads: boxes and keypoints, identity embeddings,
# and the 3D-68 landmarks behind head pose. A pack's gender/age model (MiVOLO
# replaces it) and its 2D-106 landmarks are never loaded.
FACE_MODULES = ("detection", "recognition", "landmark_3d_68")
# InsightFace's own default model root; packs are fetched there before FaceAnalysis reads them.
INSIGHTFACE_ROOT = "~/.insightface"
# A scan thread and POST /faces can ask for the same app at once; build it once.
_APP_LOCK = threading.Lock()
# FaceAnalysis.get is not thread-safe (bbox/result mix-ups under concurrent
# callers). A scan's faces phase and POST /faces share the cached app, so every
# get() is serialized. onnxruntime session.run (MiVOLO, FairFace) is fine.
_INFER_LOCK = threading.Lock()


class FacesUnavailable(RuntimeError):
    """Raised when face detection is requested but optional deps are missing."""


def faces_available() -> bool:
    """True when the InsightFace stack is importable."""
    try:
        import insightface  # noqa: F401

        return True
    except Exception:
        return False


def _get_app(cfg: FaceConfig, *, lease_wait_s: float | None = None):
    """Build (and cache) an InsightFace ``FaceAnalysis`` app for the model."""
    key = f"{cfg.model}:{cfg.device}"
    if key in _APP_CACHE:
        return _APP_CACHE[key]
    with _APP_LOCK:
        if key not in _APP_CACHE:
            _APP_CACHE[key] = _build_app(cfg, lease_wait_s=lease_wait_s)
        return _APP_CACHE[key]


def _build_app(cfg: FaceConfig, *, lease_wait_s: float | None = None):
    try:
        from insightface.app import FaceAnalysis
        from insightface.utils import ensure_available
    except Exception as exc:  # pragma: no cover - exercised only without deps
        raise FacesUnavailable("Face detection requires: pip install argus-curator[faces]  (or [gpu])") from exc

    provs = providers(cfg.device)
    # FaceAnalysis() builds every onnxruntime session (on CUDA, the context and
    # the weights); prepare() only sets sizes. So the app is built under the GPU
    # lease, and only the pack download, fetched first, stays off it so a cold
    # start does not block lens. FaceAnalysis finds the pack already there.
    if not Path(cfg.model).expanduser().is_dir():
        ensure_available("models", cfg.model, root=INSIGHTFACE_ROOT)
    ctx_id = 0 if "CUDAExecutionProvider" in provs else -1
    with gpu_lease(cfg.device, "faces", "load", wait_s=lease_wait_s):
        app = FaceAnalysis(
            name=cfg.model,
            root=INSIGHTFACE_ROOT,
            providers=session_providers(provs),
            allowed_modules=list(FACE_MODULES),
        )
        app.prepare(ctx_id=ctx_id, det_size=(640, 640))
    return app


def _to_bgr(data: bytes) -> np.ndarray | None:
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(data)).convert("RGB")
        arr = np.array(img)
        return arr[:, :, ::-1].copy()  # RGB -> BGR for InsightFace/cv2
    except Exception:
        return None


def classify_pose(yaw: float | None, cfg: FaceConfig) -> str | None:
    """Bucket a head yaw (degrees) into frontal / three_quarter / profile.

    Uses absolute yaw so left and right map to the same bucket; the signed
    ``yaw`` is stored alongside if you need to distinguish direction.
    """
    if yaw is None:
        return None
    ay = abs(yaw)
    if ay <= cfg.frontal_max_yaw:
        return "frontal"
    if ay <= cfg.profile_min_yaw:
        return "three_quarter"
    return "profile"


def _extract_pose(face: object) -> tuple[float | None, float | None, float | None]:
    """Return ``(yaw, pitch, roll)`` in degrees from an InsightFace face, if present.

    ``buffalo_l`` ships the 3D-68 landmark model, which populates
    ``face.pose = [pitch, yaw, roll]``. Older packs may omit it.
    """
    pose_arr = getattr(face, "pose", None)
    if pose_arr is None:
        return None, None, None
    try:
        pitch = float(pose_arr[0])
        yaw = float(pose_arr[1])
    except (TypeError, ValueError, IndexError):
        return None, None, None
    try:
        roll: float | None = float(pose_arr[2])
    except (TypeError, ValueError, IndexError):
        roll = None
    return yaw, pitch, roll


# iBUG 68-point indices: each eye's six points (outer corner first) and the
# inner lip (left corner, three top points, right corner, three bottom points).
_RIGHT_EYE = (36, 37, 38, 39, 40, 41)
_LEFT_EYE = (42, 43, 44, 45, 46, 47)


def _eye_aspect(pts: np.ndarray, idx: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    width = float(np.linalg.norm(p1 - p4))
    if width <= 1e-6:
        return 0.0
    return (float(np.linalg.norm(p2 - p6)) + float(np.linalg.norm(p3 - p5))) / (2.0 * width)


def eye_mouth_openness(landmarks_68: object) -> tuple[float | None, float | None]:
    """``(eye_open, mouth_open)`` from InsightFace's ``landmark_3d_68``, or ``(None, None)``.

    ``eye_open`` is the eye aspect ratio averaged over both eyes; ``mouth_open``
    the mean inner-lip gap (points 61-67, 62-66, 63-65) over the inner mouth
    width (60-64). Read in the image plane (x, y); z is ignored.
    """
    try:
        pts = np.asarray(landmarks_68, dtype=np.float32)[:, :2]
    except (TypeError, ValueError, IndexError):
        return None, None
    if pts.shape != (68, 2):
        return None, None
    eye = (_eye_aspect(pts, _RIGHT_EYE) + _eye_aspect(pts, _LEFT_EYE)) / 2.0
    width = float(np.linalg.norm(pts[60] - pts[64]))
    gap = sum(float(np.linalg.norm(pts[a] - pts[b])) for a, b in ((61, 67), (62, 66), (63, 65))) / 3.0
    mouth = gap / width if width > 1e-6 else 0.0
    return round(eye, 4), round(mouth, 4)


def face_sharpness(image: object, bbox_xywh: list[float]) -> float | None:
    """Laplacian variance (:func:`~argus_curator.sharpness.sharpness`) over the face box alone."""
    x, y, w, h = bbox_xywh
    iw, ih = image.size  # type: ignore[attr-defined]
    box = (max(0, int(x)), max(0, int(y)), min(iw, int(x + w)), min(ih, int(y + h)))
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return None
    return round(sharpness(image.crop(box)), 2)  # type: ignore[attr-defined]


def _points(arr: object, dims: int) -> list[list[float]] | None:
    """A landmark array as rounded ``[[x, y(, z)], ...]``, or None."""
    if arr is None:
        return None
    try:
        a = np.asarray(arr, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if a.ndim != 2 or a.shape[1] < dims:
        return None
    return [[round(float(v), 2) for v in row[:dims]] for row in a]


def _centrality(bbox_xywh: list[float], w: int, h: int) -> float:
    """How central a face is (1 = dead centre) — used to pick the primary face."""
    if w <= 0 or h <= 0:
        return 0.0
    cx = bbox_xywh[0] + bbox_xywh[2] / 2.0
    cy = bbox_xywh[1] + bbox_xywh[3] / 2.0
    dx = abs(cx - w / 2.0) / (w / 2.0)
    dy = abs(cy - h / 2.0) / (h / 2.0)
    return max(0.0, 1.0 - (dx + dy) / 2.0)


def _cluster_embeddings(embeddings: np.ndarray, eps: float) -> list[int]:
    """Cluster L2-normalised embeddings by cosine distance.

    Prefers scikit-learn's agglomerative clustering; falls back to a
    deterministic greedy assignment when sklearn is unavailable.
    """
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]

    try:
        from sklearn.cluster import AgglomerativeClustering

        model = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=eps,
        )
        return model.fit_predict(embeddings).tolist()
    except Exception:
        # Greedy cosine clustering: assign each face to the first centroid within eps.
        labels = [-1] * n
        centroids: list[np.ndarray] = []
        for i in range(n):
            v = embeddings[i]
            best_lbl, best_dist = -1, eps
            for lbl, c in enumerate(centroids):
                dist = 1.0 - float(np.dot(v, c))
                if dist < best_dist:
                    best_dist, best_lbl = dist, lbl
            if best_lbl == -1:
                centroids.append(v.copy())
                labels[i] = len(centroids) - 1
            else:
                labels[i] = best_lbl
        return labels


def _attribute_sessions(cfg: FaceConfig) -> tuple[object | None, object | None]:
    """``(fairface, mivolo)`` onnxruntime sessions for the enabled models."""
    provs = providers(cfg.device)
    ff = mv = None
    if cfg.fairface:
        from argus_curator import fairface

        ff = fairface.get_session(provs)
    if cfg.mivolo:
        from argus_curator import mivolo

        mv = mivolo.get_session(provs)
    return ff, mv


def _body_detector(cfg: FaceConfig) -> object | None:
    """The person detector when ``cfg.mivolo_body`` asks for body crops, else ``None``."""
    if not cfg.mivolo_body:
        return None
    from argus_curator import bodies

    return bodies.get_detector(cfg)


def _face_attributes(
    sessions: tuple[object | None, object | None],
    image: object,
    kps_by_face: list[np.ndarray | None],
    bboxes: list[list[float]],
    rel: str,
    *,
    body_crops: list[object] | None = None,
) -> list[RawAttributes]:
    """Raw model outputs per face of one image; a model that fails is skipped.

    *body_crops*, one per face, are the masked bodies from :mod:`bodies`; a
    ``None`` crop (or *body_crops* itself ``None``) runs that face face-only.
    """
    raws = [RawAttributes() for _ in bboxes]
    ff_session, mv_session = sessions
    if (ff_session is None and mv_session is None) or not bboxes:
        return raws
    if ff_session is not None:
        from argus_curator import fairface

        # FairFace aligns on the 5 keypoints; a face without them is skipped.
        idx = [i for i, kps in enumerate(kps_by_face) if kps is not None]
        try:
            probs = fairface.predict(ff_session, image, [kps_by_face[i] for i in idx])
            for i, row in zip(idx, probs, strict=True):
                raws[i].fairface = row
        except Exception as exc:
            logger.warning("fairface_failed", rel_path=rel, error=str(exc))
    if mv_session is not None:
        from argus_curator import mivolo

        try:
            preds = mivolo.predict(mv_session, image, bboxes, body_crops)
            for i, (raw, pred) in enumerate(zip(raws, preds, strict=True)):
                if pred is not None:
                    raw.mivolo_gender, raw.mivolo_age = pred
                    raw.mivolo_body = body_crops is not None and body_crops[i] is not None
        except Exception as exc:
            logger.warning("mivolo_failed", rel_path=rel, error=str(exc))
    return raws


class _PeopleCheckFailed(RuntimeError):
    """The person detector, matching or cropping failed; the faces run face-only."""


def _record_people(
    body_detector: object,
    bgr: np.ndarray,
    image: object,
    face_bboxes: list[list[float]],
    cfg: FaceConfig,
    rel: str,
) -> tuple[list[PersonDetection], list[object] | None, object]:
    """Detect people, match them to *face_bboxes*, return people, per-face crops, and xyxy boxes.

    Raises :class:`_PeopleCheckFailed` when any step fails, so the caller records
    ``people_check = "detection_failed"`` rather than an empty list that reads as none found.
    """
    from argus_curator import bodies

    # Matching and cropping fail like detection does: the faces run face-only.
    try:
        boxes, scores = bodies.detect(body_detector, bgr, cfg.body_min_score)
        matched = bodies.assign(boxes, face_bboxes, cfg.body_face_match)
        crops = [
            (
                None
                if body is None
                else bodies.body_crop(image, boxes, body, face_bboxes, cfg.body_min_size, cfg.body_min_visible)
            )
            for body in matched
        ]
        people = bodies.to_people(boxes, scores, matched)
    except Exception as exc:
        logger.warning("body_detect_failed", rel_path=rel, error=str(exc))
        raise _PeopleCheckFailed(str(exc)) from exc
    return people, crops, boxes


def _link_people(
    r: ImageResult,
    mv_session: object | None,
    image: object,
    boxes_xyxy: object,
    cfg: FaceConfig,
    rel: str,
) -> None:
    """Copy face ages onto matched people; MiVOLO body-only ages onto the rest."""
    from argus_curator import bodies

    for i, person in enumerate(r.people):
        if person.face_index is None:
            continue
        face = r.faces[person.face_index]
        face.person_index = i
        attrs = face.attributes
        if attrs is not None:
            person.age_years = attrs.age_years
            person.age_source = attrs.age_source
            person.age_body = attrs.age_body
    if mv_session is None or boxes_xyxy is None:
        return
    from argus_curator import mivolo

    face_bboxes = [f.bbox for f in r.faces]
    try:
        unmatched: list[tuple[int, object]] = []
        for i, person in enumerate(r.people):
            if person.face_index is not None:
                continue
            crop = bodies.body_crop(image, boxes_xyxy, i, face_bboxes, cfg.body_min_size, cfg.body_min_visible)
            if crop is not None:
                unmatched.append((i, crop))
        if not unmatched:
            return
        preds = mivolo.predict_bodies(mv_session, [crop for _, crop in unmatched])
    except Exception as exc:
        logger.warning("mivolo_body_only_failed", rel_path=rel, error=str(exc))
        r.people_check, r.people_error = "body_ages_failed", str(exc)[:300]
        return
    for (i, _crop), pred in zip(unmatched, preds, strict=True):
        _gender, years = pred
        r.people[i].age_years = round(years, 1)
        r.people[i].age_source = "mivolo"
        r.people[i].age_body = True


@dataclass
class DetectedFaces:
    """Face embeddings held until identity clustering. Not written into the scan."""

    embeddings: list[np.ndarray]
    # (rel_path, face_index_within_image, bbox_xywh, det_score, centrality, area)
    meta: list[tuple[str, int, list[float], float, float, float]]
    raws: list[RawAttributes]


def _assign_primary(result: ImageResult) -> None:
    """Largest, most central face becomes the primary. A cluster id is copied when it exists."""
    if not result.faces:
        return
    primary_i = max(
        range(len(result.faces)),
        key=lambda i: (result.faces[i].bbox[2] * result.faces[i].bbox[3]) * (0.5 + 0.5 * result.faces[i].det_score),
    )
    for i, face in enumerate(result.faces):
        face.primary = i == primary_i
    primary = result.faces[primary_i]
    result.primary_face_cluster = primary.cluster_id
    result.primary_face_pose = primary.pose
    result.primary_face_yaw = primary.yaw
    result.primary_face_pitch = primary.pitch
    result.primary_face_roll = primary.roll
    result.primary_face_attributes = primary.attributes


def detect_faces(
    results: list[ImageResult],
    items: list[tuple[str, str, ImageData]],
    cfg: FaceConfig,
    progress: Callable[[int, int], None] | None = None,
    on_done: Callable[[ImageResult, int, int], None] | None = None,
    strict: bool = False,
    lease_wait_s: float | None = None,
) -> DetectedFaces:
    """Detect faces and run MiVOLO and FairFace. Identity clustering is separate.

    ``on_done(image, done, total)`` fires once each passing image has its faces,
    so a caller can show ages and race before the rest of the scan. ``total`` is
    the number of passing images.

    A scan logs and skips an image the detector cannot read. With *strict* that
    raises instead, so a single-image caller (``POST /faces``) cannot mistake a
    failed detection for "no faces".

    On CUDA each image runs under the host's GPU lease (:func:`runtime.gpu_lease`),
    taken per image so another argus process can use the card between them.
    *lease_wait_s* caps each wait. A lease that times out raises
    :class:`~argus_cortex.gpu.GpuLeaseTimeout`, failing the call rather than
    reading as an image with no faces.
    """
    empty = DetectedFaces([], [], [])
    if not cfg.enabled:
        return empty

    app = _get_app(cfg, lease_wait_s=lease_wait_s)
    with gpu_lease(cfg.device, "faces", "load", wait_s=lease_wait_s):
        sessions = _attribute_sessions(cfg)
        body_detector = _body_detector(cfg)
    data_by_rel = {rel: data for rel, _abs, data in items}
    result_by_rel = {r.rel_path: r for r in results}
    found = DetectedFaces([], [], [])

    pending = [(rel, r) for rel, r in result_by_rel.items() if r.passed and data_by_rel.get(rel) is not None]
    total = len(pending)
    step = max(1, total // 100)  # throttle to ~100 updates over the sweep
    if progress is not None:
        progress(0, total)

    for i, (rel, r) in enumerate(pending):
        if progress is not None and i % step == 0:
            progress(i, total)
        try:
            bgr = _to_bgr(load(data_by_rel[rel]))
        except SourceChanged as exc:
            logger.warning("face_source_changed", rel_path=rel, error=str(exc))
            bgr = None
        if bgr is None and strict:
            raise ValueError(f"cannot decode {rel} for face detection")
        if bgr is None:
            logger.warning("face_detect_failed", rel_path=rel, error="cannot decode")
            r.face_error = "cannot decode the image for face detection"
        else:
            with gpu_lease(cfg.device, "faces", wait_s=lease_wait_s):
                _detect_one(app, sessions, bgr, rel, r, cfg, found, strict, body_detector)
        if on_done is not None:
            on_done(r, i + 1, total)

    if progress is not None:
        progress(total, total)
    return found


def _detect_one(
    app: object,
    sessions: tuple[object | None, object | None],
    bgr: np.ndarray,
    rel: str,
    r: ImageResult,
    cfg: FaceConfig,
    found: DetectedFaces,
    strict: bool,
    body_detector: object | None = None,
) -> None:
    """Faces, embeddings and attributes for one decoded image, recorded on *r* and *found*."""
    from PIL import Image

    try:
        with _INFER_LOCK:
            detections = app.get(bgr)  # type: ignore[attr-defined]
    except Exception as exc:
        if strict:
            raise
        logger.warning("face_detect_failed", rel_path=rel, error=str(exc))
        r.face_error = str(exc)[:300] or type(exc).__name__
        detections = []
    if detections is None:
        detections = []
    h, w = bgr.shape[:2]
    image = Image.fromarray(bgr[:, :, ::-1])
    kept = 0
    kps_by_face: list[np.ndarray | None] = []
    # Staged per image and committed with the raws at the end, so a face that fails
    # partway never leaves found.embeddings/meta/raws out of step with each other.
    embeddings: list[np.ndarray] = []
    meta: list[tuple[str, int, list[float], float, float, float]] = []
    for face in detections:
        det_score = float(getattr(face, "det_score", 0.0))
        if det_score < cfg.min_det_score:
            continue
        x1, y1, x2, y2 = (float(v) for v in face.bbox)
        bbox = [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = getattr(face, "embedding", None)
            if emb is None:
                continue
            emb = _unit(emb)
        area = bbox[2] * bbox[3]
        yaw, pitch, roll = _extract_pose(face)
        lmk68 = getattr(face, "landmark_3d_68", None)
        eye_open, mouth_open = eye_mouth_openness(lmk68) if lmk68 is not None else (None, None)
        kps = _points(getattr(face, "kps", None), 2)
        lmk = _points(lmk68, 3)
        detection = FaceDetection(
            bbox=bbox,
            det_score=round(det_score, 4),
            yaw=round(yaw, 2) if yaw is not None else None,
            pitch=round(pitch, 2) if pitch is not None else None,
            roll=round(roll, 2) if roll is not None else None,
            pose=classify_pose(yaw, cfg),
            sharpness=face_sharpness(image, bbox),
            eye_open=eye_open,
            mouth_open=mouth_open,
            landmarks=FaceLandmarks(kps=kps, landmark_3d_68=lmk) if kps or lmk else None,
        )
        embeddings.append(np.asarray(emb, dtype=np.float32))
        meta.append((rel, kept, bbox, det_score, _centrality(bbox, w, h), area))
        r.faces.append(detection)
        kps_by_face.append(getattr(face, "kps", None))
        kept += 1
    r.face_count = kept
    body_crops = None
    boxes_xyxy = None
    if body_detector is not None:
        try:
            r.people, body_crops, boxes_xyxy = _record_people(
                body_detector, bgr, image, [f.bbox for f in r.faces], cfg, rel
            )
            r.people_check = "ok"
        except _PeopleCheckFailed as exc:
            r.people, r.people_check, r.people_error = [], "detection_failed", str(exc)[:300]
    raws = _face_attributes(sessions, image, kps_by_face, [f.bbox for f in r.faces], rel, body_crops=body_crops)
    for f, raw in zip(r.faces, raws, strict=True):
        f.attributes = to_attributes(raw)
        f.readings = to_readings(raw)
    _link_people(r, sessions[1], image, boxes_xyxy, cfg, rel)
    _assign_primary(r)
    found.embeddings.extend(embeddings)
    found.meta.extend(meta)
    found.raws.extend(raws)


def cluster_identities(
    results: list[ImageResult],
    detected: DetectedFaces,
    cfg: FaceConfig,
) -> list[FaceCluster]:
    """Group the embeddings from :func:`detect_faces` into ``face_<n>`` identities."""
    if not detected.embeddings:
        return []

    result_by_rel = {r.rel_path: r for r in results}
    embeddings = np.vstack(detected.embeddings)
    labels = _cluster_embeddings(embeddings, cfg.cluster_eps)

    # Stable, size-ordered cluster ids: the largest identity becomes face_1.
    raw_sizes: dict[int, int] = {}
    for lbl in labels:
        raw_sizes[lbl] = raw_sizes.get(lbl, 0) + 1
    order = sorted(raw_sizes, key=lambda lbl: (-raw_sizes[lbl], lbl))
    label_to_id = {lbl: f"face_{i + 1}" for i, lbl in enumerate(order)}

    # Track, per cluster, the best representative face (highest det_score x area).
    cluster_members: dict[str, list[tuple[str, list[float], float]]] = {}
    cluster_raw: dict[str, list[RawAttributes]] = {}

    for (rel, face_idx, bbox, det_score, _central, area), raw, lbl in zip(
        detected.meta, detected.raws, labels, strict=True
    ):
        cluster_id = label_to_id[lbl]
        result_by_rel[rel].faces[face_idx].cluster_id = cluster_id
        cluster_members.setdefault(cluster_id, []).append((rel, bbox, det_score * (area or 1.0)))
        cluster_raw.setdefault(cluster_id, []).append(raw)

    for r in results:
        _assign_primary(r)

    # Each face's cosine distance to its identity's centroid.
    members_by_label: dict[int, list[int]] = {}
    for i, lbl in enumerate(labels):
        members_by_label.setdefault(lbl, []).append(i)
    for idx in members_by_label.values():
        centroid = _unit(embeddings[idx].mean(axis=0))
        for i in idx:
            rel, face_idx = detected.meta[i][0], detected.meta[i][1]
            result_by_rel[rel].faces[face_idx].cluster_distance = _cosine_distance(embeddings[i], centroid)

    clusters: list[FaceCluster] = []
    for cluster_id, members in cluster_members.items():
        rep_rel, rep_bbox, _ = max(members, key=lambda m: m[2])
        clusters.append(
            FaceCluster(
                cluster_id=cluster_id,
                size=len(members),
                representative_rel_path=rep_rel,
                representative_bbox=rep_bbox,
                attributes=pool(cluster_raw[cluster_id]),
            )
        )
    # The order the ids were given in (size, then raw label): list position matches face_<n>.
    clusters.sort(key=lambda c: int(c.cluster_id.removeprefix("face_")))
    return clusters


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def _cosine_distance(a: np.ndarray, unit_b: np.ndarray) -> float:
    return round(max(0.0, 1.0 - float(np.dot(_unit(a), unit_b))), 4)


def reference_distance(embedding: object, reference: object) -> float:
    """Cosine distance (0..2, rounded to 4 places) from a face *embedding* to a *reference*.

    Neither needs to be unit length. The measure behind every
    ``FaceDetection.reference_distance``: 0 is the same direction, about 1 an
    unrelated face.
    """
    a = np.asarray(embedding, dtype=np.float32).ravel()
    b = np.asarray(reference, dtype=np.float32).ravel()
    if a.shape != b.shape:
        raise ValueError(f"embedding has {a.size} values, the reference {b.size}")
    return _cosine_distance(a, _unit(b))


def _primary_embedding(app: object, bgr: np.ndarray, cfg: FaceConfig) -> np.ndarray | None:
    """The unit embedding of the face :func:`_assign_primary` would pick in *bgr*, or None."""
    with _INFER_LOCK:
        detections = app.get(bgr) or []  # type: ignore[attr-defined]
    best: tuple[float, np.ndarray] | None = None
    for face in detections:
        det_score = float(getattr(face, "det_score", 0.0))
        if det_score < cfg.min_det_score:
            continue
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = getattr(face, "embedding", None)
            if emb is None:
                continue
        x1, y1, x2, y2 = (float(v) for v in face.bbox)
        weight = (x2 - x1) * (y2 - y1) * (0.5 + 0.5 * det_score)
        if best is None or weight > best[0]:
            best = (weight, _unit(np.asarray(emb, dtype=np.float32)))
    return None if best is None else best[1]


def _embed_primaries(images: list[bytes], cfg: FaceConfig, lease_wait_s: float | None) -> list[np.ndarray | None]:
    """Each image's primary-face embedding (None for no face or an undecodable image)."""
    if not images:
        return []
    app = _get_app(cfg, lease_wait_s=lease_wait_s)
    out: list[np.ndarray | None] = []
    for data in images:
        bgr = _to_bgr(data)
        if bgr is None:
            out.append(None)
            continue
        with gpu_lease(cfg.device, "faces", wait_s=lease_wait_s):
            out.append(_primary_embedding(app, bgr, cfg))
    return out


def reference_embedding(
    images: list[bytes], cfg: FaceConfig | None = None, *, lease_wait_s: float | None = None
) -> list[float]:
    """The identity centroid of *images*: the mean of their primary faces' unit embeddings.

    Pass the result as ``FaceConfig.reference_embedding`` and every face the
    scan detects gets its ``reference_distance`` from it, or compare an
    embedding directly with :func:`reference_distance`. For reference images
    that are not in the scanned folder, such as a consenting person's
    reference photos (#133). *cfg* picks the model and device (the defaults
    otherwise); the images run under the GPU lease like a scan's. The result
    is a biometric template: hold it in memory, never write it out.

    Raises :class:`ValueError` when no image has a face.
    """
    cfg = cfg or FaceConfig(enabled=True)
    embs = [e for e in _embed_primaries(list(images), cfg, lease_wait_s) if e is not None]
    if not embs:
        raise ValueError("no reference image has a face")
    return [float(v) for v in _unit(np.vstack(embs).mean(axis=0))]


def measure_reference(
    results: list[ImageResult],
    detected: DetectedFaces,
    cfg: FaceConfig,
    items: list[tuple[str, str, ImageData]] | None = None,
    *,
    lease_wait_s: float | None = None,
) -> str | None:
    """Set each face's ``reference_distance`` from the scan's reference; return why not, or None.

    The reference is ``cfg.reference_embedding`` when given, else the centroid
    of the primary faces of ``cfg.reference_paths``. Run after
    :func:`cluster_identities` (which picks the primary faces). A reference
    image the scan's filters rejected was never face-checked, so it is
    embedded here from its bytes in *items* (the row stays rejected). Only the
    distances are kept: the embeddings stay in *detected*, which the scan
    never writes.
    """
    if not cfg.has_reference:
        return None
    if not detected.embeddings:
        return "no faces were detected"
    if cfg.reference_embedding is not None:
        centroid = _unit(np.asarray(cfg.reference_embedding, dtype=np.float32))
        size = detected.embeddings[0].size
        if centroid.size != size:
            return f"reference_embedding has {centroid.size} values; this face model's embeddings have {size}"
    else:
        centroid_or_why = _paths_centroid(results, detected, cfg, items, lease_wait_s)
        if isinstance(centroid_or_why, str):
            return centroid_or_why
        centroid = centroid_or_why
    result_by_rel = {r.rel_path: r for r in results}
    for (rel, face_idx, *_rest), emb in zip(detected.meta, detected.embeddings, strict=True):
        result_by_rel[rel].faces[face_idx].reference_distance = _cosine_distance(emb, centroid)
    return None


def _paths_centroid(
    results: list[ImageResult],
    detected: DetectedFaces,
    cfg: FaceConfig,
    items: list[tuple[str, str, ImageData]] | None,
    lease_wait_s: float | None,
) -> np.ndarray | str:
    """The centroid of ``cfg.reference_paths``' primary faces, or why there is none."""
    result_by_rel = {r.rel_path: r for r in results}
    missing = [p for p in cfg.reference_paths if p not in result_by_rel]
    if len(missing) == len(cfg.reference_paths):
        return f"no reference image is in the scan ({', '.join(missing)})"
    if missing:
        logger.warning("reference_paths_missing", missing=missing)
    index = {(rel, face_idx): i for i, (rel, face_idx, *_rest) in enumerate(detected.meta)}
    data_by_rel = {rel: data for rel, _abs, data in items or []}
    refs: list[np.ndarray] = []
    unchecked: list[bytes] = []
    for rel in cfg.reference_paths:
        r = result_by_rel.get(rel)
        if r is None:
            continue
        if not r.passed:
            # A rejected image is never face-checked; embed it from the scan's bytes.
            if data_by_rel.get(rel) is not None:
                try:
                    unchecked.append(load(data_by_rel[rel]))
                except SourceChanged as exc:
                    logger.warning("face_source_changed", rel_path=rel, error=str(exc))
            continue
        primary = next((j for j, f in enumerate(r.faces) if f.primary), None)
        if primary is not None and (rel, primary) in index:
            refs.append(detected.embeddings[index[(rel, primary)]])
    refs.extend(e for e in _embed_primaries(unchecked, cfg, lease_wait_s) if e is not None)
    if not refs:
        return "no reference image has a face"
    return _unit(np.vstack([_unit(e) for e in refs]).mean(axis=0))


def repool_identities(clusters: list[FaceCluster], results: list[ImageResult]) -> None:
    """Pool each identity's attributes again from the faces in *results*, in place.

    Every face in *results* counts, prefiltered ones too, as when the scan pooled
    them. An identity with a face that has no readings (a scan cached before they
    were kept) keeps its attributes: a pool of some of its faces would look exact.
    """
    readings: dict[str, list[FaceReadings | None]] = {}
    for r in results:
        for f in r.faces:
            if f.cluster_id is not None:
                readings.setdefault(f.cluster_id, []).append(f.readings)
    for cluster in clusters:
        members = readings.get(cluster.cluster_id, [])
        if members and all(m is not None for m in members):
            cluster.attributes = pool([from_readings(m) for m in members if m is not None])


def infer_set_age(results: list[ImageResult], cfg: FaceConfig) -> tuple[SetAge | None, str | None]:
    """Give the passing frames with no face an age read off the set, when the scan looks like one subject.

    The dominant identity must hold at least ``cfg.set_age_min_share`` of all the
    faces in *results*, unclustered ones included, and have at least ``cfg.set_age_min_faces`` MiVOLO ages; its
    median age becomes each faceless frame's :class:`SetAge`. Returns the age
    and ``None``, or ``None`` and why nothing was given. Frames the hard
    filters rejected are left alone: face detection never looked at them.
    """
    sizes = Counter(f.cluster_id for r in results for f in r.faces if f.cluster_id is not None)
    if not sizes:
        return None, "no faces were found in this scan"
    # A tie goes to the lowest id, so it does not change with the order of the rows.
    top = min(sizes, key=lambda cluster_id: (-sizes[cluster_id], len(cluster_id), cluster_id))
    # Every face counts, clustered or not: the faces clustering left unassigned are
    # other people too, and a set full of them is not one subject.
    share = sizes[top] / sum(len(r.faces) for r in results)
    if share < cfg.set_age_min_share:
        return (
            None,
            f"the largest identity ({top}) has {share:.0%} of the faces, {cfg.set_age_min_share:.0%} needed",
        )
    ages = [
        face.attributes.age_years
        for r in results
        for face in r.faces
        if face.cluster_id == top
        and face.attributes is not None
        and face.attributes.age_years is not None
        and face.attributes.age_source in (None, "mivolo")
    ]
    if len(ages) < cfg.set_age_min_faces:
        return None, f"{top} has {len(ages)} MiVOLO ages, {cfg.set_age_min_faces} needed"
    set_age = SetAge(years=round(float(np.median(ages)), 1), cluster_id=top, faces=len(ages), share=round(share, 3))
    for r in results:
        if r.passed and not r.faces and not any(p.age_years is not None for p in r.people):
            r.set_age = set_age
    return set_age, None


def reread_set_age(summary: ScanSummary, results: list[ImageResult]) -> None:
    """Read the set age again from *results*, for the rows that have one and any that now qualify.

    Faces count as they did in the scan, which read the age before the prefilter
    ran, so a dropped frame still counts and still follows the set's age. Checks
    that already used the old age are not run again.
    """
    if not summary.faces_config.set_age:
        return
    aged = [r for r in results if r.set_age is not None]
    for r in aged:
        r.set_age = None
    summary.set_age, summary.set_age_skipped = infer_set_age(results, summary.faces_config)
    for r in aged:
        r.set_age = summary.set_age


def detect_and_cluster(
    results: list[ImageResult],
    items: list[tuple[str, str, ImageData]],
    cfg: FaceConfig,
    progress: Callable[[int, int], None] | None = None,
) -> list[FaceCluster]:
    """Detect, attribute, and cluster. Ages are set before clustering starts."""
    detected = detect_faces(results, items, cfg, progress=progress)
    clusters = cluster_identities(results, detected, cfg)
    if (skipped := measure_reference(results, detected, cfg, items)) is not None:
        logger.warning("reference_skipped", reason=skipped)
    return clusters
