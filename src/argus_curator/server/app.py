"""FastAPI micro-server for argus-curator (peer to argus-lens on :8101).

Routes (section 4 of the brief):

    GET  /health
    GET  /detectors        -> { torch, cuda, clip, insightface, onnxruntime, fairface, mivolo, places365, garments, nudenet, erax, watermark, singguard }
    POST /faces            -> { source, faces: [{age_estimate_years, bbox}] }  (memory only)
    POST /scan/folder      -> ScanSummary
    GET  /scan/{scan_id}   -> ScanSummary   (paginated via ?offset=&limit=)
    GET  /thumb?path=<rel> -> image/webp    (served from the mount)
    GET  /image?path=<rel> -> original bytes (same containment as /thumb)
    POST /scan/{id}/select -> SelectResult  (plan_selection, writes nothing)
    POST /scan/{id}/delete -> remove scanned files from the source folder
    POST /upload           -> save images into a folder under the source root
    POST /export           -> ExportResult

Every route that isn't a read (any method but GET, HEAD, OPTIONS) needs
``Authorization: Bearer $ARGUS_CURATOR_API_TOKEN``, through one app-wide
dependency (cortex ``server.api_token``, docs/adr/0014). With the variable
unset those routes answer 503 unless ``create_app(open_without_token=True)``,
which ``serve`` passes only when it binds loopback. Curator has no ``/admin``
route, so nothing is exempt. Reads stay open to whoever reaches the port, and
every request, read or write, is refused unless its ``Host`` is an IP literal,
``localhost``, or a name in ``ARGUS_CURATOR_TRUSTED_HOSTS``, so a DNS-rebound page
cannot read the dataset either.

``POST /scan/folder`` (and its stream) with ``target_profile.modality`` ``speech``
scans the folder's WAV/FLAC clips instead (#186): rows in ``clips``, no export yet.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import ipaddress
import json
import os
import queue
import re
import socket
import threading
import uuid
from collections.abc import AsyncIterator
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

try:
    # Inside the guard with fastapi: argus_cortex.server ships in argus-cortex 0.2.0+
    # behind its own [server] extra, so a stale cortex fails here too and must get the
    # same actionable message rather than a bare ModuleNotFoundError naming a package
    # the user never installed directly.
    from argus_cortex.fs import PathRefused, safe_basename, safe_join
    from argus_cortex.gpu import aregistered
    from argus_cortex.limits import BadInput, TooLarge, read_body, read_upload
    from argus_cortex.net import UrlRefused, check_url
    from argus_cortex.server import WriteGuard, api_token, api_token_required, cross_site_refuse, env_flag
    from argus_cortex.service import install_health
    from fastapi import Depends, FastAPI, HTTPException, Query, Request
    from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
    from starlette.datastructures import Headers
except ImportError as exc:  # pragma: no cover
    raise ImportError("Server requires: pip install argus-curator[server]") from exc

import structlog
from PIL import Image, ImageFilter
from pydantic import BaseModel, Field

from argus_curator import __version__, crops, declared, export, scanner, speech_export, speech_select
from argus_curator import bodypose as bodypose_mod
from argus_curator import consent as consent_mod
from argus_curator import dnsmos as dnsmos_mod
from argus_curator import erax as erax_mod
from argus_curator import guard as guard_mod
from argus_curator import language_id as language_id_mod
from argus_curator import nsfw as nsfw_mod
from argus_curator import prefilter as prefilter_mod
from argus_curator import silero as silero_mod
from argus_curator import speakers as speakers_mod
from argus_curator import speech as speech_mod
from argus_curator import stt as stt_mod
from argus_curator import watermarks as watermarks_mod
from argus_curator.attributes import fairface_available, mivolo_available
from argus_curator.bodies import bodies_available
from argus_curator.consent import ConsentRefused
from argus_curator.embeddings import embeddings_available
from argus_curator.faces import faces_available
from argus_curator.garments import garments_available
from argus_curator.models import (
    MANIFEST_VERSION,
    SPEECH_MANIFEST_VERSION,
    SUPPORTED_EXTS,
    ExportRequest,
    ExportResult,
    FaceConfig,
    ImageResult,
    ScanRequest,
    ScanSummary,
    SelectRequest,
    SelectResult,
    SelectRow,
)
from argus_curator.runtime import GPU_UNAVAILABLE, ModelUnavailable, gpu_coordinator
from argus_curator.scenes import scenes_available
from argus_curator.selection import (
    SplitError,
    minor_exposed,
    minor_exposed_mode,
    minor_withheld,
    plan_selection,
    scan_references,
    selection_problem,
)
from argus_curator.store import ScanStore

logger = structlog.get_logger()

THUMB_MAX = 384  # longest-edge px for /thumb webp output
# How long a purge waits for a stopped scan to let go. The checks already with
# a remote server finish first; SingGuard's reasoning modes take up to the
# client timeout each, and the scanner sends two at a time.
_PURGE_WAIT_S = 120.0
_IMAGE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_COUNT_CAP = 5000  # per-folder recursive image-count ceiling (keeps browsing snappy)


class DeleteRequest(BaseModel):
    """One image, or a batch. Every path has to be in the scan."""

    rel_path: str | None = None
    rel_paths: list[str] = Field(default_factory=list, max_length=200)

    def targets(self) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for path in ([self.rel_path] if self.rel_path else []) + self.rel_paths:
            if path and path not in seen:
                seen.add(path)
                ordered.append(path)
        return ordered


class ScanGate:
    """The one scan this process is allowed to run at a time.

    A scan can be asked to stop: :meth:`cancel` raises a flag the scanner polls
    between images, and :meth:`wait_idle` blocks until the scan thread has let
    go of the slot. The snapshot says ``cancelling`` while that is in progress.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._stop = threading.Event()
        self.active: dict[str, Any] | None = None

    def start(self, scan_id: str, folder: str, pending: list[str]) -> dict[str, Any] | None:
        """Register *scan_id*. Return the scan already running, if there is one."""
        with self._lock:
            if self.active is not None:
                return dict(self.active)
            self._stop = threading.Event()
            self.active = {
                "scan_id": scan_id,
                "folder": folder,
                "phase": "starting",
                "done": 0,
                "total": 0,
                "pending_checks": list(pending),
                "cancelling": False,
            }
            return None

    def update(self, scan_id: str, **fields: Any) -> None:
        with self._lock:
            if self.active and self.active["scan_id"] == scan_id:
                self.active.update(fields)

    def finish(self, scan_id: str) -> None:
        with self._lock:
            if self.active and self.active["scan_id"] == scan_id:
                self.active = None
                self._idle.notify_all()

    def snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self.active) if self.active else None

    def cancel(self, scan_id: str | None = None) -> str | None:
        """Ask the running scan (or *scan_id*, if that is the one running) to
        stop. Returns the id asked, or None when no such scan is running."""
        with self._lock:
            if self.active is None or (scan_id is not None and self.active["scan_id"] != scan_id):
                return None
            self.active["cancelling"] = True
            self._stop.set()
            return str(self.active["scan_id"])

    def cancelled(self, scan_id: str) -> bool:
        """What the scanner polls: has *scan_id* been asked to stop?"""
        with self._lock:
            return bool(self.active and self.active["scan_id"] == scan_id and self._stop.is_set())

    def wait_idle(self, timeout: float) -> bool:
        """Block until no scan holds the slot. False if *timeout* passed first."""
        with self._idle:
            return self._idle.wait_for(lambda: self.active is None, timeout=timeout)


def _busy_detail(active: dict[str, Any]) -> str:
    return f"A scan is already running ({active['phase']} {active['done']}/{active['total']})."


# Default CORS origins for `--cors`: the argus-studio dev frontend. Anything
# else must be allow-listed explicitly (or use the credential-less wildcard).
_LOCALHOST_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


def _detectors() -> dict[str, bool | list[str] | str | None]:
    torch_ok = find_spec("torch") is not None
    cuda_ok = False
    if torch_ok:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False
    thinking_modes: list[str] = []
    thinking_default: str | None = None
    if guard_mod.configured():
        # A misconfigured mode lists none; a scan asking for SingGuard gets the 400 naming the variable.
        with contextlib.suppress(ModelUnavailable):
            thinking_modes, thinking_default = guard_mod.allowed_thinking(), guard_mod.default_thinking()
    return {
        "torch": torch_ok,
        "cuda": cuda_ok,
        "clip": find_spec("clip") is not None or find_spec("open_clip") is not None,
        "insightface": faces_available(),
        "onnxruntime": find_spec("onnxruntime") is not None or find_spec("onnxruntime_gpu") is not None,
        "fairface": fairface_available(),
        "mivolo": mivolo_available(),
        "bodies": bodies_available(),
        "places365": scenes_available(),
        "garments": garments_available(),
        "embeddings": embeddings_available(),
        # A NudeNet / EraX server URL is configured; reachability is not probed here.
        "nudenet": nsfw_mod.configured(),
        "erax": erax_mod.configured(),
        "watermark": watermarks_mod.configured(),
        # A speech-to-text URL (argus-echo) is configured, so speech scans measure CER; not probed.
        "stt": stt_mod.configured(),
        "singguard": guard_mod.configured(),
        # An argus-puppet URL is configured (the body-pose stage); reachability is not probed.
        "puppet": bodypose_mod.configured(),
        # Policy names a scan can pass as guard.policy; empty without a server.
        "singguard_policies": list(guard_mod.POLICIES) if guard_mod.configured() else [],
        # Modes a scan can pass as guard.thinking, and the one it runs in when it
        # names none; empty and null without a server or with a misconfigured mode.
        "singguard_thinking_modes": thinking_modes,
        "singguard_thinking_default": thinking_default,
        # Speech scans (#186): clips can be decoded (argus-curator[speech]), and DNSMOS is in place.
        "speech": speech_mod.speech_available(),
        "dnsmos": dnsmos_mod.dnsmos_available(),
        # SpeechConfig.speakers: the WeSpeaker ECAPA-TDNN model is in place (#187).
        "speaker_model": speakers_mod.speaker_model_available(),
        # SpeechConfig.language_id: the converted VoxLingua107 language-ID model is in place (#208).
        "language_id_model": language_id_mod.lid_available(),
        # SpeechConfig.vad = "silero": the Silero VAD model is in place (#204).
        "silero_vad": silero_mod.vad_model_available(),
    }


def _resolve_within(root: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``root`` and refuse path traversal escapes."""
    # Empty names the root itself (scan/list the mount). Absolute paths inside
    # the root stay allowed: UIs echo ``/folders`` abs_path values back.
    try:
        if rel == "":
            return root.resolve()
        return safe_join(root, rel, allow_root=True, allow_absolute=True, label="path")
    except PathRefused as exc:
        why = str(exc)
        if "outside" in why or "root itself" in why:
            raise HTTPException(status_code=400, detail="path escapes the mount root") from exc
        raise HTTPException(status_code=400, detail="invalid path") from exc
    except (ValueError, OSError) as exc:
        # e.g. an embedded NUL byte — a malformed path is a client error, not a
        # 500 with a traceback from the security-critical resolve step.
        raise HTTPException(status_code=400, detail="invalid path") from exc


def _is_within(root: Path, candidate: Path) -> bool:
    """True when *candidate* is *root* or lies under it (both resolved)."""
    try:
        candidate, root = candidate.resolve(), root.resolve()
    except (ValueError, OSError, RuntimeError):  # RuntimeError: a symlink loop on Python 3.12
        return False
    return candidate == root or root in candidate.parents


class _MinorBlockList:
    """Resolved paths of every under-18 file any cached scan reads as exposed or could not check.

    ``/image`` and ``/thumb`` decide from the *resolved* target, never the raw
    query string, so ``./x.jpg``, ``sub/../x.jpg``, a symlink, or omitting
    ``scan_id`` all land on the same verdict. Every cached scan counts, not only
    the one a request names. Each scan file is parsed once per version (device,
    inode, size, mtime in ns and ctime in ns). An atomic re-save changes the
    inode; an in-place rewrite of the same length whose mtime is then set back
    still changes ctime, so neither can keep a stale verdict.

    It fails closed: a scan file that does not parse blocks every file it names,
    and one that names nothing legibly (truncated, not JSON) blocks every file
    until it is fixed or deleted. ``None`` in the cache stands for that. A read
    that fails is not cached: pinning that version would block every file until
    something else touched the scan file.
    """

    def __init__(self, store: ScanStore, rule: Any) -> None:
        self._store = store
        self._rule = rule
        self._lock = threading.Lock()
        self._by_file: dict[Path, tuple[tuple[int, int, int, int, int], frozenset[Path] | None]] = {}

    def _scan_paths(self, summary: ScanSummary) -> frozenset[Path]:
        blocked: set[Path] = set()
        for r in summary.results:
            if not minor_withheld(r, self._rule):
                continue
            for raw in (r.abs_path, str(Path(summary.folder) / r.rel_path)):
                try:
                    blocked.add(Path(os.path.realpath(raw)))  # no RuntimeError on a 3.12 loop
                except (ValueError, OSError):
                    continue
        return frozenset(blocked)

    @staticmethod
    def _named_paths(raw: str) -> frozenset[Path] | None:
        """Every file an unparseable scan file names, whatever its verdict; ``None`` when it names none legibly."""
        try:
            data = json.loads(raw)
            folder = data.get("folder")
            blocked: set[Path] = set()
            for row in data["results"]:
                for raw_path in (
                    row.get("abs_path"),
                    row.get("rel_path") and folder and str(Path(folder) / row["rel_path"]),
                ):
                    if raw_path:
                        blocked.add(Path(os.path.realpath(raw_path)))
        except Exception:
            return None
        return frozenset(blocked)

    def blocked(self, target: Path) -> bool:
        resolved = target.resolve()
        seen: set[Path] = set()
        for path in self._store.cache_dir.glob("*.json"):
            seen.add(path)
            try:
                st = path.stat()
            except OSError:  # removed meanwhile
                continue
            version = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            with self._lock:
                cached = self._by_file.get(path)
            if cached is None or cached[0] != version:
                prior = cached[1] if cached is not None else frozenset()
                # Parsed outside the lock: a large scan re-saved every few seconds
                # while it runs must not hold up every other /thumb and /image.
                try:
                    raw = path.read_text(encoding="utf-8")
                except FileNotFoundError:  # removed meanwhile
                    continue
                except OSError as exc:
                    # Not cached: the version above is the file we failed to read,
                    # and pinning it would block every image until something else touched it.
                    logger.warning("minor_blocklist_scan_unreadable", file=path.name, error=str(exc))
                    return True
                try:
                    cached = (version, self._scan_paths(ScanSummary.model_validate_json(raw)))
                except Exception as exc:
                    # Fail closed: keep what it blocked before, plus every file it still names.
                    logger.warning("minor_blocklist_scan_unreadable", file=path.name, error=str(exc))
                    named = self._named_paths(raw)
                    cached = (version, None if named is None or prior is None else prior | named)
                with self._lock:
                    self._by_file[path] = cached
            if cached[1] is None or resolved in cached[1]:
                return True
        with self._lock:
            for gone in set(self._by_file) - seen:
                self._by_file.pop(gone, None)
        return False


def _write_new(dest: Path, data: bytes) -> None:
    """Write *data* to a file that must not exist yet.

    ``O_EXCL`` makes the create atomic (a concurrent upload of the same name
    raises ``FileExistsError``) and refuses any symlink at *dest*, dangling or not,
    so the write can never land outside the folder through one.
    """
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def _listed_dir(root: Path, entry: Path) -> bool:
    """A real directory under *root*. Symlinks are not followed, and a path that resolves outside is not listed."""
    if entry.name.startswith(".") or entry.is_symlink():
        return False
    try:
        return bool(entry.is_dir()) and _is_within(root, entry)
    except OSError:
        return False


def _count_images(directory: Path, root: Path, cap: int = _COUNT_CAP) -> int:
    """Recursive count of supported images under *directory* (capped), never through a symlink or outside *root*."""
    n = 0
    try:
        for p in directory.rglob("*"):
            if p.is_symlink() or not _is_within(root, p):
                continue
            if p.suffix.lower() in SUPPORTED_EXTS and p.is_file():
                n += 1
                if n >= cap:
                    break
    except OSError:
        pass
    return n


def _browse_folders(root: Path, rel: str) -> dict[str, Any]:
    """List sub-directories (with recursive image counts) under root/rel."""
    base = _resolve_within(root, rel)
    if not base.is_dir():
        raise HTTPException(status_code=404, detail=f"not a directory: {rel or '.'}")

    folders: list[dict[str, Any]] = []
    direct_images = 0
    try:
        for entry in sorted(base.iterdir(), key=lambda p: p.name.lower()):
            sub_rel = str(Path(rel) / entry.name) if rel else entry.name
            # Everything touching the child inside the try: one unreadable child
            # (lost+found, a dead or stale mount) must not hide its siblings.
            # A symlink is skipped before is_dir(), which would follow it out of root.
            try:
                if entry.is_symlink():
                    continue
                if _listed_dir(root, entry):
                    folders.append(
                        {
                            "name": entry.name,
                            "rel_path": sub_rel,
                            "abs_path": str(entry.resolve()),
                            "image_count": _count_images(entry, root),
                            "subfolder_count": sum(1 for c in entry.iterdir() if _listed_dir(root, c)),
                        }
                    )
                elif entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTS:
                    direct_images += 1
            except OSError as exc:
                logger.warning("browse_folder_unreadable", rel_path=sub_rel, error=str(exc))
                continue
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"cannot read directory: {exc}") from exc

    parent = None
    if rel:
        parent_path = str(Path(rel).parent)
        parent = "" if parent_path == "." else parent_path

    return {
        "root": str(root.resolve()),
        "path": rel,
        "abs_path": str(base.resolve()),
        "parent": parent,
        "direct_image_count": direct_images,
        "folders": folders,
    }


# Largest body POST /faces will buffer. It is held in memory and decoded, so an
# unbounded body is a memory-exhaustion lever on any client that can reach it.
_FACES_MAX_BYTES = 64 * 1024 * 1024
# A multipart body's Content-Length counts its boundaries and part headers too, so
# the declared-length pre-check allows this much over the cap; read_upload then
# holds the file itself to the exact cap.
_MULTIPART_OVERHEAD = 64 * 1024
# Aggregate caps for multi-file POST /upload requests, checked before request.form()
# spools parts to disk.
_UPLOAD_MAX_FILES = 100
_UPLOAD_MAX_TOTAL_BYTES = 512 * 1024 * 1024
# POST /faces calls in flight at once. Each buffers and decodes up to
# _FACES_MAX_BYTES; past this a call is refused (503, Retry-After) instead of queued.
_FACES_CONCURRENCY = 2
# Longest a POST /faces call waits for the host's GPU lease. A scan takes the
# lease per image, so this is a few images' worth, not the whole scan.
_FACES_LEASE_WAIT_S = 30.0


# Largest single uploaded file (POST /upload, a multipart POST /faces), in MiB.
def _max_upload_bytes() -> int:
    """The per-file upload cap from ``ARGUS_CURATOR_MAX_UPLOAD_MB`` (default 50), in bytes.

    A value that is not a positive number fails the start rather than falling back,
    naming the variable it was read from (the old name still works).
    """
    name = (declared.MAX_UPLOAD_MB.source() or "").partition(":")[2] or declared.MAX_UPLOAD_MB.name
    try:
        mb = float(declared.MAX_UPLOAD_MB.get() or "")
    except ValueError:
        mb = 0.0
    if not mb > 0 or mb == float("inf"):
        raise ValueError(f"{name} must be a positive number of MiB")
    if (limit := int(mb * 1024 * 1024)) < 1:
        raise ValueError(f"{name} must come to at least one byte")
    return limit


def _gpu_unavailable(exc: Exception) -> HTTPException:
    """The 503 for a GPU lease that was not granted (timed out, or refused by the broker)."""
    return HTTPException(status_code=503, detail=f"GPU busy: {exc}", headers={"Retry-After": "5"})


def _faces_from_bytes(data: bytes, body: bool = False) -> dict[str, Any]:
    """MiVOLO estimates for every face in *data*. Writes nothing.

    With *body*, MiVOLO is also given each face's body (``FaceConfig.mivolo_body``,
    MiVOLO's default thresholds); ``age_body`` says per face whether one was used.

    Raises :class:`HTTPException`: 400 if the bytes are not an image, 503 if
    InsightFace or MiVOLO cannot run or a detected face has no estimate.
    """
    if not data:
        raise HTTPException(status_code=400, detail="no image")
    try:
        Image.open(io.BytesIO(data)).load()
    except Exception:
        raise HTTPException(status_code=400, detail="undecodable image") from None
    if not faces_available():
        raise HTTPException(status_code=503, detail="InsightFace is not installed")
    if not mivolo_available():
        raise HTTPException(
            status_code=503,
            detail="the MiVOLO model is missing (run `argus-curator mivolo-convert`)",
        )
    from argus_curator.faces import FacesUnavailable, detect_faces

    result = ImageResult(rel_path="image", abs_path="", passed=True)
    try:
        # strict: a detector that fails must not read as "no faces" (HTTP 200, []).
        detect_faces(
            [result],
            [("image", "", data)],
            FaceConfig(enabled=True, mivolo=True, mivolo_body=body),
            strict=True,
            lease_wait_s=_FACES_LEASE_WAIT_S,
        )
    except GPU_UNAVAILABLE as exc:
        raise _gpu_unavailable(exc) from exc
    except (FacesUnavailable, ModelUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"face detection failed: {exc}") from exc
    faces: list[dict[str, Any]] = []
    for face in result.faces:
        # Only MiVOLO sets age_years (FairFace is off here and gives brackets only).
        years = face.attributes.age_years if face.attributes is not None else None
        if years is None:
            raise HTTPException(status_code=503, detail="MiVOLO gave no age for a detected face")
        row: dict[str, Any] = {"age_estimate_years": float(years), "bbox": list(face.bbox)}
        if body:
            row["age_body"] = bool(face.attributes.age_body)
            if face.person_index is not None:
                row["person_index"] = face.person_index
        faces.append(row)
    out: dict[str, Any] = {"source": "mivolo", "faces": faces}
    if body:
        # Says whether an empty or age-less `people` means "none found" or "the check failed".
        out["people_check"] = result.people_check
        out["people_error"] = result.people_error
        out["people"] = [
            {
                "bbox": list(person.bbox),
                "det_score": person.det_score,
                "face_index": person.face_index,
                "age_estimate_years": person.age_years,
                "age_body": person.age_body,
            }
            for person in result.people
        ]
    return out


# The service token every route that isn't a read needs (cortex ADR-0012, docs/adr/0014): the name is
# argus_cortex.peers.peer_token_env("curator"), so one suite-file line reaches curator and its callers.
API_TOKEN_ENV = declared.API_TOKEN.name


def _request_hostname(hostport: str) -> str | None:
    """The host of a ``Host`` header (``h``, ``h:80``, ``[::1]:80``), lower-cased, or None when it does not parse."""
    try:
        name = urlsplit("//" + hostport).hostname
    except ValueError:
        return None
    return name.lower().rstrip(".") if name else None


# Dotted numeric forms libc's inet_aton accepts (127.1, 0x7f.0.0.1) and ipaddress.ip_address does not.
# cortex's HostGuard parses these itself: use it and drop this.
_INET_ATON_FORM = re.compile(r"^(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+))*$", re.IGNORECASE)


def _host_rebind_proof(host: str) -> bool:
    """True when *host* cannot be a DNS name an attacker rebound onto this server.

    An IP literal, including the shorthand forms HTTP clients parse with ``inet_aton``, or ``localhost``,
    can only be sent by a client that addressed the server that way. A DNS name is not proof.
    """
    if host == "localhost":
        return True
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    if _INET_ATON_FORM.fullmatch(host) is None:
        return False
    try:
        socket.inet_aton(host)
    except OSError:
        return False
    return True


class _HostGuard:
    """Refuse every request whose Host is a DNS name this server has not been told it is reached by.

    The write-guard only sees unsafe methods, so a rebinding page could otherwise GET images, scans and
    the folder tree. IP literals and localhost need no entry; a UI on a DNS name lists it in
    ``ARGUS_CURATOR_TRUSTED_HOSTS``, the same list as same-host writes.
    """

    def __init__(self, app: Any, trusted: set[str]) -> None:
        self.app = app
        self.trusted = trusted

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        kind = scope.get("type")
        if kind == "lifespan":
            await self.app(scope, receive, send)
            return
        if kind not in ("http", "websocket"):
            # Fail closed: an unknown scope is not a free pass around the Host check.
            return
        host = Headers(scope=scope).get("host")
        name = _request_hostname(host) if host else None
        if name is None or (name not in self.trusted and not _host_rebind_proof(name)):
            if kind == "websocket":
                await send({"type": "websocket.close", "code": 4403, "reason": "untrusted Host"})
                return
            await JSONResponse({"detail": "untrusted Host"}, status_code=403)(scope, receive, send)
            return
        await self.app(scope, receive, send)


def create_app(
    cors: bool = False,
    cors_origins: list[str] | None = None,
    cors_allow_any: bool = False,
    trusted_hosts: list[str] | None = None,
    cache_dir: str | None = None,
    source_root: str | None = None,
    export_root: str | None = None,
    allow_move: bool | None = None,
    allow_delete: bool | None = None,
    open_without_token: bool = False,
) -> FastAPI:
    """Create the curator FastAPI application.

    Request-supplied paths are untrusted: scan folders resolve under
    *source_root* and export destinations under *export_root* (both refusing
    traversal escapes), and the endpoints refuse outright when their root is
    not configured. ``mode="move"`` — the one destructive transfer mode — is
    rejected unless *allow_move* is enabled. ``POST /scan/{id}/delete`` takes
    any image in the scan only with *allow_delete* (``ARGUS_CURATOR_ALLOW_DELETE=1``
    or ``ARGUS_CURATOR_DEVMODE=1``); without it, only an under-18 exposed image.
    *trusted_hosts* (``ARGUS_CURATOR_TRUSTED_HOSTS``) names the DNS names a browser may
    send as ``Host`` (reads and same-host writes). An IP literal or ``localhost``
    needs none. Any other ``Host`` is refused, which is what stops DNS rebinding.

    Every route that isn't a read needs ``ARGUS_CURATOR_API_TOKEN`` as a bearer
    token. With it unset they answer 503 unless *open_without_token*, which
    ``serve`` passes only for a loopback bind; an embedder is closed by default.
    """

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # With ARGUS_GPU_BROKER_URL set, curator is argus-iris's tenant from startup, not
        # from its first lease, and signs off at shutdown. Never blocks or fails startup;
        # a no-op for the local coordinators.
        async with aregistered(gpu_coordinator()):
            yield

    app = FastAPI(
        title="Argus Curator",
        description="LoRA-native dataset curation: score, dedup, face-cluster, export.",
        version=__version__,
        lifespan=lifespan,
        # One app-wide dependency, so a route added later is covered without being named. No route is exempt:
        # curator has no /admin route with a token of its own.
        dependencies=[Depends(api_token(declared.API_TOKEN, open_without_token=open_without_token))],
    )

    if cors_origins is None:
        cors_origins = declared.csv(declared.CORS_ORIGINS) or None

    # A literal wildcard is only honoured by browsers without credentials; with
    # allow_credentials=True Starlette reflects any Origin back, which defeats
    # the allow-list entirely. An explicit "*" in the allow-list means the same
    # thing as --cors-any, so it takes the same safe path rather than silently
    # becoming origin reflection.
    wildcard = cors_allow_any or bool(cors_origins and "*" in cors_origins)
    # Origins the operator has actually named. The wildcard grants anonymous
    # READ access from anywhere, but never a cross-site write: a public demo
    # must not double as an upload target for any page its users visit. To
    # allow cross-site writes, name the origin with --cors-origin.
    #
    # The "*" is dropped rather than allowed to collapse the whole list: a
    # wildcard co-listed with a real origin (`--cors-origin '*' --cors-origin
    # https://studio.example`, or ARGUS_CURATOR_CORS_ORIGINS=*,https://studio.example)
    # must still grant that named origin its writes, or naming it — the one
    # documented way to get them — silently does nothing.
    named = [o for o in (cors_origins or []) if o != "*"]
    trusted_origins: list[str] = named or ([] if wildcard else (_LOCALHOST_ORIGINS if cors else []))

    # CORS is not a write boundary — see cross_site_refuse for why an unauthed
    # LAN/localhost server must gate unsafe methods on Origin itself.
    #
    # Registered before CORSMiddleware so CORS ends up the outer layer
    # (add_middleware inserts at 0) and can still annotate a rejected write.
    # That matters under the wildcard, where CORS would allow the origin a read
    # but the guard refuses the write: the page gets a readable 403 rather than
    # an opaque CORS error. For a non-allow-listed origin CORS correctly adds
    # nothing — it must not advertise itself to an origin it does not trust.
    #
    # A same-host write passes by bare hostname only for an IP literal or
    # localhost: under DNS rebinding the browser sends the attacker's name as
    # both Origin and Host. A server reached by a DNS name (a UI proxied onto
    # http://morpheus:8101) lists that name in ARGUS_CURATOR_TRUSTED_HOSTS.
    if trusted_hosts is None:
        trusted_hosts = declared.csv(declared.TRUSTED_HOSTS)
    app.add_middleware(WriteGuard, refuse=cross_site_refuse(trusted_origins, trusted_hosts))
    # Outside the write-guard (added later, so it runs first) and inside CORS: a rebound
    # Host is a 403 on GET as well as POST, and a browser still receives the CORS headers.
    app.add_middleware(_HostGuard, trusted={h.strip().lower().rstrip(".") for h in trusted_hosts if h.strip()})

    if cors or cors_origins or cors_allow_any:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"] if wildcard else (cors_origins or _LOCALHOST_ORIGINS),
            allow_credentials=not wildcard,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    store = ScanStore(cache_dir)
    # A scan cut off by a kill or crash never reached its failure handling.
    if dropped := store.drop_unfinished():
        logger.info("unfinished_scans_dropped", count=dropped)
    gate = ScanGate()
    app.state.scan_gate = gate
    app.state.scan_store = store
    # Containment roots. Scans/thumbs/uploads resolve under the source root;
    # export destinations under the export root.
    default_source = source_root or declared.SCAN_ROOT.get()
    default_export = export_root or declared.EXPORT_ROOT.get()
    if allow_move is None:
        allow_move = env_flag(declared.ALLOW_MOVE)
    # Fails the start on an unknown ARGUS_CURATOR_MINOR_EXPOSED, rather than a
    # first selection or delete: never a silent fallback to another rule.
    minor_rule = minor_exposed_mode()
    minor_block = _MinorBlockList(store, minor_rule)
    # Serialises the load-drop-save of a cached scan (delete, a move export's drop).
    cache_lock = threading.Lock()
    max_upload = _max_upload_bytes()
    if allow_delete is None:
        # Two flags, either one enough: devmode is the broad "this is my own
        # box" switch, allow-delete the narrow one for a deployment.
        allow_delete = env_flag(declared.ALLOW_DELETE) or env_flag(declared.DEVMODE)

    def _root_or_400(configured: str | None, kind: str, env: str) -> Path:
        if not configured:
            raise HTTPException(status_code=400, detail=f"no {kind} root configured (set {env})")
        root = Path(configured)
        if not root.is_dir():
            raise HTTPException(status_code=400, detail=f"{kind} root is not a directory: {configured}")
        return root

    def _scan_root_or_400(summary: ScanSummary) -> Path:
        """The scan's own folder, once proven to lie under the source root.

        A summary is *data* — it comes from the on-disk store, which the CLI
        (unconstrained by design) and pre-containment server builds both write
        to. Trusting ``summary.folder`` as a containment root would let any
        cached scan of an arbitrary directory read or export files the source
        root is supposed to fence off, so it is re-checked against config here.
        """
        root = _root_or_400(default_source, "source", declared.SCAN_ROOT.name)
        folder = Path(summary.folder)
        if not _is_within(root, folder):
            raise HTTPException(
                status_code=400,
                detail=f"scan {summary.scan_id} lies outside the source root",
            )
        return folder

    async def health_fields() -> dict[str, Any]:
        """Curator's own ``/health`` fields, beside cortex's ``ServiceHealth`` ones (``status``, ``service``,
        ``version``, ``started_at``, ``wire``, ...). Clients read these by name: keep every one."""
        return {
            # The *manifest* contract version, which moves independently of the
            # package version above. Clients branch on this to refuse an unknown
            # major, instead of sniffing which fields an ExportResult happens to
            # carry — a test that cannot tell an old server from a new one that
            # transferred nothing.
            "manifest_version": MANIFEST_VERSION,
            "source_root": str(Path(default_source).resolve()) if default_source else None,
            "export_root": str(Path(default_export).resolve()) if default_export else None,
            "allow_move": allow_move,
            # The under-18 rule (ARGUS_CURATOR_MINOR_EXPOSED): "frame" or "overlap".
            "minor_exposed": minor_rule,
            # A client asks, rather than sniffing the version: this server can
            # stop a running scan and purge the scan cache (0.6 and later).
            "scan_control": True,
            # DELETE /scan/{id} removes one cached scan (0.12 and later).
            "scan_delete": True,
            # FaceConfig.set_age: frames with no face can take the set's age (0.7 and later).
            "set_age": True,
            # GET /guard/policies serves each policy's text (0.8 and later).
            "guard_policy_text": True,
            # ScanRequest.prefilter: drop nsfw / faceless / ageless images before
            # scenes, garments and SingGuard (reject_reason "prefilter:*").
            "prefilter": True,
            # ScanRequest.crops: crops applied to the bytes in memory, so every
            # check sees the cropped frame; export writes it cropped (copy only).
            "crops": True,
            # GuardConfig.thinking: a scan picks its SingGuard mode (options and
            # default in GET /detectors). An older server replaced the value silently.
            "guard_thinking": True,
            # CropConfig.detect: watermarks found by ARGUS_CURATOR_WATERMARK_URL and cut away at the edges.
            "watermark_detect": True,
            # ExportRequest.carry_sidecars / run_stats, ExportResult.sidecars_carried
            # / run_stats_path, and a move export dropping the moved rows from the
            # cached scan (0.13 and later).
            "export_sidecars": True,
            # POST /scan/{id}/delete takes any image in the scan, not only an
            # under-18 exposed one (0.12 and later, and only when the server
            # was started with --allow-delete / ARGUS_CURATOR_ALLOW_DELETE=1 or
            # ARGUS_CURATOR_DEVMODE=1).
            "delete_any": allow_delete,
            # POST /faces is up when InsightFace and MiVOLO can run (darkroom probes this).
            # Off the event loop: the first probe imports the whole InsightFace stack.
            "faces": await asyncio.to_thread(lambda: faces_available() and mivolo_available()),
            # ScanRequest.target_profile.modality "speech" scans WAV/FLAC clips (#186);
            # False when this install cannot decode them (argus-curator[speech]).
            "speech_scan": speech_mod.speech_available(),
            # Select and export take a speech scan (#187): speaker-disjoint split,
            # speech_manifest.jsonl rows at this version.
            "speech_export": True,
            "speech_manifest_version": SPEECH_MANIFEST_VERSION,
            # The host-wide GPU lease curator takes on CUDA: "none", "lease" or "broker".
            "gpu_coordinator": gpu_coordinator().name,
            # Whether a write (any method but GET/HEAD/OPTIONS) needs ARGUS_CURATOR_API_TOKEN now (docs/adr/0014),
            # so a UI asks for the token before a refused write.
            "api_token_required": api_token_required(declared.API_TOKEN, open_without_token),
        }

    # GET /health is cortex's ServiceHealth (one shape for the suite, argus-iris's directory reads it) with
    # curator's fields beside it. No dependency checks: curator never probed its detector servers here
    # (GET /detectors says which are configured), so status is "ok" whenever it answers, as before.
    install_health(
        app,
        service="argus-curator",
        version=__version__,
        wire={"manifest_version": MANIFEST_VERSION, "speech_manifest_version": SPEECH_MANIFEST_VERSION},
        extra=health_fields,
    )

    @app.get("/detectors")
    async def detectors() -> dict[str, bool | list[str] | str | None]:
        return _detectors()

    # Semaphore.locked() is not a non-blocking acquire: when one slot remains,
    # several coroutines can all pass the check and then queue on acquire().
    # Count in flight under a lock so a call past the cap is 503, never queued.
    faces_in_flight = 0
    faces_admit = asyncio.Lock()

    @app.post("/faces")
    async def faces(request: Request, body: bool = Query(False)) -> dict[str, Any]:
        """Age estimates for one image, from memory. Nothing is written.

        Raw image bytes, or a multipart file. Darkroom and other suite clients
        POST a buffer; this is not a scan and does not need a source root.
        ``?body=true`` also gives MiVOLO each face's body (under evaluation).
        """
        nonlocal faces_in_flight
        async with faces_admit:
            if faces_in_flight >= _FACES_CONCURRENCY:
                raise HTTPException(status_code=503, detail="busy: try again", headers={"Retry-After": "1"})
            faces_in_flight += 1
        try:
            return await _faces(request, body)
        finally:
            async with faces_admit:
                faces_in_flight -= 1

    async def _faces(request: Request, body: bool) -> dict[str, Any]:
        # The upload cap applies here too; _FACES_MAX_BYTES stays the route's ceiling.
        cap = min(_FACES_MAX_BYTES, max_upload)
        try:
            content_type = (request.headers.get("content-type") or "").lower()
            if content_type.startswith("multipart/"):
                # Refused by its declared length before parsing; the file is then read up to the cap.
                # Without a declared length (chunked) the parser would spool a file of any size to disk.
                declared = (request.headers.get("content-length") or "").strip()
                if not declared:
                    raise HTTPException(status_code=411, detail="a multipart image needs a Content-Length")
                if not (declared.isascii() and declared.isdigit()):
                    raise BadInput("Content-Length is not a number")
                if int(declared) > cap + _MULTIPART_OVERHEAD:
                    raise TooLarge("image", cap)
                # The context manager closes the parsed parts (and any spooled temp file).
                async with request.form() as form:
                    upload = next((v for v in form.values() if hasattr(v, "read")), None)
                    if upload is None:
                        raise HTTPException(status_code=400, detail="no image")
                    data = await read_upload(upload, cap, what="image")
            else:
                data = await read_body(request, cap, what="image")
        except TooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from None
        except BadInput as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return await asyncio.to_thread(_faces_from_bytes, data, body)

    @app.get("/guard/policies")
    async def guard_policies() -> dict[str, Any]:
        """Every SingGuard policy a scan can name, with its text and the name results record.

        Listed whether or not a SingGuard server is configured: this reads
        curator's own policies. Requests still choose a policy by name only.
        """
        return {"singguard": guard_mod.configured(), "policies": guard_mod.describe_policies()}

    @app.get("/folders")
    async def folders(
        path: str = Query("", description="folder path relative to the mount root"),
    ) -> dict[str, Any]:
        """Browse Docker-mounted folders under the configured source root."""
        root = _root_or_400(default_source, "source", declared.SCAN_ROOT.name)
        return await asyncio.to_thread(_browse_folders, root, path)

    def _resolve_scan_folder(requested: str) -> Path:
        """Resolve a request-supplied scan folder under the source root.

        ``requested`` is canonically relative to the root; an absolute path is
        tolerated only when it already lies inside the root (compat with UIs
        that echo back ``abs_path`` from ``/folders``).
        """
        root = _root_or_400(default_source, "source", declared.SCAN_ROOT.name)
        folder = _resolve_within(root, requested)
        if not folder.is_dir():
            raise HTTPException(status_code=400, detail=f"not a directory under the scan root: {requested}")
        return folder

    def _with_consent(req: ScanRequest) -> ScanRequest:
        """*req* with what its consent record needs turned on (faces, MiVOLO, set age), or 400."""
        if req.consent.record is None:
            return req
        try:
            faces = consent_mod.faces_for_consent(req.faces)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return req.model_copy(update={"faces": faces})

    def _require_consent_record_within(folder: Path, req: ScanRequest) -> None:
        """The consent record resolves under the scanned folder, as its images do (a symlink included)."""
        if req.consent.record is not None:
            _resolve_within(folder, req.consent.record)

    def _require_models(req: ScanRequest) -> None:
        """Refuse up front when an optional model is requested but not configured.

        Without this the scan would score every image first and only then fail.
        The detail names the env var, not the server's filesystem layout.
        """
        if req.is_speech:
            # The image checks are refused by ScanRequest itself; a speech scan
            # needs only its decoder and, when asked, DNSMOS.
            try:
                transcriber = stt_mod.client()
            except ModelUnavailable as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            if (why := speech_mod.problem(req.speech, transcriber)) is not None:
                raise HTTPException(status_code=400, detail=why)
            return
        # A prefilter rule needs its check: without it drop_nsfw drops nothing
        # and the face rules drop every image.
        if (why := prefilter_mod.problem(req.prefilter, req.faces, nsfw_mod.resolve_enabled(req.nsfw))) is not None:
            raise HTTPException(status_code=400, detail=why)
        if req.crops.enabled and req.crops.detect:
            try:
                url = watermarks_mod.client()
            except ModelUnavailable:
                url = None
            if url is None:
                state = "is not a valid http(s) URL" if watermarks_mod.configured() else "is not set"
                raise HTTPException(
                    status_code=400,
                    detail=f"watermark detection requested but {watermarks_mod.SERVICE.env_in_use()} {state}",
                )
        wanted = (
            (req.faces.fairface, fairface_available, "FairFace", declared.FAIRFACE_MODEL.name, "fairface-convert"),
            (req.faces.mivolo, mivolo_available, "MiVOLO", declared.MIVOLO_MODEL.name, "mivolo-convert"),
            (req.scenes.enabled, scenes_available, "Places365", declared.PLACES365_MODEL.name, "places365-convert"),
            (
                req.garments.enabled,
                garments_available,
                "Fashionpedia",
                declared.GARMENTS_MODEL.name,
                "garments-convert",
            ),
            (
                req.embeddings.enabled,
                embeddings_available,
                "CLIP embedding",
                declared.EMBEDDINGS_MODEL.name,
                "embeddings-convert",
            ),
        )
        for requested, available, name, env, command in wanted:
            if requested and not available():
                raise HTTPException(
                    status_code=400,
                    detail=f"{name} requested but this server has no {name} model "
                    f"(set {env}; see `argus-curator {command}`)",
                )
        if nsfw_mod.resolve_enabled(req.nsfw):
            try:
                url = nsfw_mod.endpoint()
            except ModelUnavailable:
                url = None
            if url is None:
                # Explicitly requested without a URL, or a malformed URL: say
                # which, without echoing the configured value (it may hold a
                # credential).
                state = "is not a valid http(s) URL" if nsfw_mod.configured() else "is not set"
                raise HTTPException(
                    status_code=400,
                    detail=f"NudeNet check requested but {nsfw_mod.SERVICE.env_in_use()} {state}",
                )
            # EraX runs as NudeNet's fill-in; a malformed URL would only fail
            # the scan after the whole NudeNet pass.
            if erax_mod.resolve_enabled(req.nsfw):
                try:
                    erax_mod.endpoint()
                except ModelUnavailable as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"EraX fill-in configured but {erax_mod.SERVICE.env_in_use()} is not a valid http(s) URL",
                    ) from exc
        if bodypose_mod.resolve_enabled(req.pose):
            try:
                pose_client = bodypose_mod.client()
            except ModelUnavailable:
                pose_client = None
            if pose_client is None:
                state = "is not a valid http(s) URL" if bodypose_mod.configured() else "is not set"
                raise HTTPException(
                    status_code=400, detail=f"body pose requested but {bodypose_mod.SERVICE.env_in_use()} {state}"
                )
        if guard_mod.resolve_enabled(req.guard):
            try:
                url = guard_mod.endpoint()
            except ModelUnavailable:
                url = None
            if url is None:
                state = "is not a valid http(s) URL" if guard_mod.configured() else "is not set"
                raise HTTPException(
                    status_code=400,
                    detail=f"SingGuard check requested but {guard_mod.env_in_use()} {state}",
                )
            try:
                allowed = guard_mod.allowed_thinking()
                for name in (req.guard.policy, *req.guard.variants):
                    guard_mod.policy(name)
            except ModelUnavailable as exc:  # these name no URL or path
                raise HTTPException(status_code=400, detail=f"SingGuard check requested but {exc}") from exc
            # Refused, never downgraded: the caller asked for this mode's cost and its reasons.
            if req.guard.thinking is not None and req.guard.thinking not in allowed:
                raise HTTPException(
                    status_code=422,
                    detail=f"SingGuard mode {req.guard.thinking!r} is not allowed here; "
                    f"this server allows {', '.join(allowed)} ({guard_mod.THINKING_ALLOWED_ENV})",
                )

    def _require_detector(req: ScanRequest) -> None:
        """Refuse a watermark scan while the detector is down.

        This calls the detector, so routes run it off the event loop and after
        the checks that need no network. A running scan gets its 409 from
        :func:`_claim_scan`; the detector may be too busy with it to answer here.
        """
        if not (req.crops.enabled and req.crops.detect) or gate.snapshot() is not None:
            return
        detector = watermarks_mod.client()
        if detector is not None and (why := detector.unreachable()) is not None:
            raise HTTPException(status_code=503, detail=f"watermark detection requested but the detector {why}")

    def _requested_checks(req: ScanRequest) -> list[str]:
        if req.is_speech:
            return speech_mod.requested_checks(req.speech, stt_mod.client())
        return scanner.requested_checks(req.faces, req.nsfw, req.guard)

    def _run_scan(
        req: ScanRequest,
        folder: Path,
        scan_id: str,
        *,
        progress: Any,
        chunk: Any = None,
        save: Any = None,
    ) -> ScanSummary:
        """The scan *req* asks for: its images, or with a speech profile its clips (never both)."""
        cancelled = lambda: gate.cancelled(scan_id)  # noqa: E731
        if req.is_speech:
            return speech_mod.scan_speech_folder(
                folder,
                req.target_profile,
                req.speech,
                transcriber=stt_mod.client(),
                scan_id=scan_id,
                progress=progress,
                chunk=chunk,
                save=save,
                cancelled=cancelled,
            )
        return scanner.scan_folder(
            folder,
            req.target_profile,
            req.config,
            req.faces,
            scene_cfg=req.scenes,
            garment_cfg=req.garments,
            embed_cfg=req.embeddings,
            nsfw_cfg=req.nsfw,
            guard_cfg=req.guard,
            prefilter_cfg=req.prefilter,
            crop_cfg=req.crops,
            pose_cfg=req.pose,
            consent_cfg=req.consent,
            scan_id=scan_id,
            progress=progress,
            chunk=chunk,
            save=save,
            cancelled=cancelled,
        )

    def _claim_scan(folder: Path, req: ScanRequest) -> str:
        scan_id = uuid.uuid4().hex
        busy = gate.start(scan_id, str(folder.resolve()), _requested_checks(req))
        if busy is not None:
            raise HTTPException(status_code=409, detail=_busy_detail(busy))
        return scan_id

    def _note_progress(scan_id: str, requested: list[str], payload: dict[str, Any]) -> None:
        done = int(payload.get("done") or 0)
        total = int(payload.get("total") or 0)
        phase = str(payload.get("phase") or "")
        # The scanner says which checks are still running. Events from before
        # scoring carry no list; every requested check is ahead then.
        pending = payload.get("pending_checks")
        gate.update(
            scan_id,
            phase=phase,
            done=done,
            total=total,
            pending_checks=list(pending) if isinstance(pending, list) else list(requested),
        )

    @app.get("/scans")
    async def list_scans() -> dict[str, Any]:
        """Scans on disk, plus the one currently running, if any."""
        return {"active": gate.snapshot(), "scans": store.list_meta()}

    @app.post("/scan/folder", response_model=ScanSummary)
    async def scan_folder(req: ScanRequest) -> ScanSummary:
        req = _with_consent(req)
        _require_models(req)
        folder = _resolve_scan_folder(req.folder)
        _require_consent_record_within(folder, req)
        await asyncio.to_thread(_require_detector, req)
        scan_id = _claim_scan(folder, req)
        requested = _requested_checks(req)

        def _run_and_release() -> ScanSummary:
            try:
                summary = _run_scan(
                    req,
                    folder,
                    scan_id,
                    progress=lambda payload: _note_progress(scan_id, requested, payload),
                )
                store.save(summary)
                return summary
            finally:
                gate.finish(scan_id)

        try:
            return await asyncio.to_thread(_run_and_release)
        except scanner.ScanCancelled as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except GPU_UNAVAILABLE as exc:
            raise _gpu_unavailable(exc) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"scan failed: {exc}") from exc

    @app.post("/scan/folder/stream")
    async def scan_folder_stream(req: ScanRequest) -> StreamingResponse:
        """Same as POST /scan/folder, but streams progress and image batches over SSE.

        Emits ``event: progress`` frames ({phase, done, total}) and ``event: chunk``
        frames (those counts plus the images finished since the previous chunk, or
        on a speech scan ``clips`` with ``modality: "speech"``),
        then a single ``event: complete`` frame carrying the full ScanSummary, or
        ``event: error``, or ``event: cancelled`` after ``POST /scan/{id}/cancel``
        (either way the partial summary is dropped). A second scan is refused
        while one is still running.
        """
        req = _with_consent(req)
        _require_models(req)
        folder = _resolve_scan_folder(req.folder)
        _require_consent_record_within(folder, req)
        await asyncio.to_thread(_require_detector, req)
        scan_id = _claim_scan(folder, req)
        requested = _requested_checks(req)

        # The scan is blocking CPU work, so it runs in a worker thread and hands
        # events back through a thread-safe queue that the async generator drains.
        # The slot stays taken until that thread finishes, even if the browser
        # disconnects, so a refresh cannot start a second scan behind it.
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        _DONE = "__done__"

        def on_progress(payload: dict[str, Any]) -> None:
            _note_progress(scan_id, requested, payload)
            events.put(("progress", payload))

        def on_chunk(payload: dict[str, Any]) -> None:
            events.put(("chunk", payload))

        def drop_snapshots() -> None:
            # What was saved while it ran is not a result, so it must not reach
            # GET /scans as one. The failure may be a full or broken cache, and
            # that must not cost the client the event saying why the scan ended.
            try:
                store.delete(scan_id)
            except OSError as exc:
                logger.warning("scan_snapshot_drop_failed", scan_id=scan_id, error=str(exc))

        def run_scan() -> None:
            try:
                summary = _run_scan(
                    req, folder, scan_id, progress=on_progress, chunk=on_chunk, save=store.save_snapshot
                )
                store.save(summary)
                store.mark_finished(scan_id)
                events.put(("complete", summary.model_dump(mode="json")))
            except scanner.ScanCancelled:
                drop_snapshots()
                events.put(("cancelled", {"scan_id": scan_id}))
            except GPU_UNAVAILABLE as exc:
                drop_snapshots()
                events.put(("error", {"detail": f"GPU busy: {exc}", "retry_after": 5}))
            except Exception as exc:  # surface as a stream error, not a 500
                drop_snapshots()
                events.put(("error", {"detail": f"scan failed: {exc}"}))
            finally:
                gate.finish(scan_id)
                events.put((_DONE, None))

        worker = threading.Thread(target=run_scan, name="curator-scan", daemon=True)
        worker.start()

        async def event_stream() -> Any:
            while True:
                kind, payload = await asyncio.to_thread(events.get)
                if kind == _DONE:
                    break
                yield f"event: {kind}\ndata: {json.dumps(payload)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/scan/{scan_id}/cancel")
    async def cancel_scan(scan_id: str) -> dict[str, Any]:
        """Stop the running scan. The scanner notices between images, so the
        slot frees once the checks already in flight return; ``GET /scans``
        says ``cancelling`` until then. The partial summary is dropped."""
        if gate.cancel(scan_id) is None:
            raise HTTPException(status_code=404, detail=f"no running scan with scan_id: {scan_id}")
        return {"scan_id": scan_id, "cancelling": True}

    @app.post("/scans/purge")
    async def purge_scans() -> dict[str, Any]:
        """Stop the running scan, if any, and delete every cached scan.

        Waits for the stopped scan to let go before deleting, so its next
        snapshot cannot land after the purge. Source images are not touched.
        """
        cancelled = gate.cancel()
        if cancelled is not None and not await asyncio.to_thread(gate.wait_idle, _PURGE_WAIT_S):
            raise HTTPException(status_code=409, detail="the running scan has not stopped yet; try again")

        def _delete_all() -> int:
            with cache_lock:  # not between a row drop's reload and its save, which would bring a scan back
                return store.delete_all()

        deleted = await asyncio.to_thread(_delete_all)
        return {"cancelled": cancelled, "deleted": deleted}

    @app.delete("/scan/{scan_id}")
    async def delete_scan(scan_id: str) -> dict[str, Any]:
        """Remove one cached scan. Source images are not touched.

        The running scan is refused: stop it with ``POST /scan/{id}/cancel``
        first, or its next snapshot would write the file back.
        """
        active = gate.snapshot()
        if active is not None and active["scan_id"] == scan_id:
            raise HTTPException(status_code=409, detail="that scan is still running; stop it first")

        def _delete() -> bool:
            with cache_lock:  # not between a row drop's reload and its save, which would bring the scan back
                return store.delete(scan_id)

        if not await asyncio.to_thread(_delete):
            raise HTTPException(status_code=404, detail=f"unknown scan_id: {scan_id}")
        return {"scan_id": scan_id, "deleted": True}

    @app.get("/scan/{scan_id}", response_model=ScanSummary)
    async def get_scan(
        scan_id: str,
        offset: int = Query(0, ge=0),
        limit: int | None = Query(None, ge=1),
    ) -> ScanSummary:
        summary = store.load_page(scan_id, offset=offset, limit=limit)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"unknown scan_id: {scan_id}")
        return summary

    def _media_root(scan_id: str | None) -> Path:
        """Source root for /thumb and /image, re-checked when a scan id is given."""
        if scan_id:
            summary = store.load(scan_id)
            if summary is None:
                raise HTTPException(status_code=404, detail=f"unknown scan_id: {scan_id}")
            return _scan_root_or_400(summary)
        return _root_or_400(default_source, "source", declared.SCAN_ROOT.name)

    def _image_file(path: str, scan_id: str | None, root: Path | None = None) -> Path:
        target = _resolve_within(root if root is not None else _media_root(scan_id), path)
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"not found: {path}")
        if target.suffix.lower() not in _IMAGE_TYPES:
            raise HTTPException(status_code=400, detail="unsupported image type")
        return target

    def _require_consent_record_of(summary: ScanSummary, req: ExportRequest) -> None:
        """A consented set re-reads the scan's record: it must still resolve under the scan's folder.

        The summary is data, so its record path is checked again, as its folder is.
        """
        fs = req.face_source
        if fs is not None and fs.consent and summary.consent is not None:
            _resolve_within(_scan_root_or_400(summary), summary.consent.record)
        # A speech export's voice consent record is a request path: under the scan's folder too (#187).
        if summary.is_speech and req.speech is not None and req.speech.consent_record is not None:
            _resolve_within(_scan_root_or_400(summary), req.speech.consent_record)

    async def _select_speech(scan_id: str, summary: ScanSummary, export_req: ExportRequest) -> SelectResult:
        """``POST /scan/{id}/select`` on a speech scan: the plan a speech export runs (#187)."""
        try:
            hold = None
            if export_req.speech is not None:
                hold = await asyncio.to_thread(speech_export.voice_consent_gate, summary, export_req.speech)
            plan = await asyncio.to_thread(
                speech_select.plan_speech_selection, summary.clips, export_req, hold.excluded if hold else None
            )
        except SplitError as exc:
            raise HTTPException(status_code=400, detail=f"split refused: {exc}") from None
        except ConsentRefused as exc:
            raise HTTPException(status_code=400, detail=f"consent refused: {exc}") from None
        kept = [
            SelectRow(
                rel_path=c.rel_path,
                abs_path=c.abs_path,
                rank=i,
                split=plan.split.get(c.rel_path),
                speaker_id=speech_select.speaker_id(c),
                consent_distance=hold.distances.get(c.rel_path) if hold else None,
                second_voice_distance=hold.second_voice.get(c.rel_path) if hold else None,
            )
            for i, c in enumerate(plan.chosen, 1)
        ]
        kept_rel = {c.rel_path for c in plan.chosen}
        left_out = [
            SelectRow(
                rel_path=c.rel_path,
                abs_path=c.abs_path,
                keep_reason=plan.keep_reason.get(c.rel_path) or "left-out",
                speaker_id=speech_select.speaker_id(c),
                consent_distance=hold.distances.get(c.rel_path) if hold else None,
                second_voice_distance=hold.second_voice.get(c.rel_path) if hold else None,
            )
            for c in summary.clips
            if c.rel_path not in kept_rel
        ]
        held = sum(1 for part in plan.split.values() if part == "held_out")
        return SelectResult(
            scan_id=scan_id,
            total=len(summary.clips),
            kept=len(kept),
            train=len(kept) - held if export_req.split is not None else None,
            held_out=held if export_req.split is not None else None,
            rows=[*kept, *left_out],
            speech=plan.stats,
        )

    @app.post("/scan/{scan_id}/select", response_model=SelectResult)
    async def select_scan(scan_id: str, req: SelectRequest) -> SelectResult:
        """Apply the export filter, cap, ranking and split to a cached scan.

        Nothing is copied, symlinked, or moved, and the export root is not
        created. Kept rows come first, best first (``rank`` is the 1-based
        position), each with its ``split`` part when one was asked for; the
        rest follow in scan order with their ``keep_reason``. The same
        ``plan_selection`` export runs, so an export with the same fields keeps
        exactly these rows.
        """
        summary = store.load(scan_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"unknown scan_id: {scan_id}")
        _scan_root_or_400(summary)
        export_req = req.as_export_request()
        if (problem := selection_problem(export_req, summary)) is not None:
            raise HTTPException(status_code=400, detail=problem)
        _require_consent_record_of(summary, export_req)
        if summary.is_speech:
            return await _select_speech(scan_id, summary, export_req)
        try:
            gate = await asyncio.to_thread(consent_mod.face_source_gate, export_req, summary)
            plan = await asyncio.to_thread(
                plan_selection,
                summary.results,
                export_req,
                summary.config.diversity_weight,
                set_age=summary.set_age,
                embeddings=summary.embeddings,
                gate=gate,
                references=scan_references(summary),
            )
        except SplitError as exc:
            raise HTTPException(status_code=400, detail=f"split refused: {exc}") from None
        except ConsentRefused as exc:
            raise HTTPException(status_code=400, detail=f"consent refused: {exc}") from None
        kept = [
            SelectRow(rel_path=r.rel_path, abs_path=r.abs_path, rank=i, split=plan.split.get(r.rel_path))
            for i, r in enumerate(plan.chosen, 1)
        ]
        kept_rel = {r.rel_path for r in plan.chosen}
        left_out = [
            SelectRow(
                rel_path=r.rel_path, abs_path=r.abs_path, keep_reason=plan.keep_reason.get(r.rel_path) or "left-out"
            )
            for r in summary.results
            if r.rel_path not in kept_rel
        ]
        held = sum(1 for part in plan.split.values() if part == "held_out")
        return SelectResult(
            scan_id=scan_id,
            total=len(summary.results),
            kept=len(kept),
            rank=export_req.rank,
            train=len(kept) - held if export_req.split is not None else None,
            held_out=held if export_req.split is not None else None,
            rows=[*kept, *left_out],
        )

    @app.post("/scan/{scan_id}/delete")
    async def delete_image(scan_id: str, req: DeleteRequest) -> dict[str, Any]:
        """Delete source files that belong to this scan.

        One path or a batch. With *allow_delete*, any image in the scan;
        without it, only an image MiVOLO reads as under 18 with an exposed
        score, which a server must always be able to remove. If any path is
        refused, nothing is deleted. A scan that is still running is refused too,
        because its next save would put the rows back.
        """
        paths = req.targets()
        if not paths:
            raise HTTPException(status_code=400, detail="no images to delete")
        active = gate.snapshot()
        if active and active["scan_id"] == scan_id:
            raise HTTPException(status_code=409, detail=_busy_detail(active))
        summary = store.load(scan_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"unknown scan_id: {scan_id}")
        root = _scan_root_or_400(summary)
        by_path = {r.rel_path: r for r in summary.results}
        missing = [path for path in paths if path not in by_path]
        if missing:
            raise HTTPException(status_code=404, detail=f"not in scan: {missing[0]}")
        if not allow_delete and not all(minor_exposed(by_path[path], minor_rule) for path in paths):
            raise HTTPException(
                status_code=403,
                detail=(
                    "deleting this image is disabled on this server (start with --allow-delete / "
                    "ARGUS_CURATOR_ALLOW_DELETE=1 or ARGUS_CURATOR_DEVMODE=1); only an image with a MiVOLO age "
                    "under 18 and an exposed score of at least 0.2 can be deleted without it"
                ),
            )

        # The scan is loaded once; every path resolves against its root.
        targets = [(path, _image_file(path, scan_id, root)) for path in paths]
        # Files removed before a failure are gone from disk, so the cache drops
        # their rows too, even when a later unlink fails.
        gone: list[str] = []

        def _unlink() -> None:
            for path, target in targets:
                target.unlink()
                gone.append(path)

        failure: OSError | None = None
        try:
            await asyncio.to_thread(_unlink)
        except OSError as exc:
            failure = exc
        if gone:

            def _drop_and_save() -> ScanSummary:
                # Regrouping near-duplicates is O(n^2) on pHash: off the event loop.
                # Re-read under the lock: saving the copy loaded before the unlink
                # would put back rows another delete or a move removed meanwhile.
                with cache_lock:
                    current = store.load(scan_id)
                    if current is None:  # Deleted meanwhile: saving would bring the scan back.
                        scanner.drop_results(summary, gone)
                        return summary
                    scanner.drop_results(current, gone)
                    store.save(current)
                    return current

            summary = await asyncio.to_thread(_drop_and_save)
        if failure is not None:
            raise HTTPException(status_code=400, detail=f"could not delete: {failure}; deleted: {gone}") from failure
        body: dict[str, Any] = {"rel_paths": paths, "total": summary.total}
        if len(paths) == 1:
            body["rel_path"] = paths[0]
        return body

    @app.get("/thumb")
    async def thumb(
        path: str = Query(..., description="image path relative to the scan/mount root"),
        scan_id: str | None = Query(None, description="resolve relative to this scan's folder"),
    ) -> Response:
        summary = store.load(scan_id) if scan_id else None
        if scan_id and summary is None:
            raise HTTPException(status_code=404, detail=f"unknown scan_id: {scan_id}")
        root = _scan_root_or_400(summary) if summary else None
        target = _image_file(path, scan_id, root)
        # A row's face boxes are of the frame the scan saw, so a viewer's thumbnail has to be that frame too.
        canonical = target.relative_to(root.resolve()).as_posix() if root is not None else path
        box = next((r.crop for r in summary.results if r.rel_path == canonical), None) if summary else None
        # An under-18 frame, exposed or with a failed nudity check, is blurred here, not
        # only by the viewer, so the bytes /thumb sends are never the unblurred frame.
        blur = await asyncio.to_thread(minor_block.blocked, target)

        def _render() -> bytes:
            with Image.open(target) as img:
                if box is not None:
                    img = crops.crop_image(img, box)
                img = img.convert("RGB")
                img.thumbnail((THUMB_MAX, THUMB_MAX))
                if blur:
                    img = img.filter(ImageFilter.GaussianBlur(radius=max(img.size) / 8))
                buf = io.BytesIO()
                img.save(buf, format="WEBP", quality=80)
                return buf.getvalue()

        try:
            data = await asyncio.to_thread(_render)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"cannot render thumb: {exc}") from exc
        return Response(content=data, media_type="image/webp")

    @app.get("/image")
    async def image(
        path: str = Query(..., description="image path relative to the scan/mount root"),
        scan_id: str | None = Query(None, description="resolve relative to this scan's folder"),
    ) -> FileResponse:
        """Serve the original file. Same containment rules as ``/thumb``.

        An under-18 image with an exposed score, or whose nudity check failed, is
        not served. The grid keeps a blurred thumbnail, and the file itself is
        only removed by delete.
        """
        target = _image_file(path, scan_id)
        # Decided from the resolved file against every cached scan, so neither
        # another spelling of the path nor omitting scan_id gets around it.
        if await asyncio.to_thread(minor_block.blocked, target):
            raise HTTPException(status_code=403, detail="This image stays blurred.")
        return FileResponse(target, media_type=_IMAGE_TYPES[target.suffix.lower()])

    @app.post("/upload")
    async def upload(request: Request) -> dict[str, Any]:
        """Save uploaded images into a folder under the configured source root.

        Non-image files and names that already exist in the target folder are
        reported in ``skipped`` (existing files are never overwritten).
        """
        content_type = (request.headers.get("content-type") or "").lower()
        if not content_type.startswith("multipart/"):
            raise HTTPException(status_code=422, detail="upload expects multipart/form-data")
        # Refused by its declared length before parsing; without a declared length
        # (chunked) the parser would spool a body of any size to disk. Taking raw
        # Request also lets the app-wide api_token dependency run before form parsing.
        declared_len = (request.headers.get("content-length") or "").strip()
        if not declared_len:
            raise HTTPException(status_code=411, detail="a multipart upload needs a Content-Length")
        if not (declared_len.isascii() and declared_len.isdigit()):
            raise HTTPException(status_code=400, detail="Content-Length is not a number")
        max_total = max(max_upload, min(max_upload * _UPLOAD_MAX_FILES, _UPLOAD_MAX_TOTAL_BYTES))
        aggregate_cap = max_total + _MULTIPART_OVERHEAD
        if int(declared_len) > aggregate_cap:
            raise HTTPException(
                status_code=413,
                detail=f"upload body is larger than {aggregate_cap} bytes",
            )
        root = _root_or_400(default_source, "source", declared.SCAN_ROOT.name)

        async with request.form(max_files=_UPLOAD_MAX_FILES) as form:
            folder = form.get("folder")
            if not isinstance(folder, str):
                raise HTTPException(status_code=422, detail="missing folder")
            files = [v for v in form.getlist("files") if hasattr(v, "read")]
            if not files:
                raise HTTPException(status_code=422, detail="missing files")

            target = _resolve_within(root, folder)
            rel = target.relative_to(root.resolve()).as_posix()
            rel = "" if rel == "." else rel
            await asyncio.to_thread(target.mkdir, parents=True, exist_ok=True)
            # Refused before anything is saved when the parser already knows a file is over the cap;
            # read_upload below is the guard for any it doesn't.
            for item in files:
                if isinstance(item.size, int) and item.size > max_upload:
                    raise HTTPException(
                        status_code=413,
                        detail=f"{Path(item.filename or '').name or 'upload'} is larger than {max_upload} bytes",
                    )

            saved = 0
            skipped: list[str] = []
            errors: list[dict[str, str]] = []
            for item in files:
                try:
                    name = safe_basename(item.filename or "")  # one safe segment; ``\\`` is a separator too
                except PathRefused:
                    errors.append({"name": item.filename or "", "detail": "missing filename"})
                    continue
                if Path(name).suffix.lower() not in SUPPORTED_EXTS:
                    skipped.append(name)
                    continue
                # ``name`` is already one safe segment. Join without resolving: a dangling
                # symlink at dest must stay visible to the is_symlink skip below.
                dest = target / name
                # is_symlink too: exists() follows a link, so a dangling one reads as free.
                if dest.exists() or dest.is_symlink():
                    skipped.append(name)
                    continue
                try:
                    data = await read_upload(item, max_upload, what=name)
                except TooLarge as exc:
                    raise HTTPException(status_code=413, detail=str(exc)) from None
                except BadInput as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from None
                try:
                    await asyncio.to_thread(_write_new, dest, data)
                    saved += 1
                except FileExistsError:  # another upload, or a link, took the name meanwhile
                    skipped.append(name)
                except OSError as exc:
                    errors.append({"name": name, "detail": f"cannot save: {exc}"})

            return {"folder": rel, "saved": saved, "skipped": skipped, "errors": errors}

    def _validate_export(req: ExportRequest) -> tuple[ScanSummary, ExportRequest]:
        """Shared gate for both export endpoints.

        Loads the scan, refuses one whose folder is outside the source root,
        rejects ``mode="move"`` unless the server allows it, and rewrites
        ``req.dest`` to the containment-checked absolute path under the export
        root — all before anything touches the filesystem.
        """
        if not req.scan_id and req.selection is None:
            raise HTTPException(status_code=400, detail="export requires scan_id or inline selection")
        summary = store.load(req.scan_id) if req.scan_id else None
        if req.scan_id and summary is None:
            raise HTTPException(status_code=404, detail=f"unknown scan_id: {req.scan_id}")
        if summary is None:
            raise HTTPException(
                status_code=400,
                detail="inline selection export requires a scan_id for the manifest target_profile",
            )
        if (problem := selection_problem(req, summary)) is not None:
            raise HTTPException(status_code=400, detail=problem)
        if summary.is_speech and (problem := speech_export.provenance_problem(req)) is not None:
            raise HTTPException(status_code=400, detail=problem)
        if req.mode != "copy" and any(r.crop is not None for r in summary.results):
            # Its cropped images must be written cropped; a link or a move would pass on the watermark.
            raise HTTPException(
                status_code=400, detail=f'this scan cropped images, so it exports only by mode "copy", not "{req.mode}"'
            )
        # The scan's images are read straight from `abs_path`, so a scan rooted
        # outside the source root would export files the root should fence off.
        _scan_root_or_400(summary)
        _require_consent_record_of(summary, req)
        if req.mode == "move" and not allow_move:
            raise HTTPException(
                status_code=403,
                detail='mode "move" is disabled on this server (start with --allow-move / ARGUS_CURATOR_ALLOW_MOVE=1)',
            )
        if req.mode == "move" and (active := gate.snapshot()) and active["scan_id"] == summary.scan_id:
            # As with delete: the running scan's next save would put the moved rows back.
            raise HTTPException(status_code=409, detail=_busy_detail(active))
        root = _root_or_400(default_export, "export", declared.EXPORT_ROOT.name)
        dest = _resolve_within(root, req.dest)
        return summary, req.model_copy(update={"dest": str(dest)})

    async def _check_caption_url(req: ExportRequest) -> None:
        """Refuse (400) a ``caption_url`` the hand-off would refuse, before the export runs.

        The same checks the hand-off makes when the manifest is sent (which
        makes them again then): the host must be listed in
        ``ARGUS_CURATOR_CAPTION_ALLOWED_HOSTS``, public or not, and its address must
        pass :func:`argus_cortex.net.check_url`. The detail names the host only,
        never the URL.
        """
        if not (req.caption_url and req.write_manifest):
            return
        if (problem := export.caption_url_problem(req.caption_url)) is not None:
            raise HTTPException(status_code=400, detail=f"caption_url refused: {problem}")
        try:
            await asyncio.to_thread(check_url, req.caption_url, allow_hosts=export.caption_allowed_hosts())
        except UrlRefused as exc:
            raise HTTPException(
                status_code=400,
                detail=f"caption_url refused: {exc} (an internal host must be listed in {export.CAPTION_HOSTS_ENV})",
            ) from None

    def _drop_moved(summary: ScanSummary, moved: list[str]) -> None:
        """After a move export, drop the moved images from the cached scan, as delete does.

        Their sources are gone, so a cached row would point thumbnails and a
        re-export at files that no longer exist. Only rows whose transfer
        succeeded go. Blocking (the near-duplicate regroup is O(n^2)): call it
        off the event loop. The files have moved either way, so a failure to
        update the cache is logged rather than failing the export.
        """
        if not moved:
            return
        try:
            # Re-read: the export can run for minutes, and saving the copy
            # loaded before it would put back rows a delete removed meanwhile.
            with cache_lock:
                current = store.load(summary.scan_id)
                if current is None:  # Deleted meanwhile: saving would bring the scan back.
                    return
                if current.is_speech:
                    speech_mod.drop_clips(current, moved)
                else:
                    scanner.drop_results(current, moved)
                store.save(current)
        except Exception as exc:
            logger.warning("export_cache_drop_failed", scan_id=summary.scan_id, error=str(exc))

    def _export_and_drop(summary: ScanSummary, req: ExportRequest, progress: Any = None) -> ExportResult:
        # A move that fails after some files left still has to drop their rows:
        # those sources are gone whatever the client hears, as with a partial delete.
        moved: list[str] = []
        try:
            return export.export_selection(summary, req, progress=progress, moved=moved)
        except Exception as exc:
            if not moved:
                raise
            # A retry cannot bring these back, so the client has to hear about them.
            raise RuntimeError(f"{exc}; {len(moved)} file(s) already left the source") from exc
        finally:
            _drop_moved(summary, moved)

    @app.post("/export", response_model=ExportResult)
    async def run_export(req: ExportRequest) -> ExportResult:
        summary, req = _validate_export(req)
        await _check_caption_url(req)
        try:
            return await asyncio.to_thread(_export_and_drop, summary, req)
        except SplitError as exc:  # raised before anything is transferred
            raise HTTPException(status_code=400, detail=f"split refused: {exc}") from None
        except ConsentRefused as exc:  # so is this
            raise HTTPException(status_code=400, detail=f"consent refused: {exc}") from None
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"export failed: {exc}") from exc

    @app.post("/export/stream")
    async def run_export_stream(req: ExportRequest) -> StreamingResponse:
        """Same as POST /export, but streams file-transfer progress over SSE.

        Emits ``event: progress`` frames ({phase: "transferring", done, total})
        as files are copied, then one ``event: complete`` frame carrying the
        ExportResult, or ``event: error``.
        """
        summary, req = _validate_export(req)
        await _check_caption_url(req)

        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        _DONE = "__done__"

        def on_progress(payload: dict[str, Any]) -> None:
            events.put(("progress", payload))

        def run() -> None:
            try:
                result = _export_and_drop(summary, req, progress=on_progress)
                events.put(("complete", result.model_dump(mode="json")))
            except Exception as exc:
                events.put(("error", {"detail": f"export failed: {exc}"}))
            finally:
                events.put((_DONE, None))

        worker = threading.Thread(target=run, name="curator-export", daemon=True)
        worker.start()

        async def event_stream() -> Any:
            while True:
                kind, payload = await asyncio.to_thread(events.get)
                if kind == _DONE:
                    break
                yield f"event: {kind}\ndata: {json.dumps(payload)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
