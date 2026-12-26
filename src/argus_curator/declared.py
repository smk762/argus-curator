"""Every variable curator reads, declared once (cortex ADR-0010). ``.env.example`` is generated from :data:`SETTINGS`
(``make env-example``), and CI fails when the two differ.

Curator's own variables are ``ARGUS_CURATOR_<NAME>``; the bare ``CURATOR_<NAME>`` ones they replace are still read,
with a deprecation warning. Each value comes from the process environment, else the Argus suite file. What keeps its
name:

* cortex's and its peers' (``ARGUS_GPU_*``, ``ARGUS_PLAIN_HTTP_KEY_HOSTS``, ``ARGUS_LENS_API_TOKEN``, ...);
* what docker-compose.yaml reads, not curator (``CURATOR_PORT``, ``CURATOR_BIND``, ``CURATOR_GPU``).

A detector server's URL is declared here but read with :func:`argus_curator.remote.peer_base`, which also knows the
suite-wide ``ARGUS_<PEER>_URL`` and ``off``.
"""

from __future__ import annotations

from typing import Any

from argus_cortex.settings import Setting, service_env

_SERVER = "Server"
_DOCKER = "Docker (read by docker-compose.yaml, not by curator)"
_STATE = "State"
_HANDOFF = "Handoff to argus-lens (optional)"
_RULE = "Under-18 rule"
_GPU = "GPU sharing (docs/gpu.md)"
_NUDITY = "Nudity check (argus-retina, docs/nudity.md)"
_WATERMARK = "Watermark detector (argus-retina, docs/crops.md)"
_GUARD = "SingGuard policy check (docs/policy-check.md)"
_PUPPET = "Body pose (argus-puppet, docs/body-pose.md)"
_STT = "Speech-to-text (argus-echo, docs/speech.md)"
_MODELS = "Local ONNX models"


def _curator(name: str, help: str, *aliases: str, **kw: Any) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(service_env("curator", name), help, aliases=aliases, **kw)


def csv(setting: Setting) -> list[str]:
    """The comma-separated values of *setting*, stripped; empty when unset."""
    return [v.strip() for v in (setting.get() or "").split(",") if v.strip()]


# ── Server ───────────────────────────────────────────────────────────
API_TOKEN = _curator(
    "API_TOKEN",
    "Bearer token every write route needs (scan, select, faces, upload, delete, export, cancel, purge):\n"
    "`Authorization: Bearer <token>`. REQUIRED for Docker: the container binds 0.0.0.0, so with it unset those\n"
    "routes answer 503, even with the port published on 127.0.0.1 only. Reads (GET) need none. Callers\n"
    "(argus-studio, argus-cull, argus-mint, argus-mask) send the same value; the suite file is the place for it\n"
    "when they share a host. Host .env or the suite file only. Make one with `openssl rand -hex 32`.",
    secret=True,
    section=_SERVER,
)
SCAN_ROOT = _curator(
    "SCAN_ROOT",
    "Root that scan, thumb and upload paths resolve under, as `serve --source-root`. Unset: those routes refuse.\n"
    "Docker: the HOST folder mounted at /data/images (default ./data); the container's own value is set for it.",
    "CURATOR_SOURCE_PATH",
    example="/data/images",
    section=_SERVER,
)
EXPORT_ROOT = _curator(
    "EXPORT_ROOT",
    "Root that export destinations resolve under, as `serve --export-root`. Unset: exports refuse.\n"
    "Docker: the HOST folder mounted at /data/out (default ./out); docker-compose.yaml's older name for that folder,\n"
    "CURATOR_OUTPUT_PATH, still works there.",
    "CURATOR_EXPORT_PATH",
    example="/data/out",
    section=_SERVER,
)
ALLOW_MOVE = _curator(
    "ALLOW_MOVE",
    '1 permits destructive mode="move" exports, as `serve --allow-move`. A mistyped value stops the start.\n'
    "Docker: uncomment its line in docker-compose.yaml.",
    "CURATOR_ALLOW_MOVE",
    example="1",
    section=_SERVER,
)
ALLOW_DELETE = _curator(
    "ALLOW_DELETE",
    "1 lets POST /scan/{id}/delete remove any scanned image, as `serve --allow-delete`. Unset: only an image that\n"
    "is under-18 exposed. A mistyped value stops the start. Docker: add it to docker-compose.yaml's environment.",
    "CURATOR_ALLOW_DELETE",
    example="1",
    section=_SERVER,
)
DEVMODE = _curator(
    "DEVMODE",
    "1 says this is your own box: any scanned image can be deleted, as with the variable above.\n"
    "Docker: add it to docker-compose.yaml's environment.",
    "CURATOR_DEVMODE",
    example="1",
    section=_SERVER,
)
CORS_ORIGINS = _curator(
    "CORS_ORIGINS",
    "Comma-separated browser origins allowed to call the API, as `serve --cors-origin`. With `serve --cors` (the\n"
    "Docker image) and this unset: localhost:3000. Docker: uncomment its line in docker-compose.yaml.",
    "CURATOR_CORS_ORIGINS",
    example="https://studio.example.com",
    section=_SERVER,
)
TRUSTED_HOSTS = _curator(
    "TRUSTED_HOSTS",
    "DNS names this server is reached by (comma-separated, no port), as `serve --trusted-host`. A request with any\n"
    "other name in Host is refused; IP addresses and localhost need no entry.",
    "CURATOR_TRUSTED_HOSTS",
    example="<UI_HOSTNAME>",
    section=_SERVER,
)
MAX_UPLOAD_MB = _curator(
    "MAX_UPLOAD_MB",
    "Largest single file POST /upload (and a multipart POST /faces) accepts, in MiB. A larger one is refused with 413.",
    "CURATOR_MAX_UPLOAD_MB",
    default="50",
    section=_SERVER,
)

# ── Docker: compose's own variables ──────────────────────────────────
PORT = Setting("CURATOR_PORT", "Host port the API is published on.", default="8101", section=_DOCKER)
BIND = Setting(
    "CURATOR_BIND",
    "Host address the port is published on. Loopback by default, since the API writes to and deletes from the\n"
    "dataset; 0.0.0.0 publishes it on the LAN for a UI or peer on another host. Reads need no token: anyone who can\n"
    "reach the port can then list the scans and view the images.",
    default="127.0.0.1",
    section=_DOCKER,
)
GPU_BUILD = Setting(
    "CURATOR_GPU",
    "1 builds the CUDA image, 0 the CPU one (the GPU reservation stays: see COMPOSE_FILE).",
    default="1",
    section=_DOCKER,
)
COMPOSE_FILE = Setting(
    "COMPOSE_FILE",
    "A host with no NVIDIA container runtime: the CPU image, with no GPU reservation.",
    example="docker-compose.yaml:docker-compose.cpu.yaml",
    section=_DOCKER,
)

# ── State ────────────────────────────────────────────────────────────
CACHE_DIR = _curator(
    "CACHE_DIR",
    "On-disk scan cache (keyed by scan_id) used for pagination and export by id. Unset:\n"
    "~/.cache/argus_curator/scans (docker-compose.yaml sets the container's own).",
    "CURATOR_CACHE_DIR",
    example="/var/cache/argus_curator/scans",
    section=_STATE,
)

# ── Handoff ──────────────────────────────────────────────────────────
CAPTION_ALLOWED_HOSTS = _curator(
    "CAPTION_ALLOWED_HOSTS",
    "An export hands its manifest to argus-lens only when the request names lens's endpoint in `caption_url`, and\n"
    "only to a host listed here, public or not: comma-separated `host` (any port) or `host:port`. Unset: the\n"
    "hand-off is off, and an export with a caption_url is refused with 400.",
    "CURATOR_CAPTION_ALLOWED_HOSTS",
    example="lens:8100",
    section=_HANDOFF,
)
LENS_API_TOKEN = Setting(
    "ARGUS_LENS_API_TOKEN",
    "Lens's service token, sent with the hand-off. The suite-wide name: one suite-file line configures lens and its\n"
    "callers.",
    secret=True,
    section=_HANDOFF,
)
# Not an alias of the one above: curator has always read this one first (export.py).
LENS_LEGACY_API_TOKEN = Setting(
    "LENS_API_TOKEN",
    "Lens's older name for the same token. When set, it is sent instead of the one above.",
    secret=True,
    section=_HANDOFF,
)
PLAIN_HTTP_KEY_HOSTS = Setting(
    "ARGUS_PLAIN_HTTP_KEY_HOSTS",
    "Hosts a service token may be sent to over plain http, comma-separated; loopback needs none. lens:8100 over\n"
    "http needs `lens`, and argus-puppet's host is listed the same way.",
    example="lens",
    section=_HANDOFF,
)

# ── Under-18 rule ────────────────────────────────────────────────────
MINOR_EXPOSED = _curator(
    "MINOR_EXPOSED",
    "frame: a MiVOLO age under 18 and any exposure in the frame exclude the image. overlap: the exposure must also\n"
    "sit on the young person's box. Any other value stops the server starting.",
    default="frame",
    section=_RULE,
)

# ── GPU sharing: cortex's names, shared by every GPU service ─────────
GPU_BROKER_URL = Setting(
    "ARGUS_GPU_BROKER_URL",
    "The GPU broker (e.g. http://<GPU_BROKER_HOST>:8120). The URL and the token are all it takes: curator asks it\n"
    "for each lease, as a kind declared in gpu-tenant.yaml, which it registers at startup; when the broker cannot\n"
    "be reached the lease comes from the host lock below. Both can live in the suite file instead, shared by every\n"
    "service on the host.",
    section=_GPU,
)
GPU_BROKER_TOKEN = Setting(
    "ARGUS_GPU_BROKER_TOKEN",
    "The suite's shared caller token; the suite file or this host's .env only.",
    secret=True,
    section=_GPU,
)
GPU_COORDINATOR = Setting(
    "ARGUS_GPU_COORDINATOR",
    "Override for a host with no broker: `lease` takes the host lock alone. Leave it unset when a broker URL is\n"
    "set, since an explicit value wins over the URL.",
    example="lease",
    section=_GPU,
)
GPU_LOCK_DIR = Setting(
    "ARGUS_GPU_LOCK_DIR",
    "Docker: the host directory holding the host lock (argus_cortex.gpu). Every argus service on the host must\n"
    "mount this same directory and use the same lock file in it, /run/argus-gpu/argus-gpu.lock inside the\n"
    "container. Create it root:argus 2770 at boot:\n"
    "echo 'd /run/argus-gpu 2770 root argus -' | sudo tee /etc/tmpfiles.d/argus-gpu.conf\n"
    "then sudo systemd-tmpfiles --create /etc/tmpfiles.d/argus-gpu.conf",
    default="/run/argus-gpu",
    section=_GPU,
)
GPU_LEASE_TIMEOUT_S = Setting(
    "ARGUS_GPU_LEASE_TIMEOUT_S",
    "Longest a model waits for the GPU before the scan fails, in seconds. docker-compose.yaml sets 300.",
    example="300",
    section=_GPU,
)
GPU_MEM_LIMIT_MB = _curator(
    "GPU_MEM_LIMIT_MB", "Memory cap of each CUDA session's arena, in MB.", default="1024", section=_GPU
)

# ── Nudity ───────────────────────────────────────────────────────────
NUDENET_URL = _curator(
    "NUDENET_URL",
    "NudeNet 640m, e.g. http://<LAN_HOST>:8130. Use the host's IP from inside a container: its own hostname may\n"
    "resolve to loopback. Docker: unset means the bundled nudenet service.\n"
    "This and each server URL below is curator's own name for the server and wins over the suite-wide one in the\n"
    "suite file (here ARGUS_NUDENET_URL). `off` turns a suite-wide server off for curator.",
    section=_NUDITY,
)
NUDENET_TIMEOUT = _curator("NUDENET_TIMEOUT", "Seconds one NudeNet call may take.", default="30", section=_NUDITY)
NUDENET_WORKERS = _curator("NUDENET_WORKERS", "NudeNet calls in flight at once.", default="4", section=_NUDITY)
ERAX_URL = _curator(
    "ERAX_URL",
    "EraX-NSFW, a second opinion where NudeNet finds no exposure, e.g. http://<LAN_HOST>:8131. Else the suite-wide\n"
    "ARGUS_ERAX_URL.",
    section=_NUDITY,
)
ERAX_TIMEOUT = _curator("ERAX_TIMEOUT", "Seconds one EraX call may take.", default="30", section=_NUDITY)
ERAX_WORKERS = _curator("ERAX_WORKERS", "EraX calls in flight at once.", default="4", section=_NUDITY)

# ── Watermark ────────────────────────────────────────────────────────
WATERMARK_URL = _curator(
    "WATERMARK_URL",
    "The detector behind --detect-watermarks, e.g. http://<LAN_HOST>:8132. Else the suite-wide ARGUS_WATERMARK_URL.",
    section=_WATERMARK,
)
WATERMARK_TIMEOUT = _curator(
    "WATERMARK_TIMEOUT", "Seconds one watermark call may take.", default="60", section=_WATERMARK
)
WATERMARK_WORKERS = _curator("WATERMARK_WORKERS", "Watermark calls in flight at once.", default="2", section=_WATERMARK)

# ── SingGuard ────────────────────────────────────────────────────────
SINGGUARD_URL = _curator(
    "SINGGUARD_URL",
    "The SingGuard server, e.g. http://<AGENT_HOST>:9150. Else the suite-wide ARGUS_SINGGUARD_URL. Once set, every\n"
    "scan is checked unless it opts out.",
    section=_GUARD,
)
SINGGUARD_TIMEOUT = _curator("SINGGUARD_TIMEOUT", "Seconds one SingGuard call may take.", default="90", section=_GUARD)
SINGGUARD_WORKERS = _curator("SINGGUARD_WORKERS", "SingGuard calls in flight at once.", default="2", section=_GUARD)
SINGGUARD_THINKING = _curator(
    "SINGGUARD_THINKING",
    "The mode a scan runs in when its request names none. cascade: fast on every frame, slow only on what fast flags.",
    default="cascade",
    section=_GUARD,
)
SINGGUARD_THINKING_ALLOWED = _curator(
    "SINGGUARD_THINKING_ALLOWED",
    "Comma-separated modes a request may name; it must include the default mode. Unset: every mode.",
    example="fast,cascade",
    section=_GUARD,
)
SINGGUARD_CONTEXT = _curator(
    "SINGGUARD_CONTEXT",
    "What the scan already knows, sent with each image as recorded context: any of age, folder, caption, scene,\n"
    "nsfw, garments. Unset: the image alone, except in Docker, where docker-compose.yaml sets\n"
    "age,folder,caption,scene (blank there sends the image alone).",
    example="age,folder,caption,scene",
    section=_GUARD,
)
SINGGUARD_POLICY_FILE = _curator(
    "SINGGUARD_POLICY_FILE",
    "A text file whose rules replace SingGuard's own in the default policy. Unset: SingGuard's.",
    section=_GUARD,
)
GUARD_JUDGE_URL = _curator(
    "GUARD_JUDGE_URL",
    "A self-hosted Ollama that judges a frame SingGuard's slow reasoning gave no verdict on (HTTP 500/502), e.g.\n"
    "http://<LAN_HOST>:11434; its verdict is recorded as the judge's. Else the suite-wide ARGUS_GUARD_JUDGE_URL.",
    section=_GUARD,
)
GUARD_JUDGE_MODEL = _curator(
    "GUARD_JUDGE_MODEL", "The judge's vision model.", default="qwen3-vl:8b-instruct", section=_GUARD
)
GUARD_JUDGE_TIMEOUT = _curator("GUARD_JUDGE_TIMEOUT", "Seconds one judge call may take.", default="120", section=_GUARD)

# ── Body pose ────────────────────────────────────────────────────────
PUPPET_URL = _curator(
    "PUPPET_URL",
    "argus-puppet, e.g. http://<PUPPET_HOST>:8220. Else the suite-wide ARGUS_PUPPET_URL. On for every scan once set\n"
    "(a scan opts out with pose.enabled=false); never fails a scan when puppet is down.",
    section=_PUPPET,
)
PUPPET_API_TOKEN = Setting(
    "ARGUS_PUPPET_API_TOKEN",
    "Puppet's service token, sent with each call. Over plain http, list puppet's host in ARGUS_PLAIN_HTTP_KEY_HOSTS.",
    secret=True,
    section=_PUPPET,
)
PUPPET_TIMEOUT = _curator("PUPPET_TIMEOUT", "Seconds one puppet call may take.", default="60", section=_PUPPET)
PUPPET_WORKERS = _curator(
    "PUPPET_WORKERS",
    "Puppet calls in flight at once; puppet admits ARGUS_PUPPET_POSE_CONCURRENCY.",
    default="2",
    section=_PUPPET,
)
PUPPET_MAX_SET = _curator(
    "PUPPET_MAX_SET",
    "Most posed images in one /stats call; match puppet's ARGUS_PUPPET_MAX_SET_RESULTS.",
    default="5000",
    section=_PUPPET,
)
PUPPET_MAX_JSON_BYTES = _curator(
    "PUPPET_MAX_JSON_BYTES",
    "Largest /stats body, in bytes; match puppet's ARGUS_PUPPET_MAX_JSON_BYTES.",
    default="134217728",
    section=_PUPPET,
)

# ── Speech-to-text ───────────────────────────────────────────────────
STT_URL = _curator(
    "STT_URL",
    "argus-echo's whisper, e.g. http://<ECHO_HOST>:8144. Else the suite-wide ARGUS_WHISPER_URL. Once set, speech\n"
    "scans measure CER, and every passing clip is sent to it.",
    section=_STT,
)
STT_TIMEOUT = _curator("STT_TIMEOUT", "Seconds one transcription may take.", default="120", section=_STT)


# ── Models ───────────────────────────────────────────────────────────
def _model(name: str, what: str, made_by: str) -> Setting:
    return _curator(
        f"{name}_MODEL",
        f"{what}: the ONNX file `argus-curator {made_by}` writes. Unset: under ~/.cache/argus_curator/models.",
        section=_MODELS,
    )


FAIRFACE_MODEL = _model("FAIRFACE", "FairFace age and gender brackets", "fairface-convert")
MIVOLO_MODEL = _model("MIVOLO", "MiVOLO age in years", "mivolo-convert")
PLACES365_MODEL = _model("PLACES365", "Places365 scene tags", "places365-convert")
GARMENTS_MODEL = _model("GARMENTS", "Fashionpedia garment detector", "garments-convert")
EMBEDDINGS_MODEL = _model("EMBEDDINGS", "CLIP image embeddings", "embeddings-convert")
DNSMOS_MODEL = _model("DNSMOS", "DNSMOS speech quality", "dnsmos-fetch")
SPEAKER_MODEL = _model("SPEAKER", "Speaker embeddings", "speaker-fetch")
LID_MODEL = _model("LID", "Spoken language ID", "lid-convert")
VAD_MODEL = _model("VAD", "Silero voice activity", "vad-fetch")

SETTINGS: tuple[Setting, ...] = tuple(value for value in list(globals().values()) if isinstance(value, Setting))
