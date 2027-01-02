# Docker and the GPU

## Docker

```bash
docker compose up --build
```

Builds the CUDA image and gives it the GPU (it needs the NVIDIA container
runtime). On a host without it, add the CPU override in `.env`
(`COMPOSE_FILE=docker-compose.yaml:docker-compose.cpu.yaml`): it builds the CPU
image and drops the GPU reservation, which would otherwise stop `docker compose
up`. `CURATOR_GPU=0` alone builds the CPU image but keeps the reservation. The
API is published on `127.0.0.1` unless `CURATOR_BIND` says otherwise
(`0.0.0.0` for a UI or peer on another host). The image binds `0.0.0.0` inside the
container, so every write route, `GET /image` and `GET /thumb` answer `503` until `.env` sets `ARGUS_CURATOR_API_TOKEN`,
whatever `CURATOR_BIND` says ([API token](http-api.md#api-token)). The other reads
(`/scans`, `/folders`, `/scan/{id}`, `/health`) need no token. Binding
`CURATOR_BIND=0.0.0.0` therefore exposes the dataset's listings and scan data, not its
images, to anyone who can reach the port, so open it to trusted hosts only. That is the
[ADR 0014](adr/0014-require-a-service-token-for-write-routes-off-loopback.md) and
[ADR 0017](adr/0017-require-the-service-token-for-image-reads.md) trade-off, and the `Host` check still refuses a DNS name that is not in
`ARGUS_CURATOR_TRUSTED_HOSTS`. Releases
publish both: `ghcr.io/smk762/argus-curator:<version>` (CPU) and
`:<version>-gpu` / `:latest-gpu`. The GPU image installs `[gpu]`, with the CUDA
13 and cuDNN 9 libraries as NVIDIA's pip wheels on the python-slim base, so the
host driver must support CUDA 13. It is about 5.5 GB, against 1.6 GB for CPU.

Bind-mounts a dataset into `/data/images`, an output dir into `/data/out`, and
persists the scan cache + InsightFace model downloads across rebuilds. A
converted MiVOLO model under `~/.cache/argus_curator/models/` is
picked up through the same cache mount.

## Sharing the GPU

On CUDA, curator takes argus-cortex's host-wide GPU lease (`argus_cortex.gpu`)
around each image it runs a model on: InsightFace with MiVOLO,
Places365 (per batch) and Fashionpedia, plus a larger ask when a model loads.
It is what the GPU image (`:<version>-gpu`, the compose default) runs.
The lease is taken per image, so argus-lens, or a `POST /faces` from
argus-darkroom, can use the card between a scan's images. It is never taken on
CPU, or when `device="cuda"` but onnxruntime has no CUDA provider (sessions
would only run on CPU anyway). InsightFace's pack download happens before the
load lease, so a cold start does not hold the GPU while weights hit the disk.

- With a broker URL set it is the broker's fallback (below). On a host with no
  broker, `ARGUS_GPU_COORDINATOR=lease` turns it on alone; unset, with no broker
  URL, nothing is gated. Every argus process on the
  host must name the same `ARGUS_GPU_LEASE_PATH` on a shared directory.
  Containers have their own `/tmp`, so compose mounts `ARGUS_GPU_LOCK_DIR`
  (`/run/argus-gpu` on the host) at `/run/argus-gpu` and uses
  `/run/argus-gpu/argus-gpu.lock`; argus-lens must mount the same host
  directory and use the same file. See [The lock directory](#the-lock-directory).
- With the `[gpu]` extra (which brings NVML), the lease also waits until the card
  has the memory a model needs free, counted across every process on it, so
  ComfyUI or an Ollama-backed SingGuard on the same GPU are included. The
  amounts are rough, per model (`runtime.VRAM_MB`).
- `ARGUS_GPU_LEASE_TIMEOUT_S` (300) caps the wait. A scan that cannot get the GPU
  in time fails, rather than skipping an image's faces, and the server answers
  503 with `Retry-After: 5` (the streaming scan drops any partial cache).
  `POST /faces` waits at most 30 s and then answers the same 503. `GET /health`
  reports `gpu_coordinator`.
- `pip install "argus-curator[gpu]"` can still pull CPU `onnxruntime` via
  InsightFace. If `CUDAExecutionProvider` is missing, uninstall `onnxruntime`
  and reinstall `onnxruntime-gpu` (the GPU image does this and fails the build
  if CUDA is still absent).

## The lock directory

The host lock lives in `/run/argus-gpu`, owned `root:argus` (gid 8120) with mode
`2770`, as argus-cortex keeps it ([cortex docs/gpu.md](https://github.com/smk762/argus-cortex/blob/dev/docs/gpu.md),
ADR-0014). The setgid bit gives the lock file group `argus`, and cortex makes it
`0660`. Compose adds the container to that group (`group_add: "8120"`). `/run`
is emptied at boot, so a tmpfiles.d line makes the directory:

```sh
echo 'd /run/argus-gpu 2770 root argus -' | sudo tee /etc/tmpfiles.d/argus-gpu.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/argus-gpu.conf
```

Create the group first if the host lacks it: `sudo groupadd --gid 8120 argus`.
`/run/argus-gpu` is the only supported layout. A directory every user can write
to (the old `/tmp/argus-gpu`, mode `1777`) is unsupported: any local account
could take or remove the lock and stall every GPU job on the host. Cortex still
takes a lock there and logs a warning, so an unmigrated host keeps running, but
curator's compose, docs and tests assume `/run/argus-gpu`. Move before you next
upgrade curator.

**Moving from `/tmp/argus-gpu`.** Make `/run/argus-gpu` as above. Set
`ARGUS_GPU_LOCK_DIR=/run/argus-gpu` in `.env` if it named `/tmp/argus-gpu` (the
compose default is now `/run/argus-gpu`). Every GPU service on the host
(curator, lens, forge, retina's `singguard` and `faces`) must name the same
directory, so switch them together, restart them, then remove `/tmp/argus-gpu`
and any tmpfiles.d line that made it.

## How much VRAM curator holds

ONNX Runtime keeps the GPU memory a session's arena reserves and never hands it
back, so what curator holds is the most any session has needed, not what it uses
now. Two settings keep that high-water mark close to the lease asks
(`runtime.VRAM_MB`):

- Every CUDA session (curator's own, plus InsightFace's face pack and body
  detector) grows its arena only by what an allocation asks
  (`arena_extend_strategy=kSameAsRequested`), up to a per-session cap
  (`gpu_mem_limit`). `ARGUS_CURATOR_GPU_MEM_LIMIT_MB` sets the cap (default
  1024). A session that needs more fails that image's check rather than taking
  the card.
- MiVOLO and FairFace run one face per pass (`runtime.ATTRIBUTE_BATCH`), so
  a crowd shot needs no more memory per pass than a portrait. A MiVOLO pass of
  8 faces overruns a 1 GB arena.

On release, each lease reports the VRAM the process holds as `peak_vram_mb`, so
iris's leases table shows the real figure. NVML lists processes by host PID, so
inside a container curator finds itself only with `pid: host` in compose.
Without it nothing is reported, and the leases work the same.

That report is optional, and compose leaves `pid: host` out. It costs isolation:
the container shares the host's process namespace, so it sees every process on
the host and their command lines, and can read the environment of, and signal,
any process its user owns. Curator runs as uid 1000, so that is every process
uid 1000 owns on the host. Add it only on a host where that is acceptable.

## The argus-iris GPU broker

[argus-iris](https://github.com/smk762/argus-iris) is the suite's GPU lease
broker. It decides whether a GPU job may start now, on which node, and what
must be unloaded first. It never runs the work. With `ARGUS_GPU_BROKER_URL`
set, curator asks iris for each lease instead of taking the host lock
(argus-cortex's `BrokerCoordinator`; zero-config from cortex 0.15):

| Variable | Value |
|---|---|
| `ARGUS_GPU_BROKER_URL` | `http://<GPU_HOST>:8120` |
| `ARGUS_GPU_BROKER_TOKEN` | the suite's shared caller token. Put it in the suite file (`~/.config/argus/suite.env`, mode 600; for the container, `/etc/argus/suite.env`, `root:argus`, mode 640, which compose mounts) or the host's `.env`, never in a repo. |
| `ARGUS_GPU_BROKER_FALLBACK` | `lease` (default) or `none` |

The URL and the token are all it takes. Leave `ARGUS_GPU_COORDINATOR` unset
(an explicit `lease` or `none` wins over the URL). The tenant and its kinds come
from [`gpu-tenant.yaml`](../gpu-tenant.yaml), which the image has at
`/app/gpu-tenant.yaml`, where cortex looks for it. The server registers it with
iris at startup, keeps it registered, and signs off at shutdown; registration
never holds up startup. The CLI registers with its first lease.

The manifest declares curator's kinds of GPU work:
`faces`, `scenes`, `garments`, `embeddings`, and for [speech scans](speech.md) `mos` (DNSMOS) and
`speakers` (the ECAPA-TDNN speaker embeddings), with each one's footprint from
`runtime.VRAM_MB` (`vram_mb` is the load ask plus one image's (or one speech pass's) run ask,
`model_mb` the load ask). Each lease names its model as the kind. Scans take
the kinds' `batch` priority. `POST /faces`, which darkroom waits on, asks for
`interactive`. A test checks that the manifest validates as cortex's
`TenantManifest`. The manifest pins `node` to the host curator runs on.
Change it if curator runs on another node.

The broker client fails open. If iris cannot be reached or answers 5xx, the
lease comes from `ARGUS_GPU_BROKER_FALLBACK`: the host lock described above, so
compose's lock mount is still needed. Today iris has no lease routes, so every
lease falls back. A refusal from iris (`GpuLeaseRefused`) fails a scan or
`POST /faces` with the same 503 and `Retry-After: 5` as a timeout.
`POST /faces` caps both the broker's wait and its fallback's at 30 s.
`GET /health` reports `gpu_coordinator: broker`.

Curator does not offer the resident contract yet (`/admin/unload|wake`), so
iris cannot unload its models to free memory.
