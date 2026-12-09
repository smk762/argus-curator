---
status: proposed
date: 2026-12-05
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [deploy, compose, network, gpu]
---

# 0013. Publish the API on loopback unless `.env` opens it, and drop the GPU by a compose override

## Context and problem

`docker-compose.yaml` published `:8101` as `"${CURATOR_PORT:-8101}:8101"`, which listens on every host interface. The
API acts on the mounted dataset: `POST /scan/{id}/delete`, `DELETE /scan/{id}`, `POST /upload`, and exports. The only
thing between a LAN client and those routes was the cortex write-guard, which gates writes on `Origin` (auditor pack
argus-curator-264d5b3fd4).

The same file always reserved an nvidia device. `CURATOR_GPU=0` built the CPU image, but the reservation stayed, so
`docker compose up` failed on a host with no NVIDIA container runtime, the one host the CPU build is for (auditor pack
argus-curator-0ff0bd3ad7).

## Decision drivers

- A service that can delete source files should not listen on the LAN unless an operator chose that.
- A UI or peer on another host (argus-cull, argus-iris's directory) must still be able to reach curator with a
  one-line change.
- The GPU host stays the default: nobody running the GPU image should have to change anything.

## Considered options

1. **Publish on `${CURATOR_BIND:-127.0.0.1}`; `CURATOR_BIND=0.0.0.0` opens it.** Chosen.
2. **Hard-code `127.0.0.1`.** Rejected: a LAN deployment would have to edit the compose file.
3. **Keep `0.0.0.0` and rely on the write-guard.** Rejected: the guard alone is the barrier, and reads (thumbnails of
   the dataset) stay open to the LAN.

For the GPU:

1. **A `docker-compose.cpu.yaml` override that sets `GPU: "0"` and `deploy: !reset {}`, added through `COMPOSE_FILE`.**
   Chosen: the GPU stays the default.
2. **A `docker-compose.gpu.yaml` override that adds the reservation.** Rejected: an existing GPU `.env` without
   `COMPOSE_FILE` would silently lose the GPU.
3. **`count: ${...:-all}`, with 0 for CPU.** Rejected: the device request, and with it the driver lookup, stays.

## Decision

The port is published on `${CURATOR_BIND:-127.0.0.1}:${CURATOR_PORT:-8101}:8101`. `.env.example` documents
`CURATOR_BIND=0.0.0.0` for a UI or peer on another host. `docker-compose.cpu.yaml` builds the CPU image with no GPU
reservation. `.env.example` and `docs/gpu.md` give it as
`COMPOSE_FILE=docker-compose.yaml:docker-compose.cpu.yaml`.

## Consequences

- Good: a fresh deployment exposes nothing beyond the host, and a CPU host starts with one `.env` line.
- Bad: behaviour change. A deployment reached from another host stops being reachable on its next
  `docker compose up` until `.env` sets `CURATOR_BIND=0.0.0.0`. The CHANGELOG says so under "For operators".
- Bad: `!reset` needs Docker Compose 2.24 or later.
