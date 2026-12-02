---
status: accepted
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, onnxruntime, performance]
---

# 0007. Cap every CUDA arena and run models in fixed-shape passes under the lease

## Context and problem

On 2026-11-21 a curator scan of 124 images held 20,610 MiB of VRAM within about 30 s while each `faces` lease asked
argus-iris for 512 MB. Once the card was full, curator's next lease queued behind memory curator itself held, and a
restart didn't help (#189).

Two causes together: ONNX Runtime's default CUDA arena (`kNextPowerOfTwo`, no `gpu_mem_limit`) grows in powers of two
and never hands memory back, and MiVOLO and FairFace took every face in an image as one batch, so each new face count
was a new, larger shape (#190, "Cause").

## Decision drivers

- A lease must describe what the process really holds, or the broker can't share the card (#189; cortex ADR-0004).
- Measured cost: one face per pass was both the smallest peak and the fastest of the options tried (#190,
  "Measurements").

## Considered options

1. **Cap every session (`kSameAsRequested` plus a per-session `gpu_mem_limit`) and run attribute models one face per
   pass.** Chosen (#190).
2. **Cap, 8 faces per pass, padded.** Rejected: 621 MiVOLO failures, every 8-face pass overran 1 GB (#190).
3. **Cap, 4 faces per pass, padded.** Rejected: higher peak (1,790 MB vs 1,470 MB) and slower (206 s vs 185 s)
   (#190).
4. **No cap, whole image per pass** (the old behaviour): the path to the 20 GB growth (#189, #190).

## Decision

`runtime.session_providers()` gives every CUDA session curator builds, InsightFace's `FaceAnalysis` and the body
detector included, `arena_extend_strategy=kSameAsRequested` and a `gpu_mem_limit` (`ARGUS_CURATOR_GPU_MEM_LIMIT_MB`,
default 1024) (#190). A model whose weights need more gets a larger cap but stays capped, as the CLIP session's
`max(limit, 2048)` does (#198). Attribute models run in fixed-size chunks (`runtime.run_batched`, one face per pass),
and later models keep the rule: a padded fixed batch of 8 for CLIP (#198), fixed windows for DNSMOS and the speaker
model (#205, #210). Sessions are built under the GPU lease, InsightFace's included, since `FaceAnalysis()` builds its
sessions in the constructor (`CLAUDE.md` row). Each lease reports `peak_vram_mb` on release, and `VRAM_MB` and
`gpu-tenant.yaml` carry measured footprints (#190).

## Consequences

- Good: measured faces peak 1,470 MB with no failures, and faster than the uncapped run (#190).
- Bad: `peak_vram_mb` is `None` in a container unless it runs with `pid: host`, since NVML lists host PIDs (#190,
  "Caveat").
- Bad: every new model needs its footprint measured and declared in `gpu-tenant.yaml`
  (`tests/test_gpu_lease.py::test_gpu_tenant_manifest_declares_every_leased_model`).

## When to revisit

Not recorded.

## Sources

- smk762/argus-curator#189 (the 20 GB incident).
- smk762/argus-curator#190 (the cap, per-face passes, measurements, peak reporting).
- smk762/argus-curator#198, #205, #210 (later models under the same rule).
- `CLAUDE.md` "Must never happen" (the GPU-lease and capped-arena rows).
- `docs/gpu.md`.
- [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md).
