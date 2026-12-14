---
status: proposed
date: 2026-12-14
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [guard, singguard, gpu]
---

# 0016. Let a self-hosted judge model decide a frame SingGuard's reasoning gives no verdict on

## Context and problem

SingGuard's `slow` mode (and `cascade`'s slow half) writes its reasoning before the verdict. On a frame at a
policy's edge it can argue both sides until its token budget runs out: a film still with a pointed handgun under
`adult-cautious` (whose rule B names "weapons" while the policy also treats fiction as context) reasons for 9,896
characters at argus-retina's 2,048-token budget, and still for 19,753 characters at 4,096, without a verdict.
Decoding is greedy, so the same frame fails on every run, on argus-retina's server (HTTP 500) and on a proxy in front
of it (HTTP 502). The scan records a failed check for that frame, and a scan with a failed remote check can't be
used where every frame needs a verdict (argus-studio's recorded `/curate` demo).

## Decision drivers

- The failure is deterministic and frame-specific, not load: retrying or raising the budget doesn't help (measured
  2026-12-14 on argus-retina-singguard 0.2.1 and on the GGUF server behind dragon's `:9150`).
- `fast` mode and the `adult` policy decide the same frame in one and 21 seconds.
- A curator scan sends people's own photos; whatever decides instead must not send them off the LAN.
- GPU work on the suite's shared cards goes through argus-iris (argus-cortex's SUITE.md, "Share the GPU").

## Considered options

1. **A self-hosted vision model on Ollama judges the frame under the same policy text, and its verdict is
   recorded as the judge's.** Chosen.
2. **Claude Haiku as the judge.** Rejected: it sends the image to a cloud API.
3. **Fall back to SingGuard's `fast` verdict.** Not chosen: `fast` is the screen `cascade` exists to check, and
   recording it would hide that the slow pass never decided.
4. **Raise SingGuard's token budget.** Rejected: 4,096 tokens still looped (above).
5. **Drop the frame or the policy from the demo set.** Rejected: it hides the problem from every other scan.

## Decision

`guard_judge.py` holds the judge; `guard.FallbackClient` calls it. When a `slow` or `cascade` check answers HTTP
500 or 502 and `ARGUS_CURATOR_GUARD_JUDGE_URL` (else the suite-wide `ARGUS_GUARD_JUDGE_URL`) names a self-hosted
Ollama, curator sends the judge model (`ARGUS_CURATOR_GUARD_JUDGE_MODEL`, default `qwen3-vl:8b-instruct`) the same
image, policy text and recorded context, and asks for SingGuard's shape: a verdict and the policy's rules. The result
records `model` as the judge model and `thinking` as `judge`. Every other failure (400, 503, a timeout, an
unreachable server) fails as before; so does a policy with no text (`default` without a policy file), and an unsafe
answer that names none of the policy's rules. A URL that isn't self-hosted is refused at configuration. With the GPU
broker configured each call holds an iris lease on `ollama:<model>`, kind `guard-judge` in `gpu-tenant.yaml`.
`tests/test_guard_judge.py` covers each of these.

## Consequences

- Good: a frame SingGuard can't decide gets a verdict instead of a failed check, and the record says who decided.
- Good: images stay on the LAN, and the judge's GPU use is visible to iris.
- Bad: a second model's judgment now stands in a scan. On 16 demo frames it matched SingGuard's verdict and rule on
  15 (the 16th is the frame SingGuard loops on), but a draft prompt put a restrained-hostage still under A where
  SingGuard said B: its rules are less proven than SingGuard's.
- Bad: the 500/502 match reads the error text, as `FallbackClient`'s 400 match does; argus-retina has no distinct
  "no verdict" status to match yet.

## When to revisit

When argus-retina answers a missing verdict with its own status or error code (match that instead), or when
SingGuard's slow mode stops looping on edge frames.

## Sources

- argus-retina's log for the looping frame: `no verdict (slow, 9896 chars)` at 2,048 tokens, and 19,753 chars at
  4,096 (2026-12-14).
- argus-cortex `SUITE.md` "Share the GPU with other services" (Ollama calls lease `ollama:<model>`).
- argus-lens `gpu-tenant.yaml` kind `verify` (the same model's footprint).
- The 16-frame agreement run against argus-studio's recorded `/curate` scan (`frontend/public/curator-sample/`,
  curator 0.20.0), 2026-12-14.
