---
status: proposed
date: 2026-12-09
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [pose, wire, cortex]
---

# 0015. Read argus-puppet's wire through argus-cortex's `pose_wire`, not a local parser

## Context and problem

[ADR 0011](0011-take-body-pose-from-argus-puppet-over-http.md) read puppet's `PoseResult` and `PoseSetStats` with a
tolerant local parser in `bodypose.py`. Curator, proof, lens, darkroom and mint each had such a parser, and each one
accepted something different. argus-cortex 0.20 moved puppet's wire models into `argus_cortex.pose_wire`
(`puppet_version` 1.4) so every reader validates one contract (argus-puppet#1). Those models are stricter than
curator's parser: they refuse impossible keypoints, an inconsistent `primary`, and pair or cluster counts that don't
add up.

This ADR replaces only 0011's parser clause. The rest of 0011 still holds: the stage never fails a scan, keypoints are
memory-only, and a set over the caps is never truncated.

## Decision drivers

- One contract for every puppet reader, owned by argus-puppet and published by cortex (cortex `pose_wire` docstring,
  CHANGELOG 0.20.0).
- Curator's rule against local copies of a cortex helper (`tests/test_cortex_reuse.py`).

## Considered options

1. **Validate against `pose_wire.PoseResult` / `PoseSetStats`, and keep two tolerances at curator's edge.** Chosen.
2. **Keep the local parser.** Rejected: it is a sixth reading of a contract cortex now states once.

## Decision

`bodypose.parse_pose` and `bodypose.apply_stats` validate puppet's answers as cortex's `PoseResult` and
`PoseSetStats`. A validation or version error becomes `PoseCheckFailed` naming the field, never its value: a failed
image for `/pose`, or `ScanSummary.pose.skipped` for `/stats`. A malformed `/stats` answer is refused whole, never
read in part. Curator keeps two tolerances before validating:

- A label value this build doesn't know reads `unknown`, so a later 1.y label doesn't fail every image.
- `/stats` receives puppet's own JSON, trimmed to the primary person, so fields curator doesn't know still reach it.

`BodyStance`, `BodyArms` and `BodyFacing` are cortex's `Stance`, `Arms` and `Facing`.

## Consequences

- Good: curator refuses exactly what proof, lens and the other readers refuse. A wire change is made once, in cortex.
- Bad: a `/stats` answer with one malformed item no longer gives a partial clustering; the scan is not clustered and
  says why.

## When to revisit

When puppet's wire goes to major 2, or when cortex's models gain their own handling of unknown label values.

## Sources

- argus-cortex CHANGELOG 0.20.0 (`pose_wire`), argus-puppet#1.
- `src/argus_curator/bodypose.py`, `tests/test_bodypose.py`.
