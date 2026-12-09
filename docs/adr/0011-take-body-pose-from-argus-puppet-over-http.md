---
status: accepted
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [pose, boundaries, wire]
---

# 0011. Take body pose from argus-puppet over HTTP, and never let it fail a scan

## Context and problem

Phase 3 of argus-puppet's epic (smk762/argus-puppet#1) asked for body pose in curator, so argus-studio and argus-cull
can show how much of a selection is the same pose (#221, "What and why"). Pose estimation is argus-puppet's capability
in the suite, and curator already calls detector servers over HTTP
([ADR-0001](0001-call-nudenet-over-http-never-import-it.md); cortex ADR-0002).

## Decision drivers

- Curator "speaks puppet's wire and nothing else. It never imports `argus_puppet`" (#221).
- Pose is a curation aid, not a safety check: a down or misbehaving puppet must not cost the scan (#221, "Behaviour
  when puppet is unset, down, or 1.0").
- Images go only where an operator pointed them: the URL is env-only, as for NudeNet (#221; #24).
- Keypoints are body data; only labels and cluster ids are needed downstream
  ([ADR-0005](0005-hold-biometric-vectors-in-memory-only.md); #221).

## Considered options

1. **An opt-in stage calling puppet's `POST /pose` per image and one `POST /stats` per scan, through a tolerant local
   parser.** Chosen (#221).
2. Other options are not recorded.

## Decision

The stage runs whenever a puppet URL is configured (curator's `ARGUS_CURATOR_PUPPET_URL`, else the suite-wide one,
[ADR-0012](0012-find-servers-through-cortex-peer-urls.md)); a scan can opt out or require it. It runs after faces and
the prefilter, sends the primary face as a `face=` hint turned into puppet's EXIF-upright frame, then one `/stats` over
the whole scan for scan-level clusters; the UIs count selection-level shares (#221). A local parser reads `PoseResult`
/ `PoseSetStats`, ignores unknown fields and requires `puppet_version` major 1 (replaced by argus-cortex's
`pose_wire` models: [ADR 0015](0015-read-puppets-wire-through-cortex-pose-wire.md)); HTTP goes through cortex's
`moderation._http` helpers (#221). A failed image keeps null with `pose_check: "failed"`, puppet is given up on after
8 failures with no success, a garbled `/stats` keeps the labels, and a set over puppet's caps is not sent and not
truncated: `ScanSummary.pose.skipped` says why (#221). Keypoints are dropped after `/stats` (#221).

## Consequences

- Good: no import of puppet; a down puppet leaves the scan intact (`tests/test_bodypose.py`, 38 cases, #221).
- Good: manifest rows gain `pose_labels` and `pose_cluster` (manifest 2.7) (#221).
- Bad: a scan over the set cap gets labels but no clusters (#221).
- Bad: Studio and Cull panels, forge, and `.pose.json` sidecars were left for later (#221, "Follow-ups").

## When to revisit

When puppet's wire moves to major 2. Not otherwise recorded.

## Sources

- smk762/argus-puppet#1 (the epic, Phase 3).
- smk762/argus-curator#221 (the stage, its failure rules, caps and fields).
- smk762/argus-curator#24 (env-only URLs, the precedent).
- `CLAUDE.md` "Facts the code doesn't show" (body pose is argus-puppet's) and the puppet rows of "Must never happen".
- `docs/body-pose.md`.
