---
status: accepted
date: 2026-11-10
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [privacy, biometrics, scan-cache]
---

# 0005. Hold biometric vectors in memory only; persist plain distances, and purge with the scan

## Context and problem

From November 2026 curator computes vectors that identify a person or summarise a set: face embeddings and reference
centroids (#130, #133), CLIP image embeddings (#188), speaker embeddings and per-window voice embeddings (#187, #217),
and body-pose keypoints (#221). The scan cache is JSON on disk and `GET /scan/{id}` serves it, so anything put on a
scan summary is stored and served.

The selection features need the vectors (novelty, near-duplicates, likeness, binding to a consent record), but a
reviewer, a manifest or a UI needs only a number.

## Decision drivers

- Nothing about a consenting person is kept beyond the scan it belongs to (#133, "Constraints").
- Speaker vectors are voiceprints; "no per-window vectors outlive the scan" (#217, "Scope"; #229).
- A feature whose vectors are gone must say so rather than silently do nothing (#198, "Never persisted").

## Considered options

1. **Private, unserialised attributes held by `ScanStore` per scan in process memory, purged with the scan and its
   rows; only distances on rows.** Chosen (#198, then #200, #210, #220, #229).
2. Persisting the vectors to the cache, or recomputing them on demand, is not recorded as considered.

## Decision

- Vectors ride on `ScanSummary` as pydantic private attributes, which are not serialised and not in the schema.
  `ScanStore` holds a finished scan's vectors in a process-local dict, prunes them when a row is deleted or moved, and
  drops them on `DELETE /scan/{id}`, purge and `drop_unfinished`; snapshots never hold any (#198).
- A caller's or a consent record's reference embedding is stripped from the summary by a field validator; only
  distances persist (#195, #200; #213 for likeness).
- A voice reference centroid is built for the one check at select or export and never held (#220, #229).
- Body-pose keypoints are dropped after the scan's one `/stats` call; only labels, the cluster id and `pose_check`
  persist (#221).
- After a restart the vectors are gone, and every feature that needs them refuses with a 400 that says why
  (`diversify_semantic`, `semantic_duplicates`, likeness, zero-shot, a consented voice export) rather than running
  without them (#198, #220, #229; `CLAUDE.md` rows).

## Consequences

- Good: a cache dump or a `GET /scan/{id}` holds no face, voice or pose vector (tests named in `CLAUDE.md`).
- Bad: a server restart loses them, so those features need a rescan (#198, #220).
- Bad: memory grows with the scans held; float16 is used for the voice windows (#229). No other bound is recorded.

## When to revisit

Not recorded.

## Sources

- smk762/argus-curator#130, #133 (reference embeddings; nothing kept past the scan).
- smk762/argus-curator#188, #198 (CLIP embeddings, the store's hold/prune/purge, refusal without them).
- smk762/argus-curator#195, #200, #213 (reference embeddings stripped from the summary).
- smk762/argus-curator#187, #210, #217, #220, #229 (speaker and window embeddings, centroids never held).
- smk762/argus-curator#221 (keypoints never persisted).
- `CLAUDE.md` "Must never happen" (the embedding, voiceprint, keypoint and refusal rows).
