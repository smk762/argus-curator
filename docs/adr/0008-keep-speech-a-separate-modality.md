---
status: accepted
date: 2026-11-20
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [speech, wire, manifest, split]
---

# 0008. Keep speech a separate modality, with its own profile, row and a speaker-disjoint split

## Context and problem

Curator scanned and scored images only. A voice training set needs the same decisions (what is usable, what is a
duplicate, what is unsafe to train on) measured on audio (#186). It also needs one thing images don't: "an evaluation
split that is speaker-disjoint. Zero-shot TTS is judged on speakers the model never heard, so a split that only holds
out clips measures memorisation" (#187).

Adding speech beside images risked a speech profile reaching an image path, image checks running on clips, and the
image manifest that lens and forge read changing shape (#205).

## Decision drivers

- Image paths keep refusing a speech profile, and `ManifestRow` / `MANIFEST_VERSION` stay unchanged (#205, #210).
- No speaker in both splits (#187, "Done when").
- Minors: "There is no reliable age estimate from voice, so unknown age is recorded, not guessed"; speakers the corpus
  marks under 18 are excluded (#187).
- Every clip carries a corpus and licence, or a consent record (#187).

## Considered options

1. **A speech profile and scan path of their own, a separate `SpeechManifestRow`, and the existing split code with
   speaker group keys.** Chosen (#205, #210).
2. Extending `ManifestRow` with audio fields under a minor bump was #187's first proposal ("That is a
   `MANIFEST_VERSION` minor bump if it is additive"); #210 shipped a separate row instead. Why is not recorded beyond
   keeping `ManifestRow` unchanged.

## Decision

- `SpeechTargetProfile` narrows cortex's `TargetProfile` to `modality: "speech"`; `ScanProfile` is a discriminated
  union used only by `ScanRequest` and `ScanSummary`, and the server routes on `req.is_speech`. Image `TargetProfile`
  still refuses speech; a speech request that turns on any image check is a 422 (#205).
- Audio is decoded only through `argus_cortex.limits.open_audio`, with a byte cap from `max_duration_s`, and clips are
  collected with the image scan's symlink containment (#205).
- A clip the corpus marks under 18 is rejected before it is decoded, and refused again at select and export (#205,
  #210).
- `speech_manifest.jsonl` holds `SpeechManifestRow` at `SPEECH_MANIFEST_VERSION`, with its own snapshot
  ([ADR-0004](0004-version-the-manifest-apart-from-the-package.md)) (#210).
- The split runs `split_held_out` (now `splitting.py`) with `group_by: "speaker"`; a corpus label and a cluster that
  share a clip are one group, and a clip with no speaker refuses the split. Clustering is loose on purpose: "merging two speakers
  keeps the split disjoint, while splitting one could put them in both parts" (#210).
- An export names a licensed corpus or a consent record, or gets a 400 (#210; see
  [ADR-0009](0009-bind-a-consented-voice-by-reference-distance.md)).

## Consequences

- Good: no image path can score a clip, and image consumers see no change (#205, #210).
- Bad: argus-forge must learn a second manifest (smk762/argus-forge#58, named in #210).
- Bad: under-18 exclusion relies on corpus labels alone (#187).

## When to revisit

Not recorded.

## Sources

- smk762/argus-curator#186, #205 (speech scans; profile routing; `open_audio`; under-18 rejection).
- smk762/argus-curator#187, #210 (speakers, the speaker-disjoint split, `SpeechManifestRow`, provenance).
- smk762/argus-forge#58.
- `CLAUDE.md` "Must never happen" (the speech rows).
- `docs/speech.md`.
