---
status: accepted
date: 2026-07-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [wire, manifest, compatibility]
---

# 0004. Version the manifest apart from the package, and hold the version to a recorded row

## Context and problem

`manifest.jsonl` is the hand-off argus-lens and argus-forge read. Before 2.1, consumers "were compat-detecting by
sniffing whether `exported_paths` was present, which cannot distinguish a pre-2.0 curator from a 2.x one that
transferred nothing" (#11; #13). They also had to rebuild paths only curator knew, such as the de-collided name in a
flattened export, and under `move` a row's `abs_path` named a source the transfer had already deleted (#9, #10; #13).

Once declared, the version still had to move when the row did. #168 found that nothing caught "a breaking change
shipped under the same major", and argus-lens and argus-forge branch on the major.

## Decision drivers

- A client should refuse an unknown major instead of guessing (#13, "#11").
- A row must be self-contained: the manifest is often read away from the root it was written into (#13, "#10").
- A rule with no check is not a rule (#165's must-never table listed this one as UNENFORCED; #168).

## Considered options

1. **A `MANIFEST_VERSION` of its own, declared on `/health`, `ExportResult` and every row, checked against a committed
   snapshot of the row's schema.** Chosen (#13, #171).
2. **Sniffing fields, as consumers did before.** Rejected: it can't tell the versions apart (#11).
3. **Tie it to the package version.** Not recorded as considered; #13 declares the contract "separately from the
   package version".

## Decision

`MANIFEST_VERSION` moves independently of the package version: a minor bump for an additive row change, a major for a
breaking one (a field removed, no longer always sent, a type changed, an enum losing a value). `/health` and
`ExportResult` declare it (#13). `schema/manifest-row.snapshot.json` records `ManifestRow` for the current version;
`tests/test_manifest_version.py` fails on an unbumped change, a breaking change under the same major, or a version that
moves down, and `make manifest-snapshot` refuses to record either (#171). Rows carry the de-collided
`exported_path` / `exported_abs_path`, and under `move` `abs_path` is the destination (#13).

Speech clips get their own `SpeechManifestRow` and `SPEECH_MANIFEST_VERSION` with their own snapshot, and speech may not
change `ManifestRow` or `MANIFEST_VERSION` (#210; see [ADR-0008](0008-keep-speech-a-separate-modality.md)).

## Consequences

- Good: a consumer accepting `2.x` keeps working across additive releases (#13, "Manifest 2.1").
- Good: a version that drifts from the row fails a test, checked against planted edits (#171).
- Bad: a change in a cortex model a row carries forces a bump with no curator change, as cortex 0.16's `Provenance` did
  (2.7 to 2.8, speech 1.0 to 1.1; #244).

## When to revisit

Not recorded.

## Sources

- smk762/argus-curator#9, #10, #11 and #13 (manifest 2.1: usable paths and a declared version).
- smk762/argus-curator#165, #168, #171 (the snapshot check).
- smk762/argus-curator#210 (the separate speech row and version).
- smk762/argus-curator#244 (a cortex-driven bump).
- `CLAUDE.md` "Facts the code doesn't show" (`MANIFEST_VERSION` moves independently) and the manifest rows of "Must
  never happen".
- `docs/manifest.md`.
