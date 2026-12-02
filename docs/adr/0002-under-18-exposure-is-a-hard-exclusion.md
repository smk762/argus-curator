---
status: accepted
date: 2026-10-26
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [safety, moderation, minors]
---

# 0002. An under-18 exposure is a hard exclusion no request can override

## Context and problem

Once curator read an age per face (MiVOLO) and an exposed-nudity score per image (NudeNet,
[ADR-0001](0001-call-nudenet-over-http-never-import-it.md)), the two together could identify a frame that must never be
in a training set, whatever the caller asked for. #30 made that pairing a rejection: "Never keep an under-18 face with
a reported exposed score. Those files stay unavailable as a full image and can be deleted in one request."

The first rule paired the young face's box with the exposure's box (`overlap`). argus-darkroom used a whole-frame rule,
and the mismatch was found in smk762/argus-studio#172. #153 moved curator's default to the frame rule.

## Decision drivers

- The rule must hold under the most permissive request, named `selection` included (#153).
- The suite should apply one rule: darkroom's and curator's differed (#153; smk762/argus-studio#172).
- A misconfiguration must not weaken it silently: an unknown mode refuses to start, "never a fallback" (#153).
- The frame is worth the slow SingGuard pass: "this pairing already holds and deletes the frame, so the extra pass is
  justified" (#69).

## Considered options

1. **`frame` (default):** any face or body MiVOLO reads under 18 and an exposed score of at least 0.2 anywhere in the
   frame exclude the image (#153).
2. **`overlap`:** the exposure must sit on the young person's box. Kept as an opt-in, exactly the old rule (#153). It
   excludes fewer images, for example it keeps a group photo with a child in it and an exposed adult (#153, "Behaviour
   change").

## Decision

`minor-exposed` is a hard exclusion (`selection.minor_exposed`, `selection.hard_exclusion`) in both modes, and no
request field can turn it off. `ARGUS_CURATOR_MINOR_EXPOSED` (or `--minor-exposed`) picks `frame` (default) or
`overlap`; any other value stops the CLI with status 2 and makes `create_app()` raise, and `GET /health` reports the
rule (#153). The same predicate gates `GET /image` (403), and is the one kind of image the delete route takes without
`--allow-delete` (#30, #93). The `/image` block is decided from the resolved file against every cached scan, so another
spelling, a symlink or a missing `scan_id` doesn't serve it, and `/thumb` blurs such a frame server-side (`df2d671`).
Under SingGuard's cascade the frame skips the fast screen (#69). Under `overlap`, a young face on a person whose body
reads adult still counts as young (`CLAUDE.md` row,
`tests/test_bodies.py::test_overlap_rule_counts_a_young_face_on_a_person_whose_body_reads_adult`).

## Consequences

- Good: one rule across curator and darkroom; the check is tested under the most permissive request
  (`tests/test_nsfw.py::test_frame_rule_is_a_hard_exclusion`).
- Bad: the default excludes more images than `overlap`, including adults photographed near a child (#153).

## When to revisit

Not recorded.

## Sources

- smk762/argus-curator#30 (the rejection, the `/image` block, the one-request delete).
- smk762/argus-curator#69 (cascade sends these frames to slow).
- smk762/argus-curator#93 (the delete gate falls back to under-18 exposed only).
- `df2d671` (the `/image` block from the resolved file; `/thumb` blurs).
- smk762/argus-curator#153 (`frame` default, `overlap` opt-in, refuse unknown modes); smk762/argus-studio#172.
- `CLAUDE.md` "Must never happen" (the under-18, `/image`, `/thumb`, overlap and unknown-mode rows).
- `docs/moderation.md` "The under-18 rule".
