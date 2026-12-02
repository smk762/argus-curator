---
status: accepted
date: 2026-11-18
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [selection, export, split]
---

# 0010. Select and export run one `plan_selection`, and a split never puts a group in both parts

## Context and problem

`POST /scan/{id}/select` returned rows in scan order, not ranked, and `max_keep` applied only at export. argus-mint
ranked the rows by face distance and did the train/held-out split itself (#183, found in smk762/argus-mint#58). A dry
run that keeps different rows than the export it previews is a wrong preview, and a split that puts one identity in
both parts measures memorisation rather than generalisation (the same reasoning #187 gives for speakers).

## Decision drivers

- A dry run and an export with the same fields must keep the same images, in the same order, in the same parts (#192).
- Callers like argus-mint should drop their own ranking and split (#192, "What argus-mint can now drop").
- The split must serve speech later: "#187 can call it with speaker keys" (#192, "Split design").

## Considered options

1. **One `selection.plan_selection` (filters, `max_keep`, rank, split) behind both routes; a generic
   `split_held_out(keys, cfg)` (now in `splitting.py`, #251) keyed by a group table.** Chosen (#192).
2. Other options are not recorded.

## Decision

Select and every export call `selection.plan_selection`. Gates that change what is kept go inside it, so both routes
see them: the consent gate ([ADR-0006](0006-gate-consented-face-sets-at-select-and-export.md)) is one (#200).
`split_held_out` takes one group key per ranked item from `SPLIT_GROUP_KEYS` (`image`, `face_cluster`, later
`speaker`); items sharing a key always land in the same part, a group that would push held-out past its target is
skipped, and a split leaving either part empty is a 400 before anything is transferred (#192). Manifests are always in
rank order, and rows carry `split` (manifest 2.4) (#192).

## Consequences

- Good: parity is tested (`tests/test_rank_split.py::test_select_and_export_keep_the_same_rows_in_the_same_order`), and
  no group lands in both parts across seeds (`::test_no_group_lands_in_both_parts`) (#192).
- Good: speech reuses the split unchanged, with strata added as an optional argument (#210).
- Bad: behaviour change: exports without `face_source` used to be in scan order (#192).
- Bad: held-out can fall short of its target, never exceed it (#192).

## When to revisit

Not recorded.

## Sources

- smk762/argus-curator#183 (the problem); smk762/argus-mint#58.
- smk762/argus-curator#192 (one plan, the split design, manifest 2.4).
- smk762/argus-curator#194 (the must-never rows for the split and select/export parity).
- smk762/argus-curator#200, #210 (the consent gate and speech reusing the plan and split).
- `CLAUDE.md` "Must never happen" (the split and parity rows).
