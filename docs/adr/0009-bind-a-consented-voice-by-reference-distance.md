---
status: accepted
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [consent, speech, privacy]
---

# 0009. Bind a consented voice by distance to its reference recordings, refuse a second voice, and never fall back

## Context and problem

The first consented voice export kept clips in the speaker clusters of the record's reference recordings (#210). The
clustering threshold is loose on purpose, since a merge is the safe error for a speaker-disjoint split
([ADR-0008](0008-keep-speech-a-separate-modality.md)), so "a similar voice can share the consented speaker's cluster"
(#209).

A clip whose overall embedding sits near the subject's could also hold a few seconds of someone else. "The face path
refuses bystanders, and the voice path should too" (#217).

## Decision drivers

- Mirror the face binding: a reference centroid, a per-item distance and a threshold, re-checked at every select and
  export (#220; [ADR-0006](0006-gate-consented-face-sets-at-select-and-export.md)).
- "A clip of another voice let in is the harmful error, and a clip of the subject's left out is the safe one, so the
  default leans strict" (#220, "Why 0.25").
- "A check that weak would read as a guarantee": a second-voice check is shipped only once it holds for short
  interjections (#217).

## Considered options

1. **Cosine distance of each clip's embedding to the reference recordings' centroid, ceiling 0.25.** Chosen (#220).
2. **Cluster membership.** Rejected: too coarse, a similar voice shares the cluster (#209).
3. **Second voice from the spread of the scan's 4 × 3 s windows.** Rejected: it missed most second voices under about
   2 s and was unreliable on 6 s clips (#217, #220).
4. **Second voice from 1.5 s windows every 0.75 s, each against the reference windows' centroid, ceiling 0.40.**
   Chosen (#229): comparing to the consent reference rather than the clip's own mean is "what makes the check work",
   so the dedicated diarization model #217 also scoped wasn't needed (#229, "Method").
5. **1 s windows, 2 s windows, or two consecutive windows over the ceiling.** Rejected on the measured false-flag and
   catch rates (#229, "Calibration").

## Decision

At select and export, the record's reference recordings (found by sha256) give a unit centroid built for that one
check and never held ([ADR-0005](0005-hold-biometric-vectors-in-memory-only.md)). A clip is kept only within
`speech.consent_max_distance` of it, whatever cluster it joined; otherwise it is excluded as `consent:other-speaker`,
and a clip with no embedding as `consent:no-embedding` (#220). With `second_voice`, a clip whose farthest window is past
`speech.second_voice_max_distance` is excluded as `consent:second-voice` (#229). If no reference embedding or no
second-voice windows are held (the stage was off, a vector failed, or the server restarted), select and export refuse
with a 400 and never fall back to clusters or skip the check (#220, #229). Only plain distances leave the gate (#220).

## Consequences

- Good: a similar voice in the subject's cluster is excluded (#220); a second voice of 2 s or more was caught in every
  synthetic splice (#229, "Calibration").
- Bad: at 0.40, 13% of clean subject clips are falsely flagged, more on long clips, and a quiet voice under the
  subject is the weak case (#229, "Calibration").
- Bad: both defaults were measured on synthetic XTTS voices only, "evidence for the order of magnitude, not a
  calibration" (#220); a real-audio A/B of the second-voice default is #228.
- Bad: a restart means a rescan before a consented export (#220).

## When to revisit

When #228's A/B against real mixed recordings reports false-refusal and miss rates that move either default.

## Sources

- smk762/argus-curator#209, #220 (binding by distance; why 0.25; no fallback).
- smk762/argus-curator#217, #229 (the second-voice check; why the cheap signal was rejected).
- smk762/argus-curator#210 (the cluster binding this replaces).
- smk762/argus-curator#228 (real-audio follow-up).
- `CLAUDE.md` "Must never happen" (the consented-voice and second-voice rows).
