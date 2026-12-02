---
status: accepted
date: 2026-11-10
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [consent, faces, privacy]
---

# 0006. Bind a consented face set to its record by face distance, and re-check consent at select and export

## Context and problem

argus-mask's rule is "no real person's face without consent" (smk762/argus-mask#19). The suite's docs lead with
synthetic faces, but some routes need real, consenting people, for example multi-view captures (#133). Curator's job
is "to make sure every image in an exported face set is of the person who consented, and is adult, sourced and
current. It doesn't collect consent and gives no legal advice" (#133).

A record checked only at scan time can be revoked, expire or be replaced before the export, and a scan's images can
show people other than the one who consented (#133).

## Decision drivers

- Consent is checked again at export, so a record revoked in between blocks it (#133, item 3).
- A bystander didn't consent: an image that shows anyone else is excluded (#133, item 2).
- Adult only: an under-18 reading on any matched face refuses the set (#133, item 3).
- Shared meaning: the record type and `consent_valid` are cortex's (smk762/argus-cortex#31).
- Nothing about consent outlives its scan (#133, "Constraints";
  [ADR-0005](0005-hold-biometric-vectors-in-memory-only.md)).

## Considered options

1. **Read the record at scan, bind each image by face distance to the record's reference images, and run a consent
   gate inside `plan_selection` at both select and export.** Chosen (#133, #200).
2. Other designs are not recorded.

## Decision

- **Scan:** `ScanRequest.consent` names a record resolved under the scanned folder; cortex's
  `consent_valid(record, use="avatar", likeness="face", at=now)` decides eligibility, and the reason is recorded, never
  the record. The record's `reference_images` are found in the scan by sha256 and averaged into a reference centroid
  that is never stored (#200).
- **Bind:** an image is bound only when its primary face is within `max_distance` of the reference and it shows no one
  else (`face_count > 1` or more than one person box is a bystander) (#200).
- **Gate:** `consent.face_source_gate` re-reads the record and each image's `<stem>.json` at select and export; a
  revoked, expired, deleted or replaced record is a 400. It refuses an ineligible set, a missing or under-18 set age, a
  bound face read under 18, and an export where nothing qualifies, before anything is written. Because the gate is in
  `plan_selection`, select and export keep the same rows ([ADR-0010](0010-select-and-export-share-one-plan.md)) (#200).
- Any face-source selection refuses images argus-quarry marks `likeness_consent: false` (#200).
- Rows name the consenting person only by cortex's subject ref `consent:<release_sha256>`, never by `subject` or
  `collected_by`: a plain hash of a name could be reversed by guessing names. Carried sidecars are written as
  pseudonymised copies; source sidecars are never changed (#212; smk762/argus-cortex#163, #164).

## Consequences

- Good: a revoked or replaced record blocks the next export, tested at engine and HTTP level (#200).
- Good: the subject's name stays out of manifests that lens and forge copy around (#212).
- Bad: text written by someone else (a sidecar's `source`, `license`, `notes`, captions, the source's `.xmp`) is
  carried as written; the docs tell people to keep names out of it (#212, "Not covered").

## When to revisit

Not recorded.

## Sources

- smk762/argus-curator#133 (the design: read, bind, gate, constraints).
- smk762/argus-curator#200 (the implementation and its 41 tests).
- smk762/argus-curator#212 (pseudonymising the subject).
- smk762/argus-mask#19; smk762/argus-cortex#31, #163, #164.
- `CLAUDE.md` "Must never happen" (the consent rows).
- `docs/face-sources.md`.
