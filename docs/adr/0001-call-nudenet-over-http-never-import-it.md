---
status: accepted
date: 2026-10-25
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [licensing, moderation, boundaries]
---

# 0001. Call NudeNet over HTTP; never import it

## Context and problem

Curator needed a nudity check to curate and moderate image sets. The obvious detector, NudeNet, is AGPL-3.0: its PyPI
metadata says MIT, but the `LICENSE` and `LICENSE.md` inside the `nudenet` 3.4.2 wheel are the AGPL (#24, "Why a
remote server"). Importing it would put curator, an MIT package, under the AGPL.

The check also feeds the under-18 rule ([ADR-0002](0002-under-18-exposure-is-a-hard-exclusion.md)), so turning it off
on a fresh install is not a neutral default (#174).

## Decision drivers

- Licence: curator stays MIT and gains no dependency (#24, "Why a remote server").
- The server URL must not be a request field: "Accepting the URL per request would let any API caller make the server
  send images to an address of their choosing" (#24, "Behaviour").
- A rule that nothing checks gets forgotten: the ban was prose until #165 asked for a check, and #170 added it.
- Suite-wide, cortex ADR-0002 already sends AGPL capabilities to their own HTTP service.

## Considered options

1. **A separate NudeNet server, called through a client that uses only the standard library.** Chosen (#24), later
   moved to cortex's shared `NudeNetClient` (#27).
2. **Import `nudenet` in-process.** Rejected: AGPL (#24).

## Decision

Curator never imports `nudenet`. It posts images to a NudeNet server through `argus_cortex.moderation.NudeNetClient`.
The URL comes from the environment only (`ARGUS_CURATOR_NUDENET_URL`, later also the suite-wide name, see
[ADR-0012](0012-find-servers-through-cortex-peer-urls.md)). With a URL set the check is opt-out; a scan that requires
it without one is refused, and a malformed URL fails the scan without echoing it (#24). ruff `TID251` banned-api on
`nudenet` in `pyproject.toml` enforces the import ban, through `make lint` and CI (#170). The compose file bundles
argus-retina's 640m NudeNet image, pinned by digest, rather than dropping the service (#174).

## Consequences

- Good: curator stays MIT; the detector can be shared across the suite (argus-retina's servers, #174).
- Good: the ban is a lint error, not a reminder (#170).
- Bad: a nudity check needs a running server. Without one the check is off, and a scan that needs it is refused (#24).
- Bad: the first client was tested against a fake server only (#24, "Not yet verified").

## When to revisit

If NudeNet's licence changes, or a permissively licensed detector replaces it. Not otherwise recorded.

## Sources

- smk762/argus-curator#24 (NudeNet over HTTP, licence finding, env-only URL).
- smk762/argus-curator#27 (cortex's moderation clients).
- smk762/argus-curator#165, #170 (the must-never table and the `TID251` ban).
- smk762/argus-curator#174 (bundling argus-retina's 640m image).
- `pyproject.toml`, `[tool.ruff.lint.flake8-tidy-imports.banned-api]`.
- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md).
