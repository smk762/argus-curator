---
status: accepted
date: 2026-07-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, cli]
---

# 0003. The server contains every path and gates destructive modes; the CLI stays unconstrained

## Context and problem

`/scan/folder`, its stream and `/export` took absolute paths straight from the request body, and `--cors` (the
documented quickstart flag) reflected any origin with credentials, so "any page in the user's browser could drive these
endpoints against arbitrary filesystem paths" (#3; #4, "Problem"). `/export` writes, and `mode: "move"` relocates the
sources (#4).

The same engine also runs from the CLI, on the user's own shell. A review of the fix found that the scan cache is
"shared with the CLI (unconstrained by design)", so a cached scan of any folder could still be used through the server
(#5, item 1).

## Decision drivers

- A public demo was blocked on this (#4, "Unblocks smk762/argus-halo#1").
- No unrestricted default: scan and export refuse when their root is unconfigured (#4, item 2).
- CORS is not a write boundary: a multipart `POST /upload` needs no preflight (#5, item 5).
- The CLI is the user's own shell, and a check in it is about correctness, not access control (#133, "Constraints").

## Considered options

1. **Contain and gate in the server only.** Chosen (#4, #5).
2. **Constrain the CLI too.** Not chosen; the sources call the CLI unconstrained by design (#5) and keep it so for later
   checks (#133). No fuller reasoning is recorded.

## Decision

- Every request path (scan folder, export `dest`, `/thumb`, `/image`, `/upload`, consent records, sidecars) resolves
  under `source_root` or `export_root`; an escape is a 400, and with no root configured scan and export refuse (#4).
- A cached scan is data, not configuration: its `summary.folder` is re-checked against the source root before
  `/thumb` or `/export` use it (#5, item 1).
- `mode: "move"` needs `--allow-move` / `CURATOR_ALLOW_MOVE=1` (#4, item 5). Deleting a scanned image needs
  `--allow-delete`, `CURATOR_ALLOW_DELETE=1` or `CURATOR_DEVMODE=1`, except an under-18 exposed one
  ([ADR-0002](0002-under-18-exposure-is-a-hard-exclusion.md)); `/health` reports both gates (#4, #93).
- Cross-site writes are refused on `Origin` whatever CORS allows (#5, item 5), now through cortex's shared write-guard
  (#8).
- The CLI takes any path and has no move or delete gate (`CLAUDE.md`, "Facts the code doesn't show").

## Consequences

- Good: a browser page can't drive the server outside its roots, or write cross-site (#4, #5).
- Bad: breaking for server clients, which must send root-relative paths and configure both roots (#4, #5).
- Bad: a scan made by the CLI can land in the shared cache; the server copes by re-checking it (#5).

## When to revisit

Not recorded.

## Sources

- smk762/argus-curator#3, #4 (containment, mandatory roots, CORS, move gate).
- smk762/argus-curator#5 (cached scan re-check, `*` CORS, the `Origin` write gate).
- smk762/argus-curator#8 (cortex's write-guard).
- smk762/argus-curator#93 (the delete gate).
- smk762/argus-curator#133, "Constraints" (the CLI stays unconstrained).
- `CLAUDE.md` "Must never happen" (traversal, cached-scan, move, delete and CORS rows) and "Facts the code doesn't
  show".
