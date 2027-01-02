---
status: accepted
date: 2026-12-31
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server]
---

# 0017. Require `ARGUS_CURATOR_API_TOKEN` for `GET /image` and `GET /thumb` as for a write

## Context and problem

[ADR 0014](0014-require-a-service-token-for-write-routes-off-loopback.md) put a service token on every route that isn't
a read, and accepted that reads stay open to whoever reaches the port. It said to revisit that if a read route is found
to leak something a token should guard.

`/image` sends the original file and `/thumb` a clear thumbnail. A viewer such as argus-cull veils images and asks
before it shows one, but the veil is drawn by the page: any client that can reach port 8101 can fetch the same image
without it. The server itself withholds only the images the under-18 rule names
([ADR 0002](0002-under-18-exposure-is-a-hard-exclusion.md)).

## Decision drivers

- Auditor pack argus-curator-e55689d04b (from argus-cull, pack-argus-cull-351474b489): the blur can be bypassed.
- A plain `argus-curator serve` on loopback keeps working with no setup (ADR 0014 "Decision drivers").
- `/health` must answer without a credential (cortex `server.api_token`).

## Considered options

1. **The service token on the two routes that send image bytes, by ADR 0014's rule.** Chosen.
2. **Serve a mosaic to a caller with no token.** Rejected: a page would show mosaics with no error to say that its
   token is missing.
3. **The token on every read.** Rejected here: the finding is about image bytes, and it would break every caller that
   only lists scans. The remaining reads are a known gap (below).

## Decision

- `create_app` puts `require_image_token` on `GET /image` and `GET /thumb`. It asks cortex's `api_token_required` and
  `auth.bearer`, so the answers are a write's: `401` for a missing or wrong token, `503` with the variable unset, and
  open only with it unset under *open_without_token* (a loopback bind).
- The token goes in the `Authorization` header only, never in the URL, where logs and browser history would keep it.
- This replaces ADR 0014's accepted risk for these two routes. The rest of ADR 0014 stands.
- Checked by `tests/test_api_token.py` (INVARIANTS.md row).

## Consequences

- Good: reaching the port is no longer enough to see an image, and setting the token closes loopback too.
- Bad, **breaking for UIs**: a browser `<img>` can't send the header, so images have to come through the UI's own server.
  argus-cull's proxy sends reads without the token, and argus-studio's page asks curator for `/thumb` directly. Each
  shows no images from a curator that has a token set until it changes in its own repo.
- Bad: `GET /scan/{id}`, `/scans` and `/folders` still give file names, face and age data to whoever reaches the port,
  so it must not be reachable beyond trusted hosts.
- Bad: with no token set, a loopback server still serves images to every local process and user.

## When to revisit

When ADR 0014 or cortex ADR-0012 is revisited, or if the scan data in the remaining reads has to be guarded.

## Sources

- `src/argus_curator/server/app.py` (`require_image_token`), `docs/http-api.md` "API token".
- argus-cull `web/src/lib/curatorProxy.ts`; argus-studio `frontend/src/lib/curatorApi.ts` (`thumbUrl`).
