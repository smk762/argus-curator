---
status: proposed
date: 2026-12-09
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, deploy]
---

# 0014. Require `ARGUS_CURATOR_API_TOKEN` for every write route unless the server binds loopback

## Context and problem

[ADR 0013](0013-publish-the-api-on-loopback-and-take-the-gpu-by-override.md) publishes the compose port on
`${CURATOR_BIND:-127.0.0.1}`, so a fresh deployment exposes nothing beyond the host. It left the API itself
unauthenticated: the write-guard gates writes on `Origin`, and a request with no `Origin` (curl, another service)
passes it. Anyone who reaches the port can scan, upload into the source root, export, and delete from the mounted
dataset (`POST /scan/{id}/delete`), as well as browse existing scans and images over `GET`. That happens as soon
as an operator sets `CURATOR_BIND=0.0.0.0` for a UI on another host, or when another container on the same Docker
network reaches the service: the image binds `0.0.0.0` inside the container, whatever the published address.

argus-cortex 0.20.0 adds the suite's answer (cortex ADR-0012): `server.api_token`, one app-wide FastAPI dependency
that holds every route that isn't a read to a bearer token, open without one only when the service says it binds
loopback. This ADR adopts that method-based boundary to close unauthenticated writes and compute-triggering `POST`
routes; dataset-reading `GET` routes remain bounded by network placement (loopback publishing, firewall, or an
authenticating reverse proxy) rather than by this token.

## Decision drivers

- Auditor pack argus-curator-264d5b3fd4: write routes reachable from the network without authentication (ADR 0013
  "Context and problem").
- A plain `argus-curator serve` on its `127.0.0.1` default is how curator is run by hand and by a local UI: it should
  keep working with no setup (cortex ADR-0012 "Decision drivers").
- Inside a container loopback is unreachable through a published port, so the image binds `0.0.0.0` and needs the
  token (cortex ADR-0012).
- One implementation of the read list, the fail-closed default and the token-on-loopback rule, shared with lens and
  the rest of the suite, rather than a copy here (cortex ADR-0002, ADR-0012).

## Considered options

1. **Cortex's `server.api_token` for `ARGUS_CURATOR_API_TOKEN`, app-wide, open without a token only on a loopback
   bind.** Chosen.
2. **Loopback publishing alone (ADR 0013).** Rejected as the whole answer: a deployment opened with
   `CURATOR_BIND=0.0.0.0`, or a neighbour container, is unauthenticated again (cortex ADR-0012 option 2).
3. **Always require the token, loopback included.** Rejected as the default: a local `serve` would need setup
   (cortex ADR-0012 option 3).
4. **Gate only the destructive routes (delete, upload, export).** Rejected: scans and `/faces` are still
   unauthenticated `POST` routes that spend the GPU, run model inference on arbitrary inputs or dataset folders,
   and persist new scan state, and a write route added later would stay open until someone named it.

## Decision

- `create_app` puts `Depends(argus_cortex.server.api_token("ARGUS_CURATOR_API_TOKEN", open_without_token=...))` on
  the app. Every route whose method is not `GET`, `HEAD` or `OPTIONS` needs `Authorization: Bearer <token>`: today
  `POST /faces`, `/scan/folder`, `/scan/folder/stream`, `/scan/{id}/cancel`, `/scans/purge`, `/scan/{id}/select`,
  `/scan/{id}/delete`, `/upload`, `/export`, `/export/stream` and `DELETE /scan/{id}`. A missing or wrong token is
  `401`; with the variable unset they answer `503`, unless *open_without_token*.
- `create_app(open_without_token=False)` is the default, so an embedder is closed. `argus-curator serve` passes
  `is_loopback_host(--host)` and warns when it starts off loopback with no token. `--host` stays `127.0.0.1`
  (cortex's `DEFAULT_BIND`).
- With the variable set the token is required on loopback too.
- No route is exempt: curator has no `/admin` route with a token of its own. `POST /scan/{id}/select` writes nothing
  but is a `POST`, so it takes the token; cortex's rule is by method, not by what a route does.
- `/health` reports `api_token_required` (additive).
- The name is `ARGUS_CURATOR_API_TOKEN` (`declared.API_TOKEN.name`, matching cortex
  `peers.peer_token_env("curator")`), read through `argus_cortex.settings` on every request. Unlike lens's
  pre-existing `LENS_API_TOKEN`, curator had no API token before this ADR, so there is **no legacy alias**
  (`CURATOR_API_TOKEN` is not read). `peers.peer_token("curator")` resolves `peers.peer_token_env("curator")`
  (`ARGUS_CURATOR_API_TOKEN`) through `argus_cortex.settings` (environment, then suite file), so one suite-file
  line reaches curator and every caller.
- Calls curator makes directly to a sibling carry that sibling's token through `peers.peer_auth_headers`: the lens
  caption hand-off (`ARGUS_LENS_API_TOKEN`, then its legacy name `LENS_API_TOKEN`, the order lens reads them) and
  argus-puppet (`ARGUS_PUPPET_API_TOKEN`). Other remote detectors (argus-retina, SingGuard) go through cortex's
  moderation clients, and argus-echo is a local unauthenticated STT peer.
- Checked by `tests/test_api_token.py` (including pinning `declared.API_TOKEN` to `peers.peer_token_env("curator")`
  with no legacy alias; INVARIANTS.md row).

## Consequences

- Good: an unconfigured curator the network can reach no longer scans, uploads, exports or deletes for anyone.
- Good: a write route (any method other than `GET`, `HEAD`, or `OPTIONS`) added later is covered without being named.
- Bad, **breaking for operators**: every Docker deployment needs `ARGUS_CURATOR_API_TOKEN`, even one published on
  `127.0.0.1`, or every write answers `503`.
- Bad: every caller of a network-bound curator breaks until it sends the token: argus-studio (`/curate`),
  argus-cull, argus-mint and argus-mask. Each changes in its own repo.
- Bad: a loopback-bound curator behind a same-host reverse proxy or tunnel is open to the proxy's callers when no
  token is set. Set the token there (cortex ADR-0012 "Consequences").
- Bad: the token is one shared secret per service, sent in clear over plain HTTP; a TLS proxy is the operator's.
- Bad (**accepted risk**): read routes (`GET /image`, `GET /thumb`, `GET /scan/{id}`, `GET /scans`, `GET /folders`)
  stay unauthenticated to whoever reaches the port, as ADR 0013 and cortex ADR-0012 leave them. Under this threat
  model, callers that can reach the port on a trusted LAN or Docker network may browse the mounted dataset;
  deployments where that exposure is unacceptable must keep the port on loopback (ADR 0013) or front curator with
  an authenticating reverse proxy.
- Neutral: the write-guard still refuses a cross-site write with or without a token.

## When to revisit

When cortex ADR-0012 is revisited (a proxy-fronted service found open, or per-caller credentials), or if a read
route is found to leak something a token should guard.

## Sources

- Cortex [ADR-0012](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0012-services-bind-loopback-by-default-write-routes-need-a-service-token-off-loopback.md),
  argus-cortex 0.20.0 (`server.api_token`, `peers.peer_auth_headers`), its `docs/paved-roads.md` §3a.
- [ADR 0013](0013-publish-the-api-on-loopback-and-take-the-gpu-by-override.md); auditor pack argus-curator-264d5b3fd4.
- argus-lens ADR-0020, smk762/argus-lens#242 (the same change in lens).
- `Dockerfile` (`serve --host 0.0.0.0`), `docker-compose.yaml`.
