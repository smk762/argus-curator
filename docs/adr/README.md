# Architecture decision records

argus-curator's own decisions, one per file, in the MADR format that
[cortex ADR-0001](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0001-record-architecture-decisions.md) sets
out. Suite-wide decisions live in [argus-cortex's `docs/adr/`](https://github.com/smk762/argus-cortex/tree/dev/docs/adr);
curator's records build on these:

- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md):
  share code through argus-cortex; talk across repos over HTTP.
- [cortex ADR-0003](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0003-paved-roads-for-dangerous-operations.md):
  one cortex helper per dangerous operation (`fs`, `net`, `auth`, `limits`).
- [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md):
  share the GPU through one lease contract.
- [cortex ADR-0005](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0005-dev-is-the-default-branch-main-only-takes-releases.md):
  `dev` is the default branch; `main` only takes releases.
- [cortex ADR-0009](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0009-containers-read-a-root-owned-group-readable-suite-file.md):
  containers read the suite file from a root-owned, group-readable directory mount.
- [cortex ADR-0012](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0012-services-bind-loopback-by-default-write-routes-need-a-service-token-off-loopback.md):
  services bind loopback by default; write routes need a service token off loopback.

Start a new record from [`0000-template.md`](0000-template.md) with the next free number, and add it to this table. An
accepted ADR is never edited: a change of mind is a new ADR that supersedes it, and only the old one's `status` and
`superseded-by` change.

The records below were backfilled from `CLAUDE.md` and merged PRs (#257), and accepted by smk762.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-call-nudenet-over-http-never-import-it.md) | Call NudeNet over HTTP; never import it | accepted | 2026-10-25 |
| [0002](0002-under-18-exposure-is-a-hard-exclusion.md) | An under-18 exposure is a hard exclusion no request can override | accepted | 2026-10-26 |
| [0003](0003-the-server-is-the-boundary-the-cli-is-unconstrained.md) | The server contains every path and gates destructive modes; the CLI stays unconstrained | accepted | 2026-07-16 |
| [0004](0004-version-the-manifest-apart-from-the-package.md) | Version the manifest apart from the package, and hold the version to a recorded row | accepted | 2026-07-21 |
| [0005](0005-hold-biometric-vectors-in-memory-only.md) | Hold biometric vectors in memory only; persist plain distances, and purge with the scan | accepted | 2026-11-10 |
| [0006](0006-gate-consented-face-sets-at-select-and-export.md) | Bind a consented face set to its record by face distance, and re-check consent at select and export | accepted | 2026-11-10 |
| [0007](0007-cap-every-cuda-arena-and-run-fixed-shape-passes.md) | Cap every CUDA arena and run models in fixed-shape passes under the lease | accepted | 2026-11-21 |
| [0008](0008-keep-speech-a-separate-modality.md) | Keep speech a separate modality, with its own profile, row and a speaker-disjoint split | accepted | 2026-11-20 |
| [0009](0009-bind-a-consented-voice-by-reference-distance.md) | Bind a consented voice by distance to its reference recordings, refuse a second voice, and never fall back | accepted | 2026-11-21 |
| [0010](0010-select-and-export-share-one-plan.md) | Select and export run one `plan_selection`, and a split never puts a group in both parts | accepted | 2026-11-18 |
| [0011](0011-take-body-pose-from-argus-puppet-over-http.md) | Take body pose from argus-puppet over HTTP, and never let it fail a scan | accepted | 2026-11-21 |
| [0012](0012-find-servers-through-cortex-peer-urls.md) | Find detector servers through cortex's `peer_url`: curator's variable first, `off` to opt out | accepted | 2026-11-23 |
| [0013](0013-publish-the-api-on-loopback-and-take-the-gpu-by-override.md) | Publish the API on loopback unless `.env` opens it, and drop the GPU by a compose override | proposed | 2026-12-05 |
| [0014](0014-require-a-service-token-for-write-routes-off-loopback.md) | Require `ARGUS_CURATOR_API_TOKEN` for every write route unless the server binds loopback | proposed | 2026-12-09 |
| [0015](0015-read-puppets-wire-through-cortex-pose-wire.md) | Read argus-puppet's wire through argus-cortex's `pose_wire`, not a local parser | proposed | 2026-12-09 |
| [0016](0016-let-a-local-judge-decide-when-singguard-gives-no-verdict.md) | Let a self-hosted judge model decide a frame SingGuard's reasoning gives no verdict on | proposed | 2026-12-14 |
| [0017](0017-require-the-service-token-for-image-reads.md) | Require `ARGUS_CURATOR_API_TOKEN` for `GET /image` and `GET /thumb` as for a write | proposed | 2026-12-31 |

`0000-template.md` is cortex's template, not a decision; its link to ADR-0001 points at cortex's record.

ADR-0013 and ADR-0014 stay `proposed` until a person accepts them. The write-route token check ADR-0014 records
is already what `create_app` does, and `tests/test_api_token.py` holds it: off loopback, every write answers 503
until `ARGUS_CURATOR_API_TOKEN` is set. Publishing the API off loopback without that token is closed. `GET /image` and
`GET /thumb` follow the same rule, which ADR-0017 (also `proposed`) adds to ADR-0014. The other reads stay open to
whoever can reach the port, and a `Host` that is not an IP literal, `localhost`,
or `ARGUS_CURATOR_TRUSTED_HOSTS` is refused on those reads too.
