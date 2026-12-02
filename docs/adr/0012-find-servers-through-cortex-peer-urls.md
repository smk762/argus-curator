---
status: accepted
date: 2026-11-23
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [config, peers, suite-settings]
---

# 0012. Find detector servers through cortex's `peer_url`: curator's variable first, `off` to opt out

## Context and problem

Curator calls five servers: NudeNet, EraX, the watermark detector, SingGuard and argus-puppet. Each had its own
`ARGUS_CURATOR_*_URL`. argus-cortex 0.16 added a suite settings file and suite-wide `ARGUS_<PEER>_URL` names, so one
server can be configured once for the whole suite (#244; smk762/argus-cortex#209, #212).

Several of these checks are opt-out: a URL being set turns them on. A suite-wide name that silently turned a check on
or off, or a malformed URL read as "not configured", would change what a scan checks without anyone choosing it (#244).

## Decision drivers

- Existing configuration keeps working: "every variable curator read before still wins" (#244).
- A malformed URL in either variable "still counts as set and refuses the scan", and the error names the variable,
  never the value (#244; #24).
- A required check with no URL anywhere is still refused (#244).
- One way to read shared values: through cortex, not `os.environ` (#244, "Skipped").

## Considered options

1. **`argus_cortex.peers.peer_url`: curator's own variable, then the suite-wide one, each from the environment and then
   the suite file; `off` in curator's variable opts out.** Chosen (#244).
2. **`discover=True` (asking the suite directory).** Not used (#244); `CLAUDE.md` says not to pass it "without deciding
   what a directory answer means for an opt-out check".
3. **`settings.apply()` (copy the suite file into the environment).** Skipped: curator reads no shared value straight
   from `os.environ` (#244).

## Decision

`remote.peer_base` / `RemoteService` resolve every server URL with cortex's `peer_url` for peers `nudenet`, `erax`,
`watermark`, `singguard` and `puppet`. Precedence is curator's variable, then `ARGUS_<PEER>_URL`, environment before
the suite file. An empty curator variable falls through to the suite-wide name; `off` turns the server off for curator
whatever the suite says. A malformed value becomes the `ModelUnavailable` the scan paths turn into a 400 or a CLI
error. Tests never read a developer's suite file (`ARGUS_ENV_FILE=off` in `tests/conftest.py`) (#244).

## Consequences

- Good: one suite-wide URL configures every service that calls that server (#244).
- Bad: behaviour change: an empty `ARGUS_CURATOR_*_URL` used to mean off; with a suite-wide variable set it now falls
  through, and `off` is the way to opt out (#244, "Things a reviewer should know").
- Bad: a suite-wide URL turns an opt-out check on for curator, as its own variable does (#244).

## When to revisit

If curator adopts `discover=True`, which needs a rule for what a directory answer means for an opt-out check
(`CLAUDE.md`, "Facts the code doesn't show").

## Sources

- smk762/argus-curator#244 (adopting cortex 0.16: peers, health, compose labels).
- smk762/argus-curator#24 (env-only URLs; a malformed URL fails without echoing it).
- smk762/argus-cortex#209, #212.
- `CLAUDE.md` "Facts the code doesn't show" (server URLs) and the peer rows of "Must never happen".
- `tests/test_peers.py`.
