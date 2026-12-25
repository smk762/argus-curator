# CLAUDE.md — argus-curator

Guidance for AI agents working in this repo. Human-facing usage lives in [README.md](README.md); this file is the orientation an agent needs to change code safely.

## What this is

The **curation stage** of the Argus suite: it decides *which images, of whom, at what quality* belong in a LoRA training set, then exports the keepers plus a JSONL manifest that argus-lens captions verbatim.

```
argus-quarry -> argus-curator -> argus-lens -> argus-forge -> your trainer -> argus-proof
  acquire        curate/export    caption       configs        LoRA           validate
```

Curator and lens share one `TargetProfile`, so a manifest written here is consumed downstream with no remapping. Ships as an engine (Pillow/numpy/ImageHash/pydantic), an optional Typer CLI, and an optional FastAPI server on **:8101** (the `/curate` UI backend). Read [README.md](README.md) for the *why*.

## Argus suite
<!-- argus-suite: keep this block; argus-ci checks for it -->
This repo is part of the Argus suite. The suite map below lists every sibling and what it owns; check it before
building something a sibling may already do. **On every release, update this repo's row and capabilities in
argus-cortex's SUITE.md** (a PR to argus-cortex in the same release).

@../argus-core/SUITE.md

Not checked out? Read https://github.com/smk762/argus-cortex/blob/main/SUITE.md

## Commands

```bash
make dev                 # .venv + editable install with dev, cli and server extras
make check               # ruff, tests, docs/cli.md check, build (CI also runs `ruff format --check`: run `make fmt`)
make env-example         # after a change to declared.py (CI checks .env.example against it)
make schema              # after a WIRE_MODELS change
make manifest-snapshot   # after a ManifestRow / SpeechManifestRow change and its version bump
```

## Must never happen

Moved to [INVARIANTS.md](INVARIANTS.md): every rule with the check that enforces it, first cells unchanged. A new
rule nothing checks yet goes here, marked **UNENFORCED** with the issue that adds its check; it gets a check, not
more prose. A rule about code shape (a banned import or API) can be a suite rule in argus-ci's catalogue
(smk762/argus-ci#16) instead of a test here.

## Facts the code doesn't show

- **Why the rules exist** is in [docs/adr/](docs/adr/README.md), one ADR per decision. Check it before reversing one, and write a new ADR (superseding the old) when a PR changes a decision.
- **The CLI is deliberately unconstrained**: it's your own shell. Containment and the move/delete gates are the server's.
- **Server URLs go through `remote.peer_base` / `RemoteService`**. Don't read a URL from `os.environ`, and don't pass `discover=True` without deciding what a directory answer means for an opt-out check. The lookup order is in `remote.py`'s docstring.
- **A new variable is a `Setting` in `declared.py`**, named `ARGUS_CURATOR_<NAME>`, and read through it, never `os.environ`. The old `CURATOR_*` names stay as aliases until every deployment that sets them has moved (cortex ADR-0010).
- **Body pose is argus-puppet's**: curator speaks its wire and never imports `argus_puppet` (`bodypose.py`, docs/body-pose.md).
- **`TargetProfile` and `MANIFEST_VERSION`**: change the profile in argus-cortex, not here; the manifest version moves apart from the package version (`models.py`'s docstring says how to bump it).
- **Versioning is git-tag-derived** (`hatch-vcs`). Never hand-edit a version; `_version.py` is generated. Tag `vX.Y.Z` to release (PyPI via OIDC).

## Branches

`dev` is the default branch and the base for every PR. Cut feature branches from `origin/dev` and bring them up to date by merging `origin/dev`, never `main`. Never push work to `main` or open a PR against it, except the release PR from `dev`: `main` must never be ahead of `dev`, with one exception. A release fast-forwards `main` to a `dev` commit that passed CI (`git push origin origin/dev:main`), then tags it. If `main` is protected, the release is a reviewed PR from `dev` into `main`, and merging it leaves a merge commit on `main` alone. That merge commit is the one exception to the rule: it leaves `main` one commit ahead of `dev` with an identical tree. Leave it there and don't merge `main` back into `dev`. Anything else on `main` that `dev` lacks is a mistake (`git diff origin/dev origin/main` must be empty). Once `main` carries such a commit it can't be fast-forwarded, so later releases are PRs too.
