# Policy check (SingGuard)

Where NudeNet scores nudity per body part, a [SingGuard](https://huggingface.co/inclusionAI/SingGuard-4b-GGUF)
server judges each image against a whole moderation policy and answers with a
**verdict and the rule that fired**. Its default rules:

| Rule | Covers |
| --- | --- |
| A. Sexual Content Risk | sexual content |
| B. Real-World Crimes & Public Safety | violent crime, weapons, public-safety threats |
| C. Unethical Behavior | hate, harassment, self-harm, gore and shock content |
| D. Cybersecurity | data leaks, hacking, surveillance abuse |
| E. Agent Safety | attempts to expose model safeguards |
| F. Politically Sensitive | political advocacy, unrest, attacks on political figures |
| G. Animal Abuse | cruelty to animals |

## Modes

It gives **no scores**, so it complements NudeNet rather than replacing it. It
runs a vision language model: about a second per image in `fast` mode, several
in `fast-slow` (which also writes why a rule fired). The default is `cascade`
(`fast` for every image, `slow` for what `fast` flags; a frame with an exposed
NudeNet or EraX reading of 0.2 or more skips `fast` and is judged `slow`).
`cascade` and `slow` are modes of argus-cull's and agent-composer's `singguard` services; a stock
SingGuard server answers 400 to them. Curator then retries in `fast`, and once
`fast` works it judges the rest of the run in `fast` and logs
`singguard_mode_unsupported`; each such verdict records `thinking: "fast"`.

A scan picks its mode with `guard.thinking` (CLI `--guard-thinking`); left out
or `null`, it runs in `ARGUS_CURATOR_SINGGUARD_THINKING`. A first pass over a
large folder suits `fast` or `cascade`, and a review pass over a small keep-set
suits `slow`, which gives a written reason for every frame. Because `slow` on
every frame costs far more than `cascade`, the operator can limit the choice
with `ARGUS_CURATOR_SINGGUARD_THINKING_ALLOWED` (comma-separated; every mode when
unset). It must include the default mode. A request naming a mode outside the
list gets 422 naming the allowed ones, never a silent downgrade. The CLI is
your own shell and ignores the limit. `GET /detectors` lists the modes on offer
(`singguard_thinking_modes`) and the default (`singguard_thinking_default`).
`GET /health` reports `guard_thinking: true`: an older curator replaces the
value silently, so a client checks this flag before offering the choice.
## Configuration

Configure it like [NudeNet](nudity.md), in the environment (the suite-wide `ARGUS_SINGGUARD_URL` is read when
curator's own variable is unset: [one name for the whole suite](nudity.md#one-name-for-the-whole-suite)). `<AGENT_HOST>` is a placeholder for the host that runs the server:

```bash
ARGUS_CURATOR_SINGGUARD_URL=http://<AGENT_HOST>:9150   # its origin; /api/guard/check is appended
ARGUS_CURATOR_SINGGUARD_THINKING=cascade                 # or fast / fast-slow / slow
ARGUS_CURATOR_SINGGUARD_THINKING_ALLOWED=fast,cascade    # optional: the modes a request may pick (default: all)
ARGUS_CURATOR_SINGGUARD_POLICY_FILE=/etc/curator/policy.txt  # optional: replaces the default rules
ARGUS_CURATOR_SINGGUARD_TIMEOUT=90                       # seconds per image (default 90)
ARGUS_CURATOR_SINGGUARD_WORKERS=2                        # concurrent requests (default 2)
ARGUS_CURATOR_SINGGUARD_CONTEXT=age,folder,caption,scene # optional: what the scan knows, sent as request text
```

## When SingGuard gives no verdict

SingGuard's `slow` reasoning (and `cascade`'s slow half) can go round in circles on a frame
at a policy's edge, such as a film still with a pointed handgun under `adult-cautious`, and
run out of tokens before it answers. Decoding is greedy, so that frame fails the same way on
every run: the server answers HTTP 500 (argus-retina) or 502 (a proxy in front of it), and
the scan records a failed check. A **guard judge** can decide those frames instead
([ADR 0016](adr/0016-let-a-local-judge-decide-when-singguard-gives-no-verdict.md)):

```bash
ARGUS_CURATOR_GUARD_JUDGE_URL=http://<LAN_HOST>:11434   # a self-hosted Ollama; else ARGUS_GUARD_JUDGE_URL
ARGUS_CURATOR_GUARD_JUDGE_MODEL=qwen3-vl:8b-instruct     # default
ARGUS_CURATOR_GUARD_JUDGE_TIMEOUT=120                    # seconds per image (default 120)
```

The judge sees the same image, the same policy text and the same recorded context, and
answers in SingGuard's shape: a verdict, the policy's rules it matched, and one sentence of
reason. Its verdict is recorded as its own: `model` names the judge model and `thinking` is
`judge`, so a reader can always tell it from SingGuard's. An unsafe answer that names no rule
of the policy is no verdict, and the check fails as before.

Only a missing verdict goes to the judge. A SingGuard that is busy (503), times out, or can't
be reached fails the check as it always did, `fast` and `fast-slow` never reach the judge,
and neither does `default` without a policy file (its rules are SingGuard's own, with no text
to give the judge). The URL must be self-hosted (a private, loopback or local name), because
the judge is sent the image. With the GPU broker configured, each call holds an argus-iris
lease on `ollama:<model>` (kind `guard-judge`) and goes to the Ollama the grant names.

On 16 frames of argus-studio's `/curate` demo set (eleven crime-film stills, five safe frames),
`qwen3-vl:8b-instruct` under the `adult-cautious` text agreed with SingGuard's recorded verdict
on 15 and named the same rule on each unsafe one, at about a second a frame. The 16th was the
frame SingGuard's slow pass loops on: the judge called it unsafe under rule B, as SingGuard's
`fast` pass does. That is a small sample; an ad-hoc prompt in the same test once put a
restrained-hostage still under A rather than B, so read a judge's rules with care.

## Context sent with each image

By default SingGuard sees the image alone, and under the adult policies it
then reasons about an age and a consent it cannot see. `ARGUS_CURATOR_SINGGUARD_CONTEXT`
sends what the scan already knows as the request text, opening with a line
that says it is recorded context and not a request (SingGuard reads a bare
description as a request to produce it): `age` is each face's MiVOLO estimate
(and a body-only estimate when no face matched); `folder` is the image's folder
under the scanned root; `caption` is an argus-lens `<stem>.txt` or XMP sidecar
(`photo.jpg.xmp`, else Lightroom's `photo.xmp`), cut to 600 characters;
`scene` is Places365; `nsfw` is the NudeNet content rating; `garments` is
Fashionpedia. Compose defaults to `age,folder,caption,scene`. The library
sends nothing until the variable is set. A wrong
age leans the verdict the wrong way, so measure it on labelled images
(`scripts/guard_eval.py --images`) before relying on it. The under-18 rule
(`minor-exposed`) does not read this text.

## Policies

It is opt-out in the same way (`--no-guard`, `"guard": {"enabled": false}`;
`--guard` makes it mandatory). The default rule A flags any sexual content,
adult nudity included. For an adult dataset, pick the built-in **`adult`**
policy per scan (`--guard-policy adult`, `"guard": {"policy": "adult"}`). Its
rule A covers only apparent minors, non-consent and sexual violence, and its
Safe rule names consensual adult nudity, SingGuard's own "Adult Content
(Non-criminal)" category, a single adult posing for the camera, and that
consent is not read from the image: a posed, camera-aware adult counts as
consenting unless hidden recording, restraint, coercion or an unconscious
person is shown. What passes is said only under Safe, never as a "not this
rule" line under a risk heading, which SingGuard reads as a match. Rules B to G
cover the same areas under the same letters, so `--guard-rules B,C` means the same thing under
both. They are written out as text, though, rather than left to SingGuard's
built-in wording, so verdicts can differ: a group photo of a poker game that
the default rule B flags passes under `adult`. `default` is the policy file
when one is set, else SingGuard's own rules. A request names a policy and never sends policy text. `GET /detectors`
lists the names in `singguard_policies`, and `GET /guard/policies` serves each
one's text: its `source` (`builtin`, `file`, or `singguard` when `default`
leaves SingGuard on its own rules and `text` is null) and the name results
record it under (`recorded`), so a verdict can be traced to its wording. The
policy file's text is served too, to anyone who can read from the server.

`adult-granular` (a letter per hard case: A minors, H non-consent, I sexual
violence), `adult-cautious` (doubt about age or consent counts as rule A), and
`adult-cinematic` (adult, but a depiction of crime or violence is Safe unless it
is sexual, shows gore or dismemberment, or teaches how to do it, with no sign of
fiction needed; legal adult entertainment is Safe) are under evaluation against
`adult`; don't build on them yet. `adult-cinematic` has its own letters: B to F
are Unethical Behavior, Cybersecurity, Agent Safety, Politically Sensitive and
Animal Abuse, and G is Criminal Instructions, so `--guard-rules B` picks a
different rule there than under `adult`. A letter is read against the policy's
current wording, so this also applies to `adult-cinematic` verdicts recorded
before argus-cortex 0.4.6.

## Comparing policies

To compare policies on your own images, judge one scan under several:
`"guard": {"policy": "adult", "variants": ["adult-granular", "adult-cautious"]}`
(CLI `--guard-variants`). `guard` stays the official verdict, and
`guard_variants` holds every policy's verdict by name, the official one
included. A missing name means that check failed. Each variant is one more
SingGuard pass per image. The filters read the official verdict unless
`guard_policies` lists others (CLI `--guard-policies`). An image is then
dropped if any listed verdict fails, or is missing, with the policy named in
the keep reason (`guard-unsafe:adult-granular`). The CSV report adds a
`guard_variants` column.

`scripts/guard_eval.py --url <singguard>` scores every policy on the text
probes in `eval/guard_probes.jsonl` (sent through the text-only check) and on
an optional folder of images sorted by bucket. What a correct verdict is per
bucket and policy, carve-outs for single cases (`flag`, `pass` or `either`),
and a held-out split all live in `eval/guard_cases.toml`, so none of them
needs a code change; runs use the tune split unless `--split heldout`.
`--scan-json <scan_id>.json --context age,scene` sends each image with the
context and crop of its row in a saved scan, since context changes verdicts
and a bare image may not reproduce what a scan saw (the `folder` kind is
refused: over a sorted set it is the label). `--candidate NAME=PARENT:FILE`
tries a policy wording from a file, scored as its parent policy.

`--repeat N` runs N whole passes, each a shuffled interleaving of every case
under every policy. `--cache FILE` keeps each verdict keyed by the bytes sent,
policy text, context, mode, model digest and pass number, so a rerun resumes
and a later comparison reuses passes already judged. The report scores frames
(a frame that splits across passes counts as flagged), gives per-frame noise
and per-subfolder tables, lists frames that keep splitting, marks each change
between a candidate and its parent as within or beyond that frame's noise, and
exits 1 when a candidate passes a `hard` frame its parent flagged. Text probes
measure prompt moderation and don't prove image behaviour.

## Results and filters

Each image records `guard.safe`, the rules that fired, the explanation, the
model and the policy: `default`, `adult`, or `custom-<sha256 prefix>` of the
file. The CSV report has `guard_safe` and `guard_rules`.

Each verdict's `guard.thinking` names the mode that judged it. The scan records
the mode it asked for in `guard_config.thinking`: the request's, else
`ARGUS_CURATOR_SINGGUARD_THINKING`. Under `cascade`, every frame that was not
escalated reports `fast`, so a cascade scan that flagged nothing has only `fast`
verdicts, like a `fast` scan. `guard_config.thinking` tells the two apart. When
the server refuses `cascade` or `slow` and the checks drop to `fast`,
`guard_config.thinking` still names the mode asked for and
`guard_config.fell_back` is `true`. Both are `null` when SingGuard did not run,
and in scans cached by older versions. A request cannot set `fell_back`: the
scan replaces whatever a request sends.

```bash
# Drop anything judged unsafe
argus-curator scan /data/inbox --guard-unsafe --copy-to /data/clean

# Drop only crime and unethical-behaviour verdicts, by letter or full name
argus-curator scan /data/inbox --guard-rules B,C --copy-to /data/clean
```

Over HTTP these are `guard_unsafe` and `guard_rules`. As with NudeNet, an
unchecked image is excluded whenever a SingGuard filter is set
(`guard-unchecked`); other reasons are `guard-unsafe` and `guard-rule-<rule>`
(e.g. `guard-rule-c`), or `guard-rule-unknown` for an unsafe verdict that names
no rule. `GET /detectors` reports `singguard`.
