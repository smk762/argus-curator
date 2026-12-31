# argus-curator CLI reference

LoRA-native dataset curation: score, dedup, face-cluster, export.

**Usage**:

```console
$ argus-curator [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--install-completion`: Install completion for the current shell.
* `--show-completion`: Show completion for the current shell, to copy it or customize the installation.
* `--help`: Show this message and exit.

**Commands**:

* `scan`: Scan a folder, rank for training...
* `serve`: Start the argus-curator micro-server...
* `detectors`: Report which optional detectors/backends...
* `fairface-convert`: Convert the FairFace PyTorch weights to...
* `mivolo-convert`: Fetch, verify and convert MiVOLO v2 to the...
* `places365-convert`: Fetch, verify and convert a Places365-CNN...
* `garments-convert`: Fetch, verify and convert the Fashionpedia...
* `embeddings-convert`: Fetch, verify and convert the CLIP image...
* `blizzard-unpack`: Unpack Blizzard Challenge 2027 parquet...
* `dnsmos-fetch`: Fetch the DNSMOS P.835 model a speech...
* `speaker-fetch`: Fetch the speaker-embedding model a speech...
* `lid-convert`: Fetch, verify and convert the language-ID...
* `vad-fetch`: Fetch the Silero VAD model a speech scan&#x27;s...
* `schema`: Emit the wire-contract JSON Schema...

## `argus-curator scan`

Scan a folder, rank for training suitability, and optionally export keepers.

**Usage**:

```console
$ argus-curator scan [OPTIONS] {source}
```

**Arguments**:

* `source <path>`: Root folder to scan (recurses into sub-folders)  [required]

**Options**:

* `--min-score <float>`: Score threshold for keepers (0..1)  [default: 0.6]
* `--copy-to <path>`: Copy keepers here (structure preserved)
* `--move-to <path>`: Move keepers here instead of copying
* `--symlink-to <path>`: Symlink keepers here
* `--keep-similar`: Keep non-representative near-duplicates
* `--no-cluster`: Disable near-duplicate grouping
* `--cluster-distance <int>`: pHash Hamming distance for near-duplicates  [default: 10]
* `--semantic-dupes`: Also group near-duplicates by CLIP embedding similarity (needs --embeddings)
* `--semantic-dupes-cosine <float>`: With --semantic-dupes, the cosine similarity that makes a duplicate  [default: 0.95]
* `--profile-fit`: Score each image&#x27;s zero-shot CLIP fit to the target profile (needs --embeddings)
* `--junk-check`: Score each image&#x27;s zero-shot CLIP junk probability: screenshot, collage, text, meme (needs --embeddings)
* `--junk-threshold <float>`: The junk probability that names a junk kind (and that --drop-junk drops at)  [default: 0.8]
* `--max-keep <int>`: Cap keepers to a diverse N
* `--diversity-weight <float>`: 0=pure score, 1=pure spread  [default: 0.4]
* `--min-short-side <int>`: Minimum short-side pixels (512 at least)  [default: 512]
* `--max-aspect-ratio <float>`: Maximum long:short ratio  [default: 3.0]
* `--blur-threshold <float>`: Minimum Laplacian variance  [default: 100.0]
* `--max-workers <int>`: Parallel worker threads  [default: 4]
* `--target-style <str>`: photo or anime  [default: photo]
* `--target-backend <str>`: Diffusion backend family (default sdxl), or a TTS family for speech
* `--checkpoint <str>`: Target checkpoint
* `--target-category <str>`: identity|wardrobe|pose_composition|setting|concept (default identity); for speech voice|accent|language|speaking_style (default voice)
* `--modality <str>`: image, or speech to scan the folder&#x27;s WAV/FLAC clips and transcripts instead  [default: image]
* `--transcripts <str>`: Speech: auto (default), sidecar, ljspeech, common_voice or blizzard
* `--mos`: Speech: score each passing clip with DNSMOS (see dnsmos-fetch)
* `--dnsmos-model <path>`: Speech: DNSMOS ONNX model (ARGUS_CURATOR_DNSMOS_MODEL)
* `--speakers`: Speech: embed and cluster each passing clip&#x27;s speaker (see speaker-fetch)
* `--speaker-model <path>`: Speech: speaker-embedding ONNX model (ARGUS_CURATOR_SPEAKER_MODEL)
* `--language-id`: Speech: check each passing clip&#x27;s corpus language label with a language-ID model (see lid-convert)
* `--lid-model <path>`: Speech: language-ID ONNX model (ARGUS_CURATOR_LID_MODEL)
* `--vad <str>`: Speech: energy (default) or silero, the VAD for speech ratio and SNR (see vad-fetch)
* `--vad-model <path>`: Speech: Silero VAD ONNX model (ARGUS_CURATOR_VAD_MODEL)
* `--speech-config <path>`: Speech: a JSON SpeechConfig with the thresholds (the flags above override it)
* `--speaker-id <str>`: Speech export: keep only these speakers (comma-separated speaker_id)
* `--accent <str>`: Speech export: keep only these accents (comma-separated corpus labels, exact)
* `--language <str>`: Speech export: keep only these languages (comma-separated corpus labels, exact)
* `--exclude-speaker-mismatch`: Speech export: drop clips whose corpus speaker label the clustering disputes (needs --speakers)
* `--exclude-language-mismatch`: Speech export: drop clips whose corpus language label the language-ID model disputes (needs --language-id)
* `--min-hours-per-speaker <float>`: Speech export: drop a speaker with fewer hours of kept audio
* `--max-hours-per-speaker <float>`: Speech export: cap each speaker&#x27;s hours, best clips first
* `--max-hours-per-accent <float>`: Speech export: cap each accent&#x27;s hours, taking its speakers in turn
* `--balance-accents`: Speech export: cap every accent at the smallest accent&#x27;s hours
* `--corpus <str>`: Speech export: the licensed corpus every clip comes from (with --license)
* `--license <str>`: Speech export: the corpus&#x27;s licence, e.g. CC0-1.0 (with --corpus)
* `--voice-consent <str>`: Speech export: a real person&#x27;s voice consent record (argus-cortex ConsentRecord JSON), relative to the scanned folder or absolute, instead of --corpus (with --consent-delivery; needs --speakers)
* `--consent-delivery <str>`: Speech export: the voice delivery --voice-consent must cover, e.g. neutral
* `--voice-consent-max-distance <float>`: Speech export: keep a clip under --voice-consent only within this cosine distance of the record&#x27;s reference recordings&#x27; voice (default 0.25, strict; docs/speech.md)
* `--second-voice-max-distance <float>`: Speech export: under --voice-consent, leave out a clip whose farthest 1.5 s of speech is past this cosine distance of the reference voice: a second voice (default 0.40, strict, synthetic calibration; docs/speech.md)
* `--held-out <int>`: Speech export: hold out about this many clips, by whole speakers (or a fraction)
* `--held-out-fraction <float>`: Speech export: hold out about this fraction of the clips, by whole speakers
* `--split-method <str>`: Speech export: spread (held-out speakers evenly through the ranking) or random  [default: spread]
* `--split-seed <int>`: Speech export: the seed --split-method random shuffles with  [default: 0]
* `--split-part <str>`: Speech export: which part of the split to export, train or held_out  [default: train]
* `--faces`: Run InsightFace detection + identity clustering
* `--faces-model <str>`: InsightFace model name  [default: buffalo_l]
* `--min-det-score <float>`: Minimum face detection score  [default: 0.5]
* `--cluster-eps <float>`: Cosine-distance threshold for face clustering  [default: 0.5]
* `--device <str>`: auto|cpu|cuda for face detection  [default: auto]
* `--fairface`: Predict race/gender/age bracket per face with FairFace (implies --faces)
* `--mivolo`: Predict age in years + gender per face with MiVOLO (implies --faces)
* `--fairface-model <path>`: Converted FairFace ONNX model (ARGUS_CURATOR_FAIRFACE_MODEL)
* `--set-age`: Give frames with no face the set&#x27;s median MiVOLO age when one identity holds the scan (implies --mivolo)
* `--mivolo-body`: Also give MiVOLO each face&#x27;s body, from InsightFace&#x27;s person detector (implies --mivolo; under evaluation)
* `--mivolo-model <path>`: Converted MiVOLO ONNX model (ARGUS_CURATOR_MIVOLO_MODEL)
* `--scenes`: Tag each image&#x27;s scene + indoor/outdoor with Places365
* `--scene-top-k <int>`: Scene categories recorded per image  [default: 5]
* `--places365-model <path>`: Converted Places365 ONNX model (ARGUS_CURATOR_PLACES365_MODEL)
* `--garments`: Detect garments (type, colour, cut-off) with Fashionpedia
* `--garments-model <path>`: Converted garment-detector ONNX model (ARGUS_CURATOR_GARMENTS_MODEL)
* `--embeddings`: Compute CLIP image embeddings (memory only) for --diversify-semantic
* `--embeddings-model <path>`: Converted CLIP image-tower ONNX model (ARGUS_CURATOR_EMBEDDINGS_MODEL)
* `--face-clusters <str>`: Comma-separated cluster ids to export
* `--face-reference <list[str]>`: An image whose face is the identity reference: a path relative to the scanned folder, or any image file outside it; repeatable (several are averaged). Each face then gets a reference_distance (implies --faces)
* `--face-source`: Export only face-source images (one identity, frontal and level, large, sharp, eyes open, mouth closed, adult; needs --mivolo), ranked best first
* `--consent <str>`: A real person&#x27;s consent record (argus-cortex ConsentRecord JSON), relative to the scanned folder or absolute: bind the set to its reference images (implies --mivolo --set-age)
* `--consent-max-distance <float>`: Ceiling on a face&#x27;s distance from the record&#x27;s reference to be bound  [default: 0.4]
* `--face-source-consent`: Export a consented face set: --face-source over the images bound to --consent&#x27;s record, re-checked at export, adult only; refused when none qualifies (implies --face-source)
* `--landmarks`: Write the primary face&#x27;s landmarks into the manifest
* `--pose <str>`: Export only these primary-face poses (comma-separated: frontal,three_quarter,profile)
* `--race <str>`: Export only these primary-face races (comma-separated: white,black,latino_hispanic,east_asian,southeast_asian,indian,middle_eastern)
* `--gender <str>`: Export only these primary-face genders (male,female)
* `--age <str>`: Export only these primary-face age brackets (comma-separated, e.g. 20-29,30-39)
* `--min-age <float>`: Export only primary faces at least this old (MiVOLO)
* `--max-age <float>`: Export only primary faces at most this old (MiVOLO)
* `--min-attr-conf <float>`: Minimum confidence for a filtered attribute to count as a match (0..1)  [default: 0.0]
* `--scene <str>`: Export only images showing one of these Places365 scenes (comma-separated, e.g. beach,coast)
* `--environment <str>`: Export only indoor or outdoor images (indoor,outdoor)
* `--min-scene-conf <float>`: Minimum probability for a scene / environment to count as a match  [default: 0.1]
* `--diversify-scenes`: With --max-keep, also spread the selection across scenes
* `--garment <str>`: Export only images wearing one of these garments (comma-separated, e.g. dress,skirt)
* `--exclude-garment <str>`: Drop images showing any of these garments (e.g. bag_wallet,umbrella)
* `--min-garment-conf <float>`: Minimum probability for a garment to count (filters + outfit diversity)  [default: 0.5]
* `--uncropped`: With --garment, the garment must not be cut off by the frame edge
* `--diversify-outfits`: With --max-keep, also spread the selection across outfits
* `--diversify-semantic`: With --max-keep, also spread the selection semantically (CLIP embeddings; needs --embeddings)
* `--nsfw / --no-nsfw`: NudeNet nudity check (default: on when a NudeNet URL is configured; --no-nsfw opts out)
* `--nudenet-url <str>`: NudeNet server origin, e.g. http://nudenet:8080 (ARGUS_CURATOR_NUDENET_URL)
* `--erax-url <str>`: EraX-NSFW server origin, e.g. http://erax:8080 (ARGUS_CURATOR_ERAX_URL)
* `--watermark-url <str>`: Watermark detector origin, e.g. http://watermark:8080 (ARGUS_CURATOR_WATERMARK_URL)
* `--nsfw-threshold <float>`: Drop images whose exposed-nudity score is at or above this (0.2..1; 0.2, any reported exposure, is recommended)
* `--nsfw-label <str>`: Per-class thresholds, comma-separated LABEL=score (e.g. FEMALE_BREAST_EXPOSED=0.5,BELLY_EXPOSED=0.8)
* `--nsfw-exposed-labels <str>`: NudeNet classes --nsfw-threshold is taken over (default: the 5 exposed)
* `--content-ratings <str>`: Keep only these NudeNet content ratings, comma-separated: safe, suggestive, explicit
* `--guard / --no-guard`: SingGuard policy check (default: on when a SingGuard URL is configured; --no-guard opts out)
* `--singguard-url <str>`: SingGuard server origin, e.g. http://guard:9150 (ARGUS_CURATOR_SINGGUARD_URL)
* `--body-pose / --no-body-pose`: Body pose from argus-puppet (default: on when a puppet URL is configured; --no-body-pose opts out)
* `--puppet-url <str>`: argus-puppet server origin, e.g. http://puppet:8220 (ARGUS_CURATOR_PUPPET_URL)
* `--guard-policy <str>`: SingGuard policy: default (the policy file, else SingGuard&#x27;s rules) or adult (allows adult nudity)  [default: default]
* `--guard-thinking <str>`: SingGuard mode: fast, fast-slow, slow or cascade (default: ARGUS_CURATOR_SINGGUARD_THINKING, else cascade)
* `--guard-variants <str>`: Also judge every image under these policies, comma-separated (one more SingGuard pass each)
* `--guard-policies <str>`: Which policies&#x27; verdicts --guard-unsafe/--guard-rules read, comma-separated; any failing drops (default: the official one)
* `--guard-unsafe`: Drop images SingGuard judged unsafe, under any rule
* `--guard-rules <str>`: Drop images where one of these SingGuard rules fired, comma-separated (e.g. A,C)
* `--drop-nsfw`: Reject images NudeNet reads as exposed (fixed &gt;= 0.2 threshold; ignores --nsfw-threshold/--nsfw-label) before scenes, garments and SingGuard (needs NudeNet / --nudenet-url)
* `--drop-no-face`: Reject images with no face before scenes, garments and SingGuard (needs --faces)
* `--drop-no-age`: Reject images with no MiVOLO, body-only or set age before scenes, garments and SingGuard (needs --mivolo)
* `--drop-junk`: Reject images whose zero-shot junk probability reaches --junk-threshold, before SingGuard (needs --embeddings)
* `--minor-exposed <str>`: Under-18 rule: frame (default; a young age and any exposure in the frame) or overlap (the exposure must also sit on a young person&#x27;s box). Or ARGUS_CURATOR_MINOR_EXPOSED
* `--crops`: Crop each image that has a &lt;image&gt;.crop.json sidecar ({left, top, right, bottom}, displayed pixels) in memory before every check, and export it cropped (--copy-to only). Sources are never changed.
* `--detect-watermarks`: Find watermarks with the detector (--watermark-url) and cut them away at the frame&#x27;s edges; implies --crops. A watermark no edge cut removes rejects the image (crop:overlay).
* `--max-cut <float>`: Most of a side one edge cut may take (--detect-watermarks)  [default: 0.15]
* `--keep-overlays`: Keep images whose watermark cannot be cut away, uncropped, instead of rejecting
* `--xmp`: Write an XMP sidecar beside each exported file (face regions, names, content rating)
* `--xmp-sources`: Merge face regions, names and content rating into sidecars beside every scanned original (including rejected ones; independent of --xmp / --copy-to). Writes into the scanned folder
* `--carry-sidecars`: Transfer each exported image&#x27;s &lt;stem&gt;.txt / &lt;file&gt;.xmp / &lt;stem&gt;.xmp / &lt;stem&gt;.json with it, in the same mode
* `--run-stats <path>`: JSON file copied (pretty-printed) to &lt;dest&gt;/run_stats.json with the export
* `--face-names <str>`: Person names for the sidecars by cluster, comma-separated (face_1=Ada,face_2=Bo)
* `--csv <path>`: Write the per-image CSV report here
* `--json <path>`: Write the full ScanSummary JSON here
* `-v, --verbose`: Print per-image details
* `--help`: Show this message and exit.

## `argus-curator serve`

Start the argus-curator micro-server (FastAPI) on :8101.

Scan folders and export destinations from request bodies are resolved
relative to --source-root / --export-root; the endpoints refuse when their
root is not configured.

Every route that is not a read (scan, select, faces, upload, delete, export,
cancel, purge), and /image and /thumb, needs ARGUS_CURATOR_API_TOKEN as a bearer token once it is
set. Unset, those routes are open on a loopback bind and answer 503 on any
other (--host 0.0.0.0, as in the Docker image).

**Usage**:

```console
$ argus-curator serve [OPTIONS]
```

**Options**:

* `-p, --port <int>`: Port to listen on  [default: 8101]
* `--host <str>`: Host to bind to (loopback by default). Off loopback (e.g. 0.0.0.0) every write, /image and /thumb need ARGUS_CURATOR_API_TOKEN as a bearer token  [default: 127.0.0.1]
* `--cors`: Enable CORS for the localhost dev frontend (:3000)
* `--cors-origin <list[str]>`: Allowed CORS origin (repeatable; implies CORS; or ARGUS_CURATOR_CORS_ORIGINS)
* `--cors-any`: Allow ANY origin, credential-less (public demos only; implies CORS)
* `--trusted-host <list[str]>`: DNS name this server is reached by, whose requests are allowed (repeatable; or ARGUS_CURATOR_TRUSTED_HOSTS). IP literals and localhost need none. Any other Host is refused.
* `--source-root <str>`: Root that scan/thumb/upload paths resolve under (ARGUS_CURATOR_SCAN_ROOT)
* `--export-root <str>`: Root that export destinations resolve under (ARGUS_CURATOR_EXPORT_ROOT)
* `--allow-move`: Permit destructive mode=&quot;move&quot; exports (default: rejected)
* `--allow-delete`: Let POST /scan/{id}/delete remove any scanned image (ARGUS_CURATOR_ALLOW_DELETE / ARGUS_CURATOR_DEVMODE; default: only under-18 exposed images)
* `--minor-exposed <str>`: Under-18 rule: frame (default; a young age and any exposure in the frame) or overlap (the exposure must also sit on a young person&#x27;s box). Or ARGUS_CURATOR_MINOR_EXPOSED
* `--help`: Show this message and exit.

## `argus-curator detectors`

Report which optional detectors/backends are available.

**Usage**:

```console
$ argus-curator detectors [OPTIONS]
```

**Options**:

* `--help`: Show this message and exit.

## `argus-curator fairface-convert`

Convert the FairFace PyTorch weights to the ONNX model --fairface runs.

Download the weights from the FairFace repo (github.com/dchen236/FairFace,
CC BY 4.0). Needs: pip install argus-curator

**Usage**:

```console
$ argus-curator fairface-convert [OPTIONS] {weights}
```

**Arguments**:

* `weights <path>`: Official FairFace 7-race weights (fairface_alldata_20191111.pt)  [required]

**Options**:

* `-o, --output <path>`: Where to write the ONNX model (default: model cache)
* `--help`: Show this message and exit.

## `argus-curator mivolo-convert`

Fetch, verify and convert MiVOLO v2 to the ONNX model --mivolo runs.

Weights: huggingface.co/iitolstykh/mivolo_v2 (Apache-2.0), pinned by commit
and sha256. Needs: pip install argus-curator

**Usage**:

```console
$ argus-curator mivolo-convert [OPTIONS]
```

**Options**:

* `--weights <path>`: Local model.safetensors (default: download the pinned iitolstykh/mivolo_v2)
* `-o, --output <path>`: Where to write the ONNX model (default: model cache)
* `--help`: Show this message and exit.

## `argus-curator places365-convert`

Fetch, verify and convert a Places365-CNN to the ONNX model --scenes runs.

Weights: places2.csail.mit.edu (CC BY), pinned by sha256 since upstream
serves them over plain HTTP. Needs: pip install argus-curator

**Usage**:

```console
$ argus-curator places365-convert [OPTIONS]
```

**Options**:

* `--arch <str>`: resnet18 (default, 45 MB) or resnet50 (97 MB, ~1 pt better top-1)  [default: resnet18]
* `--weights <path>`: Local &lt;arch&gt;_places365.pth.tar (default: download it; sha256-checked)
* `-o, --output <path>`: Where to write the ONNX model (default: model cache)
* `--help`: Show this message and exit.

## `argus-curator garments-convert`

Fetch, verify and convert the Fashionpedia garment detector for --garments.

Weights: huggingface.co/valentinafevu/yolos-fashionpedia (MIT; trained on
Fashionpedia, CC BY 4.0), pinned by commit and sha256.
Needs: pip install argus-curator

**Usage**:

```console
$ argus-curator garments-convert [OPTIONS]
```

**Options**:

* `--checkpoint <path>`: Local dir with config.json + pytorch_model.bin (default: download the pinned one)
* `-o, --output <path>`: Where to write the ONNX model (default: model cache)
* `--help`: Show this message and exit.

## `argus-curator embeddings-convert`

Fetch, verify and convert the CLIP image tower for --embeddings.

Weights: huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K (MIT;
DataComp-1B CLIP ViT-L/14), pinned by commit and sha256. Only the image
tower and its projection are exported (~1.2 GB fp32). With --prompts, the
text tower embeds the zero-shot prompts into the pinned prompt file the
package ships (a maintainer step; scans never run the text tower).
Needs: pip install argus-curator

**Usage**:

```console
$ argus-curator embeddings-convert [OPTIONS]
```

**Options**:

* `--checkpoint <path>`: Local dir with config.json + pytorch_model.bin (default: download the pinned one)
* `-o, --output <path>`: Where to write the ONNX model (default: model cache)
* `--prompts`: Instead, embed the zero-shot prompts with the text tower and write the pinned prompt file (default: the package&#x27;s data/clip_prompts.json; a maintainer step)
* `--help`: Show this message and exit.

## `argus-curator blizzard-unpack`

Unpack Blizzard Challenge 2027 parquet into clips a speech scan reads.

Takes NURC (nilc-nlp/nurc_tts) and FalAR-TTS (inesc-id/FalAR-TTS) shards.
Then: scan DEST --modality speech. Needs: pip install argus-curator

**Usage**:

```console
$ argus-curator blizzard-unpack [OPTIONS] {source} {dest}
```

**Arguments**:

* `source <path>`: A .parquet shard, or a folder of them, from the Blizzard 2027 datasets  [required]
* `dest <path>`: New or empty folder for the clips and blizzard.tsv  [required]

**Options**:

* `--help`: Show this message and exit.

## `argus-curator dnsmos-fetch`

Fetch the DNSMOS P.835 model a speech scan&#x27;s --mos runs.

microsoft/DNS-Challenge (code MIT, other content CC BY 4.0), pinned by
commit and sha256; 1.2 MB, runs on onnxruntime (argus-curator).

**Usage**:

```console
$ argus-curator dnsmos-fetch [OPTIONS]
```

**Options**:

* `-o, --output <path>`: Where to write the model (default: model cache)
* `--help`: Show this message and exit.

## `argus-curator speaker-fetch`

Fetch the speaker-embedding model a speech scan&#x27;s --speakers runs.

WeSpeaker&#x27;s ECAPA-TDNN (VoxCeleb2, large-margin fine-tuned; code
Apache-2.0, model CC BY 4.0), pinned by Hugging Face revision and
sha256; 25 MB, runs on onnxruntime (argus-curator).

**Usage**:

```console
$ argus-curator speaker-fetch [OPTIONS]
```

**Options**:

* `-o, --output <path>`: Where to write the model (default: model cache)
* `--help`: Show this message and exit.

## `argus-curator lid-convert`

Fetch, verify and convert the language-ID model a speech scan&#x27;s --language-id runs.

SpeechBrain&#x27;s VoxLingua107 ECAPA-TDNN (speechbrain/lang-id-voxlingua107-ecapa,
Apache-2.0; VoxLingua107 data CC BY 4.0), pinned by Hugging Face revision
and sha256; 107 languages, ~85 MB fp32. Writes the ONNX model and its
conversion record (&lt;model&gt;.json) beside it; the scan runs it on onnxruntime
alone (argus-curator). Needs: pip install argus-curator

**Usage**:

```console
$ argus-curator lid-convert [OPTIONS]
```

**Options**:

* `--checkpoint <path>`: Local dir with embedding_model.ckpt, classifier.ckpt and label_encoder.txt (default: download the pinned ones)
* `-o, --output <path>`: Where to write the ONNX model (default: model cache)
* `--help`: Show this message and exit.

## `argus-curator vad-fetch`

Fetch the Silero VAD model a speech scan&#x27;s --vad silero runs.

snakers4/silero-vad (MIT), pinned by release commit and sha256; 2.3 MB,
runs on onnxruntime on CPU (argus-curator).

**Usage**:

```console
$ argus-curator vad-fetch [OPTIONS]
```

**Options**:

* `-o, --output <path>`: Where to write the model (default: model cache)
* `--help`: Show this message and exit.

## `argus-curator schema`

Emit the wire-contract JSON Schema consumers codegen against.

Run without flags to (re)write the committed schema; run with --check in CI
to fail if the models have drifted from the committed artifact.

**Usage**:

```console
$ argus-curator schema [OPTIONS]
```

**Options**:

* `-o, --output <path>`: Where to write the JSON Schema  [default: schema/curator-wire.schema.json]
* `--check`: Exit non-zero if the committed schema is stale (for CI)
* `--help`: Show this message and exit.
