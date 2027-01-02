"""CLI: request mistakes fail before the scan, not after it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner  # noqa: E402

from argus_curator.cli import app  # noqa: E402

runner = CliRunner()

_MODEL_ENVS = (
    "ARGUS_CURATOR_FAIRFACE_MODEL",
    "ARGUS_CURATOR_MIVOLO_MODEL",
    "ARGUS_CURATOR_PLACES365_MODEL",
    "ARGUS_CURATOR_GARMENTS_MODEL",
)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--scene", "beech"], "unknown Places365 scene"),
        (["--garment", "tshirt"], "garments"),
        (["--min-age", "40", "--max-age", "25"], "above max_age_years"),
        (["--min-short-side", "256"], "greater than or equal to 512"),
    ],
)
def test_bad_filters_fail_before_scanning(dataset: Path, tmp_path: Path, args: list[str], message: str) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--csv", str(tmp_path / "r.csv"), *args])
    assert result.exit_code == 2, result.output
    assert message in result.output
    assert "Scanning" not in result.output


@pytest.mark.parametrize(
    ("flag", "command"),
    [
        ("--fairface", "fairface-convert"),
        ("--mivolo", "mivolo-convert"),
        ("--scenes", "places365-convert"),
        ("--garments", "garments-convert"),
    ],
)
def test_missing_model_fails_before_scanning(dataset: Path, tmp_path: Path, flag: str, command: str) -> None:
    env = {name: str(tmp_path / "absent.onnx") for name in _MODEL_ENVS}
    result = runner.invoke(app, ["scan", str(dataset), flag], env=env)
    assert result.exit_code == 1, result.output
    assert command in result.output
    assert "Scanning" not in result.output


def test_xmp_without_a_destination_fails_before_scanning(dataset: Path) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--xmp"])
    assert result.exit_code == 2, result.output
    assert "--copy-to" in result.output and "Scanning" not in result.output


@pytest.mark.parametrize("flag", [["--carry-sidecars"], ["--run-stats", "stats.json"]])
def test_export_extras_without_a_destination_fail_before_scanning(dataset: Path, flag: list[str]) -> None:
    result = runner.invoke(app, ["scan", str(dataset), *flag])
    assert result.exit_code == 2, result.output
    assert "--copy-to" in result.output and "Scanning" not in result.output


def test_carry_sidecars_and_run_stats_on_a_copy(dataset: Path, tmp_path: Path) -> None:
    (dataset / "personA" / "s2" / "img.txt").write_text("caption")
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({"session": "cli"}))
    dest = tmp_path / "out"
    result = runner.invoke(
        app,
        ["scan", str(dataset), "--min-score", "0", "--copy-to", str(dest)]
        + ["--carry-sidecars", "--run-stats", str(stats)],
    )
    assert result.exit_code == 0, result.output
    assert "Sidecars carried -> 1" in result.output
    assert (dest / "personA" / "s2" / "img.txt").read_text() == "caption"
    assert json.loads((dest / "run_stats.json").read_text()) == {"session": "cli"}


def test_a_move_names_every_file_it_left_behind(dataset: Path, tmp_path: Path) -> None:
    dest = tmp_path / "out"
    taken = dest / "personA" / "s2" / "img.png"
    taken.parent.mkdir(parents=True)
    taken.write_bytes(b"an earlier image")
    result = runner.invoke(app, ["scan", str(dataset), "--min-score", "0", "--move-to", str(dest)])
    assert result.exit_code == 0, result.output
    assert ", 1 skipped -> " in result.output and "1 file(s) were not moved" in result.output
    assert "personA/s2/img.png stayed in the source; kept personA/s2/img.png" in result.output
    assert taken.read_bytes() == b"an earlier image" and (dataset / "personA" / "s2" / "img.png").is_file()


def test_run_stats_must_be_a_json_object(dataset: Path, tmp_path: Path) -> None:
    stats = tmp_path / "stats.json"
    stats.write_text("[1, 2]")
    result = runner.invoke(app, ["scan", str(dataset), "--copy-to", str(tmp_path / "out"), "--run-stats", str(stats)])
    assert result.exit_code == 2, result.output
    assert "JSON object" in result.output and "Scanning" not in result.output


def test_nsfw_thresholds_without_nudenet_fail_before_scanning(dataset: Path) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--nsfw-threshold", "0.5"])
    assert result.exit_code == 1, result.output
    assert "NudeNet" in result.output and "Scanning" not in result.output


def test_nsfw_required_without_url_fails_before_scanning(dataset: Path) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--nsfw"])
    assert result.exit_code == 1, result.output
    assert "--nudenet-url" in result.output and "Scanning" not in result.output


def test_opting_out_while_filtering_on_nsfw_is_an_error(dataset: Path) -> None:
    result = runner.invoke(
        app, ["scan", str(dataset), "--no-nsfw", "--nsfw-threshold", "0.5", "--nudenet-url", "http://n:1"]
    )
    assert result.exit_code == 1, result.output
    assert "--no-nsfw" in result.output


@pytest.mark.parametrize("flags", [["--guard-unsafe"], ["--guard-rules", "A,C"]])
def test_guard_filters_without_singguard_fail_before_scanning(dataset: Path, flags: list[str]) -> None:
    result = runner.invoke(app, ["scan", str(dataset), *flags])
    assert result.exit_code == 1, result.output
    assert "SingGuard" in result.output and "Scanning" not in result.output


def test_guard_required_without_url_fails_before_scanning(dataset: Path) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--guard"])
    assert result.exit_code == 1, result.output
    assert "--singguard-url" in result.output and "Scanning" not in result.output


def test_bad_singguard_thinking_mode_fails_before_scanning(dataset: Path) -> None:
    result = runner.invoke(
        app,
        ["scan", str(dataset), "--singguard-url", "http://g:1"],
        env={"ARGUS_CURATOR_SINGGUARD_THINKING": "turbo"},
    )
    assert result.exit_code == 1, result.output
    assert "fast-slow" in result.output and "Scanning" not in result.output


def test_unknown_guard_thinking_flag_fails_before_scanning(dataset: Path) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--singguard-url", "http://g:1", "--guard-thinking", "turbo"])
    assert result.exit_code == 1, result.output
    assert "fast-slow" in result.output and "Scanning" not in result.output


def test_guard_policies_must_be_judged_before_scanning(dataset: Path) -> None:
    args = ["scan", str(dataset), "--singguard-url", "http://g:1", "--guard-policy", "adult", "--guard-unsafe"]
    result = runner.invoke(app, [*args, "--guard-policies", "adult,adult-cautious"])
    assert result.exit_code == 1, result.output
    assert "--guard-variants" in result.output and "Scanning" not in result.output
    result = runner.invoke(app, [*args, "--guard-variants", "adult-nope"])
    assert result.exit_code == 1 and "adult-nope" in result.output


def test_unknown_guard_policy_fails_before_scanning(dataset: Path) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--singguard-url", "http://g:1", "--guard-policy", "nsfw"])
    assert result.exit_code == 1, result.output
    assert "default, adult" in result.output and "Scanning" not in result.output


@pytest.mark.parametrize(
    "value", ["FEMALE_BREAST_EXPOSED", "FEMALE_BREAST_EXPOSED=lots", "=0.5", "NOT_A_CLASS=0.5", "BELLY_EXPOSED=0.1"]
)
def test_bad_nsfw_label_thresholds_fail_before_scanning(dataset: Path, value: str) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--nsfw-label", value, "--nudenet-url", "http://n:1"])
    assert result.exit_code == 2, result.output
    assert "Scanning" not in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--drop-no-face"], "--drop-no-face needs --faces"),
        (["--drop-no-age"], "--drop-no-age needs --mivolo"),
        (["--faces", "--drop-no-age"], "--drop-no-age needs --mivolo"),
        (["--drop-nsfw"], "--drop-nsfw needs NudeNet"),
        (["--drop-nsfw", "--nudenet-url", "http://n:1", "--no-nsfw"], "--drop-nsfw needs NudeNet"),
    ],
)
def test_prefilter_without_its_face_check_fails_before_scanning(dataset: Path, args: list[str], message: str) -> None:
    result = runner.invoke(app, ["scan", str(dataset), *args])
    assert result.exit_code == 2, result.output
    assert message in result.output and "Scanning" not in result.output


def test_drop_nsfw_is_recorded_on_the_summary(dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator import nsfw as nsfw_mod

    # NudeNet "runs" but scores nothing, so the scan records the rule and drops nothing.
    monkeypatch.setattr(nsfw_mod, "check_images", lambda *a, **k: True)
    out = tmp_path / "s.json"
    result = runner.invoke(
        app, ["scan", str(dataset), "--drop-nsfw", "--nudenet-url", "http://n:1", "--json", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["prefilter_config"]["drop_nsfw"] is True


def test_rejected_frames_do_not_count_as_failed_checks(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_curator import nsfw as nsfw_mod
    from argus_curator.models import NsfwResult

    def score_all(results: list, *_a: object, **_k: object) -> bool:
        for row in results:
            row.nsfw = NsfwResult(exposed_score=0.0)
        return True

    monkeypatch.setattr(nsfw_mod, "check_images", score_all)
    result = runner.invoke(app, ["scan", str(dataset), "--nudenet-url", "http://n:1"])
    assert result.exit_code == 0, result.output
    assert "NudeNet:" in result.output and "could not be checked" not in result.output


def test_unknown_minor_exposed_mode_fails_before_scanning(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "frame")  # restored after the flag overwrites it
    result = runner.invoke(app, ["scan", str(dataset), "--minor-exposed", "loose"])
    assert result.exit_code == 2, result.output
    assert "ARGUS_CURATOR_MINOR_EXPOSED must be one of frame, overlap" in result.output
    assert "Scanning" not in result.output


def test_unknown_minor_exposed_env_fails_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_CURATOR_MINOR_EXPOSED", "loose")
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 2, result.output
    assert "must be one of frame, overlap" in result.output


def test_singguard_summary_does_not_break_the_export_report(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SingGuard line once reused `mode`, so the "Copied N images" lookup raised KeyError."""
    from argus_curator import guard as guard_mod

    monkeypatch.setattr(guard_mod, "check_images", lambda *a, **k: True)
    out = tmp_path / "out"
    result = runner.invoke(app, ["scan", str(dataset), "--singguard-url", "http://g:1", "--copy-to", str(out)])
    assert result.exit_code == 0, result.output
    assert "SingGuard:" in result.output and "Copied " in result.output


def test_semantic_dupes_without_embeddings_fails_before_scanning(dataset: Path) -> None:
    result = runner.invoke(app, ["scan", str(dataset), "--semantic-dupes"])
    assert result.exit_code == 2, result.output
    assert "--embeddings" in result.output and "Scanning" not in result.output


def test_serve_binds_loopback_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    bound: list[str] = []
    monkeypatch.setattr(uvicorn, "run", lambda app_, host, port: bound.append(host))
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 0, result.output
    assert bound == ["127.0.0.1"]
    assert "Warning" not in result.output


def test_serve_warns_when_bound_to_the_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    bound: list[str] = []
    monkeypatch.setattr(uvicorn, "run", lambda app_, host, port: bound.append(host))
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0"])
    assert result.exit_code == 0, result.output
    assert bound == ["0.0.0.0"]
    assert "ARGUS_CURATOR_API_TOKEN" in result.output and "503" in result.output


@pytest.mark.parametrize("modality", ["image", "speech"])
def test_two_export_destinations_are_refused_before_anything_moves(
    dataset: Path, tmp_path: Path, modality: str
) -> None:
    before = sorted(p.relative_to(dataset) for p in dataset.rglob("*"))
    result = runner.invoke(
        app,
        [
            "scan",
            str(dataset),
            "--modality",
            modality,
            "--copy-to",
            str(tmp_path / "copy"),
            "--move-to",
            str(tmp_path / "move"),
        ],
    )
    assert result.exit_code == 2, result.output
    assert "--copy-to and --move-to" in result.output
    assert "Scanning" not in result.output
    assert sorted(p.relative_to(dataset) for p in dataset.rglob("*")) == before
    assert not (tmp_path / "move").exists()


def test_scan_refuses_consent_before_transferring_files(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_curator import consent, export

    dest = tmp_path / "exported"
    csv_out = tmp_path / "report.csv"
    exported: list[bool] = []

    def fake_gate(req: object, summary: object) -> None:
        raise consent.ConsentRefused("release revoked")

    def fake_export(summary: object, req: object, **kwargs: object) -> None:
        exported.append(True)
        raise AssertionError("export_selection must not run when consent is refused")

    monkeypatch.setattr(consent, "face_source_gate", fake_gate)
    monkeypatch.setattr(export, "export_selection", fake_export)
    result = runner.invoke(app, ["scan", str(dataset), "--copy-to", str(dest), "--csv", str(csv_out)])
    assert result.exit_code == 2, result.output
    assert "consent refused" in result.output
    assert exported == []
    assert not dest.exists()
