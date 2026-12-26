"""What the repo's own docs promise: every check INVARIANTS.md names is a real test, and `make smoke` cleans up."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _tests_in(path: Path) -> set[str]:
    """Every test in *path*: ``test_x``, and ``TestY::test_x`` for one in a class."""
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef):
            names |= {
                f"{node.name}::{n.name}" for n in node.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            }
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            names.add(node.name)
    return names


def test_every_check_an_invariant_names_is_a_test_that_exists() -> None:
    """A glob, a whole file or a renamed test would leave a row enforced by nothing."""
    bad: list[str] = []
    seen = 0
    for number, line in enumerate((REPO / "INVARIANTS.md").read_text(encoding="utf-8").splitlines(), 1):
        file = ""  # `::name` continues the row's last `tests/x.py::name`
        for ref in re.findall(r"`(tests/[^`]*|::[^`]*)`", line):
            path, _, name = ref.partition("::")
            file = path or file
            seen += 1
            if not (REPO / file).is_file() or name not in _tests_in(REPO / file):
                bad.append(f"INVARIANTS.md:{number}: {ref}")
    assert bad == []
    assert seen > 100  # the pattern still finds the references


@pytest.mark.skipif(shutil.which("make") is None or os.name == "nt", reason="needs make and a POSIX shell")
def test_a_failed_smoke_run_leaves_nothing_in_the_temp_folder(tmp_path: Path) -> None:
    repo, temp, log = tmp_path / "repo", tmp_path / "temp", tmp_path / "uv.log"
    repo.mkdir()
    temp.mkdir()
    shutil.copy(REPO / "Makefile", repo)  # a copy: `build` cleans the folder it runs in
    uv = tmp_path / "uv"  # builds a wheel, then fails to install or import it
    uv.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$UV_LOG"\n'
        'case "$1" in\n'
        "build) mkdir -p dist && : > dist/x.whl ;;\n"
        'venv) mkdir -p "$2" ;;\n'
        "*) exit 3 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    env = {**os.environ, "TMPDIR": str(temp), "UV_LOG": str(log)}
    done = subprocess.run(["make", "smoke", f"UV={uv}"], cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    assert (repo / "dist" / "x.whl").exists(), done.stderr
    assert done.returncode != 0
    calls = log.read_text(encoding="utf-8").splitlines()
    assert any(c.startswith("run ") and "--isolated" in c and "dist/x.whl" in c for c in calls), calls
    assert not any(c.startswith("venv ") for c in calls), calls
    assert list(temp.iterdir()) == []
