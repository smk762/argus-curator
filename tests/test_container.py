"""The container runs unprivileged: the API writes to and deletes from the mounted dataset."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _last_user(dockerfile: Path) -> str | None:
    """The USER the final build stage ends on, or ``None`` when that stage sets none.

    An earlier stage's USER does not carry into the next ``FROM``. Instructions
    are case-insensitive and may be indented.
    """
    stages = re.split(r"^\s*FROM\b", dockerfile.read_text(), flags=re.MULTILINE | re.IGNORECASE)
    users = re.findall(r"^\s*USER\s+(\S+)", stages[-1], flags=re.MULTILINE | re.IGNORECASE)
    return users[-1] if users else None


def _strings(node: object) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(key)
            yield from _strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _strings(item)


def _root_home_settings(compose: str) -> list[str]:
    """The compose values naming /root itself or a path under it (``/root``, ``/root:ro``, ``/root/x``).

    Parsed as YAML, so block and flow style, and long-syntax mounts, all count.
    """
    return [s for s in _strings(yaml.safe_load(compose)) if re.search(r"(?<![\w.-])/root(?![\w.-])", s)]


def _images() -> list[Path]:
    return sorted(p for p in ROOT.rglob("Dockerfile*") if not ({".git", ".venv", "node_modules"} & set(p.parts)))


def test_every_image_ends_on_a_non_root_user() -> None:
    images = _images()
    assert ROOT / "Dockerfile" in images
    for dockerfile in images:
        name = dockerfile.relative_to(ROOT)
        user = _last_user(dockerfile)
        assert user is not None, f"{name} sets no USER in its final stage, so it runs as root"
        assert user.split(":")[0] not in ("root", "0"), f"{name} ends on USER {user}"


def test_the_image_user_is_uid_1000_with_its_own_home() -> None:
    text = (ROOT / "Dockerfile").read_text()
    assert _last_user(ROOT / "Dockerfile") == "curator"
    assert re.search(r"useradd --uid 1000 --gid 1000 .*--home-dir /home/curator", text)
    assert "ENV HOME=/home/curator" in text


def test_compose_mounts_and_points_nothing_at_root_home() -> None:
    """A /root path would be unwritable (or unreadable) by the unprivileged user."""
    text = (ROOT / "docker-compose.yaml").read_text()
    assert not _root_home_settings(text)
    assert "- HOME=/home/curator" in [line.strip() for line in text.splitlines()]


def test_the_checks_read_dockerfile_and_compose_spellings_docker_accepts(tmp_path: Path) -> None:
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM x\nUSER curator\n  user root\n")
    assert _last_user(dockerfile) == "root"
    compose = (
        "services:\n  a:\n    volumes:\n"
        "    - /root:/cache\n    - ~/.cache:/root/.cache\n    - /rootless:/x\n    - /home/root:/y\n"
        "    environment:\n    - HOME=/root\n"
    )
    assert _root_home_settings(compose) == ["/root:/cache", "~/.cache:/root/.cache", "HOME=/root"]


def test_a_root_user_in_an_earlier_stage_does_not_cover_the_final_one(tmp_path: Path) -> None:
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM x AS build\nUSER app\nRUN make\n\nfrom y\nCOPY --from=build /a /a\n")
    assert _last_user(dockerfile) is None
    dockerfile.write_text("FROM x AS build\nUSER root\nFROM y\nUSER curator\n")
    assert _last_user(dockerfile) == "curator"


def test_flow_style_and_long_syntax_mounts_of_root_home_are_caught() -> None:
    compose = (
        'services:\n  a:\n    volumes: ["/root:/root", "/data:/data"]\n'
        "  b:\n    volumes: [/root:ro]\n"
        "  c:\n    volumes:\n      - type: bind\n        source: /root/.cache\n        target: /cache\n"
        "  d:\n    environment: {HOME: /root}\n"
    )
    assert _root_home_settings(compose) == ["/root:/root", "/root:ro", "/root/.cache", "/root"]
