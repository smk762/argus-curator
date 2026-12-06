"""The container runs unprivileged: the API writes to and deletes from the mounted dataset."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _last_user(dockerfile: Path) -> str | None:
    users = re.findall(r"^USER\s+(\S+)", dockerfile.read_text(), flags=re.MULTILINE)
    return users[-1] if users else None


def test_every_image_ends_on_a_non_root_user() -> None:
    for name in ("Dockerfile", "Dockerfile.overlay"):
        user = _last_user(ROOT / name)
        assert user is not None, f"{name} sets no USER, so it runs as root"
        assert user.split(":")[0] not in ("root", "0"), f"{name} ends on USER {user}"


def test_the_image_user_is_uid_1000_with_its_own_home() -> None:
    text = (ROOT / "Dockerfile").read_text()
    assert _last_user(ROOT / "Dockerfile") == "curator"
    assert re.search(r"useradd --uid 1000 --gid 1000 .*--home-dir /home/curator", text)
    assert "ENV HOME=/home/curator" in text


def test_compose_mounts_and_points_nothing_at_root_home() -> None:
    """A /root path would be unwritable (or unreadable) by the unprivileged user."""
    lines = (ROOT / "docker-compose.yaml").read_text().splitlines()
    settings = [line.strip() for line in lines if line.strip().startswith("- ")]
    assert not [line for line in settings if "/root/" in line]
    assert "- HOME=/home/curator" in settings
