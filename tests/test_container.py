"""The container runs unprivileged: the API writes to and deletes from the mounted dataset."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _last_user(dockerfile: Path) -> str | None:
    # Instructions are case-insensitive and may be indented.
    users = re.findall(r"^\s*USER\s+(\S+)", dockerfile.read_text(), flags=re.MULTILINE | re.IGNORECASE)
    return users[-1] if users else None


def _root_home_settings(compose: str) -> list[str]:
    """The compose settings naming /root itself or a path under it (``/root``, ``/root:ro``, ``/root/x``)."""
    settings = [line.strip() for line in compose.splitlines() if line.strip().startswith("- ")]
    return [line for line in settings if re.search(r"(?<![\w.-])/root(?![\w.-])", line)]


def test_every_image_ends_on_a_non_root_user() -> None:
    for name in ("Dockerfile",):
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
    text = (ROOT / "docker-compose.yaml").read_text()
    assert not _root_home_settings(text)
    assert "- HOME=/home/curator" in [line.strip() for line in text.splitlines()]


def test_the_checks_read_dockerfile_and_compose_spellings_docker_accepts(tmp_path: Path) -> None:
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM x\nUSER curator\n  user root\n")
    assert _last_user(dockerfile) == "root"
    compose = (
        "    - /root:/cache\n    - HOME=/root\n    - ~/.cache:/root/.cache\n    - /rootless:/x\n    - /home/root:/y\n"
    )
    assert _root_home_settings(compose) == ["- /root:/cache", "- HOME=/root", "- ~/.cache:/root/.cache"]
