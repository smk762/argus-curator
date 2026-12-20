"""Shared plumbing for the checks curator runs on a remote server (NudeNet, EraX, SingGuard).

The HTTP clients themselves are argus-cortex's (:mod:`argus_cortex.moderation`);
this module holds what is curator's: configuration from the environment, and
checking a whole scan's images in parallel.

Each server is configured by environment only, never by a request: a
request-supplied URL would let any API caller make this server send images
wherever they liked. Each check is opt-out: on whenever its URL is set, unless
a scan says otherwise.

A server's URL is found with :func:`argus_cortex.peers.peer_url`: curator's own
variable (``ARGUS_CURATOR_NUDENET_URL``) first, then the suite-wide one for that
peer (``ARGUS_NUDENET_URL``), each from the process environment and then the
suite file. ``off`` in curator's own variable turns a suite-wide server off for
curator. A value that is not an absolute http(s) URL is never "not configured":
it counts as set and fails the scan, naming the variable and never the value.

Peers: ``nudenet``, ``erax``, ``watermark``, ``singguard``, ``puppet``. Read a
server URL only through :func:`peer_base` / :class:`RemoteService`, never from
``os.environ``. ``discover=True`` (asking the suite directory) is not passed
(docs/adr/0012). ``settings.apply()`` is not called: curator reads no shared
value straight from ``os.environ``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import structlog
from argus_cortex import settings as suite_settings
from argus_cortex.moderation import ModerationConfigError
from argus_cortex.peers import PeerRefused, peer_env, peer_url

from argus_curator.imagedata import ImageData, SourceChanged, load
from argus_curator.models import ImageResult
from argus_curator.runtime import ModelUnavailable, ScanCancelled

logger = structlog.get_logger()

# Give up on the rest of a scan after this many failures with no success at all:
# the server is down or unreachable, and every further image would only wait
# out its timeout.
MAX_FAILURES_WITHOUT_SUCCESS = 8


def env_value(env: str) -> str | None:
    """*env*'s value, stripped, or ``None`` when it is unset or blank."""
    return os.environ.get(env, "").strip() or None


def env_set(env: str) -> bool:
    """*env* holds a value. A malformed one still counts, so that it fails the
    scan loudly instead of silently switching the check off."""
    return bool(os.environ.get(env, "").strip())


def float_env(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def url_env_in_use(peer: str, url_env: str) -> str:
    """The variable *peer*'s URL is read from: *url_env* (curator's own) when it holds a value or nothing names
    the peer, else the suite-wide ``ARGUS_<PEER>_URL``. For messages: it is the one to fix."""
    suite_env = peer_env(peer)
    if suite_settings.get(url_env) is None and suite_settings.get(suite_env) is not None:
        return suite_env
    return url_env


def peer_base(peer: str, url_env: str) -> str | None:
    """*peer*'s base URL (*url_env*, then the suite-wide variable), or ``None`` when it is not configured.

    A malformed value raises :class:`ModelUnavailable` naming the variable, never the value (a URL can hold a
    credential). It is never read as "not configured": a typo must not turn a check off.
    """
    try:
        return peer_url(peer, url_env)
    except PeerRefused as exc:
        raise ModelUnavailable(str(exc)) from None


def peer_set(peer: str, url_env: str) -> bool:
    """A URL is set for *peer*. A malformed one still counts, so that it fails
    the scan loudly instead of silently switching the check off."""
    try:
        return peer_url(peer, url_env) is not None
    except PeerRefused:
        return True


C = TypeVar("C")


@dataclass(frozen=True)
class RemoteService(Generic[C]):
    """One remote server's environment configuration and the client built from it.

    *make_client* takes ``(base_url, timeout)`` and raises
    :class:`ModerationConfigError` on a malformed URL. *peer* is the server's
    suite-wide name (``nudenet``): *url_env* wins, then ``ARGUS_<PEER>_URL``.
    """

    peer: str
    url_env: str
    timeout_env: str
    workers_env: str
    make_client: Callable[[str, float], C]
    default_timeout: float = 30.0
    default_workers: int = 4

    def client(self) -> C | None:
        """A client for the configured server, or ``None`` when its URL is not set."""
        base = peer_base(self.peer, self.url_env)
        if base is None:
            return None
        try:
            return self.make_client(base, float_env(self.timeout_env, self.default_timeout))
        except ModerationConfigError:
            raise ModelUnavailable(f"{self.env_in_use()} must be an http(s) URL") from None

    def configured(self) -> bool:
        """The URL is set. A malformed one still counts, so that it fails the
        scan loudly instead of silently switching the check off."""
        return peer_set(self.peer, self.url_env)

    def env_in_use(self) -> str:
        """The variable the URL is read from (see :func:`url_env_in_use`)."""
        return url_env_in_use(self.peer, self.url_env)

    def workers(self) -> int:
        return int(float_env(self.workers_env, self.default_workers))


def check_all(
    results: list[ImageResult],
    items: list[tuple[str, str, ImageData]],
    check: Callable[[bytes, str], Any],
    field: str,
    workers: int,
    progress: Callable[[int, int], None] | None = None,
    on_done: Callable[[ImageResult, int, int], None] | None = None,
    store: Callable[[ImageResult, Any], None] | None = None,
) -> None:
    """Set ``field`` on every image to ``check(data, rel_path)``, *workers* at a time.

    *store* replaces the ``setattr`` when the result goes somewhere else;
    ``field`` still names the check in logs.

    Every image in *results* is checked; the scanner leaves rejected frames
    out. An image whose check fails keeps ``None``, which the filters treat as
    a reason to exclude it. After ``MAX_FAILURES_WITHOUT_SUCCESS`` failures with
    no success the server is taken to be down and the images not yet sent stay
    unchecked, rather than each waiting out its timeout.
    """
    data_by_rel = {rel: data for rel, _abs, data in items}
    pending = [r for r in results if data_by_rel.get(r.rel_path) is not None]
    total, done, failed, succeeded = len(pending), 0, 0, 0
    if progress is not None:
        progress(0, total)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:

        def run(data: ImageData, rel: str) -> Any:
            return check(load(data), rel)

        futures = {pool.submit(run, data_by_rel[r.rel_path], r.rel_path): r for r in pending}
        try:
            for fut in as_completed(futures):
                r = futures[fut]
                try:
                    value = fut.result()
                    if store is None:
                        setattr(r, field, value)
                    else:
                        store(r, value)
                    succeeded += 1
                except CancelledError:
                    pass  # given up on below; the image stays unchecked
                except SourceChanged as exc:  # says nothing about the server
                    logger.warning("remote_check_source_changed", check=field, rel_path=r.rel_path, error=str(exc))
                except Exception as exc:  # one bad image must not fail the whole scan
                    failed += 1
                    logger.warning("remote_check_failed", check=field, rel_path=r.rel_path, error=str(exc))
                    if not succeeded and failed == MAX_FAILURES_WITHOUT_SUCCESS:
                        logger.warning("remote_server_unreachable", check=field, failed=failed, total=total)
                        for other in futures:
                            other.cancel()
                done += 1
                if on_done is not None:
                    # A chunk consumer must not be counted as a failed check,
                    # but a stop raised from it is the scanner's to handle.
                    try:
                        on_done(r, done, total)
                    except ScanCancelled:
                        raise
                    except Exception:  # pragma: no cover - a consumer's bug
                        logger.warning("remote_check_consumer_failed", check=field, rel_path=r.rel_path)
                if progress is not None and (done == total or done % 5 == 0):
                    progress(done, total)
        except BaseException:
            # A stopped scan raises out of the progress hook. Leaving the pool
            # waits for everything queued, so drop that first; only the
            # *workers* requests already with the server run to their end.
            for other in futures:
                other.cancel()
            raise
    if failed:
        logger.warning("remote_checks_failed", check=field, failed=failed, total=total)
