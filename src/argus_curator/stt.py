"""Speech-to-text for the speech scan's CER check, on argus-echo (#203).

Curator ships no STT model: it speaks argus-echo's ``stt`` contract (``POST /transcribe``, one WAV in, a
``Transcription`` out) and never imports ``argus_echo``. The server's URL is environment only
(``ARGUS_CURATOR_STT_URL``, else the suite-wide ``ARGUS_WHISPER_URL``; see :mod:`argus_curator.remote`), and
clips are sent only when it is set.
"""

from __future__ import annotations

import io
import re
import time
import urllib.error
import uuid

import numpy as np
from argus_cortex.moderation.transport import CheckFailed, post_json, service_url

from argus_curator.remote import MAX_FAILURES_WITHOUT_SUCCESS, RemoteService

__all__ = ["URL_ENV", "EchoTranscriber", "SttFailed", "client", "configured"]

PEER = "whisper"  # the argus.peer label of argus-echo's STT engine
URL_ENV = "ARGUS_CURATOR_STT_URL"
TIMEOUT_ENV = "ARGUS_CURATOR_STT_TIMEOUT"
WORKERS_ENV = "ARGUS_CURATOR_STT_WORKERS"  # unused: clips go one at a time
DEFAULT_TIMEOUT = 120.0  # a cold engine loads its model inside the first request
# echo answers 503 while another request is loading the model or every slot is taken.
ATTEMPTS = 3
RETRY_WAIT_S = 10.0

_LANGUAGE = re.compile(r"([a-z]{2})(?:[-_][a-z0-9]+)*")


class SttFailed(CheckFailed):
    """One clip could not be transcribed."""


def _multipart(audio: bytes, language: str | None) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    # The filename is a constant: a clip's path says who spoke, and echo does not need it.
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="clip.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + audio
    if language:
        body += f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n{language}'.encode()
    return body + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def _wav(samples: np.ndarray, sample_rate: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class EchoTranscriber:
    """A :class:`argus_curator.speech.Transcriber` on the server at *base_url*. One per scan.

    After ``MAX_FAILURES_WITHOUT_SUCCESS`` failures in a row the server is taken to be down, and the clips left
    fail at once instead of each waiting out its timeout.
    """

    def __init__(self, base_url: str, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.url = service_url(base_url, "/transcribe", "speech-to-text")
        self.timeout = timeout
        self._failed_in_a_row = 0

    def transcribe(self, samples: np.ndarray, sample_rate: int, language: str | None = None) -> str:
        if self._failed_in_a_row >= MAX_FAILURES_WITHOUT_SUCCESS:
            raise SttFailed("speech-to-text is not answering")
        # A corpus label such as "pt-BR" is sent as "pt"; anything else is left for echo to detect.
        match = _LANGUAGE.fullmatch((language or "").strip().lower())
        body, content_type = _multipart(_wav(samples, sample_rate), match[1] if match else None)
        try:
            text = self._post(body, content_type)
        except SttFailed:
            self._failed_in_a_row += 1
            raise
        self._failed_in_a_row = 0
        return text

    def _post(self, body: bytes, content_type: str) -> str:
        for attempt in range(1, ATTEMPTS + 1):
            try:
                payload = post_json(self.url, body, content_type, self.timeout, "speech-to-text", SttFailed)
                break
            except SttFailed as exc:
                busy = isinstance(exc.__cause__, urllib.error.HTTPError) and exc.__cause__.code == 503
                if not busy or attempt == ATTEMPTS:
                    raise
                time.sleep(RETRY_WAIT_S)
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            raise SttFailed("speech-to-text answered without a transcript")
        return text


SERVICE = RemoteService(PEER, URL_ENV, TIMEOUT_ENV, WORKERS_ENV, EchoTranscriber, DEFAULT_TIMEOUT, 1)


def client() -> EchoTranscriber | None:
    """A transcriber for the configured server, or ``None`` when none is configured.

    A malformed URL raises :class:`~argus_curator.runtime.ModelUnavailable`, naming the variable only.
    """
    return SERVICE.client()


def configured() -> bool:
    """A URL is set. A malformed one counts, so a scan fails on it rather than skipping the check."""
    return SERVICE.configured()
