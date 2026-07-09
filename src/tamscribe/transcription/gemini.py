"""Gemini transcription client.

Handles the three realities of transcribing long audio against a hosted LLM:

* files above the 20 MB inline limit must go through the File API, and an
  uploaded file must reach the ``ACTIVE`` state before it can be referenced;
* a single response can stop at the output-token limit (``MAX_TOKENS``), so
  the transcript is continued in the same chat session until it finishes;
* the API throws transient errors (429/5xx) under load, so calls are retried
  with exponential backoff.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

log = logging.getLogger(__name__)

T = TypeVar("T")

TRANSCRIBE_PROMPT = """\
You are a professional Tamil transcriptionist. Listen to the attached audio and
produce a complete, word-for-word transcript of all SPOKEN Tamil, in Tamil script.

Rules:
- Do not summarize, condense, or skip any spoken content.
- Start each paragraph with a timestamp in [MM:SS] format, relative to the start
  of this audio.
- When a passage is sung (songs, hymns, chanting with melody), do NOT transcribe
  the lyrics. Instead output a single line: [MM:SS] [பாடல்] and continue with the
  next spoken passage.
- Output only the transcript. No introduction, no commentary, no translation.
"""

CONTINUE_PROMPT = "Continue exactly where you left off, starting from the last sentence."

_RETRYABLE_CODES = {429, 500, 502, 503, 504}
_MAX_CONTINUATIONS = 20


class TranscriptionError(RuntimeError):
    """Raised when a chunk cannot be transcribed after retries."""


def _retry(fn: Callable[[], T], *, attempts: int = 4, base_delay: float = 5.0) -> T:
    """Call ``fn``, retrying transient API errors with exponential backoff."""
    for attempt in range(attempts):
        try:
            return fn()
        except genai_errors.APIError as exc:
            if exc.code not in _RETRYABLE_CODES or attempt == attempts - 1:
                raise
            delay = base_delay * (2**attempt)
            log.warning("transient API error %s, retrying in %.0fs...", exc.code, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


class GeminiTranscriber:
    """Transcribes one audio chunk at a time via the Gemini API."""

    def __init__(self, model: str, client: Any | None = None) -> None:
        # The client reads GEMINI_API_KEY from the environment. Injectable
        # for tests, so the whole class is unit-testable without network.
        self.client = client or genai.Client()
        self.model = model

    def transcribe_file(self, audio_path: Path) -> str:
        """Upload one chunk, transcribe it fully, and clean up the upload."""
        uploaded = _retry(lambda: self.client.files.upload(file=str(audio_path)))
        try:
            uploaded = self._wait_until_active(uploaded)
            return self._transcribe_uploaded(uploaded)
        finally:
            # Free the File API quota regardless of success.
            try:
                self.client.files.delete(name=uploaded.name)
            except genai_errors.APIError:
                log.warning("could not delete remote file %s", uploaded.name)

    def _wait_until_active(self, uploaded: Any, *, timeout_s: float = 300.0) -> Any:
        """The File API processes uploads asynchronously; poll until usable."""
        deadline = time.monotonic() + timeout_s
        while getattr(uploaded.state, "name", uploaded.state) == "PROCESSING":
            if time.monotonic() > deadline:
                raise TranscriptionError(f"upload {uploaded.name} stuck in PROCESSING")
            time.sleep(2)
            uploaded = self.client.files.get(name=uploaded.name)
        if getattr(uploaded.state, "name", uploaded.state) == "FAILED":
            raise TranscriptionError(f"upload {uploaded.name} failed server-side")
        return uploaded

    def _transcribe_uploaded(self, uploaded: Any) -> str:
        chat = self.client.chats.create(model=self.model)
        response = _retry(lambda: chat.send_message([uploaded, TRANSCRIBE_PROMPT]))
        parts = [response.text or ""]

        # If the model ran out of output tokens, keep asking it to continue
        # within the same chat so it retains the audio context.
        continuations = 0
        while self._hit_token_limit(response):
            continuations += 1
            if continuations > _MAX_CONTINUATIONS:
                raise TranscriptionError(
                    "transcript did not finish after "
                    f"{_MAX_CONTINUATIONS} continuations; chunk may be too long"
                )
            log.info("output limit hit, requesting continuation %d...", continuations)
            response = _retry(lambda: chat.send_message(CONTINUE_PROMPT))
            parts.append(response.text or "")

        return "\n".join(part.strip() for part in parts if part.strip())

    @staticmethod
    def _hit_token_limit(response: Any) -> bool:
        candidates = getattr(response, "candidates", None)
        if not candidates:
            return False
        reason = candidates[0].finish_reason
        return reason == types.FinishReason.MAX_TOKENS or reason == "MAX_TOKENS"
