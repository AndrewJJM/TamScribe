"""Runtime settings, resolved from CLI flags and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MODEL = "gemini-3.5-flash"
API_KEY_ENV_VAR = "GEMINI_API_KEY"


class ConfigError(RuntimeError):
    """Raised when the environment is not usable (e.g. missing API key)."""


@dataclass(frozen=True)
class Settings:
    """Everything the pipeline needs to run.

    Audio thresholds are deliberately conservative defaults for speech
    recordings; all of them can be overridden from the CLI.
    """

    model: str = DEFAULT_MODEL
    # Anything quieter than this (dBFS) counts as silence.
    silence_threshold_db: float = -35.0
    # A quiet stretch must last at least this long to count as silence.
    min_silence_s: float = 2.0
    # Silences longer than this are cut out entirely (never uploaded).
    max_join_gap_s: float = 10.0
    # Upper bound for a single uploaded chunk. ~10 min keeps each Gemini
    # response comfortably below the output token limit.
    max_chunk_s: float = 600.0
    # Mono 16 kHz speech-grade MP3: ~45 min of video becomes ~16 MB.
    sample_rate: int = 16000
    audio_bitrate: str = "48k"

    @staticmethod
    def api_key() -> str:
        key = os.environ.get(API_KEY_ENV_VAR, "").strip()
        if not key:
            raise ConfigError(
                f"{API_KEY_ENV_VAR} is not set. "
                f"Export it first: export {API_KEY_ENV_VAR}='your-key'"
            )
        return key
