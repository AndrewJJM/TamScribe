"""Thin, testable wrappers around the ffmpeg/ffprobe subprocesses."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


class FfmpegError(RuntimeError):
    """Raised when ffmpeg/ffprobe is missing or a command fails."""


def require_ffmpeg() -> None:
    """Fail fast with a clear message instead of a mid-pipeline traceback."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise FfmpegError(
                f"'{tool}' was not found on PATH. Install ffmpeg and try again "
                "(e.g. 'sudo apt install ffmpeg' or 'brew install ffmpeg')."
            )


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    log.debug("running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FfmpegError(
            f"command failed ({result.returncode}): {' '.join(cmd)}\n{result.stderr.strip()}"
        )
    return result


def probe_duration(media_path: Path) -> float:
    """Return the duration of a media file in seconds."""
    result = _run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(media_path),
        ]
    )
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        raise FfmpegError(f"could not read duration of {media_path}: {exc}") from exc


def extract_audio(
    video_path: Path,
    audio_path: Path,
    *,
    sample_rate: int,
    bitrate: str,
) -> Path:
    """Extract a mono, speech-grade MP3 track from a video file.

    Mono @ 16 kHz is all a speech model needs; it keeps a 45-minute video
    around 16 MB, which uploads quickly through the Gemini File API.
    """
    _run(
        [
            "ffmpeg",
            "-i", str(video_path),
            "-vn",                      # drop the video stream
            "-ac", "1",                 # mono
            "-ar", str(sample_rate),
            "-acodec", "libmp3lame",
            "-b:a", bitrate,
            "-y",
            str(audio_path),
        ]
    )
    return audio_path


def cut_chunk(audio_path: Path, out_path: Path, *, start: float, duration: float) -> Path:
    """Cut ``[start, start+duration]`` out of an audio file without re-encoding."""
    _run(
        [
            "ffmpeg",
            "-ss", f"{start:.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(audio_path),
            "-c", "copy",
            "-y",
            str(out_path),
        ]
    )
    return out_path
