"""Silence detection and chunk planning.

The strategy: run ffmpeg's ``silencedetect`` filter over the extracted audio,
invert the silence map into speech intervals, then group speech into upload
chunks. Long silences become chunk boundaries and are never uploaded at all,
which saves Gemini tokens (audio costs 32 tokens per second) and keeps every
chunk short enough that the model can transcribe it in one response.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_SILENCE_START = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class Interval:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Chunk:
    """A contiguous span of the source audio to upload as one piece."""

    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def detect_silence(
    audio_path: Path,
    *,
    threshold_db: float,
    min_silence_s: float,
) -> list[Interval]:
    """Run ffmpeg silencedetect and return the detected silence intervals."""
    cmd = [
        "ffmpeg",
        "-i", str(audio_path),
        "-af", f"silencedetect=noise={threshold_db}dB:d={min_silence_s}",
        "-f", "null", "-",
    ]
    log.debug("running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    # silencedetect reports on stderr; a non-zero exit here means the input
    # itself is broken, which extract_audio would already have caught.
    return parse_silencedetect(result.stderr)


def parse_silencedetect(ffmpeg_stderr: str) -> list[Interval]:
    """Parse ``silence_start``/``silence_end`` pairs from ffmpeg stderr.

    A trailing ``silence_start`` without a matching end means the file ends
    in silence; it is closed at infinity and clamped later against the real
    duration in :func:`speech_intervals`.
    """
    intervals: list[Interval] = []
    pending_start: float | None = None
    for line in ffmpeg_stderr.splitlines():
        if match := _SILENCE_START.search(line):
            pending_start = max(0.0, float(match.group(1)))
        elif match := _SILENCE_END.search(line):
            if pending_start is not None:
                intervals.append(Interval(pending_start, float(match.group(1))))
                pending_start = None
    if pending_start is not None:
        intervals.append(Interval(pending_start, float("inf")))
    return intervals


def speech_intervals(
    silences: list[Interval],
    total_duration: float,
    *,
    min_speech_s: float = 0.5,
) -> list[Interval]:
    """Invert a silence map into speech intervals over ``[0, total_duration]``.

    Blips shorter than ``min_speech_s`` (e.g. a cough between two silences)
    are dropped.
    """
    speech: list[Interval] = []
    cursor = 0.0
    for sil in sorted(silences, key=lambda i: i.start):
        sil_end = min(sil.end, total_duration)
        if sil.start > cursor:
            speech.append(Interval(cursor, min(sil.start, total_duration)))
        cursor = max(cursor, sil_end)
        if cursor >= total_duration:
            break
    if cursor < total_duration:
        speech.append(Interval(cursor, total_duration))
    return [iv for iv in speech if iv.duration >= min_speech_s]


def plan_chunks(
    speech: list[Interval],
    *,
    max_chunk_s: float,
    max_join_gap_s: float,
    pad_s: float = 0.3,
) -> list[Chunk]:
    """Group speech intervals into upload chunks.

    Consecutive speech intervals are merged into one chunk as long as the gap
    between them is short (a natural pause) and the chunk stays under
    ``max_chunk_s``. A gap longer than ``max_join_gap_s`` — a long silence or
    an instrumental break — forces a new chunk, so that gap is never uploaded.
    A single speech interval longer than ``max_chunk_s`` is split hard.
    """
    spans: list[tuple[float, float]] = []
    for iv in speech:
        if spans:
            cur_start, cur_end = spans[-1]
            gap = iv.start - cur_end
            if gap <= max_join_gap_s and (iv.end - cur_start) <= max_chunk_s:
                spans[-1] = (cur_start, iv.end)
                continue
        spans.append((iv.start, iv.end))

    chunks: list[Chunk] = []
    for start, end in spans:
        cursor = start
        while end - cursor > max_chunk_s:
            chunks.append(Chunk(len(chunks), max(0.0, cursor - pad_s), cursor + max_chunk_s))
            cursor += max_chunk_s
        chunks.append(Chunk(len(chunks), max(0.0, cursor - pad_s), end + pad_s))
    return chunks


def format_ts(seconds: float) -> str:
    """Format seconds as MM:SS (or H:MM:SS past the hour mark)."""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
