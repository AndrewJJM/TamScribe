"""Pipeline orchestration: video -> audio -> silence map -> chunks -> transcript.

Every intermediate artifact lives in a work directory next to the video
(``<video>.tamscribe/``). Each chunk's transcript is written to disk as soon
as it is finished, so if the process dies at chunk 7 of 9 — network error,
rate limit, Ctrl-C — rerunning the same command resumes from chunk 7 instead
of re-uploading (and re-paying for) the first six.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path

from tamscribe.audio import extractor, silence
from tamscribe.config import Settings

log = logging.getLogger(__name__)

_TS_PATTERN = re.compile(r"\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]")


def offset_timestamps(text: str, offset_s: float) -> str:
    """Shift every ``[MM:SS]`` / ``[H:MM:SS]`` timestamp by ``offset_s``.

    Gemini reports timestamps relative to the chunk it received; this maps
    them back onto the original video's timeline.
    """

    def _shift(match: re.Match[str]) -> str:
        h = int(match.group(1) or 0)
        m = int(match.group(2))
        s = int(match.group(3))
        return f"[{silence.format_ts(h * 3600 + m * 60 + s + offset_s)}]"

    return _TS_PATTERN.sub(_shift, text)


def plan(video_path: Path, settings: Settings, work_dir: Path) -> list[silence.Chunk]:
    """Extract audio, map silences, and return the chunk plan (no API calls)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    audio_path = work_dir / "audio.mp3"

    if audio_path.exists():
        log.info("reusing extracted audio %s", audio_path)
    else:
        log.info("extracting audio from %s ...", video_path.name)
        extractor.extract_audio(
            video_path,
            audio_path,
            sample_rate=settings.sample_rate,
            bitrate=settings.audio_bitrate,
        )

    duration = extractor.probe_duration(audio_path)
    log.info("audio duration: %s", silence.format_ts(duration))

    silences = silence.detect_silence(
        audio_path,
        threshold_db=settings.silence_threshold_db,
        min_silence_s=settings.min_silence_s,
    )
    speech = silence.speech_intervals(silences, duration)
    chunks = silence.plan_chunks(
        speech,
        max_chunk_s=settings.max_chunk_s,
        max_join_gap_s=settings.max_join_gap_s,
    )

    skipped = duration - sum(c.duration for c in chunks)
    log.info(
        "found %d silence(s); planned %d chunk(s), skipping ~%s of silence",
        len(silences),
        len(chunks),
        silence.format_ts(max(0.0, skipped)),
    )

    manifest = {
        "video": str(video_path),
        "duration_s": duration,
        "settings": asdict(settings),
        "chunks": [asdict(c) for c in chunks],
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return chunks


def run(
    video_path: Path,
    output_path: Path,
    settings: Settings,
    *,
    transcriber,
    work_dir: Path | None = None,
) -> Path:
    """Run the full pipeline and write the assembled transcript."""
    work_dir = work_dir or video_path.with_suffix(video_path.suffix + ".tamscribe")
    chunks = plan(video_path, settings, work_dir)
    if not chunks:
        raise RuntimeError("no speech detected — the whole file is below the silence threshold")

    audio_path = work_dir / "audio.mp3"
    transcripts: list[str] = []
    for chunk in chunks:
        chunk_txt = work_dir / f"chunk_{chunk.index:03d}.txt"
        if chunk_txt.exists():
            log.info("chunk %d/%d already transcribed, skipping", chunk.index + 1, len(chunks))
            transcripts.append(chunk_txt.read_text(encoding="utf-8"))
            continue

        chunk_mp3 = work_dir / f"chunk_{chunk.index:03d}.mp3"
        extractor.cut_chunk(audio_path, chunk_mp3, start=chunk.start, duration=chunk.duration)
        log.info(
            "transcribing chunk %d/%d (%s -> %s) ...",
            chunk.index + 1,
            len(chunks),
            silence.format_ts(chunk.start),
            silence.format_ts(chunk.end),
        )
        text = transcriber.transcribe_file(chunk_mp3)
        text = offset_timestamps(text, chunk.start)
        chunk_txt.write_text(text, encoding="utf-8")
        chunk_mp3.unlink(missing_ok=True)
        transcripts.append(text)

    output_path.write_text("\n\n".join(transcripts) + "\n", encoding="utf-8")
    log.info("transcript written to %s", output_path)
    return output_path
