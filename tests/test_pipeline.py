"""Unit tests for timestamp remapping and the resume behaviour."""

from pathlib import Path

from tamscribe import pipeline
from tamscribe.config import Settings
from tests.conftest import ffmpeg_available


class TestOffsetTimestamps:
    def test_shifts_mm_ss(self):
        assert pipeline.offset_timestamps("[00:30] text", 600) == "[10:30] text"

    def test_shifts_past_the_hour(self):
        assert pipeline.offset_timestamps("[59:30] text", 60) == "[1:00:30] text"

    def test_shifts_h_mm_ss(self):
        assert pipeline.offset_timestamps("[1:00:00] text", 30) == "[1:00:30] text"

    def test_multiple_timestamps(self):
        text = "[00:00] முதல் பகுதி\n[05:00] [பாடல்]"
        expected = "[10:00] முதல் பகுதி\n[15:00] [பாடல்]"
        assert pipeline.offset_timestamps(text, 600) == expected

    def test_leaves_plain_text_alone(self):
        assert pipeline.offset_timestamps("no stamps here", 600) == "no stamps here"


class RecordingTranscriber:
    """Counts calls so tests can prove which chunks were (not) re-transcribed."""

    def __init__(self) -> None:
        self.calls: list[Path] = []

    def transcribe_file(self, audio_path: Path) -> str:
        self.calls.append(audio_path)
        return f"[00:00] transcript of {audio_path.name}"


@ffmpeg_available
def test_resume_skips_finished_chunks(tmp_path: Path, synthetic_video):
    """Second run must not call the API for chunks already on disk."""
    settings = Settings(min_silence_s=1.0, max_join_gap_s=2.0, max_chunk_s=30.0)
    work_dir = tmp_path / "work"
    output = tmp_path / "out.txt"

    first = RecordingTranscriber()
    pipeline.run(synthetic_video, output, settings, transcriber=first, work_dir=work_dir)
    assert len(first.calls) >= 1
    assert output.read_text(encoding="utf-8").strip()

    second = RecordingTranscriber()
    pipeline.run(synthetic_video, output, settings, transcriber=second, work_dir=work_dir)
    assert second.calls == []  # everything came from the checkpoint files
