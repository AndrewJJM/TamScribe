"""Unit tests for silencedetect parsing, speech inversion, and chunk planning."""

from tamscribe.audio.silence import (
    Interval,
    format_ts,
    parse_silencedetect,
    plan_chunks,
    speech_intervals,
)

SAMPLE_STDERR = """\
[silencedetect @ 0x5647] silence_start: 120.5
[silencedetect @ 0x5647] silence_end: 135.25 | silence_duration: 14.75
frame= 1000 fps=0.0 q=-0.0 size=N/A time=00:10:00.00 bitrate=N/A
[silencedetect @ 0x5647] silence_start: 2000.1
[silencedetect @ 0x5647] silence_end: 2050.0 | silence_duration: 49.9
"""


class TestParseSilencedetect:
    def test_parses_pairs(self):
        result = parse_silencedetect(SAMPLE_STDERR)
        assert result == [Interval(120.5, 135.25), Interval(2000.1, 2050.0)]

    def test_no_silence(self):
        assert parse_silencedetect("frame= 100 fps=0.0\n") == []

    def test_trailing_silence_is_closed_at_infinity(self):
        result = parse_silencedetect("[x] silence_start: 90.0\n")
        assert len(result) == 1
        assert result[0].end == float("inf")

    def test_negative_start_clamped_to_zero(self):
        # ffmpeg can report silence_start: -0.01 for files that begin silent
        result = parse_silencedetect("[x] silence_start: -0.01\n[x] silence_end: 5.0\n")
        assert result == [Interval(0.0, 5.0)]


class TestSpeechIntervals:
    def test_inverts_silence_map(self):
        silences = [Interval(10.0, 20.0)]
        assert speech_intervals(silences, 30.0) == [Interval(0.0, 10.0), Interval(20.0, 30.0)]

    def test_silence_at_both_ends(self):
        silences = [Interval(0.0, 5.0), Interval(25.0, float("inf"))]
        assert speech_intervals(silences, 30.0) == [Interval(5.0, 25.0)]

    def test_no_silence_means_one_interval(self):
        assert speech_intervals([], 30.0) == [Interval(0.0, 30.0)]

    def test_drops_tiny_blips(self):
        silences = [Interval(0.0, 10.0), Interval(10.2, 20.0)]
        assert speech_intervals(silences, 20.0) == []


class TestPlanChunks:
    def test_short_gaps_are_joined(self):
        speech = [Interval(0.0, 100.0), Interval(105.0, 200.0)]
        chunks = plan_chunks(speech, max_chunk_s=600.0, max_join_gap_s=10.0)
        assert len(chunks) == 1
        assert chunks[0].start == 0.0
        assert chunks[0].end == 200.3  # includes trailing pad

    def test_long_gap_forces_split(self):
        speech = [Interval(0.0, 100.0), Interval(200.0, 300.0)]
        chunks = plan_chunks(speech, max_chunk_s=600.0, max_join_gap_s=10.0)
        assert len(chunks) == 2
        # the 100s gap is excluded from both chunks
        assert chunks[0].end < 200.0
        assert chunks[1].start >= 199.0

    def test_max_chunk_enforced(self):
        speech = [Interval(0.0, 1500.0)]
        chunks = plan_chunks(speech, max_chunk_s=600.0, max_join_gap_s=10.0)
        assert len(chunks) == 3
        assert all(c.duration <= 601.0 for c in chunks)
        # contiguous coverage of the original interval
        assert chunks[0].start == 0.0
        assert chunks[-1].end >= 1500.0

    def test_indices_are_sequential(self):
        speech = [Interval(0.0, 100.0), Interval(500.0, 600.0)]
        chunks = plan_chunks(speech, max_chunk_s=50.0, max_join_gap_s=10.0)
        assert [c.index for c in chunks] == list(range(len(chunks)))


class TestFormatTs:
    def test_minutes_seconds(self):
        assert format_ts(0) == "00:00"
        assert format_ts(65) == "01:05"
        assert format_ts(2700) == "45:00"

    def test_hours(self):
        assert format_ts(3661) == "1:01:01"
