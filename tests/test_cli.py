"""CLI tests: help output, version, and a full --dry-run against real ffmpeg."""

import re

from typer.testing import CliRunner

from tamscribe import __version__
from tamscribe.cli import app
from tests.conftest import ffmpeg_available

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    # Rich (via Typer) colorizes --help and, on CI (GITHUB_ACTIONS=true),
    # forces color even without a real terminal, splitting option names
    # like "--dry-run" across separate ANSI-wrapped segments.
    assert "--dry-run" in _ANSI_RE.sub("", result.output)


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_missing_file_fails_cleanly():
    result = runner.invoke(app, ["does-not-exist.mp4"])
    assert result.exit_code != 0


@ffmpeg_available
def test_dry_run_prints_chunk_plan(synthetic_video):
    """End to end without the API: extract, detect silence, print the plan.

    The synthetic file is tone(2s) + silence(4s) + tone(2s); with a 2s join
    gap the two tones must land in separate chunks and the middle silence
    must be excluded.
    """
    result = runner.invoke(
        app,
        [
            str(synthetic_video),
            "--dry-run",
            "--min-silence", "1.0",
            "--max-join-gap", "2.0",
            "--silence-threshold", "-40",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Chunk plan" in result.output
    assert "chunk   0" in result.output
    assert "chunk   1" in result.output
    assert "nothing was uploaded" in result.output
