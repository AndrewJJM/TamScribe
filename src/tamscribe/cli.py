"""Typer entry point for the ``tamscribe`` command."""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from tamscribe import __version__, pipeline
from tamscribe.audio import extractor, silence
from tamscribe.config import DEFAULT_MODEL, ConfigError, Settings

app = typer.Typer(
    add_completion=False,
    help="Extract audio from a Tamil video and transcribe the spoken parts with Gemini.",
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"tamscribe {__version__}")
        raise typer.Exit()


@app.command()
def transcribe(
    video: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, help="Path to the video file."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Transcript path [default: <video>.ta.txt]."
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", "-m", help="Gemini model ID."),
    silence_threshold: float = typer.Option(
        -35.0, "--silence-threshold", help="Loudness (dBFS) below which audio is silence."
    ),
    min_silence: float = typer.Option(
        2.0, "--min-silence", help="Minimum silence duration in seconds."
    ),
    max_chunk: float = typer.Option(
        600.0, "--max-chunk", help="Maximum length of one uploaded chunk, in seconds."
    ),
    max_join_gap: float = typer.Option(
        10.0,
        "--max-join-gap",
        help="Silences longer than this (seconds) are cut out instead of uploaded.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Extract audio and print the chunk plan without calling the Gemini API.",
    ),
    keep_workdir: bool = typer.Option(
        False,
        "--keep-workdir",
        help="Keep the .tamscribe work directory after a successful run.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging."),
    version: bool | None = typer.Option(
        None, "--version", callback=_version_callback, is_eager=True
    ),
) -> None:
    """Transcribe VIDEO to Tamil text, skipping silence and songs."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    settings = Settings(
        model=model,
        silence_threshold_db=silence_threshold,
        min_silence_s=min_silence,
        max_chunk_s=max_chunk,
        max_join_gap_s=max_join_gap,
    )
    output = output or video.with_suffix(".ta.txt")
    work_dir = video.with_suffix(video.suffix + ".tamscribe")

    try:
        extractor.require_ffmpeg()

        if dry_run:
            chunks = pipeline.plan(video, settings, work_dir)
            typer.echo(f"\nChunk plan for {video.name}:")
            for chunk in chunks:
                typer.echo(
                    f"  chunk {chunk.index:>3}  "
                    f"{silence.format_ts(chunk.start)} -> {silence.format_ts(chunk.end)}  "
                    f"({silence.format_ts(chunk.duration)})"
                )
            typer.echo("\nDry run: nothing was uploaded. Re-run without --dry-run to transcribe.")
            return

        Settings.api_key()  # fail fast before any heavy work

        # Imported here so --dry-run and --help work without google-genai
        # credentials or network access.
        from tamscribe.transcription.gemini import GeminiTranscriber

        transcriber = GeminiTranscriber(model=settings.model)
        pipeline.run(video, output, settings, transcriber=transcriber, work_dir=work_dir)

        if not keep_workdir:
            for leftover in work_dir.glob("*"):
                leftover.unlink()
            work_dir.rmdir()

        typer.secho(f"Done: {output}", fg=typer.colors.GREEN)
    except (ConfigError, extractor.FfmpegError, RuntimeError) as exc:
        typer.secho(f"error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
