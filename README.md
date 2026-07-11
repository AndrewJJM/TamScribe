# TamScribe

A CLI tool that turns long Tamil videos into clean, timestamped Tamil transcripts.
It extracts the audio with **ffmpeg**, maps out silence, uploads only the spoken
segments to the **Gemini API**, and stitches the results back together on the
original video's timeline — skipping silence entirely and marking songs as
`[பாடல்]` instead of transcribing them.

Built for the real-world case of 45+ minute recordings (talks, sermons, lectures)
that contain long pauses and devotional songs.

## How it works

```
video.mp4
   │
   ▼
[1] ffmpeg ─ extract mono 16 kHz MP3 (a 45-min video becomes ~16 MB)
   │
   ▼
[2] ffmpeg silencedetect ─ map every silence ≥ 2 s
   │
   ▼
[3] chunk planner ─ group speech into ≤ 10-min chunks;
   │                silences longer than 10 s are cut out and never uploaded
   ▼
[4] Gemini File API ─ upload each chunk, transcribe via chat session,
   │                  auto-continue when the output token limit is hit,
   │                  retry transient 429/5xx errors with backoff
   ▼
[5] assembler ─ shift each chunk's [MM:SS] timestamps back onto the
   │            video timeline, checkpoint every chunk to disk
   ▼
video.ta.txt
```

Two design decisions do most of the work:

- **Silence-aware chunking.** Gemini bills audio at 32 tokens per second, so a
  45-minute upload costs ~86k input tokens whether anyone is speaking or not.
  Cutting at long silences means dead air is never uploaded, and every chunk is
  short enough that one response (plus the occasional continuation) covers it.
  Chunk boundaries land in silence, so no sentence is ever cut in half.
- **Checkpoint & resume.** Each chunk's transcript is written to a work
  directory the moment it's done. If the run dies at chunk 7 of 9 — rate limit,
  network drop, Ctrl-C — rerunning the same command resumes from chunk 7
  instead of re-uploading (and re-paying for) the first six.

Songs are handled at the model level: the transcription prompt instructs Gemini
to emit a single `[MM:SS] [பாடல்]` marker for sung passages instead of lyrics.

## Requirements

- Python ≥ 3.13
- [ffmpeg](https://ffmpeg.org/) on your `PATH`
- A [Gemini API key](https://aistudio.google.com/apikey)

## Installation

```bash
git clone https://github.com/andjohnmurugan/tamscribe.git
cd tamscribe
pip install .
```

## Docker

No local Python or ffmpeg needed — everything runs inside the image.

```bash
docker build -t tamscribe .

# Mount the directory containing your video to /data, pass your Gemini
# API key, then reference the video by name (relative to /data).
docker run --rm \
  -e GEMINI_API_KEY \
  -v "$(pwd):/data" \
  tamscribe my_talk.mp4 --dry-run
```

The transcript (`my_talk.ta.txt`) and the `.tamscribe` checkpoint directory
are written back into the mounted directory. On Windows PowerShell, replace
`$(pwd)` with `${PWD}`.

## Usage

```bash
export GEMINI_API_KEY="your-key"

# Transcribe a video (writes my_talk.ta.txt next to it)
tamscribe my_talk.mp4

# See the chunk plan first — no API calls, no cost
tamscribe my_talk.mp4 --dry-run

# Tune silence detection for a noisy recording
tamscribe my_talk.mp4 --silence-threshold -30 --min-silence 3
```

Key options:

| Option | Default | Meaning |
| --- | --- | --- |
| `-o, --output` | `<video>.ta.txt` | Transcript destination |
| `-m, --model` | `gemini-3.5-flash` | Gemini model ID |
| `--silence-threshold` | `-35` dBFS | Loudness below which audio counts as silence |
| `--min-silence` | `2` s | Minimum duration for a pause to count as silence |
| `--max-join-gap` | `10` s | Silences longer than this are cut out, not uploaded |
| `--max-chunk` | `600` s | Upper bound for a single uploaded chunk |
| `--dry-run` | off | Plan chunks without calling the API |
| `--keep-workdir` | off | Keep intermediate files after a successful run |

Sample output:

```
[00:12] வணக்கம். இன்றைக்கு நாம் பார்க்கப் போகும் தலைப்பு...
[03:45] [பாடல்]
[07:02] அடுத்ததாக, இந்த விஷயத்தை கொஞ்சம் விரிவா பார்ப்போம்...
```

## Project layout

```
src/tamscribe/
├── cli.py                  # Typer entry point
├── config.py               # Settings + API-key handling
├── pipeline.py             # Orchestration, checkpointing, timestamp remapping
├── audio/
│   ├── extractor.py        # ffmpeg/ffprobe subprocess wrappers
│   └── silence.py          # silencedetect parsing + chunk planning (pure logic)
└── transcription/
    └── gemini.py           # File API upload, continuation loop, retries
```

The pure logic (silence parsing, chunk planning, timestamp math) is separated
from the subprocess and API wrappers, so the interesting parts are unit-tested
without touching ffmpeg or the network. The Gemini client is injected into the
transcriber, so the upload/continuation/cleanup flow is tested against a fake
client.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest            # integration tests auto-skip if ffmpeg is missing
```

CI runs three jobs on every push — lint, tests (Python 3.13, with ffmpeg
installed), and a Docker build + smoke test; pushing a `v*` tag builds the
package and attaches it to a GitHub Release.

## License

[MIT](LICENSE)
