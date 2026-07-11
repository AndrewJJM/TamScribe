# syntax=docker/dockerfile:1
FROM python:3.13-slim

# ffmpeg/ffprobe are the only runtime system dependency
# (see src/tamscribe/audio/extractor.py::require_ffmpeg).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Videos are read and transcripts/checkpoints are written here — mount
# your working directory to /data at runtime (see README "Docker" section).
WORKDIR /data

ENTRYPOINT ["tamscribe"]
CMD ["--help"]
