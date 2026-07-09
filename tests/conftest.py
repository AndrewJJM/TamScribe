"""Shared fixtures: a fake Gemini client and a synthetic speech/silence WAV."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Fake Gemini client (no network, no credentials)
# ---------------------------------------------------------------------------


@dataclass
class FakeFile:
    name: str = "files/fake-123"
    uri: str = "https://fake/files/fake-123"
    state: str = "ACTIVE"


@dataclass
class FakeCandidate:
    finish_reason: str


@dataclass
class FakeResponse:
    text: str
    candidates: list[FakeCandidate] = field(default_factory=list)


class FakeChat:
    """Replays a scripted list of responses, recording every message sent."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self._responses = list(responses)
        self.sent: list[Any] = []

    def send_message(self, message: Any) -> FakeResponse:
        self.sent.append(message)
        return self._responses.pop(0)


class FakeFilesAPI:
    def __init__(self, file: FakeFile) -> None:
        self._file = file
        self.deleted: list[str] = []

    def upload(self, file: str) -> FakeFile:
        return self._file

    def get(self, name: str) -> FakeFile:
        return self._file

    def delete(self, name: str) -> None:
        self.deleted.append(name)


class FakeChatsAPI:
    def __init__(self, chat: FakeChat) -> None:
        self._chat = chat

    def create(self, model: str) -> FakeChat:
        return self._chat


class FakeGeminiClient:
    def __init__(self, responses: list[FakeResponse], file: FakeFile | None = None) -> None:
        self.files = FakeFilesAPI(file or FakeFile())
        self.chat = FakeChat(responses)
        self.chats = FakeChatsAPI(self.chat)


@pytest.fixture
def fake_client_factory():
    return FakeGeminiClient


# ---------------------------------------------------------------------------
# Synthetic audio (integration tests only)
# ---------------------------------------------------------------------------

ffmpeg_available = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not installed"
)


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny 'video': 2s tone, 4s silence, 2s tone — enough to exercise
    extraction, silence detection, and chunk planning end to end."""
    path = tmp_path_factory.mktemp("media") / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-f", "lavfi", "-i", "color=c=black:s=64x64:d=8",
            "-f", "lavfi",
            "-i",
            "sine=frequency=440:duration=8",
            "-af",
            "volume=enable='between(t,2,6)':volume=0",
            "-shortest", "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path
