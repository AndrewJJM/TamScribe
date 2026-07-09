"""Unit tests for the Gemini transcriber, using an injected fake client."""

from pathlib import Path

import pytest

from tamscribe.transcription.gemini import CONTINUE_PROMPT, GeminiTranscriber
from tests.conftest import FakeCandidate, FakeResponse


def _stop(text: str) -> FakeResponse:
    return FakeResponse(text=text, candidates=[FakeCandidate("STOP")])


def _truncated(text: str) -> FakeResponse:
    return FakeResponse(text=text, candidates=[FakeCandidate("MAX_TOKENS")])


def test_single_response(fake_client_factory, tmp_path: Path):
    client = fake_client_factory([_stop("வணக்கம்")])
    transcriber = GeminiTranscriber(model="test-model", client=client)

    result = transcriber.transcribe_file(tmp_path / "chunk.mp3")

    assert result == "வணக்கம்"
    # remote file cleaned up even on success
    assert client.files.deleted == ["files/fake-123"]


def test_max_tokens_triggers_continuation(fake_client_factory, tmp_path: Path):
    client = fake_client_factory([_truncated("part one"), _truncated("part two"), _stop("end")])
    transcriber = GeminiTranscriber(model="test-model", client=client)

    result = transcriber.transcribe_file(tmp_path / "chunk.mp3")

    assert result == "part one\npart two\nend"
    # first message carries the file + prompt, the rest are continue prompts
    assert client.chat.sent[1] == CONTINUE_PROMPT
    assert client.chat.sent[2] == CONTINUE_PROMPT


def test_remote_file_deleted_on_failure(fake_client_factory, tmp_path: Path):
    class ExplodingChat:
        def send_message(self, message):
            raise RuntimeError("boom")

    client = fake_client_factory([])
    client.chats._chat = ExplodingChat()
    transcriber = GeminiTranscriber(model="test-model", client=client)

    with pytest.raises(RuntimeError, match="boom"):
        transcriber.transcribe_file(tmp_path / "chunk.mp3")

    assert client.files.deleted == ["files/fake-123"]
