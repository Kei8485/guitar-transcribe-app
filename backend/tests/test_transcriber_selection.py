import io
from pathlib import Path
import sys

import pytest

from pipeline import transcribe
from pipeline.score import RawNote


@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])
def test_model_timer_supports_redirected_windows_stdout(monkeypatch, errors):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors=errors)
    monkeypatch.setattr(sys, "stdout", stream)
    with pytest.raises(RuntimeError, match="inference"):
        with transcribe._model_console():
            print("\u23f0 timer")
            raise RuntimeError("inference")
    assert stream.errors == errors
    assert b"timer" in stream.buffer.getvalue()


def test_auto_tries_guitar_fl_and_releases_vram_before_fallback(monkeypatch):
    seen = []

    def guitar(path, checkpoint):
        seen.append(checkpoint)
        raise RuntimeError("unavailable")

    def mt3(path):
        seen.append("yourmt3")
        return [RawNote(60, 0, 1, 1)]

    monkeypatch.setattr(transcribe, "transcribe_with_guitar_model", guitar)
    monkeypatch.setattr(transcribe, "_yourmt3_available", lambda: True)
    monkeypatch.setattr(transcribe, "transcribe_with_yourmt3", mt3)
    monkeypatch.setattr(transcribe, "release_transcriber_vram", lambda: seen.append("released"))
    assert transcribe.transcribe_audio(Path("sample.wav"))[0].pitch == 60
    assert seen == ["guitar-fl.pth", "released", "yourmt3"]
    with pytest.raises(RuntimeError, match="unavailable"):
        transcribe.transcribe_audio(Path("sample.wav"), backend="guitar_fl")
