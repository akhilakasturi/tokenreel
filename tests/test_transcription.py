import json
import wave

import pytest

from tokenreel.timing import Word
from tokenreel.transcription import format_transcript


def test_transcript_formats():
    words = [Word("Hello,", 0.0, 0.5), Word("world!", 0.5, 1.0)]
    assert format_transcript(words) == "Hello, world!\n"
    assert json.loads(format_transcript(words, "json"))[1]["end"] == 1.0
    assert "00:00:00,000 --> 00:00:01,000" in format_transcript(words, "srt")
    vtt = format_transcript(words, "vtt")
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.000" in vtt
    assert "Hello, world!" in vtt
    with pytest.raises(ValueError):
        format_transcript(words, "bad")


def test_empty_render_rejected(tmp_path):
    from tokenreel.render import render
    with pytest.raises(ValueError, match="non-empty"):
        render([], tmp_path)
    assert not list(tmp_path.iterdir())


def test_audio_duration_rejected_before_recognition(tmp_path, monkeypatch):
    from tokenreel import audio2video

    src = tmp_path / "input.wav"
    src.write_bytes(b"fixture")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(audio2video, "MAX_SECONDS", 1)

    def fake_run(cmd, cwd):
        assert cmd[cmd.index("-t") + 1] == "2"
        with wave.open(str(cwd / "speech16k.wav"), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(b"\0" * 32002)

    monkeypatch.setattr(audio2video, "run", fake_run)
    with pytest.raises(ValueError, match="exceeds"):
        audio2video.stage_audio(src, work)


def test_doctor_respects_model_directory(tmp_path, monkeypatch):
    from tokenreel.doctor import checks
    monkeypatch.setenv("TOKENREEL_MODELS", str(tmp_path))
    for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        (tmp_path / name).touch()
    assert next(ok for name, ok, _ in checks() if name == "voice model files")


def test_undecodable_audio_gives_friendly_error(tmp_path, monkeypatch):
    import subprocess

    from tokenreel import audio2video

    src = tmp_path / "empty.mp3"
    src.write_bytes(b"")
    work = tmp_path / "work"
    work.mkdir()

    def fake_run(cmd, cwd):
        raise subprocess.CalledProcessError(3199971767, cmd)

    monkeypatch.setattr(audio2video, "run", fake_run)
    with pytest.raises(ValueError, match="could not decode"):
        audio2video.stage_audio(src, work)


def test_transcribe_cli_reports_no_speech(tmp_path, monkeypatch, capsys):
    from tokenreel import cli, transcription

    monkeypatch.setattr(transcription, "transcribe_file", lambda *a, **k: ([], 0.0))
    out = tmp_path / "t.txt"
    assert cli.main(["transcribe", "x.wav", "--out", str(out)]) == 2
    assert "no speech" in capsys.readouterr().err
    assert not out.exists()
