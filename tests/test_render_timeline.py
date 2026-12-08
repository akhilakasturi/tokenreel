import shutil
import subprocess
import wave

import pytest

from tokenreel.audio2video import scenes_from_words
from tokenreel.render import _pad_narration, render
from tokenreel.segment import Scene
from tokenreel.timing import Word


def test_pcm_padding(tmp_path):
    path = tmp_path / "voice.wav"
    with wave.open(str(path), "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(8000)
        dst.writeframes(b"\x01\x00" * 800)
    _pad_narration(path, 0.5)
    with wave.open(str(path), "rb") as src:
        assert src.getnframes() == 4000
        data = src.readframes(4000)
    assert data[:1600] == b"\x01\x00" * 800
    assert data[1600:] == bytes(6400)


def test_short_audio_scenes_preserve_duration():
    words = [Word("Hi.", 0, 0.1), Word("x=1.", 0.1, 0.2),
             Word("Bye.", 0.2, 0.3)]
    scenes, durations = scenes_from_words(words, 0.3)
    assert len(scenes) == len(durations)
    assert all(d > 0 for d in durations)
    assert sum(durations) == pytest.approx(0.3)


@pytest.mark.parametrize("name", ["../escape.mp4", "-bad.mp4", "out.txt"])
def test_output_name_validation(tmp_path, name):
    with pytest.raises(ValueError, match="local MP4"):
        render([Scene("text", "Hello")], tmp_path, out_name=name)


def test_invalid_timed_scene_count(tmp_path):
    with pytest.raises(ValueError, match="one positive"):
        render([Scene("text", "Hello")], tmp_path, timed=([], [], "voice.wav"))


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                    reason="requires FFmpeg and FFprobe")
def test_silent_render_smoke(tmp_path):
    pytest.importorskip("PIL")
    video, captions = render([Scene("text", "Hello world.")], tmp_path)
    duration = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)], text=True)
    assert float(duration) == pytest.approx(1.5, abs=0.15)
    assert captions.is_file()
