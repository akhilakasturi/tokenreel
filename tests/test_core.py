import itertools
from pathlib import Path

import pytest

from tokenreel.safe_ffmpeg import UnsafePath, build_cmd, confine
from tokenreel.segment import plan


def test_plan_detects_code_and_math():
    text = "Intro sentence here. Then we compute x = y^2 today.\n```python\nprint(1)\n```\n"
    kinds = [s.kind for s in plan(text)]
    assert "code" in kinds and ("math" in kinds or "flow" in kinds)


def test_confine_blocks_traversal(tmp_path):
    with pytest.raises(UnsafePath):
        confine("../../etc/passwd.png", tmp_path)


def test_confine_blocks_bad_suffix(tmp_path):
    with pytest.raises(UnsafePath):
        confine("a.sh", tmp_path)


def test_cmd_whitelists_file_protocol(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    cmd = build_cmd(["a.png"], "o.mp4", tmp_path)
    i = cmd.index("-protocol_whitelist")
    assert cmd[i + 1] == "file"


def test_per_sentence_kinds():
    kinds = [s.kind for s in plan("A hash map stores keys. Lookup is O(1) where load = n / m.")]
    assert kinds == ["text", "math"]


def test_timing_and_srt():
    from tokenreel.timing import estimate_timings, spoken_form, to_srt

    assert "equals" in spoken_form("x = 2")
    w = estimate_timings("one two three four five")
    assert all(a.end <= b.start + 1e-6 for a, b in itertools.pairwise(w))
    assert "-->" in to_srt(w)


def test_draw_scene(tmp_path):
    pytest.importorskip("PIL")
    from tokenreel.render import draw_scene
    from tokenreel.segment import Scene

    draw_scene(Scene("code", "print(1)", ["print"]), tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size > 0


def test_flow_steps_drop_connectors():
    from tokenreel.segment import steps

    assert steps("First hash the key. Then jump to the bucket.") == ["Hash the key", "Jump to the bucket"]


def test_flow_scene_has_steps_and_draws(tmp_path):
    pytest.importorskip("PIL")
    from tokenreel.render import draw_scene

    flow = [s for s in plan("First hash the key. Then jump to the bucket. Finally compare the key.") if s.kind == "flow"]
    assert flow and len(flow[0].steps) == 3
    draw_scene(flow[0], tmp_path / "f.png", 0, 1)
    assert (tmp_path / "f.png").stat().st_size > 0


def test_mcp_tools_and_limits(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import asyncio

    from tokenreel import mcp_server as m

    monkeypatch.setenv("TOKENREEL_OUT", str(tmp_path))
    names = {t.name for t in asyncio.run(m.mcp.list_tools())}
    assert {"plan_scenes", "make_captions", "render_video"} <= names
    assert m.plan_scenes("First hash the key. Then jump to the bucket.")[0]["kind"] == "flow"
    with pytest.raises(m.ToolError):
        m.plan_scenes("x" * (m.MAX_CHARS + 1))
    with pytest.raises(m.ToolError):
        m.render_video("hello world", name="../evil")
    with pytest.raises(m.ToolError):
        m.render_video("hello world", exact_timings=True)


def test_mcp_missing_extra_gives_clear_error(monkeypatch):
    pytest.importorskip("mcp")
    import importlib.util

    from tokenreel import mcp_server as m

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "kokoro_onnx" else real(name, *a, **k))
    with pytest.raises(RuntimeError, match=r"tokenreel\[tts\]"):
        m._require_extras(narrate=True, exact_timings=False)


def test_ass_karaoke_timing_and_escaping():
    from tokenreel.timing import Word, to_ass

    words = [Word("one", 0.0, 0.5), Word("two", 0.6, 1.0), Word(r"{x}\y", 1.0, 1.5)]
    ass = to_ass(words, per_cue=3)
    line = next(ln for ln in ass.splitlines() if ln.startswith("Dialogue:"))
    assert r"{\kf" in line and "PlayResY: 1920" in ass
    assert "{x}" not in line.split(",,", 1)[1].replace(r"{\kf", "")  # braces and backslashes stripped
    # karaoke centiseconds add up to the cue length (0.0s to 1.5s = 150cs)
    import re

    assert sum(int(n) for n in re.findall(r"[\\]kf(\d+)", line)) == 150
    assert "0:00:00.00,0:00:01.50" in line


def test_broll_prompt_uses_keywords_not_script():
    from tokenreel.broll import build_prompt
    from tokenreel.segment import Scene

    p = build_prompt(Scene("text", "SECRET sentence about nothing", ["cache", "latency"]))
    assert "cache" in p and "SECRET" not in p and "no text" in p


def test_broll_preset_needs_setup(tmp_path):
    from tokenreel.broll import BrollError, BrollSettings, preset_argv

    with pytest.raises(BrollError):
        preset_argv("wan-mlx", "p", tmp_path / "o.mp4", BrollSettings(), env={})
    (tmp_path / "txt2video.py").write_text("")
    argv = preset_argv("wan-mlx", "p", tmp_path / "o.mp4", BrollSettings(), env={"TOKENREEL_WAN_DIR": str(tmp_path)})
    assert argv[2] == "p" and "--teacache" in argv and "480x832" in argv


def test_broll_only_prose_scenes_and_cap():
    from tokenreel.broll import assign, eligible

    scenes = plan("A plain sentence here. Then we compute x = y^2 today.\n```python\nprint(1)\n```\n")
    assert all(scenes[i].kind == "text" for i in eligible(scenes))
    clips = assign(scenes, clips=[__import__("pathlib").Path("a.mp4")])
    assert set(clips) == set(eligible(scenes))


def test_broll_generate_is_cached(tmp_path, monkeypatch):
    from tokenreel import broll
    from tokenreel.segment import Scene

    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        out = argv[argv.index("--output") + 1]
        Path(out).write_bytes(b"x")

    monkeypatch.setattr(broll.subprocess, "run", fake_run)
    monkeypatch.setattr(broll, "preset_argv", lambda b, p, out, s, env=None: ["g", "--output", str(out)])
    sc = Scene("text", "t", ["a"])
    one = broll.generate(sc, tmp_path, "wan-mlx")
    two = broll.generate(sc, tmp_path, "wan-mlx")
    assert one == two and len(calls) == 1


def test_music_rejects_bad_type_and_volume(tmp_path):
    from tokenreel.render import render
    from tokenreel.segment import Scene

    sc = [Scene("text", "Hello there.", ["hello"])]
    with pytest.raises(ValueError):
        render(sc, tmp_path, music="a.ogg")
    (tmp_path / "a.wav").write_bytes(b"x")
    with pytest.raises(ValueError):
        render(sc, tmp_path, music=tmp_path / "a.wav", music_volume=2)


def test_image_line_becomes_image_scene():
    sc = plan("Intro here.\n\n![A chart of hits](images/chart.png)\n\nOutro here.")
    kinds = [s.kind for s in sc]
    assert kinds == ["text", "image", "text"]
    assert sc[1].src == "images/chart.png" and sc[1].text == "A chart of hits"


def test_image_inside_code_fence_is_not_an_image():
    assert [s.kind for s in plan("```md\n![x](a.png)\n```\n")] == ["code"]


def test_prepare_image_confined_and_typed(tmp_path):
    from tokenreel.render import prepare_image

    work = tmp_path / "w"
    work.mkdir()
    with pytest.raises(UnsafePath):
        prepare_image("../../secret.png", tmp_path, work, 0)
    (tmp_path / "x.gif").write_bytes(b"GIF89a")
    with pytest.raises(UnsafePath):
        prepare_image("x.gif", tmp_path, work, 0)
    (tmp_path / "fake.png").write_bytes(b"not an image")
    with pytest.raises((OSError, ValueError)):
        prepare_image("fake.png", tmp_path, work, 0)


def test_image_scene_needs_base_dir(tmp_path):
    from tokenreel.render import render
    from tokenreel.segment import Scene

    with pytest.raises(ValueError):
        render([Scene("image", "cap", [], src="a.png")], tmp_path)


def test_mcp_rejects_image_lines():
    pytest.importorskip("mcp")
    from tokenreel import mcp_server

    with pytest.raises(ValueError):
        mcp_server._no_images(plan("![a](b.png)"))


def test_audio_scenes_follow_the_speech():
    from tokenreel.audio2video import scenes_from_words
    from tokenreel.timing import Word

    text = "A cache is fast. First check it. Then ask the database. Lookup is O(1)."
    ws = [Word(w, i * 0.4, i * 0.4 + 0.3) for i, w in enumerate(text.split())]
    scenes, durs = scenes_from_words(ws, 6.0)
    assert [s.kind for s in scenes] == ["text", "flow", "text"]
    assert abs(sum(durs) - 6.0) < 0.01 and all(d >= 0.5 for d in durs)


def test_audio_long_unpunctuated_speech_is_split():
    from tokenreel.audio2video import MAX_WORDS_PER_SCENE, scenes_from_words
    from tokenreel.timing import Word

    ws = [Word("word", i * 0.3, i * 0.3 + 0.2) for i in range(100)]
    scenes, durs = scenes_from_words(ws, 31.0)
    assert len(scenes) > 1 and all(len(s.text.split()) <= MAX_WORDS_PER_SCENE for s in scenes)
    assert len(scenes) == len(durs)


def test_audio_rejects_bad_type_and_missing(tmp_path):
    from tokenreel.audio2video import stage_audio

    with pytest.raises(ValueError):
        stage_audio(tmp_path / "a.ogg", tmp_path)
    with pytest.raises(ValueError):
        stage_audio(tmp_path / "missing.wav", tmp_path)
