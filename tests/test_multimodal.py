import pytest

from tokenreel.generative import command
from tokenreel.paper import storyboard


def test_wan_command(tmp_path):
    (tmp_path / "txt2video.py").touch()
    args = command("a spaceship", tmp_path / "out.mp4", checkout=tmp_path,
                   negative="blur", frames=33)
    assert args[args.index("--n-prompt") + 1] == "blur"
    assert args[args.index("--frames") + 1] == "33"
    with pytest.raises(ValueError):
        command("a spaceship", tmp_path / "out.mp4", checkout=tmp_path, frames=32)


def test_reference_animation(tmp_path):
    (tmp_path / "img2video.py").touch()
    image = tmp_path / "character.png"
    image.touch()
    args = command("move", tmp_path / "out.mp4", checkout=tmp_path, image=image)
    assert args[args.index("--image") + 1] == str(image)


def test_paper_extracts_source_claims():
    script = storyboard("Abstract\nWe study caching.\nResults\nLatency fell by 12%.")
    assert "We study caching." in script
    assert "Latency fell by 12%." in script
    assert "## Results" in script


def test_text_to_video_uses_small_model(tmp_path):
    (tmp_path / "txt2video.py").touch()
    args = command("a spaceship", tmp_path / "out.mp4", checkout=tmp_path)
    assert args[args.index("--model") + 1] == "t2v-1.3B"


def test_paper_cli_leaves_no_empty_file_on_failure(tmp_path, capsys):
    from tokenreel import cli

    src = tmp_path / "p.txt"
    src.write_text("word " * 200, encoding="utf-8")
    out = tmp_path / "sb.md"
    assert cli.main(["paper", str(src), "--out", str(out)]) == 2
    assert not out.exists()
    src.write_text("Abstract\nWe study caching.\n", encoding="utf-8")
    assert cli.main(["paper", str(src), "--out", str(out)]) == 0
    assert "We study caching." in out.read_text(encoding="utf-8")


def test_reveal_rejects_bad_steps(tmp_path):
    from tokenreel.visuals import reveal

    with pytest.raises(ValueError):
        reveal(["only one"], tmp_path / "a.mp4")
    with pytest.raises(ValueError):
        reveal(["a", "x" * 31], tmp_path / "a.mp4")
