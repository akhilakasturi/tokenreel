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
