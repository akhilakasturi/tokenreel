"""Optional local Wan2.1 MLX full-frame video generation."""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def command(prompt, output, *, image=None, size="832x480", frames=33,
            steps=20, seed=42, negative="", checkout=None):
    if not prompt.strip() or len(prompt) > 4000:
        raise ValueError("prompt must contain 1-4000 characters")
    if size not in {"832x480", "480x832"}:
        raise ValueError("choose 832x480 or 480x832")
    if not 5 <= frames <= 81 or (frames - 1) % 4 or not 1 <= steps <= 50:
        raise ValueError("frames must be 4n+1 (5-81); steps must be 1-50")
    directory = checkout or os.environ.get("TOKENREEL_WAN_DIR")
    if not directory:
        raise ValueError("set TOKENREEL_WAN_DIR to the MLX Wan2.1 directory")
    script = Path(directory).resolve() / ("img2video.py" if image else "txt2video.py")
    if not script.is_file():
        raise ValueError(f"missing backend script: {script}")
    argv = [os.environ.get("TOKENREEL_WAN_PYTHON") or sys.executable,
            str(script), prompt, "--size", size, "--frames", str(frames),
            "--steps", str(steps), "--seed", str(seed), "--quantize", "8",
            "--output", str(output)]
    if not image:
        argv += ["--model", "t2v-1.3B"]  # same small model the b-roll preset uses
    if negative:
        argv += ["--n-prompt", negative]
    if image:
        p = Path(image).resolve()
        if not p.is_file() or p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise ValueError("reference must be a local PNG or JPEG")
        if p.stat().st_size > 25 * 1024 * 1024:
            raise ValueError("reference exceeds 25 MB")
        argv += ["--image", str(p)]
    return argv


def generate(prompt, output, **kwargs):
    target = Path(output).resolve()
    if target.suffix.lower() != ".mp4" or target.exists():
        raise ValueError("choose a new .mp4 output path")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        partial = Path(temp) / "generated.mp4"
        argv = command(prompt, partial, **kwargs)
        subprocess.run(argv, check=True, timeout=3600)
        if not partial.is_file() or not partial.stat().st_size:
            raise RuntimeError("backend did not generate a video")
        partial.rename(target)
    return target
