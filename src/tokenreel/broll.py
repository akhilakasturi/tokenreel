"""Optional b-roll backgrounds for explainer scenes.

Two sources, both opt-in, both local:

* a folder of your own clips (``--broll-dir``), and
* generated clips from a Wan2.1 text-to-video checkout that you install yourself
  (``--broll-gen wan-mlx`` on Apple Silicon, ``wan-cuda`` on NVIDIA). TokenReel never
  bundles or downloads model weights and never shells out: the generator is started
  with an argument list, a hard timeout and an output path inside the work folder.

Generated clips are cached by prompt and settings, so a re-render never pays twice.
The prompt is built from scene keywords only, never the script text, so the script is
not leaked into a prompt log and the model is not asked to draw readable text.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .segment import Scene

PRESETS = ("wan-mlx", "wan-cuda")
MAX_CLIP_BYTES = 200 * 1024 * 1024
NEGATIVE = "text, letters, watermark, logo, blurry, jpeg artifacts"


class BrollError(RuntimeError):
    pass


@dataclass
class BrollSettings:
    # Portrait size the 1.3B model supports (480x832). Frames: 4n+1; 33 is about 2 s at 16 fps.
    width: int = 480
    height: int = 832
    frames: int = 33
    steps: int = 20
    seed: int = 42
    timeout: int = 3600


def build_prompt(scene: Scene) -> str:
    """Abstract, text-free background prompt from keywords only."""
    kws = ", ".join(scene.keywords[:3]) or "technology"
    return (f"Abstract cinematic background about {kws}, soft moving light and gradients, "
            "slow camera drift, dark moody palette, no text, no people")


def cache_path(cache_dir: Path, backend: str, prompt: str, s: BrollSettings) -> Path:
    key = f"{backend}|{prompt}|{s.width}x{s.height}|{s.frames}|{s.steps}|{s.seed}"
    return cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.mp4"


def preset_argv(backend: str, prompt: str, out: Path, s: BrollSettings,
                env: dict[str, str] | None = None) -> list[str]:
    """Argument list for a generator preset. Raises BrollError when it is not set up."""
    env = os.environ if env is None else env
    wan_dir = env.get("TOKENREEL_WAN_DIR")
    if not wan_dir or not Path(wan_dir).is_dir():
        raise BrollError("set TOKENREEL_WAN_DIR to your Wan2.1 checkout (see README, AI b-roll)")
    py = env.get("TOKENREEL_WAN_PYTHON") or sys.executable
    if backend == "wan-mlx":
        script = Path(wan_dir) / "txt2video.py"
        if not script.is_file():
            raise BrollError(f"{script} not found (use mlx-examples/video/wan2.1)")
        # TeaCache and 8-bit weights are the MLX example's speed and memory levers
        return [py, str(script), prompt, "--model", "t2v-1.3B", "--size", f"{s.width}x{s.height}",
                "--frames", str(s.frames), "--steps", str(s.steps), "--seed", str(s.seed),
                "--quantize", "8", "--teacache", "0.05", "--n-prompt", NEGATIVE, "--output", str(out)]
    if backend == "wan-cuda":
        script = Path(wan_dir) / "generate.py"
        ckpt = env.get("TOKENREEL_WAN_CKPT")
        if not script.is_file():
            raise BrollError(f"{script} not found (use Wan-Video/Wan2.1)")
        if not ckpt or not Path(ckpt).is_dir():
            raise BrollError("set TOKENREEL_WAN_CKPT to the Wan2.1-T2V-1.3B weights folder")
        return [py, str(script), "--task", "t2v-1.3B", "--size", f"{s.width}*{s.height}",
                "--frame_num", str(s.frames), "--sample_steps", str(s.steps), "--base_seed", str(s.seed),
                "--ckpt_dir", ckpt, "--offload_model", "True", "--t5_cpu",
                "--prompt", prompt, "--save_file", str(out)]
    raise BrollError(f"unknown backend {backend!r}; choose one of {', '.join(PRESETS)}")


def generate(scene: Scene, cache_dir: str | Path, backend: str, s: BrollSettings | None = None) -> Path:
    """Return a cached or freshly generated clip for the scene."""
    s = s or BrollSettings()
    cache = Path(cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    prompt = build_prompt(scene)
    out = cache_path(cache, backend, prompt, s)
    if out.is_file() and out.stat().st_size > 0:
        return out
    tmp = out.with_suffix(".part.mp4")
    argv = preset_argv(backend, prompt, tmp, s)
    try:
        subprocess.run(argv, check=True, capture_output=True, timeout=s.timeout, shell=False)
    except subprocess.TimeoutExpired as e:
        raise BrollError(f"generator timed out after {s.timeout}s") from e
    except (subprocess.CalledProcessError, OSError) as e:
        tail = getattr(e, "stderr", b"") or b""
        raise BrollError(f"generator failed: {tail[-400:].decode(errors='replace') or e}") from e
    if not tmp.is_file() or tmp.stat().st_size == 0:
        raise BrollError("generator produced no file")
    tmp.replace(out)
    return out


def from_dir(clip_dir: str | Path) -> list[Path]:
    """Your own .mp4 clips, sorted by name. Oversized files are skipped."""
    d = Path(clip_dir).resolve()
    if not d.is_dir():
        raise BrollError(f"not a folder: {clip_dir}")
    return [p for p in sorted(d.glob("*.mp4")) if p.is_file() and 0 < p.stat().st_size <= MAX_CLIP_BYTES]


def eligible(scenes: list[Scene]) -> list[int]:
    """Only prose scenes get a moving background; code, math and flow cards stay opaque and legible."""
    return [i for i, sc in enumerate(scenes) if sc.kind == "text"]


def assign(scenes: list[Scene], clips: list[Path] | None = None, backend: str | None = None,
           cache_dir: str | Path = "broll_cache", limit: int = 3,
           settings: BrollSettings | None = None) -> dict[int, Path]:
    """Map scene index to a clip. User clips cycle over eligible scenes; generation is capped by limit."""
    out: dict[int, Path] = {}
    idx = eligible(scenes)
    if clips:
        for n, i in enumerate(idx):
            out[i] = clips[n % len(clips)]
    elif backend:
        for i in idx[: max(0, limit)]:
            out[i] = generate(scenes[i], cache_dir, backend, settings)
    return out


def stage(clip: Path, work: Path, name: str) -> Path:
    """Copy a clip into the work folder so ffmpeg only reads inside it."""
    dst = work / name
    shutil.copyfile(clip, dst)
    return dst
