"""Deterministic progressive diagram/equation reveals using Pillow and FFmpeg."""
from pathlib import Path
from tempfile import TemporaryDirectory

from .safe_ffmpeg import run
from .render import draw_scene
from .segment import Scene


def reveal(items, output, kind="flow", seconds=2):
    if kind not in {"flow", "math"} or not 2 <= len(items) <= 5:
        raise ValueError("provide 2-5 steps, with kind flow or math")
    if not 1 <= seconds <= 10 or any(not s.strip() or len(s) > 30 for s in items):
        raise ValueError("use short steps (1-30 characters) and 1-10 seconds")
    target = Path(output).resolve()
    if target.suffix.lower() != ".mp4" or target.exists():
        raise ValueError("choose a new MP4 output")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        lines = []
        for i in range(len(items)):
            shown = items[:i + 1]
            scene = Scene(kind, shown[-1], steps=shown)
            name = f"frame{i:03}.png"
            draw_scene(scene, work / name, i, len(items))
            lines += [f"file '{name}'", f"duration {seconds}"]
        lines.append(f"file '{name}'")
        (work / "list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        run(["ffmpeg", "-nostdin", "-y", "-protocol_whitelist", "file",
             "-f", "concat", "-safe", "1", "-i", "list.txt", "-r", "30",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "out.mp4"], cwd=work)
        (work / "out.mp4").rename(target)
    return target
