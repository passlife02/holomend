"""Composite Lantern Keeper RGBA frames onto oat paper and encode docs/demo.mp4.

Requires Pillow and ffmpeg on PATH. Run from the repository root:
    python examples/build_demo_video.py --frames <dir> --out docs/demo.mp4
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", default="docs/demo.mp4")
    ap.add_argument("--gif", default="docs/demo.gif")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--count", type=int, default=24)
    args = ap.parse_args()
    src = Path(args.frames)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gif = Path(args.gif)
    gif.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="holomend-rgb-") as tmp:
        rgb_frames = []
        for i in range(args.count):
            rgba = Image.open(src / f"keeper_{i:03d}.png").convert("RGBA")
            paper = Image.new("RGBA", rgba.size, "#F3E9DF")
            paper.alpha_composite(rgba)
            rgb = paper.convert("RGB")
            rgb.save(Path(tmp) / f"keeper_{i:03d}.png")
            rgb_frames.append(rgb.copy())
        # A compact looping preview for READMEs that cannot autoplay MP4.
        rgb_frames[0].save(gif, save_all=True, append_images=rgb_frames[1:], duration=int(1000 / args.fps),
                           loop=0, optimize=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-framerate", str(args.fps), "-i", str(Path(tmp) / "keeper_%03d.png"),
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out),
        ], check=True)
    print("wrote", out, out.stat().st_size, "and", gif, gif.stat().st_size)


if __name__ == "__main__":
    main()
