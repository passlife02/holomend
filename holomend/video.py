"""Video probes and frame loading through the system ffmpeg/ffprobe binaries.

No Python video dependency is needed: ffmpeg streams raw RGBA pixels into a NumPy array.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional

import numpy as np


class VideoError(RuntimeError):
    pass


def _binary(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise VideoError(f"找不到 {name}，请把它加入 PATH（ffmpeg 与 ffprobe 都要有）。")
    return found


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int


def _fraction(value: str) -> float:
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path: str | Path) -> VideoInfo:
    p = Path(path)
    if not p.exists():
        raise VideoError(f"视频不存在: {p}")
    out = subprocess.run([
        _binary("ffprobe"), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
        "-of", "json", str(p),
    ], check=False, capture_output=True, text=True)
    if out.returncode != 0:
        raise VideoError(f"ffprobe 读取失败: {out.stderr.strip()[:300]}")
    payload = json.loads(out.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise VideoError(f"文件里没有视频轨道: {p}")
    stream = streams[0]
    fps = _fraction(stream.get("avg_frame_rate") or "0/1") or _fraction(stream.get("r_frame_rate") or "0/1")
    if fps <= 0:
        raise VideoError("读不到帧率，请用 --fps 指定采样帧率。")
    frames = int(stream.get("nb_frames") or 0)
    if frames <= 0:
        duration = float((payload.get("format") or {}).get("duration") or 0)
        frames = int(round(duration * fps))
    return VideoInfo(int(stream["width"]), int(stream["height"]), fps, frames)


def load_video(path: str | Path, fps: Optional[float] = None, max_frames: Optional[int] = None,
               max_edge: Optional[int] = None) -> tuple[np.ndarray, VideoInfo]:
    """Return (uint8 RGBA frames [N,H,W,4], actual VideoInfo).

    fps: resample to this rate; None keeps the native average rate.
    max_edge: downscale proportionally so the long edge is at most this many pixels.
    """
    info = probe_video(path)
    sample_fps = float(fps) if fps else info.fps
    width, height = info.width, info.height
    if max_edge and max(width, height) > max_edge:
        scale = max_edge / max(width, height)
        width = max(2, int(round(width * scale / 2)) * 2)
        height = max(2, int(round(height * scale / 2)) * 2)
    vf = f"fps={sample_fps:.8f}"
    if (width, height) != (info.width, info.height):
        vf += f",scale={width}:{height}:flags=lanczos"
    if max_frames:
        vf += f",trim=end_frame={int(max_frames)},setpts=PTS-STARTPTS"
    cmd = [
        _binary("ffmpeg"), "-v", "error", "-i", str(path), "-vf", vf, "-map", "0:v:0",
        "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = width * height * 4
    chunks: list[bytes] = []
    assert proc.stdout is not None
    while True:
        chunk = proc.stdout.read(frame_bytes)
        if len(chunk) < frame_bytes:
            break
        chunks.append(chunk)
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    code = proc.wait()
    if code != 0:
        raise VideoError(f"ffmpeg 解码失败: {stderr.strip()[:400]}")
    if not chunks:
        raise VideoError(f"没有解出任何画面: {path}")
    arr = np.frombuffer(b"".join(chunks), dtype=np.uint8).reshape(-1, height, width, 4).copy()
    return arr, VideoInfo(width, height, sample_fps, int(arr.shape[0]))
