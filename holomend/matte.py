"""CPU matte extraction: chroma key a plain studio backdrop into clean soft silhouettes.

The built-in path is dependency-light (NumPy only).  If the optional `rembg` package is
installed, `--matte rembg` delegates arbitrary real-world backgrounds to its U2-Net model.
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


def _border_pixels(rgb: np.ndarray, inset: int = 3) -> np.ndarray:
    h, w = rgb.shape[:2]
    inset = max(1, min(inset, h // 8, w // 8))
    return np.concatenate([
        rgb[:inset].reshape(-1, 3), rgb[-inset:].reshape(-1, 3),
        rgb[inset:-inset, :inset].reshape(-1, 3), rgb[inset:-inset, -inset:].reshape(-1, 3),
    ], axis=0)


def estimate_background(rgba: np.ndarray, inset: int = 3) -> np.ndarray:
    """Median RGB of the frame border: robust to a character touching one edge."""
    return np.median(_border_pixels(rgba[..., :3].astype(np.float32), inset), axis=0)


def _disk_offsets(radius: int) -> list[tuple[int, int]]:
    return [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if dy * dy + dx * dx <= radius * radius + radius * 0.5]


def _dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    p = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.zeros_like(mask)
    for dy, dx in _disk_offsets(radius):
        out |= p[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
    return out


def _erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    return ~_dilate(~mask, radius)


def binary_close(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return _erode(_dilate(mask, radius), radius)


def binary_open(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return _dilate(_erode(mask, radius), radius)


def _flood_from_border(passable: np.ndarray) -> np.ndarray:
    """Pixels reachable from the frame border through `passable`, 4-connected."""
    h, w = passable.shape
    seen = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    pas = passable.tolist()
    for x in range(w):
        for y in (0, h - 1):
            if pas[y][x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if pas[y][x] and not seen[y, x]:
                seen[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        if y > 0 and pas[y - 1][x] and not seen[y - 1, x]:
            seen[y - 1, x] = True
            q.append((y - 1, x))
        if y + 1 < h and pas[y + 1][x] and not seen[y + 1, x]:
            seen[y + 1, x] = True
            q.append((y + 1, x))
        if x > 0 and pas[y][x - 1] and not seen[y, x - 1]:
            seen[y, x - 1] = True
            q.append((y, x - 1))
        if x + 1 < w and pas[y][x + 1] and not seen[y, x + 1]:
            seen[y, x + 1] = True
            q.append((y, x + 1))
    return seen


def _components(mask: np.ndarray) -> tuple[list[int], list[list[tuple[int, int]]]]:
    """4-connected component sizes and seed coordinates (only foreground is visited)."""
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    grid = mask.tolist()
    sizes: list[int] = []
    seeds: list[list[tuple[int, int]]] = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        q = deque([(y0, x0)])
        size = 0
        members: list[tuple[int, int]] = []
        while q:
            y, x = q.popleft()
            size += 1
            if len(members) < 8:
                members.append((y, x))
            if y > 0 and grid[y - 1][x] and not seen[y - 1, x]:
                seen[y - 1, x] = True
                q.append((y - 1, x))
            if y + 1 < h and grid[y + 1][x] and not seen[y + 1, x]:
                seen[y + 1, x] = True
                q.append((y + 1, x))
            if x > 0 and grid[y][x - 1] and not seen[y, x - 1]:
                seen[y, x - 1] = True
                q.append((y, x - 1))
            if x + 1 < w and grid[y][x + 1] and not seen[y, x + 1]:
                seen[y, x + 1] = True
                q.append((y, x + 1))
        sizes.append(size)
        seeds.append(members)
    return sizes, seeds


def _keep_large_components(mask: np.ndarray, min_fraction: float = 0.025) -> np.ndarray:
    sizes, _ = _components(mask)
    if not sizes:
        return mask
    largest = max(sizes)
    keep_min = max(24, largest * min_fraction)
    # Re-run labeling to keep chosen components (cheap at demo resolution).
    h, w = mask.shape
    grid = mask.tolist()
    seen = np.zeros((h, w), dtype=bool)
    out = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        q = deque([(y0, x0)])
        seen[y0, x0] = True
        comp: list[tuple[int, int]] = []
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            if y > 0 and grid[y - 1][x] and not seen[y - 1, x]:
                seen[y - 1, x] = True
                q.append((y - 1, x))
            if y + 1 < h and grid[y + 1][x] and not seen[y + 1, x]:
                seen[y + 1, x] = True
                q.append((y + 1, x))
            if x > 0 and grid[y][x - 1] and not seen[y, x - 1]:
                seen[y, x - 1] = True
                q.append((y, x - 1))
            if x + 1 < w and grid[y][x + 1] and not seen[y, x + 1]:
                seen[y, x + 1] = True
                q.append((y, x + 1))
        if len(comp) >= keep_min:
            for y, x in comp:
                out[y, x] = True
    return out


def box_blur(arr: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return arr.copy()
    h, w = arr.shape
    p = np.pad(arr, radius, mode="edge")
    out = np.zeros((h, w), dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            out += p[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
    return out / float((2 * radius + 1) ** 2)


def key_frame(rgba: np.ndarray, background: Optional[list[float] | tuple[float, ...] | np.ndarray] = None,
              tolerance: Optional[float] = None, hole_radius: int = 1) -> tuple[np.ndarray, dict]:
    """Return (float32 alpha HxW in [0,1], diagnostics) for one RGBA frame.

    Algorithm: median border colour -> RGB distance -> adaptive threshold -> largest
    foreground components -> fill enclosed holes (cream trims!) -> 1px open/close ->
    subpixel feather.  Interior regions close to the backdrop colour are protected by
    the hole fill, so pale clothing does not get punched through.
    """
    rgb = rgba[..., :3].astype(np.float32)
    bg = np.asarray(estimate_background(rgba) if background is None else background, dtype=np.float32)
    dist = np.sqrt(np.sum((rgb - bg[None, None, :]) ** 2, axis=2))
    border = _border_pixels(rgba[..., :3].astype(np.float32))
    bd = np.sqrt(np.sum((border - bg[None, :]) ** 2, axis=1))
    med = float(np.median(bd))
    sigma = float(np.median(np.abs(bd - med))) * 1.4826
    auto = max(9.0, med + 6.0 * sigma + 3.5)
    threshold = float(tolerance) if tolerance is not None else auto
    raw = dist > threshold

    # Fill holes enclosed by the silhouette (flood the outside background only).
    outside = _flood_from_border(~raw)
    filled = raw | (~raw & ~outside)
    soft = binary_close(filled.astype(bool), 1) if hole_radius else filled
    soft = binary_open(soft, 1)
    soft = _keep_large_components(soft, 0.025)
    # Final small closing repairs jagged gaps left by thresholding anti-aliased edges.
    soft = _dilate(_erode(soft, 1), 1)
    outside2 = _flood_from_border(~soft)
    soft = soft | (~soft & ~outside2)
    alpha = box_blur(box_blur(soft.astype(np.float32), 1), 1)
    # Re-normalise so fully-covered pixels reach exactly 1.0 after two triangular blurs.
    alpha = np.clip(alpha / float(alpha.max() if alpha.max() > 0 else 1.0), 0.0, 1.0)
    diag = {
        "background_rgb": [round(float(c), 2) for c in bg],
        "threshold": round(threshold, 3), "border_noise": round(sigma, 3),
        "foreground_ratio": round(float(soft.mean()), 4),
    }
    return alpha, diag


def matte_frames(frames: np.ndarray, background: Optional[list[float]] = None,
                 tolerance: Optional[float] = None, mode: str = "key") -> tuple[list[np.ndarray], list[dict]]:
    """Return per-frame alpha mattes and diagnostics.

    mode='key'    built-in plain-backdrop keyer (default, fully offline)
    mode='alpha'  trust the source alpha channel
    mode='rembg'  optional AI segmentation for arbitrary backgrounds (needs `pip install rembg onnxruntime`)
    """
    if frames.ndim != 4 or frames.shape[-1] < 3:
        raise ValueError("frames 必须是 [N,H,W,4] 数组")
    if mode == "alpha":
        if frames.shape[-1] < 4:
            raise ValueError("源视频没有 alpha 通道")
        return [(f[..., 3].astype(np.float32) / 255.0) for f in frames], [{"mode": "alpha"} for _ in frames]
    if mode == "rembg":
        try:
            from rembg import new_session, remove  # type: ignore
            from PIL import Image  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency on user's machine
            raise RuntimeError("rembg 模式需要额外安装: pip install 'holomend[ai]'（rembg, onnxruntime, Pillow）") from exc
        session = new_session("u2netp")
        alphas: list[np.ndarray] = []
        diags: list[dict] = []
        for frame in frames:
            img = Image.fromarray(frame[..., :3])
            cut = remove(img, session=session, only_mask=True)
            alphas.append(np.asarray(cut, dtype=np.float32) / 255.0)
            diags.append({"mode": "rembg", "model": "u2netp"})
        return alphas, diags
    if mode != "key":
        raise ValueError(f"未知 --matte: {mode}")
    alphas, diags = [], []
    for frame in frames:
        alpha, diag = key_frame(frame, background=background, tolerance=tolerance)
        alphas.append(alpha)
        diags.append(diag)
    return alphas, diags


def silhouette_bounds(alphas: list[np.ndarray], threshold: float = 0.5) -> tuple[int, int, int, int]:
    """Union bbox over all frames: (u_min, v_min, u_max, v_max), inclusive."""
    any_mask = np.zeros(alphas[0].shape, dtype=bool)
    for a in alphas:
        any_mask |= a >= threshold
    ys, xs = np.nonzero(any_mask)
    if len(xs) == 0:
        raise ValueError("所有帧都是空剪影：检查背景色、--tolerance 或 --matte 模式。")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
