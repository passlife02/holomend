"""Silhouette-carving turntable reconstruction: mattes -> visual hull -> surface nets -> vertex paint.

Coordinate convention (also used by the viewer and exporters):
    +x = screen-right in frame 0, +y = up, +z = toward the camera in frame 0.
A subject filmed while turning by +theta projects to
    u = cx + S * (cos(theta) * x + sin(theta) * z)
    v = v_mid - S * y
Each RGBA frame is treated as an orthographic silhouette around a vertical rotation axis.
This is a real, CPU-only geometric reconstruction — not a learned generative model.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np


@dataclass
class TurntablePlan:
    width: int
    height: int
    cx: float
    v_mid: float
    scale: float                      # pixels per world unit
    axis_x: float                     # rotation-axis column in pixels (same as cx)
    silhouette_count: int
    cell: float = 0.0                 # world units per voxel
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    shape: tuple[int, int, int] = (0, 0, 0)
    resolution: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["origin"] = [round(float(v), 6) for v in self.origin]
        return d


def plan_volume(alphas: list[np.ndarray], resolution: int = 88, axis_x: Optional[float] = None,
                threshold: float = 0.5, direction: int = 1) -> TurntablePlan:
    """Choose a regular lattice around the rotation axis, tightly fitted to silhouette bounds."""
    if not alphas:
        raise ValueError("没有剪影帧")
    if resolution < 12:
        raise ValueError("resolution 至少 12（建议 64–128）")
    if direction not in (1, -1):
        raise ValueError("direction 只能是 +1 或 -1")
    h_px, w_px = alphas[0].shape
    any_mask = np.zeros((h_px, w_px), dtype=bool)
    for a in alphas:
        if a.shape != (h_px, w_px):
            raise ValueError("所有 alpha 帧尺寸必须一致")
        any_mask |= a >= threshold
    ys, xs = np.nonzero(any_mask)
    if len(xs) == 0:
        raise ValueError("剪影为空：检查 tolerance 或换 --matte rembg")
    umin, umax, vmin, vmax = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    cx = float(axis_x) if axis_x is not None else (w_px - 1) / 2.0
    v_mid = (vmin + vmax) / 2.0
    max_dim = float(max(umax - umin + 1, vmax - vmin + 1))
    scale = max_dim / 1.8
    x_min, x_max = (umin - cx) / scale, (umax - cx) / scale
    y_min, y_max = (v_mid - vmax) / scale, (v_mid - vmin) / scale
    radius = max(abs(x_min), abs(x_max)) + 0.02
    span = max(x_max - x_min, y_max - y_min, 2.0 * radius)
    h = span / float(resolution - 1)
    nx = int(math.ceil((x_max - x_min) / h)) + 4
    ny = int(math.ceil((y_max - y_min) / h)) + 4
    nz = int(math.ceil((2.0 * radius) / h)) + 4
    origin = (x_min - 1.5 * h, y_min - 1.5 * h, -radius - 1.5 * h)
    return TurntablePlan(width=w_px, height=h_px, cx=cx, v_mid=v_mid, scale=scale, axis_x=cx,
                         silhouette_count=len(alphas), cell=h, origin=origin, shape=(nx, ny, nz),
                         resolution=int(resolution))


def carve(plan: TurntablePlan, alphas: list[np.ndarray], threshold: float = 0.5,
          direction: int = 1, progress=None) -> np.ndarray:
    """Visual hull on the lattice: a voxel survives when all frames agree it is foreground."""
    nx, ny, nz = plan.shape
    x = plan.origin[0] + np.arange(nx, dtype=np.float32) * plan.cell
    y = plan.origin[1] + np.arange(ny, dtype=np.float32) * plan.cell
    z = plan.origin[2] + np.arange(nz, dtype=np.float32) * plan.cell
    occupancy = np.ones((nx, ny, nz), dtype=bool)
    n_frames = len(alphas)
    v_valid = (plan.v_mid - plan.scale * y)
    for idx, alpha in enumerate(alphas):
        theta = direction * 2.0 * math.pi * idx / n_frames
        c, s = math.cos(theta), math.sin(theta)
        u = plan.cx + plan.scale * (c * x[:, None] + s * z[None, :])       # (nx, nz)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v_valid).astype(np.int32)
        h, w = alpha.shape
        valid_u = (ui >= 0) & (ui < w)
        valid_v = (vi >= 0) & (vi < h)
        uic = np.clip(ui, 0, w - 1).ravel()
        vic = np.clip(vi, 0, h - 1)
        allowed = alpha[vic[:, None], uic[None, :]].astype(np.float32) >= threshold    # (ny, nx*nz)
        allowed = allowed.reshape(ny, nx, nz).transpose(1, 0, 2)
        allowed &= valid_v[None, :, None] & valid_u[:, None, :]
        occupancy &= allowed
        if progress is not None:
            progress(idx + 1, n_frames, int(occupancy.sum()))
    return occupancy


# Surface-nets lookup tables. Corner index = dx*4 + dy*2 + dz.
_CORNERS = [(dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
_EDGES = []
for ci, (dx, dy, dz) in enumerate(_CORNERS):
    for axis in range(3):
        bits = (dx, dy, dz)
        if bits[axis] == 0:
            other = list(bits)
            other[axis] = 1
            cj = other[0] * 4 + other[1] * 2 + other[2]
            _EDGES.append((ci, cj))


def surface_nets(occupancy: np.ndarray, origin: tuple[float, float, float], cell: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Dual contouring for binary occupancy: one vertex per mixed cell, a quad per sign-change edge."""
    nx, ny, nz = occupancy.shape
    o = occupancy.astype(np.int16)
    cnt = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.int16)
    for dx, dy, dz in _CORNERS:
        cnt += o[dx:nx - 1 + dx, dy:ny - 1 + dy, dz:nz - 1 + dz]
    active = np.argwhere((cnt > 0) & (cnt < 8))
    if len(active) == 0:
        raise ValueError("occupancy 为空，无法提取网格。检查剪影质量与是否覆盖了完整 360°。")
    vertex_id = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    vertices = np.empty((len(active), 3), dtype=np.float32)
    for row, (i, j, k) in enumerate(active):
        vals = [bool(occupancy[i + dx, j + dy, k + dz]) for dx, dy, dz in _CORNERS]
        acc = np.zeros(3, dtype=np.float64)
        n_cross = 0
        for ca, cb in _EDGES:
            if vals[ca] != vals[cb]:
                acc += (np.asarray(_CORNERS[ca], dtype=np.float64) + np.asarray(_CORNERS[cb], dtype=np.float64)) * 0.5
                n_cross += 1
        local = acc / max(n_cross, 1)
        world = np.asarray(origin, dtype=np.float64) + (np.asarray((i, j, k), dtype=np.float64) + local) * cell
        vertices[row] = world
        vertex_id[i, j, k] = row

    faces: list[tuple[int, int, int]] = []
    skipped = 0

    def emit(ids: list[int], outward: np.ndarray):
        nonlocal skipped
        if min(ids) < 0:
            skipped += 1
            return
        p = vertices[ids].astype(np.float64)
        normal = np.cross(p[2] - p[0], p[3] - p[1])
        if float(np.dot(normal, outward)) < 0.0:
            ids = [ids[0], ids[3], ids[2], ids[1]]
        a, b, c, d = ids
        faces.append((a, b, c))
        faces.append((a, c, d))

    # Edges parallel to X: cells live at lower x = i, lower y = j-1/j, lower z = k-1/k.
    dx_mask = occupancy[:-1, :, :] != occupancy[1:, :, :]
    for i, j, k in np.argwhere(dx_mask):
        if j < 1 or k < 1 or j > ny - 2 or k > nz - 2:
            skipped += 1
            continue
        ids = [int(vertex_id[i, j - 1, k - 1]), int(vertex_id[i, j, k - 1]),
               int(vertex_id[i, j, k]), int(vertex_id[i, j - 1, k])]
        sign = 1.0 if occupancy[i, j, k] else -1.0
        emit(ids, np.array([sign, 0.0, 0.0]))

    # Edges parallel to Y.
    dy_mask = occupancy[:, :-1, :] != occupancy[:, 1:, :]
    for i, j, k in np.argwhere(dy_mask):
        if i < 1 or k < 1 or i > nx - 2 or k > nz - 2:
            skipped += 1
            continue
        ids = [int(vertex_id[i - 1, j, k - 1]), int(vertex_id[i - 1, j, k]),
               int(vertex_id[i, j, k]), int(vertex_id[i, j, k - 1])]
        sign = 1.0 if occupancy[i, j, k] else -1.0
        emit(ids, np.array([0.0, sign, 0.0]))

    # Edges parallel to Z.
    dz_mask = occupancy[:, :, :-1] != occupancy[:, :, 1:]
    for i, j, k in np.argwhere(dz_mask):
        if i < 1 or j < 1 or i > nx - 2 or j > ny - 2:
            skipped += 1
            continue
        ids = [int(vertex_id[i - 1, j - 1, k]), int(vertex_id[i, j - 1, k]),
               int(vertex_id[i, j, k]), int(vertex_id[i - 1, j, k])]
        sign = 1.0 if occupancy[i, j, k] else -1.0
        emit(ids, np.array([0.0, 0.0, sign]))

    return vertices, np.asarray(faces, dtype=np.int32).reshape(-1, 3), skipped


def vertex_adjacency(vertex_count: int, faces: np.ndarray) -> np.ndarray:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return edges


def taubin_smooth(vertices: np.ndarray, faces: np.ndarray, iterations: int = 4,
                  lam: float = 0.50, mu: float = -0.53) -> np.ndarray:
    """Volume-preserving lambda/mu smoothing to melt the voxel staircase."""
    if iterations <= 0 or len(faces) == 0:
        return vertices.astype(np.float32)
    edges = vertex_adjacency(len(vertices), faces)
    deg = np.zeros(len(vertices), dtype=np.float32)
    np.add.at(deg, edges[:, 0], 1.0)
    np.add.at(deg, edges[:, 1], 1.0)
    deg = np.maximum(deg, 1.0)
    v = vertices.astype(np.float32).copy()
    for _ in range(iterations):
        for factor in (lam, mu):
            sums = np.zeros_like(v)
            np.add.at(sums, edges[:, 0], v[edges[:, 1]])
            np.add.at(sums, edges[:, 1], v[edges[:, 0]])
            lap = sums / deg[:, None] - v
            v += factor * lap
    return v


def compute_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p0, p1, p2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0).astype(np.float32)
    normals = np.zeros_like(vertices, dtype=np.float32)
    for k in range(3):
        np.add.at(normals, faces[:, k], fn)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(length, 1e-12)
    zero = (length[:, 0] < 1e-12)
    normals[zero] = (0.0, 0.0, 1.0)
    return normals.astype(np.float32)


def paint_vertices(vertices: np.ndarray, normals: np.ndarray, frames: np.ndarray, alphas: list[np.ndarray],
                   plan: TurntablePlan, direction: int = 1, power: float = 4.0) -> np.ndarray:
    """Project every surface vertex into the source frames and blend the views that face it."""
    n_frames = len(frames)
    h, w = plan.height, plan.width
    color_acc = np.zeros((len(vertices), 3), dtype=np.float32)
    weight_acc = np.zeros(len(vertices), dtype=np.float32)
    fallback = np.zeros((len(vertices), 3), dtype=np.float32)
    fallback_score = np.zeros(len(vertices), dtype=np.float32)
    p = vertices.astype(np.float32)
    n = normals.astype(np.float32)
    for idx in range(n_frames):
        theta = direction * 2.0 * math.pi * idx / n_frames
        c, s = math.cos(theta), math.sin(theta)
        u = plan.cx + plan.scale * (c * p[:, 0] + s * p[:, 2])
        v = plan.v_mid - plan.scale * p[:, 1]
        facing = -s * n[:, 0] + c * n[:, 2]
        rgb = frames[idx, :, :, :3].astype(np.float32)
        mask = alphas[idx].astype(np.float32)
        u0 = np.floor(u).astype(np.int32)
        v0 = np.floor(v).astype(np.int32)
        valid = (facing > 0.06) & (u0 >= 0) & (u0 < w - 1) & (v0 >= 0) & (v0 < h - 1)
        ids = np.nonzero(valid)[0]
        if len(ids) == 0:
            continue
        ax, ay = u[ids] - u0[ids], v[ids] - v0[ids]
        x0, y0 = u0[ids], v0[ids]
        w00 = (1 - ax) * (1 - ay)
        w10 = ax * (1 - ay)
        w01 = (1 - ax) * ay
        w11 = ax * ay
        sample = (rgb[y0, x0] * w00[:, None] + rgb[y0, x0 + 1] * w10[:, None] +
                  rgb[y0 + 1, x0] * w01[:, None] + rgb[y0 + 1, x0 + 1] * w11[:, None])
        a_sample = (mask[y0, x0] * w00 + mask[y0, x0 + 1] * w10 +
                    mask[y0 + 1, x0] * w01 + mask[y0 + 1, x0 + 1] * w11)
        f = facing[ids]
        # Occluded/outer-silhouette samples fall below the matte; ignore them.
        good = a_sample > 0.55
        ids = ids[good]
        f = f[good]
        sample = sample[good]
        a_sample = a_sample[good]
        wt = (np.maximum(f, 0.0) ** power) * np.clip((a_sample - 0.55) / 0.3, 0.0, 1.0)
        color_acc[ids] += sample * wt[:, None]
        weight_acc[ids] += wt
        # fallback without alpha gate
        fb = facing[ids] ** power
        better = fb > fallback_score[ids]
        fallback[ids[better]] = sample[better]
        fallback_score[ids[better]] = fb[better]
    ok = weight_acc > 1e-6
    colors = np.zeros((len(vertices), 3), dtype=np.float32)
    colors[ok] = color_acc[ok] / weight_acc[ok, None]
    missing = (~ok) & (fallback_score > 0)
    colors[missing] = fallback[missing]
    still = ~ok & ~(fallback_score > 0)
    if np.any(still):
        # extremely rare: vertex faces no valid frame; borrow mean source foreground colour
        mean_fg = np.zeros(3, dtype=np.float64)
        fg_pixels = 0
        for idx in (0, n_frames // 4, n_frames // 2, 3 * n_frames // 4):
            m = alphas[idx] > 0.8
            mean_fg += frames[idx, :, :, :3][m].sum(axis=0, dtype=np.float64)
            fg_pixels += int(m.sum())
        colors[still] = (mean_fg / max(fg_pixels, 1)).astype(np.float32)
    return np.clip(np.rint(colors), 0, 255).astype(np.uint8)


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    p0, p1, p2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0)


def reconstruct(plan: TurntablePlan, alphas: list[np.ndarray], frames: np.ndarray,
                threshold: float = 0.5, direction: int = 1, smooth_iterations: int = 12,
                progress=None) -> tuple[dict, dict]:
    """Run voxel carving, surface extraction, smoothing and re-projection colouring."""
    t0 = time.time()
    occupancy = carve(plan, alphas, threshold=threshold, direction=direction, progress=progress)
    voxel_count = int(occupancy.sum())
    if voxel_count < 50:
        raise ValueError(f"重建体积过小（{voxel_count} 个体素）。检查抠像或帧数。")
    raw_vertices, raw_faces, skipped = surface_nets(occupancy, plan.origin, plan.cell)
    t_mesh = time.time()
    vertices = taubin_smooth(raw_vertices, raw_faces, iterations=smooth_iterations)
    normals = compute_normals(vertices, raw_faces)
    colors = paint_vertices(vertices, normals, frames, alphas, plan, direction=direction)
    normals = compute_normals(vertices, raw_faces)
    volume = signed_volume(vertices, raw_faces)
    if volume < 0:
        raw_faces = raw_faces[:, [0, 2, 1]].copy()
        normals = -normals
        volume = -volume
    mesh = {
        "vertices": vertices.astype(np.float32), "faces": raw_faces.astype(np.int32),
        "normals": normals.astype(np.float32), "colors": colors,
    }
    edges = vertex_adjacency(len(vertices), raw_faces)
    # Manifold sanity: each undirected edge is shared by exactly two triangles.
    all_dir = np.vstack([raw_faces[:, [0, 1]], raw_faces[:, [1, 2]], raw_faces[:, [2, 0]]])
    # Count all directed occurrences with np.unique for a compact watertight metric.
    half_edges, counts_dir = np.unique(np.sort(all_dir, axis=1), axis=0, return_counts=True)
    stats = {
        "voxel_count": voxel_count, "lattice": list(plan.shape),
        "raw_vertices": int(len(raw_vertices)), "vertices": int(len(vertices)), "triangles": int(len(raw_faces)),
        "edges": int(len(half_edges)), "boundary_edges": int(np.sum(counts_dir == 1)),
        "nonmanifold_edges": int(np.sum(counts_dir > 2)), "watertight": bool(np.all(counts_dir != 1)),
        "two_manifold": bool(np.all(counts_dir == 2)),
        "boundary_quads_skipped": int(skipped),
        "signed_volume": round(volume, 6), "smooth_iterations": int(smooth_iterations),
        "seconds_voxel": round(t_mesh - t0, 2), "seconds_total": round(time.time() - t0, 2),
        "note": "visual hull from silhouettes: concave details not seen in any outline are approximated",
    }
    return mesh, stats
