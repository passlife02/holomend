"""Mesh triage: remove degenerate triangles, find boundary loops, stitch holes with oriented fans."""
from __future__ import annotations

from typing import Optional

import numpy as np


def _edge_stats(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undirected edge keys, counts, and the two endpoint columns."""
    f = np.asarray(faces, dtype=np.int64)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    return uniq, counts


def boundary_edges(faces: np.ndarray) -> np.ndarray:
    """Directed edges (as traversed by their only adjacent face) that have no neighbour."""
    f = np.asarray(faces, dtype=np.int32)
    uniq, counts = _edge_stats(f)
    boundary = {tuple(e) for e in uniq[counts == 1].tolist()}
    if not boundary:
        return np.empty((0, 2), dtype=np.int32)
    directed = []
    for a, b, c in f.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            if (u, v) in boundary if u < v else (v, u) in boundary:  # canonical undirected key
                directed.append((u, v))
    return np.asarray(directed, dtype=np.int32).reshape(-1, 2)


def boundary_loops(faces: np.ndarray) -> list[list[int]]:
    """Ordered boundary vertex rings. Assumes a two-manifold-with-boundary edge layout."""
    directed = boundary_edges(faces)
    nxt: dict[int, list[int]] = {}
    for a, b in directed.tolist():
        nxt.setdefault(a, []).append(b)
    loops: list[list[int]] = []
    while True:
        start = None
        for a, outs in nxt.items():
            if outs:
                start = a
                break
        if start is None:
            break
        loop = [start]
        cur = start
        while True:
            outs = nxt.get(cur)
            if not outs:
                break
            b = outs.pop()
            if b == start:
                break
            if b in loop:
                break
            loop.append(b)
            cur = b
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def compact_mesh(mesh: dict) -> dict:
    """Drop vertices not referenced by any face and remap indices."""
    v = np.asarray(mesh["vertices"], dtype=np.float32)
    f = np.asarray(mesh["faces"], dtype=np.int32)
    used = np.zeros(len(v), dtype=bool)
    if len(f):
        used[f.reshape(-1)] = True
    remap = np.full(len(v), -1, dtype=np.int32)
    remap[used] = np.arange(int(used.sum()), dtype=np.int32)
    out = {"vertices": v[used].copy(), "faces": remap[f].astype(np.int32)}
    for key in ("colors", "normals"):
        if mesh.get(key) is not None:
            out[key] = np.asarray(mesh[key])[used].copy()
    return out


def mesh_report(mesh: dict) -> dict:
    f = np.asarray(mesh["faces"], dtype=np.int32)
    v = np.asarray(mesh["vertices"], dtype=np.float32)
    uniq, counts = _edge_stats(f)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    return {
        "vertices": int(len(v)), "triangles": int(len(f)), "edges": int(len(uniq)),
        "boundary_edges": int(np.sum(counts == 1)), "nonmanifold_edges": int(np.sum(counts > 2)),
        "degenerate_triangles": int(np.sum(area < 1e-12)),
        "closed": bool(np.sum(counts == 1) == 0),
        "two_manifold": bool(np.all(counts == 2)),
    }


def remove_faces_near(mesh: dict, center: list[float] | tuple[float, float, float], radius: float,
                      seed_index: Optional[int] = None) -> dict:
    """Create a damaged study copy: drop triangles near a point, optionally seeded on one triangle."""
    v = np.asarray(mesh["vertices"], dtype=np.float32)
    f = np.asarray(mesh["faces"], dtype=np.int32)
    centroids = v[f].mean(axis=1)
    c = np.asarray(center, dtype=np.float32)
    if seed_index is not None:
        c = centroids[int(seed_index) % len(centroids)]
    drop = np.linalg.norm(centroids - c, axis=1) <= radius
    keep = ~drop
    if not np.any(keep):
        raise ValueError("damage radius 过大：没有剩余三角形")
    out = {"vertices": v.copy(), "faces": f[keep].copy()}
    if mesh.get("colors") is not None:
        out["colors"] = np.asarray(mesh["colors"]).copy()
    return out


def repair_mesh(mesh: dict, max_hole_edges: int = 0, smooth_new: bool = True) -> tuple[dict, dict]:
    """Fill boundary loops with oriented centroid fans and remove degenerate triangles.

    max_hole_edges=0 fills every boundary loop. New vertices inherit the average colour of the rim.
    """
    v = np.asarray(mesh["vertices"], dtype=np.float32).copy()
    f = np.asarray(mesh["faces"], dtype=np.int32).copy()
    colors = np.asarray(mesh["colors"], dtype=np.float32).copy() if mesh.get("colors") is not None else None
    before = mesh_report({"vertices": v, "faces": f})
    # Remove zero-area and index-degenerate triangles first.
    a, b, c = f[:, 0], f[:, 1], f[:, 2]
    p0, p1, p2 = v[a], v[b], v[c]
    area2 = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    good = (a != b) & (b != c) & (c != a) & (area2 > 1e-12)
    removed_degenerate = int(np.sum(~good))
    f = f[good]
    work = {"vertices": v, "faces": f}
    if colors is not None:
        work["colors"] = colors
    work = compact_mesh(work)
    v, f = work["vertices"], work["faces"]
    if work.get("colors") is not None:
        colors = work["colors"].astype(np.float32)
    loops = boundary_loops(f)
    loops_before = len(loops)
    hole_sizes: list[int] = []
    filled = 0
    new_vertices: list[np.ndarray] = []
    new_colors: list[np.ndarray] = []
    face_add: list[tuple[int, int, int]] = []
    for loop in loops:
        k = len(loop)
        if max_hole_edges and k > max_hole_edges:
            continue
        hole_sizes.append(k)
        filled += 1
        if k == 3:
            face_add.append((loop[2], loop[1], loop[0]))
            continue
        center = v[loop].astype(np.float64).mean(axis=0).astype(np.float32)
        cid = len(v) + len(new_vertices)
        new_vertices.append(center)
        if colors is not None:
            new_colors.append(colors[loop].mean(axis=0))
        for i in range(k):
            aa, bb = loop[i], loop[(i + 1) % k]
            face_add.append((bb, aa, cid))
    if new_vertices:
        v = np.vstack([v, np.asarray(new_vertices, dtype=np.float32)])
        if colors is not None:
            colors = np.vstack([colors, np.asarray(new_colors, dtype=np.float32)])
    if face_add:
        f = np.vstack([f, np.asarray(face_add, dtype=np.int32)])
    out = {"vertices": v.astype(np.float32), "faces": f.astype(np.int32)}
    from .reconstruct import compute_normals
    out["normals"] = compute_normals(out["vertices"], out["faces"])
    if colors is not None:
        out["colors"] = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    after = mesh_report(out)
    report = {
        "before": before, "after": after,
        "degenerate_removed": removed_degenerate, "holes_found": loops_before, "holes_filled": filled,
        "holes_left": loops_before - filled, "hole_sizes": sorted(hole_sizes, reverse=True),
        "vertices_added": len(new_vertices), "triangles_added": len(face_add),
        "method": "oriented centroid fan per boundary loop",
    }
    return out, report
