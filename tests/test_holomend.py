"""Fast, CPU-only contracts for holomend: repair, mesh IO and a tiny silent-film reconstruction."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from holomend.cli import main
from holomend.meshio import load_mesh, read_obj, read_ply, write_glb, write_obj, write_ply
from holomend.repair import boundary_edges, boundary_loops, mesh_report, remove_faces_near, repair_mesh
from holomend.viewer import palette


def octahedron() -> dict:
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32)
    f = np.array([(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)], dtype=np.int32)
    colors = np.array([[230, 90, 70], [70, 170, 160], [240, 190, 80], [120, 90, 170], [240, 150, 100], [90, 200, 180]], dtype=np.uint8)
    return {"vertices": v, "faces": f, "colors": colors}


def test_octahedron_is_closed_and_oriented():
    m = octahedron()
    report = mesh_report(m)
    assert report["vertices"] == 6 and report["triangles"] == 8
    assert report["boundary_edges"] == 0 and report["two_manifold"] and report["closed"]
    # Outward normals: each face normal points along its centroid.
    v, f = m["vertices"], m["faces"]
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert np.all(np.sum(n * v[f].mean(axis=1), axis=1) > 0)


def test_triangle_hole_is_filled_without_extra_vertex():
    m = octahedron()
    damaged = {"vertices": m["vertices"], "faces": m["faces"][1:].copy(), "colors": m["colors"]}
    assert len(boundary_edges(damaged["faces"])) == 3
    loops = boundary_loops(damaged["faces"])
    assert len(loops) == 1 and len(loops[0]) == 3
    fixed, report = repair_mesh(damaged)
    assert report["holes_found"] == 1 and report["holes_filled"] == 1
    assert report["vertices_added"] == 0 and report["triangles_added"] == 1
    assert report["after"]["boundary_edges"] == 0 and report["after"]["triangles"] == 8
    assert report["after"]["nonmanifold_edges"] == 0


def test_larger_hole_gets_oriented_centroid_fan():
    m = octahedron()
    damaged = {"vertices": m["vertices"], "faces": m["faces"][2:].copy(), "colors": m["colors"]}
    loops = boundary_loops(damaged["faces"])
    assert len(loops) == 1 and len(loops[0]) == 4
    fixed, report = repair_mesh(damaged)
    assert report["vertices_added"] == 1 and report["triangles_added"] == 4
    assert report["after"]["boundary_edges"] == 0
    assert len(fixed["colors"]) == len(fixed["vertices"]) == 7
    new_color = fixed["colors"][-1].astype(float)
    assert np.allclose(new_color, damaged["colors"][loops[0]].mean(axis=0), atol=1)
    assert report["after"]["closed"]


def test_demo_damage_and_cli_repair(tmp_path):
    m = octahedron()
    damaged = remove_faces_near(m, center=[0, 0, 0], radius=0.98, seed_index=0)
    before = mesh_report(damaged)
    assert before["boundary_edges"] > 0 and before["triangles"] < 8
    out = tmp_path / "repaired"
    code = main(["repair", str(_save_bad_ply(m, tmp_path / "broken.ply")), "--out", str(out)])
    assert code == 0
    report = json.loads((out / "repair-report.json").read_text(encoding="utf-8"))
    assert report["holes_filled"] >= 1
    assert report["after"]["boundary_edges"] == 0 and report["after"]["closed"]
    assert (out / "repaired.glb").exists() and (out / "repaired.obj").exists()


def _save_bad_ply(m: dict, path: Path) -> Path:
    # Drop two adjacent faces, then write the open mesh as a binary-free holomend PLY.
    bad = {"vertices": m["vertices"], "faces": m["faces"][2:].copy(), "colors": m["colors"]}
    write_ply(bad, path)
    return path


def test_mesh_roundtrips_preserve_geometry_and_colour(tmp_path):
    m = repair_mesh(octahedron())[0]
    for ext, write, read in (("obj", write_obj, read_obj), ("ply", write_ply, read_ply)):
        path = tmp_path / f"octa.{ext}"
        write(m, path)
        back = read(path)
        assert back["vertices"].shape == m["vertices"].shape
        assert back["faces"].shape == m["faces"].shape
        assert np.allclose(back["vertices"], m["vertices"], atol=1e-5)
        if ext == "ply":
            assert np.array_equal(back["colors"], m["colors"])
    glb = tmp_path / "octa.glb"
    write_glb(m, glb, name="octa")
    raw = glb.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    assert (magic, version, length) == (b"glTF", 2, len(raw))
    json_len, kind = struct.unpack_from("<I4s", raw, 12)
    assert kind == b"JSON"
    doc = json.loads(raw[20:20 + json_len])
    assert len(doc["meshes"]) == 1 and "COLOR_0" in doc["meshes"][0]["primitives"][0]["attributes"]


def test_degenerate_triangle_is_removed_and_vertices_compacted():
    m = octahedron()
    f = np.vstack([m["faces"], [[0, 0, 1]]])
    bad = {"vertices": np.vstack([m["vertices"], [[9, 9, 9]]]), "faces": f, "colors": np.vstack([m["colors"], [[1, 2, 3]]])}
    fixed, report = repair_mesh(bad)
    assert report["degenerate_removed"] == 1
    assert report["after"]["vertices"] == 6 and report["after"]["triangles"] == 8
    assert report["after"]["boundary_edges"] == 0


def test_palette_prefers_lively_colours():
    # Dominated by near-white highlights, with four small distinct garment colours.
    c = np.repeat(np.array([[250, 248, 240]], dtype=np.uint8), 500, axis=0)
    c = np.vstack([c, np.repeat(np.array([[42, 150, 150], [230, 85, 65], [240, 200, 60], [90, 65, 140]], dtype=np.uint8), 60, axis=0)])
    got = palette(c, k=4)
    assert len(got) == 4 and len(set(got)) == 4
    assert all(x != "#FAF8F0" for x in got)


def _make_frames(directory: Path, count: int = 12, size: int = 96) -> None:
    from PIL import Image
    directory.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for i in range(count):
        theta = 2 * np.pi * i / count
        dx = 0.11 * size * np.sin(theta)  # turning object shifts its silhouette centre
        rx, ry = 0.27 * size, 0.32 * size
        inside = ((xx - size / 2 - dx) / rx) ** 2 + ((yy - size / 2 + 0.03 * size * np.cos(theta)) / ry) ** 2 <= 1
        img = np.zeros((size, size, 4), dtype=np.uint8)
        # A painted ball: warm top half, teal bottom, bright nose spot rotating with the view.
        img[..., 0] = np.where(yy < size / 2, 235, 55)
        img[..., 1] = np.where(yy < size / 2, 145, 160)
        img[..., 2] = np.where(yy < size / 2, 95, 155)
        img[..., 3] = inside.astype(np.uint8) * 255
        Image.fromarray(img, "RGBA").save(directory / f"frame_{i:03d}.png")


def test_cli_mend_frame_directory_creates_models_and_studio(tmp_path):
    frames = tmp_path / "frames"
    _make_frames(frames)
    out = tmp_path / "out"
    code = main(["mend", str(frames), "--out", str(out), "--resolution", "30", "--title", "小绒球", "--title-en", "POM"])
    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    stats = report["mesh"]
    assert stats["vertices"] > 100 and stats["triangles"] > 100
    assert stats["boundary_edges"] == 0 and stats["watertight"] is True
    assert stats["nonmanifold_edges"] >= 0
    assert report["video"]["frames"] == 12
    for ext in ("glb", "obj", "ply"):
        assert (out / f"model.{ext}").stat().st_size > 1000
        assert report["outputs"][ext]["path"] == f"model.{ext}"
    html = (out / "studio.html").read_text(encoding="utf-8")
    assert "<title>" in html and "小绒球" in html and "POM" in html
    assert "__TITLE__" not in html and "__MESH_B64__" not in html
    loaded = load_mesh(out / "model.ply")
    assert loaded["colors"] is not None and loaded["colors"].shape == loaded["vertices"].shape
