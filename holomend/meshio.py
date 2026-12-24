"""Tiny dependency-free triangle-mesh I/O: OBJ, binary PLY and glTF 2.0 binary (.glb)."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Optional

import numpy as np


def srgb_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    c = rgb_u8.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def write_obj(mesh: dict, path: str | Path) -> None:
    p = Path(path)
    v = np.asarray(mesh["vertices"], dtype=np.float32)
    f = np.asarray(mesh["faces"], dtype=np.int32)
    colors = mesh.get("colors")
    normals = mesh.get("normals")
    lines = ["# holomend handcrafted mesh — x right, y up, z toward camera", "o holomend_spirit"]
    if colors is not None:
        c = np.asarray(colors, dtype=np.float32) / 255.0
        for (x, y, z), (r, g, b) in zip(v.tolist(), c.tolist()):
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f} {r:.5f} {g:.5f} {b:.5f}")
    else:
        for x, y, z in v.tolist():
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    if normals is not None:
        for nx, ny, nz in np.asarray(normals, dtype=np.float32).tolist():
            lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")
        for a, b, c in (f + 1).tolist():
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
    else:
        for a, b, c in (f + 1).tolist():
            lines.append(f"f {a} {b} {c}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_ply(mesh: dict, path: str | Path) -> None:
    v = np.asarray(mesh["vertices"], dtype=np.float32)
    f = np.asarray(mesh["faces"], dtype=np.int32)
    colors = mesh.get("colors")
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    vtype = np.dtype(fields, align=False)
    vdata = np.zeros(len(v), dtype=vtype)
    vdata["x"], vdata["y"], vdata["z"] = v[:, 0], v[:, 1], v[:, 2]
    if colors is not None:
        c = np.asarray(colors, dtype=np.uint8)
        vdata["red"], vdata["green"], vdata["blue"] = c[:, 0], c[:, 1], c[:, 2]
    ftype = np.dtype([("n", "u1"), ("vertex_indices", "<i4", (3,))])
    fdata = np.zeros(len(f), dtype=ftype)
    fdata["n"] = 3
    fdata["vertex_indices"] = f
    header = ["ply", "format binary_little_endian 1.0", "comment holomend handcrafted mesh", f"element vertex {len(v)}"]
    header += [f"property float {name}" for name in ("x", "y", "z")]
    if colors is not None:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header += [f"element face {len(f)}", "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(vdata.tobytes())
        fh.write(fdata.tobytes())


def _pad4(b: bytes) -> bytes:
    return b + b"\x00" * ((-len(b)) % 4)


def write_glb(mesh: dict, path: str | Path, name: str = "holomend_spirit") -> None:
    v = np.ascontiguousarray(mesh["vertices"], dtype="<f4")
    f = np.asarray(mesh["faces"], dtype=np.int32)
    normals = mesh.get("normals")
    if normals is None:
        from .reconstruct import compute_normals
        normals = compute_normals(v, f)
    n = np.ascontiguousarray(normals, dtype="<f4")
    colors = mesh.get("colors")
    has_colors = colors is not None
    if has_colors:
        lin = srgb_to_linear(np.asarray(colors, dtype=np.uint8))
        rgba = np.concatenate([lin, np.ones((len(v), 1), dtype=np.float32)], axis=1).astype("<f4")
        color_bytes = rgba.tobytes()
    indices = np.ascontiguousarray(f.reshape(-1), dtype="<u4")
    blobs = [v.tobytes(), n.tobytes()] + ([color_bytes] if has_colors else []) + [indices.tobytes()]
    views = []
    offset = 0
    for i, blob in enumerate(blobs):
        target = 34963 if i == len(blobs) - 1 else 34962
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob), "target": target})
        offset += len(_pad4(blob))
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3",
         "min": v.min(axis=0).astype(float).tolist(), "max": v.max(axis=0).astype(float).tolist()},
        {"bufferView": 1, "componentType": 5126, "count": len(v), "type": "VEC3"},
    ]
    attributes = {"POSITION": 0, "NORMAL": 1}
    if has_colors:
        accessors.append({"bufferView": 2, "componentType": 5126, "count": len(v), "type": "VEC4"})
        attributes["COLOR_0"] = 2
    accessors.append({"bufferView": len(views) - 1, "componentType": 5125, "count": int(indices.size), "type": "SCALAR"})
    material = {
        "name": "Porcelain Clay" if has_colors else "Warm Clay",
        "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0] if has_colors else [0.78, 0.47, 0.33, 1.0],
                                  "metallicFactor": 0.0, "roughnessFactor": 0.82},
        "doubleSided": False,
    }
    doc = {
        "asset": {"version": "2.0", "generator": "holomend 0.1.0"},
        "scene": 0, "scenes": [{"name": "studio", "nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [{"attributes": attributes, "indices": len(accessors) - 1, "material": 0, "mode": 4}]}],
        "materials": [material], "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": sum(len(_pad4(b)) for b in blobs)}],
    }
    json_bytes = _pad4(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    # JSON chunk pads with spaces; binary chunk pads with zero bytes.
    json_bytes = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    bin_bytes = b"".join(_pad4(b) for b in blobs)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        fh.write(json_bytes)
        fh.write(struct.pack("<I4s", len(bin_bytes), b"BIN\x00"))
        fh.write(bin_bytes)


def read_obj(path: str | Path) -> dict:
    v: list[list[float]] = []
    colors: list[list[float]] = []
    colored = False
    faces: list[tuple[int, int, int]] = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            v.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(parts) >= 7:
                colored = True
                colors.append([float(parts[4]), float(parts[5]), float(parts[6])])
            else:
                colors.append([0.72, 0.72, 0.72])
        elif parts[0] == "f" and len(parts) >= 4:
            ids = []
            for tok in parts[1:]:
                k = int(tok.split("/")[0])
                ids.append(k - 1 if k > 0 else len(v) + k)
            for i in range(1, len(ids) - 1):
                faces.append((ids[0], ids[i], ids[i + 1]))
    if not v or not faces:
        raise ValueError(f"OBJ 读取失败（顶点 {len(v)}，面 {len(faces)}）: {path}")
    verts = np.asarray(v, dtype=np.float32)
    fcs = np.asarray(faces, dtype=np.int32)
    mesh = {"vertices": verts, "faces": fcs}
    if collected := (colored or any(c != [0.72, 0.72, 0.72] for c in colors[:1])):
        c = np.clip(np.asarray(colors, dtype=np.float32), 0.0, 1.0)
        # OBJ vertex colours are conventionally 0..1 display values.  Values may also be 0..255.
        if c.max() > 1.5:
            c = c / 255.0
        mesh["colors"] = np.rint(c * 255.0).astype(np.uint8)
    return mesh


def read_ply(path: str | Path) -> dict:
    """Read the binary little-endian layout emitted by write_ply (the holomend profile)."""
    with open(path, "rb") as fh:
        header_lines: list[str] = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError("PLY 文件缺少 end_header")
            txt = line.decode("ascii", "replace").strip()
            header_lines.append(txt)
            if txt == "end_header":
                break
        rest = fh.read()
    if "format binary_little_endian 1.0" not in header_lines:
        raise ValueError("read_ply 仅支持 holomend 导出的 binary_little_endian PLY；其他 PLY 请先转 OBJ。")
    n_vertices = n_faces = 0
    for line in header_lines:
        if line.startswith("element vertex"):
            n_vertices = int(line.split()[-1])
        elif line.startswith("element face"):
            n_faces = int(line.split()[-1])
    # auto layout from property names
    props: list[tuple[str, str]] = []
    in_vertex = False
    for line in header_lines:
        if line.startswith("element vertex"):
            in_vertex = True
        elif line.startswith("element face"):
            in_vertex = False
        elif in_vertex and line.startswith("property"):
            _, typ, name = line.split()
            props.append((name, {"float": "<f4", "float32": "<f4", "uchar": "u1", "uint8": "u1", "int": "<i4", "int32": "<i4"}.get(typ, "<f4")))
    vtype = np.dtype(props, align=False)
    vdata = np.frombuffer(rest, dtype=vtype, count=n_vertices, offset=0)
    off = vtype.itemsize * n_vertices
    ftype = np.dtype([("n", "u1"), ("vertex_indices", "<i4", (3,))])
    fdata = np.frombuffer(rest, dtype=ftype, count=n_faces, offset=off)
    verts = np.stack([vdata["x"], vdata["y"], vdata["z"]], axis=1).astype(np.float32)
    faces = np.asarray(fdata["vertex_indices"], dtype=np.int32).copy()
    mesh = {"vertices": verts, "faces": faces}
    names = vdata.dtype.names or ()
    if all(k in names for k in ("red", "green", "blue")):
        mesh["colors"] = np.stack([vdata["red"], vdata["green"], vdata["blue"]], axis=1).astype(np.uint8)
    return mesh


def load_mesh(path: str | Path) -> dict:
    p = Path(path)
    if p.suffix.lower() == ".obj":
        return read_obj(p)
    if p.suffix.lower() == ".ply":
        return read_ply(p)
    raise ValueError("可导入 .obj 或 holomend 导出的 .ply；.glb 用于预览/分享，不作为修补输入。")
