"""Command line: holomend snap | mend | repair."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .matte import matte_frames
from .meshio import load_mesh, write_glb, write_obj, write_ply
from .reconstruct import reconstruct, plan_volume
from .repair import mesh_report, repair_mesh
from .video import VideoError, load_video, probe_video
from .viewer import generate_viewer


def _log(message: str = "") -> None:
    print(message, flush=True)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _save_model(mesh: dict, out_dir: Path, stem: str, name: str = "holomend_spirit") -> dict[str, int]:
    sizes = {}
    for ext, writer in (("glb", write_glb), ("obj", write_obj), ("ply", write_ply)):
        target = out_dir / f"{stem}.{ext}"
        if ext == "glb":
            writer(mesh, target, name=name)
        else:
            writer(mesh, target)
        sizes[ext] = target.stat().st_size
    return sizes


def _load_frames_dir(path: Path) -> np.ndarray:
    from PIL import Image
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".png", ".webp", ".tif", ".tiff"))
    if not files:
        raise ValueError(f"目录里没有帧图片（png/webp/tif）: {path}")
    frames = [np.asarray(Image.open(p).convert("RGBA"), dtype=np.uint8) for p in files]
    if any(f.shape != frames[0].shape for f in frames):
        raise ValueError("帧目录中的图片尺寸不一致")
    return np.stack(frames, axis=0)


def _cmd_snap(args) -> int:
    from PIL import Image
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        frames, info = load_video(args.input, fps=args.fps, max_frames=args.max_frames, max_edge=args.max_edge)
    except VideoError as exc:
        _log(f"读取视频失败：{exc}")
        return 2
    _log(f"◆ 解出 {info.frames} 帧 · {info.width}×{info.height} · {info.fps:.2f} fps")
    alphas, diags = matte_frames(frames, tolerance=args.tolerance, mode=args.matte)
    cut_dir = out / "cutouts"
    alpha_dir = out / "mattes"
    cut_dir.mkdir(exist_ok=True)
    alpha_dir.mkdir(exist_ok=True)
    previews = []
    for i, (frame, alpha) in enumerate(zip(frames, alphas)):
        rgb = frame[..., :3].astype(np.float32)
        a = np.clip(alpha, 0.0, 1.0)
        # Light edge decontamination against the estimated studio background.
        bg = np.asarray(diags[i].get("background_rgb", [240, 232, 222]), dtype=np.float32)
        un = np.where(a[..., None] > 1e-4, (rgb - (1 - a[..., None]) * bg) / np.maximum(a[..., None], 1e-4), rgb)
        un = np.clip(un, 0, 255)
        rgba = np.dstack([un.astype(np.uint8), (a * 255).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(cut_dir / f"frame_{i:03d}.png")
        Image.fromarray((a * 255).astype(np.uint8), "L").save(alpha_dir / f"alpha_{i:03d}.png")
        previews.append(Image.fromarray(rgba, "RGBA"))
    # A small dark contact sheet makes silhouette mistakes obvious.
    cols = min(len(previews), 8)
    if previews:
        cw, ch = previews[0].size
        rows = (len(previews) + cols - 1) // cols
        tile_h = 220
        tile_w = int(round(cw * tile_h / ch))
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), "#141827")
        for i, im in enumerate(previews):
            thumb = im.resize((tile_w, tile_h), Image.LANCZOS)
            sheet.paste(thumb, ((i % cols) * tile_w, (i // cols) * tile_h), thumb)
        sheet.save(out / "contact-sheet.png")
    summary = {
        "frames": int(info.frames), "width": info.width, "height": info.height, "fps": round(info.fps, 4),
        "matte": args.matte, "tolerance": args.tolerance,
        "foreground_ratio": [round(float(a.mean()), 4) for a in alphas],
        "first_diag": {k: v for k, v in diags[0].items()},
    }
    _write_json(out / "snap-report.json", summary)
    _log(f"◆ 已写出剪影：{cut_dir} · 蒙版：{alpha_dir} · 拼图：{out / 'contact-sheet.png'}")
    _log(f"→ 接着重建：holomend mend {out / 'cutouts'} --out {out / 'model'}")
    return 0


def _cmd_mend(args) -> int:
    t_start = time.time()
    inp = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.resolution < 24:
        _log("--resolution 至少 24。")
        return 2
    try:
        if inp.is_dir():
            frames = _load_frames_dir(inp)
            info = {"width": int(frames.shape[2]), "height": int(frames.shape[1]), "fps": float(len(frames)), "frames": int(len(frames))}
            alphas = [f[..., 3].astype(np.float32) / 255.0 for f in frames]
            diag = {"mode": "alpha-directory"}
            source_kind = "frame-directory"
        else:
            info0 = probe_video(inp)
            target_fps = args.fps
            if target_fps is None and info0.frames > args.max_frames:
                target_fps = max(0.5, info0.fps * args.max_frames / float(info0.frames))
            frames, info_obj = load_video(inp, fps=target_fps, max_frames=args.max_frames, max_edge=args.max_edge)
            info = {"width": info_obj.width, "height": info_obj.height, "fps": round(info_obj.fps, 4), "frames": info_obj.frames}
            alphas, _ = matte_frames(frames, tolerance=args.tolerance, mode=args.matte)
            diag = {"mode": args.matte, "tolerance": args.tolerance}
            source_kind = "video"
    except (VideoError, ValueError, OSError) as exc:
        _log(f"准备素材失败：{exc}")
        return 2
    n = len(alphas)
    if n < 6:
        _log(f"找到 {n} 帧，至少需要 6 帧不同角度才能围出形体。可提高 --max-frames 或 --fps。")
        return 2
    if n > 240:
        _log(f"帧数过多（{n}），请用 --max-frames 降到 240 以内。")
        return 2
    _log(f"◆ holomend · {source_kind} → {n} 帧 · {info['width']}×{info['height']} · 旋转方向 {args.direction:+d}")
    plan = plan_volume(alphas, resolution=args.resolution, threshold=args.threshold, direction=args.direction)
    _log(f"◆ 规划体素：{plan.shape[0]}×{plan.shape[1]}×{plan.shape[2]} · 单元 {plan.cell:.5f} · 锚点 u={plan.axis_x:.1f}")

    def progress(i, total, count):
        if i == 1 or i % 4 == 0 or i == total:
            print(f"\r  ◆ 剪影雕刻 {i:>3}/{total} · 体素 {count:>8,}", end="", flush=True)
    try:
        mesh, stats = reconstruct(plan, alphas, frames, threshold=args.threshold, direction=args.direction,
                                  smooth_iterations=args.smooth, progress=progress)
    except ValueError as exc:
        _log(f"\n重建失败：{exc}")
        return 3
    _log("\n◆ 表面成网：%s 个顶点 · %s 个三角面 · 破边 %d" % (f"{stats['vertices']:,}", f"{stats['triangles']:,}", stats["boundary_edges"]))
    _log(f"◆ 颜色回投完成：{stats['seconds_total']:.1f}s（雕刻 {stats['seconds_voxel']:.1f}s）")
    files = _save_model(mesh, out, "model", name=args.title_en or "holomend_spirit")
    outputs = {name: {"path": f"model.{name}", "bytes": size} for name, size in files.items()}
    if not args.no_viewer:
        viewer_path = out / "studio.html"
        generate_viewer(mesh, viewer_path, title=args.title, title_en=args.title_en or "HOLOMEND SPIRIT",
                        views=n, stats=stats, badge=args.badge)
        outputs["studio"] = {"path": "studio.html", "bytes": viewer_path.stat().st_size}
    report = {
        "tool": "holomend", "version": __version__, "command": "mend", "source_kind": source_kind,
        "input": str(inp), "matte": diag, "video": info,
        "parameters": {"resolution": args.resolution, "threshold": args.threshold, "direction": args.direction,
                       "smooth_iterations": args.smooth, "title": args.title, "title_en": args.title_en, "badge": args.badge},
        "turntable": plan.to_dict(), "mesh": stats, "outputs": outputs,
        "seconds_total": round(time.time() - t_start, 2),
        "notes": ["visual hull from silhouettes — occluded concavities are filled by the hull",
                  "colours are blended from original frames at facing vertices; this is not a learned generative model"],
    }
    _write_json(out / "report.json", report)
    _log(f"◆ 已装进 {out}")
    _log(f"  模型  model.glb · model.obj · model.ply")
    if not args.no_viewer:
        _log(f"  展台  studio.html  ← 双击，拖动它转圈圈")
    _log(f"  体检  report.json · 用时 {report['seconds_total']:.1f}s")
    return 0


def _cmd_repair(args) -> int:
    inp = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        mesh = load_mesh(inp)
    except (OSError, ValueError) as exc:
        _log(f"读取网格失败：{exc}")
        return 2
    _log(f"◆ 初诊：{mesh_report(mesh)}")
    repaired, report = repair_mesh(mesh, max_hole_edges=args.max_hole_edges)
    _save_model(repaired, out, "repaired", name=args.title_en or "mended_spirit")
    _write_json(out / "repair-report.json", {"tool": "holomend", "version": __version__, "input": str(inp), **report})
    _log(f"◆ 缝合 {report['holes_filled']} 处破洞 · 新增 {report['vertices_added']} 个补丁骨点 / {report['triangles_added']} 个面")
    _log(f"◆ 修补后：{report['after']}")
    _log(f"◆ 已写出 {out / 'repaired.glb'} · repaired.obj · repaired.ply · repair-report.json")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="holomend", description="把一小段环绕影像，缝成掌心大小的三维小精灵。",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="例子：\n  holomend snap docs/demo.mp4 --out frames\n  holomend mend docs/demo.mp4 --out docs\n  holomend repair broken.ply --out repaired")
    parser.add_argument("--version", action="version", version=f"holomend {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("snap", help="从视频抠出透明帧、剪影蒙版和联络表")
    s.add_argument("input", help="环绕视频（mp4/mov/gif/webm…）")
    s.add_argument("--out", default="frames", help="输出目录（默认 frames）")
    s.add_argument("--matte", choices=["key", "alpha", "rembg"], default="key", help="抠像模式；纯色背景用 key")
    s.add_argument("--tolerance", type=float, default=None, help="背景色差阈值；默认自动")
    s.add_argument("--fps", type=float, default=None, help="重采样帧率；默认原生帧率")
    s.add_argument("--max-frames", type=int, default=60, help="最多保留帧数（默认 60）")
    s.add_argument("--max-edge", type=int, default=640, help="输出长边上限（默认 640）")
    s.set_defaults(func=_cmd_snap)

    m = sub.add_parser("mend", help="剪影雕刻 → 曲面成网 → 颜色回投 → GLB/OBJ/PLY/离线展台")
    m.add_argument("input", help="环绕视频，或 snap/cutouts 这类 RGBA 帧目录")
    m.add_argument("--out", default="holomend-out", help="输出目录（默认 holomend-out）")
    m.add_argument("--resolution", type=int, default=160, help="长边体素数（默认 160；64 更快，192 更细）")
    m.add_argument("--threshold", type=float, default=0.5, help="剪影 alpha 阈值（默认 0.5）")
    m.add_argument("--direction", type=int, choices=[1, -1], default=1, help="主体旋转方向：+1 或 -1（默认 +1）")
    m.add_argument("--smooth", type=int, default=12, help="Taubin 平滑轮数（默认 12）")
    m.add_argument("--matte", choices=["key", "alpha", "rembg"], default="key", help="视频抠像模式（默认 key）")
    m.add_argument("--tolerance", type=float, default=None, help="背景色差阈值；默认自动")
    m.add_argument("--fps", type=float, default=None, help="重采样帧率；默认原生，过长时自动均匀采样")
    m.add_argument("--max-frames", type=int, default=60, help="最多使用的帧数（默认 60）")
    m.add_argument("--max-edge", type=int, default=640, help="解码长边上限（默认 640）")
    m.add_argument("--title", default="灯守", help="展台里的中文名字（默认 灯守）")
    m.add_argument("--title-en", default="LANTERN KEEPER", help="展台里的英文名字 / GLB 节点名")
    m.add_argument("--badge", default="RECONSTRUCTED", help="展台右上角的小徽标")
    m.add_argument("--no-viewer", action="store_true", help="只导出模型，不生成 studio.html")
    m.set_defaults(func=_cmd_mend)

    r = sub.add_parser("repair", help="给破损三角网格补洞（读取 OBJ / holomend PLY）")
    r.add_argument("input", help="破损网格 .obj 或 .ply")
    r.add_argument("--out", default="repaired", help="输出目录（默认 repaired）")
    r.add_argument("--max-hole-edges", type=int, default=0, help="只补边数不超过该值的洞；0 = 全部补")
    r.add_argument("--title-en", default="MENDED SPIRIT", help="GLB 节点名")
    r.set_defaults(func=_cmd_repair)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        _log("\n已停下。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
