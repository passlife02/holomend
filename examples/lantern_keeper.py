"""Build and render the original 'Lantern Keeper' turntable used by holomend's demo.

Run with Blender (tested on 5.3):
    blender -b --python examples/lantern_keeper.py -- --out frames_dir [--frames 24]

Every primitive and colour here is original to holomend.  The frames are RGBA;
examples/build_demo_video.py composites them onto oat paper and encodes demo.mp4.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import bpy
from mathutils import Euler


def srgb(hex_color: str):
    """sRGB hex -> linear RGBA for Blender's Principled BSDF."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return (*lin, 1.0)


def material(name, color, roughness=0.58, metallic=0.0, emission=0.0, coat=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    vals = {
        "Base Color": srgb(color), "Roughness": roughness, "Metallic": metallic,
        "Specular IOR Level": 0.42, "Coat Weight": coat,
        "Emission Color": srgb(color), "Emission Strength": emission,
    }
    for key, val in vals.items():
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = val
    return mat


def add_ellipsoid(root, name, loc, scale, color_mat, rot=(0.0, 0.0, 0.0), seg=40, rings=24):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=rings, radius=1.0, location=loc)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot), "XYZ")
    obj.data.materials.append(color_mat)
    bpy.ops.object.shade_smooth()
    obj.parent = root
    return obj


def add_torus(root, name, loc, major, minor, color_mat, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_torus_add(location=loc, major_radius=major, minor_radius=minor,
                                    major_segments=56, minor_segments=16)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot), "XYZ")
    obj.data.materials.append(color_mat)
    bpy.ops.object.shade_smooth()
    obj.parent = root
    return obj


def build_character():
    root = bpy.data.objects.new("LANTERN_KEEPER_ROOT", None)
    bpy.context.scene.collection.objects.link(root)

    skin = material("skin::warm peach", "#F4BE9B", 0.6)
    blush = material("skin::rose blush", "#E6818E", 0.7)
    hair = material("hair::plum ink", "#332B4C", 0.4, coat=0.05)
    hair_hi = material("hair::berry sheen", "#463763", 0.35)
    coat = material("coat::deep teal", "#167D82", 0.64)
    coat_hi = material("coat::sea glass", "#2BA7A0", 0.58)
    cream = material("trim::oat cream", "#FFF0D2", 0.68)
    coral = material("scarf::ember coral", "#EF6F53", 0.62)
    coral_dark = material("scarf::spiced coral", "#C94F45", 0.65)
    boot = material("boots::cocoa", "#6A4445", 0.52)
    sole = material("boots::cream sole", "#F4D6B8", 0.7)
    gold = material("lantern::honey gold", "#FFC65C", 0.5, coat=0.1)
    glow = material("lantern::warm glow", "#FFD877", 0.3, emission=1.25)
    eye = material("eyes::espresso", "#221B2D", 0.18, coat=0.3)
    white = material("eyes::spark", "#FFF8E8", 0.3, emission=0.2)
    pack = material("pack::marigold canvas", "#F0B75C", 0.72)
    strap = material("pack::caramel strap", "#B77443", 0.6)
    mint = material("mittens::frost mint", "#85CDB4", 0.72)

    # Head: face, back hair, fringe and two round buns (original chibi proportions).
    add_ellipsoid(root, "face", (0, -0.035, 0.565), (0.435, 0.39, 0.395), skin)
    add_ellipsoid(root, "hair-back", (0, 0.075, 0.645), (0.465, 0.405, 0.355), hair)
    add_ellipsoid(root, "fringe-main", (-0.07, -0.30, 0.765), (0.255, 0.135, 0.105), hair_hi, rot=(0, -15, 0))
    add_ellipsoid(root, "fringe-side", (0.22, -0.262, 0.735), (0.16, 0.12, 0.105), hair, rot=(0, 28, -10))
    add_ellipsoid(root, "bun-left", (-0.455, 0.012, 0.808), (0.175, 0.18, 0.175), hair_hi)
    add_ellipsoid(root, "bun-right", (0.455, 0.012, 0.808), (0.175, 0.18, 0.175), hair_hi)
    add_torus(root, "bun-tie-left", (-0.363, 0.006, 0.738), 0.082, 0.028, coral, rot=(8, 62, 0))
    add_torus(root, "bun-tie-right", (0.363, 0.006, 0.738), 0.082, 0.028, coral, rot=(8, -62, 0))

    # Face details sit just proud of the skin so they survive the silhouette-free colour bake.
    for sx, tag in ((-1, "left"), (1, "right")):
        add_ellipsoid(root, f"eye-{tag}", (sx * 0.158, -0.389, 0.558), (0.058, 0.034, 0.074), eye)
        add_ellipsoid(root, f"eye-spark-{tag}", (sx * 0.158 - 0.018, -0.417, 0.582), (0.018, 0.012, 0.022), white)
        add_ellipsoid(root, f"cheek-{tag}", (sx * 0.268, -0.345, 0.475), (0.064, 0.032, 0.041), blush)
        add_ellipsoid(root, f"brow-{tag}", (sx * 0.158, -0.377, 0.663), (0.062, 0.028, 0.018), hair, rot=(0, sx * -8, 0))
    add_ellipsoid(root, "button-nose", (0, -0.427, 0.497), (0.028, 0.025, 0.022), blush)
    add_ellipsoid(root, "smile", (0, -0.417, 0.455), (0.036, 0.014, 0.013), hair)

    # Bell coat: rounded upper body plus a flared skirt with a cream hem.
    add_ellipsoid(root, "coat-skirt", (0, 0.0, -0.215), (0.39, 0.325, 0.295), coat)
    add_ellipsoid(root, "coat-body", (0, -0.005, -0.02), (0.33, 0.285, 0.335), coat)
    add_torus(root, "coat-hem", (0, 0, -0.385), 0.285, 0.050, cream, rot=(0, 0, 0))
    add_ellipsoid(root, "coat-placket", (0.04, -0.266, -0.09), (0.045, 0.045, 0.235), coat_hi)
    for i, z in enumerate((0.075, -0.075, -0.225)):
        add_ellipsoid(root, f"button-{i}", (0.10 + i * 0.013, -0.302 + i * 0.009, z), (0.038, 0.025, 0.038), gold)

    # Scarf ring + a wind-swept tail trailing behind on the right.
    add_torus(root, "scarf-ring", (0, -0.008, 0.265), 0.292, 0.081, coral, rot=(4, 0, 0))
    add_ellipsoid(root, "scarf-knot", (0.13, -0.285, 0.195), (0.13, 0.095, 0.105), coral_dark)
    add_ellipsoid(root, "scarf-tail-a", (0.34, -0.19, 0.16), (0.215, 0.085, 0.078), coral, rot=(5, -22, -28))
    add_ellipsoid(root, "scarf-tail-b", (0.50, -0.03, 0.09), (0.185, 0.075, 0.070), coral_dark, rot=(8, -18, -44))
    add_ellipsoid(root, "scarf-fringe", (0.605, 0.085, 0.035), (0.065, 0.085, 0.075), cream, rot=(0, 0, -30))

    # Arms: right arm (screen left) holds a little lantern; left arm waves.
    add_ellipsoid(root, "sleeve-holding", (-0.355, -0.075, 0.05), (0.155, 0.155, 0.245), coat_hi, rot=(8, -46, 0))
    add_ellipsoid(root, "cuff-holding", (-0.495, -0.175, -0.09), (0.115, 0.12, 0.08), cream, rot=(8, -46, 0))
    add_ellipsoid(root, "mitten-holding", (-0.52, -0.201, -0.143), (0.099, 0.105, 0.097), mint)
    add_ellipsoid(root, "sleeve-waving", (0.365, -0.022, 0.075), (0.15, 0.15, 0.238), coat_hi, rot=(-4, 43, 0))
    add_ellipsoid(root, "cuff-waving", (0.545, -0.022, 0.158), (0.082, 0.115, 0.112), cream, rot=(0, 43, 0))
    add_ellipsoid(root, "mitten-waving", (0.61, -0.028, 0.225), (0.102, 0.108, 0.108), mint)

    # Lantern: ring handle passes through the mitten, glowing globe hangs below.
    add_torus(root, "lantern-handle", (-0.55, -0.215, -0.245), 0.09, 0.022, strap, rot=(90, 0, 0))
    add_ellipsoid(root, "lantern-top", (-0.55, -0.215, -0.317), (0.106, 0.092, 0.045), gold)
    add_ellipsoid(root, "lantern-lens", (-0.55, -0.215, -0.42), (0.122, 0.108, 0.135), glow)
    add_ellipsoid(root, "lantern-bottom", (-0.55, -0.215, -0.525), (0.095, 0.084, 0.038), gold)
    for i, sx in enumerate((-1, 1)):
        add_ellipsoid(root, f"lantern-rib-{i}", (-0.55 + sx * 0.102, -0.229, -0.42), (0.022, 0.027, 0.13), strap, rot=(0, sx * -10, 0))

    # Backpack on the back so the unseen hemisphere carries its own colour story.
    add_ellipsoid(root, "backpack", (0.0, 0.302, -0.02), (0.265, 0.175, 0.30), pack)
    add_ellipsoid(root, "backpack-pocket", (0.0, 0.418, -0.12), (0.165, 0.095, 0.125), strap)
    add_ellipsoid(root, "backpack-flap", (0.0, 0.38, 0.115), (0.225, 0.11, 0.085), gold)
    add_ellipsoid(root, "backpack-buckle", (0.0, 0.483, 0.07), (0.045, 0.022, 0.046), cream)
    for sx, tag in ((-1, "left"), (1, "right")):
        add_ellipsoid(root, f"backpack-strap-{tag}", (sx * 0.255, -0.055, 0.04), (0.048, 0.135, 0.245), strap, rot=(0, sx * 5, 0))
        add_ellipsoid(root, f"backpack-tail-{tag}", (sx * 0.19, 0.335, -0.21), (0.065, 0.07, 0.10), gold)

    # Short legs, rounded boots and cream soles.
    for sx, tag in ((-1, "left"), (1, "right")):
        add_ellipsoid(root, f"leg-{tag}", (sx * 0.155, 0.0, -0.49), (0.115, 0.115, 0.175), hair)
        add_ellipsoid(root, f"boot-{tag}", (sx * 0.165, -0.078, -0.665), (0.152, 0.225, 0.135), boot)
        add_ellipsoid(root, f"boot-toe-{tag}", (sx * 0.165, -0.225, -0.685), (0.142, 0.135, 0.11), coat_hi)
        add_ellipsoid(root, f"sole-{tag}", (sx * 0.165, -0.08, -0.77), (0.15, 0.226, 0.044), sole)
        add_ellipsoid(root, f"boot-lace-{tag}", (sx * 0.165, -0.215, -0.639), (0.068, 0.04, 0.032), coral)

    return root


def setup_scene(out_dir, width, height, samples):
    scene = bpy.context.scene
    # Clear default objects.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    root = build_character()
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = True
    scene.render.threads_mode = "AUTO"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.new("studio-ambient")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (1.0, 0.86, 0.75, 1.0)
    bg.inputs[1].default_value = 0.48
    scene.world = world

    bpy.ops.object.camera_add(location=(0, -8.0, 0.0), rotation=(math.radians(90), 0, 0))
    cam = bpy.context.object
    cam.name = "orthographic-front"
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2.85  # vertical span in world units
    cam.data.sensor_fit = "VERTICAL"
    scene.camera = cam

    def area(name, loc, energy, color, size, target=(0, 0, 0.05)):
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy
        data.color = color
        data.shape = "DISK"
        data.size = size
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        obj.location = loc
        direction = __import__("mathutils").Vector(target) - obj.location
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return obj

    area("key::warm window", (-3.6, -5.2, 4.0), 620, (1.0, 0.84, 0.72), 4.0)
    area("fill::cool bounce", (4.2, -3.8, 1.0), 330, (0.68, 0.86, 1.0), 3.6)
    area("rim::peach halo", (1.2, 4.2, 3.0), 560, (1.0, 0.72, 0.58), 3.2)
    os.makedirs(out_dir, exist_ok=True)
    return scene, root


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--samples", type=int, default=20)
    args = ap.parse_args(argv)
    scene, root = setup_scene(args.out, args.width, args.height, args.samples)
    for i in range(args.frames):
        theta = 2.0 * math.pi * i / args.frames
        root.rotation_euler = (0.0, 0.0, theta)
        scene.render.filepath = os.path.join(args.out, f"keeper_{i:03d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"HOLOMEND_RENDERED {i + 1}/{args.frames}", flush=True)


if __name__ == "__main__":
    main()
