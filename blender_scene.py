"""3D view of the DP scenarios in Blender, one Blender scene per scenario.

Run from the project folder:
    blender --python blender_scene.py
Overwrites dp_vessel.blend next to this file. Pick a scenario in the scene menu at the top
right in Blender, and press Space to play.

The detailed ship has the regulator on. The transparent red ship gets the same wind and waves
with the regulator off. The red outline on the water is the reference.
"""
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scenarios import DT, SCENARIOS, errors, simulate
from ship_model import Builder, material, outline, ship_mesh

FPS = 25


# ---------- Helpers ----------
def add(scene, name, data, parent=None, location=(0, 0, 0)):
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.parent = parent
    obj.location = location
    return obj


def mesh_from(name, verts, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    return mesh


def keys(block, path, values, index=0, constant=False):
    """One key per frame, starting at frame 1."""
    anim = block.animation_data or block.animation_data_create()
    if anim.action is None:
        anim.action = bpy.data.actions.new(block.name)
    curve = anim.action.fcurve_ensure_for_datablock(block, path, index=index)
    values = np.asarray(values, dtype=float)
    curve.keyframe_points.add(len(values))
    curve.keyframe_points.foreach_set("co", np.column_stack([np.arange(1, len(values) + 1), values]).ravel())
    for p in curve.keyframe_points:
        p.interpolation = "CONSTANT" if constant else "LINEAR"
    curve.update()


def key_pose(obj, pose):
    """pose: x, y, z, roll, pitch, yaw per frame."""
    for i in range(3):
        keys(obj, "location", pose[:, i], i)
        keys(obj, "rotation_euler", pose[:, 3 + i], i)


def key_hidden(obj, hidden):
    for path in ("hide_render", "hide_viewport"):
        keys(obj, path, hidden, constant=True)


def ride_waves(sc, t, pose):
    """Add heave, roll and pitch by fitting a plane to the waves under the hull.

    Visual only: the vessel model has no heave, roll or pitch.
    """
    out = np.zeros((len(t), 6))
    out[:, 0:2], out[:, 5] = pose[:, :2], pose[:, 2]
    if sc.waves:
        lx, ly = (g.ravel() for g in np.meshgrid(np.linspace(-9, 9, 9), np.linspace(-2.5, 2.5, 3)))
        fit = np.linalg.pinv(np.column_stack([np.ones_like(lx), lx, ly]))
        for i, (x, y, psi) in enumerate(pose):
            c, s = np.cos(psi), np.sin(psi)
            z, slope_x, slope_y = fit @ sc.waves.elevation(t[i], x + lx * c - ly * s, y + lx * s + ly * c)
            out[i, 2:5] = z, np.arctan(slope_y), -np.arctan(slope_x)
    return out


# ---------- Shared parts ----------
class Parts:
    def __init__(self):
        self.ship = ship_mesh()
        ghost_mat = material("Regulator off", (0.9, 0.08, 0.05), 0.6, emission=0.25, alpha=0.3)
        ghost_mat.surface_render_method = "BLENDED"
        ghost_mat.use_transparency_overlap = False
        self.ghost = self.ship.copy()
        self.ghost.name = "Ship without regulator"
        for i in range(len(self.ghost.materials)):
            self.ghost.materials[i] = ghost_mat

        self.red = material("Reference", (1, 0.05, 0.03), emission=1)
        self.wind = material("Wind", (0.1, 0.85, 0.3), emission=0.8)
        self.force = material("Regulator force", (1, 0.6, 0.02), emission=1)
        # Panel: emission only, so it looks the same in all light
        self.hud = {name: material("Panel " + name, (0, 0, 0), 1, emission=1) for name in
                    ("on", "off", "text", "grid", "back")}
        for name, color in (("on", (1, 0.6, 0.02)), ("off", (1, 0.08, 0.05)), ("text", (0.9, 0.9, 0.9)),
                            ("grid", (0.12, 0.16, 0.2)), ("back", (0.008, 0.014, 0.022))):
            bsdf = next(n for n in self.hud[name].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            bsdf.inputs["Emission Color"].default_value = (*color, 1)
            bsdf.inputs["Specular IOR Level"].default_value = 0

        pts = outline()
        n = len(pts)
        self.outline = mesh_from("Reference outline", [(x, y, z) for z in (-0.5, 0.3) for x, y in pts],
                                 [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], self.red)
        self.sea_mat = self.sea_material()

    def arrow(self, name, mat):
        """Unit arrow along +x."""
        b = Builder()
        b.rod((0, 0, 0), (0.7, 0, 0), 0.05, "White", segments=20)
        b.rod((0.7, 0, 0), (1, 0, 0), 0.13, "White", 0, 28)
        for f in b.bm.faces:
            f.material_index = 0
        mesh = bpy.data.meshes.new(name)
        b.bm.to_mesh(mesh)
        b.bm.free()
        mesh.materials.append(mat)
        return mesh

    @staticmethod
    def sea_material():
        mat = material("Sea", (0.008, 0.055, 0.085), 0.12)
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        coord, noise, bump = (nodes.new("ShaderNode" + n) for n in ("TexCoord", "TexNoise", "Bump"))
        noise.inputs["Scale"].default_value = 0.6
        noise.inputs["Detail"].default_value = 6
        bump.inputs["Strength"].default_value = 0.35
        bump.inputs["Distance"].default_value = 0.5
        bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        links.new(coord.outputs["Object"], noise.inputs["Vector"])
        links.new(noise.outputs[0], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        return mat


# ---------- One scene per scenario ----------
def build_sea(scene, sc, parts, t):
    # Fine grid near the ship, coarse towards the horizon
    s = np.linspace(-1, 1, 181)
    axis = 90 * s + 910 * s**7
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    n = len(axis)
    idx = np.arange(n * n).reshape(n, n)
    faces = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    base = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)])
    mesh = mesh_from("Sea", base, faces.tolist(), parts.sea_mat)
    mesh.shade_smooth()
    obj = add(scene, "Sea", mesh)
    if not sc.waves:
        return
    # a cos(kx - wt) = cos(wt) * a cos(kx) + sin(wt) * a sin(kx): two shape keys per wave
    fade = np.clip((260 - np.hypot(base[:, 0], base[:, 1])) / 130, 0, 1)
    obj.shape_key_add(name="Calm")
    w = sc.waves
    still = w.phase(0, base[:, 0], base[:, 1])
    for i in range(len(w.a)):
        for f, name in ((np.cos, "cos"), (np.sin, "sin")):
            shape = base.copy()
            shape[:, 2] = w.a[i] * f(still[:, i]) * fade
            key = obj.shape_key_add(name=f"Wave {i + 1} {name}")
            key.slider_min = -1
            key.data.foreach_set("co", shape.ravel())
            keys(mesh.shape_keys, f'key_blocks["{key.name}"].value', f(w.w[i] * t))


def build_panel(scene, sc, parts, camera, runs, frames):
    """Graphs of the errors, fixed to the camera."""
    root = add(scene, "Panel", None, camera, (0, 0, -10))
    root.empty_display_size = 0.01

    def rect(name, x0, y0, x1, y1, z, mat):
        obj = add(scene, name, mesh_from(name, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)],
                                         [(0, 1, 2, 3)], parts.hud[mat]), root)
        obj.visible_shadow = False
        return obj

    def text(body, x, y, size, mat="text", align="LEFT"):
        curve = bpy.data.curves.new("Text", "FONT")
        curve.body, curve.size, curve.align_x = body, size, align
        curve.materials.append(parts.hud[mat])
        add(scene, "Text " + body, curve, root, (x, y, 0.03)).visible_shadow = False

    rect("Back title", -4.62, 1.79, -4.4 + 0.076 * max(len(sc.title), 29), 2.56, 0, "back")
    rect("Back legend", 2.3, 2.07 if sc.wind else 2.26, 4.62, 2.53, 0, "back")
    text(sc.title, -4.5, 2.3, 0.18)
    text("Solid ship: regulator on (PID)", -4.5, 2.05, 0.13, "on")
    text("Transparent ship: regulator off", -4.5, 1.86, 0.13, "off")
    text("Yellow arrow: force from the regulator", 4.5, 2.33, 0.13, "on", "RIGHT")
    if sc.wind:
        text(f"Green arrow: wind ({sc.wind.force} N)", 4.5, 2.14, 0.13, "text", "RIGHT")

    t, on, off, ref = runs
    width, height, y0 = 3.7, 0.72, -2.38
    for x0, title, k, low in ((-4.15, "Position error [m]", 0, 5), (0.65, "Heading error [deg]", 1, 10)):
        e_on, e_off = errors(on, ref)[k], errors(off, ref)[k]
        # Scale to the regulated ship; the other one may leave the graph
        top = 5 * math.ceil(max(low, 1.1 * e_on.max()) / 5)
        rect("Back", x0 - 0.4, y0 - 0.24, x0 + width + 0.15, y0 + height + 0.26, 0, "back")
        text(title, x0, y0 + height + 0.08, 0.13)
        for f in (0, 0.5, 1):
            rect("Grid", x0, y0 + f * height - 0.004, x0 + width, y0 + f * height + 0.004, 0.005, "grid")
            text(f"{f * top:g}", x0 - 0.07, y0 + f * height - 0.035, 0.1, align="RIGHT")
        for f in (0, 0.5, 1):
            text(f"{f * sc.t_end:g} s", x0 + f * width, y0 - 0.15, 0.1, align="CENTER")
        for e, mat, z in ((e_off, "off", 0.01), (e_on, "on", 0.015)):
            step = 5
            p = np.column_stack([x0 + width * t[::step] / sc.t_end, y0 + height * np.minimum(e[::step] / top, 1.0)])
            d = np.gradient(p, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            side = 0.012 * np.column_stack([-d[:, 1], d[:, 0]])
            verts = [(*v, z) for v in np.vstack([p + side, p - side])]
            n = len(p)
            curve = add(scene, "Curve " + mat, mesh_from("Curve", verts, [(i, i + n, i + n + 1, i + 1) for i in range(n - 1)],
                                                         parts.hud[mat]), root)
            curve.visible_shadow = False
        cursor = rect("Time cursor", x0 - 0.008, y0, x0 + 0.008, y0 + height, 0.02, "text")
        keys(cursor, "location", width * t[frames] / sc.t_end, 0)


def build_scene(scene, sc, parts):
    t, on, ref, force = simulate(sc, True)
    _, off, _, _ = simulate(sc, False)
    last = round(sc.t_end * FPS / sc.speedup)
    frames = np.minimum(np.round(np.arange(last + 1) * sc.speedup / FPS / DT).astype(int), len(t) - 1)
    ft = t[frames]

    scene.render.engine = "BLENDER_EEVEE"
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 1, last + 1
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720

    # Ships and reference
    ship = add(scene, "Vessel", parts.ship)
    key_pose(ship, ride_waves(sc, ft, on[frames]))
    ghost = add(scene, "Vessel without regulator", parts.ghost)
    ghost.visible_shadow = False
    key_pose(ghost, ride_waves(sc, ft, off[frames]))
    gap = on[frames] - off[frames]
    key_hidden(ghost, (np.hypot(gap[:, 0], gap[:, 1]) < 0.5) & (np.abs(gap[:, 2]) < math.radians(3)))
    marker = add(scene, "Reference outline", parts.outline)
    marker.visible_shadow = False
    key_pose(marker, ride_waves(sc, ft, ref[frames]))

    # Regulator force above the ship: length follows the force
    F = force[frames]
    size = np.hypot(F[:, 0], F[:, 1])
    arrow = add(scene, "Regulator force", parts.arrow("Force arrow", parts.force))
    arrow.visible_shadow = False
    key_pose(arrow, np.column_stack([on[frames, :2], np.full(len(F), 11.0), np.zeros((len(F), 2)),
                                     np.arctan2(F[:, 1], F[:, 0])]))
    for i in range(3):
        keys(arrow, "scale", np.clip(size / 600, 0.01, 10), i)

    if sc.wind:
        arrow = add(scene, "Wind arrow", parts.arrow("Wind arrow", parts.wind), location=(-15, 0, 4))
        arrow.rotation_euler.z = sc.wind.direction
        arrow.scale = (sc.wind.force / 500,) * 3
        key_hidden(arrow, ft < sc.wind.start)
        scene.timeline_markers.new("Wind on", frame=1 + round(sc.wind.start * FPS / sc.speedup))
    for time, *_ in sc.references[1:]:
        scene.timeline_markers.new("New reference", frame=1 + round(time * FPS / sc.speedup))

    build_sea(scene, sc, parts, ft)

    # Light, sky and camera
    storm = sc.waves is not None and sc.wind is not None
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 1.8 if storm else 3.5
    sun.angle = math.radians(12 if storm else 1)
    add(scene, "Sun", sun).rotation_euler = (math.radians(50), 0, math.radians(-35))
    world = bpy.data.worlds.new("Sky " + sc.name)
    world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value = (0.32, 0.38, 0.44, 1) if storm else (0.42, 0.62, 0.85, 1)
    background.inputs[1].default_value = 0.7 if storm else 0.85
    scene.world = world

    centre = np.mean([r[1:3] for r in sc.references] + [(0, 0)], axis=0)
    target = add(scene, "Camera target", None, location=(centre[0], centre[1], 1.0))
    lens = bpy.data.cameras.new("Camera")
    lens.lens, lens.clip_end = 38, 3000
    camera = add(scene, "Camera", lens, location=(centre[0] + 15.5, centre[1] - 41, 19))
    track = camera.constraints.new("TRACK_TO")
    track.target, track.track_axis, track.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = camera

    build_panel(scene, sc, parts, camera, (t, on, off, ref), frames)


def main():
    old = list(bpy.data.scenes)
    parts = Parts()
    scenes = []
    for sc in SCENARIOS:
        scene = bpy.data.scenes.new(sc.name)
        build_scene(scene, sc, parts)
        scenes.append(scene)
        print("Built", sc.name, flush=True)
    for window in bpy.context.window_manager.windows:
        window.scene = scenes[0]
    for scene in old:
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.scenes.remove(scene)
    for scene in scenes:
        scene.frame_set(1)
    # Open in camera view with materials showing
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces[0]
                space.region_3d.view_perspective = "CAMERA"
                space.shading.type = "MATERIAL"
                space.overlay.show_overlays = False
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "dp_vessel.blend"))


main()
