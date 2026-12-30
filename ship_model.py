"""Detailed 20 m supply vessel as one Blender mesh. Bow along +x, waterline at z = 0."""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

# name: (color, roughness, metallic, emission)
PAINT = {
    "Hull blue": ((0.015, 0.07, 0.22), 0.3, 0, 0),
    "Antifouling": ((0.32, 0.03, 0.02), 0.6, 0, 0),
    "White": ((0.82, 0.82, 0.79), 0.4, 0, 0),
    "Deck green": ((0.04, 0.16, 0.10), 0.8, 0, 0),
    "Wood": ((0.28, 0.16, 0.08), 0.8, 0, 0),
    "Glass": ((0.01, 0.025, 0.035), 0.05, 0, 0),
    "Orange": ((0.85, 0.17, 0.02), 0.4, 0, 0),
    "Steel": ((0.42, 0.44, 0.47), 0.35, 0.7, 0),
    "Rubber": ((0.015, 0.015, 0.015), 0.85, 0, 0),
    "Container blue": ((0.04, 0.2, 0.42), 0.5, 0, 0),
    "Yellow": ((0.9, 0.55, 0.02), 0.45, 0, 0),
    "Bronze": ((0.55, 0.32, 0.1), 0.3, 0.9, 0),
    "Red light": ((1, 0.02, 0.02), 0.4, 0, 6),
    "Green light": ((0.02, 1, 0.1), 0.4, 0, 6),
    "White light": ((1, 0.95, 0.8), 0.4, 0, 6),
}
SLOT = {name: i for i, name in enumerate(PAINT)}


def material(name, color, roughness=0.5, metallic=0.0, emission=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, alpha)
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Emission Color"].default_value = (*color, 1)
    bsdf.inputs["Emission Strength"].default_value = emission
    bsdf.inputs["Alpha"].default_value = alpha
    return mat


class Builder:
    """Collects simple shapes in one mesh."""

    def __init__(self):
        self.bm = bmesh.new()

    def paint(self, verts, mat):
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = SLOT[mat]

    def box(self, center, size, mat, bevel=0.0, rot=None):
        m = Matrix.Translation(center) @ (rot or Matrix()) @ Matrix.Diagonal((*size, 1))
        verts = bmesh.ops.create_cube(self.bm, size=1, matrix=m)["verts"]
        self.paint(verts, mat)
        if bevel:
            edges = list({e for v in verts for e in v.link_edges})
            bmesh.ops.bevel(self.bm, geom=edges, offset=bevel, segments=2, profile=0.5,
                            affect="EDGES", material=-1)

    def rod(self, a, b, r, mat, r2=None, segments=10):
        a, b = Vector(a), Vector(b)
        m = Matrix.Translation((a + b) / 2) @ (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4()
        verts = bmesh.ops.create_cone(
            self.bm, cap_ends=True, segments=segments, radius1=r, radius2=r if r2 is None else r2,
            depth=(b - a).length, matrix=m)["verts"]
        self.paint(verts, mat)

    def path(self, points, r, mat, segments=8):
        for a, b in zip(points, points[1:]):
            self.rod(a, b, r, mat, segments=segments)

    def ball(self, center, r, mat, scale=(1, 1, 1)):
        m = Matrix.Translation(center) @ Matrix.Diagonal((*scale, 1))
        verts = bmesh.ops.create_uvsphere(self.bm, u_segments=20, v_segments=12, radius=r, matrix=m)["verts"]
        self.paint(verts, mat)

    def ring(self, center, normal, r, tube, mat, n=16):
        q = Vector(normal).to_track_quat("Z", "Y")
        pts = [Vector(center) + q @ Vector((r * math.cos(i * math.tau / n), r * math.sin(i * math.tau / n), 0))
               for i in range(n + 1)]
        self.path(pts, tube, mat, 6)

    def taper(self, z0, z1, low, high, mat):
        """Box with different bottom and top: low/high = (x_aft, x_fwd, half width)."""
        v = [self.bm.verts.new((x, y, z)) for z, (xa, xf, w) in ((z0, low), (z1, high))
             for x, y in ((xa, -w), (xf, -w), (xf, w), (xa, w))]
        for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.bm.faces.new([v[i] for i in f])
        self.paint(v, mat)

    def text(self, body, matrix, size, mat):
        curve = bpy.data.curves.new("tmp", "FONT")
        curve.body, curve.size, curve.extrude = body, size, 0.015
        curve.align_x = "CENTER"
        obj = bpy.data.objects.new("tmp", curve)
        mesh = bpy.data.meshes.new_from_object(obj)
        mesh.transform(matrix)
        for p in mesh.polygons:
            p.material_index = SLOT[mat]
        self.bm.from_mesh(mesh)
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        bpy.data.curves.remove(curve)

    def railing(self, points, mat="White", height=0.95, spacing=0.9):
        up = Vector((0, 0, height))
        pts = [Vector(p) for p in points]
        for h, r in ((1.0, 0.03), (0.66, 0.018), (0.33, 0.018)):
            self.path([p + up * h for p in pts], r, mat, 6)
        for a, b in zip(pts, pts[1:]):
            n = max(1, round((b - a).length / spacing))
            for i in range(n + 1):
                p = a.lerp(b, i / n)
                self.rod(p, p + up, 0.022, mat, segments=6)


# ---------- Hull lines ----------
WL = 0.1  # top of the red paint
# Denser towards the bow, where the shape changes quickly
XS = np.concatenate([np.linspace(-10, 3, 45)[:-1], 3 + 6.5 * np.sin(np.linspace(0, np.pi / 2, 46))])


def _fair(x, xs, zs):
    """Smooth curve through a few control values."""
    grid = np.linspace(-14, 14, 561)
    y = np.interp(grid, xs, zs)
    for _ in range(3):
        y = np.convolve(np.pad(y, 12, mode="edge"), np.ones(25) / 25, "valid")
    return float(np.interp(x, grid, y))


def section(x):
    """Hull shape at station x."""
    bow_deck, bow_wl = np.clip((x - 1.5) / 8, 0, 1), np.clip((x + 0.5) / 10, 0, 1)
    aft = np.clip((-x - 5) / 5, 0, 1)
    corner = 0.3 * np.clip((-x - 9.3) / 0.7, 0, 1) ** 2  # rounded towards the transom
    deck = max(0.03, 3.0 * (1 - bow_deck**2.6) ** 0.62 - corner)
    wl = max(0.02, 2.95 * (1 - bow_wl**2.1) ** 1.05 - 0.2 * aft**2 - corner)
    return dict(
        deck=deck, wl=min(wl, deck),
        keel=-1.5 + 1.2 * aft**1.6 + 0.35 * np.clip((x - 7) / 2.5, 0, 1) ** 2,
        # Full, box-like sections amidships and V-shaped sections forward
        full=_fair(x, [-10, -6, -2, 3, 7, 9.5], [2.8, 3.5, 5.0, 4.5, 2.2, 1.7]),
        dz=_fair(x, [0, 2.5, 5, 7, 8.6, 9.5], [1.35, 1.5, 1.85, 2.15, 2.4, 2.55]),
        bulwark=_fair(x, [0.8, 2.8, 5, 7, 9.5], [0.12, 0.5, 0.72, 0.9, 1.0]))


def half_breadth(sec, z):
    if z < WL:
        depth = min(1, (WL - z) / (WL - sec["keel"]))
        return sec["wl"] * (1 - depth ** sec["full"]) ** (1 / sec["full"])
    return sec["wl"] + (sec["deck"] - sec["wl"]) * ((z - WL) / (sec["dz"] - WL)) ** 1.8


def stem_rake(x, z):
    """Moves the bow forward with height: raked stem above water, slight cut-back below."""
    return max(0, (x - 4.5) / 5) ** 2.5 * (0.38 * z + 0.05 * z * abs(z) if z > 0 else 0.15 * z)


def deck_edge(x, inset=0.0, above=0.0):
    """Point on the -y deck edge."""
    sec = section(x)
    return x + stem_rake(x, sec["dz"]), -(sec["deck"] - inset), sec["dz"] + above


def hull_point(x, z, s, out=0.0):
    """Point on the hull side (s = -1 or 1), moved out along the normal."""
    return hull_frame(x, z, s, out).to_translation()


def hull_frame(x, z, s, out=0.0):
    """Frame on the hull side: local X reads left to right from outside, local Z points out."""
    def p(x, z):
        return Vector((x + stem_rake(x, z), s * half_breadth(section(x), z), z))
    along = (p(x + 0.02, z) - p(x - 0.02, z)).normalized()
    up = (p(x, z + 0.02) - p(x, z - 0.02)).normalized()
    right = -s * along
    normal = right.cross(up).normalized()
    m = Matrix((right, normal.cross(right), normal)).transposed().to_4x4()
    return Matrix.Translation(p(x, z) + normal * out) @ m


def build_hull(b):
    rows = []
    for x in XS:
        sec = section(x)
        dz, h = sec["dz"], WL - sec["keel"]
        pts = []
        for a in np.linspace(np.pi / 2, 0, 13):  # keel to waterline, rounded bilge
            pts.append((sec["wl"] * max(0, np.cos(a)) ** (2 / sec["full"]) if a < 1.57 else 0,
                        WL - h * np.sin(a) ** (2 / sec["full"])))
        for z in (0.24, *np.linspace(0.24, dz, 8)[1:], dz + sec["bulwark"] / 2, dz + sec["bulwark"]):
            pts.append((half_breadth(sec, z), z))
        rows.append([[b.bm.verts.new((x + stem_rake(x, z), s * y, z)) for y, z in pts] for s in (-1, 1)])
    deck_row = 12 + 1 + 7
    paint = ["Antifouling"] * 12 + ["White"] + ["Hull blue"] * 9

    def face(verts, mat):
        b.bm.faces.new(verts).material_index = SLOT[mat]

    for r0, r1 in zip(rows, rows[1:]):
        for side in (0, 1):
            for k, mat in enumerate(paint):
                quad = [r0[side][k], r1[side][k], r1[side][k + 1], r0[side][k + 1]]
                face(quad if side == 0 else quad[::-1], mat)
        face([r0[0][deck_row], r1[0][deck_row], r1[1][deck_row], r0[1][deck_row]], "Deck green")
    for row, flip in ((rows[0], False), (rows[-1], True)):
        for k, mat in enumerate(paint):
            quad = [row[0][k], row[0][k + 1], row[1][k + 1], row[1][k]]
            face(quad[::-1] if flip else quad, mat)
    bmesh.ops.remove_doubles(b.bm, verts=[v for r in rows for s in r for v in s], dist=1e-4)

    # Bulb, centre skeg
    b.ball((9.0, 0, -0.78), 0.42, "Antifouling", (2.6, 0.85, 1.0))
    b.box((-6.6, 0, -1.15), (3.4, 0.14, 0.75), "Antifouling", 0.04)

    for s in (-1, 1):
        # Bulwark cap rail, and frames on the inside of the bow bulwark
        cap = []
        for x in XS:
            sec = section(x)
            z = sec["dz"] + sec["bulwark"]
            cap.append(hull_point(x, z, s) if x < 9.45 else Vector((x + stem_rake(x, z), 0, z)))
        b.path(cap, 0.055, "White")
        for x in np.arange(2.6, 9.0, 0.55):
            sec = section(x)
            dz, top = sec["dz"], sec["dz"] + sec["bulwark"]
            b.path([hull_point(x, dz + 0.02, s, -0.3), hull_point(x, top - 0.05, s, -0.05)], 0.03, "Hull blue", 6)
        # Two rubbing strakes with ribs between
        xs = [x for x in XS if x < 8.2]
        for drop in (0.2, 0.62):
            b.path([hull_point(x, section(x)["dz"] - drop, s, 0.02) for x in xs], 0.075, "Rubber")
        for x in np.arange(-9.4, 7.8, 0.9):
            dz = section(x)["dz"]
            b.rod(hull_point(x, dz - 0.2, s, 0.02), hull_point(x, dz - 0.62, s, 0.02), 0.045, "Rubber", segments=8)
        # Tyre fenders hanging outside the strakes
        for x in (-7.7, -5.0, -2.3, 0.4):
            c = hull_frame(x, 0.72, s, 0.19)
            b.ring(c.to_translation(), c.to_3x3().col[2], 0.27, 0.1, "Rubber")
            b.rod(c.to_translation() + Vector((0, 0, 0.27)), hull_point(x, 1.42, s, 0.05), 0.02, "Steel", segments=6)
        # Freeing ports in the bulwark
        for x in (2.8, 3.8, 4.8):
            b.box((0, 0, 0), (0.5, 0.14, 0.03), "Rubber", rot=hull_frame(x, section(x)["dz"] + 0.14, s))
        # Hawse pipe and anchor
        m = hull_frame(8.35, 1.72, s, 0.02)
        b.ring(m.to_translation(), m.to_3x3().col[2], 0.2, 0.06, "Steel")
        b.rod(m @ Vector((0, 0, -0.03)), m @ Vector((0, 0, 0.02)), 0.19, "Rubber", segments=18)
        b.rod(m @ Vector((0, 0, 0.09)), m @ Vector((0, -0.5, 0.09)), 0.05, "Steel")
        b.path([m @ Vector(p) for p in ((-0.27, -0.28, 0.1), (-0.17, -0.47, 0.1), (0, -0.54, 0.1),
                                        (0.17, -0.47, 0.1), (0.27, -0.28, 0.1))], 0.05, "Steel")
        # Name, draught marks, load line and bow thruster mark
        b.text("DP-1", hull_frame(6.3, section(6.3)["dz"] + 0.06, s, 0.015), 0.6, "White")
        for x in (-9.2, 7.9):
            for i, mark in enumerate(("16", "18", "20", "22") if x > 0 else ("16",)):
                b.text(mark, hull_frame(x, 0.3 + 0.2 * i, s, 0.012), 0.14, "White")
        m = hull_frame(-1.0, 0.45, s, 0.015)
        b.ring(m.to_translation(), m.to_3x3().col[2], 0.13, 0.014, "White", 24)
        b.box((0, 0, 0), (0.42, 0.028, 0.02), "White", rot=m)
        m = hull_frame(6.9, 0.62, s, 0.015)
        b.ring(m.to_translation(), m.to_3x3().col[2], 0.17, 0.016, "White", 24)
        for turn in (math.pi / 4, -math.pi / 4):
            b.box((0, 0, 0), (0.32, 0.03, 0.02), "White", rot=m @ Matrix.Rotation(turn, 4, "Z"))
        # Bow thruster tunnel and bilge keel (under water)
        m = hull_frame(6.9, -0.75, s, 0.01)
        b.ring(m.to_translation(), m.to_3x3().col[2], 0.3, 0.04, "Steel", 24)
        b.rod(m @ Vector((0, 0, -0.05)), m @ Vector((0, 0, 0.01)), 0.29, "Rubber", segments=24)
        for x in np.arange(-3.5, 2.5, 0.5):
            b.rod(hull_point(x, -1.2, s, 0.1), hull_point(x + 0.5, -1.2, s, 0.1), 0.05, "Antifouling")
        # Propeller in nozzle, shaft and rudder
        hub = Vector((-9.0, s * 1.25, -1.05))
        b.rod((-6.8, s * 1.25, -1.05), hub, 0.08, "Steel")
        b.ball(hub, 0.13, "Bronze", (1.5, 1, 1))
        for i in range(4):
            turn = Matrix.Rotation(i * math.pi / 2, 4, "X")
            b.box(hub + turn @ Vector((0, 0, 0.24)), (0.05, 0.22, 0.4), "Bronze",
                  rot=turn @ Matrix.Rotation(0.5, 4, "Z"))
        for dx in (-0.12, 0, 0.12):
            b.ring(hub + Vector((dx, 0, 0)), (1, 0, 0), 0.5, 0.07, "Antifouling", 28)
        b.box((-9.6, s * 1.25, -0.9), (0.45, 0.08, 1.0), "Antifouling", 0.02)
    # Name on the transom
    b.text("DP-1", Matrix.Translation((-10.02, 0, 0.55)) @ Matrix(((0, 0, -1, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))),
           0.5, "White")


def weather(mat):
    """Plate seams and slightly worn paint, so the hull does not look like plastic."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    base = bsdf.inputs["Base Color"].default_value[:]
    coord = nodes.new("ShaderNodeTexCoord")
    split, side = nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeCombineXYZ")
    links.new(coord.outputs["Object"], split.inputs[0])
    links.new(split.outputs["X"], side.inputs["X"])
    links.new(split.outputs["Z"], side.inputs["Y"])
    # Vertical streaks
    stretch = nodes.new("ShaderNodeMapping")
    stretch.inputs["Scale"].default_value = (2.5, 0.6, 1)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 1.0, 8
    links.new(side.outputs[0], stretch.inputs["Vector"])
    links.new(stretch.outputs[0], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.35, 0.72
    ramp.color_ramp.elements[0].color = base
    ramp.color_ramp.elements[1].color = [0.87 * c + 0.13 * g for c, g in zip(base, (0.22, 0.19, 0.16, 1))]
    links.new(noise.outputs[0], ramp.inputs[0])
    links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    plates = nodes.new("ShaderNodeTexBrick")
    for name, value in (("Scale", 1), ("Mortar Size", 0.012), ("Mortar Smooth", 1), ("Brick Width", 2.1), ("Row Height", 0.55)):
        plates.inputs[name].default_value = value
    links.new(side.outputs[0], plates.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.35, 0.02
    links.new(plates.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def build_superstructure(b):
    # Main deckhouse, accommodation deck and wheelhouse
    b.box((3.25, 0, 2.55), (3.5, 4.3, 2.3), "White", 0.08)
    b.box((5.25, 0, 2.8), (2.5, 4.3, 1.8), "White", 0.08)  # higher, follows the deck
    b.box((4.0, 0, 3.74), (5.3, 4.7, 0.1), "Steel")
    b.box((4.3, 0, 4.55), (3.8, 3.7, 1.55), "White", 0.08)
    b.box((4.4, 0, 5.36), (4.3, 5.4, 0.1), "Steel")
    b.taper(5.41, 6.05, (2.9, 6.05, 1.75), (2.9, 6.1, 1.78), "White")
    b.taper(6.05, 6.85, (2.9, 6.1, 1.78), (2.8, 6.4, 1.92), "Glass")
    b.box((4.55, 0, 6.95), (4.1, 4.3, 0.2), "White", 0.06)
    # Window frames in the wheelhouse
    for s in (-1, 1):
        for i in range(7):
            f = i / 6
            b.rod((2.9 + 3.2 * f, s * 1.79, 6.05), (2.8 + 3.6 * f, s * 1.93, 6.85), 0.045, "White", segments=6)
    for x0, x1 in ((6.11, 6.41), (2.89, 2.79)):
        for i in range(6):
            y = -1 + 2 * i / 5
            b.rod((x0, 1.78 * y, 6.05), (x1, 1.92 * y, 6.85), 0.045, "White", segments=6)

    for s in (-1, 1):
        # Portholes with frames, doors
        for x in (2.9, 3.9, 4.9, 5.9):
            b.rod((x, s * 2.13, 2.95), (x, s * 2.17, 2.95), 0.2, "Glass", segments=20)
            b.ring((x, s * 2.17, 2.95), (0, 1, 0), 0.21, 0.03, "Steel")
        for x in (3.3, 4.3, 5.3):
            b.box((x, s * 1.86, 4.7), (0.6, 0.04, 0.5), "Glass")
            b.box((x, s * 1.85, 4.7), (0.7, 0.04, 0.6), "Steel")
        b.box((2.0, s * 2.16, 2.35), (0.6, 0.05, 1.5), "Steel", 0.02)
        b.ball((2.2, s * 2.2, 2.35), 0.04, "Yellow")
        # Railings on the two upper decks
        b.railing([(1.45, s * 2.25, 3.79), (6.55, s * 2.25, 3.79)])
        b.railing([(2.4, s * 2.6, 5.41), (6.4, s * 2.6, 5.41), (6.4, s * 1.95, 5.41)])
        # Lifeboat with davits
        b.ball((3.6, s * 2.75, 4.35), 0.42, "Orange", (2.3, 0.95, 0.9))
        b.box((3.6, s * 2.75, 4.62), (1.0, 0.55, 0.3), "Orange", 0.08)
        for x in (2.9, 4.3):
            b.path([(x, s * 2.15, 3.8), (x, s * 2.15, 4.95), (x, s * 2.75, 5.1), (x, s * 2.75, 4.7)], 0.045, "White")
        # Life raft canisters, life rings
        b.rod((5.5, s * 2.05, 4.05), (6.2, s * 2.05, 4.05), 0.2, "White", segments=16)
        b.ring((1.47, s * 1.2, 2.9), (1, 0, 0), 0.22, 0.06, "Orange")
        # Funnels
        b.box((2.1, s * 1.35, 4.7), (0.75, 0.75, 1.9), "Orange", 0.08)
        b.box((2.1, s * 1.35, 5.35), (0.78, 0.78, 0.25), "White")
        b.box((2.1, s * 1.35, 5.7), (0.7, 0.7, 0.15), "Rubber")
        for dy in (-0.15, 0.15):
            b.path([(2.1, s * 1.35 + dy, 5.7), (2.05, s * 1.35 + dy, 6.1), (1.85, s * 1.35 + dy, 6.3)], 0.08, "Steel")
        # Navigation lights: red port (+y), green starboard (-y)
        b.box((5.8, s * 2.2, 7.0), (0.4, 0.06, 0.25), "Rubber")
        b.ball((5.8, s * 2.28, 7.0), 0.08, "Red light" if s > 0 else "Green light")
        # Searchlights
        b.rod((6.2, s * 1.2, 7.05), (6.2, s * 1.2, 7.3), 0.03, "Steel")
        b.rod((6.1, s * 1.2, 7.35), (6.35, s * 1.2, 7.35), 0.12, "Steel", 0.15, 16)
        b.rod((6.35, s * 1.2, 7.35), (6.37, s * 1.2, 7.35), 0.13, "White light", segments=16)
    b.railing([(1.45, -2.25, 3.79), (1.45, 2.25, 3.79)])

    # Mast: lattice with two radars, satellite domes and antennas
    legs = [(3.3, -0.35), (3.3, 0.35), (3.9, 0)]
    top = Vector((3.6, 0, 9.6))
    for x, y in legs:
        b.rod((x, y, 7.05), top, 0.045, "White", segments=8)
    for i in range(1, 5):
        pts = [Vector((x, y, 7.05)).lerp(top, i / 5.5) for x, y in legs]
        b.path(pts + pts[:1], 0.025, "White", 6)
    b.rod((3.6, 0, 9.5), (3.6, 0, 10.5), 0.025, "Steel")
    b.ball((3.6, 0, 9.7), 0.08, "White light")
    b.box((4.1, 0, 8.1), (0.7, 0.4, 0.06), "Steel")
    b.rod((4.3, 0, 8.1), (4.3, 0, 8.35), 0.12, "White", segments=16)
    b.box((4.3, 0, 8.42), (0.16, 1.9, 0.14), "White", 0.03, Matrix.Rotation(0.5, 4, "Z"))
    b.box((3.6, 0, 8.95), (0.12, 1.2, 0.1), "White", 0.02, Matrix.Rotation(-0.6, 4, "Z"))
    for y, r in ((-1.3, 0.38), (1.3, 0.28)):
        b.rod((3.4, y, 7.05), (3.4, y, 7.3), 0.12, "White", segments=16)
        b.ball((3.4, y, 7.3 + r * 0.8), r, "White")
    for x, y, h in ((5.0, -1.7, 1.8), (5.0, 1.7, 2.2), (2.9, -1.8, 1.4)):
        b.rod((x, y, 7.05), (x, y, 7.05 + h), 0.015, "Rubber", segments=6)


def build_decks(b):
    z = 1.35
    # Wooden aft deck between steel cargo rails
    for i in range(17):
        b.box((-4.4, -2.0 + 0.25 * i, z + 0.05), (10.2, 0.22, 0.07), "Wood")
    for s in (-1, 1):
        b.box((-4.4, s * 2.3, z + 0.35), (10.2, 0.1, 0.7), "Steel", 0.02)
        for i in range(9):
            b.box((-9.2 + 1.2 * i, s * 2.42, z + 0.3), (0.08, 0.16, 0.6), "Steel")
        b.railing([(-9.6, s * 2.72, z + 0.1), (1.2, s * 2.88, z + 0.1)], height=0.85, spacing=1.2)
        for x in (-9.3, 0.9):
            for dx in (-0.16, 0.16):
                b.rod((x + dx, s * 2.6, z), (x + dx, s * 2.6, z + 0.3), 0.08, "Rubber", segments=14)
    # Stern roller
    b.rod((-9.95, -1.9, z + 0.05), (-9.95, 1.9, z + 0.05), 0.2, "Steel", segments=20)

    # Corrugated containers
    for cx, cy, l, mat in ((-3.6, -1.15, 3.2, "Container blue"), (-3.6, 0.45, 3.2, "Orange")):
        b.box((cx, cy, z + 0.8), (l, 1.35, 1.35), mat)
        for s in (-1, 1):
            for i in range(14):
                b.box((cx - l / 2 + 0.2 + i * (l - 0.4) / 13, cy + s * 0.69, z + 0.8), (0.1, 0.05, 1.15), mat)
        for dx in (-l / 2, l / 2):
            for dy in (-0.67, 0.67):
                b.box((cx + dx, cy + dy, z + 0.8), (0.1, 0.1, 1.4), "Steel")
        for dy in (-0.3, -0.1, 0.1, 0.3):
            b.rod((cx - l / 2 - 0.05, cy + dy, z + 0.2), (cx - l / 2 - 0.05, cy + dy, z + 1.4), 0.02, "Steel", segments=6)
    # Pipe stack and tank
    for row in range(3):
        for i in range(5 - row):
            y = -1.5 + 0.26 * i + 0.13 * row
            b.rod((-8.8, y, z + 0.22 + 0.22 * row), (-5.7, y, z + 0.22 + 0.22 * row), 0.12, "Steel", segments=14)
    for x in (-8.3, -6.2):
        for y in (-1.68, -0.28):
            b.rod((x, y, z), (x, y, z + 0.95), 0.05, "Yellow")
    b.rod((-8.4, 1.0, z + 0.7), (-6.4, 1.0, z + 0.7), 0.55, "White", segments=28)
    for x in (-8.4, -6.4):
        b.ball((x, 1.0, z + 0.7), 0.55, "White", (0.35, 1, 1))
    for x in (-8.0, -6.8):
        b.box((x, 1.0, z + 0.2), (0.15, 1.0, 0.35), "Steel")
        b.ring((x, 1.0, z + 0.7), (1, 0, 0), 0.56, 0.025, "Steel", 24)

    # Crane: pedestal, cab, boom with cylinder, hook
    base = Vector((-0.9, 1.75, z))
    b.rod(base, base + Vector((0, 0, 1.9)), 0.36, "Yellow", 0.3, 24)
    b.rod(base + Vector((0, 0, 1.9)), base + Vector((0, 0, 2.1)), 0.45, "Steel", segments=24)
    b.box(base + Vector((0, 0, 2.6)), (0.8, 0.7, 1.0), "Yellow", 0.05)
    b.box(base + Vector((-0.1, -0.55, 2.6)), (0.8, 0.5, 0.9), "White", 0.05)
    b.box(base + Vector((-0.35, -0.56, 2.72)), (0.4, 0.53, 0.45), "Glass", 0.02)
    foot, knee, tip = base + Vector((-0.2, 0, 3.0)), Vector((-4.3, 1.2, 6.3)), Vector((-7.6, 0.75, 5.5))
    b.rod(foot, knee, 0.2, "Yellow", 0.15, 4)
    b.rod(knee, tip, 0.15, "Yellow", 0.09, 4)
    b.rod(base + Vector((-0.4, 0, 2.3)), foot.lerp(knee, 0.5), 0.07, "Steel")
    b.rod(foot.lerp(knee, 0.75) + Vector((0, 0, 0.35)), knee.lerp(tip, 0.35), 0.05, "Steel")
    b.ball(knee, 0.2, "Steel")
    b.rod(tip, tip - Vector((0, 0, 2.0)), 0.018, "Rubber", segments=6)
    b.box(tip - Vector((0, 0, 2.05)), (0.18, 0.12, 0.25), "Orange", 0.02)
    b.ring(tip - Vector((0, 0, 2.3)), (0, 1, 0), 0.1, 0.03, "Steel", 10)

    # Winch in front of the crane
    b.rod((0.7, -1.3, z + 0.5), (0.7, 0.6, z + 0.5), 0.32, "Rubber", segments=24)
    for y in (-1.35, -0.35, 0.65):
        b.rod((0.7, y - 0.04, z + 0.5), (0.7, y + 0.04, z + 0.5), 0.5, "Yellow", segments=24)

    # Foredeck: windlass, hatch, bollards, vents, jackstaff
    fz = 2.3
    b.rod((7.6, -0.6, fz + 0.3), (7.6, 0.6, fz + 0.3), 0.2, "Steel", segments=18)
    for y in (-0.65, 0, 0.65):
        b.box((7.6, y, fz + 0.2), (0.5, 0.1, 0.6), "Yellow", 0.02)
    for s in (-1, 1):
        b.rod((8.4, s * 0.55, fz), (8.4, s * 0.55, fz + 0.4), 0.08, "Rubber", segments=14)
        b.path([(7.0, s * 1.2, fz - 0.15), (7.0, s * 1.2, fz + 0.6), (7.2, s * 1.2, fz + 0.75)], 0.1, "White", 14)
    b.rod((9.7, 0, fz + 0.2), (9.9, 0, fz + 2.2), 0.03, "White")


def ship_mesh():
    b = Builder()
    build_hull(b)
    build_superstructure(b)
    build_decks(b)
    mesh = bpy.data.meshes.new("Supply vessel")
    b.bm.to_mesh(mesh)
    b.bm.free()
    for name, (color, rough, metal, emission) in PAINT.items():
        mat = material(name, color, rough, metal, emission)
        if name in ("Hull blue", "Antifouling"):
            weather(mat)
        mesh.materials.append(mat)
    mesh.shade_smooth()
    mesh.set_sharp_from_angle(angle=math.radians(35))
    return mesh


def outline(scale=1.1):
    """Deck outline as (x, y) points, used for the reference marker."""
    side = [deck_edge(x)[:2] for x in XS[::3]] + [deck_edge(XS[-1])[:2]]
    pts = side + [(x, -y) for x, y in reversed(side)]
    return [(x * scale, y * scale) for x, y in pts]
