"""
Puerta de Almodóvar (Q9064500), Córdoba — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: gate of the west side of the medieval city wall of Córdoba (Bab al-Chawz, «puerta del Nogal», of
Moorish origin), rebuilt in the 14th century over the Moorish gate: two prismatic towers joined by a slightly
pointed arch with a high barrel vault, the arch framed by a panel in slight relief; walled up early in the 19th
century by a wall with a lintelled door; sandstone ashlar with some rubble and brick; a thick string course at the
foot of the parapet and complete pyramid-capped merlons with the wall-walk. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 114293562 (barrier=city_wall, «Murallas de Córdoba», area) has the gate on its outline (node
  5263950243 «Puerta de Almodóvar» is on it): the gate block is 12.4 m along the wall (outer face, model x −6.2 to
  6.2, a straight edge at 153.6°/333.6°) and 6.3 m deep (z −3.4 to 2.95), standing 2.4–3.3 m out of the wall's
  outer face; the wall beside it is about 2.5–3.3 m thick. So the outer (west-south-west) face points to 243.6°.
- Heights measured on «Córdoba Puerta de Almodóvar seen from the west.jpg» (near-frontal, scaled by the 12.4 m of
  the outer face, ±5 %): wall head 11.1 m, merlon tips 12.7 m (ten merlons across the face), string course at
  10.4 m; the outer arch 4.6 m wide, springing 6.6 m, crown 9.3 m (slightly pointed); in the passage the 19th-century
  wall with a lintelled door 4.2 × 4.5 m and a small barred window over it. From «… seen from the east.jpg»: the
  inner arch 3.6 m wide with its crown at about 7.0 m, a small window at 9.4–10.2 m. The wall beside the gate:
  about 8 m to its head, 9.6 m to the merlon tips.
- The statue of Seneca (Amadeo Ruiz Olmos, bronze, 1965) stands about 13 m in front of the gate (OSM node 4300679144):
  a small standing figure in a toga on a stone pedestal.

Axes (docs/MODEL_SPEC.md): +Y up, the outer façade faces +Z (243.6°), the wall runs along X (+X to 153.6°, south-south-
east); origin on the ground in the middle of the passage.

    python model_sources/Q9064500_puerta_de_almodovar.py   -> models/Q9064500/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, triangulate, fbm, write_glb  # noqa: E402

SAND = np.array((0.78, 0.60, 0.37))       # golden sandstone ashlar
SAND_L = np.array((0.84, 0.69, 0.46))     # dressed stone of frames and courses
BRICK = np.array((0.62, 0.40, 0.27))
DARK = np.array((0.16, 0.13, 0.11))
PAVING = np.array((0.58, 0.55, 0.50))
BRONZE = np.array((0.27, 0.23, 0.17))
PED = np.array((0.74, 0.70, 0.62))
FOUND = -3.0

X0, X1 = -6.2, 6.2                        # gate block along the wall
ZO, ZI = 2.95, -3.4                       # outer and inner faces
HEAD = 11.1                               # wall head of the gate


def tint(c, v, seed, amp=0.12, freq=0.4):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.12):
    m.c = tint(c, m.v, seed, amp)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def prism_xy(poly, z0, z1, c):
    """A prism from an outline drawn in the (x, y) plane (an elevation), from z0 to z1."""
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    ring = [tuple(p) for p in pts]
    area = sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))
    side = []
    for i in range(n):
        j = (i + 1) % n
        (xa, ya), (xb, yb) = ring[i], ring[j]
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
        f = [(0, 1, 2), (0, 2, 3)] if area > 0 else [(0, 2, 1), (0, 3, 2)]
        side.append(Mesh(q, f, c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris if area > 0 else tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris[:, ::-1] if area > 0 else tris, c)
    return merge(side + [cap0, cap1])


def opening(w, ys, top, kind, n=14):
    """Outline of an opening from its bottom-left corner over to its bottom-right one (x centred on 0)."""
    a = w / 2
    if kind == "flat":
        return [(-a, ys), (-a, top), (a, top), (a, ys)]
    if kind == "round":
        return [(-a, ys)] + [(a * math.cos(t), top - a + a * math.sin(t)) for t in np.linspace(math.pi, 0, n + 1)] + [(a, ys)]
    rise = top - ys                         # pointed: two arcs of radius R through the crown, springing at ys
    R = (rise ** 2 + a ** 2) / (2 * a)
    cl, cr = -a + R, a - R
    at = math.acos(max(-1.0, min(1.0, (0 - cl) / R)))
    left = [(cl + R * math.cos(t), ys + R * math.sin(t)) for t in np.linspace(math.pi, at, n + 1)]
    right = [(cr + R * math.cos(t), ys + R * math.sin(t)) for t in np.linspace(math.pi - at, 0, n + 1)]
    return [(-a, 0.0)] + left + right[1:] + [(a, 0.0)]


def pierced(x0, x1, y0, y1, z0, z1, hole, c, seed):
    """A block x0..x1 × y0..y1 × z0..z1 pierced along z by an opening (outline from opening(), feet on y = 0)."""
    hole = [(x, max(y, 0.0)) for x, y in hole]
    poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0 + 0.001)]
    # a U-shaped outline: down the left side of the hole, round it, and back
    poly = [(x0, y0), (hole[0][0], y0)] + [(x, y) for x, y in hole[1:-1]] + [(hole[-1][0], y0), (x1, y0), (x1, y1), (x0, y1)]
    return paint(prism_xy(poly, z0, z1, c), c, seed)


def merlons_x(x0, x1, y0, z, c, w=0.72, h=1.05, t=0.6, pitch=1.25):
    out = []
    n = max(1, int(round((x1 - x0) / pitch)))
    for k in range(n):
        x = x0 + (k + 0.5) * (x1 - x0) / n
        out.append(B(x - w / 2, x + w / 2, y0, y0 + h, z - t / 2, z + t / 2, c))
        out.append(cyl(w * 0.7, 0.0, 0.55, c, 4).R(0, math.pi / 4, 0).T(x, y0 + h, z))
    return out


def merlons_z(z0, z1, y0, x, c, w=0.72, h=1.05, t=0.6, pitch=1.25):
    out = []
    n = max(1, int(round((z1 - z0) / pitch)))
    for k in range(n):
        z = z0 + (k + 0.5) * (z1 - z0) / n
        out.append(B(x - t / 2, x + t / 2, y0, y0 + h, z - w / 2, z + w / 2, c))
        out.append(cyl(w * 0.7, 0.0, 0.55, c, 4).R(0, math.pi / 4, 0).T(x, y0 + h, z))
    return out


# ── The gate ─────────────────────────────────────────────────────────────────
def gate():
    parts = []
    # outer part of the passage: the high, slightly pointed arch and its barrel vault (z 0.6 .. outer face)
    outer = opening(4.6, 6.6, 9.3, "pointed")
    parts.append(pierced(X0, X1, FOUND, HEAD, 0.6, ZO, outer, SAND, 1))
    # the 19th-century blocking wall with its lintelled door (z 0.1 .. 0.6), set off-centre a little
    door = [(x + 0.15, y) for x, y in opening(4.0, 0.0, 4.5, "flat")]
    parts.append(pierced(X0, X1, FOUND, HEAD, 0.1, 0.6, door, SAND_L * 0.97, 2))
    # inner part: the lower round arch towards the city (z inner face .. 0.1)
    inner = opening(3.6, 5.4, 7.0, "round")
    parts.append(pierced(X0, X1, FOUND, HEAD, ZI, 0.1, inner, SAND * 0.97, 3))
    # foundations under the passage, its paving
    parts.append(B(-2.3, 2.3, FOUND, 0.0, ZI, ZO, SAND * 0.9))
    parts.append(B(-2.3, 2.3, 0.0, 0.03, ZI, ZO, PAVING))
    # the barred window over the door (in the blocking wall, seen through the outer arch) and on the inner face
    parts.append(B(-0.35, 0.35, 6.9, 7.7, 0.58, 0.62, DARK))
    parts.append(B(-0.4, 0.4, 9.4, 10.2, ZI - 0.04, ZI + 0.02, DARK))

    # outer face: the panel in slight relief round the arch, the brick rim of the arch
    rim = [p for p in opening(5.3, 6.6, 9.75, "pointed") if p[1] >= 6.6]
    hole = opening(4.6, 6.6, 9.3, "pointed")
    ring = rim + [p for p in hole if p[1] >= 6.6][::-1]
    parts.append(paint(prism_xy(ring, ZO, ZO + 0.16, BRICK), BRICK, 4, 0.15))
    panel = [(-3.25, 0.0), (-2.3, 0.0)] + [(x, max(y, 0.0)) for x, y in hole[1:-1]] + [(2.3, 0.0), (3.25, 0.0), (3.25, 10.1), (-3.25, 10.1)]
    parts.append(paint(prism_xy(panel, ZO, ZO + 0.12, SAND * 1.03), SAND * 1.03, 5))

    # the thick string course at the foot of the parapet, all round, and the parapet with its merlons
    parts.append(paint(B(X0 - 0.15, X1 + 0.15, 10.25, 10.55, ZI - 0.15, ZO + 0.15, SAND_L), SAND_L, 6))
    for z in (ZO - 0.3, ZI + 0.3):
        parts += merlons_x(X0 + 0.05, X1 - 0.05, HEAD, z, SAND_L * 0.98)
    for x in (X0 + 0.3, X1 - 0.3):
        parts += merlons_z(ZI + 0.9, ZO - 0.9, HEAD, x, SAND_L * 0.98)
    # the wall-walk: a low floor a little under the merlons' feet
    parts.append(B(X0 + 0.6, X1 - 0.6, HEAD - 0.02, HEAD + 0.02, ZI + 0.6, ZO - 0.6, PAVING * 1.05))

    # ashlar courses on the faces (thin dark joints every 0.45 m on the outer and inner faces)
    for y in np.arange(0.45, 10.2, 0.9):
        for z, s in ((ZO, 1), (ZI, -1)):
            runs = [(X0, X1)] if (z == ZI and y > 7.1) else [(X0, -3.3 if z == ZO else -1.9), (3.3 if z == ZO else 1.9, X1)]
            for xa, xb in runs:
                parts.append(B(xa, xb, y, y + 0.03, *sorted((z, z + s * 0.015)), SAND * 0.8))
    # put-log holes / the patched rubble low on the inner face (rubble and brick, darker)
    parts.append(paint(B(2.1, 5.6, 0.0, 3.2, ZI - 0.05, ZI, BRICK * 1.05), BRICK * 1.05, 7, 0.25))
    return parts


# ── The wall beside the gate (short stubs, where the curtain is bonded into the towers) ─────────────────────
def wall_stubs():
    parts = []
    WH = 8.0
    # north (−x): outer face z 0.54 at the gate, inner face z −2.78
    parts.append(paint(B(-10.5, X0, FOUND, WH, -2.78, 0.54, SAND * 0.95), SAND * 0.95, 10))
    parts += merlons_x(-10.5, X0 - 0.1, WH, 0.24, SAND_L * 0.95)
    parts.append(B(-10.5, X0, WH - 0.02, WH + 0.02, -2.78, 0.0, PAVING))
    # south (+x): outer face z −0.35 at the gate, inner face about −2.0
    parts.append(paint(B(X1, 10.5, FOUND, WH, -2.1, -0.35, SAND * 0.95), SAND * 0.95, 11))
    parts += merlons_x(X1 + 0.1, 10.5, WH, -0.65, SAND_L * 0.95)
    parts.append(B(X1, 10.5, WH - 0.02, WH + 0.02, -2.1, -0.9, PAVING))
    return parts


# ── The statue of Seneca in front of the gate ───────────────────────────────
def seneca(x, z):
    parts = [B(x - 0.95, x + 0.95, FOUND + 2.0, 0.35, z - 0.95, z + 0.95, PED * 0.95),     # step
             B(x - 0.6, x + 0.6, 0.35, 2.5, z - 0.6, z + 0.6, PED),                          # pedestal
             B(x - 0.72, x + 0.72, 2.5, 2.7, z - 0.72, z + 0.72, PED * 1.03)]
    y = 2.7
    robe = lathe([(0.42, 0.0), (0.40, 0.25), (0.33, 1.0), (0.30, 1.45), (0.33, 1.7), (0.2, 1.85), (0.0, 1.9)], BRONZE, 12)
    parts.append(robe.S(1.0, 1.0, 0.75).T(x, y, z))
    parts.append(sphere(0.15, BRONZE, 10, 6).S(1, 1.15, 1).T(x, y + 2.05, z))
    parts.append(cyl(0.07, 0.07, 0.9, BRONZE, 6).R(0.35, 0, 0).T(x + 0.32, y + 0.9, z + 0.1))      # the arm with the scroll
    parts.append(cyl(0.05, 0.05, 0.3, BRONZE, 6).R(0, 0, math.pi / 2).T(x + 0.48, y + 1.25, z + 0.35))
    return parts


def main():
    out = ROOT / "models" / "Q9064500"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(gate() + wall_stubs() + seneca(-9.45, 13.24))
    tris, size = write_glb(out / "model.glb", [("puerta_de_almodovar", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
