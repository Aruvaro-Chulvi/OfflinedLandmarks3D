"""
Torre de la Calahorra (Q97625199), Córdoba — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the fortress-gate of Islamic origin at the south end of the Roman bridge (qala'at al-hurriya), first
recorded in 1236; Enrique II of Castile (14th century) added a moat and a second tower joined to the first; a third
tower was added and the three joined by two cylinders of the same height; gun-ports for artillery; in 1514 Juana I
had a barbican built all round. Later a prison, a girls' school, a Guardia Civil barracks; a museum since 1956 (Museo
Vivo de al-Ándalus since 1987); restored in 2007. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 94126687 (the whole fortress with its barbican, 36.3 × 28.3 m) and its building:part «tower»
  (way 586961826): the bridge face (north-west, 315.4°) 27 m wide, x −12.4 to 14.2, with the old gate in the middle
  where the bridge arrives; the two front towers (x −13.0 to −4.2 and 2.9 to 14.2, z 2–14.4), the third tower behind
  the gate (x −3.4 to 4.8, out to z −5) and the two half-cylinders filling the corners between them (radius about
  2.7 m); the barbican: a pointed salient to the north-east, two round turrets on the south side (radius 3.7–3.9 m),
  straight walls to the south-west.
- Heights measured on «Córdoba-Puente Romano-Torre de La Calahorra-20110917.jpg» (the bridge face, near-frontal, scaled
  by its 27 m, ±5 %): wall head 17.9 m over the end of the bridge deck, merlon tips 19.7 m, a string course at 13.2 m,
  the old gate blocked by a wall: a horseshoe arch 4 m wide with its crown at 7.1 m, a small door 1.3 × 2.8 m,
  small arched windows at 13.4–15 m. From «The Roman Bridge and The Calahorra Tower», «Torre de la Calahorra desde el
  aire» and «Torre de la Calahorra 01»: the cylinders a little lower than the towers, the barbican about 2–3 m over
  the bridge level with pyramid-capped merlons and 7–9 m over the moat and the river bank.
- IGN MDT05: the end of the bridge and the streets on the north-east and south-east at 96.0 m (y = 0), the river
  bank on the south-west at 89–90 m, the old moat round the barbican at about 91–93 m. So walls go down to y −7.

Axes (docs/MODEL_SPEC.md): +Y up, the bridge face faces +Z (315.4°, north-west), +X to 225.4° (south-west, the river
bank downstream); origin at the centroid of the OSM outline; y = 0 is the level of the bridge's end (96.0 m).

    python model_sources/Q97625199_torre_de_la_calahorra.py   -> models/Q97625199/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, extrude, cap, offset, triangulate, fbm, write_glb  # noqa: E402

STONE = np.array((0.78, 0.66, 0.48))      # the honey calcarenite ashlar, restored in 2007 (was too pale in flight)
OLD = np.array((0.67, 0.56, 0.41))        # older rubble patches low on the walls
COURSE = np.array((0.82, 0.71, 0.54))
DARK = np.array((0.14, 0.12, 0.11))
YARD = np.array((0.67, 0.61, 0.51))
FOUND = -7.5

TOWER = [(14.2, 10.0), (13.4, 2.2), (10.5, 2.3), (10.4, 1.4), (10.3, 0.5), (9.9, -0.2), (9.3, -1.0), (8.5, -1.5),
         (7.8, -1.9), (7.0, -2.0), (6.0, -2.0), (5.1, -1.7), (4.8, -5.0), (-3.4, -4.0), (-3.1, -1.4), (-4.3, -1.5),
         (-5.5, -1.3), (-6.4, -0.9), (-7.3, -0.1), (-7.9, 0.7), (-8.4, 1.8), (-8.6, 2.8), (-8.6, 3.7), (-13.0, 4.0),
         (-12.7, 7.0), (-12.4, 14.4), (-4.2, 13.6), (-0.7, 13.2), (2.9, 12.6)]
# the same without the two half-cylinders (their chords instead), for the upper part of the towers
TOWER_SQ = [(14.2, 10.0), (13.4, 2.2), (10.5, 2.3), (5.1, -1.7), (4.8, -5.0), (-3.4, -4.0), (-3.1, -1.4),
            (-8.6, 3.7), (-13.0, 4.0), (-12.7, 7.0), (-12.4, 14.4), (-4.2, 13.6), (-0.7, 13.2), (2.9, 12.6)]
CYL = [((7.8, 0.4), 2.7), ((-5.9, 1.2), 2.75)]
OUTLINE = [(16.6, 9.6), (14.2, 10.0), (2.9, 12.6), (-0.7, 13.2), (-4.2, 13.6), (-12.4, 14.4), (-12.7, 7.0), (-19.3, 2.4),
           (-12.6, -7.4), (-13.2, -8.1), (-13.6, -8.9), (-13.7, -9.7), (-13.7, -10.5), (-13.4, -11.5), (-12.8, -12.4),
           (-12.2, -13.0), (-11.4, -13.3), (-10.3, -13.6), (-9.3, -13.7), (-8.4, -13.3), (-7.4, -12.7), (-6.9, -12.0),
           (-6.4, -11.0), (3.1, -11.7), (3.2, -14.3), (3.8, -15.4), (4.7, -16.2), (6.2, -16.8), (7.6, -16.8), (8.8, -16.4),
           (9.7, -15.7), (10.4, -14.7), (10.8, -13.6), (10.9, -12.4), (10.5, -11.2), (9.9, -10.2), (16.3, -4.5)]
BARBICAN = [(-12.7, 7.0), (-19.3, 2.4), (-12.6, -7.4), (-6.4, -11.0), (3.1, -11.7), (9.9, -10.2), (16.3, -4.5),
            (16.6, 9.6), (14.2, 10.0)]
TURRETS = [((-10.0, -10.3), 3.7), ((7.0, -13.2), 3.85)]
HEAD, CYL_HEAD = 17.9, 17.0


def tint(c, v, seed, amp=0.10, freq=0.35):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.10):
    m.c = tint(c, m.v, seed, amp)
    return m


def lowdark(m, y1=4.0):
    """Older, darker rubble near the foot of the walls."""
    k = np.clip(0.88 + 0.12 * (m.v[:, 1] - FOUND) / (y1 - FOUND), 0.88, 1.0)[:, None]
    m.c = np.clip(m.c * k, 0, 1)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def edge_box(p0, p1, t0, t1, y0, y1, d0, d1, c):
    """A box along the edge p0 -> p1, fractions t0..t1 of it, d0..d1 metres off it (positive = left of p0 -> p1)."""
    (xa, za), (xb, zb) = p0, p1
    L = math.hypot(xb - xa, zb - za)
    ux, uz = (xb - xa) / L, (zb - za) / L
    nx, nz = -uz, ux
    tm, dm = (t0 + t1) / 2, (d0 + d1) / 2
    m = box(L * (t1 - t0), y1 - y0, abs(d1 - d0), c).R(0, math.atan2(-uz, ux), 0)
    return m.T(xa + ux * L * tm + nx * dm, y0, za + uz * L * tm + nz * dm)


def merlons_path(P, y0, c, closed=True, inset=0.35, w=0.8, h=1.15, t=0.6, gap=0.75, outside=1):
    """Pyramid-capped merlons along a path; inset metres inside it (outside=+1: the path's left is inside)."""
    out = []
    n = len(P)
    for i in range(n if closed else n - 1):
        p0, p1 = P[i], P[(i + 1) % n]
        L = math.dist(p0, p1)
        k = max(1, int((L + gap) / (w + gap)))
        for j in range(k):
            s0 = (j + 0.5) / k - w / 2 / L
            s1 = (j + 0.5) / k + w / 2 / L
            out.append(edge_box(p0, p1, s0, s1, y0, y0 + h, outside * inset - t / 2, outside * inset + t / 2, c))
            s = (j + 0.5) / k
            x = p0[0] + (p1[0] - p0[0]) * s; z = p0[1] + (p1[1] - p0[1]) * s
            ux, uz = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
            x += -uz * outside * inset; z += ux * outside * inset
            out.append(cyl(w * 0.62, 0.0, 0.42, c, 4).R(0, math.atan2(-uz, ux) + math.pi / 4, 0).T(x, y0 + h, z))
    return out


def ring(c, r, n):
    return [(c[0] + r * math.cos(a), c[1] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def prism_xy(poly, z0, z1, c):
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    rg = [tuple(p) for p in pts]
    area = sum(rg[i][0] * rg[(i + 1) % n][1] - rg[(i + 1) % n][0] * rg[i][1] for i in range(n))
    side = []
    for i in range(n):
        j = (i + 1) % n
        (xa, ya), (xb, yb) = rg[i], rg[j]
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
        f = [(0, 1, 2), (0, 2, 3)] if area > 0 else [(0, 2, 1), (0, 3, 2)]
        side.append(Mesh(q, f, c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris if area > 0 else tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris[:, ::-1] if area > 0 else tris, c)
    return merge(side + [cap0, cap1])


def face_plate(p0, p1, t, y0, shape, c, d):
    """A thin plate on the outer face of edge p0 -> p1 (to the right of it), shape = [(u, y)] with u in metres
    along the edge from the point at fraction t; d its thickness."""
    (xa, za), (xb, zb) = p0, p1
    L = math.dist(p0, p1)
    ux, uz = (xb - xa) / L, (zb - za) / L
    rx, rz = uz, -ux                                   # outwards (right of the edge)
    ox, oz = xa + ux * L * t, za + uz * L * t
    m = prism_xy(shape, 0.0, d, c)                     # built in (u, y), thickness along +w
    u, y, w = m.v[:, 0].copy(), m.v[:, 1].copy(), m.v[:, 2].copy()
    m.v[:, 0] = ox + u * ux + w * rx
    m.v[:, 1] = y + y0
    m.v[:, 2] = oz + u * uz + w * rz
    if (ux * rz - uz * rx) < 0:                        # keep the faces outwards after the change of handedness
        m.f = m.f[:, ::-1]
    return m


def horseshoe(w, yc, n=18):
    """A horseshoe arch of span w at its foot: a circle of centre height yc and radius 1.12 w / 2, closing below it."""
    r = w / 2 * 1.12
    pm = math.pi - math.asin((w / 2) / r)
    pts = [(-w / 2, 0.0)] + [(r * math.sin(f), yc + r * math.cos(f)) for f in np.linspace(-pm, pm, n + 1)] + [(w / 2, 0.0)]
    return pts


# ── The tower ────────────────────────────────────────────────────────────────
def tower():
    parts = []
    body = extrude(TOWER, FOUND, CYL_HEAD, STONE)
    parts.append(lowdark(paint(body, STONE, 1)))
    parts.append(lowdark(paint(extrude(TOWER_SQ, CYL_HEAD - 0.5, HEAD, STONE), STONE, 2)))
    parts.append(cap(offset(TOWER_SQ, -0.6), HEAD - 0.6, YARD * 0.95))
    # string course at 13.2 m round the towers
    parts.append(paint(extrude(offset(TOWER_SQ, 0.15), 13.1, 13.4, COURSE, top=True), COURSE, 3))
    # merlons: the towers, then the cylinders a little lower
    parts += merlons_path(TOWER_SQ[::-1], HEAD, STONE * 1.03, outside=1)
    for (c, r) in CYL:
        P = ring(c, r - 0.3, 16)
        parts.append(paint(cyl(r + 0.12, r + 0.12, 0.3, COURSE, 20).T(c[0], CYL_HEAD - 0.3, c[1]), COURSE, 4))
        for i in range(0, 16, 2):
            a = 2 * math.pi * (i + 0.5) / 16
            x, z = c[0] + (r - 0.3) * math.cos(a), c[1] + (r - 0.3) * math.sin(a)
            parts.append(box(0.75, 1.1, 0.55, STONE * 1.03).R(0, -a + math.pi / 2, 0).T(x, CYL_HEAD, z))
            parts.append(cyl(0.46, 0.0, 0.4, STONE * 1.03, 4).R(0, -a + math.pi / 4, 0).T(x, CYL_HEAD + 1.1, z))
    # the bridge face: the blocked horseshoe gate with its small door, the windows, the arms of Castile and León
    p0, p1 = (2.9, 12.6), (-4.2, 13.6)                # the middle of the bridge face (the old gate), right-to-left
    parts.append(face_plate(p0, p1, 0.5, 0.0, [(-2.5, 0.0), (-2.5, 8.0), (2.5, 8.0), (2.5, 0.0)], COURSE * 0.98, 0.1))
    parts.append(face_plate(p0, p1, 0.5, 0.0, horseshoe(4.0, 4.86), OLD * 1.05, 0.16))
    parts.append(face_plate(p0, p1, 0.5, 0.0, [(-0.65, 0.0), (-0.65, 2.3)] + [(0.65 * math.cos(a), 2.3 + 0.65 * math.sin(a)) for a in np.linspace(math.pi, 0, 9)][1:-1] + [(0.65, 2.3), (0.65, 0.0)], DARK, 0.2))
    parts.append(face_plate(p0, p1, 0.5, 4.3, [(-0.4, 0), (-0.4, 1.5), (0.4, 1.5), (0.4, 0)], DARK, 0.18))
    for t in (0.38, 0.62):
        parts.append(face_plate(p0, p1, t, 13.5, [(-0.4, 0), (-0.4, 1.1)] + [(0.4 * math.cos(a), 1.1 + 0.4 * math.sin(a)) for a in np.linspace(math.pi, 0, 7)][1:-1] + [(0.4, 1.1), (0.4, 0)], DARK, 0.12))
    parts.append(face_plate(p0, p1, 0.5, 10.0, [(-0.7, 0), (-0.7, 1.6), (0.7, 1.6), (0.7, 0)], COURSE, 0.15))
    # windows and slits on the other faces
    T = TOWER_SQ[::-1]
    for i in range(len(T)):
        a, b = T[i], T[(i + 1) % len(T)]
        L = math.dist(a, b)
        if L < 3.0 or min(a[1], b[1]) > 12.0:
            continue
        for t in ((0.5,) if L < 9 else (0.3, 0.7)):
            parts.append(face_plate(a, b, t, 8.5, [(-0.45, 0), (-0.45, 0.9), (0.45, 0.9), (0.45, 0)], DARK, 0.06))
            parts.append(face_plate(a, b, t, 3.5, [(-0.08, 0), (-0.08, 1.2), (0.08, 1.2), (0.08, 0)], DARK, 0.06))
    # the roof terrace: the stair head and a small dome
    parts.append(B(-1.0, 1.5, HEAD - 0.6, HEAD + 2.0, 0.5, 3.0, STONE))
    dome = cyl(1.1, 0.0, 1.2, STONE * 1.02, 12).T(-1.5, HEAD - 0.6, 8.0)
    parts.append(dome)
    return parts


# ── The barbican (1514) with its two round turrets ──────────────────────────
def barbican():
    parts = []
    WH = 1.8                                            # wall-walk level over the bridge's end
    P = BARBICAN
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        parts.append(lowdark(paint(edge_box(a, b, -0.02, 1.02, FOUND, WH, 0.0, 1.6, STONE * 0.97), STONE * 0.97, 10 + i)))
        parts.append(edge_box(a, b, 0.0, 1.0, WH - 0.02, WH + 0.02, 0.0, 1.6, YARD))
    parts += merlons_path(P, WH, STONE, closed=False, inset=0.3, w=0.75, h=1.0, gap=0.7, outside=1)
    for (c, r) in TURRETS:
        parts.append(lowdark(paint(cyl(r, r, WH + 0.6 - FOUND, STONE * 0.97, 24).T(c[0], FOUND, c[1]), STONE * 0.97, 30)))
        for i in range(14):
            a = 2 * math.pi * (i + 0.5) / 14
            x, z = c[0] + (r - 0.3) * math.cos(a), c[1] + (r - 0.3) * math.sin(a)
            parts.append(box(0.75, 1.0, 0.55, STONE).R(0, -a + math.pi / 2, 0).T(x, WH + 0.6, z))
            parts.append(cyl(0.46, 0.0, 0.38, STONE, 4).R(0, -a + math.pi / 4, 0).T(x, WH + 1.6, z))
        # gun-ports
        for a in np.linspace(0.3, 2 * math.pi - 0.3, 5):
            parts.append(box(0.5, 0.35, 0.3, DARK).R(0, -a + math.pi / 2, 0).T(c[0] + r * math.cos(a), -2.5, c[1] + r * math.sin(a)))
    # the yard inside, at the level of the bridge's end
    parts.append(paint(extrude(OUTLINE, -0.6, 0.0, YARD), YARD, 40, 0.06))
    return parts


def main():
    out = ROOT / "models" / "Q97625199"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(tower() + barbican())
    tris, size = write_glb(out / "model.glb", [("torre_de_la_calahorra", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
