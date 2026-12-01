"""
Alcázar de los Reyes Cristianos (Q212625), Córdoba — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the fortress-palace that Alfonso XI finished in 1328 on the Almohad alcazaba, with towers of the 13th
to 15th centuries; restored 1955–1960 (the merlons, the paving of the courtyards). Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 19024092 (building with two courtyards, © OpenStreetMap contributors, ODbL): a slightly
  irregular square of about 66 × 70 m between its four corner towers, its smallest rectangle 78.05 × 73.4 m with the
  long axis at 56.9°. The façade with the entrance under the Torre de los Leones faces the Campo Santo de los Mártires
  at 326.9°. Its parts: the Torre de los Leones (way 434084030), the chapel / Salón de los Mosaicos (1380140109, three
  levels), the belfry (1380140107, 11 m, pyramidal roof) and the low wings beside it, and the one-storey room that
  stands into the Patio de las Mujeres (1380140119). The towers are OSM nodes: Torre del Homenaje (octagonal, north-east
  corner in the castle's own orientation), Torre de los Leones (square, north-west), Torre de la Inquisición or Torre
  del Río (round, south-west), Torre de la Paloma or de la Vela (square, south-east).
- The two courtyards from the relation: the Patio Morisco (Mudéjar) on the west with its four parterres (ways
  575607073–79), the two ponds (568354534/35) and the fountain in the middle, galleries on three sides and the curtain
  wall on the garden side; the Patio de las Mujeres on the east, an excavation about 2.5 m below with the walls of the
  Almohad palace (ways 1347382053–64).
- Heights from photos (Wikimedia Commons, scaled by the OSM widths and by people at the foot of the walls, ±15 %):
  the curtain walls about 6 m above the square in front (wall-walk y = 10.5, merlons 2.3 m with pyramidal caps,
  1.2 m wide), the Torre de los Leones about 15 m above the square (parapet y = 19.5), the Torre del Homenaje
  y = 20, the round Torre de la Inquisición and the Torre de la Paloma y = 16, the belfry with its pyramidal roof
  to about 16 m, the ranges behind the battlements under tile roofs.
- Levels from the IGN MDT05: y = 0 is the Patio Morisco (99.1 m); the square in front +4 to +5 m, the gardens on the
  south-west +1 to +1.5 m, the street behind (south-east) −1 m; the Patio de las Mujeres is an excavation 2.5 m deep.

Axes (docs/MODEL_SPEC.md): +Y up, the entrance façade faces +Z (326.9°), +X to 236.9° (the gardens); origin at the
centroid of the relation; y = 0 is the floor of the Patio Morisco.

    python model_sources/Q212625_alcazar_de_los_reyes_cristianos.py   -> models/Q212625/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, tube, quad, extrude, walls, cap, offset, crumple,  # noqa: E402
                     noise3, write_glb)

rng = np.random.default_rng(1328)

STONE = np.array((0.80, 0.67, 0.47))        # golden calcarenite of Córdoba
TILE = (0.60, 0.46, 0.38)
PAVE = (0.86, 0.83, 0.76)                   # white marble and pebbles of the courtyards
EARTH = (0.70, 0.60, 0.46)                  # the excavation
HEDGE = (0.18, 0.31, 0.15)
BED = (0.33, 0.42, 0.22)
WATER = (0.22, 0.40, 0.43)
DARK = (0.20, 0.17, 0.14)
WHITE = (0.90, 0.87, 0.80)
FOUND = -4.0


def stone(k=1.0, s=0.03):
    return tuple(np.clip(STONE * k * (1 + rng.normal(0, s)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


# ── OpenStreetMap (© OpenStreetMap contributors, ODbL), in model metres, heading 326.9 ──────────────────────
OUTLINE = [(27.93, 34.94), (16.88, 34.22), (16.64, 35.15), (9.96, 34.47), (9.96, 33.53), (-3.76, 32.03),
           (-3.93, 32.87), (-9.92, 32.4), (-9.86, 31.36), (-19.97, 30.19), (-22.84, 29.87), (-26.3, 29.48),
           (-29.71, 29.1), (-30.03, 32.47), (-33.68, 35.43), (-37.8, 35.35), (-40.91, 32.45), (-40.46, 27.61),
           (-36.27, 24.55), (-32.72, 24.9), (-30.67, -3.39), (-30.76, -30.45), (-34.64, -30.41), (-34.25, -37.87),
           (-29.16, -37.97), (-28.81, -33.14), (-26.61, -33.05), (-26.45, -34.16), (27.86, -32.55), (28.65, -36.01),
           (31.78, -37.87), (34.92, -36.81), (36.66, -33.75), (35.29, -30.35), (32.49, -29.01), (31.57, -29.02),
           (31.4, -17.88), (30.69, 28.34), (32.75, 28.39), (37.15, 28.5), (36.37, 35.49), (32.53, 35.28)]
# the Patio de las Mujeres, with the one-storey room (way 1380140119) taken into the solid part
MUJERES = [(-5.55, 9.69), (-1.85, 10.12), (-0.86, 1.47), (0.57, -15.36), (-5.57, -15.88), (-4.63, -27.02),
           (-14.92, -27.89), (-14.81, -31.42), (-28.95, -31.89), (-29.4, -2.28), (-28.26, -2.18), (-29.22, 9.27),
           (-28.1, 9.37), (-28.72, 16.73), (-6.3, 18.62)]
ROOM = [(-0.86, 1.47), (-1.85, 10.12), (-5.55, 9.69), (-5.06, 3.89), (-4.83, 1.14)]
MORISCO = [(28.75, 24.39), (29.6, -17.88), (29.7, -21.39), (9.56, -23.36), (8.55, -12.85), (7.09, 1.47),
           (6.84, 3.47), (5.76, 16.53), (5.11, 22.07)]
LEONES = [(30.69, 28.34), (32.75, 28.39), (37.15, 28.5), (36.37, 35.49), (32.53, 35.28), (27.93, 34.94),
          (28.1, 32.48), (30.46, 32.74)]
BELFRY = [(-22.84, 29.87), (-26.3, 29.48), (-25.95, 26.27), (-22.49, 26.65)]
WING106 = [(-25.95, 26.27), (-26.3, 29.48), (-29.71, 29.1), (-29.36, 25.89)]
HOMENAJE_C, HOMENAJE_R = (-35.6, 30.0), 5.4                  # octagon round the OSM outline
INQ_C, INQ_R = (32.3, -33.3), 4.45                            # round tower
PALOMA = [(-28.85, -30.4), (-34.64, -30.41), (-34.25, -37.87), (-29.16, -37.97)]
PONDS = [[(19.07, -8.68), (13.4, -8.73), (13.51, -12.58), (19.07, -12.46)],
         [(18.45, 16.95), (18.5, 13.14), (12.88, 13.06), (12.83, 16.86)]]
FOUNTAIN = (15.44, 2.26)
PARTERRES = [
    [(26.31, 16.71), (20.48, 16.7), (20.75, 10.96), (16.61, 10.91), (16.3, 3.79), (17.65, 2.78), (26.8, 2.7)],
    [(5.76, 16.53), (10.57, 16.6), (10.42, 11.0), (14.84, 10.93), (14.62, 4.26), (13.61, 3.32), (6.84, 3.47)],
    [(16.55, 0.12), (17.66, 1.33), (26.38, 1.22), (26.84, -12.95), (20.95, -12.84), (20.88, -6.72), (16.84, -6.77)],
    [(8.56, -12.85), (11.1, -12.95), (11.06, -6.73), (14.41, -6.81), (14.32, -0.02), (13.24, 1.33), (7.09, 1.47)],
]
RUINS = [  # the walls of the Almohad palace in the Patio de las Mujeres
    [(-13.45, 13.28), (-17.17, 12.95), (-16.44, 8.8)], [(-13.2, 10.63), (-13.45, 13.28), (-10.01, 13.42)],
    [(-10.36, 8.6), (-10.37, 10.73), (-13.2, 10.63), (-13.17, 8.69)],
    [(-16.54, 5.29), (-16.44, 8.8), (-13.17, 8.69), (-10.36, 8.6), (-6.13, 8.46)],
    [(-6.39, 5.6), (-16.54, 5.29), (-20.62, 5.16), (-20.7, 6.79), (-25.98, 6.37), (-25.89, 0.61)],
    [(-24.84, 0.5), (-20.92, 0.59), (-11.91, 1.1)],
    [(-20.46, -16.97), (-9.1, -16.08), (-9.34, -9.64), (-9.62, -5.33), (-15.93, -5.59)],
    [(-20.58, -10.33), (-9.34, -9.64)],
    [(-24.96, -11.7), (-24.94, -8.27), (-24.84, 0.5), (-24.81, 3.07), (-20.98, 3.11), (-20.92, 0.59), (-20.81, -4.7)],
    [(-20.43, -18.75), (-29.84, -19.03)], [(-20.56, -11.69), (-24.96, -11.7), (-29.91, -11.7)],
    [(-29.81, -23.82), (-21.11, -23.38), (-20.35, -23.33), (-20.43, -18.75), (-20.46, -16.97), (-20.56, -11.69),
     (-20.58, -10.33), (-20.62, -8.23), (-24.94, -8.27), (-29.93, -8.32)],
]

WALK = 10.5                    # top of the curtain walls (wall-walk)
MUJ_Y = -2.5                   # floor of the excavation


def ngon(cx, cz, r, n, a0=0.0):
    return [(cx + r * math.cos(a0 + 2 * math.pi * k / n), cz + r * math.sin(a0 + 2 * math.pi * k / n)) for k in range(n)]


def inside(p, P):
    x, z = p; c = False
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
            c = not c
    return c


TOWERS = [LEONES, ngon(*HOMENAJE_C, HOMENAJE_R + 0.6, 8, math.pi / 8), ngon(*INQ_C, INQ_R + 0.6, 16), PALOMA]


def in_tower(p):
    return any(inside(p, offset(T, 0.6)) for T in TOWERS)


def seg_box(p, q, t, y0, y1, c, shift=0.0):
    """A wall along p -> q, thickness t, its centre line moved by shift to the left of the direction."""
    (x0, z0), (x1, z1) = p, q
    L = math.hypot(x1 - x0, z1 - z0)
    if L < 0.05:
        return None
    nx, nz = -(z1 - z0) / L, (x1 - x0) / L
    a = math.atan2(-(z1 - z0), x1 - x0)
    return box(L, y1 - y0, t, c).R(0, a, 0).T((x0 + x1) / 2 + nx * shift, y0, (z0 + z1) / 2 + nz * shift)


def merlons(p, q, y, inward, c, w=1.2, gap=1.0, h=1.6, cap_h=0.75, t=0.8):
    """Merlons with pyramidal caps (the Córdoba type) along p -> q on the outer edge of a wall top."""
    out = []
    (x0, z0), (x1, z1) = p, q
    L = math.hypot(x1 - x0, z1 - z0)
    n = int((L - 0.3) // (w + gap))
    if n < 1:
        return out
    dx, dz = (x1 - x0) / L, (z1 - z0) / L
    nx, nz = -dz * inward, dx * inward
    a = math.atan2(-dz, dx)
    start = (L - (n * (w + gap) - gap)) / 2
    for k in range(n):
        u = start + k * (w + gap) + w / 2
        cx, cz = x0 + dx * u + nx * t / 2, z0 + dz * u + nz * t / 2
        out.append(box(w, h, t, c).R(0, a, 0).T(cx, y, cz))
        pyr = Mesh([(-w / 2, 0, -t / 2), (w / 2, 0, -t / 2), (w / 2, 0, t / 2), (-w / 2, 0, t / 2), (0, cap_h, 0)],
                   [(0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0)], c)
        out.append(pyr.R(0, a, 0).T(cx, y + h, cz))
    return out


def ring_merlons(P, y, c, w=1.1, gap=0.9):
    """Merlons all round a tower top (P counter-clockwise or not: the inward side is found by the centroid)."""
    out = []
    cx = sum(p[0] for p in P) / len(P); cz = sum(p[1] for p in P) / len(P)
    for i in range(len(P)):
        p, q = P[i - 1], P[i]
        mx, mz = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        L = math.hypot(q[0] - p[0], q[1] - p[1]) or 1
        nx, nz = -(q[1] - p[1]) / L, (q[0] - p[0]) / L
        inward = 1 if (cx - mx) * nx + (cz - mz) * nz > 0 else -1
        out += merlons(p, q, y, inward, c, w, gap)
    return out


def hip_quad(P0, P1, P2, P3, y0, rise, c=TILE):
    """A hipped roof over the quadrilateral P0 P1 P2 P3 (P0 -> P1 and P3 -> P2 the long sides)."""
    P0, P1, P2, P3 = (np.asarray(p, float) for p in (P0, P1, P2, P3))
    m0, m1 = (P0 + P3) / 2, (P1 + P2) / 2
    d = (m1 - m0) / np.linalg.norm(m1 - m0)
    hw = (np.linalg.norm(P3 - P0) + np.linalg.norm(P2 - P1)) / 4
    R0, R1 = m0 + d * hw, m1 - d * hw
    V = [(P0[0], y0, P0[1]), (P1[0], y0, P1[1]), (P2[0], y0, P2[1]), (P3[0], y0, P3[1]),
         (R0[0], y0 + rise, R0[1]), (R1[0], y0 + rise, R1[1])]
    F = [(0, 4, 5), (0, 5, 1), (2, 5, 4), (2, 4, 3), (3, 4, 0), (1, 5, 2)]
    m = Mesh(V, F, c)
    # each face upwards
    v = m.v; f = m.f
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = nrm[:, 1] < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


# ── Openings in vertical walls ───────────────────────────────────────────────
def arch_hole(uc, w, v0, vs, n=10):
    """A pointed (Gothic-Mudéjar) arch opening."""
    r = w * 0.8
    pts = [(uc - w / 2, v0), (uc - w / 2, vs)]
    # two arcs of radius r centred w/2 - r from each jamb, meeting at the top
    cl, cr = uc - w / 2 + r, uc + w / 2 - r
    top = vs + math.sqrt(r * r - (w / 2) ** 2)
    for t in np.linspace(math.pi, math.acos((uc - cl) / r), n)[1:]:
        pts.append((cl + r * math.cos(t), vs + r * math.sin(t)))
    for t in np.linspace(math.acos((uc - cr) / r), 0, n)[1:-1]:
        pts.append((cr + r * math.cos(t), vs + r * math.sin(t)))
    pts += [(uc + w / 2, vs), (uc + w / 2, v0)]
    return pts[::-1]


def vslab(p0, p1, base, outer, holes, t, c, top_c=None):
    m = extrude(outer, -t / 2, t / 2, c, holes=holes, top=True, bottom=True, top_c=top_c)
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array((-d[1], d[0]))
    u, w, v = m.v[:, 0], m.v[:, 1], m.v[:, 2]
    m.v = np.stack([p0[0] + u * d[0] + w * n[0], base + v, p0[1] + u * d[1] + w * n[1]], 1)
    m.f = m.f[:, ::-1]
    return m


# ── The castle ───────────────────────────────────────────────────────────────
def base():
    """The ground inside the walls: the floor at 0 (the Patio Morisco, the galleries) with the excavation of the
    Patio de las Mujeres sunk to −2.5 m."""
    parts = [extrude(OUTLINE, FOUND, 0.0, stone(0.95), holes=[MUJERES], top_c=PAVE)]
    parts.append(walls(MUJERES, MUJ_Y - 0.5, 0.0, stone(0.9), hole=True))
    parts.append(cap(MUJERES, MUJ_Y, EARTH))
    for P in RUINS:                                        # the Almohad walls, 1.5–3 m high
        for a, b in zip(P, P[1:]):
            h = 1.5 + 1.5 * float(noise3(np.array([[a[0], 0, a[1]]]), 0.15, 5)[0])
            parts.append(seg_box(a, b, 0.9, MUJ_Y - 0.3, MUJ_Y + h, stone(0.97)))
    # the footbridge across the excavation (the visit), from the room by the central gallery to the far side
    parts.append(B(-28.0, -1.0, -0.25, 0.0, -2.0, 0.2, (0.45, 0.40, 0.34)))
    for x in np.arange(-26, -1, 4.0):
        parts.append(B(x - 0.12, x + 0.12, MUJ_Y, -0.25, -1.0, -0.76, (0.3, 0.3, 0.3)))
    return merge(parts)


def curtain():
    """The curtain walls round the whole outline, 2 m thick, with the wall-walk at 9 m and the merlons."""
    parts = []
    P = OUTLINE
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if in_tower(mid) or math.hypot(b[0] - a[0], b[1] - a[1]) < 0.3:
            continue
        # the outline runs clockwise seen from above (x right, z down)? find the inward side from the centroid
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        nx, nz = -(b[1] - a[1]) / L, (b[0] - a[0]) / L
        inward = 1 if -mid[0] * nx - mid[1] * nz > 0 else -1
        parts.append(seg_box(a, b, 2.0, FOUND, WALK, stone(), shift=inward * 1.0))
        parts.append(seg_box(a, b, 0.4, WALK - 0.4, WALK - 0.2, stone(1.06), shift=-inward * 0.1))   # string course
        parts += merlons(a, b, WALK, inward, stone(1.02))
    return merge([p for p in parts if p is not None])


def towers():
    parts = []
    # Torre de los Leones: square, a moulding at two thirds, merlons with lion gargoyles
    top = 19.5
    parts.append(extrude(LEONES, FOUND, top, stone(1.0), top_c=stone(1.05)))
    parts.append(extrude(offset(LEONES, 0.25), 13.6, 14.0, stone(1.08)))
    parts.append(extrude(offset(LEONES, 0.3), top - 0.6, top, stone(1.08)))
    parts += ring_merlons(offset(LEONES, 0.2), top, stone(1.04))
    parts.append(quad(32.53, 4.5 + 1.6, 35.4, 2.0, 3.2, "+z", DARK, eps=0.05))   # the entrance, on the square
    # Torre del Homenaje: octagonal
    octo = ngon(*HOMENAJE_C, HOMENAJE_R, 8, math.pi / 8)
    parts.append(extrude(octo, FOUND, 20.0, stone(0.99), top_c=stone(1.04)))
    parts.append(extrude(offset(octo, 0.3), 19.4, 20.0, stone(1.08)))
    parts += ring_merlons(offset(octo, 0.2), 20.0, stone(1.03))
    # Torre de la Inquisición (Torre del Río): round
    circ = ngon(*INQ_C, INQ_R, 24)
    parts.append(extrude(circ, FOUND, 16.0, stone(1.01), top_c=stone(1.05)))
    parts.append(extrude(offset(circ, 0.3), 15.4, 16.0, stone(1.08)))
    parts += ring_merlons(offset(ngon(*INQ_C, INQ_R, 12), 0.2), 16.0, stone(1.03))
    # Torre de la Paloma (de la Vela): square, rebuilt in the 20th century
    parts.append(extrude(PALOMA, FOUND, 16.0, stone(1.04), top_c=stone(1.06)))
    parts.append(extrude(offset(PALOMA, 0.25), 15.4, 16.0, stone(1.1)))
    parts += ring_merlons(offset(PALOMA, 0.15), 16.0, stone(1.05))
    # arrow slits and small windows on the towers' outer faces
    for (cx, cz), r, ys in ((HOMENAJE_C, HOMENAJE_R, (9.0, 15.0)), (INQ_C, INQ_R, (6.0, 11.5))):
        for a in (math.radians(100), math.radians(140)):
            for y in ys:
                x, z = cx + (r + 0.02) * math.cos(a), cz + (r + 0.02) * math.sin(a)
                parts.append(B(x - 0.2, x + 0.2, y, y + 1.2, z - 0.2, z + 0.2, DARK))
    for y in (10.0, 15.5):
        parts.append(B(32.0, 32.6, y, y + 1.4, 35.45, 35.6, DARK))
    return merge(parts)


def wings():
    """The ranges behind the walls under their tile roofs, the belfry, the room in the Patio de las Mujeres."""
    parts = []
    # front range (Salón de los Mosaicos, chapel, rooms), from the Torre del Homenaje to the Torre de los Leones
    F = [(-29.3, 16.7), (29.2, 24.4), (28.4, 33.0), (-29.8, 27.4)]
    Fp = [(-29.3, 16.7), (-6.3, 18.6), (2.6, 19.4), (2.3, 24.6), (28.6, 27.2), (28.4, 33.0), (-29.8, 27.4)]
    parts.append(extrude(Fp, FOUND, WALK, stone(0.98), top_c=TILE))      # leaving room for the gallery
    parts.append(hip_quad(F[0], F[1], F[2], F[3], WALK, 3.0))
    # central range between the courtyards (the central gallery)
    C = [(-0.5, -24.0), (-5.8, 18.0), (5.4, 19.5), (9.5, -23.3)]
    parts.append(extrude([(-0.5, -24.0), (-5.8, 18.0), (2.6, 19.4), (6.7, -23.5)], FOUND, 9.0, stone(0.98), top_c=TILE))
    parts.append(hip_quad(C[0], C[1], C[2], C[3], 9.0, 2.6))
    # back range behind the Patio Morisco (the south front with the Baroque door)
    K = [(9.0, -23.4), (29.9, -21.4), (30.2, -31.0), (8.6, -32.4)]
    parts.append(extrude([(6.7, -26.2), (29.9, -24.2), (30.2, -31.0), (8.6, -32.4)], FOUND, 10.5, stone(0.98), top_c=TILE))
    parts.append(hip_quad(K[0], K[1], K[2], K[3], 10.5, 2.4))
    parts.append(B(17.2, 19.6, -1.5, 3.4, -34.0, -33.4, DARK))                     # the Baroque door
    parts.append(B(16.6, 20.2, 3.4, 3.7, -34.2, -33.3, WHITE))
    for x in (16.8, 20.0):
        parts.append(cyl(0.3, 0.3, 4.6, (0.55, 0.52, 0.48), 10).T(x, -1.5, -34.1))
    # the room standing into the Patio de las Mujeres (one storey, flat roof)
    parts.append(extrude(ROOM, MUJ_Y - 0.5, 4.5, stone(1.0), top_c=TILE))
    # the belfry by the Torre del Homenaje and the range beside it
    parts.append(extrude(WING106, FOUND, 12.0, stone(1.0), top_c=TILE))
    parts.append(extrude(BELFRY, FOUND, 14.2, stone(1.03), top_c=TILE))
    parts.append(extrude(offset(BELFRY, 0.15), 14.0, 14.3, stone(1.1)))
    bx = sum(p[0] for p in BELFRY) / 4; bz = sum(p[1] for p in BELFRY) / 4
    parts.append(lathe([(2.6, 0), (0.0, 1.6)], TILE, 4).R(0, math.pi / 4 + math.radians(6), 0).T(bx, 14.3, bz))
    parts.append(B(bx - 0.6, bx + 0.6, 12.4, 13.8, bz + 1.75, bz + 1.85, DARK))     # its bell openings
    parts.append(B(bx - 1.85, bx - 1.75, 12.4, 13.8, bz - 0.6, bz + 0.6, DARK))
    parts.append(B(bx + 1.75, bx + 1.85, 12.4, 13.8, bz - 0.6, bz + 0.6, DARK))
    return merge(parts)


def gallery(p, q, depth, n, side, h=4.2, col=stone(1.05)):
    """A gallery along the courtyard edge p -> q (side: the courtyard is to the left (+1) or right (-1)): an
    arcade of pointed arches on slender piers on the edge, the gallery depth m deep under the range behind."""
    parts = []
    a = np.asarray(p, float); b = np.asarray(q, float)
    d = (b - a) / np.linalg.norm(b - a); nrm = np.array((-d[1], d[0])) * side
    p, q = a - nrm * depth, b - nrm * depth
    L = float(np.linalg.norm(b - a))
    bay = L / n
    outer = [(0, -0.3), (L, -0.3), (L, h), (0, h)]
    holes = [arch_hole(bay * (k + 0.5), bay - 0.6, 0.0, 2.6) for k in range(n)]
    parts.append(vslab(tuple(a), tuple(b), 0.0, outer, holes, 0.55, col, top_c=TILE))
    # dark back wall of the gallery and its roof
    parts.append(vslab(tuple(p + nrm * 0.05), tuple(q + nrm * 0.05), 0.0, [(0, 0), (float(np.linalg.norm(q - p)), 0),
                       (float(np.linalg.norm(q - p)), h - 0.4), (0, h - 0.4)], [], 0.05, (0.45, 0.38, 0.30)))
    r0, r1 = a + nrm * 0.35, b + nrm * 0.35
    V = [(r0[0], h, r0[1]), (r1[0], h, r1[1]), (q[0], h + 1.2, q[1]), (p[0], h + 1.2, p[1])]
    m = Mesh(V, [(0, 1, 2), (0, 2, 3)], TILE)
    v = m.v; f = m.f
    if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[1] < 0:
        m.f = m.f[:, ::-1]
    parts.append(m)
    return parts


def patio_morisco():
    parts = []
    # galleries on three sides: the front range, the central range, the back range (not on the garden wall)
    parts += gallery((28.6, 24.3), (5.2, 22.0), 2.8, 7, 1)
    parts += gallery((5.2, 22.0), (9.5, -23.3), 2.8, 12, 1)
    parts += gallery((9.5, -23.3), (29.6, -21.4), 2.8, 6, 1)
    # parterres: hedges round them, beds and orange trees inside
    for k, P in enumerate(PARTERRES):
        parts.append(extrude(P, -0.1, 0.75, HEDGE, holes=[offset(P, -0.5)]))
        parts.append(extrude(offset(P, -0.5), -0.1, 0.25, BED))
        cx = sum(p[0] for p in P) / len(P); cz = sum(p[1] for p in P) / len(P)
        for j, (dx, dz) in enumerate(((-1.6, -2.2), (1.8, 2.4), (1.5, -2.6), (-1.7, 2.0))):
            parts += orange(cx + dx, cz + dz, 0.25, 100 + 10 * k + j)
    for P in PONDS:
        parts.append(extrude(offset(P, 0.35), -0.6, 0.35, stone(1.1), holes=[P]))
        parts.append(cap(P, 0.15, WATER))
    parts.append(extrude(ngon(*FOUNTAIN, 1.3, 16), -0.1, 0.45, stone(1.1), holes=[ngon(*FOUNTAIN, 1.0, 16)]))
    parts.append(cap(ngon(*FOUNTAIN, 1.0, 16), 0.3, WATER))
    parts.append(cyl(0.18, 0.12, 1.1, stone(1.12), 8).T(FOUNTAIN[0], 0.3, FOUNTAIN[1]))
    return parts


def orange(x, z, y, seed):
    from meshkit import lathe as _lathe
    prof = [(math.sin(t) * 1.1, -math.cos(t) * 1.0) for t in np.linspace(0, math.pi, 6)]
    crown = _lathe(prof, (0.22, 0.38, 0.16), 9)
    crumple(crown, 0.18, 1.5, seed)
    return [cyl(0.1, 0.08, 1.4, (0.38, 0.30, 0.22), 5).T(x, y, z), crown.T(x, y + 2.2, z)]


def main():
    out = ROOT / "models" / "Q212625"
    out.mkdir(parents=True, exist_ok=True)
    m = merge([base(), curtain(), towers(), wings(), merge(patio_morisco())])
    tris, size = write_glb(out / "model.glb", [("alcazar_de_los_reyes_cristianos", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
