"""
Pantheon, Rome (Q99309) — with the Piazza della Rotonda, its fountain and obelisk, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: rebuilt under Hadrian, AD 113–125 (the architect is unknown; Apollodorus of Damascus is the usual
attribution), on the site of Agrippa's temple, whose dedication it repeats on the frieze. The fountain of the
piazza is by Giacomo della Porta (1575, carved by Leonardo Sormani); Filippo Barigioni set the Macuteo obelisk
on it in 1711 for Pope Clement XI. All public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 3374342 and its building:parts: the rotunda (way 23840631) is a circle of 28.9 m radius
  (fitted, σ 0.02 m) whose top is at 28.3 m; the six stepped rings of the lower dome (ways 251373435, …429, …433,
  …430, …432, …431) have radii 24.64, 23.39, 22.07, 20.77, 19.47, 18.14 m and tops at 31–36 m; the oculus ring
  (way 30967221) 4.4 m; the intermediate block (way 245621144) 36.2 × 11.4 m, 28.5 m high; its long sides and the
  front of the portico run at 86.4°, so the portico faces 356.4°. The origin is the centre of the rotunda (under
  the oculus), 41.8985552 N, 12.4768335 E.
- Wikipedia (it, en): the portico 34.20 × 15.62 m, 16 monolithic granite columns (8 grey ones in front, 8 pink
  ones in two rows of four behind the 1st, 3rd, 6th and 8th) with 11.84 m shafts 1.486 m thick and an order
  14.15 m high; the bronze door 4.45 × 7.53 m; the interior: a cylinder as high as its radius (21.7 m) under a
  hemispherical dome, 43.3 m wide and 43.3 m high, the oculus 8.2 m wide (open), the dome 5.9 m thick at the
  base and 1.2–1.5 m at the oculus; five rings of 28 coffers.
- Heights on photos (Wikimedia Commons, scaled by the 14.15 m of the order): entablature 3.05 m, pediment rising
  7.6 m (23°); the drum divided by cornices at about 11.4 and 20.4 m; the second (higher) pediment of the
  intermediate block above the portico roof.
- The fountain (OSM relation 1737642: its mixtilinear basin) and the obelisk (way 128740184: 14.52 m in all,
  shaft 6.34 m); the cobbled square (way 1295329514).

Axes (docs/MODEL_SPEC.md): +Y up, the portico faces +Z (356.4°), +X to 266.4° (west); y = 0 is the paving of the
square in front of the portico; the portico and the rotunda floor are three steps (0.6 m) higher.
The building is hollow: the oculus is a real opening over the floor of the rotunda, with the exedrae, the
columns, the aediculae, the attic and the coffered dome inside.

    python model_sources/Q99309_pantheon.py   -> models/Q99309/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
from meshkit import Mesh, merge, box, cyl, lathe, tube, extrude, walls, cap, offset, ring_area, fbm, crumple, write_glb  # noqa: E402

rng = np.random.default_rng(125)

# ── Colours ──────────────────────────────────────────────────────────────────
BRICK = (0.58, 0.45, 0.37)          # the brick-faced concrete of the rotunda and the block
BRICK_D = (0.50, 0.39, 0.32)
MARBLE = (0.86, 0.82, 0.74)         # Pentelic marble: capitals, entablature, cornices
TYMP = (0.79, 0.76, 0.69)           # the weathered marble of the pediment
TRAV = (0.80, 0.76, 0.67)           # travertine, the facings of the block
GRAN_G = (0.62, 0.59, 0.55)         # grey granite of the front columns (Mons Claudianus)
GRAN_R = (0.66, 0.55, 0.52)         # pink granite of the inner columns (Aswan)
CONC = (0.75, 0.73, 0.68)           # the stepped rings of the dome
LEAD = (0.62, 0.62, 0.60)           # lead sheets of the dome
LEAD_D = (0.52, 0.52, 0.51)
ROOF = (0.46, 0.43, 0.40)           # the portico roof
CEIL = (0.30, 0.27, 0.24)           # the dark ceiling of the portico
BRONZE = (0.29, 0.24, 0.17)
DARK = (0.12, 0.11, 0.10)
COBBLE = (0.50, 0.48, 0.45)         # sampietrini
FOUNT = (0.64, 0.64, 0.62)          # grey marble of the basin
STONE_W = (0.90, 0.88, 0.83)        # the white sculpture of the fountain
OBEL = (0.72, 0.56, 0.52)           # red granite of the obelisk
WATER = (0.33, 0.47, 0.55)
# interior
FLOOR_B = (0.84, 0.72, 0.48)        # giallo antico bands
PORPH = (0.46, 0.19, 0.17)          # porphyry
GRAN_F = (0.52, 0.53, 0.53)         # grey granite squares
PAVO = (0.88, 0.86, 0.81)           # pavonazzetto
WALL_I = (0.84, 0.79, 0.70)
ATTIC_I = (0.90, 0.88, 0.84)
DOME_I = (0.72, 0.70, 0.66)
COFFER = (0.64, 0.62, 0.58)

FOUND = -3.0
FLOOR = 0.6                         # portico and rotunda floor
R_OUT = 28.4                        # outer face of the drum (OSM 28.9 with its cornices)
R_IN = 21.7                         # inner radius of the rotunda
Y_SPRING = FLOOR + R_IN             # springing of the dome = centre of the inner sphere (22.3)
R_OC = 4.1                          # oculus radius (8.2 m)
DOME_C, DOME_R = 23.4, 22.09        # outer sphere of the lead dome: through (18.14, 36.0) and (4.6, 45.0)
STEPS = [(25.9, 31.2), (24.64, 32.0), (23.39, 32.8), (22.07, 33.6), (20.77, 34.4), (19.47, 35.2), (18.14, 36.0)]
Y_DRUM = 28.3
CORN = (11.4, 20.4, 27.5)           # bottoms of the three cornices of the drum

# portico
COLX = [-15.75, -11.25, -6.75, -2.25, 2.25, 6.75, 11.25, 15.75]
ROWS_Z = (47.1, 42.6, 38.1)
Y_CAP = FLOOR + 14.15               # top of the order (14.75)
Y_ARCH, Y_FRIEZE, Y_CORN = Y_CAP + 1.1, Y_CAP + 2.25, Y_CAP + 3.05     # 15.85, 17.0, 17.8
Z_FACE = 47.85                      # face of the architrave / frieze / tympanum
PITCH = math.radians(23.0)
BX, BZ0, BZ1, BTOP = 18.1, 21.1, 32.5, 28.5      # intermediate block

DATA = json.loads(r"""{"outline":[[24.67,-15.47],[24.55,-33.29],[-24.35,-33.03],[-24.02,-16.51],[-24.21,-16.26],[-26.88,-11.32],[-28.39,-6.73],[-29.05,-2.7],[-29.14,1.18],[-28.43,6.47],[-26.95,11.06],[-24.46,15.79],[-21.35,19.75],[-18.83,22.49],[-18.31,22.8],[-18.37,49.45],[-14.69,49.45],[-0.01,49.47],[18.3,49.5],[18.27,35.18],[18.26,33.31],[18.26,32.67],[18.25,30.42],[18.25,28.55],[18.23,25.1],[18.2,22.56],[19.5,21.58],[22.73,18.17],[25.15,14.67],[26.87,11.26],[28.29,7.04],[29.07,2.26],[29.0,-3.08],[28.05,-7.94],[25.93,-13.33],[24.86,-15.22]],"obelisk":[[3.27,85.26],[3.21,83.64],[1.64,83.7],[1.7,85.31]],"fountain":[[0.44,81.28],[0.65,80.75],[1.01,80.3],[1.5,79.98],[2.18,79.8],[2.45,79.79],[3.15,79.97],[3.47,80.16],[3.81,80.48],[4.02,80.79],[4.17,81.14],[5.45,81.1],[5.51,82.46],[6.06,82.68],[6.5,83.03],[6.83,83.52],[7.01,84.2],[7.01,84.47],[6.84,85.18],[6.65,85.49],[6.33,85.83],[6.02,86.04],[5.64,86.21],[5.69,87.4],[4.44,87.45],[4.23,88.01],[3.87,88.45],[3.38,88.78],[2.7,88.95],[2.43,88.96],[1.72,88.77],[1.41,88.58],[1.06,88.27],[0.85,87.94],[0.7,87.59],[-0.57,87.63],[-0.62,86.39],[-1.16,86.18],[-1.61,85.83],[-1.93,85.34],[-2.11,84.66],[-2.11,84.39],[-1.93,83.68],[-1.74,83.37],[-1.42,83.04],[-1.11,82.81],[-0.76,82.67],[-0.81,81.33]],"piazza":[[-38.3,50.18],[-32.35,50.41],[-18.23,50.33],[-14.7,50.36],[-0.03,50.45],[19.1,50.54],[20.86,50.52],[22.65,52.85],[23.72,57.2],[23.65,60.14],[22.49,78.45],[22.18,103.09],[22.14,106.22],[22.02,109.03],[21.96,111.85],[20.66,111.96],[19.48,111.98],[16.91,112.12],[6.97,112.62],[-4.83,113.21],[-8.3,113.38],[-10.92,113.52],[-13.68,113.65],[-14.5,104.52],[-15.62,90.75],[-16.62,80.82],[-19.92,82.18],[-25.0,84.29],[-29.48,86.15],[-33.95,87.99],[-36.16,88.91],[-37.78,89.46],[-41.79,90.8],[-43.13,91.25],[-43.08,86.43],[-43.15,84.33],[-43.2,82.07],[-43.29,79.48],[-38.08,79.38]]}""")


# ── Helpers ──────────────────────────────────────────────────────────────────
def tint(c, k=0.015):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def flip(m):
    m.f = m.f[:, ::-1]
    return m


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def both_x(ms):
    ms = [m for m in ms if m is not None]
    return ms + [mirror_x(m) for m in ms]


def orient(m, centre, out=True, xz_only=False):
    """Turn every triangle so that it faces away from (out) or towards a centre point (or the vertical axis)."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    d = (a + b + c) / 3 - np.asarray(centre, float)
    if xz_only:
        d[:, 1] = 0
    bad = (np.einsum("ij,ij->i", n, d) < 0) if out else (np.einsum("ij,ij->i", n, d) > 0)
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def plathe(prof, a0, a1, c, seg):
    """Part of a body of revolution, from angle a0 to a1 (radians, x = r cos a, z = r sin a)."""
    A = np.linspace(a0, a1, seg + 1)
    v, f = [], []
    for r, y in prof:
        v += [(r * math.cos(t), y, r * math.sin(t)) for t in A]
    n = seg + 1
    for i in range(len(prof) - 1):
        for j in range(seg):
            p, q = i * n + j, i * n + j + 1
            f += [(p, p + n, q + n), (p, q + n, q)]
    return Mesh(v, f, c)


def ring(prof, c, seg=96, skip=None):
    """A full ring (lathe) or, with skip=(a0, a1), the ring without that sector (where the block stands)."""
    if skip is None:
        return orient(lathe(prof, c, seg), (0, 0, 0), True, True)
    a0, a1 = skip
    span = 2 * math.pi - (a1 - a0)
    return orient(plathe(prof, a1, a1 + span, c, max(4, int(seg * span / (2 * math.pi)))), (0, 0, 0), True, True)


def vprism(poly, z0, z1, c):
    """A prism from a convex outline drawn in the (x, y) plane, from z0 to z1."""
    n = len(poly)
    if sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n)) < 0:
        poly = poly[::-1]
    V = [(x, y, z) for z in (z0, z1) for x, y in poly]
    F = [(n, n + i, n + i + 1) for i in range(1, n - 1)] + [(0, i + 1, i) for i in range(1, n - 1)]
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    return Mesh(V, F, c)


def seg_box(x0, y0, x1, y1, z0, z1, w, c):
    """A bar of width w from (x0, y0) to (x1, y1) in the (x, y) plane, between z0 and z1 (strokes, rakes)."""
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) or 1e-6
    nx, ny = -dy / L * w / 2, dx / L * w / 2
    return vprism([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)], z0, z1, c)


def to_bay(m, th, r=R_IN):
    """Local bay frame (u along the wall to the left of someone inside facing it, w outwards, y up) -> model."""
    ct, st = math.cos(th), math.sin(th)
    u, y, w = m.v[:, 0].copy(), m.v[:, 1].copy(), m.v[:, 2].copy()
    # outward e_w = (ct, st); tangent e_u = (-st, ct)
    m.v = np.stack([(r + w) * ct - u * st, y, (r + w) * st + u * ct], 1)
    return m


# ── Columns ──────────────────────────────────────────────────────────────────
def corinthian(x, z, y0, h, rb, shaft_c, cap_c=MARBLE, seg=14):
    """A Corinthian column: Attic base on a plinth, an unfluted shaft with entasis, a leafy bell and an abacus."""
    base_h, cap_h = 0.053 * h, 0.11 * h
    sh = h - base_h - cap_h
    rt = rb * 0.86
    out = [B(x - rb * 1.32, x + rb * 1.32, y0, y0 + base_h * 0.4, z - rb * 1.32, z + rb * 1.32, cap_c),
           lathe([(rb * 1.25, 0), (rb * 1.25, 0.25), (rb * 1.1, 0.45), (rb * 1.18, 0.6), (rb * 1.02, 0.85), (rb, 1.0)],
                 cap_c, seg).S(1, base_h * 0.6, 1).T(x, y0 + base_h * 0.4, z)]
    prof = [(rb * (1 - 0.14 * max(0.0, (t - 0.33) / 0.67) ** 1.6), t * sh) for t in np.linspace(0, 1, 5)]
    out.append(lathe(prof, tint(shaft_c, 0.02), seg).T(x, y0 + base_h, z))
    yb = y0 + base_h + sh
    bell = lathe([(rt, 0), (rt * 1.02, 0.2), (rt * 1.12, 0.45), (rt * 1.28, 0.7), (rt * 1.4, 0.85), (rt * 1.35, 1.0)],
                 cap_c, 16).S(1, cap_h * 0.85, 1)

    def leaves(v):
        a = np.arctan2(v[:, 2], v[:, 0])
        k = 1 + 0.10 * np.maximum(0, np.cos(8 * a)) * np.clip(v[:, 1] / (cap_h * 0.85), 0, 1) ** 0.5
        v[:, 0] *= k; v[:, 2] *= k
        return v
    out.append(bell.warp(leaves).T(x, yb, z))
    s = rt * 1.45
    out.append(B(x - s, x + s, yb + cap_h * 0.85, yb + cap_h, z - s, z + s, cap_c))
    for sx in (-1, 1):                                   # the corner volutes
        for sz in (-1, 1):
            out.append(sphere(rt * 0.22, cap_c, 6, 4).T(x + sx * s * 0.9, yb + cap_h * 0.72, z + sz * s * 0.9))
    return out


# ── The rotunda ──────────────────────────────────────────────────────────────
BLOCK_SKIP = (math.radians(90 - 39.6), math.radians(90 + 39.6))     # sector covered by the intermediate block


MORTAR, OLD_B = (0.70, 0.63, 0.55), (0.45, 0.35, 0.29)      # patches of mortar left on the brick; the oldest brick
STAIN = (0.40, 0.33, 0.28)
SHELL = (0.63, 0.57, 0.50)                                  # the covering of the dome, warm grey
NSEG = 90


def brick(u0, u1, y0, y1, w=0.0, cell=1.5):
    """Brickwork whose tone changes from place to place: bare brick, patches of mortar, dark runs under the cornices."""
    nu, ny = max(1, round((u1 - u0) / cell)), max(1, round((y1 - y0) / cell))
    U, Y = np.meshgrid(np.linspace(u0, u1, nu + 1), np.linspace(y0, y1, ny + 1))
    V = np.stack([U, Y, np.full(U.shape, float(w))], -1).reshape(-1, 3)
    P = A.put(V)
    m = np.clip((fbm(P, 0.16, 21, 3) - 0.52) * 5, 0, 1)[:, None]
    o = np.clip((fbm(P, 0.10, 8, 3) - 0.5) * 4, 0, 1)[:, None]
    d = np.clip(1 - (y1 - V[:, 1]) / 2.6, 0, 1)[:, None] * np.clip(fbm(P * (1, 0.15, 1), 0.5, 5, 2) * 1.6 - 0.3, 0, 1)[:, None]
    c = np.array(BRICK) * (1 - o) + np.array(OLD_B) * o
    c = c * (1 - 0.75 * m) + np.array(MORTAR) * 0.75 * m
    c = c * (1 - 0.6 * d) + np.array(STAIN) * 0.6 * d
    i = (np.arange(ny)[:, None] * (nu + 1) + np.arange(nu)).ravel()
    A.mesh("ladrillo", Mesh(V, np.concatenate([np.stack([i, i + 1, i + nu + 2], 1), np.stack([i, i + nu + 2, i + nu + 1], 1)]), c))


def drum():
    """Outer brick drum with its relieving arches and three cornices, the stepped rings and the dome with its oculus."""
    out = []
    w = 2 * R_OUT * math.tan(math.pi / NSEG) / 2 + 0.002
    tiers = [(FOUND, CORN[0]), (CORN[0] + 0.6, CORN[1]), (CORN[1] + 0.7, CORN[2])]
    for k in range(NSEG):
        ang = (k + 0.5) * 360 / NSEG
        fr = min(ang, 360 - ang) < 39.0
        rad = math.radians(ang)
        with A.at(ang, R_OUT * math.sin(rad), R_OUT * math.cos(rad)):
            if not fr:
                for y0, y1 in tiers:
                    brick(-w, w, y0, y1)
            for y0, h, pr in ((CORN[0], 0.6, 0.4), (CORN[1], 0.7, 0.55), (CORN[2], 0.8, 0.85)):
                if fr and y0 < 27:
                    continue
                top = y0 > 27
                e = pr * (1 if top or rng.random() < 0.7 else rng.uniform(0.35, 0.7))
                c = np.array(TRAV) * rng.uniform(0.86, 1.05)
                for (ya, wa), (yb, wb), q in (((y0, 0.0), (y0 + 0.15, pr * 0.3), 0.7), ((y0 + 0.15, pr * 0.3), (y0 + h * 0.62, pr * 0.32), 0.62), ((y0 + h * 0.62, pr * 0.32), (y0 + h * 0.62, e), 0.5),
                                              ((y0 + h * 0.62, e), (y0 + h, e), 1.0), ((y0 + h, e), (y0 + h, -0.5), 0.8)):
                    A.add("stone", [(-w * (1 + wa / R_OUT), ya, wa), (w * (1 + wa / R_OUT), ya, wa), (w * (1 + wb / R_OUT), yb, wb), (-w * (1 + wb / R_OUT), yb, wb)], c * q, (0, 0.4 if wb < wa else -0.4, 1))
                if y0 > 15:
                    for u in (-w * 0.5, w * 0.5):
                        A.bx("stone", u - 0.17, u + 0.17, y0 + h * 0.24, y0 + h * 0.62, pr * 0.3, pr * 0.86, np.array(MARBLE) * rng.uniform(0.9, 1.02), "xXZy")
    for k in range(16):                                         # relieving arches, and windows of the stairs inside the wall
        ang = 45 + (k + 0.5) * 270 / 16
        rad = math.radians(ang)
        with A.at(ang, (R_OUT + 0.0) * math.sin(rad), (R_OUT + 0.0) * math.cos(rad)):
            for y, r_, t in ((13.0, 3.3, 0.6), (22.6, 2.4, 0.5)):
                for q in np.linspace(0, math.pi, 17)[:-1] + math.pi / 32:         # voussoirs that follow the curve of the wall
                    p, u = r_ * math.cos(q), y + r_ * math.sin(q)
                    d = -(R_OUT - math.sqrt(R_OUT ** 2 - p * p)) + 0.07
                    c = np.array(BRICK_D) * (1.0 if int(round(q * 16 / math.pi - 0.5)) % 2 else 1.1)
                    a, b = r_ * math.pi / 32 * 1.02, t / 2
                    A.add("ladrillo", [(p + sx * math.sin(q) * a + sy * math.cos(q) * b, u - sx * math.cos(q) * a + sy * math.sin(q) * b, d) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], c, (0, 0, 1))
            for y in ((CORN[1] + 1.5,) if k % 2 else (CORN[0] + 1.6, CORN[1] + 1.5)):
                A.bx("stone", -0.55, 0.55, y - 0.2, y + 1.55, -0.2, 0.09, (0.88, 0.86, 0.80), "xXZYy")
                A.rect("stone", -0.36, 0.36, y, y + 1.35, DARK, 0.1)
    # the ledge above the top cornice, the stepped rings with their blocks, the dome
    yl = CORN[2] + 0.8
    out.append(orient(cap_annulus(STEPS[0][0], R_OUT + 0.3, yl, (0.66, 0.64, 0.61), NSEG), (0, -100, 0), True))
    prev_y = yl
    for i, (r, y) in enumerate(STEPS):
        for k in range(NSEG):
            a0, a1 = (2 * math.pi * (k + q) / NSEG for q in (0, 1))
            c = np.array(BRICK_D if i == 0 else SHELL) * rng.uniform(0.84, 1.08)
            A.add("plaster", [(r * math.cos(a0), prev_y, r * math.sin(a0)), (r * math.cos(a1), prev_y, r * math.sin(a1)), (r * math.cos(a1), y, r * math.sin(a1)), (r * math.cos(a0), y, r * math.sin(a0))],
                  c * 0.88, (math.cos(a0), 0, math.sin(a0)))
            if i + 1 < len(STEPS):
                q = STEPS[i + 1][0]
                A.add("plaster", [(r * math.cos(a0), y, r * math.sin(a0)), (r * math.cos(a1), y, r * math.sin(a1)), (q * math.cos(a1), y, q * math.sin(a1)), (q * math.cos(a0), y, q * math.sin(a0))], c * 1.06, (0, 1, 0))
        prev_y = y
    phi0, phi1 = math.asin((STEPS[-1][1] - DOME_C) / DOME_R), math.acos(4.6 / DOME_R)
    ph = np.linspace(phi0, phi1, 12)
    P = lambda p, a, e=0.0: ((DOME_R + e) * math.cos(p) * math.cos(a), DOME_C + (DOME_R + e) * math.sin(p), (DOME_R + e) * math.cos(p) * math.sin(a))      # noqa: E731
    for k in range(NSEG):                                       # sheets of the covering, each of its own tone, and their seams
        a0, a1 = 2 * math.pi * k / NSEG, 2 * math.pi * (k + 1) / NSEG
        kc = rng.uniform(0.86, 1.08)
        for p0, p1 in zip(ph, ph[1:]):
            A.add("plaster", [P(p0, a0), P(p0, a1), P(p1, a1), P(p1, a0)], np.array(SHELL) * kc * rng.uniform(0.97, 1.03), P((p0 + p1) / 2, (a0 + a1) / 2, -DOME_C * 0))
        if k % 3 == 0:
            for p0, p1 in zip(ph[::2], ph[2::2]):
                s = 0.09
                A.add("plaster", [P(p0, a0 - s / 16, 0.07), P(p0, a0 + s / 16, 0.07), P(p1, a0 + s / 9, 0.07), P(p1, a0 - s / 9, 0.07)], np.array(SHELL) * 0.72, P(p0, a0))
    a = math.radians(90 - 195)                                    # the steps up to the oculus, on the south
    ca, sa = math.cos(a), math.sin(a)
    with A.at(195):
        for r0, y0, r1, y1 in [(s0[0], s0[1], s1[0], s1[1]) for s0, s1 in zip([(26.4, yl)] + STEPS[:-1], STEPS)]:
            for q in range(3):
                A.bx("plaster", -0.6, 0.6, y0, y0 + (y1 - y0) * (q + 1) / 3, r1, r0 - (r0 - r1) * q / 3 + 0.3, np.array(SHELL) * 1.12, "xXZY")
        n = 38
        for p0, p1 in zip(np.linspace(phi0, phi1, n + 1), np.linspace(phi0, phi1, n + 1)[1:]):
            r0, r1, y1 = DOME_R * math.cos(p0), DOME_R * math.cos(p1), DOME_C + DOME_R * math.sin(p1)
            A.bx("plaster", -0.55, 0.55, y1 - 0.7, y1 + 0.1, r1 - 0.1, r0 + 0.05, np.array(SHELL) * 1.12, "xXZY")
    # the oculus: bronze lip on top and its inner face down to the inner shell
    y_in = Y_SPRING + math.sqrt(R_IN ** 2 - R_OC ** 2)
    out.append(orient(lathe([(R_OC, y_in), (R_OC, 45.35)], BRONZE, 48), (0, 0, 0), False, True))
    out.append(orient(cap_annulus(R_OC, 4.75, 45.35, BRONZE, 48), (0, -100, 0), True))
    out.append(orient(lathe([(4.75, 44.85), (4.75, 45.35)], BRONZE, 48), (0, 0, 0), True, True))
    return merge(out)


def cap_annulus(r0, r1, y, c, seg):
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    v = [(r0 * math.cos(t), y, r0 * math.sin(t)) for t in a] + [(r1 * math.cos(t), y, r1 * math.sin(t)) for t in a]
    f = []
    for i in range(seg):
        j = (i + 1) % seg
        f += [(i, seg + i, seg + j), (i, seg + j, j)]
    return Mesh(v, f, c)


def rear_annex():
    """The brick mass against the back of the rotunda (towards the Basilica of Neptune): its niches, the remains of the
    marble order, the ends sloping down to the drum and the two channels of ribbed roof between them."""
    y1 = 14.8
    with A.at(180, 0, -33.3):
        al = [A.op(u, wd, 1.2 if wd < 5 else 0.0, t, r) for u, wd, t, r in ((-19.5, 2.0, 5.2, 0), (-14.0, 2.2, 5.6, 1.1), (-8.5, 3.0, 6.0, 0), (0.0, 6.0, 10.4, 3.0), (8.5, 3.0, 6.0, 0), (14.0, 2.2, 5.6, 1.1), (19.5, 2.0, 5.2, 0))]
        A.wall("ladrillo", -24.5, 24.5, FOUND, y1, BRICK, 0.0, al, 5)
        for o in al:
            A.recess("ladrillo", o, 0.7 if o[1] < 5 else 1.6, BRICK_D, OLD_B, n=5)
            if o[4] == 0:
                A.band("ladrillo", A.op(o[0], o[1] + 1.4, o[3] + 1.0, o[3] + 1.0 + (o[1] + 1.4) / 2, (o[1] + 1.4) / 2), 0.5, MORTAR, 0.05, n=5)
            else:
                A.band("ladrillo", o, 0.5, MORTAR, 0.05, n=5)
        for a, b in ((-24.8, -11.0), (4.5, 12.5), (17.0, 24.8)):        # what is left of the entablature of the Basilica of Neptune
            for ya, yb, w, c in ((11.6, 12.4, 0.5, TRAV), (12.4, 13.0, 0.4, MARBLE), (13.0, 13.4, 1.0, MARBLE)):
                A.bx("stone", a, b, ya, yb, 0, w, c, "xXZYy")
        for u in (-22.5, -11.6, 5.2, 11.8, 23.0):
            t = (11.6 if u < -10 or u > 20 else rng.uniform(2.5, 5))
            A.column("stone", u, 1.1, 0.0, t, 0.52, (0.82, 0.79, 0.73), "corinthian" if t > 11 else "tuscan", 12, flutes=True)
        A.up("ladrillo", [(-24.5, y1, 0), (24.5, y1, 0), (24.5, y1, -0.8), (-24.5, y1, -0.8)], MORTAR)
    z = lambda x: -math.sqrt(max(R_OUT ** 2 - x * x, 0)) + 0.4          # noqa: E731
    X = np.linspace(-23.5, 23.5, 15)
    for a, b in zip(X, X[1:]):                                         # the roof between the back wall and the drum
        A.up("ladrillo", [(a, 14.0, -32.5), (b, 14.0, -32.5), (b, 14.0, z(b)), (a, 14.0, z(a))], np.array((0.52, 0.42, 0.35)) * rng.uniform(0.92, 1.06))
    for s in (-1, 1):
        x = s * 24.5
        zz = -math.sqrt(R_OUT ** 2 - 24.5 ** 2) - 0.0
        with A.at(90 * s, x, 0):
            f = (lambda q: -s * q)                                      # model z -> u on this wall
            U = sorted((f(-33.3), f(zz)))
            H = {f(-33.3): 17.6, f(zz): 12.6}
            A.wall("ladrillo", U[0], U[1], FOUND, 0, BRICK, 0.0, [A.op(f(-24.5), 1.7, 6.2, 7.8, 0.35), A.op(f(-29), 1.2, 1.4, 3.4, 0.0)], 3, lambda u: float(np.interp(u, U, [H[q] for q in U])))
            for o in (A.op(f(-24.5), 1.7, 6.2, 7.8, 0.35), A.op(f(-29), 1.2, 1.4, 3.4, 0.0)):
                A.recess("ladrillo", o, 0.6, BRICK_D, DARK, n=3)
            for u, y, r_ in ((f(-24.0), 4.6, 4.6),):
                A.band("ladrillo", A.op(u, 2 * r_, y, y + r_, r_), 0.6, MORTAR, 0.05, n=7)
            A.add("stone", [(U[0], H[U[0]], 0.15), (U[1], H[U[1]], 0.15), (U[1], H[U[1]], -1.0), (U[0], H[U[0]], -1.0)], TRAV, (0, 1, 0))
        with A.at(-90 * s, x - s * 1.0, 0):
            U = sorted((s * -33.3, s * zz)); H = {s * -33.3: 17.6, s * zz: 12.6}
            A.flat("ladrillo", [(U[0], 13.0), (U[1], 13.0), (U[1], max(H[U[1]], 13.0)), (U[0], max(H[U[0]], 13.0))], BRICK_D)
        with A.at(180, 0, -33.3):
            a, b = sorted((s * 24.5, s * 23.5))
            A.rect("ladrillo", a, b, y1, 17.6, BRICK)


# ── Interior ─────────────────────────────────────────────────────────────────
BAYS = [(90, "door"), (135, "rect"), (180, "semi"), (225, "rect"), (270, "apse"), (315, "rect"), (0, "semi"), (45, "rect")]
HALF = 3.75                          # half-width of an exedra
BAY_HA = math.asin(HALF / R_IN)      # its half-angle on the wall
Y_ENT0, Y_ENT1 = 9.6, 11.0           # interior entablature of the lower order
Y_ATT = 21.2                         # cornice at the springing of the dome


def interior():
    out = []
    W0 = R_IN * math.cos(BAY_HA) - R_IN          # the chord of a bay, in w (−0.33)
    # lower wall between the bays
    for k, (deg, kind) in enumerate(BAYS):
        a = math.radians(deg) + BAY_HA
        b = math.radians(deg + 45) - BAY_HA
        out.append(orient(plathe([(R_IN, FLOOR), (R_IN, Y_ENT1)], a, b, WALL_I, 10), (0, 0, 0), False, True))
    # upper wall (attic) and the cornice at the springing
    out.append(orient(lathe([(R_IN, Y_ENT1), (R_IN, Y_ATT)], ATTIC_I, 96), (0, 0, 0), False, True))
    out.append(orient(lathe([(R_IN, Y_ATT), (R_IN - 0.5, Y_ATT + 0.5), (R_IN - 0.55, Y_ATT + 0.8), (R_IN, Y_SPRING)],
                            MARBLE, 96), (0, 0, 0), False, True))
    # blind windows of the attic (porphyry frames)
    for k in range(16):
        a = math.radians(k * 22.5 + 11.25)
        out.append(to_bay(B(-1.15, 1.15, 14.2, 18.0, -0.05, 0.0, PORPH), a))
        out.append(to_bay(B(-0.85, 0.85, 14.5, 17.7, -0.08, -0.05, PAVO), a))
    for k in range(32):                                                          # pilaster strips
        a = math.radians(k * 11.25)
        out.append(to_bay(B(-0.3, 0.3, Y_ENT1 + 0.5, Y_ATT - 0.2, -0.06, 0.0, (0.80, 0.70, 0.55)), a))
    # entablature of the lower order (not across the door and the apse)
    for deg, kind in BAYS:
        a = math.radians(deg) + (BAY_HA if kind in ("door", "apse") else -BAY_HA)
        b = math.radians(deg + 45) - (BAY_HA if dict(BAYS).get((deg + 45) % 360) in ("door", "apse") else -BAY_HA)
        prof = [(R_IN - 0.3, Y_ENT0), (R_IN - 0.3, Y_ENT1 - 0.4), (R_IN - 0.6, Y_ENT1 - 0.15), (R_IN - 0.6, Y_ENT1), (R_IN, Y_ENT1)]
        out.append(orient(plathe(prof, a, b, MARBLE, 12), (0, 0, 0), False, True))
    # the exedrae
    for deg, kind in BAYS:
        th = math.radians(deg)
        ms = []
        if kind == "door":
            continue
        top = Y_ENT0 if kind != "apse" else 15.5
        if kind in ("semi", "apse"):
            rr = HALF
            arc = plathe([(rr, FLOOR), (rr, top)], math.pi, 2 * math.pi, WALL_I, 16)
            arc.v[:, 2] *= -1                                             # bulge outwards (+w)
            ms.append(arc)
            if kind == "apse":                                           # half dome of the apse
                hd = lathe([(rr * math.cos(p), rr * math.sin(p)) for p in np.linspace(0, math.pi / 2, 6)], WALL_I, 16)
                hd = half_keep(hd, hd.v[:, 2] >= -1e-6)
                ms.append(hd.T(0, top, 0))
            else:
                ms.append(half_disc(rr, top, WALL_I))
            ms.append(cap_rect(-rr, rr, W0, 0.0, FLOOR + 0.02, (0.80, 0.76, 0.68)))
        else:
            D = 3.0
            ms += [B(-HALF, HALF, FLOOR, top, D, D + 0.01, WALL_I),
                   B(-HALF - 0.01, -HALF, FLOOR, top, W0, D, WALL_I),
                   B(HALF, HALF + 0.01, FLOOR, top, W0, D, WALL_I),
                   B(-HALF, HALF, top, top + 0.01, W0, D, WALL_I),
                   B(-HALF, HALF, FLOOR, FLOOR + 0.02, W0, D, (0.80, 0.76, 0.68))]
            ms.append(B(-1.4, 1.4, FLOOR + 2.6, FLOOR + 6.4, D - 0.05, D, PORPH))        # a statue panel
        if kind == "apse":                                               # opening above the entablature line
            ms.append(B(-HALF, HALF, top, top + 0.01, W0, 0.0, WALL_I))
            for s in (-1, 1):
                ms += corinthian(s * (HALF + 0.55), W0 - 0.55, FLOOR, 9.0, 0.5, (0.86, 0.74, 0.46))
        else:
            for s in (-1, 1):
                ms += corinthian(s * 1.25, W0, FLOOR, 9.0, 0.5, (0.86, 0.74, 0.46) if kind == "semi" else PAVO)
            ms.append(B(-HALF, HALF, Y_ENT0, Y_ENT1, W0 - 0.3, W0 + 0.2, MARBLE))
        for m in ms:
            out.append(to_bay(m, th))
    # entrance passage: side walls, ceiling, the inner face of the bronze door
    zi = R_IN * math.cos(BAY_HA)
    out += [B(-HALF - 0.01, -HALF, FLOOR, 11.0, zi, 29.9, WALL_I), B(HALF, HALF + 0.01, FLOOR, 11.0, zi, 29.9, WALL_I),
            B(-HALF, HALF, 11.0, 11.01, zi, 29.9, WALL_I), B(-HALF, HALF, FLOOR, FLOOR + 0.02, zi, 29.9, PAVO)]
    # aediculae on the piers
    for k in range(8):
        a = math.radians(k * 45 + 22.5)
        out += [to_bay(m, a) for m in aedicula(k % 2 == 0)]
    out += floor()
    return merge(out)


def half_keep(m, keep):
    """Drop the triangles that use a vertex not in keep."""
    ok = keep[m.f].all(1)
    m.f = m.f[ok]
    return m


def half_disc(r, y, c):
    a = np.linspace(0, math.pi, 13)
    v = [(0.0, y, 0.0)] + [(r * math.cos(t), y, r * math.sin(t)) for t in a]
    f = [(0, i + 1, i + 2) for i in range(12)]
    return Mesh(v, f, c)


def cap_rect(x0, x1, z0, z1, y, c):
    return B(x0, x1, y - 0.01, y, z0, z1, c)


def aedicula(tri):
    """A small shrine on a pier: podium, two columns, entablature and a triangular or segmental pediment."""
    W0 = -0.9
    out = [B(-1.6, 1.6, FLOOR, FLOOR + 1.9, W0 - 1.1, 0.0, WALL_I),
           B(-1.7, 1.7, FLOOR + 1.9, FLOOR + 2.1, W0 - 1.2, 0.0, MARBLE)]
    for s in (-1, 1):
        out += corinthian(s * 1.15, W0 - 0.75, FLOOR + 2.1, 3.4, 0.2, PORPH if tri else (0.86, 0.74, 0.46), seg=8)
    y = FLOOR + 5.5
    out.append(B(-1.6, 1.6, y, y + 0.6, W0 - 1.1, 0.0, MARBLE))
    if tri:
        out.append(vprism([(-1.7, y + 0.6), (1.7, y + 0.6), (0, y + 1.5)], W0 - 1.2, 0.0, MARBLE))
    else:
        out.append(vprism([(1.7 * math.cos(t), y + 0.6 + 0.9 * math.sin(t)) for t in np.linspace(0, math.pi, 9)],
                          W0 - 1.2, 0.0, MARBLE))
    out.append(B(-1.0, 1.0, FLOOR + 2.3, FLOOR + 5.3, -0.06, 0.0, DARK))       # the shrine's niche
    return out


def floor():
    """Pavement of the rotunda: squares of porphyry and granite with inset circles and squares, giallo bands."""
    out = [orient(cap_disc(R_IN, FLOOR, FLOOR_B, 96), (0, -100, 0), True)]
    s = 2.6
    n = int(R_IN / s) + 1
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, z = i * s, j * s
            if math.hypot(abs(x) + s / 2, abs(z) + s / 2) > R_IN - 0.3:
                continue
            even = (i + j) % 2 == 0
            out.append(B(x - s * 0.42, x + s * 0.42, FLOOR, FLOOR + 0.015, z - s * 0.42, z + s * 0.42, GRAN_F if even else PAVO))
            if even:
                c = cyl(s * 0.33, s * 0.33, 0.03, PORPH, 12).T(x, FLOOR, z)
                out.append(c)
            else:
                out.append(B(x - s * 0.24, x + s * 0.24, FLOOR, FLOOR + 0.03, z - s * 0.24, z + s * 0.24, GRAN_F))
    return out


def cap_disc(r, y, c, seg):
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    v = [(0.0, y, 0.0)] + [(r * math.cos(t), y, r * math.sin(t)) for t in a]
    f = [(0, 1 + (i + 1) % seg, 1 + i) for i in range(seg)]
    return Mesh(v, f, c)


def inner_dome():
    """The coffered inner shell: 5 rings of 28 coffers between ribs, a plain band up to the oculus."""
    out = []
    R, D = R_IN, 0.5
    rows = [(4, 15), (17, 27), (29, 38), (40, 48), (50, 57)]
    phi_oc = math.acos(R_OC / R)

    def P(th, ph, r):
        return (r * math.cos(ph) * math.cos(th), Y_SPRING + r * math.sin(ph), r * math.cos(ph) * math.sin(th))

    def patch(t0, t1, p0, p1, r, c, nt=1, np_=1):
        v, f = [], []
        for i in range(np_ + 1):
            for j in range(nt + 1):
                v.append(P(t0 + (t1 - t0) * j / nt, p0 + (p1 - p0) * i / np_, r))
        for i in range(np_):
            for j in range(nt):
                a = i * (nt + 1) + j
                f += [(a, a + 1, a + nt + 2), (a, a + nt + 2, a + nt + 1)]
        return Mesh(v, f, c)

    def side(pts, c):
        return Mesh(pts, [(0, 1, 2), (0, 2, 3)], c)

    # plain parts: below the first row, the bands between the rows, and above the last row to the oculus
    bands = [(0, rows[0][0])] + [(rows[i][1], rows[i + 1][0]) for i in range(4)] + [(rows[-1][1], math.degrees(phi_oc))]
    for p0, p1 in bands:
        nphi = max(1, int((p1 - p0) / 4))
        out.append(patch(0, 2 * math.pi, math.radians(p0), math.radians(p1), R, DOME_I, 112, nphi))
    dt = 2 * math.pi / 28
    rib = math.radians(2.6)
    for p0d, p1d in rows:
        p0, p1 = math.radians(p0d), math.radians(p1d)
        for k in range(28):
            t0 = k * dt
            out.append(patch(t0, t0 + rib, p0, p1, R, DOME_I, 1, 2))                      # meridian rib
            a, b = t0 + rib, t0 + dt
            out.append(patch(a, b, p0, p1, R + D, tint(COFFER, 0.02), 2, 2))              # recessed coffer
            out.append(side([P(a, p0, R), P(b, p0, R), P(b, p0, R + D), P(a, p0, R + D)], COFFER))
            out.append(side([P(a, p1, R), P(b, p1, R), P(b, p1, R + D), P(a, p1, R + D)], COFFER))
            out.append(side([P(a, p0, R), P(a, p1, R), P(a, p1, R + D), P(a, p0, R + D)], COFFER))
            out.append(side([P(b, p0, R), P(b, p1, R), P(b, p1, R + D), P(b, p0, R + D)], COFFER))
    m = merge(out)
    return orient(m, (0, Y_SPRING, 0), False)


# ── Intermediate block and portico ───────────────────────────────────────────
def block():
    out = []
    zf = BZ1
    # side walls (no back wall: it lies inside the drum), top
    for s in (-1, 1):
        with A.at(90 * s, s * BX, 0):
            u = sorted((-s * BZ0, -s * zf))
            brick(*u, FOUND, CORN[0]); brick(*u, CORN[0], CORN[1]); brick(*u, CORN[1], BTOP)
    out.append(B(-BX, BX, BTOP - 0.01, BTOP, BZ0, zf, (0.66, 0.62, 0.56)))
    out.append(B(-BX - 0.5, BX + 0.5, BTOP - 0.8, BTOP, BZ0 + 0.6, zf + 0.5, MARBLE))           # top cornice
    for s in (-1, 1):                                                                        # side cornices
        out.append(B(min(s * BX, s * (BX + 0.7)), max(s * BX, s * (BX + 0.7)), Y_FRIEZE, Y_CORN, BZ0 + 0.9, zf, MARBLE))
        out.append(B(min(s * BX, s * (BX + 0.4)), max(s * BX, s * (BX + 0.4)), CORN[1], CORN[1] + 0.7, BZ0 + 0.9, zf, TRAV))
        out.append(B(min(s * BX, s * (BX + 0.3)), max(s * BX, s * (BX + 0.3)), CORN[0], CORN[0] + 0.6, BZ0 + 0.9, zf, TRAV))
    # front face above the portico ceiling: brick, with the second pediment in relief
    with A.at(0, 0, zf):
        brick(-BX, BX, Y_ARCH, BTOP - 0.8)
    y_b, apex = 20.6, 28.0
    for s in (-1, 1):
        out.append(seg_box(s * BX, y_b, 0.0, apex, zf, zf + 0.6, 0.7, TRAV))
    out.append(B(-BX, BX, y_b - 0.6, y_b, zf, zf + 0.55, TRAV))
    # front face inside the portico (y 0.6–15.85): marble, with the two great niches and the door
    zb = 29.9                       # plane of the door and the back of the front layer
    for x0, x1 in ((-BX, -13.85), (-8.65, -2.6), (2.6, 8.65), (13.85, BX)):
        out.append(B(x0, x1, FLOOR, Y_ARCH, zb, zf, TRAV))
    out.append(B(-2.6, 2.6, 8.6, Y_ARCH, zb, zf, TRAV))                     # over the door
    out.append(B(-2.6, 2.6, 8.15, 10.6, zf - 0.2, zf + 0.05, (0.20, 0.18, 0.15)))   # the bronze grille
    for s in (-1, 1):                                                     # niches (statues of Augustus and Agrippa)
        cx = s * 11.25
        rr = 2.6
        semi = plathe([(rr, FLOOR), (rr, 10.5)], math.pi, 2 * math.pi, (0.74, 0.69, 0.60), 14).T(cx, 0, zf)
        out.append(semi)
        hd = lathe([(rr * math.cos(p), rr * math.sin(p)) for p in np.linspace(0, math.pi / 2, 6)], (0.74, 0.69, 0.60), 16)
        hd = half_keep(hd, hd.v[:, 2] <= 1e-6).T(cx, 10.5, zf)
        out.append(hd)
        out.append(B(cx - rr, cx + rr, 10.5 + rr, Y_ARCH, zb, zf, TRAV))
        out.append(B(cx - rr, cx + rr, FLOOR, FLOOR + 0.02, zf - rr, zf, (0.80, 0.76, 0.68)))
        out.append(B(cx - 1.0, cx + 1.0, FLOOR, FLOOR + 1.3, zf - 1.9, zf - 0.7, TRAV))     # empty pedestal
    out.append(B(-2.225, 2.225, FLOOR, FLOOR + 7.53, zb - 0.01, zb + 0.01, BRONZE))       # the bronze doors
    out.append(B(-0.03, 0.03, FLOOR, FLOOR + 7.53, zb + 0.01, zb + 0.04, DARK))
    for x0, x1 in ((-2.6, -2.225), (2.225, 2.6)):
        out.append(B(x0, x1, FLOOR, 8.6, zb - 0.01, zb + 0.01, TRAV))
    out.append(B(-2.6, 2.6, FLOOR + 7.53, 8.6, zb - 0.01, zb + 0.01, TRAV))
    for s in (-1, 1):                                                     # door frame on the portico side
        out.append(B(s * 2.6 - 0.35, s * 2.6 + 0.35, FLOOR, 9.0, zf, zf + 0.3, MARBLE))
    out.append(B(-2.95, 2.95, 9.0, 9.6, zf, zf + 0.4, MARBLE))
    for x in (-15.75, -6.75, 6.75, 15.75):                                # pilasters answering the columns
        out.append(B(x - 0.7, x + 0.7, FLOOR, Y_CAP, zf, zf + 0.25, MARBLE))
    out.append(B(-BX, BX, Y_CAP, Y_ARCH, zf, zf + 0.25, MARBLE))
    return merge(out)


GLYPHS = {
    "M": [[(0, 0), (0, 1), (0.5, 0.3), (1, 1), (1, 0)]],
    "A": [[(0, 0), (0.5, 1), (1, 0)], [(0.22, 0.38), (0.78, 0.38)]],
    "G": [[(0.92, 0.82), (0.55, 1), (0.15, 0.85), (0, 0.5), (0.15, 0.15), (0.55, 0), (0.92, 0.15), (0.92, 0.45), (0.58, 0.45)]],
    "R": [[(0, 0), (0, 1), (0.68, 1), (0.88, 0.86), (0.88, 0.64), (0.68, 0.5), (0, 0.5)], [(0.42, 0.5), (0.92, 0)]],
    "I": [[(0.5, 0), (0.5, 1)]],
    "P": [[(0, 0), (0, 1), (0.68, 1), (0.88, 0.86), (0.88, 0.64), (0.68, 0.5), (0, 0.5)]],
    "L": [[(0, 1), (0, 0), (0.8, 0)]],
    "F": [[(0, 0), (0, 1), (0.85, 1)], [(0, 0.52), (0.65, 0.52)]],
    "C": [[(0.92, 0.82), (0.55, 1), (0.15, 0.85), (0, 0.5), (0.15, 0.15), (0.55, 0), (0.92, 0.18)]],
    "O": [[(0.5, 1), (0.12, 0.85), (0, 0.5), (0.12, 0.15), (0.5, 0), (0.88, 0.15), (1, 0.5), (0.88, 0.85), (0.5, 1)]],
    "S": [[(0.88, 0.85), (0.5, 1), (0.12, 0.86), (0.12, 0.62), (0.5, 0.5), (0.88, 0.38), (0.88, 0.14), (0.5, 0), (0.1, 0.14)]],
    "T": [[(0, 1), (1, 1)], [(0.5, 1), (0.5, 0)]],
    "E": [[(0.85, 1), (0, 1), (0, 0), (0.85, 0)], [(0, 0.52), (0.65, 0.52)]],
    "V": [[(0, 1), (0.5, 0), (1, 1)]],
}


def inscription(text="M·AGRIPPA·L·F·COS·TERTIVM·FECIT", y0=16.0, h=0.85, z=Z_FACE + 0.02, width=20.2):
    """The bronze letters of the frieze (now copies, 1897), as strokes."""
    adv = {ch: (0.45 if ch == "·" else (0.5 if ch == "I" else 0.95 if ch == "M" else 0.85)) for ch in set(text)}
    total = sum(adv[ch] for ch in text)
    s = width / total
    x = -width / 2
    out = []
    for ch in text:
        w = adv[ch] * s
        if ch == "·":
            out.append(B(x + w / 2 - 0.07, x + w / 2 + 0.07, y0 + h * 0.45, y0 + h * 0.6, z, z + 0.05, BRONZE))
        else:
            gw = w * 0.78
            for stroke in GLYPHS[ch]:
                for (u0, v0), (u1, v1) in zip(stroke[:-1], stroke[1:]):
                    # seen from +z, +x is to the right: the text runs towards +x
                    out.append(seg_box(x + (w - gw) / 2 + u0 * gw, y0 + v0 * h, x + (w - gw) / 2 + u1 * gw, y0 + v1 * h,
                                       z, z + 0.05, 0.1, BRONZE))
        x += w
    return out


def side_run(u0, u1, w, ends=0.0, drop=0.0):
    """The entablature of the portico along one side: three fasciae, frieze, dentils, modillions and corona."""
    m = np.array(MARBLE)
    pf = [(Y_CAP, w), (Y_CAP + 0.36, w), (Y_CAP + 0.36, w + 0.06), (Y_CAP + 0.72, w + 0.06), (Y_CAP + 0.72, w + 0.12), (Y_ARCH - 0.12, w + 0.12), (Y_ARCH, w + 0.24), (Y_ARCH, w + 0.02),
          (Y_FRIEZE - 0.02, w + 0.02), (Y_FRIEZE + 0.1, w + 0.2), (Y_FRIEZE + 0.3, w + 0.26), (Y_FRIEZE + 0.3, w + 0.95), (Y_CORN - 0.22, w + 0.98), (Y_CORN, w + 1.12), (Y_CORN, w - 0.5)]
    cs = [0.94, 0.8, 0.97, 0.8, 1.0, 1.04, 0.7, 0.93, 0.8, 0.95, 0.55, 1.02, 1.05, 0.8]
    for (ya, wa), (yb, wb), c in zip(pf, pf[1:], cs):
        ea, eb = ends * (wa - w), ends * (wb - w)
        A.add("stone", [(u0 - ea, ya, wa), (u1 + ea, ya, wa), (u1 + eb, yb, wb), (u0 - eb, yb, wb)], m * c, (0, -(wb - wa), yb - ya + 1e-4))
    n = int((u1 - u0) / 0.62)
    for k in range(n):
        u = u0 + (k + 0.5) * (u1 - u0) / n
        A.bx("stone", u - 0.14, u + 0.14, Y_FRIEZE + 0.3 - 0.24, Y_FRIEZE + 0.3, w + 0.2, w + 0.82, m, "xXZy")


def portico():
    out = []
    # stylobate, steps (front and sides), paving
    A.bx("stone", -17.1, 17.1, FOUND, FLOOR, BZ1 - 0.5, 48.1, (0.78, 0.76, 0.71))
    for k in range(3):
        d = 0.47 * (k + 1)
        A.bx("stone", -17.1 - d, 17.1 + d, FOUND, FLOOR - 0.2 * (k + 1), BZ1, 48.1 + d, tint((0.80, 0.78, 0.73)), "xXZY")
    for i, x in enumerate(np.linspace(-15.75, 15.75, 8)[:-1]):       # its floor of discs and squares of granite
        for j, z in enumerate((35.2, 40.3, 44.8)):
            c = (GRAN_G, GRAN_R)[(i + j) % 2]
            if (i + j) % 2:
                a = np.linspace(0, 2 * math.pi, 17)[:-1]
                A.up("stone", [(x + 2.25 + 1.3 * math.cos(t), FLOOR + 0.03, z + 1.3 * math.sin(t)) for t in a], c)
            else:
                A.up("stone", [(x + 2.25 + a * 1.25, FLOOR + 0.03, z + b * 1.25) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], c)
    # columns: grey in front, pink behind the 1st, 3rd, 6th and 8th
    for z, xs, c in ((ROWS_Z[0], COLX, GRAN_G), (ROWS_Z[1], (-15.75, -6.75, 6.75, 15.75), GRAN_R), (ROWS_Z[2], (-15.75, -6.75, 6.75, 15.75), GRAN_R)):
        for x in xs:
            c_ = GRAN_R if x > 15 and z > 45 else c                     # the west... east corner was made good with a pink shaft
            A.column("marmol", x, z, FLOOR, Y_CAP, 0.743, tint(c_, 0.03), "corinthian", 18, "stone", MARBLE)
    zb = BZ1
    with A.at(0):
        side_run(-16.5, 16.5, Z_FACE, 1)
        A.rect("stone", -16.5, 16.5, Y_CORN - 0.02, Y_CORN, MARBLE, Z_FACE)
    for s in (-1, 1):
        with A.at(90 * s, s * 16.5, 0):
            side_run(*sorted((-s * zb, -s * Z_FACE)), 0.0, 0)
            e = -s * Z_FACE                                             # it meets the front one in a square corner
            A.bx("stone", *sorted((e, e - s * 1.12)), Y_FRIEZE + 0.3, Y_CORN, 0.2, 1.12, MARBLE, "xXZYy")
    out.append(B(-16.45, 16.45, Y_CAP, Y_ARCH, ROWS_Z[0] - 0.75, Z_FACE - 0.1, MARBLE))
    for x in (-15.75, -6.75, 6.75, 15.75):
        out.append(B(x - 0.75, x + 0.7, Y_CAP, Y_ARCH, zb, Z_FACE - 0.1, MARBLE))
    out.append(B(-16.45, 16.45, Y_ARCH, Y_CORN, zb, Z_FACE - 0.1, CEIL))
    for z in np.arange(zb + 1.2, Z_FACE - 1.5, 2.4):                     # the timbers of its roof
        A.bx("madera", -16.4, 16.4, Y_ARCH - 0.42, Y_ARCH, z, z + 0.35, (0.36, 0.27, 0.20), "zZy")
    out += inscription()
    # pediment: raking cornices, tympanum with the holes of the lost bronze
    k_ = math.tan(PITCH)
    e0 = Y_CORN + 0.02
    apex = e0 + 17.62 * k_
    with A.at(0, 0, Z_FACE):
        A.pediment("stone", 17.62, e0, apex, MARBLE, 1.12, 1.25, 26)
    for s in (-1, 1):
        for k in range(46):
            u = rng.uniform(0.4, 15.0); v = rng.uniform(0.3, max(0.31, (15.6 - u) * k_ - 0.6))
            if v > 0.35:
                out.append(B(s * u - 0.08, s * u + 0.08, Y_CORN + v, Y_CORN + v + 0.16, Z_FACE, Z_FACE + 0.02, (0.33, 0.30, 0.27)))
    for y in (19.4, 20.9, 22.4):                                          # joints of its blocks
        h = (apex - 1.25 - y) / k_ - 1.0
        out.append(B(-h, h, y, y + 0.05, Z_FACE, Z_FACE + 0.015, (0.58, 0.55, 0.50)))
    # roof: courses of tiles and their covers
    zf = Z_FACE + 0.9
    for s in (-1, 1):
        n = 34
        for i in range(n):
            x0, x1 = 17.62 * i / n, 17.62 * (i + 1) / n
            m0, m1 = apex - x0 * k_, apex - x1 * k_
            Z = np.linspace(zb, zf, 9)
            for a, b in zip(Z, Z[1:]):
                A.add("teja", [(s * x0, m0, a), (s * x1, m1 + 0.09, a), (s * x1, m1 + 0.09, b), (s * x0, m0, b)], np.array((0.46, 0.39, 0.33)) * rng.uniform(0.82, 1.14), (0, 1, 0))
            A.add("teja", [(s * x1, m1, zb), (s * x1, m1 + 0.09, zb), (s * x1, m1 + 0.09, zf), (s * x1, m1, zf)], (0.36, 0.30, 0.26), (s, 0, 0))
        for j in range(26):                                               # covers, down the slope
            z = zb + 0.3 + j * (zf - zb - 0.6) / 25
            A.add("teja", [(0, apex + 0.12, z - 0.09), (s * 17.62, e0 + 0.2, z - 0.09), (s * 17.62, e0 + 0.2, z + 0.09), (0, apex + 0.12, z + 0.09)], np.array((0.52, 0.45, 0.38)) * rng.uniform(0.9, 1.08), (0, 1, 0))
    A.bx("teja", -0.25, 0.25, apex - 0.05, apex + 0.28, zb, zf, (0.52, 0.43, 0.36), "xXZY")
    for s in (-1, 1):
        out.append(B(min(s * 16.45, s * 17.6), max(s * 16.45, s * 17.6), Y_CORN - 0.01, e0 + 0.02, zb, Z_FACE, MARBLE))
    return merge(out)


# ── Piazza, fountain, obelisk ────────────────────────────────────────────────
def piazza():
    P = [list(p) for p in DATA["piazza"]]
    for p in P:                                    # run the paving up to the portico steps
        if p[1] < 51 and -19 < p[0] < 20:
            p[1] = 49.5
    m = extrude([tuple(p) for p in P], -0.4, 0.05, COBBLE)
    k = 0.9 + 0.12 * fbm(m.v, 0.4, 3, 2)
    m.c = np.clip(m.c * k[:, None], 0, 1)
    return m


def fountain():
    F = DATA["fountain"]
    cx = float(np.mean([p[0] for p in DATA["obelisk"]])); cz = float(np.mean([p[1] for p in DATA["obelisk"]]))
    out, wet = [], []
    out.append(extrude(offset(F, 1.0), -0.4, 0.2, (0.74, 0.73, 0.70)))               # two steps
    out.append(extrude(offset(F, 0.5), 0.2, 0.38, (0.76, 0.75, 0.72)))

    inner = offset(F, -0.35)
    out.append(extrude(F, 0.38, 1.35, FOUNT, holes=[inner]))                          # the basin
    out.append(extrude(offset(F, 0.08), 1.25, 1.42, (0.70, 0.70, 0.68), holes=[offset(F, -0.3)]))   # its rim
    wet.append(cap(inner, 1.12, WATER))
    # the rock with dolphins and the papal arms, the pedestal
    rock = lathe([(2.0, 0.0), (1.9, 0.6), (1.5, 1.4), (1.25, 2.0), (0.0, 2.05)], STONE_W, 14)
    rock = crumple(rock, 0.25, 0.9, 7).T(cx, 1.0, cz)
    out.append(rock)
    out.append(B(cx - 0.95, cx + 0.95, 3.0, 4.6, cz - 0.95, cz + 0.95, STONE_W))
    out.append(B(cx - 1.1, cx + 1.1, 4.6, 4.85, cz - 1.1, cz + 1.1, STONE_W))
    for sx in (-1, 1):
        for sz in (-1, 1):                                                           # the four dolphins
            d = tube([(cx + sx * 1.6, 1.6, cz + sz * 1.6), (cx + sx * 1.25, 2.6, cz + sz * 1.25),
                      (cx + sx * 1.0, 3.6, cz + sz * 1.0), (cx + sx * 1.15, 4.2, cz + sz * 1.15)], 0.26, STONE_W, 6)
            out.append(d)
            out.append(sphere(0.35, STONE_W, 8, 5).T(cx + sx * 1.65, 1.5, cz + sz * 1.65))
    for s in (-1, 1):                                                                # the arms on two sides
        out.append(B(cx - 0.55, cx + 0.55, 3.2, 4.4, cz + s * 0.95 - 0.08, cz + s * 0.95 + 0.08, STONE_W))
    out.append(B(cx - 0.75, cx + 0.75, 4.85, 5.6, cz - 0.75, cz + 0.75, STONE_W))
    out.append(B(cx - 0.6, cx + 0.6, 5.6, 5.9, cz - 0.6, cz + 0.6, OBEL))
    # obelisk: 6.34 m shaft, pyramidion, ball, star and cross (14.52 m in all)
    y0, sh = 5.9, 6.34
    V = []
    for yy, s in ((y0, 0.42), (y0 + sh, 0.30)):
        V += [(cx - s, yy, cz - s), (cx + s, yy, cz - s), (cx + s, yy, cz + s), (cx - s, yy, cz + s)]
    V.append((cx, y0 + sh + 0.45, cz))
    Fc = []
    for i in range(4):
        j = (i + 1) % 4
        Fc += [(i, j, 4 + j), (i, 4 + j, 4 + i), (4 + i, 4 + j, 8)]
    out.append(orient(Mesh(V, Fc, OBEL), (cx, y0 + 3, cz), True))
    yt = y0 + sh + 0.4
    out.append(cyl(0.16, 0.12, 0.3, BRONZE, 8).T(cx, yt, cz))
    out.append(sphere(0.22, BRONZE, 8, 5).T(cx, yt + 0.52, cz))
    for k in range(8):                                                               # the Albani star
        a = k * math.pi / 4
        out.append(tube([(cx, yt + 1.0, cz), (cx + 0.45 * math.cos(a), yt + 1.0 + 0.45 * math.sin(a) * 0.6, cz + 0.45 * math.sin(a) * 0.8)],
                        0.04, BRONZE, 4))
    out.append(B(cx - 0.04, cx + 0.04, yt + 1.0, 14.52, cz - 0.04, cz + 0.04, BRONZE))
    out.append(B(cx - 0.3, cx + 0.3, 13.95, 14.03, cz - 0.04, cz + 0.04, BRONZE))
    return merge(out), merge(wet)


# ── Build ────────────────────────────────────────────────────────────────────
def weathered(m, k=0.07, freq=0.12, seed=5):
    n = 1 - k + 2 * k * fbm(m.v, freq, seed, 3)
    m.c = np.clip(m.c * n[:, None], 0, 1)
    return m


def feed(m, mat="stone", split=()):
    """Give a mesh to archkit; faces of the colours in split go to another material."""
    c0 = m.c[m.f[:, 0]]
    left = np.ones(len(m.f), bool)
    for cols, to in split:
        hit = np.zeros(len(m.f), bool)
        for c in cols:
            hit |= np.abs(c0 - np.array(c)).max(1) < 0.012
        hit &= left
        if hit.any():
            A.mesh(to, Mesh(m.v, m.f[hit], m.c))
        left &= ~hit
    if left.any():
        A.mesh(mat, Mesh(m.v, m.f[left], m.c))


def build():
    feed(drum(), "stone")
    rear_annex()
    feed(interior(), "marmol"); feed(inner_dome(), "plaster")
    feed(block(), "stone", (((BRICK,), "ladrillo"),))
    with A.at(0, 0, BZ1):                                       # relieving arches over the portico roof
        for u in (-9, 9):
            A.band("ladrillo", A.op(u, 5.0, 21.0, 23.5, 2.5), 0.5, MORTAR, 0.06, n=6)
        for q in range(26):
            x = -17 + q * 34 / 25
            y = 28.0 - abs(x) / BX * 7.4 - 0.62
            A.bx("stone", x - 0.16, x + 0.16, y - 0.24, y + 0.1, 0, 0.5, MARBLE, "xXZy")
        for q in range(50):
            x = -18.2 + q * 36.4 / 49
            A.bx("stone", x - 0.16, x + 0.16, BTOP - 1.1, BTOP - 0.8, 0, 0.42, MARBLE, "xXZy")
    for s in (-1, 1):
        with A.at(90 * s, s * BX, 0):
            for y in (CORN[0] + 3.0, CORN[1] + 1.5, 24.4):
                A.bx("stone", -s * 27 - 0.55, -s * 27 + 0.55, y - 0.2, y + 1.55, 0, 0.09, (0.88, 0.86, 0.80), "xXZYy")
                A.rect("stone", -s * 27 - 0.36, -s * 27 + 0.36, y, y + 1.35, DARK, 0.1)
            A.band("ladrillo", A.op(-s * 28.2, 6.0, 13.0, 16.0, 3.0), 0.5, MORTAR, 0.05, n=6)
    feed(portico(), "stone")
    feed(piazza(), "suelo")
    P = DATA["piazza"]
    x0, x1 = min(p[0] for p in P), max(p[0] for p in P)
    f, w = fountain()
    feed(f, "stone"); feed(w, "water")
    cx = float(np.mean([p[0] for p in DATA["obelisk"]])); cz = float(np.mean([p[1] for p in DATA["obelisk"]]))
    inside = lambda x, z: sum((P[i - 1][1] > z) != (P[i][1] > z) and x < P[i - 1][0] + (z - P[i - 1][1]) * (P[i][0] - P[i - 1][0]) / (P[i][1] - P[i - 1][1] + 1e-9) for i in range(len(P))) % 2      # noqa: E731
    clo = [(0.86, 0.86, 0.84), (0.75, 0.25, 0.2), (0.25, 0.4, 0.62), (0.88, 0.74, 0.35), (0.2, 0.22, 0.26), (0.45, 0.58, 0.45)]
    k = 0
    while k < 90:                                                 # people in the square and in the portico
        x, z = rng.uniform(x0, x1), rng.uniform(33, 105)
        if z < 47:
            x, y = rng.uniform(-14, 14), FLOOR
            if min(abs(x - q) for q in COLX) < 1.2:
                continue
        elif inside(x, z) and z > 50.5 and math.hypot(x - cx, z - cz) > 10:
            y = 0.05
        else:
            continue
        with A.at(rng.uniform(0, 180), x, z, y):
            A.bx("tela", -0.2, 0.2, 0, 0.82, -0.12, 0.12, (0.24, 0.27, 0.34), "xXzZ")
            A.bx("tela", -0.24, 0.24, 0.82, 1.45, -0.14, 0.14, clo[k % 6], "xXzZY")
            A.bx("tela", -0.1, 0.1, 1.45, 1.72, -0.1, 0.1, (0.72, 0.54, 0.42), "xXzZY")
        k += 1


def footprint():
    """The building (its OSM outline + 1 m) and the square in front of it."""
    Q = offset(DATA["outline"], 1.0)
    iE = min(range(len(Q)), key=lambda i: (Q[i][0] - 19.3) ** 2 + (Q[i][1] - 50.5) ** 2)
    iW = min(range(len(Q)), key=lambda i: (Q[i][0] + 19.4) ** 2 + (Q[i][1] - 50.4) ** 2)
    n = len(Q)

    def walk(a, b, step):
        out, k = [], a
        while True:
            out.append(Q[k % n])
            if k % n == b:
                return out
            k += step
    back = walk(iE, iW, 1)
    if min(p[1] for p in back) > 0:
        back = walk(iE, iW, -1)
    P = DATA["piazza"]
    front = [P[1], P[0]] + [P[k] for k in range(len(P) - 1, 5, -1)]
    fp = back + [tuple(p) for p in front]
    return [(round(x, 1), round(z, 1)) for x, z in fp]


if __name__ == "__main__":
    build()
    A.save("Q99309", footprint(), vary=0.12, freq=0.18, join={"madera": "stone", "tela": "stone"})
