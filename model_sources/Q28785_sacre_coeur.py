"""
Basilique du Sacré-Cœur de Montmartre (Q28785), Paris — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Paul Abadie (1812–1884), begun 1875; continued by Honoré Daumet, Jean-Charles Laisné, Henri-Pierre
Rauline and Lucien Magne (d. 1916), who drew the elongated domes; finished 1914, consecrated 1919. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 23762981 and its building:parts (226727320–369): the outline (95.9 × 50.5 m, long axis at
  175.6°, the portico on the south end), the base (16 m), nave and transept (walls 24 m, ridges 33 m), the choir and
  its ambulatory, the four small domes (towers 33 m, domes 46 m, lanterns 53 m), the corner turrets, the main dome
  (drum Ø 20.9 m, dome 50–73 m, lantern to 83 m), the campanile (13.2 m square, to 84 m), the portico with its
  three arches (9–12 m) and the two pedestals of the equestrian statues (13 m).
- Wikipedia (fr/en): dome 83 m high, inner diameter 16 m, campanile 84 m (91 m from its own foot with the cross),
  white Château-Landon travertine, Romano-Byzantine style, elongated domes of Magne.
- The terraces, the stairs and the gardens of the square Louise-Michel from OpenStreetMap (the parvis, the
  stairs with their step counts, the horseshoe fountain terrace, the two octagonal gardens with their lawns and
  flights, the landing above the place Saint-Pierre); the levels from the step counts (0.14 m a step), which give
  the 37–39 m that the 222 steps of the rue Foyatier and the funicular (36 m) also climb.
- Heights checked on near-frontal photos (Wikimedia Commons).

Axes (docs/MODEL_SPEC.md): +Y up, the main façade (the portico) faces +Z (heading 175.6°, south), +X to the east,
origin in the middle of the main dome; y = 0 is the parvis in front of the basilica (ground_at).

    python model_sources/Q28785_sacre_coeur.py   -> models/Q28785/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, extrude, offset, crumple, noise3, write_glb  # noqa: E402

rng = np.random.default_rng(1875)

STONE = np.array((0.93, 0.91, 0.87))      # Château-Landon travertine, white
ROOF = (0.88, 0.87, 0.84)
DARK = (0.20, 0.20, 0.23)
GLASSD = (0.16, 0.17, 0.20)
BRONZE = (0.30, 0.50, 0.44)               # verdigris of the equestrian statues
PAVE = (0.74, 0.72, 0.67)
SETT = (0.60, 0.58, 0.55)
STEP = (0.82, 0.80, 0.75)
GRASS = (0.38, 0.52, 0.24)
WOODF = (0.27, 0.35, 0.19)
WATER = (0.25, 0.40, 0.47)
FOUND = -10.0
FLOOR = 3.6            # floor of the basilica and of the portico, above the parvis
TERR = 1.7             # terrace round the basilica


def stone(k=1.0):
    return tuple(np.clip(STONE * k * (1 + rng.normal(0, 0.012)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def both_x(ms):
    return ms + [mirror_x(m) for m in ms]


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def rbox(w, h, d, c, ang):
    """A box turned by ang about +y (its local +z goes to (sin ang, cos ang))."""
    return box(w, h, d, c).R(0, ang, 0)


def banded(m, base, period=0.9, k=0.05):
    """The scale-and-band pattern of the domes: rings a little darker every period metres."""
    b = np.asarray(base, float)
    return m.paint(lambda v: np.clip(np.outer(1 - k * ((v[:, 1] / period) % 1 > 0.55), b), 0, 1))


def ovoid(R, y0, H, rtop, seg=40, n=16, c=None):
    """Magne's elongated dome: a slightly pointed egg from radius R at y0 to an opening rtop at y0 + H."""
    prof = []
    for t in np.linspace(0, 1, n + 1):
        r = R * (1 - t ** 2.2) ** 0.55
        prof.append((max(rtop, r), y0 + H * t))
    prof.append((0.0, y0 + H))
    return banded(lathe(prof, c if c is not None else stone(), seg), stone(0.99))


def gable(x0, x1, z0, z1, y0, y1, along, c):
    """A pitched roof over a rectangle, ridge along 'x' or 'z'."""
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    if along == "z":
        V = [(x0, y0, z0), (x1, y0, z0), (cx, y1, z0), (x0, y0, z1), (x1, y0, z1), (cx, y1, z1)]
    else:
        V = [(x0, y0, z0), (x0, y0, z1), (x0, y1, cz), (x1, y0, z0), (x1, y0, z1), (x1, y1, cz)]
    F = [(0, 2, 1), (3, 4, 5), (0, 3, 5), (0, 5, 2), (1, 2, 5), (1, 5, 4)]
    return Mesh(V, F, c)


def scaled_roof(poly, y0, y1, k, c):
    """A hipped roof: the outline at y0 up to the same outline shrunk by k towards its centre at y1."""
    P = np.array(poly, float)
    cx, cz = P.mean(0)
    Q = np.stack([cx + k * (P[:, 0] - cx), cz + k * (P[:, 1] - cz)], 1)
    n = len(P)
    V = [(p[0], y0, p[1]) for p in P] + [(q[0], y1, q[1]) for q in Q] + [(cx, y1, cz)]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, n + j, j), (i, n + i, n + j), (2 * n, n + j, n + i)]
    return Mesh(V, F, c)


def arch_window(x, y0, w, h, z, side, c=DARK):
    """An arched window on a façade facing ±z: a dark rectangle and its round head."""
    r = w / 2
    s = 1 if side > 0 else -1
    out = [B(x - r, x + r, y0, y0 + h - r, *sorted((z, z + 0.08 * s)), c)]
    out.append(cyl(r, r, 0.08, c, 12).R(math.pi / 2, 0, 0).T(x, y0 + h - r, z if s > 0 else z - 0.08))
    return out


def arch_window_x(zc, y0, w, h, x, side, c=DARK):
    ms = arch_window(0, y0, w, h, 0, 1, c)
    return [m.R(0, side * math.pi / 2, 0).T(x, 0, zc) for m in ms]


def radial_window(r, a, y0, w, h, c=DARK):
    """An arched window on a round drum of radius r, at the angle a (0 = +z)."""
    out = [box(w, h - w / 2, 0.12, c).T(0, y0, r), cyl(w / 2, w / 2, 0.12, c, 10).R(math.pi / 2, 0, 0).T(0, y0 + h - w / 2, r - 0.06)]
    return [m.R(0, a, 0) for m in out]


def rose(x, y, z, r, side):
    s = 1 if side > 0 else -1
    out = [cyl(r, r, 0.1, DARK, 20).R(math.pi / 2, 0, 0).T(x, y, z if s > 0 else z - 0.1)]
    out.append(tube([(x + (r + 0.18) * math.cos(t), y + (r + 0.18) * math.sin(t), z + 0.1 * s) for t in np.linspace(0, 2 * math.pi, 25)], 0.18, stone(1.03), 6))
    for k in range(8):
        t = k * math.pi / 4
        out.append(tube([(x, y, z + 0.06 * s), (x + r * math.cos(t), y + r * math.sin(t), z + 0.06 * s)], 0.07, stone(0.98), 4))
    return out


def cross(x, y, z, h=1.6, c=None):
    c = c if c is not None else stone(1.02)
    return [B(x - 0.09, x + 0.09, y, y + h, z - 0.09, z + 0.09, c), B(x - 0.45, x + 0.45, y + h * 0.62, y + h * 0.74, z - 0.09, z + 0.09, c)]


# ── OpenStreetMap outlines (model metres, origin at the main dome) ──────────
OUT = [(-20.42, 21.64), (-21.56, 20.19), (-25.11, 20.04), (-24.74, 10.38), (-25.09, -20.9), (-21.8, -20.68), (-22.3, -22.82),
       (-21.85, -22.81), (-21.83, -25.59), (-22.3, -25.64), (-21.81, -26.28), (-21.86, -28.46), (-24.26, -31.21), (-24.51, -34.88),
       (-22.72, -37.31), (-20.68, -38.25), (-21.03, -39.07), (-20.44, -39.34), (-20.64, -42.59), (-19.16, -44.91), (-13.92, -46.88),
       (-13.09, -49.33), (-11.59, -50.83), (-9.48, -51.59), (-7.2, -51.27), (-7.37, -61.89), (7.18, -61.93), (6.99, -51.58),
       (8.61, -51.86), (10.85, -51.38), (12.87, -49.55), (13.66, -46.93), (14.56, -46.85), (14.66, -46.12), (17.33, -45.98),
       (19.32, -44.69), (20.54, -42.4), (20.31, -39.29), (20.82, -39.09), (20.75, -38.29), (22.92, -36.95), (23.96, -35.22),
       (24.08, -32.53), (22.68, -30.11), (22.79, -29.27), (21.65, -28.56), (22.21, -22.02), (21.71, -22.01), (21.69, -20.64),
       (25.14, -20.62), (25.13, 20.38), (21.1, 20.74), (20.05, 21.84), (19.95, 25.26), (10.52, 25.17), (10.63, 29.98), (9.22, 30.0),
       (9.31, 34.01), (8.14, 34.02), (8.18, 33.4), (-8.15, 33.22), (-8.19, 33.72), (-9.25, 33.74), (-9.28, 29.98), (-10.42, 29.99),
       (-10.59, 25.25), (-19.93, 25.54), (-19.88, 21.71)]
BASE = [(-24.91, 18.72), (-25.09, -20.9), (-21.8, -20.68), (-22.3, -22.82), (-21.85, -22.81), (-21.83, -25.59), (-22.3, -25.64),
        (-21.81, -26.28), (-21.86, -28.46), (-24.26, -31.21), (-24.51, -34.88), (-22.72, -37.31), (-20.68, -38.25), (-21.03, -39.07),
        (-20.44, -39.34), (-20.64, -42.59), (-19.16, -44.91), (-13.92, -46.88), (-13.09, -49.33), (-11.59, -50.83), (-9.48, -51.59),
        (-7.2, -51.27), (-7.37, -61.89), (7.18, -61.93), (6.99, -51.58), (8.61, -51.86), (10.85, -51.38), (12.87, -49.55),
        (13.66, -46.93), (14.56, -46.85), (14.66, -46.12), (17.33, -45.98), (19.32, -44.69), (20.54, -42.4), (20.31, -39.29),
        (20.82, -39.09), (20.75, -38.29), (22.92, -36.95), (23.96, -35.22), (24.08, -32.53), (22.68, -30.11), (22.79, -29.27),
        (21.65, -28.56), (22.21, -22.02), (21.71, -22.01), (21.69, -20.64), (25.14, -20.62), (25.13, 20.38), (21.1, 20.74),
        (20.05, 21.84), (19.95, 25.26), (-19.93, 25.54), (-19.88, 21.71), (-21.53, 20.71), (-21.56, 20.19), (-24.82, 20.33)]   # OSM 226727327
CHOIR = [(10.18, -31.99), (9.78, -36.41), (8.23, -39.52), (5.37, -42.0), (1.85, -42.92), (-2.17, -42.9), (-5.3, -42.1), (-8.41, -39.82),
         (-10.21, -36.47), (-10.9, -31.9), (-10.84, -17.62), (10.28, -17.48)]
AMBUL = [(17.98, -28.55), (17.9, -36.32), (16.35, -41.34), (11.3, -46.23), (6.54, -48.45), (-6.59, -48.43), (-11.84, -46.05),
         (-15.69, -41.38), (-17.44, -35.7), (-17.82, -16.03), (18.01, -16.01)]


# ── The basilica ─────────────────────────────────────────────────────────────
def small_dome(cx, cz):
    """One of the four small domes: tower (24 m, then 33 m), drum, elongated dome to 46 m, lantern to 53 m."""
    out = [B(cx - 5.7, cx + 5.7, 14.0, 24.0, cz - 5.7, cz + 5.7, stone()),
           B(cx - 5.95, cx + 5.95, 23.6, 24.4, cz - 5.95, cz + 5.95, stone(0.95)),
           B(cx - 5.45, cx + 5.45, 24.0, 32.4, cz - 5.45, cz + 5.45, stone(1.01)),
           B(cx - 5.7, cx + 5.7, 32.2, 33.0, cz - 5.7, cz + 5.7, stone(0.95))]
    for s in (-1, 1):                                       # paired arched windows on the four faces
        for dx in (-1.1, 1.1):
            out += arch_window(cx + dx, 26.2, 1.1, 4.0, cz + s * 5.45, s)
            out += arch_window_x(cz + dx, 26.2, 1.1, 4.0, cx + s * 5.45, s)
    out.append(cyl(4.7, 4.7, 5.5, stone(1.0), 28).T(cx, 33.0, cz))                 # drum
    for k in range(8):
        out += [m.T(cx, 0, cz) for m in radial_window(4.72, k * math.pi / 4 + math.pi / 8, 34.2, 0.8, 3.0)]
    out.append(cyl(5.0, 5.0, 0.6, stone(0.95), 28).T(cx, 38.4, cz))
    out.append(ovoid(4.75, 39.0, 7.6, 0.9, seg=28, n=12).T(cx, 0, cz))
    out.append(cyl(0.95, 0.95, 2.6, stone(1.0), 12).T(cx, 46.4, cz))                # lantern
    for k in range(8):
        a = k * math.pi / 4
        out.append(B(-0.15, 0.15, 46.6, 48.8, 0.75, 1.0, GLASSD).R(0, a, 0).T(cx, 0, cz))
    out.append(cyl(1.15, 1.15, 0.3, stone(0.95), 12).T(cx, 49.0, cz))
    out.append(lathe([(1.0, 0), (0.95, 0.6), (0.6, 1.4), (0.2, 1.9), (0.0, 2.0)], stone(1.0), 12).T(cx, 49.3, cz))
    out += cross(cx, 51.3, cz, 1.7)
    return out


def turret(cx, cz, y0, y1, r, dome_h):
    out = [cyl(r, r, y1 - y0, stone(1.01), 12).T(cx, y0, cz),
           cyl(r + 0.2, r + 0.2, 0.4, stone(0.95), 12).T(cx, y1 - 0.4, cz),
           lathe([(r, 0), (r * 0.95, dome_h * 0.35), (r * 0.6, dome_h * 0.75), (0.12, dome_h), (0.0, dome_h)], stone(1.0), 12).T(cx, y1, cz)]
    out.append(B(cx - 0.06, cx + 0.06, y1 + dome_h, y1 + dome_h + 0.9, cz - 0.06, cz + 0.06, stone(1.02)))
    return out


def equestrian(x, y, z):
    """Joan of Arc and Saint Louis on horseback (bronze), facing the city (+z)."""
    c = BRONZE
    out = [sphere(1.0, c, 12, 7).S(0.55, 0.62, 1.25).T(x, y + 2.0, z)]                 # horse body
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(cyl(0.13, 0.11, 1.5, c, 6).T(x + sx * 0.28, y + 0.2, z + sz * 0.8))
    out.append(B(x - 0.75, x + 0.75, y, y + 0.25, z - 1.3, z + 1.3, c))                # bronze plinth
    out.append(cyl(0.28, 0.22, 1.3, c, 8).R(-0.6, 0, 0).T(x, y + 2.2, z + 1.0))        # neck
    out.append(sphere(0.3, c, 8, 5).S(0.8, 0.8, 1.6).T(x, y + 3.15, z + 1.75))         # head
    out.append(cyl(0.12, 0.05, 1.3, c, 6).R(0.4, 0, 0).T(x, y + 1.8, z - 1.2))         # tail
    out.append(cyl(0.3, 0.25, 1.1, c, 8).T(x, y + 2.5, z - 0.1))                       # rider
    out.append(sphere(0.22, c, 8, 5).T(x, y + 3.85, z - 0.05))
    out.append(cyl(0.06, 0.05, 1.6, c, 6).R(0.35, 0, 0).T(x + 0.32, y + 3.1, z - 0.1))  # raised sword / sceptre
    return out


def portico():
    out = []
    z0, z1 = 28.8, 33.4
    out.append(B(-8.4, 8.4, -2.0, FLOOR, z0, 34.0, stone(0.97)))                      # its floor
    piers = [(-8.2, -7.0), (-3.55, -1.85), (1.85, 3.55), (7.0, 8.2)]
    for a, b in piers:
        out.append(B(a, b, FLOOR, 9.0, z0, z1, stone()))
    out.append(B(-8.2, 8.2, 9.0, 11.4, z0, z1, stone(1.0)))                          # entablature
    out.append(B(-8.45, 8.45, 11.2, 11.6, z0 - 0.1, z1 + 0.25, stone(0.94)))           # cornice
    out.append(B(-8.2, 8.2, FLOOR, 9.0, z0 + 0.15, z0 + 0.25, DARK))                          # shadow inside
    for cx, w in ((-5.27, 3.45), (0.0, 3.7), (5.27, 3.45)):                           # round arch heads
        r = w / 2; s = 9.0 - r
        for k in range(6):
            ya, yb = s + r * k / 6, s + r * (k + 1) / 6
            half = r * math.sqrt(max(0.0, 1 - ((ya + yb) / 2 - s) ** 2 / r ** 2))
            for sx in (-1, 1):
                xa, xb = sorted((cx + sx * half, cx + sx * r))
                out.append(B(xa, xb, ya, yb, z1 - 0.6, z1, stone()))
    # balustrade of the roof terrace
    out.append(B(-8.2, 8.2, 11.6, 12.6, z1 - 0.3, z1, stone(1.02)))
    # pedestals and statues (Joan of Arc to the west, Saint Louis to the east)
    for sx in (-1, 1):
        x0, x1 = sorted((sx * 7.95, sx * 9.55))
        out.append(B(x0, x1, TERR, 13.0, 29.8, 34.1, stone(0.98)))
        out.append(B(x0 - 0.15, x1 + 0.15, 12.6, 13.0, 29.65, 34.25, stone(0.93)))
        out += equestrian(sx * 8.75, 13.0, 32.0)
    return out


def front():
    """The façade wall behind the portico, its gable and the central bay with the statue of Christ."""
    out = [B(-10.5, 10.5, FLOOR, 24.5, 27.7, 28.9, stone()),
           gable(-10.5, 10.5, 27.7, 28.9, 24.5, 33.5, "z", stone(1.0)),
           B(-10.8, 10.8, 24.2, 24.8, 27.5, 29.1, stone(0.95)),
           B(-3.05, 3.05, 12.0, 33.0, 28.0, 29.4, stone(1.02)),
           gable(-3.3, 3.3, 27.9, 29.5, 33.0, 35.6, "z", stone(1.02))]
    out.append(B(-1.25, 1.25, 25.8, 31.6, 29.4, 29.5, DARK))                             # niche
    out.append(cyl(0.55, 0.45, 4.0, stone(1.06), 10).T(0, 26.0, 29.6))                   # Christ
    out.append(sphere(0.32, stone(1.06), 8, 5).T(0, 30.35, 29.6))
    out += arch_window(0, 14.2, 2.4, 7.0, 28.9, 1)
    for sx in (-5.9, 5.9):
        out += arch_window(sx, 14.0, 1.5, 5.4, 28.9, 1)
        out.append(cyl(1.3, 1.3, 0.1, DARK, 16).R(math.pi / 2, 0, 0).T(sx, 21.4, 28.95))
    for sx in (-1, 1):
        out += turret(sx * 9.3, 28.9, FLOOR, 29.0, 1.15, 3.8)
    return out


def main_dome():
    out = [B(-10.6, 10.6, 24.0, 33.0, -10.6, 10.6, stone(0.98))]                        # the crossing below the drum
    R = 10.45
    out.append(cyl(R, R, 10.5, stone(1.0), 48).T(0, 33.0, 0))                          # drum with its windows
    for k in range(16):
        a = (k + 0.5) * math.pi / 8
        out += radial_window(R + 0.01, a, 35.0, 1.5, 6.5)
        out.append(box(0.9, 10.5, 0.5, stone(1.04)).T(0, 33.0, R).R(0, k * math.pi / 8, 0))   # pilasters
    out.append(lathe([(R, 43.5), (11.2, 44.4), (11.4, 45.0), (10.0, 45.0)], stone(0.94), 48))   # cornice
    out.append(cyl(9.3, 9.3, 5.0, DARK, 48, caps=False).T(0, 45.0, 0))                 # the open gallery
    out.append(cyl(9.2, 9.2, 5.0, stone(0.9), 48, caps=False).T(0, 45.0, 0))
    out.append(lathe([(9.2, 45.0), (10.9, 45.0), (10.9, 45.3), (9.2, 45.3)], stone(0.97), 48))
    for k in range(32):
        a = k * math.pi / 16
        out.append(cyl(0.22, 0.22, 4.0, stone(1.04), 6).T(10.3 * math.sin(a), 45.3, 10.3 * math.cos(a)))
    out.append(lathe([(9.2, 49.3), (10.75, 49.3), (10.75, 50.3), (10.0, 50.3)], stone(0.96), 48))
    out.append(cyl(10.0, 9.9, 0.6, stone(0.98), 48).T(0, 50.0, 0))
    out.append(ovoid(9.75, 50.6, 21.6, 2.3, seg=48, n=20))                               # the dome
    out.append(cyl(2.5, 2.5, 0.6, stone(0.95), 16).T(0, 72.0, 0))                        # lantern
    out.append(cyl(1.7, 1.7, 4.4, GLASSD, 16).T(0, 72.6, 0))
    for k in range(12):
        a = k * math.pi / 6
        out.append(cyl(0.16, 0.16, 4.4, stone(1.04), 6).T(2.0 * math.sin(a), 72.6, 2.0 * math.cos(a)))
    out.append(cyl(2.35, 2.35, 0.5, stone(0.95), 16).T(0, 77.0, 0))
    out.append(banded(lathe([(2.1, 0), (2.0, 1.2), (1.5, 2.6), (0.6, 3.6), (0.15, 4.0), (0.0, 4.05)], stone(1.0), 16).T(0, 77.5, 0), stone(1.0), 0.6))
    out.append(sphere(0.3, stone(1.0), 8, 5).T(0, 81.7, 0))
    out += cross(0, 81.8, 0, 1.6)
    return out


def campanile():
    cx, cz = 0.0, -54.8
    out = [B(cx - 6.6, cx + 6.6, FOUND, 50.0, cz - 6.4, cz + 6.4, stone(0.99))]
    for sx in (-1, 1):                                       # corner buttresses
        for sz in (-1, 1):
            out.append(B(*sorted((cx + sx * 5.7, cx + sx * 6.9)), 16.0, 50.0, *sorted((cz + sz * 5.5, cz + sz * 6.7)), stone(1.02)))
    out.append(B(cx - 6.9, cx + 6.9, 49.6, 50.4, cz - 6.7, cz + 6.7, stone(0.94)))
    out.append(B(cx - 6.2, cx + 6.2, 50.4, 62.0, cz - 6.0, cz + 6.0, stone(1.0)))    # belfry
    for s in (-1, 1):
        for d in (-3.2, 0.0, 3.2):
            out += arch_window(cx + d, 52.0, 1.9, 8.2, cz + s * 6.0, s)
            out += arch_window_x(cz + d, 52.0, 1.9, 8.2, cx + s * 6.2, s)
    out.append(B(cx - 6.7, cx + 6.7, 62.0, 63.4, cz - 6.5, cz + 6.5, stone(0.94)))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out += turret(cx + sx * 5.6, cz + sz * 5.4, 63.4, 66.5, 0.7, 1.8)
    out.append(cyl(5.4, 5.2, 4.4, stone(1.0), 8).T(cx, 63.4, cz))                      # octagonal drum
    for k in range(8):
        out += [m.T(cx, 0, cz) for m in radial_window(5.25, k * math.pi / 4 + math.pi / 8, 64.0, 1.2, 3.2)]
    out.append(cyl(5.6, 5.6, 0.5, stone(0.94), 8).T(cx, 67.8, cz))
    out.append(ovoid(5.2, 68.3, 9.6, 1.1, seg=24, n=12).T(cx, 0, cz))
    out.append(cyl(1.15, 1.15, 2.2, stone(1.0), 10).T(cx, 77.8, cz))
    out.append(cyl(0.9, 0.9, 2.0, GLASSD, 10).T(cx, 77.9, cz))
    out.append(lathe([(1.25, 0), (1.15, 0.6), (0.6, 1.4), (0.1, 1.9), (0.0, 1.95)], stone(1.0), 10).T(cx, 80.0, cz))
    out += cross(cx, 81.9, cz, 2.2)
    return out


def basilica():
    P = []
    P.append(extrude(offset(OUT, 0.3), FOUND, FLOOR, stone(0.94)))                    # plinth
    P.append(extrude(BASE, FLOOR - 0.5, 15.6, stone()))                               # the 16 m body of chapels
    P.append(extrude(offset(BASE, 0.35), 15.4, 16.2, stone(0.94)))                    # its cornice
    P.append(extrude(BASE, 16.2, 16.9, stone(1.02)))
    # windows of the side chapels and of the transept ends
    for sx in (-1, 1):
        for z in (-17.0, -13.0, 13.0, 17.0):
            P += arch_window_x(z, 7.0, 1.3, 5.2, sx * 25.12, sx)
        for z in (-3.0, 3.0):
            P += arch_window_x(z, 6.0, 1.6, 6.5, sx * 24.75, sx)
    # transept (walls 24 m, ridge 33 m) and nave (same), lower arm before the choir, the choir and ambulatory
    P.append(B(-24.9, 24.9, 16.0, 24.0, -11.1, 10.4, stone()))
    P.append(B(-25.15, 25.15, 23.6, 24.3, -11.35, 10.65, stone(0.94)))
    P.append(gable(-24.9, 24.9, -11.1, 10.4, 24.0, 33.0, "x", ROOF))
    for sx in (-1, 1):
        P += [m.R(0, sx * math.pi / 2, 0).T(sx * 24.9, 0, -0.35) for m in rose(0, 20.0, 0, 3.0, 1)]
    P.append(B(-10.75, 10.75, 16.0, 24.0, -28.5, 27.8, stone()))
    P.append(B(-11.0, 11.0, 23.6, 24.3, -28.5, 27.9, stone(0.94)))
    P.append(gable(-10.75, 10.75, -28.5, 27.8, 24.0, 33.0, "z", ROOF))
    for sx in (-1, 1):
        for z in (-25.0, -21.0, 22.5):
            P += arch_window_x(z, 17.5, 1.2, 4.8, sx * 10.75, sx)
    P.append(B(-18.0, 18.0, 16.0, 22.0, -28.6, -11.8, stone()))
    P.append(gable(-18.0, 18.0, -28.6, -11.8, 22.0, 24.0, "x", ROOF))
    P.append(extrude(AMBUL, 16.0, 22.0, stone()))
    P.append(scaled_roof(AMBUL, 22.0, 24.0, 0.88, ROOF))
    P.append(extrude(CHOIR, 16.0, 24.5, stone(1.01)))
    P.append(extrude(offset(CHOIR, 0.25), 24.1, 24.8, stone(0.94)))
    P.append(scaled_roof(CHOIR, 24.8, 33.0, 0.3, ROOF))
    for k in range(7):                                                               # apse windows
        a = math.pi * (k + 0.5) / 7
        x, z = 10.6 * math.cos(a), -31.0 - 11.95 * math.sin(a)
        P.append(rbox(1.2, 4.0, 0.3, DARK, math.atan2(math.cos(a), -math.sin(a))).T(x, 18.5, z))
    # side bodies of the transept ends (OSM 226727350/353/354/355)
    for sx in (-1, 1):
        for z0, z1 in ((7.3, 10.4), (-11.1, -8.0)):
            x0, x1 = sorted((sx * 21.6, sx * 25.3))
            P.append(B(x0, x1, 16.0, 28.0, z0, z1, stone()))
            P.append(gable(x0, x1, z0, z1, 28.0, 30.0, "x", ROOF))
    # the four small domes and the corner turrets
    for cx, cz in ((-13.8, 13.7), (13.5, 13.9), (-14.5, -13.8), (14.3, -13.7)):
        P += small_dome(cx, cz)
    for cx, cz in ((-19.8, 19.9), (19.9, 20.0), (-20.6, -19.4), (20.5, -19.4)):
        P += turret(cx, cz, 16.0, 25.0, 1.2, 4.5)
    for sx in (-1, 1):                                                               # roses of the front bodies
        P += rose(sx * 13.7, 13.0, 19.75, 2.2, 1)
        P += arch_window(sx * 13.7, 17.2, 1.2, 4.2, 19.75, 1)
        P.append(B(sx * 13.7 - 5.7, sx * 13.7 + 5.7, 16.0, 16.9, 19.3, 19.9, stone(0.94)))
    P += main_dome()
    P += campanile()
    P += front()
    P += portico()
    return merge(P)


# ── The terraces and the gardens of the square Louise-Michel ─────────────────
PARVIS = [(-39, 38), (-23, 38), (-23, 43), (-12, 45), (-11, 48), (10, 48), (13, 45), (21, 44), (24, 39), (41, 39), (41, 50),
          (38, 54), (36, 58), (32, 61), (27, 64), (23, 65), (11, 64), (-7, 65), (-24, 65), (-28, 64), (-34, 60), (-39, 57)]
SURROUND = [(-39, 38), (-39, -38), (-30, -58), (-12, -70), (12, -70), (30, -60), (41, -45), (41, 39)]
PRECINCT = [(-28, 28), (-29, -34), (-25, -46), (-10, -64), (10, -64), (24, -46), (27, -33), (28, 25), (24, 30), (24, 39),
            (18, 41), (18, 45), (-17, 45), (-17, 42), (-20, 38), (-23, 38), (-23, 33)]
REGION = [(-39, -38), (-30, -58), (-12, -70), (12, -70), (30, -60), (41, -45), (41, 50), (58, 58), (68, 66), (72, 74), (72, 140), (64, 166), (50, 205), (49, 226), (-38, 226),
          (-37, 105), (-53, 97), (-56, 76), (-48, 72), (-39, 66)]
ROAD = [(58, 61), (53, 71), (47, 78), (40, 82), (30, 84), (20, 83), (12, 82), (3, 82), (-9, 83), (-20, 84), (-26, 87), (-33, 90),
        (-40, 93), (-52, 95), (-50, 103), (-39, 101), (-36, 102), (-26, 98), (-19, 94), (-9, 92), (4, 92), (15, 92), (26, 93),
        (33, 93), (40, 92), (46, 90), (51, 88), (55, 84), (61, 75), (66, 66)]
LAWNS_TOP = [
    [(12, 81), (11, 64), (23, 65), (27, 64), (32, 61), (36, 58), (38, 54), (47, 59), (55, 62), (53, 68), (49, 74), (45, 78), (41, 80), (36, 82), (30, 82), (20, 81)],
    [(-53, 93), (-54, 76), (-52, 75), (-48, 73), (-24, 65), (-7, 65), (-6, 81), (-11, 81), (-17, 82), (-23, 84), (-29, 86), (-34, 89), (-38, 91), (-45, 93)],
    [(13, 94), (13, 99), (20, 100), (25, 102), (36, 102), (42, 99), (52, 92), (57, 86), (51, 89), (39, 94), (25, 94)],
    [(-4, 94), (-4, 99), (-10, 100), (-15, 103), (-24, 105), (-36, 103), (-27, 100), (-17, 95), (-10, 94)],
]
HORSESHOE = [(35, 105), (22, 106), (18, 102), (13, 102), (13, 106), (-3, 106), (-7, 102), (-12, 106), (-24, 106), (-24, 109),
             (-23, 111), (-19, 111), (-12, 110), (-12, 115), (-1, 116), (9, 116), (19, 113), (23, 113), (23, 110), (32, 109)]
BASIN = [(-11, 115), (-1, 116), (9, 116), (19, 113), (23, 113), (23, 118), (19, 121), (11, 123), (1, 123), (-8, 122), (-10, 121)]
FPAVE = [(-19, 111), (-12, 110), (-12, 115), (-11, 115), (-10, 121), (-8, 122), (1, 123), (11, 123), (19, 121), (23, 118),
         (23, 110), (32, 109), (33, 121), (33, 124), (26, 128), (-12, 131), (-19, 129)]
OCT1 = [(-6, 130.5), (-22.5, 143), (-22.5, 151), (-4, 160), (25, 158), (37.5, 147), (37.5, 140), (22, 130.5)]
OCT2 = [(-12, 163.5), (-22.5, 173), (-22.5, 183), (-4, 193), (26, 192), (41.5, 178), (41.5, 170), (27, 162)]
GRASS1 = [[(19, 131), (21, 157), (35, 146), (35, 142), (22, 133)], [(0, 133), (2, 159), (16, 158), (14, 132)],
          [(-20, 145), (-20, 149), (-9, 156), (-3, 159), (-5, 133), (-9, 135)]]
GRASS2 = [[(-1, 190), (-3, 164), (-8, 168), (-18, 177), (-18, 180)], [(4, 189), (2, 164), (16, 163), (18, 189)],
          [(23, 188), (21, 163), (26, 165), (38, 172), (38, 175)]]
LANDING = [(-12, 158), (28, 156), (28, 164), (-12, 165)]
BOTTOM = [(-6, 190), (27, 189), (30, 203), (48, 204), (49, 226), (-8, 226), (-8, 203)]
STAIR_W = [(-24, 109), (-26, 108), (-27, 110), (-27, 114), (-27, 119), (-26, 124), (-24, 125), (-19, 127)]   # from the top
STAIR_E = [(35, 107), (37, 108), (39, 110), (40, 112), (42, 115), (43, 120), (41, 126), (37, 127)]

# Levels (y) from the step counts in OpenStreetMap, 0.14 m a step
Y_ROAD, Y_HS, Y_FOUNT, Y_LAND, Y_BOT1, Y_BOT = -6.7, -11.5, -19.8, -28.5, -37.2, -39.2
PROF = [(36, 0.0), (62, 0.0), (82, -6.7), (95, -7.4), (106, -11.5), (128, -19.8), (160, -28.5), (190, -37.2), (205, -39.2), (226, -40.0)]


def prof(z):
    zs, ys = zip(*PROF)
    return np.interp(z, zs, ys)


def inside(poly, x, z):
    P = np.asarray(poly, float)
    x = np.asarray(x, float); z = np.asarray(z, float)
    res = np.zeros(np.broadcast(x, z).shape, bool)
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        cond = (z0 > z) != (z1 > z)
        xi = x0 + (z - z0) * (x1 - x0) / ((z1 - z0) if z1 != z0 else 1e-9)
        res ^= cond & (x < xi)
    return res


def along(pl, x, z):
    """Distance to a polyline and the fraction (0..1) of its length at the nearest point."""
    P = np.asarray(pl, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    best = np.full(np.shape(x), np.inf); frac = np.zeros(np.shape(x))
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        d = b - a; ll = float(d @ d) or 1e-9
        t = np.clip(((x - a[0]) * d[0] + (z - a[1]) * d[1]) / ll, 0, 1)
        px, pz = a[0] + t * d[0], a[1] + t * d[1]
        dist = np.hypot(x - px, z - pz)
        m = dist < best
        best = np.where(m, dist, best); frac = np.where(m, (L[i] + t * math.sqrt(ll)) / L[-1], frac)
    return best, frac


def surround_y(x, z):
    """The paved ground round the basilica rises to the north and west, to the summit of the butte (130.5 m)."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    return np.clip((30 - z) * 0.055 - x * 0.04, 0, 6) * np.clip((38 - z) / 12, 0, 1)


def precinct_y(x, z):
    return np.maximum(TERR, surround_y(x, z))


def ground_y(x, z):
    """The level of the ground of the model at (x, z): the gardens' slope, and the flat terraces."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    y = np.where(z < 40, surround_y(x, z), prof(z) - 0.1 * np.clip(x - 45, 0, None))
    y = np.where(inside(PRECINCT, x, z), precinct_y(x, z), y)
    y = np.where(inside(PARVIS, x, z), 0.0, y)
    y = np.where(inside(HORSESHOE, x, z), Y_HS, y)
    y = np.where(inside(FPAVE, x, z) | inside(BASIN, x, z), Y_FOUNT, y)
    for pl in (STAIR_W, STAIR_E):
        d, f = along(pl, x, z)
        y = np.where(d < 2.2, Y_HS + (Y_FOUNT - Y_HS) * f, y)
    y = np.where(inside(OCT1, x, z), Y_FOUNT + (Y_LAND - Y_FOUNT) * np.clip((z - 130.5) / 28.5, 0, 1), y)
    y = np.where(inside(LANDING, x, z), Y_LAND, y)
    y = np.where(inside(OCT2, x, z), Y_LAND + (Y_BOT1 - Y_LAND) * np.clip((z - 163.5) / 26.5, 0, 1), y)
    y = np.where(inside(BOTTOM, x, z), np.where(z < 195, Y_BOT1, np.where(z < 200, Y_BOT1 + (Y_BOT - Y_BOT1) * (z - 195) / 5, Y_BOT)), y)
    return y


def ground_c(x, z):
    c = np.tile(np.array(WOODF), (len(x), 1))
    def put(mask, col):
        c[mask] = col
    for poly in LAWNS_TOP:
        put(inside(poly, x, z), GRASS)
    put(inside(ROAD, x, z), SETT)
    put(inside(PARVIS, x, z), SETT)
    put((z < 40) & ~inside(PARVIS, x, z), SETT)
    put(inside(PRECINCT, x, z), PAVE)
    put(inside(HORSESHOE, x, z) | inside(FPAVE, x, z), PAVE)
    for pl in (STAIR_W, STAIR_E):
        put(along(pl, x, z)[0] < 2.2, PAVE)
    put(inside(OCT1, x, z) | inside(OCT2, x, z) | inside(LANDING, x, z) | inside(BOTTOM, x, z), PAVE)
    for poly in GRASS1 + GRASS2:
        put(inside(poly, x, z), GRASS)
    put(inside(BASIN, x, z), WATER)
    return c


def ground():
    """One height field for the whole slope: parvis, lawns, road, terraces, octagonal gardens, woods; a skirt under its edge."""
    cell = 2.0
    xs = np.arange(-58, 74.01, cell); zs = np.arange(-72, 228.01, cell)
    X, Z = np.meshgrid(xs, zs)
    Y = ground_y(X, Z)
    nx, nz = len(xs), len(zs)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    C = ground_c(X.ravel(), Z.ravel())
    noise = 0.94 + 0.12 * noise3(V, 0.15, 7)
    C = np.clip(C * noise[:, None], 0, 1)
    F = []
    for j in range(nz - 1):
        for i in range(nx - 1):
            a = j * nx + i
            cx, cz = xs[i] + cell / 2, zs[j] + cell / 2
            F.append((a, a + nx, a + 1, cx, cz)); F.append((a + 1, a + nx, a + nx + 1, cx, cz))
    F = np.array(F)
    keep = inside(REGION, F[:, 3], F[:, 4])
    F = F[keep][:, :3].astype(np.int64)
    m = Mesh(V, F, C)
    # skirt under the outer edge
    from collections import Counter
    cnt = Counter()
    for a, b, c in F:
        for e in ((a, b), (b, c), (c, a)):
            cnt[tuple(sorted(e))] += 1
    sk = []
    for a, b, c in F:
        for p, q in ((a, b), (b, c), (c, a)):
            if cnt[tuple(sorted((p, q)))] == 1:
                P0, P1 = V[p], V[q]
                o = len(sk) * 4
                sk.append([P0, P1, P1 - (0, 6, 0), P0 - (0, 6, 0)])
    if sk:
        SV = np.array(sk).reshape(-1, 3)
        SF = []
        for k in range(len(sk)):
            o = 4 * k
            SF += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
        skirt = Mesh(SV, SF, (0.42, 0.38, 0.32))
        return merge([m, skirt])
    return m


def stairs(p0, p1, w, y0, y1, c=STEP, riser=0.15):
    """A straight flight from p0 (level y0) to p1 (level y1), w wide."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0; L = float(np.linalg.norm(d))
    n = max(2, int(round(abs(y1 - y0) / riser)))
    ang = math.atan2(d[0], d[1])
    base = min(y0, y1) - 1.5
    out = []
    for k in range(n):
        top = y0 + (y1 - y0) * (k + 1) / n
        mid = p0 + d * (k + 0.5) / n
        out.append(box(w, top - base, L / n + 0.02, c).R(0, ang, 0).T(mid[0], base, mid[1]))
    return out


def curved_stairs(pl, w, y0, y1, c=STEP, riser=0.15):
    P = np.asarray(pl, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1); L = np.r_[0, np.cumsum(seg)]
    n = max(2, int(round(abs(y1 - y0) / riser)))
    base = min(y0, y1) - 1.5
    out = []
    for k in range(n):
        s = L[-1] * (k + 0.5) / n
        i = min(int(np.searchsorted(L, s) - 1), len(P) - 2); i = max(i, 0)
        t = (s - L[i]) / (seg[i] or 1)
        mid = P[i] + (P[i + 1] - P[i]) * t
        d = P[i + 1] - P[i]
        top = y0 + (y1 - y0) * (k + 1) / n
        out.append(box(w, top - base, L[-1] / n + 0.1, c).R(0, math.atan2(d[0], d[1]), 0).T(mid[0], base, mid[1]))
    return out


def balustrade(pl, h=1.0, closed=False, c=None, dy=0.0, yfn=None):
    """A stone balustrade following the ground of the model along a polyline."""
    c = c if c is not None else stone(0.97)
    P = [np.asarray(p, float) for p in pl] + ([np.asarray(pl[0], float)] if closed else [])
    out = []
    for a, b in zip(P, P[1:]):
        L = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(L / 2.0)))
        ang = math.atan2(b[0] - a[0], b[1] - a[1])
        for k in range(n):
            m = a + (b - a) * (k + 0.5) / n
            y = float((yfn or ground_y)(m[0], m[1])) + dy
            out.append(box(0.4, h + 0.6, L / n + 0.05, c).R(0, ang, 0).T(m[0], y - 0.6, m[1]))
    return out


def wall(pl, y0, y1, t=0.6, c=None):
    c = c if c is not None else stone(0.95)
    out = []
    for a, b in zip(pl, pl[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a)); m = (a + b) / 2
        out.append(box(t, y1 - y0, L + t, c).R(0, math.atan2(b[0] - a[0], b[1] - a[1]), 0).T(m[0], y0, m[1]))
    return out


def gardens():
    P = []
    # the ground round the basilica (sett), the raised terrace of the precinct, the steps of the parvis and portico
    for pl in ([(-12, 45), (-17, 45), (-17, 42), (-20, 38), (-23, 38), (-23, 33), (-28, 28)], [(13, 45), (18, 45), (18, 41), (24, 39), (24, 30), (28, 25)]):
        P += wall(pl, -1.0, TERR, t=0.8)                                              # front of the raised terrace
    P += stairs((0.5, 48.3), (0.5, 45.0), 24.0, 0.0, TERR)
    P += stairs((0.0, 40.0), (0.0, 34.0), 16.0, TERR, FLOOR)
    P += stairs((-21.5, 44.5), (-18.3, 40.0), 4.0, 0.0, TERR)
    P += stairs((22.5, 43.5), (19.3, 40.0), 4.0, 0.0, TERR)
    P += balustrade([(-17, 45), (-17, 42), (-20, 38), (-23, 38), (-23, 33), (-28, 28), (-28.5, 0)], yfn=precinct_y)
    P += balustrade([(18, 45), (18, 41), (24, 39), (24, 30), (28, 25), (28, 0)], yfn=precinct_y)
    P += balustrade([(-12, 45), (-17, 45)], yfn=precinct_y)
    P += balustrade([(13, 45), (18, 45)], yfn=precinct_y)
    # the edge of the parvis over the lawns, with the opening of the great stairs
    P += balustrade([(-39, 57), (-34, 60.5), (-28, 64.4), (-24, 65.4), (-7, 65.4)], dy=0.0)
    P += balustrade([(11, 64.4), (23, 65.4), (27, 64.4), (32, 61.4), (36, 58.4), (38.4, 54)], dy=0.0)
    # the great stairs down from the parvis (48 steps), to the road, then 34 steps to the horseshoe terrace
    P += stairs((2.5, 65.0), (2.5, 82.0), 12.0, 0.0, Y_ROAD)
    P += wall([(-3.8, 65), (-3.8, 82)], Y_ROAD - 1, 0.6, t=0.7)
    P += wall([(8.8, 65), (8.8, 82)], Y_ROAD - 1, 0.6, t=0.7)
    P += stairs((5.0, 94.0), (5.0, 102.5), 15.0, Y_ROAD - 0.6, Y_HS)
    P += balustrade([(-24, 106), (-12, 106), (-8, 102), (-3, 102)], dy=0.0)
    P += balustrade([(13, 102), (17, 102), (18, 102), (22, 106), (35, 105)], dy=0.0)
    # the horseshoe: retaining wall of the fountain terrace, the basin, two curved flights
    P += wall([(-23, 111), (-19, 111), (-12, 110), (-12, 115), (-1, 116), (9, 116), (19, 113), (23, 113), (23, 110), (32, 109)], Y_FOUNT - 1, Y_HS + 1.0, t=0.8)
    P.append(extrude(BASIN, Y_FOUNT - 0.5, Y_FOUNT + 0.55, stone(0.96), holes=[offset(BASIN, -0.5)]))
    P.append(extrude(offset(BASIN, -0.5), Y_FOUNT - 0.5, Y_FOUNT + 0.3, WATER))
    for x in (-6.0, 0.0, 6.0, 12.0, 18.0):                                           # water spouts on the wall
        P.append(B(x - 0.7, x + 0.7, Y_FOUNT + 0.3, Y_HS - 0.5, 116.3, 116.6, (0.55, 0.66, 0.72)))
    P += curved_stairs(STAIR_W, 3.6, Y_HS, Y_FOUNT)
    P += curved_stairs(STAIR_E, 3.6, Y_HS, Y_FOUNT)
    P += balustrade([(-28.8, 108.5), (-29, 115), (-28.2, 124.5), (-25, 127)], dy=0.0)
    P += balustrade([(37, 106.5), (41, 109), (44.5, 115), (45, 120), (43, 127)], dy=0.0)
    # the two octagonal gardens: central flights of 62 steps, flights on the slanting sides, balustrades
    for x0, z0, z1 in ((-1.5, 133.0, 159.0), (17.8, 132.0, 157.5)):
        P += stairs((x0, z0), (x0 + 1.5, z1), 4.5, Y_FOUNT, Y_LAND)
    for x0, z0, z1 in ((0.5, 164.0, 190.0), (19.5, 163.0, 188.5)):
        P += stairs((x0, z0), (x0 + 1.5, z1), 4.5, Y_LAND, Y_BOT1)
    for a, b in (((-11, 133), (-22, 143)), ((24, 131), (37, 140)), ((-21, 151), (-11, 158)), ((36, 147), (25, 157)),
                 ((-10, 166), (-20, 175)), ((27, 163), (39, 170)), ((-20, 182), (-4, 192)), ((39, 177), (26, 190))):
        P += stairs(a, b, 2.6, float(ground_y(*a)), float(ground_y(*b)))
    P += balustrade(OCT1[1:3] + OCT1[3:4], dy=0.0)
    P += balustrade([OCT1[5], OCT1[6], OCT1[7]], dy=0.0)
    P += balustrade(OCT2[1:3] + OCT2[3:4], dy=0.0)
    P += balustrade([OCT2[5], OCT2[6], OCT2[7]], dy=0.0)
    P += balustrade([(-6, 130.6), (-12, 131), (-19, 129)], dy=0.0)
    # the bottom: 14 steps to the place Saint-Pierre side, its low wall
    P += stairs((12.0, 195.0), (12.0, 200.0), 25.0, Y_BOT1, Y_BOT)
    P += wall([(39, 226), (40, 218), (36, 211), (30, 209), (23, 210), (19, 215), (11, 216), (5, 213)], Y_BOT - 1, Y_BOT + 0.8, t=0.5)
    return merge(P)


# ── Trees of the square (chestnuts, limes and planes on the slopes) ──────────
def blob(cx, cy, cz, r, flat, col, seed, seg=8, rings=5):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.3, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def tree(x, z, y, h, crown, seed):
    rr = np.random.default_rng(seed)
    BK = (0.33, 0.28, 0.23)
    FOL = tuple(np.clip(np.array((0.24, 0.36, 0.17)) * (0.85 + 0.3 * rr.random()), 0, 1))
    out = [cyl(0.35, 0.22, h * 0.55, BK, 6).T(x, y - 0.5, z)]
    cy = y + h * 0.62
    out.append(blob(x, cy, z, crown * 0.42, 0.85, FOL, seed))
    for k in range(3):
        a = rr.uniform(0, 2 * math.pi); d = crown * 0.22
        out.append(blob(x + d * math.cos(a), cy + rr.uniform(-0.5, 1.5), z + d * math.sin(a), crown * 0.3, 0.8, FOL, seed + k + 1, seg=7, rings=4))
    return out


def trees():
    rr = np.random.default_rng(1919)
    formal = [PARVIS, HORSESHOE, FPAVE, BASIN, OCT1, OCT2, LANDING, BOTTOM, ROAD] + LAWNS_TOP
    pts = []
    for _ in range(4000):
        x, z = rr.uniform(-56, 72), rr.uniform(60, 224)
        if not inside(REGION, x, z) or any(inside(p, x, z) for p in formal):
            continue
        if -9 < x < 14 and z < 108:                       # the axis of the great stairs stays open
            continue
        if min(along(pl, x, z)[0] for pl in (STAIR_W, STAIR_E)) < 4:
            continue
        if any(inside(offset(p, 3.0), x, z) for p in (OCT1, OCT2, HORSESHOE, FPAVE, ROAD, BOTTOM)):
            continue
        if all(math.hypot(x - a, z - b) > 8.5 for a, b in pts):
            pts.append((x, z))
        if len(pts) >= 70:
            break
    out = []
    for i, (x, z) in enumerate(pts):
        h = rr.uniform(11, 18)
        out += tree(x, z, float(ground_y(x, z)), h, h * 0.62, 300 + i)
    return merge(out), len(pts)


def main():
    out = ROOT / "models" / "Q28785"
    out.mkdir(parents=True, exist_ok=True)
    b = basilica()
    g = merge([ground(), gardens()])
    t, nt = trees()
    tris, size = write_glb(out / "model.glb", [("sacre_coeur", b), ("terraces_and_gardens", g), ("trees", t)], roughness=0.85)
    m = merge([b, g, t])
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles ({b.tris:,} basilica, {g.tris:,} gardens, {t.tris:,} in {nt} trees), "
          f"{size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}")


if __name__ == "__main__":
    main()
