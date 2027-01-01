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
- Heights of the domes, the drum, the turrets and the campanile measured on a level telephoto side view («SaintPierreSacréCoeur.JPG»,
  Wikimedia Commons), scaled on the mapped drum (Ø 20.9 m): drum windows 35–40 m, corbelled cornice 43.5 m, gallery
  45–50 m, main dome 50–67 m (Ø 19.2 m), its lantern to 78.5 m, cross 82 m; small domes 32–42 m, lanterns to 49 m;
  gable of the façade 34 m; campanile cornice 59 m, dome to 75 m, cross 84 m. The 20 windows of the drum counted there.

Axes (docs/MODEL_SPEC.md): +Y up, the main façade (the portico) faces +Z (heading 175.6°, south), +X to the east,
origin in the middle of the main dome; y = 0 is the parvis in front of the basilica (ground_at).

    python model_sources/Q28785_sacre_coeur.py   -> models/Q28785/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from meshkit import Mesh, merge, box, extrude, offset, noise3  # noqa: E402
from archkit import *  # noqa: E402,F403

ST, SC, IR, GL = "stone", "plaster", "hierro", "glass"
WALL, LIGHT, SHADE, DEEP = (0.905, 0.89, 0.85), (0.95, 0.94, 0.905), (0.80, 0.78, 0.735), (0.60, 0.58, 0.53)
TILE, TILE_D = (0.885, 0.872, 0.83), (0.79, 0.775, 0.725)
PANE, GREEN, IRON = (0.17, 0.18, 0.21), (0.36, 0.56, 0.48), (0.12, 0.13, 0.13)
STONE = np.array(LIGHT)
PAVE, SETT, STEP = (0.70, 0.68, 0.63), (0.56, 0.54, 0.51), (0.77, 0.75, 0.70)
GRASS, WOODF, WATER = (0.36, 0.48, 0.23), (0.26, 0.33, 0.19), (0.25, 0.40, 0.45)
FOUND = -10.0
FLOOR = 3.6            # floor of the basilica and of the portico, above the parvis
TERR = 1.7             # terrace round the basilica


def stone(k=1.0):
    return tuple(np.clip(STONE * k, 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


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


# ── Pieces of the Romano-Byzantine style ─────────────────────────────────────
def lit(o, d=0.45, t=0.28, lights=1, foot=True):
    """A round-headed window with its moulding, leads and glass."""
    recess(ST, o, d, SHADE, PANE, pmat=GL); band(ST, o, t, LIGHT, 0.12, foot=foot, n=4)
    u, w, a, b, r = o
    if w > 0.9:
        for y in np.arange(a + 0.7, b - r, 0.75):
            rect(IR, u - w / 2, u + w / 2, y, y + 0.05, IRON, -d + 0.03)
        rect(IR, u - 0.03, u + 0.03, a, b - 0.05, IRON, -d + 0.035)


def corbels(u0, u1, y, h, d, w=0.0, step=0.8, c=LIGHT):
    """A corbel table with its cornice, the mark of the whole building."""
    n = max(1, int(round((u1 - u0) / step))); g = (u1 - u0) / n
    for i in range(n):
        x = u0 + (i + 0.5) * g
        add(ST, [(x - 0.22 * g, y, w), (x + 0.22 * g, y, w), (x + 0.22 * g, y + 0.5 * h, w + 0.8 * d), (x - 0.22 * g, y + 0.5 * h, w + 0.8 * d)], c, (0, -1, 1))
        bx(ST, x - 0.22 * g, x + 0.22 * g, y, y + 0.5 * h, w, w + 0.8 * d, SHADE, "xX")
    bx(ST, u0, u1, y + 0.5 * h, y + h, w, w + d, c, "ZYyxX")


def shafts(u, y0, y1, w, r=0.16, n=2, c=LIGHT):
    """Engaged colonnettes with cushion capitals."""
    for i in range(n):
        x = u + (i - (n - 1) / 2) * 2.4 * r
        prism(ST, r, r, y0 + 0.25, y1 - 0.55, c, 6, x, w + 0.6 * r, caps="")
        bx(ST, x - 1.3 * r, x + 1.3 * r, y0, y0 + 0.25, w, w + 2 * r, c, "xXZY")
        lat(ST, [(r, y1 - 0.55), (1.7 * r, y1 - 0.15)], c, 6, x, w + 0.6 * r)
    bx(ST, u - n * 1.35 * r, u + n * 1.35 * r, y1 - 0.15, y1, w, w + 2.4 * r, c, "xXZYy")


def scales(prof, seg, x=0.0, z=0.0, step=0.72, lip=0.09):
    """A stone dome laid in overlapping courses, every third one plain: prof = [(r, y)] upwards."""
    P = np.array(prof, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    n = max(3, int(s[-1] / step))
    r, y = np.interp(np.linspace(0, s[-1], n + 1), s, P[:, 0]), np.interp(np.linspace(0, s[-1], n + 1), s, P[:, 1])
    for i in range(n):
        c = np.array(TILE_D if i % 3 == 2 else TILE)
        lat(ST, [(r[i] + lip, y[i]), (r[i + 1] + 0.01, y[i + 1])], c, seg, x, z)
        lat(ST, [(r[i] - 0.02, y[i] - 0.01), (r[i] + lip, y[i])], c * 0.72, seg, x, z)


def lantern(x, z, y0, yc, r, y1, n=8):
    """The slim round lantern of columns under a pointed cap of stone, with its finial: columns y0–yc, cap to y1."""
    lat(ST, [(r * 1.25, y0 - 0.5), (r * 1.25, y0), (r * 0.6, y0)], LIGHT, 12, x, z)
    lat(ST, [(r * 0.62, y0), (r * 0.62, yc)], (0.33, 0.32, 0.31), 8, x, z)
    for k in range(n):
        a = 2 * math.pi * k / n
        prism(ST, 0.15 * r, 0.13 * r, y0, yc, LIGHT, 5, x + r * math.cos(a), z + r * math.sin(a), caps="")
    h = y1 - yc
    lat(ST, [(r * 0.8, yc - 0.02), (r * 1.2, yc), (r * 1.2, yc + 0.07 * h), (r * 1.1, yc + 0.09 * h)], LIGHT, 12, x, z)
    scales([(r * 1.1, yc + 0.09 * h), (r * 1.05, yc + 0.3 * h), (r * 0.8, yc + 0.58 * h), (r * 0.4, yc + 0.84 * h), (r * 0.16, yc + 0.95 * h)], 12, x, z, step=max(0.35, 0.13 * h), lip=0.05)
    lat(ST, [(r * 0.16, yc + 0.95 * h), (r * 0.3, y1), (0.0, y1 + 0.25 * r)], LIGHT, 8, x, z)


def cross(x, y, z, h):
    bx(ST, x - 0.1, x + 0.1, y, y + h, z - 0.1, z + 0.1, LIGHT); bx(ST, x - 0.28 * h, x + 0.28 * h, y + 0.56 * h, y + 0.68 * h, z - 0.1, z + 0.1, LIGHT)


def octo(r, x=0.0, z=0.0):
    """Octagon with flat faces to the axes; r = inner radius."""
    R_ = r / math.cos(math.pi / 8)
    return [(x + R_ * math.cos(math.pi / 8 + k * math.pi / 4), z + R_ * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]


def turret(x, z, y0, y1, r, h, slit=True):
    """A corner turret: octagonal, corbelled, with a scaled stone cap."""
    Q = octo(r, x, z)
    mould(ST, Q, [(0.12, y0), (0.12, y0 + 0.5), (0, y0 + 0.6), (0, y1 - 0.55), (0.22, y1 - 0.3), (0.22, y1)], [SHADE, LIGHT, WALL, SHADE, LIGHT], top=LIGHT)
    for k in range(4):
        with at(90 * k, x, z):
            with at(0, 0, r):
                rect(GL, -0.16, 0.16, y1 - 2.4, y1 - 1.1, PANE, 0.02)
    scales([(r * 1.02, y1), (r * 1.0, y1 + 0.25 * h), (r * 0.78, y1 + 0.55 * h), (r * 0.4, y1 + 0.85 * h), (r * 0.14, y1 + h)], 10, x, z, step=0.5, lip=0.06)
    lat(ST, [(r * 0.12, y1 + h - 0.05), (r * 0.26, y1 + h + 0.25), (0, y1 + h + 0.7)], LIGHT, 6, x, z)


def rosette(u, y, r, w):
    """The dark round window with a lobed frame."""
    disc(GL, u, y, r, PANE, w + 0.03, 16); ring(ST, u, y, r * 1.12, r * 1.4, LIGHT, w + 0.14, 20); ring(ST, u, y, r * 0.98, r * 1.14, SHADE, w + 0.06, 20)
    for k in range(10):
        a = 2 * math.pi * k / 10
        disc(ST, u + r * 0.99 * math.cos(a), y + r * 0.99 * math.sin(a), 0.2 * r, SHADE, w + 0.07, 6)
        bar(IR, (u, y), (u + 0.85 * r * math.cos(a + 0.314), y + 0.85 * r * math.sin(a + 0.314)), 0.07, DEEP, w + 0.05)


# ── The domes ────────────────────────────────────────────────────────────────
def small_dome(cx, cz):
    """One of the four small domes: a square base with a rose, an octagon with twin windows, the dome and its lantern."""
    sx, sz = np.sign(cx), np.sign(cz)
    q = 5.75
    sq = [(cx + q, cz - q), (cx + q, cz + q), (cx - q, cz + q), (cx - q, cz - q)]
    for a, b, L in sides(sq):
        m = ((a[0] + b[0]) / 2 - cx, (a[1] + b[1]) / 2 - cz)
        with side(a, b):
            rect(ST, -L / 2, L / 2, 15.8, 23.6, WALL)
            if m[0] * sx > 1 or m[1] * sz > 1:                                 # the two outer faces: a great blind arch and the rose
                o = op(0, 7.4, 16.6, 22.6, 3.7)
                band(ST, o, 0.55, LIGHT, 0.35, n=8); band(ST, op(0, 6.7, 16.6, 22.25, 3.35), 0.35, SHADE, 0.2, n=8)
                rosette(0, 19.3, 1.75, 0.0)
                bx(ST, -L / 2, L / 2, 15.9, 16.6, 0, 0.45, LIGHT, "ZYxX")
            for s in (-1, 1):
                bx(ST, *sorted((s * L / 2, s * (L / 2 - 0.9))), 16.6, 23.0, 0, 0.3, LIGHT, "xXZY")
            corbels(-L / 2, L / 2, 23.0, 0.8, 0.4)
    O = octo(5.35, cx, cz)
    # stone slopes from the square to the octagon
    for k in range(4):
        i, j = 2 * k, 2 * k + 1
        a, b = O[i], O[j]
        cr = (cx + q * np.sign(a[0] - cx), cz + q * np.sign(a[1] - cz))
        up(ST, [(a[0], 25.8, a[1]), (b[0], 25.8, b[1]), (cr[0], 23.8, cr[1])], TILE)
        for p in (a, b):
            f = (p[0], cr[1]) if abs(p[0] - cx) < abs(p[1] - cz) + 1e-6 else (cr[0], p[1])
            up(ST, [(p[0], 25.8, p[1]), (f[0], 23.8, f[1]), (cr[0], 23.8, cr[1])], TILE_D)
    deck(ST, sq, 23.8, SHADE)
    for a, b, L in sides(O):
        with side(a, b):
            al = [op(s * 0.72, 0.95, 26.4, 30.0, 0.475) for s in (-1, 1)]
            wall(ST, -L / 2, L / 2, 23.7, 31.4, WALL, 0, al, n=3)
            for o in al:
                recess(ST, o, 0.4, SHADE, PANE, pmat=GL, n=3); band(ST, o, 0.2, LIGHT, 0.1, n=3)
            for u in (0, -1.45, 1.45):
                shafts(u, 26.3, 29.55, 0.0, 0.11, 1)
            rect(ST, -L / 2, L / 2, 25.8, 26.1, LIGHT, 0.1)
            corbels(-L / 2 - 0.1, L / 2 + 0.1, 30.6, 0.85, 0.42, step=0.62)
            for s in (-1, 1):
                bx(ST, *sorted((s * (L / 2 + 0.05), s * (L / 2 - 0.35))), 25.8, 30.6, 0, 0.16, LIGHT, "xXZ")
    deck(ST, [tuple(p) for p in grow(O, 0.42)], 31.45, LIGHT)
    lat(ST, [(5.3, 31.45), (5.3, 32.1), (4.95, 32.2)], LIGHT, 28, cx, cz)
    for k in range(8):                                                         # little beasts at the angles
        a = math.pi / 8 + k * math.pi / 4
        ball(ST, cx + 5.7 * math.cos(a), 31.75, cz + 5.7 * math.sin(a), 0.35, LIGHT, 5)
    scales([(4.9, 32.2), (4.92, 34.4), (4.6, 37.0), (4.0, 38.7), (3.0, 40.0), (2.1, 40.9), (1.45, 41.7), (1.25, 42.4)], 28, cx, cz, step=0.7)
    lantern(cx, cz, 42.9, 45.2, 1.0, 48.6)
    cross(cx, 48.7, cz, 1.0)


def main_dome():
    n = 20
    R_ = 10.45
    h = R_ * math.tan(math.pi / n)
    mould(ST, octo(10.75), [(0, 23.6), (0, 32.4), (0.4, 32.6), (0.4, 33.0), (0, 33.4)], [WALL, LIGHT, LIGHT, SHADE], top=SHADE)
    for k in range(n):
        with at(360 * k / n):
            with at(0, 0, R_):
                o = op(0, 1.95, 34.7, 40.2, 0.975)
                wall(ST, -h, h, 33.2, 43.2, WALL, 0, [o]); lit(o, 0.7, 0.3)
                band(ST, op(0, 2.55, 34.7, 40.5, 1.275), 0.22, SHADE, 0.2)
                corbels(-h - 0.05, h + 0.05, 42.0, 1.5, 0.85, step=0.8)
                rect(ST, -h, h, 41.2, 41.45, LIGHT, 0.12)
        with at(360 * (k + 0.5) / n):
            with at(0, 0, R_ * 1.005):
                shafts(0, 33.6, 39.4, 0.05, 0.2, 1); shafts(0, 39.5, 42.0, 0.05, 0.12, 1)
        # the gallery under the dome: groups of four small arches between piers
        g = 9.95 * math.tan(math.pi / n)
        with at(360 * k / n):
            with at(0, 0, 9.95):
                al = [op((i - 1.5) * 0.62, 0.46, 46.0, 48.2, 0.23) for i in range(4)]
                wall(ST, -g, g, 43.4, 50.0, WALL, 0, al, n=2)
                for q in al:
                    recess(ST, q, 0.45, SHADE, (0.13, 0.13, 0.14), pmat=GL, n=2)
                bx(ST, -1.3, 1.3, 45.75, 46.0, 0, 0.16, LIGHT, "xXZY"); rect(ST, -1.35, 1.35, 48.45, 48.65, LIGHT, 0.08)
        with at(360 * (k + 0.5) / n):
            with at(0, 0, 9.98):
                bx(ST, -0.3, 0.3, 43.5, 49.2, -0.1, 0.35, LIGHT, "xXZ"); ball(ST, 0, 49.35, 0.45, 0.32, LIGHT, 5)
    lat(ST, [(11.2, 43.4), (11.35, 43.5), (11.35, 44.3), (10.9, 44.35), (10.9, 44.9), (10.6, 44.9), (10.6, 44.4), (9.9, 44.4)], LIGHT, 60)
    lat(ST, [(10.0, 49.1), (10.55, 49.5), (10.55, 50.0), (10.1, 50.1), (10.1, 50.5), (9.7, 50.6)], LIGHT, 60)
    scales([(9.65, 50.6), (9.65, 53.3), (9.45, 55.6), (8.85, 58.4), (7.6, 61.2), (6.2, 63.0), (4.7, 64.3), (3.4, 65.4), (2.4, 66.6), (2.0, 67.9)], 48, step=0.72, lip=0.1)
    for k in range(4):                                                         # the small dormers
        with at(45 + 90 * k):
            bx(ST, -0.45, 0.45, 51.2, 52.3, 9.3, 10.1, LIGHT, "xXZY"); rect(GL, -0.25, 0.25, 51.35, 52.05, PANE, 10.12)
    lantern(0, 0, 69.0, 72.7, 1.72, 79.6, 12)
    cross(0, 79.9, 0, 2.2)


def campanile():
    cx, cz = 0.0, -54.8
    H = 59.0
    w = lambda y: 6.6 - 1.05 * np.clip((y - 14) / (H - 14), 0, 1)               # noqa: E731
    with at(180, cx, cz):
        for k in range(4):
            with at(90 * k):
                # battered faces: corner piers and a recessed bay with three tall lights
                ys = [FOUND, 14.0, 26.0, 34.0, 48.8, 51.0, H]
                for a, b in zip(ys, ys[1:]):
                    wa, wb = w(a), w(b)
                    for s in (-1, 1):
                        P = [(s * wa, a, wa), (s * 3.3, a, wa), (s * 3.3, b, wb), (s * wb, b, wb)]
                        add(ST, P, WALL, (0, 0, 1))
                        add(ST, [(s * 3.3, a, wa), (s * 3.3, a, wa - 0.7), (s * 3.3, b, wb - 0.7), (s * 3.3, b, wb)], SHADE, (-s, 0, 0))
                    if b <= 34.0 or a in (48.8,):
                        add(ST, [(-3.3, a, wa - 0.7 * (b <= 34 and a >= 26)), (3.3, a, wa - 0.7 * (b <= 34 and a >= 26)), (3.3, b, wb - 0.7 * (b <= 34 and a >= 26)), (-3.3, b, wb - 0.7 * (b <= 34 and a >= 26))], WALL, (0, 0, 1))
                z = w(41) - 0.75
                with at(0, 0, z):
                    al = [op(u, 1.15, y, y + 2.75, 0.0 if j < 4 else 0.575) for u in (-1.9, 0, 1.9) for j, y in enumerate((34.4, 37.2, 40.0, 42.8, 45.6))]
                    wall(ST, -3.3, 3.3, 34.0, 49.6, WALL, 0, al, n=3)
                    for o in al:
                        recess(ST, o, 0.7, SHADE, (0.15, 0.15, 0.16), pmat=GL, n=3)
                        bx(ST, o[0] - 0.57, o[0] + 0.57, o[2], o[2] + 0.8, -0.4, -0.25, LIGHT, "ZY")
                    for u in (-2.85, -0.95, 0.95, 2.85):
                        shafts(u, 34.0, 48.4, 0.0, 0.17, 1)
                with at(0, 0, w(54)):
                    o = op(0, 3.9, 51.9, 56.6, 1.95)
                    wall(ST, -3.3, 3.3, 51.0, H, WALL, -0.02, [o], n=6)
                    recess(ST, o, 1.1, SHADE, (0.13, 0.13, 0.14), w0=-0.02, pmat=GL, n=6); band(ST, o, 0.5, LIGHT, 0.25, n=6)
                    bx(ST, -2.6, 2.6, 51.4, 51.9, -0.1, 0.55, LIGHT, "xXZYy")
                corbels(-w(H) - 0.3, w(H) + 0.3, H - 1.3, 1.5, 0.75, w(H))
        S = lambda q: [(q, -q), (q, q), (-q, q), (-q, -q)]                      # noqa: E731
        mould(ST, S(5.55), [(0.3, H), (0.3, H + 0.6), (-0.2, H + 0.9), (-0.2, H + 1.4), (-1.0, 61.9)], [LIGHT, SHADE, WALL, TILE], top=LIGHT)
        for s in (-1, 1):
            for t in (-1, 1):
                ball(ST, s * 5.2, H + 1.7, t * 5.2, 0.7, LIGHT, 6, (1, 1.3, 1))
        lat(ST, [(5.4, 61.2), (5.4, 61.9), (5.1, 62.0), (5.1, 65.0), (5.45, 65.3), (5.45, 65.8), (5.1, 65.9)], LIGHT, 32)
        for k in range(24):
            with at(15 * k):
                with at(0, 0, 5.08):
                    o = op(0, 0.75, 62.4, 64.8, 0.375); flat(GL, shape(o, n=2), PANE, 0.06); band(ST, o, 0.13, LIGHT, 0.14, n=2)
        scales([(5.05, 65.9), (4.85, 68.2), (4.1, 70.2), (3.1, 72.1), (2.2, 74.0), (1.75, 75.3)], 28, step=0.7)
        lantern(0, 0, 75.8, 78.0, 1.35, 82.4, 10)
        cross(0, 82.6, 0, 1.7)


# ── The body ─────────────────────────────────────────────────────────────────
def equestrian(x, y, z, king):
    """Joan of Arc and Saint Louis (Hippolyte Lefèbvre, 1927), bronze turned green."""
    bx(IR, x - 0.75, x + 0.75, y, y + 0.25, z - 1.5, z + 1.5, GREEN)
    horse(IR, x, y + 0.25, z, 2.1, GREEN, ang=-90, rear=0.05, seg=6)
    figure(IR, x, y + 1.25, z - 0.1, 3.0, GREEN, robe=king, helmet=not king, la=((0.2, 0.86, 0.06), (0.24, 1.08, 0.1)), ll=((0.2, 0.36, 0.14), (0.2, 0.14, 0.02)), rl=((-0.2, 0.36, 0.14), (-0.2, 0.14, 0.02)), held="sword")
    if king:
        limb(IR, (x - 0.3, y + 3.3, z - 0.3), (x - 0.5, y + 1.6, z - 1.4), 0.35, 0.6, GREEN, 6)


def portico():
    z0, z1 = 28.9, 33.6
    bx("losas", -8.4, 8.4, -2.0, FLOOR, z0 - 0.6, 34.2, STEP, "xXZY")
    al = [op(u, 3.5, FLOOR, 9.9, 1.75) for u in (-5.05, 0.0, 5.05)]
    with at(0, 0, z1):
        wall(ST, -7.9, 7.9, FLOOR, 11.0, WALL, 0, al, n=8)
        for o in al:
            recess(ST, o, 0.9, SHADE, SHADE, pane=False, n=8)
            for t, w, c in ((0.3, 0.12, SHADE), (0.62, 0.26, LIGHT)):
                band(ST, o, t, c, w, n=8)
        for u in (-7.35, -2.52, 2.52, 7.35):
            shafts(u, FLOOR + 0.9, 8.2, 0.12, 0.17, 3 if abs(u) < 5 else 2); bx(ST, u - 0.72, u + 0.72, FLOOR, FLOOR + 0.9, 0, 0.62, LIGHT, "xXZY")
            ball(SC, u, 9.6, 0.15, 0.55, LIGHT, 6, (1, 1, 0.4))
        corbels(-7.9, 7.9, 10.9, 0.95, 0.55)
        bx(ST, -7.9, 7.9, 11.85, 12.7, -0.45, 0.05, WALL, "zZ"); bx(ST, -7.9, 7.9, 12.7, 12.95, -0.55, 0.15, LIGHT, "zZYy")
    for s in (-1, 1):
        with side((s * 7.9, (z0 + z1) / 2 + s * (z1 - z0) / 2), (s * 7.9, (z0 + z1) / 2 - s * (z1 - z0) / 2)):
            rect(ST, -(z1 - z0) / 2, (z1 - z0) / 2, FLOOR, 12.7, WALL)
        x0, x1 = sorted((s * 7.95, s * 9.65))                                  # the tall pedestals, streaked with green
        bx(ST, x0, x1, FOUND, 12.6, 29.6, 34.6, WALL, "xXzZ"); bx(ST, x0 - 0.2, x1 + 0.2, 12.6, 13.2, 29.4, 34.8, LIGHT, "xXzZYy")
        bx(ST, x0 - 0.35, x1 + 0.35, FOUND, 3.0, 29.3, 34.95, SHADE, "xXzZY")
        for q in (0.25, 0.8, 1.3):
            rect(ST, 0, 0, 0, 0, WALL)
            with at(0, x0, 34.6):
                rect(ST, q, q + 0.22, 7.5 + 2 * q, 12.6, (0.68, 0.75, 0.68), 0.015)
        equestrian(s * 8.8, 13.2, 32.2, s < 0)
    up(ST, [(-7.9, 12.0, z0), (7.9, 12.0, z0), (7.9, 12.0, z1), (-7.9, 12.0, z1)], SHADE)
    add(ST, [(-7.9, 10.6, z0), (7.9, 10.6, z0), (7.9, 10.6, z1), (-7.9, 10.6, z1)], SHADE, (0, -1, 0))
    with at(0, 0, 28.92):                                                      # the three doors and their mosaics
        rect(ST, -7.9, 7.9, FLOOR, 10.6, SHADE, 0)
        for u in (-5.05, 0, 5.05):
            o = op(u, 2.9, FLOOR, 9.2, 1.45)
            flat("gilt", shape(op(u, 2.9, 7.0, 9.2, 1.45)), (0.72, 0.60, 0.34), 0.04); band(ST, o, 0.4, LIGHT, 0.2)
            rect(IR, u - 1.0, u + 1.0, FLOOR, 6.6, (0.26, 0.17, 0.11), 0.06); bx(ST, u - 1.45, u + 1.45, 6.6, 7.0, 0, 0.2, LIGHT, "Zy")
            for i in (-1, 0, 1):
                figure(SC, u + 0.65 * i, 7.05, 0.1, 1.35 + 0.35 * (i == 0), LIGHT, robe=True, seg=4, flat_z=0.5)


def front():
    """The façade over the portico: three arched bays, the gable and the shrine of the Sacred Heart."""
    with at(0, 0, 28.9):
        big = op(0, 1.75, 14.2, 20.6, 0.875)
        sm = [op(s * 5.3, 1.05, 14.0, 17.0, 0.5) for s in (-1, 1)]
        wall(ST, -8.2, 8.2, FLOOR, 24.0, WALL, 0, [big] + sm, n=5)
        lit(big, 0.6, 0.25)
        for o in sm:
            lit(o, 0.5, 0.2)
        for u, w, t in ((0, 3.4, 22.3), (-5.3, 3.3, 21.3), (5.3, 3.3, 21.3)):
            o = op(u, w, 13.2, t, w / 2)
            band(ST, o, 0.35, LIGHT, 0.5, n=8); band(ST, op(u, w + 0.7, 13.2, t + 0.35, w / 2 + 0.35), 0.4, SHADE, 0.3, n=8)
            for s in (-1, 1):
                shafts(u + s * (w / 2 + 0.3), 13.2, t - w / 2, 0.0, 0.17, 2)
            if u:                                                              # the reliefs: the Samaritan woman and Mary Magdalene
                flat(SC, shape(op(u, 2.0, 17.6, 20.4, 1.0)), DEEP, 0.03); band(ST, op(u, 2.0, 17.6, 20.4, 1.0), 0.22, LIGHT, 0.2, foot=True)
                figure(SC, u - 0.45, 17.65, 0.15, 2.3, LIGHT, robe=True, lean=6, flat_z=0.6); figure(SC, u + 0.5, 17.65, 0.15, 1.6, LIGHT, robe=True, lean=-14, flat_z=0.6)
        for s in (-1, 1):
            corbels(*sorted((s * 3.2, s * 8.0)), 23.0, 1.0, 0.55)
        # the gable, cut by the shrine
        k = (32.0 - 24.0) / 10.5
        for s in (-1, 1):
            flat(ST, [(s * 3.0, 24.0), (s * 8.4, 24.0), (s * 8.4, 32.0 - 8.4 * k + 0.6), (s * 3.0, 32.0 - 3.0 * k)][::s], WALL, 0)
            P, Q = (s * 9.6, 32.9 - 9.6 * k), (s * 3.0, 32.9 - 3.0 * k)
            slab(ST, [(P[0], P[1] - 0.95), (Q[0], Q[1] - 0.95), Q, P], -0.9, 0.55, LIGHT)
            for i in range(9):
                u = s * (3.5 + i * 0.62)
                y = 32.9 - abs(u) * k - 1.25
                bx(ST, u - 0.15, u + 0.15, y, y + 0.4, 0, 0.4, LIGHT, "xXZy")
            ball(SC, s * 5.2, 26.2, 0.1, 0.8, LIGHT, 7, (1, 0.8, 0.3))
        bx(ST, -3.1, 3.1, 22.9, 24.6, 0, 0.75, WALL, "xXZYy")
        letters("COR JESU SACRATISSIMUM", 23.6, 0.77, 0.04, DEEP, IR)
        o = op(0, 2.6, 25.2, 31.0, 1.3)
        with at(0, 0, 0.6):
            wall(ST, -3.0, 3.0, 24.6, 32.6, WALL, 0, [o], n=6); recess(ST, o, 1.2, SHADE, SHADE, n=6, k=0.8); band(ST, o, 0.35, LIGHT, 0.2, n=6)
            for s in (-1, 1):
                shafts(s * 2.2, 25.0, 29.6, 0.0, 0.17, 2); bx(ST, *sorted((s * 3.0, s * 3.0)), 24, 24, 0, 0, WALL)
                with side((s * 3.0, -1.1 + s * 1.1), (s * 3.0, -1.1 - s * 1.1)):
                    rect(ST, -1.1, 1.1, 24.0, 32.6, WALL)
            rect(ST, -3.0, 3.0, 24.6, 25.0, LIGHT, 0.12)
            slab(ST, [(-3.4, 32.3), (3.4, 32.3), (0, 34.3)], -2.4, 0.45, LIGHT); slab(ST, [(-2.2, 32.55), (2.2, 32.55), (0, 33.75)], 0.3, 0.5, WALL)
            ball(ST, 0, 34.8, -0.4, 0.75, LIGHT, 7, (1, 0.9, 1)); cross(0, 35.2, -0.4, 0.9)
            figure(SC, 0, 25.3, -0.35, 5.0, (0.90, 0.885, 0.85), robe=True, la=((0.2, 0.66, 0.12), (0.12, 0.70, 0.24)), ra=((-0.2, 0.66, 0.12), (-0.14, 0.60, 0.24)), seg=7)
    for s in (-1, 1):
        turret(s * 9.45, 28.3, FLOOR, 28.8, 1.55, 3.4)


def basilica():
    P = [tuple(p) for p in grow(OUT, 0.35)]
    mould(ST, OUT, [(0.5, FOUND), (0.5, FLOOR - 0.9), (0.2, FLOOR - 0.4), (0.0, FLOOR)], [SHADE, LIGHT, SHADE], top=SHADE)
    for a, b, L in sides(BASE):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        with side(a, b):
            al = []
            front_ = abs(m[1] - 25.4) < 1.0 and L > 20
            if front_:
                al = [op(s * u, 1.1, 5.6, 11.2, 0.55) for s in (-1, 1) for u in (12.4, 17.4)]
            elif L > 20:                                                       # the long sides: chapels between buttresses
                n = 7
                al = [op((i - 3) * L / n, 1.5 if i in (2, 3, 4) else 1.2, 6.2, 12.6, 0.75 if i in (2, 3, 4) else 0.6) for i in range(n)]
            elif L > 2.4 and m[1] > -52:
                al = [op(0, min(1.3, 0.42 * L), 6.6, 12.2, min(1.3, 0.42 * L) / 2)]
            wall(ST, -L / 2, L / 2, FLOOR - 0.3, 15.0, WALL, 0, al)
            for o in al:
                lit(o, 0.4, 0.22)
            if L > 20 and not front_:
                for i in range(8):
                    u = (i - 3.5) * L / 7
                    bx(ST, u - 0.55, u + 0.55, FLOOR - 0.3, 13.6, 0, 0.75, WALL, "xXZ"); add(ST, [(u - 0.55, 13.6, 0.75), (u + 0.55, 13.6, 0.75), (u + 0.55, 14.6, 0), (u - 0.55, 14.6, 0)], TILE, (0, 1, 1))
            rect(ST, -L / 2, L / 2, 5.2, 5.5, LIGHT, 0.06)
            if L > 0.9:
                corbels(-L / 2, L / 2, 14.7, 1.1, 0.4)
                bx(ST, -L / 2, L / 2, 15.8, 16.5, -0.5, 0.1, LIGHT, "zZY")
    deck(ST, BASE, 15.8, TILE_D)
    # nave and transept
    gab = 32.0
    for z, s in ((-28.5, -1), (27.8, 1)):
        pass
    for s in (-1, 1):
        with side((s * 10.75, 0 + s * 28), (s * 10.75, 0 - s * 28)):
            al = [op(-s * z, 1.3, 17.6, 22.4, 0.65) for z in (-25.0, -21.0, 21.6, 25.4)]
            wall(ST, -28, 28, 15.8, 24.0, WALL, 0, al)
            for o in al:
                lit(o, 0.4, 0.22)
            corbels(-28, 28, 23.2, 0.9, 0.4)
    hip(ST, [(11.1, -28.5), (11.1, 28.6), (-11.1, 28.6), (-11.1, -28.5)], 24.05, 8.0, TILE, (0, 0))
    add(ST, [(-11.1, 24.05, -28.5), (11.1, 24.05, -28.5), (0, 32.05, -28.5)], WALL, (0, 0, -1))
    hip(ST, [(-24.6, -11.1), (24.6, -11.1), (24.6, 10.4), (-24.6, 10.4)][::-1], 24.05, 8.0, TILE, (0, 0))
    for s in (-1, 1):
        for z, q in ((-11.0, -1), (10.3, 1)):
            with side((s * 17.8 - q * 7.1, z), (s * 17.8 + q * 7.1, z)):
                rect(ST, -7.1, 7.1, 15.8, 24.0, WALL); corbels(-7.1, 7.1, 23.2, 0.9, 0.4)
        with at(90 * s, s * 24.9, -0.35):                                       # the ends of the transept
            tall = [op(u, 1.25, 17.4, 23.2 + (0.9 if u == 0 else 0), 0.625) for u in (-1.9, 0, 1.9)]
            wall(ST, -10.7, 10.7, 15.6, 24.0, WALL, 0, tall); flat(ST, [(-10.7, 24.0), (10.7, 24.0), (0, 32.0)], WALL, 0)
            for o in tall:
                lit(o, 0.5, 0.22)
            o = op(0, 6.6, 16.6, 26.2, 3.3); band(ST, o, 0.6, LIGHT, 0.55, n=8); band(ST, op(0, 7.8, 16.6, 26.8, 3.9), 0.4, SHADE, 0.3, n=8)
            for q in (-1, 1):
                shafts(q * 3.65, 16.6, 22.9, 0.1, 0.22, 2)
                slab(ST, [(q * 11.1, 24.0), (0, 32.4), (0, 33.2), (q * 11.1, 24.9)], -0.8, 0.5, LIGHT)
            rosette(0, 28.3, 0.95, 0.0); cross(0, 33.1, 0, 1.5)
            for q in (-1, 1):                                                  # the crenellated corner towers
                a, b = sorted((q * 7.6, q * 11.4))
                bx(ST, a, b, 15.6, 27.2, -3.6, 0.55, WALL, "xXzZ"); rect(GL, (a + b) / 2 - 0.25, (a + b) / 2 + 0.25, 22.6, 24.6, PANE, 0.57); band(ST, op((a + b) / 2, 0.5, 22.6, 24.6, 0), 0.2, LIGHT, 0.65, foot=True)
                for (p, r_, L) in sides([(a, -3.6), (b, -3.6), (b, 0.55), (a, 0.55)]):
                    with side(p, r_):
                        corbels(-L / 2, L / 2, 26.6, 0.8, 0.3); merlons(ST, -L / 2 - 0.2, L / 2 + 0.2, 27.4, 0.9, 0.9, 0.55, 0.4, LIGHT, 0.3)
                deck(ST, [(a, -3.6), (b, -3.6), (b, 0.55), (a, 0.55)], 27.4, TILE_D)
    # the choir, its ambulatory and their stone roofs
    for ring_, y0, y1, yr, k, ww in ((AMBUL, 15.8, 21.4, 23.6, 0.86, 1.3), (CHOIR, 15.8, 24.6, 32.0, 0.25, 1.4)):
        for a, b, L in sides(ring_):
            with side(a, b):
                al = [op(0, ww, y0 + (1.0 if ring_ is AMBUL else 8.0) * 1.0, y1 - 1.2, ww / 2)] if 2.5 < L < 12 and ring_ is AMBUL else []
                wall(ST, -L / 2, L / 2, y0, y1, WALL, 0, al)
                for o in al:
                    lit(o, 0.4, 0.22)
                corbels(-L / 2, L / 2, y1 - 0.8, 0.9, 0.4)
        Q = np.array(ring_, float); c = np.array((0.0, -31.0)); T = c + k * (Q - c)
        e = 6
        for i in range(e):                                                     # courses of stone tiles
            A, B_ = Q + (T - Q) * i / e, Q + (T - Q) * (i + 1) / e
            loop(ST, A, y1 + 0.1 + (yr - y1) * i / e, B_, y1 + 0.1 + (yr - y1) * (i + 1) / e, TILE if i % 2 else TILE_D, "up")
        deck(ST, [tuple(p) for p in T], yr + 0.1, TILE)
    for cx, cz in ((-13.9, 13.8), (13.9, 13.8), (-14.3, -13.8), (14.3, -13.8)):
        small_dome(cx, cz)
    for cx, cz in ((-20.6, 20.6), (20.6, 20.6), (-20.8, -19.6), (20.8, -19.6)):
        turret(cx, cz, 15.8, 23.4, 1.35, 3.6)
    main_dome(); campanile(); front(); portico()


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
        mesh("suelo", m); mesh("suelo", skirt)


def stairs(p0, p1, w, y0, y1, c=STEP, riser=0.3):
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


def curved_stairs(pl, w, y0, y1, c=STEP, riser=0.3):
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


def rail(pl, h=1.0, closed=False, c=None, dy=0.0, yfn=None):
    """A stone balustrade with its balusters, following the ground of the model along a polyline."""
    P = [np.asarray(p, float) for p in pl] + ([np.asarray(pl[0], float)] if closed else [])
    f = yfn or ground_y
    for a, b in zip(P, P[1:]):
        L = float(np.linalg.norm(b - a))
        n = max(1, int(round(L / 3.6)))
        for k in range(n):
            p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
            m = (p + q) / 2
            y = float(f(m[0], m[1])) + dy; lo = min(float(f(*p)), float(f(*q)), y) + dy - 0.5
            g = float(np.linalg.norm(q - p))
            with side(tuple(p), tuple(q)):
                bx(ST, -g / 2, g / 2, lo, y + 0.18, -0.2, 0.2, SHADE, "zZY"); bx(ST, -g / 2, g / 2, y + h - 0.16, y + h, -0.24, 0.24, LIGHT, "zZYy")
                bx(ST, -g / 2 - 0.25, -g / 2 + 0.25, lo, y + h + 0.06, -0.27, 0.27, LIGHT, "xXzZY")
                w = int((g - 0.5) / 0.55)
                for i in range(w):
                    x = -g / 2 + 0.25 + (i + 0.5) * (g - 0.5) / w
                    prism(ST, 0.12, 0.09, y + 0.18, y + h - 0.16, LIGHT, 4, x, 0, caps="")


def retaining(pl, y0, y1, t=0.6, c=None):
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
        P += retaining(pl, -1.0, TERR, t=0.8)                                              # front of the raised terrace
    P += stairs((0.5, 48.3), (0.5, 45.0), 24.0, 0.0, TERR)
    P += stairs((0.0, 40.0), (0.0, 34.0), 16.0, TERR, FLOOR)
    P += stairs((-21.5, 44.5), (-18.3, 40.0), 4.0, 0.0, TERR)
    P += stairs((22.5, 43.5), (19.3, 40.0), 4.0, 0.0, TERR)
    rail([(-17, 45), (-17, 42), (-20, 38), (-23, 38), (-23, 33), (-28, 28), (-28.5, 0)], yfn=precinct_y)
    rail([(18, 45), (18, 41), (24, 39), (24, 30), (28, 25), (28, 0)], yfn=precinct_y)
    rail([(-12, 45), (-17, 45)], yfn=precinct_y)
    rail([(13, 45), (18, 45)], yfn=precinct_y)
    # the edge of the parvis over the lawns, with the opening of the great stairs
    rail([(-39, 57), (-34, 60.5), (-28, 64.4), (-24, 65.4), (-7, 65.4)], dy=0.0)
    rail([(11, 64.4), (23, 65.4), (27, 64.4), (32, 61.4), (36, 58.4), (38.4, 54)], dy=0.0)
    # the great stairs down from the parvis (48 steps), to the road, then 34 steps to the horseshoe terrace
    P += stairs((2.5, 65.0), (2.5, 82.0), 12.0, 0.0, Y_ROAD)
    P += retaining([(-3.8, 65), (-3.8, 82)], Y_ROAD - 1, 0.6, t=0.7)
    P += retaining([(8.8, 65), (8.8, 82)], Y_ROAD - 1, 0.6, t=0.7)
    P += stairs((5.0, 94.0), (5.0, 102.5), 15.0, Y_ROAD - 0.6, Y_HS)
    rail([(-24, 106), (-12, 106), (-8, 102), (-3, 102)], dy=0.0)
    rail([(13, 102), (17, 102), (18, 102), (22, 106), (35, 105)], dy=0.0)
    # the horseshoe: retaining wall of the fountain terrace, the basin, two curved flights
    P += retaining([(-23, 111), (-19, 111), (-12, 110), (-12, 115), (-1, 116), (9, 116), (19, 113), (23, 113), (23, 110), (32, 109)], Y_FOUNT - 1, Y_HS + 1.0, t=0.8)
    P.append(extrude(BASIN, Y_FOUNT - 0.5, Y_FOUNT + 0.55, stone(0.96), holes=[offset(BASIN, -0.5)]))
    P.append(extrude(offset(BASIN, -0.5), Y_FOUNT - 0.5, Y_FOUNT + 0.3, WATER))
    for a, b, n in (((-11.5, 115.1), (-1, 116), 2), ((-1, 116), (9, 116), 1), ((9, 116), (19, 113), 2)):       # the grottoes of the fountain
        L = math.dist(a, b)
        with side(a, b):
            for k in range(n):
                u = (k + 0.5) * L / n - L / 2
                o = op(u, 3.6, Y_FOUNT + 0.6, Y_FOUNT + 5.2, 1.8)
                flat(ST, shape(o), (0.34, 0.33, 0.31), 0.43); band(ST, o, 0.6, LIGHT, 0.5); rect("water", u - 0.8, u + 0.8, Y_FOUNT + 0.3, Y_FOUNT + 4.2, (0.60, 0.70, 0.75), 0.47)
            cornice(ST, -L / 2, L / 2, Y_HS - 0.7, 0.5, 0.45, LIGHT, 0.4)
    P += curved_stairs(STAIR_W, 3.6, Y_HS, Y_FOUNT)
    P += curved_stairs(STAIR_E, 3.6, Y_HS, Y_FOUNT)
    rail([(-28.8, 108.5), (-29, 115), (-28.2, 124.5), (-25, 127)], dy=0.0)
    rail([(37, 106.5), (41, 109), (44.5, 115), (45, 120), (43, 127)], dy=0.0)
    # the two octagonal gardens: central flights of 62 steps, flights on the slanting sides, balustrades
    for x0, z0, z1 in ((-1.5, 133.0, 159.0), (17.8, 132.0, 157.5)):
        P += stairs((x0, z0), (x0 + 1.5, z1), 4.5, Y_FOUNT, Y_LAND)
    for x0, z0, z1 in ((0.5, 164.0, 190.0), (19.5, 163.0, 188.5)):
        P += stairs((x0, z0), (x0 + 1.5, z1), 4.5, Y_LAND, Y_BOT1)
    for a, b in (((-11, 133), (-22, 143)), ((24, 131), (37, 140)), ((-21, 151), (-11, 158)), ((36, 147), (25, 157)),
                 ((-10, 166), (-20, 175)), ((27, 163), (39, 170)), ((-20, 182), (-4, 192)), ((39, 177), (26, 190))):
        P += stairs(a, b, 2.6, float(ground_y(*a)), float(ground_y(*b)))
    rail(OCT1[1:3] + OCT1[3:4], dy=0.0)
    rail([OCT1[5], OCT1[6], OCT1[7]], dy=0.0)
    rail(OCT2[1:3] + OCT2[3:4], dy=0.0)
    rail([OCT2[5], OCT2[6], OCT2[7]], dy=0.0)
    rail([(-6, 130.6), (-12, 131), (-19, 129)], dy=0.0)
    # the bottom: 14 steps to the place Saint-Pierre side, its low wall
    P += stairs((12.0, 195.0), (12.0, 200.0), 25.0, Y_BOT1, Y_BOT)
    P += retaining([(39, 226), (40, 218), (36, 211), (30, 209), (23, 210), (19, 215), (11, 216), (5, 213)], Y_BOT - 1, Y_BOT + 0.8, t=0.5)
    mesh("losas", merge(P))



def lamps_and_fence():
    for a, b in (((-15.5, 45.6), (-1.5, 45.6)), ((2.5, 45.6), (15.5, 45.6))):         # the iron railing in front of the steps
        L = math.dist(a, b)
        with side(a, b):
            for y in (TERR + 0.25, TERR + 1.6):
                rect(IR, -L / 2, L / 2, y, y + 0.06, IRON, 0.0)
            for k in range(int(L / 0.3)):
                x = -L / 2 + k * 0.3
                add(IR, [(x - 0.03, TERR, 0.01), (x + 0.03, TERR, 0.01), (x, TERR + 2.0, 0.01)], IRON, (0, 0, 1))
    for x, z in ((-20, 54), (21, 54), (-34, 55), (35, 52), (-10, 97), (15, 97), (-20, 128), (34, 124), (-6, 161), (24, 160)):
        y = float(ground_y(x, z))
        lat(IR, [(0.3, y), (0.25, y + 0.6), (0.1, y + 0.9), (0.07, y + 4.2), (0.18, y + 4.4)], IRON, 6, x, z)
        lat(GL, [(0.15, y + 4.4), (0.3, y + 5.0)], (0.80, 0.80, 0.74), 6, x, z); lat(IR, [(0.34, y + 5.0), (0.1, y + 5.3), (0, y + 5.6)], IRON, 6, x, z)


def trees():
    rr = np.random.default_rng(1919)
    formal = [PARVIS, HORSESHOE, FPAVE, BASIN, OCT1, OCT2, LANDING, BOTTOM, ROAD] + LAWNS_TOP
    pts = [(-30, 52), (-35, 48), (30, 50), (36, 47)]                            # the small ones on the parvis
    for x, z in pts:
        leafy(x, z, 0.0, 5.5, 2.0, (0.30, 0.42, 0.19), int(x) + 99, 8, 0.13)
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
        if len(pts) >= 62:
            break
    for i, (x, z) in enumerate(pts):
        h = rr.uniform(10, 16)
        leafy(x, z, float(ground_y(x, z)) - 0.3, h, h * 0.33, np.array((0.27, 0.38, 0.17)) * rr.uniform(0.85, 1.12), 300 + i, 9, 0.28)


def main():
    basilica(); ground(); gardens(); lamps_and_fence(); trees()
    save("Q28785", vary=0.09, freq=0.07, join={"gilt": IR})


if __name__ == "__main__":
    main()
