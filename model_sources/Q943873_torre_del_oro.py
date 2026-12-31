"""
Torre del Oro (Q943873), Sevilla — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the Almohad tower of 1220–1221 on the bank of the Guadalquivir; the second body is of the 14th century
and the round one with its dome of golden tiles of 1760. Public domain.

Plan from OpenStreetMap way 28112279 (© OpenStreetMap contributors, ODbL), a regular dodecagon 15.6 m across the flats;
heights measured on photographs of Wikimedia Commons and checked against the 36.75 m of Wikipedia (see meta.json); the
wall of the Paseo de Colón from the PNOA orthophoto (IGN). The river face looks to +Z (233.3°).

    python model_sources/Q943873_torre_del_oro.py   -> models/Q943873/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import granadakit as G  # noqa: E402
import toledokit as T  # noqa: E402
from granadakit import BRICK, COBBLE, DARK, IRON, TILE, WATER, WHITE, WOOD, arr, rect_ring  # noqa: E402

R = np.random.default_rng(1221)
ASH = arr((0.92, 0.85, 0.725))
REND = arr((0.885, 0.815, 0.70))
BAND = arr((0.92, 0.86, 0.755))
BRK = arr((0.88, 0.755, 0.63))
RIM = arr((0.82, 0.62, 0.48))
LIME = arr((0.93, 0.89, 0.82))
GREEN = arr((0.20, 0.50, 0.44))
GOLD = arr((0.95, 0.70, 0.20))
PAVE = arr((0.84, 0.80, 0.735))
FOOT = -3.0
A0 = 2.0
H1, H2, H3 = 23.0, 31.2, 34.5


def dodec(r):
    return [(r * math.cos(math.radians(A0 + 15 + 30 * k)), r * math.sin(math.radians(A0 + 15 + 30 * k))) for k in range(12)]


def faces(r):
    """Each face with its number: 0 is the one whose normal is at A0 from +X; 3 looks to the river."""
    for a, b, L in A.sides(dodec(r)):
        t = math.degrees(math.atan2(a[1] + b[1], a[0] + b[0]))
        yield round((t - A0) / 30) % 12, a, b, L


def ashlars(hw, y0, y1, holes, n):
    """Blocks of ashlar showing in the render: the quoins, toothed, and patches here and there."""
    y, k = y0, 0
    while y < y1 - 0.3:
        for s in (-1, 1):
            w = 0.55 + 0.4 * ((k + (s > 0)) % 2) + R.uniform(-0.1, 0.2)
            A.bx("arenisca", min(s * hw, s * (hw - w)), max(s * hw, s * (hw - w)), y, min(y + 0.58, y1), 0, 0.035, ASH * R.uniform(0.92, 1.05), "xXZYy")
        y += 0.6; k += 1
    for _ in range(n):
        w, h = R.uniform(0.7, 1.6), R.choice([0.55, 0.6, 1.15])
        u, y = R.uniform(-hw + 1.0, hw - 1.0 - w * 0.6), y0 + 0.6 * R.integers(0, int((y1 - y0 - 1.2) / 0.6))
        if any(u < b + 0.12 and u + w > a - 0.12 and y < d + 0.12 and y + h > c - 0.12 for a, b, c, d in holes):
            continue
        A.bx("arenisca", u, u + w, y, y + h, 0, 0.03, ASH * R.uniform(0.9, 1.06), "xXZYy")
        holes = holes + [(u, u + w, y, y + h)]


def first():
    ring = dodec(8.08)
    for f, a, b, L in faces(8.08):
        hw = L / 2
        with A.side(a, b):
            ops = [A.op(0, 0.8, 17.25, 18.5, 0.4), A.op(0.1, 0.16, 14.4, 15.4, 0), A.op(0.1, 0.62, 4.9, 6.05, 0.31)]
            if f % 2:
                ops += [A.op(0, 1.4, 9.8, 12.6, 0.7), A.op(0, 0.16, 7.9, 8.9, 0)]
            else:
                ops += [A.op(0.1, 0.16, 10.9, 11.9, 0)]
            if f == 9:                                       # the door, on the side of the city, over the ramp
                ops = [o for o in ops if o[2] > 7] + [A.op(0, 1.5, 2.75, 5.3, 0.75)]
            A.wall("mamposter", -hw, hw, FOOT, 19.0, REND, 0, sorted(ops, key=lambda o: o[0]))
            for o in ops:
                u, w, y0, ap, r = o
                if w > 1.45:
                    A.recess("arenisca", o, 0.6, ASH * 0.8, WOOD, pmat="madera")
                elif w > 1:                                  # the openings of 1760: door, panes and iron balcony
                    A.recess("arenisca", o, 0.75, ASH * 0.85, (0.12, 0.15, 0.18), pmat="glass")
                    for x in (-0.66, -0.03, 0.6):
                        A.bx("madera", x, x + 0.06, y0, ap - 0.5, -0.74, -0.68, WOOD, "xXZ")
                    A.bx("madera", -0.7, 0.7, y0 + 1.75, y0 + 1.83, -0.74, -0.67, WOOD, "Zy")
                    A.bx("madera", -0.7, 0.7, y0, y0 + 0.95, -0.12, -0.06, WOOD * 0.8, "zZY")
                    for x in np.arange(-0.6, 0.65, 0.2):
                        A.bx("madera", x - 0.02, x + 0.02, y0 + 0.08, y0 + 0.88, -0.06, -0.035, WOOD * 1.4, "xXZ")
                    A.bx("hierro", -0.74, 0.74, y0 + 0.95, y0 + 1.01, -0.16, -0.02, IRON, "zZYy")
                else:
                    A.recess("arenisca", o, 0.55, ASH * 0.85, DARK)
                    if 0.6 < w < 0.7:                        # the grilles of the low windows
                        for x in (-0.15, 0.0, 0.15):
                            A.bx("hierro", u + x - 0.015, u + x + 0.015, y0, ap - 0.02, -0.1, -0.07, IRON, "xXZ")
                        A.bx("hierro", u - 0.31, u + 0.31, y0 + 0.5, y0 + 0.53, -0.1, -0.07, IRON, "ZYy")
            ashlars(hw, 0.2, 18.9, [(o[0] - o[1] / 2, o[0] + o[1] / 2, o[2], o[3]) for o in ops], 26)
            # the stone foot, worn
            A.bx("arenisca", -hw - 0.03, hw + 0.03, FOOT, 0.9, 0, 0.12, ASH * 0.93, "xXZ")
            A.add("arenisca", [(-hw - 0.03, 0.9, 0.12), (hw + 0.03, 0.9, 0.12), (hw, 1.05, 0), (-hw, 1.05, 0)], ASH * 0.95, (0, 1, 0.5))
            # the band of twin arches between two courses of brick
            w0 = 0.05
            A.bx("ladrill", -hw - 0.04, hw + 0.04, 18.95, 19.15, 0, 0.16, RIM, "ZYy")
            big = [T.op("ph", u, 1.32, 19.35, 21.6, 6) for u in (-0.86, 0.86)]
            A.rect("ladrill", -hw, hw, 19.15, 19.35, BAND, w0)
            G.face("ladrill", -hw, hw, 19.35, 22.05, BAND, w0, big)
            for o in big:
                u = o["u"]
                T.reveal("ladrill", o, 0.14, BAND * 0.9, None, w0)
                T.arch("ladrill", o, 0.15, RIM * 1.08, w0 + 0.05, edge=0.05)
                q = A.op(u, 0.56, 19.75, 20.85, 0.28)
                A.wall("ladrill", u - 0.86, u + 0.86, 19.35, 21.7, LIME * 0.96, w0 - 0.14, [q])
                A.recess("ladrill", q, 0.4, BAND * 0.8, DARK, w0 - 0.14)
            A.bx("arenisca", -hw, hw, 22.05, 22.25, 0, 0.16, BAND, "ZYy")
            A.rect("arenisca", -hw, hw, 22.25, 22.8, BAND * 1.02, 0.06)
            for u in (-1.1, 0.0, 1.1):
                A.bx("arenisca", u - 0.22, u + 0.22, 22.42, 22.55, 0.06, 0.1, BAND * 0.8, "ZxXy")
            A.bx("arenisca", -hw, hw, 22.8, H1, 0, 0.14, BAND * 1.03, "ZYy")
            A.bx("barro", hw - 0.07, hw + 0.07, 22.18, 22.32, 0.1, 0.95, arr((0.62, 0.60, 0.32)), "xXZYy")
            # the parapet and its merlons with their pyramids
            A.rect("arenisca", -hw + 0.1, hw - 0.1, 21.6, H1 + 0.02, BAND * 0.95, -0.55)
            with A.at(180, 0, -0.55):
                A.rect("arenisca", -hw + 0.12, hw - 0.12, 21.6, H1, BAND * 0.9, 0)
            for k in range(3):
                u = -hw + (k + 0.5) * L / 3
                A.bx("arenisca", u - 0.37, u + 0.37, H1, H1 + 1.25, -0.5, 0.04, LIME, "xXzZ")
                for P, n in ((((u - .42, .07), (u + .42, .07)), (0, .6, 1)), (((u + .42, .07), (u + .42, -.53)), (1, .6, 0)), (((u + .42, -.53), (u - .42, -.53)), (0, .6, -1)), (((u - .42, -.53), (u - .42, .07)), (-1, .6, 0))):
                    A.add("arenisca", [(P[0][0], H1 + 1.25, P[0][1]), (P[1][0], H1 + 1.25, P[1][1]), (u, H1 + 2.0, -0.23)], LIME * 0.98, n)
    A.deck("ladrill", A.grow(ring, -0.45) if A.ring_area(ring) > 0 else ring, 21.7, RIM * 1.1)


def second():
    for f, a, b, L in faces(3.0):
        hw = L / 2
        with A.side(a, b):
            A.rect("ladrill", -hw, hw, 21.6, 25.5, BRK * 1.02, 0.06)
            A.bx("ladrill", -hw, hw, 25.45, 25.6, 0, 0.12, LIME, "ZY")
            if f % 2:                                        # a lobed arch within a round one
                o = T.op("round", 0, 1.02, 25.6, 28.75, 7)
                G.face("ladrill", -hw, hw, 25.6, 29.35, BRK, 0, [o])
                T.reveal("ladrill", o, 0.12, RIM, None)
                T.arch("ladrill", o, 0.1, RIM * 0.95, 0.03, edge=0.03)
                q = T.op("lobe", 0, 0.78, 25.6, 27.75, 4)
                G.face("ladrill", -0.52, 0.52, 25.6, 28.8, BRK * 0.95, -0.12, [q])
                T.reveal("ladrill", q, 0.12, RIM, LIME, -0.12, "plaster")
                for s in (-1, 1):
                    A.flat("azulejo", [(s * 0.62, 28.35), (s * 0.62, 28.95), (s * 0.1, 28.95), (s * 0.45, 28.7)][::s], GREEN, 0.02)
                    A.flat("azulejo", [(s * 0.47, 27.35), (s * 0.47, 27.9), (s * 0.06, 27.9), (s * 0.3, 27.62)][::s], GREEN, -0.1)
            else:                                            # twin arches on three brick colonnettes
                Q = [T.op("ph", u, 0.44, 25.6, 27.5, 5) for u in (-0.29, 0.29)]
                G.face("ladrill", -hw, hw, 25.6, 29.35, BRK, 0, Q)
                for o in Q:
                    T.reveal("ladrill", o, 0.12, RIM, LIME, 0, "plaster")
                    T.arch("ladrill", o, 0.07, RIM * 0.92, 0.03, edge=0.03)
                for u in (-0.58, 0.0, 0.58):
                    A.prism("ladrill", 0.05, 0.05, 25.6, 27.0, RIM * 0.9, 6, u, 0.03, "")
                    A.bx("ladrill", u - 0.08, u + 0.08, 27.0, 27.16, 0, 0.12, LIME, "xXZYy")
                A.bx("azulejo", -0.62, 0.62, 27.62, 27.82, 0, 0.025, GREEN, "ZYxX")
                A.bx("ladrill", -0.6, 0.6, 28.6, 28.68, 0, 0.05, RIM * 0.8, "ZYy")
            for s in (-1, 1):                                # the corners stand out a little
                A.bx("ladrill", min(s * hw, s * (hw - 0.14)), max(s * hw, s * (hw - 0.14)), 25.6, 29.3, 0, 0.05, BRK * 1.05, "xXZ")
            A.bx("ladrill", -hw, hw, 29.3, 29.42, 0, 0.13, RIM * 0.75, "ZYy")
            A.rect("ladrill", -hw, hw, 29.42, 29.85, BRK, 0.06)
            A.bx("azulejo", -hw, hw, 29.85, 30.0, 0, 0.14, GREEN * 1.2, "ZYy")
            A.rect("ladrill", -hw, hw, 30.0, 30.75, BRK, 0.06)
            A.bx("ladrill", -hw * 0.6, hw * 0.6, 30.2, 30.6, 0.06, 0.09, BRK * 1.1, "xXZYy")
            A.bx("ladrill", -hw, hw, 30.75, 30.9, 0, 0.2, RIM * 0.85, "ZYy")
            A.rect("ladrill", -hw, hw, 30.9, H2, LIME, 0.1)
            for u in (-hw / 2, hw / 2):
                A.bx("ladrill", u - 0.2, u + 0.2, H2, H2 + 0.65, -0.22, 0.1, LIME, "xXzZY")
            if f % 3 == 0:
                A.bx("barro", hw - 0.05, hw + 0.05, 30.95, 31.05, 0.1, 0.7, WOOD, "xXZYy")
    A.deck("ladrill", dodec(3.0), H2 - 0.02, RIM * 1.1)


def third():
    r = 1.4
    A.lat("ladrill", [(r + 0.12, H2 - 0.1), (r + 0.12, H2 + 0.35), (r, H2 + 0.42), (r, H3 - 0.1)], BRK, 16)
    A.lat("arenisca", [(r, H3 - 0.4), (r + 0.1, H3 - 0.36), (r + 0.12, H3 - 0.2), (r + 0.22, H3 - 0.12), (r + 0.28, H3 + 0.1), (r + 0.5, H3 + 0.24), (r + 0.52, H3 + 0.38), (r + 0.15, H3 + 0.46)], BAND, 24)
    for k in range(8):
        with A.at(45 * k + 22.5):
            A.bx("ladrill", -0.12, 0.12, H2 + 0.42, H3 - 0.4, r - 0.1, r + 0.09, BRK * 1.05, "xXZ")
    for k in range(4):                                       # the round windows, with their volutes
        with A.at(90 * k + 53):
            A.ring("arenisca", 0, 33.35, 0.27, 0.42, LIME, r + 0.09, 14)
            A.disc("glass", 0, 33.35, 0.28, (0.35, 0.45, 0.50), r + 0.05, 14)
            for s in (-1, 1):
                A.bx("ladrill", s * 0.45 - 0.07, s * 0.45 + 0.07, 32.9, 33.7, r - 0.2, r + 0.1, RIM, "xXZYy")
    d = [(1.32 * math.cos(t), H3 + 0.46 + 1.28 * math.sin(t)) for t in np.linspace(0, math.radians(76), 8)]
    A.lat("azulejo", d, GOLD, 24)
    A.lat("azulejo", [(0.34, 36.1), (0.36, 36.2), (0.27, 36.3), (0.27, 37.1)], GOLD * 0.92, 10)
    A.lat("arenisca", [(0.27, 37.08), (0.45, 37.2), (0.46, 37.3), (0.1, 37.45), (0.0, 37.6)], BAND, 12)
    A.lat("hierro", [(0.0, 37.5), (0.07, 37.6), (0.05, 37.75), (0.17, 37.95), (0.05, 38.15), (0.11, 38.3), (0.02, 38.45), (0.02, 40.0), (0, 40.05)], IRON * 1.5, 8)


def site():
    """The parapet of the Paseo de Colón behind the tower and the short bridge to its door; the riverside slopes as the map has it."""
    x0, x1, z0 = -13.8, 12.6, -10.3
    top = 2.95
    for a, b in ((x0 - 2, -2.4), (2.4, x1 + 2)):
        A.bx("ladrill", a, b, FOOT, top + 0.75, z0 - 0.45, z0, BRK, "xXzZ")
        A.bx("arenisca", a - 0.05, b + 0.05, top + 0.75, top + 0.9, z0 - 0.52, z0 + 0.07, BAND, "xXzZYy")
        for x in np.arange(a + 0.3, b, 2.35):
            A.bx("arenisca", x - 0.25, x + 0.25, top - 0.2, top + 1.25, z0 - 0.5, z0 + 0.06, BAND, "xXzZY")
    A.bx("losas", -2.0, 2.0, FOOT, top - 0.2, -10.7, -7.2, BRK, "xXZz")
    A.tiled("hormigon_tierra", -2.0, 2.0, -10.8, -7.3, top - 0.2, PAVE)
    for s in (-1, 1):
        x = s * 2.15
        A.bx("ladrill", x - 0.2, x + 0.2, FOOT, top + 0.6, -10.7, -7.5, BRK, "xXzZ")
        A.bx("arenisca", x - 0.25, x + 0.25, top + 0.6, top + 0.72, -10.7, -7.45, BAND, "xXzZYy")
        A.bx("madera", s * 1.35 - 0.2, s * 1.35 + 0.2, top - 0.2, top + 0.15, -9.6, -8.6, WOOD, "xXzZY")
        A.limb("hierro", (s * 1.35, top + 0.3, -8.4), (s * 1.35, top + 0.4, -10.0), 0.16, 0.11, IRON * 1.4, 8)


def main():
    first(); second(); third(); site()
    A.save("Q943873", None, vary=0.16, freq=0.22, look={"azulejo": {"rough": 0.35}},
           join=dict(barro="ladrill", losas="plaster", hormigon_tierra="plaster", mamposter="arenisca", glass="azulejo"))


if __name__ == "__main__":
    main()
