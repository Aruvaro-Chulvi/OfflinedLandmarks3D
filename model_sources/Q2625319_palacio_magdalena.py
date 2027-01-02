"""
Palacio de la Magdalena (Q2625319), Santander — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The summer palace that the city gave to the King in 1912, on the headland over the bay: English gables and steep slate roofs, two towers
over the south front and the porch of the north side.

Plan: OpenStreetMap way 704279933 and its parts. Heights: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2625319"
K.meta(Q, "Palacio de la Magdalena", 43.46916667, -3.76611111, 180, "https://www.openstreetmap.org/way/704279933", [("Javier González de Riancho", 1953), ("Gonzalo Bringas Vega", 1943)], 1912,
       [("OpenStreetMap way 704279933 and its building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/704279933"),
        ("Palacio de la Magdalena — Wikipedia (es)", "https://es.wikipedia.org/wiki/Palacio_de_la_Magdalena")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the exact windows and the number of dormers.",
       keep=True, ground_at=[-10, 22], status="protected", note="A work by Javier González de Riancho (died 1953), permanently placed on a public way (Spain, art. 35.2 LPI).")
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, TR, SL = np.array((0.68, 0.62, 0.53)), np.array((0.85, 0.79, 0.69)), np.array((0.27, 0.30, 0.35))
WH = np.array((0.88, 0.85, 0.79))
M = "mamposteria"
E = 10.6
R = [K.row(1.2, 1.5, 2.6, 3.6), K.row(5.8, 1.4, 2.2, 3.6)]


def body(x0, x1, z0, z1, axis, h, e=E, rows=R, ends=(True, True)):
    K.block(K.rc(x0, x1, z0, z1), e, rows, ST, M, TR, roof=None, plinth=0.9)
    K.gable_roof(x0, x1, z0, z1, e, h, SL, "slate", axis, 0.5, ends=ST, emat=M)


def gable(a, b, h, e=E, d=5.0, w=1.3):
    """A cross gable over the wall a-b (outside to its left): stone coping, two windows, its own roof running back."""
    with A.side(a, b):
        L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        A.slab(M, [(-L / 2, e - 0.3), (L / 2, e - 0.3), (L / 2, e), (0, e + h), (-L / 2, e)], -0.3, 0.12, ST)
        for s in (-1, 1):
            A.add("arenisca", [(s * L / 2, e, 0.3), (0, e + h, 0.3), (0, e + h + 0.5, 0.3), (s * L / 2, e + 0.5, 0.3)], TR, (0, 0, 1))
            A.up("arenisca", [(s * L / 2, e + 0.5, 0.3), (0, e + h + 0.5, 0.3), (0, e + h + 0.5, -0.4), (s * L / 2, e + 0.5, -0.4)], TR)
            A.up("slate", [(s * L / 2, e + 0.05, -0.3), (0, e + h, -0.3), (0, e + h, -d), (s * L / 2, e + 0.05, -d)], SL)
        o = A.op(0, w * 1.6, e + 0.5, e + 0.5 + min(2.4, h * 0.45), 0)
        A.flat("glass", A.shape(o), K.GLASS, 0.15)
        A.band("arenisca", o, 0.22, TR, 0.2, foot=True)
        A.bx("arenisca", -0.08, 0.08, o[2], o[3], 0.14, 0.22, TR, "xXZ")


def dormer(x, z, ang, y, w=1.7):
    with A.at(ang, x, z):
        A.bx("plaster", -w / 2, w / 2, y, y + 1.7, -2.4, 0, WH, "xXZ")
        A.rect("glass", -w / 2 + 0.25, w / 2 - 0.25, y + 0.35, y + 1.5, K.GLASS, 0.03)
        A.bx("plaster", -0.05, 0.05, y + 0.35, y + 1.5, 0, 0.06, WH, "xXZ")
        A.slab("plaster", [(-w / 2, y + 1.7), (w / 2, y + 1.7), (0, y + 2.7)], -0.1, 0.0, WH)
        for s in (-1, 1):
            A.up("slate", [(s * (w / 2 + 0.2), y + 1.55, 0.2), (0, y + 2.8, 0.2), (0, y + 2.8, -2.6), (s * (w / 2 + 0.2), y + 1.55, -2.6)], SL)


def chimney(x, z, y0, y1, a=0.7, b=0.5):
    A.bx("ladrillo", x - a, x + a, y0, y1, z - b, z + b, (0.62, 0.42, 0.34), "xXzZY")
    A.bx("arenisca", x - a - 0.15, x + a + 0.15, y1 - 0.5, y1, z - b - 0.15, z + b + 0.15, TR, "xXzZYy")


# ── The wings ─────────────────────────────────────────────────────────────────
body(-45.7, -21.9, -5.0, 9.3, "x", 7.4)                       # west range
body(-58.0, -45.7, -7.9, 13.4, "z", 7.0)                      # its end
body(2.5, 16.0, -7.2, 9.9, "x", 7.0)                          # east range
body(15.7, 27.7, -7.9, 12.4, "z", 6.6)
body(-22.2, 2.4, -6, 14.0, "x", 8.4)                          # the middle
body(-22.0, -13.0, -26.8, -4, "z", 5.6)                       # the double roof of the north wing
body(-8.0, 0.9, -26.8, -4, "z", 5.6)
body(-13.4, -7.6, -25.0, -4, "z", 3.4, E - 0.2)
K.block(K.rc(-41.2, -36.2, -15.0, -5.0), 6.6, [K.row(1.0, 1.3, 2.2, 3.2)], ST, M, TR, roof=0, rcol=(0.62, 0.36, 0.28), rmat="losas", plinth=0.8)
K.block([(27.7, -0.6), (30.2, 0.8), (30.2, 4.2), (27.7, 5.6)], 7.0, [K.row(1.2, 1.2, 2.4, 2.0), K.row(4.4, 1.2, 1.8, 2.0)], ST, M, TR, roof=1.2, rcol=SL, rmat="slate", plinth=0.8)
for a, b, h in (((-58, 6.4), (-58, 13.4), 4.6), ((-58, -7.9), (-58, -1.0), 4.6), ((27.7, 12.4), (27.7, 6.2), 4.4), ((27.7, -1.2), (27.7, -7.9), 4.4)):
    gable(a, b, h)
for a, b, h, d in (((-37.8, 9.35), (-32.0, 9.35), 5.0, 5), ((-45, 9.35), (-41.4, 9.35), 3.6, 4), ((3.2, 9.95), (7.2, 9.95), 4.0, 4), ((10.8, 9.95), (15, 9.95), 4.0, 4), ((-15.5, 14.05), (-5.0, 14.05), 6.6, 7)):
    gable(a, b, h, d=d)
for a, b, h in (((-13.4, -26.85), (-21.6, -26.85), 5.2), ((0.4, -26.85), (-7.6, -26.85), 5.2)):
    gable(a, b, h)
# the bays of the front
for P, y in (([(-40.8, 9.2), (-38.8, 11.3), (-37.2, 11.3), (-35.3, 9.2)], 7.2), ([(-4.5, 14), (-3.4, 14.6), (-2.8, 16.1), (0.8, 16.1), (1.4, 14.6), (2.7, 14)], 12.5), ([(-23.0, 14), (-21.9, 15.7), (-16.2, 15.0), (-16.0, 14)], 0.0)):
    if y:
        K.block(P[::-1], y, [K.row(1.2, 1.1, 2.6, 1.9), K.row(5.2, 1.1, 1.7, 1.9)], ST, M, TR, roof=3.4 if y > 9 else 1.0, rcol=SL, rmat="slate", plinth=0.8, quoin=False)
for x, z, a, y in [(-43 + i * 4.3, -4.0, 180, E + 0.9) for i in range(5)] + [(4.6 + i * 3.4, -6.2, 180, E + 0.9) for i in range(4)] + [(-21.0, z, -90, E + 0.9) for z in (-21, -16, -11.5)] + [(-0.1, z, 90, E + 0.9) for z in (-23, -18, -13)] + [(-29.5, 8.4, 0, E + 0.9), (9, 8.9, 0, E + 0.9), (-18.5, 12.8, 0, E + 1.0)]:
    dormer(x, z, a, y)
for x, z, y in ((-50, 2.5, 20), (-44.5, 2.1, 20), (-33, 2.1, 20), (-24.5, 0, 20.5), (-13.3, -20, 17.5), (-7.7, -20, 17.5), (-13.3, -10, 17.5), (4, 1.3, 20), (12.5, 1.3, 19.6), (21.7, -3, 19), (21.7, 8, 19), (-4, 4, 21)):
    chimney(x, z, E, y)

# ── The two towers ────────────────────────────────────────────────────────────
OC = K.octagon(-26.7, 10.0, 3.75)
for a, b, L in A.sides(OC):
    with A.side(a, b):
        al = [A.op(0, 1.2, 1.2, 3.8, 0), A.op(0, 1.2, 6.0, 8.3, 0), A.op(0, 1.2, 11.8, 14.0, 0)]
        A.wall(M, -L / 2, L / 2, -1, 15.6, ST, 0, al)
        bl = [A.op(0, 1.9, 16.8, 20.8, 0.95)]
        A.wall(M, -L / 2, L / 2, 15.6, 22.0, ST, 0, bl)
        for o in al:
            A.window("arenisca", o, 0.35, TR, K.GLASS, lights=2, t=0.12, eye=False)
        A.recess("arenisca", bl[0], 0.5, TR, K.DARK, pmat="stone")
        A.band("arenisca", bl[0], 0.25, TR, 0.08, foot=True)
        A.bx("arenisca", -L / 2, L / 2, 15.4, 15.8, 0, 0.25, TR, "ZYy")
        A.bx("arenisca", -L / 2, L / 2, 21.4, 21.9, 0, 0.35, TR, "ZYy")
        A.merlons(M, -L / 2, L / 2, 22.9, 0.9, 0.7, 0.6, 0.4, ST)
        A.bx(M, -L / 2, L / 2, 22.0, 22.9, -0.4, 0, ST, "zZY")
A.deck("losas", OC, 22.0, K.PAVE)
K.tower(K.rc(-24.4, -15.8, 5.0, 14.4), 21.0, ST, M, y0=E - 1, merl=(0.9, 0.9, 0.7), para=0.9, wins=[(s, u, y, 1.3, 2.3, "sq") for s in range(4) for u in (-2.2, 2.2) for y in (12.4, 16.6)], bands=(15.6,), quoin=TR)
K.round_tower(-16.4, 13.8, 1.3, 24.0, ST, M, y0=E - 1, roof=2.6, rcol=SL, seg=10, slits=2)
# the little round kiosk tower of the east range
K.block(K.octagon(8.8, 11.6, 2.3), 8.6, [K.row(1.2, 1.0, 2.6, 1.9), K.row(5.2, 1.0, 1.9, 1.9)], ST, M, TR, roof=3.2, rcol=SL, rmat="slate", plinth=0.8, quoin=False)

# ── Porch of the south front and the carriage porch of the north ──────────────
A.bx("losas", -18, -3.5, -1, 0.5, 14, 19.5, K.PAVE, "xXZY")
for i in range(3):
    A.bx("losas", -12.5, -8.5, -1, 0.35 - 0.15 * i, 19.5 + i * 0.4, 19.9 + i * 0.4, TR, "xXZY")
with A.at(0, -10.4, 19.3):
    for s in (-1, 1):
        A.balustrade("arenisca", *sorted((s * 7.2, s * 2.2)), 0.5, 1.0, TR, 0)
with A.at(0, -10.2, 14.06):
    K.door(0, 2.2, 3.2, TR, y=0.5, kind="round")
    for s in (-1, 1):
        K.door(s * 3.2, 1.5, 2.8, TR, y=0.5, kind="sq", col=K.GLASS, mat="glass")
with A.at(180, -10.3, -26.0):
    al = [A.op(u, 2.6, 0, 4.0, 1.3) for u in (-4.6, 0, 4.6)]
    A.wall(M, -7.2, 7.2, -1, 5.6, ST, 5.0, al)
    for o in al:
        A.recess("arenisca", o, 0.6, TR, K.DARK, 5.0, pane=False)
        A.band("arenisca", o, 0.3, TR, 5.08, foot=True)
    A.bx("losas", -7.5, 7.5, 5.6, 5.9, -1, 5.3, TR, "xXZYy")
    for s in (-1, 1):
        A.bx(M, s * 7.2 - 0.4, s * 7.2 + 0.4, -1, 5.6, 0, 4.9, ST, "xX")
    A.merlons(M, -7.2, 7.2, 5.9, 0.8, 0.8, 0.7, 0.4, ST, 5.1)
A.save(Q, footprint=[(-58.4, 13.8), (-58.4, -8.3), (-45.4, -8.3), (-45.4, -5.4), (-41.6, -5.4), (-41.6, -15.4), (-35.8, -15.4), (-35.8, -5.4), (-22.4, -5.4), (-22.4, -27.2), (-18, -31.4), (-2.5, -31.4), (2.6, -27.2), (2.6, -8.2), (28, -8.2), (30.5, 2.5), (28, 12.8), (15.5, 12.8), (12, 14), (3, 15), (1, 16.4), (-3, 20), (-18.3, 20), (-24, 15), (-31, 13)])
