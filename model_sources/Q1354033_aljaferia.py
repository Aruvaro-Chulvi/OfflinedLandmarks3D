"""
Palacio de la Aljafería (Q1354033), Zaragoza — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The palace of the Muslim kings of Saragossa (11th century), then of the Catholic Monarchs, a barracks and today the parliament of
Aragón. What is modelled: the walled front with its round towers, the Torre del Trovador, the ranges round the three courts, the
arcades and the garden of the court of Santa Isabel and the scarp of the moat.

Plan: OpenStreetMap relation 6793634. Heights: IGN lidar surface. Axes: the front with the round towers faces +Z (84.6°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1354033"
K.meta(Q, "Palacio de la Aljafería", 41.65649, -0.89708, 84.6, "https://www.openstreetmap.org/relation/6793634 (the long walls of the outline give the heading)",
       [], 1118,
       [("OpenStreetMap relation 6793634 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/relation/6793634"),
        ("Palacio de la Aljafería — Wikipedia (es)", "https://es.wikipedia.org/wiki/Palacio_de_la_Aljafería")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The interlaced arches are simplified and nothing inside is modelled. Uncertain: the windows of the barracks ranges.",
       keep=True, ground_at=[-10, 60])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
AL = np.array((0.82, 0.76, 0.65))             # the pale ashlar of the walls
BR = np.array((0.76, 0.63, 0.49))             # brick and rubble
TL = np.array((0.68, 0.53, 0.42))
WH = np.array((0.88, 0.83, 0.74))
E = 11.6

# ── The ranges round the courts ───────────────────────────────────────────────
MAIN = [(-47, -49.4), (43, -49.4), (44.9, -13.9), (37.8, -14), (38.4, 25.6), (-25, 25.6), (-25, 46), (-38.6, 45), (-38.4, -2.9), (-47.1, -3)]
ARM = [(-28.7, -39), (28.8, -39.4), (28.9, -14.6), (-28.6, -14.1)]
ISA = [(-20.7, -2.7), (5.4, -2.7), (5.6, 20.2), (-20.5, 20.2)]
K.block(MAIN, E, [K.row(2.2, 1.0, 1.7, 5.2, frame=0.2), K.row(7.2, 1.2, 2.0, 5.2, "round", frame=0.25)], BR, "mamposteria", AL, roof=4, slope=0.30,
        rcol=TL, holes=[ARM, ISA], over=0.5)
A.deck("empedrado", ARM, K.gy(0, -25) + 0.12, K.PAVE)

# the court of Santa Isabel: its two porticoes, the garden and the water
g = K.gy(-8, 9) + 0.15
A.deck("losas", ISA, g, WH * 0.97)
for x0, x1 in ((-15.2, -8.8), (-6.2, 0.2)):
    for z0, z1 in ((0.2, 7.6), (10.0, 17.4)):
        A.bx("jardin", x0, x1, g, g + 0.35, z0, z1, (0.34, 0.43, 0.24))
        for a in (0.25, 0.75):
            A.leafy("jardin", x0 + (x1 - x0) * 0.5, g, z0 + (z1 - z0) * a, 1.5, 3.4, (0.27, 0.38, 0.19), int(z0 * 7 + x0 + a * 9)) if hasattr(A, "leafy") and False else \
                A.ball("jardin", x0 + (x1 - x0) * 0.5, g + 2.4, z0 + (z1 - z0) * a, 1.45, (0.27, 0.38, 0.19), 8)
            A.prism("madera", 0.14, 0.12, g, g + 1.4, K.WOOD, 6, x0 + (x1 - x0) * 0.5, z0 + (z1 - z0) * a)
A.bx("water", -18.2, -16.2, g, g + 0.1, 5.5, 12, (0.25, 0.36, 0.38), "Y")
for x, ang in ((1.9, -90), (-17.0 - 2.6 + 3.0, 90)):
    with A.at(ang, x, 8.75):
        al = [A.op(round(u, 3), 2.5, g, g + 4.3, 2.0) for u in np.linspace(-9.3, 9.3, 7)]
        A.wall("plaster", -11.4, 11.4, g, g + 6.2, WH, 0, al)
        A.wall("plaster", -11.4, 11.4, g, g + 6.2, WH, -0.5, al) if False else None
        for o in al:
            A.recess("plaster", o, 0.5, WH * 0.95, K.DARK * 1.6, 0, pmat="stone", pane=False)
            A.band("plaster", o, 0.3, WH * 1.04, 0.06)
        A.up("teja", [(-11.5, g + 6.1, 0.35), (11.5, g + 6.1, 0.35), (11.5, g + 7.0, -3.9), (-11.5, g + 7.0, -3.9)], TL)
        A.add("plaster", [(-11.4, g + 5.9, -0.5), (11.4, g + 5.9, -0.5), (11.4, g + 4.4, -0.5), (-11.4, g + 4.4, -0.5)], WH, (0, 0, -1)) if False else None

# the modern chamber and the low ranges beside the court of San Martín
K.block([(-25, 25.6), (2.6, 25.6), (3.1, 46.4), (-25, 46)], 12.2, [], (0.80, 0.77, 0.71), "plaster", (0.84, 0.8, 0.72), roof=0, quoin=False, plinth=0)
A.bx("losas", -22, 0, 12.2, 13.3, 32.6, 37.4, (0.62, 0.62, 0.6), "xXzZY")
for x in np.arange(-22, 0, 3.0):
    A.bx("glass", x, x + 2.2, 12.2, 12.6, 40.5, 44.2, K.GLASS * 1.6, "xXzZY")
K.block([(23.3, 25.6), (40.6, 25.6), (42.4, 48.3), (23.7, 48)], 9.2, [K.row(2.0, 1.0, 1.6, 4.5), K.row(5.8, 1.0, 1.6, 4.5)], BR, "mamposteria", AL, roof=0, plinth=0)
A.deck("empedrado", [(3, 26), (23.2, 26), (23.6, 47.5), (3.1, 46)], K.gy(12, 38) + 0.12, K.PAVE)

# ── The walled front and its towers ───────────────────────────────────────────
F = [(-40.8, 46.0), (-22.4, 47.0), (-5.8, 48.6), (10.5, 49.6), (25.0, 51.2), (42.6, 51.6)]
K.curtain(F[:3], top=11.0, th=1.8, c=BR, mat="ladrillo", merl=(1.0, 1.0, 0.7), slits=0)
for a, b in zip(F[2:], F[3:]):                                # blind pointed arches below, an open gallery under the eaves above
    with A.side(a, b):
        L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        f = K.low(a, b, 1.5)
        y = K.high(a, b)
        big = [] if a == F[3] else [A.op(s * (L / 4 - 0.7), 3.9, y + 0.4, y + 8.0, 3.2) for s in (-1, 1)]
        A.wall("ladrillo", -L / 2, L / 2, f, 9.2, BR, 0, big)
        for o in big:
            A.recess("ladrillo", o, 0.35, BR * 0.95, BR * 0.92, 0, pmat="ladrillo")
        n = round((L - 6) / 2.5)
        gal = [A.op(round((i - (n - 1) / 2) * 2.3, 3), 1.5, 9.6, 11.7, 0.75) for i in range(n)]
        A.wall("ladrillo", -L / 2, L / 2, 9.2, 12.3, BR * 1.03, 0, gal)
        for o in gal:
            A.recess("ladrillo", o, 0.7, BR, K.DARK, 0, pmat="stone")
        A.bx("ladrillo", -L / 2, L / 2, 9.0, 9.3, 0, 0.25, BR * 1.06, "ZYy")
        A.up("teja", [(-L / 2, 12.2, 0.8), (L / 2, 12.2, 0.8), (L / 2, 14.0, -5), (-L / 2, 14.0, -5)], TL)
        A.add("teja", [(-L / 2, 12.1, 0.8), (L / 2, 12.1, 0.8), (L / 2, 12.1, 0), (-L / 2, 12.1, 0)], TL * 0.6, (0, -1, 0))
        A.add("ladrillo", [(-L / 2, f, -5), (L / 2, f, -5), (L / 2, 14.0, -5), (-L / 2, 14.0, -5)], BR, (0, 0, -1))
K.curtain([(43.4, 51), (40.9, 25.6)], top=10.6, th=1.4, c=AL, mat="sillares", merl=None, walk=0)
K.curtain([(-38.6, 26), (-40.8, 46.0)], top=11.0, th=1.4, c=AL, mat="sillares", merl=None, walk=0)
for i, (x, z) in enumerate(F):
    K.round_tower(x, z, 3.9 if i in (0, 5) else 3.0, 10.6 if i in (0, 5) else 15.2, AL * (1.0 if i % 2 else 1.03), slits=3, merl=(1.1, 0.9, 0.6), seg=18)
with A.side(F[3], F[4]):                                      # the horseshoe gate between two towers
    y = K.gy(18, 51)
    o = A.op(0, 3.2, y, y + 5.0, 1.9)
    A.band("arenisca", o, 0.7, AL * 1.08, 0.12)
    A.flat("madera", A.shape(o), K.WOOD, 0.1)
    A.bx("arenisca", -3.0, 3.0, y + 6.2, y + 6.5, 0, 0.3, AL * 1.05, "xXZYy")

# the Torre del Trovador and the two corner turrets of the barracks
K.tower([(35.2, 7.2), (44.4, 7.2), (44.6, 25.5), (36.0, 25.5)], 23.2, BR * 1.03, "mamposteria", merl=(1.2, 1.2, 0.9), para=1.0, quoin=AL,
        wins=[(s, u, y, 1.3, 2.3, "round") for s in (1, 3) for u in (-5.5, 0, 5.5) for y in (13.5, 18.5)] + [(s, u, y, 1.2, 2.2, "round") for s in (0, 2) for u in (-2, 2) for y in (14, 18.5)], bands=(12.2,))
for x, z, a in ((-49.0, -46.5, 45), (42.2, -50.6, -45)):
    K.tower(K.turned(x, z, 4.4, 3.2, a), 15.6, AL, "sillares", roof=2.6, rcol=TL, quoin=AL * 1.05, wins=[(s, 0, y, 0.9, 1.6, "round") for s in range(4) for y in (6.5, 11.5)], bands=(10.2,))

# ── The scarp of the moat ─────────────────────────────────────────────────────
SC = [(-52.0, -46.3), (-51.5, 54.8), (-56.5, 54.6), (-56.8, 65.8), (-46.7, 66.3), (-46.3, 61.2), (11.5, 66.8), (25.5, 68.2), (45.4, 72.4), (44.4, 77.5), (58.4, 80.3),
      (57.8, 66.3), (52.6, 66.5), (49.3, -41.0), (54.2, -44.0), (53.4, -56.7), (42.4, -56.2), (42.1, -51.9), (-45.2, -52.1), (-46.3, -57.7), (-58.8, -57.6), (-57.2, -46.6)]
K.curtain(SC, top=2.3, th=0.9, c=AL * 0.96, mat="sillares", closed=True, merl=None, walk=0)
A.deck("empedrado", SC, 1.45, K.PAVE, [ARM, ISA])
A.save(Q, footprint=[(x * 1.01, z * 1.01) for x, z in MAIN[:5]] + [(43.5, 54), (-43, 49), (-39.5, -3), (-47.6, -3)])
