"""
Castillo de Consuegra y sus molinos (Q1049172) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The castle of the Knights of Saint John (12th-13th century) on the Cerro Calderico and the twelve windmills that stand along the same
ridge (16th-19th century), white, with black caps and their sails to the wind.

Plan: OpenStreetMap ways of the castle and of each windmill. Heights: IGN lidar. Axes: +Z = south.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1049172"
K.meta(Q, "Castillo y molinos de Consuegra", 39.452778, -3.607778, 180, "https://www.openstreetmap.org/?mlat=39.45278&mlon=-3.60778", [], 1183,
       [("OpenStreetMap, castle and windmills (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/?mlat=39.45278&mlon=-3.60778"),
        ("Castillo de Consuegra — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Consuegra")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the yards and ruined rooms inside, drawn plainly; the sails all point west, as in most photographs.", keep=True, ground_at=[0, 0],
       seat_steps=False, around={"radius": 460, "max_height": 6})
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT = np.array((0.66, 0.53, 0.41)), np.array((0.76, 0.64, 0.50))
M = "mamposteria"
KW = dict(c=ST, mat=M)
BK = dict(c=ST, mat=M, tc=LT, tm="sillares", quoin=True, plinth=0, corn=0)
# ── The outer walls ───────────────────────────────────────────────────────────
OUT = [(-27.0, -82.5), (-10.5, -52.0), (-1.2, -23.0), (1.5, -18.5), (-7.0, -14.0), (-17.5, -9.0), (-14.2, 3.7), (-15.0, 18.0), (-16.5, 29.0), (-19.5, 31.5), (-24.0, 28.3), (-48.8, 3.3), (-55.6, -11.3), (-61.2, -16.1), (-69.5, -28.0), (-72.4, -52.0), (-58.3, -67.5), (-51.5, -70.0), (-27.0, -82.5)]
TP = [7.5, 9.5, 11.0, 7.0, 4.5, 11.0, 12.0, 12.0, 11.5, 11.5, 12.0, 13.4, 13.0, 12.0, 10.0, 12.0, 15.0, 14.5, 9.0]
K.curtain(OUT, TP, th=1.8, merl=(1.1, 1.0, 0.7), step=8, slits=9.0, **KW)
K.curtain([(-32.5, -78.0), (-13.8, -48.3), (-6.6, -22.0)], [8.5, 10.5, 9.0], th=1.3, merl=None, slits=0, step=8, **KW)
for x, z, r, y in ((-16.2, 28.6, 2.8, 14.0), (0.2, -18.6, 2.4, 9.0), (-71.0, -52.0, 2.6, 13.4), (-69.0, -28.5, 2.4, 12.0), (-28.6, -80.6, 2.6, 10.0), (-49.5, 2.8, 2.2, 14.8)):
    K.round_tower(x, z, r, y, merl=(1.0, 0.9, 0.7), para=0.8, seg=14, slits=2, y0=K.low((x - r, z), (x + r, z)) - 3, **KW)
# ── The high castle ───────────────────────────────────────────────────────────
CORE = [(-58.5, -38.5), (-46.0, -56.0), (-37.5, -61.0), (-36.0, -50.0), (-25.0, -23.3), (-46.0, -12.5), (-51.0, -16.0), (-55.5, -27.0)]
K.curtain(CORE + CORE[:1], [25.5, 24.0, 21.5, 27.0, 28.0, 27.0, 22.0, 24.0, 25.5], th=1.9, merl=(1.1, 1.0, 0.7), step=8, slits=8.0, yin=17.0, **KW)
A.deck("suelo", CORE, 18.4, np.array((0.72, 0.62, 0.48)))
T = lambda x, z, r, y, s=20: K.round_tower(x, z, r, y, merl=(1.3, 1.15, 0.9), para=1.0, seg=s, slits=5, y0=K.low((x - r, z), (x + r, z)) - 4, bands=(), **KW)
T(-29.6, -44.2, 7.4, 30.0, 24)
T(-61.4, -31.4, 5.9, 32.0, 22)
T(-35.2, -7.0, 5.9, 31.6, 22)
T(-55.5, -59.4, 4.7, 26.5)
K.round_tower(-64.8, -51.0, 3.2, 20.0, merl=(1.0, 0.9, 0.7), para=0.8, seg=14, slits=2, y0=K.gy(-65, -51) - 5, **KW)
K.block([(-45.2, -19.0), (-34.2, -25.1), (-31.5, -20.6), (-42.6, -14.3)], 28.0, [K.row(22.0, 0.7, 1.6, 4.0, "round")], roof=0, **BK)
K.block([(-52.0, -22.3), (-45.5, -26.0), (-42.5, -19.5), (-49.0, -15.5)], 29.5, [K.row(23.0, 0.7, 1.4, 4.0, "round")], roof=0, **BK)
K.block([(-45.0, -28.0), (-34.9, -33.1), (-32.0, -26.6), (-42.4, -21.7)], 26.5, [K.row(21.5, 0.8, 1.8, 4.0, "round")], roof=2.0, rcol=K.TILE, **BK)
K.block([(-36.3, -49.0), (-32.5, -47.5), (-25.8, -24.0), (-31.0, -21.5)], 29.0, [K.row(23.5, 0.7, 1.6, 5.0, "round")], roof=0, **BK)
for R in (CORE[:0] or [(-45.2, -19.0), (-34.2, -25.1), (-31.5, -20.6), (-42.6, -14.3)], [(-52.0, -22.3), (-45.5, -26.0), (-42.5, -19.5), (-49.0, -15.5)], [(-36.3, -49.0), (-32.5, -47.5), (-25.8, -24.0), (-31.0, -21.5)]):
    y = 29.5 if R[0][0] < -50 else 28.0 if R[0][0] < -40 else 29.0
    for a, b, L in A.sides(R):
        with A.side(a, b):
            A.merlons(M, -L / 2, L / 2, y, 1.2, 1.0, 0.8, 0.5, LT, w=0)
K.curtain([(-37.9, -60.0), (-48.3, -54.8)], h=9.0, th=1.0, merl=None, slits=0, **KW)
K.curtain([(-40.6, 4.0), (-46.9, -6.0), (-40.5, -10.5)], h=4.5, th=1.0, merl=None, slits=0, **KW)
K.curtain([(-29.8, -11.0), (-19.8, -21.5), (-25.5, -36.5)], [16.0, 15.0, 19.0], th=1.3, merl=(1.0, 1.0, 0.7), slits=0, **KW)
K.block([(-8.8, -27.7), (-19.6, -25.0), (-17.5, -20.2), (-7.7, -22.3)], 10.4, [K.row(6.5, 1.0, 1.4, 3.0)], roof=1.4, rcol=K.TILE, **{**BK, "corn": 0.2})
with A.side((-7.0, -13.6), (-17.5, -8.6)):                    # the gate beside the road
    K.door(0, 2.6, 4.2, LT, y=K.gy(-11, -12) + 0.1, frame=0.5, kind="round", out=0.05)

# ── The twelve windmills ──────────────────────────────────────────────────────
WH, BL, WD = np.array((0.95, 0.94, 0.90)), np.array((0.20, 0.19, 0.19)), np.array((0.34, 0.25, 0.17))
MILLS = [(22.0, -441.6), (-26.4, -434.2), (0.1, -381.9), (-19.0, -351.4), (-80.3, -232.6), (137.7, 543.7), (104.8, 471.4), (64.3, 402.3), (37.4, 346.1), (12.6, 285.1), (5.6, 237.0), (7.1, 191.8)]
for i, (x, z) in enumerate(MILLS):
    g = max(K.gy(x + d, z + e) for d in (-3, 0, 3) for e in (-3, 0, 3))
    lo = min(K.gy(x + d, z + e) for d in (-5, 0, 5) for e in (-5, 0, 5))
    r, h = 3.3, 7.6
    S = 20
    A.prism("mamposteria", 4.6, 4.6, lo - 1.5, g + 0.25, LT, S, x, z)              # its little terrace of stone
    A.prism("plaster", r, r * 0.95, g, g + h, WH, S, x, z)
    A.prism("plaster", r + 0.05, r + 0.05, g, g + 0.7, np.array((0.30, 0.42, 0.60)) if i % 3 == 0 else LT, S, x, z)
    A.prism("madera", r * 1.06, r * 1.06, g + h, g + h + 0.3, BL, S, x, z)
    A.lat("pizarra", [(r * 1.12, g + h + 0.3), (r * 0.55, g + h + 2.2), (0.0, g + h + 3.6)], BL, S, x, z)
    dx, dz = -np.cos(np.radians(12)), np.sin(np.radians(12))                       # to the west, a little south
    ang = float(np.degrees(np.arctan2(dx, dz)))
    for k in range(8):                                        # the ring of little windows under the cap
        with A.at(45 * k + 20, x, z):
            A.rect("glass", -0.22, 0.22, g + h - 1.0, g + h - 0.5, K.DARK, r * 0.955 + 0.04)
    with A.at(ang + 90, x, z):
        A.bx("madera", -0.6, 0.6, g, g + 2.1, r - 0.25, r + 0.06, WD, "xXZY")
        A.rect("glass", -0.3, 0.3, g + 4.2, g + 5.0, K.DARK, r + 0.03)
    with A.at(ang, x, z):
        A.rect("glass", -0.3, 0.3, g + 3.2, g + 4.0, K.DARK, r + 0.03)
        y, w = g + h + 1.1, r * 1.12 + 1.0
        A.limb("madera", (0, y - 0.1, 0.5), (0, y, w + 0.4), 0.28, 0.24, WD, 8)
        for q in range(4):                                    # four sails: a spar, two rails and the rungs of the lattice
            t = np.radians(45 + 90 * q + 9 * (i % 5))
            c, s = np.cos(t), np.sin(t)
            P = lambda u, v, d=0.0: (c * u - s * v, y + s * u + c * v, w + d)
            quad = lambda u0, u1, v0, v1, col=WD: (A.add("madera", [P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)], col, (0, 0, 1)), A.add("madera", [P(u0, v0, -0.03), P(u0, v1, -0.03), P(u1, v1, -0.03), P(u1, v0, -0.03)], col, (0, 0, -1)))
            A.limb("madera", P(0, 0, 0.05), P(7.6, 0, 0.05), 0.15, 0.08, WD, 4)
            for v in (-0.95, 0.95):
                quad(1.5, 7.5, v - 0.05, v + 0.05)
            for u in np.arange(1.5, 7.6, 0.75):
                quad(u - 0.05, u + 0.05, -0.95, 0.95)
    with A.at(ang + 180, x, z):                               # the long tail pole that turns the cap
        A.limb("madera", (0, g + h + 0.8, r * 0.9), (0, g + 0.9, r + 6.2), 0.16, 0.12, WD, 6)
        for s in (-1, 1):
            A.limb("madera", (s * 1.9, g + h + 0.5, r * 0.8), (0, g + 1.6, r + 5.6), 0.07, 0.07, WD, 4)
        A.prism("sillares", 0.3, 0.25, g - 2.5, g + 1.0, LT, 6, 0, r + 6.3)
A.save(Q)
