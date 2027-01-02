"""
Castillo de Santa Bárbara, Alicante (Q429562) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The great fortress on Mount Benacantil, over the beaches of Alicante: the Macho platform on the edge of the cliff, the halls of the middle ward and
the long bastions of the Revellín towards the land.

Plan: OpenStreetMap ways. Heights and rock: IGN lidar. Axes: +Z south (the town and the sea), +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q429562"
K.meta(Q, "Castillo de Santa Bárbara", 38.3487297, -0.4786864, 180, "https://www.openstreetmap.org/way/20490181", [], 1580,
       [("OpenStreetMap way 20490181 and the buildings in it (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/20490181"), ("IGN orthophoto and lidar (PNOA, CC BY 4.0 scne.es)", "https://pnoa.ign.es/"),
        ("Castillo de Santa Bárbara (Alicante) — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Santa_B%C3%A1rbara_(Alicante)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The rock comes from the lidar surface.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
S = K.surface(Q)
ST, LT = np.array((0.80, 0.71, 0.56)), np.array((0.87, 0.79, 0.65))
GR, RO = np.array((0.56, 0.53, 0.38)), np.array((0.79, 0.71, 0.58))
M, MER = "sillares", (1.1, 1.3, 0.9)


def colour(u, p):
    t = np.clip((u - 0.74) / 0.2, 0, 1)
    return RO * (1 - t) + GR * t


MACHO = [(-65.7, -16.1), (-76.1, -27.6), (-92.9, -25.0), (-105.8, -7.9), (-108.1, 8.6), (-101.8, 13.7), (-96.1, 13.8), (-86.7, 40.3), (-91.8, 44.2), (-87.6, 50.4), (-88.9, 57.8), (-76.5, 61.0), (-76.4, 64.8), (-70.1, 66.6), (-64.5, 43.1), (-57.3, 19.4)]
K.rock(S, [(-118, 8), (-108, -16), (-94, -32), (-74, -34), (-58, -20), (-48, 10), (-38, 30), (-40, 52), (-26, 84), (-50, 82), (-66, 76), (-92, 70), (-102, 52), (-106, 24)], 5.0, colour,
       cap=lambda x, z: 16.0 if K.inside(MACHO, x, z) else 18.0 if x < -60 else 12.0, over=1.5, jit=0.2)


def battered(R, y, yb, out=1.6, merl=None):
    """A rampart with a batter up to its cordon, and its parapet."""
    R = R if A.ring_area(R) < 0 else R[::-1]
    for a, b, L in A.sides(R):
        with A.side(a, b):
            A.add(M, [(-L / 2 - 0.4, yb, out), (L / 2 + 0.4, yb, out), (L / 2, y - 1.2, 0), (-L / 2, y - 1.2, 0)], ST, (0, 0.2, 1))
            A.bx("arenisca", -L / 2 - 0.15, L / 2 + 0.15, y - 1.2, y - 0.85, 0, 0.3, LT, "xXZYy")
            A.rect(M, -L / 2, L / 2, y - 0.85, y + 1.2, ST)
            A.up(M, [(-L / 2, y + 1.2, 0), (L / 2, y + 1.2, 0), (L / 2 - 0.6, y + 1.2, -0.9), (-L / 2 + 0.6, y + 1.2, -0.9)], LT)
            A.add(M, [(-L / 2 + 0.6, y, -0.9), (L / 2 - 0.6, y, -0.9), (L / 2 - 0.6, y + 1.2, -0.9), (-L / 2 + 0.6, y + 1.2, -0.9)], ST * 0.95, (0, 0, -1))
            if merl and L > 6:
                A.merlons(M, -L / 2 + 0.5, L / 2 - 0.5, y + 1.2, *merl, 0.9, ST)
    A.deck("losas", R, y, K.PAVE)


def box(x, z, y):
    """One of the small domed sentry boxes."""
    A.lat(M, [(0, y - 2.2), (0.9, y - 0.4), (1.0, y)], ST, 8, x, z)
    A.prism(M, 0.95, 0.95, y, y + 2.3, LT, 8, x, z)
    A.lat(M, [(1.2, y + 2.3), (1.1, y + 2.5), (0.7, y + 3.1), (0, y + 3.5)], LT, 8, x, z)
    for k in range(4):
        with A.at(90 * k, x, z):
            A.flat("glass", [(-0.16, y + 1.0), (0.16, y + 1.0), (0.16, y + 1.7), (-0.16, y + 1.7)], K.DARK, 0.97)


def wall(P, add=0.3, least=4.5, most=14.0, **k):
    R, T = K.along(S, P, 10, add, least, 2.0, most)
    K.curtain(R, top=T, th=1.4, c=ST, mat=M, **{**dict(merl=MER, walk=0.9), **k})


# ── El Macho: the top platform ────────────────────────────────────────────────
battered(MACHO, 23.6, 11.0, 2.0)
for x, z in ((-76.1, -27.6), (-92.9, -25.0), (-106.5, -4.0), (-108.1, 8.6), (-88.9, 57.8), (-70.1, 66.6)):
    box(x, z, 24.2)
kw = dict(c=LT, mat=M, tc=LT * 1.06, quoin=False, plinth=0)
H = [(-64.5, 43.1), (-69.0, 41.5), (-71.5, 32.2), (-71.9, 13.9), (-58.6, 13.0), (-57.3, 28.7), (-60.0, 42.0)]
K.block(H, 28.0, [K.row(24.6, 1.0, 1.7, 4.5)], roof=0, y0=12, **kw)
K.crown(H, 28.0, ST, M, MER, 0.5)
K.block([(-57.5, 28.7), (-42.0, 33.5), (-46.3, 48.1), (-61.5, 43.5)], 20.5, [K.row(15.5, 1.2, 2.0, 4.0), K.row(11.0, 1.2, 2.0, 4.0)], roof=0, y0=4, **kw)
K.tower([(-76, 46), (-69.5, 44.5), (-68, 52), (-74.5, 53.5)], 29.0, ST, M, merl=MER, para=0.6, y0=22)
A.limb("hierro", (-72, 29, 49), (-72, 38, 49), 0.1, 0.06, K.IRON)
# ── The middle ward ───────────────────────────────────────────────────────────
wall([(-70.1, 66.6), (-58.3, 66.4), (-55.6, 58.8), (-30.6, 65.8), (-26.5, 81.5), (23.7, 62.6), (24.3, 52.2)][::1])
wall([(-65.7, -16.1), (-51.9, -16.9), (-37.6, -19.8), (-40.0, -30.8), (-29.3, -33.0), (-27.0, -23.6), (-6.6, -33.1), (-7.3, -35.3), (7.8, -38.2), (34.9, -56.9), (63.9, -78.9), (60.9, -83.0), (80.6, -108.5), (70.3, -128.7)][::-1])
wall([(-19.3, 3.0), (-5.3, 21.0), (1.7, 23.4), (18.9, 56.0), (23.2, 56.9)], 0.3, 4, 9)
wall([(-55.6, 58.8), (-52.4, 51.9), (-18.2, 59.1)], 0.3, 4, 12)
K.block([(-4.7, 53.3), (8.9, 45.5), (22.2, 60.8), (2.6, 67.2)], 12.5, [K.row(8.5, 1.1, 1.9, 4.4), K.row(4.4, 1.1, 1.9, 4.4)], roof=0, y0=0, **kw)
K.block([(6.5, 54.5), (14.0, 50.5), (20, 59.0), (10, 63.5)], 14.5, [], roof=1.6, y0=12, rcol=K.TILE, rmat="teja", **kw)
K.tower([(-24.2, -5.5), (-20.2, -7.7), (-15.3, 0.7), (-19.3, 3.0)], 9.5, ST, M, merl=MER, wins=[(s, 0, 5.5, 1.0, 1.8, "round") for s in range(4)])
K.block([(34.9, -56.9), (40.1, -50.9), (60.2, -66.8), (55.7, -72.3)], -6.0, [K.row(-11.0, 1.2, 2.2, 4.5, "round")], roof=0, **kw)
K.crown([(34.9, -56.9), (40.1, -50.9), (60.2, -66.8), (55.7, -72.3)], -6.0, ST, M, MER, 0.5)
K.block([(94.7, -34.9), (103.9, -43.4), (89.7, -56.2), (81.2, -49.2)], -8.5, [K.row(-16.0, 1.2, 2.2, 4.4), K.row(-12.4, 1.2, 1.8, 4.4)], roof=0, **kw)
R = [(42.5, 17.5), (46.7, 33.6), (23.3, 41.5), (19.5, 29.9), (30.2, 24)]
K.curtain(R + R[:1], h=3.2, th=0.8, c=ST, mat="mamposteria", merl=None, walk=0, worn=0.5)
# ── The lower ward and its bastions ───────────────────────────────────────────
K.curtain([(24.3, 52.2), (71.4, 54.3), (94.6, 31.9), (121.6, 15.5), (156.2, 12.2), (185.4, -22.8), (190.6, -21.9), (197.1, -61.4), (188.7, -61.9), (153.4, -53.8), (139.6, -78.8), (126.1, -89.5), (115.2, -119.7), (117.6, -120.9), (99.4, -161.5), (70.3, -128.7)],
          h=4.5, th=1.5, c=ST, mat=M, merl=MER, walk=1.0, inn=6, slits=11)
K.curtain([(187.6, -22.8), (135.8, -40.2), (121.8, -27.4), (100.1, -50.4)], h=6.0, th=1.4, c=ST, mat=M, merl=MER, walk=1.0)
K.curtain([(100.1, -50.4), (110.8, -58.0), (115.5, -71.3), (113.8, -80.3)], h=5.0, th=1.4, c=ST, mat=M, merl=MER, walk=1.0)
UP = [(98, -56), (110, -73), (97, -112), (92, -112), (62, -80), (68, -71), (74, -58), (86, -62)]
battered([(104, -72), (94.5, -113), (90.5, -112), (66, -82), (72, -66), (90, -58)], -9.5, -22.0, 1.4)
for x, z in ((197.1, -61.4), (99.4, -161.5), (185.4, -22.8), (94.6, 31.9), (71.4, 54.3), (23.7, 62.6), (-26.5, 81.5)):
    box(x, z, K.gy(x, z) + 5.5 if x > 30 else max(S(x - 2, z - 2), K.gy(x, z) + 6))
# ── The wall down to the town and the one to the west ─────────────────────────
K.curtain([(61.9, 150.0), (48.3, 116.7), (52.0, 113.8), (19.9, 64.9)], h=5.5, th=1.4, c=ST, mat=M, merl=MER, walk=0.9, step=6)
K.curtain([(-44.7, -87.1), (-57.3, -87.9), (-65.0, -81.2), (-99.6, -73.3), (-108.1, -77.2), (-122.3, -70.9)][::-1], h=3.0, th=1.0, c=ST, mat="mamposteria", merl=None, walk=0)
K.curtain([(26.6, -79.2), (5.2, -67.9), (-33.9, -69.5), (-44.7, -87.1)], h=3.0, th=1.0, c=ST, mat="mamposteria", merl=None, walk=0)
A.save(Q, footprint=[(-112, 9), (-109, -9), (-95, -29), (-74, -31), (-62, -20), (-42, -34), (-6, -40), (8, -42), (60, -86), (66, -128), (100, -168), (122, -121), (130, -91), (156, -58), (202, -64), (194, -18), (158, 17), (124, 20), (97, 36), (73, 58), (27, 58), (26, 66), (-28, 86), (-34, 70), (-56, 70), (-72, 71), (-93, 60), (-96, 43), (-100, 17)])
