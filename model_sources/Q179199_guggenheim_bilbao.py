"""
Museo Guggenheim Bilbao (Q179199) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
Frank Gehry's museum on the estuary (1997): the titanium volumes that open like petals round the atrium, the long boat-shaped gallery that
slides under the bridge, the blocks of limestone, the curtains of glass and the canopy over the pond.

Plan: OpenStreetMap way 118499485 and its parts. Heights: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q179199"
K.meta(Q, "Museo Guggenheim Bilbao", 43.26883, -2.934099, 180, "https://www.openstreetmap.org/way/118499485", [("Frank Gehry", 2025)], 1997,
       [("OpenStreetMap way 118499485 and its building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/118499485"),
        ("Museo Guggenheim Bilbao — Wikipedia (es)", "https://es.wikipedia.org/wiki/Museo_Guggenheim_Bilbao")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The curved volumes are smooth shells between the outline of their foot and a wider, leaning outline at their top: simpler than the real ones. The sculptures around the museum are protected works and are left out.",
       keep=True, ground_at=[-25, 78], seat_steps=False, status="protected", note="A modern work by Frank Gehry, permanently placed on a public way (Spain, art. 35.2 LPI).")
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
T = np.array((0.84, 0.82, 0.79))
LI = np.array((0.86, 0.79, 0.66))
GL = (0.20, 0.27, 0.33)
B = -4.0


def smooth(ring, n):
    """The ring as n points of a closed curve."""
    P = np.array(ring, float)
    d = np.r_[0, np.cumsum(np.hypot(*(np.roll(P, -1, 0) - P).T))]
    P = np.vstack([P, P[:1]])
    t = np.linspace(0, d[-1], n, endpoint=False)
    R = np.stack([np.interp(t, d, P[:, k]) for k in (0, 1)], 1)
    for _ in range(2):
        R = R * 0.5 + 0.25 * (np.roll(R, 1, 0) + np.roll(R, -1, 0))
    return R


def petal(ring, y0, y1, flare=1.08, lean=(0, 0), wave=1.5, ph=0.0, n=26, lv=7, belly=0.0, c=T, cap=2.0, tilt=(0, 0), mat="lead", foot=1.0):
    """A shell of titanium: from the ring at its foot to the same ring wider, leaning and with a wavy rim at its top."""
    R = smooth(ring, n)
    m = R.mean(0)
    th = np.arctan2(R[:, 1] - m[1], R[:, 0] - m[0])
    top = y1 + 1.7 * wave * np.sin(2 * th + ph) + (R[:, 0] - m[0]) * tilt[0] + (R[:, 1] - m[1]) * tilt[1]
    lean = np.array(lean) * 1.6
    V = []
    for k in range(lv + 1):
        s = k / lv
        g = foot + ((flare - 1) * 1.5 + 1 - foot) * s ** 1.5 + belly * np.sin(np.pi * s)
        V.append(np.stack([m[0] + (R[:, 0] - m[0]) * g + lean[0] * s ** 1.6, y0 + (top - y0) * s, m[1] + (R[:, 1] - m[1]) * g + lean[1] * s ** 1.6], 1))
    r = np.random.default_rng(int(abs(m[0] * 10)) + 3)
    for k in range(lv):
        for i in range(n):
            j = (i + 1) % n
            q = [V[k][i], V[k][j], V[k + 1][j], V[k + 1][i]]
            e = np.cross(q[1] - q[0], q[3] - q[0])
            o = np.array((q[0][0] - m[0], 0, q[0][2] - m[1]))
            e = e if e @ o >= 0 else -e
            A.add(mat, [tuple(p) for p in q], c * r.uniform(0.95, 1.04), tuple(e))
    if cap is not None:                                       # the roof, sunk behind the rim, and the inner face of the rim
        W = V[-1].copy()
        W[:, 1] -= cap
        W[:, [0, 2]] = m + lean + (W[:, [0, 2]] - m - lean) * 0.965
        for i in range(n):
            j = (i + 1) % n
            o = (m[0] - W[i][0], 0.2, m[1] - W[i][2])
            A.add(mat, [tuple(p) for p in (W[i], W[j], V[-1][j], V[-1][i])], c * 0.8, o)
            A.add(mat, [tuple(W[i]), tuple(W[j]), (m[0] + lean[0], float(W[:, 1].mean()), m[1] + lean[1])], c * 0.85, (0, 1, 0))


def stone(ring, y1, rows=(), c=LI, **k):
    K.block(ring, y1, rows, c, "sillares", LI * 1.03, y0=B, roof=0, rcol=LI * 0.85, rmat="losas", plinth=0, quoin=False, corn=0.0, **k)


WIN = [K.row(3.0, 3.4, 3.4, 7.5, frame=0.1), K.row(9.5, 3.4, 3.0, 7.5, frame=0.1)]
# ── The limestone blocks ──────────────────────────────────────────────────────
stone([(-62.5, 5.7), (-34.4, -2.0), (-20, 0.0), (-16, 14), (-10.2, 20.7), (-22, 21.5), (-28, 29.0), (-40, 27.5), (-58, 24.5)], 15.5, WIN)
stone([(-57.5, 8.0), (-29.0, 1.3), (-26.0, 12.9), (-54.9, 19.7)], 22.0)
stone([(-62.4, -3.0), (-51.7, -8.6), (-48.5, 1.6), (-58.3, 2.5)], 13.5)
stone([(4.2, 18.7), (16.5, 20.3), (8.8, 84.5), (-4.5, 82.0)], 24.5)
stone([(-3.0, 76.0), (16.0, 78.0), (23.3, 82.5), (16.1, 84.0), (15.2, 87.0), (4.3, 85.3), (-7.4, 83.7)], 13.0)
stone([(18.5, 48.5), (30.9, 49.0), (39.2, 52.9), (34.4, 72.2), (16.8, 68.0)], 24.0, [K.row(5, 2.2, 2.4, 5.0, frame=0.1), K.row(11, 2.2, 2.4, 5.0, frame=0.1), K.row(17, 2.2, 2.4, 5.0, frame=0.1)], c=(0.52, 0.60, 0.66))
stone([(13.0, 36.0), (26.5, 40.0), (24.5, 49.5), (12.0, 49.0)], 16.0)
# skylights of the long stone gallery
for z in (28, 41, 54, 67):
    with A.at(-7.5, 10.2 - (z - 20) * 0.125, z):
        A.bx("glass", -2.2, 2.2, 24.4, 26.0, -2.4, 2.4, GL, "xXzZY")

# ── The titanium ──────────────────────────────────────────────────────────────
petal([(-48.3, -16.0), (-47.5, -23.0), (-42.0, -26.5), (-30, -26.5), (-20, -18), (-17, -8), (-20, 1.5), (-34, -1.5), (-43, -0.5)], B, 24.0, 1.02, (0, 1.5), 1.2, 0.4, n=30, foot=0.96, tilt=(0.10, 0))
petal([(-19.6, 2.4), (-34.4, -2.0), (-38.0, -7), (-36.0, -16), (-30, -18.5), (-20.5, -18), (-15.5, -9)], 18, 32.0, 1.12, (-1.5, -1), 1.4, 1.2, cap=1.5)
petal([(-15.2, -10.1), (-8.5, -2), (-6.5, 9.0), (-15.5, 14), (-21.1, 11), (-20, 0)], 10, 39.0, 1.16, (-1.0, 2.0), 1.8, 0.0, belly=-0.06)
petal([(-16, -25), (-4, -27.5), (-5.0, -20), (-8.7, -11), (-9.5, -2), (-15, -10), (-12.5, -15)], B, 29.0, 1.15, (-1.0, -3.0), 2.5, 2.0, belly=-0.14, lv=9)
petal([(12.5, -16.0), (3.5, -16.5), (4.1, -6.1), (8.0, -3.8), (13.0, -9.5)], 14, 47.5, 1.25, (0.5, 1.0), 1.5, 0.6, belly=-0.08, tilt=(0, 0.12))
petal([(10.9, 16.5), (1.1, 17.6), (-2.6, 12), (-0.5, 4.8), (2.0, 2.6), (8, 8)], 8, 35.0, 1.16, (-1.0, 1.0), 1.5, 2.4)
petal([(6.1, 4.8), (15.0, -1.8), (23.0, 7.5), (26.0, 17.5), (19.5, 19.0), (10.5, 15.5)], 8, 41.0, 1.14, (1.0, 1.0), 1.8, 1.0, belly=-0.05, tilt=(0, 0.15))
petal([(20.7, -11.9), (33.7, -13.0), (42.9, -6.5), (44.2, 5.0), (30, 4.5), (17.0, 2.0), (15.2, -7.0)], 6, 30.5, 1.06, (-1.0, 0.5), 1.4, 0.8, tilt=(-0.2, 0))
petal([(24.4, 8.4), (41.0, 15.5), (47.1, 24.2), (46.0, 35.8), (34, 38.3), (23.6, 36.0), (18.7, 30), (20, 19)], B, 26.0, 1.03, (1.0, 1.0), 1.0, 1.6, n=30, foot=0.94)
petal([(-10.5, 27.0), (-1.5, 33.0), (-5.2, 66.0), (-16.6, 72.5), (-27.0, 73.5), (-26.8, 58.0)], B, 17.5, 1.0, (0.5, 0), 1.6, 0.3, n=30, foot=0.95, c=np.array((0.47, 0.57, 0.66)))
petal([(-13.3, 38.5), (-19.5, 42), (-21.5, 53), (-13.5, 55), (-6.8, 53), (-6.3, 42)], 12, 25.0, 1.14, (-0.6, 0), 1.6, 1.4)
petal([(-22.8, 107.7), (-23.1, 103.5), (-20.6, 99.4), (-16.5, 99.8), (-12.0, 105.2), (4.3, 87), (13.5, 90), (13.6, 96.8), (15.5, 103), (10, 110), (-1.0, 114.5), (-7.5, 114.5), (-14, 109)], B, 14.5, 1.0, (0, 0), 0.9, 0.5, n=36, foot=0.96)
petal([(2.6, 93.3), (-4.2, 102.0), (1.5, 106.1), (8.7, 98.1)], 10, 20.5, 1.12, (0, 0), 1.0, 0.2, n=18)

# the boat gallery: a long hull whose two skins rise, part and curl over each other under the bridge
X = np.linspace(38, 124, 30)


def hull(x):
    t = (x - 38) / 86
    n = np.interp(x, [38, 58, 80, 100, 124], [-12.5, -11.8, -8.5, -4.0, 4.0])
    s = np.interp(x, [38, 50, 72, 90, 124], [15.0, 17.0, 20.5, 26.0, 30.5])
    return n, s, 21.5 - 2.0 * np.sin(np.pi * t * 1.2) + 7.0 * np.exp(-((x - 80) / 10) ** 2), 20.0 - 6.0 * t - 5 * np.exp(-((x - 66) / 12) ** 2) + 3.5 * np.exp(-((x - 104) / 9) ** 2)


H = [hull(x) for x in X]
for i in range(len(X) - 1):
    (n0, s0, a0, b0), (n1, s1, a1, b1) = H[i], H[i + 1]
    x0, x1 = X[i], X[i + 1]
    f = 1 + 0.03 * np.sin(i * 2.1)
    for lo, hi, o0, o1 in ((B, 0.55, 0.0, 1.6), (0.55, 1.0, 1.6, 0.6)):
        y = lambda h, k: B + (h - B) * k if k else B
        A.add("lead", [(x0, y(a0, lo if lo > 0 else 0), n0 - o0), (x1, y(a1, lo if lo > 0 else 0), n1 - o0), (x1, y(a1, hi), n1 - o1), (x0, y(a0, hi), n0 - o1)], T * f, (0, 0.1, -1))
        A.add("lead", [(x0, y(b0, lo if lo > 0 else 0), s0 + o0), (x1, y(b1, lo if lo > 0 else 0), s1 + o0), (x1, y(b1, hi), s1 + o1), (x0, y(b0, hi), s0 + o1)], T * f * 0.99, (0, 0.1, 1))
    m0, m1 = (n0 * 0.5 + s0 * 0.5), (n1 * 0.5 + s1 * 0.5)
    r0, r1 = min(a0, b0) - 1.2, min(a1, b1) - 1.2
    A.up("lead", [(x0, r0, n0 + 0.6), (x1, r1, n1 + 0.6), (x1, r1 + 1.4, m1), (x0, r0 + 1.4, m0)], T * 0.93)
    A.up("lead", [(x0, r0 + 1.4, m0), (x1, r1 + 1.4, m1), (x1, r1, s1 - 0.6), (x0, r0, s0 - 0.6)], T * 0.90)
    A.add("lead", [(x0, r0, n0 + 0.6), (x1, r1, n1 + 0.6), (x1, a1, n1 - 0.6), (x0, a0, n0 - 0.6)], T * 0.8, (0, 0.2, 1))
    A.add("lead", [(x0, r0, s0 - 0.6), (x1, r1, s1 - 0.6), (x1, b1, s1 + 0.6), (x0, b0, s0 + 0.6)], T * 0.8, (0, 0.2, -1))
n, s, a, b = H[-1]
A.add("sillares", [(124, B, n), (124, B, s), (124, b, s), (124, a, n)], LI, (1, 0, 0))
A.bx("sillares", 41, 124, B, 2.0, -12.0, -11.0, LI, "zY") if False else None
# the tower beyond the bridge: two leaning leaves of stone over a steel frame
for P, q in (([(126, 2), (138, 8), (150, 14)], 1), ([(128, 30), (140, 33), (152, 37)], -1)):
    for (xa, za), (xb, zb) in zip(P, P[1:]):
        with A.side(*(((xa, za), (xb, zb)) if q < 0 else ((xb, zb), (xa, za)))):
            L = float(np.hypot(xb - xa, zb - za))
            A.slab("sillares", [(-L / 2, B), (L / 2, B), (L / 2, 38), (-L / 2, 38)], -0.8, 0.0, LI)
for x, z in ((130, 8), (146, 16), (132, 26), (146, 30)):
    A.limb("hierro", (x, B, z), (x, 36, z), 0.35, 0.35, (0.5, 0.5, 0.5), 5)
for y in (8, 16, 24, 32):
    A.bx("hierro", 129, 148, y, y + 0.4, 8, 30, (0.5, 0.5, 0.5), "xXzZYy")

# ── The atrium of glass, the canopy and the pond ──────────────────────────────
with A.at(180, 4, -16):
    A.grid("lead", -10.5, 11.5, B, 31, 9, 6, (0.5, 0.5, 0.5), 0.0, 0.0, glass=GL, share=0.0) if False else None
GR = [(-7.5, -20), (4, -24), (17, -19), (22, -10), (18, 4), (-4, 4)]
for a, b, L in A.sides(GR):
    with A.side(a, b):
        A.rect("glass", -L / 2, L / 2, B, 27.5, GL, 0)
        for i in range(int(L / 2.6) + 1):
            u = -L / 2 + i * 2.6
            A.bx("hierro", u - 0.1, u + 0.1, B, 27.5, 0, 0.18, (0.62, 0.63, 0.63), "xXZ")
        for y in range(0, 27, 4):
            A.bx("hierro", -L / 2, L / 2, y, y + 0.18, 0, 0.14, (0.62, 0.63, 0.63), "ZYy")
A.deck("glass", GR, 27.5, GL)
CA = [(11.0, -41.0), (23.0, -38.5), (32.0, -29.0), (25.0, -19.0), (14.0, -18.0), (5.5, -26.5)]
A.deck("lead", CA, 21.2, T)
A.add("lead", [(x, 20.2, z) for x, z in CA], T * 0.7, (0, -1, 0))
for a, b, L in A.sides(CA):
    with A.side(a, b):
        A.rect("lead", -L / 2, L / 2, 20.2, 21.2, T, 0)
A.prism("sillares", 1.1, 1.1, B, 20.2, LI, 10, 20.5, -31.5, caps="")
PO = [(-56, -32), (-46, -41), (-20, -50), (5, -52.5), (30, -49.5), (52, -41), (74, -28), (96, -14), (106, -6), (93, -3.5), (60, -14), (34, -14.5), (16, -24), (-16, -28), (-30, -30), (-47, -30)]
A.deck("losas", A.grow(PO, 3.5), -5.4, LI, holes=[PO])
A.deck("water", PO, -6.0, (0.18, 0.28, 0.33))
K.curtain(PO, top=-5.6, th=0.8, c=LI, mat="sillares", closed=True, merl=None, walk=0)
# the walk along the estuary and the great stair down to the door
g = K.gy(-25, 78)
for i in range(10):
    A.bx("arenisca", -31 + 0.2 * i, -11, B, g - 0.35 * i, 62 - i * 1.5, 63.5 - i * 1.5, LI, "ZYx") if False else None
A.save(Q, footprint=[(-64, 6), (-62, -4), (-52, -9), (-57, -32), (-46, -42), (5, -53.5), (52, -42), (108, -6), (126, 1), (152, 13), (153, 38), (124, 31.5), (72, 22), (48, 18), (48, 37), (27, 41), (40, 52), (35, 73), (24, 83), (17, 100), (8, 114), (-8, 116), (-23, 109), (-22, 99), (-10, 98), (-2, 86), (-9, 74), (-28, 74), (-28, 57), (-15, 34), (-22, 23), (-30, 31), (-58, 27)])
