"""
Ciudadela de Jaca (Q206245) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The pentagonal fortress that Tiburcio Spannocchi drew for Philip II in 1592, whole to this day. What is modelled: the scarp with its
five arrow-head bastions and their sentry boxes, the counterscarp of the dry moat, the barracks round the parade ground, the gate with
its belfry and the bridge.

Plan: OpenStreetMap (ways 61645916, 61645653 and the walls beside them). Ground: IGN relief. Axes: +Z is south, +X is east.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q206245"
K.meta(Q, "Ciudadela de Jaca", 42.5724722, -0.5522778, 180, "https://www.openstreetmap.org/way/61645653 (centre of the parade ground)",
       [("Tiburcio Spannocchi", 1606)], 1613,
       [("OpenStreetMap ways 61645916, 61645653, 386025446, 386025447 and 386033980 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/61645653"),
        ("Ciudadela de Jaca — Wikipedia (es)", "https://es.wikipedia.org/wiki/Ciudadela_de_Jaca")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The moat and the ramparts are the real ground. Uncertain: the windows of the barracks.",
       keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST = np.array((0.60, 0.56, 0.49))
AS = np.array((0.74, 0.66, 0.53))
OC = np.array((0.84, 0.74, 0.55))
LJ = np.array((0.62, 0.57, 0.50))
rng = np.random.default_rng(1592)

SC = [(-90.4, -110.9), (-91.8, -54.8), (-81.5, -52.6), (-77.1, -72.9), (-67.1, -70.1), (-65.2, -67.9), (-67.3, -59.1), (-72.7, -61.0), (-93.7, 20.8), (-87.0, 23.0), (-89.3, 33.3),
      (-103.2, 31.0), (-97.7, 12.9), (-108.3, 9.3), (-133.8, 58.5), (-81.1, 75.2), (-76.1, 66.7), (-93.7, 55.0), (-87.8, 46.4), (-85.2, 45.9), (-77.4, 50.0), (-78.7, 52.3), (-5.1, 97.7),
      (-3.4, 94.8), (3.7, 99.2), (3.5, 102.3), (-1.1, 110.1), (-18.1, 100.9), (-23.8, 109.8), (15.1, 146.5), (46.4, 104.5), (38.7, 96.1), (33.3, 99.8), (34.3, 101.3), (24.6, 108.5),
      (18.3, 101.3), (17.4, 98.2), (24.4, 92.2), (28.1, 96.0), (56.2, 71.3), (53.6, 68.1), (60.6, 62.3), (63.2, 65.7), (91.5, 42.3), (87.8, 37.9), (95.3, 31.4), (98.5, 32.3), (105.2, 40.9),
      (88.5, 54.8), (95.2, 61.7), (144.7, 37.6), (111.5, -7.8), (102.1, -3.9), (109.7, 14.5), (98.5, 18.9), (94.4, 9.1), (99.7, 7.0), (70.0, -69.1), (64.3, -67.0), (61.6, -74.4),
      (63.1, -77.3), (72.1, -80.5), (78.3, -65.5), (90.0, -65.1), (81.4, -121.1), (27.4, -103.4), (28.8, -94.1), (50.0, -95.7), (50.1, -85.2), (48.4, -83.0), (39.6, -82.1), (39.5, -88.3),
      (-45.1, -83.1), (-44.7, -77.1), (-53.1, -76.8), (-55.0, -80.0), (-55.5, -89.7), (-34.9, -90.0), (-35.4, -100.2)]
top = [max(K.gy(x * f, z * f) for f in (0.99, 0.95, 0.9)) + 1.3 for x, z in SC]
T = float(np.median(top))
print("rampart", np.percentile(top, [0, 25, 50, 75, 100]).round(1), "moat", round(K.gy(-110, -60), 1))
K.curtain(SC, top=[float(np.clip(t, T - 1.2, T + 1.2)) for t in top], th=1.5, c=ST, mat="mamposteria", closed=True, merl=None, walk=0, step=12)
ring = SC if A.ring_area(SC) < 0 else SC[::-1]
for a, b, L in A.sides(ring):                                 # the cordon
    with A.side(a, b):
        ya, yb = (float(np.clip(top[SC.index(p)], T - 1.2, T + 1.2)) for p in (a, b))
        y = min(ya, yb) - 1.1
        A.bx("arenisca", -L / 2, L / 2, y - 0.3, y, 0, 0.25, AS, "ZYy") if abs(ya - yb) < 0.9 else None

# sentry boxes at the five points of the star
for i, (x, z) in enumerate([(-90.4, -110.9), (81.4, -121.1), (144.7, 37.6), (15.1, 146.5), (-133.8, 58.5)]):
    d = math.hypot(x, z)
    px, pz = x * (1 - 0.6 / d), z * (1 - 0.6 / d)
    A.lat("arenisca", [(0.0, T - 3.4), (0.7, T - 2.6), (1.5, T - 1.2), (1.5, T + 2.4), (1.75, T + 2.5), (1.75, T + 2.7), (0.9, T + 3.6), (0.0, T + 3.9)], AS, 10, px, pz)
    for k in range(5):
        with A.at(72 * k, px, pz):
            K.slit(0, T + 0.7, 1.46, 1.0, 0.3)

# the counterscarp
CS = [[(-3.2, -114.1), (81.8, -139.9), (86.8, -139.6), (92.1, -137.0), (99.0, -129.7), (100.8, -124.1), (112.3, -41.0), (163.6, 30.3), (164.4, 37.9), (163.9, 42.7), (159.2, 50.1), (82.9, 91.6)],
      [(78.6, 94.2), (27.7, 162.3), (20.3, 166.6), (15.7, 167.6), (9.8, 167.2), (2.9, 164.6), (-2.6, 160.1), (-59.4, 104.7), (-145.2, 76.1), (-148.9, 72.5), (-151.7, 67.8), (-153.3, 59.1),
       (-151.7, 52.7), (-110.2, -24.5), (-108.1, -117.0), (-106.5, -120.3), (-99.8, -126.7), (-94.8, -129.1), (-90.3, -129.7), (-3.2, -114.1)]]
for P in CS:
    K.curtain(P, h=0.35, inn=3.0, th=0.8, c=ST * 0.95, mat="mamposteria", merl=None, walk=0, step=12)

# ── The barracks round the parade ground ──────────────────────────────────────
BK = [(33.3, 51.3), (24.9, 40.6), (10.4, 53.7), (3.5, 55.6), (-46.4, 25.7), (-51.8, 20.6), (-35.0, -36.0), (-28.8, -41.2), (27.4, -43.9), (32.9, -38.2), (52.0, 12.4), (58.3, 10.6), (59.6, 12.4),
      (66.2, 14.7), (79.9, 10.7), (73.7, -7.6), (66.4, -5.1), (61.9, -15.7), (71.3, -18.6), (68.0, -26.7), (55.6, -22.4), (44.7, -51.0), (31.9, -57.9), (-35.2, -54.1), (-46.2, -45.1), (-65.3, 22.9),
      (-57.2, 35.5), (3.8, 70.3), (17.0, 66.3)]
g = K.gy(0, 0)
K.block(BK, g + 7.6, [K.row(g + 0.5, 1.9, 2.8, 4.1, "round", frame=0.3, mull=False), K.row(g + 4.4, 1.1, 1.9, 4.1, frame=0.22)], OC, "plaster", AS, roof=3, slope=0.36, rcol=LJ, rmat="slate", over=0.6, plinth=0, quoin=False)
K.block([(52.5, 17.0), (32.6, 34.2), (43.3, 47.2), (68.7, 25.5), (67.6, 23.1), (56.2, 21.0)], g + 7.0, [K.row(g + 1.0, 1.1, 1.9, 4.0), K.row(g + 4.3, 1.0, 1.6, 4.0)], OC, "plaster", AS, slope=0.36, rcol=LJ, rmat="slate")
K.block([(-51.3, 46.0), (-0.7, 75.2), (-4.5, 81.9), (-55.1, 52.6)], max(g + 5.0, K.gy(-28, 64) + 4.0), [K.row(K.gy(-28, 64) + 1.2, 0.9, 1.5, 4.5)], ST * 1.1, "mamposteria", AS, slope=0.36, rcol=LJ, rmat="slate", quoin=False)
for i in range(11):                                           # chimneys
    t = i / 10
    x, z = (-41 + 30 * 0, 0) if False else ((-57 + 14 * t * 1.0), 20 - 62 * t) if i < 4 else (-28 + (i - 4) * 9, -49.5)
    A.bx("ladrillo", x - 0.5, x + 0.5, g + 8.5, g + 11.2, z - 0.4, z + 0.4, AS * 0.95, "xXzZY")

# the garden: five beds round the statue
for k in range(5):
    a0, a1 = math.radians(72 * k + 36 + 7), math.radians(72 * (k + 1) + 36 - 7)
    p = lambda r, a: (1.0 + r * math.sin(a), -3 + r * math.cos(a) * 1.02)  # noqa: E731
    am = (a0 + a1) / 2
    for r0, r1 in ((9.5, 17.5), (21.0, 30.0)):
        k0 = 1.0 if r0 < 10 else 0.95
        A.deck("jardin", [p(r0, a0), p(r0 * 1.0, a1), p(r1 * 1.12 * k0, a1), p(r1 * 1.06, am + 0.25), p(r1 * 1.06, am - 0.25), p(r1 * 1.12 * k0, a0)], g + 0.22, (0.36, 0.46, 0.25))
A.prism("arenisca", 2.2, 2.0, g - 0.2, g + 0.6, AS, 10, 1, -3)
A.prism("arenisca", 0.9, 0.7, g + 0.6, g + 3.0, AS, 8, 1, -3)
A.person("bronce", 1, g + 3.0, -3, 2.0, (0.33, 0.35, 0.30), 0)

# ── The gate, its belfry and the bridge ───────────────────────────────────────
ang = math.degrees(math.atan2(80.0 - 58.5, 93.3 - 69.4))
with A.at(ang, 58.4, 69.8):                                   # u along the curtain, w outwards (bridge side)
    y0 = T - 5.6
    A.bx("arenisca", -3.4, 3.4, y0 - 6, T + 0.3, -1.2, 0.9, AS, "xXZ")
    K.door(0, 2.9, 4.2, AS * 1.05, out=0.9, y=y0, frame=0.5)
    A.bx("arenisca", -3.8, 3.8, T + 0.3, T + 0.7, -1.4, 1.2, AS * 1.04)
    for s in (-1, 1):
        A.column("arenisca", s * 2.6, 1.25, y0, y0 + 4.9, 0.3, AS * 1.04, "tuscan", 8)
    al = [A.op(u, 1.25, T + 1.5, T + 4.3, 0.62) for u in (-2.1, 0, 2.1)]
    for w, f in ((0.7, 1), (-1.0, -1)):
        with A.at(0 if f > 0 else 180, 0, 0):
            A.wall("arenisca", -3.3, 3.3, T + 0.7, T + 5.2, AS, 0.7 if f > 0 else 1.0, al)
            for o in al:
                A.recess("arenisca", o, 0.85, AS * 0.9, K.DARK, 0.7 if f > 0 else 1.0, pane=False)
    for s in (-1, 1):
        with A.at(90 * s):
            A.rect("arenisca", -0.7 if s < 0 else -0.7 - 0.0, 1.0 if s > 0 else 0.7 + 0.3, T + 0.7, T + 5.2, AS, 3.3)
    A.bx("arenisca", -3.6, 3.6, T + 5.2, T + 5.6, -1.3, 1.0, AS * 1.04)
    A.bx("arenisca", -2.0, 2.0, T + 5.6, T + 7.6, -0.6, 0.4, AS)
    for s in (-1, 1):
        A.flat("stone", A.shape(A.op(s * 0.9, 0.9, T + 5.9, T + 7.2, 0.45)), K.DARK, 0.43)
    A.slab("arenisca", [(-2.3, T + 7.6), (2.3, T + 7.6), (0, T + 9.0)], -0.7, 0.5, AS * 1.03)
    # the bridge over the moat
    L1 = 33.0
    ye = K.gy(58.4 + math.sin(math.radians(ang)) * L1, 69.8 + math.cos(math.radians(ang)) * L1) + 0.15
    with A.at(-90):                                           # along: u = -w … a side wall of arches on each face
        pass
    f = lambda w: y0 - 0.1 + (ye - y0 + 0.1) * w / L1  # noqa: E731
    A.up("empedrado", [(-2.2, f(0.9), 0.9), (2.2, f(0.9), 0.9), (2.2, f(L1), L1), (-2.2, f(L1), L1)], K.PAVE * 0.9)
for s in (-1, 1):
    with A.at(ang, 58.4, 69.8):
        with A.at(90 * s):
            o0 = [A.op(round(-s * w, 3), 4.6, min(y0 - 9, K.gy(70, 82) - 1), y0 - 1.3, 2.0) for w in (5.5, 12.0, 18.5, 25.0)]
            us = sorted((-s * 0.9, -s * L1))
            A.wall("mamposteria", us[0], us[1], K.gy(70, 82) - 1.2, y0 - 0.1, ST * 1.05, 2.5, sorted([(o[0], o[1], K.gy(70, 82) - 1.1, o[3], o[4]) for o in o0]))
            for o in o0:
                A.recess("mamposteria", (o[0], o[1], K.gy(70, 82) - 1.1, o[3], o[4]), 2.5, ST * 0.85, K.DARK, 2.5, pane=False)
            A.add("arenisca", [(us[0], f(abs(us[0])) + 0.9, 2.5), (us[1], f(abs(us[1])) + 0.9, 2.5), (us[1], min(f(abs(us[1])), y0 - 0.1) - 0.2, 2.5), (us[0], min(f(abs(us[0])), y0 - 0.1) - 0.2, 2.5)], AS, (0, 0, 1))
            A.add("arenisca", [(us[0], f(abs(us[0])) + 0.9, 2.2), (us[1], f(abs(us[1])) + 0.9, 2.2), (us[1], f(abs(us[1])) - 0.1, 2.2), (us[0], f(abs(us[0])) - 0.1, 2.2)], AS, (0, 0, -1))
            A.up("arenisca", [(us[0], f(abs(us[0])) + 0.9, 2.5), (us[1], f(abs(us[1])) + 0.9, 2.5), (us[1], f(abs(us[1])) + 0.9, 2.2), (us[0], f(abs(us[0])) + 0.9, 2.2)], AS)
A.save(Q, footprint=BK)
