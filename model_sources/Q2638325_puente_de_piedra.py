"""
Puente de Piedra (Q2638325), Zaragoza — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The stone bridge over the Ebro, finished by Gil de Menestral in 1440 and mended after every great flood. What is modelled: its seven
arches, the piers with their pointed cutwaters, the round refuges over them, the roadway with its parapets and the pillars at the ends.

Plan: OpenStreetMap way 421798388 and the IGN orthophoto. Heights: IGN lidar. Axes: +Z looks downstream (115°); the bridge runs along X.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2638325"
K.meta(Q, "Puente de Piedra", 41.6571238, -0.8753675, 115, "https://www.openstreetmap.org/way/421798388 (middle of the bridge)",
       [("Gil de Menestral", 1455)], 1440,
       [("OpenStreetMap ways 24025331 and 421798388 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/421798388"),
        ("Puente de Piedra (Zaragoza) — Wikipedia (es)", "https://es.wikipedia.org/wiki/Puente_de_Piedra_(Zaragoza)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The bronze lions of 1991 at the ends are a protected work and are left out: only their pillars stand. Uncertain: the shape of the arches under the water line.",
       keep=True, ground_at=[0, 30], ground_fit=False, seat_skip="its piers stand in the river, apart from each other: it stands as it is")
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST = np.array((0.74, 0.66, 0.55))
BR = np.array((0.68, 0.54, 0.42))
CT = np.array((0.80, 0.75, 0.66))
X0, X1, W = -113.5, 112.0, 5.3
PX = [(-88.5, 9.0), (-55.5, 9.5), (-11.0, 11.0), (23.5, 10.5), (56.0, 9.5), (88.5, 9.0)]   # the piers: axis, width


def deck(x):                                                  # a gentle hump, highest over the great arch
    return 15.6 - 4.2 * (abs(x - 0) / 113.0) ** 1.7


B = -3.0
# the walls with their arches, the soffits and the road
ed = [X0] + [v for p, w in PX for v in (p - w / 2, p + w / 2)] + [X1]
al = []
for i in range(0, len(ed), 2):
    a, b = ed[i], ed[i + 1]
    c, w = (a + b) / 2, b - a - (3.0 if i in (0, len(ed) - 2) else 0)
    top = min(deck(c) - 1.9, 1.0 + w * 0.5 + 0.5)
    al.append((round(c, 3), w, B, top, min(top - 0.5, w / 2)))
N = 40
us = np.linspace(X0, X1, N + 1)
for s in (1, -1):
    with A.at(0 if s > 0 else 180):
        zs = W
        ops = al if s > 0 else [(-o[0], *o[1:]) for o in al][::-1]
        lo = min(deck(X0), deck(X1)) - 1.2
        # the arched wall up to a level line, then a strip that follows the hump
        hi = max(o[3] for o in al) + 0.55
        for o in ops:
            pass
        A.wall("sillares", -X1 if s < 0 else X0, -X0 if s < 0 else X1, B, hi, ST, zs, ops, n=8, top=None)
        for u0, u1 in zip(us, us[1:]):
            a, b = (u0, u1) if s > 0 else (-u1, -u0)
            ya, yb = (deck(u0), deck(u1)) if s > 0 else (deck(u1), deck(u0))
            if max(ya, yb) + 1.05 > hi:
                A.add("sillares", [(a, hi, zs), (b, hi, zs), (b, yb + 1.05, zs), (a, ya + 1.05, zs)], ST * 1.02, (0, 0, 1))
            A.add("arenisca", [(a, ya - 0.05, zs + 0.18), (b, yb - 0.05, zs + 0.18), (b, yb + 0.2, zs + 0.18), (a, ya + 0.2, zs + 0.18)], CT, (0, 0, 1))
            A.add("arenisca", [(a, ya + 0.2, zs), (b, yb + 0.2, zs), (b, yb + 0.2, zs + 0.18), (a, ya + 0.2, zs + 0.18)], CT, (0, 1, 0))
            A.add("arenisca", [(a, ya + 1.05, zs), (b, yb + 1.05, zs), (b, yb + 1.05, zs - 0.4), (a, ya + 1.05, zs - 0.4)], CT, (0, 1, 0))
            A.add("sillares", [(a, ya, zs - 0.4), (b, yb, zs - 0.4), (b, yb + 1.05, zs - 0.4), (a, ya + 1.05, zs - 0.4)], ST, (0, 0, -1))
        for o in ops:
            A.recess("ladrillo", o, W, BR, K.DARK, zs, pane=False, n=8)
            A.band("dovelas", o, 0.75, CT, zs + 0.06, n=8)
for u0, u1 in zip(us, us[1:]):
    A.up("asfalto", [(u0, deck(u0), -3.3), (u1, deck(u1), -3.3), (u1, deck(u1), 3.3), (u0, deck(u0), 3.3)], (0.34, 0.34, 0.35))
    for s in (-1, 1):
        A.up("losas", [(u0, deck(u0) + 0.14, s * 3.3), (u1, deck(u1) + 0.14, s * 3.3), (u1, deck(u1) + 0.14, s * 4.9), (u0, deck(u0) + 0.14, s * 4.9)], CT * 0.95)
        A.add("losas", [(u0, deck(u0), s * 3.3), (u1, deck(u1), s * 3.3), (u1, deck(u1) + 0.14, s * 3.3), (u0, deck(u0) + 0.14, s * 3.3)], CT * 0.8, (0, 0, -s))
# the ends
for x, s in ((X0, -1), (X1, 1)):
    with A.at(90 * s, x, 0):
        A.rect("sillares", -W, W, B, deck(x), ST, 0)
# the piers: a long pointed cutwater upstream, a blunt one downstream, and the round refuges over them
for i, (x, w) in enumerate(PX):
    h = w / 2
    for s, l, y in ((-1, 15.0 + (i % 3) * 2, 3.6), (1, 9.0, 3.0)):
        P = [(x - h, s * W), (x - h * 0.95, s * (W + l * 0.35)), (x, s * (W + l)), (x + h * 0.95, s * (W + l * 0.35)), (x + h, s * W)]
        P = P if s > 0 else P[::-1]
        for a, b in zip(P, P[1:]):
            with A.side(a, b):
                L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
                A.rect("sillares", -L / 2, L / 2, B, y, ST * 0.95)
        A.fan("sillares", P, y, (x, y + 2.6, s * W), ST)
        # the refuge
        r = 4.0 if s < 0 else 3.6
        T = np.linspace(0, np.pi, 11)
        y1 = deck(x)
        R = [(x - r * np.cos(t), s * (W - 0.05 + r * np.sin(t))) for t in T]
        R = R if s > 0 else R[::-1]
        for a, b in zip(R, R[1:]):
            with A.side(a, b):
                L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
                A.rect("sillares", -L / 2, L / 2, y + 0.2, y1 + 1.05, ST * 1.02)
                A.up("arenisca", [(-L / 2, y1 + 1.05, 0), (L / 2, y1 + 1.05, 0), (L / 2, y1 + 1.05, -0.4), (-L / 2, y1 + 1.05, -0.4)], CT)
                A.add("sillares", [(-L / 2, y1, -0.4), (L / 2, y1, -0.4), (L / 2, y1 + 1.05, -0.4), (-L / 2, y1 + 1.05, -0.4)], ST, (0, 0, -1))
                A.bx("arenisca", -L / 2, L / 2, y1 - 0.05, y1 + 0.2, 0, 0.16, CT, "ZYy")
        A.deck("losas", R, y1 + 0.13, CT * 0.95)
# lamps and the four pillars
for x in np.arange(-96, 100, 24.0):
    for s in (-1, 1):
        y = deck(x) + 1.05
        A.limb("hierro", (x, y, s * (W - 0.2)), (x, y + 3.6, s * (W - 0.2)), 0.09, 0.06, K.IRON)
        A.ball("glass", x, y + 3.9, s * (W - 0.2), 0.3, (0.9, 0.88, 0.8), 6)
for x in (X0 + 1.5, X1 - 1.5):
    for s in (-1, 1):
        y = deck(x)
        A.bx("arenisca", x - 1.1, x + 1.1, y - 4, y + 4.2, s * (W + 0.9) - 1.1, s * (W + 0.9) + 1.1, CT, "xXzZ")
        A.bx("arenisca", x - 1.35, x + 1.35, y + 4.2, y + 4.7, s * (W + 0.9) - 1.35, s * (W + 0.9) + 1.35, CT * 1.04, "xXzZYy")
A.save(Q, footprint=K.rc(X0, X1, -W - 1, W + 1))
