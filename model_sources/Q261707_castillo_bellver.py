"""
Castillo de Bellver (Q261707) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The round royal castle over the bay of Palma (1300-1311), by Pere Salvà: a circular palace round a court with two storeys of arches, three
towers against its wall and the great detached keep, joined to the roof by a high bridge, all in a deep moat.

Plan: orthophoto and OpenStreetMap way 272675757. Heights: IGN lidar. Axes: +Z = south.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q261707"
K.meta(Q, "Castillo de Bellver", 39.5638221, 2.6192807, 180, "https://www.openstreetmap.org/way/272675757", [("Pere Salvà", 1330)], 1311,
       [("OpenStreetMap way 272675757 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/272675757"),
        ("Castillo de Bellver — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Bellver")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TE = np.array((0.82, 0.71, 0.54)), np.array((0.88, 0.78, 0.61)), np.array((0.72, 0.64, 0.51))
M = "arenisca"
CX, CZ, R, RC = 1.4, -0.4, 23.2, 8.6
BOT, TOP = -7.6, 11.6


def circ(r, n, x=CX, z=CZ, a0=0.0, a1=360.0):
    return [(x + r * np.sin(t), z + r * np.cos(t)) for t in np.radians(np.linspace(a0, a1, n + 1))]


# ── The round palace ──────────────────────────────────────────────────────────
O = circ(R, 40)[:-1]
for i, (a, b, L) in enumerate(A.sides(O)):
    with A.side(a, b):
        A.wall("sillares", -L / 2, L / 2, BOT + 4, TOP + 1.5, ST)
        A.add("sillares", [(-L / 2 * 1.08, BOT, 1.6), (L / 2 * 1.08, BOT, 1.6), (L / 2, BOT + 4, 0), (-L / 2, BOT + 4, 0)], ST, (0, 0.35, 1))
        A.cornice(M, -L / 2, L / 2, TOP - 0.1, 0.35, 0.25, LT)
        if i % 2 == 1:
            K.lights((0,), 5.6, 1.5, 2.6, LT, 0.5, 0.2, glass=K.GLASS)
        elif i % 4 == 2:
            K.slit(0, 0.5, h=1.5)
            K.slit(0, 7, h=1.5)
IN = circ(R - 0.6, 40)[:-1]
for a, b, L in A.sides(IN):
    with A.side(b, a):
        A.rect("sillares", -L / 2, L / 2, TOP, TOP + 1.5, ST)
for p, q, p1, q1 in zip(O, O[1:] + O[:1], IN, IN[1:] + IN[:1]):
    A.up("sillares", [(p[0], TOP + 1.5, p[1]), (q[0], TOP + 1.5, q[1]), (q1[0], TOP + 1.5, q1[1]), (p1[0], TOP + 1.5, p1[1])], LT)
C = circ(RC, 21)[:-1]
RIM = circ(RC + 3.4, 21)[:-1]
for p, q, p1, q1 in zip(IN, IN[1:] + IN[:1], circ(RC + 3.4, 40)[:-1], circ(RC + 3.4, 40)[1:]):    # the terrace, gently sloping to the court
    A.up("losas", [(p[0], TOP, p[1]), (q[0], TOP, q[1]), (q1[0], TOP - 0.3, q1[1]), (p1[0], TOP - 0.3, p1[1])], TE)
for p, q, p1, q1 in zip(circ(RC + 3.4, 40), circ(RC + 3.4, 40)[1:], circ(RC + 0.1, 40), circ(RC + 0.1, 40)[1:]):
    A.up("teja", [(p[0], TOP - 0.3, p[1]), (q[0], TOP - 0.3, q[1]), (q1[0], TOP - 1.3, q1[1]), (p1[0], TOP - 1.3, p1[1])], np.array((0.74, 0.62, 0.48)))
# ── The court with its two galleries of twenty-one arches ─────────────────────
for a, b, L in A.sides(C):
    with A.side(b, a):
        q = A.op(0, L - 0.62, -0.4, 3.0, (L - 0.62) / 2)
        A.wall(M, -L / 2, L / 2, -0.8, 5.2, LT, 0, [q])
        A.recess(M, q, 2.6, LT, ST * 0.62, pmat=M)
        A.cornice(M, -L / 2, L / 2, 4.9, 0.3, 0.2, LT)
        o = [A.op(u, L / 2 - 0.3, 6.0, 8.3, 0.7) for u in (-L / 4, L / 4)]
        A.wall(M, -L / 2, L / 2, 5.2, TOP - 1.3, LT, 0, o)
        for q in o:
            A.recess(M, q, 2.4, LT, ST * 0.62, pmat=M)
        A.cornice(M, -L / 2, L / 2, TOP - 1.7, 0.4, 0.35, LT)
A.deck("losas", C, -0.4, K.PAVE)
A.prism(M, 1.1, 1.1, -0.4, 0.6, LT, 8, CX, CZ)
A.bx(M, CX - 1.0, CX - 0.8, 0.6, 2.8, CZ - 0.1, CZ + 0.1, LT, "xXzZ")
A.bx(M, CX + 0.8, CX + 1.0, 0.6, 2.8, CZ - 0.1, CZ + 0.1, LT, "xXzZ")
A.bx(M, CX - 1.1, CX + 1.1, 2.8, 3.1, CZ - 0.15, CZ + 0.15, LT, "xXzZYy")
# ── Three towers against the wall and four turrets between them ───────────────
for deg in (0, 90, 270):
    with A.at(deg, CX, CZ):
        P = [(3.7, R - 1.0), (3.7, R + 3.2)] + [(3.7 * np.cos(t), R + 3.2 + 3.7 * np.sin(t)) for t in np.linspace(0.25, np.pi - 0.25, 8)] + [(-3.7, R + 3.2), (-3.7, R - 1.0)]
        for a, b in zip(P, P[1:]):
            with A.side(b, a) if False else A.side(a, b) if (b[0] - a[0]) > 0 else A.side(b, a):
                pass
        for a, b in zip(P[::-1], P[::-1][1:]):
            L = np.hypot(b[0] - a[0], b[1] - a[1])
            with A.side(a, b):
                A.wall("sillares", -L / 2, L / 2, BOT + 4, TOP + 1.5, ST)
                A.add("sillares", [(-L / 2 * 1.3, BOT, 1.7), (L / 2 * 1.3, BOT, 1.7), (L / 2, BOT + 4, 0), (-L / 2, BOT + 4, 0)], ST, (0, 0.35, 1))
                A.cornice(M, -L / 2, L / 2, TOP - 0.1, 0.35, 0.25, LT)
                A.add("sillares", [(L / 2, TOP + 0.3, -0.5), (-L / 2, TOP + 0.3, -0.5), (-L / 2, TOP + 1.5, -0.5), (L / 2, TOP + 1.5, -0.5)], ST, (0, 0, -1))
                A.add("sillares", [(-L / 2, TOP + 1.5, 0), (L / 2, TOP + 1.5, 0), (L / 2, TOP + 1.5, -0.5), (-L / 2, TOP + 1.5, -0.5)], LT, (0, 1, 0))
        A.deck("losas", P, TOP + 0.3, TE)
        K.slit(0, 2.0, R + 6.9, h=1.5)
for deg in (45, 135, 225, 315):
    with A.at(deg, CX, CZ + 0.0):
        A.prism("sillares", 1.9, 1.9, 6.4, TOP + 2.9, ST, 12, 0, R + 0.4)
        A.prism("sillares", 0.2, 1.9, 3.4, 6.4, ST, 12, 0, R + 0.4)
        A.prism(M, 2.1, 2.1, TOP - 0.1, TOP + 0.25, LT, 12, 0, R + 0.4)
        A.prism(M, 2.1, 2.1, TOP + 2.6, TOP + 2.95, LT, 12, 0, R + 0.4)
# ── The keep and its bridge ───────────────────────────────────────────────────
KX, KZ, KR = 0.7, -38.6, 5.6
A.prism("sillares", KR + 1.9, KR, BOT, -1.5, ST, 24, KX, KZ)
A.prism("sillares", KR, KR, -1.5, 21.6, ST, 24, KX, KZ)
K.machicolation(circ(KR, 16, KX, KZ)[:-1], 20.2, 0.9, LT, M, step=1.0) if False else None
for t in np.radians(np.arange(0, 360, 15)):                   # the corbels of its crown
    with A.at(np.degrees(t), KX, KZ):
        A.bx(M, -0.25, 0.25, 20.0, 21.6, KR - 0.1, KR + 0.85, LT, "xXZy")
OU, II = circ(KR + 0.9, 24, KX, KZ), circ(KR + 0.35, 24, KX, KZ)
for (a, b), (a1, b1) in zip(zip(OU, OU[1:]), zip(II, II[1:])):
    L = np.hypot(b[0] - a[0], b[1] - a[1])
    with A.side(a, b):
        A.rect("sillares", -L / 2, L / 2, 21.6, 23.6, ST)
    with A.side(b1, a1):
        A.rect("sillares", -L / 2, L / 2, 22.0, 23.6, ST)
    A.up("sillares", [(a[0], 23.6, a[1]), (b[0], 23.6, b[1]), (b1[0], 23.6, b1[1]), (a1[0], 23.6, a1[1])], LT)
A.deck("losas", II[:-1], 22.0, TE)
A.add(M, [(KX + KR, 21.6, KZ)] * 1 + [(KX, 21.6, KZ + KR), (KX - KR, 21.6, KZ)], LT, (0, -1, 0)) if False else None
A.prism("sillares", 1.5, 1.5, 22.0, 25.2, ST, 10, KX - 1.0, KZ + 1.6)
for y in (4, 10, 16):
    with A.at(180, KX, KZ):
        K.slit(0, y, KR + 0.02, h=1.6)
    with A.at(-90, KX, KZ):
        K.lights((0,), y, 0.9, 1.8, LT, 0.5, 0.15, w0=KR, glass=K.DARK)
Z0_, Z1_ = KZ + KR - 0.3, CZ - R + 0.4                        # the bridge, on a pointed arch
with A.side((KX + 1.3, Z1_), (KX + 1.3, Z0_)):
    L = Z1_ - Z0_
    q = A.op(0, L - 2.4, BOT, 5.6, 4.4)
    for w, back in ((0, False), (2.6, True)):
        with A.at(0, 0, 0) if not back else A.at(180, 0, -2.6):
            A.wall("sillares", -L / 2, L / 2, BOT, TOP + 1.4, ST, 0, [q])
            A.band(M, q, 0.3, LT, 0.08)
    A.add(M, [(-L / 2, TOP + 1.4, 0), (L / 2, TOP + 1.4, 0), (L / 2, TOP + 1.4, -2.6), (-L / 2, TOP + 1.4, -2.6)], TE, (0, 1, 0))
    A.recess(M, q, 2.6, LT, ST, pane=False, pmat=M)
# ── The moat, its scarp and the terrace round it ──────────────────────────────
MO = [(-12.0, 30.3), (-21.1, 24.3), (-27.0, 15.2), (-33.5, 7.2), (-35.2, 1.0), (-33.6, -4.5), (-28.8, -9.6), (-25.1, -16.5), (-20.0, -22.6), (-11.5, -28.0), (-11.9, -36.0), (-8.6, -44.0), (-3.6, -47.6), (5.7, -47.8), (11.0, -44.2), (13.8, -36.6), (12.5, -28.4), (20.5, -23.0), (27.8, -16.5), (32.6, -9.0),
      (37.1, -4.2), (37.4, 4.5), (32.0, 10.0), (29.6, 15.2), (24.1, 22.4), (14.0, 30.0), (11.5, 35.6), (6.8, 39.0), (0.4, 40.0), (-6.0, 37.6)]
EX = [(-9, -61), (5, -62), (13, -54), (18, -44), (19, -34), (29, -30), (38, -18), (44, -6), (45, 8), (39, 20), (33, 30), (20, 38), (15, 46), (9, 54), (0, 56), (-7, 53), (-12, 46), (-22, 39), (-33, 28), (-37, 18), (-53, 18), (-55, 3), (-50, -9), (-36, -17), (-31, -30), (-22, -46), (-15, -56)]
LV = -0.9
for a, b, L in A.sides(MO):
    with A.side(a, b) if A.grow(MO, 1.0)[0][1] < MO[0][1] else A.side(b, a):
        A.rect("sillares", -L / 2, L / 2, BOT, LV, ST * 0.96)
A.deck("grava", MO, BOT + 0.1, np.array((0.66, 0.60, 0.48)))
A.deck("losas", EX, LV, np.array((0.77, 0.71, 0.60)), holes=[MO])
K.curtain(EX + EX[:1], [LV + 0.9] * (len(EX) + 1), th=0.6, c=ST, mat="mamposteria", merl=None, inner=True, slits=0, walk=0.9)
# the bridge over the moat to the gate
with A.at(-32, CX, CZ):
    A.bx("sillares", -1.6, 1.6, LV - 0.8, LV + 0.05, R - 0.5, R + 12.5, ST, "xXyY")
    for w in (R + 4.5, R + 8.5):
        A.bx("sillares", -1.5, 1.5, BOT, LV - 0.8, w - 0.6, w + 0.6, ST, "xXzZ")
    for s in (-1, 1):
        A.bx("sillares", s * 1.6 - 0.2, s * 1.6 + 0.2, LV, LV + 0.95, R, R + 12.5, LT, "xXzZY")
    K.door(0, 2.4, 3.4, LT, y=LV + 0.05, frame=0.5, out=R + 0.05, kind="round")
A.save(Q, footprint=A.grow(EX, 1.2))
