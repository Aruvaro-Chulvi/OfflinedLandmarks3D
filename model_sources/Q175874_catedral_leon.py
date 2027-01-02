"""
Catedral de León, Santa María de Regla (Q175874) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Pulchra Leonina, built from 1253 to 1301 on the model of Reims and Saint-Denis: almost all its walls are stained glass between slender
buttresses. What is modelled: nave, transept and choir with their double row of flying buttresses, the ring of chapels, the west front with
its porch and rose, the two towers set apart from the nave.

Plan: OpenStreetMap way 46344508 and its parts. Heights: IGN lidar; towers 65 and 68 m. Axes: the west front faces +Z (252.8°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q175874"
K.meta(Q, "Catedral de León", 42.5994867, -5.5665668, 252.8, "https://www.openstreetmap.org/way/46344508 (the crossing)", [("Enrique de Burgos", 1277), ("Juan de Madrazo", 1880)], 1301,
       [("OpenStreetMap way 46344508 and its building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/46344508"),
        ("Catedral de León — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_de_León")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the smaller ornament of the porches, drawn simpler.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT = np.array((0.79, 0.70, 0.55)), np.array((0.86, 0.79, 0.66))
TI, GL = np.array((0.70, 0.50, 0.38)), np.array((0.20, 0.24, 0.36))
M = "arenisca"
EA, AI = 30.6, 13.6


def pier(u, w0, w1, y0, y1, pin=True):
    """A free buttress of the aisles and the flyers that leave it."""
    A.bx("sillares", u - 0.55, u + 0.55, y0, y1, w0, w1, ST, "xXzZY")
    if pin:
        A.pinnacle(M, u, (w0 + w1) / 2, y1, 0.55, 5.2, LT)


def side(z0, z1, n, s, double=False, first=True, last=True):
    """Aisle, clerestory and flyers along one side of nave or choir; s = ±1 the side."""
    with A.side((6.8 * s, z1), (6.8 * s, z0)) if s > 0 else A.side((6.8 * s, z0), (6.8 * s, z1)):
        L, b = z1 - z0, (z1 - z0) / n
        K.gothic_side(L, n, AI, EA, ST, GL, sill=AI + 3.6, head=EA - 1.1, ww=0.74, but=(0.7, 0.9), lights=4, corn=True)
        A.balustrade(M, -L / 2, L / 2, EA, 1.1, LT, 0.15, step=1.3)
        out = 13.4 if double else 6.4
        for i in range(n + 1):
            u = -L / 2 + b * i
            if (i == 0 and not first) or (i == n and not last):
                continue
            pier(u, 6.0, 7.6, 1.0, 22.5)
            for y in (20.0, 26.6):
                A.flyer(M, u, (6.3, y - 2.6), (0.5, y), 0.32, ST, th=0.8, sag=0.5, n=4)
            if double:
                pier(u, 12.6, 14.4, -1.0, 20.0)
                A.flyer(M, u, (12.8, 15.4), (7.4, 18.0), 0.32, ST, th=0.8, sag=0.5, n=4)
            A.pinnacle(M, u, 0.5, EA, 0.35, 3.4, LT)
    x = (6.8 + out) * s
    with A.side((x, z1), (x, z0)) if s > 0 else A.side((x, z0), (x, z1)):
        K.gothic_side(z1 - z0, n, -5, AI, ST, GL, sill=4.2, head=AI - 1.8, ww=0.6, but=(1.3, 1.1), lights=3)
        A.balustrade(M, -(z1 - z0) / 2, (z1 - z0) / 2, AI, 1.0, LT, 0.15, step=1.3)
    P = sorted((6.8 * s, x))
    A.up("lead", [(P[0], AI + (1.6 if s > 0 else 0), z0), (P[1], AI + (0 if s > 0 else 1.6), z0), (P[1], AI + (0 if s > 0 else 1.6), z1), (P[0], AI + (1.6 if s > 0 else 0), z1)], (0.60, 0.54, 0.46))


for s in (1, -1):
    side(6.8, 44.0, 6, s, first=True, last=True)
    side(-26.4, -6.8, 3, s, double=True, last=True)
K.gable_roof(-6.8, 6.8, -26.4, 45.0, EA, 3.4, TI, "teja", "z", 0.1, ends=ST)
K.gable_roof(-21.0, 21.0, -6.8, 6.8, EA, 3.4, TI, "teja", "x", -0.2, ends=ST)

# ── The choir: seven sides of light and the ring of chapels ───────────────────
T = np.linspace(0, np.pi, 8)
for r, y0, y1, sill, head, ww, zc in ((6.8, AI, EA, AI + 3.6, EA - 1.1, 0.74, -26.4), ):
    P = [(r * np.cos(t), zc - r * 0.86 * np.sin(t)) for t in T]
    for a, b in zip(P, P[1:]):
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        with A.side(a, b):
            K.gothic_side(L, 1, y0, y1, ST, GL, sill=sill, head=head, ww=ww, but=None, lights=2)
            A.balustrade(M, -L / 2, L / 2, EA, 1.1, LT, 0.15, step=1.3)
    A.fan("teja", [(x * 1.03, z) for x, z in P], EA, (0, EA + 3.4, -26.4), TI)
    for t in T[1:-1]:
        with A.at(90 + np.degrees(t), 0, zc):
            A.pinnacle(M, 0, 6.9, EA, 0.35, 3.4, LT)
            pier(0, 12.4, 14.0, 0, 21.5)
            for y in (20.0, 26.6):
                A.flyer(M, 0, (12.6, y - 3.4), (6.6, y), 0.32, ST, th=0.8, sag=0.5, n=4)
C5 = np.linspace(0.08, np.pi - 0.08, 6)
for a0, a1 in zip(C5, C5[1:]):
    am, R1, R2 = (a0 + a1) / 2, 11.6, 16.3
    p = lambda r, t: (r * np.cos(t) * 1.06, -26.0 - r * np.sin(t))
    d = (a1 - a0) / 2
    G = [p(R1 + 0.6, a0), p(R2 - 1.0, am - d * 0.74), p(R2 + 0.5, am - d * 0.3), p(R2 + 0.5, am + d * 0.3), p(R2 - 1.0, am + d * 0.74), p(R1 + 0.6, a1)]
    for i, (a, b) in enumerate(zip(G, G[1:])):
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        with A.side(a, b):
            if 0 < i < 4:
                K.gothic_side(L, 1, -6, 13.2, ST, GL, sill=3.6, head=11.6, ww=0.62, but=None, lights=2)
            else:
                A.wall("sillares", -L / 2, L / 2, -6, 13.2, ST)
            if i:
                A.buttress("sillares", -L / 2, 0.5, [(1.1, -6, 9), (0.7, 9, 13.0)], ST)
    A.fan("teja", G, 13.3, (*[p(7.0, am)[0]], 16.4, p(7.0, am)[1]), TI)
    A.fan("teja", [G[-1], p(7.0, a1 * 0.999)], 13.3, (p(7.0, am)[0], 16.4, p(7.0, am)[1]), TI)
    A.fan("teja", [p(7.0, a0), G[0]], 13.3, (p(7.0, am)[0], 16.4, p(7.0, am)[1]), TI)

# ── The transept fronts ───────────────────────────────────────────────────────
for s in (1, -1):
    for z, a in ((6.8, 0), (-6.8, 180)):
        with A.at(a, 14.0 * s, z):
            K.gothic_side(13.6, 2, -2, EA, ST, GL, sill=17.2, head=EA - 1.1, ww=0.7, but=None, lights=4)
            A.balustrade(M, -6.8, 6.8, EA, 1.1, LT, 0.1, step=1.3)
    with A.at(90 * s, 21.0 * s, 0):
        K.facade(13.6, -3, 16.0, [], ST, "sillares", LT)
        A.rect("sillares", -6.8, 6.8, 16.0, EA, ST)
        A.rose(M, 0, 23.4, 4.9, LT, GL * 1.3, 0.1, petals=12, seg=24)
        A.grid(M, -5.4, 5.4, 13.2, 17.0, 1, 9, LT, 0.3, 0.05, glass=GL) if False else None
        for u in np.linspace(-4.8, 4.8, 9):
            o = A.op(u, 0.8, 13.0, 17.0, 0.7)
            A.flat("glass", A.shape(o), GL, 0.05)
            A.band(M, o, 0.18, LT, 0.15, foot=True)
        for u in (-4.5, 0, 4.5):                              # the triple porch of the transept
            o = A.op(u, 3.4 if u == 0 else 2.6, -0.4, 7.4 if u == 0 else 6.2, 2.6)
            A.recess(M, o, 0.0, ST, K.DARK, 2.6, pane=False) if False else None
            A.flat("madera", A.shape(o), K.WOOD, 0.08)
            for k, e in ((0.35, 0.9), (0.85, 1.4), (1.35, 1.9)):
                A.band(M, (o[0], o[1] + 2 * k - 0.7, o[2], o[3] + k - 0.35, o[4] + k - 0.35), 0.45, LT * (1.02 - 0.05 * k), e, foot=True)
        A.cornice(M, -6.8, 6.8, 10.8, 0.6, 1.0, LT)
        A.slab("sillares", [(-6.8, EA), (6.8, EA), (0, EA + 7.5)], -0.5, 0.35, ST)
        for u in (-7.0, 7.0):
            A.bx("sillares", u - 1.1, u + 1.1, -3, EA + 1.5, -1.0, 1.2, ST, "xXzZY")
            A.spire("sillares", u, 0.1, EA + 1.5, 1.3, 8.0, LT, 8)
        A.person(M, 0, EA + 7.4, 0, 2.0, LT)

# ── The west front between the towers ─────────────────────────────────────────
with A.at(0, 0, 45.6):
    A.wall("sillares", -6.9, 6.9, 11.0, 35.0, ST)
    A.rose(M, 0, 24.6, 4.8, LT, GL * 1.3, 0.1, petals=12, seg=28)
    for u in np.linspace(-4.6, 4.6, 5):
        o = A.op(u, 1.7, 12.8, 18.0, 1.4)
        A.flat("glass", A.shape(o), GL, 0.05)
        A.band(M, o, 0.25, LT, 0.15, foot=True)
    A.balustrade(M, -6.9, 6.9, 30.6, 1.2, LT, 0.5)
    A.slab("sillares", [(-6.0, 31), (6.0, 31), (5.2, 34.5), (0, 41.5), (-5.2, 34.5)], -0.6, 0.4, LT)
    A.rose(M, 0, 35.0, 1.7, LT, GL, 0.45, petals=8, seg=16)
    A.person(M, 0, 41.3, 0, 2.2, LT)
    for u in (-7.2, 7.2):                                     # the two slender turrets
        A.prism("sillares", 1.35, 1.35, 11, 34.0, ST, 8, u, -0.2)
        for y in (30.8, 33.6):
            A.prism(M, 1.6, 1.6, y, y + 0.35, LT, 8, u, -0.2)
        A.spire("sillares", u, -0.2, 34.0, 1.5, 10.0, LT, 8)
# flying bridges across the gap between towers and nave
for s in (1, -1):
    for z in (39.5, 45.2):
        with A.at(0, 0, z):
            pass
        for y in (20.5, 27.0):
            P = [(6.8 * s, y + 1.2), (13.2 * s, y - 1.2), (13.2 * s, y - 2.2), (10.0 * s, y - 0.6), (6.8 * s, y - 0.4)]
            with A.at(0, 0, z):
                A.slab("sillares", P if s < 0 else P[::-1], -0.4, 0.4, ST)
# ── The porch with its three doors and five pointed arches ────────────────────
ZP = 51.6
OP = [A.op(0, 5.4, -0.5, 9.6, 4.0), A.op(-7.2, 4.4, -0.5, 8.6, 3.4), A.op(7.2, 4.4, -0.5, 8.6, 3.4), A.op(-3.85, 0.95, 1.0, 8.4, 1.0), A.op(3.85, 0.95, 1.0, 8.4, 1.0)]
with A.at(0, 0, ZP):
    o3 = sorted(OP, key=lambda o: o[0])
    A.wall(M, -11.4, 11.4, -1.5, 11.4, LT, 0, o3)
    for o in o3:
        A.recess(M, o, 1.0, LT, K.DARK, 0, pane=False)
        A.band(M, o, 0.35, LT * 1.04, 0.15, foot=True)
    A.cornice(M, -11.6, 11.6, 10.9, 0.5, 0.5, LT)
    A.balustrade(M, -11.4, 11.4, 11.4, 1.1, LT, 0.1)
    for u in (-11.0, -3.85, 3.85, 11.0):
        A.pinnacle(M, u, -0.4, 11.4, 0.5, 4.2, LT)
    for u in (-4.9, -2.9, 2.9, 4.9, -9.9, 9.9):
        A.person(M, u, 2.6, 0.4, 1.9, LT * 1.03)
A.deck("losas", K.rc(-11.4, 11.4, 45.6, ZP), 11.3, K.PAVE)
A.deck("losas", K.rc(-11.4, 11.4, 45.6, ZP + 1.5), 0.25, K.PAVE)
for s in (1, -1):
    with A.at(90 * s, 11.4 * s, 49.9):
        A.rect(M, -1.7, 1.7, -1.5, 11.4, LT)
with A.at(0, 0, 48.6):                                        # the doors inside, with their sculpted jambs
    for u, w, h in ((0, 3.6, 7.6), (-7.2, 2.9, 6.6), (7.2, 2.9, 6.6)):
        o = A.op(u, w, -0.2, h, 2.7)
        A.wall(M, u - 3.5, u + 3.5, -1, 11.2, LT * 0.92, 0, [])
        A.flat("madera", A.shape(A.op(u, w, -0.2, 4.0, 0)), K.WOOD * 0.9, 0.06)
        A.flat(M, [(u - w / 2, 4.1), (u + w / 2, 4.1), (u + w / 2, 5.0), (u + w * 0.3, h - 0.9), (u, h), (u - w * 0.3, h - 0.9), (u - w / 2, 5.0)], LT * 1.04, 0.08)
        for k, e in ((0.0, 0.5), (0.5, 0.9)):
            A.band(M, (u, w + 2 * k, -0.2, h + k, 2.7 + k), 0.4, LT * (1 - 0.06 * k), e, foot=True)


# ── The towers ────────────────────────────────────────────────────────────────
def tower(x0, x1, z0, z1, top, tall, lace):
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    R = K.rc(x0, x1, z0, z1)
    for a, b, L in A.sides(R):
        with A.side(a, b):
            o1 = A.op(0, 2.0, 24.6, 30.2, 1.6)
            o2 = A.op(0, 3.6, 34.2, 41.2, 2.6)
            A.wall("sillares", -L / 2, L / 2, -2, top, ST, 0, [o1] if False else [o2])
            A.flat("stone", A.shape(o1), K.DARK, 0.04)
            A.band(M, o1, 0.35, LT, 0.15, foot=True)
            A.window(M, o2, 0.8, LT, K.DARK, lights=2, t=0.25, tmat=M)
            A.band(M, o2, 0.35, LT, 0.15, foot=True)
            o3 = A.op(0, 1.1, 14.0, 17.0, 0.9)
            A.flat("stone", A.shape(o3), K.DARK, 0.04)
            for y in (11.4, 22.0, 32.4):
                A.cornice(M, -L / 2, L / 2, y, 0.5, 0.45, LT)
            A.cornice(M, -L / 2 - 0.2, L / 2 + 0.2, top - 0.6, 0.6, 0.7, LT)
            A.balustrade(M, -L / 2, L / 2, top, 1.3, LT, 0.3)
            for s in (-1, 1):
                A.buttress("sillares", s * (L / 2 - 0.7), 0.75, [(1.5, -2, 21.5), (1.1, 21.5, 32.0), (0.7, 32.0, top - 1.5)], ST)
    A.deck("losas", R, top, K.PAVE)
    for px, pz in R:
        q = (cx + (px - cx) * 0.9, cz + (pz - cz) * 0.9)
        A.prism(M, 0.95, 0.95, top, top + 2.6, LT, 8, *q)
        A.spire(M, q[0], q[1], top + 2.6, 1.05, 4.8, LT, 8)
    O, r, y0 = K.octagon(cx, cz, 3.25), 3.25, top
    if lace:                                                  # the clock tower: an openwork spire
        for a, b, L in A.sides(O):
            with A.side(a, b):
                o = A.op(0, 1.5, y0 + 1.6, y0 + 6.6, 1.2)
                A.wall(M, -L / 2, L / 2, y0, y0 + 7.8, LT, 0, [o])
                A.recess(M, o, 0.5, LT, K.DARK, pmat="stone")
                A.slab(M, [(-L / 2, y0 + 7.8), (L / 2, y0 + 7.8), (0, y0 + 10.4)], -0.1, 0.25, LT)
                A.pinnacle(M, -L / 2, 0.1, y0 + 7.0, 0.28, 3.6, LT)
        y1 = y0 + 7.8
    else:
        y1 = y0
        r = 3.9
    O = K.octagon(cx, cz, r)
    for a, b, L in A.sides(O):
        m = np.array([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
        n = (m - (cx, cz)) / np.hypot(*(m - (cx, cz)))
        H = tall - y1
        pt = lambda t, s: ((1 - t) * (m[0] + (b[0] - a[0]) * s / 2) + t * cx, y1 + H * t, (1 - t) * (m[1] + (b[1] - a[1]) * s / 2) + t * cz)
        A.add(M, [pt(0, -1), pt(0, 1), pt(1, 0)], LT * 0.98, (n[0], 0.15, n[1]))
        for t in np.arange(0.08, 0.72, 0.13 if lace else 0.22):   # the openings of the lace
            e = 0.055
            q = [pt(t, 0), pt(t + 0.045, 0.42), pt(t + 0.09, 0), pt(t + 0.045, -0.42)]
            if not lace:
                q = [pt(t, -0.18), pt(t, 0.18), pt(t + 0.07, 0.12), pt(t + 0.07, -0.12)]
            A.add("stone", [(x + n[0] * e, y, z + n[1] * e) for x, y, z in q], K.DARK * (1.6 if lace else 1), (n[0], 0.15, n[1]))
        for t in np.arange(0.12, 0.95, 0.12):                 # crockets on the edges
            p = pt(t, 1)
            A.ball(M, p[0], p[1], p[2], 0.17, LT, 4)
    A.ball("gilt", cx, tall, cz, 0.3, (0.72, 0.58, 0.26), 6)
    K.cross(cx, cz, tall, 1.8)


tower(-23.6, -14.4, 39.0, 49.0, 43.6, 64.0, False)
tower(13.2, 21.4, 38.6, 49.0, 45.0, 67.0, True)
# sacristy and oratory by the apse
K.block([(11.8, -35.5), (15.3, -31.0), (26.4, -28.8), (26.9, -47.8), (9.4, -47.6), (9.0, -40)], 11.6, [K.row(2.5, 1.0, 3.6, 4.4, "pt")], ST, "sillares", LT, roof=1.8, rcol=(0.52, 0.55, 0.58), rmat="lead", quoin=False)
for z, s in ((-26.0, 1), (6.9, 1)):
    pass
A.save(Q, footprint=[(-24.8, 50.6), (-11.5, 52.4), (11.5, 52.4), (22.8, 50.4), (22.6, 36.8), (15, 36), (15.2, 17), (22.6, 8.2), (22, -18), (26.8, -28.6), (27.2, -48), (9, -48), (6, -42), (0, -43.5), (-6, -43), (-15, -38.5), (-19.5, -28), (-22.2, -24), (-22.6, 8.2), (-16, 17), (-16, 37.4), (-25, 37.4)])
