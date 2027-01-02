"""
Basílica de San Isidoro (Q383659), León — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The Romanesque church over the Pantheon of the Kings of León, consecrated in 1149: nave and aisles, transept with its great doors (del Cordero and
del Perdón), the late Gothic chancel, the apse, the cloister behind and the Torre del Gallo riding on the Roman wall.

Plan: OpenStreetMap relation 372100 and ways 679784520, 47122576, 706230541. Heights: IGN lidar. Axes: the side to the square faces +Z (161.1°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q383659"
K.meta(Q, "Basílica de San Isidoro de León", 42.6006333, -5.5707462, 161.1, "https://www.openstreetmap.org/way/679784520", [("Petrus Deustamben", 1149), ("Juan de Badajoz", 1522)], 1149,
       [("OpenStreetMap relation 372100 and building parts (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/relation/372100"),
        ("Colegiata de San Isidoro (León) — Wikipedia (es)", "https://es.wikipedia.org/wiki/Colegiata_de_San_Isidoro_(León)")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the height of the bell tower, taken from photographs because the lidar leaves it out.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, TI, SL = np.array((0.77, 0.66, 0.50)), np.array((0.85, 0.76, 0.61)), np.array((0.66, 0.46, 0.36)), np.array((0.36, 0.38, 0.42))
M = "sillares"


def roman(L, n, y0, y1, sill, w=0.9, h=2.4, but=0.9):
    """A Romanesque wall: round windows between buttresses under a corbel table."""
    b = L / n
    al = [A.op(round(-L / 2 + b * (i + 0.5), 4), w, sill, sill + h, w / 2) for i in range(n)]
    A.wall(M, -L / 2, L / 2, y0, y1, ST, 0, al)
    for o in al:
        A.recess(M, o, 0.5, LT, K.GLASS, pmat="glass")
        A.band("arenisca", (o[0], o[1] + 0.5, o[2], o[3] + 0.25, o[4] + 0.25), 0.3, LT, 0.12)
        for s in (-1, 1):
            A.column("arenisca", o[0] + s * (w / 2 + 0.2), 0.12, o[2], o[3] - w / 2, 0.11, LT, "corinthian", 6)
    for i in range(n + 1):
        if but:
            A.buttress(M, -L / 2 + b * i, 0.5, [(but, y0, y1 - 0.9)], ST)
    A.cornice("arenisca", -L / 2, L / 2, y1 - 0.4, 0.4, 0.4, LT)
    for u in np.arange(-L / 2 + 0.5, L / 2, 1.1):
        A.bx("arenisca", u - 0.12, u + 0.12, y1 - 0.75, y1 - 0.4, 0, 0.28, LT, "xXZy")


# ── Nave and aisles ───────────────────────────────────────────────────────────
with A.side((-28.4, -10.6), (8.3, -10.6)):
    roman(36.7, 6, 7.5, 16.4, 12.2, 1.2, 2.6)
with A.side((8.3, -19.9), (-28.4, -19.9)):
    roman(36.7, 6, 7.5, 16.4, 12.2, 1.2, 2.6)
K.gable_roof(-28.4, 9.0, -19.9, -10.6, 16.4, 2.4, TI, "teja", "x", 0.4, ends=ST)
with A.side((-28.4, -6.1), (-3.4, -6.1)):
    roman(25.0, 5, -1, 8.6, 4.6, 0.9, 2.0)
A.up("teja", [(-28.4, 8.6, -5.8), (-3.4, 8.6, -5.8), (-3.4, 10.4, -10.6), (-28.4, 10.4, -10.6)], TI)
with A.side((-3.4, -23.9), (-28.4, -23.9)):
    roman(25.0, 5, -1, 8.6, 4.6, 0.9, 2.0)
A.up("teja", [(-28.4, 10.4, -19.9), (-3.4, 10.4, -19.9), (-3.4, 8.6, -24.2), (-28.4, 8.6, -24.2)], TI)
with A.side((-28.4, -23.9), (-28.4, -6.1)):
    A.wall(M, -8.9, 8.9, -1, 8.6, ST)
    A.rect(M, -4.0, 5.3, 8.6, 16.4, ST)
# ── Transept and its door of Pardon ───────────────────────────────────────────
K.gable_roof(-3.4, 6.2, -29.0, -10.6, 13.0, 2.4, TI, "teja", "z", 0.3, ends=ST)
K.gable_roof(-3.4, 6.2, -10.6, -0.1, 13.0, 2.4, TI, "teja", "z", 0.3, ends=ST)
for x, s in ((6.2, 1), (-3.4, -1)):
    for za, zb in ((-0.1, -10.6), (-19.9, -29.0)):
        with A.side((x, za), (x, zb)) if s > 0 else A.side((x, zb), (x, za)):
            roman(abs(za - zb), 1, -1, 13.0, 8.6, 1.0, 2.2, but=0)


def portal(u, w, h, n=3):
    o = A.op(u, w, 0.1, h, w / 2)
    A.flat("madera", A.shape(A.op(u, w, 0.1, h - w / 2, 0)), K.WOOD, 0.05)
    A.flat("arenisca", [(u + w / 2 * np.cos(t), h - w / 2 + w / 2 * np.sin(t)) for t in np.linspace(0, np.pi, 9)], LT * 1.03, 0.07)
    for k in range(n):
        g = 0.55 * k
        A.band("dovelas", (u, w + 2 * g, 0.1, h + g, w / 2 + g), 0.5, LT * (1 - 0.05 * (k % 2)), 0.25 + 0.2 * k, foot=True)
        for s in (-1, 1):
            A.column("arenisca", u + s * (w / 2 + 0.28 + g), 0.42 + 0.2 * k, 0.1, h - w / 2, 0.15, LT, "corinthian", 6)


with A.side((-3.4, -0.1), (6.2, -0.1)):
    roman(9.6, 1, -1, 13.0, 9.6, 1.0, 1.8, but=0)
    portal(0, 2.4, 5.0)
    A.bx("arenisca", -4.8, 4.8, 7.0, 7.4, 0, 0.5, LT, "ZYy")
    for u in (-2.4, 0, 2.4):
        o = A.op(u, 1.5, 7.9, 10.6, 0.75)
        A.band("arenisca", o, 0.25, LT, 0.25, foot=True)
        if u:
            A.flat("stone", A.shape(A.op(u, 1.0, 8.0, 10.1, 0.5)), K.DARK * 1.6, 0.06)
    for u in (-2.6, 2.6):
        A.person("arenisca", u, 4.6, 0.35, 1.8, LT * 1.03)
    for u in (-4.5, 4.5):
        A.buttress(M, u, 0.55, [(0.9, -1, 11.5)], ST)
# ── The door of the Lamb, with its Renaissance crest and Saint Isidore on horseback
with A.at(0, -13.5, -5.1):
    A.wall(M, -4.4, 4.4, -1, 11.0, LT * 0.98)
    portal(0, 2.9, 5.4)
    A.cornice("arenisca", -4.5, 4.5, 7.0, 0.5, 0.6, LT)
    for u in (-3.7, 3.7):
        A.person("arenisca", u, 4.2, 0.4, 1.9, LT * 1.03)
    for u in np.linspace(-3.6, 3.6, 9):
        A.person("arenisca", u, 5.9 if abs(u) > 2.4 else 6.1, 0.2, 0.9, LT * 1.04)
    for u in (-4.0, 4.0):
        A.column("arenisca", u, 0.35, 7.5, 10.4, 0.22, LT, "corinthian", 8)
        A.pinnacle("arenisca", u, -0.2, 11.0, 0.35, 2.6, LT, gab=False)
    A.relief("arenisca", -2.2, 2.2, 7.9, 10.2, 0.05, LT, [], d=0.1) if False else A.rect("arenisca", -2.4, 2.4, 7.9, 10.2, LT * 1.05, 0.1)
    A.cornice("arenisca", -4.5, 4.5, 10.4, 0.6, 0.7, LT)
    A.slab("arenisca", [(-2.6, 11.0), (2.6, 11.0), (2.0, 12.6), (0, 13.4), (-2.0, 12.6)], -0.8, 0.1, LT)
    A.horse("arenisca", 0, 13.3, -0.3, 1.9, LT * 1.04, ang=90)
    A.person("arenisca", 0.0, 14.3, -0.3, 1.8, LT * 1.04)
for s in (-1, 1):
    with A.at(90 * s, -13.5 + 4.4 * s, -5.6):
        A.rect(M, -0.5, 0.5, -1, 11.0, LT)
A.up("teja", [(-17.9, 11.0, -5.1), (-9.1, 11.0, -5.1), (-9.1, 11.0, -7.0), (-17.9, 11.0, -7.0)], TI)
with A.at(180, -13.5, -7.0):
    A.rect(M, -4.4, 4.4, 8, 11.0, ST)
# ── The Gothic chancel ────────────────────────────────────────────────────────
CH = [(8.4, -21.6), (22.6, -21.6), (22.6, -9.3), (8.4, -9.3)]
for i, (a, b, L) in enumerate(A.sides(CH)):
    with A.side(a, b):
        K.gothic_side(L, 2 if L > 13 else 1, -1, 19.0, ST, (0.24, 0.27, 0.34), sill=11.0, head=17.2, ww=0.26 if L > 13 else 0.3, but=(1.5, 1.2), lights=2, mat="sillares", pin=2.4)
        A.balustrade("arenisca", -L / 2, L / 2, 19.0, 1.1, LT, 0.1, step=1.3)
K.hip_roof(CH, 19.0, 2.4, TI, "teja", 0.0)
for zc, r in ((-3.2 - 1.5, 3.6), (-26.0, 2.6)):               # the small Romanesque apses at the sides of it
    t = np.linspace(-np.pi / 2, np.pi / 2, 9)
    P = [(6.2 + r * np.cos(k), zc + r * np.sin(k)) for k in t][::-1]
    for a, b in zip(P, P[1:]):
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        with A.side(a, b):
            A.wall(M, -L / 2, L / 2, -1, 8.0, ST)
            A.cornice("arenisca", -L / 2, L / 2, 7.6, 0.4, 0.35, LT)
    A.fan("teja", P, 8.0, (6.2, 9.8, zc), TI)
# ── Cloister, library and houses of the canons ────────────────────────────────
W2 = [K.row(2.6, 1.1, 1.8, 3.6), K.row(7.6, 1.1, 1.9, 3.6)]
kw = dict(c=ST * 1.03, mat="mamposteria", tc=LT, rcol=TI, quoin=False)
K.block([(-46.6, -58.8), (-10.0, -58.8), (-10.0, -29.5), (-3.4, -29.5), (7.2, -29.4), (7.2, -66.0), (-46.6, -66.0)][::-1], 12.5, W2, roof=0, holes=[], **kw) if False else None
K.block(K.rc(-47.0, -31.6, -60.0, -29.5), 13.6, W2, roof=3.0, **kw)
K.block(K.rc(-10.2, 7.2, -60.0, -29.3), 12.6, W2, roof=3.2, **kw)
K.block(K.rc(-31.6, -10.2, -30.0, -24.4), 6.4, [], roof=1.0, **kw)
K.block(K.rc(-31.6, -10.2, -65.0, -58.8), 12.6, W2, roof=2.0, **kw)
K.block(K.rc(-50.0, -28.4, -29.5, -14.0), 13.8, W2, roof=3.0, **kw)
A.deck("losas", K.rc(-31.6, -10.2, -58.8, -30.0), 0.4, K.PAVE)
with A.side((-10.2, -30.0), (-31.6, -30.0)):
    pass
for a, b in (((-31.6, -58.8), (-31.6, -30.0)), ((-10.2, -30.0), (-10.2, -58.8)), ((-10.2, -58.8), (-31.6, -58.8)), ((-31.6, -30.0), (-10.2, -30.0))):
    with A.side(b, a) if False else A.side(a, b):
        pass
K.block(K.rc(7.2, 26.4, -40.2, -31.0), 7.5, [K.row(2.4, 1.0, 1.6, 4)], roof=2.4, **kw)
K.block(K.rc(-48.2, -36.4, -13.9, 5.6), 11.4, [K.row(2.4, 1.1, 1.8, 3.2), K.row(7.2, 1.1, 2.0, 3.2)], roof=2.0, **kw)
L2 = K.rc(-36.3, -26.4, -13.9, 4.2)                           # the library and its Renaissance front
K.block(L2, 17.4, [K.row(4.0, 1.3, 3.0, 5.6, "round"), K.row(11.0, 1.3, 2.8, 5.6)], ST, M, LT, roof=2.4, rcol=TI, bands=(8.6,), corn=0.8)
for p in L2[1:]:
    A.pinnacle("arenisca", p[0], p[1], 17.4, 0.35, 2.4, LT, gab=False)
# ── The Tower of the Cock ─────────────────────────────────────────────────────
TW = K.rc(-56.2, -46.0, -21.7, -11.3)
for a, b, L in A.sides(TW):
    with A.side(a, b):
        o = [A.op(u, 1.3, y, y + 3.2, 0.65) for y in (17.2, 22.4) for u in (-2.1, 2.1)]
        A.wall(M, -L / 2, L / 2, -5, 16.4, ST)
        A.wall(M, -L / 2, L / 2, 16.4, 21.6, ST, 0, o[:2])
        A.wall(M, -L / 2, L / 2, 21.6, 27.2, ST, 0, o[2:])
        for q in o:
            A.recess(M, q, 0.8, LT, K.DARK, pmat="stone")
            A.band("dovelas", (q[0], q[1] + 0.6, q[2], q[3] + 0.3, 0.95), 0.4, LT, 0.15)
            for s in (-1, 1):
                A.column("arenisca", q[0] + s * 0.95, 0.15, q[2], q[3] - 0.65, 0.15, LT, "corinthian", 6)
        for y in (11.0, 16.2, 21.4):
            A.cornice("arenisca", -L / 2, L / 2, y, 0.35, 0.35, LT)
        A.cornice("arenisca", -L / 2, L / 2, 26.8, 0.4, 0.5, LT)
        for s in (-1, 0, 1):
            A.buttress(M, s * (L / 2 - 0.6), 0.6, [(0.6, -5, 26.6)], ST)
K.hip_roof(TW, 27.2, 7.5, SL, "slate", 0.5)
CX, CZ = -51.1, -16.5
A.ball("gilt", CX, 35.0, CZ, 0.35, (0.75, 0.6, 0.25))
A.limb("hierro", (CX, 34.5, CZ), (CX, 36.6, CZ), 0.05, 0.05, K.IRON)
with A.at(30, CX, CZ):                                        # the gilt cock that gives its name
    A.slab("gilt", [(-0.7, 36.6), (0.5, 36.5), (0.75, 37.3), (0.95, 37.5), (0.65, 37.75), (0.35, 37.3), (-0.3, 37.2), (-0.9, 37.7)], -0.1, 0.1, (0.78, 0.62, 0.25))
A.save(Q, footprint=[(-47.5, -66), (7.8, -66), (7.8, -41), (27, -41), (27, -30), (24.5, -24), (24.5, -8), (10.5, -4), (7.5, 2), (-5, 1.5), (-9, -3.5), (-18, -3.5), (-25.5, -5), (-25.5, 6), (-49, 6.5), (-49, -10), (-57, -10.5), (-57, -22.5), (-50.5, -23)])
