"""
Catedral de Cádiz (Q650007) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The cathedral of the Indies, begun by Vicente Acero in 1722 and finished in 1838: the curved Baroque front between its two round-cornered
towers, the dome of golden tiles over the crossing and the ring of chapels that faces the ocean.

Plan: OpenStreetMap way 66648047 and its towers. Heights: IGN lidar. Axes: the front faces +Z (15°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q650007"
K.meta(Q, "Catedral de Cádiz", 36.5292749, -6.2951777, 15, "https://www.openstreetmap.org/way/66648047 (middle of the front)", [("Vicente Acero", 1739), ("Torcuato Cayón", 1783), ("Juan Daura", 1846)], 1838,
       [("OpenStreetMap ways 66648047, 1253014625 and 1253014626 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/66648047"),
        ("Catedral de Cádiz — Wikipedia (es)", "https://es.wikipedia.org/wiki/Catedral_de_Cádiz")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the ornament of the front, drawn simpler.", keep=True, ground_at=[0, 20])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, WH = np.array((0.80, 0.71, 0.56)), np.array((0.90, 0.87, 0.80))
GO, RF = np.array((0.80, 0.60, 0.27)), np.array((0.82, 0.74, 0.62))
M = "sillares"


def body(ring, y1, rows=(), c=ST, roof=0, **k):
    K.block(ring, y1, rows, c, M, WH, roof=roof, rcol=RF, rmat="losas", plinth=1.4, quoin=False, corn=0.7, **k)


W1 = [K.row(14.0, 2.2, 4.0, 8.0, "round", 0.4)]
# ── Chapels, nave, transept, sanctuary ────────────────────────────────────────
body([(-23.4, -26.5), (-23.9, 1.0), (23.9, 1.0), (24.5, -26.5)], 24.2, W1)
body([(-12.0, -27), (-12.0, 2.0), (15.0, 2.0), (15.0, -27)], 30.6, [])
body([(-29.1, -41.2), (-27.9, -27.1), (28.2, -27.5), (28.3, -36.0), (33.9, -42.0), (34.2, -48.0), (-23.2, -47)], 30.6, W1)
body([(-23.4, -66), (-23.2, -46.0), (34.4, -46), (34.8, -62.5), (29, -63.9)], 18.5, [K.row(8, 1.8, 3.0, 7.0, "round", 0.3)])
CX, CZ = 2.6, -58.0
T = np.linspace(-np.pi / 2, np.pi / 2, 9)
AP = [(CX + 26.4 * np.sin(t), CZ - 27.5 * np.cos(t)) for t in T][::-1]
body(AP[::-1] + [(CX + 26.4, -44), (CX - 26.4, -44)], 24.0, [K.row(13.5, 2.0, 3.6, 7.5, "round", 0.4)])
body(K.octagon(CX, CZ - 2, 10.4), 33.2, [K.row(27.6, 1.8, 3.2, 5.0, "round", 0.3)], y0=22)
K.hip_roof(K.octagon(CX, CZ - 2, 10.4), 33.9, 2.6, RF, "losas", 0.0)
for t in np.linspace(-1.3, 1.3, 7):                           # white vaults of the chapels and the buttresses between them
    A.lat("encalado", [(4.0, 24.2), (3.4, 25.2), (1.9, 26.2), (0, 26.6)], WH * 0.97, 12, CX + 18.6 * np.sin(t), CZ - 19.0 * np.cos(t))
    with A.at(180 - np.degrees(t + 0.21), CX + 10.6 * np.sin(t + 0.21), CZ - 2 - 10.6 * np.cos(t + 0.21)):
        A.slab(M, [(-0.1 + 0, 24.0), (13, 24.0), (13, 25.4), (0, 31.0)], -0.5, 0.5, ST) if False else None
for x, z in ((-16.5, -7), (-16.5, -19), (20, -7), (20, -19), (-18.5, -37), (23.5, -37)):
    A.lat("encalado", [(4.2, 24.4 if abs(z) < 25 else 30.9), (3.6, 25.4 if abs(z) < 25 else 31.9), (2.0, 26.4 if abs(z) < 25 else 32.9), (0, 26.9 if abs(z) < 25 else 33.3)], WH * 0.97, 14, x, z)
for z in (-6, -15, -23):
    A.lat("encalado", [(4.2, 30.9), (3.6, 31.9), (2.0, 32.8), (0, 33.1)], WH * 0.97, 14, 1.5, z)

# ── The dome ──────────────────────────────────────────────────────────────────
DX, DZ = 2.0, -38.5
for a, b, L in A.sides(K.octagon(DX, DZ, 10.6, n=16)):
    with A.side(a, b):
        o = A.op(0, 1.7, 32.0, 35.4, 0.85)
        A.wall(M, -L / 2, L / 2, 30, 37.2, WH, 0, [o])
        A.window("arenisca", o, 0.4, WH, K.GLASS, lights=1, t=0.12)
        A.bx("arenisca", -L / 2 - 0.35, -L / 2 + 0.35, 30.6, 36.5, 0, 0.35, WH * 1.03, "xXZ")
        A.cornice("arenisca", -L / 2 - 0.2, L / 2 + 0.2, 36.4, 0.9, 0.8, WH)
K.dome(DX, DZ, 37.3, 10.5, 9.8, GO, "tejas_vidriadas", 16, rib_c=WH, seg=32, lantern=3.2, lc=WH, fin=1.8)

# ── The towers ────────────────────────────────────────────────────────────────
for s, tx in ((-1, -25.0), (1, 24.8)):
    tz = 0.8
    K.block(K.octagon(tx, tz, 6.5), 22.5, [K.row(5.0, 1.6, 3.0, 9.0, "round", 0.35), K.row(13.5, 1.6, 3.0, 9.0, "round", 0.35)], ST, M, WH, roof=0, rcol=RF, rmat="losas", plinth=1.6, corn=0.9, bands=(11.6,))
    for r, y0, y1, w, h in ((5.3, 22.5, 35.0, 2.1, 7.0), (4.2, 35.0, 44.0, 1.7, 5.2)):
        for a, b, L in A.sides(K.octagon(tx, tz, r)):
            with A.side(a, b):
                o = A.op(0, w, y0 + 2.0, y0 + 2.0 + h, w / 2)
                A.wall(M, -L / 2, L / 2, y0, y1, WH, 0, [o])
                A.recess("arenisca", o, 0.7, WH, K.DARK, pmat="stone")
                A.column("arenisca", -L / 2, 0.15, y0 + 1.0, y1 - 1.3, 0.36, WH * 1.04, "corinthian", 8)
                A.cornice("arenisca", -L / 2 - 0.4, L / 2 + 0.4, y1 - 1.2, 1.2, 1.0, WH)
                A.balustrade("arenisca", -L / 2 - 0.3, L / 2 + 0.3, y1, 1.0, WH, 0.7, step=1.6)
        A.deck("losas", K.octagon(tx, tz, r + 1), y1, WH * 0.95)
        for p in K.octagon(tx, tz, r + 0.7):
            A.ball("arenisca", p[0], y1 + 1.5, p[1], 0.35, WH, 6)
    A.prism(M, 3.0, 3.0, 44.0, 46.5, WH, 16, tx, tz)
    A.lat("arenisca", [(3.3, 46.5), (3.1, 48.2), (2.2, 50.0), (1.0, 51.0), (0.6, 51.6), (0.6, 53.0), (0, 54.0)], WH * 0.97, 16, tx, tz)
    K.cross(tx, tz, 53.8, 1.8)

# ── The front: concave wings, the great niche and the pediment ────────────────
F = [(-18.4, 3.6), (-12.8, 3.0), (-9.0, 6.6), (9.0, 6.6), (12.8, 3.0), (18.4, 3.6)]
for i, (a, b) in enumerate(zip(F, F[1:])):
    L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    with A.side(a, b):
        big = A.op(0, 9.0, 0.6, 21.5, 4.5)
        al = [big] if i == 2 else []
        A.wall("marmol" if i == 2 else M, -L / 2, L / 2, -1, 25.0, ST if i != 2 else WH * 0.97, 0, al)
        if i == 2:
            A.recess("arenisca", big, 2.6, WH * 0.96, ST * 0.9, pmat=M)
            A.band("arenisca", big, 0.9, WH * 1.03, 0.25, foot=True)
            with A.at(0, 0, -2.55):
                K.door(0, 3.4, 6.2, WH, y=0.6)
                A.person("marmol", 0, 10.0, 0.5, 3.4, WH * 1.04)
                A.band("arenisca", A.op(0, 3.0, 9.6, 14.6, 1.5), 0.4, WH, 0.2, foot=True)
            for u in (-8.2, -6.2, 6.2, 8.2):
                A.bx("arenisca", u - 0.95, u + 0.95, -1, 3.0, 0, 1.9, WH, "xXZY")
                A.column("marmol", u, 0.95, 3.0, 18.5, 0.72, WH * 1.02, "corinthian", 12)
            A.bx("arenisca", -9.4, 9.4, 22.2, 24.6, 0, 2.0, WH, "xXZYy")
        else:
            if i in (0, 4):
                K.door(0, 2.6, 4.8, WH, y=0.4, kind="sq")
                o = A.op(0, 2.0, 12.0, 16.4, 1.0)
                A.flat("glass", A.shape(o), K.GLASS, 0.05)
                A.band("arenisca", o, 0.4, WH, 0.15, foot=True)
            for u in (-L / 2 + 0.7, L / 2 - 0.7):
                A.bx("arenisca", u - 0.55, u + 0.55, 0, 22, 0, 0.5, WH, "xXZ")
        A.cornice("arenisca", -L / 2 - 0.3, L / 2 + 0.3, 23.6, 1.5, 1.3, WH)
        A.balustrade("arenisca", -L / 2, L / 2, 25.1, 1.2, WH, 0.9, step=1.6)
A.deck("losas", F + [(18.4, 0), (-18.4, 0)], 25.0, RF)
with A.at(0, 0, 4.4):
    A.slab(M, [(-8.0, 25), (8.0, 25), (7.0, 30.5), (3.6, 32.0), (0, 34.0), (-3.6, 32.0), (-7.0, 30.5)], -1.2, 0.4, WH)
    A.cornice("arenisca", -7.2, 7.2, 29.8, 0.8, 0.9, WH, 0.4)
    o = A.op(0, 2.6, 26.4, 29.6, 1.3)
    A.flat("glass", A.shape(o), K.GLASS, 0.45)
    A.band("arenisca", o, 0.4, WH, 0.55, foot=True)
    for u in (-7.0, 7.0, 0):
        A.person("marmol", u, 30.8 if u else 34.0, -0.4, 2.6, WH * 1.04)
for i in range(4):
    A.bx("losas", -11 - i * 0.4, 11 + i * 0.4, -1, 0.6 - 0.15 * i, 6.0, 9.6 + i * 0.45, WH * 0.93, "xXZY")
A.save(Q, footprint=[(-9.0, -87.5), (-24, -68), (-24, -46.0), (-30, -41.2), (-28.5, -24), (-28.0, -8), (-32.5, -3.5), (-32, 3), (-28.0, 7.5), (-12, 7), (-12, 11.5), (12, 11.5), (12, 7), (27.5, 8.5), (32.5, 3), (32, -3), (28.2, -7), (28.5, -35.9), (34.6, -41.8), (35.2, -64), (27, -66), (13, -84)])
