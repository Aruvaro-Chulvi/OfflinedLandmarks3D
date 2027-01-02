"""
Palacio Episcopal de Astorga (Q507390) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The bishop's palace by Antoni Gaudí (1889–1893), ended by Ricardo García Guereta in 1913: a Greek cross of pale granite inside a moat, with round
towers in its corners, the porch of three flaring arches, the ring of apses of the chapel and steep slate roofs.

Plan: OpenStreetMap way 51139525. Heights: IGN lidar. Axes: the porch faces +Z (128.9°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q507390"
K.meta(Q, "Palacio Episcopal de Astorga", 42.4578099, -6.05591, 128.9, "https://www.openstreetmap.org/way/51139525", [("Antoni Gaudí", 1926), ("Ricardo García Guereta", 1936)], 1913,
       [("OpenStreetMap way 51139525 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/51139525"),
        ("Palacio Episcopal de Astorga — Wikipedia (es)", "https://es.wikipedia.org/wiki/Palacio_Episcopal_de_Astorga")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Ricardo García Guereta, who finished it after Gaudí's drawings, died in 1936.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, SL = np.array((0.80, 0.79, 0.75)), np.array((0.90, 0.89, 0.85)), np.array((0.27, 0.31, 0.37))
RD = np.array((0.58, 0.42, 0.34))                             # the glazed bands of Jiménez de Jamuz
M = "sillares"
E = 17.6
rng = np.random.default_rng(5)


def gl():
    return K.GLASS * rng.uniform(0.95, 1.4)


def light(u, y, w, h, k=0.8, t=0.2, w0=0.0):
    o = A.op(round(u, 4), w, y, y + h, w * k)
    A.flat("glass", A.shape(o), gl(), w0 + 0.05)
    A.band("arenisca", o, t, LT, w0 + 0.18, foot=True, n=3)


def storeys(L, y1=E, trip=True):
    """The three storeys of a wall of the palace: tall lights below, triple ones above, small ones under the eaves."""
    A.wall(M, -L / 2, L / 2, -3.5, y1, ST)
    for y in (1.6, 7.6, 13.2):
        A.bx("arenisca", -L / 2, L / 2, y, y + 0.35, 0, 0.3, LT, "ZYy")
        A.bx("arenisca", -L / 2, L / 2, y - 0.25, y, 0, 0.1, RD, "ZYy")
    n = max(1, int(L / 3.4))
    for i in range(n):
        u = (i - (n - 1) / 2) * L / n
        light(u, 2.4, 1.3, 4.4, 0.6)
        if L / n > 2.6 and trip:
            for j in (-1, 0, 1):
                light(u + j * 0.82, 8.4, 0.62, 3.9 if j == 0 else 3.3, 0.8, 0.14)
        else:
            light(u, 8.4, 1.0, 3.7)
        light(u, 14.2, 0.95, 2.1, 0.6)
        light(u, -0.9, 1.1, 1.7, 0.3, 0.14)
    A.cornice("arenisca", -L / 2, L / 2, y1 - 0.5, 0.5, 0.5, LT)


# ── The square body and the arms of the cross ─────────────────────────────────
BODY = K.rc(-10.0, 10.0, -9.0, 10.4)
for a, b, L in A.sides(BODY):
    with A.side(a, b):
        storeys(L)
        A.merlons("arenisca", -L / 2, L / 2, E, 1.3, 0.9, 0.6, 0.35, LT)
A.deck("losas", BODY, E, K.PAVE * 0.95)
ARMS = ((90, 17.0, 4.1, 10.0), (-90, 17.0, 4.1, 10.0), (0, 13.6, 6.6, 10.4))
for ang, r, h, r0 in ARMS:
    with A.at(ang):
        m = (r + r0) / 2
        for s in (-1, 1):
            with_ = A.at(90 * s, s * h, m) if False else None
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    P = lambda u, w: (u * c + w * s, -u * s + w * c)
    for a, b in ((P(-h, r0), P(-h, r)), (P(-h, r), P(h, r)), (P(h, r), P(h, r0))):
        with A.side(a, b):
            L = float(np.hypot(a[0] - b[0], a[1] - b[1]))
            storeys(L, E, trip=L > 6)
            if L > 6:                                         # the gable with its great window and its cross
                k = L / 2
                for sg in (-1, 1):
                    A.add(M, [(sg * k, E, 0), (0, E + 6.2, 0), (0, E, 0)], ST, (0, 0, 1))
                for j in (-1, 0, 1):
                    light(j * 1.0, 16.0, 0.75, 3.6 if j == 0 else 2.8, 0.8, 0.16)
                A.strip("arenisca", [(-k, E), (0, E + 6.2), (k, E)], [(-k, E + 0.5), (0, E + 6.8), (k, E + 0.5)], LT, 0.25)
                K.cross(0, 0, E + 6.5, 1.5, LT)
    with A.at(ang):
        if ang == 0:
            A.add("slate", [(-h - 0.3, E, r), (0, E + 6.2, r), (0, E + 6.2, 0), (-h - 0.3, E, 0)], SL, (-1, 1, 0))
            A.add("slate", [(h + 0.3, E, r), (0, E + 6.2, r), (0, E + 6.2, 0), (h + 0.3, E, 0)], SL, (1, 1, 0))
        else:
            A.add("slate", [(-h - 0.3, E, r), (0, E + 6.2, r), (0, E + 6.2, 0), (-h - 0.3, E, 0)], SL, (-1, 1, 0))
            A.add("slate", [(h + 0.3, E, r), (0, E + 6.2, r), (0, E + 6.2, 0), (h + 0.3, E, 0)], SL, (1, 1, 0))
# the chapel: a tall polygon with a ring of apses at its foot
with A.at(180):
    for sg in (-1, 1):
        A.add("slate", [(sg * 5.6, E, 13.5), (0, E + 6.2, 13.5), (0, E + 6.2, 0), (sg * 5.6, E, 0)], SL, (sg, 1, 0))
AP = [(5.3, -9.0), (5.3, -13.5), (3.2, -17.6), (-3.2, -17.6), (-5.3, -13.5), (-5.3, -9.0)]
for a, b in zip(AP, AP[1:]):
    L = float(np.hypot(a[0] - b[0], a[1] - b[1]))
    with A.side(a, b):
        A.wall(M, -L / 2, L / 2, -3.5, E, ST)
        for j in ((0,) if L < 5.5 else (-1.5, 1.5)):
            light(j, 9.6, 1.3, 6.0, 0.9)
        A.buttress(M, -L / 2, 0.4, [(0.7, -3.5, E - 2)], ST)
        A.cornice("arenisca", -L / 2, L / 2, E - 0.5, 0.5, 0.5, LT)
A.fan("slate", [(x * 1.06, z * 1.01) for x, z in AP[1:5]], E, (0, E + 6.2, -13.5), SL)
for x, z, r in ((0, -19.6, 2.6), (-4.6, -17.2, 2.4), (4.6, -17.2, 2.4)):
    A.prism(M, r, r, -3.5, 7.4, ST, 16, x, z)
    A.prism("arenisca", r + 0.25, r + 0.25, 7.0, 7.4, LT, 16, x, z)
    A.lat("slate", [(r + 0.4, 7.4), (0, 10.6)], SL, 16, x, z)
    for k in range(6):
        with A.at(180 + (k - 2.5) * 32 + (0 if x == 0 else (-28 if x > 0 else 28)) * -1, x, z):
            light(0, 2.6, 0.7, 3.4, 0.9, 0.14, r)
# ── The round towers of the corners ───────────────────────────────────────────
for x, z in ((-10.9, -11.2), (10.9, -11.2), (-11.2, 10.7), (11.2, 10.7)):
    r = 2.55
    A.prism(M, r, r, -3.5, 20.0, ST, 18, x, z)
    for y in (1.6, 7.6, 13.2, 19.6):
        A.prism("arenisca", r + 0.24, r + 0.24, y, y + 0.35, LT, 18, x, z)
        A.prism("arenisca", r + 0.1, r + 0.1, y - 0.25, y, RD, 18, x, z, caps="")
    for k in range(8):
        with A.at(45 * k, x, z):
            for y, w, h in ((2.6, 0.7, 3.4), (8.5, 0.7, 3.4), (14.4, 0.62, 3.6)):
                light(0, y, w, h, 0.9, 0.13, r)
    A.lat("slate", [(r + 0.5, 20.0), (r * 0.86, 20.9), (0.05, 27.0)], SL, 18, x, z)
    A.ball("hierro", x, 27.0, z, 0.16, K.IRON, 6)
    K.cross(x, z, 27.0, 1.1)
# ── The porch of the flaring arches ───────────────────────────────────────────
PO = [(-5.6, 13.6), (-4.4, 18.6), (4.4, 18.6), (5.6, 13.6)]
for a, b in zip(PO, PO[1:]):
    L = float(np.hypot(a[0] - b[0], a[1] - b[1]))
    with A.side(a, b):
        wd = L * 0.62
        o = A.op(0, wd, 0.6, 6.4, wd * 0.75)
        A.wall(M, -L / 2, L / 2, -3.5, 9.6, ST, 0, [o])
        A.recess(M, o, 0.9, LT, K.DARK, 0, pane=False)
        n = 11                                                # the long voussoirs, like a fan
        for i in range(n):
            t0, t1 = np.pi * (i + 0.06) / n, np.pi * (i + 0.94) / n
            R0, R1 = wd / 2, min(L * 0.49, wd / 2 + 1.5)
            yc, k = 6.4 - wd * 0.75, 0.75 * 2
            q = [(R0 * np.cos(t0), yc + R0 * k * np.sin(t0)), (R1 * np.cos(t0), yc + (R1 + 0.5) * k * np.sin(t0)), (R1 * np.cos(t1), yc + (R1 + 0.5) * k * np.sin(t1)), (R0 * np.cos(t1), yc + R0 * k * np.sin(t1))]
            q = [(u, min(y, 9.0)) for u, y in q]
            A.flat("arenisca", q, LT * (1 if i % 2 else 0.93), 0.12)
        A.cornice("arenisca", -L / 2, L / 2, 9.1, 0.5, 0.4, LT)
        A.merlons("arenisca", -L / 2, L / 2, 9.6, 1.0, 0.7, 0.5, 0.3, LT)
for x, z in PO[1:3]:
    A.prism("arenisca", 0.7, 0.7, -3.5, 9.6, LT, 8, x, z)
    A.spire("arenisca", x, z, 9.6, 0.75, 3.0, LT, 8)
A.deck("losas", PO, 9.55, K.PAVE)
A.deck("losas", [(-5.6, 13.6), (-4.4, 18.6), (-2.0, 18.6), (-2.0, 24.5), (2.0, 24.5), (2.0, 18.6), (4.4, 18.6), (5.6, 13.6)], 0.9, K.PAVE)
for s in (-1, 1):                                             # the bridge over the moat
    with A.at(90 * s, 2.0 * s, 21.5):
        A.bx(M, -3.0, 3.0, -3.5, 1.9, -0.3, 0.1, ST, "xXzZY")
with A.at(0, 0, 13.65):
    K.door(0, 2.4, 4.6, LT, y=0.9, frame=0.5, kind="round")
# ── The moat ──────────────────────────────────────────────────────────────────
RG = [(24.0 * np.cos(t) * (0.86 if abs(np.cos(t)) > 0.5 else 0.9), 0.3 + 24.4 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 37)[:-1]]
RG = [(21.5 * np.cos(t), 0.5 + 24.6 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 37)[:-1]]
for a, b, L in A.sides(RG):
    ya, yb = K.gy(*a), K.gy(*b)
    with A.side(a, b):
        if not (a[1] > 20 and abs(a[0] + b[0]) < 4.5):
            A.bx(M, -L / 2, L / 2, min(ya, yb) - 1.5, max(ya, yb) + 0.9, -0.2, 0.2, LT, "xXzZY")
# ── Three angels of zinc in the garden ────────────────────────────────────────
for x, z in ((-12, 27.5), (0, 30.0), (12, 27.5)):
    y = K.gy(x, z)
    A.prism("arenisca", 0.9, 0.7, y - 0.5, y + 1.3, LT, 4, x, z)
    A.person("hierro", x, y + 1.3, z, 3.0, (0.55, 0.58, 0.60), wings=True)
A.save(Q, footprint=RG)
