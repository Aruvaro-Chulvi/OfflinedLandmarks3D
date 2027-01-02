"""
Casa Botines (Q2547508), León — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The neo-Gothic shop and apartment house that Antoni Gaudí built in ten months (1891–1892): rough-faced limestone, a turret with a slate cone on each
corner, pointed windows of three lights and six skylights on the steep roof, and Saint George over the door.

Plan: OpenStreetMap way 45522253. Heights: IGN lidar. Axes: the door faces +Z (157.1°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2547508"
K.meta(Q, "Casa Botines", 42.5983054, -5.5707078, 157.1, "https://www.openstreetmap.org/way/45522253", [("Antoni Gaudí", 1926)], 1892,
       [("OpenStreetMap way 45522253 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/45522253"),
        ("Casa Botines — Wikipedia (es)", "https://es.wikipedia.org/wiki/Casa_Botines")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, SL = np.array((0.74, 0.72, 0.67)), np.array((0.84, 0.82, 0.77)), np.array((0.30, 0.34, 0.39))
R = [(20.2, -23.5), (14.5, 0.0), (-14.5, 0.0), (-16.0, -18.8)]
E = 16.0


def lancets(u, y, w, h, n, d=0.35):
    """A window of n pointed lights under its hood."""
    b = w / n
    for i in range(n):
        o = A.op(round(u + (i - (n - 1) / 2) * b, 4), b * 0.74, y, y + h - (0 if n % 2 and i == n // 2 else h * 0.12), b * 0.6)
        A.flat("glass", A.shape(o), K.GLASS * rng.uniform(0.9, 1.25), 0.06)
        A.band("arenisca", o, b * 0.14, LT, 0.2, foot=True, n=3)
    A.bx("arenisca", u - w / 2 - 0.15, u + w / 2 + 0.15, y - 0.3, y, 0, 0.35, LT, "xXZYy")


rng = np.random.default_rng(3)
SD = list(A.sides(R))
for i, (a, b, L) in enumerate(SD):
    with A.side(a, b):
        front = abs(a[1]) < 0.1 and abs(b[1]) < 0.1
        A.wall("sillares", -L / 2, L / 2, -1.5, E, ST)
        n = 7 if L > 26 else (5 if L > 20 else 4)
        st = (L - 5.0) / n
        U = [(k - (n - 1) / 2) * st for k in range(n)]
        for u in U:
            if front and abs(u) < 0.1:
                K.door(0, 2.6, 4.2, LT, col=K.IRON, mat="hierro", y=0.1, out=0.25, kind="sq")
                # Saint George and the dragon in the niche
                A.bx("arenisca", -1.7, 1.7, 4.6, 4.9, 0, 1.0, LT, "xXZYy")
                A.horse("arenisca", 0.0, 4.9, 0.55, 1.5, LT * 1.04, ang=90)
                A.person("arenisca", 0.1, 5.7, 0.55, 1.5, LT * 1.04)
                A.band("arenisca", A.op(0, 2.8, 4.9, 7.9, 1.6), 0.3, LT, 0.4, foot=True)
            else:
                lancets(u, 1.0, 2.5, 3.1, 1 if False else 2)
            lancets(u, 6.0 if not (front and abs(u) < 0.1) else 8.6, 2.0, 3.0 if not (front and abs(u) < 0.1) else 0.9, 3)
            lancets(u, 10.3, 1.9, 2.3, 3)
            o = A.op(u, 1.3, 13.6, 15.0, 0)
            A.flat("glass", A.shape(o), K.GLASS, 0.05)
            A.band("arenisca", o, 0.18, LT, 0.12, foot=True)
        for y in (5.1, 9.5, 13.0):
            A.bx("arenisca", -L / 2, L / 2, y, y + 0.3, 0, 0.28, LT, "ZYy")
        A.cornice("arenisca", -L / 2, L / 2, E - 0.5, 0.5, 0.6, LT)
        for k in range(int(L / 2.2)):                         # the moat and its railing on the free sides
            pass
        if i != 3 or True:
            A.bx("arenisca", -L / 2, L / 2, -0.5, 0.35, 2.2, 2.45, LT, "zZY")
            A.bx("hierro", -L / 2, L / 2, 1.25, 1.33, 2.28, 2.36, K.IRON, "zZYy")
            for u in np.arange(-L / 2, L / 2 + 0.1, 1.0):
                if not front or abs(u) > 1.6:
                    A.bx("hierro", u - 0.03, u + 0.03, 0.35, 1.3, 2.3, 2.35, K.IRON, "xXzZ")
# the turrets
for (x, z), (px, pz) in zip(R, [R[-1], *R[:-1]]):
    c = np.mean(R, 0)
    d = (np.array((x, z)) - c) / np.hypot(*(np.array((x, z)) - c)) * 0.35
    X, Z = x + d[0], z + d[1]
    A.lat("sillares", [(0.4, 5.0), (1.0, 5.6), (1.75, 6.6)], LT, 14, X, Z)
    A.prism("sillares", 1.75, 1.75, 6.6, E + 2.6, ST, 14, X, Z)
    for y in (9.5, 13.0, E + 2.3):
        A.prism("arenisca", 1.95, 1.95, y, y + 0.32, LT, 14, X, Z)
    for k in range(8):
        with A.at(45 * k, X, Z):
            for y, h in ((7.0, 2.0), (10.4, 2.0), (13.8, 3.6)):
                o = A.op(0, 0.62, y, y + h, 0.4)
                A.flat("glass", A.shape(o), K.GLASS, 1.79)
    A.lat("slate", [(2.25, E + 2.6), (1.9, E + 3.4), (0.06, E + 11.4)], SL, 14, X, Z)
    A.ball("hierro", X, E + 11.5, Z, 0.16, K.IRON, 6)
    K.cross(X, Z, E + 11.4, 1.0)
# roof and its six skylights
IN = [(3.2, -7.6), (-5.6, -8.4)]
K.hip_roof(R, E, 9.2, SL, "slate", 0.5)
for i, (a, b, L) in enumerate(SD):
    us = (-L * 0.24, L * 0.24) if i in (0, 1) else (0,)
    for u in us:
        with A.side(a, b):
            K.gable_roof(u - 1.3, u + 1.3, -5.5, -1.4, E + 3.2, 1.7, SL, "slate", "z", 0.25, ends=LT)
            A.rect("sillares", u - 1.3, u + 1.3, E + 0.4, E + 3.2, LT, -1.4)
            for s in (-1, 1):
                A.add("slate", [(u + s * 1.3, E + 0.6, -1.4), (u + s * 1.3, E + 3.2, -1.4), (u + s * 1.3, E + 3.2, -5.5)], SL, (s, 0, 0))
            o = A.op(u, 1.5, E + 1.0, E + 3.2, 0.9)
            A.flat("glass", A.shape(o), K.GLASS, -1.35)
            A.band("arenisca", o, 0.2, LT, -1.25, foot=True)
A.save(Q, footprint=A.grow(R, 2.6))
