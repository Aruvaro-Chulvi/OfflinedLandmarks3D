"""
Puerta de Almodóvar (Q9064500), Córdoba — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: gate of the west side of the medieval city wall (of Moorish origin, rebuilt in the 14th century): two
towers joined by a slightly pointed arch, closed inside by a 19th-century wall with a lintelled door. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 114293562: the gate block 12.4 m along the wall and 6.3 m deep, 2.4–3.3 m out of the curtain.
- PNOA orthophoto (IGN, CC BY 4.0): merlons along the outer edge only on the gate and the southern curtain, the
  northern curtain without them.
- Photographs on Wikimedia Commons (west and east faces, scaled by the 12.4 m, ±5 %): string course at 10.0 m, merlon
  tips at 12.3 m (ten across), outer arch 4.6 m wide with its crown at 9.3 m, the door 2.9 x 4.3 m with the barred
  window over it, the inner arch 3.6 x 7.0 m, eroded golden ashlar, the curtains about 8 m high.
- The bronze Seneca (Amadeo Ruiz Olmos, 1965): OSM node 4300679144.

Axes (docs/MODEL_SPEC.md): +Y up, the outer face +Z (243.6°), +X along the wall to the south-south-east.

    python model_sources/Q9064500_puerta_de_almodovar.py   -> models/Q9064500/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q9064500"
arr = np.array
SAND = arr((0.90, 0.815, 0.69))
LIGHT = arr((0.92, 0.85, 0.74))
RUB = arr((0.82, 0.735, 0.615))
DARK = arr((0.13, 0.12, 0.10))
PAVE = arr((0.66, 0.64, 0.61))
BRONZE = arr((0.24, 0.22, 0.19))
GREEN = arr((0.30, 0.40, 0.20))
S_, M_ = "sillares", "mamposter"
X0, X1, ZO, ZI = -6.2, 6.2, 2.95, -3.4
STR, HEAD, FOUND = 10.0, 10.85, -2.5
TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


def pointed(w, ys, top, n=8, foot=0.0):
    a, rise = w / 2, top - ys
    R = (rise ** 2 + a ** 2) / (2 * a)
    t1 = math.acos(max(-1.0, (R - a) / R))
    L = [(-a + R - R * math.cos(t), ys + R * math.sin(t)) for t in np.linspace(0, t1, n + 1)]
    return [(-a, foot)] + L + [(-x, y) for x, y in L[:-1][::-1]] + [(a, foot)]


def pierced(mat, u0, u1, y0, y1, hole, c, w):
    """A wall with one opening that starts at the ground."""
    f = hole[0][1]
    P = [(u0, y0), (hole[0][0], y0)] + ([] if f == y0 else [hole[0]]) + hole[1:-1] + ([] if f == y0 else [hole[-1]]) + [(hole[-1][0], y0), (u1, y0), (u1, y1), (0.0, y1), (u0, y1)]
    A.flat(mat, P, c, w)


def tube(mat, hole, z0, z1, c):
    for p, q in zip(hole, hole[1:]):
        m = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        A.add(mat, [(*p, z0), (*q, z0), (*q, z1), (*p, z1)], c, (hole[0][0] / 2 + hole[-1][0] / 2 - m[0], 4.0 - m[1] if m[1] > 4.5 else 0, 0))


def worn(u0, u1, y0, y1, w, n, r, avoid=None, mat=S_):
    """Blocks that stand out of an eroded face."""
    for _ in range(n):
        L, k = r.uniform(0.5, 1.1), int(r.integers(int((y1 - y0) / 0.46)))
        u, y = r.uniform(u0, u1 - L), y0 + k * 0.46
        if avoid and avoid(u, u + L, y):
            continue
        d = r.uniform(0.04, 0.10)
        A.bx(mat, u, u + L, y, y + 0.44, w - 0.1, w + d, (SAND if r.random() < 0.7 else LIGHT) * r.uniform(0.9, 1.07), "xXyYZ")


def merlon(x, z, y, r, w=0.74, h=1.0, t=0.6):
    c = LIGHT * r.uniform(0.92, 1.02)
    A.bx("stone", x - w / 2, x + w / 2, y, y + h, z - t / 2, z + t / 2, c, "xXzZ")
    e = 0.05
    R = [(x - w / 2 - e, y + h, z - t / 2 - e), (x + w / 2 + e, y + h, z - t / 2 - e), (x + w / 2 + e, y + h, z + t / 2 + e), (x - w / 2 - e, y + h, z + t / 2 + e)]
    for (a, b), n in zip(((0, 1), (1, 2), (2, 3), (3, 0)), ((0, .6, -1), (1, .6, 0), (0, .6, 1), (-1, .6, 0))):
        A.add("stone", [R[a], R[b], (x, y + h + 0.55, z)], c * 1.03, n)


def gate():
    r = np.random.default_rng(9064500)
    out, inn = pointed(4.6, 6.6, 9.3), [(-1.8, 0.0)] + [(1.8 * math.cos(t), 5.2 + 1.8 * math.sin(t)) for t in np.linspace(math.pi, 0, 13)] + [(1.8, 0.0)]
    # the outer face, the vault behind it
    pierced(S_, X0, X1, FOUND, STR, out, SAND, ZO)
    A.rect(S_, -2.3, 2.3, FOUND, 0.0, SAND * 0.9, ZO)
    tube(S_, out, ZO, 0.6, SAND * 0.93)
    I, O = out[1:-1], pointed(5.7, 6.6, 9.85)[1:-1]
    for k, (a, b, p, q) in enumerate(zip(I, I[1:], O, O[1:])):
        A.add("dovela", [(*a, ZO + 0.05), (*b, ZO + 0.05), (*q, ZO + 0.05), (*p, ZO + 0.05)], LIGHT * r.uniform(0.92, 1.03), (0, 0, 1))
    # the frame of the arch
    for u0, u1, y0, y1 in ((-3.35, -3.15, 0, 9.9), (3.15, 3.35, 0, 9.9)):
        A.bx("stone", u0, u1, y0, y1, ZO - 0.05, ZO + 0.07, LIGHT * 0.97, "xXZ")
    worn(X0, X1, 0.0, STR - 0.2, ZO, 95, r, lambda a, b, y: a < 3.4 and b > -3.4)
    # the wall of the 19th century: door, lintel, barred window
    dx = 0.15
    door = [(dx - 1.45, 0.0), (dx - 1.45, 4.3), (dx + 1.45, 4.3), (dx + 1.45, 0.0)]
    win = [(-0.35, 6.9), (0.35, 6.9), (0.35, 7.75), (-0.35, 7.75)]
    for w, s in ((0.6, 1), (0.1, -1)):
        with A.at(0 if s > 0 else 180):
            k = 1 if s > 0 else -1
            P = [(-2.3, 0.0), (door[0][0], 0.0), door[1], door[2], (door[3][0], 0.0), (2.3, 0.0)] + out[-2:0:-1]
            A.flat("stone", [(u * k, v) for u, v in P], LIGHT * 0.98, w * s, holes=[[(u * k, v) for u, v in win]])
    for p, q in zip(door, door[1:]):
        m = (p[0] + q[0]) / 2
        A.add("stone", [(*p, 0.6), (*q, 0.6), (*q, 0.1), (*p, 0.1)], LIGHT * 0.9, (dx - m, -1 if p[1] == q[1] else 0, 0))
    for p, q in zip(win, win[1:] + win[:1]):
        A.add("stone", [(*p, 0.6), (*q, 0.6), (*q, 0.1), (*p, 0.1)], LIGHT * 0.85, (-(p[0] + q[0]) / 2, 7.3 - (p[1] + q[1]) / 2, 0))
    for u in (-0.17, 0.0, 0.17):
        A.bx("hierro", u - 0.015, u + 0.015, 6.9, 7.75, 0.35, 0.38, DARK, "xXzZ")
    A.bx("stone", -2.28, 2.28, 4.32, 5.0, 0.55, 0.72, LIGHT * 1.03, "yYZ")
    # the inner part: lower round arch towards the city
    tube(S_, inn, 0.1, ZI, SAND * 0.9)
    with A.at(180):
        pierced(S_, X0, X1, FOUND, STR - 1.1, inn, SAND * 0.97, -ZI)
        A.rect(S_, -1.8, 1.8, FOUND, 0, SAND * 0.9, -ZI)
        o = A.op(-0.2, 0.75, 9.35, 10.0, 0)
        A.wall(M_, X0, X1, STR - 1.1, HEAD + 0.05, RUB * 1.04, -ZI - 0.12, [o])
        A.recess(M_, o, 0.5, RUB * 0.8, DARK, -ZI - 0.12)
        A.bx("stone", X0 - 0.1, X1 + 0.1, STR - 1.25, STR - 1.0, -ZI - 0.12, -ZI + 0.14, LIGHT * 0.95, "xXyYZ")
        Q = [(1.8 * math.cos(t), 5.2 + 1.8 * math.sin(t)) for t in np.linspace(math.pi, 0, 13)]
        for a, b in zip(Q, Q[1:]):
            p, q = [(u * 1.36, 5.2 + (v - 5.2) * 1.36) for u, v in (a, b)]
            A.add("dovela", [(*a, -ZI + 0.05), (*b, -ZI + 0.05), (*q, -ZI + 0.05), (*p, -ZI + 0.05)], LIGHT * r.uniform(0.9, 1.02), (0, 0, 1))
        worn(X0, X1, 0.0, STR - 1.4, -ZI, 60, r, lambda a, b, y: a < 2.6 and b > -2.6, M_)
        for u, y, s in ((-3.6, 7.2, 0.6), (-3.9, 6.2, 0.45), (-3.5, 5.3, 0.4), (3.0, 8.9, 0.4)):   # what grows on it
            A.clump(u, y, -ZI + 0.2, s, GREEN * r.uniform(0.9, 1.2), int(r.integers(999)), 6, 1.2)
    for u, s in ((X0, -90), (X1, 90)):                                                 # the ends of the block
        with A.at(s):
            k = 1 if s > 0 else -1
            A.flat(S_, [(-ZO, FOUND), (-ZI, FOUND), (-ZI, HEAD), (-ZO, HEAD)] if k > 0 else [(ZI, FOUND), (ZO, FOUND), (ZO, HEAD), (ZI, HEAD)], SAND * 0.97, X1)
            worn(1.0 if k < 0 else -ZO, ZO if k < 0 else -0.6, 0.0, STR - 0.3, X1, 16, r)
    # string course, parapet, wall-walk, merlons on the outer edge and the ends
    A.bx("stone", X0 - 0.14, X1 + 0.14, STR, STR + 0.3, ZO - 0.1, ZO + 0.15, LIGHT, "xXyYZ")
    A.rect("stone", X0, X1, STR + 0.3, HEAD, LIGHT * 0.96, ZO)
    A.bx("stone", X0, X1, HEAD - 0.7, HEAD, ZO - 0.62, ZO, LIGHT * 0.95, "zY")
    for x in (X0, X1 - 0.6):
        A.bx("stone", x, x + 0.6, HEAD - 0.7, HEAD, ZI, ZO - 0.62, LIGHT * 0.95, "xXzY")
    A.bx(M_, X0 + 0.6, X1 - 0.6, HEAD - 0.7, HEAD + 0.05, ZI + 0.12, ZI + 0.7, RUB, "ZY")
    A.add("suelo", [(X0 + 0.5, HEAD - 0.7, ZI + 0.5), (X1 - 0.5, HEAD - 0.7, ZI + 0.5), (X1 - 0.5, HEAD - 0.7, ZO - 0.5), (X0 + 0.5, HEAD - 0.7, ZO - 0.5)], (0.70, 0.66, 0.56), (0, 1, 0))
    for k in range(10):
        merlon(X0 + 0.4 + k * (X1 - X0 - 0.8) / 9, ZO - 0.32, HEAD, r)
    for x in (X0 + 0.33, X1 - 0.33):
        for z in (1.35, 0.05, -1.25, -2.55):
            merlon(x, z, HEAD, r, 0.62, t=0.74)
    A.add("empedrado", [(-2.4, 0.03, ZO + 0.4), (2.4, 0.03, ZO + 0.4), (2.4, 0.03, ZI - 0.4), (-2.4, 0.03, ZI - 0.4)], PAVE, (0, 1, 0))
    for s in (-1, 1):                                                                  # worn guard stones by the door
        A.prism("stone", 0.2, 0.14, 0, 0.7, LIGHT * 0.8, 8, dx + s * 1.62, 0.8)


def curtain():
    """The stretch of wall bonded into each side: merlons to the south, a broken top to the north."""
    r = np.random.default_rng(3)
    for x0, x1, z0, z1, south in ((-10.6, X0, -2.7, 0.54, False), (X1, 10.6, -2.0, -0.35, True)):
        g = min(gy(x0, 0), gy(x1, 0)) - 1.6
        H = 7.9
        n = 6
        X = np.linspace(x0, x1, n + 1)
        top = [H if south else 7.6 + r.uniform(-0.5, 0.35) for _ in X]
        for z, s in ((z1, 1), (z0, -1)):
            with A.at(0 if s > 0 else 180):
                A.flat(S_ if s > 0 else M_, [(x0 * s, g), (x1 * s, g)] + [(x * s, h) for x, h in zip(X[::-1], top[::-1])], SAND * 0.96 if s > 0 else RUB, z * s)
                if s > 0:
                    worn(x0, x1 - 0.2, 0.5, 7.0, z, 26, r)
        for a, b, p, q in zip(X, X[1:], top, top[1:]):
            A.add(M_, [(a, p, z0), (b, q, z0), (b, q, z1), (a, p, z1)], RUB, (0, 1, 0))
        e = x0 if x0 < 0 else x1
        A.add(M_, [(e, g, z0), (e, g, z1), (e, top[0 if x0 < 0 else -1], z1), (e, top[0 if x0 < 0 else -1], z0)], RUB, (e, 0, 0))
        if south:
            A.bx("stone", x0, x1, H - 0.35, H - 0.1, z1 - 0.05, z1 + 0.12, LIGHT, "XyYZ")
            for k in range(4):
                merlon(x0 + 0.6 + k * 1.12, z1 - 0.32, H, r)
        else:
            for x in (-9.7, -7.4):
                A.clump(x, 7.6, -1.2, 0.4, GREEN * 1.2, int(x * -10), 5, 0.6)


def around():
    r = np.random.default_rng(5)
    x, z = -9.45, 13.24                                                                # Seneca
    g = gy(x, z)
    for h, y0, y1 in ((1.15, -0.6, 0.2), (0.95, 0.2, 0.42), (0.62, 0.42, 2.2), (0.76, 2.2, 2.4)):
        A.bx("marmol", x - h, x + h, g + y0, g + y1, z - h, z + h, (0.88, 0.86, 0.81), "xXzZYy")
    y = g + 2.4
    A.bx("bronce", x - 0.42, x + 0.42, y, y + 0.1, z - 0.42, z + 0.42, BRONZE, "xXzZY")
    A.person("bronce", x, y + 0.1, z, 2.15, BRONZE, 20, "stand", 0, False, True)
    for k in range(9):                                                                 # the bed round it
        a = 2 * math.pi * k / 9
        A.clump(x + 1.9 * math.cos(a), g + 0.35, z + 1.9 * math.sin(a), r.uniform(0.5, 0.75), GREEN * r.uniform(0.9, 1.2), k, 6, 0.8)
    for x, z in ((-7.4, 4.2), (8.4, 3.4)):                                             # lamp posts
        g = gy(x, z)
        A.prism("hierro", 0.16, 0.10, g, g + 0.8, (0.13, 0.14, 0.13), 8, x, z)
        A.prism("hierro", 0.05, 0.04, g + 0.8, g + 3.3, (0.13, 0.14, 0.13), 6, x, z)
        A.prism("vidrio", 0.12, 0.22, g + 3.3, g + 3.75, (0.9, 0.88, 0.78), 6, x, z)
        A.prism("hierro", 0.27, 0.03, g + 3.75, g + 4.05, (0.13, 0.14, 0.13), 6, x, z)


def main():
    gate()
    curtain()
    around()
    A.save(QID, vary=0.12, freq=0.3)


if __name__ == "__main__":
    main()
