"""
Sinagoga de Córdoba (Q2643179) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the small Mudéjar synagogue of the Jewish quarter, built in 1315 by Isaac Moheb: a courtyard on the
street, a vestibule with the women's gallery above, and a tall, almost square prayer hall. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 1393104957: the building, 7.4 x 12.6 m, with the narrow stair wing along the street; the courtyard
  between ways 1393104925, 1393104949 and 1393104960.
- PNOA orthophoto (IGN, CC BY 4.0): one hipped roof with its peak over the hall, whose southern slope runs on without
  a step down to the courtyard front; the stair wing under its own lower slope.
- Wikipedia (es): the hall 6.95 x 6.37 m and 11.5 m high; the courtyard, a little over 25 m².
- Photographs on Wikimedia Commons: pale brick and rubble, the arched door with its wooden lattice, two small windows
  with wooden lintels, the shuttered window above, the pebble floor in black and cream, plaque, pots, creeper, the
  studded door to the street.

Axes (docs/MODEL_SPEC.md): +Y up, the front on the courtyard +Z (147°); +X to 57° (the street).

    python model_sources/Q2643179_sinagoga_de_cordoba.py   -> models/Q2643179/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402

QID = "Q2643179"
arr = np.array
WALL = arr((0.90, 0.835, 0.715))
BRICK = arr((0.88, 0.775, 0.655))
RED = arr((0.80, 0.62, 0.50))
TILE = arr((0.78, 0.59, 0.47))
WOOD = arr((0.27, 0.20, 0.16))
DARK = arr((0.10, 0.09, 0.09))
POT = arr((0.76, 0.48, 0.35))
PLANT = arr((0.28, 0.40, 0.20))
B_, M_ = "ladrillo", "mamposter"
FOUND = -2.0
AX, AZ, AY, K = -0.5, -2.45, 12.1, 0.58                  # the peak of the roof and its slope
BODY = [(-4.14, -6.2), (-4.14, 1.19), (-4.14, 6.39), (2.81, 6.37), (3.11, 5.17), (4.45, 1.2), (2.95, 1.2), (3.2, -6.16)]
STAIR = [(2.93, -3.77), (5.73, -2.59), (4.45, 1.2), (2.9, 1.2)]
PATIO = [(-3.33, 6.39), (2.81, 6.37), (1.13, 11.46), (-1.83, 11.17), (-1.53, 9.0), (-3.41, 8.69)]


def roof(x, z):
    return AY - K * max(abs(x - AX), z - AZ, AZ - z) if z < 1.5 else AY - K * (z - AZ)


def slab(P, t, c, r):
    """A sloping tiled plane with its thickness at the eaves."""
    A.up("teja", P, c)
    n = len(P)
    for i in range(n):
        p, q = P[i], P[(i + 1) % n]
        m = arr(((p[0] + q[0]) / 2 - sum(v[0] for v in P) / n, 0, (p[2] + q[2]) / 2 - sum(v[2] for v in P) / n))
        A.add("teja", [p, q, (q[0], q[1] - t, q[2]), (p[0], p[1] - t, p[2])], c * 0.85, m)
    A.add("madera", [(p[0], p[1] - t, p[2]) for p in P], WOOD * 1.5, (0, -1, 0))


def body():
    r = np.random.default_rng(1315)
    for a, b, L in A.sides(BODY):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        front = m[1] > 6.2
        with A.side(a, b):
            top = lambda u: roof(a[0] + (b[0] - a[0]) * (u / L + 0.5), a[1] + (b[1] - a[1]) * (u / L + 0.5)) - 0.12  # noqa: E731,B023
            if front:
                x0 = (a[0] + b[0]) / 2
                door = A.op(0.3 - x0, 1.5, 0.0, 3.0, 0.75)
                wins = [A.op(u - x0, 0.72, 1.35, 2.3, 0) for u in (-2.0, 2.0)]
                up_ = A.op(0.3 - x0 - 0.001, 0.95, 4.45, 5.8, 0)
                A.wall(M_, -L / 2, L / 2, FOUND, 3.75, WALL, 0, [door] + wins, top=lambda u: 3.75)
                A.wall(B_, -L / 2, L / 2, 3.75, 9, BRICK, 0, [up_], top=top)
                A.recess(B_, door, 0.45, BRICK * 0.9, DARK, 0)
                A.band(B_, door, 0.28, RED * 1.1, 0.05)
                A.band(B_, A.op(door[0], 2.06, 0, 3.28, 1.03), 0.16, BRICK * 1.04, 0.1)
                A.flat("madera", [(door[0] - 0.75, 2.2), (door[0] + 0.75, 2.2)] + [(door[0] + 0.75 * math.cos(t), 2.25 + 0.75 * math.sin(t)) for t in np.linspace(0, math.pi, 13)], WOOD, -0.15)
                for u in np.linspace(-0.6, 0.6, 7):                                    # the lattice
                    h = 2.25 + math.sqrt(0.75 ** 2 - u * u)
                    A.rect("madera", door[0] + u - 0.025, door[0] + u + 0.025, 2.25, h - 0.03, WOOD * 1.9, -0.12)
                for y in (2.4, 2.6, 2.8):
                    q = math.sqrt(max(0.01, 0.75 ** 2 - (y - 2.25) ** 2))
                    A.rect("madera", door[0] - q, door[0] + q, y - 0.02, y + 0.02, WOOD * 1.7, -0.1)
                for o in wins:
                    A.recess(M_, o, 0.4, WALL * 0.85, DARK, 0)
                    A.bx("madera", o[0] - 0.6, o[0] + 0.6, 2.3, 2.48, -0.1, 0.05, WOOD, "xXyYZ")
                    A.lat("barro", [(0.1, 0), (0.17, 0.25), (0.0, 0.25)], POT, 8, o[0], -0.15, 1.35)
                    A.clump(o[0], 1.75, -0.15, 0.2, PLANT * 1.2, 3, 5, 1.4)
                A.bx("madera", up_[0] - 0.47, up_[0] + 0.47, 4.45, 5.8, -0.1, 0.04, arr((0.56, 0.42, 0.30)), "xXyYZ")
                for u in (-0.23, 0.0, 0.23):
                    A.rect("madera", up_[0] + u - 0.012, up_[0] + u + 0.012, 4.5, 5.75, (0.36, 0.26, 0.19), 0.07)
                A.bx(B_, up_[0] - 0.6, up_[0] + 0.6, 5.8, 5.98, 0, 0.05, RED * 1.08, "xXyYZ")
                for u, y, s in ((-1.5, 3.5, 0.55), (-0.7, 3.9, 0.6), (0.5, 3.95, 0.6), (1.4, 3.6, 0.55), (-2.0, 2.9, 0.35), (1.9, 3.0, 0.3)):
                    A.clump(u, y, 0.2, s, PLANT * r.uniform(1.1, 1.5), int(r.integers(999)), 7, 0.9)
                continue
            hall = m[1] < 1.1 and L > 5
            n = 0 if not hall else 4
            long_w = b[0] < -4 and a[0] < -4                                                            # the west side: the hall and the wing in one
            us = [] if not n else ([-(z - m[1]) * (1 if b[1] < a[1] else -1) for z in (-5.2, -3.8, -2.4, -1.0, 0.4)] if long_w else list(np.linspace(-L / 2 + 1.2, L / 2 - 1.2, 4)))
            al = [A.op(u, 0.6, 7.6, 8.75, 0.3) for u in us]
            A.wall(M_, -L / 2, L / 2, FOUND, 4.0, WALL * r.uniform(0.96, 1.0), 0, [], top=lambda u: 4.0)
            if long_w:
                A.wall(B_, -L / 2, L / 2, 4.0, 9, BRICK * 0.98, 0, al, top=top)
            else:
                A.wall(B_, -L / 2, L / 2, 4.0, 9, BRICK * r.uniform(0.96, 1.0), 0, al, top=top)
            for o in al:
                A.recess(B_, o, 0.25, BRICK * 0.85, DARK, 0)
                A.band(B_, o, 0.13, RED * 1.1, 0.04)
            for y in (4.0, 6.9):
                A.bx(B_, -L / 2, L / 2, y, y + 0.14, -0.05, 0.05, RED * 1.08, "yYZ") if hall else None
    # the four slopes
    e = 0.38
    x0, x1, zn, zs = -4.14 - e, 3.15 + e, -6.2 - e, 6.4 + e
    y = lambda d: AY - K * d + 0.1                                                     # noqa: E731
    P = (AX, AY + 0.1, AZ)
    dl, dr, dn = AX - x0, x1 - AX, AZ - zn
    slab([P, (x0, y(dl), AZ - dl), (x0, y(dl), AZ + dl)], 0.16, TILE * 0.97, r)
    slab([P, (x1, y(dr), AZ + dr), (x1, y(dr), AZ - dr)], 0.16, TILE * 1.03, r)
    slab([P, (x1, y(dr), AZ - dr), (x1 - 0.0, y(dn), zn), (x0, y(dn), zn), (x0, y(dl), AZ - dl)], 0.16, TILE, r)
    slab([P, (x0, y(dl), AZ + dl), (x0, y(zs - AZ), zs), (2.95 + e, y(zs - AZ), zs), (4.6 + e, y(1.1 - AZ + 0.55), 1.65), (x1, y(dr), AZ + dr)], 0.16, TILE * 1.02, r)
    for q in ((x0, y(dl), AZ - dl), (x1, y(dr), AZ - dr), (x0, y(dl), AZ + dl), (x1, y(dr), AZ + dr)):
        A.limb("teja", (P[0], P[1] + 0.04, P[2]), (q[0], q[1] + 0.04, q[2]), 0.12, 0.12, TILE * 1.08, 5)
    for x in np.arange(x0 + 0.3, 3.2, 0.42):                                           # ends of the tiles on the courtyard side
        A.limb("teja", (x, y(zs - AZ) + 0.05, zs + 0.05), (x, y(zs - AZ - 0.9) + 0.05, zs - 0.9), 0.08, 0.08, TILE * r.uniform(0.9, 1.1), 5)
    A.limb("zinc", (3.1, 6.7, 6.55), (3.1, 0.4, 6.55), 0.06, 0.06, (0.30, 0.45, 0.55), 6)
    A.limb("zinc", (x0, y(zs - AZ) - 0.1, zs + 0.09), (3.1, y(zs - AZ) - 0.1, zs + 0.09), 0.08, 0.08, (0.30, 0.45, 0.55), 5)


def stair():
    for a, b, L in A.sides(STAIR):
        if max(a[0], b[0]) < 3.2:
            continue
        with A.side(a, b):
            f = lambda u: 7.1 - 0.32 * (a[0] + (b[0] - a[0]) * (u / L + 0.5) - 2.9)    # noqa: E731,B023
            o = [A.op(0.3, 0.5, 4.6, 5.5, 0)] if L > 3.5 else []
            A.wall(M_, -L / 2, L / 2, FOUND, 7, WALL * 0.98, 0, o, top=f)
            for q in o:
                A.recess(M_, q, 0.25, WALL * 0.85, DARK, 0)
    P = [(2.8, -4.1), (6.1, -2.75), (4.75, 1.3), (2.8, 1.3)]
    slab([(x, 7.22 - 0.32 * (x - 2.9), z) for x, z in P], 0.14, TILE * 0.98, None)


def courtyard():
    r = np.random.default_rng(5)
    # the pebble floor, black squares in cream circles
    A.deck("empedrado", PATIO if A.ring_area(PATIO) > 0 else PATIO[::-1], 0.03, (0.80, 0.75, 0.66))
    zl = lambda z: (-3.41 if z < 8.69 else -1.6 if z < 11 else -1.8)                   # noqa: E731
    zr = lambda z: 2.81 - (z - 6.37) * 1.68 / 5.09                                     # noqa: E731
    s = 0.46
    for i in range(12):
        z = 6.75 + i * s
        for j in range(14):
            x = -3.05 + j * s
            if zl(z + 0.2) + 0.25 < x < zr(z + 0.2) - 0.45 and z < 10.95:
                k = 0.16
                A.add("empedrado", [(x - k, 0.075, z - k), (x + k, 0.075, z - k), (x + k, 0.075, z + k), (x - k, 0.075, z + k)], (0.27, 0.27, 0.28), (0, 1, 0))
    H = 4.4
    sd = list(A.sides(PATIO))
    for a, b, L in sd:
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if m[1] < 6.5:
            continue
        street = m[0] > 1.5
        h = H if street else H + 0.6
        gate = [A.op(-0.1, 1.9, 0.0, 3.1, 0)] if street else []
        for w, (p, q), c in ((0.45, (a, b), 0.98), (0.0, (b, a), 1.0)):
            with A.side(p, q):
                g = [A.op(o[0] if p == a else -o[0], *o[1:]) for o in gate]
                A.wall(M_ if street else B_, -L / 2 - (0.4 if p == a else 0), L / 2 + (0.4 if p == a else 0), FOUND if p == a else 0, h, (WALL if street else BRICK) * c, w, g)
                if p == a:
                    for o in g:
                        A.recess(B_, o, 0.45, RED * 1.1, DARK, w, pane=False)
                        A.band(B_, o, 0.25, RED * 1.08, w + 0.04)
                        A.bx("teja", -L / 2 - 0.4, L / 2 + 0.4, h, h + 0.18, -0.1, w + 0.12, TILE, "xXyYZz")
                        for u, k in ((o[0] - 0.95, 1), (o[0] + 0.95, -1)):             # the studded leaves, open inwards
                            A.bx("madera", *sorted((u, u + k * 0.09)), 0.05, 3.05, -1.0, -0.02, WOOD * 0.8, "xXzZY")
                else:
                    if not street:
                        A.bx("teja", -L / 2, L / 2, h, h + 0.16, -0.45, 0.1, TILE, "xXyYZz")
        if not street and L > 2.2 and m[0] < -2:                                       # the plaque on the west wall
            with A.side(b, a):
                A.bx("marmol", -0.6, 0.6, 2.3, 3.1, 0, 0.05, (0.93, 0.92, 0.88), "xXyYZ")
                for u, y in ((-0.7, 1.6), (0.0, 1.75), (0.75, 1.55), (0.4, 1.1)):
                    A.lat("barro", [(0.07, 0), (0.11, 0.18), (0.0, 0.18)], POT, 7, u, 0.14, y)
                    A.clump(u, y + 0.32, 0.18, 0.2, PLANT * r.uniform(1.2, 1.6), int(r.integers(99)), 5, 1.0)
    for x, z, t in ((-2.95, 6.85, 0.24), (-2.9, 7.6, 0.2), (-3.0, 8.3, 0.22), (2.1, 6.85, 0.24), (-1.2, 9.6, 0.2), (-1.3, 10.6, 0.24), (0.3, 10.95, 0.2)):
        A.lat("barro", [(t * 0.6, 0), (t, t * 1.4), (t * 0.8, t * 1.9), (t, t * 2.1), (0, t * 2.1)], POT * r.uniform(0.9, 1.08), 9, x, z, 0.03)
        A.clump(x, t * 2.1 + 0.35, z, r.uniform(0.35, 0.5), PLANT * r.uniform(1.0, 1.5), int(r.integers(999)), 7, r.uniform(1.0, 1.7))


def main():
    body()
    stair()
    courtyard()
    A.save(QID, vary=0.12, freq=0.5)


if __name__ == "__main__":
    main()
