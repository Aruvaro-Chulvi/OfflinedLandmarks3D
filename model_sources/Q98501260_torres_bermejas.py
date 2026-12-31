"""
Torres Bermejas (Q98501260), Granada — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the castle of the Mauror hill, facing the Alhambra (9th–13th centuries, rebuilt later). Public domain.

Plan from OpenStreetMap way 42675279 (© OpenStreetMap contributors, ODbL) and the PNOA orthophoto (IGN), which also
gives the terraces of the bastion; heights scaled on photographs of Wikimedia Commons (see meta.json); ground from the
IGN terrain model. The bastion looks to +Z (312.5°, the Albaicín).

    python model_sources/Q98501260_torres_bermejas.py   -> models/Q98501260/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import granadakit as G  # noqa: E402
import toledokit as T  # noqa: E402
from granadakit import BRICK, COBBLE, DARK, IRON, TILE, WATER, WHITE, WOOD, arr, rect_ring  # noqa: E402

from ground_fill import terrain_height  # noqa: E402

R = np.random.default_rng(1025)
TH = terrain_height("Q98501260")
TAP = arr((0.905, 0.80, 0.695))
PALE = arr((0.90, 0.81, 0.69))
BR = arr((0.85, 0.735, 0.625))
TOP = arr((0.86, 0.80, 0.70))
P_ = "plaster"


def low(ring):
    return min(float(TH(x, z)) for x, z in ring) - 2.5


def patch(L, y0, y1, n, seed, w=0.025):
    q = np.random.default_rng(seed)
    for _ in range(n):
        a, h = q.uniform(1.0, 3.2), q.uniform(0.4, 1.3)
        u, y = q.uniform(-L / 2, L / 2 - a), q.uniform(y0, y1 - h)
        A.rect("ladrill", u, u + a, y, y + h, BR * q.uniform(0.92, 1.1), w)


def tower(ring, y1, wins=None, seed=0, y0=None, crown=1.0, c=TAP):
    y0 = low(ring) if y0 is None else y0
    for i, (a, b, L) in enumerate(A.sides(ring)):
        with A.side(a, b):
            G.windows(P_, -L / 2, L / 2, y0, y1 + crown, c, (wins or {}).get(i, []), frame=BR, d=0.5, fmat="ladrill")
            for s in (-1, 1):                                # brick at the corners
                k = 0
                y = max(y0, -9.0)
                while y < y1:
                    w = 0.95 if k % 2 else 0.6
                    A.rect("ladrill", *sorted((s * L / 2, s * (L / 2 - w))), y, min(y + 0.85, y1 + crown), BR, 0.022)
                    y += 0.85; k += 1
            y = 0.6
            while y < y1:
                A.rect(P_, -L / 2 + 0.95, L / 2 - 0.95, y, y + 0.05, c * 0.84, 0.014)
                y += 1.7
            patch(L - 2, 0.3, y1 - 0.5, int(L / 3), seed * 9 + i)
            for _ in range(int(L * 0.9)):
                u, y = R.uniform(-L / 2 + 1, L / 2 - 1.1), 0.7 + 0.85 * int(R.integers(0, max(1, int(y1 / 0.85))))
                A.rect("stone", u, u + 0.13, y, y + 0.15, DARK * 2, 0.03)
            A.bx("ladrill", -L / 2, L / 2, y1 + crown, y1 + crown + 0.12, -0.5, 0.05, BR * 1.05, "xXzZYy")
    inner = [tuple(p) for p in A.grow(ring, -0.5)]
    for a, b, L in A.sides(inner):
        with A.side(b, a):
            A.rect(P_, -L / 2, L / 2, y1, y1 + crown + 0.05, c * 0.95)
    A.deck("stone", G.up_ring(ring), y1, TOP)


def towers():
    # sides in the order of A.sides(rect_ring): found by their middle, so that each window list is given by its side
    def w(ring, **k):
        out = {}
        for i, (a, b, L) in enumerate(A.sides(ring)):
            mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            cx, cz = sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring)
            s = ("e" if mx > cx else "w") if abs(mx - cx) * abs(ring[0][1] - ring[2][1]) > abs(mz - cz) * abs(ring[0][0] - ring[1][0]) else ("s" if mz > cz else "n")
            out[i] = k.get(s, [])
        return out
    c = rect_ring(-9.0, 8.5, -6.4, 4.4)
    tower(c, 18.6, w(c, s=[(-2.2, 13.6, 1.0, 1.9, 1), (3.4, 13.4, 1.0, 1.9, 1), (-3.0, 8.6, 0.9, 1.6, 1), (1.6, 8.8, 0.9, 1.6, 1), (6.2, 8.4, 0.9, 1.6, 1), (5.4, 3.6, 1.0, 2.0, 1), (-0.6, 3.0, 1.2, 2.4, 1)],
                         n=[(3.0, 9.6, 0.9, 1.5, 1), (-3.6, 14.4, 0.9, 1.5, 1), (0.4, 0.2, 1.4, 2.6, 1)],
                         e=[(-1.5, 6.2, 0.9, 1.5, 1), (1.6, 12.2, 0.9, 1.5, 1)], w=[(1.5, 12.6, 0.9, 1.5, 1)]), 1)
    t = rect_ring(-9.02, -4.7, -6.42, 4.42)                  # the taller block at its north-east end
    tower(t, 21.2, None, 2, y0=18.6)
    n = rect_ring(-24.3, -16.2, -1.2, 6.2)                   # the slender tower on the slope
    tower(n, 13.2, w(n, s=[(-1.2, 8.2, 0.8, 1.3, 1)], w=[(1.0, 3.2, 0.6, 1.1), (1.0, 9.0, 0.8, 1.3, 1)], e=[(0.8, 9.6, 0.8, 1.3, 1)], n=[(0.0, 6.4, 0.7, 1.2)]), 3, c=TAP * 1.01)
    e = rect_ring(16.4, 26.2, -1.1, 4.4)
    tower(e, 8.2, w(e, s=[(-2.0, 3.6, 0.9, 1.5, 1), (2.2, 3.8, 0.9, 1.5, 1)], n=[(1.0, 3.4, 0.9, 1.5, 1)]), 4)
    # the walls between them
    m = rect_ring(-16.2, -9.0, 2.6, 5.4)
    tower(m, 5.0, None, 5, crown=0.9)
    y0 = low(rect_ring(8.5, 16.4, 0.2, 3.0))                 # with its gate, right through
    gate = T.op("pointed", 0.0, 2.6, 0.0, 4.2, 7)
    for z, a, b in ((3.0, (8.5, 3.0), (16.4, 3.0)), (0.2, (16.4, 0.2), (8.5, 0.2))):
        with A.side(a, b):
            G.face(P_, -3.95, 3.95, y0, 6.6, TAP, 0, [gate])
            T.arch("ladrill", gate, 0.5, BR * 1.05, 0.05)
            if z > 1:
                T.reveal("ladrill", gate, 2.8, BR * 0.9, None, 0, sill=COBBLE)
    A.bx("stone", 8.5, 16.4, 6.6, 6.62, 0.2, 3.0, TOP, "Y")
    for z0, z1 in ((0.2, 0.7), (2.5, 3.0)):
        A.bx(P_, 8.5, 16.4, 6.6, 7.6, z0, z1, TAP, "zZY")


def terrace(ring, y, h=1.1, batter=0.0, c=TAP, floor=TOP, skip=(), seed=0, y0=None):
    """A terrace held by its walls, with a parapet."""
    y0 = low(ring) if y0 is None else y0
    out = [tuple(p) for p in A.grow(ring, batter)] if batter else ring
    for i, ((a, b, L), (p, q, M)) in enumerate(zip(A.sides(ring), A.sides(out))):
        if i in skip:
            continue
        n = (-(b[1] - a[1]), 0, b[0] - a[0])
        if batter:
            A.add(P_, [(p[0], y0, p[1]), (q[0], y0, q[1]), (b[0], y, b[1]), (a[0], y, a[1])], c, n)
        with A.side(a, b):
            if not batter:
                A.rect(P_, -L / 2, L / 2, y0, y, c)
                if L > 3:
                    patch(L, max(y0 + 2.5, y - 6), y, int(L / 3), seed + i)
            A.bx("ladrill", -L / 2, L / 2, y - 0.1, y + 0.12, 0, 0.12, BR, "ZYy")
            A.bx(P_, -L / 2, L / 2, y, y + h, -0.5, 0, c * 1.02, "xXzZ")
            A.bx("ladrill", -L / 2, L / 2, y + h, y + h + 0.12, -0.55, 0.05, BR * 1.06, "xXzZYy")
    A.deck("stone", G.up_ring(ring), y, floor)


def bastion():
    a = np.linspace(math.pi, 0, 11)
    sal = [(4.4 + 5.6 * math.cos(t), 21.0 + 5.6 * math.sin(t)) for t in a]
    terrace([(-14.2, 5.4), (-14.2, 12.0), (-12.6, 15.0), (9.4, 13.6), (9.4, 4.4), (-9.0, 4.4), (-9.0, 5.4)], 1.0, 1.2, seed=60)
    # the paler terrace laid on it
    A.bx("stone", -9.6, 8.6, 1.0, 1.35, 6.0, 12.4, PALE * 1.03, "xXzZY")
    terrace([(-1.2, 14.3)] + sal + [(10.0, 13.55)], -1.2, 1.1, 0.9, seed=70)
    k = [(24.5 + 5.0 * math.cos(t), 8.8 + 4.6 * math.sin(t)) for t in np.linspace(-0.9, math.pi / 2, 7)]
    terrace([(10.0, 4.4)] + [(26.2, 4.4)] + k + [(10.0, 14.6)], -0.4, 1.1, seed=80)
    for i in range(7):                                       # the steps up to the middle terrace
        A.bx("ladrill", 10.5, 12.3, -0.4, -0.4 + (i + 1) * 0.2, 12.2 - i * 0.35, 12.55 - i * 0.35, BR * 1.05, "xXzZY")


def main():
    towers(); bastion()
    A.save("Q98501260", [(-24.5, -1.4), (-24.5, 6.4), (-14.4, 6.4), (-14.4, 12.2), (-12.7, 15.2), (-1.4, 14.6), (-1.4, 21.0), (0.4, 25.2), (4.4, 26.9), (8.4, 25.2), (10.2, 21.0), (10.3, 14.8), (24.6, 13.7), (28.4, 11.8), (29.8, 8.8), (27.8, 5.0), (26.4, 4.4), (26.4, -1.3), (16.2, -1.3), (16.2, 0.0), (8.7, 0.0), (8.7, -6.6), (-9.2, -6.6), (-9.2, 2.4), (-16.0, 2.4), (-16.0, -1.4)], vary=0.14, freq=0.09)


if __name__ == "__main__":
    main()
