"""Pieces shared by the old buildings of Granada: walls with recessed openings, tiled roofs with their wooden eaves,
rammed-earth bodies and merlons (Offlined, Álvaro C. Chulvi; CC BY 4.0). Used on top of archkit."""
from __future__ import annotations

import math

import numpy as np

import archkit as A
import toledokit as T

arr = np.array
TILE = arr((0.735, 0.585, 0.465))
WOOD = arr((0.40, 0.31, 0.245))
DARK = arr((0.13, 0.11, 0.10))
WHITE = arr((0.93, 0.92, 0.88))
BRICK = arr((0.85, 0.725, 0.60))
COBBLE = arr((0.66, 0.645, 0.61))
IRON = arr((0.14, 0.14, 0.15))
WATER = arr((0.24, 0.40, 0.40))
R = np.random.default_rng(1492)


def rect_ring(x0, x1, z0, z1):
    return [(x0, z1), (x1, z1), (x1, z0), (x0, z0)]


def up_ring(ring):
    return ring if A.ring_area(ring) > 0 else ring[::-1]


def sides(ring):
    """The sides of a plan, in its own order whichever way it goes: (a, b, L, u-ready)."""
    return list(A.sides(ring))


def body(ring, y0, y1, mat, c, top=None, tmat="stone", skip=()):
    for i, (a, b, L) in enumerate(A.sides(ring)):
        if i in skip:
            continue
        with A.side(a, b):
            A.rect(mat, -L / 2, L / 2, y0, y1, c)
    if top is not None:
        A.deck(tmat, up_ring(ring), y1, top)


def lifts(ring, y0, y1, step, c, w=0.02, t=0.05):
    """The lines of the rammed-earth lifts round a body."""
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            y = y0
            while y < y1 - 0.3:
                A.rect("plaster", -L / 2, L / 2, y, y + t, c, w)
                y += step


def merlons(ring, y, c, mat="plaster", h=1.0, wd=0.95, gap=0.6, th=0.5, cap=0.18, skip=()):
    """Merlons along the edges of a plan, on a low parapet."""
    for i, (a, b, L) in enumerate(A.sides(ring)):
        if i in skip:
            continue
        with A.side(a, b):
            n = max(2, round((L + gap) / (wd + gap)))
            g = (L - n * wd) / (n - 1) if n > 1 else 0
            for k in range(n):
                u = -L / 2 + k * (wd + g)
                A.bx(mat, u, u + wd, y, y + h, -th, 0, c, "xXzZ")
                P = [(u, y + h, 0), (u + wd, y + h, 0), (u + wd, y + h, -th), (u, y + h, -th)]
                e = [(u + 0.12, y + h + cap, -0.12), (u + wd - 0.12, y + h + cap, -0.12), (u + wd - 0.12, y + h + cap, -th + 0.12), (u + 0.12, y + h + cap, -th + 0.12)]
                A.up("stone", e, c * 0.97)
                for j in range(4):
                    A.up("stone", [P[j], P[(j + 1) % 4], e[(j + 1) % 4], e[j]], c * 0.97)


def ragged(a, b, y, t, c, mat, amp=0.8, step=1.6):
    """The worn head of a wall."""
    L = math.dist(a, b)
    with A.side(a, b):
        u = -L / 2
        while u < L / 2 - 0.5:
            w = min(step * R.uniform(0.6, 1.4), L / 2 - u)
            h = R.uniform(0, amp)
            if h > 0.15:
                A.bx(mat, u, u + w, y - 0.02, y + h, -t, 0, c * R.uniform(0.94, 1.03), "xXzZY")
            u += w


def face(mat, u0, u1, y0, y1, c, w, ops):
    """A wall face with toledokit openings that stand on its foot."""
    ops = sorted(ops, key=lambda o: o["u"])
    cut = [u0] + [(a["u"] + b["u"]) / 2 for a, b in zip(ops, ops[1:])] + [u1]
    if not ops:
        A.rect(mat, u0, u1, y0, y1, c, w)
    for o, a, b in zip(ops, cut, cut[1:]):
        Q = T.outline(o)
        P = [p for i, p in enumerate(Q) if i == 0 or math.dist(p, Q[i - 1]) > 1e-6]
        P[0], P[-1] = (P[0][0], y0), (P[-1][0], y0)
        A.flat(mat, [(a, y0)] + P + [(b, y0), (b, y1), (a, y1)], c, w)


def windows(mat, u0, u1, y0, y1, c, wins, frame=None, d=0.3, pane=DARK, pmat="stone", top=None, fmat="stone"):
    """A wall with windows [(u, sill, width, height[, round])], recessed; frame = the colour of a band round them."""
    ops = []
    for q in wins:
        u, y, w, h = q[:4]
        ops.append(A.op(u, w, y, y + h, w / 2 if len(q) > 4 and q[4] else 0))
    A.wall(mat, u0, u1, y0, y1, c, 0.0, ops, top=top)
    for o in ops:
        A.recess(mat, o, d, arr(c) * 0.8, pane, pmat=pmat)
        if frame is not None:
            A.band(fmat, o, 0.14, frame, 0.03)


def roof(P, y, h, inset=(None, None), c=TILE, over=0.5, eave=True, step=0.55, y_soffit=None, wood=WOOD):
    """A tiled roof on the quad P (A-B, D-C the long eaves), grown by over metres, with its wooden soffit and rafters."""
    Q = [arr(p, float) for p in P]
    e, f = (Q[1] - Q[0]) / np.linalg.norm(Q[1] - Q[0]), (Q[3] - Q[0]) / np.linalg.norm(Q[3] - Q[0])
    o0, o1 = (over if inset[0] is None or inset[0] > 0 else over * 0.4), (over if inset[1] is None or inset[1] > 0 else over * 0.4)
    q = [Q[0] - e * o0 - f * over, Q[1] + e * o1 - f * over, Q[2] + e * o1 + f * over, Q[3] - e * o0 + f * over]
    r0, r1 = A.hip("teja", [tuple(p) for p in q], y, h, c * R.uniform(0.96, 1.04), inset)
    if math.dist(r0, r1) > 0.5:
        A.limb("teja", (r0[0], y + h, r0[1]), (r1[0], y + h, r1[1]), 0.14, 0.14, c * 1.07, 4)
    ring = [tuple(p) for p in q]
    for i, (a, b, L) in enumerate(A.sides(ring)):
        with A.side(a, b):
            A.bx("madera" if eave else "teja", -L / 2, L / 2, y - 0.14, y + 0.02, -over, 0.0, wood if eave else c * 0.9, "xXZy")
            if eave:
                n = int((L - 2 * over) / step)
                for k in range(n + 1):
                    u = -L / 2 + over + k * (L - 2 * over) / max(1, n)
                    A.bx("madera", u - 0.06, u + 0.06, y - 0.3, y - 0.14, -over, -0.06, wood * 0.85, "xXZy")
    return r0, r1


def gable(a, b, y, h, c, mat="plaster"):
    """The triangle under a gabled roof end between a and b."""
    L = math.dist(a, b)
    with A.side(a, b):
        A.add(mat, [(-L / 2, y, 0), (L / 2, y, 0), (0, y + h, 0)], c, (0, 0, 1))


def pot_vine(x, z, y0, y1, c, seed):
    A.limb("madera", (x, y0, z), (x + 0.1, y1, z), 0.09, 0.05, (0.40, 0.33, 0.26), 4)
    q = np.random.default_rng(seed)
    for k in range(5):
        A.clump(x + q.normal(0, 0.9), y1 + q.uniform(-0.4, 0.3), z + q.normal(0, 0.9), q.uniform(0.5, 0.9), arr(c) * q.uniform(0.85, 1.15), seed + k, 4, 0.5)
