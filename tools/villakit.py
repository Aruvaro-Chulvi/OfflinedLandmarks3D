"""
villakit: the parts that country houses and palaces share — shuttered windows with stone frames and hoods, ashlar joints,
sheet-lead and slate slopes with their seams, dormers, lanterns, urns, balconies — on top of archkit.

Author: Álvaro C. Chulvi (with AI assistance). In a wall, u runs along it, y up and w outwards, as in archkit.
"""
from __future__ import annotations

import math

import numpy as np

from archkit import add, bx, flat, lat, limb, op, recess, rect, slab, disc, ring, up

WH, GS, IR = np.array((0.92, 0.92, 0.90)), np.array((0.15, 0.17, 0.19)), np.array((0.15, 0.15, 0.16))
R = np.random.default_rng(1771)
STONE, JOINTS = "arenisca", False          # the material of the dressed stone; whether its joints are modelled (the game draws them)


def A_(p):
    return np.asarray(p, float)


def lerp(p, q, t):
    return A_(p) + (A_(q) - A_(p)) * t


def louvres(u, w, y, h, d=-0.12, c=WH):
    """Two louvred leaves at the back of an opening."""
    for t in (-1, 1):
        a, b = sorted((u + t * 0.02, u + t * w / 2))
        rect("madera", a, b, y, y + h, c * 0.80, d)
        for x0, x1 in ((a, a + 0.07), (b - 0.07, b)):
            bx("madera", x0, x1, y, y + h, d, d + 0.05, c, "xXZ")
        n = max(5, int(h / 0.17))
        for k in range(n):
            q = y + 0.06 + (h - 0.12) * k / n
            add("madera", [(a + 0.07, q, d + 0.045), (b - 0.07, q, d + 0.045), (b - 0.07, q + 0.1, d + 0.005), (a + 0.07, q + 0.1, d + 0.005)], c, (0, 0.4, 1))


def sash(u, w, y, h, d=-0.12, c=WH, rows=2, lights=2, glass=GS):
    """A glazed window: panes, frame and glazing bars."""
    rect("glass", u - w / 2, u + w / 2, y, y + h, glass * R.uniform(0.9, 1.5), d)
    for k in range(lights + 1):
        x = u - w / 2 + w * k / lights
        q = 0.035 if 0 < k < lights else 0.06
        bx("madera", max(x - q, u - w / 2), min(x + q, u + w / 2), y, y + h, d, d + 0.05, c, "xXZ")
    for k in range(rows + 1):
        q = y + h * k / rows
        rect("madera", u - w / 2, u + w / 2, max(q - 0.035, y), min(q + 0.035, y + h), c, d + 0.045)


def leaves(u, w, y, h, c=WH, open_=0.9):
    """The two louvred leaves folded back against the wall."""
    for t in (-1, 1):
        a, b = u + t * (w / 2 + 0.03), u + t * (w / 2 + 0.03 + w / 2 * open_)
        for q, k, n in ((0.1, 1.0, 1), (0.09, 0.8, -1)):
            add("madera", [(a, y, q - 0.03), (b, y, q + 0.12), (b, y + h, q + 0.12), (a, y + h, q - 0.03)], c * k, (0, 0, n))


def win(u, y, w, h, c, hood=False, fr=0.22, shut="louvre", mat=None, sill=True, d=0.14, rows=2, wood=WH):
    """A window with its stone frame, sill and hood. Returns its op(), for wall()."""
    o, mat = op(u, w, y, y + h, 0), mat or STONE
    c = A_(c)
    recess(mat, o, d, c * 0.95, GS)
    if shut == "louvre":
        louvres(u, w, y, h, -d + 0.02, wood)
    else:
        sash(u, w, y, h, -d + 0.02, wood, rows)
        if shut == "open":
            leaves(u, w, y, h, wood)
    if fr:
        for a, b in ((u - w / 2 - fr, u - w / 2), (u + w / 2, u + w / 2 + fr)):
            bx(mat, a, b, y - 0.05, y + h + fr, 0, 0.05, c * 1.03, "xXZY")
        bx(mat, u - w / 2, u + w / 2, y + h, y + h + fr, 0, 0.05, c * 1.03, "ZyY")
    if sill:
        bx(mat, u - w / 2 - fr - 0.1, u + w / 2 + fr + 0.1, y - 0.24, y - 0.05, 0, 0.17, c * 1.05, "xXZYy")
    if hood:
        bx(mat, u - w / 2 - fr, u + w / 2 + fr, y + h + fr, y + h + 0.52, 0, 0.09, c, "xXZ")
        bx(mat, u - w / 2 - 0.42, u + w / 2 + 0.42, y + h + 0.52, y + h + 0.66, 0, 0.28, c * 1.06, "xXZYy")
        bx(mat, u - w / 2 - 0.5, u + w / 2 + 0.5, y + h + 0.66, y + h + 0.76, 0, 0.36, c * 1.08, "xXZYy")
    return o


def courses(u0, u1, y0, y1, c, h=0.42, w=0.012, gaps=(), mat=None, k=0.74, t=0.022):
    """Fine joints of the ashlar; gaps = [(u0, u1, y0, y1)] left out (openings)."""
    if not JOINTS:
        return
    mat = mat or STONE
    y = y0 + h
    while y < y1 - 0.1:
        e = [u0]
        for g in sorted(gaps):
            if g[2] < y < g[3]:
                e += [g[0], g[1]]
        e.append(u1)
        for a, b in zip(e[::2], e[1::2]):
            if b > a + 0.02:
                rect(mat, a, b, y, y + t, A_(c) * k, w)
        y += h


def quoin(u0, u1, y0, y1, c, h=0.42, w=0.05, mat=None):
    mat = mat or STONE
    bx(mat, u0, u1, y0, y1, 0, w, c, "xXZ")
    courses(u0, u1, y0, y1, c, h, w + 0.006, mat=mat)


def lantern(u, y, c=(0.30, 0.31, 0.34)):
    c = A_(c)
    bx("hierro", u - 0.13, u + 0.13, y, y + 0.32, 0.1, 0.34, c, "xXZ")
    add("hierro", [(u - 0.17, y + 0.32, 0.38), (u + 0.17, y + 0.32, 0.38), (u, y + 0.52, 0.22)], c * 0.85, (0, 1, 1))


def seams(P, Q, n, c, mat="lead", r=0.028, rows=0):
    """The standing seams of a slope between its lower edge P and its upper edge Q (rows = cross joints)."""
    P, Q = A_(P), A_(Q)
    for k in range(1, n):
        limb(mat, lerp(P[0], P[1], k / n) + (0, 0.02, 0), lerp(Q[0], Q[1], k / n) + (0, 0.02, 0), r, r, c, 3)
    for k in range(1, rows):
        limb(mat, lerp(P[0], Q[0], k / rows) + (0, 0.02, 0), lerp(P[1], Q[1], k / rows) + (0, 0.02, 0), r, r, c, 3)


def slope(P, Q, c, n, nn, mat="lead", rows=0, seam=True, var=0.08):
    """A roof plane from the edge P up to the edge Q (each two points), in n sheets of slightly different tone."""
    for k in range(n):
        a, b, e, f = lerp(P[0], P[1], k / n), lerp(P[0], P[1], (k + 1) / n), lerp(Q[0], Q[1], (k + 1) / n), lerp(Q[0], Q[1], k / n)
        q = [a, b, e] if np.linalg.norm(e - f) < 1e-3 else [a, b, e, f]
        add(mat, q, np.clip(A_(c) * R.uniform(1 - var, 1 + var), 0, 1), nn)
    if seam:
        seams(P, Q, n, A_(c) * 0.8, mat, rows=rows)


def frame4(x0, z0, y0, x1, z1, y1, c, n=(10, 8), mat="lead", rows=0, skip=(), cx=0.0, cz=0.0, seam=True):
    """The four slopes between the rectangle ±x0 ±z0 at y0 and ±x1 ±z1 at y1."""
    R0 = [(-x0, z0), (x0, z0), (x0, -z0), (-x0, -z0)]; R1 = [(-x1, z1), (x1, z1), (x1, -z1), (-x1, -z1)]
    for i, nn in enumerate(((0, 1, 1), (1, 1, 0), (0, 1, -1), (-1, 1, 0))):
        if i in skip:
            continue
        j = (i + 1) % 4
        g = lambda r, y: (cx + r[0], y, cz + r[1])  # noqa: E731
        slope((g(R0[i], y0), g(R0[j], y0)), (g(R1[i], y1), g(R1[j], y1)), c, n[i % 2], nn, mat, rows, seam)


def hiproof(x0, x1, z0, z1, y, h, c, n=(10, 5), mat="lead", rows=3, over=0.0, seam=True, skip=()):
    """A hipped roof over a rectangle, its ridge along the longer side."""
    a, b = (x1 - x0) / 2 + over, (z1 - z0) / 2 + over
    k = min(a, b)
    frame4(a, b, y, a - k, b - k, y + h, c, n, mat, rows, skip, (x0 + x1) / 2, (z0 + z1) / 2, seam)


def urn(x, z, y, h, c, mat="stone", seg=9):
    k = h / 0.8
    lat(mat, [(0.13 * k, 0), (0.1 * k, 0.1 * k), (0.27 * k, 0.4 * k), (0.28 * k, 0.57 * k), (0.16 * k, 0.65 * k), (0.24 * k, 0.75 * k), (0.0, 0.8 * k)], A_(c), seg, x, z, y)


def rail(u0, u1, y, w, h=1.0, c=IR, step=0.16, mat="hierro", t=0.02, back=True):
    """An iron balcony railing in the plane w (back = its inner side too)."""
    n = max(2, int(round((u1 - u0) / step)))
    for k in range(n + 1):
        x = u0 + (u1 - u0) * k / n
        rect(mat, x - t, x + t, y, y + h, c, w)
        if back:
            add(mat, [(x - t, y, w - 0.01), (x + t, y, w - 0.01), (x + t, y + h, w - 0.01), (x - t, y + h, w - 0.01)], c, (0, 0, -1))
    for q in (y + 0.06, y + h - 0.05):
        bx(mat, u0, u1, q, q + 0.05, w - 0.03, w + 0.03, c, "zZyY")


def oculus(u, y, r, c, glass=GS, w=0.0, seg=18, mat="lead"):
    disc("glass", u, y, r, A_(glass) * 1.5, w + 0.03, seg)
    ring(mat, u, y, r, r * 1.3, c, w + 0.05, seg)


def pediment(u, hw, y, h, c, w=0.0, d=0.4, mat=None, t=0.16):
    """A small triangular pediment on a cornice."""
    c, mat = A_(c), mat or STONE
    bx(mat, u - hw, u + hw, y, y + t, w, w + d, c * 1.05, "xXZYy")
    flat(mat, [(u - hw + 0.1, y + t), (u + hw - 0.1, y + t), (u, y + h)], c * 0.95, w + d * 0.45)
    for s in (-1, 1):
        q = [(u + s * (hw - 0.02), y + t), (u, y + h), (u, y + h + t), (u + s * (hw + 0.06), y + 2 * t)]
        add(mat, [(a, b, w + d) for a, b in q], c * 1.05, (0, 0, 1))
        add(mat, [(q[3][0], q[3][1], w + d), (u, y + h + t, w + d), (u, y + h + t, w), (q[3][0], q[3][1], w)], c * 1.08, (s, 2, 0))
        add(mat, [(q[0][0], q[0][1], w + d), (q[1][0], q[1][1], w + d), (q[1][0], q[1][1], w), (q[0][0], q[0][1], w)], c * 0.8, (-s, -2, 0))
