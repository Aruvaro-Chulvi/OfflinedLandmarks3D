"""Pieces of Ottoman architecture on top of archkit: lead domes, half domes on their rings of windows, exedrae, turrets,
minarets with their galleries, arcades of two-coloured pointed arches under domes, lattice windows, trees and people.

Everything is drawn where archkit's local axes stand (see `at` and `side`). Angles in degrees from +Z towards +X."""
import math

import numpy as np

import archkit as A
from archkit import add, at, bx, limb, op
from meshkit import Mesh, crumple, lathe, noise3

C3 = lambda *c: np.array(c, float)                              # noqa: E731
RN = np.random.default_rng(1550)
STONE, SHADE, TRIM = C3(0.725, 0.715, 0.685), C3(0.565, 0.555, 0.525), C3(0.81, 0.80, 0.77)
LEAD, LEAD_D = C3(0.47, 0.50, 0.535), C3(0.36, 0.385, 0.42)
GRILLE, GLASS, GOLD = C3(0.40, 0.42, 0.42), C3(0.115, 0.13, 0.145), C3(0.88, 0.68, 0.26)
MARBLE, RED, WOOD = C3(0.82, 0.81, 0.77), C3(0.62, 0.42, 0.35), C3(0.24, 0.16, 0.11)
WALL = "sillares"
sin, cos, PI = lambda a: math.sin(math.radians(a)), lambda a: math.cos(math.radians(a)), math.pi


def facet(x, z, a, r):
    """Local axes on a round wall about (x, z): facing a, w = 0 at the distance r."""
    return at(a, x + r * sin(a), z + r * cos(a))


def alem(x, y, z, s=1.0, crescent=True):
    """The gilded finial: stacked balls and the crescent, about 3.4 s metres high."""
    if s < 0.45:                                                # the small ones: two balls and a spike
        A.lat("gilt", [(0.34 * s, -0.2 * s), (0.10 * s, 0.1 * s), (0.4 * s, 0.6 * s), (0.10 * s, 1.1 * s), (0.28 * s, 1.5 * s), (0.0, 3.0 * s)], GOLD, 5, x, z, y)
        return
    A.lat("gilt", [(0.30 * s, -0.25 * s), (0.10 * s, 0.05 * s), (0.36 * s, 0.45 * s), (0.10 * s, 0.85 * s), (0.27 * s, 1.15 * s), (0.08 * s, 1.5 * s), (0.18 * s, 1.75 * s), (0.05 * s, 2.0 * s), (0.04 * s, 2.35 * s)], GOLD, 6, x, z, y)
    if not crescent:
        return
    n = 6
    P = [(t, 0.52 * s * math.sin(t), 2.85 * s - 0.52 * s * math.cos(t), 0.13 * s * math.cos(t / 2.55 * PI / 2)) for t in np.linspace(-2.5, 2.5, n + 1)]
    for (_, u0, y0, t0), (_, u1, y1, t1) in zip(P, P[1:]):
        k0, k1 = (1 - t0 / (0.52 * s)), (1 - t1 / (0.52 * s))
        c = 2.85 * s
        for q in (1, -1):
            add("gilt", [(x + u0, y + y0, z + 0.03 * q), (x + u1, y + y1, z + 0.03 * q), (x + u1 * k1, y + c + (y1 - c) * k1, z + 0.03 * q), (x + u0 * k0, y + c + (y0 - c) * k0, z + 0.03 * q)], GOLD, (0, 0, q))


def dome(x, z, y, R, H, seg=24, rings=6, fin=0.3, a0=0.0, a1=360.0, c=None, ribs=0, lip=0.12):
    """A lead dome (or part of one) on its little kerb, its sheets slightly different, with standing seams (ribs of them)."""
    c = LEAD if c is None else c
    full = a1 - a0 > 359
    n = seg if full else max(4, int(round(seg * (a1 - a0) / 360)))
    T = np.radians(np.linspace(a0, a1, n + 1))
    P = [(R + lip, y - 0.02), (R + lip, y + 0.1)] + [(R * math.cos(t), y + 0.1 + H * math.sin(t)) for t in np.linspace(0, PI / 2, rings + 1)]
    V, F, C = [], [], []
    q = np.random.default_rng(int(abs(x * 31 + z * 17 + R * 7)) + 1)
    for i in range(n):
        k = q.uniform(0.92, 1.07)
        for j, ((r0, y0), (r1, y1)) in enumerate(zip(P, P[1:])):
            p = [(x + r * math.sin(t), h, z + r * math.cos(t)) for r, h, t in ((r0, y0, T[i]), (r0, y0, T[i + 1]), (r1, y1, T[i + 1]), (r1, y1, T[i]))]
            p = p if r1 > 1e-3 else p[:3]
            o = len(V)
            V += p; F += [(o, o + m, o + m + 1) for m in range(1, len(p) - 1)]
            C += [c * k * (0.82 if j < 1 else q.uniform(0.97, 1.03))] * len(p)
    A.mesh("lead", Mesh(np.array(V), F, np.clip(np.array(C), 0, 1)))
    if ribs:
        m = ribs if full else ribs + 1
        for i in range(m):
            t = math.radians(a0 + (a1 - a0) * i / ribs)
            Q = [(x + (r + 0.03) * math.sin(t), h + 0.03, z + (r + 0.03) * math.cos(t)) for r, h in P[2:-1]]
            g, e = 0.016 * R ** 0.5 + 0.045, np.array((math.cos(t), 0, -math.sin(t)))
            for a, b in zip(Q, Q[1:]):                          # a standing seam: two sloping faces
                a, b = np.array(a), np.array(b)
                up_ = np.cross(b - a, e)
                up_ = up_ / np.linalg.norm(up_) * (g if up_[1] >= 0 else -g)
                if R < 6.5:                                     # on the small domes, just its dark line
                    add("lead", [a - e * g * 0.7, b - e * g * 0.7, b + e * g * 0.7, a + e * g * 0.7], c * 0.72, up_)
                    continue
                for s in (1, -1):
                    add("lead", [a + e * g * s - up_ * 0.3, b + e * g * s - up_ * 0.3, b + up_, a + up_], c * (0.86 if s > 0 else 0.74), e * s + up_ / g)
    if fin:
        alem(x, y + 0.1 + H, z, fin, fin > 0.25)


def window(u, y0, y1, w, d=0.35, frame=0.16, rise=0.62, bars=True, c=None, fw=0.05, n=4, mat=None, hole=True, w0=0.0):
    """An arched window with its pierced lattice; returns its opening for `wall` (hole=False: laid on a finished wall)."""
    o = op(u, w, y0, y1, w * rise)
    c = STONE if c is None else c
    if hole:
        A.recess(mat or WALL, o, d, c * 0.86, GRILLE * RN.uniform(0.88, 1.1), w0, pane=True, pmat="piedra", n=n)
        wb = w0 - d + 0.03
    else:
        A.flat("piedra", A.shape(o, 0, n), GRILLE * RN.uniform(0.88, 1.1), w0 + 0.03); wb = w0 + 0.05
    if bars:                                                    # the plaster tracery and the dark glass between it
        m = max(2, int(w / 0.55))
        for i in range(1, m):
            v = u - w / 2 + w * i / m
            A.rect("glass", v - 0.045, v + 0.045, y0 + 0.12, y1 - w * rise * 0.55, GLASS, wb)
        for y in np.arange(y0 + 0.5, y1 - w * rise * 0.6, 0.62):
            A.rect("glass", u - w / 2 + 0.1, u + w / 2 - 0.1, y - 0.035, y + 0.035, GLASS, wb + 0.01)
    if frame:
        A.band("piedra", o, frame, TRIM, w0 + fw, n=n)
    return o


def low_window(u, y0, y1, w, tymp=True, c=None, d=0.35, w0=0.0):
    """A lower window: a square one with its iron grille under a pointed relieving arch. Returns the opening."""
    o = op(u, w, y0, y1, 0)
    c = STONE if c is None else c
    A.recess(WALL, o, d, c * 0.8, GLASS, w0, pane=True, pmat="glass")
    for i in range(1, 4):
        v = u - w / 2 + w * i / 4
        A.rect("hierro", v - 0.03, v + 0.03, y0, y1, C3(0.07, 0.07, 0.08), w0 - 0.12)
    for i in range(1, 5):
        y = y0 + (y1 - y0) * i / 5
        A.rect("hierro", u - w / 2, u + w / 2, y - 0.03, y + 0.03, C3(0.07, 0.07, 0.08), w0 - 0.11)
    A.band("piedra", o, 0.2, TRIM, w0 + 0.06)
    if tymp:
        t = op(u, w + 0.3, y1 + 0.25, y1 + 0.25 + w * 0.72, w * 0.7)
        A.flat("piedra", A.shape(t, 0, 4), SHADE * 1.05, w0 + 0.03); A.band("piedra", t, 0.17, TRIM * 0.97, w0 + 0.07, n=4)
    return o


def drum(x, z, y0, y1, R, n, w, h0, h1, a0=0.0, a1=360.0, butt=0.0, by=None, c=None, cor=0.3, bars=True, mat=None, bw=0.42):
    """A polygonal drum: one arched window in each of its n faces, buttresses between them (butt = how far they stand out)."""
    c = STONE if c is None else c
    mat = mat or WALL
    da = (a1 - a0) / n
    ap = R * cos(da / 2)
    half = R * sin(da / 2)
    full = a1 - a0 > 359
    for i in range(n):
        with facet(x, z, a0 + da * (i + 0.5), ap):
            o = window(0, h0, h1, w, 0.32, 0.13, bars=bars, c=c, n=3, mat=mat)
            A.wall(mat, -half, half, y0, y1, c, 0, [o], 3); A.cornice("piedra", -half - 0.02, half + 0.02, y1 - 0.45, 0.45, cor, TRIM)
    if butt:
        b1 = by or (h1 + 0.3)
        for i in range(n if full else n + 1):
            with facet(x, z, a0 + da * i, R):
                t = min(bw, half * 0.42)
                bx(mat, -t, t, y0, b1, -0.3, butt, c * 1.02, "xXZ")
                add("lead", [(-t - 0.06, b1, butt + 0.08), (t + 0.06, b1, butt + 0.08), (t + 0.06, b1 + butt * 0.8, -0.1), (-t - 0.06, b1 + butt * 0.8, -0.1)], LEAD, (0, 1, 1))
                for s in (-1, 1):
                    add(mat, [(s * t, b1, butt), (s * t, b1, -0.1), (s * t, b1 + butt * 0.8, -0.1)], c * 0.95, (s, 0, 0))


def half_dome(x, z, y0, R, a, n, w, h0, h1, yc, H, seg=44, ribs=14, butt=0.55, exedrae=(), c=None, mat=None, bw=0.42):
    """A half dome facing a on its ring of windows; exedrae = [(angle off the axis, radius, y0, windows, h0, h1, top, H)]."""
    drum(x, z, y0, yc, R, n, w, h0, h1, a - 90, a + 90, butt, c=c, mat=mat, bw=bw)
    dome(x, z, yc, R - 0.15, H, seg, 7, 0, a - 90, a + 90, ribs=ribs)
    for da, r, b0, m, k0, k1, top, h in exedrae:
        ex, ez = x + (R - 0.5) * sin(a + da), z + (R - 0.5) * cos(a + da)
        drum(ex, ez, b0, top, r, m, min(1.1, r * 0.3), k0, k1, a + da - 90, a + da + 90, 0.3, c=c, cor=0.22, bars=False)
        dome(ex, ez, top, r - 0.1, h, 20, 5, 0, a + da - 90, a + da + 90, ribs=6)


def turret(x, z, y0, y1, r, H, fin=0.4, win=True, seg=8, ribs=8, c=None, mids=()):
    """An octagonal tower with its ribbed lead cap: the weights over the great piers and at the corners."""
    c = STONE if c is None else c
    A.prism(WALL, r, r, y0, y1, c, seg, x, z, caps="")
    for y in (*mids, y1 - 0.4):
        A.prism("piedra", r + 0.16, r + 0.3, y, y + 0.22, TRIM, seg, x, z); A.prism("piedra", r + 0.3, r + 0.3, y + 0.22, y + 0.42, TRIM, seg, x, z)
    if win:
        for i in range(seg):
            with facet(x, z, 360 * (i + 0.0) / seg, r):
                window(0, y1 - 2.6, y1 - 1.0, 0.75, hole=False, frame=0.1, bars=False, n=3)
    dome(x, z, y1, r / cos(180 / seg) * 0.98, H, seg * 2, 5, fin, ribs=ribs)


def minaret(x, z, y0, hb, yb, balconies, yt, ytop, r, fin=0.6, c=None, foot=2.4, seg=16):
    """A pencil minaret: square or polygonal foot (half side hb up to yb), fluted shaft, galleries on stalactites, lead cone."""
    c = STONE if c is None else c
    A.prism(WALL, hb, hb, y0, yb, c, 8, x, z, caps=""); A.prism("piedra", hb + 0.2, hb + 0.2, yb - 0.35, yb, TRIM, 8, x, z)
    A.prism(WALL, hb * 0.97, r * 1.04, yb, yb + foot, c, seg, x, z, caps=""); A.prism("piedra", r * 1.12, r * 1.12, yb + foot, yb + foot + 0.35, TRIM, seg, x, z)
    y = yb + foot + 0.35
    q = np.random.default_rng(int(abs(x * 3 + z)) + 5)

    def shaft(ya, yc, r):
        m = seg * 2
        for lo, hi in zip(np.linspace(ya, yc, 3), np.linspace(ya, yc, 3)[1:]):
            t = q.uniform(0.95, 1.04)
            for k in range(m):
                a, b = 2 * PI * k / m, 2 * PI * (k + 1) / m
                ra, rb = (r, r * 0.95) if k % 2 == 0 else (r * 0.95, r)
                add(WALL, [(x + ra * math.sin(a), lo, z + ra * math.cos(a)), (x + rb * math.sin(b), lo, z + rb * math.cos(b)), (x + rb * math.sin(b), hi, z + rb * math.cos(b)), (x + ra * math.sin(a), hi, z + ra * math.cos(a))],
                    c * t * (1.0 if k % 2 == 0 else 0.94), (math.sin((a + b) / 2), 0, math.cos((a + b) / 2)))
    for yg in balconies:
        shaft(y, yg - 1.9, r)
        R = r + 1.0
        for k, (d0, h0, d1, h1) in enumerate(((0.02, -1.9, 0.5, -1.15), (0.5, -1.1, 1.0, -0.3))):        # two rows of stalactites
            m = seg
            for i in range(m):
                a, b, e = (2 * PI * (i + s + 0.5 * (k % 2)) / m for s in (0, 0.5, 1))
                p = lambda d, t, h: (x + (r + d) * math.sin(t), yg + h, z + (r + d) * math.cos(t))              # noqa: E731, B023
                for s0, s1 in ((a, b), (b, e)):
                    top0, top1 = (p(d1, s0, h1), p(d1 * 0.72, s1, h1)) if s0 == a else (p(d1 * 0.72, s0, h1), p(d1, s1, h1))
                    add("piedra", [p(d0 * 0.7, s0, h0), p(d0 * 0.7, s1, h0), top1, top0], TRIM * (0.93 if s0 == a else 0.80), (math.sin((s0 + s1) / 2), -0.8, math.cos((s0 + s1) / 2)))
            A.lat("piedra", [(r + d1 * 0.7, yg + h1), (r + d1, yg + h1), (r + d1, yg + h1 + 0.08)], SHADE, seg, x, z)
        A.lat("piedra", [(R - 0.1, yg - 0.3), (R + 0.08, yg - 0.25), (R + 0.08, yg)], TRIM, seg, x, z)
        A.lat("piedra", [(R, yg), (R, yg + 1.05), (R + 0.05, yg + 1.05), (R + 0.05, yg + 1.2), (R - 0.14, yg + 1.2), (R - 0.14, yg + 0.05), (r * 0.9, yg + 0.05)], TRIM, seg, x, z)
        for k in range(seg):                                    # the pierced panels of the parapet
            with facet(x, z, 360 * (k + 0.5) / seg, R * cos(180 / seg)):
                A.rect("glass", -0.2, 0.2, yg + 0.3, yg + 0.85, C3(0.27, 0.27, 0.26), 0.03)
        with facet(x, z, 0, r * 0.93):
            A.rect("madera", -0.3, 0.3, yg + 0.05, yg + 1.9, WOOD, 0.05)
        y, r = yg + 0.05, r * 0.94
    shaft(y, yt - 0.4, r)
    A.lat("piedra", [(r * 0.97, yt - 0.5), (r * 1.18, yt - 0.15), (r * 1.18, yt)], TRIM, seg, x, z)
    n = seg
    for ya, yc, ra, rb in ((yt, yt + 0.35 * (ytop - yt), r * 1.16, r * 0.76), (yt + 0.35 * (ytop - yt), ytop, r * 0.76, 0.05)):
        for k in range(n):
            a, b = 2 * PI * k / n, 2 * PI * (k + 1) / n
            add("lead", [(x + ra * math.sin(a), ya, z + ra * math.cos(a)), (x + ra * math.sin(b), ya, z + ra * math.cos(b)), (x + rb * math.sin(b), yc, z + rb * math.cos(b)), (x + rb * math.sin(a), yc, z + rb * math.cos(a))], LEAD_D * q.uniform(0.92, 1.1), (math.sin((a + b) / 2), 0.2, math.cos((a + b) / 2)))
    alem(x, ytop - 0.1, z, fin)


def voussoirs(o, t, w, n=11, c1=None, c2=None, k=0.62):
    """The arch stones, light and red by turns."""
    c1, c2 = MARBLE if c1 is None else c1, RED if c2 is None else c2
    u, W, y0, ap, r = o
    I, E = A.curve(W, ap, r, u, 12), A.curve(W + 2 * t, ap + t, r * (W + 2 * t) / W, u, 12)

    def at_(P, f):
        L = np.concatenate([[0], np.cumsum([math.dist(a, b) for a, b in zip(P, P[1:])])])
        return tuple(np.interp(f * L[-1], L, [p[i] for p in P]) for i in (0, 1))
    for i in range(n):
        f0, f1 = i / n, (i + 1) / n
        A.flat("piedra", [at_(I, f0), at_(E, f0), at_(E, f1), at_(I, f1)], (c1 if i % 2 == 0 else c2) * RN.uniform(0.95, 1.04), w)


def pillar(u, w, y0, y1, r=0.34, c=None, seg=None):
    """A marble column with its base, bronze collars and stalactite capital."""
    c = MARBLE if c is None else c
    if r < 0.19:                                                # a colonnette
        A.lat("piedra", [(r * 1.25, y0), (r, y0 + 0.15), (r * 0.95, y1 - 0.3), (r * 1.6, y1)], c, 6, u, w)
        return
    if r < 0.3:                                                 # the slight ones of the galleries
        bx("piedra", u - r * 1.5, u + r * 1.5, y0, y0 + 0.24, w - r * 1.5, w + r * 1.5, MARBLE * 0.95, "xXzZY")
        A.lat("piedra", [(r, y0 + 0.24), (r * 0.9, y1 - 0.6), (r * 1.15, y1 - 0.5), (r * 1.6, y1 - 0.14)], c, 7, u, w)
        bx("piedra", u - r * 1.65, u + r * 1.65, y1 - 0.14, y1, w - r * 1.65, w + r * 1.65, MARBLE, "xXzZy")
        return
    seg = seg or 10
    bx("piedra", u - r * 1.6, u + r * 1.6, y0, y0 + 0.28, w - r * 1.6, w + r * 1.6, MARBLE * 0.95, "xXzZY")
    A.lat("piedra", [(r * 1.35, y0 + 0.28), (r * 1.3, y0 + 0.5), (r * 1.02, y0 + 0.58), (r * 0.9, y1 - 0.95)], c, seg, u, w)
    A.lat("piedra", [(r * 1.0, y1 - 0.95), (r * 1.05, y1 - 0.8), (r * 1.2, y1 - 0.72), (r * 1.25, y1 - 0.5), (r * 1.5, y1 - 0.42), (r * 1.6, y1 - 0.18)], MARBLE, 8, u, w)
    bx("piedra", u - r * 1.65, u + r * 1.65, y1 - 0.18, y1, w - r * 1.65, w + r * 1.65, MARBLE, "xXzZy")


def arcade(L, n, y0, ys, ap, top, depth=0.75, c=None, r=0.34, cols=None, ends=(True, True), two=True, cor=0.3, vs=11):
    """n pointed arches along −L/2 … L/2 in the plane w = 0 with their columns (springing ys, crowns ap, wall top)."""
    c = MARBLE * 0.96 if c is None else c
    g = L / n
    us = [-L / 2 + g * (i + 0.5) for i in range(n)]
    W = g - 2 * r * 1.35
    ops = [op(u, W, ys, ap, max(ap - ys, W / 2 * 1.02)) for u in us]
    for s, w in ((1, 0.0), (-1, -depth)):                       # the wall over the arches, both faces
        if s > 0:
            A.wall("piedra", -L / 2, L / 2, ys, top, c, w, ops, 6)
        else:
            with at(180, 0, -depth):
                A.wall("piedra", -L / 2, L / 2, ys, top, c * 0.8, 0, ops, 6)
    for i, o in enumerate(ops):
        P = A.curve(W, o[3], o[4], o[0], 6)
        for k, (a, b) in enumerate(zip(P, P[1:])):              # the soffit
            m = ((a[0] + b[0]) / 2 - o[0], (a[1] + b[1]) / 2 - ys)
            add("piedra", [(a[0], a[1], 0), (b[0], b[1], 0), (b[0], b[1], -depth), (a[0], a[1], -depth)], (c if k % 2 else RED * 1.05 if two else c) * 0.86, (-m[0], -abs(m[1]) - 0.1, 0))
        if two:
            voussoirs(o, 0.42, 0.04, vs)
        A.rect("hierro", o[0] - W / 2, o[0] + W / 2, ys + 0.25, ys + 0.33, C3(0.2, 0.2, 0.2), -depth / 2)          # the tie rods
    if cor:
        A.cornice("piedra", -L / 2, L / 2, top - 0.45, 0.45, cor, TRIM)
    for i in range(0 if ends[0] else 1, n + 1 if ends[1] else n):
        cc = None if cols is None else cols[i % len(cols)]
        pillar(-L / 2 + g * i, -depth / 2, y0, ys, r, cc)


def pierced(L, y, h=1.0, w=0.0, step=2.9):
    """A parapet of pierced stone panels between posts."""
    n = max(1, int(round(L / step)))
    g = L / n
    bx("piedra", -L / 2, L / 2, y, y + 0.16, w - 0.2, w, TRIM, "zZY"); bx("piedra", -L / 2, L / 2, y + h - 0.16, y + h, w - 0.22, w + 0.03, TRIM, "zZYy")
    for i in range(n + 1):
        u = min(max(-L / 2 + g * i, -L / 2 + 0.14), L / 2 - 0.14)
        bx("piedra", u - 0.14, u + 0.14, y, y + h + 0.12, w - 0.24, w + 0.05, TRIM, "xXzZY")
    for i in range(n):
        u = -L / 2 + g * i
        for k in range(1, 5):
            v = u + g * k / 5
            bx("piedra", v - 0.07, v + 0.07, y + 0.16, y + h - 0.16, w - 0.1, w - 0.1, TRIM * 0.95, "zZ")


def portal(W, y0, top, w, arch, door, c=None, niche=0.9, insc=True, mat=None):
    """A tall gate: a stalactite niche in a moulded frame over its door, with the gilt inscription."""
    c = STONE * 1.04 if c is None else c
    mat = mat or WALL
    o = op(0, W * 0.5, y0, arch, W * 0.42)
    A.wall(mat, -W / 2, W / 2, min(y0, 0) - 3, top, c, w, [o], 6)
    A.recess("piedra", o, niche, c * 0.85, c * 0.78, w, pane=True, pmat="piedra", n=6)
    A.band("piedra", op(0, W * 0.72, y0, top - 1.0, 0), 0.24, TRIM, w + 0.1); A.band("piedra", o, 0.2, TRIM, w + 0.06, n=6)
    k = o[1] / 2                                                # rows of stalactites in the head of the niche
    ys = arch - o[4]
    for j in range(5):
        f = j / 5
        y, h = ys + o[4] * f * 0.92, o[4] * 0.17
        half = k * (1 - f ** 1.6) * 0.94
        m = max(1, 7 - j - (j > 2))
        for i in range(m):
            u = -half + 2 * half * (i + 0.5) / m
            t = half / m
            A.flat("piedra", [(u - t, y + h), (u, y - 0.05), (u + t, y + h)], TRIM * (0.98 if (i + j) % 2 else 0.86), w - niche + 0.2 + 0.13 * j)
    dw, dh = door
    A.rect("madera", -dw / 2, dw / 2, y0, y0 + dh, WOOD, w - niche + 0.06); A.band("marmol", op(0, dw, y0, y0 + dh, dw * 0.16), 0.3, MARBLE, w - niche + 0.1)
    if insc:
        A.rect("piedra", -k * 0.92, k * 0.92, y0 + dh + 0.55, y0 + dh + 1.45, C3(0.10, 0.22, 0.20), w - niche + 0.1); A.rect("gilt", -k * 0.84, k * 0.84, y0 + dh + 0.72, y0 + dh + 0.8, GOLD, w - niche + 0.13); A.rect("gilt", -k * 0.84, k * 0.84, y0 + dh + 1.18, y0 + dh + 1.27, GOLD, w - niche + 0.13)
        for i in range(9):
            u = -k * 0.76 + 1.52 * k * i / 8
            A.bar("gilt", (u - 0.08, y0 + dh + 0.82), (u + 0.1, y0 + dh + 1.16), 0.06, GOLD, w - niche + 0.13)
    A.cornice("piedra", -W / 2 - 0.05, W / 2 + 0.05, top - 0.55, 0.55, 0.4, TRIM, w, ends=True)


def crest(L, y, w=0.0, h=0.75, step=0.75, t=0.18):
    """The row of leaf-shaped merlons over a gate."""
    n = max(1, int(L / step))
    g = L / n
    for i in range(n):
        u = -L / 2 + g * (i + 0.5)
        P = [(u - g * 0.42, y), (u + g * 0.42, y), (u + g * 0.42, y + h * 0.4), (u, y + h), (u - g * 0.42, y + h * 0.4)]
        A.flat("piedra", P, TRIM, w)
        with at(180, 0, w - t):
            A.flat("piedra", [(-a, b) for a, b in P], TRIM * 0.9, 0)
        add("piedra", [(P[2][0], P[2][1], w), (P[3][0], P[3][1], w), (P[3][0], P[3][1], w - t), (P[2][0], P[2][1], w - t)], TRIM, (1, 1, 0)); add("piedra", [(P[4][0], P[4][1], w), (P[3][0], P[3][1], w), (P[3][0], P[3][1], w - t), (P[4][0], P[4][1], w - t)], TRIM, (-1, 1, 0))


def plane_tree(x, z, y0, h, r, seed, c=C3(0.235, 0.35, 0.15), n=6, seg=8, boughs=True):
    """A plane or lime: trunk, boughs and a dense crown of rough masses."""
    q = np.random.default_rng(seed)
    c = c * q.uniform(0.86, 1.14)
    B = C3(0.42, 0.37, 0.30) * q.uniform(0.85, 1.1)
    f = (x + q.uniform(-0.4, 0.4), y0 + h * 0.4, z + q.uniform(-0.4, 0.4))
    limb("madera", (x, y0 - 1.0, z), f, 0.022 * h + 0.1, 0.014 * h + 0.08, B, 5)
    for i in range(n):
        a = 2.4 * i + q.uniform(-0.3, 0.3)
        rr = r * q.uniform(0.46, 0.62)
        d = r * 0.52 * (i < n - 1)
        p = (x + d * math.cos(a), y0 + h * (0.55 + 0.27 * i / n), z + d * math.sin(a))
        if boughs:
            limb("madera", f, p, 0.13, 0.05, B, 3)
        m = lathe([(rr * 0.5, -rr * 0.65), (rr, -rr * 0.15), (rr * 0.85, rr * 0.5), (0.0, rr * 0.92)], c, seg).R(0, a, 0)
        crumple(m, rr * 0.3, 1.3 / rr, seed + i)
        m.T(*p)
        t = np.clip((m.v[:, 1] - y0 - h * 0.35) / (h * 0.6), 0, 1)
        m.c = np.clip(np.outer(0.64 + 0.52 * t + 0.24 * (noise3(m.v, 0.9, seed) - 0.5), c), 0, 1)
        A.mesh("jardin", m)


def cypress(x, z, y0, h, seed=0):
    q = np.random.default_rng(seed)
    r = h * q.uniform(0.09, 0.125)
    m = lathe([(r * 0.3, h * 0.04), (r, h * 0.16), (r * 1.02, h * 0.4), (r * 0.72, h * 0.7), (r * 0.28, h * 0.9), (0.0, h)], C3(0.13, 0.215, 0.105) * q.uniform(0.9, 1.12), 8)
    crumple(m, r * 0.22, 1.1, seed)
    A.mesh("jardin", m.T(x, y0, z)); limb("madera", (x, y0 - 0.8, z), (x, y0 + h * 0.1, z), 0.16, 0.14, C3(0.33, 0.27, 0.2), 4)


CLOTH = (C3(0.20, 0.24, 0.34), C3(0.50, 0.20, 0.20), C3(0.80, 0.78, 0.74), C3(0.15, 0.15, 0.17), C3(0.32, 0.42, 0.40), C3(0.66, 0.50, 0.32), C3(0.42, 0.34, 0.29), C3(0.56, 0.62, 0.70))


def visitor(x, y, z, q):
    h = q.uniform(0.92, 1.06)
    limb("tela", (x, y, z), (x, y + 0.85 * h, z), 0.13, 0.16, CLOTH[int(q.integers(8))] * 0.7, 4); limb("tela", (x, y + 0.85 * h, z), (x, y + 1.46 * h, z), 0.2, 0.18, CLOTH[int(q.integers(8))], 4); A.ball("tela", x, y + 1.62 * h, z, 0.13, C3(0.70, 0.54, 0.44) if q.random() < 0.7 else CLOTH[int(q.integers(8))], 4)
