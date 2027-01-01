"""
archkit: walls with real openings, Gothic windows, buttresses, pinnacles, roofs… for the generators in model_sources/.
It stands on meshkit. Everything goes to a bag of triangles by material (one part per material = few draw calls),
through the current placement:

    from archkit import *
    with at(90, 10, 0, 5):            # turned 90° (+z -> +x) and moved to x 10, z 0, y 5; they can be nested
        wall("arenisca", -8, 8, 0, 12, STONE, 0.0, [op(0, 2, 3, 9)])
    save("Q…", footprint=[…])

In a wall, u runs along it (+x), y up and w outwards (+z). Colours are sRGB 0..1.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from meshkit import Mesh, cap, cyl, lathe, triangulate, tube, walls, fbm, ring_area, write_glb, METAL  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
D, M = {}, [(0.0, 0.0, 0.0, 0.0)]


class at:
    def __init__(self, ang=0.0, x=0.0, z=0.0, y=0.0):
        self.m = (math.radians(ang), x, z, y)

    def __enter__(self):
        M.append(self.m)

    def __exit__(self, *a):
        M.pop()


def side(a, b):
    """The wall from a to b (x, z), seen from outside with a on the left: u = 0 half way, w outwards."""
    return at(math.degrees(math.atan2(-(b[1] - a[1]), b[0] - a[0])), (a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def sides(ring, closed=True):
    """The walls of a plan as (a, b, length), each to be used with side(a, b)."""
    P = [tuple(map(float, p)) for p in ring]
    if closed and ring_area(P) > 0:
        P = P[::-1]
    for i in range(len(P) if closed else len(P) - 1):
        a, b = P[i], P[(i + 1) % len(P)]
        L = math.dist(a, b)
        if L > 1e-3:
            yield a, b, L


def put(P):
    P = np.array(P, float).reshape(-1, 3)
    for a, x, z, y in reversed(M[1:]):
        c, s = math.cos(a), math.sin(a)
        P = np.stack([P[:, 0] * c + P[:, 2] * s, P[:, 1], -P[:, 0] * s + P[:, 2] * c], 1) + (x, y, z)
    return P


def mesh(mat, m):
    V, F, C = D.setdefault(mat, ([], [], []))
    V.append(put(m.v)); F.append(np.asarray(m.f)); C.append(np.asarray(m.c))


def add(mat, P, col, n):
    """A flat convex polygon facing n."""
    P = np.asarray(P, float)
    k = np.cross(P[1] - P[0], P[-1] - P[0])
    if np.dot(k, k) < 1e-10 and len(P) > 3:
        k = np.cross(P[2] - P[1], P[0] - P[1])
    if np.dot(k, n) < 0:
        P = P[::-1]
    mesh(mat, Mesh(P, [(0, i, i + 1) for i in range(1, len(P) - 1)], col))


def flat(mat, pts, c, w=0.0, holes=()):
    """A polygon [(u, y)] in the plane w, facing outwards."""
    p2, tr = triangulate(pts, holes)
    a = p2[tr]
    s = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    tr = np.where((s < 0)[:, None], tr[:, ::-1], tr)
    mesh(mat, Mesh(np.stack([p2[:, 0], p2[:, 1], np.full(len(p2), float(w))], 1), tr, c))


def rect(mat, u0, u1, y0, y1, c, w=0.0):
    add(mat, [(u0, y0, w), (u1, y0, w), (u1, y1, w), (u0, y1, w)], c, (0, 0, 1))


def slab(mat, pts, w0, w1, c, front=True, back=True, skip=()):
    """The polygon [(u, y)] with a thickness from w0 to w1; skip = edges (index of their first point) left out."""
    P = [tuple(p) for p in pts]
    if ring_area(P) < 0:
        P = P[::-1]
    if front:
        flat(mat, P, c, w1)
    if back:
        with at(180):
            flat(mat, [(-u, y) for u, y in P], c, -w0)
    for i in range(len(P)):
        if i in skip:
            continue
        (a, b), (e, f) = P[i], P[(i + 1) % len(P)]
        add(mat, [(a, b, w0), (e, f, w0), (e, f, w1), (a, b, w1)], c, (f - b, a - e, 0))


def bx(mat, x0, x1, y0, y1, z0, z1, c, faces="xXzZY"):
    Q = {"X": ([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], (1, 0, 0)), "x": ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0)),
         "Z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)), "z": ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, -1)),
         "Y": ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0)), "y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0))}
    for f in faces:
        add(mat, Q[f][0], c, Q[f][1])


def prism(mat, r0, r1, y0, y1, c, seg=8, x=0.0, z=0.0, caps="t", turn=True):
    """A regular prism or frustum with flat faces, one of them outwards; r = apothem (centre to face)."""
    k = 1 / math.cos(math.pi / seg)
    a = [2 * math.pi * (i + (0.5 if turn else 0)) / seg for i in range(seg + 1)]
    for i in range(seg):
        m = (a[i] + a[i + 1]) / 2
        q = [(x + r * k * math.sin(t), y, z + r * k * math.cos(t)) for r, y, t in ((r0, y0, a[i]), (r0, y0, a[i + 1]), (r1, y1, a[i + 1]), (r1, y1, a[i]))]
        if r1 < 1e-6:
            q = q[:3]
        add(mat, q, c, (math.sin(m), (r0 - r1) / max(abs(y1 - y0), 0.01), math.cos(m)))
    if "t" in caps and r1 > 1e-6:
        add(mat, [(x + r1 * k * math.sin(t), y1, z + r1 * k * math.cos(t)) for t in a[:-1]], c, (0, 1, 0))
    if "b" in caps:
        add(mat, [(x + r0 * k * math.sin(t), y0, z + r0 * k * math.cos(t)) for t in a[:-1]], c, (0, -1, 0))


def lat(mat, prof, c, seg, x=0.0, z=0.0, y=0.0):
    mesh(mat, lathe(prof, c, seg).T(x, y, z))


def deck(mat, ring, y, c, holes=()):
    mesh(mat, cap(ring, y, c, holes=holes))


# ── Openings ─────────────────────────────────────────────────────────────────
def curve(w, ap, rise, u=0.0, n=4):
    """The head of an opening from its right springing to the left one: rise 0 = lintel, w/2 = round arch, more = pointed,
    less = segmental."""
    h = w / 2
    if rise < 1e-6:
        return [(u + h, ap), (u - h, ap)]
    ys = ap - rise
    if rise < h * 0.999:
        R = (h * h + rise * rise) / (2 * rise)
        t0 = math.asin(min(1.0, h / R))
        return [(u + R * math.sin(t), ap - R + R * math.cos(t)) for t in np.linspace(t0, -t0, 2 * n + 1)]
    if rise < h * 1.001:
        return [(u + h * math.cos(t), ys + h * math.sin(t)) for t in np.linspace(0, math.pi, 2 * n + 1)]
    R = (rise * rise + h * h) / w
    t1 = math.atan2(rise, R - h)
    half = [(h - R + R * math.cos(t), R * math.sin(t)) for t in np.linspace(0, t1, n + 1)]
    return [(u + a, ys + b) for a, b in half] + [(u - a, ys + b) for a, b in half[-2::-1]]


def op(u, w, sill, ap, rise=None):
    """An opening: axis, width, sill, top. rise: None = pointed (0.8 w), 0 = square, w/2 = round."""
    return (u, w, sill, ap, 0.8 * w if rise is None else rise)


def shape(o, grow=0.0, n=4, foot=0.0):
    u, w, s, ap, r = o
    k = (w + 2 * grow) / w
    ap2 = ap + (grow if r < 1e-6 else grow * r / (w / 2))
    return [(u - w / 2 - grow, s - foot), (u + w / 2 + grow, s - foot)] + curve(w + 2 * grow, ap2, r * k, u, n)


def wall(mat, u0, u1, y0, y1, c, w0=0.0, al=(), n=4, top=None):
    """A wall with openings (op). Each column of openings is split down its axis, so there are no holes to triangulate.
    top(u) -> height gives a wall with a sloping or gabled top (y1 is not used then)."""
    T = (lambda u: y1) if top is None else top
    us = sorted({a[0] for a in al})
    if not us:
        flat(mat, [(u0, y0), (u1, y0), (u1, T(u1))] + ([] if top is None else [((u0 + u1) / 2, T((u0 + u1) / 2))]) + [(u0, T(u0))], c, w0)
        return
    ed = [u0] + [(a + b) / 2 for a, b in zip(us, us[1:])] + [u1]
    for i, u in enumerate(us):
        col = sorted((a for a in al if a[0] == u), key=lambda a: a[2])
        for s, e in ((1, ed[i + 1]), (-1, ed[i])):
            q = [(u, y0)]
            for _, w, sill, ap, r in col:
                cv = curve(w, ap, r, 0.0, n)
                half = cv[:len(cv) // 2 + (len(cv) % 2)]
                q = q + [(u, sill)] if sill > y0 + 1e-6 else []
                q += [(u + s * w / 2, sill)] + [(u + s * abs(a), b) for a, b in half]
                if abs(half[-1][0]) > 1e-6:
                    q.append((u, ap))
            q += [(u, T(u)), (e, T(e)), (e, y0)]
            flat(mat, q, c, w0)


def recess(mat, o, d, c, c_in, w0=0.0, k=1.0, pane=True, pmat=None, sill=None, n=4):
    """The jambs of an opening (splayed when k < 1) and what closes it at the back (pane)."""
    u, w, y0, ap, r = o
    A = [(u + w / 2, y0)] + curve(w, ap, r, u, n) + [(u - w / 2, y0)]
    apb = ap - (w / 2) * (1 - k)
    B = [(u + w * k / 2, y0)] + curve(w * k, apb, r * k, u, n) + [(u - w * k / 2, y0)]
    mx, my = u, (y0 + ap) / 2
    for (a0, a1), (b0, b1) in zip(zip(A, A[1:]), zip(B, B[1:])):
        cx, cy = (a0[0] + a1[0]) / 2 - mx, (a0[1] + a1[1]) / 2 - my
        t = (a1[1] - a0[1], a0[0] - a1[0])
        if t[0] * cx + t[1] * cy > 0:
            t = (-t[0], -t[1])
        if abs(t[0]) + abs(t[1]) < 1e-9:
            continue
        add(mat, [(a0[0], a0[1], w0), (a1[0], a1[1], w0), (b1[0], b1[1], w0 - d), (b0[0], b0[1], w0 - d)], c, (t[0], t[1], 0.2 * (abs(t[0]) + abs(t[1]))))
    add(mat, [(u - w / 2, y0, w0), (u + w / 2, y0, w0), (u + w * k / 2, y0, w0 - d), (u - w * k / 2, y0, w0 - d)], sill if sill is not None else c, (0, 1, 0))
    if pane:
        flat(pmat or mat, B, c_in, w0 - d)
    return (u, w * k, y0, apb, r * k)


def strip(mat, A, B, c, w):
    """A flat band between two lines with the same number of points [(u, y)]."""
    n = len(A)
    V = [(u, y, w) for u, y in A] + [(u, y, w) for u, y in B]
    F = []
    for i in range(n - 1):
        a, b, e, f = A[i], A[i + 1], B[i + 1], B[i]
        s = (b[0] - a[0]) * (e[1] - a[1]) - (b[1] - a[1]) * (e[0] - a[0]) + (e[0] - a[0]) * (f[1] - a[1]) - (e[1] - a[1]) * (f[0] - a[0])
        q = (i, i + 1, n + i + 1, n + i)
        q = q if s > 0 else q[::-1]
        F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    mesh(mat, Mesh(V, F, c))


def band(mat, o, t, c, w, foot=False, n=4, drop=0.0):
    """The moulding round an opening, t wide."""
    a, b = shape(o, 0.0, n)[1:], shape(o, t, n)[1:]
    a, b = a + [shape(o, 0.0, n)[0]], b + [shape(o, t, n)[0]]
    strip(mat, a, b, c, w)
    if foot:
        rect(mat, o[0] - o[1] / 2 - t, o[0] + o[1] / 2 + t, o[2] - t, o[2], c, w)


def ring(mat, u, y, r0, r1, c, w, seg=16):
    t = np.linspace(0, 2 * math.pi, seg + 1)
    strip(mat, [(u + r0 * math.cos(a), y + r0 * math.sin(a)) for a in t], [(u + r1 * math.cos(a), y + r1 * math.sin(a)) for a in t], c, w)


def disc(mat, u, y, r, c, w, seg=16):
    flat(mat, [(u + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, seg + 1)[:-1]], c, w)


def bar(mat, a, b, t, c, w):
    """A flat straight bar between two points (u, y), t wide."""
    d = np.subtract(b, a)
    k = np.array((-d[1], d[0])) / max(np.hypot(*d), 1e-9) * t / 2
    strip(mat, [tuple(a - k), tuple(b - k)], [tuple(a + k), tuple(b + k)], c, w)


def tracery(mat, o, c, w, lights=2, t=0.22, eye=True, n=3, trans=()):
    """Mullions, the small pointed heads and the circle of a Gothic window (o = the opening at the glass)."""
    u, W, y0, ap, r = o
    ys = ap - r
    g = W / lights
    hr = min(0.8 * g, r) if r else 0.0
    yh = ys + (0.05 * r if eye else 0.35 * r)
    for i in range(1, lights):
        x = u - W / 2 + i * g
        rect(mat, x - t / 2, x + t / 2, y0, yh if eye else yh + hr * 0.4, c, w)
    for i in range(lights):
        x = u - W / 2 + (i + 0.5) * g
        if hr:
            out = curve(g, yh + hr, hr, x, n)
            inn = curve(g - 1.6 * t, yh + hr - 1.1 * t, hr * (g - 1.6 * t) / g, x, n)
            strip(mat, out, inn, c, w)
    if eye and r:
        R = 0.23 * W if lights > 1 else 0.25 * W
        yc = ys + 0.62 * r
        ring(mat, u, yc, R - t, R, c, w, 12)
        if W > 2.4:
            for a in range(4):
                b = math.pi / 4 + a * math.pi / 2
                bar(mat, (u, yc), (u + (R - t / 2) * math.cos(b), yc + (R - t / 2) * math.sin(b)), t * 0.6, c, w)
    for y in trans:
        rect(mat, u - W / 2, u + W / 2, y - t / 2, y + t / 2, c, w + 0.01)


def window(mat, o, d, c, glass, lights=2, t=0.22, mould=0.0, k=0.85, w0=0.0, eye=True, n=4, cm=None, trans=(), tmat=None):
    """The whole Gothic window in a wall already opened with the same op: jambs, glass, tracery and hood mould."""
    b = recess(mat, o, d, c, glass, w0, k, n=n)
    if lights:
        tracery(tmat or mat, b, c if cm is None else cm, w0 - d + 0.12, lights, t, eye, trans=trans)
    if mould:
        band(mat, o, mould, c if cm is None else cm, w0 + 0.06, n=n)
    return b


def rose(mat, u, y, r, c, glass, w, petals=12, t=0.2, inner=0.42, seg=32):
    """A rose window: glass, hub, spokes, the pointed heads of the petals and the outer circles."""
    disc(mat, u, y, r, glass, w, seg)
    ring(mat, u, y, r - t * 1.3, r, c, w + 0.1, seg)
    ring(mat, u, y, inner * r - t, inner * r, c, w + 0.1, seg // 2)
    ring(mat, u, y, 0.13 * r, 0.13 * r + t * 0.8, c, w + 0.1, 10)
    for i in range(petals):
        a = 2 * math.pi * i / petals
        bar(mat, (u + 0.13 * r * math.cos(a), y + 0.13 * r * math.sin(a)), (u + inner * r * math.cos(a), y + inner * r * math.sin(a)), t * 0.7, c, w + 0.1)
        for q in (0, 0.5):
            b = a + 2 * math.pi * q / petals
            bar(mat, (u + inner * r * math.cos(b), y + inner * r * math.sin(b)), (u + 0.8 * r * math.cos(b), y + 0.8 * r * math.sin(b)), t * 0.7, c, w + 0.1)
        rr = 0.17 * r * min(1.0, 12 / petals)
        b = a + math.pi / petals
        ring(mat, u + 0.8 * r * math.cos(b), y + 0.8 * r * math.sin(b), rr - t * 0.5, rr, c, w + 0.11, 8)


# ── Gothic pieces ────────────────────────────────────────────────────────────
def pinnacle(mat, x, z, y, s, h, c, shaft=0.35, gab=True, crock=0, ang=0.0, fin=True):
    """Square shaft (half side s), a gablet on each face and the steep pyramid, with its crockets and its bud."""
    with at(ang, x, z):
        y1 = y + h * shaft
        for k in range(4):
            with at(90 * k):
                rect(mat, -s, s, y, y1, c, s)
                if gab:
                    add(mat, [(-s * 1.1, y1 - 0.2 * s, s * 1.12), (s * 1.1, y1 - 0.2 * s, s * 1.12), (0, y1 + 1.9 * s, s * 1.12)], c, (0, 0, 1))
                    for q in (-1, 1):
                        add(mat, [(q * s * 1.1, y1 - 0.2 * s, s * 1.12), (0, y1 + 1.9 * s, s * 1.12), (0, y1 + 1.9 * s, 0.3 * s)], c, (q, 0.5, 0))
                add(mat, [(-s * 0.86, y1, s * 0.86), (s * 0.86, y1, s * 0.86), (0, y + h, 0)], c, (0, 0.2, 1))
            for i in range(crock):
                f = (i + 1.2) / (crock + 1.0)
                r = s * 0.86 * (1 - f)
                yy = y1 + (y + h - y1) * f
                e = 0.2 * s
                with at(90 * k):
                    add(mat, [(r - e * 0.2, yy, r + e * 0.6), (r + e * 0.6, yy, r - e * 0.2), (r + e * 0.9, yy + e * 1.4, r + e * 0.9)], c, (1, 0.3, 1))
                    add(mat, [(r - e * 0.2, yy + e * 1.0, r - e * 0.2), (r - e * 0.2, yy, r + e * 0.6), (r + e * 0.9, yy + e * 1.4, r + e * 0.9)], c, (-1, 1, 1))
        if fin:
            f = 0.32 * s
            prism(mat, f * 0.4, f, y + h - 1.6 * f, y + h - 0.5 * f, c, 4, caps="")
            prism(mat, f, 0.0, y + h - 0.5 * f, y + h + 1.2 * f, c, 4, caps="")


def buttress(mat, u, s, steps, c, w0=0.0):
    """A buttress on a wall: half width s; steps = [(projection, y0, y1), …] upwards, each ending in a weathered slope."""
    for i, (d, y0, y1) in enumerate(steps):
        nx = steps[i + 1][0] if i + 1 < len(steps) else 0.0
        sl = min(1.4 * (d - nx), 2.2)
        rect(mat, u - s, u + s, y0, y1 - sl, c, w0 + d)
        add(mat, [(u - s, y1 - sl, w0 + d), (u + s, y1 - sl, w0 + d), (u + s, y1, w0 + nx), (u - s, y1, w0 + nx)], c, (0, 1, 1))
        for q in (-1, 1):
            add(mat, [(u + q * s, y0, w0), (u + q * s, y0, w0 + d), (u + q * s, y1 - sl, w0 + d), (u + q * s, y1, w0 + nx), (u + q * s, y1, w0)], c, (q, 0, 0))


def flyer(mat, u, a, b, t, c, th=0.9, sag=0.55, n=6):
    """A flying buttress in the plane u: from a = (w, y) on the pier up to b = (w, y) on the high wall (upper edge);
    th = depth at the crown, the underside is a quarter arch. t = half width."""
    (wa, ya), (wb, yb) = a, b
    L, drop = wa - wb, (yb - ya) + (wa - wb) * sag
    und = [(wb + L * math.sin(q), yb - th - drop * (1 - math.cos(q)) * 1.0) for q in np.linspace(0, math.pi / 2, n + 1)]
    pts = [(wa, ya)] + [(wb, yb)] + und
    with at(-90, u):                                       # local u -> model -w … so mirror it
        slab(mat, [(p[0], p[1]) for p in pts], -t, t, c, skip=())


def balustrade(mat, u0, u1, y, h, c, w, step=0.9, th=0.22, dark=None):
    """An openwork parapet: foot, rail and posts."""
    bx(mat, u0, u1, y, y + 0.16 * h, w - th, w, c, "zZY")
    bx(mat, u0, u1, y + 0.82 * h, y + h, w - th * 1.2, w + th * 0.2, c, "zZYy")
    n = max(1, int(round((u1 - u0) / step)))
    g = (u1 - u0) / n
    for i in range(n):
        x = u0 + (i + 0.5) * g
        bx(mat, x - 0.17 * g, x + 0.17 * g, y + 0.16 * h, y + 0.82 * h, w - th, w, c, "zZxX")


def cornice(mat, u0, u1, y, h, d, c, w=0.0, ends=False):
    """A projecting moulding: slanted underside, face and top."""
    add(mat, [(u0, y, w), (u1, y, w), (u1, y + 0.45 * h, w + d), (u0, y + 0.45 * h, w + d)], np.array(c) * 0.93, (0, -1, 1))
    rect(mat, u0, u1, y + 0.45 * h, y + h, c, w + d)
    add(mat, [(u0, y + h, w + d), (u1, y + h, w + d), (u1, y + h, w), (u0, y + h, w)], c, (0, 1, 0))
    if ends:
        for u, q in ((u0, -1), (u1, 1)):
            add(mat, [(u, y, w), (u, y + 0.45 * h, w + d), (u, y + h, w + d), (u, y + h, w)], c, (q, 0, 0))


def merlons(mat, u0, u1, y, h, wd, gap, th, c, w=0.0, cap_h=0.0):
    n = max(1, int(round((u1 - u0 + gap) / (wd + gap))))
    g = (u1 - u0 + gap) / n
    for i in range(n):
        a = u0 + i * g
        b = a + g - gap
        bx(mat, a, b, y, y + h, w - th, w, c, "xXzZ" + ("" if cap_h else "Y"))
        if cap_h:
            m, q = (a + b) / 2, w - th / 2
            for P, nn in (([(a, w), (b, w)], (0, 1, 1)), ([(b, w), (b, w - th)], (1, 1, 0)), ([(b, w - th), (a, w - th)], (0, 1, -1)), ([(a, w - th), (a, w)], (-1, 1, 0))):
                add(mat, [(P[0][0], y + h, P[0][1]), (P[1][0], y + h, P[1][1]), (m, y + h + cap_h, q)], c, nn)


# ── Roofs ────────────────────────────────────────────────────────────────────
def up(mat, P, c):
    add(mat, P, c, (0, 1, 0))


def hip(mat, P, y, h, c, inset=(None, None), soffit=0.0):
    """A roof on the quad P = [A, B, C, D] (x, z; A-B and D-C the long eaves): the ridge half way at y + h, its ends
    drawn in by inset metres (0 = gable, left open)."""
    A, B, C, E = (np.asarray(p, float) for p in P)
    a, b = (A + E) / 2, (B + C) / 2
    L = np.linalg.norm(b - a)
    e = (b - a) / L
    hw = np.linalg.norm(A - E) / 2
    i0, i1 = (min(hw, L / 2 - 0.05) if i is None else i for i in inset)
    r0, r1 = a + e * i0, b - e * i1
    q = lambda p, yy: (p[0], yy, p[1])                     # noqa: E731
    up(mat, [q(A, y), q(B, y), q(r1, y + h), q(r0, y + h)], c)
    up(mat, [q(C, y), q(E, y), q(r0, y + h), q(r1, y + h)], c)
    if i0 > 0.01:
        up(mat, [q(E, y), q(A, y), q(r0, y + h)], c)
    if i1 > 0.01:
        up(mat, [q(B, y), q(C, y), q(r1, y + h)], c)
    return r0, r1


def fan(mat, ring, y, apex, c):
    """Triangles from an open or closed line of eave points [(x, z)] up to the apex (x, y, z)."""
    for a, b in zip(ring, ring[1:]):
        up(mat, [(a[0], y, a[1]), (b[0], y, b[1]), apex], c)


def spire(mat, x, z, y, r, h, c, seg=16, flare=0.0, fin=None, fmat="gilt", bell=0.0):
    """A cone or pyramid spire with a flared foot, a ball and a rod."""
    P = [(r + flare, y), (r * 0.86, y + 0.14 * h), (r * (0.45 - bell), y + 0.52 * h), (0.0, y + h)] if flare else [(r, y), (r * 0.5, y + 0.5 * h), (0.0, y + h)]
    lat(mat, P, c, seg, x, z)
    if flare:
        lat(mat, [(max(r - 0.3, 0.0), y + 0.02), (r + flare, y)][::-1], np.array(c) * 0.6, seg, x, z)
    if fin:
        prism(fmat, 0.05 * fin ** 0.5, 0.03 * fin ** 0.5, y + h - 0.15 * fin, y + h + fin, (0.42, 0.40, 0.36), 4, x, z)
        b = 0.09 * fin
        lat(fmat, [(0.0, y + h + 0.22 * fin - b), (b, y + h + 0.22 * fin), (0.0, y + h + 0.22 * fin + b)], (0.42, 0.40, 0.36), 6, x, z)


# ── Classical mouldings and sculpture ────────────────────────────────────────
def grow(ring, d):
    """The plan ring moved out by d with mitred corners; same points, so rings can be joined one to one."""
    P = np.asarray(ring, float)
    if ring_area(P) > 0:
        P = P[::-1]
    a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    n1, n2 = (np.stack([-e[:, 1], e[:, 0]], 1) / np.maximum(np.hypot(*e.T), 1e-9)[:, None] for e in (a, b))
    k = d / np.maximum(1 + (n1 * n2).sum(1), 0.35)
    return P + (n1 + n2) * k[:, None]


def mould(mat, ring, prof, c, top=None, skip=()):
    """An entablature or plinth all round a plan [(x, z)]: prof = [(projection, y), …] upwards; top = colour of the lid."""
    R = [(grow(ring, d), y) for d, y in prof]
    n = len(ring)
    cs = c if isinstance(c, list) else [c] * (len(prof) - 1)
    for (A, ya), (B, yb), col in zip(R, R[1:], cs):
        for i in range(n):
            j = (i + 1) % n
            if i in skip or np.hypot(*(A[j] - A[i])) < 1e-6:
                continue
            e = R[0][0][j] - R[0][0][i]
            up_ = np.hypot(*(A[i] - R[0][0][i])) - np.hypot(*(B[i] - R[0][0][i]))
            add(mat, [(A[i][0], ya, A[i][1]), (A[j][0], ya, A[j][1]), (B[j][0], yb, B[j][1]), (B[i][0], yb, B[i][1])], col,
                (-e[1] * max(yb - ya, 0.02), np.hypot(*e) * up_, e[0] * max(yb - ya, 0.02)))
    if top is not None:
        deck(mat, R[-1][0], prof[-1][1], top)


def limb(mat, a, b, r0, r1, c, seg=5):
    """A tapered round piece between two points (x, y, z)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    e = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    p = np.cross(e, (0, 0, 1) if abs(e[2]) < 0.9 else (1, 0, 0)); p /= np.linalg.norm(p)
    q = np.cross(e, p)
    t = np.linspace(0, 2 * math.pi, seg + 1)
    for i in range(seg):
        u, v = (p * math.cos(x) + q * math.sin(x) for x in (t[i], t[i + 1]))
        add(mat, [a + u * r0, a + v * r0, b + v * r1, b + u * r1] if r1 > 1e-6 else [a + u * r0, a + v * r0, b], c, u + v)
    if r1 > 1e-6:
        add(mat, [b + (p * math.cos(x) + q * math.sin(x)) * r1 for x in t[:-1]], c, e)


def ball(mat, x, y, z, r, c, seg=8, k=(1, 1, 1)):
    mesh(mat, lathe([(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, seg // 2 + 1)], c, seg).S(*k).T(x, y, z))


def boulder(mat, x, y, z, r, c, seed=0, seg=7, k=(1.0, 0.75, 1.0)):
    """A broken lump of stone or old concrete resting on y (a third of it sunk): uneven rings and a flat-ish top."""
    q = np.random.default_rng(seed)
    c = np.asarray(c, float)
    a0 = q.uniform(0, 6.28)
    ks = 1 + q.uniform(-0.22, 0.18, seg)
    R = []
    for h, f in ((-0.45, 0.85), (0.15, 1.0), (0.75, 0.68)):
        a = a0 + 2 * math.pi * (np.arange(seg) + q.uniform(-0.22, 0.22, seg)) / seg
        rr = r * f * ks * (1 + q.uniform(-0.12, 0.12, seg))
        R.append([(x + rr[i] * math.cos(a[i]) * k[0], y + r * k[1] * (h + (q.uniform(-0.16, 0.16) if h > 0 else 0)), z + rr[i] * math.sin(a[i]) * k[2]) for i in range(seg)])
    top = (x + r * q.uniform(-0.2, 0.2), y + r * k[1] * q.uniform(0.85, 1.08), z + r * q.uniform(-0.2, 0.2))
    for i in range(seg):
        j = (i + 1) % seg
        for A_, B_ in ((R[0], R[1]), (R[1], R[2])):
            m = (np.array(A_[i]) + np.array(A_[j]) + np.array(B_[i]) + np.array(B_[j])) / 4 - np.array((x, y, z))
            t = c * q.uniform(0.94, 1.05)
            add(mat, [A_[i], A_[j], B_[j]], t, m)
            add(mat, [A_[i], B_[j], B_[i]], t, m)
        m = (np.array(R[2][i]) + np.array(R[2][j])) / 2 - np.array((x, y, z))
        add(mat, [R[2][i], R[2][j], top], c * q.uniform(0.98, 1.08), m + np.array((0, r, 0)))


def person(mat, x, y, z, h, c, ang=0.0, pose="stand", arm=0, wings=False, robe=True):
    """A carved figure h tall (standing height) facing +z turned by ang. pose: stand | sit; arm: raised arm (−1 left, 1 right)."""
    with at(ang, x, z, y):
        s = h
        if pose == "stand":
            hip_ = 0.5 * s
            if robe:
                mesh(mat, lathe([(0.15 * s, 0), (0.13 * s, 0.2 * s), (0.115 * s, 0.45 * s), (0.09 * s, 0.62 * s), (0.125 * s, 0.76 * s), (0.05 * s, 0.84 * s)], c, 9).S(1, 1, 0.75))
                limb(mat, (-0.1 * s, 0.76 * s, 0.06 * s), (0.1 * s, 0.3 * s, 0.1 * s), 0.035 * s, 0.05 * s, c, 4)
            else:
                for q in (-1, 1):
                    limb(mat, (q * 0.06 * s, 0, 0.02 * s), (q * 0.055 * s, hip_, 0), 0.035 * s, 0.065 * s, c)
        else:
            hip_ = 0.1 * s
            for q in (-1, 1):
                limb(mat, (q * 0.07 * s, hip_, 0), (q * 0.1 * s, hip_ + 0.04 * s, 0.24 * s), 0.08 * s, 0.06 * s, c)
                limb(mat, (q * 0.1 * s, hip_ + 0.05 * s, 0.23 * s), (q * 0.09 * s, hip_ - 0.2 * s, 0.27 * s), 0.055 * s, 0.035 * s, c)
        if pose != "stand" or not robe:
            mesh(mat, lathe([(0.1 * s, 0), (0.085 * s, 0.12 * s), (0.125 * s, 0.27 * s), (0.05 * s, 0.35 * s)], c, 8).S(1, 1, 0.75).T(0, hip_ - 0.02 * s, 0))
        sh = hip_ + 0.28 * s
        limb(mat, (0, sh + 0.02 * s, 0), (0, sh + 0.11 * s, 0), 0.04 * s, 0.035 * s, c)
        ball(mat, 0, sh + 0.155 * s, 0.01 * s, 0.075 * s, c, 8, (0.85, 1.05, 0.95))
        for q in (-1, 1):
            a = (q * 0.12 * s, sh - 0.01 * s, 0)
            if arm == q:
                e = (q * 0.2 * s, sh + 0.1 * s, 0.05 * s); w = (q * 0.19 * s, sh + 0.27 * s, 0.08 * s)
            else:
                e = (q * 0.17 * s, sh - 0.15 * s, 0.03 * s); w = (q * 0.09 * s, sh - 0.2 * s, 0.14 * s)
            limb(mat, a, e, 0.04 * s, 0.033 * s, c); limb(mat, e, w, 0.033 * s, 0.025 * s, c)
            if wings:
                for f, g in ((0.42, 0.34), (0.5, 0.18), (0.44, 0.02)):
                    P = [(q * 0.05 * s, sh + 0.02 * s, -0.07 * s), (q * f * 0.75 * s, sh + (g + 0.12) * s, -0.16 * s), (q * f * s, sh + (g - 0.06) * s, -0.2 * s), (q * 0.06 * s, sh - 0.14 * s, -0.08 * s)]
                    add(mat, P, c, (0, 0, 1)); add(mat, P, c, (0, 0, -1))


def skin(mat, P, r, c, n=6, k=1.0, pleat=0.0, cap=True):
    """One continuous skin over a line of points (x, y, z) with a radius at each: limbs, bodies, necks, drapery.
    k = depth of the section (1 = round), pleat = depth of the folds."""
    P = np.asarray(P, float); m = len(P); r = np.broadcast_to(np.asarray(r, float), m)
    T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
    V = []
    for p, t, q in zip(P, T, r):
        a = np.cross(t, (0, 0, 1.0)); a = np.array((1.0, 0, 0)) if np.linalg.norm(a) < 0.15 else a / np.linalg.norm(a)
        b = np.cross(a, t)
        for i in range(n):
            g = 2 * math.pi * i / n; w = q * (1 - pleat * (i % 2))
            V.append(p + w * (a * math.cos(g) + b * k * math.sin(g)))
    F = []
    for i in range(m - 1):
        for j in range(n):
            e = (j + 1) % n
            F += [(i * n + j, i * n + e, (i + 1) * n + e), (i * n + j, (i + 1) * n + e, (i + 1) * n + j)]
    if cap:
        V += [P[0] - T[0] * r[0] * 0.5, P[-1] + T[-1] * r[-1] * 0.7]
        o = m * n
        F += [(o, (j + 1) % n, j) for j in range(n)] + [(o + 1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n) for j in range(n)]
    V, F = np.array(V), np.array(F)
    t = V[F[:n * 2]]; f = t.mean(1) - (P[0] + P[1]) / 2
    if (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * f).sum() < 0:
        F = F[:, ::-1]
    mesh(mat, Mesh(V, F, np.clip(np.asarray(c, float), 0, 1)))


def figure(mat, x, y, z, h, c, ang=0.0, lean=0.0, la=None, ra=None, ll=None, rl=None, robe=False, wings=0.0, helmet=False, held=None,
           shield=False, seg=5, flat_z=1.0):
    """A carved figure in any pose, h tall, facing +z. lean turns it in its own plane (degrees, + = to its left, +u).
    la / ra = (elbow, wrist) and ll / rl = (knee, ankle) of the +u and −u side as (u, y, w) in heights of the figure;
    held = "sword" | "spear" | "trumpet" | "flag" in the +u hand. flat_z < 1 presses it against a wall (relief)."""
    t = math.radians(-lean)
    ct, st = math.cos(t), math.sin(t)
    P = lambda q: ((q[0] * ct - q[1] * st) * h, (q[0] * st + q[1] * ct) * h, q[2] * h * flat_z)      # noqa: E731
    c = np.asarray(c, float)
    la = la or ((0.19, 0.62, 0.03), (0.16, 0.47, 0.11)); ra = ra or ((-0.19, 0.62, 0.03), (-0.14, 0.48, 0.11))
    ll = ll or ((0.08, 0.27, 0.05), (0.09, 0.03, 0.0)); rl = rl or ((-0.08, 0.27, 0.02), (-0.09, 0.03, -0.03))
    with at(ang, x, z, y):
        S = lambda Q, r, tone=1.0, n=seg, **o: skin(mat, [P(q) for q in Q], np.asarray(r) * h, c * tone, n, **o)       # noqa: E731
        L = lambda a, b, r0, r1, k=1.0, n=seg: limb(mat, P(a), P(b), r0 * h, r1 * h, c * k, n)                   # noqa: E731
        S([(0, 0.46, 0), (0, 0.53, 0), (0, 0.62, 0), (0, 0.72, 0.015), (0, 0.79, 0.01), (0, 0.82, 0.01), (0, 0.87, 0.015)], (0.07, 0.10, 0.08, 0.118, 0.11, 0.05, 0.042), 1.0, seg + 2, k=0.72)
        hd = P((0, 0.915, 0.02))
        ball(mat, hd[0], hd[1], hd[2], 0.062 * h, c * 1.03, 6, (0.88, 1.15, 1.0))
        if helmet:
            q = P((0, 0.945, 0.0)); ball(mat, q[0], q[1], q[2], 0.072 * h, c * 0.92, 6, (0.85, 0.8, 1.15))
        for s, (e, w) in ((1, la), (-1, ra)):
            S([(s * 0.085, 0.775, 0), (s * 0.125, 0.75, 0.0), e, w], (0.04, 0.045, 0.034, 0.024))
        if robe:
            kx = (ll[0][0] + rl[0][0]) / 2; kz = (ll[0][2] + rl[0][2]) / 2; ax = (ll[1][0] + rl[1][0]) / 2; ay = (ll[1][1] + rl[1][1]) / 2
            w = 0.075 + 0.2 * abs(ll[1][0] - rl[1][0])
            S([(0, 0.66, 0.01), (0, 0.5, 0.0), (kx, 0.27, kz), (ax, max(ay - 0.02, 0.0), 0.0)], (0.085, 0.12, w + 0.03, w + 0.05), 0.94, 2 * seg + 2, k=0.75, pleat=0.28)
            S([(-0.1, 0.77, 0.045), (0.0, 0.64, 0.105), (0.1, 0.5, 0.09), (0.12, 0.3, 0.04)], (0.03, 0.045, 0.05, 0.03), 0.9, 4)
        else:
            for s, (k, a) in ((1, ll), (-1, rl)):
                S([(s * 0.05, 0.5, 0), k, a, (a[0] + s * 0.015, max(a[1] - 0.01, 0.01), a[2] + 0.1)], (0.075, 0.05, 0.028, 0.02))
        if wings:
            A = ((0.04, 0.74), (0.17, 0.94), (0.34, 1.04), (0.53, 1.0), (0.70, 0.80)); B = ((0.04, 0.55), (0.16, 0.50), (0.29, 0.53), (0.45, 0.60), (0.70, 0.80))
            W = lambda q, s, d=0.0: P((s * (0.03 + (q[0] - 0.03) * wings), 0.72 + (q[1] - 0.72) * wings, -0.07 - 0.12 * q[0] + d))     # noqa: E731
            for s in (-1, 1):
                for i in range(4):
                    F = [W(A[i], s), W(A[i + 1], s), W(B[i + 1], s, 0.02 * (i % 2)), W(B[i], s, 0.02 * (i % 2))]
                    add(mat, F, c * (1.0 if i % 2 else 0.88), (0, 0, 1)); add(mat, F, c * 0.85, (0, 0, -1))
                    m0, m1 = np.array(A[i]) * 0.62 + np.array(B[i]) * 0.38, np.array(A[i + 1]) * 0.62 + np.array(B[i + 1]) * 0.38
                    add(mat, [W(A[i], s, 0.03), W(A[i + 1], s, 0.03), W(m1, s, 0.045), W(m0, s, 0.045)], c * 1.04, (0, 0, 1))
        w, e = np.array(la[1]), np.array(la[0])
        d = (w - e) / max(np.linalg.norm(w - e), 1e-6)
        if held in ("sword", "trumpet"):
            L(w, w + d * (0.38 if held == "sword" else 0.4), 0.014, 0.006 if held == "sword" else 0.045, 1.0, 4)
        elif held in ("spear", "flag"):
            L((w[0], 0.05, w[2]), (w[0], 1.3, w[2]), 0.011, 0.009, 0.95, 3)
            if held == "flag":
                F = [P((w[0], 1.28, w[2])), P((w[0] - 0.42, 1.2, w[2] - 0.05)), P((w[0] - 0.36, 0.94, w[2] - 0.02)), P((w[0], 0.96, w[2]))]
                add(mat, F, c * 0.95, (0, 0, 1)); add(mat, F, c * 0.85, (0, 0, -1))
        if shield:
            q = P((ra[1][0], ra[1][1], ra[1][2] + 0.04))
            ball(mat, q[0], q[1], q[2], 0.15 * h, c * 0.95, 8, (1, 1.15, 0.28))


def horse(mat, x, y, z, h, c, ang=0.0, rear=0.0, seg=5):
    """A horse in profile, its head towards +u, h = height at the withers; rear = 0…1 lifts the forehand."""
    t = 0.55 * rear
    P = lambda u, v, w=0.0: ((u * math.cos(t) - (v - 0.5) * math.sin(t)) * h, (0.5 + 0.35 * rear + u * math.sin(t) + (v - 0.5) * math.cos(t)) * h, w * h)   # noqa: E731
    with at(ang, x, z, y):
        L = lambda a, b, r0, r1, n=seg: limb(mat, a, b, r0 * h, r1 * h, c, n)                 # noqa: E731
        L(P(-0.5, 0.78), P(0.05, 0.74), 0.22, 0.2, 7); L(P(0.05, 0.74), P(0.5, 0.82), 0.2, 0.17, 7)
        L(P(0.42, 0.88), P(0.72, 1.3), 0.15, 0.09); L(P(0.7, 1.32), P(1.0, 1.12), 0.095, 0.05); L(P(-0.68, 0.85), P(-0.92, 0.4), 0.06, 0.02, 4)
        for u, w in ((-0.55, 0.12), (-0.55, -0.12)):
            a = P(u, 0.7, w); k = (a[0] + 0.12 * h, 0.36 * h, w * h); f = (a[0] - 0.02 * h, 0.0, w * h)
            L(a, k, 0.12, 0.05); L(k, f, 0.045, 0.035)
        for u, w, g in ((0.42, 0.11, 0.0), (0.42, -0.11, 0.5)):
            a = P(u, 0.68, w)
            if rear > 0.05 or g:
                k = P(u + 0.2, 0.42 + 0.1 * g, w); f = P(u + 0.12, 0.2, w)
            else:
                k = (a[0], 0.34 * h, w * h); f = (a[0], 0.0, w * h)
            L(a, k, 0.08, 0.045); L(k, f, 0.04, 0.035)


def vault(mat, r, ys, z0, z1, c, na=7, nz=5, d=0.2, frame=0.22, rib=None, boss=True, a0=0.0, a1=math.pi, cp=None, u=0.0):
    """A barrel vault along w with sunk coffers seen from below: radius r, springing ys, na × nz coffers d deep."""
    c = np.asarray(c, float); cp = c * 0.9 if cp is None else np.asarray(cp, float)
    dz = (z1 - z0) / nz; da = (a1 - a0) / na
    S = lambda rr, a, z: (u + rr * math.cos(a), ys + rr * math.sin(a), z)                    # noqa: E731
    fa = frame / r
    for i in range(na):
        p, q = a0 + i * da, a0 + (i + 1) * da
        m = (p + q) / 2
        n = (-math.cos(m), -math.sin(m), 0)
        for j in range(nz):
            a, b = z0 + j * dz, z0 + (j + 1) * dz
            O = [(p, a), (q, a), (q, b), (p, b)]; I = [(p + fa, a + frame), (q - fa, a + frame), (q - fa, b - frame), (p + fa, b - frame)]
            zc = (a + b) / 2
            for k in range(4):
                o0, o1, i0, i1 = O[k], O[(k + 1) % 4], I[k], I[(k + 1) % 4]
                add(mat, [S(r, *o0), S(r, *o1), S(r, *i1), S(r, *i0)], c, n)
                mm = ((i0[0] + i1[0]) / 2, (i0[1] + i1[1]) / 2)
                t = (m - mm[0]) * r
                add(mat, [S(r, *i0), S(r, *i1), S(r + d, *i1), S(r + d, *i0)], c * 0.94, (-math.sin(m) * t, math.cos(m) * t, zc - mm[1]))
            add(mat, [S(r + d, *k) for k in I], cp, n)
            if boss:
                g = 0.3 * min(da * r, dz) - 0.3 * frame
                B = [S(r + d * 0.9, m - g / r, zc - g), S(r + d * 0.9, m + g / r, zc - g), S(r + d * 0.9, m + g / r, zc + g), S(r + d * 0.9, m - g / r, zc + g)]
                top = S(r + d * 0.2, m, zc)
                for k in range(4):
                    e = (np.array(B[k]) + np.array(B[(k + 1) % 4])) / 2 - np.array(top)
                    add(mat, [B[k], B[(k + 1) % 4], top], c * 1.03, np.array(n) + 0.5 * e / max(np.linalg.norm(e), 1e-6))


def fret(mat, u0, u1, y, h, c, w, ground=None):
    """A band of Greek keys, h high; ground = colour of the sunk field behind."""
    if ground is not None:
        rect(mat, u0, u1, y, y + h, ground, w - 0.02)
    n = max(1, int(round((u1 - u0) / (1.15 * h)))); g = (u1 - u0) / n; t = 0.13 * h
    for i in range(n):
        a = u0 + i * g + 0.06 * g; b = a + 0.88 * g
        for p in ((a, b, y + h - t, y + h), (a, a + t, y, y + h - t), (a + t, b - 2 * t, y, y + t), (b - 3 * t, b - 2 * t, y + t, y + 0.62 * h), (a + 2.2 * t, b - 3 * t, y + 0.62 * h - t, y + 0.62 * h), (b - t, b, y, y + h - t)):
            if p[1] > p[0]:
                rect(mat, *p, c, w)


def column(mat, x, z, y0, y1, r, c, order="ionic", seg=12, cmat=None, cc=None, ang=0.0, flutes=False):
    """A free or engaged column from y0 to y1: base, tapered shaft and its capital (tuscan, ionic, corinthian)."""
    cmat, cc = cmat or mat, c if cc is None else cc
    hc = {"tuscan": 0.55, "ionic": 0.75, "corinthian": 2.2}[order] * r * 1.1
    with at(ang, x, z):
        bx(cmat, -1.4 * r, 1.4 * r, y0, y0 + 0.3 * r, -1.4 * r, 1.4 * r, cc)
        lat(cmat, [(1.38 * r, y0 + 0.3 * r), (1.38 * r, y0 + 0.55 * r), (1.12 * r, y0 + 0.75 * r)], cc, seg)
        yb, yt = y0 + 0.75 * r, y1 - hc - 0.02
        if flutes:
            n = 16
            for i in range(n):
                a = 2 * math.pi * i / n; b = 2 * math.pi * (i + 0.72) / n; e = 2 * math.pi * (i + 1) / n; m = (b + e) / 2
                f = lambda q, k, y, t: (q * k * math.sin(t), y, q * k * math.cos(t))      # noqa: E731
                add(mat, [f(r, 1, yb, a), f(r, 1, yb, b), f(r, 0.86, yt, b), f(r, 0.86, yt, a)], c, (math.sin((a + b) / 2), 0, math.cos((a + b) / 2)))
                add(mat, [f(r, 0.93, yb, b), f(r, 0.93, yb, e), f(r, 0.8, yt, e), f(r, 0.8, yt, b)], np.array(c) * 0.72, (math.sin(m), 0, math.cos(m)))
        else:
            lat(mat, [(1.0 * r, yb), (0.98 * r, yb + 0.33 * (yt - yb)), (0.86 * r, yt)], c, seg)
        k = 0.86 * r
        if order == "tuscan":
            lat(cmat, [(k * 1.08, yt), (k * 1.08, yt + 0.08 * r), (k, yt + 0.1 * r), (k, yt + 0.28 * hc), (k * 1.32, y1 - 0.4 * hc)], cc, seg)
            bx(cmat, -1.25 * r, 1.25 * r, y1 - 0.4 * hc, y1, -1.25 * r, 1.25 * r, cc, "xXzZYy")
        elif order == "ionic":
            lat(cmat, [(k * 1.05, yt), (k * 1.25, y1 - 0.55 * hc), (k * 1.25, y1 - 0.25 * hc)], cc, seg)
            bx(cmat, -1.3 * r, 1.3 * r, y1 - 0.25 * hc, y1, -1.2 * r, 1.2 * r, cc, "xXzZYy")
            for q in (-1, 1):
                for w in (0, 180):
                    with at(w):
                        disc(cmat, q * 1.12 * r, y1 - 0.62 * hc, 0.46 * r, cc, 1.12 * r, 10)
                        disc(cmat, q * 1.12 * r, y1 - 0.62 * hc, 0.15 * r, np.array(cc) * 0.72, 1.14 * r, 6)
                m = cyl(0.46 * r, 0.46 * r, 2.2 * r, cc, 8).R(math.pi / 2, 0, 0)
                m.v[:, 2] -= (m.v[:, 2].min() + m.v[:, 2].max()) / 2
                mesh(cmat, m.T(q * 1.12 * r, y1 - 0.62 * hc, 0))
        else:
            yc = y1 - 0.14 * hc
            lat(cmat, [(k * 1.0, yt), (k * 1.02, yt + 0.5 * hc), (k * 1.3, yc)], np.array(cc) * 0.85, 8)
            for row, (h0, rr) in enumerate(((0.4, 1.22), (0.68, 1.34))):
                for i in range(8):
                    a = 2 * math.pi * (i + 0.5 * row) / 8
                    with at(math.degrees(a)):
                        w = 0.3 * r
                        add(cmat, [(-w, yt + 0.02, k * 1.03), (w, yt + 0.02, k * 1.03), (w * 0.9, yt + h0 * hc, k * rr * 0.98), (-w * 0.9, yt + h0 * hc, k * rr * 0.98)], cc, (0, 0, 1))
                        add(cmat, [(-w * 0.9, yt + h0 * hc, k * rr * 0.98), (w * 0.9, yt + h0 * hc, k * rr * 0.98), (0, yt + (h0 - 0.1) * hc, k * rr * 1.28)], cc, (0, 1, 0.4))
            for i in range(4):
                with at(45 + 90 * i):
                    limb(cmat, (0, yt + 0.6 * hc, k * 1.1), (0, yc - 0.02, k * 1.75), 0.1 * r, 0.24 * r, cc, 5)
            bx(cmat, -1.28 * r, 1.28 * r, yc, y1, -1.28 * r, 1.28 * r, cc, "xXzZYy")


def pilaster(mat, u, y0, y1, wd, d, c, w=0.0, order="ionic", cmat=None, cc=None):
    """A flat pilaster on a wall (centre u, width wd, projection d) with its base and capital."""
    cmat, cc = cmat or mat, c if cc is None else cc
    r = wd / 2
    hc = {"tuscan": 0.6, "ionic": 0.8, "corinthian": 2.2}[order] * r
    bx(cmat, u - r * 1.18, u + r * 1.18, y0, y0 + 0.45 * r, w, w + d + 0.12 * r, cc, "xXZY")
    bx(mat, u - r, u + r, y0 + 0.45 * r, y1 - hc, w, w + d, c, "xXZ")
    if order == "corinthian":
        bx(cmat, u - r * 0.98, u + r * 0.98, y1 - hc, y1 - 0.14 * hc, w, w + d * 0.95, np.array(cc) * 0.85, "xXZ")
        for h0, g, n in ((0.42, 0.12, 3), (0.72, 0.2, 2)):
            for i in range(n):
                x = u + ((i + 0.5) / n * 2 - 1) * r
                q = r / n * 0.8
                add(cmat, [(x - q, y1 - hc, w + d), (x + q, y1 - hc, w + d), (x + q * 0.7, y1 - hc + h0 * hc, w + d + g * r * 1.6), (x - q * 0.7, y1 - hc + h0 * hc, w + d + g * r * 1.6)], cc, (0, 0, 1))
        for q in (-1, 1):
            limb(cmat, (u + q * 0.7 * r, y1 - 0.45 * hc, w + d), (u + q * 1.15 * r, y1 - 0.18 * hc, w + d + 0.25 * r), 0.08 * r, 0.2 * r, cc, 4)
        bx(cmat, u - r * 1.25, u + r * 1.25, y1 - 0.14 * hc, y1, w, w + d + 0.25 * r, cc, "xXZYy")
        return
    bx(cmat, u - r, u + r, y1 - hc, y1 - 0.25 * hc, w, w + d + 0.06 * r, cc, "xXZy")
    bx(cmat, u - r * 1.22, u + r * 1.22, y1 - 0.25 * hc, y1, w, w + d + 0.2 * r, cc, "xXZYy")
    if order == "ionic":
        for q in (-1, 1):
            prism_u = u + q * 0.98 * r
            disc(cmat, prism_u, y1 - 0.62 * hc, 0.42 * r, cc, w + d + 0.16 * r, 8)
            disc(cmat, prism_u, y1 - 0.62 * hc, 0.17 * r, np.array(cc) * 0.72, w + d + 0.18 * r, 6)


# ── Lettering, pediments and roofs with light wells ──────────────────────────
FONT = {
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
}


def letters(text, y, w, px, c=(0.2, 0.19, 0.18), mat="hierro", u=0.0):
    """Capital letters 7·px high, centred on u at height y, in the plane w."""
    x = u - (len(text) * 6 - 1) * px / 2
    for ch in text:
        for r, row in enumerate(FONT.get(ch, [])):
            a = None
            for k, bit in enumerate(row + "0"):
                if bit == "1" and a is None:
                    a = k
                if bit == "0" and a is not None:
                    rect(mat, x + a * px, x + k * px, y + (3 - r) * px, y + (4 - r) * px, c, w); a = None
        x += 6 * px


def pediment(mat, w0, y0, y1, c, out=1.2, h=1.1, n=12, cmat=None):
    """The triangle of a temple front (centred on u = 0, plane w = 0): raking cornice standing out, tympanum, modillions.
    w0 = half the width at the foot y0, y1 = apex, out = projection, h = depth of the cornice."""
    c = np.asarray(c)
    k = (y1 - y0) / w0
    P = lambda d: [(-w0 + d / k, y0), (0, y1 - d), (w0 - d / k, y0)]              # noqa: E731
    for d0, d1, w, cc in ((0.0, 0.36 * h, out, c), (0.36 * h, 0.52 * h, 0.78 * out, c * 0.93), (0.52 * h, h, 0.2 * out, c * 0.97)):
        a, b = P(d0), P(d1)
        strip(mat, a, b, cc, w)
        for p, q, s in ((b[0], b[1], 1), (b[1], b[2], -1)):
            add(mat, [(p[0], p[1], w), (q[0], q[1], w), (q[0], q[1], 0), (p[0], p[1], 0)], cc * 0.85, (0.3 * s, -1, 0))
    flat(mat, P(h), c * 0.87, 0)
    g = (w0 - h / k) / (n + 0.3)
    for j in range(n):
        for q in (-1, 1):
            x = q * (j + 0.6) * g
            y = y1 - 0.52 * h - abs(x) * k
            e = 0.23 * g * k * q
            add(cmat or mat, [(x - 0.23 * g, y - 0.2 * h + e, 0.7 * out), (x + 0.23 * g, y - 0.2 * h - e, 0.7 * out), (x + 0.23 * g, y - e, 0.7 * out), (x - 0.23 * g, y + e, 0.7 * out)], c, (0, 0, 1))


def pit(mat, x0, x1, z0, z1, y0, y1, c, floor="suelo", cf=(0.7, 0.68, 0.64)):
    """A light well: its four walls seen from inside and its floor. Returns the rectangle for tiled()."""
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    m = ((x0 + x1) / 2, (z0 + z1) / 2)
    for a, b in zip(P, P[1:] + P[:1]):
        add(mat, [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], c, (m[0] - (a[0] + b[0]) / 2, 0, m[1] - (a[1] + b[1]) / 2))
    deck(floor, P, y0, cf)
    return x0, x1, z0, z1


def tiled(mat, x0, x1, z0, z1, y, c, holes=()):
    """A flat roof in rectangles round the holes [(x0, x1, z0, z1)] (cap() fails with many holes)."""
    xs = sorted({x0, x1} | {v for h in holes for v in h[:2]}); zs = sorted({z0, z1} | {v for h in holes for v in h[2:]})
    for za, zb in zip(zs, zs[1:]):
        a = None
        for xa, xb in zip(xs, xs[1:]):
            m = ((xa + xb) / 2, (za + zb) / 2)
            hole = any(h[0] < m[0] < h[1] and h[2] < m[1] < h[3] for h in holes)
            a = xa if a is None and not hole else a
            if a is not None and (hole or xb == xs[-1]):
                e = xa if hole else xb
                up(mat, [(a, y, za), (e, y, za), (e, y, zb), (a, y, zb)], c); a = None


# ── Carved relief ────────────────────────────────────────────────────────────
def caps_man(x, y, h, lean=0.0, z=0.0, pose=0, wing=0):
    """A figure h tall standing at (x, y) as capsules (x0, y0, x1, y1, r0, r1, z), for relief(); lean in radians."""
    P = lambda a, b: (x + (a * math.cos(lean) + b * math.sin(lean)) * h, y + (b * math.cos(lean) - a * math.sin(lean)) * h)    # noqa: E731
    L = [((0, 0.5), (0, 0.76), 0.10, 0.12), ((0, 0.90), (0, 0.92), 0.066, 0.066), ((-0.04, 0.5), (-0.09 - 0.05 * (pose % 2), 0.02), 0.075, 0.045),
         ((0.04, 0.5), (0.09 + 0.06 * (pose % 3), 0.02), 0.075, 0.045)]
    a = [((0.3, 0.62), (0.34, 0.86)), ((0.2, 0.6), (0.06, 0.55)), ((0.28, 0.95), (0.34, 1.05))][pose % 3]
    b = [((-0.2, 0.58), (-0.08, 0.5)), ((-0.24, 0.6), (-0.33, 0.72)), ((-0.18, 0.56), (-0.2, 0.42))][(pose // 3) % 3]
    for s, (e, g) in ((0.13, a), (-0.13, b)):
        L += [((s, 0.76), e, 0.045, 0.04), (e, g, 0.04, 0.032)]
    if pose % 4 == 0:
        L.append(((0, 0.5), (0.02, 0.1), 0.12, 0.13))
    if wing:
        L += [((wing * 0.05, 0.75), (wing * 0.45, 1.0), 0.08, 0.1), ((wing * 0.45, 1.0), (wing * 0.62, 0.62), 0.1, 0.02), ((wing * 0.2, 0.8), (wing * 0.4, 0.55), 0.07, 0.03)]
    return [(*P(*p), *P(*q), r0 * h, r1 * h, z) for p, q, r0, r1 in L]


def caps_horse(x, y, h, s=1, z=0.0, rear=0.0):
    """A horse h high at the withers in profile (s = 1 looks to +u), with its rider."""
    c, n = math.cos(rear), math.sin(rear)
    P = lambda a, b: (x + s * (a * c - b * n) * h, y + (a * n + b * c) * h)          # noqa: E731
    L = [((-0.45, 0.78), (0.4, 0.82), 0.26, 0.24), ((0.45, 0.9), (0.72, 1.28), 0.17, 0.11), ((0.72, 1.3), (0.98, 1.12), 0.1, 0.06), ((-0.68, 0.85), (-0.88, 0.35), 0.06, 0.05),
         ((-0.55, 0.65), (-0.62, 0.0), 0.11, 0.05), ((-0.4, 0.65), (-0.3, 0.02), 0.11, 0.05), ((0.4, 0.65), (0.62, 0.3), 0.09, 0.05), ((0.62, 0.3), (0.5, 0.05), 0.05, 0.05),
         ((0.3, 0.65), (0.32, 0.0), 0.09, 0.05), ((-0.05, 1.05), (0.0, 1.5), 0.16, 0.15), ((0.02, 1.74), (0.02, 1.78), 0.11, 0.11), ((0.05, 1.45), (0.35, 1.6), 0.07, 0.05),
         ((0.0, 1.0), (0.12, 0.6), 0.1, 0.06)]
    return [(*P(*p), *P(*q), r0 * h, r1 * h, z) for p, q, r0, r1 in L]


def crowd(u0, u1, y0, y1, seed=0, horses=0.2, rows=1, gap=0.36):
    """The figures of a crowded panel, back rows higher and shallower."""
    G = np.random.default_rng(seed)
    out = []
    H_ = y1 - y0
    h = H_ * (0.86 if rows == 1 else 0.66)
    for r in range(rows - 1, -1, -1):
        x = u0 + 0.12 * h
        yy = y0 + (H_ - h * 1.05) * r / max(rows - 1, 1)
        while x < u1 - 0.1 * h:
            if G.random() < horses and x < u1 - 0.55 * h and r == 0:
                out += caps_horse(x + 0.3 * h, yy, 0.5 * h, G.choice([-1, 1]), -0.35 * r, G.uniform(0, 0.35)); x += 0.62 * h
            else:
                out += caps_man(x, yy, h * G.uniform(0.92, 1.04), G.normal(0, 0.09), -0.35 * r, int(G.integers(0, 12))); x += gap * h * G.uniform(0.85, 1.15)
    return out


def relief(mat, u0, u1, y0, y1, w, c, caps, d=0.16, cell=0.11, mask=None, seed=0):
    """A carved panel: the capsules caps [(x0, y0, x1, y1, r0, r1, z)] stand out of the plane w by up to d; the hollows are darker.
    mask(u, y) -> bool keeps only part of the grid."""
    nu, ny = max(2, int(round((u1 - u0) / cell))), max(2, int(round((y1 - y0) / cell)))
    U, Y = np.meshgrid(np.linspace(u0, u1, nu + 1), np.linspace(y0, y1, ny + 1))
    Hh = np.zeros_like(U)
    for a, b, e, f, r0, r1, z in caps:
        dx, dy = e - a, f - b
        t = np.clip(((U - a) * dx + (Y - b) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
        r = np.maximum(r0 + (r1 - r0) * t, 0.62 * cell)
        q = 1 - ((U - a - t * dx) ** 2 + (Y - b - t * dy) ** 2) / r ** 2
        Hh = np.maximum(Hh, np.where(q > 0, (0.45 + 0.55 * np.sqrt(np.maximum(q, 0))) * (1 + z) * (0.8 + 0.2 * np.sin(9 * U / max(r0, 0.05) * 0.2)), 0))
    c = np.asarray(c, float)
    C = c * (0.60 + 0.46 * np.clip(Hh, 0, 1))[..., None]
    V = np.stack([U, Y, w + 0.012 + d * Hh], -1).reshape(-1, 3)
    i = (np.arange(ny)[:, None] * (nu + 1) + np.arange(nu)).ravel()
    if mask is not None:
        i = i[np.asarray(mask((U[:-1, :-1] + U[1:, 1:]) / 2, (Y[:-1, :-1] + Y[1:, 1:]) / 2)).ravel()]
    F = np.concatenate([np.stack([i, i + 1, i + nu + 2], 1), np.stack([i, i + nu + 2, i + nu + 1], 1)])
    mesh(mat, Mesh(V, F, C.reshape(-1, 3)))


def tondo(mat, u, y, r, w, c, caps, d=0.16, seg=28, cell=0.1):
    """A round relief with its moulded rim (which hides the steps of the grid)."""
    a = np.linspace(0, 2 * math.pi, seg + 1)
    relief(mat, u - r * 1.06, u + r * 1.06, y - r * 1.06, y + r * 1.06, w, c, caps, d, cell, lambda p, q: np.hypot(p - u, q - y) < r * 1.05)
    for ra, rb, wa, wb, k in ((r * 1.13, r * 1.12, 0.0, 0.13, 0.95), (r * 1.12, r * 1.04, 0.13, 0.15, 1.06), (r * 1.04, r * 0.98, 0.15, 0.0, 0.8)):
        P, Q = [[(u + q * math.cos(t), y + q * math.sin(t), w + h) for t in a] for q, h in ((ra, wa), (rb, wb))]
        for j in range(seg):
            m = (a[j] + a[j + 1]) / 2
            add(mat, [P[j], P[j + 1], Q[j + 1], Q[j]], np.asarray(c) * k, (math.cos(m) * (1 if wb >= wa else -1), math.sin(m) * (1 if wb >= wa else -1), 0.8))


# ── Output ───────────────────────────────────────────────────────────────────
LOOK = {"gilt": METAL, "water": {"metallic": 0.0, "roughness": 0.12}, "marmol": {"roughness": 0.6}, "taracea": {"roughness": 0.6}}


FOLD = (("hierro", ("gilt", "tela", "steel", "bronce", "lead", "metal"), 2600), ("suelo", ("cesped", "empedrado", "rock"), 60),
        ("stone", ("marmol", "plaster"), 120))


def loop(mat, A, ya, B, yb, c, n):
    """A closed band between two plans of the same number of points; c: one colour or one per side; n: out | in | up | down."""
    A, B, k = np.asarray(A, float), np.asarray(B, float), len(A)
    ya, yb = np.broadcast_to(ya, k), np.broadcast_to(yb, k)
    P, Q = np.stack([A[:, 0], ya, A[:, 1]], 1), np.stack([B[:, 0], yb, B[:, 1]], 1)
    j = (np.arange(k) + 1) % k
    V = np.stack([P, P[j], Q[j], Q], 1)
    nn = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]) + np.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 0])
    m = V.mean(1) - np.array([A[:, 0].mean(), 0, A[:, 1].mean()])
    s = {"up": nn[:, 1], "down": -nn[:, 1], "out": nn[:, 0] * m[:, 0] + nn[:, 2] * m[:, 2], "in": -nn[:, 0] * m[:, 0] - nn[:, 2] * m[:, 2]}[n]
    o = np.arange(k) * 4
    F = np.where((s < 0)[:, None, None], np.stack([np.stack([o, o + 2, o + 1], 1), np.stack([o, o + 3, o + 2], 1)], 1),
                 np.stack([np.stack([o, o + 1, o + 2], 1), np.stack([o, o + 2, o + 3], 1)], 1)).reshape(-1, 3)
    c = np.broadcast_to(np.asarray(c, float), (k, 3))
    mesh(mat, Mesh(V.reshape(-1, 3), F, np.repeat(c, 4, 0)))


def football(y, L=105.0, W=68.0, c=(0.30, 0.50, 0.20), stripes=18):
    """A football pitch at the height y with its long side on x: mown stripes, lines and goals."""
    c, ln, w = np.array(c), (0.93, 0.94, 0.90), 0.14
    for k in range(stripes):
        x0 = -L / 2 + L * k / stripes
        bx("cesped", x0, x0 + L / stripes, y, y + 0.03, -W / 2, W / 2, c * (1.06 if k % 2 else 0.9), "Y")

    def line(xa, xb, za, zb):
        bx("plaster", xa - w / 2, xb + w / 2, y, y + 0.08, za - w / 2, zb + w / 2, ln, "Y")

    for z in (-W / 2, W / 2):
        line(-L / 2, L / 2, z, z)
    for x in (-L / 2, 0.0, L / 2):
        line(x, x, -W / 2, W / 2)
    for s in (-1, 1):
        for d, h in ((16.5, 20.16), (5.5, 9.16)):
            a, b = sorted((s * L / 2, s * (L / 2 - d)))
            line(a, b, -h, -h); line(a, b, h, h); line(s * (L / 2 - d), s * (L / 2 - d), -h, h)
        g = s * (L / 2 + 0.06)
        for z in (-3.66, 3.66):
            bx("plaster", g - 0.06, g + 0.06, y, y + 2.44, z - 0.06, z + 0.06, ln, "xXzZ")
        bx("plaster", g - 0.06, g + 0.06, y + 2.32, y + 2.44, -3.66, 3.66, ln, "xXYy")
    t = np.linspace(0, 2 * math.pi, 33)
    for a, b in zip(t, t[1:]):
        add("plaster", [(r * math.cos(q), y + 0.08, r * math.sin(q)) for r, q in ((9.08, a), (9.22, a), (9.22, b), (9.08, b))], ln, (0, 1, 0))


def fold():
    """Every part is a draw call: the small ones join another part whose finish is alike (the colour is in the vertices)."""
    for to, names, few in FOLD:
        if to == "suelo" and to not in D:
            continue
        for k in names:
            if k in D and sum(len(f) for f in D[k][1]) <= few and (to in D or k != names[0]):
                V, F, C = D.pop(k)
                T = D.setdefault(to, ([], [], []))
                T[0].extend(V); T[1].extend(F); T[2].extend(C)


def grid(mat, u0, u1, y0, y1, rows, cols, c, d=0.3, w=0.0, glass=(0.29, 0.34, 0.37), blind=(0.62, 0.55, 0.47), share=0.35,
         seed=1, mull=True, cs=None, ms=None, reveal=None):
    """A wall with a regular grid of windows, cheap enough for a tower: rows [(sill, head)], cols [(u, width)].
    Piers and glass run the whole height; cs/ms give the panels under the windows another colour and material;
    share of the windows have their blind partly down."""
    R = np.random.default_rng(seed)
    cs, ms, cr = c if cs is None else cs, ms or mat, np.asarray(c) * 0.92 if reveal is None else reveal
    cols = sorted(cols)
    e = [u0] + [x for u, wd in cols for x in (u - wd / 2, u + wd / 2)] + [u1]
    for a, b in zip(e[::2], e[1::2]):
        if b - a > 1e-3:
            rect(mat, a, b, y0, y1, c, w)
    if not rows:
        return
    ya, yb = rows[0][0], rows[-1][1]
    edge = [y0] + [y for r in rows for y in r] + [y1]
    for u, wd in cols:
        a, b = u - wd / 2, u + wd / 2
        add(mat, [(a, ya, w), (a, ya, w - d), (a, yb, w - d), (a, yb, w)], cr, (1, 0, 0))
        add(mat, [(b, ya, w), (b, ya, w - d), (b, yb, w - d), (b, yb, w)], cr, (-1, 0, 0))
        rect("glass", a, b, ya, yb, np.asarray(glass) * R.uniform(0.92, 1.08), w - d)
        if mull:
            rect("hierro", u - 0.04, u + 0.04, ya, yb, (0.72, 0.71, 0.68), w - d + 0.03)
        for k, (p, q) in enumerate(zip(edge[::2], edge[1::2])):
            if q - p > 1e-3:
                rect(ms, a, b, p, q, cs, w)
                if k:
                    add(ms, [(a, p, w), (b, p, w), (b, p, w - d), (a, p, w - d)], cr * 0.9, (0, -1, 0))
                if k < len(rows):
                    up(ms, [(a, q, w), (b, q, w), (b, q, w - d), (a, q, w - d)], cs)
        for p, q in rows:
            if R.random() < share:
                rect("plaster", a, b, q - (q - p) * R.choice((0.35, 0.6, 1.0)), q, blind, w - d + 0.06)


def cols_for(u0, u1, n, wd):
    """n window columns of width wd evenly spaced between u0 and u1."""
    return [(u0 + (i + 0.5) * (u1 - u0) / n, wd) for i in range(n)]


def pad(x, y, z, r, c, seed=0, n=9, dome=0.3, droop=0.25, mat="jardin", core=0.5):
    """A bough of foliage seen as a jagged table: n tips round a domed middle, dark underneath, light at the tips."""
    R = np.random.default_rng(seed)
    c = np.asarray(c, float) * R.uniform(0.9, 1.1)
    a = np.arange(2 * n) * math.pi / n + R.uniform(0, 6)
    q = np.where(np.arange(2 * n) % 2 == 0, R.uniform(0.8, 1.15, 2 * n), core * R.uniform(0.85, 1.2, 2 * n)) * r
    P = np.stack([x + q * np.cos(a), y - droop * q * q / r + R.uniform(-0.04, 0.04, 2 * n) * r, z + q * np.sin(a)], 1)
    V = np.vstack([P, [(x, y + dome * r, z)], P, [(x, y - 0.1 * r, z)]])
    C = np.vstack([np.outer(np.where(np.arange(2 * n) % 2 == 0, 1.12, 0.8), c), [c * 0.95], np.outer(np.full(2 * n, 0.55), c), [c * 0.38]])
    m, i = 2 * n, np.arange(2 * n)
    j = (i + 1) % m
    F = np.vstack([np.stack([np.full(m, m), j, i], 1), np.stack([np.full(m, 2 * m + 1), i + m + 1, j + m + 1], 1)])
    mesh(mat, Mesh(V, F, C))


def fir(x, z, y, h, r, c, seed=0, tiers=12, n=8, bare=0.12, taper=0.8, droop=0.45, bark=(0.36, 0.26, 0.2), mat="jardin"):
    """A conifer: the trunk and overlapping skirts of drooping boughs, wide below and pointed above."""
    R = np.random.default_rng(seed)
    limb("madera", (x, y - 0.3, z), (x, y + h * 0.9, z), max(0.12, h * 0.024), 0.03, np.asarray(bark) * R.uniform(0.9, 1.1), 6)
    for k in range(tiers):
        t = k / max(tiers - 1, 1)
        q = r * (1 - t) ** taper * R.uniform(0.82, 1.12) + 0.035 * h ** 0.5 * 2
        yb = y + h * (bare + (0.96 - bare) * t)
        pad(x + R.normal(0, 0.04) * q, yb + droop * q * 0.4, z + R.normal(0, 0.04) * q, q, c, int(R.integers(1 << 30)), n if t < 0.7 else 6,
            min(1.6 * h * (0.96 - bare) / tiers / q, 1.4), droop, mat, 0.55)


def clump(x, y, z, r, c, seed=0, n=7, h=0.8, mat="jardin"):
    """A rounded, ragged mass of leaves: domed above, its rim in tips, drawn in and dark below."""
    R = np.random.default_rng(seed)
    c = np.asarray(c, float) * R.uniform(0.9, 1.1)
    V, C = [(x + R.normal(0, 0.1) * r, y + h * r, z + R.normal(0, 0.1) * r)], [c * 1.12]
    o = R.uniform(0, 6)
    for m, q, e, k in ((n, 0.62, 0.66, 1.05), (2 * n, 1.0, 0.0, 0.92), (n, 0.55, -0.42, 0.5)):
        for i in range(m):
            a = o + 2 * math.pi * (i + (0.25 if m == 2 * n else 0)) / m
            g = q * r * (R.uniform(1.0, 1.2) if m == 2 * n and i % 2 else R.uniform(0.8, 0.95) if m == 2 * n else R.uniform(0.85, 1.15))
            V.append((x + g * math.cos(a), y + (e + R.uniform(-0.12, 0.12) - (0.16 if m == 2 * n and i % 2 else 0)) * h * r, z + g * math.sin(a)))
            C.append(c * k * R.uniform(0.88, 1.12))
    V.append((x, y - 0.4 * h * r, z)); C.append(c * 0.4)
    F, a1, a2, a3, e = [], 1, 1 + n, 1 + 3 * n, 1 + 4 * n
    for i in range(n):
        j = (i + 1) % n
        F += [(0, a1 + j, a1 + i), (a1 + i, a1 + j, a2 + 2 * i + 1), (a1 + i, a2 + 2 * i + 1, a2 + 2 * i), (a1 + j, a2 + 2 * j, a2 + 2 * i + 1),
              (a2 + 2 * i, a2 + 2 * i + 1, a3 + i), (a2 + 2 * i + 1, a3 + j, a3 + i), (a2 + 2 * i + 1, a2 + 2 * j, a3 + j), (e, a3 + i, a3 + j)]
    mesh(mat, Mesh(np.array(V), np.array(F), np.array(C)))


def leafy(x, z, y, h, r, c, seed=0, n=18, trunk=0.3, bark=(0.36, 0.30, 0.24), mat="jardin"):
    """A broad-leaved tree: a trunk, a few boughs and a crown of overlapping ragged clumps."""
    R = np.random.default_rng(seed)
    b = np.asarray(bark) * R.uniform(0.9, 1.1)
    f = np.array((x, y + h * trunk, z))
    limb("madera", (x, y - 0.3, z), f, max(0.1, h * 0.028), max(0.07, h * 0.02), b, 6)
    ry, cy = h * (1 - trunk) / 2, y + h * (1 + trunk) / 2
    for k in range(n):
        w = -0.8 + 1.68 * (k + 0.5) / n
        a = k * 2.4 + R.uniform(-0.3, 0.3)
        g = math.sqrt(max(0.05, 1 - w * w)) * R.uniform(0.45, 0.8)
        p = np.array((x + r * g * math.cos(a), cy + ry * w * 0.86, z + r * g * math.sin(a)))
        if k % 3 == 0:
            limb("madera", f, p, max(0.06, h * 0.011), 0.03, b, 4)
        clump(p[0], p[1], p[2], r * R.uniform(0.3, 0.44), np.asarray(c) * (0.84 + 0.15 * (w + 0.8)), int(R.integers(1 << 30)), 6, 0.72, mat)


def save(q, footprint=None, vary=0.09, freq=0.06, plain=("gilt", "water"), look=None, seed=7, foot=0.0, join=None):
    """Write models/<q>/model.glb with one part per material and a light, large-scale variation of tone.
    join = {"small": "big"}: materials of few triangles drawn with another one (each material is one more draw call)."""
    fold()
    for k, to in (join or {}).items():
        if k in D:
            o = D.setdefault(to, ([], [], []))
            for a, b in zip(o, D.pop(k)):
                a.extend(b)
    parts = []
    for mat, (V, F, C) in D.items():
        o, FF = 0, []
        for v, f in zip(V, F):
            FF.append(f + o); o += len(v)
        m = Mesh(np.vstack(V), np.vstack(FF), np.vstack(C))
        t = m.v[m.f]
        ok = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-6
        m.f = m.f[ok]
        if mat not in plain and mat != "rock":
            m.c = m.c * (1 - vary / 2 + vary * fbm(m.v, freq, seed, 2))[:, None]
        m.c = np.clip(m.c, 0, 1)
        parts.append((mat, m, {"material": mat}))
    out = ROOT / "models" / q
    tris, size = write_glb(out / "model.glb", parts, roughness=0.88, materials={k: {**LOOK.get(k, {}), **(look or {}).get(k, {})} for k in D if k != "stone"})
    p = out / "meta.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    j["triangles"] = int(tris)
    if footprint is not None:
        j["footprint"] = [[round(float(x), 1), round(float(z), 1)] for x, z in footprint]
    p.write_bytes((json.dumps(j, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{q}: {tris} triangles, {size / 1e6:.2f} MB")
    for name, m, _ in parts:
        print(f"  {name}: {m.tris} tris, y {m.v[:, 1].min():.1f}..{m.v[:, 1].max():.1f}")
