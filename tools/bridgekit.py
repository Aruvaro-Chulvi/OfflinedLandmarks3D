"""Stone bridges of many arches, for archkit: faces with voussoirs, vaults, piers, cutwaters, parapets, lamps.

Author: Álvaro C. Chulvi (with AI assistance). MIT.
The bridge lies along X; a bay is given by its two piers. `bend(zc)` moves everything already drawn onto a bent axis.
"""
from __future__ import annotations

import math

import numpy as np

import archkit as A

arr = np.array


def face(mat, pts, c, z, s):
    """A polygon [(x, y)] on the side s (+1: +Z, -1: -Z) at the distance z from the axis."""
    with A.at(0 if s > 0 else 180):
        A.flat(mat, [(x * s, y) for x, y in pts], c, z)


def curve(xa, xb, ys, rise, n=14, grow=0.0):
    xc, r = (xa + xb) / 2, (xb - xa) / 2
    return [(xc + (r + grow) * math.cos(a), ys + (rise + grow) * math.sin(a)) for a in np.linspace(math.pi, 0, n + 1)]


class Bay:
    def __init__(self, xa, xb, ys, rise):
        self.a, self.b, self.ys, self.rise = xa, xb, ys, rise


def hole(xa, xb, y0, ys, n=6):
    """A small opening over a pier: jambs from y0 to ys, a round head."""
    return [(xa, y0)] + curve(xa, xb, ys, (xb - xa) / 2, n) + [(xb, y0)]


def spandrel(mat, bay, xl, xr, yl, yr, base, c, W, top, left=None, right=None):
    """The two faces of a bay between the pier axes xl and xr, down to `base`; left/right: half an opening
    (half width, sill, springing) cut on the pier axis."""
    def half(o, x, s):
        if o is None:
            return []
        h, y0, y1 = o
        q = [(x, y0), (x + s * h, y0)] + [(x + s * h * math.cos(a), y1 + h * math.sin(a)) for a in np.linspace(0, math.pi / 2, 5)]
        return q
    p = [(xl, base)] + half(left, xl, 1) + [(xl, top(xl)), ((xl + xr) / 2, top((xl + xr) / 2)), (xr, top(xr))]
    p += half(right, xr, -1)[::-1] + [(xr, base), (bay.b, base)]
    if bay.ys > base + 0.02:
        p.append((bay.b, bay.ys))
        p += curve(bay.a, bay.b, bay.ys, bay.rise)[::-1][1:-1] + [(bay.a, bay.ys)]
    else:
        p += curve(bay.a, bay.b, bay.ys, bay.rise)[::-1][1:-1]
    p.append((bay.a, base))
    for s in (1, -1):
        face(mat, p, c, W, s)


def vault(mat, P, c, W, n_mid):
    """The inside of an opening through the bridge, P its outline from one foot to the other."""
    for p, q in zip(P, P[1:]):
        m = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        A.add(mat, [(*p, W), (*q, W), (*q, -W), (*p, -W)], c, (n_mid[0] - m[0], n_mid[1] - m[1], 0))


def voussoirs(mat, bay, t, c, W, r, size=0.8, out=0.07, n=None):
    L = math.pi * (bay.b - bay.a) / 2
    n = n or max(9, int(L / size) | 1)
    I, O = curve(bay.a, bay.b, bay.ys, bay.rise, n), curve(bay.a, bay.b, bay.ys, bay.rise, n, t)
    for s in (1, -1):
        for i in range(n):
            A.add(mat, [(*I[i], s * (W + out)), (*I[i + 1], s * (W + out)), (*O[i + 1], s * (W + out)), (*O[i], s * (W + out))],
                  c * r.uniform(0.93, 1.06), (0, 0, s))
        for i in range(n):                                                             # the edge that catches the light
            A.add(mat, [(*O[i], s * (W + out)), (*O[i + 1], s * (W + out)), (*O[i + 1], s * W), (*O[i], s * W)], c, (O[i][0] - (bay.a + bay.b) / 2, 1, 0))
    return I


def nose(mat, x, z, s, hw, d, y0, y1, c, r, kind="round", course=0.85, cap=0.0, grass=None, seg=8):
    """A cutwater against the face at z, on the side s: round or pointed, in courses a little out of line."""
    def plan(k):
        if kind == "round":
            return [(x + (hw + k) * math.cos(a), z + s * (d + k) * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
        return [(x + hw + k, z), (x + hw + k, z + s * 0.25 * d), (x, z + s * (d + k)), (x - hw - k, z + s * 0.25 * d), (x - hw - k, z)]
    n = max(1, round((y1 - y0) / course))
    e = np.linspace(y0, y1, n + 1)
    for a, b in zip(e, e[1:]):
        P, k = plan(r.uniform(-0.05, 0.05)), r.uniform(0.92, 1.05)
        for p, q in zip(P, P[1:]):
            A.add(mat, [(p[0], a, p[1]), (q[0], a, q[1]), (q[0], b, q[1]), (p[0], b, p[1])], c * k, ((p[0] + q[0]) / 2 - x, 0, (p[1] + q[1]) / 2 - z))
    P = plan(0.0)
    if cap > 0:                                                                        # a stone roof against the wall
        for p, q in zip(P, P[1:]):
            A.add(mat, [(p[0], y1, p[1]), (q[0], y1, q[1]), (x, y1 + cap, z)], c * 1.03, ((p[0] + q[0]) / 2 - x, 1, (p[1] + q[1]) / 2 - z))
    else:
        A.add(mat, [(p[0], y1, p[1]) for p in P], c * 0.97, (0, 1, 0))
    if grass is not None:
        for _ in range(3):
            A.clump(x + r.uniform(-0.6, 0.6) * hw, y1 + 0.1, z + s * r.uniform(0.25, 0.7) * d, r.uniform(0.35, 0.65), grass * r.uniform(0.85, 1.2), int(r.integers(9999)), 5, 0.7)


def along(mat, x0, x1, step, prof, c, top, s, r=None, amp=0.05, closed=False):
    """Blocks laid along the bridge on the side s: a profile [(z, dy)] over the line top(x)."""
    n = max(1, round((x1 - x0) / step))
    e = np.linspace(x0, x1, n + 1)
    cz = sum(p[0] for p in prof) / len(prof)
    cy = sum(p[1] for p in prof) / len(prof)
    edges = list(zip(prof, prof[1:] + (prof[:1] if closed else [])))
    for a, b in zip(e, e[1:]):
        k = 1.0 if r is None else r.uniform(1 - amp, 1 + amp)
        for p, q in edges:
            if closed is False and p == q:
                continue
            m = (s * ((p[0] + q[0]) / 2 - cz), (p[1] + q[1]) / 2 - cy)
            t = (q[1] - p[1], -(q[0] - p[0]) * s)
            if t[0] * m[0] + t[1] * m[1] < 0:
                t = (-t[0], -t[1])
            A.add(mat, [(a, top(a) + p[1], s * p[0]), (b, top(b) + p[1], s * p[0]), (b, top(b) + q[1], s * q[0]), (a, top(a) + q[1], s * q[0])], c * k, (0, t[1], t[0]))


def road(mat, x0, x1, step, w0, w1, c, top, dy=0.0):
    n = max(1, round((x1 - x0) / step))
    e = np.linspace(x0, x1, n + 1)
    for a, b in zip(e, e[1:]):
        A.add(mat, [(a, top(a) + dy, w0), (b, top(b) + dy, w0), (b, top(b) + dy, w1), (a, top(a) + dy, w1)], c, (0, 1, 0))


def lamp(x, y, z, h=4.2, banner=None, glass=(0.95, 0.93, 0.85), c=(0.13, 0.13, 0.13), ang=0.0):
    with A.at(ang, x, z, y):
        A.prism("hierro", 0.13, 0.09, 0, 0.6, c, 6)
        A.prism("hierro", 0.05, 0.04, 0.6, h, c, 5)
        A.prism("stone", 0.10, 0.2, h, h + 0.45, glass, 6)
        A.prism("hierro", 0.26, 0.05, h + 0.45, h + 0.62, c, 6)
        if banner is not None:
            for s in (1, -1):
                A.add("tela", [(0.08, h - 1.5, s * 0.01), (0.75, h - 1.5, s * 0.01), (0.75, h - 0.45, s * 0.01), (0.08, h - 0.45, s * 0.01)], banner, (0, 0, s))
            A.limb("hierro", (0, h - 0.42, 0), (0.78, h - 0.42, 0), 0.02, 0.02, c, 3)


def ramp(mat, L, R, c, base, pave, pmat="empedrado", par=0.9, t=0.45, r=None):
    """A walled ramp between two lines of points (x, y, z): side walls down to base(x, z), parapets, paving."""
    for P, Q in ((L, R), (R, L)):
        for i in range(len(P) - 1):
            p, q, o = arr(P[i], float), arr(P[i + 1], float), arr(Q[i], float)
            d = arr((q[0] - p[0], q[2] - p[2])); d /= np.linalg.norm(d)
            n = arr((d[1], -d[0]))
            if np.dot(n, (p[0] - o[0], p[2] - o[2])) < 0:
                n = -n
            i0, i1 = arr((p[0], p[2])) - n * t, arr((q[0], q[2])) - n * t
            k = 1.0 if r is None else r.uniform(0.95, 1.05)
            A.add(mat, [(p[0], base(p[0], p[2]), p[2]), (q[0], base(q[0], q[2]), q[2]), (q[0], q[1] + par, q[2]), (p[0], p[1] + par, p[2])], c * k, (n[0], 0, n[1]))
            A.add(mat, [(i0[0], p[1] - 0.1, i0[1]), (i1[0], q[1] - 0.1, i1[1]), (i1[0], q[1] + par, i1[1]), (i0[0], p[1] + par, i0[1])], c * k, (-n[0], 0, -n[1]))
            A.add("stone", [(p[0], p[1] + par, p[2]), (q[0], q[1] + par, q[2]), (i1[0], q[1] + par, i1[1]), (i0[0], p[1] + par, i0[1])], c * 1.05, (0, 1, 0))
        e, f = arr(P[-1], float), arr(Q[-1], float)
        if P is L:
            A.add(mat, [(e[0], base(e[0], e[2]), e[2]), (f[0], base(f[0], f[2]), f[2]), (f[0], f[1] + 0.02, f[2]), (e[0], e[1] + 0.02, e[2])], c, (e[0] - P[-2][0], 0, e[2] - P[-2][2]))
    for i in range(len(L) - 1):
        A.add(pmat, [L[i], L[i + 1], R[i + 1], R[i]], pave, (0, 1, 0))


def bend(zc, scale=None):
    """Move everything drawn so far across by zc(x), its distance to the axis first multiplied by scale(x)."""
    for V, F, C in A.D.values():
        for i, v in enumerate(V):
            v = arr(v, float)
            v[:, 2] = v[:, 2] * (1.0 if scale is None else scale(v[:, 0])) + zc(v[:, 0])
            V[i] = v


def prow(mat, P, y0, y1, cap, c, r, course=0.8, steps=5, end=0.12, cdark=None):
    """A cutwater on any plan P = [(x, z)] whose first and last points lie on the face of the bridge: courses, then a
    stepped stone roof that shrinks towards the middle of that side."""
    P = [arr(p, float) for p in P]
    m = (P[0] + P[-1]) / 2
    cen = sum(P) / len(P)
    def band(Q, S, ya, yb, col):
        for (p, q), (u, v) in zip(zip(Q, Q[1:]), zip(S, S[1:])):
            n = (p + q) / 2 - cen
            A.add(mat, [(p[0], ya, p[1]), (q[0], ya, q[1]), (v[0], yb, v[1]), (u[0], yb, u[1])], col, (n[0], 0.6 if ya != yb and Q is not S else 0, n[1]))
    n = max(1, round((y1 - y0) / course))
    e = np.linspace(y0, y1, n + 1)
    for i, (a, b) in enumerate(zip(e, e[1:])):
        Q = [cen + (p - cen) * (1 + r.uniform(-0.006, 0.008)) for p in P]
        k = c if cdark is None else cdark + (c - cdark) * min(1.0, i / max(1, n - 1)) ** 1.5
        band(Q, Q, a, b, k * r.uniform(0.94, 1.05))
    f = lambda k: [m + (p - m) * k for p in P]                                        # noqa: E731
    g = np.linspace(1.03, end, steps + 1)
    h = cap / steps
    for i in range(steps):
        a, b = f(g[i]), f(g[i] * 0.985)
        y = y1 + i * h
        k = c * r.uniform(0.98, 1.07)
        band(a, b, y, y + 0.5 * h, k)
        band(b, f(g[i + 1]), y + 0.5 * h, y + h, k * 1.04)
    A.add(mat, [(p[0], y1 + cap, p[1]) for p in f(end)], c, (0, 1, 0))
