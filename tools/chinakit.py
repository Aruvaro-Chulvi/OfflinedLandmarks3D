"""Pieces for the imperial architecture of Beijing (Ming and Qing): glazed concave roofs with their ridges, dragons and beasts,
painted beams and brackets, red columns and lattice doors, marble terraces with balustrades, palace walls, arched gates.

They work in the frames of archkit (at, side). Halls are laid along a (radians: local x → (cos a, sin a)), like the old
generators, so that plans from OpenStreetMap can be reused."""
from __future__ import annotations

import math
import os

import numpy as np

import archkit as A
from archkit import at, bx
from meshkit import Mesh, offset, ring_area, triangulate

YELLOW, YELLOW_D = np.array((0.80, 0.57, 0.19)), np.array((0.68, 0.45, 0.14))
GREEN_T, BLACK_T, GREY_T, BLUE_T = np.array((0.20, 0.44, 0.31)), np.array((0.19, 0.20, 0.21)), np.array((0.42, 0.43, 0.44)), np.array((0.10, 0.17, 0.42))
RED, RED_D, WALL_RED = np.array((0.64, 0.15, 0.11)), np.array((0.42, 0.10, 0.07)), np.array((0.62, 0.20, 0.16))
BLUE, TEAL, GOLD = np.array((0.13, 0.25, 0.47)), np.array((0.14, 0.42, 0.36)), np.array((0.86, 0.66, 0.24))
MARBLE, MARBLE_D, STONE = np.array((0.90, 0.88, 0.83)), np.array((0.80, 0.78, 0.73)), np.array((0.67, 0.66, 0.63))
BRICK, DARK, SHADE = np.array((0.50, 0.50, 0.49)), np.array((0.09, 0.07, 0.06)), np.array((0.20, 0.25, 0.22))
ROOF, WALL, PAINT, MAR = "teja", "plaster", "madera", "marmol"
RNG = np.random.default_rng(1420)
P_EXP = 1.6
FOUND = -2.5


def sc(c, k=0.035):
    return np.clip(np.asarray(c, float) * (1 + RNG.normal(0, k)), 0, 1)


def rect_(L, D):
    return [(-L / 2, -D / 2), (L / 2, -D / 2), (L / 2, D / 2), (-L / 2, D / 2)]


def drop(t):
    return 1 - (1 - t) ** P_EXP


# ── Plans from OpenStreetMap: the long axis of an outline, rectangles ─────────
def pip(x, z, P):
    c = False
    n = len(P)
    for i in range(n):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
            c = not c
    return c


def bbox(P):
    P = np.asarray(P, float)
    return P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def axis_of(P):
    """Angle of the long side of the smallest rectangle round P, snapped to the city grid within 4°."""
    P = np.asarray(P, float)
    best = None
    for i in range(len(P)):
        d = P[i] - P[i - 1]
        if np.hypot(*d) < 0.5:
            continue
        a = math.atan2(d[1], d[0])
        c, s = math.cos(a), math.sin(a)
        u = P[:, 0] * c + P[:, 1] * s; v = -P[:, 0] * s + P[:, 1] * c
        A = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or A < best[0]:
            best = (A, a)
    a = best[1] if best else 0.0
    k = round(a / (math.pi / 2))
    if abs(a - k * math.pi / 2) < math.radians(4):
        a = k * math.pi / 2
    return a % math.pi


def to_local(P, a):
    P = np.asarray(P, float)
    c, s = math.cos(a), math.sin(a)
    return np.stack([P[:, 0] * c + P[:, 1] * s, -P[:, 0] * s + P[:, 1] * c], 1)


def from_local(u, v, a):
    c, s = math.cos(a), math.sin(a)
    return u * c - v * s, u * s + v * c


def lrect(P, a):
    """Bounding rectangle of P in the axes turned by a -> (cx, cz, L along a, D across)."""
    Q = to_local(P, a)
    u0, u1, v0, v1 = Q[:, 0].min(), Q[:, 0].max(), Q[:, 1].min(), Q[:, 1].max()
    cx, cz = from_local((u0 + u1) / 2, (v0 + v1) / 2, a)
    return cx, cz, u1 - u0, v1 - v0


def _cluster(vals, tol):
    vals = sorted(vals)
    groups = [[vals[0]]]
    for x in vals[1:]:
        if x - groups[-1][-1] < tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [sum(g) / len(g) for g in groups]


def decompose(P, a, tol=0.9):
    """Rectilinear outline -> rectangles (u0, u1, v0, v1) in the axes turned by a (greedy, fewest of two ways)."""
    Q = to_local(P, a)
    us = _cluster(Q[:, 0], tol); vs = _cluster(Q[:, 1], tol)
    snap = lambda x, g: min(g, key=lambda y: abs(y - x))
    R = [(snap(u, us), snap(v, vs)) for u, v in Q]
    nu, nv = len(us) - 1, len(vs) - 1
    if nu < 1 or nv < 1:
        return []
    inside = np.zeros((nu, nv), bool)
    for i in range(nu):
        for j in range(nv):
            inside[i, j] = pip((us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2, R)

    def greedy(ins, U, V):
        used = np.zeros_like(ins)
        out = []
        for j in range(ins.shape[1]):
            for i in range(ins.shape[0]):
                if not ins[i, j] or used[i, j]:
                    continue
                i2 = i
                while i2 + 1 < ins.shape[0] and ins[i2 + 1, j] and not used[i2 + 1, j]:
                    i2 += 1
                j2 = j
                while j2 + 1 < ins.shape[1] and all(ins[k, j2 + 1] and not used[k, j2 + 1] for k in range(i, i2 + 1)):
                    j2 += 1
                used[i:i2 + 1, j:j2 + 1] = True
                out.append((U[i], U[i2 + 1], V[j], V[j2 + 1]))
        return out
    r1 = greedy(inside, us, vs)
    r2 = [(c, d, a_, b_) for a_, b_, c, d in greedy(inside.T, vs, us)]
    rs = r1 if len(r1) <= len(r2) else r2
    return [r for r in rs if min(r[1] - r[0], r[3] - r[2]) > 1.0]


# ── Roofs ─────────────────────────────────────────────────────────────────────
def _rings(hx_f, hz_f, y_f, ts, n, up, out_, t0=0.0):
    """Rings of a hipped slope from the ridge to the eaves; the corners rise and stretch outwards."""
    R_ = []
    u = -1 + 2 * np.arange(n) / n
    for t in ts:
        hx, hz, y = hx_f(t), hz_f(t), y_f(t)
        R = np.vstack([np.stack(s, 1) for s in ((u * hx, 0 * u, 0 * u + hz), (0 * u + hx, 0 * u, -u * hz), (-u * hx, 0 * u, 0 * u - hz), (0 * u - hx, 0 * u, u * hz))]).astype(float)
        R[:, 1] = y
        w = ((t - t0) / (1 - t0)) ** 3 if t > t0 else 0.0
        if w > 0:
            c = (np.clip(np.abs(R[:, 0]) / max(hx, 1e-6), 0, 1) * np.clip(np.abs(R[:, 2]) / max(hz, 1e-6), 0, 1)) ** 3 * w
            R[:, 1] += up * c; R[:, 0] += np.sign(R[:, 0]) * out_ * c; R[:, 2] += np.sign(R[:, 2]) * out_ * c
        R_.append(R)
    return R_


def _sheet(mat, rings, c, up=True):
    """The surface between rings (each closed), turned upwards or outwards."""
    V, m = np.vstack(rings), len(rings[0])
    i = np.arange(m)
    j = (i + 1) % m
    F = np.vstack([np.vstack([np.stack([k * m + i, k * m + m + i, k * m + m + j], 1), np.stack([k * m + i, k * m + m + j, k * m + j], 1)]) for k in range(len(rings) - 1)])
    a, b, d = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, d - a)
    F = F[np.linalg.norm(n, axis=1) > 1e-5]
    a, b, d = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, d - a)
    g = n[:, 1].sum() if up is True else -n[:, 1].sum() if up is False else (n * ((a + b + d) / 3 - V.mean(0)))[:, [0, 2]].sum()
    if g < 0:
        F = F[:, ::-1]
    A.mesh(mat, Mesh(V, F, np.clip(c, 0, 1)))


def _eaves(R, D, c, detail, soffit=None, trim=None):
    """The edge of the eaves: tile ends, painted rafters, and the shaded underside back to the wall (soffit = (L, D, y))."""
    th = float(np.clip(0.022 * D, 0.14, 0.5))
    lo = R - (0, th, 0)
    if not detail:
        lo = R - (0, 2.2 * th, 0)
    _sheet(ROOF if detail else PAINT, [R, lo], np.asarray(c) * 0.82 if trim is None and detail else TEAL * 0.9 if trim is None else trim, None)
    if detail:
        k = 1 - 0.28 / np.maximum(np.abs(R[:, [0, 2]]).max(0), 1)
        a = lo * (k[0], 1, k[1])
        b = a * (k[0], 1, k[1]) - (0, th * 1.1, 0)
        _sheet(PAINT, [a, b], TEAL * 0.95, None)
        lo = b
    if soffit and detail:
        L, W, y = soffit
        n = len(R) // 4
        u = -1 + 2 * np.arange(n) / n
        I = np.vstack([np.stack(s, 1) for s in ((u * L / 2, 0 * u + y, 0 * u + W / 2), (0 * u + L / 2, 0 * u + y, -u * W / 2), (-u * L / 2, 0 * u + y, 0 * u - W / 2), (0 * u - L / 2, 0 * u + y, u * W / 2))])
        _sheet(PAINT, [lo, I], SHADE, False)


def dragon(x, z, y, h, s, c):
    """The dragon (chiwen) that bites the end of a ridge, looking inwards: s = ±1 is its end."""
    P = [(0.55, 0.0), (-0.42, 0.0), (-0.5, 0.35), (-0.62, 0.55), (-0.3, 0.72), (-0.34, 1.0), (0.0, 1.22), (0.32, 1.1), (0.22, 0.86), (0.5, 0.6)]
    with at(0, x, z, y):
        A.slab(ROOF, [(s * u * h, v * h) for u, v in P], -0.2 * h, 0.2 * h, np.asarray(c) * 1.05, skip=())


def ridge(x0, x1, y, hr, c, dragons, detail):
    """The main ridge: a moulded band and its dragons."""
    bx(ROOF, x0, x1, y - hr * 0.35, y + hr * 0.5, -hr * 0.3, hr * 0.3, c, "zZxX" if detail < 2 else "zZ")
    bx(ROOF, x0, x1, y + hr * 0.5, y + hr * 0.72, -hr * 0.42, hr * 0.42, np.asarray(c) * 1.12, "zZY" if detail < 2 else "zZyYxX")
    if dragons:
        for x, s in ((x0, -1), (x1, 1)):
            dragon(x, 0, y - 0.1 * hr, hr * 2.0, s, c)


def rib(P, hr, c):
    """A ridge down a slope: a band of half-round section, as two sloping faces along a line of points, closed at its foot."""
    P = [p for i, p in enumerate(P) if i == 0 or np.linalg.norm(p - P[i - 1]) > 0.05]
    if len(P) < 2:
        return
    d = P[-1] - P[0]
    f = np.array((d[2], 0, -d[0])) / max(np.hypot(d[0], d[2]), 1e-6) * hr * 0.42
    t, b = (0, hr * 0.32, 0), (0, -hr * 0.25, 0)
    for p, q in zip(P, P[1:]):
        for s in (-1, 1):
            A.add(ROOF, [p + f * s + b, q + f * s + b, q + t, p + t], c, f * s + (0, 0.5 * hr, 0))
    A.add(ROOF, [P[-1] + f + b, P[-1] - f + b, P[-1] + t], c * 1.1, d)


def hips(rings, n, hr, c, beasts):
    """The ridges down the hips, with the row of little beasts towards the corner."""
    for s in range(4):
        P = [R[s * n] + (0, hr * 0.15, 0) for R in rings]
        rib(P, hr, c)
        if beasts:
            a, b = P[-2], P[-1]
            for k in range(beasts):
                q = b + (a - b) * (0.08 + 0.72 * k / beasts)
                h = hr * (0.55 if k < beasts - 1 else 0.85)
                bx(ROOF, q[0] - h * 0.22, q[0] + h * 0.22, q[1] + hr * 0.2, q[1] + hr * 0.2 + h, q[2] - h * 0.22, q[2] + h * 0.22, np.asarray(c) * 1.1, "xXzZY")


def finial(y, r, c=GOLD):
    A.lat("gilt", [(r * 1.25, 0), (r * 1.35, r * 0.35), (r * 0.55, r * 0.75), (r * 0.95, r * 1.2), (r * 1.05, r * 1.8), (r * 0.7, r * 2.5), (r * 0.15, r * 2.9), (0.0, r * 3.3)], c, 10, 0, 0, y)


def under(L, D, ye, yr, kind, l, d, gap=0.1):
    """Highest level the edge l × d of the brackets and of the underside can reach without showing through the hollow of the roof."""
    hx, hz = L / 2, D / 2
    rh = {"wudian": min(hx - 0.5, max(0.0, hx - hz + 0.08 * L)), "zanjian": max(0.0, hx - hz), "xieshan": hx - hz}.get(kind)
    t = max(0.0, 1 - d / D)
    if rh is not None:
        t = min(t, max(0.0, (L - l) / 2 / (hx - rh)))
    return ye + max(yr - ye, 0.3) * t ** P_EXP - gap


def roof(L, D, ye, yr, kind, c, detail=1, up=None, dragons=False, gable_c=None, soffit=None, tg=0.5, beasts=0, trim=None, rc=None):
    """A Chinese roof over the eaves L × D (L ≥ D) centred on the frame: eaves at ye, ridge at yr. kind: "wudian" (hip),
    "xieshan" (hip and gable), "gable", "zanjian" (pyramid with its gilded knob). trim: colour of the border tiles."""
    c = np.asarray(c, float)
    rc = (YELLOW_D if np.allclose(c, YELLOW, atol=0.08) else c * 0.82) if rc is None else np.asarray(rc)
    gable_c = RED if gable_c is None else np.asarray(gable_c)
    H, hx0, hz0 = max(yr - ye, 0.3), L / 2, D / 2
    n, K_ = {0: 2, 1: 4, 2: 8}[detail], {0: 2, 1: 3, 2: 5}[detail]
    up = float(np.clip(0.045 * D, 0.15, 1.5)) if up is None else up
    hr = float(np.clip(0.045 * D, 0.25, 1.4))
    yf = lambda t: yr - H * drop(t)                                # noqa: E731
    if soffit:
        soffit = (soffit[0], soffit[1], min(soffit[2], under(L, D, ye, yr, kind, soffit[0], soffit[1])))
    def slopes(x0, x1, t1, k):
        ts = np.linspace(0, t1, k + 1)
        for s in (1, -1):
            for a, b in zip(ts, ts[1:]):
                A.add(ROOF, [(x0, yf(a), s * hz0 * a), (x1, yf(a), s * hz0 * a), (x1, yf(b), s * hz0 * b), (x0, yf(b), s * hz0 * b)], c, (0, 1, s * 0.3))
        return ts
    def gables(x, ts, low, inset):
        for s in (1, -1):
            P = [(hz0 * t, yf(t) - 0.04) for t in ts[::-1]] + [(-hz0 * t, yf(t) - 0.04) for t in ts[1:]]
            with at(90 * s, s * (x - inset), 0):
                A.flat(WALL, P if low is None else P + [(-hz0 * ts[-1], low), (hz0 * ts[-1], low)], gable_c)
                if detail and low is None:                          # the gilded board of the gable
                    Q = [(u, v + 0.02) for u, v in P]
                    q = [(u * 0.84, yf(ts[-1]) + (v - yf(ts[-1])) * 0.84) for u, v in Q]
                    A.strip(PAINT, Q, q, gable_c * 0.75, 0.05)
                    if detail > 1:
                        A.disc("gilt", 0, yf(ts[-1]) + (yf(0) - yf(ts[-1])) * 0.36, hz0 * 0.1, GOLD, 0.08, 8)
    if kind == "gable":
        ts = slopes(-hx0, hx0, 1.0, K_)
        gables(hx0, ts, ye - 0.6, 0.25)
        e = min(0.45, 0.05 * D + 0.12)
        for s in (0, 180):
            with at(s):
                A.rect(ROOF, -hx0, hx0, ye - e * 0.5, ye, c * 0.8, hz0)
                A.rect(PAINT, -hx0, hx0, ye - e, ye - e * 0.5, TEAL, hz0 - 0.03)
        ridge(-hx0 + 0.1, hx0 - 0.1, yr, hr, rc, dragons, detail)
        return
    if kind == "zanjian":
        rh = max(0.0, (L - D) / 2)
        R = _rings(lambda t: rh + (hx0 - rh) * t, lambda t: hz0 * t, yf, np.linspace(0, 1, K_ + 1) ** 0.9, n, up, up * 0.6)
        _sheet(ROOF, R, c); _eaves(R[-1], D, c, detail, soffit, trim)
        if detail:
            hips(R[1:], n, hr, rc, beasts)
        if rh < 0.3:
            finial(yr - 0.25, float(np.clip(0.05 * D, 0.3, 1.3)))
        else:
            ridge(-rh, rh, yr, hr, rc, dragons, detail)
        return
    if kind == "wudian":
        rh = min(hx0 - 0.5, max(0.0, (L - D) / 2 + 0.08 * L))
        R = _rings(lambda t: rh + (hx0 - rh) * t, lambda t: hz0 * t, yf, np.linspace(0, 1, K_ + 1) ** 0.9, n, up, up * 0.6)
        _sheet(ROOF, R, c); _eaves(R[-1], D, c, detail, soffit, trim)
        ridge(-rh - hr * 0.3, rh + hr * 0.3, yr, hr, rc, dragons, detail)
        if detail:
            hips(R, n, hr, rc, beasts)
        return
    rh = hx0 - hz0                                                  # xieshan: hips below, a gabled roof above
    R = _rings(lambda t: rh + (hx0 - rh) * t, lambda t: hz0 * t, yf, tg + (1 - tg) * np.linspace(0, 1, max(1 if detail < 1 else 2, K_ - 2) + 1), n, up, up * 0.6, tg)
    _sheet(ROOF, R, c); _eaves(R[-1], D, c, detail, soffit, trim)
    gx = rh + (hx0 - rh) * tg
    w = 0.15 * hz0 * tg
    ts = slopes(-gx - w, gx + w, tg, max(1 if detail < 1 else 2, K_ - 2))
    gables(gx, ts, None, 0.1 * hz0 * tg)
    ridge(-gx - w, gx + w, yr, hr, rc, dragons, detail)
    if detail:
        hips(R, n, hr, rc, beasts)
        if detail > 1:
            for sx in (-1, 1):
                for sz in (-1, 1):
                    rib([np.array((sx * (gx + w), yf(a) + hr * 0.15, sz * hz0 * a)) for a in ts], hr, rc)


def skirt(L, D, ye, Lu, Du, ys, c, detail=1, soffit=None, trim=None, beasts=0, rc=None):
    """The lower roof of double eaves, from L × D at ye up to the body Lu × Du at ys."""
    c = np.asarray(c, float)
    rc = (YELLOW_D if np.allclose(c, YELLOW, atol=0.08) else c * 0.82) if rc is None else np.asarray(rc)
    n, t_in = {0: 2, 1: 4, 2: 8}[detail], Du / D
    rh = (Lu / 2 - (L / 2) * t_in) / max(1 - t_in, 1e-3)
    up = float(np.clip(0.04 * D, 0.2, 1.4))
    R = _rings(lambda t: rh + (L / 2 - rh) * t, lambda t: (D / 2) * t, lambda t: ye + (ys - ye) * ((1 - t) / (1 - t_in)) ** 1.35, t_in + (1 - t_in) * np.linspace(0, 1, {0: 2, 1: 3, 2: 5}[detail]), n, up, up * 0.6, t_in)
    _sheet(ROOF, R, c); _eaves(R[-1], D, c, detail, soffit, trim)
    hr = float(np.clip(0.04 * D, 0.2, 1.1))
    if detail:
        hips(R, n, hr, rc, beasts)
    if detail > 1:
        A.mould(ROOF, rect_(Lu, Du), [(0.35, ys - 0.25), (0.35, ys + hr * 0.5), (0.0, ys + hr * 0.5)], rc)


# ── Walls and timber ──────────────────────────────────────────────────────────
def brackets(L, D, y0, y1, out, detail):
    """The brackets under the eaves: two flaring rows of painted blocks in blue and green round the top of the walls."""
    h = (y1 - y0) / 2
    for s, (l, d) in zip((0, 90, 180, 270), ((L, D), (D, L), (L, D), (D, L))):
        with at(s, 0, 0):
            for k in range(2):
                a, b = d / 2 + out * k / 2, d / 2 + out * (k + 1) / 2
                e0, e1 = out * k / 2, out * (k + 1) / 2
                n = max(1, int(round(l / 2.0))) if detail > 1 else 1
                for i in range(n):
                    f = lambda e, t: -l / 2 - e + (l + 2 * e) * t          # noqa: E731
                    c = (BLUE if (i + k) % 2 else TEAL) * (0.95 if detail > 1 else 0.8)
                    A.add(PAINT, [(f(e0, i / n), y0 + h * k, a), (f(e0, (i + 1) / n), y0 + h * k, a), (f(e1, (i + 1) / n), y0 + h * (k + 1), b), (f(e1, i / n), y0 + h * (k + 1), b)], c, (0, -0.4, 1))


def beam(L, y0, y1, w, bays, detail):
    """The painted beam over a row of columns: blue and green fields with gold between them."""
    if detail < 2:
        A.rect(PAINT, -L / 2, L / 2, y0, y1, (BLUE + TEAL) * 0.5, w)
        return
    g = L / bays
    for i in range(bays):
        a, b = -L / 2 + g * i, -L / 2 + g * (i + 1)
        m = y0 + 0.42 * (y1 - y0)
        A.rect(PAINT, a, b, y0, m, TEAL if i % 2 else BLUE, w); A.rect(PAINT, a, b, m, y1, BLUE if i % 2 else TEAL, w)
        A.rect("gilt", a + 0.32 * g, b - 0.32 * g, y0 + 0.1 * (y1 - y0), y0 + 0.34 * (y1 - y0), GOLD, w + 0.03)
        A.rect("gilt", a + 0.25 * g, b - 0.25 * g, m + 0.14 * (y1 - y0), y1 - 0.1 * (y1 - y0), GOLD * 0.9, w + 0.03)


def doors(u0, u1, y0, y1, w, open_=False, detail=1, c=None):
    """One bay of lattice doors: panels below, gilded lattice above; or the dark of an open door."""
    c = RED_D if c is None else np.asarray(c)
    if open_:
        A.rect(PAINT, u0, u1, y0, y1, DARK, w)
        return
    h = y1 - y0
    A.rect(PAINT, u0, u1, y0, y1, c, w)
    if detail > 1:
        n = max(2, int(round((u1 - u0) / 1.4)))
        g = (u1 - u0) / n
        for i in range(n):
            a = u0 + g * i
            A.rect("gilt", a + 0.14 * g, a + 0.86 * g, y0 + 0.40 * h, y0 + 0.93 * h, GOLD * 0.62, w + 0.03)
            A.rect(PAINT, a + 0.14 * g, a + 0.86 * g, y0 + 0.08 * h, y0 + 0.32 * h, RED * 0.85, w + 0.03)
    else:
        A.rect(PAINT, u0, u1, y0 + 0.42 * h, y0 + 0.9 * h, GOLD * 0.45 + c * 0.4, w + 0.03)


def body(L, D, y0, y1, col=None, doors_=True, detail=1, out=0.0, porch=0.0, bays=None, sides="wall", back=True, open_=1, sill=0.0):
    """The red body of a hall from the floor to the eaves: columns, painted beams and brackets, doors between the columns.
    porch: depth of the open gallery behind the front columns (both fronts); sides: "wall" or "doors" on the short ones."""
    col = RED if col is None else np.asarray(col)
    h = y1 - y0
    bh = float(np.clip(0.13 * h, 0.25, 1.1))
    dh = float(np.clip(0.10 * h, 0.0, 0.9)) if out and detail else 0.0        # brackets
    yb = y1 - dh - bh
    if detail == 0:
        for s, (l, d) in zip((0, 90, 180, 270), ((L, D), (D, L), (L, D), (D, L))):
            with at(s):
                A.rect(WALL, -l / 2, l / 2, y0, yb, col, d / 2); A.rect(PAINT, -l / 2, l / 2, yb, y1, (BLUE + TEAL) * 0.5, d / 2)
                if doors_ and s in (0, 180) and l > 4:
                    A.rect(PAINT, -l / 2 + 0.8, l / 2 - 0.8, y0 + 0.3, yb - 0.1, RED_D, d / 2 + 0.04)
        return
    for s, (l, d) in zip((0, 90, 180, 270), ((L, D), (D, L), (L, D), (D, L))):
        front = s in (0, 180)
        p = porch if front else 0.0
        n = (bays if front and bays else max(1, int(round(l / (4.6 if detail > 1 else 5.6)))))
        if front and not bays and n % 2 == 0:
            n += 1
        g = l / n
        with at(s):
            beam(l, yb, y1 - dh, d / 2, n, detail)
            lat_ = doors_ and (front or sides == "doors") and (back or s != 180)
            if not lat_:
                A.rect(WALL, -l / 2, l / 2, y0, yb, col, d / 2 - p)
                if detail > 1:
                    bx(MAR, -l / 2, l / 2, y0, y0 + 0.14 * h, d / 2 - p, d / 2 - p + 0.12, BRICK * 1.05, "ZY")
            r = float(np.clip(0.032 * h, 0.14, 0.5))
            seg = 8 if detail > 1 else 4
            for i in range(n + 1):
                u = -l / 2 + g * i
                if detail > 1 or front:
                    if detail > 1:
                        A.prism(PAINT, r, r, y0, yb, col * 1.08, seg, u, d / 2 - r * 0.3, caps="")
                    else:
                        bx(PAINT, u - r, u + r, y0, yb, d / 2, d / 2 + r, col * 1.08, "xXZ")
                if detail > 1:
                    bx(MAR, u - r * 1.5, u + r * 1.5, y0, y0 + 0.16, d / 2 - r * 1.8, d / 2 + r * 1.2, STONE, "xXZY")
                    if p:
                        A.prism(PAINT, r, r, y0, yb, col * 0.95, 6, u, d / 2 - p, caps="")
            if lat_:
                for i in range(n):
                    a, b = -l / 2 + g * i + r, -l / 2 + g * (i + 1) - r
                    doors(a, b, y0 + sill, yb - 0.04, d / 2 - p, open_ and abs(i - (n - 1) / 2) < open_ * 0.5 + 0.01, detail)
                if p:
                    A.add(PAINT, [(-l / 2, yb, d / 2 - p), (l / 2, yb, d / 2 - p), (l / 2, yb, d / 2), (-l / 2, yb, d / 2)], SHADE, (0, -1, 0))
                    for q in (-1, 1):
                        A.add(WALL, [(q * l / 2, y0, d / 2 - p), (q * l / 2, yb, d / 2 - p), (q * l / 2, yb, d / 2), (q * l / 2, y0, d / 2)], col, (-q, 0, 0))
    if dh:
        brackets(L, D, y1 - dh, y1, out * 0.5, detail)


def hall(cx, cz, a, L, D, base, ye, yr, kind, rc=None, Lb=None, Db=None, plat=None, plat_c=None, double=None, detail=None, chiwen=False, body_c=None,
         doors=True, porch=0.0, bays=None, beasts=0, trim=None, plaque=False, ridge_c=None, found=None, sides="wall", back=True, open_=1, gable_c=None, gy=0.0):
    """A hall: platform, body, (lower roof), roof. L × D = the (lower) eaves along a; base = floor level.
    double = (ys, Lu, Du, ye2, Lt, Dt): the lower roof climbs to ys at the upper body Lu × Du, upper eaves Lt × Dt at ye2."""
    rc = YELLOW if rc is None else np.asarray(rc)
    found = FOUND if found is None else found
    if L < D:
        L, D, a = D, L, a + math.pi / 2
        if Lb is not None:
            Lb, Db = Db, Lb
        if double:
            ys, Lu, Du, ye2, Lt, Dt = double
            double = (ys, Du, Lu, ye2, Dt, Lt)
        if plat not in (None, False):
            plat = (plat[1], plat[0])
    if detail is None:
        detail = 1 if D > 13 else 0
    o = float(np.clip(0.11 * D, 0.5, 3.2))
    if Lb is None:
        Lb, Db = L - 2 * o, D - 2 * o
    Lb, Db = max(Lb, 1.0), max(Db, 1.0)
    with at(-math.degrees(a), cx, cz):
        if plat is not False and (base > 0.05 or plat):
            Lp, Dp = plat if plat else (Lb + 1.4 * o + 0.4, Db + 1.4 * o + 0.4)
            pc = sc(MARBLE if plat_c is None else plat_c, 0.02)
            if detail:
                A.mould(MAR, rect_(Lp, Dp), [(0.0, found), (0.0, base - 0.25), (0.12, base - 0.18), (0.12, base)], [pc * 0.93, pc, pc * 1.05], top=pc)
                for s in (0, 180) if gy is not None else ():
                    with at(s):
                        stairs(0, Dp / 2 + 0.1, gy, base, min(6.0, Lb * 0.3), pc)
            else:
                bx(MAR, -Lp / 2, Lp / 2, found, base, -Dp / 2, Dp / 2, pc, "xXzZY" if D > 9 else "zZY")
        ov = max((D - Db) / 2, 0.3)
        if double:
            ys, Lu, Du, ye2, Lt, Dt = double
            y1 = ye + (ys - ye) * 0.18
            body(Lb, Db, base, y1, body_c, doors, detail, ov, porch, bays, sides, back, open_)
            skirt(L, D, ye, Lu, Du, ys, rc, detail, (Lb + ov * 0.5, Db + ov * 0.5, y1), trim, beasts, ridge_c)
            ou = (Dt - Du) / 2
            y2 = under(Lt, Dt, ye2, yr, kind, Lu + ou, Du + ou)
            body(Lu, Du, ys - 0.3, y2, body_c, False, detail, ou, 0.0, bays)
            roof(Lt, Dt, ye2, yr, kind, rc, detail, dragons=chiwen, soffit=(Lu + ou, Du + ou, y2), beasts=beasts, trim=trim, rc=ridge_c, gable_c=gable_c)
            if plaque:
                plaque_(ys + (ye2 - ys) * 0.5 + 0.2, Du / 2 + ou * 0.45, min(3.4, (ye2 - ys) * 1.25))
        else:
            y1 = under(L, D, ye, yr, kind, Lb + ov, Db + ov) if kind != "gable" else ye
            body(Lb, Db, base, y1, body_c, doors, detail, ov if kind != "gable" else 0.0, porch, bays, sides, back, open_)
            roof(L, D, ye, yr, kind, rc, detail, dragons=chiwen, soffit=(Lb + ov, Db + ov, y1), beasts=beasts, trim=trim, rc=ridge_c, gable_c=gable_c)
            if plaque:
                plaque_(y1 - 0.95, Db / 2 + ov * 0.4, 1.9)
    return []


def plaque_(y, w, h):
    """The blue board with the name of the hall, in its gilded frame."""
    with at(0, 0, w):
        bx("gilt", -h * 0.36, h * 0.36, y - h * 0.5, y + h * 0.5, 0, 0.18, GOLD, "xXZyY"); A.rect(PAINT, -h * 0.25, h * 0.25, y - h * 0.39, y + h * 0.39, BLUE * 1.1, 0.2)
        for k in range(3):
            A.rect("gilt", -h * 0.09, h * 0.09, y - h * 0.3 + h * 0.22 * k, y - h * 0.3 + h * 0.22 * k + h * 0.15, GOLD, 0.22)


def cottage(cx, cz, a, L, D, base, ye, yr, rc=None, doors_=True, found=None):
    """One of the hundreds of small buildings of a palace, with few triangles: red walls, a row of doors, a concave gabled roof."""
    rc = YELLOW if rc is None else np.asarray(rc)
    if L < D:
        L, D, a = D, L, a + math.pi / 2
    l, d, H = L / 2 - 0.3, D / 2 - 0.55, yr - ye
    found = FOUND if found is None else found
    with at(-math.degrees(a), cx, cz):
        for s in (0, 180):
            with at(s):
                A.rect(WALL, -l, l, found, ye + 0.15, RED, d)
                if doors_ and L > 5:
                    A.rect(PAINT, -l + 0.5, l - 0.5, base + 0.5, ye - 0.35, RED_D * 0.8 + GOLD * 0.12, d + 0.04); A.rect(PAINT, -l, l, ye - 0.35, ye + 0.15, (BLUE + TEAL) * 0.5, d + 0.04) if D > 7 else None
                for p, q in ((0, 0.5), (0.5, 1.0)):
                    A.add(ROOF, [(-L / 2, yr - H * drop(p), D / 2 * p), (L / 2, yr - H * drop(p), D / 2 * p), (L / 2, yr - H * drop(q), D / 2 * q), (-L / 2, yr - H * drop(q), D / 2 * q)], rc, (0, 1, 0.3))
            with at(s + 90):
                A.flat(WALL, [(-d, found), (d, found), (d, ye + 0.1), (0, yr - 0.05), (-d, ye + 0.1)], RED, l)
        r = min(0.5, 0.045 * D + 0.1)
        bx(ROOF, -L / 2, L / 2, yr - r * 0.4, yr + r, -r * 0.45, r * 0.45, rc * 0.85, "zZY")


# ── Stone ─────────────────────────────────────────────────────────────────────
def stairs(u, w, y0, y1, width, c=None, run=None, step=0.36, ramp=0.0, rail=False, mat=None):
    """A flight on the face w of the frame, going down outwards from y1 to y0; ramp: width of the carved slab in the middle."""
    c, mat = MARBLE_D if c is None else np.asarray(c), mat or MAR
    H = y1 - y0
    if H < 0.05:
        return
    run = run or H * 1.9
    n = max(1, int(round(H / step)))
    parts = [(u - width / 2, u + width / 2)] if not ramp else [(u - width / 2, u - ramp / 2), (u + ramp / 2, u + width / 2)]
    for k in range(n):
        ya, yb = y0 + H * k / n, y0 + H * (k + 1) / n
        wa, wb = w + run * (1 - k / n), w + run * (1 - (k + 1) / n)
        for a, b in parts:
            A.rect(mat, a, b, ya, yb, c * 0.88, wa); A.add(mat, [(a, yb, wa), (b, yb, wa), (b, yb, wb), (a, yb, wb)], c * 1.05, (0, 1, 0))
    if ramp:
        A.add(mat, [(u - ramp / 2, y0 + 0.15, w + run), (u + ramp / 2, y0 + 0.15, w + run), (u + ramp / 2, y1, w), (u - ramp / 2, y1, w)], c * 1.1, (0, 1, 0.3))
    for s in (-1, 1):
        x0, x1 = sorted((u + s * width / 2, u + s * (width / 2 + 0.45)))
        e = 0.18
        A.add(mat, [(x0, y0 + e, w + run), (x1, y0 + e, w + run), (x1, y1 + e, w), (x0, y1 + e, w)], c * 1.08, (0, 1, 0.3))
        for x, q in ((x0, -1), (x1, 1)):
            if q == s or H > 1.5:
                A.add(mat, [(x, y0 - 0.5, w), (x, y0 - 0.5, w + run), (x, y0 + e, w + run), (x, y1 + e, w)], c * 0.95, (q, 0, 0))
        A.rect(mat, x0, x1, y0 - 0.5, y0 + e, c, w + run)
        if rail:
            sloped_rail((u + s * (width / 2 + 0.22), y0 + e, w + run), (u + s * (width / 2 + 0.22), y1 + e, w), c)


def sloped_rail(p, q, c, h=0.95, step=1.9):
    """A balustrade up a flight, between two points."""
    p, q = np.array(p, float), np.array(q, float)
    L = np.linalg.norm(q - p)
    n = max(1, int(round(L / step)))
    d = (q - p) / n
    f = np.array((d[2], 0, -d[0])) / max(np.hypot(d[0], d[2]), 1e-6)
    for s in (-1, 1):
        A.add(MAR, [p + f * 0.1 * s, q + f * 0.1 * s, q + f * 0.1 * s + (0, h * 0.85, 0), p + f * 0.1 * s + (0, h * 0.85, 0)], np.asarray(c) * 1.05, f * s)
    A.add(MAR, [p - f * 0.1 + (0, h * 0.85, 0), q - f * 0.1 + (0, h * 0.85, 0), q + f * 0.1 + (0, h * 0.85, 0), p + f * 0.1 + (0, h * 0.85, 0)], np.asarray(c) * 1.12, (0, 1, 0))
    for i in range(n + 1):
        x, y, z = p + d * i
        post(x, y, z, h, c)


def post(x, y, z, h=1.05, c=None, rich=False):
    """A balustrade post with its carved round head."""
    c = MARBLE if c is None else np.asarray(c)
    t = 0.16
    if not rich:
        bx(MAR, x - t, x + t, y, y + h * 1.32, z - t, z + t, c * 1.04, "xXzZY")
        return
    bx(MAR, x - t, x + t, y, y + h * 0.95, z - t, z + t, c, "xXzZ")
    if rich:
        A.prism(MAR, t * 0.95, t * 1.05, y + h * 0.95, y + h * 1.42, c * 1.06, 6, x, z)
    else:
        bx(MAR, x - t * 0.8, x + t * 0.8, y + h * 0.95, y + h * 1.38, z - t * 0.8, z + t * 0.8, c * 1.06, "xXzZY")


def balustrade(p0, p1, y, c=None, h=1.05, step=2.2, rich=False, spout=False, ends=True):
    """A marble balustrade from p0 to p1 (x, z), outside on the right of the way from p0 to p1 … posts, pierced panels and, on the
    great terraces, a dragon's head that throws the rain at the foot of each post."""
    c = MARBLE if c is None else np.asarray(c)
    L = math.dist(p0, p1)
    if L < 0.6:
        return
    n = max(1, int(round(L / step)))
    with A.side(p0, p1):
        g = L / n
        if rich:
            bx(MAR, -L / 2, L / 2, y, y + h * 0.5, -0.09, 0.09, c, "zZY"); bx(MAR, -L / 2, L / 2, y + h * 0.66, y + h * 0.85, -0.1, 0.1, c * 1.06, "zZyY")
        else:
            bx(MAR, -L / 2, L / 2, y, y + h * 0.84, -0.09, 0.09, c, "zZY")
        for i in range(0 if ends else 1, n):
            u = -L / 2 + g * i
            post(u, y, 0, h, c, False)
            if spout:
                A.add(MAR, [(u - 0.16, y - 0.3, 0.15), (u + 0.16, y - 0.3, 0.15), (u, y - 0.22, 1.0)], c * 0.8, (0, -1, 0)); A.add(MAR, [(u - 0.16, y - 0.3, 0.15), (u, y - 0.22, 1.0), (u, y, 0.15)], c, (-1, 0.5, 0)); A.add(MAR, [(u + 0.16, y - 0.3, 0.15), (u, y - 0.22, 1.0), (u, y, 0.15)], c, (1, 0.5, 0))


def sumeru(P, y0, y1, c=None, top=None, holes=(), k=1.0, mat=None):
    """The moulded side of a marble terrace (xumizuo) round a plan, and its paving."""
    c, mat = MARBLE if c is None else np.asarray(c), mat or MAR
    h = y1 - y0
    A.mould(mat, P, [(0.0, y0 - 1.0), (0.0, y0 + 0.16 * h), (-0.22 * k, y0 + 0.28 * h), (-0.22 * k, y0 + 0.66 * h), (0.0, y0 + 0.8 * h), (0.0, y1)], [c * 0.92, c * 1.05, c * 0.84, c * 1.02, c])
    A.deck("losas", [tuple(p) for p in P], y1, STONE if top is None else top, holes)


def pwall(p0, p1, h, th=1.3, c=None, cop=None, y0=None, base=None, seg=None):
    """A palace wall h high with its coping of glazed tiles on both sides; base: height of a grey brick plinth."""
    (x0, z0), (x1, z1) = p0, p1
    L = math.hypot(x1 - x0, z1 - z0)
    if L < 0.3:
        return []
    c, cop = WALL_RED if c is None else np.asarray(c), YELLOW if cop is None else np.asarray(cop)
    y0 = FOUND if y0 is None else y0
    w, e = th / 2 + 0.4, float(np.clip(0.09 * h, 0.25, 0.6))
    with A.side(p0, p1):
        bx(WALL, -L / 2, L / 2, y0, h - e, -th / 2, th / 2, c, "zZ")
        for s in (-1, 1):
            A.add(ROOF, [(-L / 2 - 0.15, h - e, s * w), (L / 2 + 0.15, h - e, s * w), (L / 2 + 0.15, h + e * 0.6, 0), (-L / 2 - 0.15, h + e * 0.6, 0)], cop, (0, 1, s))
            A.add(WALL, [(s * L / 2, y0, -th / 2), (s * L / 2, y0, th / 2), (s * L / 2, h - e * 0.4, 0)], c, (s, 0, 0))
        if base:
            for s in (-1, 1):
                A.rect(MAR, -L / 2, L / 2, y0, base, BRICK, th / 2 + 0.05) if s > 0 else None
            with at(180):
                A.rect(MAR, -L / 2, L / 2, y0, base, BRICK, th / 2 + 0.05)
    return []


def ring_edges(P):
    """Edges of a plan with their outward normal."""
    P = [tuple(map(float, p)) for p in P]
    if ring_area(P) < 0:
        P = P[::-1]
    for a, b in zip(P, P[1:] + P[:1]):
        d = math.dist(a, b)
        if d > 1e-6:
            yield a, b, ((b[1] - a[1]) / d, -(b[0] - a[0]) / d)


def wedge(P, h, dirv, c=None, y0=0.0, step=0.32, mat=None):
    """A stair over a plan P going down along dirv from h to y0: treads cut across the plan when it is a quadrilateral."""
    c, mat = MARBLE_D if c is None else np.asarray(c), mat or MAR
    d = np.array(dirv, float); d /= np.hypot(*d)
    q = np.array((-d[1], d[0]))
    Q = np.asarray(P, float)
    u, v = Q @ q, Q @ d
    with at(math.degrees(math.atan2(d[0], d[1])), 0, 0):
        # in this frame w runs along d and u along (d_z, -d_x) = -q
        stairs(-(u.min() + u.max()) / 2, v.min(), y0, h, u.max() - u.min() - 0.9, c, v.max() - v.min(), step, mat=mat)


def tunnel(u, w, y0, width, h, depth, c=None, frame=True, seg=7, jamb=None, sq=False):
    """An arched passage through a thick wall whose face is the plane w of the frame: voussoirs, lining going in, dark at the end.
    The wall has to be opened with the outline returned by tunnel_hole."""
    c = WALL_RED * 0.8 if c is None else np.asarray(c)
    P = tunnel_hole(u, y0, width, h, seg, sq)
    for (a, ya), (b, yb) in zip(P, P[1:]):
        m = ((a + b) / 2, (ya + yb) / 2)
        A.add(WALL, [(a, ya, w), (b, yb, w), (b, yb, w - depth), (a, ya, w - depth)], c * 0.72, (u - m[0], y0 + h * 0.4 - m[1], 0))
    if frame:
        g = 0.45
        O = [(u + (x - u) * (1 + 2 * g / width), y if i in (0, len(P) - 1) else y + (g if y > y0 + h * 0.5 else 0)) for i, (x, y) in enumerate(P)]
        A.strip(MAR, P, O, STONE if jamb is None else jamb, w + 0.05)


def tunnel_hole(u, y0, width, h, seg=7, sq=False):
    r = width / 2
    if sq:
        return [(u - r, y0), (u - r, y0 + h), (u + r, y0 + h), (u + r, y0)]
    return [(u - r, y0)] + [(u - r * math.cos(t), y0 + h - r + r * math.sin(t)) for t in np.linspace(0, math.pi, seg + 1)] + [(u + r, y0)]


def pierced(mat, u0, u1, y0, y1, c, w, holes):
    """A wall face opened by passages that reach the ground: holes = outlines of tunnel_hole, from left to right."""
    c = np.asarray(c)
    x = u0
    for P in holes:
        a, b = P[0][0], P[-1][0]
        A.rect(mat, x, a, y0, y1, c, w)
        for (p, yp), (q, yq) in zip(P[1:], P[2:-1]):
            if q - p > 1e-6:
                A.add(mat, [(p, yp, w), (q, yq, w), (q, y1, w), (p, y1, w)], c, (0, 0, 1))
        if P[0][1] > y0 + 1e-6:
            A.rect(mat, a, b, y0, P[0][1], c, w)
        x = b
    A.rect(mat, x, u1, y0, y1, c, w)


def merlons(p0, p1, y, c=None, step=3.2, w=1.9, h=0.75, th=0.55, mat=None):
    """A row of merlons between two points."""
    c, mat = WALL_RED if c is None else np.asarray(c), mat or WALL
    L = math.dist(p0, p1)
    n = max(1, int(L / step))
    with A.side(p0, p1):
        for i in range(n):
            u = -L / 2 + L * (i + 0.5) / n
            bx(mat, u - w / 2, u + w / 2, y, y + h, -th / 2, th / 2, c, "xXzZY")


def rev(mat, prof, c, seg, cx=0.0, cz=0.0, y=0.0, inside=False):
    """A surface of revolution [(r, y), …] seen from outside (or from inside), flat shaded, each facet with its own tone."""
    t = np.linspace(0, 2 * math.pi, seg + 1)
    cs = c if isinstance(c, list) else [c] * (len(prof) - 1)
    for (r0, y0), (r1, y1), k in zip(prof, prof[1:], cs):
        k = np.asarray(k, float)
        for i in range(seg):
            P = [(cx + r * math.cos(a), y + h, cz + r * math.sin(a)) for r, h, a in ((r0, y0, t[i]), (r0, y0, t[i + 1]), (r1, y1, t[i + 1]), (r1, y1, t[i]))]
            m = (t[i] + t[i + 1]) / 2
            s = -1 if inside else 1
            n = (math.cos(m) * (y1 - y0) * s, (r0 - r1) * s, math.sin(m) * (y1 - y0) * s) if abs(y1 - y0) > 1e-6 else (0, 1, 0)
            if y1 < y0 and not inside:
                n = (-n[0], -n[1], -n[2])
            A.add(mat, [p for j, p in enumerate(P) if not (j == 1 and r0 < 1e-6) and not (j == 3 and r1 < 1e-6)], k * (1.02 if i % 2 else 0.98), n)


def cypress(x, z, y, h, seed=0, c=None, n=5):
    """An old cypress or juniper: a twisted trunk and a dense, irregular pointed crown."""
    R = np.random.default_rng(seed)
    c = np.array((0.17, 0.28, 0.14)) * R.uniform(0.85, 1.2) if c is None else np.asarray(c)
    r = h * R.uniform(0.17, 0.25)
    A.limb("madera", (x, y - 0.3, z), (x + R.uniform(-0.3, 0.3), y + h * 0.35, z + R.uniform(-0.3, 0.3)), 0.022 * h + 0.06, 0.014 * h + 0.03, (0.40, 0.33, 0.27), 3)
    P = [(0.35, 0.20), (1.0, 0.36), (0.72, 0.68), (0.0, 1.0)]
    V, o = [], R.uniform(0, 6)
    for k, (q, e) in enumerate(P[:-1]):
        for i in range(n):
            a = o + 2 * math.pi * (i + 0.5 * (k % 2)) / n
            g = q * r * R.uniform(0.75, 1.2)
            V.append((x + g * math.cos(a), y + h * (e + R.uniform(-0.03, 0.03)), z + g * math.sin(a)))
    V.append((x, y + h, z))
    F, m = [], len(P) - 1
    for k in range(m - 1):
        for i in range(n):
            j = (i + 1) % n
            F += [(k * n + i, k * n + n + i, k * n + n + j), (k * n + i, k * n + n + j, k * n + j)]
    F += [((m - 1) * n + i, m * n, (m - 1) * n + (i + 1) % n) for i in range(n)]
    col = np.vstack([np.repeat([c * (0.6, 0.85, 1.08)[k]], n, 0) for k in range(m)] + [[c * 1.25]]) * R.uniform(0.9, 1.1, (len(V), 1))
    A.mesh("jardin", Mesh(np.array(V), np.array(F), np.clip(col, 0, 1)))


def lion(x, z, y, ang=0.0, s=1.0, c=None):
    """A bronze (or stone) guardian lion on its marble pedestal."""
    c = np.array((0.30, 0.28, 0.20)) if c is None else np.asarray(c)
    with at(ang, x, z, y):
        sumeru([(-0.9 * s, -1.3 * s), (0.9 * s, -1.3 * s), (0.9 * s, 1.3 * s), (-0.9 * s, 1.3 * s)], 0, 1.3 * s, top=MARBLE)
        m = "hierro"
        y = 1.3 * s
        A.limb(m, (0, y + 0.55 * s, -0.7 * s), (0, y + 1.5 * s, 0.35 * s), 0.55 * s, 0.48 * s, c, 8); A.ball(m, 0, y + 1.95 * s, 0.5 * s, 0.56 * s, c, 9); A.ball(m, 0, y + 1.85 * s, 0.95 * s, 0.28 * s, c * 1.15, 7)
        for q in (-1, 1):
            A.limb(m, (q * 0.33 * s, y + 1.2 * s, 0.6 * s), (q * 0.36 * s, y, 0.85 * s), 0.19 * s, 0.2 * s, c, 6); A.ball(m, q * 0.45 * s, y + 0.3 * s, -0.6 * s, 0.42 * s, c, 6)


def urn(x, z, y, s=1.0, c=None):
    """One of the great gilded bronze water vats, or an incense burner."""
    c = np.array((0.52, 0.42, 0.22)) if c is None else np.asarray(c)
    bx(MAR, x - 0.5 * s, x + 0.5 * s, y, y + 0.35 * s, z - 0.5 * s, z + 0.5 * s, STONE, "xXzZY")
    A.lat("hierro", [(0.35 * s, 0.35 * s), (0.75 * s, 0.75 * s), (0.85 * s, 1.15 * s), (0.72 * s, 1.5 * s), (0.82 * s, 1.58 * s), (0.6 * s, 1.5 * s), (0.0, 1.35 * s)], c, 7, x, z, y)


# ── Round temples and altars ──────────────────────────────────────────────────
def polar(r, t):
    """The point at angle t (0 = +z, growing towards +x) of a circle round the frame."""
    return r * math.sin(t), r * math.cos(t)


def round_altar(radii, tops, base, top_c, flights, run=None, seg=72, step=2.3, spout=True, ramps=()):
    """Round marble terraces, one over another, with their balustrades and flights [(angle, sideways, width)]; ramps = angles
    whose flights have a carved slab in the middle."""
    for k, (R_, y) in enumerate(zip(radii, tops)):
        lo = base if k == 0 else tops[k - 1]
        h = y - lo
        rev(MAR, [(R_, lo - 1.5), (R_, lo + 0.16 * h), (R_ - 0.22, lo + 0.28 * h), (R_ - 0.22, lo + 0.66 * h), (R_ + 0.05, lo + 0.82 * h), (R_ + 0.05, y)],
            [MARBLE * 0.92, MARBLE * 1.03, MARBLE * 0.82, MARBLE, MARBLE], seg)
        inner = radii[k + 1] - 0.5 if k + 1 < len(radii) else 0.0
        for j, (a, b) in enumerate(((R_ + 0.05, (R_ + inner) / 2), ((R_ + inner) / 2, inner))):
            rev("losas", [(a, y), (b, y)], np.asarray(top_c) * (1.05 if j == 0 else 0.97), seg)
        gaps = []
        for th, v, w in flights:
            r = math.sqrt(R_ * R_ - v * v)
            gaps.append((th + math.asin(v / R_), (w / 2 + 0.35) / R_))
            with at(math.degrees(th)):
                stairs(v, r - 0.25, lo, y, w, None, run or h * 2.0, 0.3, 1.7 if any(abs(th - q) < 0.01 for q in ramps) else 0.0, True)
        g = sorted((a % (2 * math.pi), w) for a, w in gaps)
        for i, (a, w) in enumerate(g or [(0.0, 0.0)]):
            b, wb = (g[(i + 1) % len(g)] if g else (0.0, 0.0))
            a0, a1 = a + w, b - wb + (2 * math.pi if i == len(g) - 1 or not g else 0.0)
            n = max(1, int(round((a1 - a0) * R_ / step)))
            T = np.linspace(a0, a1, n + 1)
            for p, q in zip(T, T[1:]):
                balustrade(polar(R_ - 0.25, p), polar(R_ - 0.25, q), y, step=9, rich=True, spout=spout)
            x, z = polar(R_ - 0.25, a1)
            post(x, y, z)


def round_roof(r_wall, r_eave, ye, r_top, yt, c, seg=72, K_=7):
    """A round concave roof of glazed tiles in ribs, its tile ends, painted rafters and shaded underside."""
    c = np.asarray(c, float)
    P = [(r_eave + (r_top - r_eave) * s, yt - (yt - ye) * drop(1 - s) + 0.25 * (1 - s) ** 8) for s in np.linspace(0, 1, K_ + 1)]
    rev(ROOF, P, c, seg)
    th = 0.022 * r_eave + 0.12
    y = P[0][1]
    rev(ROOF, [(r_eave, y - th), (r_eave, y)], np.array((0.62, 0.50, 0.24)), seg)
    rev(PAINT, [(r_eave - 0.25, y - 2.2 * th), (r_eave - 0.25, y - th)], RED * 0.9, seg)
    n = seg // 2
    for i in range(n):
        a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        A.add(PAINT, [(polar(r_wall, a)[0], y - 2.2 * th + 0.15, polar(r_wall, a)[1]), (polar(r_wall, b)[0], y - 2.2 * th + 0.15, polar(r_wall, b)[1]),
                      (polar(r_eave - 0.25, b)[0], y - 2.2 * th, polar(r_eave - 0.25, b)[1]), (polar(r_eave - 0.25, a)[0], y - 2.2 * th, polar(r_eave - 0.25, a)[1])], SHADE, (0, -1, 0))


def round_body(r, y0, y1, n=12, doors_=True, sill=0.0, sub=3):
    """The timber drum of a round temple: red columns, lattice doors or windows, painted beams in blue, green and gold, brackets."""
    h = y1 - y0
    bh, dh = 0.17 * h if doors_ else 0.34 * h, 0.13 * h if doors_ else 0.3 * h
    yb = y1 - bh - dh
    w = 2 * r * math.sin(math.pi / n)
    ap = r * math.cos(math.pi / n)
    for k in range(n):
        with at(360 * (k + 0.5) / n):
            if doors_:
                for j in range(sub):
                    a, b = -w / 2 + w * j / sub, -w / 2 + w * (j + 1) / sub
                    doors(a + 0.05, b - 0.05, y0 + sill, yb, ap, False, 2)
                if sill:
                    A.rect(MAR, -w / 2, w / 2, y0, y0 + sill, BRICK * 1.1, ap)
            else:
                A.rect(PAINT, -w / 2, w / 2, y0, yb, RED_D, ap)
                A.rect("gilt", -w * 0.36, w * 0.36, y0 + 0.12 * h, yb - 0.04 * h, GOLD * 0.7, ap + 0.04)
            for j in range(2):
                a, b = (-w / 2, 0) if j == 0 else (0, w / 2)
                m = yb + bh / 2
                A.rect(PAINT, a, b, yb, m, BLUE if j else TEAL, ap + 0.03); A.rect(PAINT, a, b, m, yb + bh, TEAL if j else BLUE, ap + 0.03)
                A.rect("gilt", a + 0.12 * w, b - 0.12 * w, yb + 0.14 * bh, m - 0.1 * bh, GOLD, ap + 0.06); A.rect("gilt", a + 0.06 * w, b - 0.06 * w, m + 0.1 * bh, yb + 0.9 * bh, GOLD * 0.9, ap + 0.06)
            o = min(1.1, 0.09 * r)
            q = max(2, int(round(w / 1.3)))
            for j in range(q):
                for l in range(2):
                    f = lambda e, t: (-w / 2 + w * t) * (1 + e / r)        # noqa: E731
                    e0, e1 = o * l / 2, o * (l + 1) / 2
                    za, zb = yb + bh + dh * l / 2, yb + bh + dh * (l + 1) / 2
                    A.add(PAINT, [(f(e0, j / q), za, ap + e0), (f(e0, (j + 1) / q), za, ap + e0), (f(e1, (j + 1) / q), zb, ap + e1), (f(e1, j / q), zb, ap + e1)], BLUE if (j + l) % 2 else TEAL, (0, -0.4, 1))
        t = 2 * math.pi * k / n
        x, z = polar(r + 0.08, t)
        A.prism(PAINT, 0.028 * h + 0.12, 0.028 * h + 0.12, y0, yb, RED * 1.08, 8, x, z, caps="")


def lingxing(hw, H, c=None, door=False):
    """A marble lingxing gate: two tall posts with carved caps and cloud wings, two lintels, and the red doors in some of them."""
    c = MARBLE if c is None else np.asarray(c)
    for s in (-1, 1):
        u = s * hw
        bx(MAR, u - 0.36, u + 0.36, -1.0, H, -0.36, 0.36, c, "xXzZ"); A.prism(MAR, 0.42, 0.46, H, H + 0.22, c, 8, u); A.prism(MAR, 0.34, 0.14, H + 0.22, H + 1.0, c * 1.04, 8, u)
        for t, q in ((0.9, -1), (0.9, 1)):                       # the sloping stones that hold the post
            A.add(MAR, [(u - 0.3, 1.9, q * 0.36), (u + 0.3, 1.9, q * 0.36), (u + 0.3, 0, q * 1.15), (u - 0.3, 0, q * 1.15)], c * 0.9, (0, 0.5, q))
            for x, k in ((u - 0.3, -1), (u + 0.3, 1)):
                A.add(MAR, [(x, 0, q * 0.36), (x, 1.9, q * 0.36), (x, 0, q * 1.15)], c * 0.85, (k, 0, 0))
        P = [(u + s * 0.36, H - 1.05), (u + s * 1.15, H - 0.75), (u + s * 1.45, H - 0.3), (u + s * 1.0, H - 0.42), (u + s * 0.7, H - 0.2), (u + s * 0.36, H - 0.4)]
        A.slab(MAR, P, -0.13, 0.13, c * 1.02)
        m = (u - s * 0.95, H - 0.62)
        A.slab(MAR, [(m[0] + 0.52 * math.cos(a), m[1] + 0.52 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 11)[:-1]], -0.14, 0.14, c)
    bx(MAR, -hw, hw, H - 1.75, H - 1.15, -0.26, 0.26, c * 1.03, "zZyY"); bx(MAR, -hw, hw, H - 2.3, H - 1.85, -0.22, 0.22, c, "zZyY"); bx(MAR, -hw, hw, H - 1.86, H - 1.74, -0.12, 0.12, c * 0.7, "zZ")
    if door:
        for s in (-1, 1):
            a, b = sorted((s * 0.03, s * (hw - 0.36)))
            bx(PAINT, a, b, 0.0, H - 2.4, -0.1, 0.1, RED, "zZ")
            for y in (0.35, 0.62):
                A.rect("gilt", a + 0.15, b - 0.15, y * (H - 2.4) - 0.5, y * (H - 2.4) + 0.3, GOLD, 0.13)


def brick_gate(L, D, base, Hb, Hr, rc, arches=3, c=None):
    """A gate in a wall, laid along x: a red body on a marble plinth, arched passages right through, and a glazed roof."""
    c = WALL_RED if c is None else np.asarray(c)
    us = [(-L * 0.3, 0.8), (0.0, 1.0), (L * 0.3, 0.8)] if arches == 3 else [(0.0, 1.0)]
    hs = [(u, min(4.2, L * 0.18 if arches == 3 else L * 0.42) * k) for u, k in us]
    H_ = [(u, w, min(Hb - 1.7, w * 1.35 + 0.9)) for u, w in hs]
    for s in (0, 180):
        with at(s):
            hh = [(u * (1 if s == 0 else -1), w, h) for u, w, h in H_]
            hh.sort()
            pierced(WALL, -L / 2, L / 2, base, base + Hb - 0.9, c, D / 2, [tunnel_hole(u, base, w, h) for u, w, h in hh])
            x = -L / 2 - 0.1
            for u, w, h in hh + [(L / 2 + 0.1, 0, 0)]:
                bx(MAR, x, u - w / 2 - (0.45 if w else 0), base - 1.5, base + 0.9, D / 2, D / 2 + 0.15, MARBLE * 0.95, "zZYxX"); x = u + w / 2 + 0.45
            for u, w, h in hh:
                tunnel(u, D / 2, base, w, h, D / 2)
                A.rect("losas", u - w / 2, u + w / 2, base - 0.5, base, STONE, D / 2)
                A.add("losas", [(u - w / 2, base, D / 2), (u + w / 2, base, D / 2), (u + w / 2, base, 0), (u - w / 2, base, 0)], STONE, (0, 1, 0))
            rect_band(-L / 2, L / 2, base + Hb - 0.9, base + Hb, D / 2, rc)
        with at(s + 90):
            A.rect(WALL, -D / 2, D / 2, base - 1.0, base + Hb - 0.9, c, L / 2); rect_band(-D / 2, D / 2, base + Hb - 0.9, base + Hb, L / 2, rc)
    roof(L + 2.0, D + 2.0, base + Hb, base + Hb + Hr, "xieshan" if D >= 5 else "gable", rc, 1, soffit=(L + 0.4, D + 0.4, base + Hb))


def rect_band(u0, u1, y0, y1, w, rc):
    """The glazed frieze that stands for beams and brackets on a masonry gate."""
    A.rect(ROOF, u0, u1, y0, (y0 + y1) / 2, np.asarray(rc) * 0.9, w + 0.05); A.cornice(ROOF, u0, u1, (y0 + y1) / 2, (y1 - y0) / 2, 0.45, GOLD * 0.75, w + 0.05)


# ── Towers and pavilions of many sides ───────────────────────────────────────
def ngon(F, n=8):
    """A regular polygon, F across the flats, with a flat side to +z."""
    r = F / 2 / math.cos(math.pi / n)
    return [polar(r, math.pi / n + 2 * math.pi * k / n) for k in range(n)]


def poly_roof(n, Fe, ye, Ft, yt, c, m=4, K_=5, up=None, trim=None, wall=None, soffit=None, ribs=True):
    """A concave roof of n sides from its eaves Fe (across the flats) at ye up to Ft at yt (0: to a point), corners turned up.
    trim: the colour of the row of tiles along the eaves; wall = (F, y): where the underside meets the body."""
    c = np.asarray(c, float)
    up = float(np.clip(0.05 * Fe, 0.25, 1.2)) if up is None else up
    def ring(F, y, w):
        r, P = F / 2 / math.cos(math.pi / n), []
        for k in range(n):
            p, q = (np.array(polar(r, math.pi / n + 2 * math.pi * (k + j) / n)) for j in (0, 1))
            for i in range(m):
                f = abs(2 * i / m - 1) ** 4 * w
                v = (p + (q - p) * i / m) * (1 + 0.6 * up * f / max(r, 0.1))
                P.append((v[0], y + up * f, v[1]))
        return np.array(P)
    R = [ring(max(Ft + (Fe - Ft) * t, 0.02), yt - (yt - ye) * drop(t), t ** 3) for t in np.linspace(0, 1, K_ + 1)]
    if trim is None:
        _sheet(ROOF, R, c)
    else:
        q = R[-2] * 0.35 + R[-1] * 0.65
        _sheet(ROOF, R[:-1] + [q], c); _sheet(ROOF, [q, R[-1]], trim)
    th = float(np.clip(0.02 * Fe, 0.12, 0.4))
    lo = R[-1] - (0, th, 0)
    _sheet(ROOF, [R[-1], lo], c * 0.85 if trim is None else np.asarray(trim) * 0.9, None)
    b = lo * (1 - 0.3 / Fe * 2, 1, 1 - 0.3 / Fe * 2) - (0, th, 0)
    _sheet(PAINT, [lo, b], RED * 0.9, None)
    if wall:
        I = ring(wall[0], wall[1], 0.0)
        _sheet(PAINT, [b, I], SHADE, False)
    if ribs:
        hr = float(np.clip(0.035 * Fe, 0.18, 0.8))
        for k in range(n):
            rib([r_[k * m] + (0, hr * 0.15, 0) for r_ in R], hr, c * 0.85 if trim is None else trim)


def poly_body(n, F, y0, y1, doors_=True, out=0.6, bays=3, rail=False, open_=False, walk=0.0):
    """One storey of a tower of n sides: columns, lattice doors, painted beams and brackets; walk: depth of the gallery behind
    the outer columns; rail: a painted parapet between them; open_: no walls (a pavilion)."""
    h = y1 - y0
    bh, dh = 0.13 * h, (0.09 * h if out else 0.0)
    yb = y1 - bh - dh
    P = [p for p in ngon(F, n)]
    r = 0.03 * h + 0.06
    for a, b, L in A.sides(P):
        with A.side(a, b):
            g = L / bays
            for i in range(bays):
                u0, u1 = -L / 2 + g * i, -L / 2 + g * (i + 1)
                A.prism(PAINT, r, r, y0, yb, RED * 1.08, 5, u0 + (0 if i == 0 else 0), -r * 0.5, caps="")
                if not open_:
                    doors(u0 * (1 - 2 * walk / F), u1 * (1 - 2 * walk / F), y0, yb, -walk, False, 2 if doors_ else 1)
                A.rect(PAINT, u0, u1, yb, yb + bh * 0.5, BLUE if i % 2 else TEAL, 0.02); A.rect(PAINT, u0, u1, yb + bh * 0.5, yb + bh, TEAL if i % 2 else BLUE, 0.02)
                A.rect("gilt", u0 + 0.22 * g, u1 - 0.22 * g, yb + 0.2 * bh, yb + 0.8 * bh, GOLD, 0.05)
                if rail:
                    bx(PAINT, u0, u1, y0, y0 + 0.95, -0.05, 0.05, np.array((0.50, 0.42, 0.24)), "zZ"); A.rect("gilt", u0 + 0.15 * g, u1 - 0.15 * g, y0 + 0.2, y0 + 0.75, GOLD * 0.8, 0.08)
            if walk or open_:
                A.add(PAINT, [(-L / 2, yb, 0), (L / 2, yb, 0), (0, yb + 0.3, -F / 2)], SHADE, (0, -1, 0))
            if dh:
                e = out * 0.5
                A.add(PAINT, [(-L / 2, yb + bh, 0), (L / 2, yb + bh, 0), (L / 2 + e * math.tan(math.pi / n), y1, e), (-L / 2 - e * math.tan(math.pi / n), y1, e)], (BLUE + TEAL) * 0.45, (0, -0.4, 1))


def pavilion(x, z, y, F, n=8, double=True, rc=None, trim=None, h=3.4, lo=None, ang=0.0):
    """An open pavilion: stone base, red columns, painted beams, one or two roofs and a knob."""
    rc = GREY_T if rc is None else np.asarray(rc)
    lo = y - 2.0 if lo is None else lo
    with at(ang, x, z):
        A.mould(MAR, ngon(F * 0.94, n), [(0.0, lo), (0.0, y + 0.45)], STONE, top=STONE * 1.1)
        y += 0.45
        poly_body(n, F * 0.74, y, y + h, out=0.0, bays=1 if F < 9 else 3, open_=True)
        ye = y + h - 0.1
        if double:
            poly_roof(n, F, ye, F * 0.62, ye + 1.0, rc, 2, 2, trim=trim, wall=(F * 0.74, ye + 0.05), ribs=F > 9)
            with at(0):
                for a, b, L in A.sides(ngon(F * 0.6, n)):
                    with A.side(a, b):
                        A.rect(PAINT, -L / 2, L / 2, ye + 0.7, ye + 1.9, RED, 0); A.rect(PAINT, -L / 2, L / 2, ye + 1.55, ye + 1.95, TEAL, 0.03)
            poly_roof(n, F * 0.9, ye + 1.9, 0.02, ye + 1.9 + 0.42 * F, rc, 2, 4, trim=trim, wall=(F * 0.6, ye + 1.95))
            yt = ye + 1.9 + 0.42 * F
        else:
            poly_roof(n, F, ye, 0.02, ye + 0.45 * F, rc, 2, 4, trim=trim, wall=(F * 0.74, ye + 0.05)); yt = ye + 0.45 * F
        finial(yt - 0.2, 0.1 * F ** 0.5, GOLD if trim is not None else rc * 1.1)


# ── More trees ────────────────────────────────────────────────────────────────
def crown(x, y, z, P, c, n, R):
    """An irregular leafy mass from a profile [(radius, height)], darker below."""
    V, F, k0 = [], [], len(P)
    o = R.uniform(0, 6)
    for k, (q, e) in enumerate(P):
        for i in range(n):
            a = o + 2 * math.pi * (i + 0.5 * (k % 2)) / n
            g = q * R.uniform(0.78, 1.2)
            V.append((x + g * math.cos(a), y + e, z + g * math.sin(a)))
    for k in range(k0 - 1):
        for i in range(n):
            j = (i + 1) % n
            F += [(k * n + i, k * n + n + i, k * n + n + j), (k * n + i, k * n + n + j, k * n + j)]
    V.append((x, y + P[-1][1] * 1.06, z)); F += [((k0 - 1) * n + i, k0 * n, (k0 - 1) * n + (i + 1) % n) for i in range(n)]
    s = np.linspace(0.62, 1.12, k0)
    col = np.vstack([np.repeat([np.asarray(c) * q], n, 0) for q in s] + [[np.asarray(c) * 1.2]]) * R.uniform(0.9, 1.1, (len(V), 1))
    A.mesh("jardin", Mesh(np.array(V), np.array(F), np.clip(col, 0, 1)))


def pine(x, z, y, h, seed=0, n=6):
    """A Chinese pine: a leaning trunk and flat clouds of needles."""
    R = np.random.default_rng(seed)
    lx, lz = R.normal(0, 0.09 * h, 2)
    r = h * R.uniform(0.26, 0.36)
    A.limb("madera", (x, y - 0.3, z), (x + lx, y + h * 0.8, z + lz), 0.03 * h, 0.012 * h, (0.38, 0.28, 0.22), 3)
    c = np.array((0.20, 0.31, 0.16)) * R.uniform(0.85, 1.15)
    for f, k in ((0.58, 1.0), (0.84, 0.72)):
        a, q = R.uniform(0, 6), r * 0.3
        crown(x + lx * f + q * math.cos(a), y + h * f, z + lz * f + q * math.sin(a), [(0.55 * r * k, 0.0), (r * k, 0.05 * h), (0.55 * r * k, 0.14 * h)], c, n, R)


def willow(x, z, y, h, seed=0, n=7):
    """A weeping willow of the lake shore."""
    R = np.random.default_rng(seed)
    r = h * R.uniform(0.36, 0.46)
    A.limb("madera", (x, y - 0.3, z), (x, y + 0.5 * h, z), 0.035 * h, 0.02 * h, (0.36, 0.30, 0.22), 4)
    crown(x, y, z, [(r * 0.8, 0.2 * h), (r, 0.5 * h), (r * 0.85, 0.76 * h), (r * 0.4, 0.95 * h)], np.array((0.38, 0.47, 0.20)) * R.uniform(0.88, 1.12), n, R)
