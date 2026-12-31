"""What the medieval buildings of Toledo in model_sources/ share: walls of rubble boxed between courses of brick, horseshoe
openings, crowns of merlons with their little pyramids.

    import toledokit as T
    o = T.op("shoe", u, w, y0, top)          an opening: flat | round | pointed | lobe | shoe (horseshoe) | pshoe (pointed horseshoe)
    T.wall(u0, u1, y0, y1, c, brick, ops)    a wall cut into courses; nothing overlaps, so nothing flickers from afar
    T.reveal(mat, o, d, c, pane)             the jambs, d deep; pane = colour of what closes it (None: see through)
    T.arch(mat, o, t, c, w)                  the ring of voussoirs
    T.tower(ring, y0, y1, c, brick, ops)     every side of a plan; ops(i, a, b, L) gives the openings of side i
    T.crown(ring, y, c, …)                   parapet walk and merlons
    T.solid(mat, mesh, paint, edge)          a meshkit mesh cut small enough to take a weathered paint
"""
from __future__ import annotations

import math

import numpy as np

import archkit as A
from meshkit import Mesh

rng = np.random.default_rng(1085)


def op(kind, u, w, y0, top, n=6):
    h = w / 2
    if kind == "flat":
        P = [(y0, h), (top, h)]
    elif kind == "round":
        P = [(y0, h)] + [(top - h + h * math.sin(t), h * math.cos(t)) for t in np.linspace(0, math.pi / 2, n)]
    elif kind == "pointed":
        r = w * 0.86
        rise = math.sqrt(r * r - (r - h) ** 2)
        P = [(y0, h)] + [(top - rise + r * math.sin(t), h - r + r * math.cos(t)) for t in np.linspace(0, math.asin(rise / r), n)]
    elif kind == "lobe":                                 # a many-lobed arch on a slightly pointed curve
        R = h * 1.12
        rise = math.sqrt(R * R - (R - h) ** 2)
        t1 = math.asin(rise / R)
        P = [(y0, h * 0.86)]
        for t in np.linspace(0, t1, 4 * n + 1):
            q = R * (1 - 0.13 * (1 - abs(math.sin(math.pi * n * t / t1)) ** 0.6))
            P.append((top - rise + q * math.sin(t), h - R + q * math.cos(t)))
        P = [(max(y, max(b[0] for b in P[:i + 1]) - 1e-9), x) for i, (y, x) in enumerate(P)]
        P[-1] = (top, 0.0)
    else:                                                # horseshoe: more than half a circle, r wider than the jambs
        r = h * 1.16
        low = -math.acos(min(1.0, h / r))
        if kind == "shoe":
            P = [(y0, h)] + [(top - r + r * math.sin(t), r * math.cos(t)) for t in np.linspace(low, math.pi / 2, n + 2)]
        else:
            R = r * 1.5
            rise = math.sqrt(R * R - (R - r) ** 2)
            yc = top - rise
            P = [(y0, h)] + [(yc + r * math.sin(t), r * math.cos(t)) for t in np.linspace(low, 0, 3)] + \
                [(yc + R * math.sin(t), r - R + R * math.cos(t)) for t in np.linspace(0, math.asin(rise / R), n)[1:]]
    return dict(u=u, P=[(float(y), max(float(x), 0.0)) for y, x in P])


def half(o, y):
    Y = [p[0] for p in o["P"]]
    return None if y < Y[0] - 1e-6 or y > Y[-1] + 1e-6 else float(np.interp(y, Y, [p[1] for p in o["P"]]))


def wall(u0, u1, y0, y1, c, brick, ops=(), step=0.95, course=0.2, w=0.0, mat="mamposter", bmat="ladrill", quoin=0.0, plain=()):
    """plain: (ya, yb) stretches without brick courses."""
    c, brick = np.asarray(c, float), np.asarray(brick, float)
    lv = {y0, y1}
    k = []
    y = math.ceil((y0 + 1e-6) / step) * step
    while brick.ndim and course and y < y1:
        if not any(a <= y <= b for a, b in plain):
            k.append((y, min(y + course, y1)))
            lv |= {y, min(y + course, y1)}
        y += step
    for o in ops:
        lv |= {min(max(p[0], y0), y1) for p in o["P"]}
    lv = sorted(lv)
    lv = [lv[0]] + [b for a, b in zip(lv, lv[1:]) if b - a > 1e-4]
    for ya, yb in zip(lv, lv[1:]):
        m = (ya + yb) / 2
        bk = any(a <= m <= b for a, b in k)
        cut = sorted((o for o in ops if o["P"][0][0] <= m <= o["P"][-1][0]), key=lambda o: o["u"])
        L = [(u0, u0)] + [(o["u"] + half(o, ya), o["u"] + half(o, yb)) for o in cut]
        R = [(o["u"] - half(o, ya), o["u"] - half(o, yb)) for o in cut] + [(u1, u1)]
        col = (brick if bk else c) * rng.uniform(0.95, 1.04)
        for (a, d), (b, e) in zip(L, R):
            if bk or not quoin:
                A.add(bmat if bk else mat, [(a, ya, w), (b, ya, w), (e, yb, w), (d, yb, w)], col, (0, 0, 1))
            else:
                q = min(quoin, (b - a) / 3)
                ql, qr = (q if a == u0 else 0.0), (q if b == u1 else 0.0)
                if ql:
                    A.rect(bmat, a, a + ql, ya, yb, brick * rng.uniform(0.95, 1.03), w)
                if qr:
                    A.rect(bmat, b - qr, b, ya, yb, brick * rng.uniform(0.95, 1.03), w)
                A.add(mat, [(a + ql, ya, w), (b - qr, ya, w), (e - qr, yb, w), (d + ql, yb, w)], col, (0, 0, 1))


def outline(o, grow=0.0):
    """The opening from its left foot over the top to its right foot, (u, y), grown by grow away from its edge."""
    P = [(x, y) for y, x in o["P"]]
    if grow:
        Q = np.asarray(P, float)
        d = np.gradient(Q, axis=0)
        d[0], d[-1] = (0.0, 1.0), (-1.0, 0.0) if P[-1][0] < 1e-6 else d[-1]
        n = np.stack([d[:, 1], -d[:, 0]], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        P = [tuple(p) for p in Q + n * grow]
        if o["P"][-1][1] > 1e-6:
            P[-1] = (o["P"][-1][1] + grow, P[-1][1] + grow)
            P.append((0.0, P[-1][1]))
            return [(o["u"] - x, y) for x, y in P] + [(o["u"] + x, y) for x, y in P[::-1]]
    elif o["P"][-1][1] > 1e-6:
        P.append((0.0, P[-1][1]))
    return [(o["u"] - x, y) for x, y in P] + [(o["u"] + x, y) for x, y in P[::-1]]


def reveal(mat, o, d, c, pane=None, w=0.0, pmat=None, sill=None):
    L = outline(o)
    c = np.asarray(c, float)
    mx, my = o["u"], (o["P"][0][0] + o["P"][-1][0]) / 2
    for (a, b), (e, f) in zip(L, L[1:]):
        if abs(a - e) + abs(b - f) < 1e-6:
            continue
        n = (b - f, e - a)
        if n[0] * (mx - (a + e) / 2) + n[1] * (my - (b + f) / 2) < 0:
            n = (-n[0], -n[1])
        A.add(mat, [(a, b, w), (e, f, w), (e, f, w - d), (a, b, w - d)], c, (n[0], n[1], 0.0))
    y, h = o["P"][0]
    A.add(mat, [(mx - h, y, w), (mx + h, y, w), (mx + h, y, w - d), (mx - h, y, w - d)], c if sill is None else sill, (0, 1, 0))
    if pane is not None:
        A.flat(pmat or mat, [p for i, p in enumerate(L) if i == 0 or math.dist(p, L[i - 1]) > 1e-6], pane, w - d)


def arch(mat, o, t, c, w, foot=0.0, edge=None):
    """A band t wide round the opening; from foot metres above its sill; edge: how far it stands out (its rim)."""
    a, b = outline(o), outline(o, t)
    A.strip(mat, a, b, c, w)
    if edge:
        for (p, q), (r, s) in zip(b, b[1:]):
            if math.dist((p, q), (r, s)) > 1e-6:
                A.add(mat, [(p, q, w), (r, s, w), (r, s, w - edge), (p, q, w - edge)], np.asarray(c) * 0.93, (p + r - 2 * o["u"], q + s - 2 * (o["P"][-1][0] + o["P"][0][0]) / 2 + 1.0, 0.0))


def tower(ring, y0, y1, c, brick, ops=None, **k):
    for i, (a, b, L) in enumerate(A.sides(ring)):
        with A.side(a, b):
            O = ops(i, a, b, L) if ops else []
            wall(-L / 2, L / 2, y0, y1, c, brick, O, **k)


def crown(ring, y, c, h=1.15, wd=0.75, gap=0.7, th=0.5, cap_h=0.38, mat="ladrill", para=0.0, floor=None, drop=1.3, pmat="mamposter", skip=()):
    """Merlons all round; para: height of the parapet under them (already part of the wall); the walk lies drop below it."""
    c = np.asarray(c, float)
    for i, (a, b, L) in enumerate(A.sides(ring)):
        if i in skip:
            continue
        with A.side(a, b):
            if L > 1.4:
                A.merlons(mat, -L / 2, L / 2, y, h, wd, gap, th, c, 0.0, cap_h)
            else:
                A.bx(mat, -L / 2, L / 2, y, y + h, -th, 0.0, c, "xXzZY")
            A.add(pmat, [(-L / 2 + th * 0.4, y - drop, -th), (L / 2 - th * 0.4, y - drop, -th), (L / 2 - th * 0.4, y, -th), (-L / 2 + th * 0.4, y, -th)], c * 0.9, (0, 0, -1))
            A.add(pmat, [(-L / 2, y, 0.0), (L / 2, y, 0.0), (L / 2 - th * 0.4, y, -th), (-L / 2 + th * 0.4, y, -th)], c, (0, 1, 0))
    A.deck("suelo", ring, y - drop, c * 0.85 if floor is None else floor)


def nested(o, d1, inner, d2, c, fill, w=0.0, mat="ladrill", fmat="mamposter", rim=None):
    """An arch within an arch: the outer opening d1 deep, closed by a wall with the inner one, d2 deep, filled with fill."""
    c = np.asarray(c, float)
    reveal(mat, o, d1, c * 0.95, None, w)
    h = max(p[1] for p in o["P"]) + 0.02
    y0, y1 = o["P"][0][0], o["P"][-1][0]
    wall(o["u"] - h, o["u"] + h, y0, y1, c, None, [inner], w=w - d1, mat=mat, course=0)
    reveal(mat, inner, d2, c * 0.92, fill, w - d1, fmat)
    if rim is not None:
        arch(mat, inner, rim[0], rim[1], w - d1 + 0.03)


def dentils(mat, u0, u1, y, h, step, c, w, d=0.09):
    """A course of bricks set on the corner: a saw-tooth band."""
    n = max(1, int(round((u1 - u0) / step)))
    c = np.asarray(c, float)
    for i in range(n):
        a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
        m = (a + b) / 2
        A.add(mat, [(a, y, w), (m, y, w + d), (m, y + h, w + d), (a, y + h, w)], c, (-1, 0, 1))
        A.add(mat, [(m, y, w + d), (b, y, w), (b, y + h, w), (m, y + h, w + d)], c * 0.96, (1, 0, 1))
        A.add(mat, [(a, y, w), (b, y, w), (m, y, w + d)], c * 0.7, (0, -1, 0))
        A.add(mat, [(a, y + h, w), (b, y + h, w), (m, y + h, w + d)], c, (0, 1, 0))


def corbels(mat, u0, u1, y, h, step, c, w, d=0.45, wd=0.17, n=3):
    """Brick modillions, each course further out than the one below."""
    k = max(1, int(round((u1 - u0) / step)))
    c = np.asarray(c, float)
    for i in range(k + 1):
        u = u0 + (u1 - u0) * i / k
        for j in range(n):
            A.bx(mat, u - wd / 2, u + wd / 2, y + h * j / n, y + h * (j + 1) / n, w, w + d * (j + 1) / n, c * (0.94 + 0.03 * (j % 2)), "xXZy")


def split(m, edge):
    """Cut the edges longer than edge in halves until none is left (no cracks: an edge is cut the same way on both sides)."""
    V, F, C = np.asarray(m.v, float), np.asarray(m.f, int), np.asarray(m.c, float)
    V, inv = np.unique(np.round(V, 5), axis=0, return_inverse=True)
    C2 = np.zeros((len(V), 3)); C2[inv.ravel()] = C
    F = inv.ravel()[F]
    V, C = [tuple(v) for v in V], [tuple(c) for c in C2]
    F = [tuple(int(i) for i in f) for f in F]
    for _ in range(12):
        mid, out, any_ = {}, [], False

        def cut(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p, q = np.asarray(V[a]), np.asarray(V[b])
                if np.linalg.norm(p - q) <= edge:
                    mid[k] = None
                else:
                    V.append(tuple((p + q) / 2)); C.append(tuple((np.asarray(C[a]) + C[b]) / 2))
                    mid[k] = len(V) - 1
            return mid[k]
        for f in F:
            if len(set(f)) < 3:
                continue
            L = [math.dist(V[f[i]], V[f[(i + 1) % 3]]) for i in range(3)]
            i = int(np.argmax(L))
            a, b, c = f[i], f[(i + 1) % 3], f[(i + 2) % 3]
            ab, bc, ca = cut(a, b), cut(b, c), cut(c, a)
            if ab is None:
                out.append(f)
                continue
            any_ = True
            out += [(a, ab, ca), (ca, ab, c)] if ca is not None else [(a, ab, c)]
            out += [(b, bc, ab), (bc, c, ab)] if bc is not None else [(ab, b, c)]
        F = out
        if not any_:
            break
    return Mesh(V, F, np.asarray(C))


def solid(mat, m, paint=None, edge=3.5, top=None, down=0.8):
    """Puts a mesh with its colours; top = (material, colour): what is given to the faces that look up."""
    m = split(m, edge) if edge else m
    v, f, c = np.asarray(m.v), np.asarray(m.f), np.asarray(m.c)
    if paint is not None:
        c = np.asarray(paint(v))
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    ny = n[:, 1] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    up = (ny > down) if top is not None else np.zeros(len(f), bool)
    for sel, mt, cc in ((~up, mat, c), (up, top[0] if top else mat, np.tile(np.asarray(top[1], float), (len(v), 1)) if top else c)):
        if sel.any():
            A.mesh(mt, Mesh(v, f[sel], cc))
