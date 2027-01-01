"""Pieces of an old town for the generators: blocks on their OpenStreetMap outline cut into houses, tiled gable roofs, chimneys,
corbelled galleries with merlons. Built on archkit (same local coordinates). First used by San Gimignano and Siena."""
from __future__ import annotations

import math

import numpy as np

import archkit as A
from archkit import add, at, bx, deck, flat, grow, rect, up
from meshkit import ring_area, triangulate

C3 = lambda *c: np.array(c, float)                              # noqa: E731
BRICK_, TILE, WOOD = C3(0.70, 0.565, 0.45), C3(0.61, 0.485, 0.385), C3(0.34, 0.25, 0.18)


def area(P):
    return abs(ring_area(P))


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def simplify(P, tol=0.12, min_edge=0.45, dev=0.0):
    """Drop the corners that do not matter: tiny triangles and edges, and corners less than dev metres off the line."""
    P = ccw(P)
    while len(P) > 3:
        best, bi = None, None
        for i in range(len(P)):
            a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]
            tri = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2
            off = 2 * tri / max(math.dist(a, c), 1e-6)
            score = 0.0 if (tri < tol or math.dist(a, b) < min_edge) else (off if off < dev else None)
            if score is not None and (best is None or score < best):
                best, bi = score, i
        if bi is None:
            break
        P = P[:bi] + P[bi + 1:]
    return P


def convex_pieces(P, holes=()):
    """The outline (with courtyards) cut into convex pieces (Hertel–Mehlhorn)."""
    pts, tris = triangulate(P, holes)
    polys = [list(map(int, t)) for t in tris]
    polys = [p if ring_area([tuple(pts[i]) for i in p]) > 0 else p[::-1] for p in polys]

    def convex(ix):
        n = len(ix)
        for i in range(n):
            a, b, c = pts[ix[i - 1]], pts[ix[i]], pts[ix[(i + 1) % n]]
            if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) < -1e-9:
                return False
        return True
    merged = True
    while merged:
        merged = False
        edge = {(p[i], p[(i + 1) % len(p)]): k for k, p in enumerate(polys) for i in range(len(p))}
        # the longest shared diagonals go first: rounder pieces
        for (a, b), pi in sorted(edge.items(), key=lambda e: -math.dist(pts[e[0][0]], pts[e[0][1]])):
            pj = edge.get((b, a))
            if pj is None or pj == pi:
                continue
            p1, p2 = polys[pi], polys[pj]
            i1, i2 = p1.index(b), p2.index(a)
            new = [p1[(i1 + k) % len(p1)] for k in range(len(p1) - 1)] + [p2[(i2 + k) % len(p2)] for k in range(len(p2) - 1)]
            if len(set(new)) == len(new) and convex(new):
                polys = [p for k, p in enumerate(polys) if k not in (pi, pj)] + [new]
                merged = True
                break
    return [[tuple(map(float, pts[i])) for i in poly] for poly in polys]


def axes(P):
    """Direction of the long axis, half sizes along and across it, centre."""
    Q = np.asarray(P, float)
    best = None
    for a, b in zip(Q, np.roll(Q, -1, 0)):
        e = b - a
        if np.hypot(*e) < 1e-6:
            continue
        u = e / np.hypot(*e); v = np.array([-u[1], u[0]])
        pu, pv = Q @ u, Q @ v
        ar = np.ptp(pu) * np.ptp(pv)
        if best is None or ar < best[0]:
            best = (ar, u, v, pu, pv)
    _, u, v, pu, pv = best
    if np.ptp(pu) < np.ptp(pv):
        u, v, pu, pv = v, -u, pv, -pu
    return u, v, np.ptp(pu) / 2, np.ptp(pv) / 2, u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2


def clip(Q, n, d):
    """The part of the convex ring where n·p >= d."""
    out = []
    for a, b in zip(Q, Q[1:] + Q[:1]):
        fa, fb = np.dot(n, a) - d, np.dot(n, b) - d
        if fa >= -1e-9:
            out.append(a)
        if fa * fb < -1e-12:
            t = fa / (fa - fb)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return [p for i, p in enumerate(out) if math.dist(p, out[i - 1]) > 1e-4]


def split_houses(Q, r):
    """A convex piece of a block cut into houses of 8–13 m along it, and in two rows when it is deep."""
    u, v, hu, hv, c = axes(Q)
    rows = [Q]
    if hv > 8.5:
        k = float(np.dot(v, c) + r.uniform(-1.5, 1.5))
        rows = [clip(Q, v, k), clip(Q, -v, -k)]
    out = []
    for W in rows:
        if len(W) < 3:
            continue
        p = np.asarray(W) @ u
        n = max(1, int(round(np.ptp(p) / r.uniform(9.0, 13.0))))
        cuts = [p.min() + np.ptp(p) * (i + r.uniform(-0.2, 0.2)) / n for i in range(1, n)]
        for a, b in zip([None] + cuts, cuts + [None]):
            S_ = W if a is None else clip(W, u, a)
            S_ = S_ if b is None else clip(S_, -u, -b)
            if len(S_) >= 3 and area(S_) > 1.0:
                out.append(S_)
    return out


def on_ring(p, rings, tol=0.12):
    p = np.asarray(p)
    for P in rings:
        A_ = np.asarray(P, float); B_ = np.roll(A_, -1, 0)
        e = B_ - A_
        t = np.clip(((p - A_) * e).sum(1) / np.maximum((e * e).sum(1), 1e-9), 0, 1)
        if np.min(np.hypot(*(A_ + e * t[:, None] - p).T)) < tol:
            return True
    return False


def in_poly(x, z, P):
    ins = False
    for i in range(len(P)):
        (xa, za), (xb, zb) = P[i], P[i - 1]
        if (za > z) != (zb > z) and x < (xb - xa) * (z - za) / ((zb - za) or 1e-12) + xa:
            ins = not ins
    return ins


def tile_colour(r):
    c = TILE * (1 + r.normal(0, 0.07))
    x = r.random()
    if x < 0.45:
        c = c * 0.5 + C3(0.60, 0.54, 0.46) * 0.5          # old lichened tiles
    elif x > 0.88:
        c = c * 0.7 + C3(0.76, 0.46, 0.32) * 0.3             # relaid lately
    return np.clip(c, 0, 1)


def roofed(Q, eave, rise, u, c0, tc, wall_c, wm, y0, outer=None, ov=0.45, r=None):
    """A house on the convex ring Q under a gable roof whose ridge runs along u; its walls go up to the roof.
    y0(a, b, out) = foot of the wall; outer(L, a, b, eave) draws on the outside walls."""
    v = np.array([-u[1], u[0]])
    d = np.asarray(Q) @ v
    m, hv = (d.max() + d.min()) / 2, max(np.ptp(d) / 2, 0.5)
    H = lambda p: eave + rise * (1 - abs(np.dot(v, p) - m) / hv)                    # noqa: E731
    for a, b, L in A.sides(Q):
        o = c0 is None or on_ring(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), c0)
        yb = y0(a, b, o)
        da, db = np.dot(v, a) - m, np.dot(v, b) - m
        T = [(L / 2, H(b))]
        if da * db < -1e-6:
            t = da / (da - db)
            T.append((-L / 2 + L * t, eave + rise))
        T.append((-L / 2, H(a)))
        if max(t[1] for t in T) < yb + 0.05:
            continue
        with A.side(a, b):
            flat(wm, [(-L / 2, min(yb, T[-1][1] - 0.02)), (L / 2, min(yb, T[0][1] - 0.02))] + T, wall_c, 0.0)
            if o and outer:
                outer(L, a, b, min(H(a), H(b)))
    Q0 = ccw(Q)
    E = [q if math.dist(p, q) < 2.2 * ov + 0.01 else tuple(np.add(p, np.subtract(q, p) * 2.2 * ov / math.dist(p, q))) for p, q in zip(Q0[::-1], map(tuple, grow(Q0, ov)))][::-1]          # grow() turns the ring round
    E = E if ring_area(E) > 0 and all(np.isfinite(np.ravel(E))) else Q0
    k = rise / hv
    for s in (1, -1):
        W = clip(E, v * s, m * s)
        if len(W) < 3:
            continue
        Y = [eave + rise - k * abs(np.dot(v, p) - m) + 0.06 for p in W]
        P = [(p[0], y, p[1]) for p, y in zip(W, Y)]
        up("teja", P, tc * (1.03 if s > 0 else 0.97))
        add("madera", [(x, y - 0.16, z) for x, y, z in P], WOOD, (0, -1, 0))
        for (p, q) in zip(P, P[1:] + P[:1]):
            if abs(np.dot(v, (p[0], p[2])) - m) < 0.02 and abs(np.dot(v, (q[0], q[2])) - m) < 0.02:
                continue
            e = np.subtract(q, p)
            add("teja", [(p[0], p[1] - 0.16, p[2]), (q[0], q[1] - 0.16, q[2]), q, p], tc * 0.8, (e[2], 0, -e[0]) if ring_area(W) > 0 else (-e[2], 0, e[0]))
    return H


def hipped(outer, holes=(), ov=0.0):
    """The planes of the hipped roof of any outline with courtyards: every wall carries one slope, and the hips, valleys
    and ridges fall where two slopes meet (the straight skeleton). Gives (convex ring, inward normal, offset) with the
    distance to the eave of a point p = inward . p - offset. Multiply it by the pitch for the height."""
    from meshkit import offset
    rings = [offset(ccw(outer), ov) if ov else ccw(outer)] + [(offset(ccw(h), -ov) if ov else ccw(h))[::-1] for h in holes]
    E = []                                                      # (a, b, inward normal, offset), the building on the left
    for P in rings:
        P = [np.array(p, float) for i, p in enumerate(P) if math.dist(p, P[i - 1]) > 1e-3]
        n = len(P)
        row = []
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            t = (b - a) / np.linalg.norm(b - a)
            m = np.array((-t[1], t[0]))
            row.append((a, b, m, float(np.dot(m, a)), t))
        for i in range(n):
            W = [(row[i][2], row[i][3])]
            for j, t0, t1 in ((i - 1, row[i - 1][4], row[i][4]), ((i + 1) % n, row[i][4], row[(i + 1) % n][4])):
                k = 1 if t0[0] * t1[1] - t0[1] * t1[0] >= 0 else -1         # convex corner: the nearer slope; reflex: the other
                W.append(((row[j][2] - row[i][2]) * k, (row[j][3] - row[i][3]) * k))
            E.append((row[i][2], row[i][3], W))

    def less(T, H):
        """The convex rings T without the part where every half-plane of H holds."""
        N = []
        for Q in T:
            R, cut = Q, []
            for n_, c_ in H:
                o = clip(R, -n_, -c_)
                if len(o) > 2 and abs(area(o)) > 1e-3:
                    cut.append(o)
                R = clip(R, n_, c_)
                if len(R) < 3 or abs(area(R)) < 1e-3:
                    R = None
                    break
            N += [Q] if R is None else cut
        return N
    base = convex_pieces(rings[0])
    for r in rings[1:]:
        for Q in convex_pieces(r[::-1]):
            q = [np.array(v, float) for v in ccw(Q)]
            H = []
            for a, b in zip(q, q[1:] + q[:1]):
                m = np.array((a[1] - b[1], b[0] - a[0])) / max(1e-9, np.linalg.norm(b - a))
                H.append((m, float(np.dot(m, a))))
            base = less(base, H)
    out = []
    for i, (m, d, W) in enumerate(E):
        T = []
        for Q in base:
            for n_, c_ in W:
                if len(Q) > 2:
                    Q = clip(Q, n_, c_)
            if len(Q) > 2 and abs(area(Q)) > 1e-3:
                T.append(Q)
        for j, (mj, dj, Wj) in enumerate(E):
            if j == i or not T:
                continue
            H = Wj + [(m - mj, d - dj)]                         # where the slope j lies lower
            if np.linalg.norm(m - mj) < 1e-9:
                if d - dj > -1e-9:
                    continue
                H = Wj
            T = less(T, H)
        out += [(Q, m, d) for Q in T]
    return out


def chimney(x, z, y, r):
    c = BRICK_ * r.uniform(0.85, 1.1)
    s = r.uniform(0.25, 0.4)
    bx("ladrillo", x - s, x + s, y - 0.8, y + 0.9, z - s, z + s, c, "xXzZ")
    bx("teja", x - s - 0.1, x + s + 0.1, y + 0.9, y + 1.05, z - s - 0.1, z + s + 0.1, TILE * 0.85)


def corbel_band(P, y, out, c, mat, step=0.95, h=1.5, merl=1.25, floor=None, wd=0.95, gap=0.85):
    """A gallery on little corbelled arches all round a plan, with its parapet and square merlons."""
    E = grow(P, out)
    for (a, b, L), (a2, b2, L2) in zip(A.sides(P), A.sides(E)):
        with A.side(a, b):
            n = max(2, int(round(L / step)))
            s = L / n
            for i in range(n):
                u = -L / 2 + i * s
                bx(mat, u - 0.14, u + 0.14, y - h * 0.55, y, 0, out * 0.95, c * 0.9, "xXZ")
                add(mat, [(u - 0.14, y - h * 0.55, out * 0.95), (u + 0.14, y - h * 0.55, out * 0.95), (u + 0.14, y - h, 0), (u - 0.14, y - h, 0)], c * 0.75, (0, -1, 0.5))
                k = u + s / 2
                Q = [(k + (s / 2 - 0.14) * math.cos(t), y - 0.45 + (s / 2 - 0.14) * math.sin(t)) for t in np.linspace(0, math.pi, 5)]
                A.strip(mat, Q, [(q[0], y) for q in Q], c, out * 0.95)
        with A.side(a2, b2):
            rect(mat, -L2 / 2, L2 / 2, y, y + 0.75, c, 0.0)
            with at(180, 0, -0.5):
                rect(mat, -L2 / 2, L2 / 2, y - 0.4, y + 0.75, c * 0.85, 0.0)
            rect_top(mat, -L2 / 2, L2 / 2, y + 0.75, -0.5, 0, c)
            if merl:
                n = max(1, int(round((L2 - wd) / (wd + gap))))
                for i in range(n + 1):
                    u = -L2 / 2 + wd / 2 + i * (L2 - wd) / n
                    bx(mat, u - wd / 2, u + wd / 2, y + 0.75, y + 0.75 + merl, -0.5, 0, c * 1.02, "xXzZY")
    A.loop(mat, P, y, E, y, c * 0.7, "down")
    if floor is not None:
        deck(mat, E, y - 0.35 if floor is True else floor, c * 0.85)


def rect_top(mat, u0, u1, y, w0, w1, c):
    up(mat, [(u0, y, w0), (u1, y, w0), (u1, y, w1), (u0, y, w1)], c)


def bays(prof, c, us, w=0.0, mat="marmol"):
    for (wa, ya), (wb, yb) in zip(prof, prof[1:]):
        add(mat, [(us[0], ya, w + wa), (us[1], ya, w + wa), (us[1], yb, w + wb), (us[0], yb, w + wb)], c, (0, -(wb - wa), yb - ya + 1e-4))
