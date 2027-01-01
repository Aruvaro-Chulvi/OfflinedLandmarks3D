"""
egyptkit: ancient Egypt for the generators in model_sources/: pyramids in courses of worn blocks, mastabas, ruined walls,
desert ground that follows the relief (with pits and platforms cut in the rock), and a small sculptor (a solid given by a
distance function, turned into a mesh) for the Sphinx, mounds of rubble and the like. It stands on archkit.
"""
import math

import numpy as np

import archkit as A
import townkit as K
from meshkit import Mesh, fbm, noise3, ring_area
from ottoground import Ground, ccw

LIME = (0.80, 0.67, 0.47)
LIME_L = (0.86, 0.75, 0.56)
LIME_D = (0.68, 0.55, 0.38)
SAND = (0.82, 0.71, 0.53)
ROCK = (0.76, 0.64, 0.46)
CASING = (0.89, 0.84, 0.72)
GRANITE = (0.58, 0.38, 0.33)
DARK = (0.07, 0.06, 0.05)
FACES = (((0, 1), (1, 0)), ((1, 0), (0, -1)), ((0, -1), (-1, 0)), ((-1, 0), (0, 1)))   # (outwards, along) of +z, +x, −z, −x


# ── Courses ───────────────────────────────────────────────────────────────────
def courses(total, h0, h1, jitter=0.15, seed=0):
    """Levels of the courses from 0 to total, their height going from h0 to h1."""
    R, ys, y = np.random.default_rng(seed), [0.0], 0.0
    while y < total - 1e-6:
        y = min(total, y + max(0.3, h0 + (h1 - h0) * y / total + R.uniform(-jitter, jitter)))
        if total - y < 0.3:
            y = total
        ys.append(y)
    return ys


def stepped(mat, cx, cz, y0, half, ys, c, ledge=None, seg=9.0, rough=0.4, corner=1.2, seed=0, push=None, tint=None, found=6.0,
            deep=0.7, top=True, lost=None):
    """A pyramid of courses. half(y) -> (hx, hz): its faces at the height y over y0; the front of each course goes in and out
    from block to block by `rough`, its corners are worn by up to `corner`; push(face, u, y) -> metres eaten away there;
    lost(corner, y) -> metres a corner has lost, corner k between the faces k and k + 1;
    tint(face, u, y) -> colour or None. Faces: 0 +z, 1 +x, 2 −z, 3 −x; u runs along the face from −1 to 1."""
    R = np.random.default_rng(seed)
    c, ledge = np.asarray(c, float), np.asarray(ledge if ledge is not None else np.clip(np.asarray(c) * 1.1, 0, 1), float)
    V, F, C = [], [], []
    for i in range(len(ys) - 1):
        ya, yb = ys[i], ys[i + 1]
        ym = (ya + yb) / 2
        h, hn = half(ym), (half((yb + ys[i + 2]) / 2) if i + 2 < len(ys) else half(yb))
        k = R.uniform(0.25, 1.0, 4) * corner
        if lost:
            k = np.maximum(k, [lost(j, ym) for j in range(4)])
        for f, (o, t) in enumerate(FACES):
            w, l = (h[1], h[0]) if f % 2 == 0 else (h[0], h[1])
            wn = hn[1] if f % 2 == 0 else hn[0]
            ln = hn[0] if f % 2 == 0 else hn[1]
            n = max(2, int(round(2 * l / seg)))
            u = np.linspace(-1, 1, n + 1)
            u[1:-1] += R.uniform(-0.35, 0.35, n - 1) * 2 / n
            d = R.uniform(0, rough, n + 1)
            # the corner is shared by two faces: the same worn point for both
            ka, kb = k[(f - 1) % 4], k[f]
            d[0], d[-1] = ka, kb
            s = u * l
            s[0], s[-1] = -l + ka, l - kb
            if push:
                d[1:-1] += [push(f, a, ym) for a in u[1:-1]]
            r = w - d
            q = np.minimum(np.full(n + 1, wn - deep) - (np.array([0] + [push(f, a, ym) for a in u[1:-1]] + [0]) if push else 0), r - 0.05)
            sq = np.clip(s, -ln + deep * 0.6, ln - deep * 0.6) if ln > deep else s * 0.2
            X = lambda rr, ss: (cx + o[0] * rr + t[0] * ss, cz + o[1] * rr + t[1] * ss)
            fx, fz = X(r, s)
            gx, gz = X(q, sq)
            yl = -found if i == 0 else ya - 0.05
            m = len(V) and sum(len(v) for v in V)
            j = np.arange(n)
            v = np.empty((n, 8, 3))
            for b, (px, pz, py) in enumerate(((fx[:-1], fz[:-1], yl), (fx[1:], fz[1:], yl), (fx[1:], fz[1:], yb), (fx[:-1], fz[:-1], yb),
                                              (fx[:-1], fz[:-1], yb), (fx[1:], fz[1:], yb), (gx[1:], gz[1:], yb), (gx[:-1], gz[:-1], yb))):
                v[:, b, 0], v[:, b, 1], v[:, b, 2] = px, y0 + py, pz
            k1 = R.uniform(0.86, 1.1, n)[:, None]
            col = np.repeat((c * k1)[:, None, :], 8, 1)
            if tint:
                for a in range(n):
                    tt = tint(f, (u[a] + u[a + 1]) / 2, ym)
                    if tt is not None:
                        col[a] = np.asarray(tt) * k1[a]
            col[:, 4:] = (ledge * (0.5 + 0.5 * k1))[:, None, :] if not tint else col[:, 4:] * 1.08
            V.append(v.reshape(-1, 3)); C.append(col.reshape(-1, 3))
            e = m + j * 8
            flip = -1 if o[0] * t[1] - o[1] * t[0] > 0 else 1
            Q = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]
            for a, b, g in Q:
                F.append(np.stack([e + a, e + b, e + g] if flip > 0 else [e + a, e + g, e + b], 1))
    V, F, C = np.vstack(V), np.vstack(F), np.clip(np.vstack(C), 0, 1)
    V, F = _outwards(V, F, (cx, y0, cz))
    A.mesh(mat, Mesh(V, F, C))
    if top:
        h = half(ys[-1])
        A.bx(mat, cx - h[0] - 0.1, cx + h[0] + 0.1, y0 + ys[-1] - 0.6, y0 + ys[-1] + 0.02, cz - h[1] - 0.1, cz + h[1] + 0.1, ledge, "Y")


def _outwards(V, F, o):
    """Turn every triangle of a star-shaped stack of steps: fronts away from the axis, ledges upwards."""
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    g = t.mean(1) - np.asarray(o, float)
    up = np.abs(n[:, 1]) > 0.7 * np.linalg.norm(n, axis=1)
    s = np.where(up, n[:, 1], n[:, 0] * g[:, 0] + n[:, 2] * g[:, 2])
    F = F.copy()
    F[s < 0] = F[s < 0][:, ::-1]
    return V, F


def slopes(hx, hz, tan, y1=None, tan2=None):
    """half(y) of a pyramid; with y1, tan2: the slope above the bend."""
    def h(y):
        d = y / tan if y1 is None or y <= y1 else y1 / tan + (y - y1) / tan2
        return max(hx - d, 0.05), max(hz - d, 0.05)
    return h


def casing(mat, cx, cz, y0, half, ys, nu, mask, c, thick=1.5, seed=0, wob=0.25, bump=0.12, tone=0.1):
    """The smooth facing where it survives: cells nu wide by the rows ys on each face, kept where mask(face, u, y) says; broken
    edges show its thickness. half(y) is its outer face; c: a colour or c(face, u, y)."""
    R = np.random.default_rng(seed)
    for f, (o, t) in enumerate(FACES):
        P, B = [], []
        for r, y in enumerate(ys):
            row, brow = [], []
            for k in range(nu + 1):
                u = -1 + 2 * k / nu
                yy = y
                if 0 < k < nu:
                    u += R.uniform(-wob, wob) * 2 / nu
                    if 0 < r < len(ys) - 1:
                        yy += R.uniform(-wob, wob) * (ys[r + 1] - ys[r - 1]) / 2
                h = half(yy)
                w, l = (h[1], h[0]) if f % 2 == 0 else (h[0], h[1])
                d = R.uniform(0, bump) if 0 < k < nu else 0
                row.append((cx + o[0] * (w - d) + t[0] * u * l, y0 + yy, cz + o[1] * (w - d) + t[1] * u * l))
                wi, li = max(w - thick, 0.02), max(l - thick, 0.02)
                brow.append((cx + o[0] * wi + t[0] * u * min(l, li + thick * abs(1 - abs(u))), y0 + yy, cz + o[1] * wi + t[1] * u * min(l, li + thick * abs(1 - abs(u)))))
            P.append(row); B.append(brow)
        on = [[bool(mask(f, -1 + 2 * (k + 0.5) / nu, (ys[r] + ys[r + 1]) / 2)) for k in range(nu)] for r in range(len(ys) - 1)]
        n = (o[0], 0.6, o[1])
        for r in range(len(ys) - 1):
            for k in range(nu):
                if not on[r][k]:
                    continue
                kk = np.clip(np.asarray(c(f, -1 + 2 * (k + 0.5) / nu, (ys[r] + ys[r + 1]) / 2) if callable(c) else c, float) * R.uniform(1 - tone, 1 + tone * 0.5), 0, 1)
                q = [P[r][k], P[r][k + 1], P[r + 1][k + 1], P[r + 1][k]]
                for T in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                    if math.dist(T[0], T[1]) > 0.02 and math.dist(T[1], T[2]) > 0.02 and math.dist(T[0], T[2]) > 0.02:
                        A.add(mat, T, kk, n)
                for (dr, dk, a, b, m) in ((-1, 0, (r, k), (r, k + 1), (0, -1, 0)), (1, 0, (r + 1, k), (r + 1, k + 1), (0, 1, 0)),
                                          (0, -1, (r, k), (r + 1, k), (-t[0], 0, -t[1])), (0, 1, (r, k + 1), (r + 1, k + 1), (t[0], 0, t[1]))):
                    rr, k2 = r + dr, k + dk
                    if rr < 0 or rr >= len(on) or k2 < 0 or k2 >= nu or on[rr][k2]:
                        continue
                    A.add(mat, [P[a[0]][a[1]], P[b[0]][b[1]], B[b[0]][b[1]], B[a[0]][a[1]]], kk * 0.88, m)


# ── Blocks, walls, mastabas ───────────────────────────────────────────────────
def rocks(mat, n, place, size, c, seed=0):
    """Loose blocks: place(R) -> (x, y, z)."""
    R = np.random.default_rng(seed)
    for _ in range(n):
        x, y, z = place(R)
        s = size * R.uniform(0.45, 1.25)
        a, b, h = s * R.uniform(0.8, 1.6), s, s * R.uniform(0.5, 0.9)
        k = np.clip(np.asarray(c) * R.uniform(0.85, 1.12), 0, 1)
        with A.at(R.uniform(0, 180), x, z, y):
            g = R.uniform(-0.18, 0.18)
            P = np.array([(sx * a / 2 * q, yy + sx * g * a / 2, sz * b / 2 * q) for yy, q in ((-0.35 * h, 1.0), (h * 0.75, 0.86)) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            for f, m in (((0, 1, 5, 4), (0, 0, -1)), ((1, 2, 6, 5), (1, 0, 0)), ((2, 3, 7, 6), (0, 0, 1)), ((3, 0, 4, 7), (-1, 0, 0)), ((4, 5, 6, 7), (0, 1, 0))):
                A.add(mat, P[list(f)], k, m)


def inset(P, d):
    """A ring pulled in by d (mitred)."""
    from meshkit import offset
    return offset(P, -d)


def mastaba(mat, ring, y, h, c, seed=0, batter=0.16, found=2.0, rim=1.3, sunk=None, sand=SAND, level=None):
    """A mastaba: battered walls of blocks, a rim, and its core of sand and rubble a little lower. y: one height, or a function
    (x, z) -> the ground at each corner."""
    R = np.random.default_rng(seed)
    P = K.ccw(ring)
    c = np.clip(np.asarray(c, float) * R.uniform(0.9, 1.1), 0, 1)
    g = [y(*p) for p in P] if callable(y) else [y] * len(P)
    top = (max(g) + sum(g) / len(g)) / 2 + h if level is None else level
    w = min(rim, 0.2 * math.sqrt(K.area(P)))
    try:
        T = inset(P, min(batter * h, w)); I = inset(P, min(batter * h, w) + w)
        ok = K.area(I) > 0.25 * K.area(P) and len(T) == len(P) == len(I)
    except Exception:
        ok = False
    n = len(P)
    if not ok:
        T = P
    for i in range(n):
        j = (i + 1) % n
        o = (P[j][1] - P[i][1], 0.0, P[i][0] - P[j][0])
        if ring_area(P) < 0:
            o = tuple(-a for a in o)
        A.add(mat, [(P[i][0], g[i] - found, P[i][1]), (P[j][0], g[j] - found, P[j][1]), (T[j][0], top, T[j][1]), (T[i][0], top, T[i][1])], c * R.uniform(0.93, 1.05), _out(P, i))
        if ok:
            A.add(mat, [(T[i][0], top, T[i][1]), (T[j][0], top, T[j][1]), (I[j][0], top, I[j][1]), (I[i][0], top, I[i][1])], np.clip(c * 1.08, 0, 1), (0, 1, 0))
    s = (0.25 + 0.35 * R.random()) * min(h, 2.0) if sunk is None else sunk
    if ok and s > 0.12:
        for i in range(n):
            j = (i + 1) % n
            m = _out(P, i)
            A.add(mat, [(I[i][0], top, I[i][1]), (I[j][0], top, I[j][1]), (I[j][0], top - s, I[j][1]), (I[i][0], top - s, I[i][1])], c * 0.85, (-m[0], 0, -m[2]))
        A.deck("suelo", I, top - s, np.clip(np.asarray(sand) * R.uniform(0.94, 1.04), 0, 1))
    else:
        A.deck("suelo", I if ok else T, top, np.clip(np.asarray(sand) * R.uniform(0.94, 1.04), 0, 1))
    return top


def _out(P, i):
    """The outward direction of the side i of a ring."""
    a, b = P[i], P[(i + 1) % len(P)]
    s = 1 if ring_area(P) > 0 else -1
    return s * (b[1] - a[1]), 0.0, -s * (b[0] - a[0])


def ruin(mat, pts, thick, y, lo, hi, c, seed=0, seg=5.0, found=2.0, closed=False, gap=0.0, lean=0.06):
    """A ruined wall along a line: lengths of uneven height joined by sloping tops. y: a height or a function (x, z)."""
    R = np.random.default_rng(seed)
    P = [tuple(map(float, p)) for p in pts]
    if closed and P[0] != P[-1]:
        P.append(P[0])
    c = np.asarray(c, float)
    for a, b in zip(P, P[1:]):
        L = math.dist(a, b)
        if L < 0.6:
            continue
        n = max(1, int(round(L / seg)))
        d = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        q = (-d[1], d[0])
        H = R.uniform(lo, hi, n + 1)
        for i in range(n):
            if R.random() < gap:
                continue
            s0, s1 = L * i / n, L * (i + 1) / n
            e = thick / 2
            p0, p1 = (a[0] + d[0] * s0, a[1] + d[1] * s0), (a[0] + d[0] * s1, a[1] + d[1] * s1)
            if i == 0:
                p0 = (p0[0] - d[0] * e, p0[1] - d[1] * e)
            if i == n - 1:
                p1 = (p1[0] + d[0] * e, p1[1] + d[1] * e)
            g0, g1 = (y(*p0), y(*p1)) if callable(y) else (y, y)
            k = np.clip(c * R.uniform(0.9, 1.08), 0, 1)
            t = lambda p, g, h, s, r: (p[0] + q[0] * s * r, g + h, p[1] + q[1] * s * r)
            h0, h1 = H[i], H[i + 1] if R.random() < 0.6 else H[i] * R.uniform(0.8, 1.1)
            r0, r1 = e, e * (1 - lean)
            for s in (-1, 1):
                A.add(mat, [t(p0, g0, -found, s, r0), t(p1, g1, -found, s, r0), t(p1, g1, h1, s, r1), t(p0, g0, h0, s, r1)], k, (q[0] * s, 0, q[1] * s))
            A.add(mat, [t(p0, g0, h0, -1, r1), t(p1, g1, h1, -1, r1), t(p1, g1, h1, 1, r1), t(p0, g0, h0, 1, r1)], np.clip(k * 1.08, 0, 1), (0, 1, 0))
            for p, g, h, s in ((p0, g0, h0, -1), (p1, g1, h1, 1)):
                A.add(mat, [t(p, g, -found, -1, r0), t(p, g, -found, 1, r0), t(p, g, h, 1, r1), t(p, g, h, -1, r1)], k * 0.95, (d[0] * s, 0, d[1] * s))


# ── Desert ────────────────────────────────────────────────────────────────────
class Desert(Ground):
    """The relief round the monuments on a grid; `sheet` lays it, leaving out the pits and platforms, which `cut` lines."""

    def sheet(self, mat, P, c, holes=(), dy=0.0, seed=0, var=0.1, freq=0.02):
        """Whole cells where nothing is cut; the others against the trapezoids between the corners of the outline and the holes."""
        rings = [[tuple(map(float, p)) for p in r] for r in (P, *holes)]
        E = [(a, b) for r in rings for a, b in zip(r, r[1:] + r[:1])]
        zs = sorted({p[1] for r in rings for p in r})
        T = []
        for z0, z1 in zip(zs, zs[1:]):
            if z1 - z0 < 1e-6:
                continue
            m = (z0 + z1) / 2
            X = sorted((lambda f: (f(m), f(z0), f(z1)))(lambda z, a=a, b=b: a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1])) for a, b in E if min(a[1], b[1]) < m < max(a[1], b[1]))
            T += [[(l[1], z0), (r[1], z0), (r[2], z1), (l[2], z1)] for l, r in zip(X[::2], X[1::2])]
        V, F = [], []

        def put(Q):
            o = len(V)
            V.extend((p[0], self.y(*p) + dy, p[1]) for p in Q); F.extend((o, o + m + 1, o + m) for m in range(1, len(Q) - 1))
        k, e = self.c, 0.012                                   # the cut cells overlap their neighbours a hair: no cracks
        for j in range(self.nz - 1):
            za, zb = self.z0 + j * k, self.z0 + (j + 1) * k
            row = [t for t in T if t[0][1] < zb - 1e-9 and t[2][1] > za + 1e-9]
            if not row:
                continue
            for i in range(self.nx - 1):
                xa, xb = self.x0 + i * k, self.x0 + (i + 1) * k
                R = [t for t in row if max(t[1][0], t[2][0]) > xa + 1e-9 and min(t[0][0], t[3][0]) < xb - 1e-9]
                if not R:
                    continue
                if not any(_touches(a, b, xa, xb, za, zb) for a, b in E):
                    mx, mz = (xa + xb) / 2 + 1e-4, (za + zb) / 2 + 1e-4
                    if not any(t[0][1] <= mz <= t[2][1] and (lambda g: t[0][0] + (t[3][0] - t[0][0]) * g < mx < t[1][0] + (t[2][0] - t[1][0]) * g)((mz - t[0][1]) / (t[2][1] - t[0][1])) for t in R):
                        continue
                    R = [[(xa, za), (xb, za), (xb, zb), (xa, zb)]]
                for t in R:
                    Q = t
                    for n, d in (((0.0, 1.0), za - e), ((0.0, -1.0), -zb - e), ((1.0, 0.0), xa - e), ((-1.0, 0.0), -xb - e)):
                        Q = K.clip(Q, np.array(n), d) if len(Q) > 2 else Q
                    if len(Q) < 3:
                        continue
                    for n, d in (((1.0, -1.0), xa - za), ((-1.0, 1.0), za - xa)):
                        W = K.clip(Q, np.array(n), d)
                        if len(W) > 2 and abs(ring_area([tuple(p) for p in W])) > 1e-3:
                            put(ccw(W))
        V = np.array(V)
        A.mesh(mat, Mesh(V, F, np.clip(np.outer(1 + var * 2 * (noise3(V, freq, seed) - 0.5), c), 0, 1)))

    def cut(self, mat, ring, y, c, step=3.0, floor=None, floor_mat="suelo", dy=0.0, strata=True):
        """The sides of a hole of the sheet, from its floor at y to the ground around, up (rock face) or down (platform)."""
        P = K.ccw(ring)
        c = np.asarray(c, float)
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            n = max(1, int(math.ceil(math.dist(a, b) / step)))
            m = _out(P, i)
            L = [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
            g = [self.y(*p) + dy for p in L]
            for k in range(n):
                hi = (g[k] + g[k + 1]) / 2 > y
                v = [(L[k][0], min(g[k], y) if not hi else y, L[k][1]), (L[k + 1][0], min(g[k + 1], y) if not hi else y, L[k + 1][1]),
                     (L[k + 1][0], max(g[k + 1], y) if hi else y, L[k + 1][1]), (L[k][0], max(g[k], y) if hi else y, L[k][1])]
                rows = max(1, min(4, int(round(abs(g[k] - y) / 2.2)))) if strata else 1
                for r in range(rows):
                    q = lambda s, t: tuple(s[j] + (t[j] - s[j]) * 1.0 for j in range(3))
                    e = lambda s, t, f: tuple(s[j] + (t[j] - s[j]) * f for j in range(3))
                    f0, f1 = r / rows, (r + 1) / rows
                    A.add(mat, [e(v[0], v[3], f0), e(v[1], v[2], f0), e(v[1], v[2], f1), e(v[0], v[3], f1)], np.clip(c * (0.86 + 0.2 * ((r * 7 + 3) % 5) / 4), 0, 1),
                          tuple(-x for x in m) if hi else m)
        if floor is not None:
            A.deck(floor_mat, P, y, floor)


def _touches(a, b, x0, x1, z0, z1):
    """Whether the segment a–b passes through a cell."""
    t0, t1 = 0.0, 1.0
    for p, d, lo, hi in ((a[0], b[0] - a[0], x0, x1), (a[1], b[1] - a[1], z0, z1)):
        if abs(d) < 1e-12:
            if p <= lo or p >= hi:
                return False
            continue
        u, v = sorted(((lo - p) / d, (hi - p) / d))
        t0, t1 = max(t0, u), min(t1, v)
    return t1 - t0 > 1e-9


# ── The sculptor ──────────────────────────────────────────────────────────────
def sculpt(fn, box, h):
    """The surface fn(x, y, z) = 0 (negative inside) inside a box, as vertices and triangles facing outwards (surface nets)."""
    ax = [np.arange(a, b + h, h) for a, b in box]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    D = np.asarray(fn(X, Y, Z), float)
    D[[0, -1]] = np.maximum(D[[0, -1]], 1e-3); D[:, [0, -1]] = np.maximum(D[:, [0, -1]], 1e-3); D[:, :, [0, -1]] = np.maximum(D[:, :, [0, -1]], 1e-3)
    S = D < 0
    nx, ny, nz = (k - 1 for k in D.shape)
    acc, cnt = np.zeros((nx, ny, nz, 3)), np.zeros((nx, ny, nz))
    o = np.array([a[0] for a in ax])
    for e in range(3):
        for p in range(2):
            for q in range(2):
                a, b = [None] * 3, [None] * 3
                u, v = [k for k in range(3) if k != e]
                n = (nx, ny, nz)
                a[e], b[e] = slice(0, n[e]), slice(1, n[e] + 1)
                a[u] = b[u] = slice(p, n[u] + p); a[v] = b[v] = slice(q, n[v] + q)
                da, db = D[tuple(a)], D[tuple(b)]
                x = (da < 0) != (db < 0)
                t = np.where(x, da / np.where(x, da - db, 1), 0)
                P = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).astype(float)
                P[..., e] += t; P[..., u] += p; P[..., v] += q
                acc += P * x[..., None]; cnt += x
    use = cnt > 0
    ix = np.full((nx, ny, nz), -1)
    ix[use] = np.arange(use.sum())
    V = o + h * acc[use] / cnt[use][:, None]
    F = []
    for e in range(3):
        u, v = (e + 1) % 3, (e + 2) % 3
        a, b = [slice(1, -1)] * 3, [slice(1, -1)] * 3
        a[e], b[e] = slice(0, -1), slice(1, None)
        sa, sb = S[tuple(a)], S[tuple(b)]
        for sg in (True, False):
            I = np.argwhere((sa != sb) & (sa == sg))
            if not len(I):
                continue
            I[:, u] += 1; I[:, v] += 1
            def at(du, dv):
                J = I.copy(); J[:, u] += du; J[:, v] += dv
                return ix[J[:, 0], J[:, 1], J[:, 2]]
            q = [at(-1, -1), at(0, -1), at(0, 0), at(-1, 0)]
            if not sg:
                q = q[::-1]
            F += [np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)]
    F = np.vstack(F)
    return V, F[(F >= 0).all(1)]


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def ellip(x, y, z, c, r):
    """Roughly the distance to an ellipsoid."""
    k0 = np.sqrt(((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2)
    return (k0 - 1) * min(r)


def rbox(x, y, z, c, r, e):
    """The distance to a box of half sizes r with edges rounded by e."""
    q = [np.abs(v - c[i]) - (r[i] - e) for i, v in enumerate((x, y, z))]
    return np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q)) + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - e


def capsule(x, y, z, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / (d @ d), 0, 1)
    return np.sqrt((x - a[0] - t * d[0]) ** 2 + (y - a[1] - t * d[1]) ** 2 + (z - a[2] - t * d[2]) ** 2) - r


# ── Life ──────────────────────────────────────────────────────────────────────
def camel(x, z, y, ang=0.0, c=(0.70, 0.52, 0.33), saddle=(0.62, 0.16, 0.14)):
    """A saddled camel."""
    with A.at(ang, x, z, y):
        for (u0, u1, y0, y1, w) in ((-0.95, 0.85, 1.15, 1.9, 0.38), (-0.35, 0.35, 1.85, 2.2, 0.25), (0.8, 1.35, 1.35, 1.75, 0.16), (1.2, 1.5, 1.5, 2.45, 0.13), (1.25, 1.95, 2.3, 2.6, 0.13)):
            A.bx("tela", -w, w, y0, y1, u0, u1, c)
        A.bx("tela", -0.42, 0.42, 1.55, 1.97, -0.5, 0.5, saddle, "xXzZY")
        for u in (-0.8, 0.7):
            for s in (-0.24, 0.24):
                A.bx("tela", s - 0.08, s + 0.08, -0.1, 1.2, u - 0.09, u + 0.09, np.asarray(c) * 0.9, "xXzZ")


def palm(x, z, y, h, seed=0, trunk=(0.45, 0.36, 0.27), c=(0.27, 0.40, 0.17)):
    """A date palm: a slightly leaning trunk and a crown of drooping fronds."""
    R = np.random.default_rng(seed)
    t = np.array((x + R.uniform(-0.06, 0.06) * h, y + h, z + R.uniform(-0.06, 0.06) * h))
    A.limb("madera", (x, y - 0.4, z), t, 0.26, 0.18, trunk, 5)
    c = np.asarray(c, float)
    n = 13
    V, F, C = [], [], []
    for i in range(n):
        a = i * 2.4 + R.uniform(-0.2, 0.2)
        L, r = R.uniform(2.6, 3.6), (0.9, 0.45, -0.25)[i % 3]
        d, s = np.array((math.cos(a), 0, math.sin(a))), np.array((-math.sin(a), 0, math.cos(a)))
        p = [t + d * L * f + np.array((0, r * L * f - 0.75 * L * f * f, 0)) for f in (0.04, 0.45, 1.0)]
        o = len(V)
        V += [p[0], p[1] + s * 0.42 - (0, 0.12, 0), p[1] + (0, 0.08, 0), p[1] - s * 0.42 - (0, 0.12, 0), p[2]]
        k = R.uniform(0.85, 1.15)
        C += [c * 0.7, c * k, c * k * 1.1, c * k, c * k * 1.15]
        for q in ((0, 1, 2), (0, 2, 3), (1, 4, 2), (2, 4, 3)):
            F += [(o + q[0], o + q[2], o + q[1]), (o + q[0], o + q[1], o + q[2])]
    A.mesh("jardin", Mesh(V, F, np.clip(C, 0, 1)))
