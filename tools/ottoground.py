"""The precinct of a mosque laid on the relief: one triangulated grid, and lawns and paving cut on its very planes."""
import math

import numpy as np

import archkit as A
import townkit as K
from meshkit import Mesh, noise3, ring_area


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


class Ground:
    """height(x, z) sampled on a grid of the given cell; `lay` puts a polygon on it, following each of its triangles."""

    def __init__(self, height, box, cell=5.0):
        x0, x1, z0, z1 = box
        self.c, self.x0, self.z0 = cell, x0, z0
        self.nx, self.nz = int(math.ceil((x1 - x0) / cell)) + 1, int(math.ceil((z1 - z0) / cell)) + 1
        X, Z = np.meshgrid(x0 + cell * np.arange(self.nx), z0 + cell * np.arange(self.nz))
        self.H = np.asarray(height(X, Z), float)

    def y(self, x, z):
        fi = min(max((x - self.x0) / self.c, 0), self.nx - 1.0001); fj = min(max((z - self.z0) / self.c, 0), self.nz - 1.0001)
        i, j = int(fi), int(fj)
        a, b, H = fi - i, fj - j, self.H
        return float(H[j, i] + (H[j, i + 1] - H[j, i]) * a + (H[j + 1, i + 1] - H[j, i + 1]) * b if a >= b else H[j, i] + (H[j + 1, i + 1] - H[j + 1, i]) * a + (H[j + 1, i] - H[j, i]) * b)

    def lay(self, mat, P, dy, c, seed=0, var=0.08, skip=None, freq=0.06):
        V, F = [], []
        for Q in K.convex_pieces(ccw(P)):
            Q = np.array(Q)
            i0, i1 = int((Q[:, 0].min() - self.x0) / self.c), int((Q[:, 0].max() - self.x0) / self.c)
            j0, j1 = int((Q[:, 1].min() - self.z0) / self.c), int((Q[:, 1].max() - self.z0) / self.c)
            for j in range(max(j0, 0), min(j1, self.nz - 2) + 1):
                za, zb = self.z0 + j * self.c, self.z0 + (j + 1) * self.c
                S = K.clip(K.clip(list(map(tuple, Q)), np.array((0.0, 1.0)), za), np.array((0.0, -1.0)), -zb)
                if len(S) < 3:
                    continue
                for i in range(max(i0, 0), min(i1, self.nx - 2) + 1):
                    xa, xb = self.x0 + i * self.c, self.x0 + (i + 1) * self.c
                    if skip and skip(xa, xb, za, zb):
                        continue
                    T = K.clip(K.clip(S, np.array((1.0, 0.0)), xa), np.array((-1.0, 0.0)), -xb)
                    if len(T) < 3:
                        continue
                    d = (xa - za)
                    for n, k in ((np.array((1.0, -1.0)), d), (np.array((-1.0, 1.0)), -d)):
                        R = K.clip(T, n, k)
                        if len(R) < 3 or abs(ring_area([tuple(p) for p in R])) < 1e-3:
                            continue
                        R = ccw(R)
                        o = len(V)
                        V += [(p[0], self.y(*p) + dy, p[1]) for p in R]; F += [(o, o + m + 1, o + m) for m in range(1, len(R) - 1)]
        if not V:
            return
        V = np.array(V)
        A.mesh(mat, Mesh(V, F, np.clip(np.outer(1 + var * 2 * (noise3(V, freq, seed) - 0.5), c), 0, 1)))

    def path(self, mat, pts, w, dy, c, **k):
        for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
            L = math.hypot(x1 - x0, z1 - z0)
            nx, nz = (z1 - z0) / L * w / 2, -(x1 - x0) / L * w / 2
            self.lay(mat, [(x0 + nx, z0 + nz), (x1 + nx, z1 + nz), (x1 - nx, z1 - nz), (x0 - nx, z0 - nz)], dy, c, **k)


def seg_dist(x, z, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    t = min(max(((x - a[0]) * dx + (z - a[1]) * dz) / (dx * dx + dz * dz), 0), 1)
    return math.hypot(x - a[0] - t * dx, z - a[1] - t * dz)


def grilled_wall(P, y, c, trim, gates=(), h=4.4, t=0.9, bay=4.4, sill=1.3, head=3.5, down=2.5):
    """A precinct wall with its grilled windows, following the ground y(x, z); gates = [(x, z, half width)]."""
    for (x0, z0), (x1, z1) in zip(P, P[1:]):
        L = math.hypot(x1 - x0, z1 - z0)
        k = max(1, int(round(L / bay)))
        ux, uz = (x1 - x0) / L, (z1 - z0) / L
        nx, nz = -uz, ux
        for j in range(k):
            a, b = (np.array((x0 + ux * L * q / k, z0 + uz * L * q / k)) for q in (j, j + 1))
            for gx, gz, gr in gates:                            # the wall stops at the jambs of a gate
                s0, s1 = ((p[0] - gx) * ux + (p[1] - gz) * uz for p in (a, b))
                if seg_dist(gx, gz, a, b) < 3 or (s0 < gr and s1 > -gr and abs((a[0] - gx) * nx + (a[1] - gz) * nz) < 3):
                    if s0 < -gr:
                        b = a + np.array((ux, uz)) * (-gr - s0)
                    elif s1 > gr:
                        a = b - np.array((ux, uz)) * (s1 - gr)
                    else:
                        a = None
                        break
            if a is None:
                continue
            ya, yb = y(*a), y(*b)
            l = math.hypot(*(b - a))
            for s in (1, -1):
                p, q, yp, yq = (a, b, ya, yb) if s > 0 else (b, a, yb, ya)
                o = np.array((nx, nz)) * s * t / 2
                A.add("sillares", [(p[0] + o[0], yp - down, p[1] + o[1]), (q[0] + o[0], yq - down, q[1] + o[1]), (q[0] + o[0], yq + h, q[1] + o[1]), (p[0] + o[0], yp + h, p[1] + o[1])], c, (nx * s, 0, nz * s))
                o2 = o * 1.3
                A.add("piedra", [(p[0] + o2[0], yp + h, p[1] + o2[1]), (q[0] + o2[0], yq + h, q[1] + o2[1]), (q[0] + o2[0], yq + h + 0.3, q[1] + o2[1]), (p[0] + o2[0], yp + h + 0.3, p[1] + o2[1])], trim, (nx * s, 0, nz * s))
                A.add("piedra", [(p[0] + o2[0], yp + h + 0.3, p[1] + o2[1]), (q[0] + o2[0], yq + h + 0.3, q[1] + o2[1]), (q[0], yq + h + 0.55, q[1]), (p[0], yp + h + 0.55, p[1])], trim, (nx * s * 0.3, 1, nz * s * 0.3))
                if l < 2.6:
                    continue
                m = lambda f, d, e: ((p[0] + (q[0] - p[0]) * f) + o[0] * (1 + e / (t / 2)), yp + (yq - yp) * f + d, (p[1] + (q[1] - p[1]) * f) + o[1] * (1 + e / (t / 2)))          # noqa: E731, B023
                f0, f1 = 0.5 - 0.75 / l, 0.5 + 0.75 / l
                g0, g1 = 0.5 - 0.97 / l, 0.5 + 0.97 / l
                N = (nx * s, 0, nz * s)
                A.add("piedra", [m(g0, sill - 0.22, 0.03), m(g1, sill - 0.22, 0.03), m(g1, head + 0.22, 0.03), m(g0, head + 0.22, 0.03)], trim, N); A.add("glass", [m(f0, sill, 0.05), m(f1, sill, 0.05), m(f1, head, 0.05), m(f0, head, 0.05)], np.array((0.13, 0.145, 0.155)), N)
                for i in range(1, 3):
                    f = f0 + (f1 - f0) * i / 3
                    d = 0.035 / l
                    A.add("hierro", [m(f - d, sill, 0.07), m(f + d, sill, 0.07), m(f + d, head, 0.07), m(f - d, head, 0.07)], np.array((0.42, 0.42, 0.41)), N)
                for i in range(1, 3):
                    v = sill + (head - sill) * i / 3
                    A.add("hierro", [m(f0, v - 0.03, 0.075), m(f1, v - 0.03, 0.075), m(f1, v + 0.03, 0.075), m(f0, v + 0.03, 0.075)], np.array((0.42, 0.42, 0.41)), N)
