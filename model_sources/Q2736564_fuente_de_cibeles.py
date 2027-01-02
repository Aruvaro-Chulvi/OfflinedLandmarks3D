"""
Fuente de Cibeles (Q2736564), Plaza de Cibeles, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: designed by Ventura Rodríguez, 1777–1782; goddess and chariot by Francisco Gutiérrez, lions by Roberto Michel;
the two children at the back were added in 1895 (Miguel Ángel Trilles, Antonio Parera). Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 6345116 and its rings: outer edge r 14.82 m, lower pool to 11.43, upper basin 9.87; way 1346140195:
  the rock, 13.5 × 8.9 m, 8 m high with the group. PNOA orthophoto: planted ring round the kerb, two tall jets at the sides.
- The group: 5.5 m high (published); its parts in proportion from side and three-quarter views on Wikimedia Commons: large
  wheels 2.0 m, small ones 1.5, lions 3.4 m long and 2.6 high, the car 4.9 m long and 2.1 high.
- The goddess looks down the calle de Alcalá, to the west: heading 262.9°.

Axes (docs/MODEL_SPEC.md): +Y up, the goddess faces +Z, origin on the ground at the centroid of the fountain.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, ball, bx, disc, limb, loop, mesh, prism, save  # noqa: E402
from meshkit import Mesh, fbm, lathe  # noqa: E402

rng = np.random.default_rng(1782)
ST = np.array((0.74, 0.72, 0.68))
WET = np.array((0.50, 0.475, 0.43))          # stone under running water
RK = np.array((0.72, 0.70, 0.665))
MB = np.array((0.90, 0.89, 0.87))          # Montesclaros marble
WA = np.array((0.46, 0.60, 0.57))            # the pale green of the tiled basins
FO = np.array((0.90, 0.93, 0.94))
CX, CZ = -0.11, 0.31


def circ(r, n=64):
    return [(CX + r * math.sin(2 * math.pi * k / n), CZ + r * math.cos(2 * math.pi * k / n)) for k in range(n)]


# ── The basins ─────────────────────────────────────────────────────────────────────────────────────────────────────
def ring(mat, r0, y0, r1, y1, c, n, seg=64):
    loop(mat, circ(r0, seg), y0, circ(r1, seg), y1, c, n)


def falls(r, y0, y1, k):
    """A wall of stone with water running down it, in uneven streaks."""
    s = rng.random(64)
    c = [WET * (0.85 + 0.3 * a) if a < 0.62 else WET * (1 - (a - 0.5)) + FO * (a - 0.5) * k for a in s]
    ring("stone", r, y0, r, y1, c, "out")


ring("jardin", 16.1, -2.0, 16.1, 0.22, (0.40, 0.33, 0.27), "out")
ring("jardin", 16.1, 0.22, 15.1, 0.34, [np.array((0.42, 0.40, 0.25)) * a for a in rng.uniform(0.75, 1.25, 64)], "up")
ring("stone", 15.1, -2.0, 15.1, 0.55, ST * 0.95, "out")
ring("stone", 15.1, 0.55, 14.3, 0.62, ST, "up")
ring("stone", 14.3, 0.62, 14.3, 0.2, ST * 0.8, "in")
ring("water", 14.35, 0.40, 11.3, 0.40, [WA * a for a in rng.uniform(0.96, 1.05, 64)], "up")
ring("marmol", 12.0, 0.43, 11.35, 0.43, [FO * a for a in rng.uniform(0.72, 0.98, 64)], "up")          # foam under the falls
falls(11.35, 0.0, 1.02, 1.0)
ring("stone", 11.35, 1.02, 11.55, 1.08, ST * 0.7, "down")
ring("stone", 11.55, 1.08, 11.55, 1.24, ST, "out")
ring("stone", 11.55, 1.24, 11.1, 1.24, ST * 1.05, "up")
ring("water", 11.1, 1.2, 9.9, 1.2, WA * 0.95, "up")
ring("marmol", 10.4, 1.23, 9.95, 1.23, [FO * a for a in rng.uniform(0.7, 0.98, 64)], "up")
falls(9.95, 0.9, 1.88, 1.0)
ring("stone", 9.95, 1.88, 10.15, 1.94, ST * 0.7, "down")
ring("stone", 10.15, 1.94, 10.15, 2.10, ST, "out")
ring("stone", 10.15, 2.10, 9.75, 2.10, ST * 1.05, "up")
ring("water", 9.8, 2.06, 4.6, 2.06, [WA * a for a in rng.uniform(0.97, 1.05, 64)], "up")
ring("water", 4.6, 2.06, 0.01, 2.06, WA, "up")


# ── The rock ───────────────────────────────────────────────────────────────────────────────────────────────────────
Y = 3.15                                     # its top, where the group stands
N = 56
lev = [(1.00, 1.7), (1.01, 2.2), (0.97, 2.27), (0.96, 2.62), (0.88, 2.70), (0.865, 3.0), (0.76, 3.09), (0.60, 3.16), (0.35, 3.19), (0.0, 3.2)]
V = []
lump = 1 + 0.045 * np.cos(3 * np.arange(N) * 2 * math.pi / N + 1) + np.repeat(rng.uniform(-0.05, 0.05, N // 4), 4)     # blocks, four columns wide
for i, (r, y) in enumerate(lev):
    sh = np.roll(lump, 2 * (i // 2))                                 # each bed breaks its joints with the one under it
    for k in range(N):
        a = 2 * math.pi * k / N
        s, c = math.sin(a), math.cos(a)
        e = 1 / (abs(s / 4.45) ** 2.6 + abs(c / 6.85) ** 2.6) ** (1 / 2.6)       # the outline of the OSM way
        j = 1 + (sh[k] - 1) * (1 if y < 3.05 else 0.3) + rng.uniform(-0.008, 0.008)
        V.append((e * r * j * s, y + (rng.uniform(-0.03, 0.03) if 1.7 < y < 3.1 else 0), e * r * j * c + 0.3))
F = []
for i in range(len(lev) - 1):
    for k in range(N):
        a, b = i * N + k, i * N + (k + 1) % N
        F += [(a, b, b + N), (a, b + N, a + N)]
V, F = np.array(V), np.array(F)
P = V[F].reshape(-1, 3)                      # one colour per face: beds and breaks of the stone
col = np.repeat(RK[None] * np.repeat(0.88 + 0.22 * rng.random((len(F) // 2, 1)), 2, 0) * np.where(V[F][:, :, 1].mean(1) < 2.4, 0.86, 1.0)[:, None], 3, 0)
m = Mesh(P, np.arange(len(P)).reshape(-1, 3), col)
t = m.v[m.f]
nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
if np.sum(nn * (t.mean(1) - np.array((0, 0, 0.3)))) < 0:
    m.f = m.f[:, ::-1]
mesh("arenisca", m)


# ── Carving ────────────────────────────────────────────────────────────────────────────────────────────────────────
def loft(path, rad, c, seg=10, fold=0.0, nf=7, mat="marmol", ph=0.0):
    """A body swept along a path [(x, y, z)…] with radii [(across x, across the other way)…]; fold = depth of its folds."""
    p = np.array(path, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    V, C, n = [], [], len(p)
    for i in range(n):
        s = np.array((1.0, 0, 0)) - t[i] * t[i][0]
        s /= np.linalg.norm(s)
        u = np.cross(t[i], s)
        for k in range(seg):
            a = 2 * math.pi * k / seg
            w = math.cos(nf * a + ph + i * 0.35)
            q = 1 + fold * w
            V.append(p[i] + s * rad[i][0] * q * math.cos(a) + u * rad[i][1] * q * math.sin(a))
            C.append(np.asarray(c) * (1 + (0.16 * w if fold else 0)))
    V += [p[0], p[-1]]; C += [c, c]
    F = []
    for i in range(n - 1):
        for k in range(seg):
            a, b = i * seg + k, i * seg + (k + 1) % seg
            F += [(a, b, b + seg), (a, b + seg, a + seg)]
    for k in range(seg):
        F += [(n * seg, (k + 1) % seg, k), (n * seg + 1, (n - 1) * seg + k, (n - 1) * seg + (k + 1) % seg)]
    m = Mesh(np.array(V), np.array(F), np.array(C))
    q = m.v[m.f]
    if np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2])).sum() < 0:
        m.f = m.f[:, ::-1]
    mesh(mat, m)


def lion(x, s):
    """A striding lion, its outer forepaw raised; s = the side it looks to."""
    c = MB * np.array((0.96, 0.95, 0.93))
    with at(s * 5, x, 3.0, Y + 0.08):
        loft([(0, 1.30, -1.62), (0, 1.42, -1.35), (0, 1.46, -0.9), (0, 1.38, -0.25), (0, 1.42, 0.35), (0, 1.56, 0.85), (0, 1.7, 1.15)],
             [(0.18, 0.22), (0.44, 0.44), (0.5, 0.54), (0.42, 0.47), (0.5, 0.58), (0.54, 0.68), (0.36, 0.45)], c, 12)
        for q, ln in ((-1, 0.34), (1, -0.16)):                       # hind legs
            loft([(q * 0.32, 1.3, -1.0), (q * 0.38, 0.92, -0.86 + ln * 0.5), (q * 0.36, 0.55, -1.18 + ln), (q * 0.35, 0.12, -1.08 + ln), (q * 0.35, 0.08, -0.72 + ln)],
                 [(0.27, 0.42), (0.23, 0.33), (0.13, 0.16), (0.13, 0.14), (0.15, 0.09)], c * 0.97, 8)
        q = -s
        loft([(q * 0.33, 1.45, 0.75), (q * 0.36, 0.85, 0.85), (q * 0.34, 0.15, 0.80), (q * 0.34, 0.09, 1.1)],
             [(0.24, 0.34), (0.17, 0.2), (0.13, 0.15), (0.16, 0.1)], c * 0.97, 8)
        q = s
        loft([(q * 0.34, 1.45, 0.75), (q * 0.38, 1.02, 1.2), (q * 0.36, 0.98, 1.68), (q * 0.34, 0.80, 1.95)],
             [(0.24, 0.34), (0.18, 0.2), (0.14, 0.14), (0.17, 0.12)], c, 8)
        loft([(0, 1.45, -1.55), (s * 0.12, 1.3, -1.85), (s * 0.3, 0.8, -1.9), (s * 0.42, 0.45, -1.7)], [(0.08, 0.08), (0.07, 0.07), (0.06, 0.06), (0.11, 0.11)], c, 5)
        for k in range(3):                                           # the leafy prop under the raised paw
            loft([(q * 0.34, 0, 1.25 + 0.2 * k), (q * 0.36, 0.45, 1.35 + 0.2 * k), (q * (0.2 + 0.2 * k), 0.8, 1.5 + 0.2 * k)], [(0.2, 0.12), (0.16, 0.1), (0.05, 0.04)], c * 0.85, 5)
        with at(s * 22, 0, 0.95, 0.03):                              # neck, mane and head
            loft([(0, 1.35, -0.35), (0, 1.62, -0.1), (0, 1.86, 0.2), (0, 2.03, 0.42)], [(0.5, 0.58), (0.66, 0.78), (0.64, 0.74), (0.42, 0.48)], c * 0.88, 14, 0.09, 7)
            for r, n, z, sz in ((0.56, 11, 0.42, 0.21), (0.66, 13, 0.12, 0.23), (0.62, 11, -0.18, 0.22)):
                for k in range(n):                                   # locks
                    a = 2 * math.pi * (k + 0.5 * (z > 0.2)) / n + math.pi / 2
                    x_, y_ = r * math.cos(a), 1.95 - 0.35 * (0.42 - z) + r * 1.05 * math.sin(a)
                    with at(0, 0, 0):
                        limb("marmol", (x_ * 0.7, y_ * 0.8 + 0.38, z + 0.05), (x_ * 1.12, y_ - 0.08, z - 0.12), sz * 0.9, 0.05, c * rng.uniform(0.80, 1.0), 5)
            loft([(0, 2.05, 0.35), (0, 2.08, 0.58), (0, 2.0, 0.78), (0, 1.92, 0.95), (0, 1.9, 1.05)], [(0.30, 0.34), (0.30, 0.33), (0.23, 0.25), (0.18, 0.18), (0.10, 0.1)], c * 1.04, 9)
            ball("bronce", 0, 1.97, 1.05, 0.075, MB * 0.45, 5)
            for q in (-1, 1):
                ball("bronce", q * 0.13, 2.12, 0.80, 0.05, MB * 0.4, 4)
                ball("marmol", q * 0.31, 2.36, 0.42, 0.11, c, 5)
            bx("bronce", -0.12, 0.12, 1.78, 1.83, 0.75, 1.0, MB * 0.4, "xXZ")


lion(-0.95, -1)
lion(0.95, 1)


def wheel(s, z, r):
    with at(s * 90, s * 1.42, z, Y + r + 0.02):
        c = MB * 0.97
        n = 20
        O = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]
        q = 0.78
        for i in range(n):
            a, b = O[i], O[(i + 1) % n]
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            add("marmol", [(*a, 0), (*b, 0), (*b, 0.32), (*a, 0.32)], c * 0.9, (mx, my, 0))
            add("marmol", [(*a, 0.32), (*b, 0.32), (b[0] * q, b[1] * q, 0.32), (a[0] * q, a[1] * q, 0.32)], c, (0, 0, 1))
            add("marmol", [(a[0] * q, a[1] * q, 0.32), (b[0] * q, b[1] * q, 0.32), (b[0] * q, b[1] * q, 0.14), (a[0] * q, a[1] * q, 0.14)], c * 0.75, (-mx, -my, 0))
        disc("marmol", 0, 0, r * q, MB * 0.50, 0.14, 20)
        disc("marmol", 0, 0, r, MB * 0.6, 0.0, 20)
        for k in range(12):                                          # petal spokes
            a = 2 * math.pi * k / 12
            d = np.array((math.cos(a), math.sin(a), 0)); e = np.array((-math.sin(a), math.cos(a), 0)); w = np.array((0, 0, 1.0))
            p0, p1, pm = d * r * 0.26 + w * 0.2, d * r * 0.80 + w * 0.17, d * r * 0.62 + w * 0.29
            for g in (-1, 1):
                pe = d * r * 0.62 + e * g * r * 0.12 + w * 0.15
                add("marmol", [p0, pe, pm], c, w + g * e * 0.6); add("marmol", [pe, p1, pm], c, w + g * e * 0.6)
        for r0, r1, w0, w1 in ((0.30, 0.27, 0.14, 0.34), (0.2, 0.18, 0.34, 0.42), (0.11, 0.05, 0.42, 0.54)):
            with at(0, 0, 0):
                A = [(r * r0 * math.cos(2 * math.pi * k / 10), r * r0 * math.sin(2 * math.pi * k / 10), w0) for k in range(10)]
                B = [(r * r1 * math.cos(2 * math.pi * k / 10), r * r1 * math.sin(2 * math.pi * k / 10), w1) for k in range(10)]
                for k in range(10):
                    j = (k + 1) % 10
                    add("marmol", [A[k], A[j], B[j], B[k]], c * 0.95, (A[k][0] + A[j][0], A[k][1] + A[j][1], 0.2))
                add("marmol", B, c, (0, 0, 1))


for s in (-1, 1):
    wheel(s, -1.6, 1.0)
    wheel(s, 0.95, 0.75)

# ── The car ────────────────────────────────────────────────────────────────────────────────────────────────────────


def body(prof, w0, w1, c, mat="marmol"):
    """A length of the car: prof = [(z, y half-width)…] as sections (z0, z1 at the foot; z2, z3 at the top)."""
    (a, b, y0), (d, e, y1) = prof
    P = [(-w0, y0, a), (w0, y0, a), (w0, y0, b), (-w0, y0, b)]
    Q = [(-w1, y1, d), (w1, y1, d), (w1, y1, e), (-w1, y1, e)]
    for i, n in enumerate(((0, 0.2, -1), (1, 0.2, 0), (0, 0.2, 1), (-1, 0.2, 0))):
        j = (i + 1) % 4
        add(mat, [P[i], P[j], Q[j], Q[i]], c * (1, 0.97, 1.02, 0.97)[i], n)
    add(mat, Q, c * 1.03, (0, 1, 0))


C = MB * 0.95
with at(0, 0, 0, Y):
    body(((0.35, 1.75, 0.35), (0.3, 1.85, 0.55)), 1.0, 1.08, C * 0.9)
    body(((0.3, 1.75, 0.55), (0.3, 1.75, 1.35)), 0.98, 0.98, C)
    body(((0.3, 1.8, 1.35), (0.3, 1.9, 1.5)), 1.02, 1.12, C)
    body(((-3.75, 0.35, 0.35), (-3.8, 0.35, 0.6)), 1.1, 1.16, C * 0.9)
    body(((-3.7, 0.35, 0.6), (-3.7, 0.35, 1.4)), 1.06, 1.06, C)
    body(((-3.75, 0.35, 1.4), (-3.85, 0.35, 1.58)), 1.1, 1.2, C)
    body(((-3.6, 0.35, 1.58), (-3.05, -0.2, 2.0)), 1.12, 1.0, C)
    body(((-3.1, -0.1, 2.0), (-3.2, 0.0, 2.14)), 1.04, 1.12, C * 1.02)
    for s in (-1, 1):                                                # scrolls and carved panels
        loft([(s * 0.86, 1.5, 1.7), (s * 0.86, 1.72, 1.35), (s * 0.86, 1.66, 0.8), (s * 0.86, 1.8, 0.35), (s * 0.86, 2.02, -0.1)],
             [(0.14, 0.12), (0.18, 0.2), (0.16, 0.12), (0.16, 0.15), (0.14, 0.1)], C, 7)
        for z0, z1 in ((0.5, 1.6), (-3.5, -2.75)):
            add("marmol", [(s * 1.09, 0.7, z0), (s * 1.09, 0.7, z1), (s * 1.09, 1.25, z1), (s * 1.09, 1.25, z0)], C * 0.84, (s, 0, 0))
    for k in range(7):                                               # the fruit and trophies on the front
        ball("marmol", rng.uniform(-0.55, 0.55), 1.62, rng.uniform(0.5, 1.5), rng.uniform(0.16, 0.27), C * rng.uniform(0.85, 1), 6)
    # ── Cybele ──
    zc = -1.95
    G = MB * 1.04
    for r0, r1, y0, y1 in ((0.78, 0.74, 2.14, 2.26), (0.56, 0.62, 2.26, 2.75), (0.62, 0.50, 2.75, 3.12)):
        prism("marmol", r0, r1, y0, y1, C, 12, 0, zc)
    for k in range(12):
        a = 2 * math.pi * k / 12
        ball("marmol", 0.62 * math.sin(a), 2.68 - 0.07 * (k % 2), zc + 0.62 * math.cos(a), 0.12, C * 0.92, 5)
    loft([(0, 3.3, zc - 0.45), (0, 3.38, zc), (0, 3.42, zc + 0.5), (0, 3.28, zc + 0.86), (0, 2.85, zc + 1.02), (0, 2.45, zc + 1.18), (0, 2.18, zc + 1.4)],
         [(0.48, 0.36), (0.60, 0.40), (0.56, 0.34), (0.52, 0.33), (0.50, 0.30), (0.56, 0.32), (0.62, 0.30)], G, 22, 0.11, 8)
    for s in (-1, 1):
        ball("marmol", s * 0.25, 3.42, zc + 0.78, 0.24, G, 8)        # knees
        ball("marmol", s * 0.24, 2.2, zc + 1.72, 0.12, G, 6, (1, 0.7, 1.8))
    loft([(0, 3.25, zc - 0.05), (0, 3.6, zc - 0.05), (0, 3.95, zc - 0.02), (0, 4.25, zc), (0, 4.45, zc - 0.04), (0, 4.58, zc - 0.04), (0, 4.8, zc)],
         [(0.46, 0.38), (0.36, 0.30), (0.38, 0.31), (0.44, 0.27), (0.30, 0.2), (0.13, 0.13), (0.12, 0.12)], G, 18, 0.07, 8)
    loft([(0, 4.42, zc - 0.2), (0, 4.0, zc - 0.42), (0, 3.5, zc - 0.62), (0, 3.0, zc - 0.62), (0, 2.75, zc - 0.5)],
         [(0.42, 0.14), (0.56, 0.22), (0.66, 0.26), (0.56, 0.2), (0.2, 0.08)], G * 0.95, 18, 0.13, 7)
    loft([(0.52, 3.55, zc + 0.05), (0.62, 3.1, zc + 0.12), (0.64, 2.6, zc + 0.2), (0.6, 2.0, zc + 0.3)], [(0.14, 0.3), (0.13, 0.26), (0.11, 0.2), (0.09, 0.16)], G * 0.97, 10, 0.14, 5)
    loft([(-0.42, 4.32, zc - 0.02), (-0.58, 3.95, zc + 0.08), (-0.52, 3.72, zc + 0.45), (-0.36, 3.7, zc + 0.75)], [(0.17, 0.17), (0.17, 0.2), (0.11, 0.12), (0.07, 0.07)], G, 9, 0.06, 4)
    loft([(0.42, 4.32, zc - 0.02), (0.62, 3.92, zc + 0.02), (0.60, 3.95, zc + 0.4), (0.50, 4.18, zc + 0.6)], [(0.17, 0.17), (0.19, 0.21), (0.12, 0.13), (0.07, 0.07)], G, 9, 0.06, 4)
    limb("marmol", (0.5, 3.95, zc + 0.58), (0.52, 4.62, zc + 0.68), 0.045, 0.04, G, 5)                   # the sceptre, broken short
    limb("marmol", (-0.36, 3.66, zc + 0.6), (-0.3, 3.62, zc + 1.0), 0.04, 0.04, G, 5)                    # the key
    ball("marmol", 0, 4.98, zc + 0.03, 0.205, G * 1.02, 10, (0.92, 1.25, 1.05))
    ball("marmol", 0, 4.97, zc + 0.25, 0.04, G * 1.02, 4, (0.8, 1.5, 1))
    loft([(0, 5.18, zc + 0.05), (0, 5.08, zc - 0.12), (0, 4.88, zc - 0.22), (0, 4.62, zc - 0.2)], [(0.21, 0.16), (0.23, 0.16), (0.17, 0.12), (0.08, 0.06)], G * 0.86, 12, 0.08, 6)
    prism("marmol", 0.205, 0.235, 5.17, 5.38, G, 8, 0, zc - 0.03)
    for k in range(8):
        with at(k * 45, 0, zc - 0.03):
            bx("marmol", -0.055, 0.055, 5.38, 5.5, 0.15, 0.235, G, "xXzZY")

    # ── The children at the back ──
    def child(x, z, turn, load):
        c = MB * 0.98
        with at(turn, x, z):
            ball("marmol", 0, 0.1, 0, 0.5, RK, 7, (1.1, 0.5, 1.0))
            for s in (-1, 1):
                loft([(s * 0.12, 0.95, 0), (s * 0.17, 0.62, 0.1 * s + 0.05), (s * 0.16, 0.28, 0.1 * s)], [(0.15, 0.17), (0.12, 0.13), (0.08, 0.09)], c, 7)
            loft([(0, 0.86, 0), (0, 1.05, 0.03), (0, 1.3, 0), (0, 1.5, 0), (0, 1.6, 0)], [(0.2, 0.19), (0.24, 0.23), (0.22, 0.19), (0.2, 0.15), (0.08, 0.08)], c, 9)
            ball("marmol", 0, 1.78, 0.02, 0.19, c, 8)
            ball("marmol", 0, 1.84, -0.03, 0.205, c * 0.85, 7)
            if load == "shell":
                for s in (-1, 1):
                    loft([(s * 0.2, 1.46, 0), (s * 0.4, 1.6, 0.08), (s * 0.25, 1.95, 0.12)], [(0.08, 0.08), (0.07, 0.07), (0.05, 0.05)], c, 6)
                ball("marmol", 0, 2.08, 0.05, 0.34, c * 1.02, 9, (1.1, 0.4, 1.0))
            else:
                for s in (-1, 1):
                    loft([(s * 0.2, 1.46, 0), (s * 0.28, 1.2, 0.2), (s * 0.12, 1.12, 0.45)], [(0.08, 0.08), (0.07, 0.07), (0.05, 0.05)], c, 6)
                loft([(0, 1.3, 0.3), (0, 1.12, 0.5), (0, 0.9, 0.7), (0, 0.8, 0.8), (0, 0.72, 0.9)], [(0.05, 0.05), (0.17, 0.17), (0.19, 0.19), (0.08, 0.08), (0.12, 0.12)], c * 0.92, 9)
    child(-0.42, -4.6, 200, "shell")
    child(0.62, -4.55, 150, "amphora")

# ── The two tall jets ──────────────────────────────────────────────────────────────────────────────────────────────
JET = 4.5                                    # they change with the hour: kept low, below the goddess
for x, z in ((-5.7, 0.4), (5.9, -0.2)):
    with at(0, x, z, 2.06):
        for k in range(3):                                           # torn plumes of spray, narrow at the nozzle
            with at(k * 60 + 10):
                ys = np.linspace(0, JET - 0.6 * k, 15)
                w = 0.05 + 0.34 * (ys / JET) ** 0.8 * np.clip((ys[-1] + 0.25 - ys) / 1.6, 0.12, 1) ** 0.6
                e = np.stack([w * rng.uniform(0.55, 1.25, 15), w * rng.uniform(0.55, 1.25, 15)], 1)
                for i in range(14):
                    c = FO * rng.uniform(0.88, 1.04)
                    for g in (-1, 1):
                        add("marmol", [(-e[i, 0], ys[i], 0), (e[i, 1], ys[i], 0), (e[i + 1, 1], ys[i + 1], 0), (-e[i + 1, 0], ys[i + 1], 0)], c, (0, 0.4, g))
        for k in range(26):                                          # drops falling round them
            a, q, y = rng.uniform(0, 6.28), rng.uniform(0.2, 0.75), rng.uniform(0.2, JET - 0.3)
            d = rng.uniform(0.03, 0.06)
            q *= 1 - 0.45 * y / JET
            x_, z_ = q * math.sin(a), q * math.cos(a)
            for g in (-1, 1):
                add("marmol", [(x_ - d, y, z_), (x_ + d, y, z_), (x_, y + 5 * d, z_)], FO, (0, 0, g))
                add("marmol", [(x_, y, z_ - d), (x_, y, z_ + d), (x_, y + 5 * d, z_)], FO, (g, 0, 0))
        ball("marmol", 0, 0.02, 0, 0.85, FO * 0.95, 10, (1, 0.28, 1))

save("Q2736564", footprint=[(CX + 16.6 * math.sin(2 * math.pi * k / 40), CZ + 16.6 * math.cos(2 * math.pi * k / 40)) for k in range(40)], vary=0.08, freq=0.5,
     look={"marmol": {"metallic": 0.0, "roughness": 0.8}})
