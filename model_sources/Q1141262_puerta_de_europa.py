"""
Puerta de Europa — Torres KIO (Q1141262), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Philip Johnson (1906–2007) and John Burgee (born 1933), 1989–1996 — protected.

One item for the pair, so one model with both towers, the Paseo de la Castellana running between them.

Measurements (see meta.json for the sources):
- OpenStreetMap ways 11103227 (east) and 965429323 (west), with one building:part per floor: floor squares of 35.6 × 36.0 m, bases
  144 m apart (180 m between centres). Height 114 m; each tower leans 14.3° towards the other: 29 m at the roof.
- IGN lidar: 115 m above the street. PNOA orthophoto: the open roof, with trusses round an eight-sided heliport of 20 × 20 m.
- Photographs: four tiers between steel bands at a quarter, a half and three quarters of the height. On the faces that lean, a great
  X that crosses at half height; on the north and south faces a truly vertical band, from the outer top corner to near the inner
  foot, with the mullions and the red lines vertical too. Double steel columns with a dark joint on the edges.
Left out: the signs.

Axes: +Y up, +Z faces 191.5° (down the Castellana, towards the Plaza de Castilla), +X points 101.5° (towards the east tower);
origin on the ground halfway between the two bases.

    python model_sources/Q1141262_puerta_de_europa.py   -> models/Q1141262/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, save  # noqa: E402

FND, H = -4.0, 114.0
LEAN = math.radians(14.3)
K = math.tan(LEAN)
A, Bz = 17.8, 18.0
TOWERS = [((89.95, 0.46), -1), ((-89.94, -0.55), 1)]        # base centre (x, z), direction of the lean
GLASS = np.array((0.13, 0.165, 0.24))
GRID = np.array((0.36, 0.40, 0.46))
STEEL = np.array((0.80, 0.82, 0.85))
DARK = np.array((0.09, 0.10, 0.12))
RED = np.array((0.72, 0.10, 0.10))
PAD = np.array((0.66, 0.67, 0.66))
rng = np.random.default_rng(114)
TIER = [0, H / 4, H / 2, H * 3 / 4, H]


class Tower:
    def __init__(self, c, s):
        self.cx, self.cz, self.s = *c, s

    def sh(self, y):
        return self.s * K * max(y, 0.0)

    # a flat polygon on a ±Z face, in metres from the base centre (true verticals), d out of the glass
    def z(self, mat, poly, f, c, d=0.0, thick=False):
        P = [(self.cx + x, y, self.cz + f * (Bz + d)) for x, y in poly]
        add(mat, P, c, (0, 0, f))
        if thick:
            self.edge(mat, P, (0, 0, -f * d), c)

    # the same on a ±X face: poly in (z, y)
    def x(self, mat, poly, f, c, d=0.0, thick=False):
        P = [(self.cx + self.sh(y) + f * (A + d), y, self.cz + z) for z, y in poly]
        add(mat, P, c, (f * math.cos(LEAN), -f * self.s * math.sin(LEAN), 0))
        if thick:
            self.edge(mat, P, (-f * d, 0, 0), c)

    def edge(self, mat, P, back, c):
        m = np.mean(P, axis=0)
        for a, b in zip(P, P[1:] + P[:1]):
            q = [np.array(a), np.array(b), np.array(b) + back, np.array(a) + back]
            n = np.cross(q[1] - q[0], q[3] - q[0])
            if np.linalg.norm(n) > 1e-4:
                add(mat, q, c * 0.9, n * np.sign(n @ (np.mean(q, axis=0) - m)))

    def clip(self, x):
        """The heights between which the vertical line x lies on the leaning ±Z face."""
        t = self.s * x                                        # the lean goes towards +t
        return (FND if t <= A else (t - A) / K), min(H, (t + A) / K) if t > -A else 0.0

    def quadz(self, y0, y1, a=-1.0, b=1.0):
        return [(self.sh(y0) + a * A, y0), (self.sh(y0) + b * A, y0), (self.sh(y1) + b * A, y1), (self.sh(y1) + a * A, y1)]

    def build(self):
        ys = [FND, 0.0] + list(np.linspace(0, H, 28)[1:])
        us = np.linspace(-1, 1, 7)
        for y0, y1 in zip(ys, ys[1:]):
            for a, b in zip(us, us[1:]):
                for f in (1, -1):
                    self.z("glass", self.quadz(y0, y1, a, b), f, GLASS * (1 + rng.choice((-0.12, 0, 0, 0.08, 0.22))))
                    self.x("glass", [(a * Bz, y0), (b * Bz, y0), (b * Bz, y1), (a * Bz, y1)], f, GLASS * (1 + rng.choice((-0.12, 0, 0, 0.08, 0.22))))
        s = self.s
        xb = s * (K * H - A + 3.2)                            # the vertical band
        for f in (1, -1):
            # north and south faces
            for y in np.linspace(0, H, 82)[1:-1]:
                self.z("steel", self.quadz(y - 0.045, y + 0.045), f, GRID, 0.03)
            for x in np.arange(-A, A + K * H, 1.5):
                x = s * x
                a, b = self.clip(x)
                if b - a > 1:
                    self.z("steel", [(x - 0.045, max(a, 0)), (x + 0.045, max(a, 0)), (x + 0.045, b), (x - 0.045, b)], f, GRID, 0.04)
            for x in (xb - 14.2, xb + 14.2):
                a, b = self.clip(x)
                self.z("steel", [(x - 0.15, max(a, 0)), (x + 0.15, max(a, 0)), (x + 0.15, b), (x - 0.15, b)], f, RED, 0.07)
            for y0, y1 in zip(TIER, TIER[1:]):
                y = (y0 + y1) / 2
                self.z("steel", self.quadz(y - 0.15, y + 0.15), f, RED, 0.08)
            for y in TIER[1:4]:
                self.z("steel", self.quadz(y - 0.85, y + 0.85), f, STEEL, 0.30, True)
            self.z("steel", [(xb - 1.0, FND), (xb + 1.0, FND), (xb + 1.0, H), (xb - 1.0, H)], f, STEEL, 0.38, True)
            # east and west faces
            for y in np.linspace(0, H, 82)[1:-1]:
                self.x("steel", [(-Bz, y - 0.045), (Bz, y - 0.045), (Bz, y + 0.045), (-Bz, y + 0.045)], f, GRID, 0.03)
            for z in np.arange(-Bz + 1.5, Bz - 0.5, 1.5):
                self.x("steel", [(z - 0.045, 0), (z + 0.045, 0), (z + 0.045, H), (z - 0.045, H)], f, GRID, 0.04)
            self.x("steel", [(-0.15, 0), (0.15, 0), (0.15, H), (-0.15, H)], f, RED, 0.07)
            for y0, y1 in zip(TIER, TIER[1:]):
                y = (y0 + y1) / 2
                self.x("steel", [(-Bz, y - 0.15), (Bz, y - 0.15), (Bz, y + 0.15), (-Bz, y + 0.15)], f, RED, 0.08)
            for y in TIER[1:4]:
                self.x("steel", [(-Bz, y - 0.85), (Bz, y - 0.85), (Bz, y + 0.85), (-Bz, y + 0.85)], f, STEEL, 0.30, True)
            e = Bz - 3.4                                       # the X, crossing at half height
            for t in (1, -1):
                for y0, y1, z0, z1 in ((FND, 0, t * e, t * e), (0, H / 2, t * e, 0), (H / 2, H, 0, -t * e)):
                    self.x("steel", [(z0 - 1.05, y0), (z0 + 1.05, y0), (z1 + 1.05, y1), (z1 - 1.05, y1)], f, STEEL, 0.42 + 0.02 * t, True)
        # double columns with a dark joint on the four edges, and the crown
        T = H + 1.2
        for f in (1, -1):
            for e in (1, -1):
                for u0, u1, c, d in ((0, 1.05, STEEL, 0.55), (1.05, 1.4, DARK, 0.34), (1.4, 2.3, STEEL, 0.5)):
                    a, b = sorted((e * (1 + 0.55 / A - u0 / A), e * (1 + 0.55 / A - u1 / A)))
                    for y0, y1 in ((FND, 0), (0, 4), (4, T)):
                        self.z("steel", self.quadz(y0, y1, a, b), f, c, d, y0 >= 0 and d > 0.4)
                        q = sorted((e * (Bz + 0.55 - u0), e * (Bz + 0.55 - u1)))
                        self.x("steel", [(q[0], y0), (q[1], y0), (q[1], y1), (q[0], y1)], f, c, d, y0 >= 0 and d > 0.4)
            self.z("steel", self.quadz(H - 1.3, T, -1.03, 1.03), f, STEEL, 0.6)
            self.x("steel", [(-Bz - 0.55, H - 1.3), (Bz + 0.55, H - 1.3), (Bz + 0.55, T), (-Bz - 0.55, T)], f, STEEL, 0.6)
        with at(0, self.cx, self.cz):                          # a granite kerb round the foot
            bx("stone", -A - 0.75, A + 0.75, FND, 0.3, -Bz - 0.75, Bz + 0.75, (0.52, 0.52, 0.51), "xXzZY")
        self.roof(T)

    def roof(self, T):
        """The open roof: plant under steel trusses, and the eight-sided heliport."""
        ox, oz = self.cx + self.sh(H), self.cz
        W = STEEL * 0.94
        with at(0, ox, oz):
            Y = H - 3.0
            add("lead", [(-A, Y, -Bz), (-A, Y, Bz), (A, Y, Bz), (A, Y, -Bz)], (0.22, 0.24, 0.25), (0, 1, 0))
            bx("lead", -11, 11, Y, H + 0.4, -11, 11, (0.32, 0.34, 0.35), "xXzZY")
            for k in range(-4, 5):                             # purlins
                bx("steel", -A, A, H + 0.2, H + 0.45, k * 4 - 0.15, k * 4 + 0.15, W * 0.8, "zZY")
                bx("steel", k * 4 - 0.15, k * 4 + 0.15, H + 0.25, H + 0.5, -Bz, Bz, W * 0.8, "xXY")
        for q in range(4):
            with at(90 * q, ox, oz):
                w = (Bz if q % 2 == 0 else A) + 0.6
                h = A if q % 2 == 0 else Bz
                bx("steel", -h - 0.6, h + 0.6, H - 3, T, w - 1.5, w - 1.4, W, "z")
                bx("steel", -h - 0.6, h + 0.6, T - 0.1, T, w - 1.5, w, W, "Y")
                bx("steel", -h, h, T + 0.2, T + 0.5, 12.2, 12.6, W, "zZY")
                n = 6                                          # the zigzag between the pad and the edge
                for k in range(n):
                    a0, a1 = -12.4 + 24.8 * k / n, -12.4 + 24.8 * (k + 0.5) / n
                    a2 = -12.4 + 24.8 * (k + 1) / n
                    for p, r in (((a0, 12.4), (a1, w - 1.4)), ((a1, w - 1.4), (a2, 12.4))):
                        self.beam(p, r, T + 0.3, W)
                self.beam((12.4, 12.4), (h - 1, w - 1.4), T + 0.32, W)
                for u in (-7, 7):
                    bx("steel", u - 0.2, u + 0.2, H, T + 2.4, 9.0, 9.4, W, "xXzZ")
        # the pad
        y = T + 2.4
        o = [(-10, -6), (-6, -10), (6, -10), (10, -6), (10, 6), (6, 10), (-6, 10), (-10, 6)]
        self.poly(o, ox, oz, y, STEEL * 1.02, y - 0.5)
        self.poly([(a * 0.955, b * 0.955) for a, b in o], ox, oz, y + 0.05, PAD)
        R = [(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, 25)]
        for a, b in zip(R, R[1:]):
            add("plaster", [(ox + a[0] * r, y + 0.09, oz + a[1] * r) for r in (6.4, 7.0)] + [(ox + b[0] * r, y + 0.09, oz + b[1] * r) for r in (7.0, 6.4)], STEEL * 1.05, (0, 1, 0))
        for x0, x1, z0, z1 in ((-2, -1.2, -2.8, 2.8), (1.2, 2, -2.8, 2.8), (-1.2, 1.2, -0.4, 0.4)):
            add("plaster", [(ox + x0, y + 0.09, oz + z0), (ox + x0, y + 0.09, oz + z1), (ox + x1, y + 0.09, oz + z1), (ox + x1, y + 0.09, oz + z0)], STEEL * 1.05, (0, 1, 0))
        with at(0, ox, oz):
            for x, z in ((-13, -15), (9, -15)):
                bx("steel", x - 0.12, x + 0.12, H, T + 6.5, z - 0.12, z + 0.12, DARK * 2, "xXzZ")

    def poly(self, o, ox, oz, y, c, under=None):
        for k in range(1, len(o) - 1):
            add("plaster", [(ox + p[0], y, oz + p[1]) for p in (o[0], o[k], o[k + 1])], c, (0, 1, 0))
        if under is not None:
            for a, b in zip(o, o[1:] + o[:1]):
                add("steel", [(ox + a[0], under, oz + a[1]), (ox + b[0], under, oz + b[1]), (ox + b[0], y, oz + b[1]), (ox + a[0], y, oz + a[1])], c, (a[0] + b[0], 0, a[1] + b[1]))

    @staticmethod
    def beam(p, r, y, c, w=0.16):
        p, r = np.array(p, float), np.array(r, float)
        t = r - p
        n = np.array((-t[1], t[0])) / np.hypot(*t) * w
        P = [(u, y, v) for u, v in (p - n, p + n, r + n, r - n)]
        add("steel", P, c, (0, 1, 0))


def footprint():
    """Two rectangles (each tower seen from above, + 1 m) joined by a thin slit along the Castellana's axis,
    so the street and the Plaza de Castilla between the towers are not cleared (even-odd polygon)."""
    sh = math.tan(LEAN) * (H + 0.9)
    (ex, ez), (wx, wz) = TOWERS[0][0], TOWERS[1][0]
    m = 0.46 + 1.0
    e_in, e_out = ex - A - sh - m, ex + A + m
    w_in, w_out = wx + A + sh + m, wx - A - m
    ez0, ez1 = ez - Bz - m, ez + Bz + m
    wz0, wz1 = wz - Bz - m, wz + Bz + m
    k = 0.05
    ring = [(e_in, -k), (e_in, ez0), (e_out, ez0), (e_out, ez1), (e_in, ez1), (e_in, k),
            (w_in, k), (w_in, wz1), (w_out, wz1), (w_out, wz0), (w_in, wz0), (w_in, -k)]
    return [[round(x, 2), round(z, 2)] for x, z in ring]


for c, s in TOWERS:
    Tower(c, s).build()
save("Q1141262", vary=0.05, look={"glass": {"roughness": 0.16}, "steel": {"roughness": 0.45}})
