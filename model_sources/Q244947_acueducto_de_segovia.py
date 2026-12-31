"""
Acueducto de Segovia (Q244947) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the Roman aqueduct bridge of Segovia (late 1st – early 2nd century AD), granite ashlar laid without
mortar; 36 arches rebuilt in the 15th century under the Catholic Monarchs (prior Pedro Mesa); the niches over the
central arches got their statues in the 16th century. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 1366085092 (waterway=ditch, layer 2, «Acequia del Acueducto de Segovia»): the axis of the
  channel. The axis bends at Plaza de Día Sanz (s = 605.9 m, 52°) and runs north-north-west across the Plaza del
  Azoguejo to the Postigo del Consuelo, then along a low wall to s = 914 m, where the channel goes into the ground.
- Every pier from s = 243 m to the Postigo is placed by its shadow on the PNOA orthophoto straightened along the axis
  (±0.3 m): bays of 4.7–6.4 m up to s = 350, 6.0 m from there on. The first ones (210–243 m, under trees) are spaced
  by the photographs. That gives 69 single arches before Día Sanz (75 are usually quoted, counting them another way),
  the 44 double arcades, and 4 low single arches in the wall inside the city.
- Top of the channel: IGN surface model mdsn_e025 + MDT along the axis (±0.5 m): 1017 m at the start, 1013 m where the
  arches begin, 1011 m at Día Sanz, 1010 m at the Azoguejo (28 m over the square), 1009 m at the end.
- Near-frontal photograph «Aqueduct Segovia statue.jpg», scaled by the 6.0 m bay: under the top, attic of rubble 1.35 m,
  cornice, upper arches 4.3 m wide, string course at 8.55 m, lower arches 4.0 m, imposts at 11.6 m and the cornices of
  the piers at 16.2, 20.4 and 24.2 m; piers 1.95 × 2.65 m at the top and 2.4 × 3 m at the foot; panel of the
  inscription 18 m long and 1.6 m high; niche 0.9 × 1.9 m in the central pier.
- PNOA: the tiled water house (desarenador) over the channel at s = 137–146 m.
- Illustrative: which of the single arches are the slightly pointed ones of the 15th century, and every single stone.

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the ground of the Plaza del Azoguejo (982.0 m) under the central pier with
the niche (the origin, on the axis); +Z faces west-south-west (238°, the face with the Virgin towards the Mesón de
Cándido), +X runs along the Azoguejo arcade towards Día Sanz (148°).

    python model_sources/Q244947_acueducto_de_segovia.py   -> models/Q244947/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, lathe, fbm, write_glb  # noqa: E402
from osm import Frame  # noqa: E402

rng = np.random.default_rng(98)

GRANITE = np.array((0.755, 0.735, 0.70))      # weathered granite
DARKG = np.array((0.60, 0.58, 0.55))        # cornices and slabs, blackened by lichen
JOINT = 0.62                                # how dark the open joints of the voussoirs are
RUBBLE = np.array((0.735, 0.685, 0.615))        # the rubble attic and the low walls, warmer
PANEL = np.array((0.80, 0.78, 0.74))         # the inscription panel and the niches
CHANNEL = np.array((0.34, 0.32, 0.29))       # the floor of the specus
WHITE = np.array((0.90, 0.88, 0.83))         # the resin replica of the Virgin
TILE, DOOR = np.array((0.60, 0.44, 0.36)), np.array((0.25, 0.19, 0.14))

# OSM way 1366085092, south-east -> north-west
NODES = [(40.9444307, -4.1104147), (40.9454186, -4.111396), (40.9454647, -4.1114746), (40.9457961, -4.1120673),
         (40.9462723, -4.113529), (40.9464721, -4.1166551), (40.9479988, -4.1179118), (40.9485251, -4.1183079),
         (40.9485373, -4.1183181), (40.9488486, -4.1185871), (40.9487071, -4.1190656), (40.9487319, -4.1190911)]

# lowest ground (MDT05, m over 1000, across ±2.5 m of the axis) every 4 m of the axis from its south-east end
GROUND = [16.4, 16.1, 16.0, 16.0, 16.0, 15.8, 15.2, 15.1, 15.0, 15.0, 14.6, 14.1, 14.2, 14.0, 14.0, 13.5, 13.2, 13.1,
          13.0, 13.0, 12.9, 12.5, 12.2, 12.2, 12.0, 11.9, 11.5, 11.3, 11.2, 11.1, 10.8, 10.5, 10.4, 10.3, 10.0, 9.8,
          9.8, 9.8, 9.8, 9.5, 9.2, 9.2, 9.0, 8.9, 8.8, 8.6, 8.1, 7.6, 7.3, 7.3, 7.3, 7.0, 6.9, 7.0, 7.0, 6.9, 6.8, 6.6,
          6.4, 6.2, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 5.7, 5.1, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
          5.0, 5.0, 4.9, 5.0, 4.9, 4.9, 4.7, 4.6, 4.7, 4.6, 4.3, 4.4, 4.8, 5.0, 5.0, 5.0, 5.1, 5.4, 5.5, 5.6, 5.7, 5.7,
          5.3, 5.1, 5.1, 5.1, 5.2, 5.1, 5.0, 4.9, 4.5, 4.2, 4.0, 4.0, 4.0, 3.8, 3.3, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.8,
          2.4, 2.1, 2.0, 2.0, 2.0, 1.9, 1.2, 1.0, 1.0, 1.0, 1.0, 0.9, 0.6, 0.4, 0.3, 0.1, 0.0, 0.0, -0.1, -0.4, -0.8,
          -0.9, -1.0, -1.0, -1.0, -1.0, -1.1, -1.1, -1.3, -1.9, -2.4, -2.9, -3.1, -3.5, -4.1, -4.6, -5.0, -5.3, -5.7,
          -6.1, -6.5, -6.8, -7.3, -7.9, -8.5, -9.1, -9.5, -10.0, -10.3, -10.8, -11.3, -11.8, -12.1, -12.5, -13.0, -13.6,
          -14.2, -14.7, -15.2, -15.7, -16.0, -16.0, -16.0, -16.2, -16.6, -16.9, -17.0, -17.0, -17.0, -17.3, -17.6,
          -17.9, -18.0, -18.0, -18.0, -18.0, -18.0, -18.0, -18.0, -17.8, -17.1, -16.0, -15.1, -14.4, -13.7, -13.1,
          -12.5, -11.6, -11.0, -10.4, -9.8, -9.1, -8.1, -5.0, 0.3, 3.0, 4.3, 4.6, 4.6, 4.8, 4.3, 4.1, 4.0, 4.2, 4.6,
          4.8, 5.2, 5.6, 5.3, 5.4, 5.6, 5.4, 5.5, 5.9, 5.4, 5.0, 5.0]

# top of the parapets: s -> m a.s.l. (IGN surface model)
TOP = [(0, 1017.0), (45, 1016.6), (100, 1015.3), (150, 1014.2), (210, 1013.2), (300, 1012.6), (435, 1011.6), (606, 1011.0),
       (735, 1010.6), (798, 1010.1), (865, 1009.6), (914, 1009.0)]

# The piers (s, m), from their shadows on the orthophoto
S_ARCH0, S_BEND, S_WALL2 = 210.0, 605.9, 873.6
SINGLE = [210.0, 213.7, 217.5, 221.4, 225.4, 229.5, 233.8, 238.2, 242.8, 247.6, 252.8, 258.4, 264.0, 269.6, 274.9, 280.4, 286.0, 291.7,
          297.4, 303.1, 309.2, 315.2, 321.2, 327.4, 333.8, 340.1, 346.2, 352.2, 358.0, 364.0, 370.1, 376.1] \
    + [376.1 + 6.0 * k for k in range(1, 11)] \
    + [442.1, 448.1, 454.0, 460.0, 466.0, 471.9, 477.9, 483.9, 489.9, 495.9, 501.8, 507.8, 513.8, 519.8, 525.8, 531.9, 537.9,
       543.9, 549.9, 555.7, 561.7, 567.6, 573.6, 579.6, 585.6, 591.7, 597.7, S_BEND]
DOUBLE = [S_BEND, 613.2, 619.2, 625.2, 631.1, 637.1, 643.0, 649.0, 655.0, 660.8, 666.6, 672.5, 678.4, 684.3, 690.1, 696.0, 701.9,
          707.9, 713.8, 719.8, 725.8, 731.7, 737.7, 743.7, 749.7, 755.7, 761.7, 767.7, 773.7, 779.6, 785.6, 791.7, 797.9, 803.7,
          809.6, 815.6, 821.6, 827.7, 833.8, 839.9, 846.0, 852.1, 858.3, 864.6, 870.9]
LAST = [895.0, 899.2, 903.4, 907.6, 911.8]
S_END = 914.4
S_ORIGIN = 797.9                             # the pier with the niches
POINTED = range(3, 39)                       # 36 slightly pointed arches of the 15th century

# ── The axis ─────────────────────────────────────────────────────────────────
F0 = Frame(*NODES[0])
EN = [np.array(F0.en(*p)) for p in NODES]
CUM = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(EN[:-1], EN[1:])])])
VERT_S = list(CUM)


def at_s(s):
    i = int(np.clip(np.searchsorted(CUM, s) - 1, 0, len(EN) - 2))
    a, b = EN[i], EN[i + 1]
    return a + (b - a) * (s - CUM[i]) / (CUM[i + 1] - CUM[i])


def _bearing(i):
    d = EN[i + 1] - EN[i]
    return math.degrees(math.atan2(d[0], d[1])) % 360


SEG_AZO = 5                                   # the Día Sanz – Azoguejo segment
HEADING = round((_bearing(SEG_AZO) - 90) % 360, 2)
LAT0, LON0 = F0.latlon(*at_s(S_ORIGIN))
FR = Frame(LAT0, LON0, HEADING)


def mxz(s):
    """Model (x, z) of the axis at s."""
    return np.array(FR.xz(*FR.en(*F0.latlon(*at_s(s)))))


def gnd(s):
    return float(np.interp(s, np.arange(len(GROUND)) * 4.0, GROUND)) + 1000.0


E_ORIGIN = gnd(S_ORIGIN)                      # y = 0


def gy(s, half=0.0):
    """Lowest ground (model y) over [s - half, s + half]."""
    return min(gnd(t) for t in np.linspace(s - half, s + half, 5)) - E_ORIGIN


def top(s):
    return float(np.interp(s, [a for a, _ in TOP], [b for _, b in TOP])) - E_ORIGIN


# ── Building by faces ────────────────────────────────────────────────────────
ASH, VOU, RUB, ST = "sillares", "dovelas", "mamposteria", "stone"      # rough ashlar, voussoirs, rubble, the rest
D = {}


def add(mat, P, col, n):
    """A flat convex polygon facing n; col: one colour or one per point."""
    V, F, C = D.setdefault(mat, ([], [], []))
    P = np.asarray(P, float)
    k = np.cross(P[1] - P[0], P[-1] - P[0])
    if np.dot(k, n) < 0:
        P = P[::-1]
        col = col[::-1] if np.ndim(col) == 2 else col
    o = len(V)
    V.extend(map(tuple, P))
    C.extend(map(tuple, col) if np.ndim(col) == 2 else [tuple(col)] * len(P))
    F.extend((o, o + i, o + i + 1) for i in range(1, len(P) - 1))


def var(c, k=0.05):
    return np.asarray(c) * (1 + rng.normal(0, k))


class Line:
    """The chords through the stations, with mitred corners: a point is (station or fraction of a bay, y, z across)."""
    def __init__(self, ss):
        self.s = list(ss)
        self.p = [mxz(s) for s in ss]
        d = [(b - a) / np.linalg.norm(b - a) for a, b in zip(self.p[:-1], self.p[1:])]
        self.d = d
        self.m = []
        for i in range(len(ss)):
            a, b = d[max(i - 1, 0)], d[min(i, len(d) - 1)]
            na, nb = np.array((-a[1], a[0])), np.array((-b[1], b[0]))
            t = na + nb
            self.m.append(t / max(1e-6, 1 + float(na @ nb)))
        self.L = [float(np.linalg.norm(b - a)) for a, b in zip(self.p[:-1], self.p[1:])]

    def P(self, i, x, y, z):
        """Bay i, x metres from its first station (stretched to the mitres)."""
        t = x / self.L[i]
        q = (self.p[i] + self.m[i] * z) * (1 - t) + (self.p[i + 1] + self.m[i + 1] * z) * t
        return (q[0], y, q[1])

    def N(self, i, sd):
        d = self.d[i]
        return (-d[1] * sd, 0.0, d[0] * sd)

    def ring(self, i, hw, hd):
        """The plan of a pier at station i: across the bend it has six corners."""
        a = self.d[max(i - 1, 0)]; b = self.d[min(i, len(self.d) - 1)]
        p, m = self.p[i], self.m[i]
        if float(a @ b) > 0.99:
            d = (a + b) / np.linalg.norm(a + b); n = np.array((-d[1], d[0]))
            return [p - d * hw + n * hd, p + d * hw + n * hd, p + d * hw - n * hd, p - d * hw - n * hd]
        return [p - a * hw + m * hd, p + m * hd, p + b * hw + m * hd, p + b * hw - m * hd, p - m * hd, p - a * hw - m * hd]


def loft(line, i, levels, mat=ASH):
    """A pier as a stack of plans: levels = [(y, half width, half depth, colour)…] from the bottom."""
    for (y0, w0, d0, c), (y1, w1, d1, _) in zip(levels[:-1], levels[1:]):
        A, B_ = line.ring(i, w0, d0), line.ring(i, w1, d1)
        ctr = np.mean(A, 0)
        for k in range(len(A)):
            l = (k + 1) % len(A)
            q = [(A[k][0], y0, A[k][1]), (A[l][0], y0, A[l][1]), (B_[l][0], y1, B_[l][1]), (B_[k][0], y1, B_[k][1])]
            e = A[l] - A[k]; n = np.array((e[1], -e[0])); n = n if n @ ((A[k] + A[l]) / 2 - ctr) > 0 else -n
            n = n / np.linalg.norm(n)
            # a ledge or the underside of a cornice looks up or down
            up = (np.hypot(*(A[k] - ctr)) - np.hypot(*(B_[k] - ctr))) / max(y1 - y0, 1e-3)
            add(mat, q, c, (n[0], up, n[1]))


def moulding(y, w, d, w2, d2, h=0.42, out=0.17):
    """Levels of a cornice whose top is at y: a slanting underside, a fascia and the ledge back to the pier above."""
    c = var(DARKG, 0.07)
    return [(y - h, w2, d2, c), (y - h * 0.55, w2 + out * 0.7, d2 + out * 0.7, c), (y - h * 0.3, w2 + out, d2 + out, c),
            (y - 0.03, w2 + out, d2 + out, c * 1.12), (y, w, d, var(GRANITE))]


def pier(line, i, yb, yt, w, d, cuts, dw=0.08, dd=0.09):
    """From yb to the springing yt, with cornices at yt and at the heights in cuts, stepping out below each one."""
    ys = [yt] + [y for y in cuts if yb + 0.8 < y < yt - 1.5]
    lv = [(yb, w + dw * (len(ys) - 1), d + dd * (len(ys) - 1), var(GRANITE))]
    for k in range(len(ys) - 1, -1, -1):
        below, above = k, max(k - 1, 0)
        lv += moulding(ys[k], w + dw * above, d + dd * above, w + dw * below, d + dd * below)
    loft(line, i, lv)


# ── Arches ───────────────────────────────────────────────────────────────────
def arc(xa, xb, ys, rise, rt, n, pointed):
    """n + 1 points of the intrados and of the extrados, from (xa, ys) over the top to (xb, ys)."""
    xc, w = (xa + xb) / 2, (xb - xa) / 2
    a = np.linspace(math.pi, 0, n + 1)
    x, y = np.cos(a), np.sin(a)
    if pointed:                                                          # two arcs meeting at a blunt point
        y = y * 0.93 + 0.10 * (1 - np.abs(x)) ** 1.0
    I = np.stack([xc + w * x, ys + rise * y], 1)
    E = np.stack([xc + (w + rt) * x, ys + (rise + rt) * y], 1)
    return I, E


def arched(line, i, wa, wb, ys, rise, rt, n, yt0, yt1, hd, pointed=False):
    """One bay of wall over its arch: spandrels, ring of voussoirs and the vault. The top runs from yt0 to yt1."""
    L = line.L[i]
    I, E = arc(wa, L - wb, ys, rise, rt, n, pointed)
    E[:, 0] = E[:, 0].clip(0.0, L)
    tones = [var(GRANITE * np.array((1, 1 - 0.02 * t, 1 - 0.05 * t)), 0.09) for t in rng.random(n)]
    m = n // 2
    for sd in (1, -1):
        N = line.N(i, sd)
        z, zs = sd * hd, sd * (hd - 0.07)
        S = lambda x, y: line.P(i, x, y, zs)                             # noqa: E731
        cl, cr = S(0, yt0), S(L, yt1)
        c = var(GRANITE, 0.03)
        fan = [S(0, ys)] + [S(*e) for e in E[:m + 1]]
        for a, b in zip(fan[:-1], fan[1:]):
            if np.linalg.norm(np.subtract(a, b)) > 0.02:
                add(ASH, [cl, a, b], c, N)
        fan = [S(*e) for e in E[m:]] + [S(L, ys)]
        for a, b in zip(fan[:-1], fan[1:]):
            if np.linalg.norm(np.subtract(a, b)) > 0.02:
                add(ASH, [cr, a, b], c, N)
        add(ASH, [cl, S(*E[m]), cr], c, N)
        zb = sd * (hd - 0.035)
        for k in range(n):                                               # each voussoir stands out of its dark joints
            t = tones[k]
            g = 0.055
            q = [I[k] + (I[k + 1] - I[k]) * g, I[k + 1] + (I[k] - I[k + 1]) * g,
                 E[k + 1] + (E[k] - E[k + 1]) * g, E[k] + (E[k + 1] - E[k]) * g]
            o = E[k:k + 2].mean(0) - I[k:k + 2].mean(0)
            o = o / np.linalg.norm(o) * rng.uniform(-0.05, 0.02)
            add(VOU, [line.P(i, *(e + (o if m_ > 1 else 0)), z) for m_, e in enumerate(q)], t, N)
            add(VOU, [line.P(i, *I[k], zb), line.P(i, *I[k + 1], zb), line.P(i, *E[k + 1], zb), line.P(i, *E[k], zb)], t * JOINT, N)
    d = line.d[i]
    for k in range(n):
        a, b = I[k], I[k + 1]
        nx, ny = (a[1] - b[1]), (b[0] - a[0])                            # towards the opening: down
        nx, ny = -nx, -ny
        add(VOU, [line.P(i, *a, hd), line.P(i, *b, hd), line.P(i, *b, -hd), line.P(i, *a, -hd)], tones[k] * (0.8 + 0.12 * (k % 2)),
            (d[0] * nx, ny, d[1] * nx))


def strip(line, i, ya, yb, z0, z1, mat, c, n):
    """A quad along the whole bay i between (ya[0..1], z0) and (yb[0..1], z1)."""
    L = line.L[i]
    add(mat, [line.P(i, 0, ya[0], z0), line.P(i, L, ya[1], z0), line.P(i, L, yb[1], z1), line.P(i, 0, yb[0], z1)], c, n)


def attic(line, i, h, hd, slab=1.25, cornice=True):
    """Rubble parapets with the open channel between them, a cornice under them and a course of rough slabs on top."""
    t0, t1 = top(line.s[i]) - 0.12, top(line.s[i + 1]) - 0.12
    L = line.L[i]
    for sd in (1, -1):
        N = line.N(i, sd)
        c = var(RUBBLE, 0.008)
        strip(line, i, (t0 - h, t1 - h), (t0, t1), sd * (hd - 0.08), sd * (hd - 0.08), RUB, c, N)
        strip(line, i, (t0 - 0.5, t1 - 0.5), (t0, t1), sd * 0.24, sd * 0.24, ST, CHANNEL, tuple(-k for k in N))
        if cornice:
            g = var(DARKG, 0.05)
            a, b = (t0 - h - 0.42, t1 - h - 0.42), (t0 - h - 0.26, t1 - h - 0.26)
            e = (t0 - h, t1 - h)
            strip(line, i, a, b, sd * (hd - 0.05), sd * (hd + 0.13), ASH, g, (N[0], -1, N[2]))
            strip(line, i, b, e, sd * (hd + 0.13), sd * (hd + 0.13), ASH, g * 1.15, N)
            strip(line, i, e, e, sd * (hd + 0.13), sd * (hd - 0.08), ST, g * 1.2, (0, 1, 0))
        n = max(1, round(L / slab))
        x = np.linspace(0, L, n + 1); x[1:-1] += rng.uniform(-0.25, 0.25, n - 1) * L / n
        py = None
        for k in range(n):
            f = (x[k] + x[k + 1]) / 2 / L
            y = t0 * (1 - f) + t1 * f + 0.12 + rng.uniform(-0.08, 0.13)
            g = var(DARKG * 1.08, 0.12)
            zo, zi = sd * (hd + rng.uniform(-0.03, 0.12)), sd * 0.24
            yb = t0 * (1 - f) + t1 * f - 0.06
            A = [line.P(i, x[k], y, zo), line.P(i, x[k + 1], y, zo), line.P(i, x[k + 1], y, zi), line.P(i, x[k], y, zi)]
            add(ST, A, g * 1.12, (0, 1, 0))
            add(ST, [line.P(i, x[k], yb, zo), line.P(i, x[k + 1], yb, zo), A[1], A[0]], g, N)
            if py is not None and abs(py - y) > 0.05:                    # the step between two slabs
                add(ST, [line.P(i, x[k], py, zo), line.P(i, x[k], py, zi), line.P(i, x[k], y, zi), line.P(i, x[k], y, zo)],
                    g * 0.8, (line.d[i][0] * np.sign(py - y), 0, line.d[i][1] * np.sign(py - y)))
            py = y
    strip(line, i, (t0 - 0.45, t1 - 0.45), (t0 - 0.45, t1 - 0.45), 0.24, -0.24, ST, CHANNEL, (0, 1, 0))


def low_wall(line, i, hd):
    """The solid rubble wall that carries the channel where it runs low."""
    a, b = line.s[i], line.s[i + 1]
    yb = min(gy(a), gy(b), gy((a + b) / 2)) - 2.5
    t0, t1 = top(a), top(b)
    attic(line, i, min(1.0, t0 - yb), hd, slab=2.0, cornice=False)
    for sd in (1, -1):
        strip(line, i, (yb, yb), (t0 - 1.1, t1 - 1.1), sd * (hd - 0.08), sd * (hd - 0.08), RUB, var(RUBBLE, 0.008), line.N(i, sd))


def end_cap(line, i, sgn, hd, yb, yt):
    """Closes the wall at a station (sgn: which way along the axis it looks)."""
    k = min(i, len(line.L) - 1); x = 0 if i == k else line.L[k]
    d = line.d[k] * sgn
    add(RUB, [line.P(k, x, yb, hd), line.P(k, x, yb, -hd), line.P(k, x, yt, -hd), line.P(k, x, yt, hd)], RUBBLE, (d[0], 0, d[1]))


# ── The parts ────────────────────────────────────────────────────────────────
def smooth(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def single_stretch():
    walls = sorted(set(list(np.linspace(0, S_ARCH0, 22)) + [v for v in VERT_S if 0 < v < S_ARCH0]))
    line = Line(walls + SINGLE[1:] + DOUBLE[1:2])
    w0 = len(walls) - 1
    for i in range(w0):
        low_wall(line, i, 0.95)
    end_cap(line, 0, -1, 0.87, gy(0) - 2.5, top(0))
    spring = {}
    n1 = len(SINGLE) - 1
    HD = 1.15
    for k in range(n1):
        i = w0 + k
        s = SINGLE[k]
        L = line.L[i]
        h = 2.3 - 0.95 * smooth(300, 470, s)                             # the attic is taller where the arches are low
        hw = (0.72 + 0.23 * smooth(225, 300, s), 0.72 + 0.23 * smooth(225, 300, SINGLE[k + 1]))
        if k == n1 - 1:
            hw = (hw[0], 1.55)
        if k == 0:
            hw = (0.55, hw[1])
        w = L - sum(hw)
        rt = 0.62
        t0, t1 = top(s), top(SINGLE[k + 1])
        y0, y1 = t0 - 0.12 - h - 0.42, t1 - 0.12 - h - 0.42
        rise = w / 2 * 0.92
        ys = min(y0, y1) - 0.08 - rt - rise
        arched(line, i, hw[0], hw[1], ys, rise, rt, 9 if w < 3.4 else 13, y0, y1, HD, pointed=k in POINTED)
        attic(line, i, h, HD)
        for q in (k, k + 1):
            spring[q] = max(spring.get(q, -99), ys)
    for k in range(n1):
        i = w0 + k
        s = SINGLE[k]
        yb = gy(s, 1.5) - 3.0
        hw = 0.72 + 0.23 * smooth(225, 300, s)
        if s < 300:                                                      # low piers on big footing blocks, without imposts
            g = gy(s, 1.0) + 0.55
            y = spring[k]
            loft(line, i, [(yb, hw + 0.22, HD + 0.25, var(GRANITE)), (max(min(g, y - 0.3), yb + 0.1), hw + 0.2, HD + 0.22, var(GRANITE)),
                           (max(min(g, y - 0.3), yb + 0.1) + 0.05, hw, HD, var(GRANITE)), (y, hw, HD, GRANITE)])
        else:
            pier(line, i, yb, spring[k], hw, HD, [spring[k] - 4.3])
    # the corner pier at Día Sanz carries both stretches
    i = w0 + n1
    pier(line, i, gy(S_BEND, 2) - 3.0, spring[n1], 1.55, HD, [spring[n1] - 4.3])


def double_stretch():
    line = Line([SINGLE[-2]] + DOUBLE + [S_WALL2 + 3.0])
    n = len(DOUBLE) - 1
    lo, up = {}, {}
    HU, HL = 1.1, 1.3
    for k in range(n):
        i = k + 1
        s0, s1 = DOUBLE[k], DOUBLE[k + 1]
        t0, t1 = top(s0), top(s1)
        L = line.L[i]
        a = 1.55 if k == 0 else 0.85
        # upper tier
        h = 1.35
        y0, y1 = t0 - 0.12 - h - 0.42, t1 - 0.12 - h - 0.42
        w = L - a - 0.85
        ys = min(y0, y1) - 0.06 - 0.6 - w / 2 * 0.9
        arched(line, i, a, 0.85, ys, w / 2 * 0.9, 0.6, 15, y0, y1, HU)
        attic(line, i, h, HU)
        up[k] = max(up.get(k, -99), ys); up[k + 1] = max(up.get(k + 1, -99), ys)
        # string course between the tiers
        c = var(DARKG, 0.05)
        q0, q1 = t0 - 8.55, t1 - 8.55
        for sd in (1, -1):
            N = line.N(i, sd)
            strip(line, i, (q0 - 0.4, q1 - 0.4), (q0 - 0.2, q1 - 0.2), sd * (HL - 0.05), sd * (HL + 0.14), ASH, c, (N[0], -1, N[2]))
            strip(line, i, (q0 - 0.2, q1 - 0.2), (q0, q1), sd * (HL + 0.14), sd * (HL + 0.14), ASH, c * 1.15, N)
        strip(line, i, (q0, q1), (q0, q1), HL + 0.14, -HL - 0.14, ST, c * 1.25, (0, 1, 0))
        # lower tier
        if k == n - 1:                                                   # over the rock of the Postigo there is no lower arch
            for sd in (1, -1):
                strip(line, i, (q0 - 7, q1 - 4), (q0 - 0.4, q1 - 0.4), sd * (HL - 0.05), sd * (HL - 0.05), ASH, GRANITE, line.N(i, sd))
            continue
        b = 1.55 if k == 0 else 1.0
        w = L - b - 1.0
        ys = min(q0, q1) - 0.4 - 0.05 - 0.65 - w / 2 * 0.9
        arched(line, i, b, 1.0, ys, w / 2 * 0.9, 0.65, 13, q0 - 0.4, q1 - 0.4, HL)
        lo[k] = max(lo.get(k, -99), ys); lo[k + 1] = max(lo.get(k + 1, -99), ys)
    for k in range(1, n + 1):
        s = DOUBLE[k]
        t = top(s)
        if k != NICHE_K:
            loft(line, k + 1, [(t - 8.56, 0.97, HU + 0.1, var(DARKG)), (t - 8.2, 0.95, HU + 0.1, var(DARKG)), (t - 8.12, 0.85, HU, var(GRANITE))]
                 + moulding(up[k], 0.85, HU, 0.85, HU, h=0.4, out=0.13))
        if k in lo:
            pier(line, k + 1, gy(s, 1.5) - 3.0, lo[k], 0.98, 1.32, [t - 16.2, t - 20.4, t - 24.2])
    niches(line, up[NICHE_K])


NICHE_K = DOUBLE.index(S_ORIGIN)


def niches(line, ys):
    """The panel that carried the bronze inscription and the central pier with a niche on each face."""
    i = NICHE_K + 1
    p, d = line.p[i], line.d[i]
    n = np.array((-d[1], d[0]))

    def bx(mat, x0, x1, y0, y1, z0, z1, c, faces="xXzZY"):
        P = lambda x, y, z: (p[0] + d[0] * x + n[0] * z, y, p[1] + d[1] * x + n[1] * z)      # noqa: E731
        X, Z = (d[0], 0, d[1]), (n[0], 0, n[1])
        neg = lambda v: tuple(-k for k in v)                             # noqa: E731
        F = {"X": ([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], X), "x": ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], neg(X)),
             "Z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], Z), "z": ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], neg(Z)),
             "Y": ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0)), "y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0))}
        for f in faces:
            add(mat, [P(*q) for q in F[f][0]], c, F[f][1])

    t = top(S_ORIGIN)
    yb = t - 8.56
    y0 = yb + 1.72
    bx(ASH, -9.0, 9.0, yb, y0 - 0.2, -1.34, 1.34, PANEL, "xXzZ")
    bx(ASH, -9.12, 9.12, y0 - 0.22, y0, -1.46, 1.46, var(DARKG) * 1.1, "xXzZYy")
    top_ = ys - 0.4
    HD, back = 1.22, 0.62
    for sd in (-1, 1):
        z = sorted((sd * back, sd * HD))
        f = "Z" if sd > 0 else "z"
        bx(ST, -0.46, 0.46, y0, y0 + 1.95, *sorted((sd * (back - 0.1), sd * back)), PANEL * 0.75, f)      # back of the niche
        bx(ASH, -1.0, -0.46, y0, top_, *z, PANEL, "xX" + f)
        bx(ASH, 0.46, 1.0, y0, top_, *z, PANEL, "xX" + f)
        bx(ASH, -0.46, 0.46, y0 + 1.95, top_, *z, PANEL * 1.04, "y" + f)
    bx(ASH, -1.0, 1.0, y0, top_, -back, back, PANEL, "xX")
    loft(line, i, moulding(ys, 1.0, HD, 1.0, HD, h=0.4, out=0.13))
    # the Virgin looks west-south-west (+Z of the model)
    sd = 1 if n[1] > 0 else -1
    for m in virgin():
        m.S(1.18)
        v = m.v * (1, 1, sd) + (0, y0 + 0.12, sd * (back + 0.26))
        q = np.stack([p[0] + d[0] * v[:, 0] + n[0] * v[:, 2], v[:, 1], p[1] + d[1] * v[:, 0] + n[1] * v[:, 2]], 1)
        V, F, C = D.setdefault(ST, ([], [], []))
        o = len(V)
        V.extend(map(tuple, q)); C.extend(map(tuple, m.c)); F.extend(tuple(int(a) + o for a in f) for f in m.f)
    bx(ST, -0.44, 0.44, y0, y0 + 0.14, *sorted((sd * back, sd * (HD - 0.05))), PANEL, "Y" + ("Z" if sd > 0 else "z"))


def virgin():
    """The Virgin with the Child (the resin replica of 2019), facing local +z."""
    robe = lathe([(0.0, 0.0), (0.34, 0.0), (0.33, 0.25), (0.27, 0.7), (0.2, 0.98), (0.14, 1.05), (0.0, 1.06)], WHITE, 10)
    head = lathe([(0.0, 0.0), (0.09, 0.03), (0.11, 0.13), (0.08, 0.22), (0.0, 0.25)], WHITE, 8).T(0, 1.04, 0)
    crown = lathe([(0.0, 0.0), (0.1, 0.0), (0.12, 0.08), (0.0, 0.1)], WHITE * 0.95, 8).T(0, 1.26, 0)
    child = lathe([(0.0, 0.0), (0.1, 0.0), (0.1, 0.25), (0.06, 0.32), (0.0, 0.34)], WHITE, 8).T(0.12, 0.62, 0.2)
    return [robe, head, crown, child]


def end_stretch():
    """Inside the walls: a low rubble wall, four small arches and the end of the channel."""
    ss = [DOUBLE[-1], S_WALL2, 880.0, 887.5] + LAST + [S_END]
    line = Line(ss)
    HD = 1.1
    for i in range(len(ss) - 1):
        a, b = ss[i], ss[i + 1]
        if a in LAST[:-1]:
            t0, t1 = top(a) - 0.12 - 1.1, top(b) - 0.12 - 1.1
            w = line.L[i] - 1.4
            ys = min(t0, t1) - 0.1 - 0.5 - w / 2 * 0.92
            arched(line, i, 0.7, 0.7, ys, w / 2 * 0.92, 0.5, 9, t0, t1, HD)
            attic(line, i, 1.1, HD, slab=2.0, cornice=False)
            for q in (i, i + 1):
                loft(line, q, [(gy(ss[q], 1) - 3.0, 0.7, HD - 0.02, var(GRANITE)), (ys, 0.7, HD - 0.02, GRANITE)])
        else:
            low_wall(line, i, HD)
    end_cap(line, len(ss) - 1, 1, HD - 0.08, gy(S_END) - 2.5, top(S_END))
    end_cap(line, 0, -1, HD - 0.08, gy(DOUBLE[-1]) - 3, top(DOUBLE[-1]) - 0.2)


def water_house(s0=137.2, s1=145.9, hz=3.7):
    """The water house (desarenador) over the channel: rubble walls and a tiled gable roof along the axis."""
    line = Line([s0, s1])
    L = line.L[0]
    yb = min(gy(s0), gy(s1)) - 2.5
    ye, yr = top(141) + 1.7, top(141) + 3.7
    c = var(RUBBLE)
    for sd in (1, -1):
        N = line.N(0, sd)
        strip(line, 0, (yb, yb), (ye, ye), sd * hz, sd * hz, RUB, c, N)
        P = lambda x, y, z: line.P(0, x, y, z)                           # noqa: E731
        e, k = 0.4, (yr - ye) / hz
        add(ST, [P(-0.3, ye - e * k, sd * (hz + e)), P(L + 0.3, ye - e * k, sd * (hz + e)), P(L + 0.3, yr, 0), P(-0.3, yr, 0)], TILE, (N[0], 1.5, N[2]))
        d = line.d[0] * sd
        x = L if sd > 0 else 0
        add(RUB, [P(x, yb, hz), P(x, yb, -hz), P(x, ye, -hz), P(x, yr - 0.03, 0), P(x, ye, hz)], c, (d[0], 0, d[1]))
        g = gy(141)
        x0, x1 = (3.6, 4.8) if sd > 0 else (3.9, 4.6)
        y0, y1 = (g - 0.3, g + 2.3) if sd > 0 else (g + 2.4, g + 3.3)
        z = sd * (hz + 0.04)
        add(ST, [P(x0, y0, z), P(x1, y0, z), P(x1, y1, z), P(x0, y1, z)], DOOR, N)


def build():
    D.clear()
    parts = []
    for name, fn in (("single_arches", single_stretch), ("double_arcade", double_stretch), ("city_end", end_stretch), ("water_house", water_house)):
        D.clear()
        fn()
        for mat, (V, F, C) in D.items():
            m = Mesh(V, F, np.array(C))
            if mat != ST:
                m.c = m.c * (0.93 + 0.14 * fbm(m.v, 0.1, 7, 2))[:, None]
            m.c = np.clip(m.c, 0, 1)
            parts.append((f"{name}_{mat}", m, {"material": mat}))
    return parts


def footprint(buf=2.6, step=3.0):
    """The ground the model stands on: the axis widened by buf on both sides, in model x/z."""
    ss = np.append(np.arange(0.0, S_END, step), S_END)
    line = Line(ss)
    ring = [p + m * buf for p, m in zip(line.p, line.m)] + [p - m * buf for p, m in zip(line.p, line.m)][::-1]
    return [[round(float(x), 1), round(float(z), 1)] for x, z in ring]


def main():
    out = ROOT / "models" / "Q244947"
    parts = build()
    tris, size = write_glb(out / "model.glb", parts, roughness=0.92, materials={k: {"roughness": 0.92} for k in (ASH, VOU, RUB)})
    meta = out / "meta.json"
    mj = json.loads(meta.read_text("utf-8"))
    mj["triangles"], mj["footprint"] = int(tris), footprint()
    meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB; origin {LAT0:.7f}, {LON0:.7f} heading {HEADING} ground {E_ORIGIN:.1f}")
    print("arches:", len(SINGLE) - 1, "+", len(DOUBLE) - 1, "double +", len(LAST) - 1)
    for name, m, _ in parts:
        print(f"  {name}: {m.tris} tris, y {m.v[:, 1].min():.1f}..{m.v[:, 1].max():.1f}")


if __name__ == "__main__":
    main()
