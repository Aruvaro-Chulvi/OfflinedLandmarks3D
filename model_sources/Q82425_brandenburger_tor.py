"""
Brandenburger Tor / Brandenburg Gate (Q82425), Berlin — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Carl Gotthard Langhans (1732–1808), 1788–1791; Quadriga by Johann Gottfried Schadow (1764–1850),
1793; side colonnades by Heinrich Strack (1805–1880), 1868; gatehouses rebuilt after 1945. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 7288267 / way 518071791 and their building:parts (traced from aerial imagery, ±0.5 m):
  gate 33.9 × 12.9 m (cornice), long axis at 173.5°, so the east façade (Pariser Platz, where the Quadriga
  looks) faces 83.5°; the twelve columns at z ≈ ±4.3; transverse walls 1.85 m thick and 6.4 m long; the end
  walls reach x ±17; entablature to 16 m, cornice crown 16.8 m (copper-covered), side attics 16.8–19.7 m and
  6.4 m deep, central attic 16.8–20 m and the full depth; Strack's colonnades (x 17–33, z ±5.5) and the two
  gatehouses (x 20–31, z 5.6–23.3, towards Pariser Platz) with every column position (Ø 0.9 m); whole ensemble
  65.8 m wide (Wikipedia: 62.5–65.5 m).
- de.wikipedia «Brandenburger Tor» (section Abmessungen): building 20.3 m high, about 26 m to the top of the
  Quadriga, 11 m deep; two rows of six fluted Doric columns with bases, 13.5 m high, 1.73 m at the foot; middle
  passage 18 Fuß (5.65 m), side passages 12 Fuß 1 Zoll (3.80 m); 16 metopes (≈1 m², Centauromachy) on each
  side; the relief «Folgen der Tapferkeit» on the attic towards the city (east), its west counterpart never
  made; Quadriga horses 12 Fuß (3.77 m); Elbe sandstone (Cotta), plinths of Lusatian granite.
  (The brief said 15 m columns and 1.75 m; the published 13.5 m / 1.73 m and OSM's 13.5 m are used.)
- Column axes from the published widths: ±3.69, ±9.22, ±14.75 m (OSM agrees within 0.5 m).
- Estimated (±10–15 %): the order's subdivision (base, capital, architrave/frieze/cornice heights), the steps of
  the side attics, the gatehouse/colonnade heights (columns 8 m, cornice 10 m, ridge 12 m; OSM gives 10 and 12 m), the
  Quadriga's figure sizes. Sculpture (Quadriga, metopes, reliefs, medallions) is stylised.
- From photographs: the stoas and the gatehouses are small temples with a pediment and copper roofs; the attic climbs in
  steps on both fronts; the transverse walls are rendered, each face with a medallion, a relief and sunk panels.

Axes (docs/MODEL_SPEC.md): +Y up, the east façade (Pariser Platz) faces +Z, the gate runs along X (+X to the
north-north-west), origin on the ground in the middle of the central passage.

    python model_sources/Q82425_brandenburger_tor.py   -> models/Q82425/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, lathe, ring_area, fbm, sstep  # noqa: E402
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, deck, grow, limb, op, rect, save, up  # noqa: E402


def fluted_shaft(h, rb, rt, c, flutes=20, depth=0.045, rings=5, entasis=0.018):
    """A fluted shaft with entasis, standing on y = 0, no caps (a broken top gets its own cap)."""
    n = flutes * 2
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    k = np.where(np.arange(n) % 2 == 0, 1.0, 1.0 - depth)
    V, F = [], []
    for i in range(rings + 1):
        t = i / rings
        r = rb + (rt - rb) * t + entasis * rb * math.sin(math.pi * t)
        V += [(r * k[j] * math.cos(a[j]), h * t, r * k[j] * math.sin(a[j])) for j in range(n)]
    for i in range(rings):
        for j in range(n):
            jj = (j + 1) % n
            p, q = i * n + j, i * n + jj
            F += [(p, p + n, q + n), (p, q + n, q)]
    return Mesh(V, F, c)


QID = "Q82425"
C3 = lambda *c: np.array(c, float)                              # noqa: E731
SA, OC = C3(0.81, 0.76, 0.65), C3(0.70, 0.57, 0.41)             # Elbe sandstone: grey-beige, and its ochre stains
PL, RD = C3(0.90, 0.85, 0.74), C3(0.55, 0.48, 0.37)             # the cream render of the passages, the dark reliefs
CU, RC = C3(0.25, 0.52, 0.46), C3(0.46, 0.68, 0.61)             # the bronze of the Quadriga, the copper roofs
GR, SHADE = C3(0.56, 0.55, 0.53), C3(0.15, 0.15, 0.16)
R = np.random.default_rng(1791)
END, AZ, CZ = 16.95, 5.12, 4.3                                  # end walls, face of the architrave, axis of the columns
COL_X = (3.69, 9.22, 14.75)


def tone(k=0.03):
    x = R.random() ** 2
    return np.clip((SA * (1 - 0.45 * x) + OC * 0.45 * x) * (1 + R.normal(0, k)), 0, 1)


def doric_(x, z, r, y0, y1, flutes=20, rings=4):
    """Langhans' Doric column on its base; every drum has its own colour and the rain has streaked it with ochre."""
    h, cap_ = y1 - y0, 0.95 * r
    yb = 0.62 * r
    ms = [lathe([(1.34 * r, 0), (1.34 * r, 0.2 * r), (1.27 * r, 0.22 * r), (1.3 * r, 0.34 * r), (1.1 * r, 0.5 * r), (1.04 * r, yb)], (1, 1, 1), 20),
          fluted_shaft(h - cap_ - yb, r, r * 0.84, (1, 1, 1), flutes, 0.055, rings, 0.014).T(0, yb, 0),
          lathe([(r * 0.84, h - cap_ - 0.02), (r * 0.9, h - cap_ + 0.1 * r), (r * 0.9, h - cap_ + 0.22 * r), (r * 1.2, h - 0.42 * r), (r * 1.22, h - 0.36 * r)], (1, 1, 1), 20),
          box(2.5 * r, 0.36 * r, 2.5 * r, (1, 1, 1)).T(0, h - 0.36 * r, 0)]
    m = merge(ms)
    v = m.v
    q = np.floor(v[:, 1] / (2.1 * r)).astype(int)
    c = np.array([tone(0.03) for _ in range(q.max() + 1)])[q]
    s = sstep(0.5, 0.75, fbm(v + (x, 0, z), (1.6, 0.35, 1.6), 5, 3))[:, None] * 0.65
    m.c = np.clip(c * (1 - s) + OC * 1.02 * s, 0, 1) * (0.92 + 0.12 * fbm(v + (x, 3, z), 1.1, 9, 2))[:, None]
    A.mesh("arenisca", m.T(x, y0, z))


def tri(u, y0, y1, hw, d=0.1):
    """Triglyph with its regula and guttae."""
    for q in (-0.64, 0.0, 0.64):
        bx("arenisca", u + (q - 0.25) * hw, u + (q + 0.25) * hw, y0, y1 - 0.1, 0, d, SA * 1.02, "xXZ")
    bx("arenisca", u - hw, u + hw, y1 - 0.1, y1, 0, d + 0.02, SA * 1.03, "xXZy")
    rect("arenisca", u - hw, u + hw, y0, y1 - 0.1, SA * 0.6, 0.015)
    bx("arenisca", u - hw, u + hw, y0 - 0.26, y0 - 0.18, 0, 0.1, SA, "xXZy")


def entab(us, u0, u1, ys, hw, proj, carved=False, mut=True, ends=0.0, w=0.0):
    """One side of a Doric entablature: ys = architrave, frieze, cornice, top."""
    ya, yf, yk, yt = ys
    cut = np.linspace(u0, u1, max(2, int((u1 - u0) / 2.6)) + 1)
    for a, b in zip(cut, cut[1:]):
        rect("arenisca", a, b, ya, yf - 0.16, tone(0.025), w)
    bx("arenisca", u0, u1, yf - 0.16, yf, w, w + 0.09, SA * 1.04, "xXZyY")
    rect("arenisca", u0, u1, yf, yk, SA * 0.97, w)
    with_tri = sorted(us)
    for u in with_tri:
        with shift(w):
            tri(u, yf, yk, hw)
    if carved:
        for k, (a, b) in enumerate(zip(with_tri, with_tri[1:])):
            a, b = a + hw + 0.05, b - hw - 0.05
            m = (a + b) / 2
            if b - a > 0.7:                                     # Centaur and Lapith
                h, s = yk - yf - 0.12, 1 if k % 2 else -1
                P = lambda x, y: (m + s * x * h, yf + 0.05 + y * h)                 # noqa: E731
                L = [((-0.42, 0.42), (0.05, 0.45), 0.15, 0.13), ((-0.42, 0.4), (-0.5, 0.02), 0.07, 0.04), ((-0.3, 0.38), (-0.2, 0.02), 0.06, 0.04), ((0.02, 0.4), (0.14, 0.05), 0.06, 0.04),
                     ((0.03, 0.5), (0.08, 0.78), 0.12, 0.1), ((0.1, 0.92), (0.11, 0.93), 0.08, 0.08), ((0.08, 0.76), (0.3, 0.66), 0.05, 0.04), ((0.36, 0.45), (0.3, 0.72), 0.1, 0.09),
                     ((0.33, 0.86), (0.34, 0.87), 0.07, 0.07), ((0.36, 0.45), (0.5, 0.05), 0.07, 0.04), ((0.34, 0.44), (0.24, 0.08), 0.07, 0.04)]
                A.relief("arenisca", a, b, yf + 0.03, yk - 0.03, w + 0.01, SA * 1.05, [(*P(*p), *P(*q), r0 * h, r1 * h, 1.0) for p, q, r0, r1 in L], d=0.15, cell=0.075)
    e = ends
    bx("arenisca", u0 - e * 0.3, u1 + e * 0.3, yk, yk + 0.1, w, w + 0.12, SA * 1.02, "xXZy")
    H = yt - yk
    for a, b in zip(cut, cut[1:]):
        a = a - e * proj if a == cut[0] else a
        b = b + e * proj if b == cut[-1] else b
        c = tone(0.025)
        bx("arenisca", a, b, yk + 0.1 + 0.12 * H, yt - 0.3 * H, w, w + proj * 0.92, c, "xXZy")
        add("arenisca", [(a, yt - 0.3 * H, w + proj * 0.92), (b, yt - 0.3 * H, w + proj * 0.92), (b, yt, w + proj), (a, yt, w + proj)], c * 1.05, (0, -0.4, 1))
    if mut:
        for u in with_tri:
            bx("arenisca", u - hw, u + hw, yk + 0.05, yk + 0.1 + 0.12 * H, w + 0.12, w + proj * 0.85, SA * 0.9, "xXZy")


class shift:
    """Moves what is drawn w metres outwards."""
    def __init__(self, w):
        self.c = at(0, 0, w)

    def __enter__(self):
        return self.c.__enter__()

    def __exit__(self, *a):
        return self.c.__exit__(*a)


def passage_wall(L):
    """One face of a transverse wall (plane w = 0): the medallion, the relief of Hercules, the tall sunk panels, base and impost."""
    h = L / 2
    rect("plaster", -h, h, 0.9, 13.0, PL)
    bx("arenisca", -h, h, 0.42, 0.95, 0, 0.07, SA * 0.95, "xXZY")
    A.tondo("arenisca", 0, 11.55, 0.72, 0.0, RD * 1.05, [(-0.2, 11.2, 0.05, 11.7, 0.2, 0.22, 1), (0.1, 11.9, 0.12, 11.92, 0.14, 0.14, 1), (0.0, 11.6, 0.4, 11.35, 0.1, 0.08, 1), (-0.25, 11.2, 0.35, 11.1, 0.14, 0.1, 1)], 0.12, 20, 0.12)
    A.relief("arenisca", -1.35, 1.35, 8.55, 10.1, 0.03, RD, A.crowd(-1.3, 1.3, 8.6, 10.0, int(R.integers(999)), 0.4), d=0.18, cell=0.12)
    for a, b, c, e in ((-1.45, -1.35, 8.45, 10.2), (1.35, 1.45, 8.45, 10.2)):
        bx("arenisca", a, b, c, e, 0, 0.1, RD * 1.15, "xXZyY")
    for y in (8.45, 10.1):
        bx("arenisca", -1.35, 1.35, y, y + 0.1, 0, 0.1, RD * 1.15, "ZyY")
    for u in (-0.85, 0.85):                                     # sunk panels: a darker field within its frame of shadow
        for a, b, c, e, k in ((u - 0.62, u + 0.62, 1.5, 7.6, 0.95),):
            rect("plaster", a, b, c, e, PL * k, 0.012)
            bx("plaster", a, b, e, e + 0.05, 0, 0.05, PL * 0.8, "Zy"); bx("plaster", a, b, c - 0.06, c, 0, 0.06, PL * 1.04, "ZY")
            for q in (a - 0.03, b):
                bx("plaster", q, q + 0.03, c, e, 0, 0.05, PL * 0.84, "xXZ")
    bx("plaster", -h, h, 12.7, 13.0, 0, 0.07, PL * 1.03, "xXZyY")


def gate():
    for s in (-1, 1):
        for i, x in enumerate(COL_X):
            x0, x1 = x - 0.92, (END if i == 2 else x + 0.92)
            bx("losas", *sorted((s * (x - 1.2), s * (END + 0.1 if i == 2 else x + 1.2))), -3.0, 0.42, -5.45, 5.45, GR)
            for ang, z in ((0, 3.22), (180, -3.22)):
                with at(ang, s * (x0 + x1) / 2, z):
                    w = (x1 - x0) / 2
                    rect("plaster", -w, w, 0.42, 13.5, PL * 0.99)
                    bx("arenisca", -w, w, 0.42, 0.95, 0, 0.07, SA * 0.95, "xXZY"); bx("plaster", -w, w, 12.7, 13.0, 0, 0.07, PL * 1.03, "xXZyY")
            for q in ((-1, 1) if i < 2 else (-1,)):
                with at(90 * s * q, s * (x + 0.92 * q), 0):
                    passage_wall(6.44)
            for z in (-CZ, CZ):
                doric_(s * x, z, 0.865, 0.42, 13.5)
        # the outer face of the end wall: render, the corner antae of stone, the stepped gable of blocks over the stoa
        with at(90 * s, s * END, 0):
            rect("plaster", -2.5, 2.5, 0.42, 13.5, PL)
            for q in (-1, 1):
                bx("arenisca", *sorted((q * 2.5, q * 3.22)), 0.42, 13.5, -0.3, 0.1, SA, "xXZ")
            for k in range(6):
                w = 2.5 - 0.42 * k
                bx("arenisca", -w, w, 10.2 + 0.36 * k, 10.56 + 0.36 * k, 0, 0.06, tone(), "xXZY")
        for z0, z1 in ((-5.12, -3.22), (3.22, 5.12)):           # the ends of the architrave between wall and column
            pass
    # the coffered ceilings of the five passages and the beams from wall to column
    bx("arenisca", -END, END, 13.42, 13.5, -AZ, AZ, SA * 0.86, "y")
    xs = [-END, -COL_X[2], -COL_X[1], -COL_X[0], COL_X[0], COL_X[1], COL_X[2], END]
    for a, b in zip(xs[1:-1], xs[2:-1]):
        a, b = a + 1.15, b - 1.15
        rect_y("plaster", a, b, -3.0, 3.0, 13.38, PL * 0.92)
        n = 20
        c, r = (a + b) / 2, min((b - a) / 2 - 0.2, 1.7)
        for r0, r1, k in ((r, r - 0.14, 1.0), (r * 0.55, r * 0.55 - 0.1, 0.98)):
            P, Q = [[(c + e * math.cos(t), e * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)] for e in (r0, r1)]
            A.loop("plaster", P, 13.34, Q, 13.34, PL * k * 0.8, "down")
    # entablature
    ys = (13.5, 14.7, 15.85, 16.75)
    st = COL_X[2] / 8
    us = [k * st for k in range(-8, 9)] + [-END + 0.42, END - 0.42]
    for ang in (0, 180):
        with at(ang, 0, 0 + (AZ if ang == 0 else -AZ)):
            entab(us, -END, END, ys, 0.42, 0.92, carved=True, ends=1.0)
    for s in (-1, 1):
        with at(90 * s, s * END, 0):
            entab([-4.7, -2.82, -0.94, 0.94, 2.82, 4.7], -AZ, AZ, ys, 0.42, 0.6, carved=True)
    bx("lead", -END - 0.58, END + 0.58, 16.7, 16.8, -AZ - 0.9, AZ + 0.9, RC * 0.92, "xXzZY")
    # attic: a long block with its end walls, and flights of steps down to both fronts
    for s in (-1, 1):
        bx("arenisca", *sorted((s * 4.6, s * 16.1)), 16.8, 19.35, -3.2, 3.2, SA, "xXzZ")
        with at(90 * s, s * 16.1, 0):
            for y in np.arange(16.8, 19.3, 0.85):
                rect("arenisca", -3.2, 3.2, y, min(y + 0.85, 19.35), tone(0.03), 0.01)
            rect("glass", -0.32, 0.32, 17.6, 18.7, SHADE, 0.04); band("arenisca", op(0, 0.64, 17.6, 18.7, 0), 0.14, SA * 1.05, 0.06)
            bx("arenisca", -3.2, 3.2, 16.8, 17.05, 0, 0.1, SA * 1.02, "xXZY")
        P = [(s * 4.6, -3.2), (s * 16.1, -3.2), (s * 16.1, 3.2), (s * 4.6, 3.2)]
        P = P if ring_area(P) > 0 else P[::-1]
        A.mould("arenisca", P, [(0, 19.2), (0.12, 19.28), (0.42, 19.36), (0.42, 19.58), (0.5, 19.7)], SA * 1.03)
        deck("lead", grow(P, 0.5), 19.7, RC)
        for k in range(6):
            zz, y1 = 5.05 - 0.31 * k, 17.12 + 0.38 * k
            for q in (-1, 1):
                for a, b in zip(np.linspace(4.6, 15.5, 5), np.linspace(4.6, 15.5, 5)[1:]):
                    x0, x1 = sorted((s * a, s * b))
                    bx("arenisca", x0, x1, 16.8, y1, *sorted((q * zz, q * (zz - 0.31))), tone(0.03), "xXzZ")
                x0, x1 = sorted((s * 4.6, s * 15.5))
                bx("lead" if k % 2 else "arenisca", x0, x1, y1 - 0.01, y1 + 0.03, *sorted((q * (zz + 0.04), q * (zz - 0.31))), RC * 0.95 if k % 2 else SA * 0.93, "xXzZY")
    # the block under the Quadriga
    bx("arenisca", -4.75, 4.75, 16.8, 17.2, -5.55, 5.55, SA * 1.03, "xXzZY")
    for ang, z in ((0, 5.42), (180, -5.42)):
        with at(ang, 0, z):
            rect("arenisca", -4.65, 4.65, 17.2, 19.4, SA * (1.0 if ang == 0 else 0.95))
            if ang == 0:                                        # «The consequences of bravery», only towards the city
                A.relief("arenisca", -3.95, 3.95, 17.5, 19.15, 0.05, SA * 1.02, A.crowd(-3.9, 3.9, 17.52, 19.05, 47, 0.15, rows=1, gap=0.34), d=0.2, cell=0.075)
            for a, b in ((-4.1, -3.95), (3.95, 4.1)):
                bx("arenisca", a, b, 17.35, 19.3, 0, 0.09, SA * 1.04, "xXZ")
            for y in (17.35, 19.15):
                bx("arenisca", -3.95, 3.95, y, y + 0.15, 0, 0.09, SA * 1.04, "ZyY")
            for u in np.linspace(-4.2, 4.2, 7):
                bx("arenisca", u - 0.36, u + 0.36, 19.44, 19.56, 0.1, 0.48, SA * 0.88, "xXZy")
    for s in (-1, 1):
        with at(90 * s, s * 4.65, 0):
            rect("arenisca", -5.42, 5.42, 17.2, 19.4, SA)
    P = [(-4.65, -5.42), (4.65, -5.42), (4.65, 5.42), (-4.65, 5.42)]
    A.mould("arenisca", P, [(0, 19.36), (0.1, 19.42), (0.1, 19.55), (0.55, 19.58), (0.55, 19.82), (0.62, 20.0)], SA * 1.04)
    deck("lead", grow(P, 0.62), 20.0, RC)
    bx("arenisca", -3.9, 3.9, 19.98, 20.34, -4.3, 4.3, SA * 1.02)


def rect_y(mat, x0, x1, z0, z1, y, c):
    add(mat, [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], c, (0, -1, 0))


def wheel(x, y, z, r, c):
    n = 14
    P = [(z + r * math.cos(t), y + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n + 1)]
    for (a, b), (e, f) in zip(P, P[1:]):
        limb("bronce", (x, b, a), (x, f, e), 0.075, 0.075, c, 5)
    for k in range(0, n, 2):
        limb("bronce", (x, y, z), (x, P[k][1], P[k][0]), 0.05, 0.05, c, 4)
    limb("bronce", (x - 0.16, y, z), (x + 0.16, y, z), 0.13, 0.13, c, 7)


def quadriga(y):
    bx("bronce", -3.45, 3.45, y, y + 0.12, -3.6, 3.7, CU * 0.7)
    y += 0.12
    for x, a, rr in ((-2.45, 9, 0.2), (-0.8, 2, 0.1), (0.8, -2, 0.16), (2.45, -9, 0.24)):
        c = CU * R.uniform(0.94, 1.08)
        A.horse("bronce", x, y, 1.0, 2.35, c, -90 + a, rr, 8)
        for s in (-1, 1):                                       # reins and collar
            limb("bronce", (x + s * 0.18, y + 3.15, 2.95), (x * 0.25 + s * 0.05, y + 2.55, -1.35), 0.025, 0.025, CU * 0.75, 3)
    limb("bronce", (0, y + 0.95, -1.4), (0, y + 1.75, 1.6), 0.08, 0.06, CU * 0.85, 5)
    limb("bronce", (-3.0, y + 1.9, 1.35), (3.0, y + 1.9, 1.35), 0.05, 0.05, CU * 0.8, 5)
    z = -2.2                                                    # the chariot
    t = np.linspace(-0.15 * math.pi, 1.15 * math.pi, 13)
    for t0, t1 in zip(t, t[1:]):
        for r, k in ((1.0, 1.0), (0.93, 0.7)):
            h = lambda q: 1.75 + 0.35 * math.sin(max(0.0, q)) if 0 <= q <= math.pi else 1.6                                       # noqa: E731
            Q = [(r * math.cos(t0), y + 0.85, z + 1.05 * r * math.sin(t0)), (r * math.cos(t1), y + 0.85, z + 1.05 * r * math.sin(t1)),
                 (1.1 * r * math.cos(t1), y + h(t1), z + 1.15 * r * math.sin(t1)), (1.1 * r * math.cos(t0), y + h(t0), z + 1.15 * r * math.sin(t0))]
            add("bronce", Q, CU * k, ((1 if k == 1 else -1) * math.cos((t0 + t1) / 2), 0, (1 if k == 1 else -1) * math.sin((t0 + t1) / 2)))
    bx("bronce", -0.95, 0.95, y + 0.75, y + 0.88, z - 0.55, z + 0.95, CU * 0.85)
    for s in (-1, 1):
        wheel(s * 1.3, y + 0.86, z, 0.86, CU * 0.92)
    limb("bronce", (-1.3, y + 0.86, z), (1.3, y + 0.86, z), 0.08, 0.08, CU * 0.8, 5)
    v = y + 0.88                                                # Victoria
    A.figure("bronce", 0, v, z + 0.1, 3.0, CU * 1.06, robe=True, wings=1.15, seg=7, la=((0.2, 0.66, 0.08), (0.12, 0.6, 0.22)), ra=((-0.24, 0.76, 0.05), (-0.26, 0.92, 0.08)))
    x, w = -0.78, z + 0.34                                      # her staff with the oak wreath, the Iron Cross and the eagle
    limb("bronce", (x, v + 0.5, w), (x, v + 3.55, w), 0.05, 0.05, CU * 0.8, 6)
    IR = CU * 0.55
    for a in np.linspace(0, 2 * math.pi, 14, endpoint=False):
        b = a + 2 * math.pi / 14
        limb("bronce", (x + 0.45 * math.cos(a), v + 4.0 + 0.45 * math.sin(a), w), (x + 0.45 * math.cos(b), v + 4.0 + 0.45 * math.sin(b), w), 0.09, 0.07, IR, 5)
    for a in range(4):
        d = (math.cos(a * math.pi / 2), math.sin(a * math.pi / 2)); n = (-d[1], d[0])
        for f in (-1, 1):
            add("bronce", [(x + n[0] * 0.04, v + 4.0 + n[1] * 0.04, w + 0.05 * f), (x + d[0] * 0.33 + n[0] * 0.13, v + 4.0 + d[1] * 0.33 + n[1] * 0.13, w + 0.05 * f),
                           (x + d[0] * 0.33 - n[0] * 0.13, v + 4.0 + d[1] * 0.33 - n[1] * 0.13, w + 0.05 * f), (x - n[0] * 0.04, v + 4.0 - n[1] * 0.04, w + 0.05 * f)], IR * 0.8, (0, 0, f))
    A.ball("bronce", x, v + 4.72, w, 0.2, IR, 6); limb("bronce", (x, v + 4.5, w), (x, v + 4.95, w + 0.06), 0.16, 0.09, IR, 6); limb("bronce", (x, v + 5.0, w + 0.05), (x + 0.02, v + 5.05, w + 0.22), 0.08, 0.02, IR, 5)
    for s in (-1, 1):
        W = [(x + s * 0.08, v + 4.65), (x + s * 0.5, v + 5.0), (x + s * 0.78, v + 5.55), (x + s * 0.62, v + 5.0), (x + s * 0.4, v + 4.6)]
        for f in (-1, 1):
            add("bronce", [(p, q, w + 0.03 * f) for p, q in W], IR * (1.05 if f > 0 else 0.85), (0, 0, f))


# ── Strack's stoas and the gatehouses: little temples with copper roofs ──────
YC, YS = 8.0, (8.0, 8.66, 9.36, 9.95)
SX, HX = (17.76, 21.23, 24.8, 28.37, 31.95), (20.85, 30.2)
HZ = (8.16, 11.74, 15.3, 18.88, 22.44)


def gable(half, rise=1.5, out=0.5):
    """The pediment of a small temple in the plane w = 0, over the cornice."""
    y = YS[3]
    A.flat("arenisca", [(-half, y), (half, y), (0, y + rise)], SA * 0.98, 0.0)
    A.pediment("arenisca", half + 0.45, y - 0.02, y + rise + 0.32, SA * 1.02, out=out, h=0.34, n=6)
    A.tondo("arenisca", 0, y + 0.62, 0.42, 0.0, SA * 1.02, [(-0.05, y + 0.45, 0.02, y + 0.75, 0.15, 0.17, 1), (0.02, y + 0.85, 0.03, y + 0.86, 0.1, 0.1, 1)], 0.12, 14, 0.1)


def roof(P0, P1, half, rise=1.82, out=0.52):
    """Two copper slopes along the ridge P0-P1 (x, z)."""
    (x0, z0), (x1, z1) = P0, P1
    L = math.hypot(x1 - x0, z1 - z0); d = ((x1 - x0) / L, (z1 - z0) / L); n = (-d[1], d[0])
    y, h = YS[3] + 0.02, half + out
    for s in (-1, 1):
        m = max(1, int(L / 2.2))
        for i in range(m):
            a, b = L * i / m, L * (i + 1) / m
            f = lambda t, w, yy: (x0 + d[0] * t + n[0] * w * s, yy, z0 + d[1] * t + n[1] * w * s)       # noqa: E731
            up("lead", [f(a, h, y), f(b, h, y), f(b, 0, y + rise), f(a, 0, y + rise)], RC * R.uniform(0.94, 1.05))


def temple_side(us, u0, u1, ends=0.0):
    entab(us, u0, u1, YS, 0.24, 0.5, ends=ends, mut=False)


def core_face(L, door):
    rect("arenisca", -L / 2, L / 2, 0.25, YC, PL * 0.96)
    bx("arenisca", -L / 2, L / 2, 0.25, 0.95, 0, 0.06, SA, "xXZY")
    for u in ((0.0,) if door else np.linspace(-L / 2 + 2, L / 2 - 2, 3)):
        for o, t in ((op(u, 1.35, 1.2 if door else 1.7, 4.2, 0), 0.24), (op(u, 1.15, 5.7, 7.0, 0), 0.1)):
            rect("glass", o[0] - o[1] / 2, o[0] + o[1] / 2, o[2], o[3], C3(0.20, 0.23, 0.25), 0.015)
            band("arenisca", o, t, SA * 1.02, 0.08)
            for q in (-1 / 6, 1 / 6):
                bx("arenisca", o[0] + q * o[1] - 0.025, o[0] + q * o[1] + 0.025, o[2], o[3], 0, 0.05, C3(0.3, 0.3, 0.3), "xXZ")
            for y in np.linspace(o[2], o[3], 5 if t > 0.2 else 3)[1:-1]:
                bx("arenisca", o[0] - o[1] / 2, o[0] + o[1] / 2, y - 0.025, y + 0.025, 0, 0.05, C3(0.3, 0.3, 0.3), "ZyY")
        bx("arenisca", u - 1.05, u + 1.05, 4.5, 4.75, 0, 0.28, SA * 1.04, "xXZyY")


def wings():
    for s in (-1, 1):
        cols = [(x, z) for x in SX for z in (-4.6, 4.6)] + [(x, z) for x in (21.23, 28.37, 31.95) for z in (-1.54, 1.54)]
        cols += [(x, z) for x in HX for z in HZ] + [(x, HZ[-1]) for x in (23.97, 27.08)]
        for x, z in cols:
            doric_(s * x, z, 0.47, 0.25, YC, 16, 2)
        X = lambda a, b: sorted((s * a, s * b))                 # noqa: E731
        bx("losas", *X(17.0, 32.55), -3.0, 0.25, -5.2, 5.2, GR, "xXzZY"); bx("losas", *X(20.15, 30.9), -3.0, 0.25, 5.2, 23.1, GR, "xXzZY")
        for x0, x1, z0, z1 in ((17.2, 32.5, -5.05, 5.05), (20.3, 30.75, 5.05, 22.95)):      # ceilings and what lies over them
            bx("arenisca", *X(x0, x1), YC, YC + 0.1, z0, z1, SA * 0.85, "y")
            bx("arenisca", *X(x0 + 0.1, x1 - 0.1), YC, YS[3], z0 + 0.1, z1 - 0.1, SA, "Y")
        for ang, z in ((180, -5.05), (0, 5.05)):                # the fronts of the stoa
            with at(ang, 0, z):
                q = s if ang == 0 else -s
                if ang == 180:
                    a, b = sorted((q * 17.2, q * 32.5)); temple_side([q * x for x in np.linspace(17.76, 31.95, 9)], a, b)
                else:
                    for e, f, us in ((17.2, 20.3, (17.76, 19.5)), (30.75, 32.5, (31.95,))):
                        a, b = sorted((q * e, q * f)); temple_side([q * x for x in us], a, b)
        with at(90 * s, s * 32.5, 0):                           # its outer pediment
            temple_side(np.linspace(-4.6, 4.6, 7), -5.05, 5.05, 1.0); gable(5.05)
        roof((s * 17.0, 0), (s * 32.6, 0), 5.05)
        for q in (-1, 1):                                       # the gatehouse: its long sides and the pediment to Pariser Platz
            x = 25.525 + q * 5.225
            with at(90 * s * q, s * x, 14.0):
                e = 1 if s * q > 0 else -1                      # u runs along −z on the +x side
                temple_side([-e * (z - 14.0) for z in np.linspace(6.4, 22.44, 10)], -8.95, 8.95)
        with at(0, s * 25.525, 22.95):
            temple_side(np.linspace(-4.68, 4.68, 7), -5.225, 5.225, 1.0); gable(5.225)
        roof((s * 25.525, 0.5), (s * 25.525, 23.05), 5.225, 1.86)
        for q in (-1, 1):
            with at(90 * s * q, s * (25.525 + q * 3.775), 15.3):
                core_face(12.6, False)
        with at(0, s * 25.525, 21.6):
            core_face(7.55, True)
        with at(180, s * 25.525, 9.0):
            rect("arenisca", -3.775, 3.775, 0.25, YC, PL * 0.96); bx("arenisca", -3.775, 3.775, 0.25, 0.95, 0, 0.06, SA, "xXZY")
        with at(0, s * 17.6, 0):                                # Mars and Minerva in the niches by the gate
            pass


def ground():
    P = [(-34.2, -7.0), (34.2, -7.0), (34.2, 6.6), (32.4, 6.6), (32.4, 24.6), (18.8, 24.6), (18.8, 7.4), (-18.8, 7.4), (-18.8, 24.6), (-32.4, 24.6), (-32.4, 6.6), (-34.2, 6.6)]
    c = C3(0.55, 0.53, 0.50)
    y = 0.08
    A.mould("losas", P, [(0, -2.0), (0, y)], c * 0.9)
    for x0, x1, z0, z1 in ((-34.2, 34.2, -7.0, 6.6), (-18.8, 18.8, 6.6, 7.4), (18.8, 32.4, 6.6, 24.6), (-32.4, -18.8, 6.6, 24.6)):
        A.tiled("losas", x0, x1, z0, z1, y, c)
    for s in (-1, 1):                                           # the carriageway kerbs and the cast-iron wheel guards
        for x in COL_X:
            for z in (-CZ, CZ):
                for q in (-1, 1):
                    a = (s * x + q * 1.32, 0.0, z + (1.2 if z > 0 else -1.2))
                    limb("hierro", a, (a[0], 0.62, a[2] + (0.12 if z > 0 else -0.12)), 0.13, 0.12, C3(0.13, 0.14, 0.15), 6)
                    A.ball("hierro", a[0], 0.66, a[2] + (0.1 if z > 0 else -0.1), 0.17, C3(0.13, 0.14, 0.15), 6)
    q = np.random.default_rng(3)
    cl = [C3(0.22, 0.26, 0.36), C3(0.60, 0.25, 0.22), C3(0.82, 0.80, 0.76), C3(0.2, 0.2, 0.22), C3(0.35, 0.45, 0.38), C3(0.75, 0.62, 0.32)]
    n = 0
    while n < 34:
        x, z = q.uniform(-17, 17), q.uniform(-6.6, 7.0)
        if min(abs(abs(x) - k) for k in COL_X) < 1.6:
            continue
        h = q.uniform(0.92, 1.06)
        with at(q.uniform(0, 360), x, z, y):
            limb("tela", (0, 0, 0), (0, 0.85 * h, 0), 0.12, 0.15, cl[int(q.integers(6))] * 0.7, 5)
            limb("tela", (0, 0.85 * h, 0), (0, 1.45 * h, 0), 0.18, 0.17, cl[int(q.integers(6))], 5)
            A.ball("tela", 0, 1.62 * h, 0, 0.12, C3(0.72, 0.56, 0.46), 5)
        n += 1


def main():
    ground()
    gate()
    quadriga(20.34)
    wings()
    save(QID, None, vary=0.10, freq=0.09, plain=("glass", "tela"), join={"glass": "hierro", "tela": "hierro"})


if __name__ == "__main__":
    main()
