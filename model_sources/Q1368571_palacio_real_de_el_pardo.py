"""
Palacio Real de El Pardo (Q1368571), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the Habsburg palace begun in 1547 for Charles V (Luis de Vega), rebuilt after the fire of 1604 by Francisco de
Mora, and doubled to the east by Francesco Sabatini for Charles III (1772). Public domain.

What is modelled: the ring of ranges round the three courtyards under their present roofs (1983 and 2001–2002: a glass pyramid to the
east, and two pale vaults with strips of glass at their ends), the four corner towers with their slate caps, Sabatini's two central pavilions, the portal of Charles V,
the covered gallery over the west moat, and the dry moat with its three bridges.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 18324181 and its parts; courtyards, ridges, dormers and the stepped line of the moat from the
  PNOA orthophoto.
- Heights: IGN lidar surface (ridges 15–16 m over the forecourt, pavilions 19 m, moat floor −4 m) and Wikimedia Commons
  photographs of the west front, its tower and the gallery.

Axes (docs/MODEL_SPEC.md): +Y up, the south front faces +Z (159.7°), +X points to 69.7°. Origin at the centroid of the OSM
outline; y = 0 is the forecourt.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, deck, disc, limb, loop, op, prism, put, recess, rect, save, side, sides, wall  # noqa: E402

RN = np.array((0.88, 0.80, 0.655))           # cream render
TR = np.array((0.90, 0.875, 0.83))           # white trim
GN = np.array((0.60, 0.595, 0.57))           # granite
SL = np.array((0.36, 0.385, 0.42))
SH = np.array((0.86, 0.86, 0.85))
GL = np.array((0.17, 0.19, 0.21))
IR = np.array((0.15, 0.15, 0.16))
BR = np.array((0.68, 0.47, 0.38))
SD = np.array((0.77, 0.72, 0.62))
rng = np.random.default_rng(1772)

F = -4.0
E, R = 9.4, 15.3                             # cornice and ridge
XF, ZF = 56.7, 24.3
TX0, TX1, TZ0, TZ1 = 51.4, 59.7, 19.1, 27.5
PX, PZ = 10.2, 27.6
XR, ZR, XM = 49.0, 17.5, 15.0                # the ridges: ring, and the two ranges between the courtyards
COURTS = {"W": (-41.8, -22.9, -10.7, 10.8), "C": (-7.0, 7.0, -10.5, 10.5), "E": (22.3, 41.6, -10.9, 10.8)}


def rc(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


# ── Windows and walls ──────────────────────────────────────────────────────────────────────────────────────────────
def pane(u, y, w, h):
    if rng.random() < 0.4:
        rect("glass", u - w / 2, u + w / 2, y, y + h, GL, 0.05)
        bx("madera", u - 0.04, u + 0.04, y, y + h, 0.05, 0.08, SH, "Z")
        bx("madera", u - w / 2, u + w / 2, y + h * 0.62, y + h * 0.62 + 0.07, 0.05, 0.08, SH, "Z")
    else:
        rect("madera", u - w / 2, u - 0.03, y, y + h, SH, 0.05)
        rect("madera", u + 0.03, u + w / 2, y, y + h, SH * 0.97, 0.05)
        rect("glass", u - 0.03, u + 0.03, y, y + h, GL, 0.045)


def low(u, y=0.9, w=1.2, h=2.1):
    """A ground-floor window with its iron grille."""
    pane(u, y, w, h)
    for k in range(5):
        x = u - w / 2 - 0.05 + (w + 0.1) * k / 4
        bx("hierro", x - 0.03, x + 0.03, y - 0.15, y + h + 0.15, 0.22, 0.26, IR, "Z")
    for k in range(4):
        q = y + (h - 0.05) * k / 3
        bx("hierro", u - w / 2 - 0.1, u + w / 2 + 0.1, q, q + 0.05, 0.2, 0.25, IR, "ZY")


def main_(u, y=5.0, w=1.35, h=2.7):
    """A main-floor window: granite frame, hood, iron balcony."""
    bx("stone", u - w / 2 - 0.24, u + w / 2 + 0.24, y - 0.05, y + h + 0.24, 0, 0.03, GN * 1.12, "xXZY")
    pane(u, y, w, h)
    bx("stone", u - w / 2 - 0.45, u + w / 2 + 0.45, y + h + 0.42, y + h + 0.62, 0, 0.38, GN * 1.1, "xXyYZ")
    bx("stone", u - w / 2 - 0.3, u + w / 2 + 0.3, y - 0.25, y - 0.05, 0, 0.5, GN * 1.05, "xXyYZ")
    n = 6
    for k in range(n):
        x = u - w / 2 - 0.2 + (w + 0.4) * k / (n - 1)
        bx("hierro", x - 0.025, x + 0.025, y - 0.05, y + 0.95, 0.42, 0.46, IR, "Z")
    for q in (y, y + 0.9):
        bx("hierro", u - w / 2 - 0.24, u + w / 2 + 0.24, q, q + 0.06, 0.4, 0.47, IR, "xXYZ")


def small(u, y, w=1.0, h=1.5):
    bx("plaster", u - w / 2 - 0.2, u + w / 2 + 0.2, y - 0.2, y + h + 0.2, 0, 0.03, TR, "xXZY")
    pane(u, y, w, h)


def cornice(L, y, over=0.45, h=0.75, ends=0.0):
    bx("plaster", -L / 2 - ends, L / 2 + ends, y - h, y - h * 0.55, 0, over * 0.4, TR, "xXyZY")
    bx("plaster", -L / 2 - ends, L / 2 + ends, y - h * 0.55, y, 0, over, TR, "xXyZY")


def face(L, y0, y1, us=(), moat=True, arcade=False, c=RN, band=True, corner=True):
    """A stretch of wall in the frame of side(): plinth, bands, windows at the bays us."""
    if arcade:
        al = [op(u, 2.5, 0.0, 3.9, 1.25) for u in us]
        wall("plaster", -L / 2, L / 2, -0.4, y1, c, 0, al, n=5)
        for o in al:
            recess("plaster", o, 0.7, TR, (0.13, 0.12, 0.11), 0, 1.0, n=5)
    else:
        rect("plaster", -L / 2, L / 2, 0.3, y1, c, 0)
        bx("sillares", -L / 2, L / 2, y0, 0.3, 0, 0.16, GN, "xXZY")
        for u in us:
            low(u)
            if moat:
                rect("glass", u - 0.45, u + 0.45, -2.5, -1.5, GL * 0.8, 0.2)
    if band:
        bx("plaster", -L / 2, L / 2, 4.25, 4.55, 0, 0.12, TR, "ZyYxX")
    if corner:
        for s in (-1, 1):
            u = s * (L / 2 - 0.45)
            bx("plaster", u - 0.45, u + 0.45, 0.3, y1 - 0.7, 0, 0.09, TR, "xXZ")
    for u in us:
        main_(u)


def dormer(u, d, slope, e=E, w=1.35):
    """A slate dormer whose front stands d metres in from the eaves."""
    y = e + slope * d - 0.1
    h, b = 1.75, 1.75 / slope
    c = SL * rng.uniform(0.86, 0.98)
    for s in (-1, 1):
        add("slate", [(u + s * w / 2, y, -d), (u + s * w / 2, y + h, -d), (u + s * w / 2, y + h, -d - b)], c, (s, 0, 0))
    rect("madera", u - w / 2, u + w / 2, y, y + h, TR * 0.95, -d)
    rect("glass", u - w / 2 + 0.24, u + w / 2 - 0.24, y + 0.35, y + h - 0.2, GL, -d + 0.04)
    o, p = w / 2 + 0.16, (u, y + h + 0.75, -d - 0.75)
    A, B_, C, D = (u - o, y + h, -d + 0.18), (u + o, y + h, -d + 0.18), (u + o, y + h, -d - b - 0.6), (u - o, y + h, -d - b - 0.6)
    q = (u, y + h + 0.75, -d - b - 0.6 - 0.4 / slope)
    add("slate", [A, B_, p], c * 1.05, (0, 0.6, 1))
    add("slate", [B_, C, q, p], c, (1, 0.8, 0)); add("slate", [A, D, q, p], c, (-1, 0.8, 0))
    add("slate", [A, B_, C, D], c * 0.6, (0, -1, 0))
    limb("lead", (u, p[1] - 0.05, p[2]), (u, p[1] + 0.75, p[2]), 0.09, 0.02, SL * 0.8, 4)


def chimney(x, z, base, top, along=True):
    a, b = (0.95, 0.5) if along else (0.5, 0.95)
    with at(0, x, z):
        bx("ladrillo", -a / 2 - 0.1, a / 2 + 0.1, base, top - 0.55, -b / 2 - 0.1, b / 2 + 0.1, BR * rng.uniform(0.94, 1.05), "xXzZ")
        bx("ladrillo", -a / 2 - 0.25, a / 2 + 0.25, top - 0.55, top - 0.25, -b / 2 - 0.25, b / 2 + 0.25, BR * 1.05, "xXzZyY")
        bx("ladrillo", -a / 2, a / 2, top - 0.25, top + 0.25, -b / 2, b / 2, BR * 0.8, "xXzZY")


def hiproof(x0, x1, z0, z1, e, rise, c=SL):
    """A hipped roof on a rectangle, its ridge along the longer side."""
    W, D = x1 - x0, z1 - z0
    k = min(W, D) / 2
    a, b = ((x0 + k, z0 + k), (x1 - k, z1 - k))
    P = rc(x0, x1, z0, z1)
    T = [(a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1])]
    for i, n in enumerate(((0, 1, -1), (1, 1, 0), (0, 1, 1), (-1, 1, 0))):
        j = (i + 1) % 4
        q = [(P[i][0], e, P[i][1]), (P[j][0], e, P[j][1]), (T[j][0], e + rise, T[j][1])]
        if math.dist(T[i], T[j]) > 0.01:
            q.append((T[i][0], e + rise, T[i][1]))
        add("slate", q, c * (1.0, 1.04, 1.02, 0.97)[i], n)


# ── The ring of ranges ─────────────────────────────────────────────────────────────────────────────────────────────
O = rc(-XF, XF, -ZF, ZF)
RG = rc(-XR, XR, -ZR, ZR)


def slopes(P, T, inward):
    """Four roof planes from the eaves P up to the ridge T."""
    m = 1 if inward else -1
    for i, n in enumerate(((0, 1, m), (-m, 1, 0), (0, 1, -m), (m, 1, 0))):
        j = (i + 1) % 4
        k = 3 if i % 2 == 0 else 1
        for a in range(k):
            s, t = a / k, (a + 1) / k
            L_ = lambda A, B_, v: (A[0] + (B_[0] - A[0]) * v, A[1] + (B_[1] - A[1]) * v)  # noqa: E731
            p, q, r_, w = L_(P[i], P[j], s), L_(P[i], P[j], t), L_(T[i], T[j], t), L_(T[i], T[j], s)
            add("slate", [(p[0], E, p[1]), (q[0], E, q[1]), (r_[0], R, r_[1]), (w[0], R, w[1])], SL * rng.uniform(0.96, 1.06), n)


slopes(rc(-XF - 0.45, XF + 0.45, -ZF - 0.45, ZF + 0.45), RG, False)
for q in (O,):
    for i, (a, b) in enumerate(zip(RG, RG[1:] + RG[:1])):            # lead ridges
        limb("lead", (a[0], R, a[1]), (b[0], R, b[1]), 0.13, 0.13, SL * 1.25, 4)
for x in (-XM, XM):
    limb("lead", (x, R, -ZR), (x, R, ZR), 0.13, 0.13, SL * 1.25, 4)
for s in (-1, 1):
    for t in (-1, 1):
        limb("lead", (s * (XF + 0.4), E + 0.05, t * (ZF + 0.4)), (s * XR, R, t * ZR), 0.12, 0.12, SL * 1.2, 4)

HALF = 36.7 / 2
BAY = [-HALF + 1.9 + 3.655 * k for k in range(10)]
for sg in (1, -1):                                                   # the long fronts
    for sx in (-1, 1):
        with at(0 if sg > 0 else 180, sx * (PX + HALF), sg * ZF):
            face(36.7, F, E, BAY)
            cornice(36.7, E)
            for k, u in enumerate(BAY):
                dormer(u, 1.0 if k % 2 == 0 else 3.6, (R - E) / (ZF - ZR))
with side((-XF, -TZ0), (-XF, 13.0)):                                 # the west front, with the portal of Charles V
    L = 13.0 + TZ0
    z = lambda v: v + (TZ0 - 13.0) / 2                               # noqa: E731
    face(L, F, E, [z(v) for v in (-14.6, -10.0, -5.4, 5.9, 10.6)], corner=False)
    cornice(L, E)
    for k, v in enumerate((-14.6, -10.4, -6.2, -2.0, 2.2, 6.4, 10.6)):
        dormer(z(v), 1.0 if k % 2 == 0 else 3.9, (R - E) / (XF - XR))
    c = z(0.0)
    G = GN * 1.12
    for s in (-1, 1):
        bx("stone", c + s * 1.55 - 0.45, c + s * 1.55 + 0.45, 0, 4.2, 0, 0.3, G, "xXZ")
        bx("stone", c + s * 1.45 - 0.35, c + s * 1.45 + 0.35, 5.0, 8.1, 0, 0.3, G, "xXZ")
        bx("stone", c + s * 1.95 - 0.2, c + s * 1.95 + 0.2, 5.0, 6.6, 0, 0.22, G, "xXZY")
    rect("madera", c - 1.1, c + 1.1, 0, 3.7, IR * 1.2, 0.06)
    bx("stone", c - 1.1, c + 1.1, 3.7, 4.2, 0, 0.26, G, "Zy")
    bx("stone", c - 2.4, c + 2.4, 4.2, 5.0, 0, 0.5, G, "xXyYZ")
    bx("stone", c - 1.1, c + 1.1, 5.0, 7.9, 0, 0.1, G, "Z")
    rect("madera", c - 0.62, c + 0.62, 5.1, 7.5, SH, 0.14)
    bx("stone", c - 2.0, c + 2.0, 8.1, 8.45, 0, 0.5, G, "xXyYZ")
    add("stone", [(c - 1.9, 8.45, 0.35), (c + 1.9, 8.45, 0.35), (c, 10.0, 0.35)], G, (0, 0, 1))
    for s in (-1, 1):
        add("stone", [(c + s * 2.05, 8.4, 0.5), (c, 10.2, 0.5), (c, 10.2, 0), (c + s * 2.05, 8.4, 0)], G, (s, 1.5, 0))
        add("stone", [(c + s * 2.05, 8.4, 0.5), (c, 10.2, 0.5), (c, 9.85, 0.5), (c + s * 1.6, 8.45, 0.5)], G, (0, 0, 1))
    for k in range(8):
        x = c - 1.05 + 2.1 * k / 7
        bx("hierro", x - 0.025, x + 0.025, 5.0, 5.95, 0.42, 0.46, IR, "Z")
    bx("hierro", c - 1.1, c + 1.1, 5.9, 5.97, 0.4, 0.48, IR, "ZyY")
with side((XF, TZ0), (XF, -TZ0)):                                    # the east front
    us = [-16.2 + 3.6 * k for k in range(10)]
    face(38.2, F, E, us, corner=False)
    cornice(38.2, E)
    for k, u in enumerate(us):
        dormer(u, 1.0 if k % 2 == 0 else 3.9, (R - E) / (XF - XR))

# ── The roofs of the courtyards (heights from the lidar, shapes from the orthophoto) ─────────────────────────────────
YB, YC = 10.6, 13.9                          # the kerb they stand on, and their crown
GR = np.array((0.25, 0.34, 0.31))            # greenish glass
VA = np.array((0.80, 0.765, 0.70))           # the pale sheets of the vaults


def bar(a, b, w=0.09, c=SH, lift=0.05):
    """A flat white glazing bar lying on the glass from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    q = np.cross((0, 1, 0), b - a)
    q *= w / max(np.linalg.norm(q), 1e-9)
    u = np.array((0, lift, 0))
    add("madera", [a - q + u, a + q + u, b + q + u, b - q + u], c, (0, 1, 0))


def glazed(k, x0, x1, z0, z1):
    for a0, a1, b0, b1 in ((x0 - 0.35, x1 + 0.35, z0 - 0.35, z0), (x0 - 0.35, x1 + 0.35, z1, z1 + 0.35), (x0 - 0.35, x0, z0, z1), (x1, x1 + 0.35, z0, z1)):
        bx("madera", a0, a1, E - 0.2, YB + 0.06, b0, b1, SH * 0.92, "xXzZY")
    if k == "E":                                                     # the pyramid
        t = ((x0 + x1) / 2, YC, (z0 + z1) / 2)
        P = [(x0, YB, z0), (x1, YB, z0), (x1, YB, z1), (x0, YB, z1)]
        mix = lambda p, q, f: tuple(np.array(p) * (1 - f) + np.array(q) * f)  # noqa: E731
        for i in range(4):
            a, b = P[i], P[(i + 1) % 4]
            n = ((a[0] + b[0]) / 2 - t[0], 4, (a[2] + b[2]) / 2 - t[2])
            for j in range(5):
                f0, f1 = j / 5, (j + 1) / 5
                Q = [mix(a, t, f0), mix(b, t, f0), mix(b, t, f1), mix(a, t, f1)]
                add("glass", Q[:3] if j == 4 else Q, GR * rng.uniform(0.9, 1.12), n)
                if j:
                    bar(mix(a, t, f0), mix(b, t, f0), 0.045)
            for j in range(1, 10):                                   # the bars up the slope, to the hips
                f = j / 10
                bar(mix(a, b, f), hip(a, b, t, f), 0.045)
            bar(a, t, 0.1)
        return
    za, zb = z0 + 5.0, z1 - 1.0
    for p, q, m in ((z0, za, 2), (zb, z1, 1)):                       # the flat glass at both ends
        add("glass", [(x0, YB, p), (x1, YB, p), (x1, YB, q), (x0, YB, q)], GR, (0, 1, 0))
        for j in range(1, m + 1):
            z = p + (q - p) * j / (m + 1)
            bar((x0, YB, z), (x1, YB, z), 0.045)
    n = round((x1 - x0) / 2.4)
    X = np.linspace(x0, x1, 2 * n + 1)
    Z = np.linspace(za, zb, 9)
    cx, hw = (x0 + x1) / 2, (x1 - x0) / 2
    f = lambda x, z: YB + 0.5 + (YC - YB - 0.5) * (1 - ((x - cx) / hw) ** 2) * (1 - 0.6 * ((z - (za + zb) / 2) / ((zb - za) / 2)) ** 2)  # noqa: E731
    v = lambda x, z: (x, f(x, z), z)  # noqa: E731
    for i in range(2 * n):
        for j in range(8):
            a, b, c, d = v(X[i], Z[j]), v(X[i + 1], Z[j]), v(X[i + 1], Z[j + 1]), v(X[i], Z[j + 1])
            add("plaster", [a, b, c], VA, (0, 1, 0)); add("plaster", [a, c, d], VA, (0, 1, 0))
        for z, g in ((za, -1), (zb, 1)):                             # the glass under the edge of the vault
            add("glass", [(X[i], YB, z), (X[i + 1], YB, z), v(X[i + 1], z), v(X[i], z)], GR, (0, 0, g))
        if i % 2 == 0 and i:
            for j in range(8):
                bar(v(X[i], Z[j]), v(X[i], Z[j + 1]), 0.06, VA * 0.78, 0.04)
            bar((X[i], YB, z0), (X[i], YB, za), 0.05)
            bar((X[i], YB, zb), (X[i], YB, z1), 0.05)
    for x, g in ((x0, -1), (x1, 1)):
        add("madera", [(x, YB, za), (x, YB, zb), (x, YB + 0.5, zb), (x, YB + 0.5, za)], SH, (g, 0, 0))


def hip(a, b, t, f):
    """Where the bar that leaves the edge a-b at f meets the hip of the pyramid."""
    a, b, t = (np.array(p, float) for p in (a, b, t))
    g = 2 * min(f, 1 - f)
    return tuple(a + (b - a) * f + (t - (a + b) / 2) * g)


# ── The courtyards ─────────────────────────────────────────────────────────────────────────────────────────────────
for k, (x0, x1, z0, z1) in COURTS.items():
    r0, r1 = {"W": (-XR, -XM), "C": (-XM, XM), "E": (XM, XR)}[k]
    slopes(rc(x0 + 0.4, x1 - 0.4, z0 + 0.4, z1 - 0.4), rc(r0, r1, -ZR, ZR), True)
    P = rc(x0, x1, z0, z1)
    for i in range(4):
        a, b = P[i], P[(i + 1) % 4]
        L = math.dist(a, b)
        n = max(3, round(L / 3.7))
        us = [-L / 2 + L * (j + 0.5) / n for j in range(n)]
        for s in ((a, b), (b, a)):                                   # the frame that looks into the courtyard
            with side(*s):
                p = put(np.array([(0, 0, 1.0)]))[0]
            if x0 < p[0] < x1 and z0 < p[2] < z1:
                break
        with side(*s):
            if k == "C" and i % 2 == 0:                              # the pavilions, over the glass
                rect("plaster", -L / 2, L / 2, E, 12.8, RN, 0)
                cornice(L, 12.8)
                continue
            dp = {("W", 1): 7.9, ("W", 3): 7.2, ("C", 1): 8.0, ("C", 3): 8.0, ("E", 1): 7.4, ("E", 3): 7.3}.get((k, i), 6.7)
            for j, u in enumerate(us):
                if j % 2 == 0 and abs(u) < L / 2 - 1:
                    dormer(u, 1.4, (R - E) / dp)
    glazed(k, x0 - 0.1, x1 + 0.1, z0 - 0.1, z1 + 0.1)

# ── The two central pavilions ──────────────────────────────────────────────────────────────────────────────────────
for sg in (1, -1):
    with at(0 if sg > 0 else 180, 0, 0):
        with at(0, 0, PZ):
            us = [-7.4, -3.7, 3.7, 7.4]
            face(2 * PX, F, 12.8, us, corner=False, band=True)
            main_(0)
            for s in (-1, 1):
                for u, w in ((9.55, 0.65), (5.55, 0.32)):
                    bx("plaster", s * u - w, s * u + w, 0.3, E - 0.7, 0, 0.2, TR, "xXZ")
                    bx("plaster", s * u - w, s * u + w, E, 12.2, 0, 0.12, TR, "xXZ")
                bx("plaster", s * 7.5 - 1.05, s * 7.5 + 1.05, 9.95, 12.05, 0, 0.05, TR, "xXyYZ")
                disc("glass", s * 7.5, 11.0, 0.72, GL, 0.09, 10)
            o = op(0, 2.7, 0.0, 4.0, 1.35)                            # the gate
            rect("madera", -1.35, 1.35, 0, 2.7, IR, 0.07)
            disc("madera", 0, 2.7, 1.35, IR, 0.07, 12)
            for s in (-1, 1):
                bx("stone", s * 1.7 - 0.35, s * 1.7 + 0.35, 0, 3.0, 0, 0.3, GN * 1.12, "xXZ")
            bx("stone", -2.05, 2.05, 4.1, 4.6, 0, 0.4, GN * 1.12, "xXyYZ")
            cornice(2 * PX, E, 0.5)
            cornice(2 * PX, 12.8, 0.5)
            add("plaster", [(-5.6, E, 0.35), (5.6, E, 0.35), (0, 12.0, 0.35)], RN, (0, 0, 1))
            for s in (-1, 1):                                        # the raking cornice of the pediment
                A, B_ = np.array((s * 6.0, E + 0.0)), np.array((0, 12.35))
                add("plaster", [(*A, 0.7), (*B_, 0.7), (B_[0], B_[1] - 0.42, 0.7), (A[0] - s * 0.8, A[1], 0.7)], TR, (0, 0, 1))
                add("plaster", [(*A, 0.7), (*B_, 0.7), (*B_, 0.0), (*A, 0.0)], TR, (s, 2, 0))
                add("plaster", [(B_[0], B_[1] - 0.42, 0.7), (A[0] - s * 0.8, A[1], 0.7), (A[0] - s * 0.8, A[1], 0.35), (B_[0], B_[1] - 0.42, 0.35)], TR * 0.8, (-s, -2, 0))
            bx("stone", -0.8, 0.8, 9.7, 11.3, 0.35, 0.6, GN * 1.2, "xXyYZ")
            for u in (-4.4, 4.4):
                dormer(u, 1.2, 0.6, 12.8)
        for s in (-1, 1):
            with at(s * 90, s * PX, 19.05):                          # its flanks, over the roofs of the ranges
                rect("plaster", -8.55, 8.55, F, 12.8, RN * 0.98, 0)
                cornice(17.1, 12.8, 0.5, ends=0.5)
        hiproof(-PX - 0.5, PX + 0.5, 10.0, PZ + 0.5, 12.8, 6.2)
        limb("lead", (0, 18.9, 19.3), (0, 20.6, 19.3), 0.3, 0.05, SL, 5)
        for x in (-4.6, 4.6):
            chimney(x, 15.6, 14.0, 20.4, False)

# ── The corner towers ──────────────────────────────────────────────────────────────────────────────────────────────
for sx in (-1, 1):
    for sz in (-1, 1):
        cx, cz = sx * (TX0 + TX1) / 2, sz * (TZ0 + TZ1) / 2
        for k in range(4):
            g = k * 90
            out = (g == 0 and sz > 0) or (g == 180 and sz < 0) or (g == 90 and sx > 0) or (g == 270 and sx < 0)
            with at(g, cx, cz):
                with at(0, 0, 4.15 if k % 2 else 4.2):
                    L = 8.4 if k % 2 else 8.3
                    rect("plaster", -L / 2, L / 2, 0.3 if out else F, 17.0, RN, 0)
                    if out:
                        bx("sillares", -L / 2, L / 2, F, 0.3, 0, 0.16, GN, "xXZY")
                        rect("glass", -0.45, 0.45, -2.5, -1.5, GL * 0.8, 0.2)
                        low(0); main_(0); small(0, 10.2)
                        bx("plaster", -L / 2, L / 2, 4.25, 4.55, 0, 0.12, TR, "ZyYxX")
                    for s in (-1, 1):
                        bx("plaster", s * (L / 2 - 0.6) - 0.6, s * (L / 2 - 0.6) + 0.6, 0.3, 16.3, 0, 0.09, TR, "xXZ")
                        bx("plaster", s * 2.0 - 0.55, s * 2.0 + 0.55, 13.6, 15.6, 0, 0.03, RN * 0.9, "Z")
                        disc("plaster", s * 2.0, 15.6, 0.55, RN * 0.9, 0.03, 10)
                    bx("plaster", -L / 2, L / 2, E - 0.55, E, 0, 0.2, TR, "xXyYZ")
                    bx("plaster", -L / 2, L / 2, 12.9, 13.15, 0, 0.12, TR, "xXyYZ")
                    small(0, 13.8, 1.0, 1.6)
                    cornice(L, 17.0, 0.5, ends=0.5)
        S = lambda r: rc(cx - r - 0.05, cx + r + 0.05, cz - r, cz + r)  # noqa: E731
        pr = [(4.7, 17.0), (4.15, 17.45), (3.75, 18.3), (3.45, 19.3), (3.3, 20.1)]
        for (r0, y0), (r1, y1) in zip(pr, pr[1:]):
            loop("slate", S(r0), y0, S(r1), y1, [SL * c for c in (0.98, 1.05, 1.02, 0.95)], "out")
        loop("lead", S(3.3), 20.1, S(3.62), 20.2, SL * 1.2, "out")
        loop("lead", S(3.62), 20.2, S(3.62), 20.45, SL * 1.35, "out")
        pr = [(3.62, 20.45), (2.9, 20.95), (2.3, 21.75), (2.0, 22.3)]
        for (r0, y0), (r1, y1) in zip(pr, pr[1:]):
            loop("slate", S(r0), y0, S(r1), y1, [SL * c for c in (0.94, 1.0, 0.98, 0.9)], "up")
        deck("lead", S(2.0), 22.3, SL * 1.25)
        for s in (-1, 1):
            for t in (-1, 1):
                limb("lead", (cx + s * 4.1, 17.5, cz + t * 4.1), (cx + s * 3.3, 20.1, cz + t * 3.3), 0.11, 0.11, SL * 1.25, 4)
        for k in range(4):                                           # the round dormers
            with at(k * 90, cx, cz):
                for r, w, c, m in ((1.12, 3.92, SL * 1.2, "lead"), (0.82, 3.96, SL * 0.75, "lead"), (0.62, 4.0, GL, "glass")):
                    disc(m, 0, 18.75, r, c, w, 12)
                bx("lead", -1.12, 1.12, 17.6, 18.75, 3.0, 3.9, SL * 1.1, "xXZ")
                for a in range(6):
                    p, q = math.pi * a / 6, math.pi * (a + 1) / 6
                    A, B_ = (1.12 * math.cos(p), 18.75 + 1.12 * math.sin(p)), (1.12 * math.cos(q), 18.75 + 1.12 * math.sin(q))
                    add("lead", [(*A, 3.92), (*B_, 3.92), (*B_, 2.6), (*A, 2.6)], SL * 1.15, ((A[0] + B_[0]) / 2, (A[1] + B_[1]) / 2 - 18.75, 0))
                bx("madera", -0.04, 0.04, 18.15, 19.35, 4.0, 4.05, SH, "Z")
        for r0, r1, y0, y1 in ((0.55, 0.45, 22.3, 22.6), (0.22, 0.5, 22.6, 23.2), (0.5, 0.2, 23.2, 23.6), (0.32, 0.05, 23.6, 24.4)):
            prism("stone", r0, r1, y0, y1, GN * 1.15, 8, cx, cz)
        # the narrow body beside the tower on the long front
        x0, x1 = sorted((sx * 46.9, sx * TX0))
        with at(0 if sz > 0 else 180, (x0 + x1) / 2, sz * ZF):
            L = x1 - x0
            face(L, F, 12.0, [0], corner=False)
            small(0, 9.9, 0.95, 1.2)
            bx("plaster", -L / 2, L / 2, E - 0.5, E, 0, 0.2, TR, "xXyYZ")
            cornice(L, 12.0, 0.45, ends=0.4)
            for s in (-1, 1):
                with at(s * 90, s * L / 2, -3.6):
                    rect("plaster", -3.6, 3.6, E - 1, 12.0, RN, 0)
                    cornice(7.2, 12.0, 0.45)
            hiproof(-L / 2 - 0.45, L / 2 + 0.45, -7.6, 0.45, 12.0, 2.6)

# ── Chimneys ───────────────────────────────────────────────────────────────────────────────────────────────────────
for z in (ZR, -ZR):
    for x in (-44, -35.5, -27, -19, 19, 27, 35.5, 44):
        chimney(x + rng.uniform(-0.8, 0.8), z - math.copysign(1.1, z), 13.6, 17.4)
for x in (-XR + 1.1, XR - 1.1, -XM + 1.1, XM - 1.1):
    for z in (-9.5, 0.6, 9.0):
        chimney(x, z + rng.uniform(-0.8, 0.8), 13.6, 17.4, False)

# ── The gallery over the west moat ─────────────────────────────────────────────────────────────────────────────────
GX0, GX1, GZ0, GZ1 = -68.6, -XF, 13.0, 19.1
for a, b, ex in (((GX1, GZ0), (GX0, GZ0), 0), ((GX0, GZ1), (GX1, GZ1), 1)):
    with side(a, b):
        L = GX1 - GX0
        o = op(0.3 * (1 if ex else -1), 5.4, F, 3.6, 1.6)
        wall("plaster", -L / 2, L / 2, F, E, RN, 0, [o], n=6)
        recess("plaster", o, 3.05, RN * 1.0, RN, 0, 1.0, pane=False, n=6)
        for y in np.arange(0.9, 4.2, 0.55):                          # rustication
            for s in (-1, 1):
                bx("plaster", *sorted((o[0] + s * 2.95, s * L / 2)), y, y + 0.44, 0, 0.1, TR, "xXyYZ")
        for y in (4.3, 5.1):
            bx("stone", -L / 2, L / 2, y, y + 0.16, 0, 0.18, GN * 1.1, "yYZ")
        cornice(L, E)
        for k, u in enumerate((-4.0, 0.0, 4.0)):
            for s in (-1, 1):
                bx("plaster", u + s * 2.0 - 0.4, u + s * 2.0 + 0.4, 5.26, E - 0.75, 0, 0.1, TR, "xXZ")
            w, h = (1.5, 1.7) if k == 1 else (0.6, 0.9)
            pane(u, 5.6 if k == 1 else 5.9, w, h)
            disc("madera", u, 7.75 if k == 1 else 7.8, 0.62 if k == 1 else 0.33, SH, 0.045, 10)
hiproof(GX0 - 0.3, GX1 + 4, GZ0 - 0.45, GZ1 + 0.45, E, 1.5, SL * 1.05)
with side((GX0, GZ0), (GX0, GZ1)):
    rect("plaster", -3.05, 3.05, 0, E, RN, 0)

# ── The moat ───────────────────────────────────────────────────────────────────────────────────────────────────────
MO = [(-66.0, -35.4), (-47.0, -35.4), (-44.5, -33.4), (-20.0, -33.4), (-17.0, -35.4), (16.5, -35.4), (19.5, -33.4), (46.5, -33.4), (49.0, -35.4),
      (66.8, -35.4), (66.8, -20.5), (65.0, -18.0), (65.0, 16.0), (66.8, 18.5), (66.8, 33.8), (47.0, 33.8), (44.0, 32.1), (20.0, 32.1), (15.5, 33.8),
      (-15.5, 33.8), (-20.0, 32.1), (-45.0, 32.1), (-47.5, 33.8), (-66.0, 33.8), (-66.0, 19.0), (-64.8, 17.0), (-64.8, -14.0), (-68.0, -18.0), (-68.0, -33.4)]
PL = [(-TX1, -TZ1), (-46.9, -TZ1), (-46.9, -ZF), (-PX, -ZF), (-PX, -PZ), (PX, -PZ), (PX, -ZF), (46.9, -ZF), (TX0, -ZF), (TX0, -TZ1), (TX1, -TZ1),
      (TX1, -TZ0), (XF, -TZ0), (XF, TZ0), (TX1, TZ0), (TX1, TZ1), (TX0, TZ1), (TX0, ZF), (PX, ZF), (PX, PZ), (-PX, PZ), (-PX, ZF), (-TX0, ZF),
      (-TX0, TZ1), (-TX1, TZ1), (-TX1, TZ0), (-XF, TZ0), (-XF, -TZ0), (-TX1, -TZ0)]
PL[1] = (-TX0, -TZ1); PL[2] = (-TX0, -ZF)
deck("suelo", MO, F, SD, holes=[PL])
GAPS = [(0, -35.4, 3.0), (0, 33.8, 3.0), (-64.8, -1.0, 2.6), (-65.4, 16.0, 3.4)]
IV = np.array((0.27, 0.36, 0.19))
MO = MO[::-1]                                                        # seen from the forecourt
n = len(MO)
for i in range(n):
    a, b = np.array(MO[i]), np.array(MO[(i + 1) % n])
    L = float(np.hypot(*(b - a)))
    with side(tuple(a), tuple(b)):
        cuts = [(-L / 2, L / 2)]
        rect("sillares", -L / 2, L / 2, F, 0.1, GN * 0.95, 0)          # (seen only where the ground falls away)
        for gx, gz, hw in GAPS:
            t = float(np.dot(np.array((gx, gz)) - a, (b - a) / L))
            d = abs(float(np.cross((b - a) / L, np.array((gx, gz)) - a)))
            if d < 1.2 and -hw < t < L + hw:
                u = t - L / 2
                cuts = [q for p in cuts for q in ((p[0], min(p[1], u - hw)), (max(p[0], u + hw), p[1])) if q[1] - q[0] > 0.1]
        from archkit import put
        q = put(np.array([(0, 0, 0), (0, 0, 1.0)]))
        for u0, u1 in cuts:
            bx("sillares", u0, u1, 0, 0.75, 0, 0.6, GN, "xXzZ")
            bx("sillares", u0 - 0.05, u1 + 0.05, 0.75, 0.95, -0.08, 0.68, GN * 1.08, "xXzZyY")
        add("sillares", [(-L / 2, F, 0), (L / 2, F, 0), (L / 2, 0.1, 0), (-L / 2, 0.1, 0)], GN * 0.9, (0, 0, -1))
        if (i * 7) % 3 != 1:                                          # ivy on the inner face
            m = max(1, round(L / 4))
            for k in range(m):
                u0, u1 = -L / 2 + L * k / m, -L / 2 + L * (k + 1) / m
                h = rng.uniform(1.2, 3.2)
                c = IV * rng.uniform(0.85, 1.15)
                P = [(u0, 0.7, -0.05), (u1, 0.7, -0.05), (u1, 0.35, -0.6), (u0, 0.35, -0.6), (u0, 0.7 - h, -0.12), (u1, 0.7 - h, -0.12)]
                if all(not (abs((u0 + u1) / 2 + L / 2 - np.dot(np.array((g[0], g[1])) - a, (b - a) / L)) < g[2] + 1.5 and
                            abs(np.cross((b - a) / L, np.array((g[0], g[1])) - a)) < 1.5) for g in GAPS):
                    add("jardin", P[:4], c * 1.1, (0, 1, -0.5)); add("jardin", [P[3], P[2], P[5], P[4]], c * 0.85, (0, 0, -1))


def bridge(ang, x, z, L, hw):
    """A granite bridge of two arches, along w from the palace (w = 0) to the outer wall (w = L)."""
    with at(ang, x, z):
        for s in (-1, 1):
            with at(s * 90, s * hw, L / 2):
                al = [op(u, 2.0, F, -1.0, 1.0) for u in (-L / 4, L / 4)]
                wall("sillares", -L / 2, L / 2, F, 0.05, GN, 0, al, n=4)
                bx("sillares", -L / 2, L / 2, -0.25, 0.08, 0, 0.15, GN * 1.08, "yYZ")
                for o in al:
                    recess("sillares", o, hw, GN * 0.75, GN, 0, 1.0, pane=False, n=4)
                m = max(6, round(L / 0.45))
                for k in range(m + 1):
                    u = -L / 2 + L * k / m
                    if k in (0, m):
                        bx("stone", u - 0.25, u + 0.25, 0, 1.15, -0.45, 0.02, GN * 1.05, "xXzZY")
                        prism("stone", 0.2, 0.05, 1.15, 1.6, GN * 1.05, 6, u, -0.22)
                    else:
                        bx("hierro", u - 0.025, u + 0.025, 0.1, 1.0, -0.24, -0.19, IR, "xXzZ")
                bx("hierro", -L / 2, L / 2, 0.95, 1.02, -0.26, -0.17, IR, "zZY")
        add("empedrado", [(-hw, 0.06, 0), (hw, 0.06, 0), (hw, 0.06, L), (-hw, 0.06, L)], (0.70, 0.685, 0.65), (0, 1, 0))


bridge(0, 0, PZ, 33.8 - PZ + 0.5, 2.7)
bridge(180, 0, -PZ, 35.4 - PZ + 0.5, 2.7)
bridge(-90, -XF, -1.0, 64.8 - XF + 0.5, 2.3)
for x, z in ((-6.4, 36.6), (7.6, 36.6), (-68.4, -5.6)):              # the sentry boxes
    with at(0 if z > 0 else -90, x, z):
        prism("plaster", 0.85, 0.62, 0, 2.5, RN, 4, caps="")
        prism("plaster", 0.85, 0.75, 2.5, 2.7, TR, 4)
        prism("plaster", 0.6, 0.1, 2.7, 3.05, TR, 4)
        rect("glass", -0.32, 0.32, 0.1, 2.0, RN * 0.35, 0.84)

save("Q1368571", footprint=[(-69.8, -37.2), (68.6, -37.2), (68.6, 38.2), (-69.8, 38.2)], vary=0.06)
