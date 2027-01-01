"""
Wieskirche — Pilgrimage Church of the Scourged Saviour on the Wies (Q156675), Steingaden, Bavaria — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Dominikus Zimmermann (1685–1766), with his brother Johann Baptist Zimmermann (1680–1758) for the
frescoes and stucco, 1745–1754; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 49867155 (the church): long axis at 88.5°, so the curved west façade faces 268.5°. Oval nave
  with its ambulatory 27.5 m wide (flat sides between the «transept» pilasters) and about 33 m long, the
  semicircular narthex of the west façade (radius 7.9 m, its apex 21.9 m west of the centre of the oval), the
  long choir 14.6 m wide reaching 32.5 m east of the centre, the tower (way 680768258, 6.2 × 6.4 m) at its
  north-east end with a sacristy beside it.
- de.wikipedia: inner length 54 m, nave 29 × 25 m, vault 20.6 m (nave) and 16.3 m (choir); the east tower;
  the abbots' summer house (Prälatenhaus) east of the tower.
- Heights measured on near-side photos from the north (Wikimedia Commons «Wieskirche Ansicht.JPG»,
  «Wieskirche1.JPG», scaled by the OSM length, ±7 %): nave cornice 16.4 m, roof break 21.3 m, ridge 29 m; choir
  cornice 15 m, ridge 22 m; façade gable 24.5 m with its finial to 26 m; tower shaft to 22 m, belfry with the
  clocks to 29.8 m, onion dome to 35 m, lantern, small onion, ball and cross to 40.5 m.
- Prälatenhaus: OSM ways 238039730 and 470769256 together, a U open to the east; three rows of windows,
  eaves at 11.2 m, hipped roofs (photo «Steingaden - Wieskirche u Pfarramt v O, Mauer 01.JPG»).
- The square with the picnic tables south of the church and its five trees (OSM nodes 1327368385x–86x), the
  forecourt before the west front, the meadow around; the farm Wies 11 (OSM way 167805613: house and barn) and
  its barn (way 238039735) south-east of the church.
Pale pink-cream render with white architectural members (pilasters, cornices, window frames), gilt capitals on
the half-columns of the façade, red-brown tile roofs, a green copper onion dome.

Axes (docs/MODEL_SPEC.md): +Y up, the west façade faces +Z, +X to the south (heading − 90° = 178.5°),
origin on the ground in the centre of the oval nave.

Simplified: the stucco of the pediments and capitals, the houses beside the church (from photographs and OSM outlines).

    python model_sources/Q156675_wieskirche.py   -> models/Q156675/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, deck, limb, op, save, up  # noqa: E402

FOUND = -3.0


# ── Plan and heights ─────────────────────────────────────────────────────────
NB, NA, NN = 13.75, 16.5, 2.5          # half-width (x), half-length (z), exponent
NAVE_EAVE, NAVE_KINK, NAVE_RIDGE = 16.4, 21.3, 29.0


def nave_xy(t):
    c, s = math.cos(t), math.sin(t)
    return (NB * math.copysign(abs(c) ** (2 / NN), c), NA * math.copysign(abs(s) ** (2 / NN), s))


def nave_normal(x, z):
    gx = NN / NB * abs(x / NB) ** (NN - 1) * math.copysign(1, x)
    gz = NN / NA * abs(z / NA) ** (NN - 1) * math.copysign(1, z)
    L = math.hypot(gx, gz) or 1
    return gx / L, gz / L


def nave_ring(n, d=0.0):
    pts = []
    for t in np.linspace(0, 2 * math.pi, n, endpoint=False):
        x, z = nave_xy(t)
        nx, nz = nave_normal(x, z)
        pts.append((x + d * nx, z + d * nz))
    return pts


def nave_at(side, z):
    """Point on the nave wall at z on side +1 (south, +x) or −1, and its outward normal."""
    x = side * NB * max(0.0, 1 - abs(z / NA) ** NN) ** (1 / NN)
    return x, z, nave_normal(x, z)


NR, NZ0 = 7.9, 14.0                     # radius and centre (z) of the narthex


def narthex_pt(phi, d=0.0):
    """phi: angle from +z (the axis), positive towards +x."""
    r = NR + d
    return r * math.sin(phi), NZ0 + r * math.cos(phi), math.sin(phi), math.cos(phi)


CH_EAVE = 15.0
CHOIR = [(-7.35, -11.0), (7.3, -11.0), (7.3, -29.0), (4.5, -32.5), (-5.2, -32.5), (-7.35, -29.1)]
TX0, TX1, TZ0, TZ1 = -5.2, 1.0, -37.1, -30.6       # the tower
TOWER_TOP = 22.0
PRAL = [(-14.4, -38.0), (12.7, -38.0), (12.7, -54.9), (2.9, -54.9), (2.9, -47.4), (-4.7, -47.4), (-4.7, -54.9),
        (-14.4, -54.9)]
FOOTPRINT = [(-18.0, 31.0), (18.0, 31.0), (18.0, 3.0), (31.0, 3.0), (31.0, -31.0), (38.25, -31.0),
             (38.25, -28.1), (53.7, -28.1), (53.7, -14.5), (66.7, -14.5), (66.7, -28.6), (54.25, -28.6),
             (54.25, -57.7), (38.25, -57.7), (38.25, -31.1), (18.0, -31.1), (18.0, -58.0), (-18.0, -58.0)]
MEADOW = [(-18.0, 31.0), (18.0, 31.0), (18.0, 3.0), (31.0, 3.0), (31.0, -31.0), (18.0, -31.0), (18.0, -58.0),
          (-18.0, -58.0)]
TREES = [  # (x, z, height, crown) — OSM nodes 13273683857–61 (the square south of the church)
    (20.5, -5.3, 14, 10), (21.4, -12.5, 13, 9), (22.9, -18.7, 15, 10), (15.7, -20.8, 12, 8), (28.5, -28.2, 13, 9),
]


# ── Drawing with archkit ─────────────────────────────────────────────────────
QID = "Q156675"
C3 = lambda *c: np.array(c, float)                              # noqa: E731
RN = np.random.default_rng(1754)
WH, PK = C3(0.93, 0.915, 0.875), C3(0.905, 0.835, 0.745)        # white members, pale pink-cream panels
OC, GD = C3(0.80, 0.62, 0.32), C3(0.86, 0.66, 0.26)             # ochre and gilding
GLS, LEAD = C3(0.17, 0.19, 0.22), C3(0.62, 0.62, 0.60)
TL, TF = C3(0.50, 0.265, 0.19), C3(0.68, 0.34, 0.21)            # the old church tiles, the newer ones of the farm
CU, WD = C3(0.36, 0.47, 0.43), C3(0.30, 0.235, 0.18)


def facing(x, z, nx, nz):
    return at(math.degrees(math.atan2(nx, nz)), x, z)


def lights(u, w, y0, y1, r, w_=0.03):
    """The leaded panes: a grid of thin bars over the glass."""
    n, m = max(2, int(round(w / 0.42))), max(2, int(round((y1 - y0) / 0.62)))
    for i in range(1, n):
        q = u - w / 2 + w * i / n
        A.rect("plaster", q - 0.02, q + 0.02, y0, y1 - r + math.sqrt(max(0, r * r - (q - u) ** 2)) if r else y1, LEAD, w_)
    for j in range(1, m):
        y = y0 + (y1 - y0) * j / m
        if y < y1 - r:
            A.rect("plaster", u - w / 2, u + w / 2, y - 0.02, y + 0.02, LEAD, w_)


def wnd(u, w, y0, y1, orn=True, fr=WH, bars=True, r=None):
    """A tall round-headed window in its moulded frame, painted scrolls over and under it."""
    r = w / 2 if r is None else r
    o = op(u, w, y0, y1, r)
    A.flat("glass", A.shape(o, 0.0, 6), GLS * RN.uniform(0.85, 1.2), 0.06)
    band("plaster", o, 0.2, fr, 0.15, n=6)
    if bars:
        lights(u, w, y0, y1, r, 0.085)
    bx("plaster", u - w / 2 - 0.28, u + w / 2 + 0.28, y0 - 0.24, y0, 0, 0.26, fr, "xXyYZ")
    if orn:
        A.bar("plaster", (u - w * 0.42, y1 + 0.42), (u, y1 + 0.72), 0.13, OC * 1.1, 0.07); A.bar("plaster", (u, y1 + 0.72), (u + w * 0.42, y1 + 0.42), 0.13, OC * 1.1, 0.07)
        A.disc("plaster", u, y1 + 0.75, 0.2, OC * 1.12, 0.08, 7)


def eye(u, y, a, b, lobes=0.0, n=20, fr=WH):
    """An oval or quatrefoil light."""
    k = lambda t: 0.74 + 0.34 * abs(math.cos(2 * t)) ** 0.55 if lobes > 0.1 else 1.0                 # noqa: E731
    f = lambda t, g: (u + (a * k(t) + g) * math.cos(t), y + (b * k(t) + g) * math.sin(t))           # noqa: E731
    T = np.linspace(0, 2 * math.pi, n + 1)
    A.flat("glass", [f(t, 0) for t in T[:-1]], GLS, 0.06); A.strip("plaster", [f(t, 0) for t in T], [f(t, 0.2) for t in T], fr, 0.15)
    A.rect("plaster", u - 0.02, u + 0.02, y - b * 0.9, y + b * 0.9, LEAD, 0.085); A.rect("plaster", u - a * 0.9, u + a * 0.9, y - 0.02, y + 0.02, LEAD, 0.085)


def panel(u0, u1, y0, y1, c=PK, w=0.045):
    """A field of the paler colour with cut-in corners and its white fillet."""
    q = 0.35
    P = [(u0 + q, y0), (u1 - q, y0), (u1 - q, y0 + q), (u1, y0 + q), (u1, y1 - q), (u1 - q, y1 - q), (u1 - q, y1), (u0 + q, y1), (u0 + q, y1 - q), (u0, y1 - q), (u0, y0 + q), (u0 + q, y0 + q)]
    A.flat("plaster", P, c * RN.uniform(0.985, 1.01), w)


def pil(u, w, y0, y1, d=0.3):
    """A pilaster: plinth, shaft with its sunk field, capital."""
    bx("plaster", u - w / 2 - 0.12, u + w / 2 + 0.12, y0, y0 + 1.3, 0, d + 0.14, WH * 0.97, "xXYZ")
    bx("plaster", u - w / 2, u + w / 2, y0 + 1.3, y1 - 0.9, 0, d, WH, "xXZ")
    A.rect("plaster", u - w / 2 + 0.18, u + w / 2 - 0.18, y0 + 1.7, y1 - 1.3, PK, d + 0.02)
    for a, b, e in ((0.9, 0.78, 0.08), (0.78, 0.3, 0.02), (0.3, 0.0, 0.16)):
        bx("plaster", u - w / 2 - e, u + w / 2 + e, y1 - a, y1 - b, 0, d + e, WH * (1.02 if e > 0.05 else 0.98), "xXyYZ")


CORN = [(0.0, -1.5), (0.12, -1.45), (0.12, -1.3), (0.04, -1.28), (0.04, -0.75), (0.2, -0.68), (0.2, -0.5), (0.5, -0.38), (0.62, -0.1), (0.66, 0.0)]


def along(R, y0, y1, prof, mat, c, skip=lambda x, z: False, close=True):
    """Walls and mouldings along the ring R of points (x, z)."""
    P = R if A.ring_area(R) > 0 else R[::-1]
    P = [p for p in P]
    n = len(P)
    if prof is None:
        for i in range(n if close else n - 1):
            a, b = P[i], P[(i + 1) % n]
            if skip((a[0] + b[0]) / 2, (a[1] + b[1]) / 2):
                continue
            nn = (b[1] - a[1], 0, a[0] - b[0])
            for q0, q1, k in ((y0, 0.0, 0.8), (0.0, 1.3, 0.93), (1.3, y1, 1.0)):
                add(mat, [(a[0], q0, a[1]), (b[0], q0, b[1]), (b[0], q1, b[1]), (a[0], q1, a[1])], c * k, nn)
    else:
        A.mould(mat, P, [(d, y1 + y) for d, y in prof], c, skip=[i for i in range(n) if skip((P[i][0] + P[(i + 1) % n][0]) / 2, (P[i][1] + P[(i + 1) % n][1]) / 2)])


def tiles(lo, hi, c, rows=4, closed=False):
    """A tiled slope between two lines of points, in strips of slightly different tone."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = len(lo)
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        for k in range(rows):
            f, g = k / rows, (k + 1) / rows
            P = [lo[i] + (hi[i] - lo[i]) * f, lo[j] + (hi[j] - lo[j]) * f, lo[j] + (hi[j] - lo[j]) * g, lo[i] + (hi[i] - lo[i]) * g]
            up("teja", P, c * RN.uniform(0.92, 1.08))


def dormer(x, y, z, ang, s=1.0, c=TL):
    with at(ang, x, z, y):
        bx("plaster", -0.42 * s, 0.42 * s, -0.8 * s, 0.7 * s, -1.6 * s, 0, WH * 0.96, "xXZ"); A.rect("glass", -0.28 * s, 0.28 * s, 0.0, 0.55 * s, GLS, 0.02)
        for q in (-1, 1):
            up("teja", [(q * 0.62 * s, 0.6 * s, 0.2), (0, 1.1 * s, 0.2), (0, 1.1 * s, -2.4 * s), (q * 0.62 * s, 0.6 * s, -1.7 * s)], c * 0.9)
        A.flat("plaster", [(-0.5 * s, 0.65 * s), (0.5 * s, 0.65 * s), (0, 1.05 * s)], WH * 0.96, 0.1)


def pinecone(x, y, z, s=1.0):
    A.prism("plaster", 0.3 * s, 0.24 * s, y, y + 0.5 * s, WH, 6, x, z); A.lat("gilt", [(0.12 * s, 0), (0.34 * s, 0.25 * s), (0.3 * s, 0.6 * s), (0.12 * s, 0.95 * s), (0, 1.1 * s)], GD, 8, x, z, y + 0.5 * s)


# ── The nave ─────────────────────────────────────────────────────────────────
def nave():
    R = nave_ring(80)
    inn = lambda x, z: (x * x + (z - NZ0) ** 2 < (NR - 0.6) ** 2) or (abs(x) < 7.0 and z < -11)          # noqa: E731
    along(R, FOUND, NAVE_EAVE - 1.4, None, "plaster", WH, inn)
    along(nave_ring(80), 0, NAVE_EAVE, CORN, "plaster", WH, inn)
    along(nave_ring(80), 0, 1.35, [(0.0, -4.0), (0.22, -4.0), (0.22, -0.2), (0.1, 0.0), (0.0, 0.05)], "plaster", WH * 0.94, inn)
    for s in (-1, 1):
        for z in (-13.0, -4.7, 4.7, 12.6):
            x, z_, (nx, nz) = nave_at(s, z)
            with facing(x, z_, nx, nz):
                pil(0, 1.35, 0, NAVE_EAVE - 1.3)
        for z0, pair in ((-9.2, True), (9.2, True)):            # two tall windows and the quatrefoil above
            for dz in (-1.75, 1.75):
                x, z_, (nx, nz) = nave_at(s, z0 + dz)
                with facing(x, z_, nx, nz):
                    wnd(0, 1.45, 4.4, 10.2); panel(-1.0, 1.0, 1.9, 3.7)
            x, z_, (nx, nz) = nave_at(s, z0)
            with facing(x, z_, nx, nz):
                eye(0, 12.6, 1.0, 1.0, 0.17, 32)
        for dz in (-2.9, 2.9):                                  # the flat middle bay: two windows, three lights above
            x, z_, (nx, nz) = nave_at(s, dz)
            with facing(x, z_, nx, nz):
                wnd(0, 1.6, 4.2, 10.4); panel(-1.1, 1.1, 1.8, 3.6)
        x, z_, (nx, nz) = nave_at(s, 0.0)
        with facing(x, z_, nx, nz):
            eye(0, 12.5, 0.85, 1.25, 0.05, 20)
            for u in (-1.6, 1.6):
                eye(u, 12.4, 0.5, 0.85, 0.0, 16)
            panel(-1.75, 1.75, 4.4, 10.2)
            if s > 0:                                           # the sundial of the south wall
                A.rect("plaster", -1.6, 1.6, 6.3, 9.3, WH * 1.03, 0.07)
                for k in range(11):
                    a = math.pi + (k + 0.5) * math.pi / 11
                    A.bar("plaster", (0, 9.0), (1.45 * math.cos(a) * 1.02, 9.0 + 2.4 * math.sin(a)), 0.035, C3(0.35, 0.33, 0.38), 0.09)
                for p, q in (((-1.6, 6.3), (1.6, 6.3)), ((-1.6, 9.3), (1.6, 9.3)), ((-1.6, 6.3), (-1.6, 9.3)), ((1.6, 6.3), (1.6, 9.3))):
                    A.bar("plaster", p, q, 0.1, OC, 0.09)
                limb("hierro", (0, 9.0, 0.05), (0, 7.6, 0.9), 0.03, 0.02, C3(0.2, 0.2, 0.2), 4)
    # the great roof: flared eaves, the steep lower slope, the break, the hipped top with its short ridge
    n = 28
    T = np.linspace(0, 2 * math.pi, n, endpoint=False) + math.pi / n
    e0, e1, kk, k2, top = [], [], [], [], []
    for t in T:
        x, z = nave_xy(t)
        nx, nz = nave_normal(x, z)
        e0.append((x + 0.95 * nx, NAVE_EAVE - 0.05, z + 0.95 * nz)); e1.append((x - 0.5 * nx, NAVE_EAVE + 1.4, z - 0.5 * nz))
        kk.append((x - 3.3 * nx, NAVE_KINK, z - 3.3 * nz)); k2.append((x - 3.2 * nx, NAVE_KINK + 0.22, z - 3.2 * nz)); top.append((0.0, NAVE_RIDGE, float(np.clip(z * 0.75, -4.6, 4.6))))
    tiles(e0, e1, TL, 1, True); tiles(e1, kk, TL * 0.98, 4, True); tiles(kk, k2, TL * 0.7, 1, True); tiles(k2, top, TL * 1.02, 6, True)
    limb("teja", (0, NAVE_RIDGE, -4.7), (0, NAVE_RIDGE, 4.7), 0.2, 0.2, TL * 0.8, 6)
    for s in (-1, 1):
        for z, y, xin, k in ((-5.6, 18.9, 11.8, 0.8), (5.6, 18.9, 11.8, 0.8), (0.0, 22.9, 9.5, 0.7)):
            dormer(s * xin, y, z, 90 * s, k)
    for z in (-4.5, 4.5):
        limb("hierro", (0, NAVE_RIDGE, z), (0, NAVE_RIDGE + 3.4, z), 0.05, 0.02, C3(0.3, 0.3, 0.3), 5)


def facade():
    R = [(NR * math.sin(a), NZ0 + NR * math.cos(a)) for a in np.linspace(-math.pi * 0.62, math.pi * 0.62, 49)]
    R = R[::-1] if A.ring_area(R) < 0 else R
    out = lambda x, z: False                                    # noqa: E731
    along(R, FOUND, NAVE_EAVE - 1.4, None, "plaster", WH, out, close=False)
    C = [(NR * math.sin(a), NZ0 + NR * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 73)[:-1]]
    back = lambda x, z: math.atan2(abs(x), z - NZ0) > math.pi * 0.62      # noqa: E731
    along(C, 0, NAVE_EAVE, CORN, "plaster", WH, back); along(C, 0, 1.35, [(0.0, -4.0), (0.25, -4.0), (0.25, -0.2), (0.12, 0.0), (0.0, 0.05)], "plaster", WH * 0.94, back)
    for s in (-1, 1):
        for g in ((17, 25), (59, 67)):                          # the coupled columns, their pedestals and the break of the entablature
            for a in g:
                x, z, nx, nz = narthex_pt(math.radians(a * s), 0.35)
                with facing(x, z, nx, nz):
                    bx("plaster", -0.62, 0.62, FOUND, 2.35, -0.6, 0.62, WH * 0.97, "xXZ"); bx("plaster", -0.72, 0.72, 2.35, 2.6, -0.6, 0.72, WH, "xXyYZ"); A.rect("plaster", -0.4, 0.4, 0.6, 2.0, PK, 0.635)
                    A.lat("plaster", [(0.62, 2.6), (0.62, 2.75), (0.5, 2.95), (0.45, 3.1), (0.45, 6.0), (0.39, 13.3)], WH, 14)
                    A.lat("gilt", [(0.6, 2.62), (0.6, 2.8), (0.5, 2.9)], OC, 12); A.lat("gilt", [(0.4, 13.25), (0.5, 13.35), (0.42, 13.5), (0.55, 13.9), (0.66, 14.3), (0.72, 14.42)], GD, 12)
                    for k in range(8):
                        t = k * math.pi / 4
                        A.ball("gilt", 0.55 * math.sin(t), 14.05, 0.55 * math.cos(t), 0.13, GD, 5)
                    bx("plaster", -0.72, 0.72, 14.42, 14.6, -0.7, 0.72, WH, "xXyYZ")
            am = (g[0] + g[1]) / 2 * s
            x, z, nx, nz = narthex_pt(math.radians(am), 0.0)
            with facing(x, z, nx, nz):
                for a, b, e in ((14.6, 14.8, 0.1), (14.8, 15.6, 0.0), (15.6, 15.9, 0.2), (15.9, 16.25, 0.5), (16.25, 16.45, 0.62)):
                    bx("plaster", -1.25 - e, 1.25 + e, a, b, -0.4, 1.1 + e, WH * (1.02 if e else 0.98), "xXyYZ")
                # the attic piece with its little curved head and pine cone
                bx("plaster", -1.1, 1.1, 16.45, 18.0, -0.6, 0.75, WH, "xXzZY"); A.rect("plaster", -0.75, 0.75, 16.75, 17.75, PK, 0.77)
                P = [(-1.35, 18.0), (1.35, 18.0), (1.35, 18.2), (0.95, 18.5), (0.45, 18.95), (0, 19.05), (-0.45, 18.95), (-0.95, 18.5), (-1.35, 18.2)]
                A.flat("plaster", P, WH * 1.02, 0.95)
                for (a, b), (c, d) in zip(P[1:], P[2:]):
                    up("plaster", [(a, b, 0.95), (c, d, 0.95), (c, d, -0.7), (a, b, -0.7)], WH)
                pinecone(0, 19.0, 0.2, 1.15)
    x, z, nx, nz = narthex_pt(0.0)
    with facing(x, z, nx, nz):                                  # the middle bay: portal, window, cartouche
        o = op(0, 2.3, 0.45, 4.3, 0.8)
        A.flat("madera", A.shape(o, 0.0, 6), C3(0.27, 0.18, 0.12), 0.1); band("plaster", o, 0.42, WH * 0.98, 0.22, n=6); bx("madera", -0.05, 0.05, 0.45, 4.2, 0, 0.16, C3(0.2, 0.13, 0.09), "xXZ")
        for q in (-0.6, 0.6):
            for a, b in ((0.7, 1.9), (2.1, 3.4)):
                bx("madera", q - 0.36, q + 0.36, a, b, 0, 0.14, C3(0.33, 0.22, 0.15), "xXyYZ")
        A.cornice("plaster", -1.9, 1.9, 4.75, 0.35, 0.45, WH, ends=True); wnd(0, 1.7, 6.0, 11.2); eye(0, 13.0, 0.85, 0.6)
        scroll = [(0, 5.4, 0, 5.7, 0.3, 0.25, 1.0), (-0.3, 5.4, -1.0, 5.25, 0.14, 0.07, 0.7), (0.3, 5.4, 1.0, 5.25, 0.14, 0.07, 0.7)]
        A.relief("plaster", -1.1, 1.1, 5.1, 5.95, 0.05, OC * 1.1, scroll, 0.15, 0.12)
        for k in range(4):
            bx("losas", -3.6 + 0.35 * k, 3.6 - 0.35 * k, FOUND if k == 0 else 0, 0.11 * (k + 1), 0, 2.6 - 0.45 * k, C3(0.68, 0.66, 0.62), "xXZY")
    for s in (-1, 1):
        for a, w in ((42, 1.55), (84, 1.45)):
            x, z, nx, nz = narthex_pt(math.radians(a * s))
            with facing(x, z, nx, nz):
                wnd(0, w, 4.6, 10.6); eye(0, 12.7, 0.62, 0.9, 0.0); panel(-1.0, 1.0, 2.0, 4.0)
                if a == 42:
                    o = op(0, 1.3, 0.3, 3.0, 0.65)
                    A.flat("madera", A.shape(o, 0.0, 6), C3(0.25, 0.17, 0.12), 0.11); band("plaster", o, 0.25, WH, 0.2, n=6)
    # the roof behind the gable, its ridge running into the great roof
    lo, hi = [], []
    zg = NZ0 + NR - 0.9
    for a in np.linspace(-math.pi * 0.6, math.pi * 0.6, 21):
        x, z = math.sin(a) * (NR + 0.75), NZ0 + math.cos(a) * (NR + 0.75)
        lo.append((x, NAVE_EAVE - 0.05, min(z, zg + 0.4) if abs(x) < 4.6 else z)); hi.append((0.0, 24.0, float(np.clip(z - 1.0, 4.0, zg))))
    tiles(lo, hi, TL, 5)
    # the great curved gable
    H = [(5.0, 0.0), (5.0, 0.35), (4.3, 0.5), (3.7, 0.95), (3.3, 1.7), (3.1, 2.7), (3.05, 3.8), (3.25, 4.4), (3.1, 4.9), (2.6, 5.1), (2.2, 5.6), (2.0, 6.4), (1.75, 7.2), (1.25, 7.9), (0.65, 8.25), (0.0, 8.35)]
    P = [(u, NAVE_EAVE + y) for u, y in H]
    P = P + [(-u, y) for u, y in P[:-1][::-1]]
    G, k = NZ0 + NR - 0.5, 1.0
    with at(0, 0, G):
        A.flat("plaster", P, WH, 0.0)
        p2, tr = A.triangulate(P)
        for t in tr:
            add("plaster", [(p2[i][0], p2[i][1], -k) for i in t], WH * 0.93, (0, 0, -1))
        for (a, b), (c, d) in zip(P, P[1:]):
            n = (d - b, a - c, 0)
            add("plaster", [(a, b, 0.22), (c, d, 0.22), (c, d, -k - 0.1), (a, b, -k - 0.1)], WH * 1.02, n)
        Q = [(u * 0.9, NAVE_EAVE + (y - NAVE_EAVE) * 0.955) for u, y in P]
        A.strip("plaster", Q, P, WH * 1.02, 0.22)
        A.flat("plaster", [(u * 0.62, NAVE_EAVE + 0.8 + (y - NAVE_EAVE) * 0.8) for u, y in P], PK, 0.04)
        eye(0, NAVE_EAVE + 4.0, 0.95, 1.25, 0.06)
        for s in (-1, 1):                                       # scrolls and slim pilasters
            A.disc("plaster", s * 4.35, NAVE_EAVE + 0.55, 0.62, WH * 1.02, 0.28, 12)
            A.disc("gilt", s * 4.35, NAVE_EAVE + 0.55, 0.25, OC, 0.31, 8); bx("plaster", s * 2.45 - 0.22, s * 2.45 + 0.22, NAVE_EAVE + 0.4, NAVE_EAVE + 4.7, 0, 0.26, WH, "xXZ")
            pinecone(s * 3.1, NAVE_EAVE + 5.0, -0.4, 0.8)
    pinecone(0, NAVE_EAVE + 8.3, G - 0.4, 1.3); limb("gilt", (0, NAVE_EAVE + 10.3, G - 0.4), (0, NAVE_EAVE + 11.6, G - 0.4), 0.05, 0.04, GD, 4); limb("gilt", (-0.4, NAVE_EAVE + 11.1, G - 0.4), (0.4, NAVE_EAVE + 11.1, G - 0.4), 0.05, 0.05, GD, 4)


# ── Choir, tower, link ───────────────────────────────────────────────────────
def choir():
    west = lambda x, z: z > -11.2                               # noqa: E731
    along(CHOIR, FOUND, CH_EAVE - 1.4, None, "plaster", WH, west); along(CHOIR, 0, CH_EAVE, CORN, "plaster", WH, west)
    along(CHOIR, 0, 1.35, [(0.0, -4.0), (0.22, -4.0), (0.22, -0.2), (0.1, 0.0), (0.0, 0.05)], "plaster", WH * 0.94, west)
    for s in (-1, 1):
        x = 7.3 if s > 0 else -7.35
        for z in (-14.6, -18.4, -22.2, -26.0):
            with facing(x, z, s, 0):
                wnd(0, 1.4, 4.6, 10.0); eye(0, 11.9, 0.75, 0.75, 0.17, 24); eye(0, 2.6, 0.7, 0.55); panel(-1.05, 1.05, 3.45, 4.1)
        for z in (-16.5, -20.3, -24.1, -28.0):
            with facing(x, z, s, 0):
                pil(0, 0.85, 0, CH_EAVE - 1.3, 0.22)
    E, Rr = CH_EAVE - 0.05, 22.9
    z0, z1 = -9.0, -33.2
    for s in (-1, 1):
        X = [np.array((s * 8.1, E, z)) for z in np.linspace(z0, z1, 9)]
        M = [np.array((s * 6.6, E + 1.2, z)) for z in np.linspace(z0, z1 + 0.6, 9)]
        T = [np.array((0.0, Rr, max(z, -27.5))) for z in np.linspace(z0, z1, 9)]
        tiles(X, M, TL, 1); tiles(M, T, TL, 5)
        for z in (-15.5, -21.0, -25.5):
            dormer(s * 5.0, CH_EAVE + 2.9, z, 90 * s, 0.7)
    tiles([(-8.1, E, z1), (8.1, E, z1)], [(-6.6, E + 1.2, z1 + 0.6), (6.6, E + 1.2, z1 + 0.6)], TL, 1); tiles([(-6.6, E + 1.2, z1 + 0.6), (6.6, E + 1.2, z1 + 0.6)], [(0, Rr, -27.5), (0, Rr, -27.5)], TL, 5)
    limb("teja", (0, Rr, -9), (0, Rr, -27.6), 0.17, 0.17, TL * 0.8, 6)
    # the sacristy between the church and the house, with its copper-green lean-to
    S = [(TX1, TZ0 - 1.0), (4.6, TZ0 - 1.0), (4.6, TZ1 - 1.9), (TX1, TZ1 - 1.9)]
    along(S, FOUND, 7.6, None, "plaster", WH); along(S, 0, 7.8, [(0.0, -0.4), (0.15, -0.35), (0.3, -0.1), (0.3, 0.0)], "plaster", WH)
    zc = (TZ0 - 1.0 + TZ1 - 1.9) / 2
    up("lead", [(4.95, 7.8, TZ0 - 1.0), (4.95, 7.8, TZ1 - 1.5), (TX1, 9.6, TZ1 - 1.5), (TX1, 9.6, TZ0 - 1.0)], CU)
    with facing(4.6, zc, 1, 0):
        o = op(0, 1.5, 0.1, 3.0, 0.4)
        A.flat("madera", A.shape(o, 0.0), C3(0.25, 0.17, 0.12), 0.08); band("plaster", o, 0.3, WH, 0.16); eye(0, 5.2, 0.6, 0.6)


def tower():
    cx, cz = (TX0 + TX1) / 2, (TZ0 + TZ1) / 2
    hx, hz = (TX1 - TX0) / 2, (TZ1 - TZ0) / 2
    S = [(TX0, TZ0), (TX1, TZ0), (TX1, TZ1), (TX0, TZ1)]
    along(S, FOUND, TOWER_TOP, None, "plaster", WH)
    for ang, h in ((0, hx), (180, hx), (90, hz), (-90, hz)):
        d = hz if ang in (0, 180) else hx
        nx, nz = math.sin(math.radians(ang)), math.cos(math.radians(ang))
        with facing(cx + nx * d, cz + nz * d, nx, nz):
            for q in (-1, 1):
                bx("plaster", *sorted((q * h, q * (h - 0.95))), 0, TOWER_TOP - 0.6, 0, 0.14, WH * 1.02, "xXZ")
            for y0, y1 in ((2.0, 7.5), (8.5, 14.2), (15.2, 20.8)):
                panel(-h + 1.25, h - 1.25, y0, y1)
            for y in (4.6, 11.0, 17.6):
                wnd(0, 0.65, y, y + 1.6, False, bars=False)
            for k, y in enumerate((7.9, 14.6)):
                bx("plaster", -h, h, y, y + 0.25, 0, 0.16, WH, "yYZ")
    A.mould("plaster", S, [(0.0, TOWER_TOP - 0.7), (0.15, TOWER_TOP - 0.6), (0.2, TOWER_TOP - 0.3), (0.5, TOWER_TOP - 0.1), (0.55, TOWER_TOP + 0.15), (0.0, TOWER_TOP + 0.5)], WH, top=WH)
    r, ch = 2.8, 1.0
    O = [(cx + x, cz + z) for x, z in ((r - ch, -r), (r, -r + ch), (r, r - ch), (r - ch, r), (-r + ch, r), (-r, r - ch), (-r, -r + ch), (-r + ch, -r))]
    y0, y1 = TOWER_TOP + 0.3, 29.4
    for a, b, L in A.sides(O):
        with A.side(a, b):
            A.rect("plaster", -L / 2, L / 2, y0, y1, WH)
            if L > 2.5:
                o = op(0, 1.35, 23.6, 26.7, 0.675)
                A.flat("madera", A.shape(o, 0.0, 6), C3(0.12, 0.11, 0.10), 0.05); band("plaster", o, 0.24, WH * 1.03, 0.16, n=6)
                for y in np.arange(23.75, 26.2, 0.33):
                    bx("madera", -0.66, 0.66, y, y + 0.07, 0, 0.16, C3(0.38, 0.33, 0.28), "yYZ")
                bx("plaster", -1.0, 1.0, 23.2, 23.45, 0, 0.35, WH, "xXyYZ")
                A.disc("plaster", 0, 28.15, 1.02, OC * 1.05, 0.14, 20); A.disc("plaster", 0, 28.15, 0.88, C3(0.93, 0.92, 0.88), 0.17, 20)
                for k in range(12):
                    t = k * math.pi / 6
                    A.bar("plaster", (0.62 * math.sin(t), 28.15 + 0.62 * math.cos(t)), (0.82 * math.sin(t), 28.15 + 0.82 * math.cos(t)), 0.08, C3(0.12, 0.12, 0.13), 0.19)
                A.bar("gilt", (0, 28.15), (0.32, 28.5), 0.09, GD, 0.21); A.bar("gilt", (0, 28.15), (-0.1, 28.9), 0.07, GD, 0.21)
                for q in (-1, 1):
                    bx("plaster", *sorted((q * L / 2, q * (L / 2 - 0.38))), y0 + 0.4, 29.0, 0, 0.13, WH * 1.03, "xXZ")
                E = [(-1.75, y1 - 0.1)] + [(1.45 * math.cos(t), y1 - 0.15 + 0.75 * math.sin(t)) for t in np.linspace(math.pi, 0, 9)] + [(1.75, y1 - 0.1)]
                F = [(u * 1.08, y + 0.32) for u, y in E]
                A.strip("plaster", E, F, WH * 1.04, 0.5)
                for (a1, b1), (c1, d1) in zip(F, F[1:]):
                    up("lead", [(a1, b1, 0.5), (c1, d1, 0.5), (c1, d1, -0.4), (a1, b1, -0.4)], CU * 0.9)
            else:
                bx("plaster", -L / 2 + 0.2, L / 2 - 0.2, y0 + 0.4, 28.9, 0, 0.12, PK, "xXZ")
    A.mould("plaster", O, [(0.0, y1 - 0.4), (0.12, y1 - 0.35), (0.3, y1 - 0.1), (0.4, y1 + 0.12), (0.0, y1 + 0.35)], WH, top=WH)
    A.lat("lead", [(3.05, 0.0), (2.9, 0.3), (2.95, 0.7), (3.1, 1.4), (3.0, 2.2), (2.6, 3.1), (1.9, 3.9), (1.15, 4.45), (0.75, 4.8), (0.7, 5.05)], CU, 24, cx, cz, y1 + 0.2)
    for k in range(8):
        t = k * math.pi / 4 + math.pi / 8
        P = [(3.08, 1.4), (2.98, 2.2), (2.58, 3.1), (1.88, 3.9), (1.12, 4.45)]
        for (a, b), (c, d) in zip(P, P[1:]):
            limb("lead", (cx + a * math.cos(t), y1 + 0.2 + b, cz + a * math.sin(t)), (cx + c * math.cos(t), y1 + 0.2 + d, cz + c * math.sin(t)), 0.09, 0.09, CU * 0.85, 4)
    yl = y1 + 5.2
    A.lat("plaster", [(0.95, 0), (0.95, 0.15), (0.6, 0.2), (0.6, 1.35), (0.95, 1.5), (0.95, 1.62)], WH, 12, cx, cz, yl)
    for k in range(4):
        t = k * math.pi / 2
        with facing(cx + 0.585 * math.sin(t), cz + 0.585 * math.cos(t), math.sin(t), math.cos(t)):
            A.flat("glass", [(u, yl + 0.3 + y) for u, y in A.shape(op(0, 0.4, 0.0, 0.95, 0.2), 0.0)], GLS * 0.8, 0.05)
    A.lat("lead", [(0.95, 0), (0.85, 0.25), (1.0, 0.6), (0.85, 1.0), (0.4, 1.4), (0.14, 1.75), (0.1, 2.2)], CU, 14, cx, cz, yl + 1.62)
    A.ball("gilt", cx, yl + 4.0, cz, 0.3, GD, 8); limb("gilt", (cx, yl + 4.2, cz), (cx, yl + 6.2, cz), 0.07, 0.06, GD, 5); limb("gilt", (cx, yl + 5.4, cz - 0.62), (cx, yl + 5.4, cz + 0.62), 0.07, 0.07, GD, 5); limb("gilt", (cx - 0.62, yl + 5.4, cz), (cx + 0.62, yl + 5.4, cz), 0.07, 0.07, GD, 5)


# ── The Prälatenhaus ─────────────────────────────────────────────────────────
def mansard(x0, x1, z0, z1, y, h, c=TL, open_=None):
    """The bell-cast mansard of the house: flared foot, steep slope, break and hipped top."""
    e, L = 0.8, [(0.0, 0.0), (0.75, 0.55), (2.1, 2.6), (1.95, 2.75)]
    B_ = lambda d, yy: [(x0 - e + d, yy, z0 - e + d), (x1 + e - d, yy, z0 - e + d), (x1 + e - d, yy, z1 + e - d), (x0 - e + d, yy, z1 + e - d)]            # noqa: E731
    for (a, ya), (b, yb), k in zip(L, L[1:], (1.0, 1.0, 0.7)):
        P, Q = B_(a, y + ya), B_(b, y + yb)
        for i in range(4):
            j = (i + 1) % 4
            n = max(1, int(math.dist(P[i], P[j]) / 4))
            f = lambda S, t: tuple(np.array(S[i]) + (np.array(S[j]) - S[i]) * t)          # noqa: E731
            for m in range(n):
                up("teja", [f(P, m / n), f(P, (m + 1) / n), f(Q, (m + 1) / n), f(Q, m / n)], c * k * RN.uniform(0.93, 1.07))
    P = B_(1.95, y + 2.75)
    w, d = P[1][0] - P[0][0], P[2][2] - P[0][2]
    r = min(w, d) / 2
    cx, cz = (P[0][0] + P[1][0]) / 2, (P[0][2] + P[2][2]) / 2
    R0, R1 = ((cx, y + h, P[0][2] + r), (cx, y + h, P[2][2] - r)) if d > w else ((P[0][0] + r, y + h, cz), (P[1][0] - r, y + h, cz))
    if d > w:
        up("teja", [P[0], P[1], R0], c); up("teja", [P[2], P[3], R1], c * 0.97); up("teja", [P[1], P[2], R1, R0], c * 1.03); up("teja", [P[3], P[0], R0, R1], c * 0.98)
    else:
        up("teja", [P[3], P[0], R0], c); up("teja", [P[1], P[2], R1], c * 0.97); up("teja", [P[0], P[1], R1, R0], c * 1.03); up("teja", [P[2], P[3], R0, R1], c * 0.98)
    for q in (R0, R1):
        limb("hierro", q, (q[0], q[1] + 1.1, q[2]), 0.09, 0.03, C3(0.25, 0.24, 0.22), 5)


def pralatenhaus():
    E = 9.6
    along(PRAL, FOUND, E, None, "plaster", WH); along(PRAL, 0, E + 0.1, [(0.0, -0.7), (0.15, -0.6), (0.15, -0.35), (0.45, -0.15), (0.5, 0.0)], "plaster", WH)
    skip = lambda px, pz: TX0 - 0.5 < px < 5.2 and pz > -38.6   # noqa: E731
    for a, b, L in A.sides(PRAL):
        t = (np.array(b) - a) / L
        with A.side(a, b):
            bx("plaster", -L / 2, L / 2, 0, 1.0, 0, 0.12, WH * 0.93, "YZ")
            for q in (-1, 1):
                bx("plaster", *sorted((q * L / 2, q * (L / 2 - 0.7))), 1.0, E - 0.6, 0, 0.14, PK, "xXZ")
            n = max(1, int((L - 2.4) / 3.0) + 1)
            for i in range(n):
                u = ((i + 0.5) / n - 0.5) * (L - 1.0)
                p = (np.array(a) + b) / 2 + t * u
                if skip(*p):
                    continue
                for y, h, r in ((1.7, 1.55, 0.25), (4.6, 1.75, 0.25), (7.3, 1.3, 0.0)):
                    o = op(u, 1.0, y, y + h, r)
                    A.flat("glass", A.shape(o, 0.0), C3(0.24, 0.27, 0.31), 0.04); band("plaster", o, 0.22, PK * 1.0, 0.07)
                    bx("plaster", u - 0.03, u + 0.03, y, y + h, 0, 0.08, WH, "xXZ"); bx("plaster", u - 0.5, u + 0.5, y + h * 0.6, y + h * 0.6 + 0.06, 0, 0.08, WH, "yYZ"); bx("plaster", u - 0.68, u + 0.68, y - 0.16, y - 0.02, 0, 0.16, WH, "xXyYZ")
                    A.bar("plaster", (u - 0.5, y + h + 0.38), (u, y + h + 0.6), 0.09, OC * 1.1, 0.05); A.bar("plaster", (u, y + h + 0.6), (u + 0.5, y + h + 0.38), 0.09, OC * 1.1, 0.05)
    mansard(-14.4, 12.7, -47.4, -38.0, E, 5.6); mansard(-14.4, -4.7, -54.9, -38.0, E, 5.8, TL * 0.97); mansard(2.9, 12.7, -54.9, -38.0, E, 5.8, TL * 1.02)
    for x, z, a in ((-15.0, -42.0, -90), (-15.0, -50.0, -90), (13.3, -42.0, 90), (13.3, -50.0, 90), (-9.5, -55.4, 180), (7.8, -55.4, 180), (-9.0, -37.5, 0), (8.6, -37.5, 0)):
        nx, nz = math.sin(math.radians(a)), math.cos(math.radians(a))
        dormer(x - nx * 0.9, E + 1.3, z - nz * 0.9, a, 0.65)
    for x, z in ((-9.5, -44.0), (8.0, -44.0), (-1.0, -42.6)):
        bx("plaster", x - 0.42, x + 0.42, E + 3, E + 7.2, z - 0.6, z + 0.6, WH * 0.95); bx("teja", x - 0.55, x + 0.55, E + 7.2, E + 7.4, z - 0.73, z + 0.73, TL)
    bx("plaster", TX0, TX1, FOUND, 9.0, -38.3, TZ0 + 0.1, WH, "xXY")
    deck("losas", [(-4.7, -54.9), (2.9, -54.9), (2.9, -47.4), (-4.7, -47.4)], 0.08, C3(0.62, 0.58, 0.52))


def farm(x0, x1, z0, z1, eave, ridge, house=None):
    """A farm under its wide tiled roof: whitewashed dwelling with a flowered balcony, boarded barn."""
    cx, o, W = (x0 + x1) / 2, 1.5, C3(0.90, 0.88, 0.83)
    k = (ridge - eave) / ((x1 - x0) / 2)
    parts = [(z0, z1, False)] if house is None else [(z0, house, True), (house, z1, False)]
    for a, b, h in parts:
        for s in (-1, 1):
            with facing(cx + s * (x1 - x0) / 2, (a + b) / 2, s, 0):
                L = b - a
                if h:
                    A.rect("plaster", -L / 2, L / 2, FOUND, eave, W)
                    for y in (1.3, 4.0):
                        for u in np.linspace(-L / 2 + 1.8, L / 2 - 1.8, 4):
                            shutter(u, y)
                else:
                    boards(-L / 2, L / 2, eave, lambda u: eave)
                    A.rect("madera", -1.9, 1.9, 0, 3.9, WD * 0.6, 0.1)
        for z, s in ((a, -1), (b, 1)):
            if (z, s) == (house, 1) or (z, s) == (house, -1):
                continue
            with facing(cx, z, 0, s):
                w = (x1 - x0) / 2
                if h:
                    A.flat("plaster", [(-w, FOUND), (w, FOUND), (w, eave), (0, ridge), (-w, eave)], W)
                    for y in (1.3, 4.0):
                        for u in np.linspace(-w + 1.8, w - 1.8, 5):
                            shutter(u, y)
                    bx("madera", -w, w, 3.3, 3.45, 0, 1.2, WD * 1.2, "xXyYZ")
                    for u in np.arange(-w, w + 0.1, 0.4):
                        bx("madera", u - 0.06, u + 0.06, 3.45, 4.3, 1.1, 1.16, WD * 1.2, "xXzZ")
                    bx("madera", -w, w, 4.3, 4.42, 1.05, 1.2, WD * 1.2, "yYzZ"); bx("jardin", -w + 0.2, w - 0.2, 4.35, 4.62, 1.14, 1.35, C3(0.62, 0.22, 0.24), "xXzZY")
                    boards(-w, w, eave, lambda u: ridge - abs(u) * k, base=eave - 0.6, w=0.08)
                else:
                    boards(-w, w, eave, lambda u: ridge - abs(u) * k); A.rect("madera", -2.0, 2.0, 0, 3.9, WD * 0.55, 0.1)
    n = max(2, int((z1 - z0) / 3))
    for s in (-1, 1):
        for i in range(n):
            a, b = z0 - o + (z1 - z0 + 2 * o) * i / n, z0 - o + (z1 - z0 + 2 * o) * (i + 1) / n
            X, y = cx + s * ((x1 - x0) / 2 + o), eave - o * k
            up("teja", [(X, y + 0.15, a), (X, y + 0.15, b), (cx, ridge + 0.15, b), (cx, ridge + 0.15, a)], TF * RN.uniform(0.92, 1.06))
            add("madera", [(X, y, a), (X, y, b), (cx, ridge, b), (cx, ridge, a)], WD * 1.1, (0, -1, 0)); add("madera", [(X, y - 0.05, a), (X, y - 0.05, b), (X, y + 0.16, b), (X, y + 0.16, a)], WD, (s, 0, 0))
        for z in (z0 - o, z1 + o):
            add("madera", [(cx + s * ((x1 - x0) / 2 + o), eave - o * k - 0.1, z), (cx + s * ((x1 - x0) / 2 + o), eave - o * k + 0.2, z), (cx, ridge + 0.2, z), (cx, ridge - 0.1, z)], WD * 1.3, (0, 0, -1 if z < z1 else 1))
    limb("teja", (cx, ridge + 0.15, z0 - o), (cx, ridge + 0.15, z1 + o), 0.16, 0.16, TF * 0.85, 5)


def shutter(u, y):
    A.rect("glass", u - 0.42, u + 0.42, y, y + 1.2, GLS, 0.03); bx("plaster", u - 0.03, u + 0.03, y, y + 1.2, 0, 0.06, C3(0.9, 0.9, 0.87), "xXZ")
    for s in (-1, 1):
        bx("madera", *sorted((u + s * 0.45, u + s * 0.85)), y, y + 1.2, 0, 0.07, C3(0.22, 0.33, 0.24), "xXyYZ")


def boards(u0, u1, eave, top, base=0.0, w=0.0):
    n = max(1, int((u1 - u0) / 0.9))
    if base <= 0:
        bx("sillares", u0, u1, FOUND, 0.6, -0.1, 0.06, C3(0.62, 0.60, 0.56), "YZ"); base = 0.6
    for i in range(n):
        a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
        c = WD * RN.uniform(0.85, 1.25)
        A.flat("madera", [(a, base), (b, base), (b, top(b)), (a, top(a))] if a * b >= 0 else [(a, base), (b, base), (b, top(b)), (0, top(0)), (a, top(a))], c, w); A.rect("madera", b - 0.05, b, base, min(top(a), top(b)), WD * 0.6, w + 0.03)


def fence(P):
    for a, b in zip(P, P[1:]):
        L = math.dist(a, b)
        n = max(1, int(L / 2.2))
        with A.side(a, b):
            for i in range(n + 1):
                u = -L / 2 + L * i / n
                bx("madera", u - 0.07, u + 0.07, -0.4, 1.15, -0.07, 0.07, WD * 1.6)
            for y in (0.5, 0.95):
                bx("madera", -L / 2, L / 2, y, y + 0.1, 0.06, 0.12, WD * 1.75, "yYzZ")


def ground():
    G, V = C3(0.36, 0.49, 0.23), C3(0.72, 0.68, 0.61)
    deck("cesped", MEADOW, 0.03, G)
    fc = [(12.5 * math.sin(a), NZ0 + 1.0 + 12.5 * math.cos(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 25)]
    for P, y, c, m in ((fc, 0.09, C3(0.66, 0.645, 0.61), "empedrado"), ([(6.0, 24.0), (10.0, 26.0), (18.0, 8.0), (18.0, 3.0), (14.5, 3.0)], 0.07, V, "plaster"),
                       ([(14.0, 14.0), (17.5, 14.0), (17.5, -36.0), (13.2, -36.0), (13.2, -31.0), (15.0, -31.0), (15.0, 8.0)], 0.06, V, "plaster"), ([(18.0, -1.0), (13.8, -30.5), (30.0, -31.0), (23.9, -3.1)], 0.05, C3(0.50, 0.50, 0.33), "cesped")):
        deck(m, P, y, c)
    for x, z in ((18.7, -15.7), (21.6, -16.9), (19.2, -20.0), (23.0, -21.5), (20.0, -24.5)):
        bx("madera", x - 0.95, x + 0.95, 0.7, 0.78, z - 0.38, z + 0.38, WD * 1.7)
        for s in (-1, 1):
            bx("madera", x - 0.95, x + 0.95, 0.42, 0.48, z + s * 0.68 - 0.14, z + s * 0.68 + 0.14, WD * 1.7)
            bx("madera", x + s * 0.7 - 0.05, x + s * 0.7 + 0.05, 0, 0.7, z - 0.6, z + 0.6, WD * 1.4)
    for i, (x, z, h, cr) in enumerate(TREES):
        A.leafy(x, z, 0.0, h + 1.5, cr / 2 + 0.4, C3(0.28, 0.41, 0.17) * RN.uniform(0.92, 1.1), 900 + 17 * i, 32, 0.26)
    A.leafy(-15.0, 25.5, 0.0, 15.5, 4.2, C3(0.29, 0.42, 0.18), 77, 34, 0.22)
    for x, z in ((-16.5, -36.0), (-16.6, -20.0), (-16.8, -6.0), (16.2, -41.0), (16.3, -46.5), (-0.8, -51.0)):
        A.clump(x, 0.7, z, 1.15, C3(0.28, 0.42, 0.19), int(abs(x * 5 + z)), 7)
    fence([(17.7, 30.0), (17.7, 14.6)]); fence([(17.9, 7.0), (18.6, -1.4)]); fence([(-17.6, 30.0), (-17.6, -34.0)])
    q = np.random.default_rng(4)
    cl = [C3(0.25, 0.33, 0.50), C3(0.62, 0.25, 0.28), C3(0.86, 0.84, 0.80), C3(0.3, 0.3, 0.33), C3(0.35, 0.55, 0.55), C3(0.75, 0.6, 0.35)]
    for x, z in ((3.0, 24.6), (3.8, 24.9), (-4.5, 25.2), (8.5, 21.0), (16.0, 10.0), (16.6, 9.4), (16.2, -8.0), (15.8, -19.0), (16.4, -19.5), (20.6, -15.0), (22.0, -22.6), (-7.0, 22.0), (0.4, 25.6), (16.0, -33.0)):
        h = q.uniform(0.92, 1.06)
        with at(0, x, z, 0.08):
            limb("tela", (0, 0, 0), (0, 0.85 * h, 0), 0.12, 0.15, cl[int(q.integers(6))] * 0.7, 5); limb("tela", (0, 0.85 * h, 0), (0, 1.45 * h, 0), 0.18, 0.17, cl[int(q.integers(6))], 5)
            A.ball("tela", 0, 1.62 * h, 0, 0.12, C3(0.74, 0.58, 0.48), 5)


def main():
    nave()
    facade()
    choir()
    tower()
    pralatenhaus()
    farm(38.75, 53.74, -57.2, -28.6, 6.6, 10.6, -45.0)
    farm(54.2, 66.2, -28.1, -15.0, 5.0, 8.4)
    ground()
    save(QID, [list(p) for p in FOOTPRINT], vary=0.06, freq=0.05, plain=("gilt", "glass", "tela"), join={"tela": "madera", "losas": "empedrado", "sillares": "empedrado", "glass": "madera", "lead": "madera"})


if __name__ == "__main__":
    main()
