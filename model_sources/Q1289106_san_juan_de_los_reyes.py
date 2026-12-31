"""
Monasterio de San Juan de los Reyes (Q1289106), Toledo — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Franciscan monastery founded by the Catholic Monarchs Isabel and Fernando (1477) to commemorate the
battle of Toro and meant as their burial place; church and cloister by Juan Guas (master builder 1479–1496, with Egas
Cueman), finished by Enrique and Antón Egas (church 1495, cloister c. 1504–1510); the north portal designed by Alonso
de Covarrubias (1553) and finished in 1610. Burnt by the French in 1808, restored by Arturo Mélida (from 1883) and
after 1940. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 21282452 (2759 m²) and its three building:parts, in model x/z for heading 333.3°
  (python tools/osm.py relation 21282452 --heading 333.3): the church (way 1552419301: 67 × 22.6 m, the single nave
  with its chapels, the crossing and the head with its buttresses), the east range of the cloister (way 1552419298,
  1 level) and the south and west ranges (way 1552419318, 2 levels), and the cloister courtyard (20 × 21 m). The
  north wall of the church is straight along the long axis 63.3°/243.3° (±0.2°).
- Wikipedia (es/en): single nave with chapels between the buttresses, raised choir at the west end, the crossing
  with its octagonal cimborrio over the head, two portals (north and west), the iron chains of the Christian
  captives freed at Málaga hanging on the walls of the head, pinnacles and cresting along the roofline, the
  two-storey cloister (pointed arches with tracery below, mixtilinear arches and balustrades above) with its garden
  in four parts around a well.
- Heights from photographs on Wikimedia Commons (see meta.json), scaled by the OSM lengths (±10 %): the nave wall
  23.3 m to its cornice (buttress pinnacles to 28.5–29 m), bays of 8.6–8.9 m with windows from 14.2 to 19.8 m and
  the cresting at their sills; the head 23.6 m with its balustrade to 25 m; the octagonal lantern to 31.2 m, its
  balustrade to 32 m, its pinnacles to 36 m, the dome and little lantern with the cross to 38.3 m; the north portal
  12.2 m with its gable and cross to 17 m; the cloister 7.6 m (lower floor) + 5 m (upper floor), eaves 12.9 m,
  pinnacles to 16.5 m, five bays a side on the garden.
- PNOA orthophoto (IGN): the octagonal lantern over the crossing at the east end, the deep recesses between the
  buttresses on the south side of the nave above the cloister, the tiled roofs of the ranges, the garden.
- Terrain: IGN MDT05. The ground falls about 8 m from the east end (Calle de los Reyes Católicos, +2.5 m) to the
  west end (−5 m); y = 0 is the Plaza de San Juan de los Reyes in front of the north portal (ground_at); every wall
  goes down to 1.5 m below the real ground under it.

Axes (docs/MODEL_SPEC.md): +Y up, the north façade (portal, chains) faces +Z (heading 333.3°), +X points to 243.3°
(west-south-west: the west end of the church), origin at the centroid of the OSM outline (in the cloister garden).

    python model_sources/Q1289106_san_juan_de_los_reyes.py   -> models/Q1289106/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import damkit as K  # noqa: E402
import toledokit as T  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q1289106"
rng = np.random.default_rng(1477)
arr = np.array
GRAN = arr((0.86, 0.82, 0.745))      # the grey-brown granite ashlar of the church
LIME = arr((0.94, 0.915, 0.85))      # the white stone of the lantern, the portal and the cresting
CLOI = arr((0.90, 0.825, 0.69))        # the warm limestone of the cloister
RENDER = arr((0.88, 0.775, 0.645))
ROOF = arr((0.68, 0.52, 0.415))
LEAD = arr((0.60, 0.60, 0.59))
GLASS = arr((0.16, 0.20, 0.25))
DARK = arr((0.13, 0.12, 0.12))
IRON = arr((0.12, 0.11, 0.10))
WOOD = arr((0.36, 0.21, 0.15))
PAVE = arr((0.74, 0.70, 0.63))
G_, L_, R_ = "sillares", "arenisca", "stucco"
FOUND = -3.0

# ── OpenStreetMap (osm.py relation 21282452 --heading 333.3), model metres ──
CHURCH = [  # way/1552419301
    (16.85, 6.48), (-6.42, 6.09), (-15.96, 6.01), (-17.20, 6.01), (-22.81, 5.92), (-24.48, 5.83), (-25.16, 6.98),
    (-25.01, 7.05), (-23.60, 7.88), (-23.53, 7.92), (-23.02, 8.05), (-23.00, 9.93), (-25.21, 9.93), (-25.86, 8.74),
    (-27.42, 9.57), (-26.78, 10.76), (-28.64, 11.81), (-30.17, 11.04), (-31.05, 12.59), (-29.03, 13.73),
    (-29.03, 20.57), (-29.48, 20.71), (-30.52, 21.43), (-29.72, 22.71), (-28.61, 22.02), (-26.97, 23.71),
    (-27.62, 25.00), (-26.07, 25.54), (-25.62, 24.27), (-22.98, 24.35), (-23.16, 26.62), (-25.12, 26.51),
    (-25.23, 28.44), (-24.85, 28.64), (-23.27, 28.56), (-8.07, 28.62), (-6.63, 28.60), (0.14, 28.65), (1.79, 28.61),
    (3.32, 28.63), (9.05, 28.66), (10.62, 28.58), (11.18, 28.61), (17.68, 28.65), (19.05, 28.59), (21.13, 28.64),
    (25.90, 28.68), (27.24, 28.11), (28.86, 27.56), (34.73, 23.30), (35.41, 20.04), (35.97, 17.22), (36.14, 16.31),
    (36.57, 13.17), (31.04, 12.75), (31.05, 10.64), (29.29, 10.50), (29.52, 7.76), (27.38, 6.68), (22.89, 6.66),
    (19.49, 6.57), (18.05, 6.58)]
EAST_RANGE = [  # way/1552419298
    (-27.36, -24.83), (-26.47, -9.46), (-25.61, 5.01), (-24.48, 5.83), (-22.81, 5.92), (-17.20, 6.01), (-15.96, 6.01),
    (-15.79, 4.35), (-16.78, -25.10)]
RANGES = [  # way/1552419318
    (13.40, -34.65), (13.34, -35.68), (7.33, -35.72), (7.31, -34.73), (7.51, -34.75), (7.64, -31.58), (-17.90, -30.88),
    (-17.90, -30.51), (-27.64, -30.19), (-27.36, -24.83), (-16.78, -25.10), (14.80, -26.00), (16.85, 6.48),
    (18.05, 6.58), (19.49, 6.57), (22.89, 6.66), (22.86, 6.52), (20.60, -23.82), (25.24, -24.10), (25.01, -29.93),
    (20.42, -29.75), (18.37, -29.67), (14.61, -29.44), (13.52, -29.37)]
COURT = [(8.71, 1.14), (-11.35, 1.62), (-11.86, -19.27), (8.20, -19.74)]      # courtyard (inner ring)
GALLERY = [(-15.96, 6.01), (-16.78, -25.10), (14.80, -26.00), (16.85, 6.48)]   # outer edge of the cloister walks


X_HEAD = -10.0                    # the crossing and the head lie east of this line (x < X_HEAD)
NAVE_TOP, HEAD_TOP = 23.3, 23.6
LEDGE = 13.2                      # top of the thick lower wall of the nave
ZL, ZU, ZS = 28.45, 26.9, 11.5    # planes: lower north wall, upper north wall, south wall
BUTTS = [-1.5, 7.4, 15.7, 24.6]
BAYS = [-5.6, 2.95, 11.55, 20.15]
LC, LR = (-16.5, 19.6), 6.7       # the lantern over the crossing

TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


def low(pts):
    """Foundations: 1.5 m below the lowest real ground under these points."""
    return min([FOUND] + [math.floor((gy(*p) - 1.5) * 2) / 2 for p in pts])


def ccw(ring):
    return list(ring) if A.ring_area(ring) > 0 else list(ring)[::-1]


def clip(P, axis, a, keep_low):
    """Sutherland–Hodgman: the part of a polygon with p[axis] <= a (keep_low) or >= a."""
    def inside(p):
        return p[axis] <= a if keep_low else p[axis] >= a
    out = []
    n = len(P)
    for i in range(n):
        p, q = P[i], P[(i + 1) % n]
        ip, iq = inside(p), inside(q)
        if ip:
            out.append(p)
        if ip != iq:
            t = (a - p[axis]) / (q[axis] - p[axis])
            out.append(tuple(p[k] + t * (q[k] - p[k]) for k in range(2)))
    clean = []
    for p in out:
        if not clean or math.dist(clean[-1], p) > 0.05:
            clean.append(p)
    return clean



# ── Gothic pieces ────────────────────────────────────────────────────────────────
def fleurons(u0, u1, y, c=LIME, h=0.55, step=0.72, w=0.0, band=0.28, mat=L_):
    """The Isabelline cresting: a band and a row of little fleurons."""
    if band:
        A.bx(mat, u0, u1, y, y + band, w - 0.22, w, c, "zZY")
    n = max(1, int(round((u1 - u0) / step)))
    g = (u1 - u0) / n
    y += band
    for k in range(n):
        u = u0 + (k + 0.5) * g
        P = [(u - 0.4 * g, y), (u + 0.4 * g, y), (u + 0.2 * g, y + 0.45 * h), (u + 0.34 * g, y + 0.6 * h), (u, y + h), (u - 0.34 * g, y + 0.6 * h), (u - 0.2 * g, y + 0.45 * h)]
        A.add(mat, [(a, b, w - 0.05) for a, b in (P[0], P[1], P[2], P[6])], c, (0, 0, 1))
        A.add(mat, [(a, b, w - 0.05) for a, b in P[2:7]], c, (0, 0, 1))
        A.add(mat, [(a, b, w - 0.09) for a, b in (P[0], P[1], P[2], P[6])], c * 0.92, (0, 0, -1))
        A.add(mat, [(a, b, w - 0.09) for a, b in P[2:7]], c * 0.92, (0, 0, -1))


def chain(u, y, w=0.1, ln=0.95):
    """A pair of shackles hanging side by side."""
    for q in (-0.13, 0.13):
        A.rect("hierro", u + q - 0.045, u + q + 0.045, y - ln, y, IRON, w)
        A.rect("hierro", u + q - 0.1, u + q + 0.1, y - ln - 0.13, y - ln + 0.05, IRON, w + 0.01)
        A.rect("hierro", u + q - 0.08, u + q + 0.08, y - 0.1, y, IRON, w + 0.01)


def panel(o, c=GRAN, d=0.16):
    """A blind arch between slender shafts, with its two little lights in the head."""
    T.reveal(G_, o, d, c * 0.95, c * 0.98, 0.0, G_)
    h = max(q[1] for q in o["P"])
    y1 = o["P"][-1][0]
    A.bx(L_, o["u"] - 0.03, o["u"] + 0.03, y1 - 1.0, y1 - 0.05, -d, -d + 0.07, c, "xXZ")
    for k in (-1, 1):
        A.strip(L_, [(o["u"] + k * h * (0.5 + 0.42 * math.cos(a)), y1 - 0.95 + 0.42 * h * math.sin(a)) for a in np.linspace(0, math.pi, 5)],
                [(o["u"] + k * h * (0.5 + 0.54 * math.cos(a)), y1 - 0.95 + 0.58 * h * math.sin(a)) for a in np.linspace(0, math.pi, 5)], c * 1.05, -d + 0.05)


def gwin(u, w, y0, y1, c=LIME, t=0.45, d=0.55, wall=G_):
    """A traceried window of two lights in a deep moulded frame; returns its opening."""
    o = T.op("pointed", u, w, y0, y1, 7)
    T.reveal(L_, o, d, c * 0.95, GLASS, 0.0, "vidrio")
    T.arch(L_, o, t, c, 0.07, edge=0.07)
    T.arch(L_, T.op("pointed", u, w + 2 * t + 0.1, y0, y1 + t * 1.1, 7), 0.14, c * 1.04, 0.16, edge=0.16)
    A.bx(L_, u - 0.07, u + 0.07, y0, y1 - 0.6 * w, -d, -d + 0.16, c, "xXZ")
    ys = y1 - 0.78 * w
    for k in (-1, 1):
        q = T.op("pointed", u + k * w / 4, w / 2 - 0.16, ys - 0.2, ys + 0.42 * w, 4)
        T.arch(L_, q, 0.09, c, -d + 0.12, foot=0.0)
    A.ring(L_, u, y1 - 0.36 * w, 0.13 * w, 0.2 * w, c, -d + 0.12, 10)
    for y in np.arange(y0 + 0.9, ys, 0.9):
        A.rect("hierro", u - w / 2, u + w / 2, y - 0.02, y + 0.02, IRON, -d + 0.04)
    A.bx(L_, u - w / 2 - t - 0.2, u + w / 2 + t + 0.2, y0 - 0.25, y0, 0.0, 0.25, c * 1.04, "xXZYy")
    return o


def canopy(u, y, w, c=LIME, h=1.4, s=0.3):
    """A little Gothic canopy over a statue."""
    A.bx(L_, u - s, u + s, y, y + 0.35 * h, 0.0, w + s, c, "xXZy")
    A.add(L_, [(u - s, y + 0.35 * h, w + s), (u + s, y + 0.35 * h, w + s), (u, y + h, 0.02)], c, (0, 0.5, 1))
    for k in (-1, 1):
        A.add(L_, [(u + k * s, y + 0.35 * h, w + s), (u + k * s, y + 0.35 * h, 0.0), (u, y + h, 0.02)], c * 0.95, (k, 0.4, 0))


def statue(u, y, w, h, c=LIME, ang=0.0, pose="stand"):
    A.lat(L_, [(0.05, y - 0.55), (0.2, y - 0.3), (0.32, y - 0.06), (0.32, y), (0.0, y)], c * 0.96, 6, u, w)
    A.person(L_, u, y, w, h, c, ang, pose)


def pin(x, z, y, s, h, c=LIME, crock=5, ang=0.0):
    A.pinnacle(L_, x, z, y, s, h, c, 0.3, True, crock, ang)


# ── The head and the crossing ────────────────────────────────────────────────────
def head():
    H = [(x, 29.0 if z > 28.4 else z) for x, z in clip(ccw(CHURCH), 0, X_HEAD, True)]
    B0 = low(H)
    tips = []
    for a, b, L in A.sides(H):
        n = arr((-(b[1] - a[1]), b[0] - a[0])) / L
        if n[0] > 0.9 and a[0] > X_HEAD - 0.5:
            with A.side(a, b):
                A.rect(G_, -L / 2, L / 2, NAVE_TOP - 0.5, HEAD_TOP, GRAN, 0.0)
                A.rect(G_, -L / 2, L / 2, LEDGE - 0.3, NAVE_TOP - 0.5, GRAN, 0.0)
                A.rect(G_, -L / 2, L / 2, B0, LEDGE - 0.3, GRAN, 0.0)
            continue
        south = n[1] < -0.5
        with A.side(a, b):
            lo, hi, big = [], [], L > 9 and n[1] > 0.5
            if big:
                m = 12
                lo = [T.op("round", L * ((k + 0.5) / m - 0.5), L / m - 0.24, 0.9, 10.0, 4) for k in range(m)]
                hi = [T.op("round", k * (3.45 + 1.12 * j), 0.9, 12.3, 20.0, 4) for k in (-1, 1) for j in (0, 1, 2)]
            elif L > 2.2:
                m = max(1, int(L / 1.2))
                us = [L * ((k + 0.5) / m - 0.5) for k in range(m)]
                w = L / m - 0.24
                hi = [T.op("round", u, w, 12.3, 20.0, 4) for u in us]
                lo = [] if south else [T.op("round", u, w, 2.6 if n[0] < -0.3 else 0.9, 10.0, 4) for u in us]
            W = [T.op("pointed", 0.0, 3.0, 12.7, 19.6, 7)] if big else []
            T.wall(-L / 2, L / 2, B0, 10.35, GRAN, None, lo, mat=G_, course=0)
            T.wall(-L / 2, L / 2, 10.35, 21.0, GRAN, None, hi + W, mat=G_, course=0)
            for o in lo + hi:
                panel(o)
            for o in lo:
                chain(o["u"], 9.2, -0.08, 0.8)
            if hi:                                                                   # the frieze with its festoons of chains
                A.bx(L_, -L / 2, L / 2, 10.35, 10.5, 0.0, 0.16, GRAN * 1.05, "ZYy")
                A.bx(L_, -L / 2, L / 2, 11.35, 11.5, 0.0, 0.16, GRAN * 1.05, "ZYy")
                k = max(1, int(L / 1.6))
                for j in range(k):
                    u0, u1 = L * (j / k - 0.5), L * ((j + 1) / k - 0.5)
                    for dy in (0.0, 0.33):
                        Q = [(u0 + (u1 - u0) * t, 11.25 - dy - 0.35 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 5)]
                        A.strip("hierro", Q, [(u, y + 0.07) for u, y in Q], IRON, 0.08)
                for o in hi:
                    q = abs(o["u"])
                    for r in range(3 if not big else (2 + int(rng.integers(0, 4)))):
                        for e in (-0.27, 0.27):
                            chain(o["u"] + e, 13.6 + 1.25 * r, -0.08)
            if big:
                gwin(0.0, 3.0, 12.7, 19.6, LIME, 0.55, 0.7)
                A.bx(L_, -3.6, 3.6, 11.55, 12.2, 0.0, 0.2, LIME, "xXZYy")
                for k in (-1, 1):
                    statue(k * 2.35, 14.0, 0.25, 1.35, LIME)
            A.bx(L_, -L / 2, L / 2, 21.0, 21.15, 0.0, 0.12, LIME * 0.97, "ZYy")
            A.rect(L_, -L / 2, L / 2, 21.0, 22.75, LIME * 0.985, 0.05)                 # the inscription
            if L > 2.2:
                u = -L / 2 + 0.3
                while u < L / 2 - 0.3:
                    q = rng.uniform(0.05, 0.13)
                    A.rect(L_, u, u + q, 21.6, 22.15, LIME * 0.8, 0.065)
                    u += q + rng.uniform(0.08, 0.18)
            A.rect(G_, -L / 2, L / 2, 22.75, HEAD_TOP, LIME * 0.97, 0.0)
            if L > 1.6:
                A.balustrade(L_, -L / 2, L / 2, HEAD_TOP, 0.85, LIME, 0.1, 0.42, 0.18)
                fleurons(-L / 2, L / 2, HEAD_TOP + 0.85, LIME, 0.38, 0.6, 0.08, 0.0)
            elif not south:
                tips.append((a, b, L, n))
    A.mould(L_, H, [(0.05, 22.75), (0.2, 22.9), (0.2, 23.05), (0.4, 23.3), (0.45, HEAD_TOP), (0.0, HEAD_TOP + 0.01)], LIME)
    A.deck("lead", H, HEAD_TOP + 0.02, LEAD)
    A.mould(G_, H, [(0.16, B0), (0.16, 0.9), (0.0, 1.15)], GRAN * 0.95)
    # the piers at the corners: clustered shafts, the pairs of heralds under their canopies, the great pinnacles
    for x, z, ang in ((-25.6, 9.4, 240), (-29.75, 12.05, 240), (-30.05, 21.95, 300), (-26.85, 25.0, 340), (-24.4, 27.5, 270), (-23.6, 28.8, 0), (-10.6, 28.85, 0), (-23.3, 6.3, 180), (-10.6, 6.6, 180)):
        A.bx(L_, x - 0.8, x + 0.8, HEAD_TOP, HEAD_TOP + 1.9, z - 0.8, z + 0.8, LIME * 0.97, "xXzZY")
        pin(x, z, HEAD_TOP + 1.9, 0.66, 6.4, LIME, 6)
        if ang in (180, 0):
            continue
        a = math.radians(ang)
        with A.at(ang, x + 0.35 * math.sin(a), z + 0.35 * math.cos(a)):
            for k in (-1, 1):
                A.prism(G_, 0.3, 0.28, gy(x, z) - 1.0, 12.4, GRAN * 1.03, 6, k * 0.42, 0.55)
                statue(k * 0.42, 12.95, 0.7, 2.0, LIME)
                canopy(k * 0.42, 15.3, 0.6, LIME, 2.2, 0.34)
                A.prism(G_, 0.17, 0.15, 17.0, 21.0, GRAN * 1.04, 5, k * 0.42, 0.45)


def lantern():
    cx, cz = LC
    ring = [(cx + LR * math.cos(math.pi / 8 + k * math.pi / 4), cz + LR * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    Y0, Y1 = HEAD_TOP - 0.3, 31.0
    for k, (a, b, L) in enumerate(A.sides(ring)):
        with A.side(a, b):
            o = T.op("pointed", 0.0, 2.7, 25.3, 29.9, 7)
            T.wall(-L / 2, L / 2, Y0, Y1, LIME, None, [o], mat=L_, course=0)
            T.reveal(L_, o, 0.5, LIME * 0.95, LIME * 0.93 if k % 3 else GLASS, 0.0, L_ if k % 3 else "vidrio")
            T.arch(L_, o, 0.35, LIME * 1.03, 0.09, edge=0.09)
            A.bx(L_, -0.06, 0.06, 25.3, 28.3, -0.5, -0.32, LIME, "xXZ")
            for e in (-1, 1):
                T.arch(L_, T.op("pointed", e * 0.68, 1.1, 27.4, 28.9, 4), 0.09, LIME, -0.36)
            A.balustrade(L_, -L / 2, L / 2, Y1 + 0.35, 0.9, LIME, 0.2, 0.42, 0.18)
            fleurons(-L / 2, L / 2, Y1 + 1.25, LIME, 0.38, 0.6, 0.18, 0.0)
    A.mould(L_, ring, [(0.0, 30.5), (0.18, 30.7), (0.18, 30.9), (0.42, 31.15), (0.42, Y1 + 0.35), (0.0, Y1 + 0.36)], LIME * 1.02)
    A.deck("lead", ring, Y1 + 0.36, LEAD)
    for k in range(8):
        t = math.pi / 8 + k * math.pi / 4
        x, z = cx + (LR + 0.45) * math.cos(t), cz + (LR + 0.45) * math.sin(t)
        ang = math.degrees(math.pi / 2 - t)
        with A.at(ang, x, z):
            A.bx(L_, -0.55, 0.55, Y0, Y1 + 1.5, -0.75, 0.5, LIME, "xXZY")
            canopy(0.0, 27.6, 0.55, LIME, 1.9, 0.36)
            A.bx(L_, -0.62, 0.62, 25.0, 25.25, -0.7, 0.62, LIME, "xXZYy")
        pin(x, z, Y1 + 1.5, 0.52, 4.6, LIME, 5, ang)
    # the dome, its ribs, the little slate lantern, the cross
    prof = [(LR * 0.84 * math.cos(t) ** 0.85, Y1 + 0.3 + 3.3 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)]
    prof[-1] = (0.0, prof[-1][1])
    A.lat(L_, prof, LIME * 0.95, 16, cx, cz)
    for k in range(8):
        t = math.pi / 8 + k * math.pi / 4
        for (r0, y0), (r1, y1) in zip(prof, prof[1:]):
            A.limb(L_, (cx + r0 * math.cos(t), y0 + 0.05, cz + r0 * math.sin(t)), (cx + r1 * math.cos(t), y1 + 0.05, cz + r1 * math.sin(t)), 0.13, 0.13, LIME * 1.03, 4)
    y = prof[-1][1]
    A.prism("pizarra", 0.9, 0.9, y - 0.4, y + 1.1, (0.45, 0.46, 0.49), 8, cx, cz)
    A.prism("pizarra", 1.1, 0.0, y + 1.1, y + 2.3, (0.45, 0.46, 0.49), 8, cx, cz)
    A.ball("hierro", cx, y + 2.4, cz, 0.18, IRON, 6)
    A.bx("hierro", cx - 0.05, cx + 0.05, y + 2.4, y + 3.9, cz - 0.05, cz + 0.05, IRON)
    A.bx("hierro", cx - 0.42, cx + 0.42, y + 3.2, y + 3.3, cz - 0.05, cz + 0.05, IRON)


# ── The nave ─────────────────────────────────────────────────────────────────────
WEST = [(27.24, 28.11), (28.86, 27.56), (34.73, 23.30), (36.57, 13.17), (31.04, 12.75), (31.05, ZS)]


def nave():
    B0 = low([(0.0, 29.0)])
    BW = low([(37.0, 20.0), (36.0, 13.0), (30.0, 28.0)])
    with A.side((X_HEAD, ZL), (27.24, ZL)):                                          # the thick lower wall
        L = 27.24 - X_HEAD
        X = lambda x: x - (X_HEAD + 27.24) / 2                                       # noqa: E731
        ws = [T.op("round", X(13.2), 0.95, 6.3, 8.0, 5), T.op("flat", X(21.4), 0.75, 8.8, 9.6), T.op("round", X(22.4), 0.8, 4.2, 5.8, 5)]
        d = T.op("round", X(2.95), 3.5, 0.0, 6.8, 10)
        T.wall(-L / 2, L / 2, B0, LEDGE, GRAN * 1.03, None, ws + [d], mat=G_, course=0)
        for o in ws:
            T.reveal(L_, o, 0.35, GRAN, DARK, 0.0, "vidrio")
            T.arch(L_, o, 0.16, GRAN * 1.08, 0.03)
        A.bx(L_, -L / 2, L / 2, LEDGE - 0.3, LEDGE, 0.0, 0.25, LIME, "ZYy")
        for a, b in ((X_HEAD, -2.5), (8.4, 14.7), (16.7, 26.8)):
            fleurons(X(a), X(b), LEDGE, LIME, 0.62, 0.8, 0.2, 0.2)
        A.bx(G_, -L / 2, L / 2, B0, 0.7, 0.0, 0.14, GRAN * 0.95, "ZY")
    A.bx(G_, 26.4, 27.24, B0, LEDGE, 27.4, ZL, GRAN * 1.03, "XY")
    A.add(L_, [(X_HEAD, LEDGE, ZL), (27.2, LEDGE, ZL), (27.2, LEDGE + 0.45, ZU), (X_HEAD, LEDGE + 0.45, ZU)], GRAN * 1.05, (0, 1, 0))
    with A.side((X_HEAD, ZU), (27.24, ZU)):                                          # the upper wall with its four windows
        W = [T.op("pointed", X(x), 2.75, 14.4, 20.0, 7) for x in BAYS]
        V = [T.op("flat", X(x), 0.7, 21.6, 22.3) for x in BAYS]
        T.wall(-L / 2, L / 2, LEDGE, NAVE_TOP, GRAN, None, W + V, mat=G_, course=0)
        for x in BAYS:
            gwin(X(x), 2.75, 14.4, 20.0, LIME * 0.98, 0.4, 0.55)
        for o in V:
            T.reveal(G_, o, 0.4, GRAN, DARK)
    for x in BUTTS:                                                                  # the buttresses, their statues and pinnacles
        with A.at(0, x, ZL):
            A.bx(G_, -0.85, 0.85, LEDGE - 0.1, NAVE_TOP + 0.3, ZU - ZL - 0.1, 0.0, GRAN, "xXZY")
            A.bx(L_, -0.95, 0.95, NAVE_TOP + 0.3, NAVE_TOP + 0.55, ZU - ZL - 0.2, 0.12, LIME, "xXzZYy")
            A.bx(L_, -0.62, 0.62, LEDGE, LEDGE + 1.7, 0.0, 0.75, LIME * 0.97, "xXZY")
            A.bx(L_, -0.72, 0.72, LEDGE + 1.7, LEDGE + 1.9, 0.0, 0.85, LIME, "xXZYy")
            A.person(L_, 0.0, LEDGE + 1.9, 0.4, 1.9, LIME * 0.97)
            canopy(0.0, LEDGE + 4.1, 0.35, LIME, 2.4, 0.36)
            A.prism(L_, 0.2, 0.18, LEDGE + 6.0, NAVE_TOP + 0.3, GRAN * 1.08, 5, 0.0, 0.05)
            pin(0.0, -0.7, NAVE_TOP + 0.55, 0.6, 5.8, LIME, 6)
    # the west end
    ring = [(X_HEAD, ZU), (27.24, ZU)] + WEST + [(X_HEAD, ZS)]
    for a, b, L in A.sides(ring):
        n = arr((-(b[1] - a[1]), b[0] - a[0])) / L
        if n[1] > 0.99 or (n[0] < -0.9 and a[0] < 0):
            continue
        with A.side(a, b):
            if L > 9 and n[0] > 0.8:
                w = T.op("pointed", 0.0, 2.9, 10.5, 16.9, 7)
                T.wall(-L / 2, L / 2, BW, NAVE_TOP, GRAN * 1.04, None, [w], mat=G_, course=0)
                gwin(0.0, 2.9, 10.5, 16.9, LIME * 0.98, 0.45, 0.6)
                west_door(gy(36.4, 18.0))
            elif n[1] < -0.9 and L > 20:                                             # the south side, over the chapels
                U = [T.op("pointed", -(x - (31.05 + X_HEAD) / 2), 2.6, 15.6, 20.4, 7) for x in BAYS]
                T.wall(-L / 2, L / 2, 12.0, NAVE_TOP, GRAN * 1.03, None, U, mat=G_, course=0)
                for o in U:
                    gwin(o["u"], 2.6, 15.6, 20.4, LIME * 0.97, 0.35, 0.5)
            else:
                A.rect(G_, -L / 2, L / 2, BW, NAVE_TOP, GRAN * 1.04, 0.0)
            fleurons(-L / 2, L / 2, NAVE_TOP, LIME, 0.5, 0.7, 0.2)
            A.bx(L_, -L / 2, L / 2, NAVE_TOP - 0.45, NAVE_TOP, 0.0, 0.25, LIME, "ZYy")
    with A.side((X_HEAD, ZU), (27.24, ZU)):
        L = 27.24 - X_HEAD
        A.bx(L_, -L / 2, L / 2, NAVE_TOP - 0.45, NAVE_TOP, 0.0, 0.25, LIME, "ZYy")
        fleurons(-L / 2, L / 2, NAVE_TOP, LIME, 0.5, 0.7, 0.2)
    A.deck("suelo", ring, NAVE_TOP - 0.02, PAVE)
    A.hip("teja", [(X_HEAD, ZU - 0.6), (32.5, ZU - 0.6), (32.5, ZS + 0.6), (X_HEAD, ZS + 0.6)], NAVE_TOP + 0.05, 2.7, ROOF, (0, 7.0))
    for x, z in ((34.6, 22.7), (36.0, 13.9), (28.4, 26.9)):
        A.bx(L_, x - 0.7, x + 0.7, NAVE_TOP, NAVE_TOP + 0.9, z - 0.7, z + 0.7, LIME, "xXzZY")
        pin(x, z, NAVE_TOP + 0.9, 0.55, 5.4, LIME, 6)
    # the south buttresses, deep walls over the cloister, and the chapels between them
    for x in [X_HEAD + 0.9] + BUTTS + [30.1]:
        A.bx(G_, x - 0.9, x + 0.9, B0 - 2.5, NAVE_TOP - 1.2, 6.5, ZS + 0.05, GRAN, "xXzY")
        A.add(L_, [(x - 1.0, NAVE_TOP - 1.2, 6.35), (x + 1.0, NAVE_TOP - 1.2, 6.35), (x + 1.0, NAVE_TOP, ZS), (x - 1.0, NAVE_TOP, ZS)], LIME * 0.95, (0, 1, -0.2))
        A.bx(L_, x - 0.7, x + 0.7, NAVE_TOP - 1.2, NAVE_TOP - 0.2, 6.5, 7.9, LIME, "xXzZY")
        pin(x, 7.2, NAVE_TOP - 0.2, 0.56, 5.4, LIME, 6)
    A.bx(G_, X_HEAD, 31.0, B0 - 2.5, 13.7, 6.6, 7.0, GRAN, "xXz")
    A.add("teja", [(X_HEAD, 13.7, 6.4), (31.0, 13.7, 6.4), (31.0, 15.0, ZS), (X_HEAD, 15.0, ZS)], ROOF, (0, 1, -0.2))
    portal()
    belfry()


def portal():
    """Covarrubias's portal: four bundles of shafts with their pinnacles, eight saints, the arch, the ogee gable with St John."""
    with A.at(0, 2.95, ZL):
        d = T.op("round", 0.0, 3.5, 0.0, 6.8, 10)
        T.wall(-5.5, 5.5, 0.0, 10.7, LIME * 0.98, None, [d], w=0.45, mat=L_, course=0)
        for k in (-1, 1):
            A.add(L_, [(k * 5.5, 0, 0), (k * 5.5, 0, 0.45), (k * 5.5, 10.7, 0.45), (k * 5.5, 10.7, 0)], LIME, (k, 0, 0))
        T.reveal(L_, d, 1.0, LIME * 0.93, None, 0.45, sill=PAVE)
        T.arch(L_, d, 0.35, LIME * 1.03, 0.5, edge=0.05)
        T.arch(L_, T.op("round", 0.0, 4.5, 0.0, 7.3, 10), 0.3, LIME * 1.05, 0.72, edge=0.27)
        A.flat("madera", T.outline(d), WOOD, -0.5)
        A.rect("madera", -0.03, 0.03, 0.0, 6.7, WOOD * 0.6, -0.48)
        for i in range(10):
            for j in range(11):
                u, y = -1.5 + i * 0.333, 0.5 + 0.55 * j
                if abs(u) > 0.06 and (y < 5.0 or u * u + (y - 5.05) ** 2 < 2.3):
                    A.rect("hierro", u - 0.05, u + 0.05, y - 0.05, y + 0.05, IRON * 1.3, -0.47)
        for k in (-1, 1):
            for u in (3.0, 4.95):
                for dx, r in ((-0.24, 0.17), (0.0, 0.23), (0.24, 0.17)):
                    A.prism(L_, r, r * 0.95, 0.8, 10.4, LIME * 1.03, 6, k * u + dx, 0.62)
                A.bx(L_, k * u - 0.52, k * u + 0.52, 0.0, 0.8, 0.45, 1.05, LIME, "xXZY")
                for y in (4.6, 10.2):
                    A.bx(L_, k * u - 0.46, k * u + 0.46, y, y + 0.3, 0.45, 0.98, LIME * 1.04, "xXZYy")
                pin(k * u, 0.62, 10.7, 0.34, 3.9, LIME, 5)
            for y in (2.3, 6.0):
                statue(k * 3.98, y, 0.72, 1.75, LIME * 1.02)
                canopy(k * 3.98, y + 1.95, 0.65, LIME, 1.2, 0.3)
            statue(k * 2.05, 2.1, 0.75, 1.45, LIME)
        A.bx(L_, -5.6, 5.6, 10.5, 10.75, 0.0, 0.85, LIME * 1.04, "xXZYy")
        P = [(2.65, 10.75), (2.6, 11.7), (2.2, 12.6), (1.5, 13.1), (1.05, 13.2), (0.75, 13.7), (0.3, 14.3), (0.0, 15.2)]
        ring = P + [(-u, y) for u, y in P[-2::-1]]
        A.slab(L_, ring, 0.0, 0.42, LIME)
        O = [(u * 1.0, y) for u, y in P]
        for sg in (-1, 1):
            Q = [(sg * u, y) for u, y in P]
            I = [(sg * u * 0.86, 10.75 + (y - 10.75) * 0.93) for u, y in P]
            A.strip(L_, I, Q, LIME * 1.05, 0.55)
            for (a, b), (c, e) in zip(Q, Q[1:]):
                A.add(L_, [(a, b, 0.0), (c, e, 0.0), (c, e, 0.55), (a, b, 0.55)], LIME, (sg * 0.6, 1, 0))
        n = T.op("round", 0.0, 1.1, 11.0, 13.2, 6)
        A.flat(L_, T.outline(n), LIME * 0.75, 0.44)
        T.arch(L_, n, 0.12, LIME * 1.06, 0.52, edge=0.08)
        statue(0.0, 11.25, 0.65, 1.7, LIME * 1.04)
        A.bx(L_, -0.42, 0.42, 14.9, 15.9, 0.0, 0.5, LIME, "xXzZYy")                   # the shield and the cross
        A.bx(L_, -0.11, 0.11, 15.9, 17.6, 0.15, 0.37, LIME * 1.03, "xXzZY")
        A.bx(L_, -0.6, 0.6, 16.75, 16.98, 0.15, 0.37, LIME * 1.03, "xXzZYy")
        for j, (r, h) in enumerate(((1.6, 0.08), (1.25, 0.0))):
            A.bx("losas", -4.0 - r, 4.0 + r, -1.5, h + 0.02, 0.0, 1.2 + r, PAVE, "xXZY")


def west_door(g):
    A.slab(L_, [(-2.7, g - 1.0), (2.7, g - 1.0), (2.7, g + 7.6), (1.6, g + 8.3), (0.6, g + 8.8), (0.0, g + 9.8), (-0.6, g + 8.8), (-1.6, g + 8.3), (-2.7, g + 7.6)], 0.0, 0.35, LIME * 0.98)
    o = T.op("round", 0.0, 2.7, g, g + 5.2, 8)
    T.arch(L_, o, 0.45, LIME * 1.04, 0.5, edge=0.15)
    A.flat("madera", T.outline(o), WOOD, 0.38)
    A.flat(L_, T.outline(T.op("round", 0.0, 2.0, g + 6.0, g + 8.0, 6)), LIME * 0.86, 0.37)
    A.bx(L_, -0.1, 0.1, g + 6.2, g + 7.8, 0.36, 0.5, LIME * 1.05, "xXZYy")
    A.bx(L_, -0.5, 0.5, g + 7.1, g + 7.3, 0.36, 0.5, LIME * 1.05, "xXZYy")
    for k in (-1, 1):
        for y in (1.6, 5.0):
            statue(k * 2.15, g + y, 0.6, 1.3, LIME)


def belfry():
    """The bell gable over the north-west corner: two arches, crested, between its pinnacles."""
    y0 = NAVE_TOP
    for s in (1, -1):
        with A.at(90 * s, 30.0, 21.6):
            O = [T.op("round", k * 1.45, 1.35, y0 + 1.7, y0 + 4.5, 6) for k in (-1, 1)]
            T.wall(-3.1, 3.1, y0 - 0.1, y0 + 5.6, GRAN * 1.06, None, O, w=0.55, mat=G_, course=0)
            for o in O:
                T.arch(L_, o, 0.2, LIME, 0.6, edge=0.05)
                if s > 0:
                    T.reveal(G_, o, 1.1, GRAN, None, 0.55)
                    A.lat("hierro", [(0.46, y0 + 2.75), (0.38, y0 + 2.95), (0.27, y0 + 3.5), (0.12, y0 + 3.7), (0.0, y0 + 3.7)], (0.34, 0.33, 0.25), 10, o["u"], 0.0)
                    A.bx("madera", o["u"] - 0.68, o["u"] + 0.68, y0 + 3.65, y0 + 3.9, -0.12, 0.12, WOOD)
            A.add(G_, [(3.1, y0, 0.55), (3.1, y0, -0.55), (3.1, y0 + 5.6, -0.55), (3.1, y0 + 5.6, 0.55)], GRAN, (1, 0, 0))
            A.bx(L_, -3.3, 3.3, y0 + 5.6, y0 + 5.9, 0.0, 0.75, LIME, "xXZYy")
            fleurons(-3.1, 3.1, y0 + 5.9, LIME, 0.5, 0.62, 0.5, 0.0)
    for z in (18.7, 21.6, 24.5):
        pin(30.0, z, y0 + 5.9, 0.42, 3.4 if z != 21.6 else 4.2, LIME, 5)


# ── The cloister ─────────────────────────────────────────────────────────────────
YF, YM, YE = 0.3, 8.0, 12.55


def mixt(u, w, y0, y1):
    """A mixtilinear arch: a basket arch with a small ogee at its crown."""
    h, r = w / 2, y1
    return dict(u=u, P=[(y0, h), (r - 1.55, h), (r - 1.15, h * 0.95), (r - 0.8, h * 0.8), (r - 0.62, h * 0.62), (r - 0.55, h * 0.45), (r - 0.4, h * 0.26), (r, 0.0)])


def cloister():
    C = CLOI
    A.deck("losas", GALLERY, YF, PAVE, [COURT])
    A.deck("losas", GALLERY, YM + 0.25, PAVE * 0.9, [COURT])
    under = A.cap(GALLERY, YM - 0.6, C * 0.55, holes=[COURT], up=False)
    A.mesh(R_, under)
    for a, b, L in A.sides(GALLERY):                                              # the inner walls of the walks
        with A.side(b, a):
            A.rect(L_, -L / 2, L / 2, YF - 1.0, YM, C * 0.62, 0.0)
            A.rect(R_, -L / 2, L / 2, YM, 14.2, C * 0.72, 0.0)
    G, Cc = ccw(GALLERY), ccw(COURT)
    gm = [min(G, key=lambda g: math.dist(g, c)) for c in Cc]
    for i in range(4):
        a, b, ga, gb = Cc[i], Cc[(i + 1) % 4], gm[i], gm[(i + 1) % 4]
        A.add("teja", [(a[0], YE + 0.3, a[1]), (b[0], YE + 0.3, b[1]), (gb[0], 14.0, gb[1]), (ga[0], 14.0, ga[1])], ROOF, (0, 1, 0))
    for a, b, L in A.sides(COURT):
        with A.side(b, a):
            n = 5
            g = L / n
            us = [g * (k - 2) for k in range(n)]
            w = g - 1.3
            lo = [T.op("pointed", u, w, YF, 6.5, 7) for u in us]
            hi = [mixt(u, w + 0.2, YM + 0.3, 11.75) for u in us]
            T.wall(-L / 2, L / 2, FOUND, YM - 0.1, C, None, lo, mat=L_, course=0)
            T.wall(-L / 2, L / 2, YM - 0.1, YE, C, None, hi, mat=L_, course=0)
            for k, (u, o, q) in enumerate(zip(us, lo, hi)):
                T.reveal(L_, o, 0.6, C * 0.93, None)
                T.reveal(L_, q, 0.5, C * 0.93, None)
                T.arch(L_, o, 0.2, C * 1.05, 0.06, edge=0.06)
                T.arch(L_, T.op("pointed", u, w + 0.65, YF, 6.95, 7), 0.12, C * 1.03, 0.14, edge=0.14)
                T.arch(L_, q, 0.24, C * 1.05, 0.1, edge=0.1)
                A.bx(L_, u - w / 2, u + w / 2, YF, YF + 0.55, -0.45, -0.05, C, "zZY")
                A.bx(L_, u - 0.08, u + 0.08, YF + 0.55, 4.9, -0.36, -0.2, C, "xXzZ")     # the tracery
                for e in (-1, 1):
                    for d in (-0.2, -0.36):
                        T.arch(L_, T.op("pointed", u + e * w / 4, w / 2 - 0.25, 3.9, 5.0, 5), 0.11, C * (1.02 if d > -0.3 else 0.85), d)
                    A.ring(L_, u + e * w * 0.2, 5.35, 0.18, 0.3, C, -0.2, 8)
                A.ring(L_, u, 5.75, 0.2, 0.33, C, -0.2, 8)
                A.balustrade(L_, u - w / 2 - 0.1, u + w / 2 + 0.1, YM + 0.3, 1.0, C * 1.02, -0.1, 0.3, 0.16)
                if k % 2:
                    A.flat(L_, [(u - 0.3, YM + 1.2), (u - 0.3, YM + 0.65), (u, YM + 0.4), (u + 0.3, YM + 0.65), (u + 0.3, YM + 1.2)], C * 1.05, 0.0)
            A.bx(L_, -L / 2, L / 2, YM - 0.12, YM + 0.12, 0.0, 0.2, C * 1.05, "ZYy")
            for k in range(1, n):
                u = g * (k - n / 2)
                pier(u, C)
            A.bx(L_, -L / 2, L / 2, YE - 0.25, YE, 0.0, 0.3, C * 1.04, "ZYy")
            A.balustrade(L_, -L / 2, L / 2, YE, 0.85, C, 0.25, 0.3, 0.16)
            fleurons(-L / 2, L / 2, YE + 0.85, C * 1.02, 0.35, 0.5, 0.24, 0.0)
        with A.at(0, *a):
            c0 = arr(COURT).mean(0) - arr(a)
        t = math.degrees(math.atan2(c0[0], c0[1]))
        with A.at(t, *a):
            pier(0.0, C, 0.55)


def pier(u, C, out=0.7):
    A.bx(L_, u - 0.42, u + 0.42, FOUND, YM - 0.1, 0.0, out, C, "xXZY")
    A.bx(L_, u - 0.55, u + 0.55, FOUND, 1.1, 0.0, out + 0.12, C, "xXZY")
    A.lat(L_, [(0.1, 4.2), (0.36, 4.7), (0.3, 5.0), (0.42, 5.4), (0.32, 5.7), (0.4, 6.2), (0.22, 6.8), (0.05, 7.6)], C * 1.04, 7, u, out - 0.02)
    A.lat(L_, [(0.16, 2.9), (0.24, 3.1), (0.24, 3.2), (0.0, 3.2)], C, 6, u, out + 0.1)
    A.bx(L_, u - 0.3, u + 0.3, YM, YE + 0.9, 0.0, out * 0.72, C * 1.02, "xXZ")
    A.add(L_, [(u - 0.42, YM - 0.1, out), (u + 0.42, YM - 0.1, out), (u + 0.3, YM + 0.6, out * 0.72), (u - 0.3, YM + 0.6, out * 0.72)], C, (0, 1, 1))
    pin(u, out * 0.72 - 0.3, YE + 0.9, 0.29, 3.6, C * 1.02, 6)


def garden():
    c0 = arr(COURT).mean(0)
    y = YF - 0.1
    A.deck("suelo", COURT, y, (0.60, 0.52, 0.42))
    e = arr(COURT[0]) - arr(COURT[1])
    ang = math.degrees(math.atan2(-e[1], e[0]))
    ang = ang if abs(ang) < 90 else ang - 180
    with A.at(ang, *c0):
        for a in (-1, 1):
            for b in (-1, 1):
                x, z = a * 4.7, b * 4.7
                A.bx("jardin", x - 3.3, x + 3.3, y, y + 0.12, z - 3.3, z + 3.3, (0.34, 0.43, 0.22), "Y")
                for q in (-1, 1):
                    A.bx("jardin", x - 3.5, x + 3.5, y, y + 0.6, z + q * 3.3 - 0.22, z + q * 3.3 + 0.22, (0.22, 0.34, 0.18), "xXzZY")
                    A.bx("jardin", x + q * 3.3 - 0.22, x + q * 3.3 + 0.22, y, y + 0.6, z - 3.3, z + 3.3, (0.22, 0.34, 0.18), "xXzZY")
        A.lat(L_, [(1.3, y), (1.3, y + 0.15), (0.85, y + 0.15), (0.85, y + 0.95), (0.62, y + 0.95), (0.62, y + 0.4), (0.0, y + 0.4)], CLOI, 8, 0.0, 0.0)
        for q in (-1, 1):
            A.bx("hierro", q * 0.75 - 0.05, q * 0.75 + 0.05, y + 0.9, y + 2.6, -0.05, 0.05, IRON)
        A.bx("hierro", -0.8, 0.8, y + 2.5, y + 2.62, -0.05, 0.05, IRON)
        A.fir(-5.0, -5.0, y, 14.0, 2.5, arr((0.18, 0.29, 0.20)), 11)
        K.oak(4.7, 4.7, y, 3.1, 21, (0.22, 0.34, 0.16), 14)
        K.oak(4.8, -4.8, y, 1.9, 31, (0.27, 0.40, 0.17), 9)
        K.oak(-4.8, 4.8, y, 1.8, 41, (0.27, 0.40, 0.17), 9)
        r = np.random.default_rng(5)
        for k in range(14):
            a = r.uniform(0, 6.28)
            A.clump(8.9 * math.cos(a) if k % 2 else r.uniform(-8, 8), y + 0.4, 8.9 * math.sin(a), 0.6, arr((0.27, 0.40, 0.19)) * r.uniform(0.85, 1.1), 60 + k, 6, 0.8)


# ── The convent ranges ───────────────────────────────────────────────────────────
def sash_(o, c=CLOI):
    T.reveal(R_, o, 0.25, RENDER * 0.95, DARK, 0.0, "vidrio")
    T.arch(L_, o, 0.13, GRAN * 1.05, 0.03)


def ranges():
    B0 = low(RANGES + EAST_RANGE)
    inner = lambda m: abs(m[0]) < 17.4 and -26.6 < m[1] < 7  # noqa: E731
    for a, b, L in A.sides(RANGES):
        m = (arr(a) + arr(b)) / 2
        with A.side(a, b):
            if inner(m):
                A.rect(R_, -L / 2, L / 2, 8.0, 13.0, RENDER, -0.0)
                continue
            n = int(L / 3.7) if L > 5 else 0
            O = [T.op("flat", L * ((k + 0.5) / n - 0.5), 0.95, y, y + 1.55) for k in range(n) for y in (2.9, 8.3)]
            T.wall(-L / 2, L / 2, B0, 12.7, RENDER, None, O, mat=R_, course=0)
            for o in O:
                sash_(o)
            A.bx(R_, -L / 2, L / 2, 12.7, 13.0, 0.0, 0.25, RENDER * 1.04, "ZYy")
            A.rect(G_, -L / 2, L / 2, B0, 0.9, GRAN * 0.97, 0.06)
    A.deck("suelo", RANGES, 12.98, PAVE)
    A.hip("teja", [(-17.4, -24.3), (21.0, -24.3), (21.0, -31.5), (-17.4, -31.5)], 13.0, 2.4, ROOF, (0, 3.6), 0.3)
    A.hip("teja", [(-27.9, -24.7), (-17.3, -24.7), (-17.3, -30.7), (-27.9, -30.7)], 13.0, 2.0, ROOF * 0.98, (3.0, 0), 0.3)
    A.hip("teja", [(13.0, 6.9), (13.0, -25.0), (23.5, -25.0), (23.5, 6.9)], 13.02, 2.6, ROOF * 1.03, (0, 4.5), 0.3)
    A.hip("teja", [(7.0, -31.0), (7.0, -36.1), (13.9, -36.1), (13.9, -31.0)], 13.0, 1.8, ROOF, (0, 3.0), 0.3)
    A.hip("teja", [(20.0, -23.6), (25.6, -23.6), (25.6, -30.3), (20.0, -30.3)], 13.0, 1.6, ROOF * 0.97, (0, 3.0), 0.3)
    # the east range, on the street: the entrance with its calvary
    E = 14.0
    for a, b, L in A.sides(EAST_RANGE):
        n = arr((-(b[1] - a[1]), b[0] - a[0])) / L
        with A.side(a, b):
            if n[0] < -0.9 and L > 10:
                y = gy(*((arr(a) + arr(b)) / 2 + n * 1.5))
                O = []
                if a[1] < -9 and b[1] < -9:
                    d, nic = T.op("flat", 0.0, 2.3, y, y + 4.0), T.op("round", 0.0, 3.4, y + 5.3, y + 10.2, 9)
                    O = [d, nic, T.op("flat", 5.2, 0.95, y + 6.2, y + 7.6)]
                else:
                    O = [T.op("flat", -4.5, 0.95, y + 6.2, y + 7.6), T.op("flat", 1.0, 0.95, y + 5.8, y + 7.0), T.op("pointed", -2.0, 0.95, y + 1.5, y + 3.9, 5), T.op("pointed", 3.4, 0.95, y + 1.5, y + 3.9, 5),
                         T.op("pointed", 5.9, 0.8, y + 5.0, y + 7.4, 5)]
                T.wall(-L / 2, L / 2, B0, E - 0.5, RENDER, None, O, mat=R_, course=0)
                for o in O:
                    if o["P"][0][1] < 0.6:
                        sash_(o)
                A.rect(G_, -L / 2, L / 2, B0, y + 0.9, GRAN * 0.97, 0.06)
                A.bx(L_, -L / 2, L / 2, E - 1.15, E - 1.05, 0.0, 0.1, RENDER * 1.08, "ZYy")
                if len(O) == 3:
                    calvary(y, d, nic)
                else:
                    for u in (-6.0, 0.6, 5.0):
                        A.bx(G_, u - 0.65, u + 0.65, B0, y + 4.2, 0.0, 1.1, GRAN * 1.04, "xXZ")
                        A.add(G_, [(u - 0.65, y + 4.2, 1.1), (u + 0.65, y + 4.2, 1.1), (u + 0.65, y + 5.0, 0.0), (u - 0.65, y + 5.0, 0.0)], GRAN * 1.08, (0, 1, 1))
                        for k in (-1, 1):
                            A.add(G_, [(u + k * 0.65, y + 4.2, 0.0), (u + k * 0.65, y + 4.2, 1.1), (u + k * 0.65, y + 5.0, 0.0)], GRAN, (k, 0, 0))
            else:
                A.rect(R_, -L / 2, L / 2, B0 if n[1] < -0.5 else 7.5, E - 0.5, RENDER, 0.0)
            A.bx(R_, -L / 2, L / 2, E - 0.5, E, 0.0, 0.3, RENDER * 1.03, "ZYy")
    A.hip("teja", [(-26.1, 6.0), (-27.95, -25.3), (-16.3, -25.6), (-15.4, 6.0)], E, 2.9, ROOF * 1.02, (0, 5.0), 0.3)


def calvary(y, d, nic):
    """The door of the convent and over it the niche with the stone cross, the Virgin and St John."""
    T.reveal(L_, d, 0.8, GRAN, DARK, 0.0, "madera", sill=PAVE)
    for k in (-1, 1):
        A.bx(L_, *sorted((k * 1.15, k * 1.8)), y - 1.0, y + 4.0, 0.0, 0.3, GRAN * 1.08, "xXZY")
        A.prism(L_, 0.2, 0.18, y + 0.5, y + 3.7, GRAN * 1.1, 8, k * 1.5, 0.38)
    A.bx(L_, -1.95, 1.95, y + 4.0, y + 4.9, 0.0, 0.35, GRAN * 1.08, "xXZYy")
    A.bx(L_, -2.15, 2.15, y + 4.9, y + 5.2, 0.0, 0.6, GRAN * 1.12, "xXZYy")
    T.reveal(R_, nic, 0.45, RENDER * 0.95, RENDER * 1.03, 0.0, R_)
    T.arch(L_, nic, 0.2, RENDER * 1.06, 0.05, edge=0.05)
    A.bx(L_, -0.16, 0.16, y + 5.9, y + 9.7, -0.4, -0.12, GRAN * 1.12, "xXZYy")
    A.bx(L_, -1.15, 1.15, y + 8.3, y + 8.62, -0.4, -0.12, GRAN * 1.12, "xXZYy")
    A.flat(L_, [(-0.35, y + 5.3), (-0.35, y + 4.6), (0.0, y + 4.25), (0.35, y + 4.6), (0.35, y + 5.3)], GRAN * 1.15, 0.62)
    A.ball(L_, 0.0, y + 5.5, 0.1, 0.42, GRAN * 1.1, 8, (1.9, 0.6, 0.8))
    for k in (-1, 1):
        A.lat(L_, [(0.2, y + 5.2), (0.42, y + 5.6), (0.42, y + 5.75), (0.0, y + 5.75)], GRAN * 1.1, 8, k * 1.05, 0.0)
        A.person(L_, k * 1.05, y + 5.75, 0.0, 1.75, GRAN * 1.14)


def main():
    head()
    lantern()
    nave()
    cloister()
    garden()
    ranges()
    A.save(QID, vary=0.07, freq=0.2)


if __name__ == "__main__":
    main()
