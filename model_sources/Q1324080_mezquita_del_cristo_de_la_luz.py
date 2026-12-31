"""
Mezquita del Cristo de la Luz, or Mosque of Bab al-Mardum (Q1324080), Toledo — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: a small neighbourhood mosque finished in December 999 (foundation inscription: built for Ahmad ibn
Hadidi under the direction of Musa ibn Ali and Sa'ada); the Mudéjar apse added to the east about 1187, when it
became the hermitage of the Holy Cross (later Cristo de la Luz); public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 114522030: the square mosque 8.66 × 8.8 m (Wikipedia: about 9 m) and, to the north-east,
  the 12th-century addition, a straight bay 3.8 m long and a semicircular apse as wide as the mosque; long axis
  at 57.4°.
- Main façade: the south-west one on Calle Cristo de la Luz, with the foundation inscription, facing 237.4°.
- Heights measured on a frontal photo of that façade (Wikimedia Commons, «Fachada sudoeste de la Mezquita del
  Cristo de la Luz (Toledo).jpg», scaled by the 8.66 m of its width, ±5 %): three doorways (the central one with a
  horseshoe arch, the side ones lobed) up to 2.6–2.9 m, the band of interlaced blind arches 3.1–4.7 m, the sebka
  lattice 5.2–5.8 m, the brick inscription and the corbelled cornice from 6.8 to 7.4 m. The north-west façade on
  the patio has three horseshoe arches inside round ones and polylobed arches with two-colour voussoirs above;
  the apse two tiers of blind arcades (round arches below, horseshoe arches above) on a masonry plinth (photos
  «Apse of Cristo de la Luz, Toledo, Spain.jpg», «Mezquita de Bab al-Mardum (Toledo).jpg»).
- The roofs are seldom seen: low tiled hipped roofs, the central bay of the nine raised a little (as its dome is
  inside), and a half cone over the apse — estimated.
- The garden of Cristo de la Luz (OSM way 257671838) and the patio between it and the mosque go down the slope to
  the north-west: three terraces (levels from the IGN MDT05), the patio with the well, the crossing paths with a
  small pool (chahar bagh, Wikipedia), trees and a palm from the orthophoto and the photos.
Brick and Toledo masonry (rubble with brick courses), Arab tiles.

Axes (docs/MODEL_SPEC.md): +Y up, the south-west façade faces +Z, +X to the south-east (heading − 90°), origin at the
centroid of the OSM outline; y = 0 is the street in front of the middle of the south-west façade (ground_at). The
street rises to the south-east and the ground falls about 8 m to the bottom of the garden ("ground": "keep").

    python model_sources/Q1324080_mezquita_del_cristo_de_la_luz.py   -> models/Q1324080/model.glb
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
from meshkit import Mesh, merge, box, cyl, lathe, tube, quad, extrude, offset, crumple, noise3, write_glb  # noqa: E402

rng = np.random.default_rng(999)

BRICK = np.array((0.88, 0.765, 0.635))
BRICK_L = np.array((0.84, 0.70, 0.55))
MASON = np.array((0.80, 0.745, 0.66))
RED = np.array((0.68, 0.42, 0.33))
GRANITE = np.array((0.74, 0.725, 0.69))
RECESS = np.array((0.60, 0.43, 0.33))
ROOF = np.array((0.66, 0.47, 0.36))
DARK = (0.10, 0.09, 0.08)
IRON = (0.08, 0.09, 0.08)
SAND = (0.74, 0.62, 0.46)
PAVE = (0.70, 0.66, 0.60)
GRASS = (0.38, 0.47, 0.24)
WATER = (0.22, 0.36, 0.42)
FOUND = -4.0

XW = 4.33                     # half-width of the mosque and of the apse
ZF, ZM = 8.13, -0.68          # the south-west façade and the old qibla wall (start of the 12th-century bay)
ZA = -4.6                     # centre of the apse half circle
EAVE = 6.8                    # top of the walls, under the corbelled cornice
CORN = 7.4
PATIO = -1.6
TERR = [(-18.0, -3.4), (-25.0, -5.2), (-40.0, -7.2)]     # (x of the upper edge, level) of the garden terraces
GARDEN_RING = [(-8.22, -29.98), (-14.31, -2.13), (-33.34, -6.05), (-26.48, -33.63)]   # OSM way 257671838


def jit(c, k=1.0, s=0.03):
    return tuple(np.clip(np.asarray(c) * k * (1 + rng.normal(0, s)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def frustum(ax, az, y0, bx, bz, y1, c, top=True):
    lo = [(-ax, y0, -az), (ax, y0, -az), (ax, y0, az), (-ax, y0, az)]
    hi = [(-bx, y1, -bz), (bx, y1, -bz), (bx, y1, bz), (-bx, y1, bz)]
    F = []
    for i in range(4):
        j = (i + 1) % 4
        F += [(i, 4 + j, j), (i, 4 + i, 4 + j)]
    if top and bx > 0 and bz > 0:
        F += [(4, 6, 5), (4, 7, 6)]
    return Mesh(lo + hi, F, c)


def arch_face(w, h, c, seg=10, horseshoe=0.0):
    """A flat arched shape facing +z, foot at y = 0, centred on x = 0 (horseshoe > 0 closes the arch below its
    springing, as a fraction of the radius)."""
    r = w / 2 * (1 + horseshoe)
    yc = h - r
    t0 = -math.asin(min(0.95, horseshoe)) if horseshoe else 0.0
    pts = [(r * math.cos(t), yc + r * math.sin(t)) for t in np.linspace(t0, math.pi - t0, seg + 1)]
    V = [(0.0, 0.0, 0.0), (w / 2, 0.0, 0.0)] + [(x, y, 0.0) for x, y in pts] + [(-w / 2, 0.0, 0.0)]
    F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
    return Mesh(V, F, c)


def arch_ring(w, h, c, r_tube=0.09, seg=10, horseshoe=0.0):
    """The brick voussoirs round an arch, as a tube along its curve (facing +z, foot at y = 0)."""
    r = w / 2 * (1 + horseshoe) + r_tube
    yc = h - w / 2 * (1 + horseshoe)
    t0 = -math.asin(min(0.95, horseshoe)) if horseshoe else 0.0
    return tube([(r * math.cos(t), yc + r * math.sin(t), 0.0) for t in np.linspace(t0, math.pi - t0, seg + 1)], r_tube, c, 5)


def place(ms, x, y, z, ang):
    """Turn features built facing +z by ang about y (Ry), then move them to (x, y, z)."""
    return [m.copy().R(0, ang, 0).T(x, y, z) for m in ms]


def blind_arch(w, h, depth=0.05, horseshoe=0.0, ring=BRICK, fill=RECESS):
    return [arch_face(w, h, jit(fill), horseshoe=horseshoe).T(0, 0, depth),
            arch_ring(w, h, jit(ring, 1.05), horseshoe=horseshoe).T(0, 0, depth)]


def cornice_band(ring_pts, y0):
    """The brick cornice: a row of corbels (modillions) under a projecting brick crown, on a closed outline."""
    out = [extrude(offset(ring_pts, 0.05), y0, y0 + 0.25, jit(BRICK_L, 0.95), top=False),
           extrude(offset(ring_pts, 0.32), y0 + 0.4, y0 + 0.6, jit(BRICK, 1.05))]
    P = ring_pts + ring_pts[:1]
    for (xa, za), (xb, zb) in zip(P, P[1:]):
        L = math.hypot(xb - xa, zb - za)
        if L < 1e-6:
            continue
        nx, nz = (zb - za) / L, -(xb - xa) / L          # outward normal (the ring is counter-clockwise in x, z)
        n = max(1, int(L / 0.42))
        for k in range(n):
            t = (k + 0.5) / n
            x, z = xa + (xb - xa) * t, za + (zb - za) * t
            out.append(B(x - 0.08, x + 0.08, y0 + 0.25, y0 + 0.4, z - 0.08, z + 0.08, jit(BRICK, 0.9)).T(nx * 0.14, 0, nz * 0.14))
    return out


def ccw(ring):
    a = sum(ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1] for i in range(len(ring)))
    return ring if a > 0 else ring[::-1]


def apse_ring(n=14):
    """Outline of the 12th-century addition: the straight bay and the half circle."""
    return [(XW, ZM)] + [(XW * math.cos(t), ZA - XW * math.sin(t)) for t in np.linspace(0, math.pi, n + 1)] + [(-XW, ZM)]


# ── The mosque ───────────────────────────────────────────────────────────────────
BK = "ladrill"


def plain(L, y0, y1, ops=(), c=BRICK, w=0.0, mat=BK):
    T.wall(-L / 2, L / 2, y0, y1, c, None, ops, w=w, mat=mat, course=0)


def door(o, d=0.45, c=BRICK, t=0.3, w=0.0):
    """The jambs, the ring of voussoirs and the iron lattice that closes it."""
    T.reveal(BK, o, d, c * 0.92, (0.16, 0.15, 0.14), w, "hierro")
    T.arch(BK, o, t, BRICK * np.array((1.0, 0.94, 0.9)), w + 0.03, edge=0.03)


def cornice(L, y, step=0.4, h=0.62):
    T.corbels(BK, -L / 2, L / 2, y, h, step, BRICK, 0.0)
    A.bx(BK, -L / 2 - 0.5, L / 2 + 0.5, y + h, y + h + 0.12, -0.2, 0.55, BRICK * 1.05, "xXZYy")


def south_west():
    """The street front: three doors, the interlaced arches, the lattice, the inscription of the year 390 in brick."""
    L = 2 * XW
    ds = [T.op("lobe", -2.75, 0.95, 0.12, 2.5, 4), T.op("shoe", -0.15, 1.5, 0.12, 2.95, 7), T.op("shoe", 2.6, 1.15, 0.12, 2.5, 7)]
    plain(L, FOUND, 3.1, ds)
    for o in ds:
        door(o)
    A.bx("arenisca", -L / 2 - 0.02, -L / 2 + 0.75, FOUND, 1.75, 0.0, 0.03, GRANITE, "XZY")
    A.bx("arenisca", 0.9, 1.7, 0.1, 1.5, 0.0, 0.03, GRANITE, "xXZY")
    # six blind arches, and over them the semicircles that cross each other from pier to pier
    p, y0, ys = 1.24, 3.1, 3.95
    us = [(k - 2.5) * p for k in range(6)]
    ops = [T.op("pshoe", u, 0.8, y0 + 0.12, 4.78, 5) for u in us]
    plain(L, y0, 5.12, ops)
    for o in ops:
        T.reveal(BK, o, 0.28, BRICK * 0.92, MASON * 0.93, 0.0, "mamposter")
    for k in range(7):
        u = us[0] - p / 2 + k * p
        t = np.linspace(math.pi / 2 if k == 0 else math.pi, math.pi / 2 if k == 6 else 0, 7 if k in (0, 6) else 13)
        r0, r1 = p * 0.88, p * 1.0
        A.strip(BK, [(u + r0 * math.cos(a), ys + r0 * math.sin(a)) for a in t], [(u + r1 * math.cos(a), ys + r1 * math.sin(a)) for a in t], BRICK * (1.04 if k % 2 else 0.97), 0.05 + 0.02 * (k % 2))
        if k < 7:
            A.bx("arenisca", u - 0.24, u + 0.24, y0 - 0.02, y0 + 0.14, 0.0, 0.14, GRANITE * 1.05, "xXZYy")
            A.bx(BK, u - 0.09, u + 0.09, y0 + 0.14, ys - 0.2, 0.0, 0.07, BRICK, "xXZ")
    # the lattice in its frame of saw-tooth bricks
    f = T.op("flat", 0.0, 6.7, 5.38, 5.98)
    plain(L, 5.12, 6.2, [f])
    T.reveal(BK, f, 0.3, BRICK * 0.85, RECESS * 0.45, 0.0)
    n = 22
    for k in range(-1, n + 1):
        for sg in (-1, 1):
            a, b = -3.35 + 6.7 * k / n, -3.35 + 6.7 * (k + 2) / n
            if sg < 0:
                a, b = b, a
            q = [(a, 5.38), (b, 5.98)]
            lo, hi = min(a, b), max(a, b)
            if lo < -3.36 or hi > 3.36:
                continue
            A.strip(BK, [(a - 0.035, 5.38), (b - 0.035, 5.98)], [(a + 0.035, 5.38), (b + 0.035, 5.98)], BRICK * (1.05 if sg > 0 else 0.98), -0.02 if sg > 0 else -0.05)
    T.dentils(BK, -3.7, 3.7, 5.2, 0.12, 0.17, BRICK * 1.03, 0.0)
    T.dentils(BK, -3.7, 3.7, 6.03, 0.12, 0.17, BRICK * 1.03, 0.0)
    for sg in (-1, 1):
        for k in range(5):
            A.bx(BK, sg * 3.6 - 0.1, sg * 3.6 + 0.1, 5.36 + 0.13 * k, 5.43 + 0.13 * k, 0.0, 0.07, BRICK, "xXZYy")
    # the Kufic inscription: uprights of different heights on a line
    r = np.random.default_rng(390)
    plain(L, 6.2, EAVE + 0.75)
    A.bx(BK, -3.9, 3.9, 6.24, 6.29, 0.0, 0.06, BRICK * 1.05, "xXZYy")
    u = -3.8
    while u < 3.75:
        w_, h_ = r.choice((0.05, 0.05, 0.12)), r.choice((0.12, 0.2, 0.32))
        A.bx(BK, u, u + w_, 6.29, 6.29 + h_, 0.0, 0.06, BRICK * 0.95, "xXZY")
        if h_ < 0.15:
            A.bx(BK, u - 0.06, u + w_ + 0.06, 6.29, 6.34, 0.0, 0.06, BRICK * 0.95, "xXZY")
        u += w_ + r.choice((0.07, 0.11, 0.16))
    cornice(L, EAVE)


def north_west():
    """The front of the patio: three horseshoe doors inside round arches, six horseshoe niches with red and white voussoirs."""
    L = ZF - ZM
    y0 = PATIO + 0.05
    us = [(k - 1) * 2.62 + 0.15 for k in range(3)]
    outer = [T.op("round", u, 1.75, y0, 3.35, 8) for u in us]
    plain(L, FOUND, 3.95, outer)
    for k, (u, o) in enumerate(zip(us, outer)):
        T.arch(BK, o, 0.32, BRICK * 1.04, 0.05, edge=0.05)
        T.reveal(BK, o, 0.55, BRICK * 0.95, None)
        i = T.op("shoe", u, 1.05, y0, 1.75, 7)
        plain_ = [(u - 0.9, u + 0.9)]
        for a, b in plain_:
            T.wall(a, b, y0, 1.95, BRICK, None, [i], w=-0.55, mat=BK, course=0)
            T.wall(a, b, 1.95, 3.4, MASON, BRICK, (), w=-0.55, step=0.5, course=0.09)
        T.reveal(BK, i, 0.35, BRICK * 0.9, (0.13, 0.12, 0.11), -0.55, "hierro")
        T.arch(BK, i, 0.24, BRICK * 1.06, -0.52, edge=0.03)
        for sg in (-1, 1):
            A.bx(BK, *sorted((u + sg * 0.46, u + sg * 0.8)), 0.52, 0.68, -0.55, -0.42, BRICK * 1.08, "xXZYy")
        for x in (u - 1.2, u + 1.2):                                              # alfiz
            A.bx(BK, x - 0.05, x + 0.05, 2.5, 3.8, 0.0, 0.05, BRICK * 1.05, "xXZ")
    A.bx(BK, -L / 2 + 0.2, L / 2 - 0.2, 3.78, 3.9, 0.0, 0.07, BRICK * 1.05, "xXZYy")
    A.bx("arenisca", L / 2 - 0.62, L / 2 + 0.02, FOUND, 1.75, 0.0, 0.03, GRANITE, "xZY")
    vs = [(k - 2.5) * 1.28 + 0.1 for k in range(6)]
    ops = [T.op("shoe", v, 0.5, 4.0, 5.12, 6) for v in vs]
    plain(L, 3.95, EAVE + 0.75, ops)
    for k, (v, o) in enumerate(zip(vs, ops)):
        T.reveal(BK, o, 0.3, BRICK * 0.9, MASON * 0.85 if k not in (0, 3) else DARK, 0.0, "mamposter")
        cy, r0, r1 = o["P"][-1][0] - 0.29, 0.31, 0.58
        t = np.linspace(-0.45, math.pi + 0.45, 15)
        for j, (a, b) in enumerate(zip(t, t[1:])):                                # voussoirs, red and white by turns
            A.flat(BK if j % 2 else "stucco", [(v + r * math.cos(q), cy + r * math.sin(q)) for r, q in ((r0, a), (r1, a), (r1, b), (r0, b))], RED if j % 2 else np.array((0.86, 0.80, 0.70)), 0.04)
        o2 = T.op("lobe", v, 0.72, 5.3, 5.98, 3)
        A.flat(BK, T.outline(o2), RECESS * 0.95, 0.015)
        T.arch(BK, o2, 0.13, BRICK * 1.04, 0.05)
    T.dentils(BK, -L / 2, L / 2, 6.2, 0.13, 0.17, BRICK * 1.03, 0.0)
    T.dentils(BK, -L / 2, L / 2, 6.45, 0.13, 0.17, BRICK * 1.03, 0.0)
    cornice(L, EAVE)


def mosque():
    with A.side((-XW, ZF), (XW, ZF)):
        south_west()
    with A.side((-XW, ZM), (-XW, ZF)):
        north_west()
    with A.side((XW, ZF), (XW, ZM)):                                              # the plain side: rubble boxed in brick
        L = ZF - ZM
        o = [T.op("shoe", 2.7, 1.0, 0.5, 2.7, 6), T.op("round", -1.2, 0.5, 4.6, 5.7, 4), T.op("round", 1.4, 0.5, 4.6, 5.7, 4)]
        T.wall(-L / 2, L / 2, FOUND, EAVE + 0.75, MASON, BRICK, o, step=0.72, course=0.16, quoin=0.8)
        for q in o:
            T.reveal(BK, q, 0.35, BRICK * 0.9, DARK)
            T.arch(BK, q, 0.2, BRICK * 1.04, 0.03)
        cornice(L, EAVE)
    zc, y = (ZF + ZM) / 2, EAVE + 0.74
    X, Z = XW + 0.6, (ZF - ZM) / 2 + 0.6
    for sx, sz in ((0, 1), (1, 0), (0, -1), (-1, 0)):                              # a low hip up to the raised middle bay
        a = (X, Z) if sx == 0 else (Z, X)
        with A.at({(0, 1): 0, (1, 0): 90, (0, -1): 180, (-1, 0): 270}[(sx, sz)], 0.0, zc):
            A.add("teja", [(-a[0], y, a[1]), (a[0], y, a[1]), (1.5, y + 1.0, 1.5), (-1.5, y + 1.0, 1.5)], ROOF * rng.uniform(0.94, 1.05), (0, 1, 0.3))
            A.rect(BK, -1.45, 1.45, y + 0.8, y + 1.75, BRICK, 1.45)
            o = T.op("round", 0.0, 0.5, y + 1.05, y + 1.6, 3)
            A.flat("vidrio", T.outline(o), DARK, 1.47)
            A.bx(BK, -1.65, 1.65, y + 1.75, y + 1.88, 1.2, 1.65, BRICK * 1.04, "xXZYy")
            A.add("teja", [(-1.75, y + 1.88, 1.75), (1.75, y + 1.88, 1.75), (0.0, y + 2.7, 0.0)], ROOF * rng.uniform(0.94, 1.05), (0, 1, 0.5))
    A.prism("hierro", 0.03, 0.02, y + 2.6, y + 3.6, IRON, 5, 0.0, zc)
    A.ball("hierro", 0.0, y + 2.8, zc, 0.09, IRON, 6)
    A.bx("hierro", -0.22, 0.22, y + 3.25, y + 3.3, zc - 0.02, zc + 0.02, IRON)
    # the iron railing on its stone kerb before the street front
    zr = ZF + 1.0
    A.bx("arenisca", -XW - 0.2, XW + 0.2, FOUND, 0.32, ZF, zr + 0.2, GRANITE)
    for x in np.linspace(-XW, XW, 40):
        A.bx("hierro", x - 0.018, x + 0.018, 0.32, 2.05, zr - 0.018, zr + 0.018, IRON, "xXzZ")
    for x in np.linspace(-XW, XW, 5):
        A.bx("hierro", x - 0.04, x + 0.04, 0.32, 2.4, zr - 0.04, zr + 0.04, IRON, "xXzZ")
        A.ball("hierro", x, 2.45, zr, 0.09, IRON, 6)
    for h in (0.5, 1.85):
        A.bx("hierro", -XW, XW, h, h + 0.05, zr - 0.03, zr + 0.03, IRON, "zZYy")


# ── The Mudéjar apse (about 1187) ────────────────────────────────────────────────
def apse():
    """Rubble foot, a tier of double round arches, a saw-tooth course, a tier of lobed arches over horseshoe niches, the cornice."""
    N = 9
    pts = [(XW * math.cos(t), ZA - XW * math.sin(t)) for t in np.linspace(0, math.pi, N + 1)]
    faces = [((XW, ZM), (XW, ZA), 3)] + [(a, b, 1) for a, b in zip(pts, pts[1:])] + [((-XW, ZA), (-XW, ZM), 3)]
    y0, y1, y2, y3 = PATIO + 1.15, 2.35, 2.62, 5.75
    top = EAVE - 0.35
    for i, (a, b, n) in enumerate(faces):
        L = math.dist(a, b)
        with A.side(a, b):
            w = 1.02 if n == 1 else 0.86
            us = [0.0] if n == 1 else [(k - 1) * 1.2 for k in range(3)]
            T.wall(-L / 2, L / 2, FOUND, y0, MASON * 0.86, BRICK * 0.95, (), step=0.8, course=0.07)
            lo = [T.op("round", u, w, y0 + 0.02, y1 - 0.32, 6) for u in us]
            plain(L, y0, y1, lo)
            hi = [T.op("lobe", u, w, y2 + 0.05, y3 - 0.45, 4) for u in us]
            plain(L, y2, y3, hi)
            for u, o in zip(us, lo):
                T.arch(BK, o, 0.17, BRICK * 1.05, 0.03)
                T.nested(o, 0.12, T.op("round", u, w * 0.62, y0 + 0.02, y1 - 0.62, 5), 0.12, BRICK * 0.97, BRICK * 0.88, fmat=BK)
            for k, (u, o) in enumerate(zip(us, hi)):
                T.arch(BK, o, 0.15, BRICK * 1.05, 0.03)
                win = (i, k) in ((3, 0), (6, 0), (8, 0), (10, 1))
                T.nested(o, 0.13, T.op("shoe", u, w * 0.5, y2 + 0.05, y3 - 0.95, 5), 0.3 if win else 0.12, BRICK * 0.97, DARK if win else BRICK * 0.88, fmat="vidrio" if win else BK)
            A.rect(BK, -L / 2, L / 2, y1, y2, BRICK, 0.0)
            T.dentils(BK, -L / 2, L / 2, y1 + 0.06, 0.12, 0.17, BRICK * 1.03, 0.0)
            A.bx(BK, -L / 2 - 0.01, L / 2 + 0.01, y1 + 0.18, y2, 0.0, 0.1, BRICK * 1.04, "ZYy")
            A.rect(BK, -L / 2, L / 2, y3, top + 0.72, BRICK, 0.0)
            for q in (y3 + 0.02, y3 + 0.33):
                T.dentils(BK, -L / 2, L / 2, q, 0.12, 0.17, BRICK * 1.03, 0.0)
                A.bx(BK, -L / 2 - 0.01, L / 2 + 0.01, q + 0.12, q + 0.18, 0.0, 0.1, BRICK * 1.04, "ZYy")
            e = 0.55 * math.tan(math.pi / 2 / N) if n == 1 else 0.0
            T.corbels(BK, -L / 2 + 0.19, L / 2 - 0.19, top, 0.6, 0.38, BRICK, 0.0)
            A.add(BK, [(-L / 2 - e, top + 0.6, 0.55), (L / 2 + e, top + 0.6, 0.55), (L / 2 + e, top + 0.72, 0.55), (-L / 2 - e, top + 0.72, 0.55)], BRICK * 1.05, (0, 0, 1))
            A.add(BK, [(-L / 2, top + 0.6, 0.0), (L / 2, top + 0.6, 0.0), (L / 2 + e, top + 0.6, 0.55), (-L / 2 - e, top + 0.6, 0.55)], BRICK * 0.7, (0, -1, 0))
    # the tiled roof: a half cone, and two slopes over the straight bay up to the mosque
    y, ridge, o = top + 0.73, top + 2.1, XW + 0.62
    P = [(o * math.cos(t), ZA - o * math.sin(t)) for t in np.linspace(0, math.pi, 19)]
    for a, b in zip(P, P[1:]):
        A.add("teja", [(a[0], y, a[1]), (b[0], y, b[1]), (0.0, ridge, ZA)], ROOF * rng.uniform(0.95, 1.05), (a[0] + b[0], 6.0, a[1] + b[1] - 2 * ZA))
    for sg in (-1, 1):
        A.add("teja", [(sg * o, y, ZA), (sg * o, y, ZM + 0.1), (0.0, ridge, ZM + 0.1), (0.0, ridge, ZA)], ROOF, (sg * 0.3, 1, 0))


# ── The patio and the garden on the slope ───────────────────────────────────
def clip_x(poly, xlo, xhi):
    def clip(P, keep, inter):
        out = []
        for i in range(len(P)):
            a, b = P[i - 1], P[i]
            if keep(b):
                if not keep(a):
                    out.append(inter(a, b))
                out.append(b)
            elif keep(a):
                out.append(inter(a, b))
        return out

    def at_x(xv):
        return lambda a, b: (xv, a[1] + (b[1] - a[1]) * (xv - a[0]) / (b[0] - a[0]))
    P = clip(poly, lambda p: p[0] >= xlo, at_x(xlo))
    return clip(P, lambda p: p[0] <= xhi, at_x(xhi)) if P else []


def blob(cx, cy, cz, r, flat, col, seed, seg=9, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    m = lathe(prof, col, seg).S(1, flat, 1)
    crumple(m, r * 0.28, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        return np.clip(np.outer(0.68 + 0.42 * t + 0.14 * (noise3(v, 0.9, seed) - 0.5), c), 0, 1)
    return m.paint(tint)


def tree(x, z, y, h, crown, seed):
    rr = np.random.default_rng(seed)
    out = [cyl(0.3, 0.2, h * 0.5, (0.38, 0.30, 0.24), 7).T(x, y, z)]
    for k in range(8):
        a = rr.uniform(0, 2 * math.pi); d = crown * 0.28 * rr.random()
        out.append(blob(x + d * math.cos(a), y + h * (0.58 + 0.2 * rr.random()), z + d * math.sin(a),
                        crown * (0.28 + 0.1 * rr.random()), 0.8, (0.22, 0.34, 0.16), seed + k))
    return out


def cypress(x, z, y, h, seed):
    return [cyl(0.2, 0.15, 1.0, (0.35, 0.26, 0.2), 7).T(x, y, z),
            blob(x, y + 0.8 + (h - 0.8) / 2, z, 0.9, (h - 0.8) / 1.8, (0.14, 0.24, 0.13), seed, seg=10, rings=8)]


def palm(x, z, y, h, seed):
    """A Canary palm: a thick straight trunk and a round crown of arching fronds."""
    rr = np.random.default_rng(seed)
    out = [cyl(0.45, 0.38, h, (0.45, 0.36, 0.27), 9).T(x, y, z)]
    top = np.array([x, y + h, z])
    for k in range(16):
        a = k * 2 * math.pi / 16 + rr.normal(0, 0.1)
        d = np.array([math.cos(a), 0, math.sin(a)])
        pts = [top + d * 3.2 * t + np.array([0, 1.4 * math.sin(math.pi * t * 0.8) - 0.6 * t, 0]) for t in np.linspace(0, 1, 5)]
        out.append(tube(pts, 0.22, (0.28, 0.42, 0.18), 4))
    out.append(blob(*top, 0.7, 0.8, (0.30, 0.42, 0.2), seed))
    return out


def railing(pts, y, h=1.1):
    out = []
    for (xa, za), (xb, zb) in zip(pts, pts[1:]):
        L = math.hypot(xb - xa, zb - za)
        n = max(1, int(L / 1.6))
        for k in range(n + 1):
            x, z = xa + (xb - xa) * k / n, za + (zb - za) * k / n
            out.append(B(x - 0.03, x + 0.03, y, y + h, z - 0.03, z + 0.03, IRON))
        for yy in (y + 0.1, y + h):
            out.append(tube([(xa, yy, za), (xb, yy, zb)], 0.025, IRON, 4))
    return out


def garden():
    parts = []
    # the patio along the north-west façade, with the well; a retaining wall down to the garden
    patio = [(-15.43, 3.0), (-12.15, -12.0), (-1.0, -12.0), (-1.0, 3.0)]
    parts.append(extrude(patio, FOUND - 4.0, PATIO, jit(MASON, 0.95), top_c=SAND))
    parts.append(B(-8.4, -4.33, PATIO, PATIO + 0.05, ZM - 0.2, 2.9, PAVE))
    parts.append(lathe([(0.0, 0), (0.75, 0), (0.75, 0.75), (0.55, 0.75), (0.55, 0.1), (0.0, 0.1)], jit(MASON, 1.15), 18).T(-9.0, PATIO, -5.0))
    for z in (-5.7, -4.36):
        parts.append(B(-9.03, -8.97, PATIO, PATIO + 2.0, z, z + 0.06, IRON))
    parts.append(B(-9.04, -8.96, PATIO + 1.95, PATIO + 2.02, -5.7, -4.3, IRON))
    parts += railing([(-15.2, 2.0), (-12.15, -12.0)], PATIO)
    # steps down from the patio to the garden
    for k in range(9):
        y = PATIO - (k + 1) * (PATIO - TERR[0][1]) / 9
        parts.append(B(-12.7 - 0.35 * (k + 1), -12.7 - 0.35 * k, FOUND - 6, y + 0.2, -10.5, -8.5, jit(MASON, 1.1)))
    # three terraces with their retaining walls
    hi = -8.0
    for xlo, lv in TERR:
        piece = clip_x(GARDEN_RING, xlo, hi)
        if len(piece) >= 3:
            parts.append(extrude(piece, FOUND - 8.0, lv, jit(MASON, 0.93), top_c=SAND))
            parts.append(extrude(offset(piece, -0.6), lv - 0.1, lv + 0.05, GRASS))
        hi = xlo
    # the chahar bagh in the upper terrace: crossing paths and a small pool in the middle
    cx, cz, y = -13.2, -16.0, TERR[0][1]
    parts.append(B(cx - 0.8, cx + 0.8, y, y + 0.1, cz - 8.0, cz + 8.0, PAVE))
    parts.append(B(cx - 3.2, cx + 1.9, y, y + 0.1, cz - 0.8, cz + 0.8, PAVE))
    parts.append(B(cx - 1.3, cx + 1.3, y, y + 0.35, cz - 1.3, cz + 1.3, jit(MASON, 1.15)))
    parts.append(B(cx - 1.05, cx + 1.05, y + 0.1, y + 0.3, cz - 1.05, cz + 1.05, WATER))
    return parts


def trees():
    """The trees of the orthophoto and the photographs: big crowns in the lower garden, the cedar, cypresses, the palm, hedges."""
    lv = lambda x: TERR[0][1] if x > -18 else (TERR[1][1] if x > -25 else TERR[2][1])  # noqa: E731
    for k, (x, z, r) in enumerate(((-21.0, -12.0, 3.6), (-22.0, -24.0, 3.2), (-29.0, -16.0, 3.4), (-14.5, -26.0, 2.8))):
        K.oak(x, z, lv(x), r, 40 + k, (0.24, 0.33, 0.17), 11)
    A.fir(-16.8, -20.5, lv(-16.8), 13.0, 2.6, (0.17, 0.27, 0.19), 5)
    for k, (x, z, y, h) in enumerate(((-11.3, -6.6, PATIO, 8.0), (-10.6, -10.8, PATIO, 6.0))):
        A.lat("jardin", [(0.0, y + 0.3), (0.55, y + 1.0), (0.7, y + h * 0.35), (0.45, y + h * 0.75), (0.0, y + h)], (0.17, 0.26, 0.15), 8, x, z)
    A.prism("madera", 0.32, 0.27, PATIO, PATIO + 5.5, (0.42, 0.34, 0.26), 8, -6.5, -10.4)
    for k in range(18):
        a = k * 2 * math.pi / 18
        c, q = math.cos(a), math.sin(a)
        L = [(0.0, 0.0), (0.9, 0.75), (1.9, 0.75), (2.8, -0.1)]
        for (r0, h0), (r1, h1) in zip(L, L[1:]):
            y = PATIO + 5.4
            A.add("jardin", [(-6.5 + r0 * c - 0.22 * q, y + h0, -10.4 + r0 * q + 0.22 * c), (-6.5 + r0 * c + 0.22 * q, y + h0, -10.4 + r0 * q - 0.22 * c),
                             (-6.5 + r1 * c + 0.2 * q, y + h1, -10.4 + r1 * q - 0.2 * c), (-6.5 + r1 * c - 0.2 * q, y + h1, -10.4 + r1 * q + 0.2 * c)], (0.30, 0.42, 0.20), (0, 1, 0))
    r = np.random.default_rng(3)
    for t in np.linspace(0, 1, 9):                                                 # the hedge along the edge of the patio
        A.clump(-14.6 + 2.6 * t, PATIO + 0.35, 1.0 - 12.0 * t, 0.65, np.array((0.25, 0.37, 0.18)) * r.uniform(0.9, 1.1), int(90 + 9 * t), 5, 0.6)


def back_wall():
    """The rubble wall that holds the slope behind the patio and the apse."""
    H = terrain_height("Q1324080")
    P = [(-12.1, -12.1), (-9.4, -12.1), (-6.6, -12.1), (-3.8, -12.1), (-1.0, -12.1), (1.8, -12.1)]
    for a, b in zip(P, P[1:]):
        L = math.dist(a, b)
        y = max(float(np.asarray(H(p[0], p[1] - 0.8)).ravel()[0]) for p in (a, b)) + 0.55
        with A.side(a, b):
            A.bx("mamposter", -L / 2 - 0.05, L / 2 + 0.05, PATIO - 1.5, y, -0.35, 0.25, MASON, "xXzZ")
            A.bx(BK, -L / 2 - 0.1, L / 2 + 0.1, y, y + 0.14, -0.42, 0.32, BRICK, "xXzZYy")


def material(m):
    c = np.asarray(m.c).mean(0)
    if c.max() < 0.12:
        return "hierro"
    if c[2] > c[0] + 0.1:
        return "water"
    return "jardin" if c[1] > c[0] + 0.05 else "mamposter"


def main():
    mosque()
    apse()
    for m in garden():
        k = material(m)
        T.solid(k, m, None, 0, ("losas", np.array((0.74, 0.70, 0.62))) if k == "mamposter" else None)
    trees()
    back_wall()
    A.save("Q1324080", vary=0.07, freq=0.5)


if __name__ == "__main__":
    main()
