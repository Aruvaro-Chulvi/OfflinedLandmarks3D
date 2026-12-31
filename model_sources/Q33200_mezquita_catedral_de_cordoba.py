"""
Mezquita-catedral de Córdoba (Q33200) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the mosque of ʿAbd al-Raḥmān I (786) with the extensions of ʿAbd al-Raḥmān II, al-Ḥakam II (962–966) and
al-Manṣūr (987–991); the Renaissance cathedral set in its middle from 1523 (the Hernán Ruiz family, Juan de Ochoa) and
the bell tower round the old minaret (Hernán Ruiz III, 1593–1617). Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 12617845 and its building:parts (© OpenStreetMap contributors, ODbL), saved in
  Q33200_osm.json in the model's axes: outline, patio, the 19 naves, cathedral, chapels, trees, fountains, doors.
- PNOA orthophoto (IGN, CC BY 4.0): roofs, lanterns and raised roofs over the naves, east buttresses and raised
  pavement, chapel roofs, walks of the patio.
- IGN MDS05 (CC BY 4.0): naves 11 m on average, transept and choir walls 26–28 m, choir ridge 34 m, crossing 40 m,
  Villaviciosa axis 15–19 m, octagonal chapel 22 m. IGN MDT05: the levels of the streets.
- Wikipedia: bell tower 54 m; 19 naves; patio 130 x 50 m.
- Photographs on Wikimedia Commons: caliphal doors (horseshoe arch in its alfiz, gallery of interlaced arches, side
  lattices), stepped merlons, arched balconies of the south front, choir and transept with their buttresses, two-tier
  drum of the crossing, front of the hall to the patio, storeys of the tower.

Axes (docs/MODEL_SPEC.md): +Y up, the north front (patio, tower, Puerta del Perdón) +Z (330.6°), +X to the west-south-
west; y = 0 is the floor of the patio.

    python model_sources/Q33200_mezquita_catedral_de_cordoba.py   -> models/Q33200/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
from meshkit import Mesh  # noqa: E402

QID = "Q33200"
D = json.loads((Path(__file__).resolve().parent / "Q33200_osm.json").read_text("utf-8"))
P = D["parts"]
arr = np.array
SAND = arr((0.90, 0.82, 0.69))
LIGHT = arr((0.93, 0.87, 0.755))
CATH = arr((0.92, 0.84, 0.70))
PLAST = arr((0.94, 0.87, 0.72))
OCHRE = arr((0.93, 0.79, 0.54))
WHITE = arr((0.95, 0.94, 0.90))
SOUTH = arr((0.93, 0.835, 0.665))
TILE = arr((0.68, 0.55, 0.44))
GREY = arr((0.44, 0.46, 0.46))
RED = arr((0.76, 0.49, 0.38))
DARK = arr((0.12, 0.11, 0.10))
BRONZE = arr((0.55, 0.45, 0.24))
IRON = arr((0.16, 0.15, 0.15))
EARTH = arr((0.68, 0.61, 0.51))
PAVE = arr((0.70, 0.67, 0.61))
ORANGE = arr((0.22, 0.36, 0.15))
S_, C_, T_ = "sillares", "arenisca", "teja"
FOUND, EAVE, WALL, BUTT = -9.0, 9.7, 10.5, 11.5
R = np.random.default_rng(786)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def box(ring):
    a = np.asarray(ring, float)
    return (*[float(v) for v in (a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max())],)


def street(side, s):
    p = D["street_profile"][side]
    return float(np.interp(s, [a for a, _ in p], [b for _, b in p]))


AISLES = sorted({tuple(round(v, 1) for v in box(v["ring"])[:2]) for v in P.values() if v["tags"].get("roof:shape") == "gabled" and v["tags"].get("height") == "13"})
BUTTS = [b for b in (box(v["ring"]) for v in P.values() if v["tags"].get("height") == "10")
         if not 62.4 < b[1] < 63.75 and b[1] - b[0] <= 4.2 and b[3] - b[2] <= 4.6 and (b[0] > 61.5 or b[1] < -62.8 or b[3] < -86.0) and (b[1] - b[0] > 1.0)]
EAST = [(-64.5, -63.1, z - 1.3, z + 1.3) for z in (-66.3, -52.7, -39.4, -26.2, -13.0, 0.2, 13.0, 26.3, 52.0, 64.5, 77.0)]


# ── small pieces ─────────────────────────────────────────────────────────────
def merlon_mesh():
    p = [(-0.5, 0), (0.5, 0), (0.5, 0.42), (0.29, 0.42), (0.29, 0.8), (0.0, 1.2), (-0.29, 0.8), (-0.29, 0.42), (-0.5, 0.42)]
    t, n = 0.2, len(p)
    V = [(x, y, t) for x, y in p] + [(x, y, -t) for x, y in p]
    f = [(0, 1, 2), (0, 2, 8), (7, 3, 4), (7, 4, 6), (6, 4, 5)]
    F = f + [tuple(n + i for i in q[::-1]) for q in f]
    W, G = list(V), list(F)
    for i in range(1, n):
        j = (i + 1) % n
        k = len(W)
        W += [V[i], V[j], V[n + j], V[n + i]]
        G += [(k, k + 2, k + 1), (k, k + 3, k + 2)]
    return W, G


MV, MF = merlon_mesh()


def merlons(a, b, y, inset=0.25, step=1.5, k=1.0, c=LIGHT):
    L = math.dist(a, b)
    if L < 1.0:
        return
    n = max(1, round(L / step))
    with A.side(a, b):
        for i in range(n):
            u = -L / 2 + (i + 0.5) * L / n
            A.mesh(C_, Mesh([(x * k + u, y - 0.02 + h * k, z - inset) for x, h, z in MV], MF, c * R.uniform(0.9, 1.03)))


def arc(u, y, r, a0, a1, n):
    return [(u + r * math.cos(t), y + r * math.sin(t)) for t in np.linspace(math.radians(a0), math.radians(a1), n)]


def voussoirs(u, y, r0, r1, n, w, low=-24, c0=LIGHT, c1=RED, mat="stone"):
    I, O = arc(u, y, r0, 180 - low, low, n + 1), arc(u, y, r1, 180 - low, low, n + 1)
    for k in range(n):
        A.flat(mat, [O[k + 1], O[k], I[k], I[k + 1]], c1 if k % 2 else c0, w)


def block(x0, x1, z0, z1, y0, y1, c, mat=C_, ops=None, top=None, skip=()):
    """Four walls; ops(side 'n s e w', L) gives the openings of each."""
    for a, b, L in A.sides(rect(x0, x1, z0, z1)):
        s = "n" if a[1] == b[1] == z1 else "s" if a[1] == b[1] else "w" if a[0] == x1 else "e"
        if s in skip:
            continue
        with A.side(a, b):
            al = ops(s, L) if ops else []
            A.wall(mat, -L / 2, L / 2, y0, y1, c, 0, [o[0] for o in al])
            for o, d, pane in al:
                A.recess(mat, o, d, c * 0.95, pane, 0)
    if top is not None:
        A.deck(mat, rect(x0, x1, z0, z1)[::-1], y1, top)


def hip(x0, x1, z0, z1, y, h, c=TILE, over=0.0, ends=(None, None), axis=None, wall=None):
    """A tiled roof; its ridge along the longer side."""
    x0, x1, z0, z1 = x0 - over, x1 + over, z0 - over, z1 + over
    along_x = (x1 - x0 > z1 - z0) if axis is None else axis == "x"
    Q = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)] if along_x else [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]
    c = c * R.uniform(0.94, 1.05)
    r0, r1 = A.hip(T_, Q, y, h, c, ends)
    if math.dist(r0, r1) > 1.5:
        A.limb(T_, (r0[0], y + h, r0[1]), (r1[0], y + h, r1[1]), 0.17, 0.17, c * 1.08, 4)
    for e, p, q, r, s in ((ends[0], Q[0], Q[3], r0, -1), (ends[1], Q[1], Q[2], r1, 1)):
        if e == 0 and wall is not None:
            A.add(C_, [(p[0], y, p[1]), (q[0], y, q[1]), (r[0], y + h, r[1])], wall, (s, 0, 0) if along_x else (0, 0, s))


def octagon(x, z, ap):
    r = ap / math.cos(math.pi / 8)
    return [(x + r * math.cos(t), z + r * math.sin(t)) for t in np.arange(8) * math.pi / 4 + math.pi / 8]


# ── doors ────────────────────────────────────────────────────────────────────
def caliphal(k, sides=True, gothic=False):
    """A door of the mosque: leaves, horseshoe arch in its alfiz, gallery of arches above, lattice windows beside."""
    K = lambda pts: [(u * k, y * k) for u, y in pts]                                    # noqa: E731
    r = lambda mat, u0, u1, y0, y1, c, w: A.rect(mat, u0 * k, u1 * k, y0 * k, y1 * k, c, w)      # noqa: E731
    b = lambda mat, u0, u1, y0, y1, w0, w1, c: A.bx(mat, u0 * k, u1 * k, y0 * k, y1 * k, w0, w1, c, "xXyYZ")    # noqa: E731
    # the panel, open at the door
    A.flat(C_, K([(-3.1, -0.3), (-1.15, -0.3), (-1.15, 3.7), (1.15, 3.7), (1.15, -0.3), (3.1, -0.3), (3.1, 11.9), (-3.1, 11.9)]), LIGHT, 0.3)
    for s in (-1, 1):
        A.add(C_, [(s * 3.1 * k, -0.3 * k, 0), (s * 3.1 * k, 11.9 * k, 0), (s * 3.1 * k, 11.9 * k, 0.3), (s * 3.1 * k, -0.3 * k, 0.3)], LIGHT * 0.95, (s, 0, 0))
        A.add(C_, [(s * 1.15 * k, 0, 0.3), (s * 1.15 * k, 3.7 * k, 0.3), (s * 1.15 * k, 3.7 * k, 0.03), (s * 1.15 * k, 0, 0.03)], LIGHT * 0.8, (-s, 0, 0))
    r("bronce", -1.15, 1.15, 0, 3.7, BRONZE, 0.04)
    b("bronce", -0.05, 0.05, 0, 3.7, 0.04, 0.09, BRONZE * 0.7)
    b(C_, -1.5, 1.5, 3.7, 4.05, 0.3, 0.42, LIGHT * 1.02)
    A.flat(C_, K(arc(0, 4.75, 1.3, 210, -30, 13)), LIGHT * 0.82, 0.33)
    if gothic:                                                                         # Palacio: the ogee arch
        for t, w, c in ((1.62, 0.42, LIGHT * 0.95), (2.05, 0.38, LIGHT * 1.02)):
            A.strip(C_, K(arc(0, 4.75, t - 0.3, 200, -20, 13)), K(arc(0, 4.75, t, 200, -20, 13)), c, w)
        A.flat(C_, K([(-1.2, 6.45), (1.2, 6.45), (0.25, 7.2), (0, 8.3), (-0.25, 7.2)]), LIGHT, 0.4)
    else:
        voussoirs(0, 4.75 * k, 1.32 * k, 2.2 * k, 15, 0.36, -30)
    for u0, u1, y0, y1 in ((-3.0, -2.5, 4.05, 7.9), (2.5, 3.0, 4.05, 7.9), (-2.5, 2.5, 7.4, 7.9)):       # alfiz
        b("stone", u0, u1, y0, y1, 0.3, 0.38, LIGHT * 1.02 if gothic else RED * 1.12)
    for u0, u1, y0, y1 in ((-2.38, -2.28, 4.05, 7.3), (2.28, 2.38, 4.05, 7.3), (-2.38, 2.38, 7.2, 7.3)):
        r(C_, u0, u1, y0, y1, LIGHT * 1.05, 0.34)
    if not gothic:
        for i in range(5):                                                             # the gallery
            u = (i - 2) * 1.0
            q = [(u - 0.38, 8.15)] + arc(u, 9.95, 0.42, 205, -25, 8) + [(u + 0.38, 8.15)]
            A.flat("stone", K(q), RED * (1.05 if i % 2 == 0 else 1.25) if i % 2 == 0 else LIGHT * 0.78, 0.33)
            voussoirs(u * k, 9.95 * k, 0.43 * k, 0.66 * k, 6, 0.36, 0)
        for i in range(6):
            A.prism("marmol", 0.075 * k, 0.075 * k, 8.15 * k, 9.7 * k, (0.88, 0.86, 0.82), 4, (i - 2.5) * 1.0 * k, 0.4)
        b(C_, -2.95, 2.95, 10.95, 11.15, 0.3, 0.4, LIGHT * 1.03)
    b(C_, -3.2, 3.2, 11.6, 11.95, 0.0, 0.5, LIGHT * 1.04)
    if sides:
        for s in (-1, 1):
            u = s * 4.05
            b(C_, u - 0.93, u + 0.93, 3.9, 9.4, 0.0, 0.2, LIGHT)
            r("marmol", u - 0.5, u + 0.5, 5.4, 7.0, WHITE, 0.23)
            for i in (-1, 0, 1):                                                       # the marble lattice
                for j in range(4):
                    A.flat("stone", K([(u + i * 0.3 - 0.1, 5.65 + j * 0.37), (u + i * 0.3, 5.52 + j * 0.37), (u + i * 0.3 + 0.1, 5.65 + j * 0.37), (u + i * 0.3, 5.78 + j * 0.37)]), DARK * 2, 0.25)
            A.flat("stone", K(arc(u, 7.7, 0.5, 190, -10, 9)), RED * 1.2, 0.23)
            voussoirs(u * k, 7.7 * k, 0.5 * k, 0.82 * k, 9, 0.25, -10)
            b(C_, u - 0.98, u + 0.98, 9.2, 9.5, 0.0, 0.35, LIGHT * 1.04)
            b(C_, u - 0.98, u + 0.98, 3.75, 3.95, 0.0, 0.3, LIGHT * 1.04)
            A.flat("stone", K(arc(u, 2.6, 0.55, 190, -10, 8) + [(u + 0.5, 0.9), (u - 0.5, 0.9)]), SAND * 0.85, 0.03)


def classical(w=2.7, h=4.4, top=9.6):
    """The Renaissance doors: arch or lintel between pilasters, entablature and pediment."""
    a = w / 2
    A.flat(C_, [(-a - 1.5, -0.4), (-a, -0.4), (-a, h - a)] + arc(0, h - a, a, 180, 0, 9)[1:-1] + [(a, h - a), (a, -0.4), (a + 1.5, -0.4), (a + 1.5, 5.9), (-a - 1.5, 5.9)], CATH, 0.35)
    for s in (-1, 1):
        A.add(C_, [(s * a, 0, 0.35), (s * a, h - a, 0.35), (s * a, h - a, 0.03), (s * a, 0, 0.03)], CATH * 0.8, (-s, 0, 0))
        A.add(C_, [(s * (a + 1.5), -0.4, 0), (s * (a + 1.5), 5.9, 0), (s * (a + 1.5), 5.9, 0.35), (s * (a + 1.5), -0.4, 0.35)], CATH * 0.95, (s, 0, 0))
        A.pilaster(C_, s * (a + 0.75), 0, 5.2, 0.75, 0.25, CATH * 1.03, 0.35, "tuscan")
    A.flat("bronce", [(-a, 0), (a, 0)] + arc(0, h - a, a, 0, 180, 9), BRONZE * 0.8, 0.04)
    A.bx(C_, -a - 1.7, a + 1.7, 5.2, 5.9, 0, 0.75, CATH * 1.04, "xXyYZ")
    A.slab(C_, [(-a - 1.7, 5.9), (a + 1.7, 5.9), (0, 5.9 + (a + 1.7) * 0.52)], 0.0, 0.62, CATH)
    if top > 8.5:
        A.flat(C_, [(-0.9, 6.35), (0.9, 6.35), (0, 7.1)], CATH * 0.8, 0.64)


# ── the walls round everything ───────────────────────────────────────────────
def enclosure():
    ring = [(62.83 if 62.4 < x < 63.75 else x, z) for x, z in D["outline"]]              # the frames of the doors are not walls
    for a, b, L in A.sides(ring):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if 17.4 < m[0] < 37.5 and m[1] > 77:                                           # the gate and the tower stand here
            continue
        onb = any(x0 - .05 <= m[0] <= x1 + .05 and z0 - .05 <= m[1] <= z1 + .05 for x0, x1, z0, z1 in BUTTS)
        c = SAND * R.uniform(0.96, 1.03)
        top = BUTT if onb else WALL
        sfront = m[1] < -86.5 and not onb and L > 2.5 and abs(a[1] - b[1]) < 0.6 and not (-2 < m[0] < 14) and not (20 < m[0] < 28)
        with A.side(a, b):
            if sfront and L > 3.4:                                                     # the balconies of the south front
                w = min(4.0, L - 1.1)
                g = street("south", m[0])
                al = [A.op(0, w, g + 0.7, min(-0.9, g + 5.6), w / 2 * 0.8), A.op(0, w, 0.1, 4.9, w / 2 * 0.9), A.op(0, w * 0.92, 6.1, 9.4, w / 2 * 0.6)]
                if al[0][3] - al[0][2] < w * 0.55:
                    al = al[1:]
                A.wall("plaster", -L / 2, L / 2, FOUND, WALL, SOUTH, 0, al)
                for i, o in enumerate(al):
                    d = 0.8
                    A.recess("plaster", o, d, SOUTH * 0.95, SOUTH * 0.97, 0, n=5)
                    A.band("stone", o, 0.22, LIGHT, 0.04, n=5)
                    if o[2] > 0:
                        A.rect("madera", -0.55, 0.55, o[2], o[2] + 2.1, DARK, -d + 0.03)
                        A.bx("stone", -w / 2 - 0.3, w / 2 + 0.3, o[2] - 0.22, o[2], -0.05, 0.55, LIGHT, "xXyYZ")
                        A.bx("hierro", -w / 2 - 0.25, w / 2 + 0.25, o[2] + 0.95, o[2] + 1.02, 0.44, 0.5, IRON, "yYZz")
                        for u in np.linspace(-w / 2 - 0.2, w / 2 + 0.2, 9):
                            A.bx("hierro", u - 0.025, u + 0.025, o[2], o[2] + 0.95, 0.45, 0.49, IRON, "xXZ")
                A.rect("stone", -L / 2, L / 2, 5.3, 5.55, LIGHT, 0.03)
            else:
                A.wall(S_, -L / 2, L / 2, FOUND, top, c, 0)
        merlons(a, b, top)
    for x0, x1, z0, z1 in BUTTS:
        A.deck(S_, rect(x0, x1, z0, z1)[::-1], BUTT, SAND)
        a, b = ((x1, z0), (x1, z1)) if x1 < -60 else ((x0, z1), (x0, z0)) if x0 > 60 else ((x1, z1), (x0, z1))
        with A.side(a, b):
            L = math.dist(a, b)
            A.bx(S_, -L / 2, L / 2, WALL, BUTT, -0.02, 0.0, SAND, "zZ")
    for x0, x1, z0, z1 in EAST:                                                        # not mapped
        c = SAND * R.uniform(0.96, 1.03)
        A.bx(S_, x0, x1, FOUND, BUTT, z0, z1, c, "xzZXY")
        merlons((x0, z0), (x0, z1), BUTT)
        A.bx("stone", x0 - 1.0, x0, 8.9, 9.2, (z0 + z1) / 2 - 0.18, (z0 + z1) / 2 + 0.18, LIGHT * 0.9, "xzZyY")      # spout
    out = ring
    # wall-walk and the floor under the naves
    A.deck("suelo", [tuple(p) for p in (out if A.ring_area(out) > 0 else out[::-1])], WALL - 0.7, SAND * 0.86, holes=[[tuple(p) for p in D["courtyard"]]])


def pavements():
    """The raised pavements along the two long streets, on which the doors stand."""
    for sx, x0, x1, z0, z1, h0, h1 in ((-1, -66.6, -63.0, -86.0, 30.0, -3.5, -0.55), (1, 62.6, 66.4, -84.0, -37.0, -1.75, -1.0)):
        n = 12
        Z = np.linspace(z0, z1, n + 1)
        H = np.interp(Z, (z0, z1), (h0, h1))
        xo = x0 if sx < 0 else x1
        for a, b, p, q in zip(Z, Z[1:], H, H[1:]):
            A.up("losas", [(x0, p, a), (x1, p, a), (x1, q, b), (x0, q, b)], PAVE * R.uniform(0.95, 1.04))
            A.add(S_, [(xo, FOUND, a), (xo, FOUND, b), (xo, q, b), (xo, p, a)], SAND * 0.88, (sx, 0, 0))
        for z, s in ((z0, -1), (z1, 1)):
            y = h0 if s < 0 else h1
            A.add(S_, [(x0, FOUND, z), (x1, FOUND, z), (x1, y, z), (x0, y, z)], SAND * 0.88, (0, 0, s))
            for i in range(5):                                                         # steps at both ends
                A.bx("losas", x0 + 0.1, x1 - 0.1, y - 3, y - 0.17 * (i + 1), *sorted((z + s * 0.35 * i, z + s * 0.35 * (i + 1))), PAVE, "xXYzZ")


def sill(side, z, e):
    if side == "e" and z < 30:
        return float(np.interp(z, (-86, 30), (-3.5, -0.55))) + 0.45
    if side == "w" and -84 < z < -37:
        return float(np.interp(z, (-84, -37), (-1.75, -1.0))) + 0.15
    return e["street_y"]


def doors():
    plain = ("Santa Catalina", "Leche", "Deanes", "Pilar", "Grada", "Caño")
    for e in D["entrances"]:
        n, (nx, nz) = e["name"], e["n"]
        if (nx, nz) == (0, 0) or "Perd" in n:
            continue
        s = "w" if nx > 0 else "e" if nx < 0 else "n"
        y = sill(s, e["z"], e)
        x, z, ang = (62.82, e["z"], 90) if s == "w" else (-63.18, e["z"], -90) if s == "e" else (e["x"], 87.75, 0)
        with A.at(ang, x, z, y):
            if any(q in n for q in plain):
                big = "Santa Cat" in n or "Deanes" in n
                if s == "e" and "Santa Cat" in n:
                    A.M.pop(); A.M.append((math.radians(-90), -63.2, z, y))
                classical(2.9 if big else 2.2, 4.4 if big else 3.9, 9.6 if big else 8)
            elif "Sabat" in n:
                caliphal(0.8, False)
            else:
                k = min(0.98, (10.2 - y) / 12.0)
                caliphal(k, True, "Palacio" in n)
            for i in range(3):
                A.bx("losas", -1.9 - i * 0.25, 1.9 + i * 0.25, -2.2, -0.02 - 0.16 * i, 0.02, 0.75 + 0.32 * i, PAVE, "xXYZ")
    # lattice windows in the bays without a door
    zs = [e["z"] for e in D["entrances"] if abs(e["x"]) > 60]
    for sx, x, lim in ((1, 62.83, 24), (-1, -63.2, 24)):
        q = sorted((b[2] + b[3]) / 2 for b in (BUTTS if sx > 0 else EAST) if (b[0] > 60) == (sx > 0))
        for a, b in zip(q, q[1:]):
            m = (a + b) / 2
            if b - a > 6 and m < lim and min(abs(m - z) for z in zs) > 6:
                with A.at(90 * sx, x, m):
                    A.bx(C_, -1.0, 1.0, 5.2, 8.0, 0, 0.14, LIGHT, "xXyYZ")
                    A.flat("marmol", [(-0.6, 5.5), (0.6, 5.5)] + arc(0, 6.9, 0.6, 0, 180, 7), WHITE, 0.17)
                    for i in range(-1, 2):
                        for j in range(4):
                            A.rect("stone", i * 0.36 - 0.11, i * 0.36 + 0.11, 5.62 + j * 0.42, 5.88 + j * 0.42, DARK * 2, 0.19)


# ── the naves ────────────────────────────────────────────────────────────────
GAPS = [(-14.6, 28.95, -41.6, -1.4), (-32.6, -14.0, -41.2, -2.6), (6.2, 56.2, -52.6, -41.0), (49.4, 62.6, -13.8, -6.5),
        (55.6, 62.0, -34.0, -27.2), (0.0, 13.0, -88.0, -73.3), (-56.4, -49.6, -74.2, -63.6)]


def hall():
    y, h = EAVE, 2.9
    for i, (x0, x1) in enumerate(AISLES):
        x0, x1 = max(x0, -62.3), min(x1, 61.9)
        xm = (x0 + x1) / 2
        z, segs = -86.0, []
        for g in sorted((g[2], g[3]) for g in GAPS if min(g[1], x1) - max(g[0], x0) > 1.6):
            if g[0] > z:
                segs.append((z, g[0]))
            z = max(z, g[1])
        if z < 25.9:
            segs.append((z, 25.9))
        for a, b in segs:
            if b - a > 2:
                hip(x0 + 0.12, x1 - 0.12, a, b, y, h, TILE, ends=(None if a < -85 else 0, 2.6 if b > 25 else 0), axis="z", wall=OCHRE)
        for zd in np.arange(-78, 22, 12.5) + R.uniform(-2, 2):                         # dormers
            if any(g[0] - 1 < xm < g[1] + 1 and g[2] - 2 < zd < g[3] + 2 for g in GAPS) or R.random() < 0.45:
                continue
            u = xm + 1.6
            A.bx("plaster", u - 0.5, u + 0.55, y + 1.0, y + 2.1, zd - 0.45, zd + 0.45, OCHRE, "XzZ")
            A.add("madera", [(u + 0.56, y + 1.3, zd - 0.28), (u + 0.56, y + 1.3, zd + 0.28), (u + 0.56, y + 1.95, zd + 0.28), (u + 0.56, y + 1.95, zd - 0.28)], DARK, (1, 0, 0))
            A.up(T_, [(u - 1.0, y + 2.3, zd - 0.6), (u + 0.7, y + 2.1, zd - 0.6), (u + 0.7, y + 2.1, zd + 0.6), (u - 1.0, y + 2.3, zd + 0.6)], TILE)
    A.deck("suelo", rect(-32.5, -14.2, -41.1, -31.0)[::-1], 13.0, TILE * 1.1)
    A.deck("suelo", rect(-32.5, -14.2, -13.4, -2.7)[::-1], 12.6, TILE)
    for a, b in ((-41.1, -31.0), (-13.4, -2.7)):
        block(-32.5, -14.2, a, b, EAVE - 0.5, 13.0 if a < -30 else 12.6, PLAST, "plaster")
    # the glazed lanterns
    for x, z, s in [(q, -56, 2.0) for q in (-46.5, -40.5, -35, -28.5, -22.5)] + [(q, -55.4, 1.7) for q in (31.7, 38.6, 45.6, 52.3, 58.3)] \
            + [(q, 10.2, 1.9) for q in (-34, -28, -21.7, -16)] + [(-40.5, -37.5, 2.1), (-35, -21.5, 2.3), (-40.5, -5.5, 2.2), (-57, 10.6, 1.6), (-16, -66.5, 2.2), (-9.5, -62.3, 3.0), (-3.4, -62.8, 2.2)]:
        block(x - s, x + s, z - s, z + s, 11.0, 13.4, OCHRE, "plaster", lambda q, L: [(A.op(0, L * 0.62, 12.1, 13.1, 0), 0.12, DARK * 1.6)])
        hip(x - s, x + s, z - s, z + s, 13.4, 1.25, TILE, 0.4)
    # raised roofs over chapels along the walls
    for x0, x1, z0, z1, e in ((-56.3, -49.7, -74, -63.8, 12.4), (-62.2, -56.4, -54.5, -45, 11.6), (-62.2, -56.4, -37.4, -30.4, 11.4), (-56, -50, -37.5, -29.8, 11.6),
                              (-62.2, -56.4, -18, -11, 11.4), (-61.6, -56.2, -5.4, 5.4, 11.4)):
        block(x0, x1, z0, z1, 9.5, e, PLAST, "plaster")
        hip(x0, x1, z0, z1, e, 2.2, TILE, 0.3)


# ── the cathedral ────────────────────────────────────────────────────────────
def fin(x, z, zo, t, high, low, open_):
    """A buttress across the aisle roofs from the high wall at z to its pier at zo."""
    d = 1 if zo > z else -1
    L = abs(zo - z)
    c = CATH * R.uniform(0.95, 1.02)
    top = [(z + d * (L - 2.6) * s, high - (high - low) * (1 - (1 - s) ** 1.7)) for s in np.linspace(0, 1, 6)] + [(zo - d * 2.6, low + 0.6), (zo, low - 0.5)]
    if open_:
        und = [(zo - d * 2.6 - d * (L - 2.6) * math.sin(q), 13.5 + (high - 2.4 - 13.5) * (1 - math.cos(q)) ** 0.8 if q > 0 else 13.5) for q in np.linspace(0, math.pi / 2, 7)]
        pts = top + [(zo, 9.0), (zo - d * 2.6, 9.0)] + und
    else:
        pts = top + [(zo, 9.0), (z, 9.0)]
    with A.at(-90, x):
        A.slab(C_, pts, -t, t, c, skip=())
    A.bx(C_, x - t - 0.12, x + t + 0.12, low - 2.3, low - 2.0, *sorted((zo - d * 2.72, zo + d * 0.12)), c * 1.04, "xXzZyY")


def glass(u, w0, w, y0, y1, c, lights=3):
    """A leaded window with its stone bars, drawn on a wall at w0."""
    a = w / 2
    pts = [(u - a, y0), (u + a, y0)] + arc(u, y1 - a, a, 0, 180, 9)
    A.flat("glass", pts, (0.27, 0.32, 0.37), w0 + 0.02)
    for i in range(1, lights):
        x = u - a + w * i / lights
        A.bx(C_, x - 0.07, x + 0.07, y0, y1 - a + math.sqrt(max(a * a - (x - u) ** 2, 0.01)), w0, w0 + 0.12, c, "xXZ")
    A.bx(C_, u - a, u + a, y1 - a - 0.08, y1 - a + 0.06, w0, w0 + 0.1, c, "yYZ")


def cathedral():
    c, X0, X1 = CATH, 0.3, 28.9
    zn, zs, zc = -13.2, -30.9, -22.1
    bays = (3.1, 9.95, 16.75, 24.15)
    # the choir: deep arches between the buttresses, the windows at the back
    for a, b, L in A.sides(rect(X0, X1, zs, zn)):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        with A.side(a, b):
            if m[0] < 1:
                continue
            if m[0] > 28:                                                              # the west gable
                al = [A.op(u, 1.8, 18.6, 22.6, 0.9) for u in (-4.2, 0.0, 4.2)]
                A.wall("plaster", -L / 2, L / 2, 9.0, 27.2, PLAST, 0, al)
                for o in al:
                    A.recess("plaster", o, 0.35, WHITE, (0.25, 0.27, 0.30), 0)
                    A.band("stone", o, 0.25, WHITE, 0.04)
                A.flat("plaster", [(-L / 2 - 0.3, 27.2), (L / 2 + 0.3, 27.2), (0, 34.0)], PLAST * 1.02, 0.0)
                for u, y in ((-2.6, 28.6), (2.6, 28.6), (0, 30.4)):
                    A.rect("madera", u - 0.4, u + 0.4, y, y + 1.0, DARK, 0.03)
                A.bx(C_, -L / 2, L / 2, 26.8, 27.25, 0, 0.35, c * 1.04, "yYZ")
                continue
            s = 1 if m[1] > zc else -1
            al = [A.op((x - (X0 + X1) / 2) * s, 4.5, 17.0, 25.2, 2.25) for x in bays]
            A.wall(C_, -L / 2, L / 2, 9.0, 27.2, c, 0, al)
            for o in al:
                A.recess(C_, o, 1.8, c * 0.96, c * 0.93, 0, n=5)
                A.band(C_, o, 0.4, c * 1.05, 0.06, n=5)
                glass(o[0], -1.8, 2.6, 18.2, 23.6, c * 1.05)
            A.cornice(C_, -L / 2, L / 2, 26.4, 0.9, 0.6, c * 1.03)
    hip(X0, X1, zs - 0.5, zn + 0.5, 27.3, 6.8, GREY, ends=(0, 0), axis="x")
    for zw, zo in ((zn, -2.4), (zs, -41.4)):                                           # aisles under a lean-to roof
        A.up(T_, [(X0, 17.0, zw), (X1 - 0.9, 17.0, zw), (X1 - 0.9, 11.6, zo), (X0, 11.6, zo)], TILE * 0.95)
        s = 1 if zo > zw else -1
        for x in (X0, X1 - 0.9):
            A.add(C_, [(x, 9.0, zw), (x, 17.0, zw), (x, 11.6, zo), (x, 9.0, zo)], c * 0.95, (1 if x > 10 else -1, 0, 0))
        A.add(C_, [(X0, 9.0, zo), (X1 - 0.9, 9.0, zo), (X1 - 0.9, 11.6, zo), (X0, 11.6, zo)], c * 0.95, (0, 0, s))
        for x in bays[1:]:
            z = zw + s * 4.6
            A.bx("plaster", x - 0.6, x + 0.6, 14.0, 15.9, *sorted((z, z - s * 1.4)), OCHRE, "xXzZ")
            A.add("madera", [(x - 0.35, 14.5, z + s * 0.02), (x + 0.35, 14.5, z + s * 0.02), (x + 0.35, 15.5, z + s * 0.02), (x - 0.35, 15.5, z + s * 0.02)], DARK, (0, 0, s))
            for q in (-1, 1):
                A.up(T_, [(x + q * 0.85, 15.8, z + s * 0.2), (x, 16.5, z + s * 0.2), (x, 16.5, z - s * 2.4), (x + q * 0.85, 15.8, z - s * 2.4)], TILE)
            A.add("plaster", [(x - 0.6, 15.9, z), (x + 0.6, 15.9, z), (x, 16.45, z)], OCHRE, (0, 0, s))
        for x in (6.55, 13.35, 20.35, 28.15):
            fin(x, zw, -1.4 if s > 0 else -41.4, 0.68, 25.0, 19.0, False)
    # transept arms
    x0, x1 = -14.3, 0.4
    for z0, z1, s in ((-13.3, -1.5, 1), (-41.4, -30.9, -1)):
        for a, b, L in A.sides(rect(x0, x1, z0, z1)):
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            face = m[1] == (z1 if s > 0 else z0)
            if m[1] == (z0 if s > 0 else z1):
                continue
            with A.side(a, b):
                al = [A.op(0, 2.7, 15.6, 22.6, 1.35), A.op(-3.9, 1.7, 15.6, 19.2, 0), A.op(3.9, 1.7, 15.6, 19.2, 0)] if face else []
                A.wall(C_, -L / 2, L / 2, 9.0, 26.6, c, 0, al)
                for o in al:
                    A.recess(C_, o, 0.6, c * 0.93, (0.25, 0.30, 0.36), 0)
                    A.band(C_, o, 0.32, c * 1.06, 0.1)
                if face:
                    for x in (-0.6, 0.6):
                        A.bx(C_, x - 0.06, x + 0.06, 15.6, 22.0, -0.6, -0.45, c, "xXZ")
                    for u, y, r in ((0, 24.6, 0.95), (-3.9, 21.6, 0.85), (3.9, 21.6, 0.85)):
                        A.ring(C_, u, y, r, r + 0.35, c * 1.06, 0.1, 14)
                        A.disc("glass", u, y, r, (0.22, 0.27, 0.33), 0.04, 14)
                    for u in (-6.6, -5.5, 5.5, 6.6):                                   # giant pilasters over a plain foot
                        A.pilaster(C_, u, 15.2, 26.0, 0.8, 0.4, c * 1.04, 0, "tuscan")
                    A.bx(C_, -L / 2, L / 2, 14.3, 15.0, 0, 0.55, c * 1.03, "yYZ")
                else:
                    A.pilaster(C_, (L / 2 - 0.8), 15.2, 26.0, 0.9, 0.35, c * 1.04, 0, "tuscan")
                A.cornice(C_, -L / 2 - 0.7, L / 2 + 0.7, 25.9, 1.4, 0.75, c * 1.04, ends=True)
        hip(x0, x1, z0 - 0.4 if s < 0 else z0, z1 if s < 0 else z1 + 0.4, 27.3, 2.2, TILE, 0.3, axis="z", ends=(None, 0) if s < 0 else (0, None))
        for x in (-13.6, -0.5):
            fin(x, z1 if s > 0 else z0, 8.2 if s > 0 else -51.2, 0.8, 24.6, 19.2, True)
    # the chancel with its terrace and corner turret
    a0, a1, b0, b1 = -29.7, -14.2, -31.0, -13.4

    def cop(q, L):
        return [(A.op(0, 2.3, 17.0, 22.0, 1.15), 0.5, arr((0.25, 0.30, 0.36)))] if q in "ns" else [(A.op(u, 1.8, 16.0, 20.5, 0.9), 0.6, arr((0.25, 0.30, 0.36))) for u in (-4.4, 0, 4.4)] if q == "e" else []
    block(a0, a1, b0, b1, 9.0, 26.0, c, C_, cop, None, ("w",))
    Q = rect(a0, a1, b0, b1)
    A.mould(C_, Q, [(0, 13.6), (0.6, 14.0), (0.6, 14.5), (0, 14.6)], c * 1.04)
    A.mould(C_, Q, [(0, 25.2), (0.7, 25.8), (0.7, 26.4), (0.1, 26.5)], c * 1.04, top=TILE)
    for a, b, L in A.sides(rect(a0 + 0.1, a1, b0 + 0.1, b1 - 0.1)):
        if a[0] == b[0] == a1:
            continue
        with A.side(a, b):
            A.balustrade(C_, -L / 2, L / 2, 26.5, 1.1, c * 1.04, 0.0, 1.0)
            for u in np.linspace(-L / 2 + 0.4, L / 2 - 0.4, 4):
                A.prism(C_, 0.32, 0.26, 26.5, 28.2, c * 1.04, 4, u, -0.1)
                A.prism(C_, 0.3, 0.02, 28.2, 30.0, c * 1.04, 4, u, -0.1)
    hip(-27.5, -15, -28.5, -16, 26.6, 2.3, TILE)
    A.bx(C_, -30.4, -27.0, 14, 30.2, -30.9, -26.9, c, "xXzZY")
    A.mould(C_, rect(-30.4, -27.0, -30.9, -26.9), [(0, 29.6), (0.35, 29.9), (0.35, 30.3), (0, 30.4)], c * 1.04, top=TILE)
    for x in (-30.1, -27.3):
        for z in (-30.6, -27.2):
            A.prism(C_, 0.28, 0.02, 30.3, 32.6, c * 1.03, 4, x, z)
    # the crossing: a drum of two tiers and its slate roof
    cx, cz = -6.9, -22.1
    block(x0, x1, zs, zn, 24.0, 28.8, PLAST, C_, None, TILE * 1.1)
    A.mould(C_, rect(x0, x1, zs, zn), [(0, 28.0), (0.5, 28.4), (0.5, 28.8), (0, 28.9)], c * 1.04)
    for ap, y0, y1, win in ((7.3, 28.8, 32.4, 1), (6.9, 32.4, 35.0, 0)):
        O = octagon(cx, cz, ap)
        for i, (a, b, L) in enumerate(A.sides(O)):
            with A.side(a, b):
                al = ([A.op(0, 1.7, 29.4, 31.8, 0.85)] if win else [A.op(-1.5, 0.55, 33.2, 34.4, 0), A.op(1.5, 0.55, 33.2, 34.4, 0)])
                A.wall("plaster", -L / 2, L / 2, y0, y1, PLAST, 0, al)
                for o in al:
                    A.recess("plaster", o, 0.6 if win else 0.25, PLAST * 0.9, DARK * 2, 0)
        A.mould("stone", O, [(0, y1 - 0.4), (0.35, y1 - 0.2), (0.35, y1), (0, y1 + 0.04)], RED * 1.15, top=TILE)
    r = 7.5 / math.cos(math.pi / 8)
    for i, (a, b, L) in enumerate(A.sides(octagon(cx, cz, 7.5))):
        A.up("slate", [(a[0], 35.05, a[1]), (b[0], 35.05, b[1]), (cx, 40.6, cz)], GREY * R.uniform(0.85, 1.05))
        A.limb("slate", (a[0], 35.1, a[1]), (cx, 40.65, cz), 0.13, 0.1, GREY * 0.8, 4)
    A.lat("stone", [(0.45, 0), (0.3, 1.0), (0.42, 1.2), (0.3, 1.4)], PLAST, 8, cx, cz, 40.2)
    A.ball("lead", cx, 42.0, cz, 0.55, GREY * 0.7, 8)
    A.prism("hierro", 0.07, 0.04, 42.4, 44.4, IRON, 4, cx, cz)


def chapels():
    c = SAND
    block(6.3, 56.0, -52.4, -41.15, 9.0, 14.6, PLAST, C_, lambda q, L: [(A.op(u, 1.1, 11.6, 13.4, 0.55), 0.3, DARK * 1.5) for u in np.linspace(-L / 2 + 4, L / 2 - 4, max(1, int(L / 8)))] if q in "sn" else [])
    hip(6.2, 12.8, -52.6, -41.0, 14.6, 3.0, TILE, 0.2, (0, 0), "z", OCHRE)
    block(12.8, 20.8, -50.3, -42.3, 14.0, 18.6, PLAST, "plaster", lambda q, L: [(A.op(u, 0.9, 16.2, 17.8, 0.45), 0.25, DARK * 1.5) for u in (-2, 2)])
    hip(12.8, 20.8, -50.3, -42.3, 18.6, 3.2, TILE, 0.4)
    hip(20.8, 56.0, -52.4, -41.15, 14.6, 4.2, TILE, 0.4, (0, 0), "x", OCHRE)
    for x in (30, 38, 46):
        A.bx("plaster", x - 0.5, x + 0.5, 15.6, 17.4, -43.6, -42.4, OCHRE, "xXZY")
        A.add("madera", [(x - 0.3, 16.1, -42.38), (x + 0.3, 16.1, -42.38), (x + 0.3, 17.0, -42.38), (x - 0.3, 17.0, -42.38)], DARK, (0, 0, 1))
    for x0, x1, z0, z1 in ((49.4, 62.0, -13.7, -6.6), (55.6, 61.9, -33.9, -27.3)):
        block(x0, x1, z0, z1, 9.0, 12.8, PLAST, "plaster")
        hip(x0, x1, z0, z1, 12.8, 2.8, TILE, 0.3)
    # the octagonal chapel on the south wall
    O = octagon(6.3, -80.95, 7.3)
    for i, (a, b, L) in enumerate(A.sides(O)):
        with A.side(a, b):
            al = [A.op(0, 1.5, 15.0, 18.4, 0.75)]
            A.wall(C_, -L / 2, L / 2, FOUND, 20.6, c, 0, al)
            A.recess(C_, al[0], 0.5, c * 0.92, (0.25, 0.28, 0.32), 0)
            A.band(C_, al[0], 0.25, LIGHT, 0.05)
    A.mould(C_, O, [(0, 9.6), (0.4, 9.9), (0.4, 10.3), (0, 10.4)], LIGHT)
    A.mould(C_, O, [(0, 20.0), (0.6, 20.4), (0.6, 20.9), (0, 21.0)], LIGHT)
    E = octagon(6.3, -80.95, 7.8)
    for a, b, L in A.sides(E):
        A.up(T_, [(a[0], 20.95, a[1]), (b[0], 20.95, b[1]), (6.3, 25.4, -80.95)], TILE * R.uniform(0.93, 1.06))
        A.limb(T_, (a[0], 21.0, a[1]), (6.3, 25.45, -80.95), 0.14, 0.12, TILE * 1.1, 4)
    A.lat("stone", [(0.8, 0), (0.8, 1.0), (1.0, 1.1), (0.7, 1.6), (0.05, 2.1)], LIGHT, 8, 6.3, -80.95, 25.0)
    # the domes before the mihrab and the mihrab itself
    for x, a in ((17.65, 2.9), (24.6, 3.5), (31.55, 2.9)):
        q = octagon(x, -79.3, a)
        A.mould(C_, q, [(0, 9.0), (0, 14.0), (0.25, 14.2), (0.25, 14.4)], PLAST)
        for p, s, L in A.sides(octagon(x, -79.3, a + 0.4)):
            A.up(T_, [(p[0], 14.35, p[1]), (s[0], 14.35, s[1]), (x, 14.4 + a * 0.75, -79.3)], TILE * R.uniform(0.95, 1.05))
    hip(21.3, 27.2, -89.6, -86.4, WALL, 1.6, TILE, 0.2)


# ── the bell tower and the Puerta del Perdón ─────────────────────────────────
def square(h, x=31.5, z=83.45):
    return rect(x - h, x + h, z - h, z + h)


def rail(h, y, hh, c, x=31.5, z=83.45, pin=None):
    for a, b, L in A.sides(square(h, x, z)):
        with A.side(a, b):
            A.balustrade(C_, -L / 2, L / 2, y, hh, c, 0, 0.85)
    if pin:
        for sx in (-1, 1):
            for sz in (-1, 1):
                q, w = x + sx * (h - 0.25), z + sz * (h - 0.25)
                A.bx(C_, q - 0.38, q + 0.38, y, y + hh + 0.3, w - 0.38, w + 0.38, c, "xXzZY")
                A.prism(C_, 0.36, 0.1, y + hh + 0.3, y + hh + 0.3 + pin, c, 4, q, w)
                A.ball(C_, q, y + hh + 0.4 + pin, w, 0.2, c, 6)


def tower():
    c = arr((0.92, 0.855, 0.73))
    dk = c * 0.9

    def storey(h, y0, y1, ops=None, corner=0.9):
        for a, b, L in A.sides(square(h)):
            with A.side(a, b):
                al = ops or []
                A.wall(C_, -L / 2, L / 2, y0, y1, c * R.uniform(0.98, 1.02), 0, [o[0] for o in al])
                for o, d, pane in al:
                    A.recess(C_, o, d, dk, pane, 0)
                    A.band(C_, o, 0.22, c * 1.05, 0.06)
                for s in (-1, 1):
                    A.bx(C_, *sorted((s * (L / 2 + 0.02), s * (L / 2 - corner))), y0, y1, 0, 0.16, c * 1.03, "xXZ")

    def crown(h, y, d=0.6, col=None):
        A.mould(C_, square(h), [(0.16, y - 1.0), (0.22, y - 0.75), (d, y - 0.35), (d, y), (0, y + 0.03)], c * 1.04 if col is None else col, top=dk)
    # 1: the minaret in its stone casing
    slit = [(A.op(0, 0.9, 15.6, 17.4, 0.45), 0.5, DARK), (A.op(0, 0.8, 8.0, 9.4, 0.4), 0.5, DARK)]
    storey(5.8, FOUND, 21.8, slit, 1.3)
    A.mould(C_, square(5.8), [(0.16, 1.0), (0.45, 1.0), (0.45, 2.6), (0.16, 2.9)], c)
    A.mould(C_, square(5.8), [(0.16, 12.0), (0.4, 12.2), (0.4, 12.6), (0.16, 12.8)], c * 1.04)
    for a, b, L in A.sides(square(5.8)):
        with A.side(a, b):
            for u in (-2.9, 2.9):                                                      # sunk panels
                for y0, y1 in ((3.8, 11.2), (13.8, 20.0)):
                    for p in ((u - 1.1, u - 0.95, y0, y1), (u + 0.95, u + 1.1, y0, y1), (u - 0.95, u + 0.95, y0, y0 + 0.15), (u - 0.95, u + 0.95, y1 - 0.15, y1)):
                        A.bx(C_, *p, 0, 0.1, c * 1.05, "xXyYZ")
            for u in np.linspace(-L / 2 + 0.4, L / 2 - 0.4, 12):
                A.bx(C_, u - 0.14, u + 0.14, 21.2, 21.6, 0.16, 0.6, c, "xXyZ")
    crown(5.8, 22.2, 0.75)
    rail(6.2, 22.2, 1.1, c, pin=3.4)
    # 2 and 3: the plain storeys, with arms and small windows
    storey(4.95, 22.2, 30.6, [(A.op(0, 1.3, 24.6, 27.6, 0.65), 0.4, DARK * 1.5)])
    crown(4.95, 30.9, 0.5)
    rail(5.2, 30.9, 0.9, c, pin=1.6)
    storey(4.5, 30.9, 37.4)
    for a, b, L in A.sides(square(4.5)):
        with A.side(a, b):
            A.bx(C_, -1.0, 1.0, 33.0, 35.6, 0, 0.22, c * 0.9, "xXyYZ")
            A.disc("stone", 0, 34.3, 0.75, RED * 1.1, 0.25, 10)
            for u in (-2.6, 2.6):
                A.bx(C_, u - 0.6, u + 0.6, 32.6, 36.0, 0, 0.12, c * 1.04, "xXyYZ")
    crown(4.5, 37.8, 0.7)
    rail(4.95, 37.8, 1.0, c, pin=1.2)
    # 4: the bells
    bells = [(A.op(0, 1.8, 39.0, 43.0, 0.9), 1.1, DARK), (A.op(-2.65, 1.15, 39.0, 41.6, 0), 1.1, DARK), (A.op(2.65, 1.15, 39.0, 41.6, 0), 1.1, DARK)]
    storey(4.2, 37.8, 44.3, bells, 0.7)
    for a, b, L in A.sides(square(4.2)):
        with A.side(a, b):
            for u in (-2.65, 2.65):
                A.flat("stone", [(u + 0.6 * math.cos(t), 42.8 + 0.33 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 11)[:-1]], DARK, 0.05)
            for u, s, y in ((0, 0.62, 40.9), (-2.65, 0.4, 40.3), (2.65, 0.4, 40.3)):
                A.lat("bronce", [(s, 0), (s * 0.72, s * 0.35), (s * 0.55, s * 1.1), (s * 0.3, s * 1.4), (0, s * 1.45)], (0.30, 0.36, 0.31), 8, u, -0.55, y - s)
                A.bx("madera", u - s, u + s, y + s * 0.45, y + s * 0.45 + 0.25, -0.65, -0.45, RED * 0.75, "xXyYzZ")
    crown(4.2, 44.7, 0.6)
    rail(4.55, 44.7, 0.9, c, pin=1.5)
    # 5: the clock storey, its pediments and red bands
    storey(3.0, 44.7, 48.6, [(A.op(0, 1.5, 45.6, 47.6, 0.75), 0.7, DARK)], 0.7)
    A.mould("stone", square(3.0), [(0.16, 48.3), (0.5, 48.5), (0.5, 48.9), (0.0, 49.0)], RED * 1.2, top=dk)
    for a, b, L in A.sides(square(3.0)):
        with A.side(a, b):
            A.slab(C_, [(-2.2, 48.9), (2.2, 48.9), (0, 50.0)], -0.6, 0.42, c * 1.03)
            for s in (-1, 1):                                                          # scrolls at the corners
                A.slab(C_, [(s * 3.0, 44.8), (s * 3.9, 44.8), (s * 3.65, 46.0), (s * 3.05, 47.2)][::s], -0.45, -0.1, c * 0.97)
    # 6: the round lantern, the dome and San Rafael
    x, z = 31.5, 83.45
    A.prism(C_, 2.15, 2.15, 48.9, 49.9, c, 12, x, z)
    A.prism(C_, 1.55, 1.55, 49.9, 52.0, c, 12, x, z)
    for i in range(8):
        t = i * math.pi / 4
        A.prism(C_, 0.16, 0.14, 49.9, 52.0, c * 1.04, 5, x + 1.95 * math.cos(t), z + 1.95 * math.sin(t))
        if i % 2 == 0:
            with A.at(math.degrees(t), x, z):
                A.rect("stone", -0.35, 0.35, 50.4, 51.7, DARK, 1.58)
        A.prism(C_, 0.15, 0.03, 52.6, 53.4, c, 4, x + 1.95 * math.cos(t), z + 1.95 * math.sin(t))
    A.lat(C_, [(1.6, 52.0), (2.3, 52.2), (2.3, 52.55), (1.7, 52.65), (1.45, 53.2), (0.75, 53.7), (0.4, 53.8), (0.4, 54.3), (0, 54.3)], c * 1.02, 12, x, z)
    A.person("bronce", x, 54.3, z, 2.0, (0.45, 0.42, 0.33), 0, "stand", 1, True, True)


def perdon():
    c = LIGHT
    x0, x1, z0, z1 = 17.6, 25.8, 77.7, 89.0
    xc = (x0 + x1) / 2
    for a, b, L in A.sides(rect(x0, x1, z0, z1)):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        with A.side(a, b):
            if m[0] != xc:
                A.wall(C_, -L / 2, L / 2, FOUND if m[0] < 20 else 8.0, 15.0, c, 0)
                continue
            A.rect(C_, -L / 2, L / 2, FOUND, 1.6 if m[1] > 80 else 0.0, c, 0)
    # the passage and the two fronts above the arch
    for s, z in ((1, z1), (-1, z0)):
        y = 1.6 if s > 0 else 0.0
        with A.at(0 if s > 0 else 180, xc, z):
            L = x1 - x0
            r = 2.3
            op = [(-r * 0.92, y)] + arc(0, 6.6, r, 203, -23, 15) + [(r * 0.92, y)]
            A.flat(C_, [(-L / 2, y)] + op + [(L / 2, y), (L / 2, 15.0), (-L / 2, 15.0)], c, 0.0)
            for p, q in zip(op, op[1:]):
                A.add(C_, [(*p, 0), (*q, 0), (*q, -1.0), (*p, -1.0)], c * 0.85, (-(p[0] + q[0]), 6.6 - (p[1] + q[1]) / 2 if p[1] > 6 else 0, 0))
            A.flat("bronce", op, BRONZE * 0.7, -1.0)
            voussoirs(0, 6.6, 2.32, 3.0, 17, 0.05, -23)
            for u0, u1, y0, y1 in ((-3.45, -3.2, y, 10.3), (3.2, 3.45, y, 10.3), (-3.2, 3.2, 10.05, 10.3)):
                A.bx(C_, u0, u1, y0, y1, 0, 0.16, LIGHT * 1.04, "xXyYZ")
            for i in range(3):                                                         # painted niches
                u = (i - 1) * 2.2
                A.flat("stone", [(u - 0.6, 11.0), (u + 0.6, 11.0)] + arc(u, 12.3, 0.6, 0, 180, 7), SAND * 0.75, 0.04)
                A.strip(C_, arc(u, 12.3, 0.6, 180, 0, 7), arc(u, 12.3, 0.8, 180, 0, 7), LIGHT * 1.05, 0.08)
    Q = rect(x0, x1, z0, z1)
    A.mould(C_, Q, [(0, 13.9), (0.6, 14.4), (0.6, 14.9), (0, 15.0)], LIGHT * 1.03, top=SAND)
    for a, b, L in A.sides(Q):
        if a[0] == b[0] == x1:
            continue
        with A.side(a, b):
            A.balustrade(C_, -L / 2, L / 2, 15.0, 1.1, LIGHT, 0.3, 0.9)
    for x, z in ((x0 + 0.4, z1 - 0.4), (x0 + 0.4, z0 + 0.4), (x1 - 0.4, z1 - 0.4), (x1 - 0.4, z0 + 0.4)):
        A.bx(C_, x - 0.55, x + 0.55, 15.0, 17.0, z - 0.55, z + 0.55, LIGHT, "xXzZY")
        A.prism(C_, 0.5, 0.05, 17.0, 18.8, LIGHT, 4, x, z)


# ── the patio ────────────────────────────────────────────────────────────────
def gallery(a, b, bays, back):
    """A front of the cloister: three arches on columns to a bay, buttress piers between, the walk behind."""
    L = math.dist(a, b)
    with A.side(a, b):
        E = [-L / 2] + bays + [L / 2]
        ops, cols = [], []
        for p, q in zip(E, E[1:]):
            g = (q - p - 1.5) / 3
            if g < 1.6:
                continue
            for i in range(3):
                ops.append(A.op(p + 0.75 + g * (i + 0.5), g - 0.42, 0, 5.2, (g - 0.42) / 2))
            cols += [p + 0.75 + g, p + 0.75 + 2 * g]
        A.wall("plaster", -L / 2, L / 2, 0, 5.9, WHITE * 0.98, 0, ops)
        A.wall("plaster", -L / 2, L / 2, 5.9, EAVE, OCHRE, 0)
        for o in ops:
            A.recess("plaster", o, 0.5, WHITE * 0.92, DARK, 0, pane=False)
        A.rect("plaster", -L / 2, L / 2, 0, 5.9, OCHRE * 0.62, -back)
        A.add("losas", [(-L / 2, 0.03, 0.0), (L / 2, 0.03, 0.0), (L / 2, 0.03, -back), (-L / 2, 0.03, -back)], RED * 1.05, (0, 1, 0))
        for u in cols:                                                                 # the shafts stand in front of the thin piers
            A.prism("marmol", 0.24, 0.21, 0.25, 3.0, (0.80, 0.72, 0.66), 8, u, 0.06)
            A.bx("marmol", u - 0.34, u + 0.34, 3.0, 3.55, -0.3, 0.34, (0.84, 0.78, 0.70), "xXyZ")
        for u in bays:
            A.bx("plaster", u - 0.7, u + 0.7, -0.2, EAVE - 0.7, 0, 1.15, OCHRE, "xXZY")
        A.bx("stone", -L / 2, L / 2, 5.9, 6.1, 0, 0.12, WHITE, "yYZ")
        for p, q in zip(E, E[1:]):
            for u in np.linspace(p, q, 5)[1:-1]:
                A.rect("madera", u - 0.45, u + 0.45, 7.0, 8.4, DARK * 1.8, 0.02)
        A.cornice("stone", -L / 2, L / 2, EAVE - 0.45, 0.45, 0.45, WHITE * 0.97)


def patio():
    A.deck("suelo", rect(-55.6, 54.8, 27.0, 80.4)[::-1], 0.0, EARTH)
    for x0, x1, z0, z1 in ((22.9, 25.5, 27.1, 77.7), (-55.5, 54.6, 72.4, 80.3), (-55.5, 54.6, 27.1, 33.8), (-21.4, -18.9, 33.8, 72.4), (49.8, 54.6, 33.8, 72.4), (-55.5, -51.6, 33.8, 72.4)):
        A.up("empedrado", [(x0, 0.05, z0), (x1, 0.05, z0), (x1, 0.05, z1), (x0, 0.05, z1)], PAVE * 0.98)
    gallery((-55.8, 80.4), (-55.8, 27.0), [(z - 53.7) * -1 for z in (68.1, 55.6, 43.5)], 4.6)
    gallery((54.9, 27.0), (54.9, 80.0), [z - 53.5 for z in (42.1, 55.0, 67.0)], 4.6)
    gallery((17.6, 80.5), (-55.8, 80.5), [-(x + 19.1) for x in (5.6, -6.8, -19.1, -31.5, -43.6)], 4.4)
    gallery((54.9, 80.2), (37.3, 80.2), [], 4.4)
    for x0, x1, z0, z1, ax in ((-62.3, -55.5, 26.9, 80.3, "z"), (-62.3, 17.6, 80.2, 86.5, "x"), (54.6, 61.9, 26.9, 80.0, "z"), (37.3, 61.9, 79.9, 86.5, "x")):
        hip(x0, x1, z0, z1, EAVE, 2.9, TILE, 0.0, ends=((None, 0) if x0 < 0 else (0, None)) if ax == "x" else (0, 0), axis=ax, wall=OCHRE)
    # the front of the prayer hall: walled-up horseshoe arches, tiled eave on modillions, white band, merlons
    with A.at(0, 0, 27.0):
        x0, x1 = -55.7, 54.8
        A.rect(C_, x0, x1, -0.5, 6.7, SAND, 0)
        A.rect("plaster", x0, x1, 6.7, 9.6, WHITE * 0.95, -0.15)
        A.add(T_, [(x0, 7.35, -0.15), (x1, 7.35, -0.15), (x1, 6.75, 0.95), (x0, 6.75, 0.95)], TILE * 0.9, (0, 1, 0.5))
        A.add("madera", [(x0, 6.7, 0), (x1, 6.7, 0), (x1, 6.72, 0.95), (x0, 6.72, 0.95)], SAND * 0.6, (0, -1, 0))
        for x in np.arange(x0 + 0.5, x1, 1.05):
            if abs(x - 24.4) > 4:
                A.bx(C_, x - 0.12, x + 0.12, 6.25, 6.68, 0, 0.7, LIGHT, "xXyZ")
        A.bx("stone", x0, x1, 9.45, 9.65, -0.4, 0.02, LIGHT, "yYZz")
        for a0, a1 in AISLES:
            x = (a0 + a1) / 2
            if not -55 < x < 54 or abs(x - 24.4) < 3:
                continue
            w = (a1 - a0) * 0.29
            o = [(x - w * 0.92, 0.0)] + arc(x, 3.6, w, 203, -23, 13) + [(x + w * 0.92, 0.0)]
            open_ = -20 < x < 45 and int(a0) % 2 == 0
            A.flat("madera" if open_ else "plaster", o, DARK * 2.2 if open_ else SAND * 0.86, 0.03)
            voussoirs(x, 3.6, w, w + 0.5, 13, 0.07, -23, LIGHT, SAND * 0.86)
            if open_:                                                                  # wooden lattices
                for u in np.linspace(x - w * 0.8, x + w * 0.8, 6):
                    A.rect("madera", u - 0.05, u + 0.05, 0, 4.2, (0.42, 0.30, 0.21), 0.06)
                for y in (1.0, 2.0, 3.0, 4.0):
                    A.rect("madera", x - w * 0.9, x + w * 0.9, y - 0.05, y + 0.05, (0.42, 0.30, 0.21), 0.07)
        # Puerta de las Palmas
        x = 24.4
        A.bx(C_, x - 3.9, x + 3.9, -0.3, 12.4, -1.2, 0.45, LIGHT, "xXzZY")
        o = [(x - 2.1, 0.0)] + arc(x, 4.3, 2.28, 203, -23, 15) + [(x + 2.1, 0.0)]
        A.flat("madera", o, DARK * 0.9, 0.48)
        voussoirs(x, 4.3, 2.3, 3.0, 17, 0.52, -23, LIGHT * 1.04, SAND * 0.86)
        for u0, u1, y0, y1 in ((-3.6, -3.35, 0, 7.8), (3.35, 3.6, 0, 7.8), (-3.6, 3.6, 7.8, 8.15)):
            A.bx(C_, x + u0, x + u1, y0, y1, 0.45, 0.65, LIGHT * 1.05, "xXyYZ")
        for u in (-1.55, 1.55):                                                        # the Annunciation
            A.bx(C_, x + u - 0.8, x + u + 0.8, 8.9, 9.1, 0.45, 0.8, LIGHT * 1.05, "xXyYZ")
            A.flat("stone", [(x + u - 0.6, 9.1), (x + u + 0.6, 9.1)] + arc(x + u, 10.6, 0.6, 0, 180, 7), SAND * 0.75, 0.48)
            A.person("stone", x + u, 9.1, 0.62, 1.6, LIGHT * 1.03, 0)
        A.disc("stone", x, 8.95, 0.5, SAND * 0.8, 0.5, 10)
        A.bx(C_, x - 4.1, x + 4.1, 11.7, 12.1, -1.4, 0.8, LIGHT * 1.05, "xXyYzZ")
        for u in np.linspace(-3.4, 3.4, 6):
            A.prism(C_, 0.28, 0.05, 12.4, 13.4, LIGHT, 4, x + u, 0.1)
    for a, b in ((-55.7, 20.4), (28.4, 54.8)):
        merlons((a, 27.0), (b, 27.0), 9.65, 0.2, 1.45, 0.85)
    trees()
    fountains()


def palm(x, z, h, seed):
    r = np.random.default_rng(seed)
    lx, lz = r.normal(0, 0.35, 2)
    t = arr((x + lx, h, z + lz))
    A.limb("madera", (x, -0.2, z), (x + lx * 0.4, h * 0.5, z + lz * 0.4), 0.36, 0.28, (0.50, 0.42, 0.33), 7)
    A.limb("madera", (x + lx * 0.4, h * 0.5, z + lz * 0.4), t, 0.28, 0.27, (0.48, 0.40, 0.31), 7)
    A.clump(t[0], t[1] - 0.1, t[2], 0.75, (0.42, 0.38, 0.20), seed, 5, 0.9)
    for tier, (n, L, up, dn) in enumerate(((9, 3.5, 0.3, 1.7), (8, 3.3, 1.1, 0.5), (5, 2.4, 1.7, -0.9))):
        for k in range(n):
            a = 2 * math.pi * (k + tier * 0.4) / n + r.normal(0, 0.1)
            d, s = arr((math.cos(a), 0, math.sin(a))), arr((-math.sin(a), 0, math.cos(a)))
            l_ = L * r.uniform(0.88, 1.1)
            m, e = t + d * l_ * 0.5 + (0, up, 0), t + d * l_ + (0, -dn, 0)
            g = arr((0.33, 0.44, 0.20)) * r.uniform(0.85, 1.15)
            for q in (-1, 1):
                w = m + s * q * 0.55 - (0, 0.28, 0)
                A.up("jardin", [t, m, w], g * (1.0 if q > 0 else 0.86))
                A.up("jardin", [m, e, w], g * (0.95 if q > 0 else 0.8))
                A.add("jardin", [t, m, w], g * 0.55, (0, -1, 0))
                A.add("jardin", [m, e, w], g * 0.5, (0, -1, 0))


def trees():
    for i, (x, z, kind, h, w) in enumerate(D["trees"]):
        r = np.random.default_rng(1000 + i)
        if kind == "orange":
            q = 0.38 * min(w or 5, 5.8) * r.uniform(0.85, 1.1)
            A.limb("madera", (x, -0.1, z), (x, 1.9, z), 0.15, 0.11, (0.40, 0.33, 0.26), 5)
            A.clump(x, 2.7, z, q, ORANGE * r.uniform(0.95, 1.2), i, 6, 0.95)
            A.clump(x + r.normal(0, 0.3), 3.6, z + r.normal(0, 0.3), q * 0.66, ORANGE * r.uniform(1.1, 1.35), i + 500, 5, 0.9)
        elif kind == "palm":
            palm(x, z, max(h, 9.0), 2000 + i)
        else:
            for k, (y, q) in enumerate(((1.6, 1.15), (4.2, 1.35), (7.0, 1.25), (9.6, 1.0), (12.0, 0.7))):
                A.clump(x, y, z, q, (0.17, 0.28, 0.14), i * 10 + k, 6, 2.2)
            A.limb("madera", (x, -0.1, z), (x, 2, z), 0.22, 0.2, (0.40, 0.33, 0.26), 5)
    for i, (x, z) in enumerate(((-45.9, 56.4), (-27.5, 65.0), (10.3, 54.2), (30.9, 65.0), (-35.6, 42.6))):          # orthophoto
        palm(x, z, 11.0 + i % 3, 2500 + i)


def fountains():
    c, W = LIGHT, (0.30, 0.42, 0.42)
    for f in D["fountains"]:
        if f.get("way") == "301598472":                                                # Fuente de Santa María
            x0, x1, z0, z1 = f["bbox"]
            x, z = (x0 + x1) / 2, (z0 + z1) / 2
            A.mould(C_, rect(x0, x1, z0, z1), [(0, -0.2), (0, 0.7), (0.08, 0.75), (0.08, 0.95), (-0.5, 0.95), (-0.5, 0.6)], c)
            A.deck("water", rect(x0 + 0.45, x1 - 0.45, z0 + 0.45, z1 - 0.45)[::-1], 0.65, W)
            for u in (-3.4, 3.4):
                for v in (-1.9, 1.9):
                    A.prism(C_, 0.32, 0.26, 0.9, 2.6, c, 8, x + u, z + v)
                    A.lat(C_, [(0.4, 2.6), (0.4, 2.8), (0.25, 3.2), (0.1, 3.7), (0, 3.9)], c, 8, x + u, z + v)
            A.lat(C_, [(0.45, 0.5), (0.3, 1.2), (0.25, 1.8), (1.0, 2.2), (1.05, 2.35), (0.2, 2.3), (0.15, 3.0), (0, 3.1)], c, 10, x, z)
        elif f.get("way") in ("558642091", "558642092", "558642093"):
            r = max(f["r"], 1.0)
            A.lat(C_, [(r, 0), (r, 0.6), (r - 0.25, 0.6), (r - 0.25, 0.45)], c, 12, f["cx"], f["cz"])
            A.prism("water", r - 0.24, r - 0.24, 0.4, 0.48, W, 12, f["cx"], f["cz"])
            A.lat(C_, [(0.2, 0.4), (0.15, 1.2), (0.6, 1.5), (0.6, 1.6), (0, 1.6)], c, 8, f["cx"], f["cz"])
    for x0, x1, z0, z1, s in ((-65.4, -63.1, 41.2, 44.9, street("east", 43.0)), (-42.6, -38.9, 87.6, 88.9, street("north", -40.7))):
        A.bx(C_, x0, x1, s - 1.0, s + 0.75, z0, z1, c, "xXzZY")
        A.up("water", [(x0 + 0.25, s + 0.78, z0 + 0.25), (x1 - 0.25, s + 0.78, z0 + 0.25), (x1 - 0.25, s + 0.78, z1 - 0.25), (x0 + 0.25, s + 0.78, z1 - 0.25)], W)


def main():
    a = np.asarray(D["outline"])
    enclosure()
    pavements()
    doors()
    hall()
    cathedral()
    chapels()
    tower()
    perdon()
    patio()
    lo, hi = a.min(0), a.max(0)
    A.save(QID, rect(lo[0] - 2.5, hi[0] + 2.0, lo[1] - 1.0, hi[1] + 1.0), vary=0.11, freq=0.08)


if __name__ == "__main__":
    main()
