"""
Catedral de Segovia (Q1499912), Nuestra Señora de la Asunción y San Frutos, Segovia (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the last great Gothic cathedral of Spain, begun in 1525 at its west end by Juan Gil de Hontañón and
carried on by his son Rodrigo Gil de Hontañón (died 1577); the head was closed in the 17th century, the crossing
dome by Pedro de Brizuela (finished 1630), the stone top of the tower after the lightning fire of 1614; consecrated
in 1768/1789. The cloister of the old cathedral (Juan Guas, 15th century) was moved here stone by stone. Public domain.

What is modelled:
- The three-aisled body: the nave (vaults 30 m inside) with its clerestory, the aisles and the side chapels in three
  stepped tiers, each crowned by a pierced balustrade; the transept; the head with the Capilla Mayor, the ambulatory
  (girola) and the ring of radiating chapels, also in three tiers.
- The pinnacled buttresses all round (crocketed pinnacles on every pier of every tier) and the flying buttresses from
  the aisle piers to the nave and from the ambulatory to the Capilla Mayor.
- The west front with the Puerta del Perdón and the side doors, the big west window and the pinnacled gable; the north
  transept front with the Puerta de San Frutos.
- The crossing dome (cimborrio): drum with windows, ribbed stone dome, lantern and cross.
- The tower (88 m, OSM): the square shaft with its string courses, blind arcades and bell openings, the corner
  buttresses with pinnacles, the balustrade, the octagonal upper body, the stone dome and the lantern with its spike.
- The cloister to the south of the tower: four galleries round the open garth (with its floor, the garden beds and
  paths), tiled roofs; the Capilla del Sagrario with its octagonal slate dome and lantern; the low sacristy and
  chapter buildings round the head (simple volumes).
- Not modelled: interiors, the tracery of the windows (plain dark openings), sculpture, the railings of the
  esplanade.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 16786106 (outline, cloister garth) and way 1138015768 (the tower, height 88 m)
  (© OpenStreetMap contributors, ODbL); the nave, aisles, chapels, transept, crossing and head from the PNOA
  orthophoto: nave axis 13.5 m to the left of the origin, nave 15 m, aisles 10 m, chapels 9–10 m wide (total 54 m
  with the buttresses; es.wikipedia: 50 m wide, 105–109 m long), 5 bays of 10.3 m, transept 18 m, head centred 32 m
  behind the origin with the radiating chapels to 27 m.
- Heights: es.wikipedia (vaults 30 m, tower "almost 90 m", OSM 88 m); the rest measured on Wikimedia Commons
  photographs scaled by the tower and the transept (±10 %): chapels 14 m, aisles and ambulatory 22 m, nave 33 m to
  the balustrade, west gable 44 m, crossing dome 63 m to the cross, tower shaft 64 m, its dome 80 m.
- Ground: IGN MDT05: the esplanade at the west front (1003 m) is y = 0; the ground falls about 6 m towards the
  south-east corner of the cloister; the walls go 8 m down.

Axes (docs/MODEL_SPEC.md): +Y up, the west front (Puerta del Perdón) faces +Z (heading 315°, square to the OSM
outline), +X points to 225° (the tower and the cloister are on the +X side). Origin at the centroid of OSM relation
16786106.

    python model_sources/Q1499912_catedral_de_segovia.py   -> models/Q1499912/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, cap, walls, extrude, offset, ring_area, fbm, write_glb  # noqa: E402

rng = np.random.default_rng(1525)

STONE = (0.84, 0.72, 0.53)       # the golden limestone of Segovia (Boceguillas)
STONE_L = (0.89, 0.79, 0.61)     # pinnacles, balustrades, cornices
STONE_D = (0.72, 0.61, 0.45)     # foundations, deep reveals
DOME = (0.80, 0.72, 0.58)        # stone domes
TILE = (0.62, 0.41, 0.31)
TILE_D = (0.55, 0.36, 0.28)
SLATE = (0.30, 0.32, 0.36)
LEAD = (0.45, 0.45, 0.44)
DARK = (0.10, 0.09, 0.09)
GLASS = (0.16, 0.17, 0.19)
GRASS = (0.38, 0.47, 0.27)
GRAVEL = (0.76, 0.71, 0.62)
BOX = (0.24, 0.36, 0.20)

FOUND = -8.0
AX = -13.5                       # x of the nave axis
NAVE_HW, AISLE_X, CHAP_X0, CHAP_X1 = 7.5, 17.5, -41.5, 12.4
WEST, TR0, TR1, HEAD = 50.0, -1.3, -19.3, -32.0     # west front, transept (west, east side), centre of the apse
R_APSE, R_AMB, R_CHAP = 7.5, 17.5, 25.5
Y_CHAP, Y_AISLE, Y_NAVE = 14.0, 22.0, 33.0
BAYS = [WEST - k * (WEST - TR0) / 5 for k in range(6)]          # piers along the nave


# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 315°) ──────
OUT = [(47.8, 50.7), (46.4, 49.2), (40.7, 49.3), (37.8, 49.4), (32.9, 49.5), (30.0, 49.6), (27.1, 49.6), (14.9, 49.8),
       (12.4, 49.9), (2.9, 50.0), (-7.7, 50.3), (-22.8, 50.5), (-33.9, 50.8), (-37.8, 49.2), (-44.1, 50.0),
       (-46.4, 46.4), (-43.0, 43.3), (-43.3, -10.0), (-43.3, -32.6), (-45.7, -32.6), (-45.7, -37.6), (-42.6, -37.6),
       (-41.4, -41.4), (-38.5, -48.0), (-26.5, -57.6), (-19.8, -58.7), (-15.6, -59.2), (-12.9, -56.2), (-8.5, -57.7),
       (-3.8, -54.7), (-2.0, -54.5), (20.3, -62.9), (30.9, -35.2), (41.8, -35.6), (45.4, -37.9), (45.4, -34.8),
       (46.7, -34.9), (47.0, -19.4), (13.7, -18.9), (13.8, -17.6), (11.1, -17.6), (11.4, -5.2), (12.7, -5.2),
       (12.7, -3.8), (51.3, -4.5), (51.5, 4.6), (50.8, 4.6), (51.5, 35.3), (50.1, 35.4), (48.8, 37.7), (48.7, 48.2)]
GARTH = [(16.2, 30.8), (16.1, 7.1), (39.8, 7.0), (39.8, 30.7)]
TOWER = (12.4, 30.3, 33.9, 49.9)                  # x0, x1, z0, z1 of OSM way 1138015768 (height 88 m)


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


def sphere(r, c, seg=10, rings=5):
    prof = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    return lathe(prof, c, seg)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def half_ring(cx, cz, r, n, z_back=None):
    """The half polygon of radius r behind (z < cz) the centre, as n facets, closed on the line z = cz."""
    pts = [(cx + r * math.cos(math.pi + math.pi * k / n), cz + r * math.sin(math.pi + math.pi * k / n)) for k in range(n + 1)]
    return pts


class Face:
    def __init__(self, a, t, n):
        self.a, self.t, self.n = np.asarray(a, float), np.asarray(t, float), np.asarray(n, float)

    def P(self, u, y, w):
        p = self.a + self.t * u + self.n * w
        return (p[0], y, p[1])

    def poly(self, pts, c, w=0.05):
        V = [self.P(u, y, w) for u, y in pts]
        F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
        m = Mesh(V, F, c)
        a, b, cc = np.array(V[0]), np.array(V[1]), np.array(V[2])
        nn = np.cross(b - a, cc - a)
        if np.dot([nn[0], nn[2]], self.n) < 0:
            m.f = m.f[:, ::-1]
        return m

    def slab(self, u0, u1, y0, y1, w0, w1, c):
        P = [self.P(u, y, w) for w in (w0, w1) for y in (y0, y1) for u in (u0, u1)]
        quads = [(4, 5, 7, 6), (1, 0, 2, 3), (0, 4, 6, 2), (5, 1, 3, 7), (6, 7, 3, 2), (0, 1, 5, 4)]
        V, F = [], []
        for q in quads:
            o = len(V); V += [P[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        m = Mesh(V, F, c)
        ctr = np.mean(np.array(P), 0)
        for k in range(0, len(F), 2):
            a, b, cc = (np.array(V[i]) for i in F[k])
            if np.dot(np.cross(b - a, cc - a), (a + b + cc) / 3 - ctr) < 0:
                m.f[k] = m.f[k][::-1]; m.f[k + 1] = m.f[k + 1][::-1]
        return m


def edges(P):
    P = ccw(P)
    for i in range(len(P)):
        a, b = np.array(P[i], float), np.array(P[(i + 1) % len(P)], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-3:
            continue
        t = (b - a) / L
        yield a, b, L, t, np.array([t[1], -t[0]])


def arch_pts(u, y0, ys, half, seg=6, pointed=True):
    pts = [(u - half, y0), (u + half, y0)]
    if pointed:                          # a Gothic pointed arch: two arcs of radius 1.6 half
        r = 1.6 * half
        a_max = math.acos((r - half) / r)
        right = [(u - half + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(0, a_max, seg // 2 + 1)]
        left = [(u + half - r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(a_max, 0, seg // 2 + 1)]
        pts += right[:-1] + left[1:-1]
    else:
        pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)[1:-1]]
    return pts


def beam(p0, p1, w, h, c):
    """A straight bar from p0 to p1 (3-D), w wide across and h deep vertically (a flying buttress)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    side = np.cross(d, [0, 1, 0]); side /= np.linalg.norm(side)
    V = []
    for p in (p0, p1):
        for s, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            V.append(p + side * s * w / 2 + np.array([0, v * h / 2, 0]))
    F = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (0, 3, 2), (0, 2, 1),
         (4, 5, 6), (4, 6, 7)]
    m = Mesh(V, F, c)
    ctr = (p0 + p1) / 2
    tri = m.v[m.f]
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    bad = np.einsum("ij,ij->i", nn, tri.mean(1) - ctr) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


# ── Ornament ─────────────────────────────────────────────────────────────────
def pinnacle(x, z, y0, h, w=1.1, c=STONE_L):
    """A crocketed Gothic pinnacle: square shaft, a gabled band, a tall needle with a finial knob."""
    sh = h * 0.45
    out = [box(w, sh, w, c).T(x, y0, z),
           box(w * 1.18, 0.35, w * 1.18, c).T(x, y0 + sh, z),
           cyl(w * 0.62, 0.0, h - sh - 0.35, c, 4).R(0, math.pi / 4, 0).T(x, y0 + sh + 0.35, z),
           sphere(0.16 + w * 0.08, c, 6, 3).T(x, y0 + h + 0.05, z)]
    # small crockets: four little spurs half-way up the needle
    yy = y0 + sh + 0.35 + (h - sh) * 0.35
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out.append(box(0.22, 0.4, 0.22, c).T(x + dx * w * 0.38, yy, z + dz * w * 0.38))
    return out


def balustrade(P, y, h=1.1, c=STONE_L, skip=None, open_ring=False):
    """A pierced balustrade along a ring (or an open polyline): coping, base and a row of dark piercings."""
    out = []
    n = len(P)
    rng_ = range(n - 1) if open_ring else range(n)
    Pc = P if open_ring else ccw(P)
    for i in rng_:
        a, b = np.array(Pc[i], float), np.array(Pc[(i + 1) % n], float)
        L = float(np.linalg.norm(b - a))
        if L < 0.3 or (skip and skip(a, b)):
            continue
        t = (b - a) / L
        nn = np.array([t[1], -t[0]])
        f = Face(a, t, nn)
        out.append(f.slab(0, L, y, y + 0.25, -0.45, 0.1, c))
        out.append(f.slab(0, L, y + h - 0.2, y + h, -0.45, 0.12, c))
        out.append(f.slab(0, L, y + 0.25, y + h - 0.2, -0.32, -0.08, c))
        k = int(L / 0.9)
        for j in range(k):
            u = (j + 0.5) * L / k
            out.append(f.poly([(u - 0.22, y + 0.35), (u + 0.22, y + 0.35), (u + 0.22, y + h - 0.3), (u - 0.22, y + h - 0.3)],
                              STONE_D, 0.0))
    return out


def window(f, u, y0, w, h, c=GLASS, frame=True):
    out = [f.poly(arch_pts(u, y0, y0 + h - w * 0.8, w / 2, 6), c, 0.06)]
    if frame:
        out.append(f.poly(arch_pts(u, y0 - 0.25, y0 + h - w * 0.8, w / 2 + 0.35, 6), STONE_D, 0.03))
    return out


# ── Volumes ──────────────────────────────────────────────────────────────────
CHAP_OUT = ccw([(CHAP_X1, WEST), (CHAP_X0, WEST), (CHAP_X0, HEAD)] +
               half_ring(AX, HEAD, R_CHAP, 9)[1:-1] + [(CHAP_X1, HEAD)])
AISLE_OUT = ccw([(AX + AISLE_X, WEST), (AX - AISLE_X, WEST), (AX - AISLE_X, HEAD)] +
                half_ring(AX, HEAD, R_AMB, 7)[1:-1] + [(AX + AISLE_X, HEAD)])
NAVE_OUT = ccw([(AX + NAVE_HW, WEST), (AX - NAVE_HW, WEST), (AX - NAVE_HW, HEAD)] +
               half_ring(AX, HEAD, R_APSE, 5)[1:-1] + [(AX + NAVE_HW, HEAD)])
TRANSEPT = rect(CHAP_X0, CHAP_X1, TR1, TR0)


def body():
    out = []
    # three tiers, each a prism with a terrace-like low roof behind its balustrade
    out.append(extrude(CHAP_OUT, FOUND, Y_CHAP, STONE, top_c=TILE_D))
    out.append(extrude(AISLE_OUT, Y_CHAP - 1, Y_AISLE, STONE, top_c=TILE_D))
    out.append(extrude(NAVE_OUT, Y_AISLE - 1, Y_NAVE, STONE, top=False))
    out.append(extrude(TRANSEPT, Y_CHAP - 1, Y_NAVE, STONE, top=False))
    for P, y in ((CHAP_OUT, Y_CHAP), (AISLE_OUT, Y_AISLE)):
        out += balustrade(P, y, skip=lambda a, b: False)
    # low tiled roofs: lean-to roofs of the chapels and aisles (rising inwards) as a tilted cap inside the balustrade
    out.append(tilted_cap(offset(CHAP_OUT, -0.5), Y_CHAP + 0.1, Y_CHAP + 2.2, AISLE_OUT))
    out.append(tilted_cap(offset(AISLE_OUT, -0.5), Y_AISLE + 0.1, Y_AISLE + 2.6, NAVE_OUT))
    # the nave and the transept: low-pitched tile roofs behind their balustrades
    out += gable_roof(AX - NAVE_HW, AX + NAVE_HW, TR1 + 0.5, WEST, Y_NAVE, 4.8, along="z")
    out += gable_roof(CHAP_X0, CHAP_X1, TR1, TR0, Y_NAVE, 5.5, along="x")
    out += apse_roof(Y_NAVE, 4.8)
    out += balustrade(NAVE_OUT, Y_NAVE, skip=lambda a, b: TR1 - 0.1 <= min(a[1], b[1]) and max(a[1], b[1]) <= TR0 + 0.1)
    out += balustrade(TRANSEPT, Y_NAVE)
    return out


def tilted_cap(P, y_out, y_in, inner):
    """A low roof over the ring P, rising from y_out at its edge to y_in under the next tier (inner outline)."""
    from meshkit import triangulate
    pts, tris = triangulate(P)
    I = np.asarray(ccw(inner), float)
    ys = []
    for x, z in pts:
        # distance to the outer edge P vs to the inner tier: a simple ramp
        do = min(seg_dist((x, z), P))
        di = min(seg_dist((x, z), [tuple(p) for p in I]))
        t = do / max(do + di, 1e-6)
        ys.append(y_out + (y_in - y_out) * t)
    v = np.stack([pts[:, 0], np.array(ys), pts[:, 1]], 1)
    return flip_up(Mesh(v, tris[:, ::-1], TILE))


def seg_dist(p, P):
    p = np.asarray(p, float)
    out = []
    for i in range(len(P)):
        a, b = np.asarray(P[i], float), np.asarray(P[(i + 1) % len(P)], float)
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        out.append(float(np.linalg.norm(p - (a + t * ab))))
    return out


def gable_roof(x0, x1, z0, z1, eave, rh, along="z", c=TILE):
    """A low gabled tile roof over a rectangle, ridge along z or x, with stone gable walls."""
    if along == "z":
        xm = (x0 + x1) / 2
        V = [(x0, eave, z0), (xm, eave + rh, z0), (x1, eave, z0), (x0, eave, z1), (xm, eave + rh, z1), (x1, eave, z1)]
    else:
        zm = (z0 + z1) / 2
        V = [(x0, eave, z0), (x0, eave + rh, zm), (x0, eave, z1), (x1, eave, z0), (x1, eave + rh, zm), (x1, eave, z1)]
    roof = flip_up(Mesh(V, [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)], c))
    gables = Mesh(V, [(0, 2, 1), (0, 1, 2), (3, 4, 5), (3, 5, 4)], STONE)
    return [roof, gables]


def apse_roof(eave, rh):
    """A half cone of tiles over the Capilla Mayor."""
    hr = half_ring(AX, HEAD, R_APSE, 5)
    V = [(x, eave, z) for x, z in hr] + [(AX, eave + rh, HEAD)]
    n = len(hr)
    return [flip_up(Mesh(V, [(i, i + 1, n) for i in range(n - 1)], TILE))]


def buttresses():
    """Piers with pinnacles on every tier, and the flying buttresses."""
    out = []
    # along the nave: piers at the bay divisions on the chapel wall, the aisle wall and the nave wall
    for z in BAYS:
        for side in (-1, 1):
            xc = AX + side * (AX - CHAP_X0 if side < 0 else CHAP_X1 - AX)
            xa = AX + side * AISLE_X
            xn = AX + side * NAVE_HW
            out.append(box(1.6, Y_CHAP + 1.0 - FOUND, 2.2, STONE).T(xc + side * 0.6, FOUND, z))
            out += pinnacle(xc + side * 0.6, z, Y_CHAP + 1.0, 6.5, 1.2)
            out.append(box(1.8, Y_AISLE + 1.5 - Y_CHAP, 2.0, STONE).T(xa, Y_CHAP, z))
            out += pinnacle(xa, z, Y_AISLE + 1.5, 8.0, 1.35)
            # the flying buttress from the aisle pier to the nave wall
            out.append(beam((xa, Y_AISLE + 3.4, z), (xn + side * 0.3, Y_NAVE - 2.6, z), 0.9, 1.0, STONE))
            out.append(beam((xa, Y_AISLE - 0.2, z), (xn + side * 0.3, Y_NAVE - 5.2, z), 0.8, 0.8, STONE))
            out += pinnacle(xn, z, Y_NAVE + 1.1, 5.5, 0.9)
    # the corners of the transept and its fronts
    for x in (CHAP_X0, CHAP_X1):
        for z in (TR0, TR1):
            out.append(box(2.0, Y_NAVE + 2.0 - FOUND, 2.0, STONE).T(x, FOUND, z))
            out += pinnacle(x, z, Y_NAVE + 2.0, 9.0, 1.6)
    # round the head: piers between the radiating chapels and the ambulatory windows, flying buttresses to the apse
    for k in range(1, 9):
        th = math.pi + math.pi * k / 9
        c, s = math.cos(th), math.sin(th)
        xc, zc = AX + (R_CHAP + 0.8) * c, HEAD + (R_CHAP + 0.8) * s
        out.append(box(1.6, Y_CHAP + 1.0 - FOUND, 1.6, STONE).R(0, -th, 0).T(xc, FOUND, zc))
        out += pinnacle(xc, zc, Y_CHAP + 1.0, 6.5, 1.2)
    for k in range(1, 7):
        th = math.pi + math.pi * k / 7
        c, s = math.cos(th), math.sin(th)
        xa, za = AX + R_AMB * c, HEAD + R_AMB * s
        out.append(box(1.8, Y_AISLE + 1.5 - Y_CHAP, 1.8, STONE).R(0, -th, 0).T(xa, Y_CHAP, za))
        out += pinnacle(xa, za, Y_AISLE + 1.5, 8.0, 1.35)
        xn, zn = AX + (R_APSE + 0.3) * c, HEAD + (R_APSE + 0.3) * s
        out.append(beam((xa, Y_AISLE + 3.4, za), (xn, Y_NAVE - 2.6, zn), 0.9, 1.0, STONE))
    for k in range(1, 5):
        th = math.pi + math.pi * k / 5
        out += pinnacle(AX + R_APSE * math.cos(th), HEAD + R_APSE * math.sin(th), Y_NAVE + 1.1, 5.5, 0.9)
    return out


def windows_all():
    out = []
    # chapels, aisles and clerestory along the nave bays, both sides
    for i in range(5):
        zc = (BAYS[i] + BAYS[i + 1]) / 2
        for side in (-1, 1):
            n = np.array([side, 0.0])
            for x, y0, w, h in ((CHAP_X0 if side < 0 else CHAP_X1, 5.0, 2.6, 6.0),
                                (AX + side * AISLE_X, Y_CHAP + 1.5, 3.4, 5.6),
                                (AX + side * NAVE_HW, Y_AISLE + 1.6, 4.2, 8.0)):
                if side > 0 and x == CHAP_X1 and zc > 30:
                    continue                              # the tower stands there
                f = Face((x, zc), (0, -side), n)
                out += window(f, 0.0, y0, w, h)
    # round the head
    for tier, (r, y0, w, h, n) in enumerate(((R_CHAP, 5.0, 2.4, 6.0, 9), (R_AMB, Y_CHAP + 1.5, 3.0, 5.4, 7),
                                              (R_APSE, Y_AISLE + 1.6, 2.2, 7.4, 5))):
        hr = half_ring(AX, HEAD, r, n)
        for k in range(n):
            a, b = np.array(hr[k]), np.array(hr[k + 1])
            L = float(np.linalg.norm(b - a)); t = (b - a) / L
            nn = np.array([t[1], -t[0]])
            if np.dot(nn, (a + b) / 2 - np.array([AX, HEAD])) < 0:
                nn = -nn
            f = Face((a + b) / 2, t, nn)
            out += window(f, 0.0, y0, min(w, L * 0.5), h)
    # transept clerestory (east and west sides) and the north front with the Puerta de San Frutos
    for z, sgn in ((TR0, 1), (TR1, -1)):
        for x in (CHAP_X0 + 5.0, CHAP_X1 - 5.0):
            out += window(Face((x, z), (sgn, 0), (0, sgn)), 0.0, Y_AISLE + 1.6, 3.6, 8.0)
    nf = Face((CHAP_X0, (TR0 + TR1) / 2), (0, 1), (-1, 0))
    out.append(nf.slab(-5.2, 5.2, 0.0, 17.0, -0.1, 1.4, STONE_L))
    out.append(nf.poly(arch_pts(0.0, 0.0, 9.0, 3.8, 8, pointed=False), DARK, 1.45))
    out += window(nf, 0.0, 20.0, 6.0, 10.5)
    out.append(nf.poly([(x, y) for x, y in [(-1.6, 30.8), (1.6, 30.8), (1.6, 32.4), (-1.6, 32.4)]], STONE_D, 0.05))
    return out


def west_front():
    """The west front: the Puerta del Perdón on the axis, the side doors, the big window, the pinnacled gable."""
    out = []
    f = Face((AX, WEST), (1, 0), (0, 1))
    # the gable of the nave above the balustrade
    out.append(f.poly([(-NAVE_HW, Y_NAVE), (NAVE_HW, Y_NAVE), (NAVE_HW, Y_NAVE + 4.0), (0.0, Y_NAVE + 7.2),
                       (-NAVE_HW, Y_NAVE + 4.0)], STONE, 0.0))
    out.append(f.slab(-NAVE_HW, NAVE_HW, Y_NAVE, Y_NAVE + 4.0, -0.8, 0.0, STONE))
    out += pinnacle(AX, WEST - 0.4, Y_NAVE + 7.2, 4.0, 0.8)
    # the portal: a deep round-headed recess with its jambs, the door, the relief above
    out.append(f.slab(-5.6, 5.6, 0.0, 16.5, -0.1, 1.6, STONE_L))
    out.append(f.poly(arch_pts(0.0, 0.0, 10.0, 4.2, 8, pointed=False), STONE_D, 1.65))
    out.append(f.poly([(-2.6, 0.0), (2.6, 0.0), (2.6, 5.8), (-2.6, 5.8)], DARK, 1.7))
    out.append(f.poly([(-0.25, 0.0), (0.25, 0.0), (0.25, 5.8), (-0.25, 5.8)], STONE_L, 1.72))
    out += window(f, 0.0, 19.0, 6.2, 11.0)
    # side doors of the aisles and their windows
    for side in (-1, 1):
        u = side * (NAVE_HW + 5.0)
        out.append(f.slab(u - 3.0, u + 3.0, 0.0, 9.5, -0.1, 0.9, STONE_L))
        out.append(f.poly(arch_pts(u, 0.0, 4.6, 2.0, 6), DARK, 0.95))
        out += window(f, u, Y_CHAP + 1.5, 3.4, 5.6)
        uc = side * (AX - CHAP_X0 - 4.5) if side < 0 else (CHAP_X1 - AX - 4.5)
        out += window(f, uc, 5.0, 2.6, 6.0)
    # big buttresses of the front with pinnacles
    for u in (-NAVE_HW, NAVE_HW):
        out.append(f.slab(u - 1.1, u + 1.1, FOUND, Y_NAVE + 3.0, -0.5, 1.6, STONE))
        out += pinnacle(AX + u, WEST + 0.6, Y_NAVE + 3.0, 9.0, 1.5)
    for u in (-AISLE_X, AISLE_X):
        out.append(f.slab(u - 1.0, u + 1.0, FOUND, Y_AISLE + 1.5, -0.5, 1.4, STONE))
        out += pinnacle(AX + u, WEST + 0.5, Y_AISLE + 1.5, 8.0, 1.35)
    out.append(f.slab(CHAP_X0 - AX - 0.4, CHAP_X0 - AX + 1.6, FOUND, Y_CHAP + 1.0, -0.5, 1.2, STONE))
    out += pinnacle(CHAP_X0 + 0.6, WEST + 0.4, Y_CHAP + 1.0, 6.5, 1.2)
    return out


# ── The crossing dome and the tower ──────────────────────────────────────────
def crossing():
    cx, cz = AX, (TR0 + TR1) / 2
    out = [box(16.0, 3.0, 16.0, STONE).T(cx, Y_NAVE, cz)]
    out += balustrade(rect(cx - 8, cx + 8, cz - 8, cz + 8), Y_NAVE + 3.0)
    for dx in (-8, 8):
        for dz in (-8, 8):
            out += pinnacle(cx + dx, cz + dz, Y_NAVE + 3.0, 6.5, 1.3)
    yd0, yd1 = Y_NAVE + 3.0, 44.0
    out.append(cyl(6.6, 6.6, yd1 - yd0, STONE, 24, caps=False).T(cx, yd0, cz))
    out.append(cyl(7.0, 7.0, 0.6, STONE_L, 24, caps=False).T(cx, yd1 - 0.6, cz))
    for k in range(8):
        th = 2 * math.pi * (k + 0.5) / 8
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * 6.6, np.array([-nn[1], nn[0]]), nn)
        out += window(f, 0.0, yd0 + 2.0, 1.6, 4.4, frame=False)
        # pilasters / buttresses of the drum
        th2 = 2 * math.pi * k / 8
        out.append(box(0.9, yd1 - yd0, 0.9, STONE_L).R(0, -th2, 0).T(cx + 6.8 * math.cos(th2), yd0, cz + 6.8 * math.sin(th2)))
    prof = [(7.0, 0.0)] + [(7.0 * math.cos(a), 9.0 * math.sin(a)) for a in np.linspace(0.12, math.pi / 2 - 0.12, 7)] + [(1.9, 9.0)]
    out.append(lathe(prof, DOME, 32).T(cx, yd1, cz))
    for k in range(8):                     # the ribs
        th = 2 * math.pi * k / 8
        pts = [(cx + 7.05 * math.cos(a) * math.cos(th), yd1 + 9.0 * math.sin(a), cz + 7.05 * math.cos(a) * math.sin(th))
               for a in np.linspace(0.0, 1.35, 6)]
        out.append(tube_bar(pts, 0.28, STONE_L))
    yl = yd1 + 9.0
    out.append(cyl(1.9, 1.9, 5.2, STONE, 12).T(cx, yl, cz))
    for k in range(6):
        th = 2 * math.pi * k / 6
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * 1.9, np.array([-nn[1], nn[0]]), nn)
        out.append(f.poly(arch_pts(0, yl + 1.0, yl + 3.3, 0.45, 4, pointed=False), DARK, 0.04))
    out.append(lathe([(2.1, 0), (1.6, 0.9), (0.8, 1.8), (0.0, 2.3)], DOME, 12).T(cx, yl + 5.2, cz))
    out.append(cyl(0.09, 0.07, 3.0, LEAD, 6).T(cx, yl + 7.3, cz))
    out.append(box(0.08, 0.08, 1.2, LEAD).T(cx, yl + 9.4, cz))
    return out


def tube_bar(pts, r, c):
    from meshkit import tube
    return tube(pts, r, c, 5)


def tower():
    x0, x1, z0, z1 = TOWER
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    P = rect(x0, x1, z0, z1)
    TOP = 64.0
    out = [extrude(P, FOUND, TOP, STONE, top_c=TILE_D)]
    for y in (Y_CHAP + 1.0, 30.0, 45.0, 56.0):
        O = offset(P, 0.3)
        out.append(merge([walls(O, y, y + 0.5, STONE_L), cap(O, y + 0.5, STONE_L, holes=[P]), cap(O, y, STONE_L, holes=[P], up=False)]))
    # corner buttresses, stepped, running up to pinnacles
    for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1)):
        sx, sz = (1 if x == x1 else -1), (1 if z == z1 else -1)
        out.append(box(2.4, TOP + 1.0 - FOUND, 2.4, STONE).T(x - sx * 0.4, FOUND, z - sz * 0.4))
        out += pinnacle(x - sx * 0.4, z - sz * 0.4, TOP + 1.0, 8.0, 1.8)
    # the faces: blind arcades low down, two tall bell openings above
    for a, b, L, t, n in edges(P):
        f = Face(a, t, n)
        for u in (L * 0.3, L * 0.7):
            out.append(f.poly(arch_pts(u, 31.0, 41.0, 1.7, 6), STONE_D, 0.04))
            out += window(f, u, 46.0, 2.4, 9.0, c=DARK)
            out.append(f.poly([(u - 0.25, 18.0), (u + 0.25, 18.0), (u + 0.25, 19.6), (u - 0.25, 19.6)], DARK, 0.04))
        out.append(f.poly(arch_pts(L / 2, 57.2, 61.0, 1.0, 4), DARK, 0.04))
        mid = (a + b) / 2
        out.append(box(0.9, TOP - Y_CHAP - 1.0, 0.9, STONE_L).T(mid[0] + n[0] * 0.2, Y_CHAP + 1.0, mid[1] + n[1] * 0.2))
    out += balustrade(offset(P, 0.2), TOP, h=1.2)
    # the octagonal upper body, its dome and the lantern
    r8 = 6.4
    oct_ = [(cx + r8 * math.cos(math.pi / 8 + k * math.pi / 4), cz + r8 * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    out.append(extrude(oct_, TOP, 74.0, STONE, top_c=DOME))
    for a, b, L, t, n in edges(oct_):
        f = Face(a, t, n)
        out += window(f, L / 2, TOP + 2.0, 1.7, 5.6, c=DARK)
        out.append(f.slab(-0.2, L + 0.2, 73.4, 74.2, -0.1, 0.35, STONE_L))
    for px, pz in oct_:
        out += pinnacle(px, pz, 74.2, 4.0, 0.8)
    prof = [(r8 + 0.2, 0.0)] + [(r8 * math.cos(a), 6.2 * math.sin(a)) for a in np.linspace(0.15, math.pi / 2 - 0.2, 6)] + [(1.5, 6.2)]
    out.append(lathe(prof, DOME, 24).T(cx, 74.2, cz))
    out.append(cyl(1.5, 1.5, 4.6, STONE, 12).T(cx, 80.4, cz))
    for k in range(6):
        th = 2 * math.pi * k / 6
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * 1.5, np.array([-nn[1], nn[0]]), nn)
        out.append(f.poly(arch_pts(0, 81.2, 83.3, 0.4, 4, pointed=False), DARK, 0.04))
    out.append(lathe([(1.7, 0), (1.2, 0.6), (0.5, 1.4), (0.0, 1.9)], DOME, 12).T(cx, 85.0, cz))
    out.append(cyl(0.1, 0.03, 1.3, LEAD, 6).T(cx, 86.7, cz))
    out.append(sphere(0.22, LEAD, 8, 4).T(cx, 87.0, cz))
    return out


# ── The cloister, the Sagrario and the buildings round the head ──────────────
CLOISTER = [(CHAP_X1, -3.8), (51.3, -4.5), (51.5, 4.6), (50.8, 4.6), (51.5, 35.3), (50.1, 35.4), (48.8, 37.7),
            (30.3, 37.7), (30.3, TOWER[2]), (CHAP_X1, TOWER[2])]


def cloister():
    out = []
    G = ccw(GARTH)
    CL = ccw(CLOISTER)
    out.append(extrude(CL, FOUND, 10.0, STONE, holes=[G], top=False))
    # the roof of the galleries: tiles sloping into the garth
    from meshkit import triangulate
    pts, tris = triangulate(CL, [G])
    gx0, gx1, gz0, gz1 = 16.1, 39.8, 7.0, 30.8
    ys = []
    for x, z in pts:
        d = max(gx0 - x, x - gx1, gz0 - z, z - gz1, 0.0)
        ys.append(10.0 + min(d, 6.0) * 0.45)
    v = np.stack([pts[:, 0], np.array(ys), pts[:, 1]], 1)
    out.append(flip_up(Mesh(v, tris[:, ::-1], TILE)))
    out.append(walls(CL, 10.0, 12.7, STONE))       # the outer walls up to the roof edge
    # the garth: floor, a cross of gravel paths, four box-edged beds, a well in the middle
    out.append(cap(G, 0.02, GRASS))
    mx, mz = (gx0 + gx1) / 2, (gz0 + gz1) / 2
    out.append(box(gx1 - gx0, 0.06, 2.0, GRAVEL).T(mx, 0.0, mz))
    out.append(box(2.0, 0.07, gz1 - gz0, GRAVEL).T(mx, 0.0, mz))
    out.append(box(4.0, 0.08, 4.0, GRAVEL).R(0, math.pi / 4, 0).T(mx, 0.0, mz))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(box(7.0, 0.6, 7.0, BOX).T(mx + sx * 6.2, 0.0, mz + sz * 6.2))
            out.append(sphere(1.6, (0.20, 0.32, 0.17), 8, 4).S(1, 1.7, 1).T(mx + sx * 6.2, 2.4, mz + sz * 6.2))
    out.append(cyl(0.9, 0.9, 0.9, STONE_L, 12).T(mx, 0.0, mz))
    # the west range of the cloister, beside the tower along the esplanade
    out.append(extrude(rect(30.3, 48.7, 37.7, 49.6), FOUND, 12.0, STONE, top=False))
    out += gable_roof(30.3, 48.7, 37.7, 49.6, 12.0, 3.0, along="x")
    wf = Face((30.3, 49.6), (1, 0), (0, 1))
    for u in (3.5, 9.0, 14.5):
        out.append(wf.poly([(u - 0.7, 6.0), (u + 0.7, 6.0), (u + 0.7, 8.4), (u - 0.7, 8.4)], DARK, 0.05))
    # the gallery arcades (Juan Guas): pointed openings with tracery as dark arches on the garth side
    for a, b, L, t, n in edges(G):
        f = Face(a, -t, -n)
        k = max(4, int(round(L / 4.0)))
        for j in range(k):
            u = -(j + 0.5) * L / k
            out.append(f.poly(arch_pts(u, 0.9, 3.4, L / k * 0.38, 6), DARK, 0.05))
            out.append(f.slab(u - L / k / 2 - 0.3, u - L / k / 2 + 0.3, 0.0, 10.0, -0.05, 0.9, STONE_L))
        out.append(f.slab(-L, 0, 0.0, 0.9, -0.05, 0.25, STONE_L))
    return out


def annexes():
    out = []
    # the Capilla del Sagrario (the Ayala chapel) with its octagonal slate dome and lantern
    sx0, sx1, sz0, sz1 = 29.5, 46.8, -36.0, -19.3
    cx, cz = (sx0 + sx1) / 2, (sz0 + sz1) / 2
    out.append(extrude(rect(sx0, sx1, sz0, sz1), FOUND, 18.0, STONE, top_c=TILE_D))
    out += balustrade(rect(sx0, sx1, sz0, sz1), 18.0, h=0.9)
    r = 7.2
    oct_ = [(cx + r * math.cos(math.pi / 8 + k * math.pi / 4), cz + r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    out.append(extrude(oct_, 18.0, 22.0, STONE, top=False))
    for a, b, L, t, n in edges(oct_):
        out += window(Face(a, t, n), L / 2, 18.8, 1.4, 2.6, frame=False)
    out.append(lathe([(r + 0.3, 0.0), (r * 0.92, 2.5), (r * 0.72, 5.0), (r * 0.42, 7.0), (1.4, 7.8)], SLATE, 8)
               .R(0, math.pi / 8, 0).T(cx, 22.0, cz))
    out.append(cyl(1.4, 1.4, 3.2, STONE, 8).T(cx, 29.8, cz))
    out.append(lathe([(1.6, 0), (1.1, 0.8), (0.0, 1.8)], SLATE, 8).T(cx, 33.0, cz))
    out.append(cyl(0.08, 0.04, 2.0, LEAD, 6).T(cx, 34.6, cz))
    for a, b, L, t, n in edges(rect(sx0, sx1, sz0, sz1)):
        f = Face(a, t, n)
        for u in (L * 0.3, L * 0.7):
            out += window(f, u, 7.0, 1.8, 4.0)
    # beside it, towards the transept: a tiled range
    out.append(extrude(rect(CHAP_X1, sx0, sz0, sz1), FOUND, 15.0, STONE, top=False))
    out += gable_roof(CHAP_X1, sx0, sz0, sz1, 15.0, 3.2, along="x")
    # the low chapter rooms between the transept and the cloister (flat roof)
    lo = ccw([(13.7, -18.9), (47.0, -19.4), (46.7, -4.5), (12.7, -3.8), (12.7, -5.2), (11.4, -5.2), (11.1, -17.6), (13.8, -17.6)])
    out.append(extrude(lo, FOUND, 8.5, STONE, top_c=(0.66, 0.62, 0.55)))
    out += balustrade(lo, 8.5, h=0.8)
    # the sacristy and offices behind the head, south-east (outline of OSM), hipped tiled roof
    se = ccw([(-2.0, -54.5), (20.3, -62.9), (30.9, -35.2), (41.8, -35.6), (45.4, -37.9), (45.4, -34.8), (46.7, -34.9),
              (46.7, -36.0), (29.5, -36.0), (CHAP_X1, -36.0), (CHAP_X1, -40.0), (4.6, -48.5)])
    out.append(extrude(se, FOUND, 11.0, STONE, top_c=TILE_D))
    sc = np.mean(np.array(se), 0)
    V = [(x, 11.0, z) for x, z in se] + [(sc[0], 15.5, sc[1])]
    n = len(se)
    out.append(flip_up(Mesh(V, [(i, (i + 1) % n, n) for i in range(n)], TILE)))
    for a, b, L, t, nn in edges(se):
        if L > 6:
            f = Face(a, t, nn)
            for u in np.arange(3.0, L - 2.0, 5.0):
                out.append(f.poly([(u - 0.6, 5.0), (u + 0.6, 5.0), (u + 0.6, 7.2), (u - 0.6, 7.2)], DARK, 0.05))
    # the north-west corner chapel at the foot of the north aisle (round turret of the outline)
    out.append(cyl(2.3, 2.3, Y_CHAP + 4.0 - FOUND, STONE, 16).T(-44.0, FOUND, 47.0))
    out.append(lathe([(2.5, 0), (1.8, 1.6), (0.0, 3.2)], STONE_L, 16).T(-44.0, Y_CHAP + 4.0, 47.0))
    return out


def build():
    parts = {
        "body": body() + windows_all() + west_front(),
        "buttresses": buttresses(),
        "crossing": crossing(),
        "tower": tower(),
        "cloister": cloister(),
        "annexes": annexes(),
    }
    return [(k, merge(v)) for k, v in parts.items()]


def main():
    out_dir = ROOT / "models" / "Q1499912"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in build():
        k = 0.95 + 0.07 * fbm(m.v, 0.13, 11, 2)
        m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.85)
    allv = np.vstack([m.v for _, m in named])
    print(f"model.glb: {tris} triangles, {size / 1e6:.2f} MB; x {allv[:, 0].min():.1f}..{allv[:, 0].max():.1f}, "
          f"y {allv[:, 1].min():.1f}..{allv[:, 1].max():.1f}, z {allv[:, 2].min():.1f}..{allv[:, 2].max():.1f}")


if __name__ == "__main__":
    main()
