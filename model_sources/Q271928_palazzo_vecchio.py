"""
Palazzo Vecchio (Q271928), Florence, with the Piazza della Signoria and the Uffizi — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monuments: Palazzo Vecchio by Arnolfo di Cambio (died 1302), 1299–1314, tower about 1310; the later wings
behind it (15th–16th c., Cronaca, Vasari, Buontalenti); the Loggia dei Lanzi (Benci di Cione and Simone Talenti,
1376–1382); the Uffizi (Giorgio Vasari, 1560–1581); the Neptune fountain (Ammannati, 1565); the equestrian Cosimo I
(Giambologna, 1598); all public domain. The copy of David is from 1910.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 1461712 (outline, courtyards) and its building:parts: the Arnolfo block (way 361442652,
  a trapezoid 45.1 m along the west façade, 24.3 m on the north side), the Torre di Arnolfo (way 361442653,
  10.9 × 7.0 m, height 94 m) standing on the west façade, the later wings (ways 361442647, 361442654).
  The west façade runs at 11.4°/191.4°, so the main façade (door, David, tower) faces 281.4°.
- Heights measured on a frontal, perspective-corrected photo of the west façade (Wikimedia Commons,
  «Palazzo Vecchio (Firenze).jpg»), scaled by the 94 m of the tower and checked with its 10.9 m width (±5 %):
  string courses 9.4 and 22.5 m, the gallery corbels 29–33 m with the painted arms between them, the projecting
  gallery 33–41 m with its small arched windows, Guelph (square) merlons to 44 m; the tower shaft standing out
  on the gallery to 63.3 m, its own machicolated gallery 63.3–69.7 m, wall to 76 m, swallow-tail (Ghibelline)
  merlons to 78.4 m; the belfry on four columns, its crenellated crown to 89 m; the Marzocco vane to 94 m; the
  clock (Ø 5.2 m) at 45.6 m.
- Loggia dei Lanzi: OSM way 43284457 (39.0 × 13 m, facing 22.9°); on the frontal photo «Loggia dei Lanzi.jpg»:
  piers 2.4 m, three round arches 9.8 m wide with their crown at 17.4 m, cornice 22.3 m, parapet to 24 m.
- Uffizi: OSM way 477279033 (the U round the Piazzale, which is 12.4 m between the building lines, the river wing
  on the Lungarno); eaves at 24 m and ridges at about 28 m from the photos «Florence - Uffizi from Arno.jpg» and
  «Piazzale degli Uffizi.jpg» (portico 0–8.6 m, mezzanine, piano nobile with pediments, the glazed top gallery);
  the octagonal Tribuna (way 673458435) on the east wing; the Serliana loggia on the river.
- Neptune fountain (way 159395911 and its fence, way 162917931), the equestrian Cosimo I, David, Hercules and
  Cacus, Judith, the Marzocco and the statues of the Loggia at their OSM nodes (simple figures).
Not modelled: the Vasari Corridor beyond the Uffizi and the Ponte Vecchio (a separate model), the interiors.

Axes (docs/MODEL_SPEC.md): +Y up, the west façade of Palazzo Vecchio faces +Z (281.4°), +X points to 191.4°
(south-south-west, along the façade towards the Uffizi), origin on the ground at the centre of the Arnolfo block.

    python model_sources/Q271928_palazzo_vecchio.py   -> models/Q271928/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, triangulate, cap, walls, extrude, offset, _orient, write_glb  # noqa: E402

import archkit as ak  # noqa: E402

rng = np.random.default_rng(1299)

# ── Colours ──────────────────────────────────────────────────────────────────
PFORTE = np.array((0.87, 0.795, 0.70))      # pietra forte, the brown-ochre stone of the palace
PFORTE_D = (0.73, 0.66, 0.58)
REAR = (0.82, 0.765, 0.68)                  # the later wings (stone and ochre plaster)
SERENA = (0.68, 0.685, 0.67)                # pietra serena, the grey stone of the Uffizi
PLASTER = (0.90, 0.88, 0.82)
TILE = (0.72, 0.47, 0.37)
TILE_D = (0.66, 0.42, 0.33)
DARK = (0.12, 0.11, 0.10)                  # openings
SHADE = (0.30, 0.27, 0.23)                 # deep porticoes
GLASS = (0.24, 0.29, 0.34)
MARBLE = (0.92, 0.91, 0.88)
BRONZE = (0.24, 0.20, 0.14)
GOLD = (0.78, 0.62, 0.25)
WATER = (0.30, 0.45, 0.50)
WHITE = (0.95, 0.94, 0.92)
RED = (0.72, 0.13, 0.12)
BLUE = (0.18, 0.26, 0.55)
FOUND = -3.0

# ── From OpenStreetMap to model axes ────────────────────────────────────────
# OSM coordinates below are metres east/north of 43.7692121, 11.2566821 (the centroid of relation 1461712).
HEADING = 281.4
ORIGIN_EN = (-43.3525, 10.3729)            # centroid of the Arnolfo block (way 361442652) = 43.7693053, 11.2561428
_h = math.radians(HEADING)
_x = math.radians(HEADING - 90)


def tf(e, n):
    e, n = e - ORIGIN_EN[0], n - ORIGIN_EN[1]
    return (e * math.sin(_x) + n * math.cos(_x), e * math.sin(_h) + n * math.cos(_h))


def TF(pts):
    return [tf(*p) for p in pts]


BLOCK_EN = [(-62.01, -7.25), (-52.94, 36.95), (-24.77, 30.76), (-34.81, -18.78)]     # SW, NW, NE, SE
TOWER_EN = [(-59.46, 4.45), (-57.31, 15.16)]                                            # its west face, S → N
OUTER_EN = [(-52.94, 36.95), (-48.47, 36.11), (-24.77, 30.76), (-20.82, 30.7), (-11.55, 30.57), (1.36, 30.3),
            (11.99, 30.09), (63.43, 23.09), (39.03, -29.54), (21.62, -51.89), (-1.57, -33.3), (-20.52, -25.54),
            (-31.11, -20.43), (-34.81, -18.78), (-37.33, -17.66), (-62.01, -7.25), (-60.29, 1.16), (-57.31, 15.16),
            (-53.96, 32.3)]
COURTS_EN = {"dogana": [(33.72, 3.56), (12.73, 7.44), (9.65, -7.98), (23.45, -18.69)],
             "well_n": [(-25.52, 9.41), (-20.24, 8.33), (-21.21, 3.61), (-26.49, 4.68)],
             "well_s": [(-27.93, -2.71), (-28.7, -7.19), (-23.81, -8.04), (-23.04, -3.55)],
             "michelozzo": [(-38.23, 7.9), (-47.69, 9.36), (-49.72, -1.12), (-41.1, -3.38)]}
UFFIZI_EN = [(-131.95, -147.45), (-134.54, -154.97), (-115.46, -161.22), (-103.98, -164.95), (-84.17, -171.4),
             (-69.56, -143.59), (-59.78, -124.52), (-58.72, -115.25), (-41.81, -65.86), (-38.22, -56.13),
             (-35.35, -57.39), (-29.56, -42.08), (-39.16, -38.36), (-34.42, -27.82), (-40.63, -25.05),
             (-53.14, -19.6), (-57.42, -17.91), (-60.82, -16.64), (-61.56, -18.91), (-82.99, -84.48),
             (-105.28, -152.1), (-111.79, -150.19), (-118.49, -147.95), (-93.92, -75.25), (-73.99, -16.88),
             (-75.21, -16.48), (-74.67, -14.61), (-85.49, -10.15), (-86.18, -11.64), (-88.38, -18.86),
             (-90.74, -28.25), (-102.28, -21.87), (-103.22, -23.9), (-109.51, -33.51), (-96.3, -47.83),
             (-98.45, -54.3), (-108.1, -50.43), (-109.46, -54.55), (-113.72, -67.57), (-114.26, -69.2),
             (-114.63, -70.53), (-118.04, -81.61), (-120.24, -80.87), (-121.67, -84.9), (-122.69, -87.76),
             (-125.95, -86.66), (-129.18, -85.58), (-130.22, -90.37), (-133.26, -89.57), (-142.83, -117.3),
             (-150.31, -112.35), (-154.07, -109.84), (-162.37, -124.83), (-164.7, -129.02), (-159.26, -131.7),
             (-151.88, -135.22)]
TRIBUNA_EN = [(-80.03, -114.92), (-86.18, -117.97), (-88.27, -124.23), (-85.36, -130.11), (-79.16, -132.29),
              (-73.0, -129.24), (-70.92, -122.96), (-73.82, -117.1)]
LOGGIA_FRONT_EN = [(-106.14, 11.9), (-70.19, -3.27)]                                     # W → E, facing 22.9°
BRIDGE_EN = [(-37.33, -17.66), (-40.63, -25.05), (-34.42, -27.82), (-31.11, -20.43)]     # over Via della Ninna
FOUNTAIN_EN = [(-57.54, 45.99), (-52.28, 44.94), (-51.16, 43.25), (-52.2, 37.98), (-54.09, 36.71), (-59.18, 37.73),
               (-60.39, 39.53), (-59.33, 44.87)]
FENCE_EN = [(-53.96, 32.3), (-61.19, 33.74), (-64.64, 38.07), (-62.66, 47.9), (-58.77, 50.47), (-49.24, 48.35),
            (-46.82, 44.48), (-48.47, 36.11)]


def stone(k=1.0, base=PFORTE):
    return tuple(np.clip(np.asarray(base) * k * (1 + rng.normal(0, 0.012)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


# ── A façade line: s along it, d out of it, y up ────────────────────────────
class Edge:
    def __init__(self, a, b, away=None, toward=None):
        self.a = np.array(a, float); b = np.array(b, float)
        v = b - self.a
        self.L = float(np.linalg.norm(v))
        self.u = v / self.L
        self.n = np.array([self.u[1], -self.u[0]])
        mid = self.a + v / 2
        if away is not None and np.dot(self.n, np.array(away) - mid) > 0:
            self.n = -self.n
        if toward is not None and np.dot(self.n, np.array(toward) - mid) < 0:
            self.n = -self.n

    def xz(self, s, d):
        p = self.a + self.u * s + self.n * d
        return float(p[0]), float(p[1])

    def P(self, s, d, y):
        x, z = self.xz(s, d)
        return (x, y, z)

    def box(self, s0, s1, y0, y1, d0, d1, c):
        if s1 < s0: s0, s1 = s1, s0
        if d1 < d0: d0, d1 = d1, d0
        m = box(s1 - s0, y1 - y0, d1 - d0, c).R(0, math.atan2(-self.u[1], self.u[0]), 0)
        x, z = self.xz((s0 + s1) / 2, (d0 + d1) / 2)
        return m.T(x, y0, z)

    def poly(self, pts, d, c):
        """A flat polygon drawn in (s, y), at d, facing out (+n)."""
        P2, T = triangulate(pts)
        V = [self.P(s, d, y) for s, y in P2]
        m = Mesh(V, T, c)
        if len(T):
            a, b, cc = (np.array(V[i]) for i in T[0])
            nr = np.cross(b - a, cc - a)
            if nr[0] * self.n[0] + nr[2] * self.n[1] < 0:
                m.f = m.f[:, ::-1]
        return m

    def quad(self, sc, w, y0, y1, d, c):
        return self.poly([(sc - w / 2, y0), (sc + w / 2, y0), (sc + w / 2, y1), (sc - w / 2, y1)], d, c)

    def arch_win(self, sc, w, y0, y1, d, c, seg=6):
        """An opening with a round head (y1 = crown)."""
        r = w / 2; ys = y1 - r
        pts = [(sc - r, y0), (sc + r, y0)] + [(sc + r * math.cos(t), ys + r * math.sin(t)) for t in np.linspace(0, math.pi, seg + 1)]
        return self.poly(pts, d, c)

    def prism(self, pts, d0, d1, c):
        P2, T = triangulate(pts)
        out = [self.poly(pts, d1, c)]
        back = self.poly(pts, d0, c); back.f = back.f[:, ::-1]; out.append(back)
        n = len(P2)
        V, F = [], []
        for i in range(n):
            (s0, y0), (s1, y1) = P2[i], P2[(i + 1) % n]
            o = len(V)
            V += [self.P(s0, d0, y0), self.P(s1, d0, y1), self.P(s1, d1, y1), self.P(s0, d1, y0)]
            F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        out.append(Mesh(V, F, c))
        return merge(out)


def ring_edges(ring):
    """Edges of a ring (model x/z), each with its normal pointing out of the ring."""
    R = _orient(ring, True)
    return [Edge(R[i], R[(i + 1) % len(R)], toward=None) for i in range(len(R))]   # (dz, −dx) is outward for CCW


def gable(e, s0, s1, d_front, width, y_eave, rise, c=TILE, ov=0.8):
    """A pitched roof over the band [d_front − width, d_front] along an edge, ridge in the middle."""
    dA, dB = d_front + ov, d_front - width - ov
    dm = d_front - width / 2
    y0 = y_eave - ov * rise / (width / 2)
    pts = [e.P(s0, dA, y0), e.P(s1, dA, y0), e.P(s1, dm, y_eave + rise), e.P(s0, dm, y_eave + rise),
           e.P(s0, dB, y0), e.P(s1, dB, y0)]
    F = [(0, 2, 1), (0, 3, 2), (4, 5, 2), (4, 2, 3)]
    roof = Mesh(pts, F, c)
    ends = Mesh([e.P(s0, d_front, y_eave), e.P(s0, dm, y_eave + rise), e.P(s0, d_front - width, y_eave),
                 e.P(s1, d_front, y_eave), e.P(s1, dm, y_eave + rise), e.P(s1, d_front - width, y_eave)],
                [(0, 1, 2), (3, 5, 4)], PLASTER)
    return [roof, ends]


# ── Figures (simple statues) ────────────────────────────────────────────────
def figure(x, z, y0, h, c, ang=0.0, arm=0.3):
    k = h / 1.8
    parts = [cyl(0.09 * k, 0.11 * k, 0.85 * k, c, 6).T(-0.1 * k, 0, 0), cyl(0.09 * k, 0.11 * k, 0.85 * k, c, 6).T(0.1 * k, 0, 0),
             cyl(0.2 * k, 0.24 * k, 0.65 * k, c, 8).S(1, 1, 0.7).T(0, 0.82 * k, 0),
             sphere(0.12 * k, c, 8, 5).T(0, 1.62 * k, 0)]
    for sx in (-1, 1):
        parts.append(tube([(sx * 0.26 * k, 1.42 * k, 0), (sx * (0.32 + arm * 0.4) * k, 1.05 * k + arm * 0.6 * k, 0.1 * k)], 0.06 * k, c, 5))
    m = merge(parts).R(0, ang, 0)
    return m.T(x, y0, z)


def horse_rider(x, z, y0, c, ang):
    """Equestrian statue facing local +x, rotated by ang."""
    p = [sphere(1.0, c, 10, 6).S(1.3, 0.62, 0.55).T(0, 2.0, 0),
         tube([(1.0, 2.2, 0), (1.55, 3.0, 0)], 0.33, c, 6),
         B(1.4, 2.3, 2.85, 3.3, -0.2, 0.2, c).R(0, 0, -0.5).T(-1.3, 1.25, 0)]
    for lx, raised in ((0.8, True), (-0.8, False)):
        for lz in (-0.3, 0.3):
            if raised and lz > 0:
                p.append(tube([(lx, 1.7, lz), (lx + 0.45, 1.25, lz), (lx + 0.35, 0.8, lz)], 0.11, c, 5))
            else:
                p.append(tube([(lx, 1.7, lz), (lx, 0.0, lz)], 0.11, c, 5))
    p.append(tube([(-1.2, 2.1, 0), (-1.5, 1.2, 0)], 0.12, c, 5))
    rider = figure(0, 0, 0, 1.9, c, arm=0.6)
    rider.v[:, 1] = np.where(rider.v[:, 1] < 0.85 * 1.9 / 1.8, 0.85 * 1.9 / 1.8 - (0.85 * 1.9 / 1.8 - rider.v[:, 1]) * 0.6, rider.v[:, 1])
    p.append(rider.T(0.1, 1.95, 0))
    return merge(p).R(0, ang, 0).T(x, y0, z)


# ── Common pieces ───────────────────────────────────────────────────────────
WOOD = (0.42, 0.32, 0.24)


def emit(ms):
    """Send plain meshes to the kit, the material chosen by their mean colour."""
    key = [(MARBLE, "marmol"), (BRONZE, "bronce"), (GOLD, "gilt"), (WATER, "water"), ((0.86, 0.84, 0.80), "marmol"), ((0.70, 0.67, 0.62), "stone"), ((0.80, 0.78, 0.72), "marmol")]
    K = np.array([k for k, _ in key])
    for m in ms:
        ak.mesh(key[int(np.argmin(np.abs(K - np.asarray(m.c).reshape(-1, 3).mean(0)).sum(1)))][1], m)


def quads(hx, hz):
    return [(ak.at(0, 0, hz), hx), (ak.at(90, hx, 0), hz), (ak.at(180, 0, -hz), hx), (ak.at(-90, -hx, 0), hz)]


def gallery(h, y0, y1, y2, out, step, cw, c, wins=(), arms=False, ends=True):
    """A gallery on corbels along a wall of half length h: stepped corbels, the little arches between them (with the
    painted coats of arms) and the wall above, with its small arched windows."""
    n = max(2, int(round(2 * h / step)))
    g = 2 * h / n
    H, r = y1 - y0, (g - cw) / 2
    for i in range(n + 1):
        u = -h + i * g
        for k in range(3):
            ak.bx("sillares", u - cw / 2, u + cw / 2, y0 + H * k / 3 * 0.8, y0 + H * (k + 1) / 3 * 0.8 if k < 2 else y1, 0.0, out * (k + 1) / 3 - 0.06, stone(1.03), "xXZy")
    ops = [ak.op(-h + (i + 0.5) * g, g - cw, y1 - r - 0.55, y1 - 0.25, r) for i in range(n)]
    ak.wall("sillares", -h - (out if ends else 0), h + (out if ends else 0), y1 - r - 0.55, y1, c, out, ops, n=3)
    for i, o in enumerate(ops):
        ak.recess("sillares", o, out, stone(0.9), c, out, pane=False, n=3)
        if arms:
            bg, fg = ((WHITE, RED), (WHITE, RED), (RED, WHITE), (WHITE, (0.1, 0.1, 0.1)), (RED, GOLD), (BLUE, GOLD), (WHITE, RED), (BLUE, GOLD), (RED, WHITE))[i % 9]
            u = o[0]
            ak.flat("plaster", [(u, y0 + 0.45), (u + 0.42, y0 + 1.0), (u + 0.42, y0 + 2.25), (u - 0.42, y0 + 2.25), (u - 0.42, y0 + 1.0)], bg, 0.04)
            ak.flat("plaster", [(u, y0 + 0.9), (u + 0.2, y0 + 1.5), (u, y0 + 2.05), (u - 0.2, y0 + 1.5)], fg, 0.08)
    e = out if ends else 0
    ak.wall("sillares", -h - e, h + e, y1, y2, c, out, wins, n=3)
    for o in wins:
        ak.recess("sillares", o, 0.7, stone(0.95), DARK, out, n=3)
        ak.band("sillares", o, 0.16, stone(1.08), out + 0.05, n=3)
    ak.cornice("sillares", -h - e, h + e, y1 + 0.75, 0.32, 0.18, stone(1.08), out)


def crown(h, y, hm, wd, gap, c, w, th=0.65, swallow=False):
    """The parapet walk behind and the merlons (square Guelph ones, or swallow-tailed Ghibelline ones)."""
    if not swallow:
        ak.merlons("sillares", -h, h, y, hm, wd, gap, th, c, w)
        return
    n = max(1, int(round((2 * h + gap) / (wd + gap)))); g = (2 * h + gap) / n
    for i in range(n):
        a = -h + i * g; b = a + g - gap; m = (a + b) / 2
        ak.slab("sillares", [(a, y), (b, y), (b + 0.08, y + hm), (m, y + hm * 0.66), (a - 0.08, y + hm)], w - th, w, c, skip=(0,))


def bifora(u, w, sill, top):
    """A Gothic window of two lights: the arched frame, the glass, the little column and the pierced head."""
    o = ak.op(u, w, sill, top, w / 2)
    b = ak.recess("sillares", o, 0.45, stone(1.05), GLASS, 0.0, 0.92, pmat="glass", n=4)
    ak.tracery("marmol", b, WHITE, -0.30, 2, 0.17, True, n=3)
    ak.band("sillares", o, 0.34, stone(1.12), 0.09, n=4)
    ak.bx("sillares", u - w / 2 - 0.4, u + w / 2 + 0.4, sill - 0.28, sill, 0.0, 0.26, stone(1.1), "xXZYy")
    return o


def bif(u, w, sill, top):
    return ak.op(u, w, sill, top, w / 2)


def framed(mat, u, w, y0, y1, c, frame, d=0.3, fm="stone", hood=False):
    """A square window with its stone frame, set in an opening of the wall."""
    o = ak.op(u, w, y0, y1, 0)
    ak.recess(mat, o, d, c, GLASS, pmat="glass")
    ak.band(fm, o, 0.24, frame, 0.07, foot=True)
    ak.rect("madera", u - 0.05, u + 0.05, y0, y1, WHITE, -d + 0.05); ak.rect("madera", u - w / 2, u + w / 2, (y0 + y1) / 2 - 0.05, (y0 + y1) / 2 + 0.05, WHITE, -d + 0.06)
    if hood:
        ak.cornice(fm, u - w / 2 - 0.5, u + w / 2 + 0.5, y1 + 0.35, 0.35, 0.35, frame, 0.0, True)


def eaves(h, y, d, wood=True):
    """Deep Florentine eaves: the boarded soffit and its rafters."""
    ak.add("madera", [(-h - d, y, d), (h + d, y, d), (h, y + 0.35, 0), (-h, y + 0.35, 0)], WOOD, (0, -1, 0))
    ak.rect("madera", -h - d, h + d, y, y + 0.22, WOOD, d)
    n = int(2 * h / 1.25)
    for i in range(n if wood else 0):
        u = -h + (i + 0.5) * 2 * h / n
        ak.bx("madera", u - 0.1, u + 0.1, y - 0.18, y + 0.06, 0.0, d - 0.1, (0.34, 0.25, 0.19), "xXZy")


def ridge_roof(a, b, width, y, rise, ov=0.9, c=TILE, wall_c=PLASTER, ends=(True, True)):
    """A pitched roof behind the wall a-b, width deep, the ridge half way."""
    with ak.side(a, b):
        h = math.dist(a, b) / 2
        k = rise / (width / 2)
        for w0, wn in ((ov, 1), (-width - ov, -1)):
            ak.add("teja", [(-h - ov * 0.5, y - ov * k, w0), (h + ov * 0.5, y - ov * k, w0), (h + ov * 0.5, y + rise, -width / 2), (-h - ov * 0.5, y + rise, -width / 2)], c, (0, 1, 0.3 * wn))
        for q, e in zip((-1, 1), ends):
            if e:
                ak.add("plaster", [(q * h, y, 0), (q * h, y, -width), (q * h, y + rise, -width / 2)], wall_c, (q, 0, 0))


# ── Palazzo Vecchio: the Arnolfo block ──────────────────────────────────────
Y_GAL0, Y_GAL1, Y_GAL2, Y_MER = 29.0, 33.0, 41.0, 44.0
GOUT = 1.6                                   # how far the gallery stands out


def court_walls(ring, y1, c, rows, step=4.2):
    """The inner walls of a courtyard, seen from inside it."""
    for a, b, L in ak.sides(ring):
        with ak.side(b, a):
            ak.rect("plaster", -L / 2, L / 2, 0.0, y1, c)
            n = max(1, int(L / step))
            for i in range(n):
                u = -L / 2 + (i + 0.5) * L / n
                for y, w, h in rows:
                    ak.rect("stone", u - w / 2 - 0.2, u + w / 2 + 0.2, y - 0.2, y + h + 0.2, SERENA, 0.04)
                    ak.rect("glass", u - w / 2, u + w / 2, y, y + h, GLASS, 0.08)
    ak.deck("suelo", ring, 0.02, (0.70, 0.68, 0.64))


def palazzo_block():
    ring = TF(BLOCK_EN)
    court = TF(COURTS_EN["michelozzo"])
    north = np.array(tf(0.0, 1.0)) - np.array(tf(0.0, 0.0))
    W = None
    for a, b, L in ak.sides(ring):
        n = np.array([a[1] - b[1], b[0] - a[0]]) / L
        front, nor = n[1] > 0.7, float(np.dot(n, north)) > 0.6
        sou = float(np.dot(n, north)) < -0.6
        h = L / 2
        cols = 7 if front else 5 if nor else 4 if sou else 0
        us = [-h + (i + 0.5) * L / cols for i in range(cols)]
        ops, pane = [], []
        for i, u in enumerate(us):
            for y0, y1 in ((11.3, 15.0), (22.7, 26.4)):
                ops.append(bif(u, 2.1, y0, y1))
            ops.append(ak.op(u, 0.8, 18.0, 19.1, 0)); pane.append(ops[-1])       # the small square ones between the floors
            if not (front and i in (3, 4)):
                ops.append(ak.op(u, 0.95, 3.4, 5.6, 0.475)); pane.append(ops[-1])
        if nor:
            ops.append(ak.op(us[2] + 0.001, 2.6, 0.0, 5.4, 1.3)) if False else None
        with ak.side(a, b):
            ak.wall("sillares", -h, h, FOUND, Y_GAL0 + 4.0, stone(), 0.0, ops, n=4)
            for u in us:
                for y0, y1 in ((11.3, 15.0), (22.7, 26.4)):
                    bifora(u, 2.1, y0, y1)
            for o in pane:
                ak.recess("sillares", o, 0.4, stone(0.95), DARK, n=3)
            for y in (9.4, 21.4):
                ak.cornice("sillares", -h, h, y - 0.3, 0.4, 0.28, stone(1.08))
            nw = int(L / 2.75)
            gallery(h, Y_GAL0, Y_GAL1, Y_GAL2, GOUT, 1.9, 0.62, stone(1.0), [ak.op(-h + (i + 0.5) * L / nw, 1.0, 36.0, 38.4, 0.5) for i in range(nw)], arms=True)
            ak.rect("sillares", -h - GOUT + 0.65, h + GOUT - 0.65, Y_GAL2 - 1.0, Y_GAL2 + 0.02, stone(0.9), GOUT - 0.65)
            with ak.at(180, 0, GOUT - 0.65):
                ak.rect("sillares", -h - GOUT + 0.65, h + GOUT - 0.65, Y_GAL2 - 1.2, Y_GAL2 + 0.35, stone(0.9), 0.0)
            ak.bx("sillares", -h - GOUT, h + GOUT, Y_GAL2, Y_GAL2 + 0.35, GOUT - 0.65, GOUT, stone(1.05), "ZY")
            crown(h + GOUT, Y_GAL2 + 0.35, Y_MER - Y_GAL2 - 0.35, 1.5, 1.3, stone(1.0), GOUT)
            if front:
                W = (a, b, L)
                sd = float(np.dot(np.array(tf(-61.0, 2.8)) - a, (np.array(b) - a) / L)) - h
                o = ak.op(sd, 2.9, 0.75, 6.0, 1.45)
                ak.flat("madera", ak.shape(o, 0, 5), (0.36, 0.26, 0.18), 0.05)
                for q in (-1, 1):
                    for r in range(5):
                        ak.rect("madera", sd + q * 0.72 - 0.5, sd + q * 0.72 + 0.5, 1.0 + 0.75 * r, 1.6 + 0.75 * r, (0.29, 0.20, 0.13), 0.1)
                ak.band("sillares", o, 0.5, stone(1.14), 0.16, n=5)
                ak.bx("marmol", sd - 2.6, sd + 2.6, 7.0, 7.4, 0, 0.5, MARBLE, "xXZYy")           # the frontispiece
                ak.slab("marmol", [(sd - 2.6, 7.4), (sd + 2.6, 7.4), (sd, 9.9)], 0.0, 0.4, MARBLE, back=False)
                ak.flat("plaster", [(sd - 1.9, 7.6), (sd + 1.9, 7.6), (sd, 9.4)], BLUE, 0.44)
                ak.disc("gilt", sd, 8.25, 0.42, GOLD, 0.48, 12)
                ak.bx("sillares", -h - 0.5, h + 0.5, FOUND, 0.75, 0, 4.2, (0.74, 0.71, 0.66), "xXZY")   # the arengario
                for k in range(3):
                    ak.bx("sillares", -h - 0.5, h + 0.5, FOUND, 0.25 * k + 0.01, 4.2, 4.2 + 0.4 * (3 - k), (0.76, 0.73, 0.68), "xXZY")
                for q in (-0.35, 0.35):                                          # the balcony with its flags
                    ak.bar("tela", (0.6 + q * 4, 12.6), (0.6 + q * 5.2, 9.6), 1.0, RED if q < 0 else BLUE, 1.0)
                ak.bx("sillares", -1.4, 2.6, 10.7, 11.0, 0, 1.3, stone(1.08), "xXZYy")
                with ak.at(0, 0, 1.3):
                    ak.balustrade("sillares", -1.4, 2.6, 11.0, 1.0, stone(1.05), 0.0, 0.5)
            if nor:
                u = us[2]
                o = ak.op((us[2] + us[3]) / 2, 2.6, 0.0, 5.2, 1.3)
                ak.flat("madera", ak.shape(o, 0, 5), (0.34, 0.25, 0.17), 0.05); ak.band("sillares", o, 0.5, stone(1.12), 0.14, n=5)
    ak.deck("suelo", offset(_orient(ring, True), 0.95), Y_GAL2 - 1.0, (0.72, 0.68, 0.62), holes=[offset(_orient(court, True), 5.0)])
    # the lean-to tile roofs that fall towards the courtyard
    R, C = _orient(offset(_orient(court, True), 5.0), True), _orient(court, True)
    for i in range(4):
        j = (i + 1) % 4
        ak.up("teja", [(R[i][0], Y_GAL2 + 0.6, R[i][1]), (R[j][0], Y_GAL2 + 0.6, R[j][1]), (C[j][0], Y_GAL2 - 1.8, C[j][1]), (C[i][0], Y_GAL2 - 1.8, C[i][1])], TILE)
    for a, b, L in ak.sides(R):
        with ak.side(a, b):
            ak.rect("sillares", -L / 2, L / 2, Y_GAL2 - 1.0, Y_GAL2 + 0.6, stone(0.95))
    court_walls(court, Y_GAL2 - 1.8, (0.88, 0.85, 0.78), ((1.0, 2.4, 4.6), (9.0, 1.3, 2.6), (16.0, 1.4, 3.0), (24.0, 1.4, 3.0), (31.0, 1.2, 2.0)), 3.6)
    return W


def tower(W):
    """The Torre di Arnolfo on the west façade, its front standing out on the gallery."""
    a0, b0, L = W
    p, q = (np.array(t) for t in TF(TOWER_EN))
    d = (np.array(b0) - a0) / L
    s0, s1 = sorted((float(np.dot(p - a0, d)), float(np.dot(q - a0, d))))
    hx = (s1 - s0) / 2
    f, bk = GOUT - 0.2, -7.0
    hz, uc, wc = (f - bk) / 2, (s0 + s1) / 2 - L / 2, (f + bk) / 2
    YG, YW, YM = 63.3, 69.7, 76.0
    with ak.side(a0, b0), ak.at(0, uc, wc):
        for k, (pl, h) in enumerate(quads(hx, hz)):
            with pl:
                ops = [ak.op(0.0, 0.7, y, y + 1.6, 0.35) for y in (52.5, 58.0)]
                ak.wall("sillares", -h, h, Y_GAL2 - 2, YG + 3.0, stone(0.99), 0.0, ops, n=3)
                for o in ops:
                    ak.recess("sillares", o, 0.5, stone(0.95), DARK, n=3)
                gallery(h, YG, YW, YM, 1.2, 1.65, 0.5, stone(), [ak.op(h * t, 0.8, 71.9, 74.2, 0.4) for t in (-0.6, 0.0, 0.6)])
                ak.bx("sillares", -h - 1.2, h + 1.2, YM, YM + 0.3, 0.55, 1.2, stone(1.05), "ZYz")
                crown(h + 1.2, YM + 0.3, 2.1, 1.05, 0.95, stone(), 1.2, swallow=True)
                if k == 0:                                                 # the clock
                    ak.disc("plaster", 0, 45.8, 2.6, WHITE, 0.14, 24); ak.ring("stone", 0, 45.8, 2.5, 2.95, (0.62, 0.58, 0.50), 0.22, 24)
                    ak.ring("stone", 0, 45.8, 1.55, 1.68, (0.30, 0.28, 0.26), 0.2, 20)
                    for i in range(12):
                        t = math.pi / 6 * i
                        ak.bar("stone", (1.8 * math.sin(t), 45.8 + 1.8 * math.cos(t)), (2.35 * math.sin(t), 45.8 + 2.35 * math.cos(t)), 0.16, (0.15, 0.14, 0.13), 0.2)
                    ak.bar("stone", (0, 45.8), (1.7, 47.2), 0.2, (0.12, 0.11, 0.10), 0.26); ak.bar("stone", (0, 45.8), (-0.4, 44.4), 0.24, (0.12, 0.11, 0.10), 0.25)
        ak.deck("sillares", [(-hx - 1, -hz - 1), (hx + 1, -hz - 1), (hx + 1, hz + 1), (-hx - 1, hz + 1)], YM - 0.05, stone(0.92))
        # the belfry: four round columns, the arches on them and the second crown of merlons
        bx_, bz = 3.7, 2.9
        YB = YM + 5.6
        for x in (-bx_ + 0.65, bx_ - 0.65):
            for z in (-bz + 0.65, bz - 0.65):
                ak.prism("sillares", 0.85, 0.75, YM, YM + 0.45, stone(1.06), 8, x, z)
                ak.lat("sillares", [(0.62, YM + 0.4), (0.56, YB - 0.7), (0.85, YB)], stone(1.03), 12, x, z)
        for pl, h in quads(bx_, bz):
            with pl:
                w = 2 * h - 2.4
                o = ak.op(0.0, w, YB, YB + min(w / 2, 2.4), min(w / 2, 2.4))
                ak.wall("sillares", -h, h, YB, YB + 2.9, stone(), 0.0, [o], n=5)
                ak.recess("sillares", o, 0.8, stone(0.92), DARK, pane=False, n=5)
                with ak.at(180, 0, -0.8):
                    ak.wall("sillares", -h + 0.8, h - 0.8, YB, YB + 2.9, stone(0.9), 0.0, [o], n=5)
                gallery(h, YB + 2.6, YB + 3.7, YB + 4.5, 0.55, 1.1, 0.34, stone())
                crown(h + 0.55, YB + 4.5, 1.9, 0.85, 0.7, stone(), 0.55, 0.45, swallow=True)
        ak.deck("sillares", [(-bx_, -bz), (bx_, -bz), (bx_, bz), (-bx_, bz)], YB + 4.3, stone(0.92))
        ak.lat("bronce", [(0.9, YM + 3.0), (0.72, YM + 3.7), (0.55, YM + 4.5), (0.0, YM + 4.9)], (0.34, 0.36, 0.30), 12)
        ak.bx("madera", -bx_ + 0.6, bx_ - 0.6, YM + 4.9, YM + 5.2, -0.15, 0.15, WOOD, "zZYy")
        YT = YB + 4.3
        ak.prism("sillares", 1.7, 1.7, YT, YT + 1.6, stone(1.02), 8)
        ak.spire("pizarra", 0, 0, YT + 1.6, 1.8, 2.7, (0.50, 0.53, 0.52), 8, flare=0.2)
        ak.lat("gilt", [(0.0, YT + 4.1), (0.45, YT + 4.55), (0.0, YT + 5.0)], GOLD, 10)
        ak.prism("hierro", 0.07, 0.05, YT + 4.9, YT + 8.6, (0.2, 0.18, 0.16), 6)
        ak.slab("gilt", [(-0.7, YT + 7.2), (0.5, YT + 7.2), (0.5, YT + 7.9), (0.95, YT + 8.5), (0.4, YT + 8.9), (0.1, YT + 8.1), (-0.75, YT + 7.9), (-1.0, YT + 8.5)], -0.05, 0.05, GOLD)


def rear_wings():
    """The later wings east of the Arnolfo block, with their courtyards, and the Salone dei Cinquecento."""
    i0 = OUTER_EN.index((-24.77, 30.76)); i1 = OUTER_EN.index((-34.81, -18.78))
    en = OUTER_EN[i0:i1 + 1] + [(-32.73, -8.52)]
    ring = TF(en)
    holes = [TF(COURTS_EN[k]) for k in ("dogana", "well_n", "well_s")]
    YR = 26.0
    cren = TF([(-24.77, 30.76), (-11.55, 30.57)])
    ak.deck("teja", ring, YR, TILE, holes=holes)
    for h in holes:
        court_walls(h, YR, (0.86, 0.83, 0.76), ((1.2, 1.4, 2.6), (7.0, 1.3, 2.4), (13.0, 1.3, 2.6), (19.5, 1.2, 2.0)))
    for a, b, L in ak.sides(ring):
        if math.dist(a, tf(-32.73, -8.52)) < 0.1 or math.dist(b, tf(-32.73, -8.52)) < 0.1:
            continue                                                        # against the old block
        h = L / 2
        x = np.array([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
        front = min(math.dist(x, c) for c in cren) < 7.0 and L > 3 and abs(x[1] - cren[0][1]) < 14 and float(np.dot(np.array(cren[1]) - cren[0], x - cren[0])) > 0 and math.dist(x, cren[1]) < 14 and math.dist(x, cren[0]) < 14
        with ak.side(a, b):
            n = max(1, int(L / 4.6))
            us = [-h + (i + 0.5) * L / n for i in range(n)] if L > 3 else []
            if front:                                                       # the crenellated piece beside the block
                ops = [bif(u, 1.9, y0, y0 + 3.4) for u in us for y0 in (11.3, 20.4)]
                ak.wall("sillares", -h, h, FOUND, YR + 2.0, stone(), 0.0, ops)
                for o in ops:
                    bifora(o[0], 1.9, o[2], o[3])
                for y in (9.4, 18.6):
                    ak.cornice("sillares", -h, h, y - 0.3, 0.4, 0.25, stone(1.08))
                crown(h, YR + 2.0, 1.9, 1.4, 1.2, stone(), 0.0)
                continue
            ops = [ak.op(u, w, y0, y1, 0) for u in us for w, y0, y1 in ((1.3, 2.2, 3.4), (1.6, 6.3, 8.4), (1.8, 11.8, 15.2), (1.2, 18.0, 19.2), (1.3, 21.6, 24.0))]
            ak.wall("sillares", -h, h, FOUND, YR, stone(1.0, REAR), 0.0, ops)
            for o in ops:
                if o[1] in (1.6, 1.8):
                    framed("sillares", o[0], o[1], o[2], o[3], stone(1.0, REAR), stone(1.08, REAR), hood=o[1] == 1.8)
                else:
                    ak.recess("sillares", o, 0.25, stone(1.0, REAR), DARK if o[1] == 1.3 and o[2] < 5 else GLASS, pmat="glass")
                    ak.band("stone", o, 0.18, stone(1.08, REAR), 0.05, foot=True)
            if L > 3:
                for y in (10.2, 16.6):
                    ak.cornice("sillares", -h, h, y - 0.2, 0.36, 0.25, stone(1.06, REAR))
                eaves(h, YR - 0.35, 1.5, L > 8)
                ak.add("teja", [(-h - 1.5, YR - 0.12, 1.5), (h + 1.5, YR - 0.12, 1.5), (h, YR + 1.0, -2.5), (-h, YR + 1.0, -2.5)], TILE, (0, 1, 0))
    # Salone dei Cinquecento: 23 m wide, 54 m long, along the east side of the Arnolfo block, its roof above the rest
    sw, nw, ne, se = TF(BLOCK_EN)
    u = (np.array(ne) - se) / math.dist(ne, se)
    n = np.array([u[1], -u[0]])
    if np.dot(n, np.array(se)) > 0 and np.dot(n, np.array(tf(20, 0)) - se) < 0 or np.dot(n, np.array(tf(20, 0)) - np.array(se)) < 0:
        n = -n
    P = lambda s, d_: tuple(np.array(se) + u * s + n * d_)                  # noqa: E731
    s0, s1 = -4.0, math.dist(ne, se) + 0.3
    box_ = [P(s0, 10.5), P(s0, 33.0), P(s1, 33.0), P(s1, 10.5)]
    for a, b, L in ak.sides(box_):
        with ak.side(a, b):
            h = L / 2
            end = L < 30
            ops = [ak.op(t * h, 2.2, 27.2, 30.6, 1.1) for t in ((-0.55, 0.0, 0.55) if end else np.linspace(-0.85, 0.85, 7))]
            top = (lambda v, h=h: 31.6 + 4.6 * (1 - abs(v) / h)) if end else None
            ak.wall("sillares", -h, h, YR - 1, 31.6, stone(1.0, REAR), 0.0, ops, top=top)
            for o in ops:
                ak.recess("sillares", o, 0.4, stone(1.0, REAR), GLASS, pmat="glass", n=4); ak.band("stone", o, 0.25, stone(1.1, REAR), 0.07)
    a, b = next((a, b) for a, b, L in ak.sides(box_) if L > 30)
    ridge_roof(a, b, 22.5, 31.6, 4.6, 0.8, TILE_D, ends=(False, False))


def bridge_ninna():
    r = TF(BRIDGE_EN)
    for a, b, L in ak.sides(r):
        if L > 6:
            with ak.side(a, b):
                o = [ak.op(t * L, 1.3, 13.2, 16.2, 0) for t in (-0.25, 0.25)]
                ak.wall("plaster", -L / 2, L / 2, 11.5, 18.5, REAR, 0.0, o)
                for k in o:
                    framed("plaster", k[0], k[1], k[2], k[3], REAR, SERENA)
    ak.deck("teja", r, 18.5, TILE)
    ak.mesh("plaster", cap(r, 11.5, REAR, up=False))


# ── Loggia dei Lanzi ─────────────────────────────────────────────────────────
def loggia():
    a, b = TF(LOGGIA_FRONT_EN)
    E = Edge(a, b, toward=tf(-90.0, 30.0))          # front towards the piazza (used to place the statues)
    if np.cross(E.u, E.n) < 0:                      # left to right seen from the piazza
        a, b = b, a
    L, D = math.dist(a, b), 13.0
    pier = 2.4; span = (L - 4 * pier) / 3
    YS, YC, YT = 12.0, 19.6, 22.0
    col = (0.82, 0.76, 0.675); lt = (0.86, 0.805, 0.72)
    with ak.side(a, b), ak.at(0, 0, -D / 2):
        hx, hz = L / 2, D / 2
        ak.bx("sillares", -hx, hx, FOUND, 1.1, -hz, hz, (0.76, 0.73, 0.68), "xXzZY")
        for k in range(4):
            ak.bx("sillares", -hx + 0.4, hx - 0.4, FOUND, 1.1 - 0.27 * (k + 1), hz, hz + 0.42 * (k + 1), (0.78, 0.75, 0.70), "xXZY")
        for k, (pl, h) in enumerate(quads(hx, hz)):
            with pl:
                if k == 2:
                    ak.rect("plaster", -h, h, FOUND, YC + 2, (0.86, 0.83, 0.77)); continue
                if k == 0:
                    ops = [ak.op((i - 1) * (pier + span), span, 1.1, YS + span / 2, span / 2) for i in range(3)]
                else:
                    ops = [ak.op(0.0, D - 2 * pier, 1.1, YS + (D - 2 * pier) / 2, (D - 2 * pier) / 2)]
                ak.wall("sillares", -h, h, 1.1, YC, col, 0.0, ops, n=7)
                with ak.at(180, 0, -pier):
                    ak.wall("sillares", -h + pier, h - pier, 1.1, YC, col, 0.0, [(-o[0],) + o[1:] for o in ops], n=7)
                for o in ops:
                    ak.recess("sillares", o, pier, stone(0.95, col), DARK, pane=False, n=7)
                    ak.band("sillares", o, 0.55, lt, 0.12, n=7); ak.band("sillares", ak.op(o[0], o[1] + 1.1, 1.1, o[3] + 0.55, o[4] + 0.55), 0.18, stone(0.9, col), 0.2, n=7)
                # the piers with their clustered shafts and leafy capitals
                pu = [(i - 1.5) * (pier + span) for i in range(4)] if k == 0 else [-h + pier / 2, h - pier / 2]
                for u in pu:
                    for q in (-0.85, -0.3, 0.3, 0.85):
                        ak.bx("sillares", u + q - 0.17, u + q + 0.17, 2.2, YS - 1.3, 0.0, 0.2, lt, "xXZ")
                    ak.bx("sillares", u - pier / 2 - 0.2, u + pier / 2 + 0.2, 1.1, 2.2, 0.0, 0.32, lt, "xXZY")
                    ak.add("sillares", [(u - pier / 2, YS - 1.3, 0.12), (u + pier / 2, YS - 1.3, 0.12), (u + pier / 2 + 0.35, YS, 0.5), (u - pier / 2 - 0.35, YS, 0.5)], stone(1.08, lt), (0, -0.4, 1))
                    ak.bx("sillares", u - pier / 2 - 0.4, u + pier / 2 + 0.4, YS, YS + 0.3, 0.0, 0.55, lt, "xXZYy")
                    if k == 0:                                             # the Virtues in their blue trefoils
                        ak.disc("plaster", u, 15.6, 1.05, BLUE, 0.06, 12); ak.ring("marmol", u, 15.6, 0.95, 1.2, lt, 0.14, 12)
                        ak.flat("marmol", [(u - 0.4, 14.8), (u + 0.4, 14.8), (u + 0.3, 16.0), (u, 16.45), (u - 0.3, 16.0)], WHITE, 0.16)
                n = int(2 * h / 1.25)                                      # corbels and little arches, cornice, pierced parapet
                g = 2 * h / n
                oo = [ak.op(-h + (i + 0.5) * g, g * 0.62, YC + 0.75, YC + 1.35, g * 0.31) for i in range(n)]
                ak.rect("sillares", -h, h, YC, YC + 1.7, stone(0.86, col), 0.0)
                ak.wall("sillares", -h - 0.55, h + 0.55, YC + 0.75, YC + 1.75, lt, 0.55, oo, n=2)
                for i in range(n + 1):
                    u = -h + i * g
                    ak.bx("sillares", u - 0.19 * g, u + 0.19 * g, YC + 0.1, YC + 0.75, 0.0, 0.5, lt, "xXZy")
                ak.cornice("sillares", -h - 0.55, h + 0.55, YC + 1.75, 0.65, 0.35, lt, 0.55)
                ak.balustrade("sillares", -h - 0.7, h + 0.7, YT + 0.4, 1.3, lt, 0.75, 0.75)
                if k != 2:
                    with ak.at(180, 0, -0.05):
                        pass
        ak.deck("suelo", [(-hx - 0.7, -hz - 0.7), (hx + 0.7, -hz - 0.7), (hx + 0.7, hz + 0.7), (-hx - 0.7, hz + 0.7)], YT + 0.35, (0.74, 0.71, 0.66))
        ak.rect("plaster", -hx + 0.1, hx - 0.1, 1.1, YC, (0.90, 0.88, 0.83), -hz + 0.6)               # the back wall inside
        for i in range(3):                                                 # the ribbed vaults
            u0 = (i - 1.5) * (pier + span) + pier / 2 - 0.6; u1 = u0 + span + 1.2
            c0 = ((u0 + u1) / 2, 0.0)
            zz = (-hz + 0.6, hz - pier + 0.6)
            Q = [(u0, zz[0]), (u1, zz[0]), (u1, zz[1]), (u0, zz[1])]
            cy, cx, cz = YC - 0.5, (u0 + u1) / 2, sum(zz) / 2
            for j in range(4):
                p, r = Q[j], Q[(j + 1) % 4]
                m = ((p[0] + r[0]) / 2, (p[1] + r[1]) / 2)
                for s_ in (p, r):
                    ak.add("plaster", [(s_[0], YS, s_[1]), (m[0], YC - 0.7, m[1]), (cx, cy, cz)], (0.88, 0.85, 0.79), (0, -1, 0))
        for q in (-1, 1):                                                  # the Medici lions on the steps
            with ak.at(0, q * (span / 2 + 0.7), hz + 0.7):
                ak.bx("marmol", -0.6, 0.6, 0.3, 2.3, -1.1, 0.7, (0.84, 0.82, 0.78), "xXzZY")
                ak.mesh("marmol", merge([sphere(0.6, MARBLE, 8, 5).S(0.62, 0.62, 1.4).T(0, 2.85, -0.2), sphere(0.42, MARBLE, 8, 5).T(0, 3.35, 0.65)]))
                for x in (-0.25, 0.25):
                    ak.bx("marmol", x - 0.12, x + 0.12, 2.3, 2.9, 0.3, 0.55, MARBLE, "xXzZ")
    return E


def statues(E_loggia, W):
    parts = []
    f2 = math.atan2(-E_loggia.u[1], E_loggia.u[0])
    loggia_art = [(-104.1, 3.6, MARBLE, 4.0), (-99.7, 8.2, MARBLE, 4.1), (-92.7, -2.7, MARBLE, 3.5), (-76.6, -7.0, MARBLE, 3.6),
                  (-77.0, -1.3, BRONZE, 3.2), (-77.9, -11.6, MARBLE, 2.8), (-82.9, -9.9, MARBLE, 2.8), (-101.7, -2.3, MARBLE, 2.8),
                  (-105.9, -0.6, MARBLE, 2.8), (-96.2, -4.8, MARBLE, 2.8), (-91.7, -6.6, MARBLE, 2.8)]
    for e, n, c, h in loggia_art:
        x, z = tf(e, n)
        parts.append(B(-0.6, 0.6, 1.1, 3.0, -0.6, 0.6, (0.80, 0.78, 0.72)).R(0, f2, 0).T(x, 0, z))
        parts.append(figure(x, z, 3.0, h, c, ang=f2, arm=0.5))
    rot = math.atan2(-W.u[1], W.u[0])
    for e, n, c, h, ped in ((-62.6, 8.1, MARBLE, 5.2, 2.0), (-64.6, -2.3, MARBLE, 5.0, 2.0), (-59.0, 26.7, BRONZE, 2.4, 2.2),
                            (-58.6, 29.3, BRONZE, 1.3, 1.9)):
        x, z = tf(e, n)
        parts.append(B(-0.9, 0.9, FOUND, ped, -0.9, 0.9, MARBLE).R(0, rot, 0).T(x, 0, z))
        parts.append(figure(x, z, ped, h, c, ang=rot, arm=0.4))
    # Neptune fountain
    fr = TF(FOUNTAIN_EN)
    parts.append(extrude(fr, FOUND, 1.0, (0.86, 0.84, 0.80), holes=[offset(fr, -0.45)]))
    parts.append(cap(offset(fr, -0.45), 0.75, WATER))
    cx = float(np.mean([p[0] for p in fr])); cz = float(np.mean([p[1] for p in fr]))
    parts.append(lathe([(1.5, 0), (1.5, 1.6), (1.1, 1.8), (1.0, 3.0), (1.6, 3.6), (1.6, 4.0), (0.0, 4.0)], MARBLE, 12).T(cx, 0.75, cz))
    parts.append(figure(cx, cz, 4.75, 5.6, MARBLE, ang=rot, arm=0.2))
    for p in fr[::2]:
        x, z = p[0] * 0.85 + cx * 0.15, p[1] * 0.85 + cz * 0.15
        parts.append(figure(x, z, 1.0, 2.1, BRONZE, ang=rng.uniform(0, 6)))
    fence = TF(FENCE_EN)
    for i in range(len(fence) - 1):
        e = Edge(fence[i], fence[i + 1])
        parts.append(e.box(0, e.L, FOUND, 0.5, -0.2, 0.2, (0.70, 0.67, 0.62)))
    # Cosimo I on horseback (Giambologna), riding towards the palace
    x, z = tf(-51.1, 66.8)
    toward = np.array(tf(-51.1, 40.0)) - np.array([x, z])
    ang = math.atan2(-toward[1], toward[0])
    parts.append(B(-2.3, 2.3, FOUND, 4.6, -1.2, 1.2, MARBLE).R(0, ang, 0).T(x, 0, z))
    parts.append(B(-2.6, 2.6, 0.0, 0.6, -1.5, 1.5, MARBLE).R(0, ang, 0).T(x, 0, z))
    parts.append(B(-2.5, 2.5, 4.2, 4.6, -1.4, 1.4, MARBLE).R(0, ang, 0).T(x, 0, z))
    parts.append(horse_rider(x, z, 4.6, BRONZE, ang))
    return parts


# ── Uffizi ───────────────────────────────────────────────────────────────────
YU_E, YU_R = 24.0, 4.0
FOUND_U = -15.0          # the Uffizi walls go deep: the coarse terrain falls towards the Arno under the river wing


def uffizi_inner(a, b, L):
    """The Vasari façade on the Piazzale: a real portico on Doric columns, mezzanine, piano nobile, glazed gallery."""
    G, GL = stone(1.0, SERENA), stone(1.07, SERENA)
    with ak.side(a, b):
        h = L / 2
        n = max(1, int(round(L / 3.4))); g = L / n
        ak.rect("plaster", -h, h, 0.0, 8.2, (0.80, 0.77, 0.71), -5.5)
        ak.add("plaster", [(-h, 8.0, -5.5), (h, 8.0, -5.5), (h, 8.0, 0), (-h, 8.0, 0)], (0.84, 0.82, 0.77), (0, -1, 0))
        ak.up("suelo", [(-h, 0.05, -5.5), (h, 0.05, -5.5), (h, 0.05, 0.3), (-h, 0.05, 0.3)], (0.70, 0.69, 0.66))
        for i in range(n + 1):
            u = -h + i * g
            if i % 3 == 0:
                ak.bx("stone", u - 0.65, u + 0.65, 0, 7.5, -0.9, 0.25, G, "xXzZ")
                ak.rect("plaster", u - 0.33, u + 0.33, 1.6, 4.2, (0.58, 0.58, 0.56), 0.27)              # the niches
            else:
                ak.lat("stone", [(0.52, 0.0), (0.44, 0.5), (0.37, 6.9), (0.58, 7.2)], G, 8, u, -0.35)
                ak.bx("stone", u - 0.6, u + 0.6, 7.2, 7.5, -0.95, 0.25, GL, "xXZy")
        for i in range(n):
            ak.rect("madera", -h + (i + 0.5) * g - 0.8, -h + (i + 0.5) * g + 0.8, 0.05, 3.6, (0.30, 0.26, 0.22), -5.44)
        ak.rect("stone", -h, h, 7.5, 8.9, G, 0.1)
        ak.cornice("stone", -h, h, 8.7, 0.6, 0.55, GL, 0.1)
        ops = []
        for i in range(n):
            u = -h + (i + 0.5) * g
            ops += [ak.op(u, 1.0, 9.8, 11.2, 0), ak.op(u, 1.35, 13.0, 16.6, 0)]
        ak.wall("plaster", -h, h, 9.3, 19.0, PLASTER, 0.0, ops)
        for i, o in enumerate(ops):
            ak.recess("stone", o, 0.3, G, GLASS, pmat="glass"); ak.band("stone", o, 0.26, G, 0.1, foot=True)
            if i % 2:
                u = o[0]
                ak.bx("stone", u - 1.1, u + 1.1, 12.5, 12.75, 0, 0.45, GL, "xXZYy")
                if (i // 2) % 3 == 1:
                    ak.flat("stone", ak.shape(ak.op(u, 2.2, 17.05, 17.75, 0.7)), GL, 0.32); ak.bx("stone", u - 1.15, u + 1.15, 16.9, 17.1, 0, 0.36, GL, "xXZYy")
                else:
                    ak.slab("stone", [(u - 1.15, 16.95), (u + 1.15, 16.95), (u, 17.85)], 0.0, 0.32, GL, back=False)
        for y in (11.9, 18.5):
            ak.cornice("stone", -h, h, y, 0.5, 0.35, GL)
        ak.rect("glass", -h, h, 19.0, 23.2, GLASS, -0.35)
        for i in range(2 * n + 1):
            u = -h + i * g / 2
            r = 0.34 if i % 2 == 0 else 0.13
            ak.bx("stone", u - r, u + r, 19.0, 23.2, -0.35, 0.1 if i % 2 == 0 else -0.12, G, "xXZ")
        ak.bx("stone", -h, h, 21.2, 21.4, -0.35, -0.12, G, "ZYy")
        ak.rect("stone", -h, h, 23.2, 23.6, G, 0.1); ak.cornice("stone", -h, h, 23.4, 0.6, 0.9, GL, 0.1)


def uffizi_outer(a, b, L, river):
    """The plain outer walls, and the river front with the Serliana."""
    G, GL = stone(1.0, SERENA), stone(1.07, SERENA)
    with ak.side(a, b):
        h = L / 2
        ak.rect("plaster", -h, h, FOUND_U, YU_E, PLASTER)
        if L < 3:
            return
        sc = river
        n = int(L / 4.2)
        for i in range(n):
            u = -h + (i + 0.5) * L / n
            if sc is not None and abs(u - sc) < 9.6:
                continue
            for y0, y1 in ((3.0, 5.4), (9.5, 11.9), (14.0, 16.8), (20.0, 22.0)):
                ak.rect("stone", u - 0.86, u + 0.86, y0 - 0.24, y1 + 0.24, G, 0.06); ak.rect("glass", u - 0.6, u + 0.6, y0, y1, GLASS, 0.1)
                if y0 == 14.0:
                    ak.bx("stone", u - 1.05, u + 1.05, y1 + 0.3, y1 + 0.55, 0, 0.35, GL, "xXZYy")
        ak.cornice("stone", -h, h, 18.4, 0.5, 0.3, GL); ak.cornice("stone", -h, h, YU_E - 0.7, 0.7, 0.9, GL)
        if sc is None:
            return
        o = ak.op(sc, 6.0, 0.0, 10.6, 3.0)                                 # the Serliana and the loggia over it
        ak.flat("plaster", ak.shape(o, 0, 6), SHADE, 0.05); ak.band("stone", o, 0.6, G, 0.2, n=6)
        for k in (-1, 1):
            ak.rect("plaster", sc + k * 5.6 - 1.8, sc + k * 5.6 + 1.8, 0.0, 7.4, SHADE, 0.05)
            for cc in (3.4, 7.6):
                ak.lat("stone", [(0.5, 0.0), (0.42, 6.9), (0.62, 7.3)], G, 8, sc + k * cc, 0.55)
            ak.bx("stone", min(sc + k * 2.9, sc + k * 8.1), max(sc + k * 2.9, sc + k * 8.1), 7.3, 8.1, 0, 1.1, G, "xXZYy")
        ak.cornice("stone", sc - 8.6, sc + 8.6, 11.3, 0.6, 0.6, GL)
        for k in (-1, 0, 1):
            w = ak.op(sc + k * 4.6, 1.9, 12.9, 17.2, 0.95)
            ak.flat("glass", ak.shape(w), GLASS, 0.07); ak.band("stone", w, 0.35, G, 0.16, foot=True)
        ak.rect("glass", sc - 8.5, sc + 8.5, 19.2, 23.0, GLASS, 0.06)
        for k in range(-3, 4):
            ak.bx("stone", sc + k * 2.6 - 0.3, sc + k * 2.6 + 0.3, 19.0, 23.2, 0, 0.3, G, "xXZ")


def uffizi():
    ring = TF(UFFIZI_EN)
    ak.deck("teja", ring, YU_E - 0.05, TILE)
    ak.deck("suelo", TF(UFFIZI_EN[18:25]), 0.03, (0.72, 0.71, 0.68))           # the paved Piazzale
    ins = [tf(*UFFIZI_EN[i]) for i in range(18, 25)]
    is_in = lambda p: any(math.dist(p, q) < 0.05 for q in ins)                 # noqa: E731
    rw, re_ = tf(*UFFIZI_EN[1]), tf(*UFFIZI_EN[4])
    cpt = (np.array(tf(*UFFIZI_EN[22])) + tf(*UFFIZI_EN[20])) / 2
    for a, b, L in ak.sides(ring):
        if is_in(a) and is_in(b) and L > 3:
            uffizi_inner(a, b, L)
        else:
            d = (np.array(b) - a) / L
            on = [abs(np.cross(np.array(re_) - rw, np.array(p) - rw)) / math.dist(rw, re_) < 1.2 for p in (a, b)]
            t = float(np.dot(cpt - a, d)) - L / 2
            uffizi_outer(a, b, L, t if all(on) and abs(t) < L / 2 else None)
    k = lambda i: tf(*UFFIZI_EN[i])                                            # noqa: E731
    out = lambda a, b, m: (a, b) if (b[0] - a[0]) * (m[1] - a[1]) - (b[1] - a[1]) * (m[0] - a[0]) > 0 else (b, a)     # noqa: E731
    mid = tf(-95.0, -80.0)
    far = tuple(2 * np.array(mid) - 0)                                         # noqa: F841
    for i, j, w in ((18, 20, 17.0), (24, 22, 16.0)):
        ridge_roof(*out(k(i), k(j), mid), w, YU_E, YU_R, 1.0)
    u = (np.array(re_) - rw) / math.dist(rw, re_)
    nn = np.array([u[1], -u[0]])
    depth = abs(float(np.dot(np.array(k(22)) - rw, nn)))
    away = np.array(rw) + nn * (50 if np.dot(nn, np.array(mid) - rw) < 0 else -50)
    ridge_roof(*out(rw, re_, tuple(away)), depth, YU_E, YU_R * 0.9, 1.0)
    # the Tribuna: octagonal lantern roof on the east wing
    tr = TF(TRIBUNA_EN); tc = np.mean(np.array(tr), axis=0)
    r = float(np.mean([math.dist(p, tc) for p in tr])) * math.cos(math.pi / 8)
    ang = math.degrees(math.atan2(tr[0][0] - tc[0], tr[0][1] - tc[1])) + 22.5
    with ak.at(ang, float(tc[0]), float(tc[1])):
        ak.prism("plaster", r, r, YU_E - 1, YU_E + 4.5, PLASTER, 8, caps="")
        ak.prism("teja", r + 0.6, 1.4, YU_E + 4.4, YU_E + 7.4, TILE_D, 8, caps="")
        ak.prism("plaster", 1.3, 1.3, YU_E + 7.2, YU_E + 8.8, WHITE, 8); ak.prism("teja", 1.6, 0.0, YU_E + 8.8, YU_E + 9.9, TILE_D, 8)
        for i in range(8):
            with ak.at(45 * i + 22.5, 0, 0):
                ak.rect("glass", -0.9, 0.9, YU_E + 1.6, YU_E + 3.6, GLASS, r + 0.05)


def footprint():
    """What Offlined clears: the palace, the piazza with its fountain and statues, the Loggia and the Uffizi."""
    en = ([(-112.0, 14.0), (-114.0, 72.0), (-40.0, 74.0), (-28.0, 33.5)]
          + OUTER_EN[2:13]
          + [(-34.42, -27.82), (-39.16, -38.36), (-29.56, -42.08), (-35.35, -57.39), (-38.22, -56.13), (-41.81, -65.86),
             (-58.72, -115.25), (-59.78, -124.52), (-69.56, -143.59), (-84.17, -171.4), (-103.98, -164.95),
             (-115.46, -161.22), (-134.54, -154.97), (-131.95, -147.45), (-160.0, -130.0), (-154.0, -110.0),
             (-143.0, -117.0), (-133.3, -89.6), (-122.0, -86.0), (-114.0, -68.0), (-108.0, -50.0), (-96.3, -47.8),
             (-109.5, -33.5), (-102.3, -21.9), (-90.7, -28.3), (-88.4, -18.9), (-86.0, -11.0), (-112.0, -1.0)])
    return [[round(x, 1), round(z, 1)] for x, z in TF(en)]


def main():
    W = palazzo_block()
    tower(W)
    rear_wings()
    bridge_ninna()
    E = loggia()
    a, b, L = W
    emit(statues(E, Edge(a, b, toward=(0, 200))))
    uffizi()
    ak.save("Q271928", footprint(), vary=0.10, freq=0.08)


if __name__ == "__main__":
    main()
