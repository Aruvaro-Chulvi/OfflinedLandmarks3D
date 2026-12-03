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

rng = np.random.default_rng(1299)

# ── Colours ──────────────────────────────────────────────────────────────────
PFORTE = np.array((0.67, 0.54, 0.38))      # pietra forte, the brown-ochre stone of the palace
PFORTE_D = (0.55, 0.44, 0.31)
REAR = (0.76, 0.66, 0.50)                  # the later wings (stone and ochre plaster)
SERENA = (0.53, 0.54, 0.52)                # pietra serena, the grey stone of the Uffizi
PLASTER = (0.88, 0.85, 0.76)
TILE = (0.70, 0.40, 0.28)
TILE_D = (0.62, 0.34, 0.24)
DARK = (0.12, 0.11, 0.10)                  # openings
SHADE = (0.30, 0.27, 0.23)                 # deep porticoes
GLASS = (0.20, 0.23, 0.25)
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
         B(1.4, 2.3, 2.85, 3.3, -0.2, 0.2, c).R(0, 0, -0.5).T(0.3, 0.9, 0)]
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


# ── Palazzo Vecchio: the Arnolfo block ──────────────────────────────────────
Y_GAL0, Y_GAL1, Y_GAL2, Y_MER = 29.0, 33.0, 41.0, 44.0
GOUT = 1.6                                   # how far the gallery stands out


def corbel_gallery(e, s0, s1, y0, y1, out, step, cw, c, arms=False):
    """Stone corbels with round arches between them carrying a projecting gallery."""
    parts = []
    n = max(2, int(round((s1 - s0) / step)))
    st = (s1 - s0) / n
    for i in range(n + 1):
        s = s0 + i * st
        hh = y1 - y0
        for k in range(3):                    # stepped corbel, deeper upwards
            parts.append(e.box(s - cw / 2, s + cw / 2, y0 + hh * k / 3, y0 + hh * (k + 1) / 3, -0.2, out * (k + 1) / 3, stone(1.04)))
    ra = (st - cw) / 2
    ys = y1 - ra - 0.15
    for i in range(n):
        sa, sb = s0 + i * st + cw / 2, s0 + (i + 1) * st - cw / 2
        sc = (sa + sb) / 2
        pts = [(sa, y1), (sa, ys)] + [(sc + ra * math.cos(t), ys + ra * math.sin(t)) for t in np.linspace(math.pi, 0, 7)][1:-1] + [(sb, ys), (sb, y1)]
        parts.append(e.prism(pts, out - 0.45, out, c))
        if arms:                              # the painted coats of arms between the corbels
            cols = [(WHITE, RED), (WHITE, RED), (RED, WHITE), (WHITE, (0.1, 0.1, 0.1)), (RED, GOLD), (BLUE, GOLD), (WHITE, RED), (BLUE, GOLD), (RED, WHITE)]
            bg, fg = cols[i % len(cols)]
            parts.append(e.quad(sc, (sb - sa) * 0.62, y0 + 0.35, y0 + 2.2, 0.03, bg))
            parts.append(e.quad(sc, (sb - sa) * 0.26, y0 + 0.8, y0 + 1.75, 0.05, fg))
    return parts


def merlons(e, s0, s1, y0, h, d0, d1, w, gap, c, swallow=False):
    parts = []
    n = max(1, int((s1 - s0 + gap) / (w + gap)))
    tot = n * w + (n - 1) * gap
    s = s0 + (s1 - s0 - tot) / 2
    for i in range(n):
        if swallow:
            pts = [(s, y0), (s + w, y0), (s + w + 0.1, y0 + h), (s + w / 2, y0 + h - 0.6), (s - 0.1, y0 + h)]
            parts.append(e.prism(pts, d0, d1, c))
        else:
            parts.append(e.box(s, s + w, y0, y0 + h, d0, d1, c))
        s += w + gap
    return parts


def palazzo_block():
    ring = TF(BLOCK_EN)
    court = TF(COURTS_EN["michelozzo"])
    parts = [extrude(ring, FOUND, Y_GAL2, stone(), holes=[court], top=False),
             cap(ring, Y_GAL2 - 0.6, TILE, holes=[court])]
    parts.append(cap(court, 0.0, (0.62, 0.60, 0.56)))
    edges = ring_edges(ring)
    for e in edges:
        L = e.L
        # rusticated courses and the string courses
        for y in np.arange(1.1, Y_GAL0, 1.15):
            parts.append(e.quad(L / 2, L, y, y + 0.07, 0.02, PFORTE_D))
        for y in (9.4, 22.5):
            parts.append(e.box(0, L, y - 0.3, y, -0.2, 0.25, stone(1.06)))
        # the gallery
        parts += corbel_gallery(e, 0.3, L - 0.3, Y_GAL0, Y_GAL1, GOUT, 1.9, 0.72, stone(1.02), arms=True)
        parts.append(e.box(-GOUT, L + GOUT, Y_GAL1, Y_GAL2, -0.4, GOUT, stone()))
        for y in np.arange(Y_GAL1 + 0.9, Y_GAL2, 1.15):
            parts.append(e.quad(L / 2, L + 2 * GOUT, y, y + 0.07, GOUT + 0.02, PFORTE_D))
        parts.append(e.box(-GOUT - 0.15, L + GOUT + 0.15, Y_GAL1 + 1.0, Y_GAL1 + 1.35, GOUT - 0.1, GOUT + 0.15, stone(1.06)))
        nw = int(L / 2.6)
        for i in range(nw):
            sc = (i + 0.5) * L / nw
            parts.append(e.arch_win(sc, 0.85, 36.2, 38.4, GOUT + 0.04, DARK))
        parts.append(e.box(-GOUT, L + GOUT, Y_GAL2, Y_GAL2 + 0.35, GOUT - 0.6, GOUT, stone(1.05)))
        parts += merlons(e, -GOUT, L + GOUT, Y_GAL2 + 0.35, Y_MER - Y_GAL2 - 0.35, GOUT - 0.6, GOUT, 1.45, 1.25, stone(1.0))
    return parts, edges


def block_windows(edges):
    """Gothic two-light windows on the two upper floors, small grated windows below, the doors."""
    parts = []
    north = np.array(tf(0.0, 1.0)) - np.array(tf(0.0, 0.0))
    W = max(edges, key=lambda e: e.n[1])
    N = max(edges, key=lambda e: float(np.dot(e.n, north)))
    S = min(edges, key=lambda e: float(np.dot(e.n, north)))
    for e, cols in ((W, 7), (N, 5), (S, 4)):
        if e is None:
            continue
        L = e.L
        for i in range(cols):
            sc = (i + 0.5) * L / cols
            for y0, y1 in ((11.3, 14.9), (22.9, 26.4)):
                parts.append(e.arch_win(sc, 2.5, y0 - 0.2, y1 + 0.35, 0.02, stone(1.12)))      # the pale arch frame
                parts.append(e.arch_win(sc, 2.0, y0, y1, 0.05, GLASS))
                parts.append(e.quad(sc, 0.18, y0, y1 - 0.5, 0.08, WHITE))                     # the mullion
                parts.append(e.box(sc - 1.3, sc + 1.3, y0 - 0.35, y0 - 0.05, 0, 0.3, stone(1.08)))
            parts.append(e.quad(sc, 0.75, 3.3, 5.0, 0.04, DARK))
    if W is not None:
        # the door: on the façade between the David and the Hercules
        sd = float(np.dot(np.array(tf(-61.0, 2.8)) - W.a, W.u))
        parts.append(e_door(W, sd))
        # arengario: the raised terrace along the façade with its steps
        parts.append(W.box(-0.5, W.L + 0.5, FOUND, 0.75, 0, 4.2, (0.62, 0.58, 0.52)))
        for k in range(3):
            parts.append(W.box(-0.5, W.L + 0.5, FOUND, 0.25 * k, 4.2, 4.2 + 0.4 * (3 - k), (0.66, 0.62, 0.56)))
    if N is not None:
        parts.append(N.arch_win(N.L * 0.55, 2.6, 0.0, 5.2, 0.05, DARK))                 # Porta di Tramontana
    return parts, W


def e_door(e, sd):
    out = [e.arch_win(sd, 3.6, 0.75, 6.6, 0.03, stone(1.1)), e.arch_win(sd, 2.9, 0.75, 6.0, 0.06, (0.30, 0.22, 0.14))]
    # the marble frontispiece with the monogram of Christ over the door
    out.append(e.box(sd - 2.6, sd + 2.6, 7.0, 7.4, 0, 0.45, MARBLE))
    out.append(e.prism([(sd - 2.5, 7.4), (sd + 2.5, 7.4), (sd, 9.6)], 0.0, 0.35, MARBLE))
    out.append(e.poly([(sd - 1.9, 7.6), (sd + 1.9, 7.6), (sd, 9.1)], 0.38, BLUE))
    return merge(out)


def tower(W):
    """The Torre di Arnolfo on the west façade, its front standing out on the gallery."""
    parts = []
    a, b = (np.array(p) for p in TF(TOWER_EN))
    ts0, ts1 = sorted((float(np.dot(a - W.a, W.u)), float(np.dot(b - W.a, W.u))))
    tw = ts1 - ts0
    f, bk = GOUT - 0.2, -7.0                          # front and back of the shaft (d)
    Y0, YG, YW, YM = Y_GAL2 - 2, 63.3, 69.7, 76.0
    parts.append(W.box(ts0, ts1, Y0, YG, bk, f, stone(0.98)))
    for y in np.arange(Y0 + 0.6, YG, 1.15):
        parts.append(W.quad((ts0 + ts1) / 2, tw, y, y + 0.07, f + 0.02, PFORTE_D))
    # the clock and a few slit windows on the front
    sc = (ts0 + ts1) / 2
    cl = cyl(2.6, 2.6, 0.12, WHITE, 24).R(math.pi / 2, 0, 0)
    ring = tube([(2.7 * math.cos(t), 2.7 * math.sin(t), 0) for t in np.linspace(0, 2 * math.pi, 25)], 0.12, (0.35, 0.30, 0.22), 5)
    hand = B(-0.06, 0.06, 0, 2.1, -0.05, 0.05, (0.1, 0.1, 0.1)).R(0, 0, -0.9)
    rot = math.atan2(-W.u[1], W.u[0])
    for m in (cl, ring, hand):
        m.R(0, rot, 0)
        x, z = W.xz(sc, f + 0.12)
        parts.append(m.T(x, 45.6, z))
    for y in (52.0, 58.0):
        parts.append(W.quad(sc, 0.5, y, y + 1.4, f + 0.03, DARK))
    # the four sides of the tower top: an Edge ring round the shaft
    corners = [W.xz(ts0, f), W.xz(ts1, f), W.xz(ts1, bk), W.xz(ts0, bk)]
    for e in ring_edges(corners):
        L = e.L
        parts += corbel_gallery(e, 0.2, L - 0.2, YG, YW, 1.2, 1.75, 0.55, stone(1.03))
        parts.append(e.box(-1.2, L + 1.2, YW, YM, -0.3, 1.2, stone()))
        for y in np.arange(YW + 0.8, YM, 1.15):
            parts.append(e.quad(L / 2, L + 2.4, y, y + 0.07, 1.22, PFORTE_D))
        for i in range(3 if L > 9 else 2):
            parts.append(e.arch_win(L * (i + 1) / (4 if L > 9 else 3), 0.7, 72.2, 74.3, 1.24, DARK))
        parts.append(e.box(-1.2, L + 1.2, YM, YM + 0.3, 0.55, 1.2, stone(1.05)))
        parts += merlons(e, -1.2, L + 1.2, YM + 0.3, 2.1, 0.55, 1.2, 1.0, 0.95, stone(), swallow=True)
    # the belfry: four columns, arches, a machicolated, crenellated crown
    bs0, bs1 = sc - 3.7, sc + 3.7
    dm = (f + bk) / 2
    bd0, bd1 = dm - 2.6, dm + 2.6
    parts.append(W.box(ts0 - 1.0, ts1 + 1.0, YM - 0.4, YM, bk - 1.0, f + 1.0, stone(0.95)))       # floor of the gallery
    for s in (bs0 + 0.6, bs1 - 0.6):
        for d in (bd0 + 0.6, bd1 - 0.6):
            x, z = W.xz(s, d)
            parts.append(cyl(0.6, 0.55, 5.6, stone(1.05), 10).T(x, YM, z))
            parts.append(B(-0.75, 0.75, 0, 0.5, -0.75, 0.75, stone(1.1)).T(x, YM + 5.6, z))
    bel = [W.xz(bs0, bd1), W.xz(bs1, bd1), W.xz(bs1, bd0), W.xz(bs0, bd0)]
    YB = YM + 6.1
    for e in ring_edges(bel):
        L = e.L
        ra = (L - 2.4) / 2
        pts = [(0, YB + 2.6), (0, YB - 0.1)] + [(L / 2 + ra * math.cos(t), YB - 0.1 + ra * 0.55 * math.sin(t)) for t in np.linspace(math.pi, 0, 9)][1:-1] + [(L, YB - 0.1), (L, YB + 2.6)]
        parts.append(e.prism(pts, -0.6, 0.0, stone()))
        parts += corbel_gallery(e, 0.0, L, YB + 2.6, YB + 3.6, 0.6, 1.2, 0.4, stone(1.03))
        parts.append(e.box(-0.6, L + 0.6, YB + 3.6, YB + 4.4, -0.2, 0.6, stone()))
        parts += merlons(e, -0.6, L + 0.6, YB + 4.4, 1.9, 0.15, 0.6, 0.8, 0.7, stone(), swallow=True)
    xb, zb = W.xz(sc, dm)
    parts.append(B(-3.4, 3.4, YB + 3.4, YB + 3.8, -2.3, 2.3, stone(0.9)).R(0, rot, 0).T(xb, 0, zb))
    parts.append(lathe([(0.9, 0), (1.0, 0.6), (0.8, 1.0), (0.0, 1.1)], (0.25, 0.20, 0.12), 10).T(xb, YM + 3.2, zb))   # a bell
    # the cupola, the gilded ball and the Marzocco vane
    YT = YB + 3.8
    parts.append(lathe([(1.6, 0), (1.6, 0.9), (1.3, 1.6), (0.8, 2.2), (0.2, 2.6), (0.0, 2.65)], stone(0.95), 12).T(xb, YT, zb))
    parts.append(sphere(0.45, GOLD, 10, 6).T(xb, YT + 3.05, zb))
    parts.append(cyl(0.07, 0.07, 5.0, (0.15, 0.13, 0.1), 6).T(xb, YT + 3.0, zb))
    lion = merge([sphere(0.5, GOLD, 8, 5).S(1.3, 0.8, 0.5).T(0, 0.6, 0), sphere(0.32, GOLD, 8, 5).T(0.55, 1.15, 0),
                  B(-0.05, 0.05, 0.0, 1.6, -0.03, 0.03, GOLD).T(0.2, 0.9, 0)])
    parts.append(lion.R(0, rot, 0).T(xb, YT + 5.9, zb))
    return parts


def rear_wings():
    """The later wings east of the Arnolfo block, with their courtyards, and the Salone dei Cinquecento."""
    parts = []
    out = OUTER_EN
    i0 = out.index((-24.77, 30.76)); i1 = out.index((-34.81, -18.78))
    ring = TF(out[i0:i1 + 1] + [(-32.73, -8.52)])
    holes = [TF(COURTS_EN[k]) for k in ("dogana", "well_n", "well_s")]
    YR = 26.0
    parts.append(extrude(ring, FOUND, YR, REAR, holes=holes, top=False))
    parts.append(cap(ring, YR, TILE, holes=holes))
    for h in holes:
        parts.append(cap(h, 0.0, (0.62, 0.60, 0.56)))
    for e in ring_edges(ring):
        if e.L < 6:
            continue
        parts.append(e.box(-0.3, e.L + 0.3, YR - 0.6, YR, -0.2, 0.7, stone(1.0, REAR)))        # eaves cornice
        n = int(e.L / 4.2)
        for i in range(n):
            sc = (i + 0.5) * e.L / n
            for y0 in (4.5, 11.0, 17.0, 21.8):
                parts.append(e.quad(sc, 1.3, y0, y0 + (2.6 if y0 < 20 else 1.6), 0.04, (0.28, 0.24, 0.20)))
    # Salone dei Cinquecento: 23 m wide, 54 m long, along the east side of the Arnolfo block, its roof above the rest
    sw, nw, ne, se = TF(BLOCK_EN)
    Eb = Edge(se, ne, away=(0.0, 0.0))             # the east wall of the block, south → north, facing east
    s0, s1 = -4.0, Eb.L + 0.5
    parts.append(Eb.box(s0, s1, YR - 1, 31.0, 10.5, 33.0, stone(1.0, REAR)))
    parts.append(Eb.box(s0 - 0.4, s1 + 0.4, 30.4, 31.0, 10.1, 33.4, stone(1.05, REAR)))
    parts += gable(Eb, s0 - 0.4, s1 + 0.4, 33.0, 22.5, 31.0, 4.6, TILE_D)
    return parts


def bridge_ninna():
    r = TF(BRIDGE_EN)
    return [extrude(r, 11.5, 18.5, REAR), cap(r, 18.5, TILE)]


# ── Loggia dei Lanzi ─────────────────────────────────────────────────────────
def loggia():
    a, b = TF(LOGGIA_FRONT_EN)
    E = Edge(a, b, toward=tf(-90.0, 30.0))          # front towards the piazza
    L, D = E.L, 13.0
    parts = []
    pier, span = 2.4, (L - 4 * 2.4) / 3
    r = span / 2
    YS, YC, YT = 12.5, 19.5, 22.3
    col = (0.66, 0.55, 0.41)
    parts.append(E.box(0, L, FOUND, 1.1, -D, 0, (0.64, 0.60, 0.54)))                       # raised floor
    for k in range(4):
        parts.append(E.box(0.4, L - 0.4, FOUND, 1.1 - 0.27 * (k + 1), 0, 0.42 * (k + 1), (0.66, 0.62, 0.56)))
    piers_s = [i * (pier + span) for i in range(4)]
    for s in piers_s:
        parts.append(E.box(s, s + pier, 1.1, YS, -2.4, 0, stone(1.0, col)))
        parts.append(E.box(s - 0.15, s + pier + 0.15, YS - 1.2, YS - 0.4, -2.55, 0.15, stone(1.08, col)))   # capitals
        parts.append(E.box(s, s + pier, 1.1, YS, -D, -D + 2.4, stone(1.0, col)))              # back piers
    # front arcade wall with the three arches
    pts = [(0, YC), (0, YS)]
    for i in range(3):
        sa = piers_s[i] + pier; sc = sa + r
        pts += [(sa, YS)] + [(sc + r * math.cos(t), YS + r * math.sin(t)) for t in np.linspace(math.pi, 0, 13)][1:-1] + [(sa + span, YS)]
    pts += [(L, YS), (L, YC)]
    parts.append(E.prism(pts, -2.4, 0.0, stone(1.0, col)))
    # the side arches (one on each short side)
    for s_side in (0.0, L):
        Es = Edge(E.xz(s_side, 0), E.xz(s_side, -D), away=E.xz(L / 2 if s_side == 0 else -L / 2, -D / 2))
        Es.n = -E.u if s_side == 0 else E.u
        sp = D - 2 * pier; rr = sp / 2
        p2 = [(0, YC), (0, YS)] + [(pier + rr + rr * math.cos(t), YS + rr * math.sin(t)) for t in np.linspace(math.pi, 0, 11)] + [(D, YS), (D, YC)]
        parts.append(Es.prism(p2, -2.4, 0.0, stone(1.0, col)))
    parts.append(E.box(0, L, 0, YC, -D, -D + 0.8, (0.88, 0.86, 0.80)))                     # back wall
    parts.append(E.box(0, L, 1.1, 2.0, -D + 0.8, -D + 1.6, (0.55, 0.50, 0.44)))           # bench
    parts.append(E.box(0.2, L - 0.2, YC - 1.0, YC - 0.9, -D + 0.5, -0.3, (0.85, 0.82, 0.74)))   # vault soffit
    parts.append(E.box(0, L, YC - 0.9, YC, -D, 0, stone(0.95, col)))
    # corbel arcade, cornice, parapet with quatrefoils (the Uffizi roof terrace)
    for i in range(int(L / 1.3)):
        s = (i + 0.5) * L / int(L / 1.3)
        parts.append(E.box(s - 0.2, s + 0.2, YC, YC + 1.5, 0, 0.5, stone(1.06, col)))
    parts.append(E.box(-0.3, L + 0.3, YC, YC + 1.7, -D - 0.3, 0.2, stone(1.0, col)))
    parts.append(E.box(-0.6, L + 0.6, YC + 1.7, YT, -D - 0.6, 0.7, stone(1.08, col)))
    parts.append(E.box(-0.4, L + 0.4, YT, YT + 1.6, 0.1, 0.5, stone(1.02, col)))
    for i in range(int(L / 1.25)):
        s = (i + 0.5) * L / int(L / 1.25)
        parts.append(E.quad(s, 0.7, YT + 0.45, YT + 1.15, 0.52, WHITE))
    parts.append(cap([E.xz(-0.6, 0.7), E.xz(L + 0.6, 0.7), E.xz(L + 0.6, -D - 0.6), E.xz(-0.6, -D - 0.6)], YT + 0.01, (0.70, 0.66, 0.60)))
    # the four Virtues in their blue trefoils over the piers
    for s in piers_s:
        parts.append(E.quad(s + pier / 2, 1.6, 14.3, 16.1, 0.04, BLUE))
        parts.append(E.quad(s + pier / 2, 0.55, 14.5, 15.9, 0.07, WHITE))
    # Medici lions at the central steps
    for s in (piers_s[1] + 0.4, piers_s[2] + pier - 0.4):
        x, z = E.xz(s + (0.6 if s < L / 2 else -0.6), -0.9)
        parts.append(B(-0.6, 0.6, 1.1, 2.3, -0.9, 0.9, MARBLE).R(0, math.atan2(-E.u[1], E.u[0]), 0).T(x, 0, z))
        parts.append(sphere(0.6, MARBLE, 8, 5).S(0.6, 0.6, 1.3).T(x, 2.9, z))
        parts.append(sphere(0.35, MARBLE, 8, 5).T(x + 0.8 * E.n[0], 3.4, z + 0.8 * E.n[1]))
    return parts, E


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


def uffizi_inner(e, s0, s1, ends=True):
    """The Vasari façade on the Piazzale: portico on Doric columns, mezzanine, piano nobile, glazed gallery."""
    p = []
    L = s1 - s0
    p.append(e.quad((s0 + s1) / 2, L, 0.0, 8.2, 0.03, SHADE))
    n = int(L / 3.3)
    st = L / n
    for i in range(n + 1):
        s = s0 + i * st
        if i % 4 == 0:
            p.append(e.box(s - 0.7, s + 0.7, 0, 8.2, -0.1, 0.9, stone(1.0, SERENA)))
        else:
            x, z = e.xz(s, 0.55)
            p.append(cyl(0.42, 0.36, 7.0, stone(1.0, SERENA), 8).T(x, 0, z))
            p.append(B(-0.55, 0.55, 7.0, 7.5, -0.55, 0.55, stone(1.05, SERENA)).T(x, 0, z))
    p.append(e.box(s0, s1, 7.5, 8.9, -0.1, 1.0, stone(1.0, SERENA)))
    p.append(e.box(s0, s1, 8.9, 9.3, -0.1, 1.35, stone(1.05, SERENA)))                         # balcony ledge
    p.append(e.quad((s0 + s1) / 2, L, 9.3, 19.0, 0.02, PLASTER))
    for i in range(n):
        sc = s0 + (i + 0.5) * st
        p.append(e.quad(sc, 1.0, 9.9, 11.3, 0.05, DARK))
        p.append(e.quad(sc, 1.9, 12.9, 17.2, 0.05, stone(1.0, SERENA)))
        p.append(e.quad(sc, 1.3, 13.2, 16.6, 0.08, GLASS))
        p.append(e.prism([(sc - 1.1, 17.25), (sc + 1.1, 17.25), (sc, 17.95)], 0.0, 0.3, stone(1.05, SERENA)))
        p.append(e.box(sc - 1.1, sc + 1.1, 12.6, 12.85, 0.0, 0.45, stone(1.05, SERENA)))
    for y0, y1 in ((12.1, 12.5), (18.4, 19.0)):
        p.append(e.box(s0, s1, y0, y1, -0.1, 0.35, stone(1.0, SERENA)))
    p.append(e.quad((s0 + s1) / 2, L, 19.0, 23.2, 0.02, GLASS))
    for i in range(n + 1):
        s = s0 + i * st
        p.append(e.box(s - 0.3, s + 0.3, 19.0, 23.2, -0.1, 0.25, stone(1.0, SERENA)))
    p.append(e.box(s0, s1, 23.2, YU_E, -0.1, 1.1, stone(1.05, SERENA)))
    return p


def uffizi():
    ring = TF(UFFIZI_EN)
    parts = [extrude(ring, FOUND_U, YU_E, PLASTER, top=False), cap(ring, YU_E - 0.05, TILE)]
    parts.append(cap(TF(UFFIZI_EN[18:25]), 0.02, (0.60, 0.59, 0.56)))           # the paved Piazzale
    U = {k: tf(*UFFIZI_EN[i]) for k, i in (("e_n", 18), ("e_s", 20), ("w_n", 24), ("w_s", 22), ("r_w", 1), ("r_e", 4))}
    mid = tf(-95.0, -80.0)                         # a point in the Piazzale
    Ee = Edge(U["e_n"], U["e_s"], toward=mid)
    Ew = Edge(U["w_n"], U["w_s"], toward=mid)
    Er = Edge(U["w_s"], U["e_s"], toward=mid)      # the end of the Piazzale, the inner face of the river wing
    parts += uffizi_inner(Ee, 0.0, Ee.L)
    parts += uffizi_inner(Ew, 0.0, Ew.L)
    # river wing, inner face: the Serliana passes through
    parts += uffizi_inner(Er, 0.0, Er.L)
    # roofs: pitched over the three Vasari wings
    parts += gable(Ee, -1.0, Ee.L + 1.0, 0.0, 17.0, YU_E, YU_R)
    parts += gable(Ew, -1.0, Ew.L + 1.0, 0.0, 16.0, YU_E, YU_R)
    Riv = Edge(U["r_w"], U["r_e"], away=mid)       # the river front, facing the Arno
    depth = abs(float(np.dot(np.array(U["w_s"]) - Riv.a, Riv.n)))
    parts += gable(Riv, 0.0, Riv.L, 0.0, depth, YU_E, YU_R * 0.9)
    # the river front: the Serliana loggia and the upper floors
    cpt = (np.array(U["w_s"]) + np.array(U["e_s"])) / 2
    sc = float(np.dot(cpt - Riv.a, Riv.u))
    R = Riv
    R_parts = []
    R_parts.append(R.arch_win(sc, 6.0, 0.0, 10.5, 0.04, SHADE))
    for k in (-1, 1):
        R_parts.append(R.quad(sc + k * 5.6, 3.6, 0.0, 7.4, 0.04, SHADE))
        for cc in (sc + k * 3.3, sc + k * 7.6):
            x, z = R.xz(cc, 0.5)
            R_parts.append(cyl(0.45, 0.4, 7.2, stone(1.0, SERENA), 8).T(x, 0, z))
        R_parts.append(R.box(sc + k * 3.0 - 0.5 * k, sc + k * 7.9, 7.2, 7.9, -0.1, 0.9, stone(1.0, SERENA)))
    R_parts.append(R.box(sc - 8.5, sc + 8.5, 10.8, 11.3, -0.1, 0.8, stone(1.0, SERENA)))
    for k in (-1, 0, 1):
        R_parts.append(R.arch_win(sc + k * 4.6, 1.5, 12.8, 16.9, 0.05, GLASS))
        R_parts.append(R.box(sc + k * 4.6 - 1.0, sc + k * 4.6 + 1.0, 12.5, 12.8, 0, 0.5, stone(1.05, SERENA)))
    R_parts.append(R.box(-0.3, R.L + 0.3, 18.4, 19.0, -0.1, 0.4, stone(1.0, SERENA)))
    R_parts.append(R.quad(sc, 17.0, 19.2, 23.0, 0.03, GLASS))
    for k in range(-3, 4):
        R_parts.append(R.box(sc + k * 2.6 - 0.3, sc + k * 2.6 + 0.3, 19.0, 23.2, -0.1, 0.25, stone(1.0, SERENA)))
    R_parts.append(R.box(-0.3, R.L + 0.3, 23.2, YU_E, -0.1, 1.1, stone(1.05, SERENA)))
    for s in list(np.arange(2.5, sc - 9.5, 4.0)) + list(np.arange(sc + 11.5, R.L - 1.5, 4.0)):
        for y0 in (3.0, 9.5, 14.0):
            R_parts.append(R.quad(s, 1.2, y0, y0 + 2.4, 0.04, (0.30, 0.27, 0.22)))
    parts += R_parts
    # the other outer faces: rows of windows (the long ones only)
    for e in ring_edges(ring):
        if e.L < 9:
            continue
        mids = [Ee, Ew, Er, Riv]
        if any(abs(np.dot(e.u, m.u)) > 0.995 and abs(np.dot(e.a - m.a, m.n)) < 1.0 for m in mids):
            continue
        parts.append(e.box(-0.2, e.L + 0.2, YU_E - 0.8, YU_E, -0.1, 0.9, stone(1.0, SERENA)))
        n = int(e.L / 4.0)
        for i in range(n):
            s = (i + 0.5) * e.L / n
            for y0 in (3.0, 9.5, 14.0, 19.5):
                p_ = e.quad(s, 1.2, y0, y0 + (2.4 if y0 < 19 else 2.0), 0.04, (0.30, 0.27, 0.22))
                parts.append(p_)
    # the Tribuna: octagonal lantern roof on the east wing
    tr = TF(TRIBUNA_EN)
    tc = np.mean(np.array(tr), axis=0)
    parts.append(extrude(tr, YU_E - 1, YU_E + 4.5, PLASTER))
    top = [(float(tc[0] + (p[0] - tc[0]) * 0.25), float(tc[1] + (p[1] - tc[1]) * 0.25)) for p in tr]
    V = [(p[0], YU_E + 4.5, p[1]) for p in tr] + [(p[0], YU_E + 7.0, p[1]) for p in top]
    F = []
    for i in range(8):
        j = (i + 1) % 8
        F += [(i, j, 8 + j), (i, 8 + j, 8 + i)]
    parts.append(Mesh(V, F, TILE_D))
    parts.append(cap(top, YU_E + 7.0, TILE_D))
    parts.append(cyl(0.9, 0.9, 1.6, WHITE, 8).T(float(tc[0]), YU_E + 7.0, float(tc[1])))
    parts.append(lathe([(1.1, 0), (0.9, 0.6), (0.0, 1.0)], TILE_D, 8).T(float(tc[0]), YU_E + 8.6, float(tc[1])))
    return parts


def build():
    parts = []
    pb, edges = palazzo_block()
    parts += pb
    bw, W = block_windows(edges)
    parts += bw
    parts += tower(W)
    parts += rear_wings()
    parts += bridge_ninna()
    lg, EL = loggia()
    parts += lg
    parts += statues(EL, W)
    parts += uffizi()
    return merge(parts)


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
    out = ROOT / "models" / "Q271928"
    out.mkdir(parents=True, exist_ok=True)
    m = build()
    tris, size = write_glb(out / "model.glb", [("palazzo_vecchio", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, "
          f"y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}")
    if "--footprint" in sys.argv:
        print(json.dumps(footprint()))


if __name__ == "__main__":
    main()
