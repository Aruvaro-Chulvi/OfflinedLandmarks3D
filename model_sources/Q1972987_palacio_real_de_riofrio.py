"""
Palacio Real de Riofrío (Q1972987), Real Sitio de San Ildefonso (Segovia) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Virgilio (Vigilio) Rabaglio (died 1800), 1752–1759, for Elisabeth Farnese, exterior decoration by
Pedro Sermini; left unfinished, used as a hunting lodge. Public domain.

What is modelled: the square palace (≈ 85 m a side) round its square courtyard, three storeys, the pink render
with granite pilasters, plinth, string course, window frames with alternating pediments, balconies, the heavy
cornice and the stone balustrade with urns, the arms of Elisabeth Farnese over the entrance, the slate roofs
(hipped over the north and south ranges, falling to the courtyard behind flat lead terraces over the east and
west ranges) with their chimneys, the courtyard with its arcaded ground floor and paved
floor, the two skylights over the staircases (the grand staircase of honour and the east one), and the paved
forecourt (the Explanada) south of the palace with its granite bands. Not modelled: the Casa de Oficios and the
other buildings by the forecourt, the forest.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 11279244: outline 84.8 × 85.5 m with the four corner pavilions (17.5 m wide) standing
  out ≈ 1.2 m on the east and west sides; sides at 73.4° / 163.4°, so the entrance façade on the forecourt faces
  163.4° (south-south-east). The four small light wells it maps in the roofs are left out.
- PNOA orthophoto (IGN): the courtyard, 36 m square inside its walls (OpenStreetMap draws it smaller and off
  centre: the orthophoto is used), the roofs (the ridges of the north and south ranges ≈ 29 m from the centre,
  the flat terraces of the east and west ranges), the forecourt (≈ 96 × 84 m in front of the south façade, without its east side by the Casa de Oficios).
- Heights measured on a near-frontal photo of the south façade (Wikimedia Commons «Riofrio - Palacio Real
  01.JPG», scaled by the 84.8 m of the outline, ±5 %): ground floor to the string course 6.3 m, main floor windows
  7.4–11.0 m, upper windows 14.0–16.6 m, cornice at 20 m, balustrade to 21.3 m, urns to 22.6 m, the arms to ≈ 26 m;
  19 bays on each front (3 + 13 + 3).
Colours: pink render, grey granite of the Guadarrama, dark slate, pale green shutters.

Axes (docs/MODEL_SPEC.md): +Y up, the entrance (south) façade faces +Z (heading 163.4°), +X to the east-north-east;
origin on the ground at the centroid of the OSM outline.

    python model_sources/Q1972987_palacio_real_de_riofrio.py   -> models/Q1972987/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, triangulate, ring_area, cap, walls, write_glb  # noqa: E402

QID = "Q1972987"
OUT = ROOT / "models" / QID / "model.glb"
HEADING = 163.4
rng = np.random.default_rng(1752)

RENDER = (0.90, 0.70, 0.64)            # pink render
GRANITE = (0.74, 0.73, 0.70)
GRANITE_D = (0.62, 0.61, 0.58)
SLATE = (0.30, 0.32, 0.36)
LEAD = (0.58, 0.59, 0.60)
GLASS = (0.14, 0.15, 0.17)
SHUTTER = (0.70, 0.80, 0.74)           # pale green shutters
IRON = (0.10, 0.10, 0.11)
MARBLE = (0.90, 0.89, 0.86)
GILT = (0.66, 0.55, 0.30)
DARK = (0.08, 0.08, 0.08)
PAVE = (0.78, 0.76, 0.72)
PAVE_B = (0.62, 0.61, 0.58)            # granite bands of the forecourt
CHIMNEY = (0.80, 0.66, 0.58)
SKY = (0.55, 0.62, 0.66)

FOUND = -3.0

# ── OpenStreetMap relation 11279244 in model metres (© OpenStreetMap contributors, ODbL) ───────────────────
OUTLINE = [(42.3, 39.5), (42.2, 42.3), (24.4, 42.6), (24.4, 41.6), (1.5, 41.6), (-24.0, 41.5), (-24.0, 42.4),
           (-42.3, 42.5), (-42.3, 24.5), (-41.1, 24.5), (-41.2, -25.8), (-42.4, -25.7), (-42.3, -42.6),
           (-25.0, -42.6), (-24.9, -41.5), (24.8, -41.6), (24.7, -42.9), (42.1, -42.6), (42.2, -25.0),
           (41.1, -25.0), (41.0, 24.5), (42.8, 24.4)]
WELLS = [[(28.5, -30.2), (28.5, -25.0), (22.1, -25.0), (22.1, -30.2)],
         [(-20.9, -27.1), (-20.9, -24.6), (-27.2, -24.6), (-27.2, -29.8), (-23.3, -29.8), (-23.3, -27.2)],
         [(30.9, 26.4), (30.9, 31.7), (22.5, 31.7), (22.5, 26.4)],
         [(-21.6, 26.1), (-21.7, 31.4), (-30.1, 31.2), (-30.0, 25.9)]]
C = 18.0                                # half side of the courtyard (PNOA)
COURT = [(-C, -C), (C, -C), (C, C), (-C, C)]
E = 20.0                                # top of the cornice
RIDGE = 24.6


# ── Small helpers (as in Q1540732_palacio_real_de_la_granja.py) ──────────────────
def tint(c, k=0.02):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ccw(P):
    P = [tuple(p) for p in P]
    if len(P) > 1 and math.dist(P[0], P[-1]) < 1e-6:
        P = P[:-1]
    return P if ring_area(P) > 0 else P[::-1]


def centroid(P):
    P = np.array(P, float)
    x, z = P[:, 0], P[:, 1]
    a = x * np.roll(z, -1) - np.roll(x, -1) * z
    A = a.sum() / 2
    if abs(A) < 1e-9:
        return tuple(P.mean(0))
    return (float(((x + np.roll(x, -1)) * a).sum() / (6 * A)), float(((z + np.roll(z, -1)) * a).sum() / (6 * A)))


def inside(x, z, P):
    ins = False
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def clip(P, axis, val, keep_less):
    out = []
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        ia = (a[axis] <= val) if keep_less else (a[axis] >= val)
        ib = (b[axis] <= val) if keep_less else (b[axis] >= val)
        if ia:
            out.append(a)
        if ia != ib:
            t = (val - a[axis]) / (b[axis] - a[axis])
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def clip_rect(P, x0, x1, z0, z1):
    for ax, v, k in ((0, x0, False), (0, x1, True), (1, z0, False), (1, z1, True)):
        P = clip(P, ax, v, k)
    return P


def outward(m, cx, cy, cz):
    """Turn every triangle so that it faces away from the point (cx, cy, cz) (domes, pyramids)."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    flip = np.einsum("ij,ij->i", n, (a + b + c) / 3 - np.array([cx, cy, cz])) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def compass_vec(deg):
    """A compass direction in the model's (x, z): +Z = HEADING, +X = HEADING − 90°."""
    a = math.radians(deg - HEADING)
    return np.array([-math.sin(a), math.cos(a)])


class Face:
    """A wall plane: a = start point (x, z), t = direction along the wall, n = outward normal; local (u, y, w)."""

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


def arch_pts(u, y0, ys, half, seg=6):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    return pts


def rect_pts(u, y, w, h):
    return [(u - w / 2, y - h / 2), (u + w / 2, y - h / 2), (u + w / 2, y + h / 2), (u - w / 2, y + h / 2)]


def urn(x, y, z, s=1.0, c=GRANITE):
    return lathe([(0.0, 0.0), (0.28 * s, 0.0), (0.18 * s, 0.25 * s), (0.34 * s, 0.6 * s), (0.2 * s, 0.95 * s),
                  (0.1 * s, 1.05 * s), (0.12 * s, 1.25 * s), (0.0, 1.3 * s)], c, 8).T(x, y, z)


def statue(x, y, z, h=2.4, c=MARBLE, seg=8):
    k = h / 4.2
    body = lathe([(0.0, 0.0), (0.62, 0.0), (0.62, 0.25), (0.55, 0.3), (0.62, 1.6), (0.55, 2.6), (0.62, 3.05),
                  (0.42, 3.35), (0.18, 3.45), (0.0, 3.46)], c, seg)
    head = sphere(0.3, c, seg, 5).T(0, 3.72, 0)
    return merge([body, head]).S(k).T(x, y, z)



# ── Façades ──────────────────────────────────────────────────────────────────
PAV = 17.5                               # width of the corner pavilions
L_SIDE = 84.8


def pediment(f, u, y, w, w_off, kind):
    if kind == "tri":
        return [f.slab(u - w / 2 - 0.4, u + w / 2 + 0.4, y, y + 0.22, w_off - 0.02, w_off + 0.4, GRANITE),
                f.poly([(u - w / 2 - 0.4, y + 0.22), (u + w / 2 + 0.4, y + 0.22), (u, y + 1.0)], GRANITE, w_off + 0.25)]
    pts = [(u - w / 2 - 0.4, y)] + [(u - (w / 2 + 0.4) * math.cos(a), y + 0.22 + 0.55 * math.sin(a))
                                    for a in np.linspace(0, math.pi, 9)] + [(u + w / 2 + 0.4, y)]
    return [f.poly(pts, GRANITE, w_off + 0.25)]


def win(f, u, y0, w, h, w_off, shutters=True):
    out = [f.poly(rect_pts(u, y0 + h / 2, w + 0.6, h + 0.55), GRANITE, w_off + 0.03),
           f.poly(rect_pts(u, y0 + h / 2, w, h), GLASS, w_off + 0.06)]
    if shutters:
        out += [f.poly(rect_pts(u - w * 0.27, y0 + h / 2, w * 0.44, h * 0.96), SHUTTER, w_off + 0.07),
                f.poly(rect_pts(u + w * 0.27, y0 + h / 2, w * 0.44, h * 0.96), tint(SHUTTER, 0.03), w_off + 0.07)]
    return out


def balcony(f, u0, u1, y0, w_off):
    return [f.slab(u0, u1, y0 - 0.28, y0, w_off - 0.02, w_off + 0.8, GRANITE),
            f.slab(u0 + 0.1, u1 - 0.1, y0 + 0.92, y0 + 1.0, w_off + 0.66, w_off + 0.74, IRON),
            f.slab(u0 + 0.1, u1 - 0.1, y0, y0 + 0.95, w_off + 0.69, w_off + 0.71, (0.17, 0.17, 0.18))]


def urn_on(f, u, y, w_off, s=1.0):
    p = f.P(u, y, w_off)
    return [f.slab(u - 0.38, u + 0.38, y, y + 0.5, w_off - 0.38, w_off + 0.38, GRANITE), urn(p[0], y + 0.5, p[2], s)]


def outer_side(f, dp, main=False):
    """One outer front: plane of the main body at w = 0, the corner pavilions at w = dp."""
    out = []
    L = L_SIDE
    segs = [(0.0, PAV, dp), (PAV, L - PAV, 0.0), (L - PAV, L, dp)]
    for u0, u1, w in segs:
        out += [f.slab(u0 - 0.05, u1 + 0.05, FOUND, 1.1, w - 0.1, w + 0.25, GRANITE_D),
                f.slab(u0 - 0.05, u1 + 0.05, 6.0, 6.4, w - 0.1, w + 0.22, GRANITE),
                f.slab(u0 - 0.3, u1 + 0.3, E - 1.4, E - 0.5, w - 0.1, w + 0.35, GRANITE),
                f.slab(u0 - 0.6, u1 + 0.6, E - 0.5, E, w - 0.1, w + 0.85, GRANITE)]
        # balustrade
        out += [f.slab(u0, u1, E, E + 0.25, w - 0.5, w + 0.1, GRANITE),
                f.slab(u0, u1, E + 0.25, E + 1.05, w - 0.4, w - 0.05, tint(GRANITE, 0.01)),
                f.slab(u0, u1, E + 1.05, E + 1.3, w - 0.5, w + 0.1, GRANITE)]
    # rusticated granite pilasters at the corners and the edges of the pavilions
    for u, w in ((0.0, dp), (PAV, dp), (PAV, 0.0), (L - PAV, 0.0), (L - PAV, dp), (L, dp)):
        uu = min(max(u, 0.8), L - 0.8) if u in (0.0, L) else u + (0.75 if u == PAV else -0.75)
        out.append(f.slab(uu - 0.8, uu + 0.8, 1.1, E - 1.4, w - 0.1, w + 0.22, GRANITE))
        out += urn_on(f, uu, E + 1.3, w - 0.2, 1.1)
    # windows: pavilions 3 bays, the middle 13 bays
    bays = [(PAV / 2 + k * 4.2, dp) for k in (-1, 0, 1)] + [(L - PAV / 2 + k * 4.2, dp) for k in (-1, 0, 1)]
    step = (L - 2 * PAV - 3.0) / 13
    mid = [(PAV + 1.5 + step * (k + 0.5), 0.0) for k in range(13)]
    bays += mid
    for i, (u, w) in enumerate(bays):
        centre = main and abs(u - L / 2) < 1.0
        if centre:
            out += [f.slab(u - 2.3, u - 1.55, 0.0, 6.0, w - 0.1, w + 0.4, GRANITE),
                    f.slab(u + 1.55, u + 2.3, 0.0, 6.0, w - 0.1, w + 0.4, GRANITE),
                    f.slab(u - 2.5, u + 2.5, 5.6, 6.6, w - 0.1, w + 0.5, GRANITE),
                    f.poly(arch_pts(u, 0.0, 4.2, 1.5), GRANITE, w + 0.05),
                    f.poly(arch_pts(u, 0.0, 4.0, 1.2), (0.55, 0.62, 0.58), w + 0.09)]
        else:
            out += win(f, u, 1.7, 1.45, 2.9, w)
        out += win(f, u, 7.4, 1.55, 3.6, w)
        out += pediment(f, u, 11.35, 1.55, w, "seg" if (i % 2 == 0 or centre) else "tri")
        out += win(f, u, 14.0, 1.35, 2.6, w)
        if not (main and abs(u - L / 2) < 4.5):
            out += balcony(f, u - 1.15, u + 1.15, 7.4, w)
        if i < 6 or i % 2 == 0:
            out += urn_on(f, u, E + 1.3, w - 0.2, 0.9)
    if main:
        out += balcony(f, L / 2 - 5.6, L / 2 + 5.6, 7.4, 0.0)
        # the arms of Elisabeth Farnese with the crown over the cornice
        p = f.P(L / 2, E + 1.3, -0.3)
        out += [f.slab(L / 2 - 2.4, L / 2 + 2.4, E + 1.3, E + 2.0, -0.7, 0.15, GRANITE),
                f.slab(L / 2 - 1.7, L / 2 + 1.7, E + 2.0, E + 4.8, -0.5, 0.05, MARBLE),
                f.slab(L / 2 - 1.1, L / 2 + 1.1, E + 2.4, E + 4.4, 0.05, 0.25, GILT)]
        out.append(cyl(0.8, 0.3, 1.2, GILT, 8).T(p[0], E + 4.8, p[2]))
        out.append(sphere(0.3, GILT, 8, 4).T(p[0], E + 6.2, p[2]))
    return out


def court_side(f, L):
    """A front of the courtyard: arcaded ground floor, main floor with balconies, upper floor, cornice."""
    out = [f.slab(-0.05, L + 0.05, 5.6, 6.0, -0.1, 0.25, GRANITE),
           f.slab(-0.3, L + 0.3, E - 0.9, E, -0.1, 0.6, GRANITE),
           f.slab(-0.05, L + 0.05, -0.5, 0.6, -0.1, 0.2, GRANITE_D)]
    n = 9
    s = L / n
    for k in range(n + 1):
        u = min(max(k * s, 0.55), L - 0.55)
        out.append(f.slab(u - 0.55, u + 0.55, 0.6, 5.6, -0.1, 0.25, GRANITE))
    for k in range(n):
        u = s * (k + 0.5)
        out += [f.poly(arch_pts(u, 0.0, 4.6 - (s - 1.6) / 2, (s - 1.4) / 2 + 0.15), GRANITE, 0.04),
                f.poly(arch_pts(u, 0.0, 4.6 - (s - 1.6) / 2, (s - 1.4) / 2 - 0.1), DARK, 0.07)]
        out += win(f, u, 7.4, 1.45, 3.3, 0.0) + balcony(f, u - 1.05, u + 1.05, 7.4, 0.0)
        out += win(f, u, 13.6, 1.3, 2.5, 0.0)
    return out


# ── Volumes and roofs ────────────────────────────────────────────────────────
def ring_roof(o, r, i, y0, y1, c):
    """Slopes between three concentric rectangles (half sizes (hx, hz)): outer at y0, ridge at y1, inner at y0."""
    def R(h, y):
        hx, hz = h
        return [(-hx, y, -hz), (hx, y, -hz), (hx, y, hz), (-hx, y, hz)]
    O, Rr, I = R(o, y0), R(r, y1), R(i, y0)
    V, F = [], []
    for a, b in ((O, Rr), (Rr, I)):
        for k in range(4):
            j = (k + 1) % 4
            q = len(V); V += [a[k], a[j], b[j], b[k]]
            F += [(q, q + 1, q + 2), (q, q + 2, q + 3)]
    m = Mesh(V, F, c)
    a, b, cc = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    flip = np.cross(b - a, cc - a)[:, 1] < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def palace():
    out = [walls(OUTLINE, FOUND, E, tint(RENDER, 0.01)), walls(COURT, FOUND, E, tint(RENDER, 0.01), hole=True),
           cap(OUTLINE, E, LEAD, holes=[COURT])]
    # slate roofs: hipped over the north and south ranges; the east and west ranges have flat lead terraces
    # on the outside and fall to the courtyard
    out.append(ring_roof((29.5, 38.6), (24.0, 29.0), (C + 0.6, C + 0.6), E + 0.02, RIDGE, tint(SLATE, 0.02)))
    # skylights over the two staircases on the east and west terraces
    for sx in (-1, 1):
        x = sx * 35.0
        out += [B(x - 3.2, x + 3.2, E, E + 0.8, -6.0, 6.0, GRANITE),
                ring_roof((3.0, 5.8), (0.6, 3.4), (0.01, 0.01), E + 0.8, E + 2.6, SKY)]
        out[-1].v[:, 0] += x
    # chimneys along the ridges
    for k in np.linspace(-20, 20, 6):
        for sz in (-1, 1):
            out += [B(k - 0.5, k + 0.5, RIDGE - 1.5, RIDGE + 1.6, sz * 29.0 - 0.8, sz * 29.0 + 0.8, CHIMNEY),
                    B(k - 0.65, k + 0.65, RIDGE + 1.6, RIDGE + 1.85, sz * 29.0 - 0.95, sz * 29.0 + 0.95, GRANITE)]
    for k in np.linspace(-26, 26, 5):
        for sx in (-1, 1):
            out += [B(sx * 24.0 - 0.8, sx * 24.0 + 0.8, RIDGE - 1.5, RIDGE + 1.6, k - 0.5, k + 0.5, CHIMNEY),
                    B(sx * 24.0 - 0.95, sx * 24.0 + 0.95, RIDGE + 1.6, RIDGE + 1.85, k - 0.65, k + 0.65, GRANITE)]
    return out


def dressing():
    out = []
    h = L_SIDE / 2
    # (start corner, direction, outward normal, projection of the pavilions, main?)
    sides = [((-h, 41.6), (1, 0), (0, 1), 0.95, True),       # south: the entrance on the forecourt
             ((h, -41.55), (-1, 0), (0, -1), 1.15, False),   # north
             ((41.1, h), (0, -1), (1, 0), 1.3, False),       # east
             ((-41.15, -h), (0, 1), (-1, 0), 1.2, False)]    # west
    for a, t, n, dp, main in sides:
        out += outer_side(Face(a, t, n), dp, main)
    for a, t, n in (((C, C), (-1, 0), (0, -1)), ((-C, -C), (1, 0), (0, 1)),
                    ((-C, C), (0, -1), (1, 0)), ((C, -C), (0, 1), (-1, 0))):
        out += court_side(Face(a, t, n), 2 * C)
    return out


def grounds():
    out = [cap(COURT, 0.03, PAVE)]
    # a fountain basin in the middle of the courtyard is not there: the courtyard is plain paving
    # the paved strip round the palace
    ring = [(-46.5, -46.5), (46.5, -46.5), (46.5, 44.0), (-46.5, 44.0)]
    out.append(merge([cap(ring, 0.03, tint(PAVE, 0.01)), walls(ring, -0.6, 0.03, PAVE)]))
    # the forecourt (Explanada) south of the palace, with its grid of granite bands
    x0, x1, z0, z1 = -52.0, 44.0, 44.0, 128.0
    fc = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    out.append(merge([cap(fc, 0.04, PAVE), walls(fc, -0.6, 0.04, PAVE_B)]))
    for x in np.arange(x0 + 1, x1, 12.75):
        out.append(B(x - 0.5, x + 0.5, 0.04, 0.07, z0, z1, PAVE_B))
    for z in np.arange(z0 + 12.0, z1, 12.0):
        out.append(B(x0, x1, 0.04, 0.07, z - 0.5, z + 0.5, PAVE_B))
    out.append(B(-3.0, 3.0, 0.07, 0.09, z0, z1, (0.70, 0.68, 0.64)))     # the central walk to the door
    return out


def main():
    groups = [("palace", merge(palace())), ("facades", merge(dressing())), ("grounds", merge(grounds()))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tris, size = write_glb(str(OUT), groups)
    allv = np.vstack([m.v for _, m in groups])
    print(f"{OUT}: {tris} triangles, {size / 1e6:.2f} MB")
    print("extent x %.1f..%.1f  y %.1f..%.1f  z %.1f..%.1f" % (allv[:, 0].min(), allv[:, 0].max(), allv[:, 1].min(),
                                                             allv[:, 1].max(), allv[:, 2].min(), allv[:, 2].max()))


if __name__ == "__main__":
    main()
