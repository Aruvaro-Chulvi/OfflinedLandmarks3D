"""
Siena Cathedral — Duomo di Siena, Cattedrale di Santa Maria Assunta (Q282554), with its campanile, the Baptistery of
San Giovanni under the choir, the unfinished Duomo Nuovo (the «Facciatone» and the right aisle, now the Museo
dell'Opera) and the Piazza del Duomo — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monuments: the cathedral 1215–1263 (dome finished 1263–1264), the lower façade by Giovanni Pisano (1284–1297),
continued by Camaino di Crescentino (to 1317) and Giovanni di Cecco (upper façade, about 1360–1370); the campanile
(finished 1313); the extension of the choir over the new Baptistery (1317–1325, baptistery façade by Domenico di
Agostino, 1355–1382, unfinished); the Duomo Nuovo by Lando di Pietro and Giovanni di Agostino (1339–1357,
abandoned); Bernini's lantern (1666). Public domain.

What is modelled:
- The striped walls: white marble with bands of dark green-black serpentine (vertex colours), thin on the aisles,
  even bands on the clerestories, the transept, the choir and the campanile.
- The façade: the lower part by Giovanni Pisano with its three round-arched portals and their gables, the four
  polygonal pillars standing forward, the cornice with small gables; the upper part with the rose window in its
  square frame, the niches with busts, the three gables with their gold mosaics (as gold panels), the corner and
  inner pinnacle towers, simple statues on the ledges and pinnacles.
- The nave (aisles with tall Gothic windows and lean-to tiled roofs, the clerestory with lead roof), the skewed
  transept, the choir with its four pairs of buttresses and the plastered east gable with Duccio's round window,
  the small chapels in the corners.
- The dome on the crossing hexagon: the twelve-sided drum with its two galleries of small arches, the two sloping
  lead rings, the lead dome with twelve ribs, Bernini's lantern with the gilded ball.
- The campanile: the base block hidden among the roofs, the striped shaft with six orders of windows going from
  one light to six, the corbelled cornices, the octagonal spire with its four corner pinnacles.
- The Baptistery façade below the choir on Piazza San Giovanni, 9.6 m below the Piazza del Duomo: three portals
  with gables, the gallery of small gables, two two-light windows and the blind central one, the unfinished top.
- The platform (sagrato) with its steps, the Piazza del Duomo, Piazza Jacopo della Quercia (the planned central
  nave of the Duomo Nuovo, with the bases of its piers), the Scalinata and Piazza San Giovanni.
- The Duomo Nuovo: the right aisle (Museo dell'Opera) with its arcade of striped piers and great round arches
  walled up in brick, and the engaged piers and arches of the left side in the wall of the Palazzo Reale; the
  Facciatone, the free-standing façade wall (36 m) with its great arch, the two-storey open window, the pointed
  arch of the aisle bay and the walkway with its railing on top.
- Not modelled: the Ospedale di Santa Maria della Scala opposite the façade (OSM way 275972216, left to the
  buildings Offlined draws from the map, so that the footprint stays on the cathedral group), the Palazzo Reale
  (but for its front bay over the left aisle), the Palazzo Arcivescovile, the houses round the squares, the
  interiors, the inlaid floors.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 418912842 (outline) and its building:parts: the nave and aisles (417853131, 27 m wide,
  aisles 26 m with the roof, eaves at 22 m), the central nave (417853121, 13.4 m wide, 35.6 m), the transept
  (417908901), the dome (417853057, Ø 21 m, 35.5–49 m), its drum and galleries (419452373, 419452374, 417853081,
  417853104), the lantern to 57.5 m (419452369), the campanile (418895856 base, 417908872 shaft 8.7 × 9.3 m and its
  striped bands, 417852971, 266179135 spire 67–75.8 m, 417853000 finial to 82 m), the buttresses and gables of the
  choir (419461323–419461332), the façade parts (418895855 central gable 29–38 m and the others); the steps (way
  417908943), squares 276418649, 276415636, 276034260, the Scalinata 48377943 (50 steps), the Museo dell'Opera
  1561093140 (21 m), the Facciatone 1328188276.
- Heights also from it.wikipedia (campanile 77 m, the choir over the baptistery, eleven steps) and Wikimedia
  Commons photos scaled by the OSM widths (±10 %): the Facciatone about 36 m above the square, the baptistery
  façade to 20.4 m (30 m above Piazza San Giovanni), its portals and windows.

Axes (docs/MODEL_SPEC.md): +Y up, +Z points to heading 216.4° (the façade faces south-west, along the nave axis
of the OSM parts), +X to 126.4° (south-east: the campanile and the Duomo Nuovo stand at +X). Origin on the ground
under the centre of the dome (OSM part 417853057); y = 0 is the Piazza del Duomo in front of the façade.

    python model_sources/Q282554_duomo_di_siena.py   -> models/Q282554/model.glb (+ triangles in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, extrude, triangulate, ring_area, write_glb  # noqa: E402

OUT = ROOT / "models" / "Q282554"
rng = np.random.default_rng(1263)

# ── Colours ──────────────────────────────────────────────────────────────────
WHITE = (0.90, 0.88, 0.82)        # Montagnola marble, weathered
WHITE_L = (0.94, 0.93, 0.89)      # cornices, frames
WHITE_SH = (0.78, 0.76, 0.71)
FACADE = (0.91, 0.87, 0.78)       # warmer façade marble
DARKB = (0.16, 0.17, 0.16)        # serpentine bands (dark green-black)
PINK = (0.80, 0.55, 0.48)         # rosso di Gerfalco
TILE = (0.69, 0.38, 0.25)
TILE_D = (0.58, 0.31, 0.20)
LEAD = (0.40, 0.42, 0.46)
LEAD_D = (0.31, 0.33, 0.37)
BRICK = (0.62, 0.36, 0.25)
BRICK_D = (0.52, 0.30, 0.21)
PLASTER = (0.86, 0.76, 0.52)
OCHRE = (0.82, 0.66, 0.44)
DARK = (0.10, 0.10, 0.11)
GLASSC = (0.18, 0.21, 0.26)
GOLD = (0.88, 0.70, 0.28)
WOOD = (0.32, 0.21, 0.13)
BRONZE = (0.42, 0.33, 0.18)
STATUE = (0.84, 0.82, 0.76)
PAVE = (0.60, 0.55, 0.50)
PAVE_B = (0.66, 0.50, 0.40)       # brick pavement of the squares
SAGRATO = (0.84, 0.82, 0.77)
IRON = (0.15, 0.15, 0.16)
FOUND = -4.0
FOUND_E = -13.0                   # at the choir end, down the hill
FLOOR = 1.8                       # the platform (sagrato) and the floor of the cathedral
PSG = -9.6                        # Piazza San Giovanni
BAP_TOP = 20.4                    # cornice of the baptistery façade (30 m above Piazza San Giovanni)


def jit(c, k=0.02):
    return tuple(np.clip(np.asarray(c) * (1 + rng.normal(0, k)), 0, 1))


# ── Free polygons ────────────────────────────────────────────────────────────
class B:
    def __init__(self):
        self.v, self.f, self.c = [], [], []

    def poly(self, pts, col, want=None):
        P = [np.asarray(p, float) for p in pts]
        if want is not None:
            n = np.zeros(3)
            for k in range(1, len(P) - 1):
                n += np.cross(P[k] - P[0], P[k + 1] - P[0])
            if np.dot(n, want) < 0:
                P = P[::-1]
        o = len(self.v)
        self.v += P
        self.c += [col] * len(P)
        for k in range(1, len(P) - 1):
            self.f.append((o, o + k, o + k + 1))

    def mesh(self):
        if not self.v:
            return Mesh()
        return Mesh(np.array(self.v), np.array(self.f, np.int64), np.array(self.c, float))


class Wall:
    """A vertical plane: point p0 (x, z), unit tangent t, outward normal n; s along t, y up."""

    def __init__(self, p0, p1, inside=(0.0, 0.0)):
        self.p0 = np.array(p0, float)
        d = np.array(p1, float) - self.p0
        self.L = float(np.linalg.norm(d))
        self.t = d / self.L
        n = np.array([self.t[1], -self.t[0]])
        mid = self.p0 + d / 2
        if np.dot(n, mid - np.array(inside, float)) < 0:
            n = -n
        self.n = n

    def P(self, s, y, off=0.0):
        q = self.p0 + self.t * s + self.n * off
        return (q[0], y, q[1])

    @property
    def N(self):
        return np.array([self.n[0], 0.0, self.n[1]])


def wq(b, W, s0, s1, y0, y1, col, off=0.04):
    b.poly([W.P(s0, y0, off), W.P(s1, y0, off), W.P(s1, y1, off), W.P(s0, y1, off)], col, W.N)


def warch(b, W, s, w, y0, y1, col, off=0.05, pointed=True, seg=6):
    """An opening: rectangle with a pointed (or round) top, y1 = the apex."""
    r = w / 2
    rise = r * (1.5 if pointed else 1.0)
    ys = y1 - rise
    pts = [W.P(s - r, y0, off), W.P(s + r, y0, off)]
    if pointed:
        R = w * 0.9
        cxr, cxl = s + r - R, s - r + R
        h = math.sqrt(max(R * R - (R - r) ** 2, 0))
        right = [(cxr + R * math.cos(a), ys + R * math.sin(a)) for a in np.linspace(0, math.asin(h / R), seg)]
        left = [(cxl - R * math.cos(a), ys + R * math.sin(a)) for a in np.linspace(math.asin(h / R), 0, seg)]
        sc = rise / max(h, 1e-6)
        arc = [(x, ys + (y - ys) * sc) for x, y in right] + [(x, ys + (y - ys) * sc) for x, y in left[1:]]
    else:
        arc = [(s + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(0, math.pi, seg * 2)]
    pts += [W.P(x, y, off) for x, y in arc]
    b.poly(pts, col, W.N)


def wdisc(b, W, s, y, r, col, off=0.05, seg=14):
    b.poly([W.P(s + r * math.cos(a), y + r * math.sin(a), off) for a in np.linspace(0, 2 * math.pi, seg, endpoint=False)], col, W.N)


def wring(b, W, s, y, r0, r1, col, off=0.045, seg=16):
    for k in range(seg):
        a0, a1 = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
        b.poly([W.P(s + r0 * math.cos(a0), y + r0 * math.sin(a0), off), W.P(s + r1 * math.cos(a0), y + r1 * math.sin(a0), off),
                W.P(s + r1 * math.cos(a1), y + r1 * math.sin(a1), off), W.P(s + r0 * math.cos(a1), y + r0 * math.sin(a1), off)], col, W.N)


def wtri(b, W, s0, s1, y0, apex, col, off=0.05):
    b.poly([W.P(s0, y0, off), W.P(s1, y0, off), W.P((s0 + s1) / 2, apex, off)], col, W.N)


def wstripes(b, W, s0, s1, y0, y1, period=1.1, dark=0.35, off=0.03, col=DARKB):
    """Horizontal bands of dark serpentine over the white wall."""
    y = y0 + period - dark
    while y < y1 - 0.05:
        wq(b, W, s0, s1, y, min(y + dark, y1), col, off)
        y += period


def warc_band(b, W, s, ys, r0, r1, col, off=0.05, seg=10, pointed=False):
    """A round (or pointed) arch outline band: radii r0..r1 around the springing point (s, ys)."""
    for k in range(seg):
        a0, a1 = math.pi * k / seg, math.pi * (k + 1) / seg
        def pt(r, a):
            return W.P(s + r * math.cos(a), ys + r * math.sin(a), off)
        b.poly([pt(r0, a0), pt(r1, a0), pt(r1, a1), pt(r0, a1)], col, W.N)


def prism(ring, y0, y1, col, top=None):
    return extrude([tuple(p) for p in ring], y0, y1, col, top_c=top)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def slab(sil, z0, z1, col, side, xoff=0.0):
    """A prism from an outline in the (x, y) plane (a façade silhouette, may be concave), from z0 to z1."""
    pts, tris = triangulate([(x + xoff, y) for x, y in sil])
    v = [(p[0], p[1], z1) for p in pts] + [(p[0], p[1], z0) for p in pts]
    n = len(pts)
    f = [tuple(t) for t in tris] + [(a + n, c + n, b_ + n) for a, b_, c in tris]
    m = Mesh(v, f, col)
    vv = m.v[m.f[0]]
    if np.cross(vv[1] - vv[0], vv[2] - vv[0])[2] < 0:
        m.f = m.f[:, ::-1]
    sb = B()
    sgn = 1.0 if ring_area(pts) > 0 else -1.0
    for i in range(n):
        j = (i + 1) % n
        a, c = pts[i], pts[j]
        d = c - a
        nrm = np.array([d[1], -d[0], 0.0])
        sb.poly([(a[0], a[1], z1), (c[0], c[1], z1), (c[0], c[1], z0), (a[0], a[1], z0)], side, nrm * sgn)
    return merge([m, sb.mesh()])


def ngon(cx, cz, R, n, rot=0.0):
    return [(cx + R * math.cos(rot + 2 * math.pi * k / n), cz + R * math.sin(rot + 2 * math.pi * k / n)) for k in range(n)]


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def cross(y0, h, w, t, c):
    return merge([box(t, h, t, c).T(0, y0, 0), box(w, t, t, c, bottom=False).T(0, y0 + h * 0.68, 0)])


def pyramid(ring, y0, apex, col, cx, cz):
    b = B()
    n = len(ring)
    for i in range(n):
        a, c = ring[i], ring[(i + 1) % n]
        mid = np.array([(a[0] + c[0]) / 2 - cx, 0.4, (a[1] + c[1]) / 2 - cz])
        b.poly([(a[0], y0, a[1]), (c[0], y0, c[1]), (cx, apex, cz)], col, mid)
    return b.mesh()


def frustum(ring0, y0, ring1, y1, col, cx, cz, top=True):
    b = B()
    n = len(ring0)
    for i in range(n):
        j = (i + 1) % n
        mid = np.array([(ring0[i][0] + ring0[j][0]) / 2 - cx, 0.3, (ring0[i][1] + ring0[j][1]) / 2 - cz])
        b.poly([(ring0[i][0], y0, ring0[i][1]), (ring0[j][0], y0, ring0[j][1]), (ring1[j][0], y1, ring1[j][1]), (ring1[i][0], y1, ring1[i][1])], col, mid)
    if top:
        b.poly([(p[0], y1, p[1]) for p in ring1], col, np.array([0, 1.0, 0]))
    return b.mesh()


def figure(x, y, z, h=1.9, col=STATUE, face=0.0):
    """A simple standing statue: a robed body and a head."""
    body = lathe([(0.0, 0.0), (0.34, 0.0), (0.30, h * 0.35), (0.24, h * 0.72), (0.15, h * 0.84), (0.0, h * 0.84)], col, seg=6)
    head = sphere(h * 0.085, col, 6, 4).T(0, h * 0.91, 0)
    return merge([body, head]).R(0, face, 0).T(x, y, z)


def gable_roof(x0, x1, z0, z1, ye, yr, col, along="z", ends=None):
    """Two roof slopes over a rectangle from the eaves ye to the ridge yr; ridge along z (or x); gable ends."""
    b = B()
    if along == "z":
        xm = (x0 + x1) / 2
        b.poly([(x0, ye, z0), (x0, ye, z1), (xm, yr, z1), (xm, yr, z0)], col, np.array([-1.0, 2.0, 0]))
        b.poly([(x1, ye, z0), (x1, ye, z1), (xm, yr, z1), (xm, yr, z0)], col, np.array([1.0, 2.0, 0]))
        if ends is not None:
            for z, s in ((z0, -1), (z1, 1)):
                b.poly([(x0, ye, z), (x1, ye, z), (xm, yr, z)], ends, np.array([0, 0, s * 1.0]))
    else:
        zm = (z0 + z1) / 2
        b.poly([(x0, ye, z0), (x1, ye, z0), (x1, yr, zm), (x0, yr, zm)], col, np.array([0, 2.0, -1.0]))
        b.poly([(x0, ye, z1), (x1, ye, z1), (x1, yr, zm), (x0, yr, zm)], col, np.array([0, 2.0, 1.0]))
        if ends is not None:
            for x, s in ((x0, -1), (x1, 1)):
                b.poly([(x, ye, z0), (x, ye, z1), (x, yr, zm)], ends, np.array([s * 1.0, 0, 0]))
    return b.mesh()


def lean_to(p_out0, p_out1, p_in0, p_in1, y_out, y_in, col, out_dir):
    b = B()
    b.poly([(p_out0[0], y_out, p_out0[1]), (p_out1[0], y_out, p_out1[1]), (p_in1[0], y_in, p_in1[1]), (p_in0[0], y_in, p_in0[1])],
           col, np.array([out_dir[0], 3.0, out_dir[1]]))
    return b.mesh()


# ═════════════════════════════════════════════════════════════════════════════
# THE CATHEDRAL
# ═════════════════════════════════════════════════════════════════════════════
XC = -0.25                    # axis of the nave
AW, NW = 13.8, 6.7            # half-widths: aisle walls, clerestory (OSM 417853131, 417853121)
ZF = 49.0                     # façade plane
Z_TF = 7.9                    # where the nave meets the transept (on the axis)
Z_CH = -41.7                  # the choir end, over the baptistery façade
AISLE_H, LEAN_H, CLER_H, RIDGE = 22.0, 25.4, 31.3, 35.6
# transept (OSM 417908901, skewed 3° to the nave): corners back-left, back-right, front-right, front-left
T_BL, T_BR, T_FR, T_FL = (-26.6, -16.9), (26.7, -19.7), (26.6, 6.6), (-26.6, 9.3)
T_CW = 6.9                    # half-width of the transept clerestory


def tz(x, front=True):
    """z of the transept edge (front or back) at x (the edges are skewed)."""
    a, c = (T_FL, T_FR) if front else (T_BL, T_BR)
    return a[1] + (c[1] - a[1]) * (x - a[0]) / (c[0] - a[0])


def tmid(x):
    return (tz(x, True) + tz(x, False)) / 2


def flank(b, p0, p1, inside, y0, y1, bays, win=True, stripes=(1.1, 0.28), yw=(7.5, 18.5), ww=2.2):
    """A striped wall face with tall pointed windows in bays."""
    W = Wall(p0, p1, inside)
    wq(b, W, 0, W.L, y0, y1, WHITE, 0.0)
    wstripes(b, W, 0, W.L, y0, y1, *stripes)
    wq(b, W, 0, W.L, y1 - 0.6, y1, WHITE_L, 0.06)                    # cornice
    if bays:
        xs = np.linspace(0, W.L, bays + 1)
        for x in xs[1:-1]:
            wq(b, W, x - 0.55, x + 0.55, max(y0, FLOOR), y1 - 0.6, WHITE_L, 0.07)   # pilaster strips
        if win:
            for k in range(bays):
                s = (xs[k] + xs[k + 1]) / 2
                warch(b, W, s, ww + 0.7, yw[0] - 0.4, yw[1] + 0.4, WHITE_L, 0.07)
                warch(b, W, s, ww, yw[0], yw[1], GLASSC, 0.10)
                wq(b, W, s - 0.1, s + 0.1, yw[0], yw[1] - 1.6, WHITE_L, 0.12)
    return W


def nave():
    parts = []
    b = B()
    x0, x1 = XC - AW, XC + AW
    za = Z_TF - 1.0
    parts.append(prism(rect(x0, x1, za, ZF - 0.3), FOUND, AISLE_H, WHITE, top=WHITE_SH))
    parts.append(prism(rect(XC - NW, XC + NW, za, ZF - 0.3), AISLE_H, CLER_H, WHITE, top=LEAD))
    # lean-to roofs of the aisles and the lead roof of the nave
    for sgn in (-1, 1):
        xo, xi = XC + sgn * (AW + 0.3), XC + sgn * NW
        parts.append(lean_to((xo, za), (xo, ZF - 0.4), (xi, za), (xi, ZF - 0.4), AISLE_H - 0.1, LEAN_H, TILE, (sgn, 0)))
    parts.append(gable_roof(XC - NW - 0.4, XC + NW + 0.4, za, ZF - 0.35, CLER_H, RIDGE, LEAD))
    # flanks: aisles (six bays) and clerestory (six bays, two-light round windows)
    for sgn in (-1, 1):
        x = XC + sgn * AW
        flank(b, (x, ZF - 0.3), (x, tz(x) + 0.2), (XC, 30), FLOOR - 0.2, AISLE_H, 6)
        Wc = flank(b, (XC + sgn * NW, ZF - 0.4), (XC + sgn * NW, Z_TF), (XC, 30), LEAN_H - 0.2, CLER_H, 6, win=False, stripes=(1.0, 0.5))
        xs = np.linspace(0, Wc.L, 7)
        for k in range(6):
            s = (xs[k] + xs[k + 1]) / 2
            warch(b, Wc, s, 2.6, 26.0, 30.3, WHITE_L, 0.07, pointed=False)
            for dx in (-0.6, 0.6):
                warch(b, Wc, s + dx, 0.9, 26.4, 29.6, GLASSC, 0.1, pointed=True)
        # statues on the aisle cornice, at every pilaster
        for z in np.linspace(ZF - 0.3, tz(x) + 0.2, 7)[1:-1]:
            parts.append(figure(x + sgn * 0.2, AISLE_H, z, 1.9))
    parts.append(b.mesh())
    return parts


def transept():
    parts = []
    b = B()
    ring = [T_BL, T_BR, T_FR, T_FL]
    parts.append(prism(ring, FOUND, AISLE_H, WHITE, top=WHITE_SH))
    # clerestory block along x, centred on the skewed middle line
    xl, xr = T_BL[0] + 0.4, T_BR[0] - 0.4
    cl = [(xl, tmid(xl) - T_CW), (xr, tmid(xr) - T_CW), (xr, tmid(xr) + T_CW), (xl, tmid(xl) + T_CW)]
    parts.append(prism(cl, AISLE_H, CLER_H, WHITE, top=LEAD))
    rb = B()
    for side in (-1, 1):                                  # lean-to roofs front and back
        if side > 0:
            o0, o1 = (T_FL[0], T_FL[1] + 0.3), (T_FR[0], T_FR[1] + 0.3)
            i0, i1 = cl[3], cl[2]
        else:
            o0, o1 = (T_BL[0], T_BL[1] - 0.3), (T_BR[0], T_BR[1] - 0.3)
            i0, i1 = cl[0], cl[1]
        rb.poly([(o0[0], AISLE_H - 0.1, o0[1]), (o1[0], AISLE_H - 0.1, o1[1]), (i1[0], LEAN_H, i1[1]), (i0[0], LEAN_H, i0[1])], TILE, np.array([0, 3.0, side * 1.0]))
    # lead gable roof, ridge along x, with marble gables at both ends
    ridge_l, ridge_r = (xl - 0.3, tmid(xl)), (xr + 0.3, tmid(xr))
    for k0, k1 in ((0, 1), (3, 2)):
        a, c = cl[k0], cl[k1]
        a = (a[0] - 0.3 if k0 in (0, 3) else a[0], a[1] + (-0.4 if k0 == 0 else 0.4))
        c = (c[0] + 0.3, c[1] + (-0.4 if k0 == 0 else 0.4))
        rb.poly([(a[0], CLER_H, a[1]), (c[0], CLER_H, c[1]), (ridge_r[0], RIDGE, ridge_r[1]), (ridge_l[0], RIDGE, ridge_l[1])], LEAD, np.array([0, 2.0, -1.0 if k0 == 0 else 1.0]))
    for (p, q, rd) in ((cl[0], cl[3], ridge_l), (cl[1], cl[2], ridge_r)):
        rb.poly([(p[0], CLER_H, p[1]), (q[0], CLER_H, q[1]), (rd[0], RIDGE - 0.2, rd[1])], WHITE, np.array([1.0 if p[0] > 0 else -1.0, 0, 0]))
    parts.append(rb.mesh())
    # facing: the two end walls and the outer parts of the long walls
    for p0, p1 in ((T_BL, T_FL), (T_BR, T_FR)):
        W = flank(b, p0, p1, (0, 0), FLOOR - 0.2 if p0[0] > 0 else FOUND + 1, AISLE_H, 3, yw=(8.0, 19.0))
    for p0, p1 in ((T_FL, (XC - AW, tz(XC - AW))), ((XC + AW, tz(XC + AW)), T_FR), (T_BL, T_BR)):
        flank(b, p0, p1, (0, -5), FLOOR - 0.2, AISLE_H, 2 if abs(p1[0] - p0[0]) < 20 else 8, yw=(8.0, 19.0))
    for (p, q) in ((cl[0], cl[1]), (cl[3], cl[2]), (cl[0], cl[3]), (cl[1], cl[2])):
        W = Wall(p, q, (0, -4))
        wq(b, W, 0, W.L, AISLE_H, CLER_H, WHITE, 0.0)
        wstripes(b, W, 0, W.L, LEAN_H - 0.2, CLER_H, 1.0, 0.5)
        if W.L > 20:
            for s in np.linspace(3.5, W.L - 3.5, 8):
                if abs(W.P(s, 0)[0]) < 12.5:
                    continue
                warch(b, W, s, 1.6, 26.0, 30.2, GLASSC, 0.08)
        else:
            wring(b, W, W.L / 2, 28.0, 1.2, 1.7, WHITE_L, 0.06)
            wdisc(b, W, W.L / 2, 28.0, 1.2, GLASSC, 0.07)
    parts.append(b.mesh())
    return parts


def choir():
    parts = []
    b = B()
    zb = tz(XC, False) + 0.5
    xl, xr = XC - 14.25, 14.45
    ring = [(xl, Z_CH), (xr, Z_CH - 0.6), (xr, zb), (xl, zb)]
    parts.append(prism(ring, FOUND_E, AISLE_H, WHITE, top=WHITE_SH))
    parts.append(prism(rect(XC - NW, XC + NW, Z_CH + 0.2, zb), AISLE_H, CLER_H, WHITE, top=LEAD))
    for sgn in (-1, 1):
        xo = (xl - 0.3) if sgn < 0 else (xr + 0.3)
        xi = XC + sgn * NW
        parts.append(lean_to((xo, Z_CH - 0.3), (xo, zb), (xi, Z_CH - 0.3), (xi, zb), AISLE_H - 0.1, LEAN_H, TILE, (sgn, 0)))
    parts.append(gable_roof(XC - NW - 0.4, XC + NW + 0.4, Z_CH + 1.0, zb, CLER_H, RIDGE, LEAD))
    # side walls (striped, three bays) and clerestory
    for sgn in (-1, 1):
        x = xl if sgn < 0 else xr
        flank(b, (x, zb), (x, Z_CH - (0.6 if sgn > 0 else 0)), (XC, -20), FOUND_E + 4, AISLE_H, 3, yw=(8.0, 19.0))
        Wc = flank(b, (XC + sgn * NW, zb), (XC + sgn * NW, Z_CH + 0.2), (XC, -20), LEAN_H - 0.2, CLER_H, 3, win=False, stripes=(1.0, 0.5))
        for s in np.linspace(0, Wc.L, 4)[:-1] + Wc.L / 6:
            warch(b, Wc, s, 1.8, 25.9, 30.4, GLASSC, 0.08)
        # the buttresses: wedges from the aisle roofs up the clerestory (OSM 419461324–419461332)
        for z in (-20.3, -27.3, -34.6, Z_CH + 0.9):
            xa, xb = XC + sgn * NW, (xl if sgn < 0 else xr)
            bt = B()
            pts = [(xa, CLER_H + 0.4), (xa, AISLE_H - 0.2), (xb, AISLE_H - 0.2), (xb, AISLE_H + 1.2)]
            for zz, s in ((z - 0.8, -1), (z + 0.8, 1)):
                bt.poly([(p[0], p[1], zz) for p in pts], WHITE, np.array([0, 0, s * 1.0]))
            for i in range(len(pts)):
                p, q = pts[i], pts[(i + 1) % len(pts)]
                nrm = np.array([q[1] - p[1], -(q[0] - p[0])]) * (-sgn)
                bt.poly([(p[0], p[1], z - 0.8), (q[0], q[1], z - 0.8), (q[0], q[1], z + 0.8), (p[0], p[1], z + 0.8)],
                        WHITE_L if i == 3 else WHITE_SH, np.array([nrm[0], nrm[1], 0]))
            parts.append(bt.mesh())
    # the east end above the baptistery façade: striped aisle ends, the central wall and its plastered gable
    W = Wall((xr, Z_CH - 0.6), (xl, Z_CH), (XC, 0))
    S = lambda x: (xr - x) * W.L / (xr - xl)   # noqa: E731
    wq(b, W, 0, W.L, BAP_TOP, AISLE_H, WHITE, 0.02)
    wstripes(b, W, 0, W.L, BAP_TOP, AISLE_H, 1.0, 0.5, off=0.05)
    for sgn in (-1, 1):                                       # lean-to end triangles
        xo, xi = (xl, XC - NW) if sgn < 0 else (xr, XC + NW)
        b.poly([W.P(S(xo), AISLE_H, 0.05), W.P(S(xi), AISLE_H, 0.05), W.P(S(xi), LEAN_H, 0.05)], WHITE, W.N)
    Wm = Wall((XC + NW, Z_CH - 0.1), (XC - NW, Z_CH + 0.2), (XC, 0))
    b.poly([Wm.P(-0.4, BAP_TOP, 0.06), Wm.P(Wm.L + 0.4, BAP_TOP, 0.06), Wm.P(Wm.L + 0.4, CLER_H + 0.6, 0.06),
            Wm.P(Wm.L / 2, RIDGE + 1.4, 0.06), Wm.P(-0.4, CLER_H + 0.6, 0.06)], PLASTER, Wm.N)
    wq(b, Wm, -0.4, Wm.L + 0.4, CLER_H + 0.2, CLER_H + 0.6, (0.78, 0.68, 0.47), 0.08)
    wring(b, Wm, Wm.L / 2, 26.0, 2.8, 3.3, WHITE_L, 0.09, 20)                 # Duccio's round window, Ø 5.6 m
    wdisc(b, Wm, Wm.L / 2, 26.0, 2.8, GLASSC, 0.10, 18)
    sl = slab([(-NW - 0.5, BAP_TOP - 0.2), (NW + 0.5, BAP_TOP - 0.2), (NW + 0.5, CLER_H + 0.6), (0, RIDGE + 1.4), (-NW - 0.5, CLER_H + 0.6)], Z_CH - 0.05, Z_CH + 1.3, PLASTER, PLASTER, XC)
    parts.append(sl)
    parts.append(b.mesh())
    return parts


def chapels():
    """The small blocks in the corners of transept and choir (sacristy, chapels), with tiled roofs."""
    parts = []
    for ring, h in (([(20.6, -26.4), (20.6, -19.8), (14.4, -19.6), (14.4, -26.1)], 13.0),
                    ([(29.3, -20.0), (29.3, -17.4), (20.6, -17.6), (20.6, -20.3)], 11.0),
                    ([(-16.4, -23.8), (-16.4, -17.8), (-23.5, -17.7), (-23.5, -23.9)], 12.0)):
        parts.append(prism(ring, FOUND, h, WHITE, top=TILE_D))
        b = B()
        cx = np.mean([p[0] for p in ring]); cz = np.mean([p[1] for p in ring])
        for i in range(4):
            W = Wall(ring[i], ring[(i + 1) % 4], (cx, cz))
            wstripes(b, W, 0, W.L, FLOOR, h, 1.1, 0.35)
            wq(b, W, 0, W.L, h - 0.5, h, WHITE_L, 0.05)
        parts.append(b.mesh())
    return parts


# ── the façade ───────────────────────────────────────────────────────────────
FX0, FX1 = -14.05, 13.6              # ends of the façade
PIL = (-11.2, -4.1, 3.6, 10.8)       # the four pillars standing forward (OSM outline)


def facade():
    parts = []
    b = B()
    z0, z1 = ZF - 0.6, ZF                       # the slab
    sil = [(FX0, FOUND), (FX1, FOUND), (FX1, 24.0), (XC + 6.9, 24.0), (XC + 6.9, 29.0), (XC, 38.0), (XC - 6.9, 29.0),
           (XC - 6.9, 24.0), (FX0, 24.0)]
    parts.append(slab(sil, z0, z1, FACADE, WHITE_L))
    W = Wall((-30, z1), (30, z1), (0, 0))           # front plane, s = x + 30
    S = lambda x: x + 30                            # noqa: E731
    # horizontal bands, plinth
    wq(b, W, S(FX0), S(FX1), FLOOR, FLOOR + 0.8, PINK, 0.03)
    for y in (FLOOR + 0.8, 16.6):
        wq(b, W, S(FX0), S(FX1), y, y + 0.35, DARKB, 0.03)
    # lower storey: three round-arched portals with deep jambs and their gables (Giovanni Pisano)
    for xm, w, ya, gab in ((XC, 4.4, 12.4, 16.4), ((PIL[0] + PIL[1]) / 2, 3.4, 11.0, 15.2), ((PIL[2] + PIL[3]) / 2, 3.4, 11.0, 15.2)):
        fw = w + 2.0
        parts.append(slab([(-fw / 2 - 0.3, FLOOR), (fw / 2 + 0.3, FLOOR), (fw / 2 + 0.3, ya - fw / 2 + 0.6), (0, gab),
                           (-fw / 2 - 0.3, ya - fw / 2 + 0.6)], z1 - 0.1, z1 + 0.9, FACADE, WHITE_L, xm))
        Wf = Wall((xm - 10, z1 + 0.9), (xm + 10, z1 + 0.9), (xm, 0))
        warch(b, Wf, 10, fw, FLOOR, ya + 1.0, PINK, 0.03, pointed=False)
        warch(b, Wf, 10, fw - 0.8, FLOOR, ya + 0.6, WHITE_SH, 0.06, pointed=False)
        warch(b, Wf, 10, w, FLOOR, ya, GOLD if w > 4 else WOOD, 0.09, pointed=False)          # lunette
        wq(b, Wf, 10 - w / 2, 10 + w / 2, FLOOR, ya - w / 2 - 0.2, BRONZE if w > 4 else WOOD, 0.11)
        b.poly([Wf.P(10 - fw / 2 + 0.3, ya + 1.4, 0.04), Wf.P(10 + fw / 2 - 0.3, ya + 1.4, 0.04), Wf.P(10, gab - 0.6, 0.04)], PINK, Wf.N)
        b.poly([Wf.P(10 - fw / 2 + 1.1, ya + 1.8, 0.06), Wf.P(10 + fw / 2 - 1.1, ya + 1.8, 0.06), Wf.P(10, gab - 1.4, 0.06)], FACADE, Wf.N)
        wdisc(b, Wf, 10, ya + 1.8 + (gab - ya - 3.2) * 0.35, 0.55, GOLD, 0.08, 10)
        parts.append(figure(xm, gab, z1 + 0.5, 1.5))
    # the four polygonal pillars, standing forward to the line of the OSM outline (z ≈ 51.5)
    for k, xp in enumerate(PIL):
        top = 26.5 if k in (0, 3) else 30.0
        p = cyl(1.25, 1.15, top - FOUND, FACADE, seg=6).R(0, math.pi / 6, 0).T(xp, FOUND, z1 + 1.0)
        parts.append(p)
        for y in (FLOOR + 0.8, 9.0, 16.6, 22.5):
            parts.append(cyl(1.4, 1.4, 0.45, WHITE_L, seg=6).R(0, math.pi / 6, 0).T(xp, y, z1 + 1.0))
        for y in (3.5, 11.0, 18.5):                                          # statues of prophets in front
            parts.append(figure(xp, y, z1 + 2.25, 2.0))
        parts.append(cyl(0.9, 0.05, 4.5, WHITE_L, seg=6).T(xp, top, z1 + 1.0))
    # corner towers (to 26 m, spires to 32 m) and the inner towers flanking the central gable (to 33, spires 38)
    for xa, xb, top, spire in ((FX0, FX0 + 2.8, 26.0, 32.0), (FX1 - 2.8, FX1, 26.0, 32.0),
                               (XC - 7.6, XC - 6.0, 33.0, 38.5), (XC + 6.0, XC + 7.6, 33.0, 38.5)):
        xm, w = (xa + xb) / 2, xb - xa
        parts.append(box(w, top - 16.0, 1.6, FACADE).T(xm, 16.0, z1))
        parts.append(box(w + 0.4, 0.5, 2.0, WHITE_L).T(xm, top - 0.5, z1))
        ring = ngon(xm, z1, w * 0.62, 8, math.pi / 8)
        parts.append(pyramid(ring, top, spire, FACADE, xm, z1))
        Wt = Wall((xm - 5, z1 + 0.8), (xm + 5, z1 + 0.8), (xm, 0))
        for y0, y1 in ((17.0, 21.5), (22.5, top - 1.0)):
            warch(b, Wt, 5, w * 0.55, y0, y1, DARK, 0.04)
        parts.append(figure(xm, spire, z1, 1.3))
    # upper storey, side bays: niches with busts, the small gables with gold mosaics, crest of small gables
    for xa, xb in ((FX0 + 2.8, XC - 7.6), (XC + 7.6, FX1 - 2.8)):
        xm = (xa + xb) / 2
        parts.append(slab([(xa, 23.5), (xb, 23.5), (xb, 24.3), (xm, 28.2), (xa, 24.3)], z1 - 0.6, z1 + 0.2, FACADE, WHITE_L))
        Wg = Wall((-30, z1 + 0.2), (30, z1 + 0.2), (0, 0))
        b.poly([Wg.P(S(xa) + 0.6, 24.4, 0.04), Wg.P(S(xb) - 0.6, 24.4, 0.04), Wg.P(S(xm), 27.4, 0.04)], GOLD, Wg.N)
        for x in np.linspace(xa + 0.8, xb - 0.8, 3):
            warch(b, W, S(x), 1.1, 18.8, 22.6, DARK, 0.05)
            wq(b, W, S(x) - 0.3, S(x) + 0.3, 19.0, 20.6, STATUE, 0.07)
        parts.append(figure(xm, 28.2, z1 - 0.2, 1.4))
    # central bay: the rose window in its square frame, busts round it, the central gable with the gold mosaic
    wq(b, W, S(XC - 5.6), S(XC + 5.6), 17.4, 28.6, WHITE_L, 0.04)
    wq(b, W, S(XC - 5.1), S(XC + 5.1), 17.9, 28.1, PINK, 0.05)
    wring(b, W, S(XC), 23.0, 4.0, 4.6, WHITE_L, 0.06, 24)
    wdisc(b, W, S(XC), 23.0, 4.0, GLASSC, 0.07, 22)
    wring(b, W, S(XC), 23.0, 1.0, 1.3, WHITE_L, 0.08, 12)
    for k in range(12):
        a = k * math.pi / 6
        c, s_ = math.cos(a), math.sin(a)
        b.poly([W.P(S(XC) + 1.3 * c - 0.12 * s_, 23.0 + 1.3 * s_ + 0.12 * c, 0.08), W.P(S(XC) + 3.9 * c - 0.12 * s_, 23.0 + 3.9 * s_ + 0.12 * c, 0.08),
                W.P(S(XC) + 3.9 * c + 0.12 * s_, 23.0 + 3.9 * s_ - 0.12 * c, 0.08), W.P(S(XC) + 1.3 * c + 0.12 * s_, 23.0 + 1.3 * s_ - 0.12 * c, 0.08)], WHITE_L, W.N)
    for y in np.linspace(18.6, 27.4, 5):                                      # busts of the patriarchs
        for sgn in (-1, 1):
            wdisc(b, W, S(XC + sgn * 4.85), y, 0.32, STATUE, 0.07, 8)
    wq(b, W, S(XC - 6.9), S(XC + 6.9), 28.6, 29.2, DARKB, 0.04)
    b.poly([W.P(S(XC - 5.4), 29.8, 0.05), W.P(S(XC + 5.4), 29.8, 0.05), W.P(S(XC), 36.3, 0.05)], GOLD, W.N)   # Coronation of the Virgin
    b.poly([W.P(S(XC - 6.9), 29.0, 0.03), W.P(S(XC - 6.9), 29.5, 0.03), W.P(S(XC), 38.0, 0.03), W.P(S(XC), 37.4, 0.03)], PINK, W.N)
    b.poly([W.P(S(XC + 6.9), 29.0, 0.03), W.P(S(XC), 37.4, 0.03), W.P(S(XC), 38.0, 0.03), W.P(S(XC + 6.9), 29.5, 0.03)], PINK, W.N)
    for k in range(7):                                                        # crockets on the central gable
        t = (k + 0.5) / 7
        for sgn in (-1, 1):
            parts.append(cyl(0.3, 0.02, 1.3, FACADE, seg=4).T(XC + sgn * 6.9 * (1 - t), 29.0 + 9.0 * t, z1 - 0.3))
    parts.append(figure(XC, 38.0, z1 - 0.3, 2.2))                             # the angel on the top
    # cornice of the lower storey with its row of small gables (OSM 17.1–18.2 m)
    parts.append(box(FX1 - FX0, 0.7, 1.4, WHITE_L).T((FX0 + FX1) / 2, 16.6, z1 + 0.1))
    for x in np.arange(FX0 + 0.7, FX1 - 0.5, 1.4):
        if any(abs(x - p) < 1.5 for p in PIL):
            continue
        b.poly([W.P(S(x) - 0.6, 17.3, 0.8), W.P(S(x) + 0.6, 17.3, 0.8), W.P(S(x), 18.4, 0.8)], WHITE_L, W.N)
    for x in np.linspace(FX0 + 1.5, FX1 - 1.5, 9):                           # statues on the cornice
        if any(abs(x - p) < 1.6 for p in PIL):
            continue
        parts.append(figure(x, 17.3, z1 + 0.35, 1.7))
    # side walls of the slab where it stands out from the aisles
    parts.append(b.mesh())
    return parts


def platform():
    """The sagrato: the marble platform in front of and along the right flank, with its steps."""
    parts = []
    n, h, d = 9, FLOOR / 9, 0.45
    ring = [(-20.5, 48.4), (-20.5, 62.4), (26.4, 61.2), (26.4, 17.7), (13.0, 17.9), (13.0, 48.4)]
    parts.append(prism(ring, -1.0, FLOOR - h, SAGRATO, top=SAGRATO))
    top = [(-20.5 + n * d, 48.4), (-20.5 + n * d, 62.4 - n * d), (26.4 - n * d, 61.2 - n * d), (26.4 - n * d, 17.7), (13.0, 17.9), (13.0, 48.4)]
    parts.append(prism(top, FLOOR - h, FLOOR, SAGRATO, top=SAGRATO))
    for k in range(n - 1):
        y = (k + 1) * h
        e = k * d
        c = WHITE_SH if k % 2 else SAGRATO
        ring_k = [(-20.5 + e, 48.4), (-20.5 + e, 62.4 - e), (26.4 - e, 61.2 - e), (26.4 - e, 17.7), (13.0, 17.9), (13.0, 48.4)]
        parts.append(prism(ring_k, y - h, y, c, top=c))
    # inlaid panels in front of the portals
    for xm in (XC, (PIL[0] + PIL[1]) / 2, (PIL[2] + PIL[3]) / 2):
        parts.append(box(3.6, 0.03, 3.0, (0.55, 0.52, 0.48)).T(xm, FLOOR, ZF + 3.2))
    # the she-wolf column at the left corner of the façade
    parts.append(cyl(0.35, 0.3, 6.0, WHITE, seg=8).T(-16.5, FLOOR, 53.0))
    parts.append(box(1.4, 0.8, 0.6, BRONZE).T(-16.5, FLOOR + 6.0, 53.0))
    return parts


# ═════════════════════════════════════════════════════════════════════════════
# THE DOME
# ═════════════════════════════════════════════════════════════════════════════
def dome():
    parts = []
    b = B()
    rot = math.pi / 12
    R1 = 11.6
    d1 = ngon(0, 0, R1, 12, rot)
    parts.append(prism(d1, AISLE_H, 33.0, WHITE, top=WHITE_SH))
    for i in range(12):                                                 # lower gallery: paired columns, pointed arches
        W = Wall(d1[i], d1[(i + 1) % 12], (0, 0))
        wstripes(b, W, 0, W.L, AISLE_H, 33.0, 1.0, 0.45, off=0.02)
        wq(b, W, 0.15, W.L - 0.15, 26.6, 32.4, WHITE_L, 0.05)
        for s in np.linspace(0, W.L, 5)[:-1] + W.L / 8:
            warch(b, W, s, 1.15, 27.0, 31.8, DARK, 0.08)
        wq(b, W, 0, W.L, 32.4, 33.0, WHITE_L, 0.1)
    parts.append(frustum(ngon(0, 0, R1 + 0.4, 12, rot), 33.0, ngon(0, 0, 10.6, 12, rot), 35.0, LEAD, 0, 0, top=False))
    R2 = 10.9
    d2 = ngon(0, 0, R2, 12, rot)
    parts.append(prism(d2, 34.6, 38.8, WHITE, top=WHITE_SH))
    for i in range(12):                                                 # upper gallery: single short columns
        W = Wall(d2[i], d2[(i + 1) % 12], (0, 0))
        for s in np.linspace(0, W.L, 5)[:-1] + W.L / 8:
            warch(b, W, s, 1.2, 35.4, 38.2, DARK, 0.06, pointed=False, seg=3)
        wq(b, W, 0, W.L, 38.3, 38.8, WHITE_L, 0.08)
    parts.append(frustum(ngon(0, 0, R2 + 0.4, 12, rot), 38.8, ngon(0, 0, 10.0, 12, rot), 40.4, LEAD, 0, 0, top=False))
    # the lead dome, slightly raised, with twelve ribs
    nr, seg = 10, 24
    Rd, y0, Hd = 10.25, 40.2, 8.9
    th = np.linspace(0, math.acos(2.3 / Rd), nr + 1)
    prof = [(Rd * math.cos(t), y0 + Hd * math.sin(t) / math.sin(th[-1])) for t in th]
    dm = lathe(prof, LEAD, seg)
    dm.c = np.array([jit(LEAD, 0.03) for _ in range(len(dm.v))])
    parts.append(dm.R(0, rot, 0))
    rb = B()
    for k in range(12):
        a = rot + 2 * math.pi * k / 12
        d = np.array([math.cos(a), 0, math.sin(a)])
        t = np.array([-math.sin(a), 0, math.cos(a)]) * 0.22
        for j in range(nr):
            (r0, ya), (r1, yb) = prof[j], prof[j + 1]
            p0 = d * (r0 + 0.12) + np.array([0, ya, 0]); p1 = d * (r1 + 0.12) + np.array([0, yb, 0])
            rb.poly([p0 - t, p0 + t, p1 + t, p1 - t], LEAD_D if j % 2 else (0.48, 0.50, 0.53), d + np.array([0, 0.6, 0]))
    parts.append(rb.mesh())
    # Bernini's lantern
    yl = prof[-1][1] - 0.2
    lan = [prism(ngon(0, 0, 2.7, 12), yl, yl + 0.6, WHITE_L, top=WHITE_SH)]
    lr = ngon(0, 0, 2.0, 8, math.pi / 8)
    lan.append(prism(lr, yl + 0.6, yl + 3.4, WHITE, top=WHITE_SH))
    lb = B()
    for i in range(8):
        W = Wall(lr[i], lr[(i + 1) % 8], (0, 0))
        warch(lb, W, W.L / 2, 0.8, yl + 1.0, yl + 3.0, DARK, 0.04, pointed=False, seg=3)
    lan.append(lb.mesh())
    for i in range(8):                                                 # volutes / columns round the lantern
        a = math.pi / 8 + 2 * math.pi * i / 8
        lan.append(box(0.4, 2.8, 0.7, WHITE_L).R(0, -a, 0).T(2.25 * math.cos(a), yl + 0.6, 2.25 * math.sin(a)))
    lan.append(prism(ngon(0, 0, 2.45, 8, math.pi / 8), yl + 3.4, yl + 3.9, WHITE_L, top=WHITE_SH))
    lan.append(lathe([(2.2, yl + 3.9), (1.9, yl + 4.8), (1.2, yl + 5.7), (0.6, yl + 6.2), (0.35, yl + 6.4)], LEAD, seg=12))
    lan.append(cyl(0.35, 0.3, 0.6, GOLD, seg=8).T(0, yl + 6.4, 0))
    lan.append(sphere(0.5, GOLD, 10, 6).T(0, yl + 7.4, 0))
    lan.append(cyl(0.12, 0.03, 57.6 - (yl + 7.8), GOLD, seg=6).T(0, yl + 7.8, 0))
    parts.append(merge(lan))
    parts.append(b.mesh())
    return parts


# ═════════════════════════════════════════════════════════════════════════════
# THE CAMPANILE (1313)
# ═════════════════════════════════════════════════════════════════════════════
CX, CZ = 15.25, 10.9
CHX, CHZ = 4.35, 4.6                  # half sizes of the shaft (OSM 417908872: 8.7 × 9.3 m)
ORDERS = [24.0, 31.0, 38.0, 45.0, 52.0, 59.0, 66.0]


def campanile():
    parts = []
    b = B()
    base = [(9.4, 5.0), (21.0, 4.8), (21.2, 17.0), (9.5, 17.2)]           # OSM 418895856, hidden among the roofs
    parts.append(prism(base, FOUND, AISLE_H + 0.5, WHITE, top=WHITE_SH))
    parts.append(pyramid(base, AISLE_H + 0.5, AISLE_H + 2.3, TILE, CX, CZ + 0.2))
    for i in range(4):
        W = Wall(base[i], base[(i + 1) % 4], (CX, CZ))
        wstripes(b, W, 0, W.L, FLOOR, AISLE_H + 0.5, 1.1, 0.35)
        wq(b, W, 0, W.L, AISLE_H - 0.1, AISLE_H + 0.5, WHITE_L, 0.06)
        if W.n[0] > 0.5:                                                  # the side door and a window on the flank
            warch(b, W, W.L / 2, 2.6, FLOOR, FLOOR + 5.0, WOOD, 0.08, pointed=False)
            warch(b, W, W.L / 2, 2.0, 11.0, 18.5, GLASSC, 0.08)
    sq = rect(CX - CHX, CX + CHX, CZ - CHZ, CZ + CHZ)
    parts.append(prism(sq, AISLE_H, 66.0, WHITE, top=WHITE_SH))
    faces = [Wall(sq[i], sq[(i + 1) % 4], (CX, CZ)) for i in range(4)]
    for W in faces:
        wstripes(b, W, 0, W.L, AISLE_H, 66.0, 1.08, 0.54, off=0.03)      # the even black-and-white bands (OSM 0.54 m)
        for k in range(6):                                                # orders of windows: one light to six
            y0, y1 = ORDERS[k], ORDERS[k + 1]
            nl = k + 1
            gw = min(1.2 + 1.05 * (nl - 1), W.L - 1.4)
            yb, yt = y0 + 1.6, y1 - 1.2
            wq(b, W, W.L / 2 - gw / 2 - 0.35, W.L / 2 + gw / 2 + 0.35, yb - 0.4, yt + 0.3, WHITE_L, 0.06)
            lw = gw / nl
            for j in range(nl):
                s = W.L / 2 - gw / 2 + lw * (j + 0.5)
                warch(b, W, s, lw - 0.22, yb, yt, DARK, 0.09, pointed=False, seg=3)
            # corbelled cornice under the order: a row of small arches
            for s in np.linspace(0.35, W.L - 0.35, 12):
                warch(b, W, s, 0.5, y0 - 0.55, y0 - 0.1, WHITE_SH, 0.07, pointed=False, seg=2)
    for y in ORDERS[1:]:
        parts.append(box(2 * CHX + 0.5, 0.35, 2 * CHZ + 0.5, WHITE_L).T(CX, y - 0.35, CZ))
    # top: corbelled cornice, octagonal spire with four pinnacles, finial
    parts.append(box(2 * CHX + 0.9, 1.5, 2 * CHZ + 0.9, WHITE_L).T(CX, 66.0, CZ))
    parts.append(pyramid(ngon(CX, CZ, 3.6, 8, math.pi / 8), 67.5, 75.8, (0.83, 0.82, 0.80), CX, CZ))
    rb = B()                                                             # dark ribs of the spire
    for p in ngon(CX, CZ, 3.62, 8, math.pi / 8):
        d = np.array([p[0] - CX, 0, p[1] - CZ]); d /= np.linalg.norm(d)
        t = np.array([-d[2], 0, d[0]]) * 0.13
        a0 = np.array([p[0], 67.5, p[1]]); a1 = np.array([CX, 75.8, CZ])
        rb.poly([a0 - t, a0 + t, a1 + t * 0.3, a1 - t * 0.3], DARKB, d + np.array([0, 0.5, 0]))
    parts.append(rb.mesh())
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = CX + sx * (CHX - 0.45), CZ + sz * (CHZ - 0.45)
            parts.append(cyl(0.62, 0.62, 3.6, WHITE, seg=8).T(x, 67.5, z))
            parts.append(cyl(0.72, 0.02, 3.6, (0.83, 0.82, 0.80), seg=8).T(x, 71.1, z))
    parts.append(cyl(0.22, 0.12, 1.6, (0.83, 0.82, 0.80), seg=6).T(CX, 75.6, CZ))
    parts.append(sphere(0.3, GOLD, 8, 5).T(CX, 77.4, CZ))
    parts.append(cross(77.6, 4.2, 1.5, 0.12, IRON).T(CX, 0, CZ))
    parts.append(b.mesh())
    return parts


# ═════════════════════════════════════════════════════════════════════════════
# THE BAPTISTERY FAÇADE (under the choir, on Piazza San Giovanni)
# ═════════════════════════════════════════════════════════════════════════════
def baptistery():
    parts = []
    b = B()
    xl, xr = XC - 14.25, 14.45
    zl, zr = Z_CH - 0.5, Z_CH - 1.1
    parts.append(prism([(xl, zl), (xr, zr), (xr, zr + 1.0), (xl, zl + 1.0)], FOUND_E, BAP_TOP, WHITE, top=WHITE_SH))
    W = Wall((xr, zr), (xl, zl), (XC, 0))
    L = W.L
    S = lambda x: (xr - x) * L / (xr - xl)   # noqa: E731
    wq(b, W, 0, L, PSG, BAP_TOP, WHITE, 0.02)
    wstripes(b, W, 0, L, PSG, BAP_TOP, 1.15, 0.22, off=0.04)
    pil = [xr - 1.0, 5.0, -5.4, xl + 1.0]
    for x in pil:                                                         # the four great pilasters
        parts.append(box(2.0, BAP_TOP - FOUND_E + 0.8, 1.6, WHITE).R(0, -math.atan2(zr - zl, xr - xl), 0).T(x, FOUND_E, (zl + zr) / 2 - 0.7))
        Wp = Wall((x + 1.0, Z_CH - 2.25), (x - 1.0, Z_CH - 2.25), (x, 0))
        wstripes(b, Wp, 0, 2.0, PSG, BAP_TOP + 0.8, 0.9, 0.3, off=0.08)
        wq(b, Wp, 0, 2.0, BAP_TOP, BAP_TOP + 0.8, WHITE_L, 0.1)
        for y in (PSG + 9.0, PSG + 19.0):
            wq(b, Wp, 0, 2.0, y, y + 0.5, WHITE_L, 0.1)
    # three portals with pointed gables (rosso and white jambs), the central one wider
    for xm, w, ya in ((0.2, 5.0, PSG + 12.8), ((pil[0] + pil[1]) / 2, 4.2, PSG + 11.6), ((pil[2] + pil[3]) / 2, 4.2, PSG + 11.6)):
        s = S(xm)
        warch(b, W, s, w + 2.6, PSG, ya + 1.6, PINK, 0.06, pointed=False)
        warch(b, W, s, w + 1.2, PSG, ya + 0.6, WHITE_L, 0.08, pointed=False)
        warch(b, W, s, w, PSG, ya, DARK, 0.10, pointed=False)
        wq(b, W, s - w / 2, s + w / 2, PSG, ya - w / 2 - 1.2, WOOD, 0.12)
        b.poly([W.P(s - w / 2 - 1.5, ya + 1.2, 0.07), W.P(s + w / 2 + 1.5, ya + 1.2, 0.07), W.P(s, ya + 5.0 + (0.8 if w > 4.5 else 0), 0.07)], WHITE_L, W.N)
        wdisc(b, W, s, ya + 3.0, 0.75, PINK, 0.09, 10)
    # band of small hanging gables, cornices, the two two-light windows and the blind middle one
    for y in (PSG + 18.6, PSG + 21.6):
        wq(b, W, 0, L, y, y + 0.5, WHITE_L, 0.06)
    for x in np.arange(0.8, L - 0.5, 1.6):
        b.poly([W.P(x - 0.7, PSG + 19.1, 0.07), W.P(x + 0.7, PSG + 19.1, 0.07), W.P(x, PSG + 20.8, 0.07)], WHITE_L, W.N)
    for xm, blind in (((pil[0] + pil[1]) / 2, False), ((pil[1] + pil[2]) / 2, True), ((pil[2] + pil[3]) / 2, False)):
        s = S(xm)
        warch(b, W, s, 3.4, PSG + 22.4, PSG + 28.6, WHITE_L, 0.06)
        if blind:
            warch(b, W, s, 2.5, PSG + 22.8, PSG + 27.8, WHITE_SH, 0.08)
        else:
            for dx in (-0.65, 0.65):
                warch(b, W, s + dx, 1.0, PSG + 23.0, PSG + 27.4, GLASSC, 0.09)
        b.poly([W.P(s - 2.2, PSG + 26.6, 0.07), W.P(s + 2.2, PSG + 26.6, 0.07), W.P(s, PSG + 29.6, 0.07)], WHITE_L, W.N)
    wq(b, W, 0, L, BAP_TOP - 0.6, BAP_TOP, WHITE_L, 0.09)
    parts.append(b.mesh())
    return parts


# ═════════════════════════════════════════════════════════════════════════════
# SQUARES, STEPS
# ═════════════════════════════════════════════════════════════════════════════
OSM = json.loads(r"""{
"piazza":[[-28.0,40.7],[-16.2,38.7],[-16.1,62.3],[26.1,61.1],[26.7,26.9],[30.4,26.8],[30.2,17.7],[30.2,15.8],[43.3,15.4],[51.3,16.6],[52.8,42.9],[54.2,70.3],[52.3,75.8],[52.1,77.2],[51.2,77.0],[49.9,81.5],[49.3,84.6],[50.4,84.7],[49.3,89.5],[39.3,89.8],[36.9,90.0],[7.7,90.9],[1.7,90.0],[-3.9,89.3],[-10.2,88.1],[-22.1,85.1],[-21.7,81.0],[-22.8,76.5]],
"pjdq":[[51.3,16.6],[53.1,16.5],[53.1,17.4],[63.9,17.5],[63.5,16.0],[65.3,15.9],[65.4,16.9],[75.4,16.6],[75.5,15.7],[77.1,15.6],[77.2,16.5],[81.2,16.3],[81.0,13.2],[81.0,1.1],[80.7,1.1],[80.5,-3.0],[32.8,-0.9],[30.0,-0.7],[30.2,15.8],[43.3,15.4]],
"psg":[[-26.0,-46.0],[-31.6,-47.9],[-29.3,-49.0],[-24.8,-51.2],[-17.7,-55.0],[-11.9,-58.6],[-5.4,-63.8],[-1.3,-67.6],[2.2,-70.9],[4.2,-72.7],[6.8,-68.6],[18.0,-42.4],[14.4,-42.3],[-14.5,-41.2],[-11.3,-36.1],[-17.8,-36.1],[-20.2,-38.7],[-19.9,-39.8],[-21.4,-41.7]],
"scal":[[12.5,-50.2],[20.0,-31.6],[21.1,-29.4],[22.6,-27.2],[25.4,-24.2]]
}""")


def squares():
    parts = []
    parts.append(extrude([tuple(p) for p in OSM["piazza"]], -8.0, 0.02, PAVE, top_c=PAVE))
    parts.append(extrude([tuple(p) for p in OSM["pjdq"]], -8.0, 0.04, PAVE, top_c=PAVE))
    parts.append(extrude([tuple(p) for p in OSM["psg"]], PSG - 6.0, PSG + 0.02, PAVE_B, top_c=PAVE_B))
    # ground between the Duomo Nuovo and the choir, at the top of the Scalinata
    parts.append(extrude([(14.6, -26.3), (20.7, -26.6), (26.0, -24.6), (30.2, -24.0), (30.2, -0.7), (26.6, -0.7), (26.6, -20.2), (20.8, -20.2)],
                         -3.0, 0.03, PAVE, top_c=PAVE))
    # the Scalinata di Piazza San Giovanni: 50 steps from Piazza San Giovanni up to the Duomo Nuovo
    P = np.array(OSM["scal"])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    Ltot = float(seg.sum())
    n = 50
    sb = []
    for k in range(n):
        u = (k + 0.5) / n * Ltot
        i = int(np.searchsorted(np.cumsum(seg), u))
        i = min(i, len(seg) - 1)
        u0 = float(np.cumsum(seg)[i] - seg[i])
        p = P[i] + (P[i + 1] - P[i]) * (u - u0) / seg[i]
        d = (P[i + 1] - P[i]) / seg[i]
        y = PSG + (k + 1) * (-PSG) / n
        st = box(5.0, y - PSG + 2.0, Ltot / n + 0.05, SAGRATO if k % 2 else WHITE_SH).R(0, math.atan2(d[0], d[1]), 0).T(p[0], PSG - 2.0, p[1])
        sb.append(st)
    parts.append(merge(sb))
    # brick retaining walls along the Scalinata (OSM 397077635, 397077636)
    for a, c in (((19.0, -34.0), (25.0, -25.8)), ((29.8, -37.4), (30.2, -24.0))):
        d = np.array(c) - np.array(a)
        L = float(np.linalg.norm(d))
        parts.append(box(0.6, 4.5 - PSG, L, BRICK).R(0, math.atan2(d[0], d[1]), 0).T((a[0] + c[0]) / 2, PSG - 1.0, (a[1] + c[1]) / 2))
    return parts


# ═════════════════════════════════════════════════════════════════════════════
# THE DUOMO NUOVO (1339–1357, unfinished)
# ═════════════════════════════════════════════════════════════════════════════
MF0, MF1 = (28.6, -4.8), (85.4, -8.2)          # front line of the right aisle (Museo dell'Opera) along the square
PIERS = [39.3, 51.3, 63.1, 75.8]               # piers of the planned nave (OSM bumps of 1561093140 and of the Palazzo Reale)


def museo():
    parts = []
    b = B()
    ring = [MF0, MF1, (84.8, -16.9), (53.2, -15.0), (28.6, -14.2)]
    parts.append(prism(ring, FOUND, 18.6, BRICK, top=BRICK_D))
    # tiled roof: two slopes, ridge along the aisle
    rb = B()
    back0, back1 = (28.6, -14.2), (84.8, -16.9)
    r0 = ((MF0[0] + back0[0]) / 2, (MF0[1] + back0[1]) / 2)
    r1 = ((MF1[0] + back1[0]) / 2, (MF1[1] + back1[1]) / 2)
    rb.poly([(MF0[0], 18.6, MF0[1] + 0.4), (MF1[0], 18.6, MF1[1] + 0.4), (r1[0], 21.0, r1[1]), (r0[0], 21.0, r0[1])], TILE, np.array([0, 3.0, 1.0]))
    rb.poly([(back0[0], 18.6, back0[1] - 0.4), (back1[0], 18.6, back1[1] - 0.4), (r1[0], 21.0, r1[1]), (r0[0], 21.0, r0[1])], TILE, np.array([0, 3.0, -1.0]))
    rb.poly([(back0[0], 18.6, back0[1]), (MF0[0], 18.6, MF0[1]), (r0[0], 21.0, r0[1])], BRICK, np.array([-1.0, 0, 0]))
    parts.append(rb.mesh())
    # the arcade facing the square: striped piers, great round arches walled up in brick, windows in rows
    W = Wall(MF0, MF1, (60, -12))
    S = lambda x: (x - MF0[0]) * W.L / (MF1[0] - MF0[0])   # noqa: E731
    xs = [MF0[0] + 1.0] + PIERS + [81.6]
    for x in xs:
        s = S(x)
        p = W.P(s, 0)
        parts.append(box(2.1, 18.8 - FOUND, 1.0, WHITE).R(0, -math.atan2(W.t[1], W.t[0]), 0).T(p[0] + W.n[0] * 0.5, FOUND, p[2] + W.n[1] * 0.5))
        Wp = Wall(W.P(s - 1.05, 0, 1.0)[::2], W.P(s + 1.05, 0, 1.0)[::2], (60, -12))
        wstripes(b, Wp, 0, Wp.L, 0.0, 18.6, 1.3, 0.35, off=0.03)
        wq(b, Wp, -0.15, Wp.L + 0.15, 13.6, 14.4, WHITE_L, 0.06)              # capital
    for k in range(len(xs) - 1):
        s0, s1 = S(xs[k]) + 1.05, S(xs[k + 1]) - 1.05
        sm, r = (s0 + s1) / 2, (s1 - s0) / 2
        warc_band(b, W, sm, 14.2, r, r + 0.9, WHITE, 0.08, seg=12)
        for y0, y1 in ((3.0, 5.0), (7.5, 9.5), (11.5, 13.5)):
            for s in np.linspace(s0 + 1.6, s1 - 1.6, 3):
                wq(b, W, s - 0.55, s + 0.55, y0, y1, DARK, 0.05)
        warch(b, W, sm, 2.4, 14.6, 14.2 + r - 1.0, DARK, 0.05, pointed=False)
    wq(b, W, 0, W.L, 18.0, 18.6, WHITE_L, 0.06)
    parts.append(b.mesh())
    # the left side: engaged piers and the outline of the arches in the wall of the Palazzo Reale (z ≈ 16.4)
    lb = B()
    Wl = Wall((51.3, 16.2), (81.4, 16.0), (60, 30))
    Sl = lambda x: (x - 51.3) * Wl.L / (81.4 - 51.3)   # noqa: E731
    xl = [51.3, 63.9, 76.3, 81.4]
    for x in xl[:-1]:
        parts.append(box(2.1, 18.8 - FOUND, 1.2, WHITE).T(x + 1.0, FOUND, 15.8))
        Wp = Wall((x, 15.15), (x + 2.1, 15.15), (60, 30))
        wstripes(lb, Wp, 0, 2.1, 0.0, 18.6, 1.3, 0.35, off=0.03)
    # the front bay of the Palazzo Reale built over the left aisle: plastered, a tiled lean-to roof
    parts.append(prism(rect(51.3, 81.4, 16.2, 21.0), FOUND, 18.6, OCHRE, top=OCHRE))
    rb = B()
    rb.poly([(51.0, 18.6, 21.2), (81.6, 18.6, 21.2), (81.6, 19.8, 16.0), (51.0, 19.8, 16.0)], TILE, np.array([0, 3.0, 1.0]))
    rb.poly([(51.0, 18.6, 16.0), (81.6, 18.6, 16.0), (81.6, 19.8, 16.0), (51.0, 19.8, 16.0)], OCHRE, np.array([0, 0, -1.0]))
    parts.append(rb.mesh())
    for k in range(len(xl) - 1):
        s0, s1 = Sl(xl[k]) + 2.1, Sl(xl[k + 1])
        sm, r = (s0 + s1) / 2, (s1 - s0) / 2
        if r < 3:
            continue
        warc_band(lb, Wl, sm, 13.0, r, r + 0.8, WHITE, 0.45, seg=10)
        for s in np.linspace(s0 + 1.8, s1 - 1.8, 3):
            for y0 in (2.5, 6.5, 10.5):
                wq(lb, Wl, s - 0.6, s + 0.6, y0, y0 + 2.2, DARK, 0.45)
    parts.append(lb.mesh())
    # bases of the piers that were never built, left in the square
    for x in (39.3,):
        parts.append(box(2.4, 1.0, 2.4, WHITE_SH).T(x, -0.2, 15.0))
    return parts


def facciatone():
    """The free-standing façade of the Duomo Nuovo, its inner face to the square (−x), walkway on top."""
    parts = []
    b = B()
    x0, x1 = 81.6, 85.6                 # inner and outer faces
    zl, zr = -3.3, 16.3                 # the nave bay (OSM 1328188276)
    TOP = 36.0
    oz0, oz1 = 4.6, 8.6                 # the great window, open to the sky (two storeys)
    # the wall in pieces round the opening
    parts.append(prism(rect(x0, x1, zl, oz0), FOUND, TOP, BRICK, top=BRICK_D))
    parts.append(prism(rect(x0, x1, oz1, zr), FOUND, TOP, BRICK, top=BRICK_D))
    parts.append(prism(rect(x0, x1, oz0, oz1), FOUND, 17.2, BRICK, top=WHITE_L))
    parts.append(prism(rect(x0, x1, oz0, oz1), 33.6, TOP, BRICK, top=BRICK_D))
    parts.append(prism(rect(x0 - 0.4, x0 + 1.6, oz0, oz1), 23.6, 24.4, WHITE_L, top=WHITE_L))        # balcony
    for z in (oz0 + 1.3, oz1 - 1.3):
        parts.append(cyl(0.22, 0.2, 6.2, WHITE_L, seg=6).T(x0 + 0.6, 17.2, z))                        # slim columns
    # the aisle bay to the left (in the Palazzo Reale): lower wall with its pointed opening
    az0, az1 = 16.3, 27.0
    po0, po1 = 19.2, 24.2
    parts.append(prism(rect(x0 + 0.4, x1 - 0.4, az0, po0), FOUND, 24.0, BRICK, top=BRICK_D))
    parts.append(prism(rect(x0 + 0.4, x1 - 0.4, po1, az1), FOUND, 24.0, BRICK, top=BRICK_D))
    parts.append(prism(rect(x0 + 0.4, x1 - 0.4, po0, po1), FOUND, 13.0, BRICK, top=WHITE_L))
    parts.append(prism(rect(x0 + 0.4, x1 - 0.4, po0, po1), 21.6, 24.0, BRICK, top=BRICK_D))
    # marble facing of the inner face: striped up to 22 m, the great round arch in white round the window
    W = Wall((x0, zr), (x0, zl), (90, 6))            # s = zr - z
    Z = lambda z: zr - z                             # noqa: E731
    for za, zb, y1 in ((zl, oz0, 22.0), (oz1, zr, 22.0)):
        wq(b, W, Z(zb), Z(za), 0.0, y1, WHITE, 0.04)
        wstripes(b, W, Z(zb), Z(za), 0.0, y1, 1.25, 0.3, off=0.06)
    wq(b, W, Z(oz1), Z(oz0), 0.0, 17.2, WHITE, 0.04)
    wstripes(b, W, Z(oz1), Z(oz0), 0.0, 17.2, 1.25, 0.3, off=0.06)
    wq(b, W, Z(oz1) + 0.6, Z(oz0) - 0.6, 0.0, 13.2, (0.92, 0.92, 0.90), 0.08)        # the walled-up great door
    zm = (zl + zr) / 2
    R = 7.4
    ys = 24.0
    warc_band(b, W, Z(zm), ys, R, R + 0.5, WHITE_L, 0.07, seg=14)
    for (za, zb) in ((zl + 2.0, oz0), (oz1, zr - 2.0)):                              # white fields inside the arch
        wq(b, W, Z(zb), Z(za), 22.0, ys, WHITE, 0.05)
        wstripes(b, W, Z(zb), Z(za), 22.0, ys, 1.25, 0.3, off=0.06)
    sb = B()
    for k in range(14):                                                               # the lunette inside the arch
        a0, a1 = math.pi * k / 14, math.pi * (k + 1) / 14
        za, zb = zm + R * math.cos(a0), zm + R * math.cos(a1)
        for (zc0, zc1) in ((zl, oz0), (oz1, zr)):
            # clip each strip of the lunette to the solid parts beside the window
            z_lo, z_hi = min(za, zb), max(za, zb)
            lo, hi = max(z_lo, zc0), min(z_hi, zc1)
            if hi - lo < 0.05:
                continue
            def yat(z):
                c = max(-1.0, min(1.0, (z - zm) / R))
                return ys + R * math.sqrt(max(0.0, 1 - c * c))
            sb.poly([W.P(Z(lo), ys, 0.05), W.P(Z(hi), ys, 0.05), W.P(Z(hi), yat(hi), 0.05), W.P(Z(lo), yat(lo), 0.05)], WHITE, W.N)
    parts.append(sb.mesh())
    for z in (oz0 - 0.5, oz1 + 0.5):                                                  # white jambs of the window
        wq(b, W, Z(z) - 0.5, Z(z) + 0.5, 17.2, 33.6, WHITE_L, 0.08)
    wq(b, W, Z(zl), Z(zr), 22.0, 22.5, WHITE_L, 0.07)
    # inner face of the aisle bay: striped, white pointed arch
    Wa = Wall((x0 + 0.4, az1), (x0 + 0.4, az0), (90, 20))
    Za = lambda z: az1 - z                           # noqa: E731
    for za, zb in ((az0, po0), (po1, az1)):
        wq(b, Wa, Za(zb), Za(za), 0.0, 19.0, WHITE, 0.04)
        wstripes(b, Wa, Za(zb), Za(za), 0.0, 19.0, 1.25, 0.3, off=0.06)
    wq(b, Wa, Za(po1), Za(po0), 0.0, 13.0, WHITE, 0.04)
    for z in (po0 - 0.4, po1 + 0.4):
        wq(b, Wa, Za(z) - 0.4, Za(z) + 0.4, 13.0, 19.0, WHITE_L, 0.07)
    # the walkway on top: railing posts and rail
    rail = []
    za, zb = zl + 0.3, zr - 0.3
    for z in np.linspace(za, zb, 14):
        rail.append(box(0.06, 1.1, 0.06, IRON).T(x0 + 0.3, TOP, z))
        rail.append(box(0.06, 1.1, 0.06, IRON).T(x1 - 0.3, TOP, z))
    rail.append(box(0.05, 0.05, zb - za, IRON).T(x0 + 0.3, TOP + 1.05, (za + zb) / 2))
    rail.append(box(0.05, 0.05, zb - za, IRON).T(x1 - 0.3, TOP + 1.05, (za + zb) / 2))
    parts.append(merge(rail))
    parts.append(cyl(0.05, 0.03, 6.0, IRON, seg=4).T(83.6, TOP, 6.6))              # the lightning rod
    parts.append(b.mesh())
    return parts


def build():
    named = []
    named.append(("squares", merge(squares())))
    named.append(("platform", merge(platform())))
    named.append(("nave", merge(nave())))
    named.append(("transept", merge(transept())))
    named.append(("choir", merge(choir() + chapels())))
    named.append(("facade", merge(facade())))
    named.append(("dome", merge(dome())))
    named.append(("campanile", merge(campanile())))
    named.append(("baptistery", merge(baptistery())))
    named.append(("duomo_nuovo", merge(museo() + facciatone())))
    return named


if __name__ == "__main__":
    named = build()
    OUT.mkdir(parents=True, exist_ok=True)
    tris, size = write_glb(OUT / "model.glb", named)
    allv = np.vstack([m.v for _, m in named])
    print(f"triangles {tris}  bytes {size}  extents x {allv[:, 0].min():.1f}..{allv[:, 0].max():.1f}  "
          f"y {allv[:, 1].min():.1f}..{allv[:, 1].max():.1f}  z {allv[:, 2].min():.1f}..{allv[:, 2].max():.1f}")
    for n, m in named:
        print(f"  {n:12s} {m.tris}")
    mp = OUT / "meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text("utf-8"))
        meta["triangles"] = int(tris)
        mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", "utf-8", newline="\n")
