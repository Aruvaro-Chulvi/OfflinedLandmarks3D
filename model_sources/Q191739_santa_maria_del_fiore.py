"""
Florence Cathedral — Cattedrale di Santa Maria del Fiore (Q191739), with Giotto's Campanile and the Baptistery of
San Giovanni on the Piazza del Duomo and Piazza San Giovanni, Florence — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monuments: the cathedral by Arnolfo di Cambio (begun 1296, died 1302), Francesco Talenti and the commission of
1364–1367 (tribunes), Filippo Brunelleschi (dome 1420–1436, lantern finished 1461, died 1446), the neo-Gothic
façade by Emilio De Fabris (1876–1887, died 1883); the campanile by Giotto, Andrea Pisano and Francesco Talenti
(1334–1359); the baptistery (11th–12th c.). Public domain.

What is modelled:
- Brunelleschi's dome: the octagonal cloister vault of red tiles with its eight white marble ribs, profiled as a
  pointed arc ("quarto acuto": corner diagonal 54.8 m divided in four, arc radius 3/4 of it), springing at 55 m and
  closing at 92.5 m round the 6 m ring of the lantern; the octagonal drum (41–55 m) with a round window in each
  face, marble panels, white corner pilasters and the band of bare pietra forte under the dome, with the only
  finished stretch of the gallery (ballatoio) on the south-east face; the marble lantern with its eight
  buttresses, arched openings, conical roof, the gilded ball and the cross at 114.5 m.
- The crossing octagon, the three tribunes (north, south, east) with their ring of five chapels, lean-to roofs and
  the inner apse with its tiled half-dome, and the four semicircular "tribune morte" (exedrae) on the diagonal
  faces of the octagon with their small half-domes.
- The nave and aisles: aisle walls to 22.5 m with the polychrome marble facing (white Carrara, green Prato, pink
  Maremma) in framed panels, the tall Gothic windows, the attic band, the clerestory with its oculi, the tiled
  gabled roof (ridge 45 m), the side doors (Porta dei Canonici, Porta della Mandorla, Porta del Campanile).
- The 19th-century façade: the three portals with their gables and gold mosaic lunettes, the rose window and the
  two side oculi, the niches of the gallery of the apostles, the buttress pillars with their pinnacles, the central
  pediment with the tondo; panels in the three marbles.
- Giotto's Campanile (14.45 m square, 84.7 m): the polygonal corner buttresses, the storey with the hexagonal
  reliefs, the lozenges, the niches with statues, the two storeys of two-light windows, the tall storey of
  three-light windows with its gable, the corbelled cornice, the parapet of the terrace and its low tiled roof.
- The Baptistery: the octagon (34 m across the faces) with its green-and-white geometry — striped corner pilasters,
  the panelled ground order with the three bronze doors (the Gates of Paradise facing the cathedral), the three
  round arches per face with their windows, the striped attic — the white pyramidal roof with its lantern, ball
  and cross, and the rectangular scarsella on the west side.
- The paved Piazza del Duomo and Piazza San Giovanni (OpenStreetMap multipolygons) and the marble platform
  (sagrato) along the cathedral.
- Not modelled: the Loggia del Bigallo, the Museo dell'Opera and the houses round the square, interiors, statues
  (but for simple figures in the campanile niches), the stairs and the stone benches round the cathedral.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 43768260 (outline) and its building:parts 397848200 (dome, octagon 52.7 m across the
  faces), 756472868 (drum), 398015279 (lantern), 358335221 + 756472867 (central nave, 21.6 m wide),
  398010693–398010699 (tribune cores and the four exedrae, Ø 13.6 m); way 251650632 (campanile, 14.6 × 14.3 m,
  with its top part 251650638 and the balustrade 303998609 at 80 m); way 166821303 (baptistery, 34 m across the
  faces) with its parts 252113556–252113558; relations 310421 (Piazza del Duomo) and 310423 (Piazza San Giovanni).
- Heights: it.wikipedia — the dome springs at about 55 m, drum 13 m, external diameter 54.8 m, lantern 21 m, total
  114.5 m (en.wikipedia), terrace at the foot of the lantern 91 m; nave vaults springing at 23 m, extrados ≈ 45 m
  (OSM ridge 45 m); campanile 84.7 m, 14.45 m square. Storeys of the campanile, the levels of the tribunes,
  exedrae, clerestory and façade (central gable ≈ 50 m, aisle sections ≈ 33.5 m) and of the baptistery (orders
  at 11, 20.5 and 26 m, roof to 31 m, lantern to 36.8 m) were estimated on Wikimedia Commons photos scaled by the
  OSM widths (±10 %).

Axes (docs/MODEL_SPEC.md): +Y up, +Z points to heading 271.4° (the façade of the cathedral faces west, 1.4° north of
it), +X to 181.4° (south: the campanile stands at +X). Origin on the ground under the centre of the dome
(the centre of the lantern of OSM part 398015279); the façade is at z = 108, the baptistery centred at z = 152.7.

    python model_sources/Q191739_santa_maria_del_fiore.py   -> models/Q191739/model.glb (+ triangles in meta.json)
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

OUT = ROOT / "models" / "Q191739"
rng = np.random.default_rng(1436)

# ── Colours ──────────────────────────────────────────────────────────────────
WHITE = (0.925, 0.91, 0.865)      # Carrara marble
WHITE_L = (0.95, 0.94, 0.905)     # cornices, ribs, lantern
WHITE_SH = (0.80, 0.785, 0.74)    # reveals
GREEN = (0.24, 0.31, 0.28)        # Prato serpentine
PINK = (0.87, 0.67, 0.63)         # Maremma marble
TILE = (0.70, 0.35, 0.22)
TILE_D = (0.60, 0.29, 0.18)
FORTE = (0.60, 0.51, 0.40)        # bare pietra forte under the dome
DARK = (0.11, 0.11, 0.12)
GLASSC = (0.20, 0.22, 0.26)
GOLD = (0.86, 0.69, 0.30)
BRONZE = (0.45, 0.35, 0.18)
WOOD = (0.33, 0.22, 0.14)
STATUE = (0.83, 0.81, 0.76)
PAVE = (0.63, 0.61, 0.57)
SAGRATO = (0.84, 0.82, 0.78)
LEADC = (0.55, 0.57, 0.60)
FOUND = -3.0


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
    if pointed:                                       # two arcs of radius R meeting at the apex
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


def wgrid(b, W, s0, s1, y0, y1, nx, ny, col=GREEN, f=0.32, off=0.035, inner=None, inset=0.9, every=2):
    """Framed marble panels: a grid of green strips over the white wall, pink insets in some cells."""
    xs = np.linspace(s0, s1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    for y in ys:
        wq(b, W, s0, s1, y - f / 2, y + f / 2, col, off)
    for x in xs:
        wq(b, W, x - f / 2, x + f / 2, y0, y1, col, off)
    if inner is not None:
        for i in range(nx):
            for j in range(ny):
                if (i + j) % every == 0:
                    a, c = xs[i] + inset, xs[i + 1] - inset
                    d, e = ys[j] + inset, ys[j + 1] - inset
                    if c > a and e > d:
                        wq(b, W, a, c, d, e, inner, off)


def ring_walls(b, ring, y0, y1, col, inside=(0.0, 0.0)):
    out = []
    n = len(ring)
    for i in range(n):
        W = Wall(ring[i], ring[(i + 1) % n], inside)
        wq(b, W, 0, W.L, y0, y1, col, 0.0)
        out.append(W)
    return out


def prism(ring, y0, y1, col, top=None):
    return extrude([tuple(p) for p in ring], y0, y1, col, top_c=top)


def slab(sil, z0, z1, col, side, xoff=0.0):
    """A prism from an outline in the (x, y) plane (a façade silhouette, may be concave), from z0 to z1."""
    pts, tris = triangulate([(x + xoff, y) for x, y in sil])
    v = [(p[0], p[1], z1) for p in pts] + [(p[0], p[1], z0) for p in pts]
    n = len(pts)
    f = [tuple(t) for t in tris] + [(a + n, c + n, b_ + n) for a, b_, c in tris]
    m = Mesh(v, f, col)
    # make the front face +z
    vv = m.v[m.f[0]]
    if np.cross(vv[1] - vv[0], vv[2] - vv[0])[2] < 0:
        m.f = m.f[:, ::-1]
    sb = B()
    for i in range(n):
        j = (i + 1) % n
        a, c = pts[i], pts[j]
        d = c - a
        nrm = np.array([d[1], -d[0], 0.0])
        sgn = 1.0 if ring_area(pts) > 0 else -1.0
        sb.poly([(a[0], a[1], z1), (c[0], c[1], z1), (c[0], c[1], z0), (a[0], a[1], z0)], side, nrm * sgn)
    return merge([m, sb.mesh()])


def octagon(cx, cz, R, rot=math.pi / 8):
    return [(cx + R * math.cos(rot + k * math.pi / 4), cz + R * math.sin(rot + k * math.pi / 4)) for k in range(8)]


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


# ═════════════════════════════════════════════════════════════════════════════
# THE CATHEDRAL
# ═════════════════════════════════════════════════════════════════════════════
XC = -0.5                    # axis of the nave (OSM: aisles −22.7 … 21.5)
AW, NW = 22.1, 10.8          # half-widths: aisle walls, clerestory
Z_CROSS, Z_FAC, Z_FRONT = 26.3, 106.5, 108.0
AISLE_H, ATTIC_H, CLER_H, RIDGE = 22.5, 26.5, 39.0, 45.0
OCT_R = 28.45                # crossing octagon, circumradius (faces at 26.3)
DRUM_R, DRUM0, DRUM1, DOME0 = 28.0, 41.0, 52.5, 55.0
DOME_D = 54.8


def nave():
    parts = []
    b = B()
    # aisle block and clerestory block
    aisle = [(XC - AW, Z_CROSS), (XC + AW, Z_CROSS), (XC + AW, Z_FAC), (XC - AW, Z_FAC)]
    parts.append(prism(aisle, FOUND, AISLE_H, WHITE, top=WHITE_SH))
    attic = [(XC - AW + 0.3, Z_CROSS), (XC + AW - 0.3, Z_CROSS), (XC + AW - 0.3, Z_FAC), (XC - AW + 0.3, Z_FAC)]
    parts.append(prism(attic, AISLE_H, ATTIC_H, WHITE, top=TILE_D))
    cler = [(XC - NW, Z_CROSS), (XC + NW, Z_CROSS), (XC + NW, Z_FAC), (XC - NW, Z_FAC)]
    parts.append(prism(cler, ATTIC_H, CLER_H, WHITE, top=TILE_D))
    # cornices
    for half, y, h, d in ((AW, AISLE_H - 0.2, 1.0, 0.5), (AW - 0.3, ATTIC_H - 0.3, 0.6, 0.35), (NW, CLER_H - 0.3, 0.9, 0.55)):
        for sgn in (-1, 1):                          # ledges along the two flanks only
            parts.append(box(d + 0.6, h, Z_FAC - Z_CROSS, WHITE_L).T(XC + sgn * (half + d / 2 - 0.3), y, (Z_CROSS + Z_FAC) / 2))
    # gabled roof
    ye = CLER_H + 0.6
    for sgn in (-1, 1):
        xo = XC + sgn * (NW + 0.6)
        b.poly([(xo, ye, Z_CROSS), (xo, ye, Z_FAC), (XC, RIDGE, Z_FAC), (XC, RIDGE, Z_CROSS)], TILE, np.array([sgn * 1.0, 2.0, 0]))
    b.poly([(XC - NW - 0.6, ye, Z_FAC), (XC + NW + 0.6, ye, Z_FAC), (XC, RIDGE, Z_FAC)], WHITE, np.array([0, 0, 1.0]))
    # flanks
    bays = np.linspace(Z_CROSS + 2.0, Z_FAC - 2.0, 5)
    for sgn in (-1, 1):
        W = Wall((XC + sgn * AW, Z_CROSS), (XC + sgn * AW, Z_FAC), (XC, 60))
        s_of = lambda z: (z - Z_CROSS) if W.t[1] > 0 else (Z_FAC - z)  # noqa: E731
        L = W.L
        wq(b, W, 0, L, 0.0, 1.6, GREEN, 0.03)                         # plinth band
        wgrid(b, W, 0.0, L, 1.6, AISLE_H - 0.4, 24, 5, inner=PINK, every=3)
        wq(b, W, 0, L, 9.0, 9.5, PINK, 0.05)
        for k in range(4):                                           # four bays, a tall window in each
            zc = (bays[k] + bays[k + 1]) / 2
            s = s_of(zc)
            wq(b, W, s - 2.3, s + 2.3, 8.5, 21.0, WHITE_L, 0.06)
            warch(b, W, s, 2.5, 10.0, 20.4, GLASSC, 0.09)
            wq(b, W, s - 0.12, s + 0.12, 10.0, 18.6, WHITE_L, 0.11)  # mullion
        for z in bays:                                               # buttress strips between bays
            s = s_of(z)
            wq(b, W, s - 0.9, s + 0.9, 0, AISLE_H - 0.3, WHITE_L, 0.07)
            wq(b, W, s - 0.35, s + 0.35, 0, AISLE_H - 0.3, GREEN, 0.09)
        # side doors: Porta dei Canonici (south) / della Mandorla (north) near the crossing, del Campanile (south)
        doors = [(Z_CROSS + 13.0, 5.0)] + ([(Z_FAC - 12.0, 4.0)] if sgn > 0 else [(Z_FAC - 12.0, 3.6)])
        for z, w in doors:
            s = s_of(z)
            wq(b, W, s - w * 0.9, s + w * 0.9, 0, w * 2.2, WHITE_L, 0.12)
            b.poly([W.P(s - w * 0.95, w * 2.2, 0.13), W.P(s + w * 0.95, w * 2.2, 0.13), W.P(s, w * 3.2, 0.13)], PINK, W.N)
            warch(b, W, s, w * 0.75, 0.0, w * 1.85, WOOD, 0.16, pointed=True)
            wdisc(b, W, s, w * 1.55, w * 0.25, GOLD, 0.17, 10)
        # attic: small rectangular openings
        Wa = Wall((XC + sgn * (AW - 0.3), Z_CROSS), (XC + sgn * (AW - 0.3), Z_FAC), (XC, 60))
        wq(b, Wa, 0, L, ATTIC_H - 1.2, ATTIC_H - 0.9, GREEN, 0.03)
        for s in np.arange(1.5, L - 1.0, 2.6):
            wq(b, Wa, s - 0.45, s + 0.45, 23.9, 25.2, DARK, 0.04)
        # clerestory: panels and an oculus per bay
        Wc = Wall((XC + sgn * NW, Z_CROSS), (XC + sgn * NW, Z_FAC), (XC, 60))
        wgrid(b, Wc, 0.0, L, ATTIC_H + 0.2, CLER_H - 0.4, 20, 3, inner=PINK, every=4)
        for k in range(4):
            zc = (bays[k] + bays[k + 1]) / 2
            s = s_of(zc)
            wring(b, Wc, s, 33.0, 1.5, 2.4, WHITE_L, 0.06)
            wring(b, Wc, s, 33.0, 2.4, 2.75, GREEN, 0.06)
            wdisc(b, Wc, s, 33.0, 1.5, GLASSC, 0.07)
    parts.append(b.mesh())
    return parts


def facade():
    """The 19th-century façade (De Fabris): a slab in front of the nave, its silhouette and decoration."""
    parts = []
    b = B()
    z0, z1 = Z_FAC - 0.2, Z_FRONT - 0.6       # slab; pillars and portals come forward to Z_FRONT
    sil = [(-22.1, FOUND), (22.1, FOUND), (22.1, 36.0), (19.6, 36.0), (19.6, 33.5), (13.2, 33.5), (13.2, 46.5),
           (10.5, 46.5), (10.5, 44.5), (0.0, 49.8), (-10.5, 44.5), (-10.5, 46.5), (-13.2, 46.5), (-13.2, 33.5),
           (-19.6, 33.5), (-19.6, 36.0), (-22.1, 36.0)]
    parts.append(slab(sil, z0, z1, WHITE, WHITE_L, XC))
    W = Wall((XC - 30, z1), (XC + 30, z1), (XC, 0))         # front plane, s = x − XC + 30
    S = lambda x: x + 30  # noqa: E731
    # pillars: corner (±19.6…22.1) and central (±10.5…13.2), coming forward
    for sgn in (-1, 1):
        for xa, xb, top in ((19.6, 22.1, 36.0), (10.5, 13.2, 46.5)):
            xm = sgn * (xa + xb) / 2 + XC
            w = xb - xa
            parts.append(box(w + 0.3, top - FOUND, 0.6, WHITE).T(xm, FOUND, z1 + 0.3))
            parts.append(box(w + 0.6, 0.6, 0.9, WHITE_L).T(xm, top - 0.6, z1 + 0.3))
            # pinnacle (tabernacle) on top
            parts.append(cyl(w * 0.42, 0.05, 4.5 if top > 40 else 3.8, WHITE_L, seg=8).T(xm, top, z1 + 0.3))
            Wp = Wall((xm - 5, z1 + 0.6), (xm + 5, z1 + 0.6), (xm, 0))
            sp = lambda x: x - xm + 5  # noqa: E731
            for y0, y1 in ((2, 9), (11, 19), (21, 30)) + (((32.5, 42.5),) if top > 40 else ()):
                wq(b, Wp, sp(xm) - w / 2 + 0.35, sp(xm) + w / 2 - 0.35, y0, y1, GREEN, 0.03)
                wq(b, Wp, sp(xm) - w / 2 + 0.6, sp(xm) + w / 2 - 0.6, y0 + 0.3, y1 - 0.3, PINK if y0 < 20 else WHITE, 0.05)
                warch(b, Wp, sp(xm), w * 0.45, y0 + 1.2, y1 - 0.8, DARK, 0.07)
                wq(b, Wp, sp(xm) - 0.25, sp(xm) + 0.25, y0 + 1.3, y0 + 2.9, STATUE, 0.09)
    # horizontal bands across the front
    for y, col, h in ((1.8, GREEN, 0.5), (9.6, PINK, 0.5), (19.8, GREEN, 0.45), (23.0, WHITE_L, 0.7), (31.2, GREEN, 0.4)):
        wq(b, W, S(XC - 22.1), S(XC + 22.1), y, y + h, col, 0.04)
    wq(b, W, S(XC - 10.5), S(XC + 10.5), 43.0, 43.6, GREEN, 0.04)
    # panels between the openings
    for sgn in (-1, 1):
        a, c = sorted((XC + sgn * 13.2, XC + sgn * 19.6))
        wgrid(b, W, S(a), S(c), 2.3, 9.6, 3, 2, inner=PINK, every=2)
        wgrid(b, W, S(a), S(c), 24.0, 31.0, 3, 2, inner=PINK, every=2)
    wgrid(b, W, S(XC - 10.5), S(XC + 10.5), 34.6, 42.8, 6, 2, inner=PINK, every=3)
    # portals: central and the two side ones (gabled frames, gold mosaic lunettes, bronze doors)
    for xm, w, hd, gable in ((XC, 6.0, 8.6, 21.5), (XC - 16.4, 3.8, 6.4, 16.8), (XC + 16.4, 3.8, 6.4, 16.8)):
        fw = w + 2.6
        yt = hd + w * 0.55 + 1.6                     # top of the arch
        hw = fw / 2 + 0.5
        parts.append(slab([(-hw, 0), (hw, 0), (hw, yt - 0.2), (0, gable + 0.3), (-hw, yt - 0.2)], z1 - 0.1, z1 + 1.0, WHITE, WHITE_L, xm))
        Wf = Wall((xm - 10, z1 + 1.0), (xm + 10, z1 + 1.0), (xm, 0))
        s = 10.0
        b.poly([Wf.P(s - fw / 2 - 0.5, yt - 0.2, 0.03), Wf.P(s + fw / 2 + 0.5, yt - 0.2, 0.03), Wf.P(s, gable, 0.03)], PINK, Wf.N)
        b.poly([Wf.P(s - fw / 2 + 0.6, yt + 0.4, 0.06), Wf.P(s + fw / 2 - 0.6, yt + 0.4, 0.06), Wf.P(s, gable - 1.6, 0.06)], WHITE_L, Wf.N)
        wdisc(b, Wf, s, yt + (gable - yt) * 0.38, 0.9 if w > 5 else 0.6, GOLD, 0.08, 12)
        warch(b, Wf, s, fw - 0.4, 0, yt, WHITE_SH, 0.05, pointed=True)
        warch(b, Wf, s, w + 0.4, hd, yt - 0.8, GOLD, 0.08, pointed=True)          # mosaic lunette
        wq(b, Wf, s - w / 2, s + w / 2, 0, hd, BRONZE if w > 5 else WOOD, 0.08)
        wq(b, Wf, s - fw / 2 + 0.2, s - w / 2 - 0.2, 0, hd + 1.5, PINK, 0.07)
        wq(b, Wf, s + w / 2 + 0.2, s + fw / 2 - 0.2, 0, hd + 1.5, PINK, 0.07)
    # rose window and the two aisle oculi
    wring(b, W, S(XC), 30.6, 3.2, 4.2, PINK, 0.05, 20)
    wring(b, W, S(XC), 30.6, 4.2, 4.6, GREEN, 0.05, 20)
    wdisc(b, W, S(XC), 30.6, 3.2, GLASSC, 0.06, 18)
    wring(b, W, S(XC), 30.6, 1.0, 1.25, WHITE_L, 0.07, 12)
    for k in range(8):
        a = k * math.pi / 4
        wq(b, W, S(XC) + 1.2 * math.cos(a) - 0.1, S(XC) + 1.2 * math.cos(a) + 0.1, 30.6 + 1.2 * math.sin(a) - 0.1, 30.6 + 1.2 * math.sin(a) + 0.1, WHITE_L, 0.07)
    for sgn in (-1, 1):
        xo = XC + sgn * 16.4
        wring(b, W, S(xo), 21.6, 1.8, 2.5, PINK, 0.05)
        wdisc(b, W, S(xo), 21.6, 1.8, GLASSC, 0.06)
        # two-light windows above
        for dx in (-1.3, 1.3):
            warch(b, W, S(xo + dx), 1.4, 25.0, 30.2, DARK, 0.06)
    # gallery of the apostles: a row of niches with statues over the central portal zone
    for k in range(12):
        x = XC - 9.6 + k * (19.2 / 11)
        if abs(x - XC) < 2.0:
            continue
        warch(b, W, S(x), 1.25, 23.9, 28.8, DARK, 0.06)
        wq(b, W, S(x) - 0.28, S(x) + 0.28, 24.2, 26.6, STATUE, 0.08)
    # Madonna tabernacle above the rose, and the tondo in the pediment
    warch(b, W, S(XC), 2.0, 36.5, 41.8, DARK, 0.06)
    wq(b, W, S(XC) - 0.45, S(XC) + 0.45, 36.8, 40.0, STATUE, 0.08)
    wdisc(b, W, S(XC), 46.4, 1.4, GOLD, 0.06, 14)
    wring(b, W, S(XC), 46.4, 1.4, 1.8, PINK, 0.06)
    # row of small gables (the crest) on the aisle sections and the pediment edge
    for sgn in (-1, 1):
        for k in range(5):
            x = XC + sgn * (13.8 + k * 1.3)
            b.poly([W.P(S(x) - 0.55, 33.5, 0.0), W.P(S(x) + 0.55, 33.5, 0.0), W.P(S(x), 34.9, 0.0)], WHITE_L, W.N)
        b.poly([W.P(S(XC), 49.8, 0.05), W.P(S(XC + sgn * 10.5), 44.5, 0.05), W.P(S(XC + sgn * 10.5), 44.1, 0.05), W.P(S(XC), 49.35, 0.05)], GREEN, W.N)
    parts.append(cross(49.8, 2.0, 1.1, 0.22, GOLD).T(XC, 0, z1))
    parts.append(b.mesh())
    return parts


def octagon_body():
    """Crossing octagon, drum, gallery stretch, dome with ribs, lantern."""
    parts = []
    b = B()
    ring = octagon(0, 0, OCT_R)
    parts.append(prism(ring, FOUND, DRUM0 - 0.8, WHITE, top=WHITE_SH))
    parts.append(prism(octagon(0, 0, OCT_R + 0.5), DRUM0 - 0.8, DRUM0, WHITE_L, top=WHITE_SH))
    Wo = ring_walls(B(), ring, 0, 1, WHITE)   # just the planes
    for W in Wo:
        wgrid(b, W, 0.8, W.L - 0.8, 24.0, DRUM0 - 1.2, 6, 3, inner=PINK, every=3)
    drum = octagon(0, 0, DRUM_R)
    parts.append(prism(drum, DRUM0, DRUM1, WHITE, top=WHITE_SH))
    parts.append(prism(octagon(0, 0, DRUM_R + 0.4), DRUM1, DRUM1 + 0.7, WHITE_L, top=WHITE_SH))
    parts.append(prism(octagon(0, 0, DRUM_R - 0.2), DRUM1 + 0.7, DOME0, FORTE, top=FORTE))
    parts.append(prism(octagon(0, 0, DRUM_R + 0.15), DOME0 - 0.5, DOME0, WHITE_L, top=WHITE_L))
    for k, W in enumerate(ring_walls(B(), drum, 0, 1, WHITE)):
        s = W.L / 2
        wgrid(b, W, 1.6, W.L - 1.6, DRUM0 + 0.6, DRUM1 - 0.4, 6, 2, inner=PINK, every=3)
        wq(b, W, 0, 1.6, DRUM0, DRUM1, WHITE_L, 0.05)                 # corner pilasters
        wq(b, W, W.L - 1.6, W.L, DRUM0, DRUM1, WHITE_L, 0.05)
        wring(b, W, s, 46.8, 2.3, 3.4, WHITE_L, 0.07, 18)
        wring(b, W, s, 46.8, 3.4, 3.75, GREEN, 0.07, 18)
        wdisc(b, W, s, 46.8, 2.3, GLASSC, 0.08, 16)
        # putlog holes in the bare band
        Wf = Wall(W.p0 * (DRUM_R - 0.2) / DRUM_R, (W.p0 + W.t * W.L) * (DRUM_R - 0.2) / DRUM_R)
        for x in np.linspace(2.5, Wf.L - 2.5, 7):
            wq(b, Wf, x - 0.2, x + 0.2, 53.6, 54.0, DARK, 0.03)
    # the only finished gallery (ballatoio, Baccio d'Agnolo, 1507–1515) on the south-east face
    for i in range(8):
        a, c = np.array(drum[i]), np.array(drum[(i + 1) % 8])
        mid = (a + c) / 2
        if mid[0] > 5 and mid[1] < -5:               # +x south, −z east
            W = Wall(a, c)
            parts.append(merge([
                box(W.L, 0.7, 1.6, WHITE_L).T(0, DRUM1 + 0.7, 0),
                box(W.L, 0.5, 1.8, WHITE_L).T(0, DOME0 - 0.6, 0)]).R(0, -math.atan2(W.t[1], W.t[0]), 0).T((mid + W.n * 0.6)[0], 0, (mid + W.n * 0.6)[1]))
            for x in np.linspace(0.8, W.L - 0.8, 14):
                warch(b, W, x, 0.9, DRUM1 + 1.4, DOME0 - 0.7, DARK, 1.25, pointed=False, seg=3)
    # ── the dome: cloister vault on a pointed profile ──
    D = DOME_D
    cxo, Rr = -D / 4, 3 * D / 4
    th_max = math.acos((3.0 - cxo) / Rr)
    nr = 26
    th = np.linspace(0, th_max, nr + 1)
    Rc = cxo + Rr * np.cos(th)
    Y = DOME0 + Rr * np.sin(th)
    phis = [math.pi / 8 + k * math.pi / 4 for k in range(8)]
    dv, df, dc = [], [], []
    for j in range(nr):
        cj = jit(TILE, 0.025) if j % 4 else jit(tuple(0.94 * np.array(TILE)), 0.02)
        for k in range(8):
            p = [(Rc[jj] * math.cos(phis[kk % 8]), Y[jj], Rc[jj] * math.sin(phis[kk % 8])) for jj, kk in ((j, k), (j, k + 1), (j + 1, k + 1), (j + 1, k))]
            o = len(dv)
            dv += p
            dc += [cj] * 4
            df += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    dome = Mesh(np.array(dv), np.array(df), np.array(dc))
    mid = np.mean(dome.v, 0)
    # wind outward
    vv = dome.v[dome.f]
    nn = np.cross(vv[:, 1] - vv[:, 0], vv[:, 2] - vv[:, 0])
    outw = (vv.mean(1) - np.array([0, DOME0 - 20, 0]))
    flip = np.sum(nn * outw, 1) < 0
    dome.f[flip] = dome.f[flip][:, ::-1]
    parts.append(dome)
    # ribs
    rb = B()
    for k in range(8):
        ph = phis[k]
        dr = np.array([math.cos(ph), 0, math.sin(ph)])
        pl = np.array([math.cos(phis[k - 1]), 0, math.sin(phis[k - 1])])
        pr = np.array([math.cos(phis[(k + 1) % 8]), 0, math.sin(phis[(k + 1) % 8])])
        prev = None
        for j in range(nr + 1):
            C = np.array([Rc[j] * dr[0], Y[j], Rc[j] * dr[2]])
            eL = Rc[j] * pl + np.array([0, Y[j], 0]) - C; eL[1] = 0; eL /= np.linalg.norm(eL)
            eR = Rc[j] * pr + np.array([0, Y[j], 0]) - C; eR[1] = 0; eR /= np.linalg.norm(eR)
            nrm = np.array([math.cos(th[j]) * dr[0], math.sin(th[j]), math.cos(th[j]) * dr[2]])
            w = 1.2 - 0.45 * j / nr
            h = 0.55 - 0.15 * j / nr
            sec = [C + eL * w - nrm * 0.05, C + eL * w * 0.8 + nrm * h, C + nrm * (h + 0.15), C + eR * w * 0.8 + nrm * h, C + eR * w - nrm * 0.05]
            if prev is not None:
                for q in range(4):
                    a0, a1, b1, b0 = prev[q], prev[q + 1], sec[q + 1], sec[q]
                    out = (a0 + a1 + b0 + b1) / 4 - np.array([0, DOME0 - 20, 0])
                    rb.poly([a0, a1, b1, b0], WHITE_L, out)
            prev = sec
    parts.append(rb.mesh())
    # ── lantern (Michelozzo after Brunelleschi's design) ──
    y0 = Y[-1] - 0.4
    lan = []
    lan.append(prism(octagon(0, 0, 4.4), y0, y0 + 1.6, WHITE_L, top=WHITE_SH))      # terrace ring
    yb = y0 + 1.6
    lan.append(prism(octagon(0, 0, 3.1), yb, yb + 9.0, WHITE, top=WHITE_SH))
    lb = B()
    for W in ring_walls(B(), octagon(0, 0, 3.1), 0, 1, WHITE):
        warch(lb, W, W.L / 2, 1.1, yb + 1.2, yb + 7.6, DARK, 0.05, pointed=False)
    lan.append(lb.mesh())
    for k in range(8):                                                                   # buttresses with volutes
        ph = phis[k]
        bt = B()
        r0, r1 = 3.0, 5.6
        prof = [(r0, yb), (r1, yb), (r1, yb + 1.8), (4.4, yb + 4.0), (3.9, yb + 7.5), (3.5, yb + 9.4), (r0, yb + 9.4)]
        t = np.array([-math.sin(ph), 0, math.cos(ph)])
        d = np.array([math.cos(ph), 0, math.sin(ph)])
        hw = 0.42
        Lp = [d * r + np.array([0, y, 0]) - t * hw for r, y in prof]
        Rp = [d * r + np.array([0, y, 0]) + t * hw for r, y in prof]
        bt.poly(Lp, WHITE_L, -t)
        bt.poly(Rp, WHITE_L, t)
        for i in range(len(prof) - 1):
            a0, a1 = prof[i], prof[i + 1]
            nrm2 = np.array([a1[1] - a0[1], -(a1[0] - a0[0])])
            out = d * nrm2[0] + np.array([0, nrm2[1], 0])
            bt.poly([Lp[i], Lp[i + 1], Rp[i + 1], Rp[i]], WHITE_L, out)
        lan.append(bt.mesh())
    ye = yb + 9.0
    lan.append(prism(octagon(0, 0, 3.6), ye, ye + 1.4, WHITE_L, top=WHITE_SH))
    cone = lathe([(3.0, ye + 1.4), (2.6, ye + 2.8), (1.9, ye + 4.6), (1.1, ye + 6.2), (0.45, ye + 7.4), (0.3, ye + 7.6)], WHITE, seg=8).R(0, math.pi / 8, 0)
    lan.append(cone)
    lan.append(cyl(0.55, 0.45, 0.6, GOLD, seg=8).T(0, ye + 7.5, 0))
    yball = ye + 7.6 + 1.25
    lan.append(sphere(1.25, GOLD, 14, 8).T(0, yball, 0))
    lan.append(cross(yball + 1.2, 114.5 - (yball + 1.2), 1.4, 0.24, GOLD))
    parts.append(merge(lan))
    parts.append(b.mesh())
    return parts


def tribune(direction):
    """One tribune: the ring of five chapels, its lean-to roof, the apse core and its half-dome. Built along +x,
    then turned to `direction` (radians around y: 0 = south (+x), π = north (−x), −π/2 … east (−z))."""
    parts = []
    b = B()
    u0 = 26.3
    ringc = [(u0 - 1.0, 18.4), (37.4, 18.4), (48.6, 7.8), (48.6, -7.8), (37.4, -18.4), (u0 - 1.0, -18.4)]
    parts.append(prism(ringc, FOUND, 20.0, WHITE, top=WHITE_SH))
    parts.append(prism([(u0 - 1.0, 18.9), (37.6, 18.9), (49.1, 8.0), (49.1, -8.0), (37.6, -18.9), (u0 - 1.0, -18.9)], 20.0, 20.9, WHITE_L, top=WHITE_SH))
    core = [(u0 - 1.0, 10.6), (34.2, 10.6), (39.8, 4.6), (39.8, -4.6), (34.2, -10.6), (u0 - 1.0, -10.6)]
    parts.append(prism(core, 20.0, 31.0, WHITE, top=WHITE_SH))
    parts.append(prism([(u0 - 1.0, 11.0), (34.4, 11.0), (40.2, 4.8), (40.2, -4.8), (34.4, -11.0), (u0 - 1.0, -11.0)], 31.0, 31.8, WHITE_L, top=WHITE_SH))
    # lean-to roof from the ring cornice (20.9) up to the core (24.5)
    outer = ringc[1:5]
    inner = core[1:5]
    rr = B()
    for a, c, ai, ci in ((outer[0], outer[1], inner[0], inner[1]), (outer[1], outer[2], inner[1], inner[2]), (outer[2], outer[3], inner[2], inner[3])):
        rr.poly([(a[0], 20.9, a[1]), (c[0], 20.9, c[1]), (ci[0], 24.5, ci[1]), (ai[0], 24.5, ai[1])], TILE, np.array([(a[0] + c[0]) / 2 - 30, 4.0, (a[1] + c[1]) / 2]))
    for sgn in (-1, 1):
        rr.poly([(u0 - 1.0, 20.9, sgn * 18.9), (37.4, 20.9, sgn * 18.9), (34.2, 24.5, sgn * 10.6), (u0 - 1.0, 24.5, sgn * 10.6)], TILE, np.array([0, 4.0, sgn * 1.0]))
    parts.append(rr.mesh())
    # facing of the chapel ring and of the core
    for i in range(len(ringc) - 1):
        W = Wall(ringc[i], ringc[i + 1], (30, 0))
        wq(b, W, 0, W.L, 0.0, 1.5, GREEN, 0.03)
        wgrid(b, W, 0.0, W.L, 1.5, 19.6, max(2, round(W.L / 3.6)), 4, inner=PINK, every=3)
        if W.L > 9:
            s = W.L / 2
            wq(b, W, s - 1.9, s + 1.9, 7.0, 18.8, WHITE_L, 0.06)
            warch(b, W, s, 1.6, 8.0, 18.0, GLASSC, 0.09)
            b.poly([W.P(s - 2.2, 18.8, 0.07), W.P(s + 2.2, 18.8, 0.07), W.P(s, 21.8, 0.07)], PINK, W.N)
    for i in range(len(core) - 1):
        W = Wall(core[i], core[i + 1], (30, 0))
        wgrid(b, W, 0.0, W.L, 24.6, 30.8, max(2, round(W.L / 2.6)), 1, inner=PINK, every=2)
        if W.L > 5:
            warch(b, W, W.L / 2, 1.5, 25.8, 30.2, GLASSC, 0.08, pointed=False)
    # half-dome over the core, five gores with white ribs
    c = np.array([u0 - 1.0, 0.0])
    rel = [np.array(p) - c for p in core[1:5]]
    rel = [np.array([0.0, 11.0])] + [r * 1.03 for r in rel] + [np.array([0.0, -11.0])]
    hd = B()
    nt = 7
    for j in range(nt):
        t0, t1 = j / nt * math.pi / 2, (j + 1) / nt * math.pi / 2
        for i in range(len(rel) - 1):
            pts = []
            for t, ii in ((t0, i), (t0, i + 1), (t1, i + 1), (t1, i)):
                q = c + rel[ii] * math.cos(t)
                pts.append((q[0], 31.8 + 6.4 * math.sin(t), q[1]))
            m = np.mean(np.array(pts), 0)
            hd.poly(pts, jit(TILE, 0.03), m - np.array([c[0], 28.0, 0]))
        for ii in range(1, len(rel) - 1):
            q0, q1 = c + rel[ii] * math.cos(t0), c + rel[ii] * math.cos(t1)
            d = rel[ii] / np.linalg.norm(rel[ii])
            tg = np.array([-d[1], d[0]]) * 0.45
            pts = [(q0[0] - tg[0], 31.85 + 6.4 * math.sin(t0) + 0.12, q0[1] - tg[1]), (q0[0] + tg[0], 31.85 + 6.4 * math.sin(t0) + 0.12, q0[1] + tg[1]),
                   (q1[0] + tg[0], 31.85 + 6.4 * math.sin(t1) + 0.12, q1[1] + tg[1]), (q1[0] - tg[0], 31.85 + 6.4 * math.sin(t1) + 0.12, q1[1] - tg[1])]
            hd.poly(pts, WHITE_L, np.array([d[0], 1.0, d[1]]))
    parts.append(hd.mesh())
    parts.append(b.mesh())
    m = merge(parts)
    return m.R(0, direction, 0)


def exedra(angle):
    """A 'tribuna morta' on a diagonal face of the octagon: half cylinder Ø 13.6 m with niches and half-dome."""
    r = 6.8
    d0 = 26.1 - 0.6
    prof_a = np.linspace(-math.pi / 2, math.pi / 2, 13)
    b = B()
    ring = [(d0 + r * math.cos(a), r * math.sin(a)) for a in prof_a]
    parts = [prism([(d0 - 1.0, -r)] + ring + [(d0 - 1.0, r)], FOUND, 33.0, WHITE, top=WHITE_SH),
             prism([(d0 - 1.0, -r - 0.4)] + [(d0 + (r + 0.4) * math.cos(a), (r + 0.4) * math.sin(a)) for a in prof_a] + [(d0 - 1.0, r + 0.4)], 33.0, 33.8, WHITE_L, top=WHITE_SH)]
    for i in range(len(ring) - 1):
        W = Wall(ring[i], ring[i + 1], (d0, 0))
        wq(b, W, 0, W.L, 25.0, 25.4, GREEN, 0.03)
        if i % 2 == 0:
            warch(b, W, W.L / 2, 1.2, 27.0, 32.0, GREEN, 0.04, pointed=False, seg=4)
        wq(b, W, W.L / 2 - 0.15, W.L / 2 + 0.15, 21.0, 25.0, GREEN, 0.04) if i % 3 == 0 else None
    hd = B()
    nt = 6
    for j in range(nt):
        t0, t1 = j / nt * math.pi / 2, (j + 1) / nt * math.pi / 2
        for i in range(len(prof_a) - 1):
            pts = []
            for t, a in ((t0, prof_a[i]), (t0, prof_a[i + 1]), (t1, prof_a[i + 1]), (t1, prof_a[i])):
                rr = (r + 0.3) * math.cos(t)
                pts.append((d0 + rr * math.cos(a), 33.8 + 5.6 * math.sin(t), rr * math.sin(a)))
            hd.poly(pts, jit(TILE, 0.03), np.mean(np.array(pts), 0) - np.array([d0, 30.0, 0]))
    parts += [hd.mesh(), b.mesh()]
    return merge(parts).R(0, angle, 0)


def platform():
    """The marble sagrato along the cathedral, one step high."""
    ring = [(XC - AW - 2.6, Z_CROSS + 0.5), (XC + AW + 2.6, Z_CROSS + 0.5), (XC + AW + 2.6, Z_FRONT + 7.5), (XC - AW - 2.6, Z_FRONT + 7.5)]
    return [prism(ring, -0.6, 0.35, SAGRATO, top=SAGRATO),
            box(2 * AW + 4.0, 0.2, 3.0, WHITE_SH).T(XC, 0.35, Z_FRONT + 4.0)]


# ═════════════════════════════════════════════════════════════════════════════
# GIOTTO'S CAMPANILE
# ═════════════════════════════════════════════════════════════════════════════
CX, CZ, CH = 32.6, 100.15, 7.225          # centre and half side (14.45 m)
LEVELS = [0.0, 8.5, 15.5, 27.0, 40.0, 53.0, 77.0]


def campanile():
    parts = []
    b = B()
    sq = [(CX - CH, CZ - CH), (CX + CH, CZ - CH), (CX + CH, CZ + CH), (CX - CH, CZ + CH)]
    parts.append(prism(sq, FOUND, 77.0, WHITE, top=WHITE_SH))
    # corner buttresses (polygonal), full height of the shaft
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(cyl(1.15, 1.05, 77.0 - FOUND, WHITE_L, seg=8).R(0, math.pi / 8, 0).T(CX + sx * (CH - 0.55), FOUND, CZ + sz * (CH - 0.55)))
            for y in LEVELS[1:]:
                parts.append(cyl(1.35, 1.35, 0.6, PINK, seg=8, caps=True).R(0, math.pi / 8, 0).T(CX + sx * (CH - 0.55), y - 0.6, CZ + sz * (CH - 0.55)))
    # storey cornices
    for y in LEVELS[1:]:
        parts.append(box(2 * CH + 0.5, 0.7, 2 * CH + 0.5, WHITE_L).T(CX, y - 0.7, CZ))
    faces = [Wall(sq[i], sq[(i + 1) % 4], (CX, CZ)) for i in range(4)]
    for W in faces:
        a, e = 1.7, W.L - 1.7          # between the buttresses
        m = W.L / 2
        wq(b, W, a, e, 0.0, 0.8, GREEN, 0.03)
        # 1: hexagonal reliefs
        for k in range(5):
            s = a + (e - a) * (k + 0.5) / 5
            wq(b, W, s - 1.0, s + 1.0, 2.2, 7.0, GREEN, 0.04)
            b.poly([W.P(s - 0.85, 4.6, 0.06), W.P(s - 0.42, 3.0, 0.06), W.P(s + 0.42, 3.0, 0.06), W.P(s + 0.85, 4.6, 0.06),
                    W.P(s + 0.42, 6.2, 0.06), W.P(s - 0.42, 6.2, 0.06)], WHITE_L, W.N)
        wq(b, W, a, e, 7.0, 7.4, PINK, 0.04)
        # 2: lozenges
        for k in range(6):
            s = a + (e - a) * (k + 0.5) / 6
            wq(b, W, s - 0.8, s + 0.8, 9.3, 14.3, GREEN if k % 2 else PINK, 0.04)
            b.poly([W.P(s, 9.6, 0.06), W.P(s + 0.7, 11.8, 0.06), W.P(s, 14.0, 0.06), W.P(s - 0.7, 11.8, 0.06)], WHITE_L, W.N)
        # 3: niches with statues
        wgrid(b, W, a, e, 15.6, 26.6, 4, 1, inner=None)
        for k in range(4):
            s = a + (e - a) * (k + 0.5) / 4
            warch(b, W, s, 1.3, 17.8, 24.6, DARK, 0.06)
            wq(b, W, s - 0.3, s + 0.3, 18.0, 21.4, STATUE, 0.08)
            b.poly([W.P(s - 0.9, 24.6, 0.05), W.P(s + 0.9, 24.6, 0.05), W.P(s, 26.3, 0.05)], PINK, W.N)
        # 4, 5: two storeys of two two-light windows
        for y0, y1 in ((27.0, 40.0), (40.0, 53.0)):
            wq(b, W, a, e, y0 + 0.8, y0 + 1.2, GREEN, 0.04)
            for s in (m - 2.6, m + 2.6):
                wq(b, W, s - 1.6, s + 1.6, y0 + 2.4, y1 - 1.6, PINK, 0.04)
                warch(b, W, s, 2.6, y0 + 3.0, y1 - 2.4, WHITE_L, 0.06)
                for dx in (-0.65, 0.65):
                    warch(b, W, s + dx, 0.95, y0 + 3.6, y1 - 3.9, DARK, 0.08)
                b.poly([W.P(s - 1.6, y1 - 2.3, 0.05), W.P(s + 1.6, y1 - 2.3, 0.05), W.P(s, y1 - 0.9, 0.05)], GREEN, W.N)
            for s in (a + 0.3, e - 0.3):
                wq(b, W, s - 0.25, s + 0.25, y0, y1, GREEN, 0.05)
        # 6: the tall three-light windows with their gable
        wgrid(b, W, a, e, 53.0, 76.4, 2, 6, inner=PINK, every=2, f=0.28)
        wq(b, W, m - 3.2, m + 3.2, 56.0, 74.5, WHITE, 0.06)
        warch(b, W, m, 5.4, 56.5, 71.8, WHITE_L, 0.08)
        for dx in (-1.55, 0.0, 1.55):
            warch(b, W, m + dx, 1.3, 57.3, 68.6, DARK, 0.11)
        wdisc(b, W, m, 70.0, 0.75, DARK, 0.11, 10)
        b.poly([W.P(m - 3.4, 71.8, 0.09), W.P(m + 3.4, 71.8, 0.09), W.P(m, 76.2, 0.09)], PINK, W.N)
        b.poly([W.P(m - 2.4, 72.3, 0.11), W.P(m + 2.4, 72.3, 0.11), W.P(m, 75.4, 0.11)], WHITE_L, W.N)
    # corbelled cornice, parapet of the terrace, low tiled roof
    parts.append(box(2 * CH + 0.4, 1.5, 2 * CH + 0.4, WHITE).T(CX, 77.0, CZ))
    parts.append(box(2 * CH + 1.9, 2.0, 2 * CH + 1.9, WHITE_L).T(CX, 78.5, CZ))
    top = [(CX - CH - 0.95, CZ - CH - 0.95), (CX + CH + 0.95, CZ - CH - 0.95), (CX + CH + 0.95, CZ + CH + 0.95), (CX - CH - 0.95, CZ + CH + 0.95)]
    for W in [Wall(top[i], top[(i + 1) % 4], (CX, CZ)) for i in range(4)]:
        for s in np.linspace(0.6, W.L - 0.6, 17):
            warch(b, W, s, 0.55, 78.6, 79.7, DARK, 0.03, pointed=False, seg=3)
        wq(b, W, 0, W.L, 80.1, 80.4, PINK, 0.03)
    parts.append(box(2 * CH + 1.9, 2.2, 2 * CH + 1.9, WHITE).T(CX, 80.5, CZ))     # parapet (solid from afar)
    parts.append(box(2 * CH + 2.1, 0.3, 2 * CH + 2.1, WHITE_L).T(CX, 82.7, CZ))
    pq = []
    for W in [Wall(top[i], top[(i + 1) % 4], (CX, CZ)) for i in range(4)]:
        for s in np.linspace(0.9, W.L - 0.9, 11):
            wq(b, W, s - 0.3, s + 0.3, 81.0, 82.2, GREEN, 0.03)
    ins = [(CX - 6.3, CZ - 6.3), (CX + 6.3, CZ - 6.3), (CX + 6.3, CZ + 6.3), (CX - 6.3, CZ + 6.3)]
    parts.append(pyramid(ins, 81.0, 84.7, TILE, CX, CZ))
    parts.append(b.mesh())
    return parts


# ═════════════════════════════════════════════════════════════════════════════
# THE BAPTISTERY
# ═════════════════════════════════════════════════════════════════════════════
BX, BZ, BA = 0.7, 152.7, 17.0
BR = BA / math.cos(math.pi / 8)


def baptistery():
    parts = []
    b = B()
    ring = octagon(BX, BZ, BR)
    parts.append(prism(ring, FOUND, 25.6, WHITE, top=WHITE_SH))
    parts.append(prism(octagon(BX, BZ, BR + 0.45), 25.6, 26.3, WHITE_L, top=WHITE_SH))
    parts.append(prism(octagon(BX, BZ, BR + 0.3), 10.8, 11.6, WHITE_L, top=WHITE_SH))
    parts.append(prism(octagon(BX, BZ, BR + 0.2), 20.3, 20.9, WHITE_L, top=WHITE_SH))
    for W in ring_walls(B(), ring, 0, 1, WHITE, (BX, BZ)):
        mid = W.p0 + W.t * W.L / 2
        L = W.L
        # striped corner pilasters
        for s0, s1 in ((0.0, 1.5), (L - 1.5, L)):
            for y in np.arange(0.0, 25.6, 0.9):
                wq(b, W, s0, s1, y, y + 0.45, GREEN, 0.05)
        wq(b, W, 1.5, L - 1.5, 0.0, 0.7, GREEN, 0.03)
        # ground order: three panels framed in green
        door = None
        dz, dx = mid[1] - BZ, mid[0] - BX
        if abs(dx) < 1 and dz < 0:
            door = BRONZE        # east: the Gates of Paradise, facing the cathedral
        elif abs(dz) < 1:
            door = BRONZE        # north and south doors
        thirds = np.linspace(1.5, L - 1.5, 4)
        for k in range(3):
            s0, s1 = thirds[k], thirds[k + 1]
            if door is not None and k == 1:
                sm = (s0 + s1) / 2
                wq(b, W, sm - 2.9, sm + 2.9, 0.0, 9.6, GREEN, 0.05)
                wq(b, W, sm - 2.4, sm + 2.4, 0.0, 9.1, WHITE_L, 0.07)
                wq(b, W, sm - 1.75, sm + 1.75, 0.0, 7.5, GOLD if (abs(dx) < 1 and dz < 0) else BRONZE, 0.09)
                continue
            wgrid(b, W, s0 + 0.2, s1 - 0.2, 1.2, 10.4, 1, 2, inner=None, f=0.38)
            wq(b, W, (s0 + s1) / 2 - 0.5, (s0 + s1) / 2 + 0.5, 5.3, 6.3, GREEN, 0.06)
        # second order: three round arches with pedimented windows
        for k in range(3):
            s0, s1 = thirds[k], thirds[k + 1]
            sm, r = (s0 + s1) / 2, (s1 - s0) / 2 - 0.15
            arc_o = [W.P(sm + (r + 0.0) * math.cos(a), 16.6 + (r + 0.0) * math.sin(a), 0.05) for a in np.linspace(0, math.pi, 9)]
            arc_i = [W.P(sm + (r - 0.45) * math.cos(a), 16.6 + (r - 0.45) * math.sin(a), 0.05) for a in np.linspace(0, math.pi, 9)]
            for q in range(8):
                b.poly([arc_o[q], arc_o[q + 1], arc_i[q + 1], arc_i[q]], GREEN, W.N)
            wq(b, W, s0 + 0.05, s0 + 0.5, 11.6, 16.6, GREEN, 0.05)
            wq(b, W, s1 - 0.5, s1 - 0.05, 11.6, 16.6, GREEN, 0.05)
            wq(b, W, sm - 0.85, sm + 0.85, 13.4, 16.4, DARK, 0.07)
            wq(b, W, sm - 1.2, sm + 1.2, 13.0, 13.35, WHITE_L, 0.08)
            b.poly([W.P(sm - 1.3, 16.5, 0.08), W.P(sm + 1.3, 16.5, 0.08), W.P(sm, 17.5, 0.08)], WHITE_L, W.N)
        # attic: rectangular panels with green frames
        wgrid(b, W, 1.5, L - 1.5, 21.2, 25.3, 3, 1, f=0.36)
        for k in range(3):
            sm = (thirds[k] + thirds[k + 1]) / 2
            for dx2 in (-1.0, 0.0, 1.0):
                wq(b, W, sm + dx2 - 0.12, sm + dx2 + 0.12, 21.6, 24.9, GREEN, 0.05)
    # roof: low white pyramid, lantern, ball and cross
    parts.append(frustum(octagon(BX, BZ, BR + 0.2), 26.3, octagon(BX, BZ, 2.6), 31.2, (0.90, 0.89, 0.86), BX, BZ, top=True))
    rb = B()
    for k in range(8):
        a = math.pi / 8 + k * math.pi / 4
        d = np.array([math.cos(a), math.sin(a)])
        t = np.array([-d[1], d[0]]) * 0.25
        p0 = np.array([BX, BZ]) + d * (BR + 0.2)
        p1 = np.array([BX, BZ]) + d * 2.6
        rb.poly([(p0[0] - t[0], 26.35, p0[1] - t[1]), (p0[0] + t[0], 26.35, p0[1] + t[1]), (p1[0] + t[0], 31.25, p1[1] + t[1]), (p1[0] - t[0], 31.25, p1[1] - t[1])], WHITE_SH, np.array([d[0], 3.0, d[1]]))
    parts.append(rb.mesh())
    lr = octagon(BX, BZ, 2.0)
    parts.append(prism(lr, 31.2, 34.0, WHITE, top=WHITE_SH))
    lb = B()
    for W in ring_walls(B(), lr, 0, 1, WHITE, (BX, BZ)):
        warch(lb, W, W.L / 2, 0.75, 31.7, 33.5, DARK, 0.04, pointed=False, seg=3)
    parts.append(lb.mesh())
    parts.append(prism(octagon(BX, BZ, 2.3), 34.0, 34.4, WHITE_L, top=WHITE_SH))
    parts.append(lathe([(2.1, 34.4), (1.4, 35.3), (0.4, 35.9), (0.2, 36.0)], LEADC, seg=8).R(0, math.pi / 8, 0).T(BX, 0, BZ))
    parts.append(sphere(0.35, GOLD, 10, 6).T(BX, 36.3, BZ))
    parts.append(cross(36.6, 1.3, 0.8, 0.14, GOLD).T(BX, 0, BZ))
    # scarsella on the west side (OSM way 252113557)
    xs0, xs1, zs0, zs1 = -5.6, 7.6, 169.0, 173.5
    sc = [(xs0, zs0), (xs1, zs0), (xs1, zs1), (xs0, zs1)]
    parts.append(prism(sc, FOUND, 11.5, WHITE, top=WHITE_SH))
    sb = B()
    xm = (xs0 + xs1) / 2
    for sgn in (-1, 1):
        xe = xs0 - 0.3 if sgn < 0 else xs1 + 0.3
        sb.poly([(xe, 11.5, zs0), (xe, 11.5, zs1 + 0.3), (xm, 13.0, zs1 + 0.3), (xm, 13.0, zs0)], (0.88, 0.87, 0.84), np.array([sgn * 1.0, 3.0, 0]))
    sb.poly([(xs0, 11.5, zs1 + 0.02), (xs1, 11.5, zs1 + 0.02), (xm, 13.0, zs1 + 0.02)], WHITE, np.array([0, 0, 1.0]))
    for W in (Wall((xs0, zs1), (xs1, zs1), (xm, 160)), Wall((xs0, zs0 + 0.6), (xs0, zs1), (xm, 160)), Wall((xs1, zs0 + 0.6), (xs1, zs1), (xm, 160))):
        wgrid(sb, W, 0.3, W.L - 0.3, 0.8, 11.0, max(1, round(W.L / 4.4)), 2, f=0.35)
        for s in (0.0, W.L - 0.9):
            for y in np.arange(0.0, 11.4, 0.9):
                wq(sb, W, s, s + 0.9, y, y + 0.45, GREEN, 0.05)
    parts.append(sb.mesh())
    parts.append(b.mesh())
    return parts


# ═════════════════════════════════════════════════════════════════════════════
# THE SQUARE
# ═════════════════════════════════════════════════════════════════════════════
SQUARE = json.loads(r"""{"310421":[[-33.2,136.2],[-32.3,135.3],[-29.8,132.7],[-26.0,128.8],[0.4,128.8],[28.5,128.8],[35.2,128.7],[36.1,128.7],[42.2,129.0],[48.9,129.1],[58.4,129.4],[58.7,125.3],[58.7,121.1],[59.5,91.0],[59.6,90.0],[59.6,89.1],[59.9,53.9],[59.9,51.2],[59.8,48.5],[59.8,13.7],[59.9,10.6],[59.7,8.3],[59.7,-28.6],[59.6,-32.1],[59.6,-36.4],[61.5,-69.5],[61.5,-70.4],[61.7,-72.7],[61.9,-75.9],[58.7,-75.8],[55.9,-75.3],[55.1,-75.1],[33.0,-73.0],[14.5,-69.0],[-12.4,-61.6],[-16.3,-60.0],[-26.2,-50.9],[-37.5,-40.5],[-43.6,-35.3],[-52.0,-24.6],[-52.8,-23.7],[-53.9,-22.5],[-62.7,-10.0],[-62.9,-1.7],[-63.0,6.5],[-63.0,10.3],[-60.0,16.3],[-51.2,25.9],[-42.2,35.8],[-42.2,44.9],[-42.2,73.3],[-42.0,75.9],[-41.8,78.8],[-42.2,93.0],[-42.3,97.3],[-42.6,104.6],[-43.0,119.9],[-44.3,126.7],[-45.4,133.2]],"310423":[[28.5,128.8],[35.2,128.7],[36.1,128.7],[37.4,146.1],[39.1,163.3],[39.4,168.4],[39.7,174.7],[40.3,185.2],[48.7,192.9],[48.4,193.5],[45.5,199.2],[43.2,199.9],[42.0,202.6],[32.3,203.0],[31.0,203.1],[-26.9,199.5],[-27.8,199.4],[-32.9,199.1],[-37.3,198.5],[-38.2,198.3],[-37.9,194.9],[-37.8,191.7],[-37.8,189.9],[-37.6,179.5],[-37.5,173.7],[-37.2,167.6],[-36.4,159.7],[-35.5,153.5],[-34.4,145.2],[-33.8,140.7],[-33.2,136.2],[-32.3,135.3],[-29.8,132.7],[-26.0,128.8],[0.4,128.8]]}""")


def square():
    parts = []
    for key, y in (("310421", 0.03), ("310423", 0.06)):
        outer = SQUARE[key]
        parts.append(extrude([tuple(p) for p in outer], -0.8, y, PAVE, top_c=PAVE))
    return parts


def build():
    named = []
    named.append(("square", merge(square())))
    named.append(("platform", merge(platform())))
    named.append(("nave", merge(nave())))
    named.append(("facade", merge(facade())))
    named.append(("tribunes", merge([tribune(0.0), tribune(math.pi), tribune(math.pi / 2)])))
    # +x is south; rotating +x by +π/2 about y gives −z (east)
    named.append(("exedrae", merge([exedra(a) for a in (math.pi / 4, 3 * math.pi / 4, -math.pi / 4, -3 * math.pi / 4)])))
    named.append(("dome", merge(octagon_body())))
    named.append(("campanile", merge(campanile())))
    named.append(("baptistery", merge(baptistery())))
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
