"""
Palace of Versailles — Château de Versailles (Q2946), Versailles (Yvelines, France) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Louis Le Vau (the "envelope" round Louis XIII's château, 1668–1670), François d'Orbay, Jules
Hardouin-Mansart (garden front with the Hall of Mirrors, the north and south wings, the Orangerie, the Royal
Chapel, 1678–1710), Robert de Cotte (finished the chapel, 1710), Ange-Jacques Gabriel (the Opera, 1770, and the
Gabriel wing, 1772); gardens by André Le Nôtre. Everything modelled is older than 1800: public domain.

What is modelled (from 300–1000 m, what a pilot sees):
- The château: the Cour de Marbre with its black-and-white marble paving, the brick-and-stone old château round
  it with slate mansard roofs and gilded lead ornaments (gold strips, gilded dormers, the clock pavilion); the
  Cour Royale with its stepped wings, the Gabriel wing and the Pavillon Dufour; the long garden front — the
  central body with the Hall of Mirrors and the north and south wings — with its rusticated ground floor, arched
  windows, columns on the central avant-corps, the attic storey and the balustrade with trophies and vases on a
  flat Italian roof; the Royal Chapel with its tall slate roof, gilded crest and cross; the Opera at the north end
  of the north wing with its own big slate roof; the two Ailes des Ministres on the Cour d'Honneur.
- The forecourts: the Cour Royale closed by the gilded Royal Gate (Grille royale), the Cour d'Honneur with its
  balustraded walls and the Grille d'honneur, the Place d'Armes with the equestrian statue of Louis XIV.
- The gardens of the Petit Parc as far as the Apollo fountain and the head of the Grand Canal: the Water
  Parterre with its two great basins, the Parterres du Midi and du Nord, the Latona fountain on its tiers with
  the Latona parterre and the Lizard basins, the Tapis Vert, the Orangerie with its parterre and the Hundred
  Steps, every basin and fountain mapped, the lawns, the box hedges of the parterres, the bosquets (hedged blocks
  of trees with their clearings) and the trees of the alleys.

Measurements (see meta.json for the sources):
- OpenStreetMap (© OpenStreetMap contributors, ODbL): relation 1149002 (outline of the palace, 422 m along the
  garden front, its seven inner courts), relations 9087585 (Royal Chapel), 9087588 (Aile Gabriel), 9087586
  (Pavillon Dufour), 9087590 (Cour de Marbre), 9087589 (Cour Royale), 4613008 (Cour d'Honneur), 9087580/9087581
  and ways 689890355–60 (Ailes des Ministres, 3 floors + mansard), 6697710 (Orangerie); ways 240924099 (Grille
  royale) and 621635137 (Grille d'honneur), the balustrades of the Cour d'Honneur; ways 860056991, 24248086/7
  (Place d'Armes) and 124861532 (equestrian statue of Louis XIV: pedestal 4 m, statue 5.5 m); all the basins,
  lawns, woods, hedges, tree rows and trees of the gardens. The data below are those elements in model metres.
- The long sides of the palace are at 22.0° / 111.9° (length-weighted mean of the OSM outline): the garden front
  faces 291.9°.
- Heights measured on near-frontal photos (Wikimedia Commons) scaled by the OSM widths (±8 %): garden front 19 m
  to the top of the attic, balustrade to 20.3 m, trophies to about 23 m; brick-and-stone court fronts with their
  cornice at 13 m and the slate mansards to 19.5–21 m; Gabriel wing and Pavillon Dufour 17.5 m; the Royal
  Chapel 40 m to the ridge (Wikipedia: 40 m high, 42 × 24 m), cross at about 43.5 m.
- Checked again on aerial and close photographs (Wikimedia Commons): the columned avant-corps with statues before the
  attic follow the salients of the OSM outline; the clock pavilion with its three arched windows, attic and sculptured
  clock; the pedimented ends of the Gabriel wing and the Pavillon Dufour («À toutes les gloires de la France»).
- Ground: the levels of the gardens come from the terrain (Terrain Tiles, SRTM/EU-DEM, via tools/terrain.py),
  sampled every 20 m and kept in the data below, relative to the Water Parterre; the palace, its terrace, the
  Water Parterre and the parterres beside it are level (y = 0), the Orangerie parterre is one flat level 13 m
  lower, the Latona parterre, the Tapis Vert and the bosquets follow the ground down to the Apollo fountain
  (−27 m) and the Grand Canal.

Axes (docs/MODEL_SPEC.md): +Y up, the garden front faces +Z (heading 291.9°), +X to the south-south-west (the
south wing and the Orangerie), origin on the ground at the centre of the Cour de Marbre (the heart of the
palace, between the King's bedchamber and the Cour Royale).

    python model_sources/Q2946_palace_of_versailles.py   -> models/Q2946/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from meshkit import (Mesh, merge, box, cyl, lathe, cap, extrude, offset, noise3, fbm, triangulate, ring_area)  # noqa: E402
from meshkit import _orient, _bridge  # noqa: E402

QID = "Q2946"
HEADING = 291.9
rng = np.random.default_rng(1682)
ST, RU, SL, SC, IR, GL, AU, BR = "stone", "sillares", "slate", "plaster", "hierro", "glass", "gilt", "ladrillo"

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = np.array((0.87, 0.80, 0.66))       # the warm limestone of the façades
STONE_L = (0.91, 0.86, 0.74)
STONE_D = (0.70, 0.65, 0.55)
BRICK = (0.62, 0.31, 0.23)                 # the brick of the old château
SLATE = (0.25, 0.27, 0.32)
LEAD = (0.55, 0.56, 0.57)                  # the flat lead roofs of the Italian wings
GILT = (0.88, 0.69, 0.26)
GLASS = (0.17, 0.19, 0.23)
IRON = (0.09, 0.09, 0.10)
BRONZE = (0.30, 0.27, 0.20)
MARBLE = (0.93, 0.92, 0.89)
MARBLE_K = (0.12, 0.12, 0.13)
SETT = (0.62, 0.60, 0.56)                  # cobbles of the forecourts
SAND = (0.84, 0.79, 0.67)                  # the gravel of the gardens
GRASS = (0.40, 0.56, 0.25)
GRASS_D = (0.33, 0.48, 0.21)
BOX = (0.17, 0.31, 0.13)                   # clipped box and yew
HEDGE = (0.20, 0.34, 0.15)                 # hornbeam palisades
FOL = (0.21, 0.35, 0.16)                   # tree crowns
FOL_L = (0.30, 0.44, 0.20)
BARK = (0.35, 0.29, 0.23)
WATER = (0.27, 0.41, 0.48)
FOUND = -4.0


WALL, SHADE, DEEP = tuple(STONE), (0.76, 0.70, 0.585), (0.50, 0.46, 0.39)
FRAME = (0.80, 0.68, 0.40)                 # the window frames, painted golden ochre


def tint(c, k=0.02):
    return tuple(np.clip(np.asarray(c, float) * (1 + rng.normal(0, k)), 0, 1))


def stone(k=1.0):
    return tuple(np.clip(STONE * k * (1 + rng.normal(0, 0.015)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=8, rings=5):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    if len(P) > 1 and math.dist(P[0], P[-1]) < 1e-6:
        P = P[:-1]
    return P if ring_area(P) > 0 else P[::-1]


def inside(x, z, P):
    ins = False
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def inside_v(X, Z, P):
    """point-in-polygon for arrays of points"""
    P = np.asarray(P, float)
    ins = np.zeros(np.shape(X), bool)
    xj, zj = P[-1]
    for xi, zi in P:
        c = ((zi > Z) != (zj > Z)) & (X < (xj - xi) * (Z - zi) / ((zj - zi) if zj != zi else 1e-12) + xi)
        ins ^= c
        xj, zj = xi, zi
    return ins


def densify(P, d, closed=True):
    out = []
    n = len(P)
    for i in range(n if closed else n - 1):
        a, b = np.asarray(P[i], float), np.asarray(P[(i + 1) % n], float)
        k = max(1, int(math.ceil(math.dist(a, b) / d)))
        for j in range(k):
            out.append(tuple(a + (b - a) * j / k))
    if not closed:
        out.append(tuple(map(float, P[-1])))
    return out


def clip_convex(P, C):
    """Sutherland–Hodgman: the polygon P clipped by the convex counter-clockwise polygon C."""
    out = list(P)
    for i in range(len(C)):
        a, b = C[i], C[(i + 1) % len(C)]
        inp, out = out, []
        if not inp:
            break

        def side(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        s = inp[-1]
        for e in inp:
            se, ss = side(e), side(s)
            if se >= 0:
                if ss < 0:
                    t = ss / (ss - se)
                    out.append((s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t))
                out.append(e)
            elif ss >= 0:
                t = ss / (ss - se)
                out.append((s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t))
            s = e
    return out


def seg_dist(px, pz, segs):
    """distance from points (arrays) to the nearest of the segments [(ax, az, bx, bz)]"""
    S = np.asarray(segs, float)
    ax, az, bx, bz = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    px = np.asarray(px, float)[..., None]; pz = np.asarray(pz, float)[..., None]
    dx, dz = bx - ax, bz - az
    L2 = np.maximum(dx * dx + dz * dz, 1e-12)
    t = np.clip(((px - ax) * dx + (pz - az) * dz) / L2, 0, 1)
    return np.sqrt((px - ax - t * dx) ** 2 + (pz - az - t * dz) ** 2).min(-1)


def ring_segs(rings):
    out = []
    for P in rings:
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            out.append((a[0], a[1], b[0], b[1]))
    return out


def ribbon(pts, ys, w, h, c, cap_top=True):
    """A wall of width w and height h along a polyline whose ground heights are ys (hedges, parapets)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    if n < 2:
        return None
    nrm = []
    for i in range(n):
        t = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]
        t = t / (np.linalg.norm(t) or 1)
        nrm.append(np.array([t[1], -t[0]]))
    V, F = [], []
    for i in range(n):
        p, q = pts[i] + nrm[i] * w / 2, pts[i] - nrm[i] * w / 2
        y0, y1 = ys[i] - 0.3, ys[i] + h
        V += [(p[0], y0, p[1]), (p[0], y1, p[1]), (q[0], y1, q[1]), (q[0], y0, q[1])]
    for i in range(n - 1):
        a, b = 4 * i, 4 * (i + 1)
        F += [(a, b, b + 1), (a, b + 1, a + 1), (a + 3, a + 2, b + 2), (a + 3, b + 2, b + 3)]
        if cap_top:
            F += [(a + 1, b + 1, b + 2), (a + 1, b + 2, a + 2)]
    for e in (0, 4 * (n - 1)):                                   # end faces
        F += [(e, e + 1, e + 2), (e, e + 2, e + 3)]
    return Mesh(V, F, c)


# ── Data (OpenStreetMap elements in model metres, the levels of the ground) ─────
D = None
LV = None


def load_data():
    global D, LV
    D = json.loads(DATA_JSON)
    lv = D["levels"]
    LV = dict(lv)
    LV["h"] = np.array([float(v) for v in lv["h"].split()]).reshape(lv["nz"], lv["nx"])


def dsm(x, z):
    """the terrain relative to the Water Parterre, bilinear in the 20 m grid"""
    x = np.asarray(x, float); z = np.asarray(z, float)
    fi = (x - LV["x0"]) / LV["step"]; fj = (z - LV["z0"]) / LV["step"]
    i0 = np.clip(np.floor(fi).astype(int), 0, LV["nx"] - 2); j0 = np.clip(np.floor(fj).astype(int), 0, LV["nz"] - 2)
    tx = np.clip(fi - i0, 0, 1); tz = np.clip(fj - j0, 0, 1)
    h = LV["h"]
    return (h[j0, i0] * (1 - tx) * (1 - tz) + h[j0, i0 + 1] * tx * (1 - tz) + h[j0 + 1, i0] * (1 - tx) * tz
            + h[j0 + 1, i0 + 1] * tx * tz)


ORANGERIE_LEVEL = -13.0          # the Orangerie parterre (terrain −15.2 m at its basin, against −2 m on the terrace)


def L(x, z):
    """The level of the gardens (y of the ground) at model x, z."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    g = np.minimum(dsm(x, z), 0.0)
    # the terrace of the palace: the Water Parterre, the Parterre du Midi and the top of the Parterre du Nord
    dx = np.maximum(np.maximum(-150 - x, x - 196), 0); dz = np.maximum(z - 168, 0)
    d = np.hypot(dx, dz)
    w = np.clip(d / 30.0, 0, 1)
    w = w * w * (3 - 2 * w)
    y = g * w
    # the Orangerie parterre: one level, walled by the Orangerie
    o = (x > 198) & (x < 340) & (z > -62) & (z < 152)
    y = np.where(o, ORANGERIE_LEVEL, y)
    return y


def court_level(z):
    """The forecourts fall from the Cour de Marbre (0) down the Cour Royale and the Cour d'Honneur to the
    Place d'Armes, 9 m lower (the terrain on the open Place d'Armes)."""
    z = np.asarray(z, float)
    return -(1.4 * np.clip((-z - 15) / 93, 0, 1) + 5.6 * np.clip((-z - 108) / 176, 0, 1)
             + 2.0 * np.clip((-z - 284) / 50, 0, 1))


def simple(P, tol=0.2, closed=True):
    """Douglas–Peucker: the outline without the points nobody can see."""
    P = [tuple(map(float, p)) for p in P]
    if closed and math.dist(P[0], P[-1]) < 1e-6:
        P = P[:-1]

    def rdp(Q):
        if len(Q) < 3:
            return Q
        a, b = np.array(Q[0]), np.array(Q[-1])
        d = b - a
        l = np.linalg.norm(d)
        q = np.array(Q[1:-1]) - a
        h = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / l if l > 1e-9 else np.linalg.norm(q, axis=1)
        k = int(h.argmax())
        if h[k] < tol:
            return [Q[0], Q[-1]]
        return rdp(Q[:k + 2])[:-1] + rdp(Q[k + 1:])
    if not closed:
        return rdp(P)
    if len(P) < 6:
        return P
    k = max(range(len(P)), key=lambda i: math.dist(P[0], P[i]))
    out = rdp(P[:k + 1])[:-1] + rdp(P[k:] + P[:1])[:-1]
    return out if len(out) > 2 else P


# ── Façades ──────────────────────────────────────────────────────────────────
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

    def slab(self, u0, u1, y0, y1, w0, w1, c, bottom=False):
        P = [self.P(u, y, w) for w in (w0, w1) for y in (y0, y1) for u in (u0, u1)]
        quads = [(4, 5, 7, 6), (1, 0, 2, 3), (0, 4, 6, 2), (5, 1, 3, 7), (6, 7, 3, 2)] + ([(0, 1, 5, 4)] if bottom else [])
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


BOUND = None


def outer_faces(rings, min_len=2.0):
    """The edges of the zone rings that lie on the outline of the palace (open air), as Faces."""
    res = []
    for k, P in enumerate(rings):
        P = _orient(P, k == 0)
        for i in range(len(P)):
            a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)])
            Lg = float(np.linalg.norm(b - a))
            if Lg < min_len:
                continue
            m = (a + b) / 2
            if seg_dist(m[0], m[1], BOUND) > 0.3:
                continue
            t = (b - a) / Lg
            res.append((Face(a, t, np.array([t[1], -t[0]])), Lg))
    return res


def arch_pts(u, y0, ys, half, seg=3):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    return pts


def S(f, Lg):
    """The archkit frame of a Face: u = 0 half way, seen from outside."""
    return side(tuple(f.a + f.t * Lg), tuple(f.a))


def statue_(x, y, z, h=2.4, c=MARBLE, seg=5):
    k = h / 4.2
    return merge([lathe([(0.6, 0.0), (0.5, 1.6), (0.62, 3.05), (0.0, 3.5)], c, seg), sphere(0.3, c, 5, 3).T(0, 3.72, 0)]).S(k).T(x, y, z)


def urn_(x, y, z, s=1.0, c=None):
    return lathe([(0.3 * s, 0.0), (0.42 * s, 0.7 * s), (0.18 * s, 1.15 * s), (0.0, 1.25 * s)], STONE_L if c is None else c, 5).T(x, y, z)


def trophy(u, y, w):
    """A trophy of arms: a cuirass and helmet among flags."""
    lat(SC, [(0.45, y), (0.75, y + 0.9), (0.4, y + 1.7), (0.0, y + 2.4)], STONE_L, 4, u, w)
    for s in (-1, 1):
        for a, b in ((1.25, 1.7), (1.45, 0.9)):
            add(SC, [(u + s * 0.2, y + 0.3, w + 0.2), (u + s * a, y + b - 0.35, w), (u + s * a * 0.85, y + b + 0.25, w)], STONE_L, (0, 0, 1))


def stat(u, y, w, h=2.6):
    lat(SC, [(0.3 * h / 2.6, y), (0.36 * h / 2.6, y + 0.74 * h), (0.0, y + h)], STONE_L, 5, u, w)


def balusters(u0, u1, y, h, w, th=0.24, step=1.15, both=True):
    """An openwork parapet as light as it can be: foot, rail and flat balusters seen from both sides."""
    bx(ST, u0, u1, y, y + 0.16 * h, w - th, w, STONE_L, "zZ"); bx(ST, u0, u1, y + 0.8 * h, y + h, w - th, w + 0.05, STONE_L, "zZY")
    n = max(1, int(round((u1 - u0) / step))); g = (u1 - u0) / n
    for i in range(n):
        u = u0 + (i + 0.5) * g
        for d, k in ((w - 0.03, 1), (w - th + 0.03, -1))[:2 if both else 1]:
            add(ST, [(u - 0.27 * g, y + 0.16 * h, d), (u + 0.27 * g, y + 0.16 * h, d), (u + 0.27 * g, y + 0.8 * h, d), (u - 0.27 * g, y + 0.8 * h, d)], STONE_L, (0, 0, k))


def parapet(Lg, y, piers=4.6, deco=True):
    if not deco and piers > 7:
        bx(ST, -Lg / 2, Lg / 2, y, y + 1.2, -0.25, 0.1, STONE_L, "zZY"); return
    n = max(1, int(round(Lg / piers))); g = Lg / n
    for i in range(n):
        balusters(-Lg / 2 + i * g + 0.35, -Lg / 2 + (i + 1) * g - 0.35, y, 1.3, 0.1, step=1.25, both=False)
    for i in range(n + 1):
        u = min(max(-Lg / 2 + i * g, -Lg / 2 + 0.35), Lg / 2 - 0.35)
        bx(ST, u - 0.36, u + 0.36, y, y + 1.4, -0.35, 0.16, STONE_L, "xXzZY" if deco else "ZY")
        if deco and i % 3 == 0:
            trophy(u, y + 1.4, -0.1)
        elif deco:
            lat(SC, [(0.28, y + 1.4), (0.5, y + 2.4), (0.0, y + 3.3)], STONE_L, 4, u, -0.1)


def panes(o, d, rows=3):
    u, w, a, b, r = o
    rect(SC, u - 0.06, u + 0.06, a, b - 0.05, FRAME, -d + 0.05)
    for k in range(1, rows + 1):
        y = a + (b - r - a) * k / rows
        rect(SC, u - w / 2, u + w / 2, y - 0.05, y + 0.05, FRAME, -d + 0.045)


def italian_front(f, Lg, E=19.0, rich=True):
    """Mansart's garden front: rusticated ground floor and main floor of arched windows, attic with square ones; the
    salients carry a porch of Ionic columns with statues of the months before the attic."""
    a, b = -Lg / 2, Lg / 2
    n = max(1, int(round(Lg / (4.6 if rich else 5.6)))); g = Lg / n
    with S(f, Lg):
        if g < 2.7:
            rect(RU, a, b, FOUND, 7.3, WALL); rect(ST, a, b, 7.3, E, WALL)
        elif not rich:
            us = [a + (i + 0.5) * g for i in range(n)]
            grid(ST, a, b, FOUND, E, [(1.2, 5.6), (8.3, 13.2), (16.1, 17.9)], [(u, 1.6) for u in us], WALL, 0.3, glass=GLASS, share=0.0, seed=n, mull=False)
        else:
            us = [a + (i + 0.5) * g for i in range(n)]
            lo = [op(u, 2.1, 0.7, 6.0, 1.05) for u in us]; hi = [op(u, 2.1, 8.3, 13.9, 1.05) for u in us]
            rect(RU, a, b, FOUND, 7.3, WALL); wall(ST, a, b, 7.3, 15.2, WALL, 0, hi, n=2)
            for o in lo:
                flat(GL, shape(o, n=2), GLASS, 0.03); panes(o, -0.02, 1)
            for o in hi:
                recess(ST, o, 0.45, SHADE, GLASS, pmat=GL, n=2); band(ST, o, 0.26, STONE_L, 0.09, n=2); panes(o, 0.45, 2)
            rect(ST, a, b, 15.2, E, WALL)
            for u in us:
                rect(GL, u - 0.72, u + 0.72, 16.2, 18.0, GLASS, 0.03); band(ST, op(u, 1.44, 16.2, 18.0, 0), 0.24, STONE_L, 0.12, foot=True); rect(SC, u - 0.05, u + 0.05, 16.2, 18.0, FRAME, 0.05)
            porch = 8.0 < Lg < 21.5
            for i in range(n + 1):
                u = min(max(a + i * g, a + 0.4), b - 0.4)
                rect(ST, u - 0.36, u + 0.36, 7.9, 14.6, STONE_L, 0.12)
                if porch:
                    for q in ((-0.55, 0.55) if 0 < i < n else ((0.45,) if i == 0 else (-0.45,))):
                        bx(ST, u + q - 0.5, u + q + 0.5, 7.8, 8.15, 0, 1.55, STONE_L, "xXZ")
                        prism(ST, 0.42, 0.36, 8.15, 14.3, STONE_L, 7, u + q, 1.0, caps=""); bx(ST, u + q - 0.52, u + q + 0.52, 14.3, 14.65, 0.45, 1.55, STONE_L, "xXzZ")
                    stat(u, 15.75, 0.95)
            if porch:
                bx(ST, a, b, 6.9, 7.8, 0, 1.6, STONE_L, "xXZYy"); bx(ST, a, b, 14.65, 15.3, 0, 1.45, WALL, "xXZy"); bx(ST, a - 0.2, b + 0.2, 15.3, 15.75, 0, 1.75, STONE_L, "xXZYy")
        rect(ST, a, b, 0.0, 0.7, SHADE, 0.12)
        cornice(ST, a - 0.1, b + 0.1, 7.2, 0.6, 0.3, STONE_L); cornice(ST, a - 0.3, b + 0.3, 14.8, 0.9, 0.6, STONE_L); cornice(ST, a - 0.2, b + 0.2, E - 0.5, 0.5, 0.35, STONE_L)
        if Lg > 2.2:
            parapet(Lg, E, 6.4 if rich else 9.2, deco=rich)


def court_front(f, Lg, E=13.0):
    """The old château: brick panels framed in stone, busts on consoles, gilded balconies, a balustrade of vases."""
    a, b = -Lg / 2, Lg / 2
    n = max(1, int(round(Lg / 4.0))); g = Lg / n
    with S(f, Lg):
        us = [a + (i + 0.5) * g for i in range(n)]
        if g > 2.4:
            grid(BR, a, b, FOUND, E, [(0.9, 4.9), (6.5, 10.9)], [(u, 1.5) for u in us], BRICK, 0.35, glass=GLASS, share=0.0, seed=n)
            for u in us:
                for y0, y1 in ((0.9, 4.9), (6.5, 10.9)):
                    o = op(u, 1.5, y0, y1, 0); band(ST, o, 0.32, STONE_L, 0.12, foot=True); panes(o, 0.35, 1)
                rect(AU, u - 0.85, u + 0.85, 6.4, 7.3, GILT, 0.42); bx(ST, u - 0.95, u + 0.95, 6.1, 6.4, 0, 0.5, STONE_L, "xXZyY")
        else:
            rect(BR, a, b, FOUND, E, BRICK)
        for i in range(n + 1):
            u = min(max(a + i * g, a + 0.42), b - 0.42)
            bx(ST, u - 0.42, u + 0.42, 0.7, E - 0.6, 0, 0.12, STONE_L, "xXZ")
            if g > 2.4 and f.a[1] > -16 and abs(f.a[0]) < 13:
                for y in (3.0, 9.0):
                    bx(ST, u - 0.25, u + 0.25, y - 0.35, y, 0.1, 0.55, STONE_L, "xXZyY"); ball(SC, u, y + 0.45, 0.33, 0.33, MARBLE, 5, (0.9, 1.3, 0.8))
        rect(ST, a, b, 0.0, 0.8, SHADE, 0.16); cornice(ST, a, b, 5.5, 0.5, 0.22, STONE_L); cornice(ST, a - 0.3, b + 0.3, E - 0.7, 0.7, 0.5, STONE_L)
        if Lg > 2:
            parapet(Lg, E, 4.0, deco=False)


def stone_front(f, Lg, E=17.5):
    """The Gabriel wing and the Pavillon Dufour: a giant Corinthian order over a rusticated ground floor; the ends
    towards the town under a pediment, «À toutes les gloires de la France»."""
    a, b = -Lg / 2, Lg / 2
    n = max(1, int(round(Lg / 3.7))); g = Lg / n
    town = f.n[1] < -0.7 and Lg > 10 and f.a[1] < -100
    with S(f, Lg):
        if g < 2.2:
            rect(ST, a, b, FOUND, E, WALL)
        else:
            us = [a + (i + 0.5) * g for i in range(n)]
            grid(ST, a, b, FOUND, E, [(1.3, 4.3), (6.6, 10.6), (12.4, 14.6)], [(u, 1.4) for u in us], WALL, 0.35, glass=GLASS, share=0.1, seed=n)
            for u in us:
                band(ST, op(u, 1.4, 6.6, 10.6, 0), 0.25, STONE_L, 0.1, foot=True); slab(ST, [(u - 1.1, 11.0), (u + 1.1, 11.0), (u, 11.7)], 0, 0.35, STONE_L, back=False)
            for i in range(n + 1):
                u = min(max(a + i * g, a + 0.5), b - 0.5)
                if town:
                    column(ST, u, 1.0, 5.6, 15.4, 0.5, STONE_L, "corinthian", 7, cmat=SC)
                else:
                    bx(ST, u - 0.42, u + 0.42, 5.6, 14.6, 0, 0.22, STONE_L, "xXZ"); bx(ST, u - 0.55, u + 0.55, 14.6, 15.4, 0, 0.34, STONE_L, "xXZy")
        w = 1.6 if town else 0.0
        rect(ST, a, b, 0.0, 0.8, SHADE, 0.16)
        if town:
            bx(ST, a, b, FOUND, 5.6, 0, 1.75, STONE_L, "xXZY"); bx(ST, a, b, 15.4, 16.6, 0, 1.6, STONE_L, "xXZy")
            for u in us:
                flat(GL, shape(op(u, 1.5, 0.8, 4.4, 0.75)), GLASS, 1.8)
            letters("A TOUTES LES GLOIRES DE LA FRANCE", 15.78, 1.64, 0.055, IRON, IR)
        else:
            cornice(ST, a, b, 5.0, 0.6, 0.3, STONE_L)
        cornice(ST, a - 0.3, b + 0.3, 16.6, 0.9, 0.7, STONE_L, w, True)
        if town:
            with at(0, 0, 1.6):
                pediment(ST, Lg / 2 + 0.3, E, E + 3.6, STONE_L, 0.7, 0.7, 10); trophy(0, E + 0.8, 0.1)
            for q in (-1, 1):
                up(SL, [(q * (Lg / 2 + 0.3), E, 1.9), (0, E + 3.6, 1.9), (0, E + 3.6, -6.5), (q * (Lg / 2 + 0.3), E, -2.0)], SLATE)
        elif Lg > 2.2:
            parapet(Lg, E, 6.0, deco=False)


def gilded_dormer(u, E, h, inset, gold=True):
    w0 = -inset * 0.32
    y0 = E + h * 0.18
    c = GILT if gold else (0.72, 0.71, 0.68)
    m = AU if gold else SC
    bx(SL, u - 0.7, u + 0.7, y0, y0 + 2.2, w0 - 1.9, w0, SLATE, "xXY")
    o = op(u, 0.95, y0 + 0.2, y0 + 2.1, 0.47); flat(GL, shape(o, n=2), GLASS, w0 + 0.03); band(m, o, 0.3, c, w0 + 0.12, foot=gold, n=2)
    if gold:
        ball(AU, u, y0 + 2.6, w0 + 0.05, 0.4, GILT, 5, (1.4, 0.8, 0.5))


def mansard(P, E, h, inset, gild=True, dormers=True, top_c=LEAD, faces=None):
    P = ccw(P)
    Q = [tuple(q) for q in offset(P, -inset)]
    loop(SL, P, E, Q, E + h, SLATE, "up")
    mesh(SC, cap(Q, E + h, top_c))
    for a, b, Lg in sides(Q):
        if Lg < 0.6:
            continue
        with side(a, b):
            if gild:                                                           # the gilded lead: a moulding, a lace of shells and a crest
                bx(AU, -Lg / 2, Lg / 2, E + h - 0.2, E + h + 0.35, -0.25, 0.22, GILT, "zZYy")
                k = max(1, int(Lg / 1.5))
                for i in range(k):
                    u = -Lg / 2 + (i + 0.5) * Lg / k
                    add(AU, [(u - 0.45, E + h - 0.2, 0.2), (u + 0.45, E + h - 0.2, 0.2), (u, E + h - 0.85, 0.02)], GILT, (0, 0, 1))
                    add(AU, [(u - 0.4, E + h + 0.35, 0.0), (u + 0.4, E + h + 0.35, 0.0), (u, E + h + (1.1 if i % 3 == 1 else 0.7), 0.0)], GILT, (0, 0, 1))
            else:
                bx(SC, -Lg / 2, Lg / 2, E + h - 0.12, E + h + 0.15, -0.2, 0.15, LEAD, "zZY")
    if dormers:
        for f, Lg in faces if faces is not None else outer_faces([P], 6.0):
            k = max(1, int(Lg // 4.0))
            with S(f, Lg):
                for j in range(k):
                    gilded_dormer((j - (k - 1) / 2) * 4.0, E, h, inset, gild)


# ── The palace ───────────────────────────────────────────────────────────────
E_IT, E_MANS, E_GAB = 19.0, 13.0, 17.5


def is_rich(f, Lg):
    m = f.a + f.t * Lg / 2
    if f.n[1] > 0.7:
        return m[1] > 30 or -47 < m[1] < -40 or (abs(m[0]) > 160 and m[1] > -70)
    return abs(f.n[0]) > 0.7 and ((-46 < m[1] < 42 and abs(m[0]) > 47) or m[0] > 205 or m[0] < -205)


def lead_roof(outer, holes, E):
    """The low lead roofs behind the balustrades, with the ridges that run along the wings."""
    P = ccw(outer)
    mesh(SL, cap(P, E + 0.25, LEAD, holes=[ccw(h) for h in holes]))
    ok = lambda x, z: inside(x, z, P) and not any(inside(x, z, h) for h in holes)          # noqa: E731
    for x0, x1, z0, z1, h in ((58, 206, -58, -48, 1.7), (-164, -58, -58, -48, 1.7), (-46, 46, 29.5, 38, 2.2), (-46, -36, -36, 26, 1.8), (36, 46, -36, 26, 1.8), (62, 200, -86, -74, 1.7), (-164, -90, -86, -74, 1.7)):
        lx = x1 - x0 > z1 - z0
        n = int(max(x1 - x0, z1 - z0) / 2)
        run = []
        for i in range(n + 1):                                                 # only where there is a roof all across
            t = i / n
            pts = [(x0 + (x1 - x0) * t, z) for z in (z0, (z0 + z1) / 2, z1)] if lx else [(x, z0 + (z1 - z0) * t) for x in (x0, (x0 + x1) / 2, x1)]
            if all(ok(*q) for q in pts):
                run.append(t)
            if run and (i == n or not all(ok(*q) for q in pts)):
                if (run[-1] - run[0]) * n > 7:
                    a, b = run[0], run[-1]
                    X0, X1, Z0, Z1 = (x0 + (x1 - x0) * a, x0 + (x1 - x0) * b, z0, z1) if lx else (x0, x1, z0 + (z1 - z0) * a, z0 + (z1 - z0) * b)
                    hip(SL, [(X0, Z1), (X1, Z1), (X1, Z0), (X0, Z0)] if lx else [(X0, Z0), (X0, Z1), (X1, Z1), (X1, Z0)], E + 0.25, h, np.array(LEAD) * 0.86)
                run = []


def palace():
    global BOUND
    pal = D["palace"][0]
    BOUND = ring_segs([pal[0]] + pal[1])
    for key in ("z_italian", "z_opera"):
        for rings in D[key]:
            for f, Lg in outer_faces([rings[0]] + rings[1], 0.05):
                italian_front(f, Lg, E_IT, is_rich(f, Lg))
            for P in [rings[0]] + rings[1]:                                    # the hidden walls between zones, above the lower roofs
                for a, b, l in sides(P):
                    m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                    if seg_dist(m[0], m[1], BOUND) > 0.3:
                        with side(*((a, b) if P is rings[0] else (b, a))):
                            rect(ST, -l / 2, l / 2, 10.0, E_IT + 0.2, WALL)
            if key == "z_italian":
                lead_roof(rings[0], rings[1], E_IT)
            else:
                mesh(SL, cap(ccw(rings[0]), E_IT + 0.1, LEAD))
                hip(SL, [(-207.0, -46.0), (-207.0, -107.0), (-184.0, -107.0), (-184.0, -46.0)], E_IT + 0.2, 11.0, SLATE)      # the great roof of the Opera
                bx(SL, -199, -192, E_IT + 9.5, E_IT + 11.6, -96, -57, LEAD, "xXzZY")
    for rings in D["z_mansard"]:
        for f, Lg in outer_faces([rings[0]] + rings[1], 0.05):
            court_front(f, Lg, E_MANS)
        mesh(SL, cap(ccw(rings[0]), E_MANS + 0.1, LEAD))
        mansard(offset(ccw(rings[0]), -0.9), E_MANS + 0.1, 6.2, 3.2, faces=[x for x in outer_faces([rings[0]], 6.0)])
        for x, z in ((-40, -30), (-40, -55), (37, -30), (37, -47), (-18, 20), (18, 20), (-24, -5), (21, -12)):         # brick chimneys
            bx(BR, x - 1.4, x + 1.4, E_MANS + 5, E_MANS + 9.6, z - 0.6, z + 0.6, BRICK, "xXzZ"); bx(ST, x - 1.6, x + 1.6, E_MANS + 9.6, E_MANS + 10.0, z - 0.8, z + 0.8, STONE_L, "xXzZYy")
    for key in ("z_gabriel", "z_dufour"):
        for rings in D[key]:
            for f, Lg in outer_faces([rings[0]] + rings[1], 0.05):
                stone_front(f, Lg, E_GAB)
            mesh(SL, cap(ccw(rings[0]), E_GAB + 0.1, LEAD))
    for key, E, c, m in (("z_mansard", E_MANS, BRICK, BR), ("z_gabriel", E_GAB, WALL, ST), ("z_dufour", E_GAB, WALL, ST)):       # where two zones meet
        for rings in D[key]:
            for a, b, l in sides(rings[0]):
                if seg_dist((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, BOUND) > 0.3:
                    with side(a, b):
                        rect(m, -l / 2, l / 2, FOUND, E, c)
    clock_pavilion()
    mesh(SC, merge(marble_court()))


def clock_pavilion():
    """The heart of the palace: the King's bedchamber behind its gilded balcony, and the clock between Hercules and Mars."""
    zb = max(p[1] for p in D["marbre"][0][0])
    with at(180, 0, zb - 0.55):
        us = (-3.7, 0.0, 3.7)
        lo = [op(u, 2.2, 0.5, 5.2, 0) for u in us]; hi = [op(u, 2.2, 6.9, 12.0, 1.1) for u in us]; at_ = [op(u, 1.9, 14.3, 17.4, 0) for u in us]
        wall(ST, -6.1, 6.1, -0.5, 18.4, STONE_L, 0, lo + hi + at_)
        for o in lo + hi + at_:
            recess(ST, o, 0.45, SHADE, GLASS, pmat=GL); panes(o, 0.45, 3); band(ST, o, 0.2, WALL, 0.08)
        for u in (-5.45, -1.85, 1.85, 5.45):
            for y0, y1 in ((7.2, 12.0), (14.2, 17.5)):
                rect(BR, u - 0.42, u + 0.42, y0, y1, BRICK, 0.05); ball(SC, u, (y0 + y1) / 2, 0.15, 0.36, MARBLE, 5, (0.9, 1.4, 0.8))
        for s in (-1, 1):
            add(ST, [(s * 6.1, -0.5, 0), (s * 6.1, -0.5, -5), (s * 6.1, 18.4, -5), (s * 6.1, 18.4, 0)], WALL, (s, 0, 0))
            for u in (1.35, 2.35, 5.1, 6.1):
                column(ST, s * u, 1.3, 0.1, 5.9, 0.3, (0.60, 0.40, 0.37), "ionic", 8, cmat=SC, cc=STONE_L)
        cornice(ST, -6.4, 6.4, 12.7, 0.7, 0.45, STONE_L, 0, True); cornice(ST, -6.4, 6.4, 18.0, 0.7, 0.45, STONE_L, 0, True)
        bx(ST, -6.6, 6.6, 5.9, 6.35, 0, 1.8, STONE_L, "xXZyY")
        for i in range(34):
            u = -6.5 + 13.0 * i / 33
            rect(AU, u - 0.09, u + 0.09, 6.35, 7.35, GILT if i % 4 == 0 else IRON, 1.72)
        bx(AU, -6.55, 6.55, 7.35, 7.47, 1.66, 1.78, GILT)
        for u in us:
            balustrade(ST, u - 0.95, u + 0.95, 13.4, 0.85, STONE_L, 0.05, 0.4)
        y = 20.6
        disc(SC, 0, y, 1.05, (0.18, 0.42, 0.62), 0.25, 20); ring(AU, 0, y, 1.05, 1.35, GILT, 0.3, 20)
        for k in range(12):
            t = math.pi * k / 6; bar(AU, (0.62 * math.sin(t), y + 0.62 * math.cos(t)), (0.95 * math.sin(t), y + 0.95 * math.cos(t)), 0.09, GILT, 0.28)
        ball(AU, 0, y, 0.28, 0.35, GILT, 8, (1, 1, 0.3)); bar(AU, (0, y), (0.55, y + 0.5), 0.08, GILT, 0.33)
        slab(ST, [(-2.6, 18.7), (2.6, 18.7), (1.7, 21.4), (0.8, 22.4), (-0.8, 22.4), (-1.7, 21.4)], -0.8, 0.2, STONE_L)
        for s in (-1, 1):
            figure(SC, s * 2.6, 18.7, 0.1, 3.4, STONE_L, robe=True, lean=-38 * s, seg=6); figure(SC, s * 4.9, 18.7, 0.1, 2.6, STONE_L, lean=-55 * s, robe=True, seg=5)
            trophy(s * 5.6, 18.7, -0.2)
    hip(SL, [(-6.4, zb + 6), (6.4, zb + 6), (6.4, zb - 0.3), (-6.4, zb - 0.3)], 18.6, 2.0, LEAD)


def marble_court():
    """The Cour de Marbre: black-and-white marble in a diagonal checker, a little above the Cour Royale."""
    out = []
    P = ccw(D["marbre"][0][0])
    out.append(extrude(P, -1.2, -0.02, MARBLE))
    c = 1.6
    xs = [p[0] for p in P]; zs = [p[1] for p in P]
    for i in range(int(min(xs) // c) - 1, int(max(xs) // c) + 2):
        for j in range(int(min(zs) // c) - 1, int(max(zs) // c) + 2):
            sq = [(i * c, j * c), ((i + 1) * c, j * c), ((i + 1) * c, (j + 1) * c), (i * c, (j + 1) * c)]
            piece = clip_convex(P, sq)
            if len(piece) < 3 or abs(ring_area(piece)) < 0.05:
                continue
            col = MARBLE_K if (i + j) % 2 else MARBLE
            out.append(cap(piece, 0.0, col))
    return out


def chapel():
    """The Royal Chapel (Hardouin-Mansart and de Cotte, 1699–1710): the tall windows between Corinthian pilasters, the
    statues of the balustrade and the steep slate roof with its gilded lead."""
    P = ccw(D["chapel"][0][0])
    xs = [p[0] for p in P]; zs = [p[1] for p in P]
    cx = (min(xs) + max(xs)) / 2
    for a, b, Lg in sides(P):
        with side(a, b):
            n = max(1, int(round(Lg / 4.4))); g = Lg / n
            us = [-Lg / 2 + (i + 0.5) * g for i in range(n)]
            al = [q for u in us for q in (op(u, min(1.9, 0.5 * g), 2.0, 8.8, min(1.9, 0.5 * g) / 2), op(u, min(2.3, 0.56 * g), 13.6, 23.2, min(2.3, 0.56 * g) / 2))] if g > 2.0 else []
            wall(ST, -Lg / 2, Lg / 2, FOUND, 26.0, WALL, 0, al)
            for o in al:
                recess(ST, o, 0.5, SHADE, GLASS, pmat=GL); band(ST, o, 0.25, STONE_L, 0.12); panes(o, 0.5, 3)
            for i in range(n + 1):
                u = min(max(-Lg / 2 + i * g, -Lg / 2 + 0.4), Lg / 2 - 0.4)
                if g > 1.8:
                    bx(ST, u - 0.4, u + 0.4, 12.4, 24.1, 0, 0.3, STONE_L, "xXZ"); bx(ST, u - 0.52, u + 0.52, 24.1, 25.0, 0, 0.42, STONE_L, "xXZy"); bx(ST, u - 0.55, u + 0.55, FOUND, 11.4, 0, 0.6, WALL, "xXZY")
                    if i < n:
                        stat(u, 27.4, -0.1)
            rect(ST, -Lg / 2, Lg / 2, 0, 1.0, SHADE, 0.2); cornice(ST, -Lg / 2 - 0.2, Lg / 2 + 0.2, 11.4, 0.9, 0.5, STONE_L); cornice(ST, -Lg / 2 - 0.3, Lg / 2 + 0.3, 25.0, 1.0, 0.7, STONE_L)
            if Lg > 1.5:
                balusters(-Lg / 2, Lg / 2, 26.0, 1.3, 0.05)
    mesh(SL, cap(P, 26.0, LEAD))
    Q = [tuple(q) for q in offset(P, -1.5)]
    zr0, zr1 = min(zs) + 12.5, max(zs) - 4.0
    E, R = 26.6, 40.0
    rid = lambda q: (cx, min(max(q[1], zr0), zr1))                              # noqa: E731
    loop(SL, Q, E, [rid(q) for q in Q], R, SLATE, "up")
    loop(ST, Q, 26.0, Q, E, WALL, "out")
    for a, b, Lg in sides(Q):
        with side(a, b):
            bx(AU, -Lg / 2, Lg / 2, E - 0.1, E + 0.45, -0.2, 0.12, GILT, "zZY")
    for i in range(len(Q)):                                                    # gilded hips over the apse
        q = Q[i]
        if q[1] < zr0 - 1:
            limb(AU, (q[0], E, q[1]), (cx, R, zr0), 0.16, 0.12, GILT, 4)
    bx(AU, cx - 0.35, cx + 0.35, R - 0.3, R + 0.5, zr0, zr1, GILT)
    for i, z in enumerate(np.linspace(zr0, zr1, 19)):
        lat(AU, [(0.3, R + 0.5), (0.45, R + 1.0), (0.0, R + (1.9 if i % 3 == 0 else 1.4))], GILT, 5, cx, z)
    for z, an in ((zr0, 180), (zr1, 0)):
        with at(an, cx, z):
            for s in (-1, 1):
                lat(AU, [(0.45, R + 0.3), (0.5, R + 1.6), (0.0, R + 2.7)], GILT, 6, s * 0.7, 0.3); add(AU, [(s * 0.8, R + 1.7, 0.2), (s * 2.1, R + 2.9, 0.2), (s * 1.5, R + 1.2, 0.2)], GILT, (0, 0, 1))
    bx(AU, cx - 0.12, cx + 0.12, R + 1, R + 5.6, zr0 - 0.12, zr0 + 0.12, GILT); bx(AU, cx - 1.0, cx + 1.0, R + 4.1, R + 4.35, zr0 - 0.12, zr0 + 0.12, GILT); ball(AU, cx, R + 2.2, zr0, 0.55, GILT, 8)
    hw = (max(xs) - min(xs)) / 2 - 1.5
    for s in (-1, 1):                                                          # the lucarnes
        with at(90 * s, cx + s * hw * 0.62, 0):
            for z in np.linspace(zr0 + 1, zr1 - 2, 4):
                u = -s * z
                y = E + (R - E) * 0.38
                bx(SL, u - 0.8, u + 0.8, y - 0.8, y + 0.9, -2.2, 0.0, SLATE, "xXY"); disc(GL, u, y, 0.55, GLASS, 0.03, 10); ring(AU, u, y, 0.55, 0.95, GILT, 0.1, 10); ball(AU, u, y + 1.2, 0, 0.35, GILT, 5, (1.3, 0.8, 0.5))


def ministers():
    """The two Ailes des Ministres on the Cour d'Honneur: brick and stone, three floors, slate mansards."""
    for P, rl in D["min_parts"]:
        P = ccw(P)
        y0 = float(court_level(max(p[1] for p in P)))
        yb = float(court_level(min(p[1] for p in P))) - 3.0 - y0
        E = 12.4
        with at(0, 0, 0, y0):
            fs = []
            for a, b, Lg in sides(P):
                with side(a, b):
                    if Lg < 3:
                        rect(BR, -Lg / 2, Lg / 2, yb, E, BRICK); cornice(ST, -Lg / 2, Lg / 2, E - 0.6, 0.6, 0.5, STONE_L); continue
                    n = max(1, int(round(Lg / 4.0)))
                    us = [-Lg / 2 + (i + 0.5) * Lg / n for i in range(n)]
                    ro = [(0.9, 3.8), (4.8, 7.8), (8.7, 11.1)]
                    grid(BR, -Lg / 2, Lg / 2, yb, E, ro, [(u, 1.3) for u in us], BRICK, 0.28, glass=GLASS, share=0.0, seed=n, mull=False)
                    for i in range(n + 1):
                        if i % 3 == 0 or i == n:
                            u = min(max(-Lg / 2 + i * Lg / n, -Lg / 2 + 0.45), Lg / 2 - 0.45)
                            rect(ST, u - 0.42, u + 0.42, 0.8, E - 0.6, STONE_L, 0.09)
                    rect(ST, -Lg / 2, Lg / 2, yb, 0.8, SHADE, 0.12); cornice(ST, -Lg / 2 - 0.3, Lg / 2 + 0.3, E - 0.6, 0.6, 0.5, STONE_L)
                d = np.array([(a[0] - b[0]) / Lg, (a[1] - b[1]) / Lg])
                fs.append((Face(b, d, np.array([d[1], -d[0]])), Lg))
            mansard(P, E, 3.0 + 2.2 * rl, 2.6, gild=False, faces=[x for x in fs if x[1] > 6])


# ── Forecourts, gates and the statue of Louis XIV ────────────────────────────
def court_cap(P, c, levfn, y_off=0.0, skirt=3.0):
    """A paved court whose vertices follow levfn(z), with a skirt down into the ground."""
    P = ccw(densify(P, 10.0))
    pts, tris = triangulate(P)
    y = levfn(pts[:, 1]) + y_off
    top = Mesh(np.stack([pts[:, 0], y, pts[:, 1]], 1), tris[:, ::-1], c)
    V, F = [], []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        ya, yb = float(levfn(P[i][1])) + y_off, float(levfn(P[j][1])) + y_off
        o = len(V)
        V += [(P[i][0], ya - skirt, P[i][1]), (P[j][0], yb - skirt, P[j][1]), (P[j][0], yb, P[j][1]), (P[i][0], ya, P[i][1])]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    return [top, Mesh(V, F, STONE_D)]


def railing(pts, h, spacing=0.6):
    """Wrought iron between stone plinth and gilded spikes."""
    pts = densify(simple(pts, 0.05, False), 6.0, closed=False)
    for a, b in zip(pts, pts[1:]):
        Lg = math.dist(a, b)
        y = float(court_level((a[1] + b[1]) / 2))
        n = max(1, int(Lg / spacing))
        with side(a, b):
            bx(ST, -Lg / 2, Lg / 2, y - 1.0, y + 0.6, -0.4, 0.4, SHADE, "zZY")
            for v, t, c, m in ((0.8, 0.09, IRON, IR), (1.5, 0.12, GILT, AU), (h, 0.12, GILT, AU)):
                rect(m, -Lg / 2, Lg / 2, y + v, y + v + t, c, 0.04); add(m, [(-Lg / 2, y + v, -0.04), (Lg / 2, y + v, -0.04), (Lg / 2, y + v + t, -0.04), (-Lg / 2, y + v + t, -0.04)], c, (0, 0, -1))
            for i in range(n):
                u = -Lg / 2 + (i + 0.5) * Lg / n
                for w in (1, -1):
                    add(IR, [(u - 0.035, y + 0.6, 0.02 * w), (u + 0.035, y + 0.6, 0.02 * w), (u + 0.035, y + h + 0.2, 0.02 * w), (u - 0.035, y + h + 0.2, 0.02 * w)], IRON, (0, 0, w))
                    add(AU, [(u - 0.1, y + h + 0.2, 0.02 * w), (u + 0.1, y + h + 0.2, 0.02 * w), (u, y + h + 0.75, 0.02 * w)], GILT, (0, 0, w))
            bx(IR, -Lg / 2 - 0.12, -Lg / 2 + 0.12, y, y + h + 0.5, -0.12, 0.12, IRON, "xXzZ"); ball(AU, -Lg / 2, y + h + 0.8, 0, 0.28, GILT, 5, (1, 1.4, 1))


def pier(x, z, y, h, w=1.4, top=None):
    bx(ST, x - w / 2, x + w / 2, y - 1.0, y + h, z - w / 2, z + w / 2, WALL, "xXzZ"); bx(ST, x - w / 2 - 0.2, x + w / 2 + 0.2, y + h, y + h + 0.4, z - w / 2 - 0.2, z + w / 2 + 0.2, STONE_L, "xXzZYy")
    if top == "group":                                                         # the Victories over the Empire and over Spain
        with at(180, x, z):
            figure(SC, 0, y + h + 0.4, 0, 3.0, STONE_L, robe=True, wings=1.0, seg=6); figure(SC, 0.8, y + h + 0.4, 0.4, 1.6, STONE_L, robe=True, seg=5)
    elif top == "urn":
        mesh(SC, urn_(x, y + h + 0.4, z, 1.3))


def royal_gate(mid, t):
    """The gate of the Grille royale: gilded posts, the arms of France and the crown."""
    y = float(court_level(mid[1]))
    a, b = np.array(mid) - t * 4.0, np.array(mid) + t * 4.0
    if b[0] > a[0]:
        a, b = b, a
    with side(tuple(a), tuple(b)):
        for s in (-1, 1):
            for u in (2.7, 4.0):
                bx(IR, s * u - 0.22, s * u + 0.22, y, y + 5.4, -0.22, 0.22, IRON, "xXzZ"); bx(AU, s * u - 0.3, s * u + 0.3, y + 5.4, y + 5.7, -0.3, 0.3, GILT); ball(AU, s * u, y + 6.1, 0, 0.35, GILT, 6)
                rect(AU, s * u - 0.12, s * u + 0.12, y + 1.0, y + 5.0, GILT, 0.24)
        bx(AU, -4.2, 4.2, y + 5.0, y + 5.3, -0.12, 0.12, GILT)
        for i in range(18):
            u = -2.4 + 4.8 * (i + 0.5) / 18
            bx(IR, u - 0.03, u + 0.03, y + 0.1, y + 5.0, -0.03, 0.03, IRON, "xXzZ")
        slab(AU, [(-3.4, y + 5.3), (3.4, y + 5.3), (2.3, y + 6.2), (1.2, y + 7.4), (-1.2, y + 7.4), (-2.3, y + 6.2)], -0.05, 0.05, GILT)
        for w in (1, -1):
            ball(AU, 0, y + 6.5, 0.1 * w, 0.75, (0.20, 0.32, 0.60), 8, (0.9, 1.1, 0.2))
        ball(AU, 0, y + 7.9, 0, 0.7, GILT, 8, (1, 0.8, 1)); bx(AU, -0.1, 0.1, y + 8.3, y + 9.2, -0.1, 0.1, GILT)


def court_works():
    out = []
    for key, c in (("royale", SETT), ("honneur", tint(SETT, 0.03)), ("cour_princes", SETT), ("cour_haute", SETT), ("cour_basse", SETT)):
        for rings in D[key]:
            out += court_cap(rings[0], c, court_level, 0.0)
    for rings in D["place"]:
        out += court_cap(rings[0], (0.66, 0.64, 0.60), court_level, 0.0)
    mesh("losas", merge(out))
    g = [tuple(p) for p in D["grille_royale"]]
    mid = min(g, key=lambda p: abs(p[0])); i = g.index(mid)
    a, b = np.array(g[max(i - 1, 0)]), np.array(g[min(i + 1, len(g) - 1)])
    t = (b - a) / (np.linalg.norm(b - a) or 1)
    railing(g, 3.6)
    royal_gate(mid, t)
    g = D["grille_honneur"]
    railing([g[0], g[-1]], 3.0)
    for p in (g[0], g[-1]):
        pier(p[0], p[1], float(court_level(p[1])), 4.2, 2.6, "group")
    for line in D["balustrades"] + D["court_walls"]:
        pts = densify(simple(line, 0.15, False), 13.0, closed=False)
        for a, b in zip(pts, pts[1:]):
            l = math.dist(a, b)
            if l < 0.3:
                continue
            y = float(court_level((a[1] + b[1]) / 2))
            with side(a, b):
                bx(ST, -l / 2, l / 2, y - 1.0, y + 0.15, -0.3, 0.3, SHADE, "zZY"); balusters(-l / 2, l / 2, y + 0.1, 1.15, 0.12, step=1.6); bx(ST, -l / 2 - 0.3, -l / 2 + 0.3, y, y + 1.4, -0.3, 0.3, STONE_L, "xXzZY")
    # Louis XIV on horseback (Cartellier and Petitot, 1836), facing the Avenue de Paris
    x, z = D["statue"]
    y = float(court_level(z))
    bx(ST, x - 2.0, x + 2.0, y - 1.0, y + 0.6, z - 3.8, z + 3.8, SHADE, "xXzZY"); bx(ST, x - 1.3, x + 1.3, y + 0.6, y + 3.6, z - 2.8, z + 2.8, STONE_L, "xXzZ"); bx(ST, x - 1.5, x + 1.5, y + 3.6, y + 4.0, z - 3.0, z + 3.0, STONE_L, "xXzZYy")
    horse(IR, x, y + 4.0, z, 2.9, BRONZE, ang=90, rear=0.05, seg=7)
    with at(180, x, z):
        figure(IR, 0, y + 5.5, 0, 3.9, BRONZE, ra=((-0.3, 0.72, 0.15), (-0.5, 0.78, 0.35)), ll=((0.2, 0.36, 0.14), (0.2, 0.14, 0.02)), rl=((-0.2, 0.36, 0.14), (-0.2, 0.14, 0.02)), seg=6)


# ── The gardens ──────────────────────────────────────────────────────────────
GRID = 16.0


def in_scope(x, z):
    """the Petit Parc to the Apollo fountain, the head of the Grand Canal; not the town side of the palace"""
    x = np.asarray(x, float); z = np.asarray(z, float)
    ok = ((np.abs(x) <= 432) & (z >= -60) & (z <= 845)) | ((np.abs(x) <= 150) & (z >= 845) & (z <= 1060))
    ok &= ~((np.abs(x) < 44) & (z < 20)); ok &= ~((np.abs(x) < 60) & (z < -44))                       # the Cour Royale and the Cour de Marbre
    ok &= ~((x > 336) & (z < 152))                            # the road below the Orangerie
    ok &= ~((x > 198) & (z < -36))                            # the Orangerie's east gallery and the town
    ok &= ~((x < -211) & (z < -30))                           # the town beyond the north end of the palace
    return ok


def forest_mask(X, Z):
    m = np.zeros(np.shape(X), bool)
    for outer, holes in D["forest"]:
        xs = [p[0] for p in outer]; zs = [p[1] for p in outer]
        sel = (X >= min(xs)) & (X <= max(xs)) & (Z >= min(zs)) & (Z <= max(zs))
        if not sel.any():
            continue
        ins = inside_v(X[sel], Z[sel], outer)
        for h in holes:
            ins &= ~inside_v(X[sel], Z[sel], h)
        m[sel] |= ins
    return m


def ground():
    """The gravel of the gardens, following their levels; cells hidden under the bosquets are left out."""
    xs = np.arange(-432, 432.1, GRID); zs = np.arange(-60, 1060.1, GRID)
    X, Z = np.meshgrid(xs, zs)
    Y = L(X, Z)
    ok = in_scope(X, Z)
    fm = forest_mask(X, Z)
    pal = D["palace"][0]
    inpal = inside_v(X, Z, pal[0])
    for h in pal[1]:
        inpal &= ~inside_v(X, Z, h)
    V, F, C = [], [], []
    nz, nx = X.shape
    idx = -np.ones(X.shape, int)
    for j in range(nz - 1):
        for i in range(nx - 1):
            cs = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            cx, cz = X[j, i] + GRID / 2, Z[j, i] + GRID / 2
            if not in_scope(cx, cz):
                continue
            if all(fm[c] for c in cs) or (all(inpal[c] for c in cs) and all(inside(cx + dx, cz + dz, pal[0]) for dx in (-8, 0, 8) for dz in (-8, 0, 8))):
                continue
            for c in cs:
                if idx[c] < 0:
                    idx[c] = len(V)
                    V.append((X[c], Y[c] - 0.02, Z[c]))
            a, b, c2, d = (idx[c] for c in cs)
            F += [(a, d, c2), (a, c2, b)]
    V = np.array(V)
    col = np.array(SAND) * (0.96 + 0.06 * noise3(V, 0.05, 3)[:, None])
    return Mesh(V, F, col)


def surface(outer, holes, dy, c, seed=0, var=0.08, dens=12.0):
    """A flat-ish area (lawn) laid on the ground: its vertices follow the garden levels."""
    outer = densify(outer, dens)
    holes = [densify(h, dens) for h in holes]
    try:
        pts, tris = triangulate(outer, holes)
    except Exception:
        return None
    if len(tris) == 0:
        return None
    y = L(pts[:, 0], pts[:, 1]) + dy
    V = np.stack([pts[:, 0], y, pts[:, 1]], 1)
    col = np.clip(np.outer(1 + var * (noise3(V, 0.04, seed) - 0.5) * 2, c), 0, 1)
    return Mesh(V, tris[:, ::-1], col)


def lawns():
    out = []
    for k, (outer, holes) in enumerate(D["grass"]):
        out.append(surface(outer, holes, 0.12, GRASS, seed=k))
        xs = [p[0] for p in outer]; zs = [p[1] for p in outer]
        if max(zs) < 175 and min(zs) > -45 and abs(ring_area(ccw(outer))) > 180 and not holes:            # the parterres: box and flowers along the edge
            Q = offset(ccw(simple(outer, 0.5)), -1.3)
            if abs(ring_area(Q)) < abs(ring_area(ccw(outer))):
                Q = [tuple(q) for q in Q] + [tuple(Q[0])]
                y = L(np.array([q[0] for q in Q]), np.array([q[1] for q in Q]))
                rb = ribbon(Q, y, 1.7, 0.55, BOX)
                rb.c = np.asarray(rb.c) * np.random.default_rng(k).uniform(0.85, 1.35, (len(rb.c), 1)) if np.ndim(rb.c) == 2 else rb.c
                mesh("jardin", rb)
    return out


def basin(outer, holes, name, rim_w=0.5):
    """A basin: the water level with its stone rim (a curb on the low side of sloping ground)."""
    out = []
    outer = simple(outer, 0.4)
    Pd = densify(outer, 6.0)
    lv = L(np.array([p[0] for p in Pd]), np.array([p[1] for p in Pd]))
    P = ccw(outer)
    yw = float(lv.max()) + 0.15
    ylo = float(lv.min()) - 0.6
    big = abs(ring_area(P)) > 3000
    rw = 0.9 if big else rim_w
    rim = offset(P, rw)
    out.append(extrude(rim, ylo, yw + 0.45, stone(1.02), holes=[P]))
    mesh("water", cap(P, yw + 0.2, WATER, holes=[ccw(h) for h in holes] if holes else ()))
    for h in holes:                                                     # islands (statue plinths)
        out.append(extrude(ccw(h), yw, yw + 0.7, stone(1.04)))
    xs = [p[0] for p in P]; zs = [p[1] for p in P]
    cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
    A = abs(ring_area(P))
    if name == "Bassin de Latone":
        out += latona(cx, cz, yw)
    elif name == "Bassin d'Apollon":
        out += apollo(cx, cz, yw)
    elif 40 < A < 1500:                                                 # a central group or jet
        out.append(lathe([(0.9, 0), (0.6, 0.6), (0.9, 1.1), (0.0, 1.6)], stone(1.05), 6).T(cx, yw, cz))
        if A > 120:
            out.append(statue_(cx, yw + 1.5, cz, 2.0, c=BRONZE if A > 300 else GILT))
    return out


def latona(cx, cz, yw):
    """The Latona fountain: four oval marble tiers rising from the basin, Latona and her children on top, the
    gilded frogs and lizards round them."""
    out = []
    for k, (rx, rz) in enumerate(((10.5, 7.2), (8.0, 5.4), (5.6, 3.8), (3.4, 2.4))):
        ring = [(cx + rx * math.cos(a), cz + rz * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28, endpoint=False)]
        out.append(extrude(ring, yw - 0.5, yw + 0.8 * (k + 1), (0.84, 0.76, 0.72) if k % 2 else stone(1.04)))
        for a in np.linspace(0, 2 * math.pi, 6, endpoint=False):
            out.append(sphere(0.35, GILT, 4, 3).S(1, 0.6, 1).T(cx + (rx - 0.4) * math.cos(a), yw + 0.8 * (k + 1), cz + (rz - 0.4) * math.sin(a)))
    out.append(statue_(cx, yw + 3.2, cz, 3.0))
    return out


def apollo(cx, cz, yw):
    """The Apollo fountain: the gilded lead group of the chariot of the Sun rising from the water (Tuby, 1671)."""
    for k, dx in enumerate((-3.0, -1.0, 1.0, 3.0)):
        horse(AU, cx + dx, yw - 0.6, cz + 3.4 - 0.6 * abs(dx) / 3, 2.3, GILT, ang=-90, rear=0.55, seg=4)
    lat(AU, [(0.2, yw), (2.0, yw + 0.2), (2.2, yw + 1.4), (1.6, yw + 1.7), (0.0, yw + 1.8)], GILT, 10, cx, cz - 1.4)
    figure(AU, cx, yw + 1.6, cz - 1.4, 3.2, GILT, robe=True, seg=6)
    for dx, dz in ((-5.5, 2.5), (5.5, 2.5), (-4.5, -4.5), (4.5, -4.5)):
        ball(AU, cx + dx, yw + 0.4, cz + dz, 0.9, GILT, 6, (1, 0.6, 1.6)); lat(AU, [(0.4, yw + 0.3), (0.45, yw + 1.5), (0.0, yw + 2.3)], GILT, 5, cx + dx, cz + dz)
    for dx, h in ((-1.6, 9), (0, 16), (1.6, 9)):
        lat("water", [(0.35, yw + 0.3), (0.2, yw + 0.6 * h), (0.5, yw + h), (0.0, yw + h + 0.4)], (0.86, 0.91, 0.94), 6, cx + dx, cz + 6.5)
    return []


def basins():
    out = []
    for items, name in D["water"]:
        for outer, holes in items:
            out += basin(outer, holes, name)
    # the Water Parterre: two great basins with low marble rims (OSM: the rim is the building, the water inside)
    for items in D["parterre_eau"]:
        for outer, holes in items:
            out.append(extrude(ccw(outer), -0.8, 0.35, MARBLE, holes=holes))
            for h in holes:
                mesh("water", cap(ccw(h), 0.18, WATER))
            # the bronze river gods and nymphs on the rims
            P = ccw(outer)
            xs = [p[0] for p in P]; zs = [p[1] for p in P]
            cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
            hx, hz = (max(xs) - min(xs)) / 2, (max(zs) - min(zs)) / 2
            for ux, uz in ((0, 1), (0, -1), (1, 0.45), (-1, 0.45), (1, -0.45), (-1, -0.45)):
                x, z = cx + ux * (hx - 1.2), cz + uz * (hz - 1.2)
                out.append(sphere(1.0, BRONZE, 5, 3).S(0.8, 0.7, 1.4).T(x, 0.9, z))
    return out


def hedges():
    """Clipped box and yew: low broderie hedges in the parterres near the palace, taller palisades further out."""
    out = []
    for line, h in D["hedges"]:
        pts = densify(simple(line, 0.35 if line[0][1] < 330 else 0.8, False), 14.0, closed=False)
        xs = np.array([p[0] for p in pts]); zs = np.array([p[1] for p in pts])
        ys = L(xs, zs)
        near = (zs.mean() < 330) or (xs.mean() > 198 and zs.mean() < 152)
        hh = float(h) if h else (0.7 if near else 2.4)
        w = 0.45 if near else 1.0
        out.append(ribbon(pts, ys, w, hh, tint(BOX if near else HEDGE, 0.04)))
    return out


def bridge_rings(outer, holes):
    poly = _orient(outer, True)
    for hh in sorted((_orient(h, False) for h in holes), key=lambda h: -max(p[0] for p in h)):
        poly = _bridge(poly, hh)
    return poly


CELL = 18.0


def bosquets():
    """The bosquets: blocks of trees behind clipped hornbeam palisades. The canopy is a sheet over the block at
    11–19 m with clumps from 3D noise; its edge comes down to the palisade (7 m) round the outline."""
    out = []
    for k, (outer, holes) in enumerate(D["forest"]):
        outer = densify(outer, CELL)
        holes = [densify(h, CELL) for h in holes]
        S = bridge_rings(outer, holes)
        segs = ring_segs([outer] + holes)
        xs = [p[0] for p in outer]; zs = [p[1] for p in outer]
        V, F = [], []
        for i in range(int(min(xs) // CELL), int(max(xs) // CELL) + 1):
            for j in range(int(min(zs) // CELL), int(max(zs) // CELL) + 1):
                sq = [(i * CELL, j * CELL), ((i + 1) * CELL, j * CELL), ((i + 1) * CELL, (j + 1) * CELL), (i * CELL, (j + 1) * CELL)]
                piece = clip_convex(S, sq)
                if len(piece) < 3 or abs(ring_area(piece)) < 0.5:
                    continue
                try:
                    pts, tris = triangulate(piece)
                except Exception:
                    continue
                if len(tris) == 0:
                    continue
                o = len(V)
                V += [(p[0], 0.0, p[1]) for p in pts]
                F += [(o + t[2], o + t[1], o + t[0]) for t in tris]
        if not V:
            continue
        V = np.array(V)
        d = seg_dist(V[:, 0], V[:, 2], segs)
        g = L(V[:, 0], V[:, 2])
        nz = fbm(V * np.array([1, 0, 1]), 0.09, 11 + k, 3)
        top = 11.0 + 8.0 * nz
        edge = 7.0 + 0.0 * nz
        t = np.clip(d / 4.0, 0, 1)
        V[:, 1] = g + edge + (top - edge) * (t * t * (3 - 2 * t))
        col = np.outer(0.72 + 0.5 * (V[:, 1] - g - 7.0) / 12.0 + 0.12 * (noise3(V, 0.3, k) - 0.5), FOL)
        col = col * (1 - 0.25 * (fbm(V, 0.05, 40 + k, 2) - 0.5))[:, None]
        out.append(Mesh(V, F, np.clip(col, 0, 1)))
        # the palisade all round (outer outline and the clearings)
        for ring in [outer] + holes:
            P = ring + [ring[0]]
            ys = L(np.array([p[0] for p in P]), np.array([p[1] for p in P]))
            Vw, Fw, Cw = [], [], []
            for a in range(len(P) - 1):
                o = len(Vw)
                (xa, za), (xb, zb) = P[a], P[a + 1]
                Vw += [(xa, ys[a] - 0.5, za), (xb, ys[a + 1] - 0.5, zb), (xb, ys[a + 1] + 7.0, zb), (xa, ys[a] + 7.0, za)]
                Cw += [HEDGE, HEDGE, FOL, FOL]
                Fw += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
            out.append(Mesh(Vw, Fw, np.array(Cw) * (0.95 + 0.1 * rng.random())))
    return out


def crown_tree(x, z, y, h, r, seed, c=FOL, trunk=True, seg=6):
    """An alley tree: a rounded, slightly ragged crown on its trunk."""
    R = np.random.default_rng(seed)
    out = [cyl(0.25, 0.18, h * 0.4, BARK, 3, caps=False).T(x, y, z)] if trunk else []
    m = lathe([(r * 0.5, h * 0.27), (r * 1.05, h * 0.5), (r * 0.8, h * 0.8), (0.0, h)], c, seg)
    m.v += R.normal(0, r * 0.09, m.v.shape) * (m.v[:, 1:2] < h * 0.99)
    m.R(0, R.uniform(0, 1), 0)
    m.c = np.clip(np.outer(0.66 + 0.55 * (m.v[:, 1] - h * 0.27) / (h * 0.73), c), 0, 1)
    out.append(m.T(x, y, z))
    return out


def topiary(x, z, y, h, kind, c=BOX):
    if kind == "cone":
        return [lathe([(h * 0.24, 0.0), (0.0, h)], tint(c, 0.04), 6).T(x, y, z)]
    if kind == "cypress":
        return [lathe([(0.6, 0.0), (0.75, h * 0.4), (0.0, h)], tint(c, 0.04), 5).T(x, y, z)]
    return [lathe([(h * 0.2, 0.0), (h * 0.3, h * 0.25), (0.0, h * 0.6)], tint(c, 0.05), 5).T(x, y + h * 0.35, z)]


def trees():
    """The trees of the alleys (OSM tree rows, one every 11 m) and the mapped trees and topiaries."""
    out = []
    pts = []
    for line in D["rows"]:
        P = np.array(line, float)
        acc = 5.0
        for a, b in zip(P, P[1:]):
            Lg = float(np.linalg.norm(b - a))
            while acc < Lg:
                pts.append(a + (b - a) * acc / Lg)
                acc += 20.0 if a[1] < 420 else 36.0
            acc -= Lg
    pts = np.array(pts)
    fm = forest_mask(pts[:, 0], pts[:, 1]) if len(pts) else np.zeros(0, bool)
    keep = pts[~fm & in_scope(pts[:, 0], pts[:, 1])]
    ys = L(keep[:, 0], keep[:, 1])
    for k, (p, y) in enumerate(zip(keep, ys)):
        h = 13.0 + 3.0 * rng.random()
        out += crown_tree(p[0], p[1], y, h, 3.4 + 0.6 * rng.random(), 300 + k, tint(FOL, 0.06), p[1] < 420, 6 if p[1] < 420 else 5)
    tn = 0
    for x, z, h, sp in D["trees"]:
        y = float(L(x, z))
        sp = (sp or "")
        hh = float(h) if h else None
        if x > 198 and -62 < z < 152:
            out += topiary(x, z, y, 7.0, "cypress", (0.15, 0.27, 0.13))
        elif hh and hh > 8:
            out += crown_tree(x, z, y, hh, hh * 0.3, 900 + tn, tint(FOL, 0.05)); tn += 1
        elif z > 360:
            out += crown_tree(x, z, y, 14.0, 4.0, 900 + tn, tint(FOL, 0.05), False, 5); tn += 1
        elif "broad" in sp:
            out += topiary(x, z, y, 3.0, "ball", (0.22, 0.38, 0.16))
        else:
            out += topiary(x, z, y, hh or 3.6, "cone", BOX)
    return out


def orangerie():
    """Mansart's Orangerie: the vaulted galleries round the Orangerie parterre, 13 m below the Parterre du Midi.
    The central gallery (its south front of tall arched windows) carries the terrace; the side galleries carry
    the Hundred Steps, falling from the terrace to the level of the parterre and the Pièce d'eau des Suisses."""
    out = []
    P = ccw(densify(D["orangerie"][0][0], 6.0))
    O = ORANGERIE_LEVEL
    x_top, x_bot = 216.0, 334.0

    def top(x, z):
        return 0.0 if x <= x_top else O + 1.0 + (0.0 - O - 1.0) * (1 - min((x - x_top) / (x_bot - x_top), 1.0))
    pts, tris = triangulate(P)
    yv = np.array([top(p[0], p[1]) for p in pts])
    V = np.stack([pts[:, 0], yv, pts[:, 1]], 1)
    col = np.array([SAND if p[0] <= x_top else STONE_L for p in pts])
    out.append(Mesh(V, tris[:, ::-1], col))
    Vw, Fw = [], []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        o = len(Vw)
        ya, yb = top(*P[i]), top(*P[j])
        Vw += [(P[i][0], O - 3.0, P[i][1]), (P[j][0], O - 3.0, P[j][1]), (P[j][0], yb, P[j][1]), (P[i][0], ya, P[i][1])]
        Fw += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    out.append(Mesh(Vw, Fw, stone(1.0)))
    # the stair treads of the Hundred Steps on the side galleries: stripes across them
    for i in range(len(P)):
        a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)])
        Lg = float(np.linalg.norm(b - a))
        if Lg < 2:
            continue
        t = (b - a) / Lg
        n = np.array([t[1], -t[0]])
        mid = (a + b) / 2
        # the inner front towards the parterre: tall arched windows and a balustrade on top
        if inside(mid[0] - n[0] * 0.0 + n[0] * 3.0, mid[1] + n[1] * 3.0, [(198, -62), (340, -62), (340, 152), (198, 152)]):
            f = Face(a, t, n)
            yt = min(top(*a), top(*b))
            if yt - O > 5.0:
                k = max(1, int(round(Lg / 5.0)))
                for q in range(k):
                    u = Lg * (q + 0.5) / k
                    out.append(f.poly(arch_pts(u, O + 0.8, O + 0.8 + (yt - O) * 0.62, 1.4), GLASS, 0.06))
                    out.append(f.slab(u - Lg / k / 2 + 0.2, u - Lg / k / 2 + 0.9, O, yt - 1.2, -0.05, 0.35, stone(1.05)))
            ys = [top(*a), top(*b)]
            out.append(ribbon([a, b], ys, 0.5, 1.1, stone(1.03)))
    for z0 in (-34.0, 142.0):                                                  # the treads
        for x in np.arange(x_top + 2, x_bot, 1.6):
            out.append(B(x, x + 0.35, top(x, z0) + 0.01, top(x, z0) + 0.06, z0 - 9, z0 + 9, STONE_D))
    return out


def garden_steps():
    """Flights of steps and the retaining walls of the gardens, as stone strips and parapets."""
    out = []
    for line, n, inc in D["steps"]:
        if len(line) < 2:
            continue
        a, b = np.array(line[0], float), np.array(line[-1], float)
        if a[1] < 20 and abs(a[0]) < 60:
            continue
        Lg = float(np.linalg.norm(b - a))
        if Lg < 1.0:
            continue
        t = (b - a) / Lg
        f = Face(a, t, np.array([t[1], -t[0]]))
        ya, yb = float(L(*a)), float(L(*b))
        k = max(2, int(n) if n else int(Lg / 0.4))
        k = min(k, 4)
        for q in range(k):
            u0, u1 = Lg * q / k, Lg * (q + 1) / k
            y = ya + (yb - ya) * (q + 0.5) / k
            out.append(f.slab(u0, u1, y - 0.6, y + 0.12, -3.0, 3.0, stone(1.04 - 0.04 * (q % 2))))
    for line in D["retain"]:
        pts = densify(line, 4.0, closed=False)
        ys = L(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
        out.append(ribbon(pts, ys, 0.6, 0.9, stone(1.02)))
    return out


def main():
    load_data()
    from archkit import D as DD
    cnt = lambda: sum(len(f) for v in DD.values() for f in v[1])               # noqa: E731
    k = 0
    for name, fn in (("palace", palace), ("chapel", chapel), ("ministers", ministers), ("courts", court_works), ("ground", lambda: mesh("suelo", ground())), ("lawns", lambda: mesh("suelo", merge(lawns()))),
                     ("basins", lambda: mesh("suelo", merge(basins()))), ("hedges", lambda: mesh("jardin", merge(hedges()))), ("bosquets", lambda: mesh("jardin", merge(bosquets()))),
                     ("trees", lambda: mesh("jardin", merge(trees()))), ("orangerie", lambda: mesh("suelo", merge(orangerie()))), ("steps", lambda: mesh("suelo", merge(garden_steps())))):
        fn()
        print(f"  {name:10s} {cnt() - k:7d}"); k = cnt()
    save(QID, vary=0.08, freq=0.05, plain=("gilt", "water", "slate"), join={"losas": "suelo", "sillares": "stone"})


# ── Data: OpenStreetMap elements (© OpenStreetMap contributors, ODbL) in model metres; levels of the ground ──
DATA_JSON = r'''{"palace":[[[[-84.9,-64.9],[-50.0,-65.4],[-50.3,-88.2],[-52.7,-88.2],[-52.8,-101.2],[-50.4,-101.2],[-50.4,-104.7],[-48.8,-104.7],[-48.8,-106.6],[-34.2,-106.7],[-34.2,-104.6],[-31.7,-104.6],[-31.7,-101.5],[-29.9,-101.5],[-29.8,-88.0],[-31.3,-88.0],[-31.1,-68.7],[-29.7,-68.7],[-29.6,-52.3],[-32.5,-52.3],[-32.5,-48.7],[-29.6,-48.7],[-29.6,-40.2],[-19.9,-40.1],[-19.7,-14.5],[-11.8,-14.5],[-11.5,14.6],[11.8,14.8],[11.7,-14.8],[19.3,-14.8],[19.1,-39.9],[30.0,-39.8],[29.8,-50.1],[33.2,-50.0],[32.7,-87.4],[29.4,-87.5],[29.2,-102.9],[30.7,-102.9],[30.7,-104.2],[33.4,-104.1],[33.4,-107.1],[44.8,-107.0],[44.8,-104.1],[48.3,-104.0],[48.3,-102.6],[50.5,-102.5],[50.3,-90.3],[48.2,-90.4],[48.1,-87.2],[44.3,-87.3],[44.3,-59.0],[62.7,-58.7],[62.9,-86.1],[61.6,-88.0],[61.6,-103.9],[78.3,-103.8],[78.3,-102.4],[123.6,-102.3],[123.9,-103.5],[146.3,-103.4],[146.7,-101.9],[193.2,-101.5],[193.5,-103.1],[210.0,-103.0],[209.6,-68.7],[210.6,-68.1],[210.8,-58.3],[209.8,-58.3],[209.8,-54.4],[210.8,-54.2],[210.7,-42.3],[186.6,-42.6],[186.7,-44.7],[145.1,-44.8],[143.6,-43.3],[128.8,-43.3],[128.0,-44.7],[84.3,-44.9],[83.4,-43.4],[65.7,-43.6],[65.0,-45.0],[49.2,-44.9],[48.4,-26.3],[49.5,-26.2],[49.3,-14.2],[50.5,-14.3],[50.2,-1.4],[49.1,-1.4],[49.1,1.7],[50.5,2.5],[50.4,11.0],[49.3,12.0],[48.8,19.2],[50.4,19.2],[50.2,28.1],[49.1,28.9],[49.1,39.9],[37.9,40.1],[37.9,41.5],[28.6,41.5],[28.6,40.1],[7.5,40.1],[7.5,41.2],[-10.4,41.3],[-10.4,40.0],[-31.2,40.0],[-31.2,41.2],[-39.8,41.2],[-39.8,40.1],[-51.5,40.2],[-51.8,28.8],[-52.7,28.2],[-53.0,21.7],[-51.8,21.3],[-51.7,12.7],[-53.1,10.3],[-53.2,3.7],[-51.8,3.3],[-51.6,-2.3],[-53.4,-4.9],[-53.5,-11.9],[-52.0,-13.0],[-52.4,-23.4],[-50.2,-23.2],[-50.0,-34.3],[-52.1,-34.4],[-51.9,-45.8],[-64.1,-46.3],[-64.4,-44.6],[-85.1,-44.4],[-84.9,-46.0],[-125.2,-45.3],[-125.5,-43.6],[-143.8,-43.6],[-143.9,-45.3],[-184.6,-45.2],[-184.7,-43.2],[-207.4,-43.5],[-207.4,-65.4],[-211.5,-65.5],[-211.4,-102.6],[-206.7,-102.6],[-206.7,-110.0],[-179.4,-110.1],[-179.4,-103.3],[-87.8,-103.2],[-87.6,-97.7],[-85.3,-97.7],[-85.1,-88.2],[-122.1,-88.2],[-121.8,-64.1],[-84.9,-64.2]],[[[-175.3,-63.3],[-175.2,-88.1],[-146.5,-88.0],[-146.5,-63.2]],[[-35.6,20.5],[-35.6,10.7],[-27.6,10.7],[-27.6,20.5]],[[-33.4,-0.0],[-33.4,-8.5],[-28.0,-8.6],[-28.0,-0.1]],[[22.3,16.9],[22.3,9.7],[32.3,9.7],[32.3,21.9],[25.5,21.9],[25.5,16.9]],[[23.3,-0.5],[23.3,-8.5],[33.1,-8.4],[33.0,-0.4]],[[86.4,-68.8],[86.4,-88.0],[108.6,-88.1],[108.7,-68.8]],[[161.2,-69.1],[161.1,-89.6],[172.8,-89.5],[173.1,-80.3],[187.6,-80.0],[187.2,-89.0],[191.7,-89.1],[191.6,-68.9]]]]],"chapel":[[[[-84.9,-64.9],[-63.2,-65.2],[-63.0,-97.5],[-63.3,-99.6],[-64.2,-101.9],[-66.5,-104.9],[-69.7,-106.9],[-73.6,-107.8],[-76.7,-107.5],[-79.5,-106.4],[-81.7,-104.9],[-83.5,-102.8],[-84.7,-100.3],[-85.3,-97.7],[-85.0,-85.1],[-91.6,-85.0],[-91.5,-78.4],[-85.0,-78.4]],[]]],"gabriel":[[[[-50.0,-68.3],[-31.1,-68.7],[-31.3,-88.0],[-29.8,-88.0],[-29.9,-101.5],[-31.7,-101.5],[-31.7,-104.6],[-34.2,-104.6],[-34.2,-106.7],[-48.8,-106.6],[-48.8,-104.7],[-50.4,-104.7],[-50.4,-101.2],[-52.8,-101.2],[-52.7,-88.2],[-50.3,-88.2]],[]]],"dufour":[[[[48.1,-87.2],[29.4,-87.5],[29.2,-102.9],[30.7,-102.9],[30.7,-104.2],[33.4,-104.1],[33.4,-107.1],[44.8,-107.0],[44.8,-104.1],[48.3,-104.0],[48.3,-102.6],[50.5,-102.5],[50.3,-90.3],[48.2,-90.4]],[]]],"marbre":[[[[11.7,-14.8],[11.8,14.8],[-11.5,14.6],[-11.8,-14.5]],[]]],"royale":[[[[30.7,-104.2],[30.7,-102.9],[29.2,-102.9],[29.4,-87.5],[32.7,-87.4],[33.2,-50.0],[29.8,-50.1],[30.0,-39.8],[19.1,-39.9],[19.3,-14.8],[-19.7,-14.5],[-19.9,-40.1],[-29.6,-40.2],[-29.6,-48.7],[-32.5,-48.7],[-32.5,-52.3],[-29.6,-52.3],[-29.7,-68.7],[-31.1,-68.7],[-31.3,-88.0],[-29.8,-88.0],[-29.9,-101.5],[-31.7,-101.5],[-31.7,-104.6],[-34.2,-104.6],[-34.2,-106.7],[-32.7,-108.2],[-30.7,-112.2],[-27.5,-116.1],[-24.0,-119.0],[-20.3,-120.7],[-15.5,-121.8],[13.1,-121.8],[16.4,-120.8],[20.0,-119.1],[22.6,-117.5],[26.9,-113.4],[30.0,-106.7]],[]]],"honneur":[[[[-28.4,-284.2],[-28.3,-281.1],[-31.9,-281.0],[-31.5,-270.3],[-32.4,-269.9],[-32.3,-269.4],[-38.4,-266.3],[-41.2,-264.2],[-47.6,-257.3],[-49.6,-254.2],[-51.9,-248.2],[-52.7,-244.7],[-52.9,-240.0],[-63.9,-240.1],[-63.9,-240.6],[-67.2,-240.4],[-67.4,-237.6],[-66.8,-237.6],[-66.9,-217.5],[-62.6,-217.4],[-62.9,-193.7],[-66.5,-193.8],[-66.0,-140.1],[-64.4,-140.1],[-64.2,-122.0],[-64.6,-104.8],[-48.8,-104.7],[-48.8,-106.6],[-34.2,-106.7],[-32.7,-108.2],[-30.7,-112.2],[-27.5,-116.1],[-24.0,-119.0],[-20.3,-120.7],[-15.5,-121.8],[13.1,-121.8],[16.4,-120.8],[22.6,-117.5],[26.9,-113.4],[30.0,-106.7],[30.7,-104.2],[33.4,-104.1],[33.4,-107.1],[64.1,-106.8],[63.7,-114.2],[62.6,-124.0],[62.6,-142.5],[63.8,-142.5],[63.7,-195.5],[62.2,-195.5],[62.0,-217.6],[63.5,-217.6],[63.0,-238.5],[63.8,-238.5],[63.8,-241.3],[60.4,-241.5],[60.4,-240.6],[49.2,-240.7],[49.0,-245.6],[48.0,-249.9],[46.6,-253.5],[44.4,-257.5],[42.1,-260.4],[38.7,-263.9],[35.8,-266.2],[30.5,-269.1],[29.1,-270.5],[29.6,-280.9],[25.1,-281.0],[25.1,-284.0]],[]]],"min_n":[[[[-64.2,-122.0],[-64.4,-140.1],[-66.0,-140.1],[-66.5,-193.8],[-62.9,-193.7],[-62.6,-217.4],[-86.2,-217.4],[-85.3,-193.9],[-83.4,-193.9],[-83.0,-140.0],[-84.5,-140.0],[-83.6,-121.8]],[]]],"min_s":[[[[62.6,-124.0],[80.7,-124.0],[80.6,-142.4],[79.2,-142.4],[79.0,-196.0],[80.9,-196.0],[80.8,-217.7],[62.0,-217.6],[62.2,-195.5],[63.7,-195.5],[63.8,-142.5],[62.6,-142.5]],[]]],"orangerie":[[[[210.9,-45.6],[210.5,-22.3],[190.3,-22.6],[190.3,129.8],[207.1,129.8],[207.0,130.9],[207.9,131.7],[208.9,131.8],[208.6,150.4],[333.3,151.8],[333.3,132.4],[279.5,132.7],[279.5,131.0],[260.5,131.1],[260.5,132.6],[226.6,132.5],[226.6,131.0],[223.8,131.0],[223.3,128.1],[222.4,125.7],[221.0,123.0],[219.3,120.8],[217.4,119.0],[215.5,117.8],[210.9,116.3],[208.6,116.3],[208.7,112.7],[207.0,112.8],[207.0,70.2],[209.4,70.2],[209.7,38.3],[207.6,38.4],[207.9,-4.2],[209.8,-4.3],[209.9,-7.8],[212.3,-8.0],[214.8,-8.6],[217.3,-10.1],[221.2,-13.3],[222.7,-15.5],[223.9,-18.2],[224.6,-22.7],[227.2,-22.9],[227.2,-24.6],[263.0,-24.1],[262.9,-22.6],[280.7,-22.6],[280.8,-24.0],[334.1,-23.5],[334.4,-43.7],[229.1,-44.4],[229.3,-68.4],[210.6,-68.1],[212.1,-65.2],[212.0,-46.2]],[]]],"cour_princes":[[[[44.3,-87.3],[44.3,-59.0],[62.7,-58.7],[62.9,-86.1],[61.6,-88.0],[61.6,-103.9],[48.3,-104.0],[48.3,-102.6],[50.5,-102.5],[50.3,-90.3],[48.2,-90.4],[48.1,-87.2]],[]]],"cour_haute":[[[[-50.4,-104.7],[-50.4,-101.2],[-52.8,-101.2],[-52.7,-88.2],[-50.3,-88.2],[-50.0,-65.4],[-63.2,-65.2],[-63.0,-97.5],[-63.3,-99.6],[-64.2,-101.9],[-64.6,-104.8]],[]]],"cour_basse":[[[[-85.0,-78.4],[-84.9,-64.2],[-121.8,-64.1],[-122.1,-88.2],[-85.1,-88.2],[-85.0,-85.1],[-91.6,-85.0],[-91.5,-78.4]],[]]],"min_parts":[[[[-85.3,-193.9],[-62.9,-193.7],[-62.6,-217.4],[-86.2,-217.4]],1.5],[[[-83.0,-140.0],[-83.4,-193.9],[-66.5,-193.8],[-66.0,-140.1]],1.0],[[[-83.6,-121.8],[-64.2,-122.0],[-64.4,-140.1],[-84.5,-140.0]],1.5],[[[62.2,-195.5],[80.9,-196.0],[80.8,-217.7],[62.0,-217.6]],2.0],[[[63.8,-142.5],[63.7,-195.5],[79.0,-196.0],[79.2,-142.4]],1.0],[[[62.6,-142.5],[80.6,-142.4],[80.7,-124.0],[62.6,-124.0]],2.0]],"place":[[[[-88.0,-440.1],[-116.5,-429.6],[-127.5,-423.7],[-132.1,-420.3],[-136.4,-414.7],[-141.2,-401.2],[-140.5,-391.5],[-138.8,-387.6],[-82.8,-283.5],[-49.6,-283.5],[-46.9,-287.4],[-43.0,-284.7],[-43.9,-283.5],[-32.0,-283.5],[-32.0,-284.1],[-28.4,-284.7],[25.1,-284.5],[29.6,-283.5],[82.6,-283.5],[136.5,-379.9],[139.1,-385.2],[140.8,-391.3],[140.5,-399.2],[136.1,-409.3],[133.1,-413.7],[125.2,-421.5],[117.4,-427.3],[110.1,-431.1],[98.5,-435.7],[86.4,-439.0],[69.2,-441.5],[48.3,-442.4],[21.4,-441.7],[-50.7,-442.4],[-77.2,-441.8]],[[[24.4,-342.8],[23.9,-314.8],[24.1,-439.8]]]]],"grille_royale":[[-34.2,-106.7],[-32.7,-108.2],[-30.7,-112.2],[-27.5,-116.1],[-24.0,-119.0],[-20.3,-120.7],[-17.6,-121.5],[-15.5,-121.8],[13.1,-121.8],[16.4,-120.8],[20.0,-119.1],[22.6,-117.5],[26.9,-113.4],[30.0,-106.7],[30.7,-104.2]],"grille_honneur":[[-28.4,-284.2],[-1.8,-283.9],[25.1,-284.0]],"balustrades":[[[-27.7,-255.2],[-30.4,-254.1],[-32.8,-252.6],[-35.0,-250.4],[-35.9,-249.1],[-37.3,-246.7],[-38.5,-243.1],[-38.7,-241.6],[-38.6,-237.9],[-40.8,-237.8],[-41.3,-234.5],[-43.5,-230.9],[-45.4,-229.4],[-49.0,-228.1],[-49.0,-226.0],[-51.1,-226.0],[-51.1,-217.1],[-51.0,-225.8],[-48.8,-225.8],[-48.8,-228.0],[-45.3,-229.3],[-43.4,-230.9],[-41.2,-234.4],[-40.7,-237.7],[-38.5,-237.8],[-38.3,-243.1],[-37.1,-246.7],[-35.7,-249.0],[-32.7,-252.4],[-30.3,-254.0],[-27.7,-255.2]],[[25.2,-254.6],[28.6,-252.3],[31.8,-248.5],[33.7,-244.0],[34.0,-237.8],[36.0,-237.7],[37.0,-233.8],[38.2,-231.8],[39.7,-230.3],[40.8,-229.5],[43.5,-228.4],[44.8,-228.2],[44.9,-225.9],[47.0,-225.8],[47.0,-217.5],[47.1,-226.0],[44.9,-226.0],[44.9,-228.3],[40.8,-229.6],[38.3,-231.9],[37.1,-233.8],[36.2,-237.8],[34.1,-237.9],[33.8,-244.1],[31.9,-248.6],[28.7,-252.4],[26.9,-253.8],[25.2,-254.6]],[[-51.0,-215.3],[-51.2,-215.3],[-51.1,-199.8],[-51.0,-215.3]],[[-51.0,-198.1],[-51.1,-176.1],[-50.9,-176.1],[-51.0,-198.1]],[[-50.8,-163.4],[-51.0,-163.4],[-50.9,-140.9],[-50.8,-163.4]],[[47.0,-215.7],[46.9,-215.7],[47.0,-200.1],[47.0,-215.7]],[[46.9,-198.2],[46.8,-198.2],[47.0,-176.1],[46.9,-198.2]],[[47.2,-163.4],[47.1,-163.4],[47.1,-141.0],[47.2,-163.4]]],"court_walls":[[[-31.9,-281.0],[-31.5,-270.3],[-32.4,-269.9],[-32.3,-269.4],[-38.4,-266.3],[-41.2,-264.2],[-47.6,-257.3],[-49.6,-254.2],[-51.9,-248.2],[-52.7,-244.7],[-52.9,-240.0],[-63.9,-240.1],[-63.9,-240.6],[-67.2,-240.4],[-67.4,-237.6],[-66.8,-237.6],[-66.9,-217.5]],[[29.6,-280.9],[29.1,-270.5],[30.5,-269.1],[35.8,-266.2],[38.7,-263.9],[42.1,-260.4],[44.4,-257.5],[46.6,-253.5],[48.0,-249.9],[49.0,-245.6],[49.2,-240.7],[60.4,-240.6],[60.4,-241.5],[63.8,-241.3],[63.8,-238.5],[63.0,-238.5],[63.5,-217.6]]],"statue":[-0.7,-415.3],"z_mansard":[[[[44.3,-87.3],[32.7,-87.4],[33.2,-50.0],[29.8,-50.1],[30.0,-39.8],[19.1,-39.9],[19.3,-14.8],[11.7,-14.8],[11.8,14.8],[-11.5,14.6],[-11.8,-14.5],[-19.7,-14.5],[-19.9,-40.1],[-29.6,-40.2],[-29.6,-48.7],[-32.5,-48.7],[-32.5,-52.3],[-29.6,-52.3],[-29.7,-68.7],[-50.0,-68.3],[-50.0,-15.0],[-26.0,-15.0],[-26.0,27.0],[26.0,27.0],[26.0,21.9],[25.5,21.9],[25.5,16.9],[22.3,16.9],[22.3,9.7],[26.0,9.7],[26.0,-0.5],[23.3,-0.5],[23.3,-8.5],[26.0,-8.4],[26.0,-15.0],[48.0,-15.0],[48.0,-58.9],[44.3,-59.0]],[]]],"z_opera":[[[[-168.0,-103.2],[-179.4,-103.3],[-179.4,-110.1],[-206.7,-110.0],[-206.7,-102.6],[-211.4,-102.6],[-211.5,-65.5],[-207.4,-65.4],[-207.4,-43.5],[-184.7,-43.2],[-184.6,-45.2],[-168.0,-45.3],[-168.0,-63.3],[-175.3,-63.3],[-175.2,-88.1],[-168.0,-88.0]],[]]],"z_italian":[[[[-121.8,-64.1],[-122.1,-88.2],[-85.1,-88.2],[-85.3,-97.7],[-87.6,-97.7],[-87.8,-103.2],[-168.0,-103.2],[-168.0,-88.0],[-175.2,-88.1],[-146.5,-88.0],[-146.5,-63.2],[-175.3,-63.3],[-168.0,-63.3],[-168.0,-45.3],[-143.9,-45.3],[-143.8,-43.6],[-125.5,-43.6],[-125.2,-45.3],[-84.9,-46.0],[-85.1,-44.4],[-64.4,-44.6],[-64.1,-46.3],[-51.9,-45.8],[-52.1,-34.4],[-50.0,-34.3],[-50.2,-23.2],[-52.4,-23.4],[-52.0,-13.0],[-53.5,-11.9],[-53.4,-4.9],[-51.6,-2.3],[-51.8,3.3],[-53.2,3.7],[-53.1,10.3],[-51.7,12.7],[-51.8,21.3],[-53.0,21.7],[-52.7,28.2],[-51.8,28.8],[-51.5,40.2],[-39.8,40.1],[-39.8,41.2],[-31.2,41.2],[-31.2,40.0],[-10.4,40.0],[-10.4,41.3],[7.5,41.2],[7.5,40.1],[28.6,40.1],[28.6,41.5],[37.9,41.5],[37.9,40.1],[49.1,39.9],[49.1,28.9],[50.2,28.1],[50.4,19.2],[48.8,19.2],[49.3,12.0],[50.4,11.0],[50.5,2.5],[49.1,1.7],[49.1,-1.4],[50.2,-1.4],[50.5,-14.3],[49.3,-14.2],[49.5,-26.2],[48.4,-26.3],[49.2,-44.9],[65.0,-45.0],[65.7,-43.6],[83.4,-43.4],[84.3,-44.9],[128.0,-44.7],[128.8,-43.3],[143.6,-43.3],[145.1,-44.8],[186.7,-44.7],[186.6,-42.6],[210.7,-42.3],[210.8,-54.2],[209.8,-54.4],[209.8,-58.3],[210.8,-58.3],[210.6,-68.1],[209.6,-68.7],[210.0,-103.0],[193.5,-103.1],[193.2,-101.5],[146.7,-101.9],[146.3,-103.4],[123.9,-103.5],[123.6,-102.3],[78.3,-102.4],[78.3,-103.8],[61.6,-103.9],[61.6,-88.0],[62.9,-86.1],[62.7,-58.7],[48.0,-58.9],[48.0,-15.0],[26.0,-15.0],[26.0,-8.4],[23.3,-8.5],[33.1,-8.4],[33.0,-0.4],[23.3,-0.5],[26.0,-0.5],[26.0,9.7],[22.3,9.7],[32.3,9.7],[32.3,21.9],[25.5,21.9],[26.0,21.9],[26.0,27.0],[-26.0,27.0],[-26.0,-15.0],[-50.0,-15.0],[-50.0,-65.4],[-84.9,-64.9],[-84.9,-64.2]],[[[-35.6,20.5],[-35.6,10.7],[-27.6,10.7],[-27.6,20.5]],[[-33.4,-0.0],[-33.4,-8.5],[-28.0,-8.6],[-28.0,-0.1]],[[86.4,-68.8],[86.4,-88.0],[108.6,-88.1],[108.7,-68.8]],[[187.6,-80.0],[187.2,-89.0],[191.7,-89.1],[191.6,-68.9],[161.2,-69.1],[161.1,-89.6],[172.8,-89.5],[173.1,-80.3]]]]],"z_gabriel":[[[[-31.1,-68.7],[-31.3,-88.0],[-29.8,-88.0],[-29.9,-101.5],[-31.7,-101.5],[-31.7,-104.6],[-34.2,-104.6],[-34.2,-106.7],[-48.8,-106.6],[-48.8,-104.7],[-50.4,-104.7],[-50.4,-101.2],[-52.8,-101.2],[-52.7,-88.2],[-50.3,-88.2],[-50.0,-68.3]],[]]],"z_dufour":[[[[29.4,-87.5],[48.1,-87.2],[48.2,-90.4],[50.3,-90.3],[50.5,-102.5],[48.3,-102.6],[48.3,-104.0],[44.8,-104.1],[44.8,-107.0],[33.4,-107.1],[33.4,-104.1],[30.7,-104.2],[30.7,-102.9],[29.2,-102.9]],[]]],"parterre_eau":[[[[[-44.1,165.9],[-44.1,162.5],[-46.1,160.9],[-47.8,158.9],[-48.9,156.1],[-49.4,153.2],[-52.2,153.3],[-52.1,93.2],[-49.3,93.1],[-49.2,90.7],[-47.5,86.9],[-45.9,84.9],[-44.0,83.5],[-43.8,80.0],[-21.3,80.1],[-21.5,83.6],[-18.8,85.4],[-17.6,87.2],[-16.6,89.1],[-16.1,93.4],[-13.3,93.3],[-12.9,153.0],[-16.0,153.1],[-16.2,155.6],[-17.0,158.0],[-18.5,160.1],[-19.7,161.4],[-21.1,162.3],[-21.2,165.9]],[[[-50.8,151.7],[-47.7,151.8],[-47.7,154.3],[-47.4,156.3],[-46.5,158.2],[-45.4,159.8],[-42.6,161.4],[-42.7,164.4],[-22.0,164.3],[-22.1,161.6],[-20.3,160.5],[-19.0,159.2],[-18.0,157.6],[-17.4,155.7],[-17.1,153.7],[-17.2,151.6],[-14.2,151.6],[-14.7,94.5],[-17.1,94.3],[-17.2,91.0],[-18.6,87.6],[-19.5,86.5],[-22.6,84.4],[-22.3,81.6],[-42.9,81.3],[-42.8,84.2],[-45.8,86.5],[-46.9,88.6],[-48.0,92.2],[-48.0,94.4],[-50.8,94.5]]]]],[[[[17.8,166.3],[17.8,162.8],[16.2,161.7],[13.7,158.6],[12.9,156.5],[12.3,153.3],[9.6,153.4],[9.3,93.9],[12.4,93.8],[12.5,91.6],[13.3,89.2],[16.0,85.4],[17.4,84.4],[17.5,80.9],[40.8,80.9],[40.6,84.5],[43.1,86.5],[44.2,88.1],[45.7,91.8],[46.0,93.7],[48.9,93.8],[49.1,153.4],[46.0,153.6],[45.9,155.7],[45.2,158.0],[44.4,159.5],[42.9,161.4],[40.9,162.9],[41.0,166.1]],[[[11.0,151.7],[10.8,95.2],[13.8,95.0],[13.6,93.0],[14.2,90.4],[15.2,88.2],[16.5,86.8],[17.9,85.7],[19.0,85.2],[19.1,82.3],[39.1,82.3],[39.1,85.2],[40.6,86.1],[42.3,87.6],[44.0,90.8],[44.5,92.8],[44.6,95.4],[47.4,95.1],[47.4,151.9],[44.6,151.9],[44.4,155.6],[43.8,157.5],[42.7,159.4],[41.1,160.8],[39.3,162.0],[39.4,164.7],[19.3,164.7],[19.3,161.8],[18.2,161.3],[16.7,159.9],[15.4,158.3],[14.3,156.2],[13.9,154.2],[13.8,151.6]]]]]],"water":[[[[[[1.5,254.0],[5.3,253.2],[9.1,251.8],[12.7,250.0],[15.0,247.8],[17.0,244.4],[17.8,240.6],[17.7,237.8],[16.0,234.1],[14.1,232.0],[11.5,230.3],[7.7,228.6],[4.1,227.6],[0.4,227.1],[-3.5,227.1],[-7.6,227.7],[-11.4,228.8],[-15.4,230.7],[-17.6,232.6],[-19.6,235.3],[-20.9,238.7],[-21.0,241.7],[-20.2,244.8],[-18.4,247.7],[-16.4,249.7],[-14.4,251.0],[-10.7,252.8],[-6.6,253.7],[-2.7,254.2]],[]]],"Bassin de Latone"],[[[[[-212.0,58.4],[-212.0,44.6],[-225.7,44.6],[-225.7,58.4]],[]]],"Bain des Nymphes"],[[[[[37.2,305.4],[39.6,306.3],[42.1,306.4],[44.5,305.6],[46.5,304.0],[47.9,301.6],[48.3,299.2],[47.8,296.7],[46.5,294.5],[45.4,293.4],[43.1,292.3],[40.6,292.0],[38.2,292.6],[36.1,293.9],[34.4,296.3],[33.8,298.7],[34.1,301.2],[35.2,303.5]],[]]],"Bassin des Lézards"],[[[[[-48.5,304.4],[-46.4,305.7],[-43.8,306.2],[-41.3,305.8],[-39.2,304.6],[-37.6,302.7],[-37.0,301.2],[-36.7,298.8],[-37.2,296.4],[-38.6,294.3],[-39.7,293.3],[-41.9,292.3],[-44.4,292.1],[-47.5,293.1],[-49.3,294.8],[-50.5,297.0],[-50.8,299.4],[-50.0,302.5]],[]]],"Bassin des Lézards"],[[[[[-361.6,9.2],[-360.8,9.2],[-358.9,7.4],[-358.5,6.4],[-358.4,5.3],[-360.0,2.9],[-360.4,3.0],[-361.1,2.3],[-361.8,2.3],[-365.4,5.6],[-362.7,8.7]],[]]],"La France Triomphante"],[[[[[-252.3,117.4],[-252.5,109.3],[-266.3,109.6],[-266.2,111.1],[-267.1,111.6],[-267.8,112.6],[-268.0,113.3],[-267.9,114.6],[-267.4,115.5],[-266.1,116.4],[-266.1,117.7]],[]]],""],[[[[[-245.6,115.0],[-244.6,116.2],[-243.2,116.9],[-241.5,116.9],[-240.0,116.2],[-238.8,114.9],[-238.4,113.4],[-238.6,112.1],[-239.1,110.9],[-240.2,109.9],[-241.7,109.3],[-243.5,109.5],[-244.7,110.2],[-245.8,111.6],[-246.1,113.6]],[]]],""],[[[[[-69.6,180.5],[-69.5,167.7],[-73.4,167.6],[-73.4,166.6],[-71.5,166.7],[-71.5,164.5],[-79.9,164.4],[-80.0,166.9],[-78.1,166.9],[-78.1,167.8],[-81.8,167.8],[-82.0,180.4]],[]]],"Fontaine du Soir"],[[[[[-166.5,15.1],[-164.1,14.6],[-162.0,13.4],[-160.3,11.6],[-159.3,9.4],[-159.0,7.0],[-159.4,4.6],[-160.6,2.4],[-162.3,0.7],[-164.5,-0.4],[-167.0,-0.8],[-169.5,-0.3],[-171.7,0.8],[-173.5,2.7],[-174.5,5.0],[-174.8,7.5],[-174.3,10.0],[-173.1,12.1],[-171.2,13.8],[-168.9,14.8]],[]]],"Bassin des Couronnes"],[[[[[-171.5,103.4],[-169.0,104.5],[-166.8,104.7],[-164.0,103.9],[-162.0,102.5],[-160.5,100.5],[-159.6,97.4],[-159.8,95.4],[-160.8,92.9],[-162.5,91.0],[-164.6,89.8],[-166.8,89.3],[-169.8,89.7],[-172.0,90.9],[-173.5,92.5],[-174.6,94.7],[-175.0,97.3],[-174.4,99.9],[-172.9,102.2]],[]]],"Bassin des Couronnes"],[[[[[-104.1,458.1],[-103.2,460.1],[-101.7,461.4],[-99.1,461.9],[-96.9,461.2],[-95.2,459.5],[-94.6,457.5],[-94.7,455.7],[-95.7,453.9],[-97.1,452.8],[-99.0,452.2],[-101.1,452.5],[-103.0,453.8],[-104.0,455.7]],[]]],""],[[[[[196.7,365.1],[204.3,357.4],[204.5,354.9],[196.8,347.1],[194.3,347.1],[186.3,354.8],[186.3,357.3],[194.0,365.1]],[]]],""],[[[[[-195.5,363.9],[-187.5,355.5],[-187.5,353.6],[-195.7,345.6],[-197.5,345.6],[-205.7,354.1],[-205.7,355.9],[-197.4,364.0]],[]]],""],[[[[[-411.2,66.8],[-407.5,69.5],[-403.3,71.2],[-398.8,72.0],[-394.3,71.7],[-390.0,70.5],[-386.0,68.3],[-382.6,65.3],[-380.0,61.6],[-378.2,57.4],[-377.5,52.9],[-377.7,48.4],[-379.0,44.1],[-381.2,40.1],[-384.2,36.7],[-387.9,34.1],[-392.0,32.3],[-396.5,31.6],[-401.0,31.8],[-405.4,33.1],[-409.4,35.3],[-412.7,38.3],[-415.4,42.0],[-417.1,46.1],[-417.9,50.6],[-417.6,55.1],[-416.4,59.5],[-414.2,63.5]],[]]],"Bassin du Dragon"],[[[[[-200.4,60.9],[-197.4,62.0],[-194.2,62.1],[-191.1,61.2],[-188.5,59.4],[-186.6,56.9],[-185.5,53.9],[-185.4,50.7],[-186.3,47.7],[-188.1,45.0],[-190.6,43.1],[-193.6,42.0],[-196.7,41.9],[-199.8,42.8],[-202.4,44.6],[-204.4,47.1],[-205.4,50.1],[-205.5,53.3],[-204.7,56.3],[-202.9,58.9]],[]]],"Le Bassin de la Pyramide"],[[[[[147.0,216.1],[147.1,217.1],[147.8,218.1],[149.1,218.5],[150.3,218.5],[151.2,217.7],[152.4,216.0],[151.4,215.4],[150.8,216.2],[148.5,214.7],[149.0,213.7],[147.8,213.3]],[]]],""],[[[[[-306.8,118.4],[-306.8,118.9],[-307.9,119.4],[-308.1,120.3],[-308.8,120.4],[-308.6,124.2],[-308.0,124.2],[-307.7,125.2],[-306.6,125.4],[-306.6,126.1],[-299.6,125.8],[-299.9,118.3]],[]]],""],[[[[[-307.1,102.8],[-307.1,103.4],[-308.1,103.9],[-308.4,104.8],[-309.1,104.8],[-308.9,108.6],[-308.2,108.7],[-308.0,109.6],[-306.9,109.8],[-306.9,110.5],[-299.9,110.3],[-300.2,102.7]],[]]],""],[[[[[129.4,226.7],[132.3,226.6],[133.0,226.4],[133.8,224.8],[133.9,224.0],[133.4,222.5],[130.3,221.4],[130.0,222.5],[131.0,222.8],[130.3,225.4],[129.6,225.3]],[]]],""],[[[[[129.4,108.4],[132.9,109.6],[136.6,109.6],[140.1,108.3],[143.1,106.1],[145.1,102.9],[146.1,99.3],[145.8,95.6],[144.3,92.2],[141.8,89.4],[138.5,87.6],[134.8,86.9],[131.1,87.5],[127.7,89.3],[125.2,92.1],[123.7,95.5],[123.4,99.3],[124.3,103.0],[126.4,106.1]],[]]],""],[[[[[129.6,18.1],[133.1,19.3],[136.9,19.3],[140.4,18.1],[143.3,15.8],[145.4,12.7],[146.3,9.1],[146.0,5.4],[144.6,1.9],[142.1,-0.9],[138.8,-2.7],[135.1,-3.4],[131.3,-2.8],[128.0,-1.0],[125.4,1.8],[123.9,5.3],[123.6,9.0],[124.6,12.7],[126.6,15.9]],[]]],""],[[[[[263.6,68.1],[268.6,69.8],[273.9,69.8],[278.9,68.1],[283.1,64.8],[286.0,60.4],[287.3,55.3],[286.9,50.0],[284.8,45.1],[281.3,41.2],[276.6,38.6],[271.3,37.6],[266.0,38.5],[261.3,41.0],[257.6,45.0],[255.5,49.9],[255.0,55.2],[256.4,60.4],[259.4,64.9]],[]]],""],[[[[[-297.9,332.1],[-295.0,332.8],[-293.5,332.6],[-291.9,331.9],[-289.4,329.9],[-288.5,328.5],[-288.0,326.6],[-288.2,325.1],[-289.0,323.3],[-290.3,321.8],[-291.8,320.8],[-293.0,320.4],[-294.9,320.3],[-296.9,320.6],[-298.5,321.3],[-300.1,322.4],[-301.2,323.9],[-301.7,325.7],[-301.6,328.4],[-301.1,329.6],[-299.2,331.4]],[]]],"Bassin des enfants dorés"],[[[[[133.3,220.8],[134.8,221.0],[136.4,220.3],[137.0,220.8],[138.0,221.0],[139.4,220.6],[141.9,219.4],[142.6,218.5],[143.1,217.0],[144.0,216.9],[145.1,216.1],[145.7,214.6],[146.2,212.5],[144.1,212.1],[143.8,213.4],[140.9,213.2],[140.7,212.0],[138.9,212.5],[139.3,213.4],[138.8,213.6],[138.6,214.1],[136.8,214.9],[136.5,214.7],[136.2,214.8],[135.5,214.0],[134.0,215.2],[134.7,215.9],[134.2,216.5],[132.8,218.1],[132.2,218.1],[131.9,217.8],[131.0,219.6]],[]]],""],[[[[[-282.8,119.3],[-283.1,108.0],[-294.3,108.3],[-294.0,119.6]],[]]],""],[[[[[-348.7,111.8],[-348.5,119.0],[-343.2,124.0],[-336.0,123.8],[-331.1,118.5],[-331.3,111.3],[-336.5,106.4],[-343.7,106.6]],[]]],""],[[[[[-426.7,129.0],[-426.5,90.7],[-430.0,90.6],[-430.0,129.1]],[]],[[[-426.3,11.7],[-426.2,-23.8],[-430.0,-23.7],[-430.0,11.7]],[]]],"Bassin de Neptune"],[[[[[-155.2,224.8],[-155.5,230.2],[-154.6,232.5],[-154.0,234.7],[-153.6,240.4],[-153.7,241.6],[-154.8,242.9],[-154.1,245.0],[-151.4,249.2],[-149.1,251.0],[-146.3,251.8],[-142.3,251.1],[-139.0,249.7],[-136.6,249.6],[-133.2,246.7],[-129.2,244.7],[-131.4,242.6],[-136.4,240.9],[-136.3,238.7],[-134.8,238.1],[-134.7,237.3],[-137.9,234.8],[-142.7,233.8],[-142.5,232.8],[-143.9,232.5],[-144.9,232.6],[-146.4,231.6],[-147.4,230.3],[-150.0,231.0],[-150.8,230.1],[-151.6,227.5],[-152.6,225.5],[-152.1,223.9],[-153.1,223.8],[-152.8,221.8],[-154.5,222.4]],[]]],""],[[[[[13.8,151.6],[13.9,154.2],[14.3,156.2],[15.4,158.3],[16.7,159.9],[18.2,161.3],[19.3,161.8],[19.3,164.7],[39.4,164.7],[39.3,162.0],[41.1,160.8],[42.7,159.4],[43.8,157.5],[44.4,155.6],[44.6,151.9],[47.4,151.9],[47.4,95.1],[44.6,95.4],[44.5,92.8],[44.0,90.8],[42.3,87.6],[40.6,86.1],[39.1,85.2],[39.1,82.3],[19.1,82.3],[19.0,85.2],[17.9,85.7],[16.5,86.8],[15.2,88.2],[14.2,90.4],[13.6,93.0],[13.8,95.0],[10.8,95.2],[11.0,151.7]],[]]],"Bassin du Midi"],[[[[[-47.7,151.8],[-47.7,154.3],[-47.4,156.3],[-46.5,158.2],[-45.4,159.8],[-42.6,161.4],[-42.7,164.4],[-22.0,164.3],[-22.1,161.6],[-20.3,160.5],[-19.0,159.2],[-18.0,157.6],[-17.4,155.7],[-17.1,153.7],[-17.2,151.6],[-14.2,151.6],[-14.7,94.5],[-17.1,94.3],[-17.2,91.0],[-18.6,87.6],[-19.5,86.5],[-22.6,84.4],[-22.3,81.6],[-42.9,81.3],[-42.8,84.2],[-45.8,86.5],[-46.9,88.6],[-48.0,92.2],[-48.0,94.4],[-50.8,94.5],[-50.8,151.7]],[]]],"Bassin du Nord"],[[[[[-286.6,273.6],[-282.0,272.3],[-278.1,270.6],[-274.9,267.7],[-273.7,265.7],[-272.7,263.4],[-271.7,259.4],[-271.7,255.2],[-272.8,250.9],[-274.7,247.6],[-277.4,245.0],[-283.7,242.0],[-286.4,241.9],[-289.9,245.1],[-291.0,256.3],[-290.0,269.8]],[]]],""],[[[[[77.7,180.2],[77.8,167.4],[73.8,167.3],[73.8,166.3],[75.8,166.4],[75.8,164.2],[67.3,164.1],[67.3,166.5],[69.2,166.6],[69.1,167.5],[65.4,167.5],[65.3,180.1]],[]]],"Fontaine du Point du jour"],[[[[[249.9,527.0],[243.0,536.9],[242.7,550.2],[338.6,550.7],[338.9,537.5],[331.8,527.2],[326.2,527.2],[325.5,519.9],[323.9,514.2],[320.7,508.1],[316.9,502.9],[312.4,499.1],[307.5,495.6],[303.0,493.9],[297.5,492.5],[290.4,491.6],[285.4,492.0],[280.4,493.5],[274.0,496.3],[268.4,499.8],[263.5,504.9],[259.8,510.2],[257.4,515.8],[256.1,522.2],[255.7,527.1]],[]]],"Bassin du Miroir"],[[[[[-131.2,707.3],[-129.8,704.4],[-129.1,701.3],[-129.4,698.1],[-130.5,695.1],[-132.3,692.5],[-134.8,690.5],[-137.8,689.2],[-141.0,688.8],[-144.1,689.3],[-147.1,690.6],[-149.5,692.6],[-151.4,695.3],[-152.4,698.3],[-152.6,701.5],[-151.9,704.6],[-150.4,707.5],[-148.2,709.8],[-145.5,711.4],[-142.4,712.3],[-139.2,712.2],[-136.1,711.3],[-133.4,709.7]],[]]],"Bassin d'Encelade"],[[[[[192.0,565.4],[194.5,565.4],[196.8,564.6],[198.8,563.1],[200.2,561.1],[200.8,558.7],[200.7,556.3],[199.9,554.0],[198.3,552.1],[196.2,550.7],[193.9,550.2],[191.6,550.3],[189.4,551.1],[187.5,552.6],[186.2,554.5],[185.6,556.8],[185.6,559.1],[186.4,561.4],[187.8,563.3],[189.7,564.7]],[]]],""],[[[[[92.7,458.9],[93.6,460.1],[95.1,461.1],[96.9,461.5],[98.8,461.1],[100.4,459.9],[101.4,458.2],[101.7,456.2],[101.1,454.4],[100.0,453.1],[98.5,452.2],[97.0,451.9],[95.6,452.1],[94.0,453.0],[93.0,454.0],[92.3,455.9],[92.3,457.9]],[]]],"Bassin du bosquet du dauphin"],[[[[[-202.2,562.6],[-200.1,563.9],[-197.5,564.4],[-195.1,564.0],[-193.0,562.8],[-191.4,560.9],[-190.7,559.4],[-190.4,557.0],[-191.0,554.6],[-192.3,552.5],[-193.4,551.6],[-195.7,550.5],[-198.1,550.3],[-201.3,551.4],[-203.1,553.0],[-204.2,555.2],[-204.6,557.6],[-203.7,560.7]],[]]],""],[[[[[-297.4,690.6],[-281.1,671.4],[-281.0,667.7],[-295.3,655.4],[-299.0,656.1],[-315.4,675.3],[-315.7,679.1],[-301.3,691.4]],[]]],"La Fontaine de l'Obélisque"],[[[[[-101.0,613.0],[-101.0,613.9],[-96.6,619.2],[-95.7,619.1],[-95.0,619.6],[-88.5,618.5],[-88.2,617.7],[-87.4,617.5],[-84.9,610.6],[-85.1,609.3],[-89.8,603.9],[-90.5,604.0],[-91.0,603.5],[-98.0,604.9],[-98.3,605.6],[-99.0,605.7],[-101.4,612.3]],[]]],"Les Domes"],[[[[[179.8,607.9],[180.8,607.9],[181.8,607.5],[182.4,606.8],[183.1,605.3],[182.7,603.6],[182.1,602.8],[180.5,602.1],[179.6,602.2],[178.2,602.9],[177.6,603.6],[177.3,604.7],[177.3,605.7],[177.8,606.7],[178.8,607.6]],[]]],""],[[[[[114.1,707.5],[114.5,706.6],[114.5,705.2],[114.1,704.3],[113.1,703.4],[112.1,703.1],[110.9,703.3],[110.0,703.8],[109.2,704.8],[109.0,706.0],[109.2,706.8],[110.1,708.0],[110.7,708.4],[111.9,708.6],[112.8,708.5]],[]]],""],[[[[[-158.7,694.5],[-159.1,693.5],[-159.8,693.3],[-160.4,693.5],[-160.7,694.1],[-160.7,694.7],[-160.3,695.2],[-159.7,695.4],[-159.1,695.2]],[]]],""],[[[[[-148.8,682.5],[-149.2,682.1],[-149.9,682.0],[-150.4,682.3],[-150.7,682.9],[-150.6,683.5],[-150.1,684.0],[-149.5,684.1],[-148.9,683.7],[-148.7,683.2]],[]]],""],[[[[[-133.7,682.0],[-134.3,681.0],[-134.9,680.9],[-135.4,681.1],[-135.7,681.6],[-135.7,682.4],[-135.2,682.9],[-134.6,683.0],[-134.0,682.6]],[]]],""],[[[[[-122.4,691.2],[-122.9,690.8],[-123.5,690.7],[-124.1,691.0],[-124.4,691.6],[-124.2,692.2],[-123.8,692.7],[-123.1,692.7],[-122.6,692.4],[-122.3,691.8]],[]]],""],[[[[[-121.3,706.2],[-121.7,705.8],[-122.5,705.6],[-123.0,705.9],[-123.3,706.5],[-123.2,707.1],[-122.6,707.6],[-122.0,707.6],[-121.5,707.3],[-121.3,706.8]],[]]],""],[[[[[-131.2,717.8],[-131.8,716.9],[-132.4,716.8],[-133.0,717.1],[-133.2,717.7],[-133.0,718.5],[-132.4,718.8],[-131.8,718.8],[-131.3,718.4]],[]]],""],[[[[[-146.8,718.1],[-147.4,718.1],[-148.1,718.6],[-148.3,719.1],[-148.1,719.7],[-147.6,720.0],[-147.1,720.1],[-146.5,719.8],[-146.3,719.3],[-146.4,718.6]],[]]],""],[[[[[-157.8,708.7],[-158.3,708.3],[-158.9,708.2],[-159.4,708.5],[-159.7,709.0],[-159.6,709.6],[-159.3,710.1],[-158.7,710.3],[-158.1,710.1],[-157.7,709.6]],[]]],""],[[[[[-324.4,814.3],[-317.0,808.5],[-344.1,809.3],[-350.0,814.4]],[]]],""],[[[[[-301.7,278.4],[-309.5,285.6],[-311.8,288.2],[-311.5,292.1],[-310.2,295.2],[-305.2,300.4],[-302.6,302.5],[-302.9,303.6],[-297.4,307.1],[-294.0,307.2],[-290.2,305.9],[-288.1,304.6],[-287.6,302.7],[-282.5,299.2],[-279.1,296.1],[-278.5,294.1],[-278.3,288.1],[-281.2,285.1],[-287.5,281.3],[-289.6,278.3],[-290.1,276.4],[-291.3,256.3],[-290.0,243.6],[-289.0,240.0],[-281.3,229.7],[-281.7,222.1],[-290.1,198.5],[-300.2,198.6],[-309.1,222.3],[-309.3,229.4],[-300.2,240.6]],[[[-299.8,220.0],[-301.8,218.2],[-302.3,217.0],[-302.5,215.9],[-302.4,214.4],[-301.9,212.6],[-300.7,211.1],[-299.2,210.0],[-297.6,209.3],[-295.6,208.9],[-293.7,209.1],[-292.5,209.5],[-291.0,210.4],[-289.7,212.0],[-288.9,213.7],[-288.6,215.3],[-289.1,217.2],[-290.1,218.6],[-292.6,220.6],[-294.2,221.3],[-295.7,221.4],[-297.2,221.1],[-298.6,220.7]]]]],""],[[[[[-303.9,700.7],[-293.1,698.6],[-288.0,692.5],[-285.6,692.2],[-283.2,691.2],[-280.8,689.4],[-279.1,687.0],[-278.4,685.6],[-277.9,683.8],[-277.8,680.7],[-272.7,674.8],[-272.3,663.8],[-293.1,646.1],[-303.7,648.3],[-308.7,654.1],[-312.4,655.0],[-314.0,655.9],[-315.5,657.0],[-317.3,659.1],[-318.5,661.4],[-319.0,663.7],[-319.0,666.1],[-324.1,672.1],[-324.6,683.0]],[[[-320.0,673.4],[-314.6,667.1],[-315.0,664.5],[-314.8,663.2],[-313.9,661.2],[-312.2,659.4],[-309.8,658.3],[-308.4,658.1],[-307.1,658.3],[-301.8,652.2],[-293.8,650.7],[-276.3,666.0],[-276.9,673.5],[-281.5,678.9],[-281.1,680.8],[-281.2,682.4],[-281.6,683.7],[-282.6,685.4],[-283.6,686.6],[-286.0,688.0],[-287.4,688.4],[-289.7,688.4],[-295.1,694.7],[-302.7,696.3],[-320.2,681.0]]]]],""],[[[[[-41.1,819.1],[-28.0,818.8],[-26.8,821.2],[-24.5,824.4],[-21.8,826.5],[-18.3,828.4],[-15.4,829.6],[-11.4,830.9],[-8.0,831.6],[-3.9,832.0],[0.2,831.9],[4.3,831.4],[8.0,830.7],[12.2,829.4],[15.7,827.9],[18.9,825.8],[21.9,822.8],[24.5,818.5],[37.6,818.6],[37.5,810.3],[40.5,810.3],[43.6,809.8],[46.3,809.0],[49.3,807.4],[52.0,805.5],[54.1,803.0],[55.7,800.2],[56.7,797.4],[57.2,794.4],[57.2,791.4],[56.6,788.3],[55.7,785.8],[54.2,783.1],[52.1,780.4],[49.9,778.5],[47.3,776.9],[44.4,775.9],[41.4,775.3],[37.5,775.3],[37.6,766.9],[24.4,767.0],[22.8,764.1],[20.5,761.4],[18.0,759.2],[15.5,757.7],[12.6,756.5],[9.4,755.4],[5.4,754.4],[1.0,753.8],[-2.6,753.6],[-9.5,754.3],[-13.1,755.4],[-16.9,756.8],[-20.6,758.7],[-22.5,760.1],[-24.5,761.8],[-26.0,763.6],[-27.9,766.9],[-41.0,766.7],[-40.9,775.5],[-43.7,775.4],[-46.3,775.7],[-48.5,776.3],[-51.3,777.4],[-53.4,778.8],[-55.2,780.3],[-57.1,782.6],[-58.6,784.7],[-60.3,789.6],[-60.6,792.3],[-60.4,794.9],[-60.0,797.2],[-59.1,799.7],[-57.9,802.3],[-55.2,805.6],[-53.2,807.2],[-49.5,809.3],[-47.5,809.9],[-45.4,810.2],[-41.0,810.3]],[[[-5.4,799.2],[-6.8,798.1],[-7.9,796.7],[-8.6,795.1],[-8.9,793.4],[-8.8,791.6],[-8.3,789.9],[-7.4,788.4],[-6.1,787.1],[-4.6,786.2],[-2.9,785.7],[-1.1,785.6],[0.6,785.9],[2.2,786.6],[3.6,787.7],[4.7,789.1],[5.5,790.7],[5.8,792.5],[5.7,794.2],[5.2,795.9],[4.3,797.5],[3.0,798.7],[1.5,799.6],[-0.2,800.2],[-2.0,800.3],[-3.7,800.0]]]]],"Bassin d'Apollon"],[[[[[30.0,1036.1],[38.2,1031.1],[45.6,1024.7],[52.5,1016.7],[57.2,1008.1],[64.1,1007.8],[64.2,949.9],[57.5,950.0],[52.7,941.7],[46.2,933.7],[38.8,927.3],[29.9,921.8],[30.0,913.9],[-32.3,914.3],[-32.1,922.0],[-37.1,924.8],[-44.1,930.0],[-49.2,935.2],[-55.4,942.9],[-60.0,950.7],[-66.4,950.8],[-65.7,977.2],[-51.4,977.1],[-50.7,977.9],[-50.7,981.0],[-51.3,982.2],[-65.6,982.3],[-65.5,1008.6],[-58.8,1008.5],[-54.1,1016.9],[-48.0,1024.5],[-40.4,1031.3],[-31.9,1036.4],[-31.9,1060.0],[30.0,1060.0]],[]]],"Grand Canal"]],"grass":[[[[-295.1,337.2],[-216.1,257.2],[-296.6,179.2],[-336.5,220.5],[-374.7,257.9]],[]],[[[-297.4,506.6],[-263.7,505.5],[-240.1,437.8],[-267.9,418.6],[-296.2,397.0],[-355.8,438.2],[-331.9,506.5]],[]],[[[-170.9,46.8],[-170.9,43.7],[-179.0,43.7],[-179.0,46.8]],[]],[[[-170.7,57.0],[-179.0,57.0],[-179.0,60.1],[-170.7,60.1]],[]],[[[-107.4,47.1],[-107.4,44.1],[-163.9,43.8],[-164.1,46.9]],[]],[[[-107.6,60.4],[-107.6,57.2],[-164.2,57.1],[-164.2,60.2]],[]],[[[172.3,66.8],[172.3,64.1],[97.3,63.3],[97.2,65.9]],[]],[[[-60.1,183.2],[-59.9,189.0],[-66.3,191.9],[-74.4,197.4],[-82.2,204.9],[-86.2,210.2],[-92.8,221.4],[-95.8,227.4],[-99.2,236.7],[-101.2,244.9],[-101.7,250.1],[-101.9,335.1],[-96.6,335.1],[-96.6,256.7],[-37.2,186.0],[-37.1,183.2]],[]],[[[34.0,186.1],[94.4,256.8],[94.0,336.3],[99.3,336.3],[99.9,246.2],[99.0,241.5],[93.1,226.2],[84.9,211.8],[79.4,204.6],[72.9,198.3],[68.7,195.3],[60.9,190.4],[57.0,189.1],[57.1,183.2],[34.1,183.1]],[]],[[[-177.3,76.3],[-177.3,73.8],[-175.4,73.9],[-175.1,66.8],[-176.3,66.2],[-176.5,71.0],[-182.4,70.9],[-184.4,73.2],[-187.7,74.9],[-187.9,87.7]],[]],[[[-175.2,38.0],[-175.0,30.2],[-176.9,30.2],[-176.9,27.2],[-187.9,16.2],[-188.0,28.9],[-184.0,31.1],[-182.4,33.3],[-176.5,33.2],[-176.5,38.0]],[]],[[[-144.0,2.8],[-144.1,11.6],[-110.4,28.0],[-110.6,24.5],[-107.8,24.6],[-104.7,23.5],[-102.1,21.6],[-99.7,17.6],[-99.6,13.5],[-100.6,11.2],[-100.8,13.0],[-101.5,14.0],[-103.8,14.8],[-105.2,14.6],[-106.2,13.9],[-107.4,11.1],[-107.2,9.8],[-105.9,7.7],[-105.8,6.9],[-107.1,4.7],[-106.8,1.9],[-104.7,0.1],[-102.7,0.2],[-101.0,1.7],[-100.9,4.1],[-99.9,-0.1],[-100.3,-3.5],[-101.9,-6.2],[-104.5,-8.6],[-107.5,-9.5],[-110.6,-9.3],[-110.1,-13.1]],[]],[[[-144.0,92.4],[-143.7,101.5],[-110.7,117.3],[-110.1,114.0],[-107.6,114.3],[-104.1,113.0],[-101.1,110.1],[-99.6,106.7],[-99.5,103.3],[-100.8,100.5],[-101.1,103.2],[-102.1,104.2],[-103.4,104.6],[-105.7,104.0],[-106.6,103.1],[-107.6,100.9],[-107.4,99.7],[-105.3,96.4],[-107.4,94.2],[-107.3,91.8],[-106.7,90.5],[-104.3,89.2],[-102.2,89.7],[-101.0,90.9],[-100.9,93.2],[-99.6,91.0],[-99.3,87.4],[-99.8,86.0],[-101.4,83.3],[-104.0,80.9],[-107.1,79.6],[-110.4,79.6],[-110.5,76.8]],[]],[[[-158.0,74.2],[-157.9,76.7],[-153.5,80.9],[-151.0,79.6],[-150.1,81.2],[-118.7,66.2],[-160.1,66.2],[-159.9,74.1]],[]],[[[-183.3,-23.3],[-183.2,-18.9],[-187.7,-19.0],[-187.8,-2.1],[-176.7,-12.7],[-176.5,-15.5],[-174.7,-15.6],[-174.5,-23.3]],[]],[[[-117.5,38.3],[-150.0,22.4],[-151.3,24.5],[-153.5,23.0],[-157.9,27.1],[-158.1,30.1],[-159.7,29.9],[-160.0,38.1]],[]],[[[-118.9,127.7],[-150.4,112.1],[-151.5,114.1],[-153.6,112.8],[-157.3,116.6],[-158.0,116.6],[-158.2,119.7],[-160.0,119.7],[-160.4,127.8]],[]],[[[-175.7,128.0],[-175.5,120.2],[-177.3,120.1],[-177.2,117.9],[-188.0,105.5],[-188.1,123.3],[-183.4,123.2],[-183.3,128.1]],[]],[[[-241.2,47.8],[-240.1,46.7],[-240.3,45.7],[-241.2,45.2],[-241.2,44.6],[-242.1,44.9],[-243.2,43.8],[-244.7,43.5],[-246.6,44.7],[-260.8,44.8],[-262.3,43.6],[-263.2,43.4],[-264.9,44.0],[-265.6,44.7],[-280.0,44.5],[-282.1,43.3],[-284.3,44.5],[-298.7,44.5],[-300.1,43.4],[-301.1,43.2],[-302.0,43.4],[-303.3,44.6],[-317.9,44.5],[-320.1,43.3],[-322.3,44.4],[-336.7,44.3],[-339.0,43.2],[-341.2,44.4],[-355.7,44.1],[-356.7,43.1],[-357.9,42.8],[-359.9,43.6],[-360.7,45.4],[-360.3,47.0],[-358.5,48.3],[-356.6,47.9],[-355.7,47.0],[-341.2,47.2],[-339.8,48.3],[-338.9,48.4],[-338.0,48.3],[-336.7,47.1],[-322.3,47.2],[-321.2,48.3],[-319.7,48.6],[-317.8,47.3],[-303.3,47.5],[-301.9,48.6],[-301.0,48.7],[-300.0,48.6],[-298.7,47.4],[-284.4,47.4],[-283.8,48.1],[-282.1,48.7],[-281.2,48.5],[-279.8,47.3],[-265.4,47.6],[-263.6,48.9],[-262.1,48.7],[-261.0,47.6],[-246.6,47.7],[-244.8,49.0],[-243.3,48.7],[-242.2,47.7]],[]],[[[-355.8,55.8],[-358.0,54.5],[-360.0,55.2],[-360.8,57.0],[-359.9,59.2],[-358.6,60.0],[-356.6,59.6],[-355.8,58.6],[-341.2,58.7],[-339.8,59.8],[-338.9,60.0],[-338.1,59.8],[-336.7,58.6],[-322.4,58.7],[-321.3,59.8],[-319.8,60.0],[-317.9,58.7],[-303.5,58.7],[-302.1,59.8],[-301.2,60.0],[-300.3,59.8],[-298.9,58.7],[-284.5,58.8],[-282.5,60.1],[-281.0,59.8],[-279.9,58.7],[-265.6,58.7],[-264.2,59.8],[-263.3,59.9],[-261.6,59.3],[-261.0,58.6],[-246.5,58.6],[-245.6,59.6],[-244.3,59.8],[-242.9,59.4],[-242.1,58.5],[-241.1,58.6],[-240.0,57.4],[-240.2,56.6],[-241.1,56.2],[-241.3,55.6],[-242.1,55.9],[-242.9,55.0],[-244.2,54.6],[-245.5,54.8],[-246.6,55.9],[-261.0,55.9],[-263.3,54.7],[-265.5,55.9],[-279.9,55.9],[-282.1,54.7],[-284.4,56.0],[-299.0,55.9],[-300.8,54.6],[-302.3,54.8],[-303.3,55.9],[-318.0,55.9],[-320.1,54.7],[-322.3,55.9],[-336.8,55.8],[-339.0,54.7],[-341.3,55.9]],[]],[[[294.0,-52.9],[294.0,-58.9],[251.9,-59.0],[251.9,-53.0]],[]],[[[338.5,-52.8],[338.6,-58.8],[301.0,-58.9],[301.0,-52.9]],[]],[[[378.6,-52.7],[378.6,-58.7],[346.6,-58.8],[346.6,-52.8]],[]],[[[-14.9,720.8],[-6.3,720.2],[4.8,720.6],[10.0,721.2],[10.8,715.4],[11.0,392.4],[-13.8,392.9]],[]],[[[254.6,100.6],[254.7,101.9],[256.0,102.0],[256.4,101.2],[255.9,100.4]],[]],[[[235.0,75.8],[234.9,83.4],[236.5,81.1],[238.5,80.1],[240.0,80.1],[240.1,79.6],[238.3,78.1],[237.7,75.8]],[]],[[[238.1,32.3],[239.3,29.2],[240.6,28.5],[240.5,28.0],[239.0,28.0],[237.0,27.0],[235.5,24.6],[235.4,32.2]],[]],[[[259.4,25.9],[258.8,24.7],[260.1,24.1],[260.3,16.1],[259.9,16.0],[259.7,18.7],[258.2,20.5],[256.0,21.2],[252.8,20.4],[251.5,22.9],[253.0,23.7],[255.1,23.8],[257.1,26.9]],[]],[[[244.4,19.4],[244.9,21.3],[245.6,22.2],[247.7,23.0],[249.9,22.2],[251.1,19.5],[249.7,17.0],[248.1,16.3],[246.3,16.7],[245.3,17.4]],[]],[[[244.7,90.7],[246.6,91.8],[249.2,91.1],[250.5,88.6],[249.4,86.0],[247.1,85.1],[245.1,85.9],[244.3,86.8],[243.8,88.7]],[]],[[[254.6,84.4],[252.4,84.5],[251.0,85.3],[252.2,87.8],[255.5,87.0],[257.7,87.7],[259.2,89.5],[259.3,92.2],[259.7,92.2],[259.5,83.9],[258.3,83.5],[259.0,82.1],[256.6,81.1]],[]],[[[234.8,100.4],[238.1,102.5],[239.5,105.3],[246.3,105.3],[246.3,105.0],[243.8,104.8],[242.1,103.6],[241.2,100.9],[241.6,99.0],[238.8,96.9],[234.8,95.4],[234.7,96.9],[235.9,97.0],[235.8,99.2],[234.9,99.0]],[]],[[[236.5,8.9],[236.6,11.1],[235.5,11.2],[235.5,12.7],[239.5,11.3],[242.3,9.2],[242.0,7.3],[242.9,4.6],[244.6,3.4],[247.1,3.2],[247.1,2.9],[240.3,2.9],[238.9,5.6],[235.6,7.8],[235.6,9.1]],[]],[[[251.2,96.5],[250.1,95.0],[249.6,92.9],[247.6,93.7],[245.2,93.1],[243.6,92.0],[242.6,90.3],[239.6,92.0],[239.4,95.3],[242.4,97.4],[244.1,95.9],[246.1,95.3],[248.5,95.6],[250.8,97.1]],[]],[[[251.4,11.0],[249.1,12.5],[246.7,12.8],[244.8,12.2],[243.0,10.7],[240.1,12.7],[240.2,16.1],[243.2,17.8],[244.2,16.1],[245.8,15.0],[248.3,14.5],[250.3,15.2],[250.8,13.2],[251.8,11.7]],[]],[[[249.1,77.9],[246.1,80.3],[246.2,82.0],[243.8,83.1],[244.3,84.3],[247.2,83.4],[249.7,84.3],[251.1,83.2],[253.7,82.6],[254.3,81.7],[252.6,80.6],[252.3,81.0],[251.2,80.7],[250.2,81.1],[249.6,78.9],[250.0,78.7]],[]],[[[250.4,29.3],[250.1,29.1],[250.7,26.9],[251.7,27.3],[252.8,27.0],[253.0,27.4],[254.8,26.3],[254.2,25.4],[251.6,24.8],[250.2,23.7],[247.7,24.5],[244.8,23.6],[244.3,24.8],[246.7,26.0],[246.6,27.7],[248.2,28.4],[249.5,30.1]],[]],[[[237.6,94.3],[237.6,90.3],[240.7,89.5],[242.3,87.5],[242.5,86.1],[242.1,83.4],[240.3,81.9],[237.7,82.4],[236.7,84.0],[237.5,85.6],[238.8,85.3],[238.7,84.3],[238.1,85.0],[237.8,84.5],[238.3,83.5],[239.7,83.7],[240.2,85.1],[239.4,86.4],[237.9,87.0],[236.9,86.9],[234.9,85.1],[234.9,94.0]],[]],[[[235.4,22.9],[236.7,21.6],[238.5,21.0],[240.0,21.6],[240.6,23.8],[240.2,24.3],[238.8,24.6],[238.3,23.6],[238.6,23.1],[239.3,23.7],[239.3,22.7],[238.1,22.5],[237.3,23.3],[237.6,25.1],[240.1,26.2],[241.6,25.8],[242.6,24.7],[243.1,22.0],[242.8,20.6],[241.3,18.5],[238.2,17.7],[238.3,13.8],[235.5,14.0]],[]],[[[246.7,35.6],[247.3,35.5],[248.2,34.5],[248.5,32.1],[246.9,29.8],[245.0,29.0],[245.0,27.5],[243.5,26.5],[242.2,27.5],[242.4,29.3],[241.1,30.0],[240.0,31.8],[239.5,36.3],[243.4,36.2],[242.4,34.9],[242.5,32.7],[243.0,31.8],[244.5,31.2],[246.2,32.0],[246.6,33.3],[246.2,33.7],[245.7,32.7],[244.6,32.3],[243.6,33.7],[243.7,34.5],[245.1,35.7],[245.1,36.2],[246.6,36.2]],[]],[[[244.7,71.9],[244.7,72.4],[243.3,73.6],[243.6,75.5],[244.8,75.8],[245.8,74.5],[246.1,75.4],[245.7,76.2],[244.0,76.9],[242.6,76.3],[242.0,75.4],[242.0,73.2],[242.9,71.9],[239.0,71.8],[239.5,76.3],[240.6,78.1],[241.9,78.7],[241.7,80.6],[243.0,81.6],[244.5,80.6],[244.5,79.1],[246.4,78.3],[248.0,76.0],[248.1,74.6],[247.2,73.0],[246.3,72.6],[246.2,71.9]],[]],[[[253.4,8.3],[253.5,5.6],[255.1,4.7],[254.3,4.4],[255.8,2.9],[248.8,3.0],[249.7,6.3],[249.1,7.8],[248.1,8.6],[246.5,8.6],[245.4,7.4],[245.4,6.6],[246.3,5.7],[247.3,6.0],[246.7,7.3],[247.8,7.4],[248.1,6.8],[247.9,5.4],[246.7,4.6],[245.3,4.7],[244.4,5.3],[243.7,7.2],[244.1,9.4],[247.0,11.0],[249.0,10.7],[251.2,8.4],[252.3,9.5]],[]],[[[250.6,99.8],[248.3,97.4],[246.3,97.1],[245.2,97.4],[243.4,98.7],[243.2,101.9],[244.6,103.4],[246.7,103.2],[247.5,102.0],[247.1,100.8],[246.0,100.8],[246.7,102.1],[245.6,102.5],[244.7,101.5],[244.7,100.7],[245.9,99.6],[247.4,99.6],[248.4,100.4],[249.1,101.8],[248.0,105.2],[255.1,105.3],[253.6,103.8],[254.4,103.5],[252.8,102.6],[252.7,99.9],[251.6,98.7]],[]],[[[254.7,98.4],[256.7,98.7],[257.6,99.9],[258.3,99.5],[259.4,100.7],[259.5,93.6],[258.6,93.7],[256.9,94.8],[255.1,94.6],[254.3,94.0],[253.6,92.4],[254.0,91.0],[255.3,90.4],[256.4,90.9],[256.6,91.5],[256.1,92.3],[255.4,92.1],[255.3,91.6],[254.9,92.0],[255.6,93.2],[257.1,92.8],[257.7,91.2],[257.2,89.7],[254.8,88.7],[252.3,89.9],[251.4,91.8],[252.1,94.7],[253.9,96.3],[252.8,97.4],[254.1,98.7]],[]],[[[253.4,10.8],[254.6,11.9],[253.3,12.7],[252.2,14.6],[252.3,17.5],[254.5,19.3],[257.1,19.1],[258.2,17.8],[258.2,16.1],[257.7,15.4],[256.3,15.0],[255.6,15.4],[255.6,16.5],[256.7,15.9],[257.2,16.7],[255.9,17.8],[254.6,17.2],[254.2,15.8],[254.4,14.8],[255.7,13.6],[257.5,13.4],[259.2,14.5],[260.1,14.6],[260.1,7.5],[258.9,8.8],[258.3,8.3],[256.7,9.8],[254.8,9.5]],[]],[[[365.5,105.7],[366.5,105.3],[366.4,104.3],[366.0,104.0],[365.0,104.3],[364.8,104.9]],[]],[[[366.0,36.7],[367.0,36.3],[367.1,35.8],[366.5,34.9],[365.5,35.3],[365.3,35.9]],[]],[[[353.7,90.0],[354.9,89.2],[353.9,88.2],[353.1,88.7]],[]],[[[378.0,21.1],[379.1,20.4],[378.7,19.5],[377.4,19.9]],[]],[[[365.7,74.2],[366.8,73.5],[365.9,72.4],[365.0,73.5]],[]],[[[377.3,90.1],[378.5,89.3],[377.5,88.3],[376.7,88.8]],[]],[[[366.1,5.4],[367.2,4.6],[366.3,3.6],[365.5,4.2]],[]],[[[354.3,21.0],[355.2,20.7],[355.0,19.4],[353.7,19.8]],[]],[[[353.4,32.7],[355.3,32.7],[355.6,29.9],[356.6,28.1],[357.4,27.5],[357.5,24.6],[355.9,23.8],[355.3,22.6],[353.5,22.4]],[]],[[[377.2,9.5],[376.2,11.8],[375.1,12.9],[375.1,15.6],[376.7,16.6],[377.3,17.7],[379.0,17.7],[379.1,7.7],[377.3,7.7]],[]],[[[376.6,78.4],[375.7,80.7],[374.5,81.8],[374.5,84.5],[376.2,85.6],[376.7,86.6],[378.4,86.6],[378.5,76.6],[376.8,76.6]],[]],[[[352.8,101.6],[354.7,101.6],[355.1,98.8],[356.9,96.4],[357.0,93.5],[355.4,92.7],[354.7,91.5],[352.9,91.3]],[]],[[[374.4,96.5],[376.1,98.6],[376.5,101.8],[378.4,101.7],[378.4,91.5],[376.8,91.5],[376.0,93.0],[374.5,93.6]],[]],[[[353.6,17.7],[355.2,17.7],[355.8,16.2],[357.4,15.6],[357.5,12.7],[355.7,10.4],[355.3,7.5],[353.5,7.6]],[]],[[[375.0,27.6],[376.7,29.7],[377.1,32.8],[378.9,32.8],[379.0,22.6],[377.4,22.6],[376.5,24.1],[375.1,24.7]],[]],[[[353.0,86.6],[354.7,86.7],[355.3,85.2],[356.8,84.5],[356.9,81.6],[355.1,79.3],[354.8,76.4],[353.0,76.5]],[]],[[[362.4,22.6],[364.3,24.4],[365.6,24.8],[368.6,24.2],[370.2,22.6],[370.7,21.4],[370.9,20.1],[370.1,17.7],[368.3,16.0],[367.2,15.6],[363.9,16.3],[362.9,17.0],[361.8,19.4]],[]],[[[361.8,91.5],[363.7,93.3],[365.1,93.7],[368.0,93.1],[369.7,91.5],[370.2,90.3],[370.3,89.0],[369.6,86.6],[367.8,84.9],[366.6,84.5],[363.4,85.2],[362.4,86.0],[361.2,88.3]],[]],[[[369.4,84.0],[370.8,85.4],[372.0,88.7],[371.1,92.5],[369.4,94.2],[369.9,95.3],[372.8,95.6],[372.8,92.3],[374.7,91.6],[375.0,91.1],[374.9,89.6],[374.3,89.1],[375.3,87.6],[375.2,86.9],[374.6,86.2],[372.8,85.7],[372.8,82.6],[371.9,83.1],[370.0,83.0]],[]],[[[368.5,26.0],[367.4,26.3],[367.4,26.8],[366.2,27.5],[365.8,26.9],[365.2,26.9],[365.2,26.2],[364.0,25.9],[363.6,27.0],[365.3,29.3],[364.5,31.9],[365.3,31.9],[365.7,33.2],[366.7,33.1],[367.1,31.9],[368.1,32.0],[367.3,31.1],[367.2,29.4],[368.9,27.0]],[]],[[[370.0,15.1],[371.4,16.5],[372.5,19.8],[371.6,23.6],[370.0,25.3],[370.5,26.4],[373.4,26.6],[373.3,23.4],[375.3,22.7],[375.6,22.2],[375.4,20.7],[374.9,20.2],[375.9,18.7],[375.7,18.0],[375.2,17.3],[373.3,16.8],[373.4,13.7],[372.4,14.1],[370.6,14.1]],[]],[[[367.9,94.9],[366.8,95.2],[366.9,95.7],[365.6,96.4],[365.2,95.8],[364.6,95.8],[364.6,95.1],[363.5,94.8],[363.0,95.9],[364.8,98.3],[364.0,100.8],[364.7,100.8],[365.1,102.1],[366.1,102.0],[366.6,100.8],[367.5,100.9],[366.7,100.0],[366.7,98.3],[368.4,95.9]],[]],[[[364.0,14.3],[365.2,14.1],[365.0,13.4],[366.2,12.8],[366.7,13.4],[367.4,13.4],[367.4,14.0],[368.5,14.3],[369.1,13.2],[367.3,11.1],[367.4,9.4],[368.0,8.2],[367.4,8.3],[367.0,7.2],[366.0,7.1],[365.2,8.3],[364.5,8.3],[365.1,8.8],[365.4,10.4],[364.9,11.8],[363.5,13.2]],[]],[[[363.4,83.2],[364.7,83.0],[364.5,82.4],[365.7,81.7],[366.1,82.3],[366.9,82.3],[366.8,82.9],[367.9,83.2],[368.5,82.1],[366.8,80.1],[366.8,78.3],[367.5,77.1],[366.9,77.2],[366.4,76.1],[365.4,76.0],[364.6,77.2],[364.0,77.2],[364.5,77.7],[364.8,79.3],[364.4,80.7],[363.0,82.1]],[]],[[[359.5,3.4],[359.5,5.7],[357.4,5.8],[357.4,7.5],[357.8,7.5],[358.0,10.0],[359.4,11.8],[361.1,12.4],[362.0,12.2],[363.5,11.1],[363.7,9.1],[363.1,8.4],[362.2,8.2],[361.4,8.9],[361.6,10.0],[361.0,9.6],[360.7,8.4],[361.9,7.3],[363.5,7.4],[364.4,6.2],[363.6,4.5],[363.9,3.4]],[]],[[[359.0,72.3],[358.9,74.6],[356.9,74.7],[356.8,76.4],[357.3,76.4],[357.5,78.9],[358.8,80.7],[360.5,81.3],[361.4,81.1],[362.9,80.0],[363.1,78.0],[362.5,77.3],[361.6,77.1],[360.8,77.8],[361.0,78.9],[360.4,78.5],[360.1,77.3],[361.4,76.2],[362.9,76.4],[363.8,75.1],[363.0,73.5],[363.3,72.3]],[]],[[[367.6,103.0],[368.3,104.3],[368.1,105.7],[372.4,105.7],[372.3,103.5],[374.6,103.5],[374.6,101.8],[374.0,101.8],[374.0,100.0],[373.3,98.2],[371.9,97.1],[369.3,97.3],[368.2,98.6],[368.5,100.3],[369.5,100.9],[370.2,100.6],[370.4,99.4],[370.7,99.5],[371.1,101.1],[370.1,101.9],[368.4,101.7]],[]],[[[362.1,94.0],[359.9,91.2],[359.5,88.9],[360.1,86.2],[362.0,84.1],[361.4,82.8],[358.5,82.5],[358.5,85.7],[356.8,86.2],[356.1,87.2],[356.2,88.0],[357.1,88.9],[356.1,90.7],[356.8,91.8],[358.6,92.3],[358.5,95.5],[361.5,95.2]],[]],[[[362.6,25.1],[360.5,22.3],[360.1,20.0],[360.7,17.3],[362.5,15.1],[362.0,13.9],[359.0,13.6],[359.0,16.8],[357.4,17.3],[356.7,18.3],[356.7,19.1],[357.6,20.0],[356.7,21.8],[357.4,22.9],[359.2,23.4],[359.1,26.5],[362.0,26.3]],[]],[[[368.2,34.1],[368.8,35.4],[368.7,36.8],[372.9,36.8],[372.9,34.6],[375.1,34.6],[375.2,32.8],[374.6,32.8],[374.5,31.1],[373.8,29.3],[372.4,28.2],[369.9,28.4],[368.8,29.7],[369.1,31.4],[370.1,32.0],[370.7,31.7],[371.0,30.5],[371.3,30.6],[371.7,32.2],[370.6,33.0],[368.9,32.8]],[]],[[[357.2,34.5],[359.4,34.6],[359.3,36.8],[363.9,36.8],[363.6,35.4],[364.4,34.1],[363.6,32.8],[362.6,33.1],[361.2,32.6],[360.6,31.4],[361.2,30.5],[361.9,32.0],[363.4,31.6],[363.8,29.6],[362.9,28.4],[361.1,27.8],[359.0,28.7],[357.8,30.9],[357.8,32.8],[357.2,32.9]],[]],[[[356.6,103.5],[358.9,103.5],[358.7,105.7],[363.3,105.7],[363.0,104.3],[363.8,103.0],[363.0,101.7],[362.0,102.0],[360.6,101.5],[360.1,100.3],[360.6,99.4],[361.4,100.9],[362.9,100.5],[363.3,99.3],[362.9,97.9],[360.5,96.8],[358.5,97.6],[357.3,99.8],[357.2,101.7],[356.6,101.8]],[]],[[[372.5,74.8],[372.6,72.4],[368.2,72.3],[368.4,73.7],[367.8,75.1],[368.5,76.4],[370.3,76.3],[371.2,77.2],[370.7,79.0],[370.3,78.9],[370.6,78.0],[370.0,77.3],[369.0,77.5],[368.3,78.3],[368.6,80.1],[369.8,81.1],[371.8,81.1],[373.8,79.1],[374.1,76.4],[374.7,76.4],[374.7,74.7]],[]],[[[373.1,5.9],[373.2,3.5],[368.8,3.4],[369.0,4.8],[368.4,6.1],[369.0,7.5],[370.9,7.4],[371.8,8.3],[371.3,10.0],[370.9,10.0],[371.1,9.1],[370.6,8.4],[369.5,8.5],[368.9,9.4],[369.2,11.2],[370.4,12.2],[371.3,12.4],[373.2,11.7],[374.4,10.2],[374.6,7.5],[375.3,7.5],[375.2,5.7]],[]],[[[172.5,43.0],[172.5,40.3],[97.5,40.0],[97.5,42.7]],[]],[[[-132.5,192.0],[-129.4,196.6],[-129.6,202.7],[-123.5,202.5],[-118.1,194.8],[-116.2,190.0],[-117.5,186.5],[-125.3,188.1],[-129.3,184.4]],[]],[[[-170.8,226.8],[-168.0,233.1],[-167.8,234.5],[-170.0,240.4],[-167.9,247.4],[-169.4,252.5],[-170.8,255.4],[-171.3,259.3],[-170.5,264.1],[-168.4,271.5],[-167.7,272.7],[-166.7,273.4],[-165.4,273.0],[-161.6,269.4],[-158.0,268.9],[-155.0,271.1],[-153.5,274.5],[-152.5,275.1],[-148.3,275.7],[-144.5,278.6],[-141.5,276.6],[-139.9,274.9],[-134.3,273.3],[-132.9,272.5],[-131.2,270.8],[-129.7,267.7],[-132.0,255.3],[-129.1,251.3],[-127.7,246.0],[-129.2,244.7],[-133.2,246.7],[-136.6,249.6],[-142.3,251.1],[-146.3,251.8],[-149.1,251.0],[-151.4,249.2],[-154.1,245.0],[-154.8,242.9],[-153.7,241.6],[-153.6,240.4],[-154.0,234.7],[-155.5,230.2],[-155.3,227.6],[-157.3,227.7],[-159.7,227.0],[-165.9,228.4]],[]],[[[255.1,6.6],[255.2,7.9],[256.5,8.0],[256.9,7.2],[256.4,6.4]],[]],[[[315.2,36.5],[315.2,35.8],[316.1,35.8],[316.9,33.7],[319.8,32.0],[320.6,30.6],[317.2,30.0],[316.0,28.7],[313.8,23.4],[312.0,25.4],[309.7,26.3],[310.0,27.1],[312.9,27.5],[314.0,28.6],[314.7,30.2],[314.4,31.8],[312.2,33.4],[311.0,33.3],[310.1,32.4],[309.8,31.0],[310.4,30.1],[311.3,30.1],[312.1,31.0],[311.7,31.7],[310.8,31.4],[311.2,32.2],[312.3,32.2],[312.9,31.4],[312.8,29.8],[311.3,29.0],[309.4,29.2],[308.3,30.0],[308.2,33.5],[307.0,33.4],[306.8,34.2],[306.1,34.7],[304.5,34.4],[304.1,33.2],[303.0,33.4],[303.3,30.8],[302.6,29.6],[301.2,28.9],[299.8,28.7],[298.6,29.2],[298.0,30.2],[298.0,31.2],[299.2,32.5],[300.3,32.0],[300.4,31.1],[299.3,31.7],[299.0,31.0],[299.3,30.5],[300.0,30.1],[300.6,30.3],[301.1,32.0],[300.6,32.8],[298.7,33.2],[297.5,32.7],[296.6,31.7],[296.6,29.2],[298.4,27.5],[301.0,27.3],[301.2,26.4],[298.4,24.7],[297.5,23.3],[296.6,24.1],[296.4,25.4],[295.8,25.4],[295.7,26.7],[294.4,29.1],[292.5,30.1],[294.8,31.8],[293.5,33.5],[295.8,36.5]],[]],[[[296.0,3.3],[296.1,4.0],[295.2,4.0],[294.4,6.1],[291.5,7.8],[290.7,9.2],[294.1,9.8],[295.4,11.1],[297.6,16.4],[299.4,14.4],[301.7,13.5],[301.3,12.7],[298.4,12.3],[297.3,11.2],[296.6,9.5],[296.9,8.0],[299.1,6.4],[300.3,6.5],[301.2,7.3],[301.5,8.8],[300.9,9.7],[300.0,9.7],[299.3,8.8],[299.6,8.1],[300.5,8.4],[300.1,7.6],[299.0,7.6],[298.4,8.4],[298.5,10.0],[300.0,10.8],[301.9,10.5],[303.0,9.7],[303.1,6.3],[304.3,6.4],[304.5,5.5],[305.2,5.1],[306.8,5.4],[307.2,6.6],[308.3,6.3],[308.0,9.0],[308.8,10.2],[310.1,10.8],[311.5,11.0],[312.7,10.5],[313.3,9.6],[313.3,8.6],[312.1,7.3],[311.0,7.8],[310.9,8.7],[312.0,8.1],[312.3,8.7],[312.0,9.3],[311.3,9.7],[310.8,9.4],[310.2,7.8],[310.7,6.9],[312.6,6.5],[313.9,7.1],[314.7,8.1],[314.7,10.6],[312.9,12.2],[310.3,12.5],[310.1,13.4],[312.9,15.1],[313.9,16.4],[314.7,15.7],[314.9,14.3],[315.5,14.3],[316.1,11.8],[317.0,10.7],[320.2,9.2],[319.6,7.7],[318.4,7.3],[317.4,6.4],[316.5,4.0],[315.6,4.3],[315.1,3.3]],[]],[[[295.6,72.2],[293.4,75.0],[294.5,76.8],[292.1,78.5],[293.7,78.7],[296.8,85.2],[298.9,83.3],[301.2,82.4],[300.9,81.5],[298.0,81.2],[296.9,80.1],[296.2,78.4],[296.5,76.8],[298.7,75.2],[299.8,75.3],[300.8,76.2],[301.1,77.7],[300.5,78.6],[299.5,78.6],[298.8,77.6],[299.1,77.0],[300.1,77.3],[299.7,76.4],[298.6,76.5],[297.9,77.3],[298.1,78.8],[299.6,79.7],[301.4,79.4],[302.6,78.6],[302.7,75.2],[303.9,75.2],[304.0,74.4],[304.8,74.0],[306.4,74.2],[306.8,75.4],[307.9,75.2],[307.6,77.8],[308.3,79.0],[309.7,79.7],[311.1,79.9],[312.3,79.4],[312.9,78.5],[312.9,77.5],[311.7,76.1],[310.6,76.7],[310.5,77.6],[311.6,77.0],[311.9,77.6],[311.6,78.2],[310.8,78.6],[310.3,78.3],[309.8,76.7],[310.3,75.8],[312.2,75.4],[313.4,75.9],[314.3,77.0],[314.3,79.4],[312.5,81.1],[309.9,81.3],[309.7,82.3],[312.5,83.9],[313.4,85.3],[314.3,84.5],[314.5,83.2],[315.1,83.2],[315.7,80.7],[316.5,79.5],[319.8,78.0],[319.2,76.5],[318.0,76.2],[316.9,75.3],[316.0,72.9],[315.2,73.2],[314.7,72.2]],[]],[[[314.8,105.4],[314.7,104.7],[315.7,104.6],[316.5,102.5],[319.4,100.9],[320.2,99.5],[316.8,98.9],[315.5,97.5],[313.3,92.3],[311.5,94.3],[309.2,95.2],[309.6,96.0],[312.5,96.4],[313.6,97.4],[314.3,99.1],[314.0,100.7],[311.8,102.3],[310.6,102.2],[309.7,101.3],[309.4,99.8],[310.0,99.0],[310.9,98.9],[311.6,99.9],[311.3,100.6],[310.4,100.2],[310.8,101.1],[311.9,101.1],[312.5,100.3],[312.3,98.7],[310.9,97.8],[309.0,98.1],[307.9,98.9],[307.7,102.4],[306.6,102.3],[306.4,103.1],[305.6,103.5],[304.1,103.3],[303.6,102.1],[302.5,102.3],[302.8,99.7],[302.1,98.5],[300.8,97.8],[299.4,97.6],[298.2,98.1],[297.6,99.0],[297.6,100.0],[298.8,101.4],[299.9,100.8],[300.0,99.9],[298.9,100.5],[298.5,99.9],[298.9,99.3],[299.6,98.9],[300.1,99.2],[300.7,100.8],[300.2,101.7],[298.2,102.1],[297.0,101.6],[296.1,100.5],[296.2,98.0],[298.0,96.4],[300.6,96.2],[300.8,95.3],[298.0,93.6],[297.1,92.2],[296.2,92.9],[296.0,94.3],[295.4,94.3],[294.8,96.8],[293.9,97.9],[290.5,99.4],[291.0,100.9],[293.8,102.5],[294.5,104.5],[295.2,104.4],[295.4,105.4]],[]],[[[304.8,12.5],[308.1,12.9],[308.4,11.8],[307.1,11.0],[306.3,9.6],[306.2,8.0],[305.3,7.9],[304.3,10.7],[302.7,11.9],[303.1,13.0]],[]],[[[304.3,81.3],[307.7,81.7],[308.0,80.6],[306.6,79.9],[305.9,78.5],[305.8,76.9],[304.9,76.8],[303.9,79.6],[302.3,80.8],[302.7,81.8]],[]],[[[306.3,27.1],[302.9,26.7],[302.6,27.8],[304.1,28.6],[304.8,30.0],[304.9,31.5],[305.8,31.6],[306.8,28.8],[308.4,27.6],[307.9,26.5]],[]],[[[305.9,95.9],[302.5,95.6],[302.2,96.7],[303.6,97.5],[304.4,98.8],[304.5,100.4],[305.4,100.5],[306.4,97.7],[307.9,96.5],[307.5,95.4]],[]],[[[286.6,7.3],[282.8,7.5],[282.6,11.6],[285.1,10.0],[285.9,9.9],[286.5,10.5],[287.9,9.9],[289.3,8.6],[290.3,6.1],[292.8,5.2],[293.5,4.1],[293.5,3.1],[286.5,3.1]],[]],[[[324.7,32.4],[328.6,32.3],[328.8,28.2],[326.3,29.7],[325.5,29.8],[324.9,29.2],[323.5,29.8],[322.0,31.1],[321.0,33.5],[318.5,34.3],[317.7,35.5],[317.7,36.4],[324.7,36.5]],[]],[[[324.3,101.3],[328.1,101.2],[328.4,97.1],[325.9,98.6],[325.1,98.6],[324.5,98.1],[323.0,98.6],[321.6,99.9],[320.6,102.4],[318.1,103.2],[317.3,104.4],[317.3,105.3],[324.3,105.4]],[]],[[[281.8,101.6],[285.7,101.4],[285.8,105.3],[292.6,105.3],[292.4,104.2],[291.6,103.4],[290.5,102.7],[289.6,102.7],[288.1,100.0],[285.4,98.3],[284.1,99.3],[281.7,97.6]],[]],[[[328.6,7.5],[324.7,7.5],[324.8,3.6],[317.9,3.3],[318.1,4.4],[318.8,5.2],[319.9,6.0],[320.8,6.0],[322.2,8.8],[324.8,10.6],[326.1,9.7],[328.5,11.4]],[]],[[[328.2,76.3],[324.2,76.4],[324.3,72.4],[317.5,72.2],[317.6,73.3],[318.4,74.1],[319.5,74.9],[320.4,74.9],[321.8,77.6],[324.4,79.5],[325.7,78.5],[328.0,80.3]],[]],[[[325.4,96.8],[326.7,95.7],[328.2,95.4],[328.4,90.5],[327.8,90.6],[327.0,88.9],[327.7,88.4],[327.6,87.4],[328.5,87.3],[328.2,82.1],[325.6,80.8],[324.7,81.4],[324.9,82.4],[324.0,84.5],[325.1,84.6],[326.9,86.7],[326.4,88.8],[326.9,90.4],[326.4,91.7],[325.7,92.6],[324.3,93.0],[325.0,95.0],[324.7,96.4]],[]],[[[285.4,11.6],[284.1,12.6],[282.6,12.9],[282.3,17.8],[282.9,17.8],[283.7,19.4],[283.0,20.0],[283.0,21.0],[282.2,21.1],[282.3,26.2],[285.0,27.6],[285.8,27.0],[285.6,26.0],[286.6,23.9],[285.5,23.8],[283.8,21.6],[284.3,19.5],[283.8,18.0],[284.4,16.6],[285.1,15.8],[286.5,15.4],[285.8,13.4],[286.1,12.0]],[]],[[[325.8,27.9],[327.2,26.8],[328.7,26.5],[328.8,21.6],[328.2,21.7],[327.4,20.0],[328.1,19.5],[328.1,18.5],[328.9,18.4],[328.7,13.2],[326.0,11.9],[325.1,12.5],[325.3,13.5],[324.4,15.7],[325.5,15.7],[327.3,17.9],[326.9,19.9],[327.3,21.5],[326.8,22.8],[326.1,23.7],[324.7,24.1],[325.4,26.1],[325.1,27.6]],[]],[[[285.0,80.5],[283.7,81.5],[282.2,81.8],[281.9,86.7],[282.5,86.7],[283.3,88.3],[282.6,88.8],[282.6,89.9],[281.7,90.0],[281.9,95.1],[284.6,96.4],[285.4,95.9],[285.2,94.9],[286.2,92.8],[285.1,92.7],[283.4,90.5],[283.8,88.4],[283.4,86.9],[284.0,85.5],[284.6,84.7],[286.1,84.3],[285.4,82.3],[285.7,80.8]],[]],[[[321.3,95.0],[320.1,95.6],[319.6,95.2],[319.2,93.4],[320.8,91.6],[321.8,91.3],[323.3,92.2],[323.4,91.2],[325.7,90.7],[325.4,88.7],[325.9,87.3],[324.4,86.3],[323.0,86.2],[323.1,85.5],[322.2,86.0],[319.9,85.4],[319.1,83.4],[319.8,82.4],[321.0,82.3],[320.3,84.0],[321.7,84.4],[322.7,83.9],[323.2,82.0],[321.2,79.6],[319.8,79.7],[318.5,80.3],[317.2,81.8],[316.7,82.9],[316.8,84.9],[316.3,85.3],[315.5,84.8],[315.0,86.4],[314.1,86.7],[314.5,88.0],[314.1,91.0],[315.2,91.7],[315.7,92.9],[316.6,92.7],[316.7,94.9],[318.3,97.2],[319.4,97.7],[321.6,97.5],[323.0,95.7],[323.0,94.5],[322.2,93.2],[321.2,93.2],[320.2,94.1],[320.5,94.8]],[]],[[[289.0,82.6],[290.2,82.0],[290.7,82.4],[291.1,84.2],[289.5,86.0],[288.5,86.3],[287.0,85.4],[286.9,86.4],[284.7,86.9],[284.9,88.9],[284.5,90.3],[285.9,91.3],[287.4,91.4],[287.2,92.1],[288.2,91.6],[290.5,92.2],[291.3,94.2],[290.5,95.2],[289.4,95.3],[289.3,94.7],[290.1,94.2],[290.1,93.6],[288.7,93.2],[287.7,93.6],[287.1,95.6],[289.1,98.0],[290.6,97.9],[291.9,97.3],[293.2,95.8],[293.7,94.7],[293.5,92.6],[294.1,92.3],[294.8,92.7],[295.4,91.2],[296.3,90.9],[295.8,89.5],[296.3,86.5],[295.1,85.9],[294.6,84.7],[293.7,84.9],[293.6,82.6],[292.0,80.3],[290.9,79.8],[288.7,80.1],[287.3,81.9],[287.3,83.1],[288.1,84.4],[289.1,84.3],[290.1,83.5],[289.7,82.8]],[]],[[[289.4,13.8],[290.6,13.1],[291.1,13.5],[291.5,15.3],[289.9,17.1],[289.0,17.4],[287.5,16.6],[287.3,17.5],[285.1,18.1],[285.3,20.0],[284.9,21.4],[286.3,22.5],[287.8,22.5],[287.6,23.2],[288.6,22.8],[290.9,23.3],[291.7,25.3],[291.0,26.3],[289.8,26.4],[290.5,24.7],[289.1,24.3],[288.1,24.8],[287.6,26.8],[289.6,29.1],[291.0,29.0],[292.3,28.4],[293.6,26.9],[294.2,24.8],[293.9,23.7],[294.5,23.4],[295.2,23.9],[295.8,22.3],[296.7,22.0],[296.2,20.6],[296.7,17.6],[295.5,17.0],[295.1,15.8],[294.2,16.0],[294.0,13.8],[292.4,11.5],[291.3,11.0],[289.1,11.3],[287.7,13.0],[287.7,14.3],[288.5,15.6],[289.5,15.5],[290.5,14.6],[290.2,13.9]],[]],[[[321.7,26.1],[320.5,26.8],[320.0,26.3],[319.7,24.5],[321.2,22.7],[322.2,22.5],[323.7,23.3],[323.9,22.3],[326.1,21.8],[325.9,19.9],[326.3,18.5],[324.8,17.4],[323.4,17.4],[323.5,16.7],[322.6,17.1],[320.3,16.5],[319.5,14.5],[320.3,13.5],[321.4,13.5],[321.5,14.0],[320.7,14.5],[320.7,15.1],[322.1,15.5],[323.1,15.1],[323.7,13.1],[321.7,10.8],[320.2,10.8],[318.9,11.4],[317.6,12.9],[317.1,14.0],[317.3,16.1],[316.7,16.4],[316.0,15.9],[315.4,17.5],[314.5,17.8],[315.0,19.2],[314.5,22.2],[315.6,22.8],[316.1,24.0],[317.0,23.8],[317.1,26.0],[318.7,28.4],[319.8,28.9],[322.0,28.6],[323.4,26.8],[323.5,25.6],[322.6,24.3],[321.6,24.4],[320.7,25.2],[321.0,25.9]],[]],[[[-297.2,221.1],[-294.2,221.3],[-292.6,220.6],[-290.1,218.6],[-289.1,217.2],[-288.6,215.3],[-289.7,212.0],[-291.0,210.4],[-293.7,209.1],[-295.6,208.9],[-299.2,210.0],[-301.9,212.6],[-302.4,214.4],[-302.3,217.0],[-301.8,218.2],[-299.8,220.0]],[]],[[[26.0,274.5],[26.1,269.9],[22.1,272.5],[22.0,279.1],[17.7,279.1],[17.6,294.1],[21.5,294.1],[22.7,295.9],[24.1,296.4],[24.0,297.7],[27.1,297.8],[27.4,295.5],[28.6,292.6],[30.8,289.8],[33.6,287.8],[29.4,287.3],[27.3,286.0],[26.2,283.3],[26.8,280.2],[29.1,278.0],[31.1,277.9],[32.9,278.6],[34.1,280.8],[33.9,282.3],[33.4,283.1],[31.1,284.0],[29.9,283.3],[29.4,282.0],[29.9,280.7],[30.5,280.4],[31.7,280.5],[32.2,281.5],[31.7,282.1],[30.4,282.0],[31.0,282.7],[31.6,282.9],[32.6,282.3],[32.7,280.8],[31.0,279.4],[29.2,280.0],[28.2,282.5],[29.5,284.9],[32.5,285.5],[34.6,284.5],[35.2,283.8],[35.8,282.4],[36.0,280.1],[35.6,278.5],[34.2,276.1],[31.9,274.5],[29.5,273.9]],[]],[[[-63.1,294.0],[-61.9,295.8],[-60.6,296.3],[-60.6,297.6],[-57.5,297.7],[-57.2,295.4],[-56.0,292.5],[-53.8,289.7],[-51.1,287.7],[-54.0,287.6],[-55.9,286.9],[-57.3,285.9],[-58.4,283.2],[-58.2,281.1],[-57.3,279.3],[-55.5,277.9],[-53.5,277.8],[-51.2,279.1],[-50.6,280.7],[-50.7,282.2],[-52.7,283.8],[-54.7,283.2],[-55.2,281.9],[-54.7,280.6],[-53.4,280.2],[-52.5,280.9],[-52.5,281.7],[-52.9,282.0],[-54.2,281.9],[-53.1,282.8],[-52.0,282.2],[-51.9,281.4],[-52.8,279.6],[-54.5,279.4],[-55.4,279.9],[-56.4,281.6],[-56.2,283.4],[-55.1,284.7],[-53.2,285.4],[-52.1,285.4],[-50.0,284.4],[-48.8,282.3],[-48.6,280.0],[-49.5,277.4],[-51.4,275.2],[-55.1,273.8],[-57.7,274.2],[-60.6,276.0],[-62.0,279.6],[-67.0,279.6],[-67.0,294.0]],[]],[[[-28.6,274.5],[-33.0,274.0],[-36.2,275.6],[-38.1,278.3],[-38.7,280.9],[-38.1,283.0],[-37.0,284.6],[-36.2,285.2],[-34.0,285.5],[-31.5,284.0],[-31.0,281.5],[-32.4,279.7],[-34.0,279.7],[-35.3,281.1],[-35.0,282.4],[-33.8,282.9],[-33.3,282.6],[-33.2,282.1],[-34.3,282.4],[-34.7,282.0],[-34.7,280.9],[-33.7,280.3],[-32.5,280.7],[-32.0,282.6],[-32.7,283.6],[-34.0,284.1],[-35.8,283.5],[-36.8,281.5],[-35.8,278.8],[-32.9,277.8],[-31.0,278.4],[-29.7,279.6],[-28.7,282.7],[-29.8,285.5],[-31.3,286.9],[-33.3,287.6],[-36.0,287.4],[-31.9,291.5],[-30.3,295.2],[-29.8,297.6],[-26.9,297.6],[-27.1,296.4],[-25.2,295.5],[-24.2,293.9],[-20.3,294.0],[-20.3,279.1],[-24.7,279.2],[-24.6,272.3],[-28.6,270.2]],[]],[[[-53.6,315.9],[-52.7,316.3],[-52.7,317.4],[-54.4,317.8],[-55.5,316.4],[-54.7,314.7],[-52.6,314.2],[-51.5,314.7],[-50.7,316.0],[-51.0,318.7],[-52.4,319.9],[-55.5,320.3],[-58.1,317.8],[-58.5,314.7],[-56.9,312.0],[-54.1,310.7],[-51.4,310.9],[-55.4,306.8],[-57.1,303.0],[-57.4,300.5],[-60.5,300.4],[-60.5,301.9],[-62.2,302.6],[-63.1,304.3],[-67.0,304.1],[-67.2,318.3],[-62.1,318.3],[-61.3,321.3],[-59.8,323.1],[-56.6,324.4],[-54.4,324.3],[-50.4,322.0],[-49.3,320.0],[-48.7,317.4],[-49.7,314.3],[-51.1,313.1],[-53.4,312.8],[-55.9,314.2],[-56.4,316.7],[-55.6,318.1],[-54.1,318.7],[-52.4,317.8],[-52.0,317.2],[-52.4,315.8],[-53.5,315.4],[-54.2,316.1]],[]],[[[54.9,274.2],[51.6,274.1],[48.4,275.7],[46.5,278.4],[45.9,281.0],[46.5,283.1],[47.6,284.7],[48.4,285.3],[50.6,285.6],[53.1,284.1],[53.7,281.6],[52.3,279.9],[51.4,279.6],[50.1,280.1],[49.3,281.2],[50.1,282.9],[51.3,282.7],[51.5,282.2],[50.3,282.5],[49.9,282.1],[50.4,280.6],[51.7,280.6],[52.7,281.9],[51.9,283.7],[49.9,284.2],[48.8,283.6],[48.0,282.3],[48.3,279.7],[49.6,278.4],[51.7,277.9],[53.6,278.5],[54.9,279.8],[55.9,282.8],[54.8,285.6],[53.4,287.0],[51.4,287.7],[48.6,287.5],[52.7,291.6],[54.3,295.4],[54.8,297.7],[57.7,297.7],[57.5,296.5],[59.4,295.6],[60.4,294.1],[64.3,294.1],[64.2,279.9],[59.3,280.0],[57.5,275.8]],[]],[[[31.0,316.0],[32.0,316.4],[31.9,317.5],[30.2,317.9],[29.2,316.5],[29.5,315.3],[30.6,314.5],[32.5,314.5],[33.9,316.1],[33.6,318.8],[32.3,320.0],[29.1,320.4],[26.5,317.9],[26.1,314.8],[27.8,312.1],[30.5,310.8],[33.2,311.0],[29.2,306.9],[27.5,303.1],[27.2,300.6],[24.2,300.5],[24.2,302.0],[22.4,302.7],[21.5,304.4],[17.6,304.2],[17.4,318.4],[22.5,318.4],[23.3,321.4],[24.8,323.2],[28.0,324.5],[30.3,324.4],[34.2,322.1],[35.3,320.1],[36.0,317.5],[34.9,314.4],[33.5,313.2],[31.3,312.9],[28.8,314.3],[28.2,316.8],[29.0,318.2],[30.5,318.8],[32.3,318.0],[32.6,317.3],[32.2,315.9],[31.1,315.5],[30.4,316.3]],[]],[[[-24.0,298.6],[-23.8,300.1],[-22.5,300.9],[-21.0,300.6],[-20.3,299.2],[-20.8,297.7],[-21.5,297.3],[-23.0,297.4]],[]],[[[60.6,298.7],[60.8,300.2],[61.4,300.8],[62.9,301.0],[64.1,300.1],[64.2,298.5],[63.2,297.4],[61.6,297.5]],[]],[[[17.5,298.6],[17.7,300.2],[18.3,300.7],[19.8,301.0],[21.0,300.0],[21.1,298.5],[20.0,297.4],[18.5,297.4]],[]],[[[-67.1,298.5],[-66.9,300.0],[-65.6,300.9],[-64.1,300.5],[-63.4,299.1],[-63.9,297.7],[-64.6,297.3],[-66.1,297.3]],[]],[[[-45.5,276.8],[-44.2,278.8],[-42.9,278.7],[-41.8,276.9],[-40.5,277.1],[-39.6,275.1],[-37.4,273.0],[-33.9,271.4],[-31.4,270.9],[-31.4,270.0],[-32.1,270.0],[-32.6,269.2],[-31.9,268.5],[-32.3,267.3],[-36.5,269.6],[-38.5,271.7],[-40.5,275.1],[-40.9,274.9],[-38.7,270.9],[-35.4,267.6],[-33.0,266.0],[-33.5,265.0],[-34.1,265.2],[-34.8,264.8],[-34.5,263.7],[-35.4,263.0],[-39.6,269.0],[-41.6,274.8],[-42.1,274.7],[-39.5,267.2],[-36.5,261.9],[-37.4,261.4],[-38.5,261.9],[-38.8,260.6],[-39.9,260.4],[-41.3,264.7],[-42.8,274.8],[-43.3,274.8],[-42.8,267.7],[-41.4,259.9],[-42.8,259.8],[-42.9,260.5],[-43.8,260.7],[-44.4,259.8],[-45.6,260.0],[-44.4,265.8],[-44.1,274.8],[-44.6,274.9],[-44.8,269.5],[-47.1,260.1],[-48.3,260.6],[-48.5,261.8],[-49.6,261.4],[-50.5,261.9],[-47.3,268.0],[-45.1,275.0],[-45.6,275.1],[-46.6,271.5],[-48.9,266.8],[-52.0,262.9],[-52.7,263.6],[-52.4,264.9],[-53.7,265.1],[-54.3,265.8],[-51.6,267.6],[-49.4,269.7],[-47.7,272.0],[-46.2,275.3],[-46.7,275.5],[-48.8,271.7],[-50.6,269.8],[-55.0,267.4],[-55.4,268.3],[-54.8,268.7],[-54.7,269.6],[-55.7,270.1],[-55.8,271.0],[-53.4,271.0],[-51.3,271.9],[-47.8,274.9],[-46.6,277.1]],[]],[[[39.2,276.9],[40.4,278.9],[41.7,278.8],[42.9,277.1],[44.1,277.2],[45.0,275.2],[47.2,273.1],[50.7,271.5],[53.3,271.0],[53.2,270.1],[52.5,270.1],[52.0,269.3],[52.8,268.6],[52.3,267.4],[48.1,269.7],[46.1,271.8],[44.1,275.2],[43.7,275.0],[45.9,271.0],[49.2,267.7],[51.6,266.1],[51.2,265.1],[50.5,265.3],[49.8,264.9],[50.1,263.9],[49.2,263.1],[45.0,269.1],[43.0,274.9],[42.6,274.8],[45.1,267.4],[48.1,262.0],[47.2,261.5],[46.1,262.0],[45.8,260.7],[44.7,260.5],[43.3,264.8],[41.9,274.9],[41.3,274.9],[41.8,267.8],[43.2,260.0],[41.8,259.9],[41.3,260.8],[40.8,260.8],[40.2,259.9],[39.1,260.1],[40.2,265.9],[40.5,274.9],[40.0,275.0],[39.8,269.7],[37.5,260.2],[36.3,260.7],[36.1,261.9],[35.0,261.5],[34.1,262.0],[37.3,268.2],[39.5,275.1],[39.1,275.3],[36.5,268.3],[32.7,263.0],[31.9,263.7],[32.3,265.0],[30.9,265.2],[30.4,265.9],[33.0,267.7],[35.2,269.8],[36.9,272.1],[38.4,275.4],[37.9,275.6],[35.8,271.8],[34.0,269.9],[29.6,267.5],[29.2,268.4],[29.8,268.8],[29.9,269.7],[28.9,270.2],[28.8,271.1],[31.2,271.2],[33.4,272.0],[36.8,275.0],[38.0,277.2]],[]],[[[42.6,321.5],[41.4,319.6],[40.1,319.6],[38.9,321.4],[37.7,321.3],[36.8,323.3],[34.6,325.4],[31.1,327.0],[28.6,327.4],[28.6,328.4],[29.3,328.4],[29.8,329.2],[29.1,329.9],[29.5,331.1],[33.7,328.7],[35.7,326.7],[37.7,323.3],[38.1,323.4],[35.9,327.4],[32.6,330.7],[30.2,332.3],[30.7,333.4],[31.3,333.1],[32.0,333.6],[31.7,334.6],[32.6,335.3],[36.8,329.4],[38.8,323.5],[39.2,323.6],[36.7,331.1],[33.7,336.4],[34.6,337.0],[35.8,336.5],[36.0,337.7],[37.1,338.0],[38.5,333.6],[40.0,323.5],[40.5,323.5],[40.0,330.7],[38.7,338.4],[40.0,338.5],[40.1,337.8],[41.0,337.7],[41.6,338.6],[42.8,338.3],[41.6,332.5],[41.3,323.5],[41.8,323.4],[42.0,328.8],[44.4,338.2],[45.5,337.7],[45.7,336.5],[46.9,336.9],[47.8,336.4],[44.5,330.3],[42.3,323.4],[42.7,323.2],[45.3,330.2],[49.2,335.4],[49.9,334.7],[49.6,333.4],[50.9,333.2],[51.5,332.5],[48.8,330.8],[46.6,328.6],[44.2,325.1],[43.4,323.0],[43.9,322.8],[46.0,326.6],[48.7,329.2],[52.2,330.9],[52.6,330.0],[52.0,329.6],[51.9,328.7],[52.9,328.2],[53.0,327.3],[50.6,327.3],[48.4,326.4],[45.0,323.4],[43.8,321.3]],[]],[[[-42.0,321.4],[-43.2,319.4],[-44.5,319.5],[-45.7,321.3],[-46.9,321.2],[-47.8,323.2],[-50.0,325.3],[-53.5,326.9],[-56.1,327.3],[-56.0,328.3],[-55.3,328.3],[-54.8,329.1],[-55.6,329.8],[-55.1,331.0],[-50.9,328.6],[-48.9,326.6],[-46.9,323.2],[-46.5,323.3],[-48.7,327.3],[-52.0,330.6],[-54.4,332.2],[-53.9,333.3],[-53.3,333.0],[-52.6,333.5],[-52.9,334.5],[-52.0,335.2],[-47.8,329.3],[-45.8,323.4],[-45.4,323.5],[-47.9,331.0],[-50.9,336.3],[-50.0,336.9],[-48.9,336.4],[-48.6,337.6],[-47.5,337.9],[-46.1,333.5],[-44.7,323.4],[-44.1,323.4],[-44.6,330.5],[-46.0,338.3],[-44.6,338.4],[-44.1,337.6],[-43.6,337.6],[-43.0,338.5],[-41.8,338.2],[-43.0,332.4],[-43.3,323.4],[-42.8,323.3],[-42.6,328.7],[-40.3,338.1],[-39.1,337.6],[-38.9,336.4],[-37.7,336.8],[-36.8,336.3],[-40.1,330.2],[-42.3,323.2],[-41.9,323.1],[-40.8,326.7],[-38.5,331.4],[-35.4,335.3],[-34.7,334.6],[-35.0,333.3],[-33.7,333.1],[-33.1,332.4],[-35.8,330.7],[-38.0,328.5],[-40.4,325.0],[-41.3,322.9],[-40.7,322.7],[-38.6,326.5],[-35.9,329.0],[-32.4,330.8],[-32.0,329.9],[-32.6,329.5],[-32.7,328.6],[-31.7,328.1],[-31.6,327.2],[-34.0,327.2],[-36.2,326.3],[-39.6,323.3],[-40.8,321.2]],[]],[[[-42.4,281.5],[-45.9,281.2],[-47.6,285.9],[-44.4,285.1],[-39.9,285.7],[-40.7,284.3],[-41.5,281.2]],[]],[[[42.2,281.6],[38.8,281.3],[37.1,286.0],[40.2,285.3],[44.8,285.9],[43.9,284.4],[43.1,281.3]],[]],[[[44.8,312.7],[40.9,313.5],[37.2,312.8],[38.8,317.2],[40.6,316.6],[43.0,317.1],[43.2,315.3]],[]],[[[-39.9,312.6],[-43.7,313.4],[-47.4,312.7],[-45.8,317.1],[-44.1,316.5],[-41.6,317.0],[-41.4,315.2]],[]],[[[61.6,321.4],[59.2,325.1],[56.0,327.0],[55.6,330.1],[53.7,334.4],[51.8,336.9],[49.5,338.4],[60.3,338.5],[60.4,335.6],[64.0,335.6],[64.3,321.4]],[]],[[[17.5,321.2],[17.4,335.6],[21.2,335.5],[21.3,338.4],[32.1,338.3],[30.1,336.9],[27.5,333.7],[26.0,329.8],[25.7,326.9],[22.2,324.7],[20.3,321.2]],[]],[[[-23.0,321.3],[-25.4,325.0],[-28.6,326.9],[-29.0,330.0],[-30.9,334.3],[-32.9,336.8],[-35.1,338.3],[-24.3,338.4],[-24.2,335.5],[-20.6,335.5],[-20.3,321.3]],[]],[[[-67.2,321.1],[-67.2,335.5],[-63.4,335.4],[-63.4,338.3],[-52.5,338.2],[-54.5,336.8],[-57.2,333.6],[-58.6,329.7],[-58.9,326.8],[-62.5,324.6],[-64.4,321.1]],[]],[[[-63.6,275.9],[-61.0,272.5],[-58.6,271.3],[-57.5,266.4],[-55.2,262.3],[-51.4,259.1],[-48.5,257.7],[-53.0,258.0],[-56.7,259.8],[-59.8,262.4],[-61.8,265.4],[-63.0,268.4]],[]],[[[60.8,275.9],[60.9,270.3],[59.6,266.6],[58.2,263.9],[55.7,261.1],[53.2,259.4],[49.7,258.1],[45.6,258.0],[49.4,259.7],[52.8,262.6],[55.1,267.3],[55.9,271.5],[58.3,272.5]],[]],[[[61.4,351.6],[61.4,349.7],[19.6,349.8],[19.6,351.6]],[]],[[[-22.7,351.4],[-22.7,349.6],[-64.5,349.4],[-64.4,351.1]],[]],[[[54.9,300.6],[53.8,305.0],[52.2,307.7],[49.0,310.6],[51.9,310.6],[53.7,311.7],[55.1,313.1],[55.7,315.4],[54.9,318.6],[54.0,319.7],[52.1,320.5],[49.8,320.3],[48.1,319.0],[47.6,317.0],[48.5,315.2],[50.0,314.3],[52.0,314.8],[52.5,316.1],[52.0,317.7],[50.5,318.2],[49.6,316.8],[50.3,316.2],[51.6,316.5],[50.3,315.6],[49.4,315.9],[48.9,316.6],[49.4,318.2],[51.7,318.9],[53.2,317.8],[53.6,315.7],[53.2,314.5],[50.8,312.9],[48.5,313.0],[47.5,313.5],[45.9,317.0],[45.8,318.9],[47.0,321.6],[48.9,323.5],[51.6,324.5],[54.6,324.4],[56.6,323.2],[58.3,321.3],[59.1,318.5],[64.2,318.4],[64.2,304.3],[60.4,304.3],[59.9,303.3],[57.7,302.0],[57.8,300.7]],[]],[[[-29.7,300.5],[-30.8,304.9],[-32.4,307.6],[-35.6,310.5],[-32.8,310.5],[-30.9,311.6],[-29.5,313.0],[-28.9,315.3],[-29.7,318.5],[-30.6,319.5],[-32.5,320.4],[-34.8,320.2],[-36.5,318.9],[-37.1,316.9],[-36.2,315.1],[-34.7,314.2],[-32.6,314.7],[-32.1,316.0],[-32.6,317.6],[-34.1,318.0],[-35.0,316.7],[-34.3,316.1],[-33.1,316.4],[-34.3,315.5],[-35.2,315.8],[-35.7,316.5],[-35.2,318.1],[-32.9,318.7],[-31.5,317.7],[-31.0,315.5],[-31.4,314.4],[-33.8,312.8],[-36.1,312.9],[-37.1,313.4],[-38.8,316.9],[-38.8,318.8],[-37.6,321.5],[-35.7,323.4],[-33.0,324.4],[-30.0,324.3],[-28.0,323.1],[-26.3,321.2],[-25.5,318.4],[-20.4,318.3],[-20.4,304.2],[-24.2,304.2],[-24.7,303.2],[-26.9,301.9],[-26.8,300.5]],[]],[[[-51.1,233.2],[-51.1,213.7],[-35.0,194.5],[-23.7,194.2],[-23.6,183.6],[-25.3,183.6],[-25.1,193.2],[-35.6,193.3],[-92.1,260.4],[-92.6,335.3],[-91.1,335.3],[-90.8,260.5],[-87.1,260.4],[-87.1,256.8],[-67.5,233.3]],[]],[[[20.5,194.4],[32.2,194.4],[47.9,213.1],[48.0,233.1],[65.3,233.3],[85.5,256.9],[85.4,260.8],[89.0,260.8],[88.4,336.3],[90.1,336.3],[90.5,260.9],[32.7,193.1],[22.2,193.2],[22.3,182.8],[20.4,182.9]],[]],[[[187.1,-22.8],[187.1,-24.2],[94.3,-24.4],[94.3,-23.1]],[]],[[[93.9,-25.3],[187.4,-25.0],[187.4,-26.4],[93.9,-26.6]],[]],[[[-83.9,-27.1],[-84.0,31.8],[-86.8,32.0],[-88.2,32.7],[-89.6,35.4],[-89.8,39.2],[-88.8,39.1],[-88.7,35.1],[-88.1,33.8],[-85.5,32.6],[-83.0,32.8],[-83.0,-27.1]],[]],[[[-176.1,11.6],[-173.5,14.9],[-169.9,16.8],[-167.2,17.2],[-163.2,16.5],[-159.8,14.2],[-158.2,12.0],[-157.0,8.0],[-157.5,4.0],[-158.7,4.4],[-158.4,8.8],[-159.6,11.9],[-161.0,13.6],[-163.9,15.3],[-168.3,15.7],[-172.3,13.9],[-173.9,12.3],[-175.0,10.1],[-175.5,7.7],[-175.3,5.2],[-176.8,4.7],[-177.1,8.1]],[]],[[[-175.3,5.2],[-174.4,2.9],[-172.9,0.9],[-169.7,-1.0],[-167.3,-1.5],[-164.8,-1.2],[-162.5,-0.3],[-160.5,1.3],[-158.7,4.4],[-157.5,4.0],[-158.7,1.5],[-161.1,-1.0],[-164.2,-2.5],[-167.6,-2.9],[-172.0,-1.6],[-174.7,0.6],[-176.8,4.7]],[]],[[[-176.5,101.3],[-174.0,104.5],[-171.7,106.0],[-167.7,106.9],[-163.6,106.1],[-160.2,103.8],[-158.0,100.4],[-157.4,97.7],[-157.9,93.6],[-159.1,94.0],[-158.7,97.3],[-160.1,101.5],[-162.4,103.9],[-164.3,104.9],[-168.7,105.4],[-172.8,103.6],[-174.3,102.0],[-175.5,99.8],[-176.0,97.3],[-175.8,94.8],[-177.3,94.3],[-177.5,97.7]],[]],[[[-175.8,94.8],[-174.9,92.5],[-172.4,89.8],[-170.1,88.6],[-167.7,88.2],[-165.2,88.4],[-162.9,89.4],[-161.0,90.9],[-159.1,94.0],[-157.9,93.6],[-159.1,91.1],[-161.5,88.6],[-164.6,87.1],[-168.1,86.7],[-172.5,88.0],[-175.2,90.2],[-177.3,94.3]],[]],[[[-206.6,54.3],[-206.8,50.4],[-205.3,46.3],[-202.4,42.9],[-198.5,41.0],[-194.6,40.6],[-190.8,41.6],[-187.6,43.8],[-185.9,45.8],[-184.8,48.2],[-183.1,47.7],[-185.4,43.6],[-188.7,40.8],[-191.3,39.6],[-194.1,39.0],[-198.4,39.3],[-201.1,40.2],[-203.6,41.8],[-205.6,43.8],[-207.2,46.2],[-208.4,50.3],[-208.4,53.2],[-208.2,54.6]],[]],[[[-208.2,54.6],[-206.7,58.6],[-205.0,60.9],[-201.6,63.5],[-197.5,64.9],[-194.7,65.0],[-191.8,64.5],[-188.0,62.7],[-185.8,60.8],[-184.1,58.5],[-182.6,54.5],[-182.4,51.6],[-182.8,48.7],[-183.1,47.7],[-184.8,48.2],[-184.2,50.8],[-184.2,53.4],[-186.0,58.2],[-188.7,61.1],[-192.2,62.8],[-196.1,63.3],[-200.3,62.3],[-202.3,61.1],[-204.6,58.8],[-206.6,54.3]],[]],[[[-159.4,-15.1],[-157.4,-15.1],[-157.5,-12.6],[-153.7,-8.3],[-151.0,-9.9],[-149.6,-7.7],[-117.7,-23.3],[-159.3,-23.3]],[]],[[[325.6,600.1],[328.6,600.0],[331.4,599.1],[333.8,597.3],[335.4,594.8],[336.3,592.0],[336.2,589.0],[335.1,586.2],[333.2,583.9],[330.7,582.3],[328.0,581.6],[325.1,581.7],[322.4,582.7],[320.2,584.5],[318.6,586.9],[317.8,589.6],[317.9,592.5],[318.8,595.2],[320.5,597.5],[322.8,599.1]],[]],[[[251.6,600.2],[254.6,600.2],[257.4,599.2],[259.8,597.4],[261.4,594.9],[262.3,592.1],[262.2,589.1],[261.1,586.3],[259.2,584.0],[256.7,582.4],[253.9,581.7],[251.1,581.8],[248.4,582.8],[246.2,584.6],[244.6,587.0],[243.8,589.7],[243.8,592.6],[244.7,595.3],[246.4,597.6],[248.7,599.2]],[]],[[[-403.7,558.6],[-405.1,807.8],[-394.5,807.7],[-393.8,558.6]],[]],[[[74.1,947.8],[73.4,942.4],[71.0,937.3],[67.0,931.2],[61.7,924.1],[49.3,912.7],[37.6,905.1],[30.4,901.8],[20.3,898.8],[4.6,896.8],[-12.1,898.0],[-27.0,900.4],[-39.8,906.2],[-48.3,911.4],[-53.1,915.0],[-62.5,923.5],[-71.6,934.4],[-73.8,938.4],[-75.3,942.5],[-76.7,948.7],[-66.7,948.8],[-66.4,949.9],[-60.8,949.8],[-56.6,942.7],[-49.6,933.7],[-44.9,929.3],[-33.3,921.3],[-33.2,913.4],[-4.6,913.0],[-4.6,912.2],[2.1,912.1],[2.1,912.9],[30.8,913.1],[30.8,921.0],[43.6,930.3],[47.9,934.5],[53.5,941.7],[57.5,948.8],[64.2,948.9],[64.5,947.9]],[]],[[[284.7,598.3],[276.5,601.5],[269.1,607.2],[264.0,612.9],[261.2,619.9],[260.0,626.4],[259.6,714.0],[262.7,723.9],[267.6,731.2],[273.0,735.8],[279.1,739.2],[284.5,740.7],[290.7,741.5],[298.0,740.7],[304.2,738.4],[310.8,734.7],[316.3,729.5],[320.2,723.0],[322.4,716.2],[323.5,628.7],[323.3,623.7],[321.9,618.9],[318.2,612.0],[313.6,606.1],[307.2,601.6],[299.1,598.5],[291.8,597.3]],[]],[[[-137.3,1060.0],[-104.2,1060.0],[-85.3,1047.0],[-84.1,1045.0],[-84.4,1043.4],[-92.5,1031.1],[-93.9,1030.7],[-95.9,1031.3]],[]],[[[-107.5,992.2],[-107.8,987.8],[-109.4,985.6],[-112.4,984.5],[-150.0,984.7],[-150.0,992.5]],[]],[[[-124.8,976.5],[-123.4,975.3],[-123.1,973.9],[-123.2,967.8],[-150.0,968.1],[-150.0,976.8]],[]],[[[-412.6,69.3],[-408.4,72.3],[-403.6,74.3],[-398.4,75.2],[-393.2,74.9],[-388.2,73.5],[-383.6,71.0],[-379.7,67.5],[-376.7,63.2],[-374.7,58.4],[-373.8,53.3],[-374.1,48.1],[-375.6,43.0],[-378.1,38.5],[-381.5,34.6],[-385.8,31.6],[-390.6,29.6],[-395.7,28.7],[-401.0,29.0],[-406.0,30.4],[-410.5,32.9],[-414.4,36.4],[-417.5,40.6],[-419.5,45.5],[-420.3,50.6],[-420.1,55.8],[-418.6,60.8],[-416.1,65.4]],[[[-416.4,59.5],[-417.6,55.1],[-417.9,50.6],[-417.1,46.1],[-415.4,42.0],[-412.7,38.3],[-409.4,35.3],[-405.4,33.1],[-401.0,31.8],[-396.5,31.6],[-392.0,32.3],[-387.9,34.1],[-384.2,36.7],[-381.2,40.1],[-379.0,44.1],[-377.7,48.4],[-377.5,52.9],[-378.2,57.4],[-380.0,61.6],[-382.6,65.3],[-386.0,68.3],[-390.0,70.5],[-394.3,71.7],[-398.8,72.0],[-403.3,71.2],[-407.5,69.5],[-411.2,66.8],[-414.2,63.5]]]],[[[-427.1,140.3],[-427.0,135.5],[-420.6,135.4],[-420.3,84.3],[-426.1,84.3],[-427.6,80.6],[-430.0,78.8],[-430.0,90.6],[-426.5,90.7],[-426.7,129.0],[-430.0,129.1],[-430.0,140.3]],[]],[[[-430.0,24.0],[-427.3,21.4],[-426.2,18.5],[-419.9,18.3],[-419.6,-31.0],[-425.2,-30.9],[-425.3,-35.7],[-430.0,-35.6],[-430.0,-23.7],[-426.2,-23.8],[-426.3,11.7],[-430.0,11.7]],[]],[[[11.5,154.2],[13.0,158.9],[14.3,160.9],[16.8,163.1],[16.8,167.1],[41.6,167.2],[41.7,163.4],[44.4,160.9],[45.6,159.3],[46.5,157.3],[46.8,154.4],[50.0,154.4],[50.0,92.7],[47.1,92.7],[44.8,87.1],[41.7,83.8],[41.8,79.9],[16.7,79.8],[16.8,83.6],[14.6,85.4],[12.5,88.6],[11.5,92.9],[8.5,92.9],[8.7,154.3]],[[[17.8,166.3],[17.8,162.8],[16.2,161.7],[13.7,158.6],[12.3,153.3],[9.6,153.4],[9.3,93.9],[12.4,93.8],[12.5,91.6],[13.3,89.2],[16.0,85.4],[17.4,84.4],[17.5,80.9],[40.8,80.9],[40.6,84.5],[43.1,86.5],[44.2,88.1],[46.0,93.7],[48.9,93.8],[49.1,153.4],[46.0,153.6],[45.9,155.7],[44.4,159.5],[42.9,161.4],[40.9,162.9],[41.0,166.1]]]],[[[-50.9,154.4],[-49.7,158.6],[-47.3,161.9],[-45.6,163.0],[-45.7,167.1],[-20.4,166.9],[-20.5,163.3],[-18.5,161.7],[-16.9,159.5],[-15.3,154.5],[-12.3,154.4],[-12.2,92.1],[-15.3,92.1],[-16.8,87.0],[-17.8,85.4],[-20.2,83.3],[-20.1,79.2],[-45.5,78.9],[-45.4,82.9],[-49.1,86.3],[-50.8,90.1],[-51.0,91.9],[-53.5,91.9],[-53.7,154.3]],[[[-44.1,162.5],[-47.8,158.9],[-48.9,156.1],[-49.4,153.2],[-52.2,153.3],[-52.1,93.2],[-49.3,93.1],[-49.2,90.7],[-47.5,86.9],[-45.9,84.9],[-44.0,83.5],[-43.8,80.0],[-21.3,80.1],[-21.5,83.6],[-18.8,85.4],[-17.6,87.2],[-16.6,89.1],[-16.1,93.4],[-13.3,93.3],[-12.9,153.0],[-16.0,153.1],[-16.2,155.6],[-17.0,158.0],[-18.5,160.1],[-21.1,162.3],[-21.2,165.9],[-44.1,165.9]]]],[[[-349.4,111.5],[-349.2,119.3],[-343.5,124.7],[-335.7,124.5],[-330.4,118.8],[-330.6,111.0],[-336.3,105.7],[-344.0,105.9]],[[[-336.5,106.4],[-331.3,111.3],[-331.1,118.5],[-336.0,123.8],[-343.2,124.0],[-348.5,119.0],[-348.7,111.8],[-343.7,106.6]]]],[[[310.5,16.1],[307.5,14.8],[303.5,14.9],[300.5,16.4],[300.7,17.3],[298.6,18.0],[297.8,19.4],[298.1,21.1],[299.4,22.3],[300.8,22.4],[300.7,23.5],[303.2,24.8],[307.9,24.7],[310.4,23.7],[310.4,22.6],[312.2,22.0],[313.2,20.4],[312.9,18.5],[312.3,17.8],[310.5,17.1]],[[[306.4,19.3],[306.2,20.7],[305.3,20.9],[304.7,20.5],[304.9,19.2],[305.5,18.9]]]],[[[310.1,85.0],[307.3,83.9],[302.9,83.9],[300.1,85.3],[300.3,86.2],[298.2,86.9],[297.4,88.3],[297.7,90.0],[299.0,91.1],[300.4,91.3],[300.3,92.4],[302.8,93.7],[307.5,93.6],[310.0,92.6],[310.0,91.5],[311.8,90.8],[312.7,89.2],[312.5,87.4],[311.9,86.6],[310.1,85.9]],[[[305.9,88.2],[305.8,89.6],[304.9,89.8],[304.3,89.4],[304.5,88.1],[305.1,87.8]]]],[[[283.4,39.7],[280.1,37.4],[276.4,35.9],[272.5,35.2],[268.5,35.3],[264.6,36.3],[261.0,38.2],[257.9,40.7],[255.5,43.9],[253.7,47.5],[252.8,51.4],[252.7,55.4],[253.5,59.3],[255.2,63.0],[257.5,66.2],[260.5,68.9],[264.1,70.8],[267.9,71.9],[271.9,72.2],[275.9,71.6],[279.6,70.2],[283.0,68.0],[285.8,65.1],[287.9,61.7],[289.2,58.0],[289.7,54.0],[289.4,50.0],[288.2,46.2],[286.1,42.7]],[[[287.0,46.7],[288.1,50.3],[288.5,54.0],[288.0,57.7],[286.8,61.2],[284.8,64.4],[282.2,67.1],[279.1,69.1],[275.6,70.5],[271.9,71.0],[268.2,70.7],[264.6,69.7],[261.3,67.9],[258.5,65.4],[256.3,62.4],[254.8,59.0],[254.0,55.3],[254.1,51.6],[254.9,48.0],[256.5,44.6],[258.9,41.7],[261.7,39.3],[265.1,37.6],[268.7,36.7],[272.4,36.5],[276.1,37.2],[279.5,38.6],[282.6,40.7],[285.1,43.5]]]],[[[425.0,-15.9],[424.4,132.1],[430.0,131.5],[430.0,-19.3]],[]],[[[-83.3,140.3],[-83.2,71.8],[-85.4,71.8],[-87.5,71.2],[-88.5,69.8],[-88.8,65.2],[-89.7,65.4],[-89.3,70.1],[-87.2,72.3],[-84.0,72.7],[-84.1,138.9],[-190.7,139.0],[-190.8,140.4]],[]],[[[-182.0,158.0],[-83.3,158.0],[-83.2,149.0],[-182.0,148.9]],[]],[[[-302.7,696.3],[-295.1,694.7],[-289.7,688.4],[-286.0,688.0],[-283.6,686.6],[-282.6,685.4],[-281.2,682.4],[-281.5,678.9],[-276.9,673.5],[-276.3,666.0],[-293.8,650.7],[-301.8,652.2],[-307.1,658.3],[-309.8,658.3],[-312.2,659.4],[-313.9,661.2],[-314.8,663.2],[-314.6,667.1],[-320.0,673.4],[-320.2,681.0]],[[[-315.7,679.1],[-315.4,675.3],[-299.0,656.1],[-295.3,655.4],[-281.0,667.7],[-281.1,671.4],[-297.4,690.6],[-301.3,691.4]]]],[[[-304.2,702.6],[-292.2,700.1],[-287.1,694.2],[-284.0,693.2],[-281.2,691.5],[-278.4,688.6],[-277.3,686.7],[-276.4,683.8],[-276.2,681.5],[-271.4,675.9],[-270.4,663.5],[-292.5,644.4],[-304.9,647.1],[-309.5,652.6],[-313.1,653.7],[-315.8,655.4],[-319.4,659.6],[-320.6,662.9],[-320.9,665.8],[-325.7,671.4],[-326.4,683.5]],[[[-324.1,672.1],[-319.0,666.1],[-318.5,661.4],[-317.3,659.1],[-315.5,657.0],[-312.4,655.0],[-308.7,654.1],[-303.7,648.3],[-293.1,646.1],[-272.3,663.8],[-272.7,674.8],[-277.8,680.7],[-278.4,685.6],[-280.8,689.4],[-283.2,691.2],[-288.0,692.5],[-293.1,698.6],[-303.9,700.7],[-324.6,683.0]]]],[[[344.4,552.9],[344.4,537.0],[335.7,522.3],[333.5,522.3],[330.8,512.2],[328.4,507.3],[324.6,501.4],[317.3,494.3],[313.3,491.9],[308.1,489.1],[301.2,486.7],[294.6,485.4],[287.6,485.4],[280.5,486.8],[273.9,489.0],[267.4,492.7],[261.8,497.3],[257.1,502.9],[253.6,508.7],[251.1,514.9],[249.8,521.7],[247.1,521.8],[237.8,535.7],[237.7,553.1]],[[[256.1,522.2],[257.4,515.8],[259.8,510.2],[263.5,504.9],[268.4,499.8],[274.0,496.3],[280.4,493.5],[285.4,492.0],[290.4,491.6],[297.5,492.5],[303.0,493.9],[307.5,495.6],[312.4,499.1],[316.9,502.9],[320.7,508.1],[323.9,514.2],[325.5,519.9],[326.2,527.2],[331.8,527.2],[338.9,537.5],[338.6,550.7],[242.7,550.2],[243.0,536.9],[249.9,527.0],[255.7,527.1]]]],[[[87.0,1031.9],[79.4,1046.0],[80.3,1049.2],[82.4,1052.3],[93.2,1060.0],[126.6,1060.0]],[]],[[[-130.0,707.9],[-128.4,704.7],[-127.7,701.2],[-127.9,697.7],[-129.2,694.4],[-131.2,691.5],[-134.0,689.3],[-137.3,687.9],[-140.8,687.4],[-144.3,687.9],[-147.6,689.4],[-150.3,691.6],[-152.3,694.5],[-153.5,697.9],[-153.7,701.4],[-152.9,704.9],[-151.3,708.0],[-148.8,710.6],[-145.8,712.4],[-142.4,713.4],[-138.8,713.4],[-135.4,712.4],[-132.4,710.5]],[[[-136.1,711.3],[-139.2,712.2],[-142.4,712.3],[-145.5,711.4],[-148.2,709.8],[-150.4,707.5],[-151.9,704.6],[-152.6,701.5],[-152.4,698.3],[-151.4,695.3],[-149.5,692.6],[-147.1,690.6],[-144.1,689.3],[-141.0,688.8],[-137.8,689.2],[-134.8,690.5],[-132.3,692.5],[-130.5,695.1],[-129.4,698.1],[-129.1,701.3],[-129.8,704.4],[-131.2,707.3],[-133.4,709.7]]]],[[[-134.6,683.0],[-135.7,682.4],[-135.7,681.6],[-148.8,682.5],[-148.9,683.7],[-149.5,684.1],[-150.6,683.5],[-159.1,693.5],[-158.7,694.5],[-159.7,695.4],[-158.9,708.2],[-157.8,708.7],[-158.1,710.1],[-148.1,718.6],[-146.8,718.1],[-146.3,719.3],[-133.0,718.5],[-133.2,717.7],[-132.4,716.8],[-131.8,716.9],[-131.2,717.8],[-122.6,707.6],[-123.2,707.1],[-123.0,705.9],[-121.7,705.8],[-122.6,692.4],[-123.8,692.7],[-124.4,691.6],[-123.5,690.7],[-133.7,682.0]],[[[-145.3,717.8],[-147.6,717.1],[-156.2,709.5],[-156.4,708.2],[-157.2,707.4],[-158.1,696.2],[-157.4,695.4],[-157.3,693.8],[-150.0,685.2],[-148.7,685.1],[-147.8,684.1],[-136.5,683.1],[-135.4,684.0],[-134.0,684.0],[-125.5,691.1],[-125.4,692.4],[-124.3,693.6],[-123.5,704.9],[-124.5,706.0],[-124.5,707.3],[-131.7,715.9],[-133.3,716.1],[-133.9,717.0]]]],[[[66.0,1044.2],[75.2,1024.1],[79.7,1009.8],[58.2,1010.6],[57.2,1008.1],[52.5,1016.7],[45.6,1024.7],[38.2,1031.1],[30.0,1036.1],[30.0,1060.0],[56.7,1060.0]],[]],[[[-31.9,1036.4],[-40.4,1031.3],[-48.0,1024.5],[-54.1,1016.9],[-58.8,1008.5],[-59.0,1011.0],[-81.8,1011.8],[-57.5,1060.0],[-31.9,1060.0]],[]],[[[84.1,786.4],[80.8,814.2],[86.4,938.1],[102.2,938.2],[99.3,814.0],[430.0,813.5],[430.0,786.5]],[]],[[[72.2,813.9],[52.1,813.4],[48.3,815.3],[43.9,816.4],[44.0,824.8],[28.1,825.1],[24.7,829.1],[20.6,832.5],[16.5,834.7],[7.0,837.7],[-1.7,838.8],[-7.2,838.6],[-12.3,837.7],[-20.1,835.1],[-26.8,831.3],[-29.4,828.9],[-31.8,825.5],[-47.6,825.6],[-47.6,816.4],[-49.9,816.3],[-55.4,814.1],[-77.7,813.6],[-76.3,925.1],[-74.4,925.9],[-70.2,920.1],[-65.6,915.5],[-55.8,907.1],[-44.1,899.4],[-38.3,896.2],[-32.9,894.0],[-21.2,890.8],[-11.6,889.2],[4.4,888.5],[11.5,889.0],[26.3,892.1],[34.1,894.8],[41.0,898.2],[53.9,906.4],[60.1,912.0],[75.6,927.3]],[]]],"forest":[[[[-371.0,-58.2],[-374.9,-58.7],[-380.5,-52.5],[-380.2,-43.0],[-336.8,-43.9],[-337.0,-60.0],[-371.1,-60.0]],[]],[[[-318.8,-44.8],[-319.2,-60.0],[-331.5,-60.0],[-331.1,-44.8]],[]],[[[-115.8,425.8],[-111.6,430.7],[-115.4,436.1],[-105.3,447.2],[-97.0,445.6],[-92.7,447.4],[-82.3,436.8],[-85.9,431.6],[-82.2,425.5],[-92.4,414.9],[-93.0,418.9],[-94.9,419.1],[-95.7,422.1],[-98.3,423.3],[-102.3,421.9],[-103.2,419.4],[-105.1,419.4],[-105.1,414.6]],[]],[[[-123.8,442.7],[-128.7,439.4],[-142.2,453.2],[-143.1,459.5],[-129.2,474.2],[-124.6,470.1],[-118.9,474.1],[-108.3,463.7],[-110.7,456.2],[-108.2,450.7],[-119.4,439.1]],[]],[[[-74.2,470.5],[-70.3,474.8],[-56.2,461.1],[-55.1,458.0],[-55.6,453.7],[-69.4,438.9],[-74.2,442.9],[-79.1,439.1],[-90.4,450.6],[-88.0,456.8],[-89.9,463.2],[-78.7,474.3]],[]],[[[-145.1,405.3],[-129.4,421.9],[-123.3,417.9],[-118.1,421.4],[-105.4,408.3],[-104.7,405.3]],[]],[[[-92.9,404.9],[-92.8,407.9],[-80.2,421.6],[-75.0,420.2],[-74.6,418.8],[-69.1,422.6],[-52.1,405.5]],[]],[[[-106.0,508.3],[-105.9,504.8],[-119.1,490.9],[-124.2,494.8],[-129.1,490.9],[-145.5,508.1]],[]],[[[-49.3,408.4],[-66.2,425.9],[-62.3,430.1],[-65.5,436.9],[-50.0,452.3]],[]],[[[-49.3,463.1],[-52.4,463.1],[-66.0,477.0],[-66.5,480.9],[-63.9,482.9],[-66.1,488.8],[-49.9,505.6]],[]],[[[-93.0,466.3],[-98.5,468.0],[-105.3,466.4],[-116.4,478.6],[-112.1,482.9],[-116.2,488.1],[-103.0,501.8],[-96.2,502.0],[-82.4,488.8],[-84.1,484.8],[-86.6,483.5],[-82.8,477.7]],[]],[[[-131.9,488.2],[-136.8,482.6],[-131.9,477.1],[-145.4,463.0],[-148.9,463.2],[-149.2,504.8]],[]],[[[-147.5,450.9],[-132.0,436.4],[-135.8,431.6],[-131.7,424.9],[-148.8,408.0],[-149.0,449.8]],[]],[[[-50.3,401.0],[-50.1,396.3],[-43.7,396.6],[-37.5,390.5],[-44.8,376.4],[-44.5,363.8],[-97.0,363.6],[-97.1,400.6],[-62.1,400.9],[-58.3,391.8],[-59.8,385.3],[-62.4,381.2],[-70.7,381.5],[-69.6,374.4],[-64.4,373.4],[-63.8,367.0],[-59.4,367.5],[-60.0,378.6],[-55.5,390.4],[-59.6,400.9]],[]],[[[91.1,405.5],[51.3,405.6],[67.4,422.7],[72.2,420.8],[78.2,422.8],[91.2,409.5]],[]],[[[90.4,383.3],[83.8,385.7],[75.3,391.7],[60.1,391.3],[59.6,396.8],[52.5,396.8],[52.7,391.1],[48.8,391.2],[40.6,394.1],[42.8,397.1],[47.8,396.6],[48.3,401.1],[95.2,401.5],[95.2,383.1]],[]],[[[144.6,405.9],[103.4,405.7],[103.9,408.7],[117.1,422.6],[122.6,419.8],[127.5,423.0]],[]],[[[114.3,437.1],[111.6,432.5],[114.4,426.1],[103.9,414.8],[103.4,420.1],[101.7,419.9],[99.5,423.4],[95.7,423.5],[93.5,419.8],[91.3,419.9],[91.3,415.4],[81.1,425.4],[84.1,431.3],[81.0,437.3],[91.6,447.3],[95.8,444.7],[96.2,441.4],[98.4,440.4],[104.3,447.3]],[]],[[[47.7,408.5],[48.1,450.4],[50.8,450.9],[64.4,437.0],[61.7,431.7],[64.6,425.8]],[]],[[[-248.5,475.9],[-250.1,475.5],[-261.0,505.3],[-258.8,507.4],[-260.8,509.9],[-262.8,508.1],[-295.3,508.9],[-291.4,516.8],[-280.0,525.2],[-279.1,531.0],[-264.9,526.9],[-251.3,519.5],[-241.8,511.4],[-239.4,508.7],[-240.9,507.7],[-238.9,505.2],[-237.4,506.4],[-228.8,494.5],[-223.7,483.7],[-225.4,481.4],[-247.5,474.3]],[]],[[[-224.3,477.4],[-221.1,476.3],[-219.6,468.9],[-218.6,453.2],[-220.1,440.1],[-225.3,424.0],[-236.6,406.2],[-240.4,401.9],[-241.8,403.2],[-244.8,400.4],[-243.3,399.1],[-257.6,388.7],[-272.3,382.3],[-273.9,388.3],[-272.7,392.8],[-263.4,404.4],[-263.2,413.2],[-265.6,418.0],[-238.7,435.7],[-236.7,435.0],[-235.8,437.3],[-237.6,438.1],[-247.3,468.0],[-245.5,469.0],[-246.0,470.7]],[]],[[[-268.6,415.4],[-265.3,408.3],[-265.8,405.5],[-273.6,396.2],[-276.1,390.2],[-275.1,381.5],[-290.5,378.9],[-304.4,379.0],[-323.6,383.6],[-336.2,389.8],[-343.9,395.1],[-342.4,396.2],[-344.4,397.8],[-345.9,396.6],[-356.6,407.2],[-367.7,425.7],[-372.8,439.9],[-373.8,446.9],[-373.7,461.9],[-371.3,476.8],[-347.9,469.7],[-348.4,468.1],[-347.6,467.7],[-358.3,437.4],[-360.5,436.5],[-359.6,434.2],[-356.2,435.4],[-298.8,396.5],[-298.9,392.3],[-294.3,391.3],[-293.1,396.9]],[]],[[[-137.5,322.9],[-137.0,326.8],[-133.5,331.1],[-129.4,332.0],[-126.0,327.0],[-124.3,319.2],[-125.1,309.8],[-128.3,301.0]],[]],[[[-155.1,316.2],[-157.5,330.1],[-162.4,334.8],[-163.2,338.1],[-160.7,338.5],[-152.8,335.5],[-141.7,338.9],[-136.5,337.5],[-135.9,335.4],[-140.6,330.8],[-147.8,329.5],[-148.7,322.1],[-145.9,316.8],[-140.2,311.5],[-139.3,308.3],[-130.7,299.7],[-129.7,295.9],[-140.0,295.0],[-149.1,302.2],[-157.4,303.8],[-158.7,309.7]],[]],[[[-93.1,504.9],[-93.4,508.3],[-52.6,508.9],[-69.6,491.2],[-74.5,494.9],[-79.7,491.5]],[]],[[[105.6,468.7],[97.4,473.5],[89.7,468.6],[81.2,477.6],[83.6,484.0],[81.5,488.7],[94.7,502.4],[100.6,502.9],[114.1,488.6],[111.5,484.1],[114.2,477.9]],[]],[[[73.5,471.4],[78.1,474.0],[86.4,465.6],[81.2,457.1],[82.8,454.1],[85.7,454.5],[88.0,449.7],[78.2,440.2],[73.0,443.5],[67.9,440.0],[54.5,453.8],[54.4,460.3],[67.5,473.9]],[]],[[[144.4,509.0],[127.9,491.8],[123.0,494.9],[117.5,491.7],[104.1,505.4],[103.9,508.9]],[]],[[[50.8,463.0],[47.8,463.6],[48.1,505.9],[64.4,488.3],[61.9,483.9],[64.4,477.6]],[]],[[[147.2,451.5],[147.1,409.2],[130.4,427.4],[134.0,431.5],[131.3,437.1],[144.6,451.4]],[]],[[[91.6,505.5],[77.9,491.6],[73.2,495.2],[67.6,491.7],[51.5,508.7],[91.5,509.0]],[]],[[[140.7,460.4],[141.0,453.7],[127.2,439.9],[122.4,443.3],[117.2,440.0],[107.3,450.5],[109.9,455.0],[112.8,454.9],[113.8,456.3],[108.8,465.8],[117.4,474.6],[120.8,472.5],[121.6,470.3],[127.8,474.1]],[]],[[[147.4,463.6],[144.6,463.7],[130.8,478.3],[135.2,483.5],[131.7,486.1],[131.1,489.2],[147.4,505.4]],[]],[[[98.7,633.5],[96.4,641.2],[91.9,647.1],[86.4,651.1],[79.2,653.6],[74.9,653.8],[73.2,669.8],[87.6,680.2],[89.0,678.2],[91.4,679.9],[126.9,636.8]],[]],[[[124.8,682.9],[126.2,678.3],[124.8,672.3],[125.6,668.9],[123.9,667.8],[130.8,657.3],[132.5,658.5],[139.1,648.4],[136.8,645.5],[136.9,642.6],[139.6,641.3],[143.2,642.2],[149.8,632.2],[148.0,631.1],[154.9,620.7],[156.6,621.7],[159.4,619.7],[165.5,618.6],[169.7,615.3],[173.3,610.0],[168.8,594.1],[95.0,682.5],[96.9,683.9],[95.5,685.9],[114.3,699.5]],[]],[[[-410.2,845.0],[-409.2,558.2],[-430.0,558.1],[-430.0,845.0]],[]],[[[-93.6,798.6],[-94.4,784.9],[-189.7,784.7],[-191.0,799.6]],[]],[[[-205.9,809.3],[-320.6,811.3],[-364.1,845.0],[-205.6,845.0]],[]],[[[-208.2,798.5],[-208.4,784.6],[-216.3,779.1],[-376.2,781.9],[-374.3,800.8]],[]],[[[-131.3,1051.3],[-148.6,999.2],[-150.0,999.2],[-150.0,1060.0],[-144.1,1060.0]],[]],[[[332.7,353.3],[351.4,350.5],[328.3,168.0],[325.3,167.9],[320.9,175.8],[271.7,222.1],[290.8,222.3],[295.1,218.8],[300.4,220.3],[302.3,225.5],[300.7,228.9],[300.9,247.9],[304.5,247.7],[304.6,251.5],[310.7,251.1],[310.5,224.9],[315.1,224.7],[315.3,212.6],[310.6,212.8],[310.1,200.4],[323.7,199.9],[323.9,212.1],[319.5,212.3],[319.7,224.3],[324.1,224.5],[324.3,250.1],[328.3,250.0],[328.5,254.3],[324.4,254.5],[324.3,278.3],[320.8,278.5],[320.5,299.1],[324.6,299.1],[324.5,312.9],[309.4,312.8],[309.5,299.1],[315.3,299.1],[315.7,278.7],[310.5,278.9],[310.6,255.3],[304.6,255.6],[304.7,258.7],[300.4,258.8],[300.1,280.4],[301.8,282.2],[303.0,287.0],[300.8,291.5],[296.2,293.4],[293.7,293.1],[289.8,290.2],[271.4,290.6]],[]],[[[-155.2,224.8],[-148.5,214.4],[-141.2,214.1],[-135.0,217.0],[-129.0,225.1],[-129.2,244.7],[-127.7,246.0],[-129.1,251.3],[-132.0,255.3],[-128.9,272.4],[-143.5,281.1],[-139.5,290.8],[-131.0,292.0],[-127.1,294.3],[-127.6,297.6],[-122.5,309.8],[-121.8,321.9],[-123.5,330.2],[-126.8,335.1],[-126.3,338.1],[-119.1,339.4],[-107.5,338.6],[-108.9,231.6],[-103.6,231.4],[-100.5,221.1],[-91.5,204.4],[-81.0,193.0],[-72.9,188.1],[-72.6,181.3],[-82.8,181.0],[-82.7,164.7],[-180.6,166.0],[-180.6,172.5],[-165.7,181.4],[-161.9,185.2],[-158.3,191.0],[-156.8,196.5],[-157.9,201.6],[-162.1,206.4],[-175.7,216.1],[-174.8,221.0],[-170.8,226.8],[-165.9,228.4],[-159.7,227.0],[-155.3,227.6]],[[[-125.3,188.1],[-117.5,186.5],[-116.2,190.0],[-123.5,202.5],[-129.6,202.7],[-129.4,196.6],[-132.5,192.0],[-129.3,184.4]]]],[[[430.0,131.5],[419.1,132.6],[418.9,239.8],[430.0,240.0]],[]],[[[42.4,376.1],[34.9,388.7],[39.0,392.6],[56.3,384.1],[58.2,378.1],[62.2,377.0],[81.0,379.0],[95.1,378.6],[95.4,364.7],[42.5,363.7]],[]],[[[21.6,392.8],[21.6,454.7],[43.7,454.8],[43.6,405.4],[39.4,405.2],[39.4,399.9],[32.3,392.8]],[]],[[[203.5,425.1],[240.8,517.5],[247.1,508.3],[243.8,503.0],[245.6,497.7],[250.1,496.5],[253.2,499.2],[258.1,493.5],[231.9,364.9],[211.7,364.8],[209.2,368.9],[203.2,373.1]],[]],[[[205.4,335.6],[208.2,338.3],[257.4,289.9],[239.2,289.7],[234.2,293.4],[230.0,292.6],[226.9,287.2],[228.2,283.1],[231.8,280.8],[231.7,263.2],[226.5,262.6],[224.0,258.0],[220.5,258.1],[220.6,260.1],[213.9,260.4],[213.7,251.6],[220.3,251.4],[220.3,253.3],[223.5,253.0],[225.4,248.8],[227.4,247.6],[232.0,247.8],[231.9,229.7],[227.3,227.3],[226.1,224.9],[225.8,222.3],[228.2,217.7],[230.6,216.4],[235.7,216.9],[239.1,220.8],[257.7,220.4],[210.6,172.4],[206.7,172.4]],[[[222.2,203.3],[218.3,202.8],[216.6,198.5],[220.0,196.0],[223.3,196.4],[224.7,200.2]],[[214.1,303.2],[222.9,303.3],[222.8,311.9],[214.0,311.8]]]],[[[268.9,219.9],[319.6,167.0],[216.6,166.6],[216.2,172.2],[261.9,216.9],[260.9,200.2],[262.9,197.3],[267.9,197.9],[269.2,201.1]],[[[279.1,173.8],[279.1,183.8],[249.9,183.7],[250.0,173.7]]]],[[[269.3,295.1],[269.6,312.2],[267.1,314.8],[263.3,314.7],[261.7,313.4],[260.9,311.6],[261.3,295.2],[211.5,345.0],[219.4,352.3],[327.4,353.4]],[[[279.3,322.0],[279.2,332.3],[251.7,332.0],[251.8,321.8]]]],[[[187.3,455.3],[188.0,381.3],[175.0,365.0],[99.9,364.6],[99.9,401.3],[147.2,401.6],[147.3,397.5],[156.1,397.1],[155.9,405.7],[151.4,405.6],[151.8,455.1]],[]],[[[68.7,188.0],[78.3,193.8],[87.0,203.0],[92.4,210.3],[101.9,231.3],[107.2,231.4],[105.5,339.7],[114.4,339.9],[142.3,317.1],[142.1,312.8],[143.3,311.1],[146.2,310.3],[148.2,306.6],[152.0,293.4],[151.5,280.4],[148.2,272.4],[141.0,263.0],[132.6,257.2],[135.7,252.5],[128.5,244.5],[123.9,231.2],[119.5,231.2],[119.5,222.8],[122.6,213.5],[128.9,206.2],[133.1,203.7],[142.5,201.8],[152.0,203.9],[163.8,212.9],[160.3,215.6],[166.5,227.4],[167.7,237.8],[173.4,240.5],[179.3,239.1],[184.0,234.5],[188.7,232.4],[189.2,177.4],[180.4,177.2],[180.1,166.0],[81.6,165.2],[81.6,176.8],[86.8,181.7],[93.5,183.8],[92.6,184.9],[89.1,183.9],[88.2,186.8],[82.0,185.5],[81.2,188.4],[76.9,188.4],[76.7,185.4],[72.8,183.8],[68.3,184.0]],[]],[[[140.8,257.6],[149.7,267.1],[154.4,276.1],[155.6,281.4],[156.1,294.1],[155.0,300.3],[150.2,311.5],[152.7,314.3],[152.2,315.9],[187.8,334.2],[188.7,236.2],[186.1,236.3],[183.8,240.3],[177.0,243.8],[166.6,244.4],[162.7,251.3],[158.6,254.8],[157.6,258.1],[154.5,256.6],[149.0,257.5],[141.3,255.8]],[]],[[[116.6,347.5],[178.7,347.8],[182.7,342.5],[187.8,338.6],[150.9,319.7],[148.4,320.8],[144.1,320.5],[116.7,343.3]],[]],[[[-22.7,392.8],[-33.6,392.7],[-40.6,399.0],[-41.9,405.1],[-45.2,405.2],[-45.4,454.6],[-22.8,454.6]],[]],[[[-32.5,459.2],[-32.7,468.8],[-40.4,468.6],[-40.4,461.3],[-37.2,461.3],[-37.0,459.0],[-45.8,458.8],[-45.5,508.7],[-41.5,508.9],[-42.2,517.4],[-49.7,517.4],[-49.6,512.9],[-97.1,512.7],[-97.2,549.5],[-22.8,549.8],[-22.7,459.0]],[]],[[[-101.6,549.5],[-101.4,512.9],[-149.3,512.8],[-149.6,516.8],[-154.4,517.0],[-181.8,545.2],[-181.4,549.3]],[]],[[[-100.9,363.7],[-178.5,364.0],[-183.6,370.3],[-187.4,372.5],[-188.5,454.2],[-153.3,454.2],[-153.1,404.5],[-157.6,404.7],[-157.6,395.6],[-148.5,396.3],[-148.5,400.1],[-100.7,400.6]],[]],[[[-188.4,541.7],[-185.4,542.6],[-157.7,513.4],[-157.8,508.2],[-153.6,508.3],[-153.3,458.7],[-188.2,458.5]],[]],[[[-213.2,549.1],[-213.1,541.8],[-235.6,514.5],[-237.6,516.4],[-239.3,514.4],[-247.9,521.8],[-261.9,530.0],[-277.8,535.5],[-289.1,537.3],[-301.3,537.6],[-318.2,534.7],[-334.0,528.7],[-343.5,522.7],[-345.8,524.6],[-348.2,523.0],[-380.8,547.2],[-380.3,549.0]],[]],[[[-205.8,541.7],[-205.4,372.0],[-208.6,369.7],[-235.7,397.1],[-233.8,399.2],[-235.6,401.0],[-225.3,415.1],[-218.3,430.7],[-215.0,446.1],[-214.8,455.5],[-216.2,469.9],[-220.1,484.8],[-226.1,497.7],[-232.8,507.4],[-230.8,509.5],[-233.0,511.6],[-207.4,542.0]],[]],[[[-348.8,389.9],[-346.5,387.8],[-344.0,390.4],[-333.9,383.0],[-320.9,377.8],[-297.6,374.1],[-281.0,375.6],[-270.6,378.0],[-262.6,381.1],[-242.3,394.5],[-240.9,392.6],[-238.2,394.0],[-211.7,366.5],[-213.7,363.0],[-380.2,362.8],[-380.2,366.8]],[]],[[[-349.1,100.9],[-346.8,98.4],[-332.1,98.0],[-327.8,102.1],[-276.6,101.1],[-276.5,105.0],[-237.4,104.2],[-234.0,107.2],[-231.1,107.0],[-231.1,109.9],[-228.5,112.4],[-229.3,115.9],[-230.9,116.7],[-230.8,120.0],[-232.8,120.1],[-232.7,121.8],[-209.8,144.0],[-201.2,143.5],[-200.0,74.7],[-208.2,71.7],[-213.5,66.7],[-233.2,66.6],[-233.3,61.8],[-358.7,61.9],[-358.8,67.3],[-365.2,67.4],[-371.7,77.0]],[]],[[[-384.3,85.3],[-384.2,88.8],[-385.6,88.7],[-386.1,146.7],[-382.6,148.0],[-354.5,125.8],[-356.5,123.8],[-356.6,120.4],[-360.6,120.5],[-362.8,116.6],[-360.8,113.0],[-356.8,112.9],[-356.9,109.1],[-352.4,104.4],[-374.6,79.6]],[]],[[[-236.1,123.1],[-276.1,124.0],[-276.0,128.0],[-327.1,129.1],[-331.2,133.5],[-345.8,133.8],[-351.5,128.5],[-380.8,149.9],[-380.4,156.5],[-211.7,155.9],[-211.7,147.1]],[]],[[[-382.8,172.9],[-342.4,211.2],[-338.5,207.9],[-333.9,211.2],[-296.6,174.1],[-258.4,210.1],[-254.3,206.4],[-250.3,209.6],[-211.2,172.9],[-211.2,166.0],[-381.2,167.1]],[]],[[[-247.4,213.2],[-245.4,215.1],[-244.9,219.7],[-246.8,221.7],[-210.4,257.8],[-247.8,294.9],[-245.6,297.1],[-245.3,301.1],[-247.6,303.6],[-209.0,340.1],[-204.7,337.9],[-204.8,178.0],[-211.2,178.0]],[]],[[[-213.8,346.3],[-211.7,343.4],[-250.5,306.3],[-252.7,308.3],[-257.5,308.6],[-259.2,306.8],[-293.3,341.0],[-293.3,346.3]],[]],[[[-379.4,346.3],[-297.2,346.5],[-297.0,340.7],[-333.8,304.3],[-335.9,306.4],[-340.1,306.7],[-342.5,304.3],[-379.6,339.8]],[]],[[[-346.2,302.4],[-347.4,295.6],[-345.4,293.1],[-380.1,258.4],[-345.0,222.9],[-346.8,221.2],[-347.5,217.2],[-345.3,214.8],[-384.3,177.4],[-385.1,175.5],[-386.7,177.7],[-387.1,339.0],[-384.4,339.1]],[]],[[[-125.9,341.9],[-129.0,335.8],[-130.4,335.5],[-132.6,335.8],[-135.5,340.6],[-139.2,342.1],[-144.1,341.8],[-152.2,339.2],[-165.1,340.5],[-166.4,338.4],[-166.3,334.1],[-159.9,330.1],[-159.4,328.0],[-160.5,323.0],[-158.0,318.0],[-162.5,312.8],[-162.7,310.9],[-159.2,301.7],[-149.0,298.2],[-143.6,291.6],[-143.6,288.1],[-145.9,282.8],[-151.6,277.7],[-156.7,276.4],[-159.5,271.9],[-161.3,271.7],[-165.2,277.2],[-169.0,289.9],[-175.7,303.5],[-172.8,328.8],[-174.5,333.5],[-182.5,343.1],[-179.8,346.3],[-118.9,346.4],[-119.2,343.7]],[]],[[[-180.7,334.9],[-178.1,329.9],[-177.3,324.1],[-180.6,306.9],[-180.1,301.8],[-169.5,280.8],[-171.6,272.8],[-174.0,268.8],[-176.4,257.8],[-173.4,246.5],[-175.6,239.9],[-174.9,229.7],[-181.3,218.6],[-179.5,214.0],[-168.6,206.8],[-164.1,201.5],[-163.5,198.5],[-164.1,194.9],[-170.1,184.2],[-180.6,176.0],[-180.6,178.0],[-187.6,178.0],[-188.1,338.3],[-185.2,339.6]],[]],[[[-362.0,10.8],[-365.9,9.0],[-366.9,7.0],[-366.0,2.8],[-362.2,0.8],[-384.2,-22.1],[-384.9,14.0],[-383.4,14.6],[-383.4,17.8],[-373.7,23.1]],[]],[[[-357.8,-0.3],[-354.9,-2.9],[-352.3,-0.4],[-341.9,-7.7],[-338.3,-6.3],[-332.8,-0.9],[-321.2,-1.1],[-318.0,-5.6],[-312.7,-8.7],[-306.4,-9.9],[-300.0,-9.0],[-294.6,-6.1],[-290.7,-1.7],[-285.7,-1.8],[-285.4,9.2],[-290.5,9.3],[-294.2,13.8],[-299.5,16.9],[-305.8,18.1],[-312.2,17.2],[-317.6,14.3],[-321.0,9.9],[-332.5,10.2],[-337.9,15.8],[-341.4,17.4],[-352.1,10.6],[-354.5,13.1],[-357.6,10.7],[-371.3,25.4],[-364.5,35.9],[-358.5,35.7],[-358.6,41.1],[-233.5,41.6],[-233.4,37.2],[-213.0,36.8],[-207.0,32.1],[-200.0,29.6],[-200.4,-33.1],[-381.3,-32.9],[-383.5,-27.4]],[]],[[[228.3,579.4],[228.1,708.4],[240.8,708.4],[240.7,716.9],[248.1,716.9],[251.0,729.0],[262.1,743.7],[272.4,750.9],[287.8,754.2],[288.0,746.8],[277.0,744.3],[269.9,740.4],[263.5,734.9],[257.7,726.3],[254.6,716.9],[254.9,708.4],[248.1,708.4],[248.2,690.9],[254.9,690.7],[254.5,625.9],[255.9,618.4],[259.3,610.0],[265.3,603.1],[273.8,596.6],[288.3,592.2],[288.3,563.3],[237.1,563.2]],[[[246.4,597.6],[243.8,592.6],[243.8,589.7],[246.2,584.6],[248.4,582.8],[253.9,581.7],[259.2,584.0],[262.2,589.1],[262.3,592.1],[259.8,597.4],[254.6,600.2],[251.6,600.2]]]],[[[295.3,592.3],[309.8,596.7],[317.4,602.1],[327.0,616.8],[328.7,622.8],[328.4,691.0],[335.2,691.0],[335.2,708.5],[328.1,708.6],[327.9,717.1],[325.2,725.3],[320.6,732.9],[314.1,739.1],[306.5,743.4],[294.1,746.7],[293.8,754.0],[309.2,750.6],[319.8,744.0],[328.9,732.3],[335.1,717.0],[338.5,716.5],[340.4,705.2],[351.7,705.9],[353.9,579.4],[346.4,563.4],[295.3,563.3]],[[[320.5,597.5],[317.9,592.5],[318.6,586.9],[320.2,584.5],[322.4,582.7],[328.0,581.6],[333.2,583.9],[336.2,589.0],[336.3,592.0],[333.8,597.3],[328.6,600.0],[325.6,600.1]]]],[[[-80.0,1048.6],[-96.6,1060.0],[-73.7,1060.0]],[]],[[[74.0,1056.4],[71.9,1060.0],[78.9,1060.0]],[]],[[[96.8,1004.7],[91.1,1025.3],[139.9,1060.0],[150.0,1060.0],[150.0,1004.1]],[]],[[[199.2,845.0],[419.9,845.0],[415.9,813.5],[199.4,813.6]],[]],[[[118.7,953.9],[150.0,953.3],[150.0,845.0],[186.0,845.0],[186.8,813.7],[99.3,814.0],[102.2,938.2],[110.5,937.8],[118.1,940.3]],[]],[[[179.6,545.7],[153.1,517.8],[147.6,517.7],[147.7,513.4],[99.7,513.2],[100.2,550.3],[179.5,550.3]],[]],[[[21.6,459.1],[21.6,549.8],[95.7,549.9],[95.6,513.3],[48.1,512.9],[47.0,516.9],[39.7,517.3],[39.5,508.1],[43.7,507.9],[43.8,459.2]],[]],[[[151.9,508.7],[155.6,508.8],[155.8,515.0],[182.9,543.2],[186.6,542.8],[187.4,459.8],[152.1,459.5]],[]],[[[51.0,733.5],[65.2,744.8],[70.7,751.7],[134.2,719.4],[116.8,707.1],[113.0,710.6],[108.8,709.9],[107.2,706.0],[108.9,701.0],[92.8,689.5],[91.5,691.3],[89.3,689.7]],[]],[[[84.1,685.4],[82.5,683.8],[83.6,682.4],[73.0,674.7],[72.3,677.9],[68.8,679.9],[67.2,679.2],[65.5,674.5],[21.7,694.5],[21.0,721.6],[28.9,723.3],[45.9,730.2]],[]],[[[21.5,626.0],[21.5,690.0],[69.0,668.9],[69.9,653.4],[60.0,649.1],[55.9,645.2],[52.6,640.0],[50.4,629.1]],[]],[[[22.0,568.2],[21.5,621.3],[50.9,624.1],[53.0,617.2],[57.8,610.6],[64.7,606.0],[74.8,603.8],[78.0,568.2]],[]],[[[82.3,605.3],[91.6,611.3],[96.1,616.9],[98.7,623.3],[99.4,629.1],[130.5,632.3],[179.3,572.4],[179.3,568.2],[98.8,568.2],[97.1,570.4],[95.7,570.4],[94.0,568.2],[83.7,568.2],[80.3,605.2]],[]],[[[185.2,574.1],[171.9,590.2],[175.9,603.2],[178.6,601.1],[182.8,601.7],[184.1,603.5],[183.5,607.7],[186.6,607.8]],[]],[[[119.2,703.1],[140.5,718.4],[186.0,694.7],[186.7,612.9],[178.3,613.3],[174.8,618.7],[173.5,623.9],[174.9,630.0],[174.1,633.3],[175.8,634.5],[168.9,644.9],[167.2,643.7],[160.6,653.8],[162.9,656.8],[162.8,659.7],[160.1,660.9],[156.5,660.1],[149.9,670.0],[151.7,671.1],[144.8,681.6],[143.1,680.5],[140.3,682.5],[134.2,683.6],[129.9,687.0]],[]],[[[186.0,699.4],[144.2,721.1],[185.4,750.8]],[]],[[[87.8,766.3],[87.7,773.9],[185.1,773.5],[185.4,756.6],[139.7,723.4],[75.0,758.3],[79.4,765.9]],[]],[[[-168.5,588.2],[-149.7,610.3],[-150.9,594.5]],[]],[[[-112.6,601.8],[-110.1,597.8],[-104.3,592.8],[-93.5,589.7],[-91.0,582.7],[-76.9,587.6],[-79.3,594.7],[-72.8,603.8],[-71.3,611.2],[-71.9,616.4],[-23.8,633.2],[-23.3,565.9],[-148.4,565.5],[-146.2,589.9]],[]],[[[-144.4,617.4],[-51.8,729.8],[-34.8,722.9],[-25.8,721.8],[-24.4,638.4],[-73.6,621.1],[-76.2,625.3],[-82.0,630.3],[-92.9,633.3],[-95.4,640.5],[-109.7,635.0],[-107.4,627.9],[-113.5,619.3],[-115.0,611.8],[-114.2,606.7],[-146.2,595.5]],[]],[[[-135.4,748.7],[-180.8,774.0],[-180.3,778.1],[-90.9,778.5],[-90.8,761.4],[-82.4,761.4],[-77.3,752.5],[-69.5,742.9],[-56.2,732.4],[-143.3,627.3],[-139.8,674.9],[-132.5,674.6],[-117.0,688.9],[-115.0,701.3],[-115.6,708.5],[-128.8,724.7],[-135.1,725.4],[-135.0,726.8],[-136.5,727.2]],[]],[[[-150.3,725.5],[-165.0,712.2],[-166.4,699.3],[-166.3,692.1],[-153.2,676.6],[-146.7,675.7],[-147.3,673.2],[-145.6,672.7],[-149.2,619.9],[-189.5,572.6],[-190.7,766.4],[-183.8,769.6],[-140.4,744.4],[-141.6,727.6],[-143.3,727.3],[-143.8,725.3]],[]],[[[-174.7,580.7],[-150.9,589.2],[-152.7,566.3],[-182.1,565.1],[-182.3,571.5]],[]],[[[-382.9,571.6],[-387.2,572.7],[-387.4,770.2],[-382.9,771.3],[-333.1,712.9],[-334.3,711.8],[-333.5,710.5],[-334.7,704.1],[-332.0,698.5],[-337.9,691.7],[-336.5,669.3],[-329.7,660.4],[-331.6,654.3],[-330.5,649.9],[-324.0,646.1],[-317.4,647.2],[-309.3,637.1],[-291.1,633.3]],[]],[[[-380.6,567.4],[-279.5,635.3],[-273.5,632.3],[-268.1,632.5],[-267.0,631.5],[-265.5,632.6],[-213.0,571.3],[-213.6,565.3],[-380.1,565.3]],[]],[[[-262.5,635.3],[-261.2,636.4],[-262.0,637.7],[-260.9,644.1],[-263.5,649.7],[-258.3,655.6],[-259.6,680.3],[-266.2,687.9],[-264.4,693.9],[-266.3,700.3],[-273.2,704.6],[-279.6,703.6],[-286.3,711.5],[-303.9,715.0],[-214.5,769.3],[-206.7,767.1],[-206.2,572.4],[-208.0,572.0]],[]],[[[-215.8,774.2],[-316.1,712.9],[-320.5,715.8],[-327.5,715.7],[-328.6,716.8],[-329.9,715.6],[-381.0,775.4],[-380.5,777.9]],[]],[[[210.5,563.0],[210.4,574.4],[203.3,574.4],[203.2,592.2],[221.7,601.3],[222.0,563.1]],[]],[[[201.9,639.1],[220.1,638.9],[220.4,606.5],[202.0,596.7]],[]],[[[219.8,675.1],[220.1,643.9],[201.9,643.7],[201.7,684.7]],[]],[[[223.9,718.0],[219.4,712.9],[219.7,680.5],[201.4,690.1],[200.9,744.8]],[]],[[[201.9,779.6],[229.3,779.6],[248.6,739.6],[244.2,732.2],[240.7,722.4],[226.8,721.8],[202.0,752.1]],[]],[[[265.9,755.8],[252.0,744.0],[234.8,779.6],[254.7,779.6]],[]],[[[287.1,761.9],[269.4,757.8],[259.2,779.6],[287.0,779.6]],[]],[[[315.9,779.6],[311.7,757.7],[294.0,762.3],[293.9,779.6]],[]],[[[330.5,743.2],[324.9,749.5],[315.5,755.9],[320.0,779.6],[345.1,779.6]],[]],[[[362.6,681.6],[362.3,714.2],[354.9,722.5],[341.0,722.2],[338.3,730.3],[333.3,739.5],[349.5,779.6],[409.8,779.7],[399.3,700.5]],[]],[[[362.6,644.4],[362.8,676.1],[398.7,696.3],[392.3,644.1]],[]],[[[362.8,606.8],[362.6,639.9],[391.9,639.3],[386.0,593.9]],[]],[[[381.5,561.7],[366.3,560.9],[366.3,563.5],[363.0,563.5],[362.8,602.3],[385.4,589.5]],[]],[[[203.9,435.9],[203.4,542.5],[209.9,542.3],[209.9,553.0],[220.5,552.7],[219.9,540.9],[230.9,541.0],[231.1,533.2],[238.7,522.3]],[]],[[[286.1,365.4],[236.1,365.3],[261.0,489.7],[268.4,484.2],[268.2,481.0],[272.4,476.4],[275.1,476.2],[280.1,481.8],[286.8,480.6]],[]],[[[302.6,481.8],[304.5,477.8],[310.5,477.5],[312.9,480.4],[312.9,485.5],[320.1,489.7],[346.1,365.1],[296.2,365.6],[295.6,481.1]],[]],[[[366.6,454.1],[353.9,365.3],[350.6,365.2],[323.5,492.6],[328.8,497.7],[332.6,496.7],[336.3,499.2],[336.7,504.5],[333.9,507.3],[336.3,515.1],[341.2,516.1]],[]],[[[367.1,464.3],[342.7,522.4],[350.6,534.4],[350.7,541.5],[359.2,541.1],[359.1,552.9],[378.5,553.0]],[]]],"hedges":[[[[294.7,70.3],[292.8,73.0],[290.8,74.9],[291.9,76.5],[286.8,80.3],[285.8,78.6],[280.2,81.3],[280.1,103.4],[284.1,103.4],[284.1,107.4],[326.2,107.5],[326.2,103.5],[330.1,103.6],[330.4,74.4],[326.3,74.4],[326.4,70.3],[294.7,70.3]],null],[[[294.8,38.6],[291.1,33.7],[292.1,32.2],[287.2,28.3],[285.9,29.9],[282.4,28.0],[280.4,27.4],[280.7,5.3],[284.7,5.3],[284.7,1.3],[326.8,1.5],[326.8,5.5],[330.8,5.4],[330.6,34.7],[326.7,34.6],[326.6,38.6],[294.8,38.6]],null],[[[300.0,-51.9],[300.0,-59.9],[339.6,-59.8],[339.6,-51.8],[300.0,-51.9]],null],[[[345.6,-51.8],[345.6,-59.8],[379.6,-59.7],[379.6,-51.7],[345.6,-51.8]],null],[[[250.9,-52.0],[250.9,-60.0],[295.0,-59.9],[295.0,-51.9],[250.9,-52.0]],null],[[[143.5,250.5],[146.2,251.4],[149.0,251.8],[151.8,251.6],[154.3,250.8],[156.6,249.4],[158.6,247.5],[161.2,242.8]],null],[[[129.5,227.9],[129.8,231.3],[131.9,238.2],[135.6,244.2],[139.1,247.9]],null],[[[126.8,227.8],[127.1,231.6],[127.9,235.6],[129.3,239.4],[131.3,243.0],[133.6,246.3],[137.6,250.3]],null],[[[163.5,238.9],[163.3,232.3],[161.1,225.1],[157.2,218.7],[154.6,215.9]],null],[[[160.7,238.5],[160.5,232.9],[158.5,226.4],[156.9,223.4],[152.7,218.2]],null],[[[128.1,227.8],[128.5,231.6],[129.3,235.3],[130.6,238.8],[134.6,245.2],[138.3,249.1]],null],[[[130.9,228.0],[131.2,231.3],[133.1,237.8],[136.7,243.6],[139.8,246.9]],null],[[[164.8,239.0],[164.7,232.3],[163.8,228.4],[162.4,224.5],[160.5,220.9],[158.1,217.7],[155.4,214.9]],null],[[[162.1,238.7],[161.9,232.4],[159.8,225.6],[158.1,222.4],[153.7,217.0]],null],[[[142.4,253.0],[145.9,254.2],[149.3,254.6],[152.5,254.3],[155.5,253.3],[158.2,251.7],[160.6,249.5],[162.5,246.8],[163.9,243.6]],null],[[[142.8,251.8],[145.9,252.9],[149.0,253.3],[152.1,253.1],[155.1,252.1],[157.5,250.6],[159.7,248.5],[161.5,245.9],[162.6,243.2]],null],[[[144.0,249.4],[146.5,250.2],[149.1,250.6],[153.6,249.8],[155.8,248.5],[157.5,246.8],[159.9,242.4]],null],[[[233.3,34.3],[233.5,5.9],[235.7,5.4],[237.1,4.5],[238.3,2.8],[238.6,0.9],[257.6,1.2],[257.7,5.7],[262.1,5.5],[261.8,27.0],[256.4,29.9],[255.5,28.3],[252.8,30.3],[251.2,31.6],[252.4,32.9],[247.4,38.3],[237.5,38.2],[237.3,34.4],[233.3,34.3]],null],[[[233.1,74.0],[233.0,101.9],[236.4,103.4],[237.5,104.9],[238.3,107.1],[256.8,107.2],[256.8,102.6],[261.3,102.7],[261.5,81.3],[256.0,78.6],[255.0,80.2],[252.3,78.1],[250.3,76.6],[251.5,75.3],[248.6,72.5],[247.2,70.1],[237.2,70.0],[237.1,73.9],[233.1,74.0]],null],[[[351.0,74.0],[350.7,103.6],[354.7,103.6],[354.7,107.7],[376.3,107.8],[376.4,103.7],[380.2,103.7],[380.4,74.7],[376.6,74.7],[376.6,70.5],[354.7,70.3],[354.7,74.1],[351.0,74.0]],null],[[[351.6,5.7],[351.4,34.9],[355.1,35.0],[355.0,38.8],[376.9,39.0],[377.0,34.7],[380.7,34.7],[380.9,5.8],[377.1,5.7],[377.1,1.7],[355.5,1.5],[355.4,5.8],[351.6,5.7]],null],[[[-21.9,183.5],[-22.9,183.6],[-22.8,195.1],[-34.8,195.1],[-50.6,214.0],[-50.5,233.8],[-67.3,233.9],[-86.6,256.9],[-86.5,261.0],[-90.4,261.0],[-90.5,327.2],[-89.1,327.2],[-88.8,262.7],[-84.7,262.6],[-85.0,257.5],[-66.8,235.6],[-49.0,235.4],[-49.0,214.8],[-34.0,196.6],[-21.7,196.5],[-21.9,183.5]],null],[[[19.6,186.3],[18.6,186.2],[18.5,196.6],[30.9,196.6],[46.1,213.8],[45.7,235.5],[63.9,235.6],[83.1,257.6],[83.3,263.3],[87.0,262.9],[86.7,328.5],[87.8,328.5],[88.4,261.4],[84.6,261.5],[84.6,257.0],[64.9,233.8],[47.4,233.8],[47.4,213.3],[31.7,195.0],[19.9,194.9],[19.6,186.3]],null],[[[-17.2,275.9],[-17.3,338.8],[-20.8,338.9],[-20.7,341.8],[-66.8,341.6],[-66.7,338.6],[-70.5,338.7],[-70.1,276.5],[-66.9,276.3],[-66.8,270.0],[-66.2,267.2],[-64.0,262.4],[-61.0,259.0],[-57.7,256.7],[-53.9,255.0],[-51.6,254.5],[-49.8,254.3],[-45.6,255.3],[-44.5,256.1],[-43.4,257.6],[-36.0,257.8],[-33.8,261.0],[-28.7,265.9],[-26.0,268.1],[-21.4,270.3],[-21.5,275.8],[-17.2,275.9]],null],[[[14.5,275.8],[14.2,338.7],[18.0,338.9],[17.8,341.9],[63.6,341.9],[63.6,339.0],[67.3,338.9],[67.5,276.7],[64.0,276.6],[64.0,269.9],[63.5,267.5],[61.1,262.2],[59.8,260.5],[56.2,257.3],[52.6,255.6],[49.0,254.7],[46.2,254.5],[44.7,254.8],[43.3,255.4],[40.7,257.8],[32.8,257.9],[30.8,261.2],[25.7,266.3],[18.8,270.3],[18.7,275.9],[14.5,275.8]],null],[[[34.9,233.7],[36.2,233.8],[36.4,226.5],[29.9,226.6],[28.0,222.8],[26.8,221.2],[20.7,216.2],[15.2,213.5],[11.7,212.3],[3.5,211.0],[-6.4,210.9],[-16.3,212.9],[-20.8,214.6],[-26.2,218.0],[-28.7,220.1],[-31.1,222.7],[-33.3,226.4],[-39.7,226.5],[-39.8,233.9],[-38.7,233.9],[-38.7,227.8],[-32.5,228.1],[-31.4,225.5],[-29.6,222.8],[-26.9,220.3],[-20.7,216.4],[-16.2,214.7],[-7.8,212.8],[0.3,212.4],[5.7,212.8],[10.7,213.6],[19.7,217.3],[25.3,221.5],[27.5,224.2],[29.2,228.1],[35.3,228.0],[34.9,233.7]],null],[[[-14.3,278.6],[-14.2,271.7],[-17.9,271.6],[-18.0,267.5],[-22.5,265.8],[-28.2,262.1],[-32.1,258.1],[-34.2,254.6],[-40.6,254.5],[-40.7,247.8],[-55.5,247.8],[-55.4,251.7],[-58.6,253.1],[-61.7,255.1],[-66.0,259.6],[-67.9,262.5],[-69.7,268.4],[-70.1,271.1],[-73.7,271.0],[-74.2,338.1],[-73.2,338.1],[-72.7,271.9],[-69.1,271.9],[-68.8,268.2],[-67.8,264.8],[-66.4,262.0],[-64.2,258.7],[-61.8,256.4],[-59.0,254.4],[-54.5,252.2],[-54.6,248.8],[-41.5,248.8],[-41.6,255.5],[-34.8,255.5],[-33.7,257.7],[-29.2,262.4],[-23.1,266.6],[-19.0,268.3],[-19.0,272.5],[-15.2,272.7],[-15.1,279.0],[-14.3,279.0],[-14.1,338.8],[-13.6,338.8],[-13.8,278.7],[-14.3,278.6]],null],[[[70.7,338.6],[71.5,338.6],[71.5,272.8],[67.9,272.8],[67.3,267.0],[64.8,261.1],[61.2,256.8],[58.3,254.3],[52.7,251.8],[52.8,247.8],[36.8,247.9],[36.7,254.6],[30.7,254.5],[29.7,256.9],[28.0,259.2],[25.8,261.4],[21.0,264.7],[15.0,267.5],[15.0,272.1],[11.2,272.0],[11.4,279.1],[10.7,279.1],[10.8,338.6],[11.4,338.6],[11.2,279.5],[11.9,279.5],[11.8,273.0],[16.0,273.1],[15.9,268.1],[22.5,264.9],[25.3,262.8],[29.6,258.6],[31.2,255.4],[37.4,255.4],[37.6,248.8],[51.8,248.7],[51.6,252.2],[56.8,254.4],[59.3,256.2],[63.6,261.1],[65.1,263.9],[66.2,266.9],[66.9,273.6],[70.6,273.7],[70.7,338.6]],null],[[[-71.2,184.1],[-72.0,184.1],[-72.1,188.2],[-79.6,193.0],[-82.9,196.1],[-89.8,204.2],[-94.4,211.1],[-100.1,222.9],[-103.0,232.1],[-108.4,232.0],[-108.4,232.9],[-102.4,232.7],[-97.7,219.7],[-92.2,209.3],[-88.6,204.1],[-80.3,194.9],[-71.2,188.8],[-71.2,184.1]],null],[[[104.6,336.3],[105.7,232.9],[100.9,232.7],[97.7,224.3],[92.2,213.5],[86.8,204.9],[83.0,200.4],[78.6,196.2],[73.9,192.4],[67.2,188.5],[66.7,184.0],[68.3,184.0]],null],[[[-217.4,-46.5],[-314.4,-46.3]],null],[[[182.6,107.1],[181.9,108.1],[179.7,107.1],[178.3,107.6],[178.0,108.4],[178.5,108.9]],null],[[[178.5,109.4],[177.7,108.8],[177.5,108.0],[178.3,106.9],[181.7,105.9]],null],[[[180.7,113.6],[181.3,113.3]],null],[[[179.2,111.9],[181.0,113.9],[181.0,114.9],[180.5,115.3]],null],[[[174.7,113.3],[175.6,114.7],[176.6,114.9],[177.8,114.3],[178.5,111.7]],null],[[[174.1,111.4],[174.0,110.1]],null],[[[173.2,111.6],[174.1,111.4],[177.1,111.8],[177.6,111.4]],null],[[[94.9,8.2],[99.4,8.7],[99.7,8.2],[99.4,7.8],[94.9,8.2]],null],[[[90.5,8.2],[90.0,7.8],[90.1,7.2]],null],[[[94.8,11.8],[95.7,12.0],[96.2,11.5],[96.3,10.8],[92.7,9.0]],null],[[[98.4,7.1],[97.7,5.6]],null],[[[89.9,9.4],[89.8,8.7],[90.5,8.2],[89.4,8.3]],null],[[[94.9,7.8],[99.1,7.0]],null],[[[93.3,11.6],[93.9,11.1],[93.9,10.6],[95.2,11.0]],null],[[[98.2,10.0],[99.2,9.5]],null],[[[92.1,10.8],[92.7,10.9]],null],[[[91.9,9.1],[92.1,10.8],[91.5,11.3]],null],[[[94.8,8.7],[98.0,9.6],[98.2,10.0],[97.6,10.8]],null],[[[92.1,6.0],[91.6,5.2]],null],[[[93.9,8.0],[92.6,8.3],[93.9,8.7]],null],[[[93.9,10.6],[92.6,9.5]],null],[[[91.8,7.2],[92.1,6.0],[93.0,5.4]],null],[[[93.9,5.9],[93.8,4.8]],null],[[[92.3,7.5],[93.1,6.5],[95.0,5.6]],null],[[[91.1,7.8],[90.8,7.2],[91.2,6.2]],null],[[[96.4,5.9],[96.0,4.8],[95.0,4.6]],null],[[[91.1,10.0],[90.9,8.8]],null],[[[92.7,7.6],[95.7,6.5],[96.4,5.9],[96.8,4.3]],null],[[[93.5,100.6],[92.3,99.5]],null],[[[94.6,98.2],[99.0,98.6],[99.4,98.1],[99.0,97.7],[94.6,98.2]],null],[[[98.0,97.0],[97.3,95.5]],null],[[[94.6,97.8],[98.8,96.9]],null],[[[97.9,99.9],[98.9,99.4]],null],[[[94.4,98.6],[97.6,99.5],[97.9,99.9],[97.3,100.7]],null],[[[93.6,97.9],[92.3,98.2],[93.6,98.6]],null],[[[93.5,95.9],[93.4,94.8]],null],[[[92.0,97.4],[92.7,96.4],[94.7,95.5]],null],[[[96.0,95.8],[95.6,94.8],[94.6,94.5]],null],[[[92.4,97.5],[95.3,96.4],[96.0,95.8],[96.4,94.3]],null],[[[94.4,101.8],[95.4,101.9],[95.9,101.4],[95.9,100.7],[92.4,98.9]],null],[[[93.0,101.5],[93.6,101.0],[93.5,100.6],[94.8,100.9]],null],[[[91.8,100.7],[92.3,100.8]],null],[[[91.5,99.1],[91.8,100.7],[91.2,101.2]],null],[[[91.8,95.9],[91.2,95.2]],null],[[[91.4,97.2],[91.7,95.9],[92.6,95.3]],null],[[[90.8,97.7],[90.5,97.1],[90.9,96.1]],null],[[[90.8,99.9],[90.6,98.7]],null],[[[90.3,98.1],[89.6,97.8],[89.8,97.1]],null],[[[89.5,99.4],[89.5,98.6],[90.3,98.1],[89.1,98.2]],null],[[[178.6,95.1],[178.3,95.9],[179.9,96.8],[180.8,97.9]],null],[[[175.8,96.3],[175.9,95.2],[177.1,94.5]],null],[[[177.9,99.6],[175.4,99.7],[174.2,100.1],[172.6,101.5],[172.2,101.4]],null],[[[182.0,98.4],[182.1,96.7]],null],[[[173.0,96.9],[172.0,96.8]],null],[[[180.4,98.3],[179.5,97.7],[176.6,97.1],[175.2,95.4]],null],[[[182.7,97.1],[183.3,98.0],[183.6,99.2],[182.8,100.8],[182.8,99.8],[182.1,99.1]],null],[[[177.9,98.3],[175.0,98.3],[173.0,96.9],[173.1,95.7]],null],[[[178.9,99.6],[180.4,99.0],[178.9,98.4],[178.9,99.6]],null],[[[178.0,99.2],[171.6,99.1]],null],[[[181.9,101.5],[182.2,100.2],[181.8,99.4]],null],[[[175.7,102.4],[175.9,103.1],[177.0,103.4]],null],[[[180.7,101.9],[181.8,103.0]],null],[[[178.3,102.4],[177.8,101.9]],null],[[[181.3,100.6],[180.7,101.9],[180.1,102.3]],null],[[[180.8,96.2],[181.6,95.4]],null],[[[180.5,100.4],[178.3,102.4],[178.8,103.3]],null],[[[181.3,98.0],[180.8,96.2],[180.3,96.1]],null],[[[178.3,95.9],[177.8,96.1]],null],[[[174.8,102.8],[175.7,102.4],[175.8,101.5],[176.9,100.9],[180.5,99.8]],null],[[[166.2,14.3],[167.2,14.2],[167.9,14.7],[168.4,15.8],[168.2,16.9],[166.9,18.3],[165.8,18.0],[165.3,17.4]],null],[[[174.8,-4.7],[174.0,-5.3]],null],[[[178.8,-4.0],[177.7,-4.9],[176.7,-5.2],[174.8,-4.7],[174.4,-3.9],[174.6,-3.3]],null],[[[179.5,-4.1],[178.8,-7.0],[178.3,-7.5],[177.4,-8.0],[176.5,-7.8],[175.3,-6.8]],null],[[[181.0,-5.7],[181.9,-7.8]],null],[[[180.1,-4.2],[181.0,-5.7],[181.8,-6.1]],null],[[[183.2,-0.7],[183.2,-1.6]],null],[[[179.1,-0.6],[179.7,0.4],[180.4,0.6],[183.2,-0.7],[184.3,-0.2]],null],[[[181.9,1.3],[182.5,0.5]],null],[[[179.0,-1.5],[178.7,-0.6],[179.8,1.4],[182.9,1.2]],null],[[[182.9,7.7],[183.0,6.1]],null],[[[183.6,6.4],[184.2,7.3],[184.5,8.5],[183.7,10.1],[183.7,9.1],[183.0,8.5]],null],[[[182.8,10.8],[183.1,9.5],[182.7,8.8]],null],[[[181.6,11.2],[182.7,12.3]],null],[[[182.2,9.9],[181.6,11.2],[181.0,11.6]],null],[[[181.7,5.5],[182.5,4.7]],null],[[[182.2,7.4],[181.7,5.5],[181.2,5.4]],null],[[[179.2,5.2],[178.7,5.4]],null],[[[179.5,4.4],[179.2,5.2],[180.8,6.1],[181.7,7.2]],null],[[[176.7,5.7],[176.8,4.5],[178.0,3.8]],null],[[[181.3,7.6],[180.4,7.0],[177.5,6.4],[176.1,4.7]],null],[[[179.8,8.9],[181.3,8.3],[179.8,7.7],[179.8,8.9]],null],[[[176.6,11.7],[176.8,12.4],[177.9,12.7]],null],[[[179.2,11.7],[178.7,11.3]],null],[[[181.4,9.7],[179.2,11.7],[179.7,12.6]],null],[[[175.7,12.1],[176.6,11.7],[176.7,10.8],[177.8,10.2],[181.4,9.1]],null],[[[173.5,10.8],[174.5,11.9]],null],[[[178.8,8.9],[176.3,9.0],[175.1,9.4],[173.5,10.8],[173.1,10.7]],null],[[[173.9,6.2],[172.9,6.1]],null],[[[178.8,7.6],[175.9,7.6],[173.9,6.2],[174.0,5.0]],null],[[[178.9,8.5],[172.5,8.4]],null],[[[182.6,17.6],[183.4,17.5],[183.9,17.0],[183.5,16.5]],null],[[[181.6,15.4],[182.3,16.2]],null],[[[179.8,19.0],[179.1,18.8],[178.6,18.2],[178.6,16.8],[180.3,15.5],[182.8,15.6]],null],[[[183.1,18.1],[181.2,16.5],[179.4,16.8],[179.2,17.3]],null],[[[179.7,21.3],[181.8,23.8],[181.8,24.4],[181.1,25.1]],null],[[[175.1,23.2],[176.4,24.2],[177.5,24.3],[178.6,23.0],[179.0,21.2]],null],[[[175.1,21.4],[174.1,21.7]],null],[[[178.2,21.0],[175.1,21.4],[174.2,20.6],[174.2,19.9]],null],[[[182.6,90.2],[182.2,89.6]],null],[[[178.1,90.2],[179.4,91.2],[182.6,90.2],[183.3,90.5]],null],[[[178.0,91.2],[179.1,92.0],[180.6,91.9],[181.6,92.5]],null],[[[180.9,84.5],[181.1,83.5]],null],[[[179.2,86.7],[180.9,84.5],[181.2,85.0]],null],[[[178.5,86.9],[178.4,85.5]],null],[[[174.9,84.5],[175.6,83.5],[176.6,83.2],[177.5,83.4],[178.2,84.3]],null],[[[173.9,86.9],[174.5,87.8]],null],[[[178.0,86.9],[175.8,86.1],[173.9,86.9],[173.3,86.3]],null],[[[160.2,99.3],[162.5,99.2],[164.2,98.9],[164.3,98.7],[160.2,98.2],[160.2,99.3]],null],[[[158.0,98.2],[158.1,99.3],[159.4,99.3],[159.5,98.2],[158.0,98.2]],null],[[[161.6,100.6],[162.9,100.1]],null],[[[157.2,99.6],[159.0,100.3],[161.6,100.6],[162.1,101.2],[161.6,102.2]],null],[[[159.8,104.1],[160.1,103.2],[159.4,101.8],[157.2,99.6],[156.1,99.4]],null],[[[157.2,103.0],[157.5,103.8],[158.1,104.2]],null],[[[156.1,99.4],[156.9,100.1],[157.3,101.8],[157.0,103.5],[156.3,103.4]],null],[[[161.9,97.3],[162.0,96.5],[161.6,95.5]],null],[[[156.2,98.5],[159.7,97.3],[162.5,97.1],[162.9,97.5]],null],[[[157.5,94.8],[157.5,94.0],[158.2,93.7]],null],[[[159.6,93.5],[160.3,94.5],[160.0,95.3],[156.2,98.5],[157.5,94.8],[156.3,93.7]],null],[[[165.3,105.1],[166.0,104.2],[166.8,104.0],[168.6,104.4],[169.6,105.2],[170.1,105.0],[170.3,104.4]],null],[[[164.4,105.3],[164.0,105.8]],null],[[[166.1,108.5],[166.1,109.2]],null],[[[165.3,105.1],[166.7,105.3],[167.3,105.7],[167.2,107.5],[166.6,108.3],[165.6,108.7],[164.9,108.6],[164.5,107.4]],null],[[[169.4,107.4],[169.2,108.1]],null],[[[169.6,105.2],[169.8,106.0]],null],[[[170.7,106.7],[169.9,107.6],[169.4,107.4],[167.8,104.7],[165.3,105.1]],null],[[[166.8,102.0],[164.5,103.5],[164.3,104.5],[164.4,105.3],[165.1,105.9],[165.7,106.2],[166.4,105.7]],null],[[[165.6,92.5],[165.7,93.5],[166.5,94.2],[167.8,94.2],[170.1,93.0],[170.1,92.1]],null],[[[167.1,90.1],[166.4,88.7],[166.8,88.2]],null],[[[169.7,90.7],[169.6,90.0],[168.6,89.3]],null],[[[165.6,92.5],[166.4,93.2],[167.4,93.3],[168.2,92.7],[169.1,91.0],[169.7,90.7],[170.6,91.2]],null],[[[170.1,93.0],[170.4,93.7]],null],[[[164.6,90.1],[165.5,89.3],[166.4,89.5],[167.5,90.8],[167.4,92.0],[166.8,92.9],[165.6,92.5]],null],[[[164.3,92.5],[163.9,91.7]],null],[[[165.6,95.6],[164.6,94.7],[164.3,92.5],[165.5,91.7],[166.4,92.0]],null],[[[376.0,353.8],[351.4,169.4]],null],[[[-90.8,-31.8],[-90.9,-33.2],[-162.7,-33.2],[-162.7,-31.6],[-90.8,-31.8]],null],[[[-90.7,36.2],[-92.0,36.0],[-91.5,32.9],[-90.7,31.3],[-88.6,29.8],[-86.4,29.1],[-86.1,-30.2],[-88.7,-30.2],[-88.7,-31.5],[-84.9,-31.4],[-85.1,30.2],[-87.2,30.9],[-90.0,33.2],[-90.7,36.2]],null],[[[-90.7,68.5],[-92.6,68.6],[-91.4,71.7],[-89.1,73.9],[-86.4,74.7],[-86.5,136.0],[-172.3,136.7],[-172.2,138.1],[-85.5,138.0],[-85.1,73.7],[-86.6,73.4],[-89.1,72.2],[-89.9,71.0],[-90.2,69.5],[-90.8,69.3],[-90.7,68.5]],null],[[[104.6,339.7],[104.6,336.3]],null],[[[105.5,339.7],[104.6,339.7]],null],[[[-201.2,140.7],[-200.0,74.7],[-208.2,71.7],[-213.5,66.7],[-233.2,66.6],[-233.3,61.8]],null],[[[-233.5,41.6],[-358.6,41.1]],null],[[[-233.3,61.8],[-358.7,61.9]],null],[[[-200.4,-33.1],[-200.0,29.6],[-203.4,30.3],[-207.0,32.1],[-209.7,33.7],[-213.0,36.8],[-233.4,37.2],[-233.5,41.6]],null],[[[209.9,553.0],[220.5,552.7],[219.9,540.9],[230.9,541.0],[231.1,533.2],[238.7,522.3]],null],[[[342.7,522.4],[350.6,534.4],[350.7,541.5],[359.2,541.1],[359.1,552.9],[378.5,553.0]],null],[[[-347.5,812.4],[-388.0,845.0]],null],[[[-393.5,845.0],[-392.7,813.6]],null],[[[295.3,563.3],[295.3,592.3],[300.5,593.1],[309.8,596.7],[317.4,602.1],[322.8,609.0],[327.0,616.8],[328.7,622.8],[328.4,691.0],[335.2,691.0],[335.2,708.5],[328.1,708.6],[327.9,717.1],[325.2,725.3],[320.6,732.9],[314.1,739.1],[306.5,743.4],[299.2,746.1],[294.1,746.7],[293.8,754.0],[301.4,753.1],[309.2,750.6],[316.3,746.7],[319.8,744.0],[324.3,738.9],[328.9,732.3],[331.4,727.3],[335.1,717.0],[338.5,716.5],[340.4,705.2],[351.7,705.9],[353.9,579.4],[346.4,563.4]],null],[[[237.1,563.2],[228.3,579.4],[228.1,708.4],[240.8,708.4],[240.7,716.9],[248.1,716.9],[249.2,724.2],[251.0,729.0],[254.7,735.2],[257.8,739.2],[262.1,743.7],[272.4,750.9],[282.0,753.8],[287.8,754.2],[288.0,746.8],[283.3,746.1],[277.0,744.3],[269.9,740.4],[263.5,734.9],[257.7,726.3],[254.6,716.9],[254.9,708.4],[248.1,708.4],[248.2,690.9],[254.9,690.7],[254.5,625.9],[255.9,618.4],[259.3,610.0],[265.3,603.1],[273.8,596.6],[283.2,592.9],[288.3,592.2],[288.3,563.3]],null],[[[261.0,489.7],[268.4,484.2],[268.2,481.0],[270.0,478.0],[272.4,476.4],[275.1,476.2],[277.5,478.0],[279.5,480.4],[280.1,481.8],[286.8,480.6]],null],[[[295.6,481.1],[302.6,481.8],[303.3,479.4],[304.5,477.8],[305.9,477.1],[308.0,476.8],[310.5,477.5],[312.0,478.5],[312.9,480.4],[313.3,482.3],[312.9,485.5],[320.1,489.7]],null],[[[240.8,517.5],[247.1,508.3],[245.1,505.9],[243.8,503.0],[243.9,500.4],[245.6,497.7],[247.7,496.4],[250.1,496.5],[253.2,499.2],[258.1,493.5]],null],[[[323.5,492.6],[328.8,497.7],[330.8,496.8],[332.6,496.7],[334.0,497.0],[335.3,497.9],[336.3,499.2],[337.0,501.0],[336.7,504.5],[335.8,506.0],[333.9,507.3],[336.3,515.1],[341.2,516.1]],null],[[[-80.5,625.6],[-85.7,628.7],[-84.8,630.7],[-82.1,629.3],[-79.1,626.9],[-80.5,625.6]],null],[[[-74.1,619.4],[-75.8,622.7],[-77.9,625.8],[-79.3,624.6],[-75.8,618.7],[-74.1,619.4]],null],[[[-74.1,609.5],[-74.0,612.1],[-74.6,616.1],[-72.9,616.6],[-72.4,609.2],[-74.1,609.5]],null],[[[-74.3,607.8],[-76.3,602.3],[-74.4,601.6],[-72.4,607.3],[-74.3,607.8]],null],[[[-92.0,591.7],[-89.6,585.9],[-79.8,589.1],[-82.2,595.3],[-79.8,597.3],[-76.9,600.6],[-75.6,599.7],[-80.2,594.9],[-78.0,588.1],[-90.8,584.0],[-93.1,590.2],[-99.5,591.2],[-99.1,592.8],[-94.8,591.8],[-92.0,591.7]],null],[[[-105.8,596.4],[-106.9,595.4],[-103.6,593.0],[-101.2,591.9],[-100.7,593.2],[-104.5,595.1],[-105.8,596.4]],null],[[[-110.9,603.2],[-107.6,598.0],[-108.8,597.1],[-110.5,599.3],[-112.3,602.6],[-110.9,603.2]],null],[[[-114.4,612.6],[-112.6,612.6],[-111.9,606.4],[-113.6,606.0],[-114.4,609.9],[-114.4,612.6]],null],[[[-111.9,621.2],[-110.3,620.4],[-111.6,617.9],[-112.3,614.8],[-114.1,615.0],[-113.6,617.2],[-111.9,621.2]],null],[[[-106.7,632.8],[-104.1,626.7],[-109.5,622.2],[-110.7,623.5],[-106.4,627.6],[-109.0,634.1],[-95.9,639.0],[-93.3,632.6],[-86.8,631.2],[-87.5,629.3],[-89.8,630.1],[-94.7,630.4],[-96.7,636.2],[-106.7,632.8]],null],[[[428.9,553.2],[430.0,553.2]],null],[[[430.0,562.7],[403.9,563.3],[430.0,760.6]],null],[[[377.4,361.5],[402.6,553.8],[420.9,552.7]],null],[[[408.2,437.6],[406.0,425.0],[394.0,427.2]],null],[[[288.3,563.3],[237.1,563.2]],null],[[[346.4,563.4],[295.3,563.3]],null],[[[93.7,551.7],[21.6,551.3]],null],[[[177.4,552.1],[101.1,552.2]],null],[[[83.5,561.9],[176.4,562.4]],null],[[[21.3,562.0],[76.7,561.9]],null]],"rows":[[[-191.9,453.9],[-191.3,373.1]],[[-192.4,542.0],[-192.1,458.4]],[[-191.0,179.7],[-191.8,336.8]],[[-177.9,359.7],[-100.7,360.2]],[[-214.6,349.6],[-293.0,349.4]],[[-201.6,336.6],[-201.1,179.5]],[[-176.8,350.0],[-107.5,350.5]],[[-297.6,349.7],[-379.6,349.3]],[[-97.6,360.1],[-46.0,360.5]],[[-202.5,542.2],[-201.9,373.3]],[[-379.5,359.3],[-215.2,359.7]],[[189.9,454.2],[191.0,375.2]],[[201.9,173.5],[200.1,337.8]],[[177.6,361.3],[98.9,360.5]],[[192.1,232.1],[192.0,173.7]],[[213.8,361.2],[231.6,361.2]],[[191.2,335.8],[192.0,235.8]],[[40.8,360.4],[94.9,360.5]],[[104.9,350.9],[177.3,351.2]],[[-389.5,-24.6],[-389.6,11.7]],[[-430.0,-55.8],[-389.1,-56.5],[-388.9,-49.6]],[[354.6,347.7],[331.2,168.7]],[[266.7,239.4],[279.2,238.6],[279.7,249.6]],[[266.8,242.0],[276.7,241.3],[277.1,249.8]],[[267.3,267.7],[277.2,268.0],[277.3,259.5]],[[262.9,270.3],[250.4,270.8],[250.2,259.8]],[[267.3,270.3],[279.8,270.6],[279.9,259.6]],[[262.8,267.8],[252.8,268.2],[252.7,259.7]],[[262.0,241.9],[252.1,242.1],[252.4,250.5]],[[262.0,239.4],[249.5,239.6],[249.9,250.6]],[[236.4,361.5],[285.8,361.9]],[[296.3,361.8],[345.8,362.1]],[[200.9,416.5],[200.0,375.4]],[[189.0,541.9],[189.8,459.1]],[[187.7,751.0],[187.9,698.0]],[[-213.7,552.4],[-379.7,552.3]],[[-25.8,552.6],[-97.8,552.3]],[[-24.3,562.6],[-149.3,562.4]],[[-102.7,552.6],[-181.8,552.1]],[[-182.0,562.1],[-152.7,562.0]],[[-378.9,561.9],[-213.5,562.3]],[[-203.8,764.6],[-202.8,572.8]],[[-192.9,572.6],[-193.8,766.6]],[[-92.9,812.7],[-91.1,945.4]],[[94.7,932.0],[91.3,793.9]],[[-105.0,994.2],[-150.0,994.7]],[[-125.6,965.1],[-150.0,965.3]],[[150.0,990.5],[98.3,990.9]],[[196.8,845.0],[197.0,815.6]],[[99.1,967.8],[150.0,967.4]],[[188.1,814.6],[187.7,845.0]],[[98.1,1001.9],[150.0,1001.4]],[[418.7,814.7],[422.4,845.0]],[[150.0,955.9],[87.0,956.4]],[[285.3,816.2],[285.4,845.0]],[[293.4,845.0],[293.5,817.3]],[[-150.0,957.2],[-142.1,957.2]],[[77.3,927.1],[74.1,819.9]],[[83.7,1049.2],[98.8,1060.0]],[[83.9,1060.0],[81.4,1058.2],[80.3,1060.0]],[[89.9,1038.3],[120.4,1060.0]],[[137.6,1060.0],[94.1,1029.2]],[[-192.9,821.7],[-193.0,845.0]],[[-81.1,1027.1],[-87.4,1011.7]],[[-202.5,845.0],[-202.4,818.5]],[[-391.9,790.7],[-392.0,561.6]],[[-64.3,1060.0],[-75.7,1038.3]],[[-368.1,845.0],[-332.0,816.4]],[[-406.5,558.8],[-408.0,845.0]],[[200.1,427.6],[199.3,541.9]],[[188.1,691.0],[188.8,611.9]],[[197.8,692.8],[197.4,747.5]],[[198.3,644.3],[197.8,686.1]],[[198.8,589.1],[199.0,573.6]],[[197.3,755.4],[197.1,779.3]],[[357.4,362.0],[350.9,362.0]],[[198.8,595.2],[198.3,637.7]],[[-76.6,1060.0],[-85.2,1043.8]],[[-138.0,957.0],[-124.2,956.7]],[[-146.0,1060.0],[-95.6,1025.7],[-103.4,1004.0],[-150.0,1004.5]],[[-105.0,1060.0],[-82.7,1044.6]],[[-93.9,1030.7],[-136.5,1060.0]],[[187.6,755.7],[187.4,779.6]],[[188.6,606.1],[188.7,573.0]],[[410.6,761.6],[383.6,560.6]],[[382.3,553.0],[357.4,362.0]]],"steps":[[[[-0.2,183.4],[-0.3,187.4]],"11","down"],[[[-298.1,113.7],[-310.6,114.0]],null,null],[[[-254.7,106.3],[-269.3,106.5]],"6","down"],[[[-254.4,119.2],[-269.0,119.5]],"6","down"],[[[-44.3,235.4],[-44.1,225.8]],"24","up"],[[[-334.0,5.1],[-336.8,5.2]],"6","down"],[[[196.4,-25.8],[196.4,-22.5]],"7","down"],[[[202.2,-25.7],[202.3,-22.4]],"7","down"],[[[189.7,132.7],[189.6,128.6]],null,null],[[[14.4,183.5],[14.4,187.0]],"11","down"],[[[-13.9,183.4],[-14.0,187.3]],"11","down"],[[[207.5,-36.3],[219.1,-37.1]],"6","down"],[[[207.4,-26.8],[219.1,-26.1]],"6","down"],[[[41.7,225.8],[41.6,234.9]],null,"down"],[[[90.5,-22.1],[94.2,-21.7]],"6","down"],[[[91.4,130.4],[93.5,128.2]],null,null],[[[85.4,-15.9],[85.5,-13.3]],"6","down"],[[[85.3,123.1],[85.2,120.8]],null,null],[[[88.6,-18.4],[91.9,-17.1]],"6","down"],[[[89.0,125.3],[91.4,123.2]],null,null],[[[86.2,52.9],[89.8,53.0]],null,"down"],[[[334.3,-34.3],[319.1,-34.4]],"34","up"],[[[-49.2,52.1],[-51.5,52.2]],"6","down"],[[[-89.3,-32.1],[-83.0,-32.4]],"14","up"],[[[-88.8,65.2],[-89.7,65.4],[-96.9,68.6]],"15","down"],[[[-49.2,62.5],[-51.4,65.4]],"6","down"],[[[86.2,43.1],[89.8,41.5],[90.8,41.1]],null,"down"],[[[45.4,62.2],[48.3,65.0]],"6","down"],[[[-25.1,62.4],[-25.1,65.3]],"6","down"],[[[-3.1,62.3],[-3.2,65.2]],"6","down"],[[[45.4,52.2],[48.2,52.1]],"6","down"],[[[-88.8,52.0],[-97.2,51.9]],"15","down"],[[[86.3,63.5],[89.7,63.9]],null,"down"],[[[-88.8,42.8],[-97.5,38.0]],"15","down"],[[[23.9,62.2],[23.8,65.1]],"6","down"],[[[217.1,142.0],[205.8,142.8]],null,null],[[[185.9,158.7],[181.4,158.6]],"11","up"],[[[294.9,142.5],[278.7,142.5]],"40","up"],[[[296.4,-34.1],[279.0,-33.9]],"39","up"],[[[312.6,142.8],[300.9,142.6]],"30","up"],[[[314.0,-34.3],[302.2,-34.2]],"30","up"],[[[333.3,143.1],[318.2,142.9]],"35","up"],[[[201.7,129.8],[201.6,133.0]],null,null],[[[-14.0,190.5],[-14.0,196.5]],"15","down"],[[[14.4,190.7],[14.4,196.6]],"15","down"],[[[-0.3,190.5],[-0.5,196.5]],"15","down"],[[[-103.8,607.8],[-106.9,606.7]],"3","up"],[[[-89.5,600.9],[-88.1,597.8]],"3","up"],[[[-82.5,615.3],[-79.4,616.2]],"3","up"],[[[-96.9,622.1],[-98.0,625.5]],"3","up"]],"retain":[[[154.6,215.9],[151.9,213.8],[148.9,212.1],[145.8,211.1],[142.7,210.6],[139.7,210.9],[136.8,211.8],[134.2,213.3],[132.0,215.4],[130.3,218.1],[129.0,221.1],[128.3,224.4],[128.1,227.8]],[[155.4,214.9],[152.4,212.5],[149.2,210.8],[145.8,209.7],[142.5,209.3],[139.3,209.6],[136.3,210.6],[133.5,212.2],[131.2,214.4],[129.3,217.2],[127.9,220.4],[127.0,223.9],[126.8,227.8]],[[156.4,213.6],[153.2,211.0],[149.8,209.2],[146.2,208.0],[142.5,207.6],[139.0,207.9],[135.7,209.0],[132.6,210.8],[130.1,213.2],[128.0,216.2],[126.5,219.7],[125.6,223.5],[125.3,227.7],[130.9,228.0]],[[152.7,218.2],[157.3,212.5],[153.9,209.9],[150.2,208.0],[146.3,206.7],[142.4,206.3],[138.6,206.6],[134.9,207.8],[131.6,209.7],[128.8,212.4],[126.5,215.6],[124.9,219.4],[123.9,223.4],[123.6,227.7],[125.3,227.7]],[[153.7,217.0],[149.0,213.7],[146.2,212.5],[144.1,212.1],[140.7,212.0],[138.9,212.5],[135.5,214.0],[134.0,215.2],[131.9,217.8],[131.0,219.6],[130.0,222.5],[129.5,227.9]],[[88.1,336.3],[88.8,261.3],[84.9,261.2],[85.0,256.9],[65.0,233.5],[47.7,233.4],[47.6,213.2],[32.0,194.7],[20.2,194.7],[20.0,184.3]],[[-90.8,335.1],[-90.6,260.7],[-86.8,260.7],[-86.8,256.9],[-67.4,233.6],[-50.8,233.5],[-50.8,213.7],[-35.0,194.9],[-23.2,194.7],[-23.1,183.7]]],"trees":[[-109.2,45.3,null,"needleleaved"],[-113.1,45.3,null,"needleleaved"],[-109.2,58.5,null,"needleleaved"],[-117.3,45.3,null,"needleleaved"],[-113.1,58.5,null,"needleleaved"],[-121.5,45.3,null,"needleleaved"],[-117.3,58.5,null,"needleleaved"],[-125.5,45.3,null,"needleleaved"],[-121.5,58.5,null,"needleleaved"],[-85.3,151.2,null,"needleleaved"],[-85.1,155.6,null,"needleleaved"],[-129.5,45.4,null,"needleleaved"],[-125.5,58.5,null,"needleleaved"],[-89.5,151.2,null,"needleleaved"],[-133.7,45.3,null,"needleleaved"],[-89.5,155.6,null,"needleleaved"],[-129.5,58.6,null,"needleleaved"],[-93.8,151.2,null,"needleleaved"],[-137.8,45.3,null,"needleleaved"],[-93.8,155.5,null,"needleleaved"],[-133.7,58.6,null,"needleleaved"],[-98.0,151.3,null,"needleleaved"],[-142.0,45.2,null,"needleleaved"],[-97.8,155.6,null,"needleleaved"],[-137.8,58.5,null,"needleleaved"],[-102.3,151.3,null,"needleleaved"],[-146.0,45.2,null,"needleleaved"],[-102.2,155.6,null,"needleleaved"],[-142.0,58.4,null,"needleleaved"],[-106.4,151.4,null,"needleleaved"],[-150.1,45.2,null,"needleleaved"],[-106.5,155.7,null,"needleleaved"],[-145.9,58.7,null,"needleleaved"],[-110.6,151.4,null,"needleleaved"],[-154.2,45.1,null,"needleleaved"],[-110.9,155.6,null,"needleleaved"],[-150.1,58.4,null,"needleleaved"],[-115.1,151.4,null,"needleleaved"],[-158.4,45.2,null,"needleleaved"],[-154.2,58.4,null,"needleleaved"],[-115.1,155.6,null,"needleleaved"],[-119.4,151.2,null,"needleleaved"],[-162.6,45.4,null,"needleleaved"],[-158.4,58.4,null,"needleleaved"],[-119.3,155.7,null,"needleleaved"],[-123.8,151.3,null,"needleleaved"],[-162.5,58.6,null,"needleleaved"],[-123.6,155.5,null,"needleleaved"],[-128.0,151.4,null,"needleleaved"],[-127.9,155.6,null,"needleleaved"],[-172.3,45.1,null,"needleleaved"],[-132.2,151.4,null,"needleleaved"],[-132.3,155.6,null,"needleleaved"],[-172.4,58.4,null,"needleleaved"],[-177.5,45.3,null,"needleleaved"],[-136.5,151.4,null,"needleleaved"],[-136.6,155.6,null,"needleleaved"],[-177.6,58.6,null,"needleleaved"],[-140.8,151.4,null,"needleleaved"],[-141.0,155.8,null,"needleleaved"],[-145.1,151.4,null,"needleleaved"],[-145.2,155.7,null,"needleleaved"],[-149.4,151.3,null,"needleleaved"],[-149.3,155.6,null,"needleleaved"],[-153.6,151.3,null,"needleleaved"],[-153.5,155.7,null,"needleleaved"],[-157.9,151.4,null,"needleleaved"],[-157.7,155.6,null,"needleleaved"],[-162.3,151.3,null,"needleleaved"],[-162.1,155.7,null,"needleleaved"],[-166.7,151.4,null,"needleleaved"],[-166.4,155.6,null,"needleleaved"],[-170.9,151.4,null,"needleleaved"],[-170.7,155.7,null,"needleleaved"],[-175.3,151.4,null,"needleleaved"],[-174.9,155.8,null,"needleleaved"],[-179.5,151.4,null,"needleleaved"],[-179.2,155.9,null,"needleleaved"],[-249.2,45.8,null,"needleleaved"],[-253.7,45.8,null,"needleleaved"],[-249.3,57.3,null,"needleleaved"],[-258.2,45.8,null,"needleleaved"],[-253.9,57.2,null,"needleleaved"],[-258.4,57.2,null,"needleleaved"],[-268.1,45.9,null,"needleleaved"],[-272.7,45.9,null,"needleleaved"],[-268.3,57.4,null,"needleleaved"],[-277.3,45.9,null,"needleleaved"],[-272.8,57.4,null,"needleleaved"],[-277.4,57.3,null,"needleleaved"],[-287.1,45.8,null,"needleleaved"],[-291.6,45.8,null,"needleleaved"],[-287.3,57.3,null,"needleleaved"],[-296.2,45.7,null,"needleleaved"],[-291.8,57.3,null,"needleleaved"],[-296.4,57.2,null,"needleleaved"],[-306.0,45.8,null,"needleleaved"],[-310.5,45.9,null,"needleleaved"],[-306.2,57.2,null,"needleleaved"],[-315.2,45.8,null,"needleleaved"],[-310.7,57.3,null,"needleleaved"],[-315.3,57.2,null,"needleleaved"],[-324.9,45.7,null,"needleleaved"],[-329.4,45.7,null,"needleleaved"],[-325.0,57.1,null,"needleleaved"],[-333.9,45.6,null,"needleleaved"],[-329.5,57.2,null,"needleleaved"],[-334.1,57.1,null,"needleleaved"],[-343.8,45.7,null,"needleleaved"],[-348.3,45.6,null,"needleleaved"],[-344.0,57.2,null,"needleleaved"],[-352.8,45.7,null,"needleleaved"],[-348.5,57.1,null,"needleleaved"],[-353.0,57.2,null,"needleleaved"],[378.9,3.5,null,"Cupressus sempervirens"],[379.1,37.2,null,"Cupressus sempervirens"],[353.4,3.4,null,"Cupressus sempervirens"],[378.5,72.3,null,"Cupressus sempervirens"],[353.5,36.8,null,"Cupressus sempervirens"],[378.3,105.8,null,"Cupressus sempervirens"],[328.6,3.6,null,"Cupressus sempervirens"],[352.4,72.5,null,"Cupressus sempervirens"],[328.9,36.9,null,"Cupressus sempervirens"],[352.6,106.0,null,"Cupressus sempervirens"],[328.6,72.0,null,"Cupressus sempervirens"],[328.6,106.1,null,"Cupressus sempervirens"],[282.4,3.1,null,"Cupressus sempervirens"],[260.6,3.1,null,"Cupressus sempervirens"],[281.5,105.7,null,"Cupressus sempervirens"],[235.4,3.0,null,"Cupressus sempervirens"],[235.2,36.5,null,"Cupressus sempervirens"],[259.7,106.0,null,"Cupressus sempervirens"],[235.0,71.8,null,"Cupressus sempervirens"],[234.8,105.4,null,"Cupressus sempervirens"],[170.9,41.7,"2","needleleaved"],[166.1,41.7,"2","needleleaved"],[170.8,65.3,"2","needleleaved"],[161.2,41.8,"2","needleleaved"],[166.0,65.2,"2","needleleaved"],[156.5,41.8,"2","needleleaved"],[151.7,41.7,"2","needleleaved"],[161.1,65.4,"2","needleleaved"],[156.4,65.3,"2","needleleaved"],[146.7,41.7,"2","needleleaved"],[151.6,65.2,"2","needleleaved"],[142.0,41.5,"2","needleleaved"],[137.4,41.4,"2","needleleaved"],[146.6,65.2,"2","needleleaved"],[142.0,65.0,"2","needleleaved"],[132.4,41.6,"2","needleleaved"],[137.3,64.9,"2","needleleaved"],[127.6,41.5,"2","needleleaved"],[123.0,41.5,"2","needleleaved"],[132.3,65.1,"2","needleleaved"],[118.2,41.3,"2","needleleaved"],[127.5,65.1,"2","needleleaved"],[123.0,65.1,"2","needleleaved"],[113.2,41.3,"2","needleleaved"],[118.1,64.8,"2","needleleaved"],[108.1,41.3,"2","needleleaved"],[113.1,64.8,"2","needleleaved"],[103.4,41.2,"2","needleleaved"],[98.6,41.1,"2","needleleaved"],[108.0,64.9,"2","needleleaved"],[103.3,64.7,"2","needleleaved"],[98.5,64.7,"2","needleleaved"],[-38.5,350.4,null,"needleleaved"],[-70.9,270.2,null,"needleleaved"],[-80.3,247.2,null,"needleleaved"],[-94.3,214.7,null,""],[-31.1,350.4,null,"needleleaved"],[89.6,261.0,null,"needleleaved"],[89.5,264.9,null,"needleleaved"],[86.0,256.8,null,"needleleaved"],[89.6,269.0,null,"needleleaved"],[83.3,253.5,null,"needleleaved"],[72.3,326.3,null,"needleleaved"],[85.8,260.2,null,"needleleaved"],[80.9,250.7,null,"needleleaved"],[89.3,272.7,null,"needleleaved"],[78.2,247.5,null,"needleleaved"],[89.4,276.8,null,"needleleaved"],[75.8,244.8,null,"needleleaved"],[89.4,280.9,null,"needleleaved"],[73.2,241.6,null,"needleleaved"],[70.7,238.7,null,"needleleaved"],[89.2,285.1,null,"needleleaved"],[68.0,235.6,null,"needleleaved"],[89.3,289.0,null,"needleleaved"],[65.4,232.8,null,"needleleaved"],[89.2,292.9,null,"needleleaved"],[89.3,297.2,null,"needleleaved"],[89.1,301.3,null,"needleleaved"],[61.0,232.5,null,"needleleaved"],[89.1,305.3,null,"needleleaved"],[89.1,309.3,null,"needleleaved"],[56.7,232.3,null,"needleleaved"],[72.4,271.9,null,"needleleaved"],[89.1,313.6,null,"needleleaved"],[48.4,212.9,null,"needleleaved"],[45.9,209.6,null,"needleleaved"],[72.3,275.6,null,"needleleaved"],[48.3,216.7,null,"needleleaved"],[88.9,317.9,null,"needleleaved"],[67.3,264.1,null,"needleleaved"],[65.6,260.9,null,"needleleaved"],[68.2,267.8,null,"needleleaved"],[72.4,279.6,null,"needleleaved"],[42.9,206.4,null,"needleleaved"],[63.4,257.7,null,"needleleaved"],[89.0,321.7,null,"needleleaved"],[48.4,220.7,null,"needleleaved"],[68.8,271.9,null,"needleleaved"],[52.6,232.5,null,"needleleaved"],[40.4,203.2,null,"needleleaved"],[72.3,283.6,null,"needleleaved"],[48.4,224.6,null,"needleleaved"],[60.5,255.1,null,"needleleaved"],[88.9,326.0,null,"needleleaved"],[37.6,200.1,null,"needleleaved"],[72.4,287.5,null,"needleleaved"],[48.6,228.4,null,"needleleaved"],[88.9,330.1,null,"needleleaved"],[57.5,252.8,null,"needleleaved"],[35.1,197.2,null,"needleleaved"],[66.0,274.5,null,""],[48.8,232.5,null,"needleleaved"],[72.3,291.4,null,"needleleaved"],[88.9,334.1,null,"needleleaved"],[53.6,246.9,null,"needleleaved"],[32.3,193.8,null,"needleleaved"],[72.5,295.2,null,"needleleaved"],[53.7,251.3,null,"needleleaved"],[72.4,299.2,null,"needleleaved"],[50.0,246.9,null,"needleleaved"],[72.3,303.0,null,"needleleaved"],[27.9,193.9,null,"needleleaved"],[72.5,306.9,null,"needleleaved"],[46.6,246.8,null,"needleleaved"],[72.2,310.7,null,"needleleaved"],[20.8,183.4,null,"needleleaved"],[24.6,193.7,null,"needleleaved"],[72.3,314.6,null,"needleleaved"],[36.4,225.5,null,"needleleaved"],[20.9,186.9,null,"needleleaved"],[20.7,190.2,null,"needleleaved"],[72.2,318.6,null,"needleleaved"],[-74.1,191.3,null,""],[-53.1,247.0,null,"needleleaved"],[42.6,246.8,null,"needleleaved"],[21.0,193.5,null,"needleleaved"],[72.3,322.2,null,"needleleaved"],[72.3,338.1,null,"needleleaved"],[35.6,246.9,null,"needleleaved"],[22.8,216.7,null,"needleleaved"],[35.6,250.5,null,"needleleaved"],[39.3,246.8,null,"needleleaved"],[72.2,330.2,null,"needleleaved"],[28.6,222.2,null,"needleleaved"],[72.3,334.0,null,"needleleaved"],[26.1,219.4,null,"needleleaved"],[35.6,253.7,null,"needleleaved"],[19.6,214.8,null,"needleleaved"],[32.4,253.6,null,"needleleaved"],[16.1,213.0,null,"needleleaved"],[66.2,341.1,null,"broadleaved"],[29.9,253.7,null,"needleleaved"],[12.3,211.7,null,"needleleaved"],[28.3,257.0,null,"needleleaved"],[8.8,210.6,null,"needleleaved"],[26.0,259.5,null,"needleleaved"],[4.9,210.1,null,"needleleaved"],[60.2,350.7,null,"needleleaved"],[23.4,261.9,null,"needleleaved"],[0.7,209.7,null,"needleleaved"],[56.6,350.7,null,"needleleaved"],[20.7,263.7,null,"needleleaved"],[-24.7,183.7,null,"needleleaved"],[41.9,350.7,null,"needleleaved"],[-24.7,187.1,null,"needleleaved"],[-3.5,209.8,null,"needleleaved"],[52.9,350.7,null,"needleleaved"],[17.3,265.5,null,"needleleaved"],[-7.0,210.1,null,"needleleaved"],[49.4,350.7,null,"needleleaved"],[14.3,266.9,null,"needleleaved"],[14.1,271.2,null,"needleleaved"],[45.5,350.7,null,"needleleaved"],[-11.3,210.7,null,"needleleaved"],[11.5,271.2,null,"needleleaved"],[8.4,291.5,null,"broadleaved"],[-22.8,214.4,null,"needleleaved"],[31.4,350.6,null,"needleleaved"],[-31.8,193.8,null,"needleleaved"],[8.3,300.3,null,"broadleaved"],[28.0,350.6,null,"needleleaved"],[-35.2,193.8,null,"needleleaved"],[-26.1,216.7,null,"needleleaved"],[8.5,309.3,null,"broadleaved"],[24.0,350.6,null,"needleleaved"],[-29.1,219.0,null,"needleleaved"],[-38.1,196.9,null,"needleleaved"],[8.5,318.1,null,"broadleaved"],[20.7,350.6,null,"needleleaved"],[-31.8,221.9,null,"needleleaved"],[16.0,341.3,null,"needleleaved"],[-41.1,200.2,null,"needleleaved"],[8.8,326.9,null,"broadleaved"],[-14.3,270.6,null,"needleleaved"],[-16.9,266.9,null,"needleleaved"],[-11.2,282.5,null,"broadleaved"],[-43.8,203.5,null,"needleleaved"],[-17.2,270.7,null,"needleleaved"],[8.6,335.4,null,"broadleaved"],[-20.5,265.7,null,"needleleaved"],[-11.1,290.8,null,"broadleaved"],[-46.4,206.9,null,"needleleaved"],[-39.5,225.5,null,"needleleaved"],[-24.0,264.2,null,"needleleaved"],[-39.7,226.5,null,"needleleaved"],[-11.0,300.1,null,"broadleaved"],[-65.7,165.3,null,""],[-26.9,261.8,null,"needleleaved"],[-15.1,211.4,null,"needleleaved"],[-24.4,190.4,null,"needleleaved"],[-24.4,193.6,null,"needleleaved"],[38.5,350.7,null,"needleleaved"],[-19.1,212.8,null,"needleleaved"],[8.2,282.9,null,"broadleaved"],[35.0,350.6,null,"needleleaved"],[-28.1,193.6,null,"needleleaved"],[-65.7,169.0,null,""],[-29.7,259.5,null,"needleleaved"],[-49.6,210.1,null,"needleleaved"],[-65.6,172.8,null,""],[-11.0,308.6,null,"broadleaved"],[-31.8,257.0,null,"needleleaved"],[-33.6,254.0,null,"needleleaved"],[-65.6,177.0,null,""],[-52.1,213.3,null,"needleleaved"],[-65.7,180.7,null,""],[-11.1,317.6,null,"broadleaved"],[-37.0,253.8,null,"needleleaved"],[-39.9,246.8,null,"needleleaved"],[-52.2,217.2,null,"needleleaved"],[-65.5,184.2,null,""],[-39.9,250.3,null,"needleleaved"],[-51.9,221.2,null,"needleleaved"],[-39.9,253.7,null,"needleleaved"],[-11.0,326.5,null,"broadleaved"],[-52.1,224.9,null,"needleleaved"],[-43.4,246.9,null,"needleleaved"],[-52.1,232.3,null,"needleleaved"],[-11.1,335.8,null,"broadleaved"],[-47.0,246.9,null,"needleleaved"],[-70.8,189.3,null,""],[-52.0,228.7,null,"needleleaved"],[-70.6,184.3,null,""],[-49.8,247.0,null,"needleleaved"],[-55.9,232.5,null,"needleleaved"],[-59.8,232.5,null,"needleleaved"],[-77.4,193.7,null,""],[-18.7,341.2,null,"needleleaved"],[-56.6,247.1,null,"needleleaved"],[-60.2,252.8,null,"needleleaved"],[-83.0,198.9,null,""],[-63.9,232.5,null,"needleleaved"],[-56.6,251.1,null,"needleleaved"],[-80.3,196.2,null,""],[-68.0,232.5,null,"needleleaved"],[-56.0,350.3,null,"needleleaved"],[-75.0,305.2,null,"needleleaved"],[-91.8,264.5,null,"needleleaved"],[-75.0,309.6,null,"needleleaved"],[-91.8,268.6,null,"needleleaved"],[-106.7,233.8,null,""],[-60.0,350.3,null,"needleleaved"],[-75.0,313.7,null,"needleleaved"],[-91.8,272.4,null,"needleleaved"],[-106.4,237.7,null,""],[-75.0,317.4,null,"needleleaved"],[-91.8,276.5,null,"needleleaved"],[-106.4,241.3,null,""],[-63.3,350.3,null,"needleleaved"],[-75.1,321.4,null,"needleleaved"],[-91.8,280.6,null,"needleleaved"],[-106.6,245.1,null,""],[-68.2,340.7,null,"needleleaved"],[-75.1,325.3,null,"needleleaved"],[-91.8,284.6,null,"needleleaved"],[-106.5,248.8,null,""],[-75.1,329.2,null,"needleleaved"],[-91.9,288.6,null,"needleleaved"],[-106.5,252.7,null,""],[-75.1,333.3,null,"needleleaved"],[-91.9,292.6,null,"needleleaved"],[-106.4,256.7,null,""],[-75.2,337.5,null,"needleleaved"],[-91.9,296.8,null,"needleleaved"],[-106.3,261.1,null,""],[-91.9,300.7,null,"needleleaved"],[-106.4,265.3,null,""],[-91.9,304.7,null,"needleleaved"],[-106.4,269.6,null,""],[-91.9,309.0,null,"needleleaved"],[-106.5,274.0,null,""],[-92.0,313.2,null,"needleleaved"],[-106.5,277.9,null,""],[-92.0,317.0,null,"needleleaved"],[-106.5,282.0,null,""],[-92.0,321.2,null,"needleleaved"],[-106.4,285.9,null,""],[-92.0,325.4,null,"needleleaved"],[-106.3,289.9,null,""],[-92.0,329.4,null,"needleleaved"],[-106.5,293.9,null,""],[-106.3,297.9,null,""],[-92.0,333.5,null,"needleleaved"],[-106.5,301.9,null,""],[-23.8,350.5,null,"needleleaved"],[-63.0,254.9,null,"needleleaved"],[-70.9,235.7,null,"needleleaved"],[-85.6,202.0,null,""],[-27.4,350.4,null,"needleleaved"],[-65.4,257.5,null,"needleleaved"],[-73.4,238.3,null,"needleleaved"],[-88.0,205.0,null,""],[-67.6,260.4,null,"needleleaved"],[-75.4,241.4,null,"needleleaved"],[-90.3,208.1,null,""],[-69.3,263.4,null,"needleleaved"],[-34.6,350.4,null,"needleleaved"],[-78.2,244.4,null,"needleleaved"],[-92.3,211.5,null,""],[-70.4,266.7,null,"needleleaved"],[-96.1,218.5,null,""],[-42.1,350.4,null,"needleleaved"],[-74.7,270.1,null,"needleleaved"],[-82.8,250.2,null,"needleleaved"],[-74.8,274.1,null,"needleleaved"],[-45.5,350.4,null,"needleleaved"],[-74.8,277.9,null,"needleleaved"],[-97.7,222.1,null,""],[-85.5,253.2,null,"needleleaved"],[-74.8,282.0,null,"needleleaved"],[-74.8,285.7,null,"needleleaved"],[-49.0,350.3,null,"needleleaved"],[-99.4,226.2,null,""],[-87.9,255.9,null,"needleleaved"],[-74.9,289.8,null,"needleleaved"],[-88.0,259.6,null,"needleleaved"],[-74.9,293.7,null,"needleleaved"],[-52.6,350.3,null,"needleleaved"],[-101.0,230.1,null,""],[-74.9,297.6,null,"needleleaved"],[-91.5,260.3,null,"needleleaved"],[-74.9,301.7,null,"needleleaved"],[-102.4,233.7,null,""],[-106.5,305.9,null,""],[-106.3,309.8,null,""],[-106.5,314.0,null,""],[-106.5,317.9,null,""],[-106.4,322.1,null,""],[-106.4,325.9,null,""],[-106.6,329.8,null,""],[-106.4,334.0,null,""],[-106.4,338.1,null,""],[105.0,233.6,null,""],[105.0,237.3,null,""],[104.9,241.4,null,""],[100.9,233.4,null,""],[99.3,229.6,null,""],[97.8,225.9,null,""],[96.1,222.1,null,""],[94.2,218.5,null,""],[104.9,245.2,null,""],[92.2,214.8,null,""],[90.2,211.2,null,""],[104.9,249.1,null,""],[88.1,207.9,null,""],[85.8,204.8,null,""],[104.8,252.9,null,""],[83.4,201.7,null,""],[104.8,256.8,null,""],[80.3,198.8,null,""],[104.7,261.4,null,""],[77.3,195.9,null,""],[104.7,265.5,null,""],[73.9,193.3,null,""],[104.7,270.0,null,""],[104.6,274.2,null,""],[70.5,190.8,null,""],[104.6,278.4,null,""],[104.5,282.6,null,""],[66.7,188.6,null,""],[104.5,286.5,null,""],[62.2,184.4,null,""],[104.5,290.5,null,""],[104.4,294.6,null,""],[104.4,298.5,null,""],[104.3,302.6,null,""],[104.3,306.5,null,""],[104.3,310.5,null,""],[104.2,314.9,null,""],[104.2,318.8,null,""],[104.2,322.6,null,""],[104.1,326.7,null,""],[104.1,330.7,null,""],[104.0,334.6,null,""],[114.8,92.3,"2","needleleaved"],[114.7,103.9,"2","needleleaved"],[154.8,92.9,"2","needleleaved"],[154.4,104.3,"2","needleleaved"],[98.4,33.9,"2","needleleaved"],[94.8,25.1,"2","needleleaved"],[89.6,12.9,"2","needleleaved"],[89.9,3.1,"2","needleleaved"],[94.7,-9.3,"2","needleleaved"],[140.6,-11.6,"2","needleleaved"],[129.6,-11.7,"2","needleleaved"],[119.8,-5.9,"2","needleleaved"],[115.1,2.4,"2","needleleaved"],[115.0,13.9,"2","needleleaved"],[119.6,22.2,"2","needleleaved"],[129.3,27.9,"2","needleleaved"],[140.3,27.7,"2","needleleaved"],[149.9,22.1,"2","needleleaved"],[171.1,34.5,"2","needleleaved"],[155.0,13.7,"2","needleleaved"],[154.7,2.4,"2","needleleaved"],[171.3,-18.1,"2","needleleaved"],[180.2,-12.2,"2","needleleaved"],[184.2,2.3,"2","needleleaved"],[184.3,14.4,"2","needleleaved"],[179.3,27.9,"2","needleleaved"],[150.2,-6.0,"2","needleleaved"],[98.8,-18.2,"2","needleleaved"],[94.2,80.4,"2","needleleaved"],[89.2,93.7,"2","needleleaved"],[89.4,102.5,"2","needleleaved"],[93.9,115.4,"2","needleleaved"],[98.2,124.5,"2","needleleaved"],[119.4,112.7,"2","needleleaved"],[129.0,118.4,"2","needleleaved"],[139.8,118.4,"2","needleleaved"],[149.5,112.8,"2","needleleaved"],[170.9,125.1,"2","needleleaved"],[178.7,118.5,"2","needleleaved"],[183.2,105.0,"2","needleleaved"],[183.1,93.3,"2","needleleaved"],[179.1,79.3,"2","needleleaved"],[171.2,72.6,"2","needleleaved"],[150.1,84.5,"2","needleleaved"],[140.3,78.4,"2","needleleaved"],[119.5,84.3,"2","needleleaved"],[129.6,78.3,"2","needleleaved"],[98.5,71.9,"2","needleleaved"],[281.4,250.9,"33","Pinus nigra 'Korsa'"],[-90.4,969.9,null,"broadleaved"],[-89.8,993.9,null,"broadleaved"],[-105.4,970.3,null,"broadleaved"],[-112.4,958.4,null,"broadleaved"],[-111.5,970.3,null,"broadleaved"],[240.5,646.0,"25","Fagus sylvatica"],[240.6,638.5,"25","Fagus sylvatica"],[273.9,631.9,"20","Platanus × hispanica"],[268.4,664.4,null,""],[262.7,694.5,null,""],[297.5,737.1,null,""],[281.7,737.3,null,""],[272.1,731.1,null,""],[263.2,705.2,null,""],[266.8,713.5,null,""],[274.2,690.9,null,""],[273.0,675.1,null,""],[313.7,685.6,null,""],[303.8,718.6,null,""],[306.0,733.5,null,""],[316.5,719.6,null,""],[315.4,700.4,null,""],[311.6,670.6,null,""],[283.1,602.1,null,""],[302.0,601.4,null,""],[312.6,608.8,"15","Fagus sylvatica"],[308.7,632.2,null,""],[308.4,648.8,null,""],[240.0,675.6,null,"Sequoia sempervirens"]],"steps_a":[[[-51.4,65.4],[-51.5,52.2],[-51.5,40.2],[-49.2,40.1],[-49.2,52.1],[-49.2,62.5],[-51.4,65.4]],[[-51.4,65.4],[-25.1,65.3],[-3.2,65.2],[23.8,65.1],[48.3,65.0],[45.4,62.2],[23.9,62.2],[-3.1,62.3],[-25.1,62.4],[-49.2,62.5],[-51.4,65.4]],[[45.4,62.2],[48.3,65.0],[48.2,52.1],[48.2,39.9],[45.3,40.0],[45.4,52.2],[45.4,62.2]]],"levels":{"x0":-440,"z0":-460,"step":20,"nx":45,"nz":78,"ref":139.0,"h":"-8.8 -8.8 -8.7 -8.7 -8.8 -8.6 -8.4 -8.0 -7.6 -7.1 -6.6 -6.3 -6.0 -6.0 -6.0 -6.2 -6.5 -6.7 -7.0 -7.4 -7.8 -8.2 -8.6 -8.7 -8.7 -8.5 -8.2 -7.9 -7.7 -7.7 -7.8 -8.0 -8.3 -8.7 -8.8 -8.9 -8.9 -9.0 -9.0 -9.1 -9.2 -9.1 -9.2 -9.3 -10.0 -9.4 -9.5 -9.5 -9.6 -9.6 -9.4 -9.0 -8.6 -8.0 -7.4 -6.7 -6.4 -6.1 -6.1 -6.1 -6.3 -6.5 -6.8 -7.1 -7.6 -8.2 -8.7 -9.0 -9.1 -9.0 -8.7 -8.4 -8.0 -7.9 -7.9 -8.1 -8.3 -8.5 -8.7 -8.8 -8.9 -8.9 -8.9 -8.9 -8.9 -9.0 -9.0 -9.2 -9.6 -10.6 -10.1 -10.2 -10.2 -10.2 -10.1 -9.9 -9.5 -8.9 -8.1 -7.3 -6.8 -6.5 -6.2 -6.1 -6.1 -6.2 -6.5 -6.7 -7.1 -7.8 -8.4 -8.9 -9.2 -9.4 -9.3 -8.9 -8.5 -8.2 -8.1 -8.1 -8.3 -8.5 -8.7 -8.8 -8.9 -8.9 -8.9 -8.9 -8.9 -8.9 -9.0 -9.1 -9.4 -10.1 -11.1 -10.8 -10.8 -10.7 -10.7 -10.5 -10.2 -9.6 -8.8 -7.9 -7.1 -6.7 -6.5 -6.3 -6.2 -6.1 -6.2 -6.4 -6.7 -7.1 -7.8 -8.5 -8.9 -9.2 -9.4 -9.4 -9.1 -8.7 -8.3 -8.2 -8.3 -8.5 -8.6 -8.7 -8.8 -8.9 -8.9 -8.9 -8.9 -8.9 -8.9 -9.0 -9.2 -9.6 -10.4 -11.4 -11.5 -11.4 -11.3 -11.1 -10.7 -10.2 -9.5 -8.8 -7.9 -7.2 -6.8 -6.6 -6.4 -6.2 -6.1 -6.2 -6.3 -6.6 -7.1 -7.7 -8.4 -8.8 -9.1 -9.3 -9.3 -9.0 -8.7 -8.5 -8.4 -8.5 -8.6 -8.7 -8.8 -8.9 -9.0 -9.0 -9.0 -9.0 -9.0 -9.0 -9.1 -9.3 -9.7 -10.5 -11.4 -12.3 -12.2 -12.1 -11.7 -11.1 -10.2 -9.5 -8.7 -8.1 -7.7 -7.2 -6.8 -6.5 -6.3 -6.2 -6.2 -6.3 -6.7 -7.2 -7.7 -8.4 -8.8 -9.0 -9.1 -9.0 -8.8 -8.6 -8.4 -8.5 -8.5 -8.6 -8.8 -8.9 -9.0 -9.2 -9.3 -9.2 -9.1 -9.0 -9.0 -9.1 -9.4 -9.8 -10.5 -11.5 -13.0 -12.9 -12.9 -12.3 -11.4 -10.4 -9.6 -9.0 -8.6 -8.1 -7.6 -7.1 -6.7 -6.4 -6.3 -6.3 -6.4 -6.5 -7.0 -7.5 -8.0 -8.5 -8.9 -9.1 -9.1 -8.8 -8.5 -8.3 -8.3 -8.4 -8.5 -8.7 -8.8 -9.1 -9.3 -9.4 -9.4 -9.2 -9.0 -9.0 -9.1 -9.4 -9.8 -10.5 -11.6 -13.4 -13.2 -12.9 -12.1 -11.2 -10.4 -9.7 -9.2 -8.9 -8.6 -8.0 -7.5 -7.0 -6.5 -6.1 -5.9 -5.7 -5.7 -6.1 -6.6 -7.3 -8.3 -9.0 -9.2 -9.1 -8.7 -8.4 -8.1 -7.9 -8.0 -8.2 -8.3 -8.5 -8.8 -9.1 -9.3 -9.3 -9.1 -9.0 -8.9 -9.0 -9.3 -9.7 -10.4 -11.5 -13.3 -12.9 -12.2 -11.5 -10.7 -10.1 -9.6 -9.3 -9.0 -8.7 -8.2 -7.7 -6.8 -6.0 -5.1 -4.5 -4.1 -4.1 -4.6 -5.3 -6.5 -7.9 -8.7 -9.2 -9.0 -8.4 -7.9 -7.5 -7.2 -7.2 -7.1 -7.1 -7.2 -7.7 -8.2 -8.7 -8.9 -9.0 -8.9 -8.8 -8.9 -9.2 -9.6 -10.1 -11.0 -12.9 -12.2 -11.5 -10.8 -10.2 -9.7 -9.3 -8.9 -8.7 -8.4 -7.8 -6.9 -5.7 -4.4 -3.2 -2.5 -2.3 -2.4 -2.7 -3.7 -5.2 -6.6 -7.8 -8.4 -8.2 -7.8 -7.3 -6.8 -6.2 -5.7 -5.2 -5.1 -5.3 -5.8 -6.7 -7.6 -8.1 -8.5 -8.6 -8.6 -8.7 -9.0 -9.5 -9.8 -10.5 -12.3 -11.4 -10.6 -10.0 -9.5 -9.1 -8.7 -8.2 -7.9 -7.3 -6.5 -5.2 -3.8 -2.6 -1.5 -0.9 -0.7 -0.6 -0.7 -1.8 -3.1 -4.6 -6.0 -6.5 -6.5 -6.5 -6.4 -5.7 -4.7 -3.8 -3.1 -3.1 -3.4 -4.0 -5.0 -6.1 -7.0 -7.7 -7.9 -8.2 -8.6 -8.9 -9.4 -9.8 -10.2 -11.5 -10.6 -9.8 -9.4 -9.0 -8.5 -8.1 -7.6 -6.9 -5.8 -4.5 -3.1 -1.9 -0.9 -0.1 0.4 0.7 1.1 1.2 0.5 -0.7 -2.4 -3.6 -4.2 -4.4 -4.6 -4.7 -4.2 -3.2 -2.1 -1.4 -1.5 -2.0 -2.8 -3.6 -4.4 -5.5 -6.4 -7.1 -7.7 -8.2 -8.9 -9.5 -9.9 -10.1 -10.8 -9.8 -9.2 -8.9 -8.6 -8.1 -7.7 -7.1 -6.0 -4.5 -2.6 -0.8 0.3 1.0 1.5 2.1 2.4 2.7 2.8 2.5 1.5 0.3 -0.8 -1.7 -2.2 -2.4 -2.6 -2.4 -1.7 -0.6 -0.0 -0.1 -0.6 -1.5 -2.2 -3.1 -4.2 -5.1 -6.2 -7.0 -7.8 -8.8 -9.7 -10.1 -10.3 -10.0 -9.3 -8.9 -8.7 -8.4 -8.0 -7.5 -6.6 -5.2 -3.2 -1.0 1.1 2.6 3.2 3.5 3.8 4.3 4.6 4.6 4.1 3.3 2.5 1.8 1.0 -0.0 -0.6 -0.7 -0.5 0.0 0.7 1.2 1.3 0.9 0.1 -0.8 -1.9 -2.9 -4.0 -5.1 -6.1 -7.2 -8.5 -9.7 -10.6 -10.8 -9.2 -8.9 -8.7 -8.6 -8.3 -8.0 -7.4 -6.3 -4.5 -1.8 1.1 3.9 5.6 6.4 6.7 6.8 6.9 6.8 6.7 6.1 5.2 4.5 4.1 3.2 2.0 1.4 1.3 1.4 1.5 1.8 2.2 2.5 2.3 1.7 0.6 -0.5 -1.5 -2.5 -3.8 -5.0 -6.4 -8.1 -9.7 -10.8 -11.3 -8.6 -8.6 -8.7 -8.7 -8.5 -8.2 -7.5 -5.8 -3.3 0.1 4.0 7.3 9.4 10.7 11.1 10.7 9.8 9.1 8.8 8.2 7.4 6.7 6.1 5.0 4.0 3.5 3.4 3.2 3.1 3.1 3.2 3.5 3.5 2.7 1.6 0.5 -0.5 -1.4 -2.7 -4.0 -5.8 -7.9 -9.8 -11.1 -11.8 -8.5 -8.7 -9.1 -9.2 -9.1 -8.6 -7.4 -5.3 -1.9 2.4 6.7 10.0 12.1 13.3 13.5 12.8 11.3 10.4 10.3 10.2 9.7 8.9 7.8 6.8 6.0 5.5 5.2 5.1 5.0 4.7 4.4 4.3 4.1 3.7 2.9 1.9 0.9 0.0 -1.5 -3.5 -6.0 -8.4 -10.2 -11.5 -12.3 -10.1 -10.6 -10.9 -10.8 -10.3 -9.1 -7.5 -4.5 -0.2 4.5 8.4 11.1 13.2 14.2 14.1 13.1 11.8 11.0 11.1 11.4 11.0 10.4 9.1 8.2 7.7 7.3 7.0 6.7 6.5 5.9 5.4 5.1 5.0 4.9 3.9 3.0 2.1 1.0 -1.6 -4.3 -7.2 -9.3 -11.1 -12.3 -13.1 -13.8 -13.9 -13.6 -13.0 -11.9 -10.3 -8.0 -4.5 0.5 5.3 8.7 11.3 13.2 14.0 13.8 12.8 11.6 11.1 11.3 11.4 11.7 11.1 10.0 9.1 8.7 8.3 8.1 7.9 7.4 6.3 5.5 5.1 4.9 4.3 3.0 2.2 1.4 -0.6 -3.6 -6.5 -9.0 -10.8 -12.3 -13.3 -14.1 -17.2 -16.6 -15.9 -14.9 -13.6 -11.9 -9.0 -5.2 0.0 4.6 7.7 10.0 11.4 11.8 11.5 10.6 10.3 10.2 10.1 10.3 10.9 10.7 10.2 9.2 8.7 8.3 8.1 7.7 7.0 5.6 4.6 4.0 3.6 2.7 1.2 0.0 -1.1 -3.6 -6.4 -9.1 -11.1 -12.6 -13.6 -14.2 -15.1 -18.6 -17.9 -17.1 -16.1 -15.0 -13.3 -10.7 -6.9 -1.9 2.7 5.9 7.9 8.8 8.6 7.9 7.6 8.0 7.8 7.4 7.8 8.5 9.0 9.0 8.5 7.9 7.6 7.1 6.4 5.6 4.8 3.8 2.7 1.8 0.6 -1.1 -2.7 -4.6 -7.1 -9.5 -11.8 -13.4 -14.2 -14.7 -15.2 -16.1 -18.2 -18.0 -17.6 -17.0 -16.2 -14.8 -12.4 -8.8 -4.5 0.1 3.3 5.2 5.7 5.3 4.8 5.0 5.5 5.4 5.2 5.4 5.8 6.5 7.1 7.0 6.5 6.2 5.5 4.7 4.3 4.0 2.8 1.6 0.3 -1.3 -3.2 -5.5 -8.1 -10.4 -12.3 -14.0 -14.8 -15.2 -15.5 -16.0 -17.1 -17.3 -17.4 -17.5 -17.6 -17.0 -15.9 -13.9 -11.1 -7.6 -3.6 -0.2 1.7 2.4 2.3 2.5 2.8 3.1 3.3 3.3 3.2 3.1 3.7 4.6 4.9 4.8 4.5 3.9 3.2 2.8 2.1 1.1 -0.2 -1.3 -2.9 -5.3 -8.2 -10.8 -12.6 -13.9 -14.7 -15.1 -15.4 -15.8 -16.7 -18.1 -16.8 -17.1 -17.3 -17.6 -17.5 -16.7 -14.9 -12.8 -10.1 -7.0 -4.1 -2.0 -0.9 -0.1 0.2 0.6 0.9 1.2 1.2 1.1 1.1 1.7 2.5 3.1 3.2 2.9 2.5 1.9 1.2 0.4 -0.6 -1.9 -3.4 -5.3 -8.0 -10.5 -12.4 -13.5 -14.4 -14.7 -14.8 -15.2 -16.0 -17.3 -19.0 -17.0 -17.0 -17.2 -17.6 -17.6 -16.9 -15.5 -13.8 -11.2 -8.8 -6.6 -4.7 -3.6 -2.7 -2.0 -1.7 -1.4 -1.0 -0.6 -0.5 -0.4 0.3 1.2 1.7 1.8 1.6 1.2 0.7 -0.1 -1.0 -2.2 -3.5 -5.3 -7.6 -10.0 -11.8 -13.0 -13.7 -14.2 -14.4 -14.6 -15.1 -16.2 -17.9 -19.8 -17.0 -16.9 -17.0 -17.3 -17.4 -16.9 -15.5 -13.8 -11.6 -9.6 -7.8 -6.3 -5.2 -4.4 -3.9 -3.9 -3.5 -3.1 -2.1 -1.7 -1.0 -0.1 0.6 0.7 0.5 0.4 0.0 -0.7 -1.3 -2.2 -3.4 -4.8 -6.7 -8.9 -10.7 -12.1 -13.0 -13.7 -14.0 -14.2 -14.2 -14.8 -16.0 -18.1 -20.0 -16.9 -16.8 -16.8 -17.1 -17.2 -16.5 -15.3 -13.6 -11.6 -9.9 -8.2 -6.8 -5.8 -5.2 -4.8 -4.6 -4.4 -3.8 -3.0 -2.0 -1.2 -0.4 0.0 -0.2 -0.4 -0.7 -1.1 -1.7 -2.5 -3.5 -4.4 -5.6 -7.3 -9.2 -10.8 -11.9 -12.7 -13.5 -13.8 -13.9 -14.0 -14.2 -15.4 -17.5 -19.6 -16.8 -16.7 -16.7 -16.8 -16.7 -16.1 -15.1 -13.5 -11.6 -10.0 -8.5 -7.2 -6.2 -5.6 -5.0 -4.6 -4.3 -3.8 -2.9 -2.1 -1.2 -0.6 -0.4 -0.7 -1.0 -1.2 -1.5 -1.9 -2.7 -3.7 -4.6 -5.7 -7.3 -8.9 -10.4 -11.5 -12.5 -13.2 -13.7 -13.9 -13.8 -13.8 -14.7 -16.4 -18.6 -16.7 -16.5 -16.5 -16.5 -16.3 -15.8 -14.8 -13.4 -11.7 -10.3 -8.8 -7.3 -6.2 -5.7 -5.1 -4.5 -4.1 -3.4 -2.5 -1.6 -0.8 -0.5 -0.7 -1.2 -1.4 -1.6 -1.6 -1.8 -2.4 -3.4 -4.4 -5.5 -6.7 -8.1 -9.7 -11.2 -12.2 -12.9 -13.4 -13.7 -13.6 -13.3 -13.7 -15.0 -16.7 -16.6 -16.5 -16.3 -16.2 -16.0 -15.6 -14.6 -13.2 -11.7 -10.4 -9.2 -7.7 -6.7 -5.8 -5.2 -4.7 -4.1 -3.2 -2.1 -1.0 -0.6 -0.7 -1.3 -1.6 -1.8 -1.9 -1.7 -1.7 -2.2 -3.1 -4.4 -5.3 -6.2 -7.6 -9.3 -10.7 -11.7 -12.6 -13.2 -13.6 -13.5 -13.1 -13.0 -13.6 -15.0 -16.5 -16.2 -15.9 -15.9 -15.7 -15.2 -14.3 -13.0 -11.9 -10.8 -9.6 -8.5 -7.4 -6.4 -5.8 -5.1 -4.3 -3.2 -2.2 -1.3 -1.1 -1.5 -2.0 -2.5 -2.6 -2.7 -2.4 -2.1 -2.2 -2.8 -3.9 -4.9 -6.1 -7.5 -8.9 -10.1 -11.1 -12.0 -12.7 -13.3 -13.5 -13.2 -13.0 -13.3 -14.2 -16.0 -15.7 -15.5 -15.4 -15.1 -14.6 -13.7 -12.7 -11.7 -10.9 -10.2 -9.4 -8.4 -7.3 -6.5 -5.6 -4.7 -3.8 -2.9 -2.4 -2.3 -2.7 -3.2 -3.7 -3.8 -3.8 -3.5 -2.9 -2.6 -2.8 -3.4 -4.5 -5.8 -7.1 -8.3 -9.5 -10.5 -11.4 -12.2 -13.1 -13.7 -13.8 -13.7 -13.8 -14.3 -15.4 -15.1 -15.0 -14.8 -14.5 -13.9 -13.0 -12.2 -11.7 -11.2 -10.6 -9.9 -8.9 -7.9 -7.0 -6.0 -5.3 -4.7 -4.1 -4.0 -4.2 -4.7 -5.1 -5.3 -5.3 -5.0 -4.4 -3.8 -3.3 -3.2 -3.5 -4.4 -5.5 -6.7 -7.8 -8.9 -10.1 -11.1 -12.0 -13.0 -13.8 -14.4 -14.5 -14.6 -14.8 -14.9 -14.6 -14.4 -14.2 -13.9 -13.1 -12.2 -11.6 -11.5 -11.5 -11.2 -10.4 -9.4 -8.5 -7.5 -6.5 -5.9 -5.5 -5.3 -5.7 -6.1 -6.8 -7.0 -7.0 -6.7 -6.1 -5.4 -4.7 -4.2 -3.8 -3.9 -4.5 -5.6 -6.7 -7.8 -8.9 -9.8 -10.8 -11.6 -12.6 -13.9 -14.8 -15.2 -15.4 -15.6 -14.5 -14.2 -14.0 -13.8 -13.2 -12.4 -11.7 -11.4 -11.6 -11.8 -11.8 -11.1 -10.2 -9.4 -8.3 -7.4 -6.9 -6.4 -6.6 -7.1 -7.6 -8.1 -8.5 -8.5 -8.1 -7.4 -6.6 -5.9 -5.1 -4.7 -4.7 -5.1 -6.0 -7.0 -8.1 -9.0 -9.8 -10.7 -11.4 -12.4 -13.9 -15.2 -15.8 -16.1 -16.3 -14.3 -14.0 -13.7 -13.3 -12.7 -12.2 -11.6 -11.6 -11.9 -12.2 -12.2 -11.8 -11.2 -10.4 -9.3 -8.4 -8.0 -7.6 -7.7 -8.2 -8.9 -9.5 -9.9 -9.8 -9.5 -8.8 -8.0 -7.1 -6.5 -6.0 -5.7 -6.0 -6.6 -7.5 -8.5 -9.2 -9.8 -10.6 -11.2 -12.3 -14.0 -15.4 -16.3 -16.7 -17.0 -14.3 -14.0 -13.7 -13.3 -12.9 -12.5 -12.2 -12.2 -12.3 -12.6 -12.7 -12.5 -12.2 -11.4 -10.4 -9.6 -9.2 -8.9 -9.0 -9.3 -10.1 -10.9 -11.5 -11.6 -11.2 -10.3 -9.4 -8.7 -8.2 -7.6 -7.2 -7.2 -7.5 -8.2 -8.9 -9.3 -9.8 -10.3 -10.9 -12.4 -14.1 -15.6 -16.6 -17.2 -17.7 -14.4 -14.3 -14.1 -13.8 -13.5 -13.2 -12.9 -12.8 -12.8 -13.1 -13.3 -13.3 -13.0 -12.2 -11.4 -10.8 -10.4 -10.2 -10.2 -10.7 -11.6 -12.4 -12.8 -13.1 -12.7 -11.9 -11.0 -10.4 -9.9 -9.5 -9.0 -8.8 -8.8 -9.2 -9.5 -9.8 -10.0 -10.4 -11.2 -12.6 -14.6 -16.0 -16.9 -17.7 -18.2 -14.8 -14.7 -14.6 -14.4 -14.0 -13.5 -13.2 -13.1 -13.2 -13.4 -13.8 -14.0 -13.8 -13.3 -12.6 -12.1 -11.8 -11.7 -11.9 -12.6 -13.3 -13.9 -14.2 -14.4 -14.1 -13.5 -13.0 -12.5 -12.0 -11.4 -10.9 -10.4 -10.2 -10.4 -10.5 -10.4 -10.4 -10.6 -11.4 -12.9 -14.8 -16.2 -17.1 -17.9 -18.5 -15.5 -15.3 -15.1 -14.6 -14.0 -13.4 -13.2 -13.3 -13.5 -13.7 -14.1 -14.4 -14.4 -14.2 -13.8 -13.6 -13.3 -13.2 -13.6 -14.2 -15.0 -15.6 -15.9 -15.7 -15.3 -15.0 -14.8 -14.5 -14.1 -13.5 -12.6 -12.0 -11.7 -11.6 -11.4 -11.2 -11.1 -11.2 -11.8 -13.2 -14.6 -16.0 -17.1 -17.9 -18.6 -16.4 -15.8 -15.3 -14.5 -13.7 -13.0 -12.9 -13.2 -13.6 -14.0 -14.4 -14.7 -14.9 -14.9 -14.8 -14.8 -14.8 -14.9 -15.2 -15.7 -16.3 -16.8 -17.0 -16.8 -16.5 -16.3 -16.3 -16.1 -15.6 -15.0 -14.3 -13.6 -13.1 -12.5 -12.1 -11.9 -11.8 -11.9 -12.3 -13.3 -14.6 -15.9 -16.9 -17.7 -18.4 -16.7 -15.9 -15.1 -14.1 -13.1 -12.3 -12.5 -13.2 -13.8 -14.2 -14.6 -14.9 -15.2 -15.5 -15.6 -15.7 -16.0 -16.3 -16.6 -17.0 -17.4 -17.6 -17.8 -17.7 -17.6 -17.7 -17.8 -17.6 -17.2 -16.6 -16.0 -15.3 -14.5 -13.5 -12.8 -12.4 -12.4 -12.5 -12.9 -13.6 -14.7 -15.7 -16.5 -17.3 -18.0 -16.9 -15.9 -14.9 -13.9 -12.7 -12.0 -12.3 -13.2 -14.0 -14.5 -14.9 -15.2 -15.6 -15.9 -16.2 -16.5 -16.9 -17.3 -17.7 -18.1 -18.3 -18.4 -18.3 -18.2 -18.3 -18.5 -18.7 -18.7 -18.6 -18.2 -17.5 -16.7 -15.5 -14.3 -13.7 -13.2 -13.1 -13.2 -13.6 -14.1 -14.8 -15.5 -16.3 -17.0 -17.8 -17.1 -15.9 -15.1 -14.3 -12.8 -11.9 -12.2 -13.2 -14.2 -14.9 -15.2 -15.7 -16.1 -16.4 -16.8 -17.2 -17.6 -18.0 -18.4 -18.6 -18.7 -18.6 -18.6 -18.6 -18.8 -19.1 -19.4 -19.6 -19.7 -19.4 -18.8 -17.8 -16.5 -15.4 -14.7 -14.1 -13.9 -14.1 -14.3 -14.6 -15.0 -15.6 -16.3 -16.9 -17.8 -17.2 -16.0 -15.5 -14.7 -13.3 -12.4 -12.5 -13.6 -14.7 -15.3 -15.8 -16.4 -16.8 -17.1 -17.4 -17.8 -18.2 -18.5 -18.8 -18.8 -18.8 -18.8 -18.8 -19.1 -19.4 -19.7 -20.0 -20.3 -20.3 -20.2 -19.7 -18.7 -17.6 -16.8 -16.0 -15.4 -15.0 -14.9 -15.0 -15.2 -15.5 -15.9 -16.4 -17.2 -18.1 -17.5 -16.5 -15.8 -14.9 -13.8 -13.0 -13.3 -14.3 -15.3 -16.0 -16.6 -17.1 -17.4 -17.7 -18.1 -18.4 -18.6 -18.9 -19.0 -19.0 -19.1 -19.2 -19.5 -19.9 -20.2 -20.6 -20.8 -20.9 -20.9 -20.8 -20.5 -19.8 -19.0 -18.2 -17.4 -16.8 -16.3 -15.9 -15.8 -15.9 -16.1 -16.4 -16.9 -17.7 -18.4 -17.9 -16.8 -16.0 -15.1 -14.4 -13.9 -14.2 -15.1 -15.9 -16.6 -17.2 -17.7 -18.0 -18.3 -18.5 -18.8 -19.1 -19.2 -19.4 -19.5 -19.7 -20.0 -20.4 -20.7 -21.1 -21.3 -21.4 -21.4 -21.4 -21.4 -21.1 -20.7 -20.2 -19.5 -18.8 -18.2 -17.6 -17.1 -16.7 -16.7 -16.7 -17.0 -17.5 -18.2 -18.9 -18.4 -17.3 -16.3 -15.4 -14.9 -14.6 -14.9 -15.6 -16.4 -17.1 -17.6 -18.0 -18.4 -18.7 -19.0 -19.3 -19.6 -19.9 -20.1 -20.3 -20.6 -20.9 -21.1 -21.5 -21.7 -21.8 -21.8 -21.6 -21.6 -21.6 -21.6 -21.4 -21.2 -20.7 -20.1 -19.5 -18.8 -18.0 -17.5 -17.4 -17.5 -17.8 -18.1 -18.6 -19.3 -19.1 -18.0 -16.6 -15.7 -15.3 -15.2 -15.5 -16.0 -16.7 -17.4 -17.8 -18.3 -18.7 -19.0 -19.5 -19.9 -20.2 -20.6 -20.9 -21.2 -21.4 -21.7 -22.0 -22.2 -22.2 -22.2 -21.9 -21.8 -21.7 -21.9 -22.0 -22.0 -22.0 -21.7 -21.2 -20.6 -19.9 -19.0 -18.3 -18.2 -18.4 -18.7 -19.0 -19.4 -19.9 -19.7 -18.5 -17.0 -16.2 -15.8 -15.8 -16.0 -16.5 -17.1 -17.7 -18.2 -18.7 -19.1 -19.7 -20.1 -20.6 -21.1 -21.5 -21.8 -22.0 -22.2 -22.5 -22.7 -22.8 -22.7 -22.5 -22.3 -22.1 -22.1 -22.3 -22.5 -22.7 -22.7 -22.6 -22.3 -21.8 -21.1 -20.3 -19.5 -19.3 -19.3 -19.6 -19.9 -20.3 -20.7 -20.2 -18.8 -17.6 -16.8 -16.5 -16.5 -16.6 -16.9 -17.5 -18.2 -18.7 -19.2 -19.8 -20.3 -20.8 -21.4 -21.9 -22.3 -22.6 -22.8 -23.0 -23.3 -23.4 -23.5 -23.4 -23.0 -22.8 -22.6 -22.6 -22.9 -23.1 -23.3 -23.3 -23.2 -22.9 -22.6 -22.1 -21.6 -21.0 -20.7 -20.6 -20.7 -20.9 -21.1 -21.2 -20.6 -19.4 -18.3 -17.7 -17.4 -17.2 -17.4 -17.6 -18.0 -18.6 -19.2 -19.8 -20.5 -21.0 -21.5 -22.1 -22.6 -23.0 -23.2 -23.4 -23.7 -24.0 -24.2 -24.1 -23.9 -23.7 -23.3 -23.2 -23.2 -23.4 -23.5 -23.6 -23.5 -23.3 -23.0 -22.8 -22.6 -22.4 -22.1 -21.8 -21.7 -21.7 -21.7 -21.8 -21.7 -20.8 -19.8 -19.0 -18.4 -18.1 -18.0 -18.0 -18.2 -18.6 -19.1 -19.7 -20.3 -20.9 -21.4 -22.0 -22.5 -23.0 -23.3 -23.6 -23.9 -24.2 -24.6 -24.8 -24.8 -24.6 -24.3 -24.0 -23.8 -23.8 -23.8 -23.8 -23.7 -23.5 -23.2 -22.9 -22.9 -22.8 -22.6 -22.4 -22.2 -22.1 -22.1 -22.2 -22.2 -22.1 -20.8 -20.0 -19.4 -18.9 -18.7 -18.6 -18.6 -18.7 -19.0 -19.4 -20.1 -20.7 -21.2 -21.7 -22.2 -22.7 -23.2 -23.5 -23.9 -24.3 -24.7 -25.0 -25.3 -25.3 -25.1 -24.9 -24.6 -24.4 -24.3 -24.2 -24.0 -23.7 -23.5 -23.2 -23.0 -22.9 -22.8 -22.6 -22.4 -22.2 -22.1 -22.2 -22.3 -22.3 -22.2 -21.0 -20.3 -19.9 -19.4 -19.2 -19.1 -19.1 -19.0 -19.2 -19.7 -20.3 -20.9 -21.3 -21.8 -22.4 -22.9 -23.4 -23.8 -24.3 -24.8 -25.1 -25.5 -25.7 -25.8 -25.8 -25.6 -25.3 -25.0 -24.7 -24.5 -24.2 -23.8 -23.6 -23.3 -23.2 -23.0 -22.8 -22.5 -22.2 -22.0 -22.0 -22.1 -22.1 -22.1 -22.1 -21.3 -20.6 -20.0 -19.7 -19.5 -19.3 -19.2 -19.1 -19.3 -19.9 -20.6 -21.0 -21.3 -21.7 -22.3 -23.0 -23.6 -24.2 -24.7 -25.2 -25.6 -25.9 -26.0 -26.3 -26.4 -26.2 -25.9 -25.5 -25.1 -24.7 -24.4 -24.0 -23.7 -23.5 -23.4 -23.2 -22.9 -22.4 -22.0 -21.7 -21.6 -21.7 -21.8 -21.9 -21.9 -21.5 -20.8 -20.1 -19.8 -19.4 -19.1 -18.9 -19.0 -19.4 -20.0 -20.6 -20.9 -21.0 -21.4 -22.1 -22.8 -23.7 -24.3 -24.8 -25.2 -25.7 -26.0 -26.3 -26.7 -27.0 -26.8 -26.4 -25.8 -25.2 -24.8 -24.4 -24.0 -23.8 -23.6 -23.5 -23.3 -23.0 -22.3 -21.7 -21.3 -21.3 -21.3 -21.4 -21.5 -21.7 -21.6 -20.8 -20.1 -19.6 -19.2 -18.9 -18.8 -19.1 -19.6 -19.9 -20.2 -20.3 -20.5 -21.0 -21.6 -22.4 -23.2 -23.7 -24.3 -25.0 -25.5 -26.0 -26.4 -26.9 -27.3 -27.2 -26.7 -25.9 -25.2 -24.6 -24.1 -23.6 -23.4 -23.1 -23.1 -22.8 -22.3 -21.6 -21.1 -20.9 -20.9 -21.0 -21.1 -21.3 -21.5 -21.3 -20.6 -20.0 -19.4 -18.9 -18.7 -18.6 -18.7 -18.8 -19.0 -19.2 -19.5 -20.0 -20.4 -20.9 -21.8 -22.3 -23.0 -23.9 -24.9 -25.6 -26.1 -26.6 -27.1 -27.5 -27.4 -26.6 -25.6 -24.5 -23.7 -22.9 -22.4 -22.0 -21.9 -21.7 -21.4 -21.1 -20.6 -20.3 -20.3 -20.4 -20.6 -20.8 -21.1 -21.2 -21.0 -20.4 -19.7 -19.1 -18.5 -18.0 -17.4 -17.0 -16.9 -17.2 -17.8 -18.4 -19.0 -19.5 -20.2 -20.7 -21.2 -22.2 -23.5 -24.6 -25.6 -26.3 -26.8 -27.3 -27.5 -27.1 -25.8 -24.3 -23.1 -22.0 -21.2 -20.8 -20.6 -20.3 -20.1 -19.9 -19.7 -19.6 -19.6 -19.8 -20.0 -20.2 -20.4 -20.6 -20.5 -21.0 -20.4 -19.7 -18.9 -18.1 -17.2 -16.1 -15.6 -15.7 -16.4 -17.1 -17.7 -18.3 -18.8 -19.3 -19.7 -20.4 -21.7 -23.4 -24.7 -25.8 -26.4 -27.0 -27.4 -27.1 -25.8 -24.2 -22.8 -21.6 -20.6 -20.0 -19.6 -19.1 -18.8 -18.7 -18.6 -18.6 -18.7 -19.0 -19.3 -19.6 -19.9 -20.0 -20.0 -19.8 -21.4 -20.4 -19.6 -18.6 -17.7 -17.0 -16.2 -16.2 -16.6 -17.0 -17.4 -17.9 -18.5 -18.9 -19.1 -19.6 -20.3 -21.7 -23.3 -24.8 -26.0 -26.6 -27.1 -27.2 -26.3 -24.8 -23.2 -22.0 -20.6 -19.5 -19.0 -18.5 -18.0 -17.8 -17.8 -17.8 -18.0 -18.3 -18.5 -19.0 -19.3 -19.6 -19.7 -19.7 -19.2 -21.7 -20.6 -19.5 -18.3 -17.6 -17.2 -17.2 -17.4 -17.7 -17.8 -17.8 -18.2 -18.8 -19.1 -19.5 -20.1 -20.7 -21.7 -23.1 -24.6 -25.8 -26.6 -27.1 -26.9 -25.9 -24.6 -23.2 -21.6 -19.9 -19.0 -18.4 -17.8 -17.4 -17.2 -17.2 -17.3 -17.7 -18.0 -18.5 -18.9 -19.2 -19.5 -19.6 -19.3 -18.8 -22.0 -20.9 -19.9 -18.7 -18.1 -17.9 -18.0 -18.3 -18.4 -18.4 -18.4 -18.7 -19.2 -19.6 -20.3 -20.9 -21.4 -22.0 -23.2 -24.6 -25.7 -26.6 -27.0 -26.7 -25.9 -24.8 -23.3 -21.4 -20.0 -19.1 -18.3 -17.5 -17.0 -16.7 -16.8 -17.2 -17.7 -18.1 -18.6 -19.0 -19.2 -19.4 -19.4 -19.0 -18.4 -22.5 -21.5 -20.5 -19.7 -19.1 -19.0 -19.1 -19.2 -19.1 -19.2 -19.6 -20.1 -20.5 -20.9 -21.5 -22.0 -22.3 -22.9 -23.8 -24.9 -25.9 -26.6 -26.9 -26.8 -26.2 -25.1 -23.5 -21.9 -20.8 -19.7 -18.5 -17.5 -16.9 -16.7 -16.8 -17.3 -17.8 -18.2 -18.6 -18.9 -19.1 -19.2 -19.2 -18.8 -18.1 -22.8 -21.9 -21.1 -20.6 -20.2 -20.1 -20.2 -20.4 -20.5 -20.9 -21.4 -22.0 -22.4 -22.8 -23.1 -23.4 -23.7 -24.0 -24.6 -25.3 -26.1 -26.7 -27.0 -27.0 -26.3 -25.1 -23.7 -22.6 -21.9 -20.5 -19.1 -18.2 -17.4 -17.0 -17.0 -17.4 -17.9 -18.3 -18.5 -18.7 -18.7 -18.8 -18.9 -18.6 -18.1 -22.9 -22.2 -21.8 -21.4 -21.2 -21.2 -21.5 -21.9 -22.3 -22.7 -23.2 -23.6 -24.1 -24.6 -25.0 -25.0 -25.1 -25.2 -25.5 -25.8 -26.2 -26.8 -27.2 -27.2 -26.7 -25.5 -24.3 -23.5 -22.6 -21.4 -20.2 -19.1 -18.1 -17.7 -17.6 -17.8 -18.1 -18.3 -18.4 -18.3 -18.4 -18.4 -18.5 -18.4 -18.1 -23.2 -22.8 -22.5 -22.3 -22.2 -22.3 -22.7 -23.1 -23.5 -23.8 -24.2 -24.6 -25.3 -26.0 -26.4 -26.4 -26.2 -26.0 -26.0 -25.9 -26.4 -26.8 -27.2 -27.5 -27.0 -25.9 -25.1 -24.3 -23.2 -22.1 -21.1 -20.0 -19.3 -18.8 -18.4 -18.3 -18.4 -18.4 -18.3 -18.1 -18.0 -18.0 -18.1 -18.2 -18.0 -23.8 -23.6 -23.4 -23.2 -23.2 -23.4 -23.7 -24.0 -24.2 -24.4 -24.7 -25.2 -26.0 -26.7 -27.0 -27.1 -26.8 -26.6 -26.4 -27.1 -27.9 -27.5 -28.2 -28.5 -28.0 -27.3 -26.1 -25.0 -24.1 -22.8 -21.8 -21.1 -20.5 -20.0 -19.5 -19.2 -19.0 -18.8 -18.5 -18.1 -17.7 -17.7 -17.7 -17.8 -17.7 -24.4 -24.3 -24.1 -24.1 -24.1 -24.2 -24.5 -24.7 -24.8 -24.9 -25.2 -25.6 -26.3 -26.9 -27.1 -27.1 -26.9 -26.7 -26.9 -28.6 -29.0 -28.8 -29.2 -29.0 -29.2 -28.7 -27.1 -25.8 -24.7 -23.5 -22.6 -21.9 -21.3 -20.8 -20.3 -20.0 -19.7 -19.4 -19.0 -18.3 -17.7 -17.4 -17.3 -17.3 -17.3 -24.9 -24.8 -24.8 -24.8 -24.9 -25.0 -25.1 -25.2 -25.3 -25.4 -25.7 -26.3 -26.7 -27.0 -27.1 -27.1 -27.0 -27.1 -28.2 -29.1 -29.0 -28.9 -28.9 -28.9 -29.1 -29.0 -27.9 -26.5 -25.1 -23.9 -22.9 -22.3 -21.8 -21.4 -21.1 -20.8 -20.3 -19.8 -19.3 -18.6 -17.7 -17.1 -16.8 -16.7 -16.7 -25.4 -25.5 -25.6 -25.6 -25.6 -25.7 -25.8 -25.8 -25.9 -26.1 -26.5 -26.9 -27.2 -27.3 -27.3 -27.2 -27.1 -27.2 -28.2 -28.9 -29.0 -29.0 -29.0 -28.9 -29.0 -28.8 -27.8 -26.7 -25.6 -24.3 -23.3 -22.8 -22.4 -22.2 -22.0 -21.7 -21.0 -20.1 -19.5 -18.8 -17.8 -16.8 -16.2 -16.0 -16.1 -26.0 -26.2 -26.2 -26.3 -26.2 -26.2 -26.3 -26.3 -26.6 -26.8 -27.2 -27.6 -27.7 -27.7 -27.6 -27.6 -27.5 -27.5 -27.9 -28.7 -29.1 -29.0 -28.9 -29.0 -29.0 -28.5 -27.6 -26.9 -26.0 -24.8 -24.0 -23.6 -23.2 -23.1 -22.8 -22.3 -21.1 -20.0 -19.5 -18.8 -17.7 -16.5 -15.8 -15.6 -15.9 -26.3 -26.5 -26.6 -26.6 -26.5 -26.5 -26.6 -26.8 -27.1 -27.4 -27.7 -27.9 -28.0 -28.1 -28.0 -27.8 -27.7 -27.4 -27.5 -28.3 -29.0 -29.1 -28.9 -28.9 -29.1 -28.5 -27.6 -27.0 -26.1 -25.2 -24.6 -24.4 -24.1 -23.8 -23.1 -21.9 -20.6 -19.9 -19.7 -19.0 -17.8 -16.5 -15.7 -15.7 -16.1 -26.3 -26.5 -26.6 -26.7 -26.7 -26.8 -26.9 -27.1 -27.4 -27.7 -28.0 -28.2 -28.4 -28.4 -28.2 -27.9 -27.6 -27.2 -27.0 -27.6 -28.8 -29.2 -28.9 -28.9 -28.6 -27.6 -26.9 -26.7 -26.0 -25.4 -25.0 -24.9 -24.7 -24.0 -22.8 -21.4 -20.2 -19.8 -19.5 -18.8 -17.8 -16.7 -16.1 -16.2 -16.6 -26.1 -26.4 -26.6 -26.8 -26.9 -26.9 -27.1 -27.3 -27.6 -27.9 -28.2 -28.5 -28.6 -28.6 -28.4 -28.0 -27.4 -26.9 -26.4 -26.9 -28.5 -29.0 -28.9 -29.1 -28.7 -27.6 -26.8 -26.3 -25.6 -25.2 -25.0 -25.0 -24.9 -24.1 -22.4 -21.1 -20.4 -20.1 -19.6 -18.7 -17.7 -16.9 -16.6 -16.7 -17.0 -25.6 -25.9 -26.3 -26.8 -26.9 -27.1 -27.3 -27.5 -27.8 -28.1 -28.3 -28.7 -28.9 -28.9 -28.6 -28.1 -27.3 -26.6 -26.4 -27.9 -29.1 -28.9 -28.9 -29.0 -28.2 -27.1 -26.7 -26.0 -25.1 -24.7 -24.7 -25.0 -25.0 -24.1 -22.5 -21.2 -20.8 -20.5 -19.7 -18.9 -17.8 -17.1 -16.9 -17.1 -17.2 -25.1 -25.4 -25.9 -26.4 -26.8 -27.1 -27.3 -27.5 -27.8 -28.1 -28.4 -28.8 -29.1 -29.1 -28.8 -28.2 -27.4 -26.4 -26.2 -27.9 -29.2 -29.1 -28.9 -28.8 -27.7 -26.8 -26.4 -25.6 -24.6 -24.1 -24.2 -24.5 -24.6 -23.8 -22.5 -21.6 -21.3 -20.8 -19.8 -18.7 -17.6 -17.1 -17.2 -17.3 -17.3"}}'''


if __name__ == "__main__":
    main()
