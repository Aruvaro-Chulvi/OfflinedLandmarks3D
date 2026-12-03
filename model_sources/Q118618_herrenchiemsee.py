"""
Herrenchiemsee New Palace — Neues Schloss Herrenchiemsee (Q118618), Herreninsel, Chiemsee (Bavaria, Germany) —
built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: King Ludwig II of Bavaria's copy of the garden front of Versailles, built 1878–1886 by Georg von
Dollmann (d. 1895), from 1884 by Julius Hofmann (d. 1896); gardens by Carl von Effner (d. 1884), finished by Jakob Möhl
(1890). Public domain.

What is modelled (from 300–1000 m, what a pilot sees):
- The palace as it stands since 1907: the three-winged corps de logis round the Ehrenhof, which opens to the
  east (the unfinished outer north wing was pulled down in 1907; the south wing never got beyond its
  foundations). Garden front ~102 m wide (23 bays) and side fronts of 18 bays copying Mansart's Versailles:
  ground floor with arched windows, the main floor with tall arched windows and coupled columns on the three
  avant-corps, the attic storey, the balustrade with trophies and vases, statues over the columns; behind it
  the low zinc roofs with skylights and the glazed roofs of the staircases at the ends of the wings. The
  court fronts are the same, plainer, with the balcony of the King's bedroom on eight columns and the clock
  group on the attic; the raised black-and-white Marmorhof at the back of the court.
- The gardens to the west along the axis to the lake shore: the terrace, the Water Parterre with the Fama and
  Fortuna fountains (rocks with figures, after La Granja) and the two marble fountains, the great flight of
  steps, the Latona fountain on its tiers of red marble, the two broderie parterres with their round fountains,
  flower borders and box scrolls, the yew cones, the hedges, the Tapis Vert, the unfinished Apollo basin and
  the Grand Canal (~460 m) to its breakwater on the Chiemsee, framed by the double lime avenues; the lime
  avenue east of the palace. The forest of the island round it is left to Offlined ("surround": forest) and the
  lake to the map.

Measurements (see meta.json for the sources):
- OpenStreetMap (© OpenStreetMap contributors, ODbL): way 4605747 (outline of the palace, 102.2 × 91.2 m, long
  axis at 7.4°: the garden front faces 277.4°); ways 953210123–953210131 (Latona, Fama, Fortuna and the marble
  and round fountains, lawns and hedges), 954197096 (Apollo basin), 157082814 (Grand Canal), 895336700
  (breakwater), 589410240/589410243 (Tapis Vert, canal lawns), relations 6308698/6308699 (the parterres), the
  tree rows of the avenues, the steps (step counts), the statues and the yews. The data below are those
  elements in model metres.
- Heights measured on near-frontal photos (Wikimedia Commons) scaled by the OSM width of the court (40.4 m):
  ground-floor cornice ~6–7 m, main cornice ~14–15 m, attic top ~19 m, balustrade to ~20 m: the same as the
  Versailles garden front (Q2946), whose façade builders are reused here.
- Ground: the levels of the terrace, parterres and canal from the step counts in OSM (7 + 22 steps) and the
  terrain (Terrain Tiles via tools/terrain.py, kept below as a 20 m grid relative to the terrace, 534.8 m):
  terrace 0, Water Parterre −1.1, Latona parterre −4.9, the Tapis Vert following the terrain (−3…−7),
  Apollo basin −9.5, canal banks −12.6…−14.8, canal water −16.5 (the Chiemsee, 518.2 m).

Axes (docs/MODEL_SPEC.md): +Y up, the garden front faces +Z (heading 277.4°, west), +X to the south (the south
wing), origin on the ground at the centroid of the OSM outline (in the Ehrenhof, the middle of the palace).

    python model_sources/Q118618_herrenchiemsee.py   -> models/Q118618/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, cap, walls, extrude, offset, crumple, noise3,  # noqa: E402
                     triangulate, ring_area, write_glb)
from meshkit import _orient  # noqa: E402

QID = "Q118618"
HEADING = 277.4
rng = np.random.default_rng(1878)

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = np.array((0.88, 0.82, 0.65))       # the buff stucco and limestone of the façades
STONE_L = (0.92, 0.88, 0.77)
STONE_D = (0.66, 0.63, 0.57)               # the granite plinth
ZINC = (0.38, 0.40, 0.43)                  # the low roofs behind the balustrade
ZINC_D = (0.33, 0.35, 0.38)
GLASSR = (0.64, 0.69, 0.72)                # the glazed roofs, seen from the air
GILT = (0.88, 0.69, 0.26)
GLASS = (0.17, 0.19, 0.23)
BRONZE = (0.24, 0.23, 0.20)
MARBLE = (0.93, 0.92, 0.89)
MARBLE_K = (0.14, 0.14, 0.15)
REDMARBLE = (0.55, 0.32, 0.28)
ROCK = (0.40, 0.37, 0.33)
SAND = (0.86, 0.84, 0.78)                  # the pale gravel of the terraces
GRASS = (0.40, 0.57, 0.25)
GRASS_D = (0.34, 0.49, 0.22)
FLOWER = (0.62, 0.32, 0.30)                # the flower borders of the parterres
BOX = (0.17, 0.31, 0.13)
HEDGE = (0.20, 0.34, 0.15)
FOL = (0.21, 0.36, 0.16)
FOL_L = (0.30, 0.44, 0.20)
BARK = (0.35, 0.29, 0.23)
WATER = (0.29, 0.41, 0.44)
FOUND = -4.0

# The helpers below (geometry, the façade builders, the balustrade with trophies and vases, the low roof)
# are those of the Palace of Versailles (model_sources/Q2946_palace_of_versailles.py).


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


def arch_pts(u, y0, ys, half, seg=3):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    return pts


def rect_pts(u, y, w, h):
    return [(u - w / 2, y - h / 2), (u + w / 2, y - h / 2), (u + w / 2, y + h / 2), (u - w / 2, y + h / 2)]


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


def urn(x, y, z, s=1.0, c=None):
    c = STONE_L if c is None else c
    return lathe([(0.3 * s, 0.0), (0.42 * s, 0.7 * s), (0.18 * s, 1.15 * s), (0.0, 1.25 * s)], c, 5).T(x, y, z)


def trophy(x, y, z, s=1.0):
    """A trophy of arms on the balustrade: a pedestal, a cuirass and a plume (simplified)."""
    return [B(x - 0.35 * s, x + 0.35 * s, y, y + 0.6 * s, z - 0.35 * s, z + 0.35 * s, STONE_L),
            lathe([(0.45 * s, 0.1 * s), (0.5 * s, 0.9 * s), (0.42 * s, 1.7 * s), (0.0, 2.3 * s)], STONE_L, 5).T(x, y + 0.6 * s, z)]


def statue(x, y, z, h=2.4, c=MARBLE, seg=5):
    k = h / 4.2
    body = lathe([(0.6, 0.0), (0.5, 1.6), (0.62, 3.05), (0.0, 3.5)], c, seg)
    head = sphere(0.3, c, 5, 3).T(0, 3.72, 0)
    return merge([body, head]).S(k).T(x, y, z)


def balustrade(f, Lg, y, piers=9.0, deco=True, pier_y=1.3):
    """Base, balusters, top rail; piers with trophies and vases on the garden fronts."""
    out = [f.slab(-0.05, Lg + 0.05, y, y + 1.3, -0.35, 0.15, stone(1.04)),
           f.poly([(0.2, y + 0.3), (Lg - 0.2, y + 0.3), (Lg - 0.2, y + 1.0), (0.2, y + 1.0)], stone(0.84), 0.17)]
    n = max(1, int(round(Lg / piers)))
    for k in range(n + 1):
        u = min(max(Lg * k / n, 0.4), Lg - 0.4)
        out.append(f.slab(u - 0.4, u + 0.4, y, y + pier_y + 0.1, -0.45, 0.2, stone(1.06)))
        if deco:
            p = f.P(u, 0, -0.12)
            if k % 2:
                out += trophy(p[0], y + pier_y + 0.1, p[2], 1.0)
            else:
                out.append(urn(p[0], y + pier_y + 0.1, p[2], 1.25))
    return out


def italian_front(f, Lg, E=19.0, garden=True):
    """Mansart's garden front: rusticated ground floor with arched windows, main floor with arched windows and
    pilasters, attic storey with square windows, cornices; balustrade with trophies and vases."""
    out = [f.slab(-0.1, Lg + 0.1, FOUND, 0.9, -0.05, 0.25, STONE_D),
           f.slab(-0.1, Lg + 0.1, 7.3, 7.8, -0.05, 0.3, stone(1.03)),
           f.slab(-0.3, Lg + 0.3, 14.9, 15.7, -0.05, 0.65, stone(1.05)),
           f.slab(-0.2, Lg + 0.2, 18.6, E, -0.05, 0.4, stone(1.05))]
    step = 4.6
    n = max(1, int(round(Lg / step)))
    s = Lg / n
    if s < 2.6:
        return out + balustrade(f, Lg, E, deco=garden)
    for k in range(n):
        u = s * (k + 0.5)
        out.append(f.poly(rect_pts(u, 3.8, 2.0, 5.0), GLASS, 0.06))
        out.append(f.poly(arch_pts(u, 8.3, 12.6, 1.0), GLASS, 0.06))
        out.append(f.poly(rect_pts(u, 17.0, 1.5, 1.4), GLASS, 0.06))
    return out + balustrade(f, Lg, E, deco=garden)


def mansard(P, E, h, inset, c=ZINC, top_c=ZINC_D, gild=True, dormers=True):
    """A mansard roof on the zone outline P: a steep slate band from the eave (y = E) to a ring inset by
    `inset` at E + h, a flat lead top, a gilded lead strip along the break and gilded dormers on the outer slopes."""
    P = ccw(P)
    Q = offset(P, -inset)
    out = []
    V, F = [], []
    n = len(P)
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(P[i][0], E, P[i][1]), (P[j][0], E, P[j][1]), (Q[j][0], E + h, Q[j][1]), (Q[i][0], E + h, Q[i][1])]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    m = Mesh(V, F, c)
    out.append(m)
    out.append(cap(Q, E + h, top_c))
    if gild:
        for i in range(n):
            a, b = np.array(Q[i]), np.array(Q[(i + 1) % n])
            Lg = float(np.linalg.norm(b - a))
            if Lg < 0.5:
                continue
            t = (b - a) / Lg
            f = Face(a, t, np.array([t[1], -t[0]]))
            out.append(f.slab(-0.1, Lg + 0.1, E + h - 0.15, E + h + 0.55, -0.2, 0.2, GILT))
    if dormers:
        if dormers == "all":
            faces = []
            for i in range(n):
                a, b = np.array(P[i]), np.array(P[(i + 1) % n])
                Lg = float(np.linalg.norm(b - a))
                if Lg >= 6.0:
                    t = (b - a) / Lg
                    faces.append((Face(a, t, np.array([t[1], -t[0]])), Lg))
        else:
            faces = outer_faces([P], 6.0)
        for f, Lg in faces:
            k = max(1, int(Lg // 4.0))
            for j in range(k):
                u = (Lg - (k - 1) * 4.0) / 2 + j * 4.0
                w0 = -inset * 0.45
                y0 = E + h * 0.3
                out.append(f.slab(u - 0.65, u + 0.65, y0, y0 + 1.7, w0 - 1.0, w0 + 0.15, tint(ZINC, 0.03)))
                out.append(f.poly([(u + 0.55 * math.cos(a), y0 + 0.85 + 0.55 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]],
                                  GILT, w0 + 0.18))
                out.append(f.slab(u - 0.75, u + 0.75, y0 + 1.7, y0 + 2.0, w0 - 1.0, w0 + 0.25, GILT))
    return out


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
    """the terrain (Terrain Tiles via tools/terrain.py) relative to the garden terrace, bilinear in the 20 m grid"""
    x = np.asarray(x, float); z = np.asarray(z, float)
    fi = (x - LV["x0"]) / LV["step"]; fj = (z - LV["z0"]) / LV["step"]
    i0 = np.clip(np.floor(fi).astype(int), 0, LV["nx"] - 2); j0 = np.clip(np.floor(fj).astype(int), 0, LV["nz"] - 2)
    tx = np.clip(fi - i0, 0, 1); tz = np.clip(fj - j0, 0, 1)
    h = LV["h"]
    return (h[j0, i0] * (1 - tx) * (1 - tz) + h[j0, i0 + 1] * tx * (1 - tz) + h[j0 + 1, i0] * (1 - tx) * tz
            + h[j0 + 1, i0 + 1] * tx * tz)


# The levels of the gardens along the axis (y = 0 on the terrace in front of the garden front). Fixed where
# the steps fix them: terrace 0 -> 7 steps -> Water Parterre −1.1 -> the great flight of 22 steps -> Latona
# parterre −4.9; the Apollo basin −9.5. Elsewhere (the Tapis Vert, the banks of the canal, the lawns east of the
# palace) the ground follows the terrain along the axis, smoothed and kept within a few metres of those levels.
# The canal water is at the level of the Chiemsee (518.2 m, −16.7 m).
KZ = [-1e4, 52.0, 58.0, 169.0, 178.0, 346.0, 616.0, 640.0, 648.0, 712.0, 760.0, 792.0, 1e4]
KY = [0.0, 0.0, -1.1, -1.1, -4.9, -4.9, -6.2, -7.8, -9.3, -9.6, -13.5, -14.6, -14.6]
CANAL_Y = -16.5
AX = None


def axis_profile():
    """the terrain along the axis: the mean across the gardens (x −20…20), smoothed over ±40 m"""
    global AX
    zs = np.arange(-620.0, 1261.0, 10.0)
    raw = np.mean([dsm(np.full_like(zs, x), zs) for x in (-20.0, -10.0, 0.0, 10.0, 20.0)], 0)
    k = np.ones(9) / 9
    sm = np.convolve(np.pad(raw, 4, mode="edge"), k, mode="valid")
    AX = (zs, sm)


def L(x, z):
    """The level of the gardens (y of the ground) at model x, z."""
    z = np.asarray(z, float)
    fixed = np.interp(z, KZ, KY)
    ax = np.interp(z, AX[0], AX[1])
    y = fixed
    # east of the palace: up to the terrain beyond the end of the wings
    w = np.clip((-52.0 - z) / 30.0, 0, 1)
    y = np.where(z < -52.0, (1 - w) * 0.0 + w * np.clip(ax, -1.0, 4.0), y)
    # the Tapis Vert: between the Latona parterre and the Apollo basin
    tv = np.clip(ax, -7.0, -3.0)
    w = np.clip((z - 346.0) / 40.0, 0, 1) * np.clip((642.0 - z) / 30.0, 0, 1)
    y = np.where((z > 346.0) & (z < 642.0), (1 - w) * fixed + w * tv, y)
    # the banks of the canal
    bk = np.clip(ax, -14.8, -12.6)
    w = np.clip((z - 792.0) / 30.0, 0, 1)
    y = np.where(z > 792.0, (1 - w) * fixed + w * bk, y)
    return y + 0.0 * np.asarray(x, float)


# ── Façades ──────────────────────────────────────────────────────────────────
E_IT = 19.0                       # top of the attic storey (balustrade to 20.3 m)
COURT = ((-20.4, 20.2), (-60.0, 11.4))     # the Ehrenhof between the wings (x range, z range)


def is_court(f, Lg):
    m = f.a + f.t * Lg / 2
    return COURT[0][0] - 0.5 < m[0] < COURT[0][1] + 0.5 and m[1] < COURT[1][1] + 0.5 and abs(m[0]) < 24.0


ROOF_U = [(-51.1, -51.3), (-21.3, -51.3), (-21.3, 11.3), (20.1, 11.3), (20.1, -51.7), (51.1, -51.7), (51.1, 39.4),
          (-51.1, 39.4)]


def palace():
    global BOUND
    P = D["palace"]
    BOUND = ring_segs([P])
    out = [extrude(P, FOUND, E_IT, stone(), top_c=ZINC)]
    for f, Lg in outer_faces([P]):
        court = is_court(f, Lg)
        out += italian_front(f, Lg, E_IT, garden=not court)
    # the low roofs behind the balustrade: zinc slopes, a flat top, skylights and the glazed roofs of the
    # two staircases at the ends of the wings
    out += mansard(ROOF_U, E_IT + 0.05, 2.8, 4.2, c=ZINC, top_c=ZINC_D, gild=False, dormers=False)
    for x0, x1 in ((-45.5, -27.0), (26.0, 45.5)):
        out.append(B(x0, x1, E_IT + 2.6, E_IT + 3.7, -46.0, -32.0, GLASSR))
        out.append(B(x0 + 0.6, x1 - 0.6, E_IT + 3.7, E_IT + 4.3, -45.4, -32.6, GLASSR))
    for x in (-26.0, 22.0):
        out.append(B(x - 4.0, x + 4.0, E_IT + 2.6, E_IT + 3.6, 21.0, 29.0, GLASSR))
    for x, z in ((-36.0, -10.0), (35.5, -10.0), (0.0, 25.0)):
        out.append(B(x - 2.2, x + 2.2, E_IT + 2.6, E_IT + 3.4, z - 2.2, z + 2.2, GLASSR))
    out += garden_centre()
    out += court_centre()
    return out


def garden_centre():
    """The three avant-corps of the garden front (z = 39.4): coupled columns on the main floor, statues on the
    attic in front of the balustrade."""
    out = []
    zf = max(p[1] for p in D["palace"])
    for xc in (-33.0, 0.0, 33.0):
        for dx in (-5.4, -3.8, 3.8, 5.4) if xc else (-6.6, -5.0, -1.6, 1.6, 5.0, 6.6):
            x = xc + dx
            out.append(cyl(0.42, 0.38, 7.0, stone(1.06), 10).T(x, 7.8, zf + 0.75))
            out.append(statue(x, E_IT + 1.3, zf - 0.1, 2.3))
        w = 7.2 if xc else 8.4
        out.append(B(xc - w, xc + w, 14.9, 15.8, zf - 0.2, zf + 1.4, stone(1.06)))
        out.append(B(xc - w, xc + w, 7.3, 7.9, zf - 0.2, zf + 1.4, stone(1.04)))
    # the side fronts (x = ±51): a central avant-corps with columns too
    for sx in (-1, 1):
        xf = 51.1 * sx
        for dz in (-5.4, -3.8, 3.8, 5.4):
            z = -6.0 + dz
            out.append(cyl(0.42, 0.38, 7.0, stone(1.06), 10).T(xf + 0.75 * sx, 7.8, z))
            out.append(statue(xf - 0.1 * sx, E_IT + 1.3, z, 2.3))
        out.append(B(min(xf, xf + 1.4 * sx), max(xf, xf + 1.4 * sx), 14.9, 15.8, -13.2, 1.2, stone(1.06)))
    return out


def court_centre():
    """The back of the Ehrenhof: the balcony of the King's bedroom on eight columns over the raised Marmorhof,
    and the sculpture group with the clock on the attic."""
    out = []
    zb = 11.28
    for x in (-4.0, -3.2, -1.6, -0.8, 0.8, 1.6, 3.2, 4.0):
        out.append(cyl(0.3, 0.28, 5.0, stone(1.04), 8).T(x + 0.8, MARMOR_Y, zb - 1.4))
    out.append(B(-4.6 + 0.8, 4.6 + 0.8, MARMOR_Y + 5.0, MARMOR_Y + 5.7, zb - 2.0, zb, stone(1.05)))
    out.append(B(-4.4 + 0.8, 4.4 + 0.8, MARMOR_Y + 5.7, MARMOR_Y + 6.6, zb - 1.95, zb - 1.75, GILT))   # gilded railing
    x0 = 0.8
    out.append(B(x0 - 9.0, x0 + 9.0, E_IT - 0.2, E_IT + 1.1, zb - 0.5, zb + 0.6, stone(1.05)))
    out.append(B(x0 - 2.2, x0 + 2.2, E_IT + 1.1, E_IT + 2.6, zb - 0.4, zb + 1.2, STONE_L))
    out.append(cyl(0.75, 0.75, 0.25, GILT, 14).R(math.pi / 2, 0, 0).T(x0, E_IT + 1.9, zb - 0.45))
    out.append(statue(x0, E_IT + 2.6, zb + 0.3, 2.8, c=STONE_L))
    out.append(sphere(0.9, STONE_L, 6, 4).S(1.6, 0.5, 0.6).T(x0, E_IT + 5.3, zb + 0.3))          # the eagle's wings
    for dx in (-6.0, -3.6, 3.6, 6.0):
        out.append(statue(x0 + dx, E_IT + 1.1, zb + 0.2, 2.0, c=STONE_L))
    return out


MARMOR_Y = 0.9                 # the Marmorhof: 5 steps above the gravel of the Ehrenhof
MARMOR_Z0 = -14.0


def court():
    """The Ehrenhof: gravel, then 5 steps up to the black-and-white marble of the Marmorhof at the back."""
    out = []
    x0, x1 = -20.3, 20.1
    out.append(B(x0, x1, -1.0, -0.02, -51.4, MARMOR_Z0 - 3.0, SAND))
    out.append(B(x0, x1, -1.0, MARMOR_Y - 0.02, MARMOR_Z0, 11.3, MARBLE))
    for k in range(5):                                                     # the steps
        z = MARMOR_Z0 - 3.0 + 0.6 * k
        out.append(B(x0, x1, -0.5, MARMOR_Y * (k + 1) / 5, z, z + 0.6, stone(1.05 - 0.04 * (k % 2))))
    c = 1.4
    P = [(x0, MARMOR_Z0), (x1, MARMOR_Z0), (x1, 11.28), (x0, 11.28)]
    for i in range(int(x0 // c) - 1, int(x1 // c) + 2):
        for j in range(int(MARMOR_Z0 // c) - 1, int(11.3 // c) + 2):
            sq = [(i * c, j * c), ((i + 1) * c, j * c), ((i + 1) * c, (j + 1) * c), (i * c, (j + 1) * c)]
            if (i + j) % 2 == 0:
                continue
            piece = clip_convex(P, sq)
            if len(piece) < 3 or abs(ring_area(piece)) < 0.05:
                continue
            out.append(cap(piece, MARMOR_Y + 0.01, MARBLE_K))
    return out


# ── The gardens ──────────────────────────────────────────────────────────────
def in_scope(x, z):
    """The modelled gardens: the terrace and the parterres, the Tapis Vert, the Apollo basin and the canal. The
    lawns and alleys round the sides and the back of the palace are left to the map."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    ok = (np.abs(x - 2) <= 86) & (z >= 39) & (z <= 346)
    ok |= (x >= -34) & (x <= 40) & (z >= 340) & (z <= 650)
    ok |= (x >= -46) & (x <= 54) & (z >= 640) & (z <= 1224)
    return ok


def ground():
    """Gravel (and the grass round the palace and the canal) following the garden levels."""
    xs = np.arange(-84.0, 88.1, 6.0)
    zs = np.unique(np.concatenate([np.arange(39.4, 1224.1, 8.0), [52.0, 58.0, 169.0, 178.0, 346.0, 616.0, 642.0,
                                                                    722.0, 792.0, 1224.0]]))
    zs = zs[(zs >= 39.4) & (zs <= 1224)]
    X, Z = np.meshgrid(xs, zs)
    Y = L(X, Z)
    P = D["palace"]
    V, F = [], []
    nz, nx = X.shape
    idx = -np.ones(X.shape, int)
    for j in range(nz - 1):
        for i in range(nx - 1):
            cx, cz = X[j, i] + 3.0, (Z[j, i] + Z[j + 1, i]) / 2
            if not in_scope(cx, cz) or inside(cx, cz, P):
                continue
            if COURT[0][0] < cx < COURT[0][1] and cz > -52:
                continue
            cs = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            for c in cs:
                if idx[c] < 0:
                    idx[c] = len(V)
                    V.append((X[c], Y[c] - 0.02, Z[c]))
            a, b, c2, d = (idx[c] for c in cs)
            F += [(a, d, c2), (a, c2, b)]
    V = np.array(V)
    # gravel on the terraces and alleys, grass round the palace (outside the terrace) and along the canal
    grassy = ((V[:, 2] < 39.0) & (np.abs(V[:, 0] - 0) > 52)) | (V[:, 2] < -52) | (V[:, 2] > 700) | \
             ((V[:, 2] > 346) & ((V[:, 0] < -22) | (V[:, 0] > 28)))
    base = np.where(grassy[:, None], np.array(GRASS_D), np.array(SAND))
    col = base * (0.95 + 0.08 * noise3(V, 0.05, 3)[:, None])
    # the foundation skirt round the edge of the gravel (so no gap shows where the terrain is lower)
    return Mesh(V, F, np.clip(col, 0, 1))


def surface(outer, holes, dy, c, seed=0, var=0.08, dens=10.0):
    """A lawn laid on the ground: its vertices follow the garden levels."""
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


def centre(P):
    xs = [p[0] for p in P]; zs = [p[1] for p in P]
    return (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2, (max(xs) - min(xs)) / 2, (max(zs) - min(zs)) / 2


def spiral(cx, cz, r0, r1, a0, sweep, sx=1, n=18):
    return [(cx + sx * (r0 + (r1 - r0) * k / n) * math.cos(a0 + sweep * k / n),
             cz + (r0 + (r1 - r0) * k / n) * math.sin(a0 + sweep * k / n)) for k in range(n + 1)]


def box_line(pts, h=0.45, w=0.5, c=None, closed=False):
    pts = densify(pts, 4.0, closed=closed)
    if closed:
        pts = pts + [pts[0]]
    ys = L(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    return ribbon(pts, ys, w, h, tint(BOX if c is None else c, 0.03))


def lawns():
    """The lawns: the broderie parterres of Latona (with flower borders and box scrolls), the hedged lawns by the
    great steps and behind Latona, the Tapis Vert and the lawns of the canal."""
    out = []
    rf = [ccw(r) for r in D["round_fountains"]]
    for k, P in enumerate(D["parterres"]):
        P = ccw(P)
        holes = [r for r in rf if inside(*centre(r)[:2], P)]
        out.append(surface(P, holes, 0.1, GRASS, seed=k))
        inner = offset(P, -0.6)
        out.append(box_line(inner, 0.4, 0.45, closed=True))
        bed = offset(P, -1.9)
        out.append(box_line(bed, 0.28, 1.6, c=FLOWER, closed=True))
        out.append(box_line(offset(P, -3.2), 0.4, 0.45, closed=True))
        cx, cz, hx, hz = centre(P)
        sx0 = 1 if cx < 0 else -1                                 # the scrolls open towards the central alley
        for qz in (-1, 1):
            for qx in (-1, 1):
                ox, oz = cx + qx * hx * 0.48, cz + qz * hz * 0.55
                out.append(box_line(spiral(ox, oz, 1.2, 8.5, (0.0 if qx > 0 else math.pi), 1.7 * math.pi * qz * qx * sx0),
                                    0.4, 0.45))
        for r in holes:                                            # a ring of flowers round the fountain
            out.append(box_line(offset(r, 2.0), 0.3, 1.4, c=FLOWER, closed=True))
    for k, P in enumerate(D["banks"]):
        P = ccw(P)
        out.append(surface(P, [], 0.1, GRASS, seed=10 + k))
        out.append(box_line(offset(P, -0.4), 0.9, 0.8, c=HEDGE, closed=True))
    P = ccw(D["latona_lawn"])
    out.append(surface(P, [], 0.1, GRASS, seed=20))
    out.append(box_line(offset(P, -0.4), 1.1, 0.8, c=HEDGE, closed=True))
    out.append(surface(ccw(D["tapis_vert"]), [], 0.08, GRASS, seed=30, dens=20.0))
    canal = ccw(D["canal"]); apollo = ccw(D["apollo"])
    out.append(surface(ccw(D["canal_lawn"]), [offset(canal, 0.8), offset(apollo, 0.5)], 0.06, GRASS, seed=31, dens=20.0))
    return out


def basin(P, kind, rim_w=0.6):
    """A basin of the Water Parterre or the parterres: stone rim, water, and its fountain."""
    out = []
    P = ccw(P)
    Pd = densify(P, 6.0)
    lv = L(np.array([p[0] for p in Pd]), np.array([p[1] for p in Pd]))
    yw = float(lv.max()) + 0.15
    ylo = float(lv.min()) - 0.8
    rim = offset(P, rim_w)
    out.append(extrude(rim, ylo, yw + 0.5, MARBLE, holes=[P]))
    out.append(cap(P, yw + 0.25, WATER))
    cx, cz, hx, hz = centre(P)
    if kind in ("fama", "fortuna"):
        out += rock_group(cx, cz, yw, kind)
    elif kind == "latona":
        out += latona(cx, cz, yw, hx, hz)
    elif kind == "marble":
        out.append(lathe([(1.2, 0), (0.8, 0.6), (1.6, 1.1), (0.4, 1.4), (0.0, 1.5)], MARBLE, 8).T(cx, yw, cz))
        out.append(statue(cx, yw + 1.4, cz, 2.2, c=MARBLE))
    else:                                                    # the round fountains in the parterres: a low jet
        out.append(lathe([(1.4, 0), (1.0, 0.5), (1.8, 0.8), (0.5, 1.0), (0.0, 1.1)], MARBLE, 10).T(cx, yw, cz))
        out.append(cyl(0.12, 0.04, 3.5, (0.85, 0.9, 0.93), 6).T(cx, yw + 1.0, cz))
    return out


def rock_group(cx, cz, yw, kind):
    """Fama and Fortuna: a craggy rock rising from the basin with figures, the goddess on top (after the
    fountains of La Granja)."""
    out = []
    seed = 7 if kind == "fama" else 9
    rock = lathe([(5.6, -0.4), (5.0, 1.4), (3.8, 3.2), (2.6, 5.0), (1.4, 6.6), (0.6, 7.6), (0.0, 7.9)], ROCK, 10)
    crumple(rock, 0.6, 0.45, seed)
    out.append(rock.T(cx, yw, cz))
    for k, a in enumerate(np.linspace(0, 2 * math.pi, 6, endpoint=False)):
        r = 4.2 - 0.6 * (k % 2)
        out.append(statue(cx + r * math.cos(a + 0.3), yw + 0.6 + 0.8 * (k % 2), cz + r * math.sin(a + 0.3), 2.0, c=BRONZE))
    out.append(statue(cx, yw + 7.5, cz, 3.4, c=BRONZE))
    out.append(sphere(0.8, BRONZE, 6, 4).S(1.8, 0.35, 0.5).T(cx, yw + 10.4, cz))          # the raised arms / trumpet
    out.append(cyl(0.15, 0.05, 5.0, (0.85, 0.9, 0.93), 6).T(cx, yw + 10.8, cz))         # the jet
    return out


def latona(cx, cz, yw, hx, hz):
    """The Latona fountain: tiers of red and grey marble with white rims, Latona and her children on top, the
    frogs and turtles round them."""
    out = []
    tiers = ((0.50, 0.9), (0.38, 1.8), (0.27, 2.7), (0.15, 3.6))
    for k, (f, top) in enumerate(tiers):
        rx, rz = hx * f * 1.05, hz * f * 1.25
        ring = [(cx + rx * math.cos(a), cz + rz * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28, endpoint=False)]
        out.append(extrude(ring, yw - 0.5, yw + top - 0.25, REDMARBLE if k % 2 == 0 else (0.42, 0.40, 0.40)))
        out.append(extrude(offset(ring, 0.25), yw + top - 0.25, yw + top, MARBLE))
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            out.append(sphere(0.4, BRONZE, 4, 3).S(1, 0.6, 1.3).T(cx + (rx + 0.6) * math.cos(a), yw + top - 0.9 + 0.3,
                                                                  cz + (rz + 0.6) * math.sin(a)))
    out.append(statue(cx, yw + 3.6, cz, 3.2, c=MARBLE))
    for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):                   # frogs and turtles in the water
        out.append(sphere(0.45, BRONZE, 4, 3).S(1, 0.5, 1.4).T(cx + hx * 0.66 * math.cos(a), yw + 0.3, cz + hz * 0.66 * math.sin(a)))
    return out


def waters():
    out = []
    out += basin(D["fama"], "fama", 0.9)
    out += basin(D["fortuna"], "fortuna", 0.9)
    out += basin(D["latona"], "latona", 0.8)
    for P in D["marble_fountains"]:
        out += basin(P, "marble", 0.5)
    for P in D["round_fountains"]:
        out += basin(P, "round", 0.6)
    # the Apollo basin, never finished: a plain pond with grassy banks
    P = ccw(D["apollo"])
    y = float(L(0, 680))
    out.append(cap(P, y - 0.5, WATER))
    out.append(walls(offset(P, 0.3), y - 1.6, y + 0.05, GRASS_D, hole=True))
    # the Grand Canal: water at the level of the lake between stone-edged banks, the breakwater at its mouth
    P = ccw(D["canal"])
    out.append(cap(P, CANAL_Y, WATER))
    Pd = densify(P, 12.0)
    ys = L(np.array([p[0] for p in Pd]), np.array([p[1] for p in Pd]))
    Vw, Fw = [], []
    for i in range(len(Pd)):
        j = (i + 1) % len(Pd)
        if Pd[i][1] > 1218 and Pd[j][1] > 1218:
            continue                                                # the mouth, open to the lake
        o = len(Vw)
        Vw += [(Pd[i][0], CANAL_Y - 1.5, Pd[i][1]), (Pd[j][0], CANAL_Y - 1.5, Pd[j][1]),
               (Pd[j][0], ys[j] + 0.05, Pd[j][1]), (Pd[i][0], ys[i] + 0.05, Pd[i][1])]
        Fw += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    out.append(Mesh(Vw, Fw, (0.50, 0.49, 0.45)))
    out.append(extrude(ccw(D["breakwater"]), CANAL_Y - 1.5, CANAL_Y + 0.9, stone(0.85)))
    return out


def hedges():
    out = []
    for line in D["hedges"]:
        if len(line) < 2:
            continue
        out.append(box_line(line, 1.6, 1.0, c=HEDGE))
    return out


def stairs():
    """The terrace steps (7 steps, z 52–58) and the great flight down to the Latona parterre (22 steps)."""
    out = []
    # the terrace: a retaining wall with five flights of steps
    flights = [(-51.0, 4.0), (-21.0, 5.0), (3.0, 8.0), (30.0, 5.0), (51.0, 4.0)]
    edges = [-59.0]
    for x, w in flights:
        edges += [x - w / 2, x + w / 2]
    edges.append(59.0)
    for a, b in zip(edges[0::2], edges[1::2]):
        out.append(B(a, b, -2.0, 0.0, 52.0, 58.0, stone(0.98)))
        out.append(B(a, b, 0.0, 0.35, 57.4, 58.0, STONE_L))
    for x, w in flights:
        for k in range(7):
            z = 52.0 + 6.0 * k / 7
            out.append(B(x - w / 2, x + w / 2, -2.0, -1.1 * (k + 1) / 8, z, z + 6.0 / 7,
                         stone(1.04 - 0.04 * (k % 2))))
    # the great flight: x −17…21, z 169–178 (22 steps), between the two lawn banks
    n = 22
    for k in range(n):
        z0 = 169.0 + 9.0 * k / n
        y = -1.1 - 3.8 * (k + 1) / n
        out.append(B(-17.0, 21.0, y - 1.0, y + 0.0, z0, z0 + 9.0 / n + 0.02, stone(1.04 - 0.05 * (k % 2))))
    for x in (-17.6, 21.6):                                   # the cheek walls
        out.append(B(x - 0.6, x + 0.6, -6.0, -0.6, 169.0, 178.5, STONE_L))
    return out


def statues():
    out = []
    for x, z in D["statues"]:
        if 38.0 < z < 41.0 or abs(z - 11.24) < 1.0:              # on the façades (modelled with the palace)
            continue
        y = float(L(x, z))
        out.append(B(x - 0.7, x + 0.7, y - 0.3, y + 1.7, z - 0.7, z + 0.7, MARBLE))
        out.append(statue(x, y + 1.7, z, 2.3, c=MARBLE))
    # the citrus tubs of the terrace
    for x in np.arange(-44.0, 46.0, 8.0):
        out.append(B(x - 0.5, x + 0.5, 0.0, 0.9, 47.5, 48.5, (0.25, 0.38, 0.30)))
        out.append(sphere(0.9, FOL_L, 6, 4).T(x, 2.0, 48.0))
    return out


def trees():
    """The double lime avenues that frame the gardens (OSM tree rows, a tree every 6.5 m; 25 m on the east
    avenue), the yew cones of the Latona parterre and the single trees."""
    out = []
    k = 0
    canal = ccw(D["canal"])
    for line, h in D["rows"]:
        P = np.array(line, float)
        acc = 3.0
        for a, b in zip(P, P[1:]):
            Lg = float(np.linalg.norm(b - a))
            while acc < Lg:
                p = a + (b - a) * acc / Lg
                acc += 6.5
                if inside(p[0], p[1], canal):
                    continue
                y = float(L(*p)) if p[1] > -70 else float(dsm(*p))
                hh = (h or 19.0) * (0.85 + 0.25 * rng.random())
                out += crown_tree(p[0], p[1], y - 1.5, hh + 1.5, hh * 0.29, 300 + k, tint(FOL, 0.06)); k += 1
            acc -= Lg
    for x, z, h, leaf in D["yews"]:
        y = float(L(x, z))
        if "needle" in leaf:
            out += topiary(x, z, y, 2.2, "cone", BOX)
        elif "broad" in leaf:
            out += crown_tree(x, z, y - 1.5, 17.0, 4.4, 900 + k, tint(FOL, 0.05)); k += 1
    return out


def crown_tree(x, z, y, h, r, seed, c=FOL, trunk=True, seg=5):
    out = []
    if trunk:
        out.append(cyl(0.3, 0.2, h * 0.55, BARK, 3, caps=False).T(x, y, z))
    m = lathe([(r * 0.55, -r * 0.85), (r, -r * 0.2), (r * 0.8, r * 0.55), (0.0, r)], c, seg).S(1, (h * 0.55) / (2 * r) + 0.15, 1)
    crumple(m, r * 0.18, 0.6 / r, seed)
    m.T(x, y + h - (h * 0.55) / 2 - r * 0.5, z)
    lo = m.v[:, 1].min(); hi = m.v[:, 1].max()
    m.c = np.clip(np.outer(0.72 + 0.45 * (m.v[:, 1] - lo) / max(hi - lo, 1e-6), c), 0, 1)
    out.append(m)
    return out


def topiary(x, z, y, h, kind, c=BOX):
    if kind == "cone":
        return [lathe([(h * 0.28, 0.0), (h * 0.22, h * 0.3), (0.0, h)], tint(c, 0.04), 5).T(x, y, z)]
    return [lathe([(h * 0.2, 0.0), (h * 0.3, h * 0.25), (0.0, h * 0.6)], tint(c, 0.05), 5).T(x, y + h * 0.35, z)]


def main():
    load_data()
    axis_profile()
    out_dir = ROOT / "models" / QID
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = [("palace", merge(palace())), ("court", merge(court())), ("ground", ground()), ("lawns", merge(lawns())),
              ("waters", merge(waters())), ("hedges", merge(hedges())), ("stairs", merge(stairs())),
              ("statues", merge(statues())), ("trees", merge(trees()))]
    for n, m in groups:
        print(f"  {n:10s} {m.tris:7d} triangles")
    tris, size = write_glb(str(out_dir / "model.glb"), groups)
    allv = np.vstack([m.v for _, m in groups if len(m.v)])
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB")
    print("extent x %.1f..%.1f  y %.1f..%.1f  z %.1f..%.1f" % (allv[:, 0].min(), allv[:, 0].max(), allv[:, 1].min(),
                                                             allv[:, 1].max(), allv[:, 2].min(), allv[:, 2].max()))



# ── Data: OpenStreetMap elements (© OpenStreetMap contributors, ODbL) in model metres; levels of the ground ──
DATA_JSON = r'''{"palace":[[-51.1,-51.28],[-51.14,39.36],[-24.04,39.39],[1.69,39.42],[18.89,39.45],[29.87,39.46],[51.08,39.48],[51.12,-51.69],[22.58,-51.73],[22.57,-44.45],[23.61,-44.45],[23.61,-28.03],[22.09,-28.03],[22.1,-21.97],[20.05,-21.97],[20.1,11.26],[0.85,11.27],[-20.33,11.29],[-20.37,-20.47],[-21.26,-20.47],[-21.26,-26.18],[-22.35,-26.19],[-22.36,-45.34],[-21.35,-45.34],[-21.35,-51.25]],"fama":[[-8.92,84.91],[-8.73,143.2],[-12.12,143.18],[-12.72,147.02],[-15.04,149.63],[-19.14,151.48],[-19.16,155.13],[-40.92,155.03],[-40.9,151.38],[-44.23,149.76],[-46.59,146.75],[-46.97,143.03],[-49.95,143.02],[-49.68,84.73],[-47.49,84.73],[-46.39,81.17],[-43.88,78.33],[-40.57,76.99],[-40.55,72.71],[-18.8,72.81],[-18.82,77.09],[-15.52,78.44],[-13.15,80.98],[-11.86,84.9],[-8.92,84.91]],"fortuna":[[53.43,85.19],[53.17,143.48],[50.05,143.47],[49.46,147.32],[47.16,149.9],[43.01,151.75],[42.99,155.4],[21.31,155.31],[21.33,151.66],[18.03,150.08],[15.67,147.1],[15.28,143.31],[11.99,143.29],[11.81,85.0],[14.69,85.02],[15.78,81.56],[18.26,78.73],[21.66,77.26],[21.68,73.0],[43.37,73.09],[43.34,77.37],[46.55,78.8],[48.94,81.32],[50.22,85.18],[53.43,85.19]],"latona":[[-13.71,222.41],[-15.96,219.22],[-16.61,215.05],[-15.57,211.39],[-12.67,207.98],[-8.35,205.66],[-3.6,204.2],[-0.57,203.79],[2.48,203.63],[6.65,203.96],[9.36,204.64],[12.35,205.64],[15.14,207.37],[17.3,208.99],[18.82,210.98],[19.8,213.27],[20.05,216.09],[19.43,219.09],[18.1,221.18],[15.64,223.33],[12.24,225.44],[8.0,227.02],[2.98,227.53],[-2.91,227.16],[-9.19,225.37],[-13.71,222.41]],"round_fountains":[[[-33.55,283.78],[-35.18,283.98],[-36.83,283.9],[-38.44,283.54],[-39.95,282.9],[-41.34,282.01],[-42.55,280.89],[-43.55,279.58],[-44.3,278.11],[-44.79,276.55],[-44.99,274.91],[-44.92,273.27],[-44.55,271.66],[-43.92,270.14],[-43.02,268.76],[-41.9,267.55],[-40.6,266.55],[-39.14,265.8],[-37.56,265.31],[-35.93,265.1],[-34.28,265.18],[-32.68,265.55],[-31.16,266.18],[-29.78,267.07],[-28.57,268.19],[-27.57,269.5],[-26.82,270.96],[-26.33,272.54],[-26.12,274.17],[-26.2,275.82],[-26.56,277.42],[-27.19,278.94],[-28.09,280.33],[-29.21,281.53],[-30.52,282.53],[-31.98,283.29],[-33.55,283.78]],[[42.32,283.6],[40.68,283.8],[39.04,283.72],[37.43,283.36],[35.91,282.72],[34.53,281.83],[33.32,280.71],[32.32,279.4],[31.57,277.94],[31.07,276.37],[30.87,274.73],[30.95,273.09],[31.31,271.48],[31.95,269.97],[32.84,268.58],[33.96,267.37],[35.27,266.37],[36.73,265.62],[38.3,265.13],[39.94,264.93],[41.58,265.0],[43.19,265.37],[44.71,266.01],[46.09,266.89],[47.3,268.01],[48.3,269.32],[49.05,270.78],[49.54,272.36],[49.75,274.0],[49.67,275.64],[49.31,277.24],[48.67,278.76],[47.78,280.15],[46.66,281.36],[45.35,282.35],[43.89,283.11],[42.32,283.6]]],"marble_fountains":[[[-78.55,168.25],[-78.56,156.11],[-75.92,156.11],[-75.93,152.08],[-67.75,152.07],[-67.75,155.88],[-64.65,155.88],[-64.64,168.23],[-78.55,168.25]],[[67.83,169.14],[67.78,157.02],[70.4,157.01],[70.38,152.98],[78.56,152.93],[78.57,156.74],[81.68,156.72],[81.74,169.08],[67.83,169.14]]],"apollo":[[21.4,697.97],[20.31,700.35],[17.78,703.28],[15.17,705.42],[11.99,707.16],[8.53,708.3],[4.95,708.78],[1.33,708.59],[-2.2,707.74],[-5.51,706.25],[-8.49,704.19],[-11.03,701.61],[-13.13,698.72],[-13.65,697.79],[-23.7,697.74],[-23.66,690.43],[-25.75,690.41],[-27.69,690.14],[-29.55,689.52],[-31.27,688.56],[-32.77,687.32],[-34.01,685.81],[-34.98,684.1],[-35.61,682.24],[-35.88,680.29],[-35.8,678.33],[-35.33,676.42],[-34.56,674.63],[-33.44,673.02],[-32.07,671.62],[-30.45,670.51],[-28.65,669.72],[-26.74,669.27],[-24.78,669.17],[-23.55,669.17],[-23.51,663.21],[-13.46,663.27],[-12.85,662.34],[-10.8,659.36],[-8.24,656.79],[-5.24,654.75],[-1.92,653.29],[1.62,652.46],[5.24,652.31],[8.83,652.81],[12.27,653.98],[15.43,655.75],[18.22,658.07],[20.54,660.85],[21.71,663.45],[32.71,663.51],[32.69,669.39],[34.85,669.41],[36.8,669.68],[38.65,670.31],[40.36,671.27],[41.88,672.53],[43.12,674.04],[44.08,675.75],[44.68,677.62],[44.96,679.56],[44.86,681.51],[44.4,683.42],[43.6,685.22],[42.5,686.83],[41.11,688.21],[39.48,689.32],[37.69,690.11],[35.79,690.56],[33.82,690.63],[32.58,690.63],[32.54,698.03],[21.4,697.97]],"canal":[[-13.01,1219.08],[-11.58,769.66],[-6.73,769.73],[-6.36,766.17],[-5.59,762.58],[-3.76,759.52],[-1.07,757.18],[1.78,755.91],[4.86,755.48],[8.62,756.13],[11.95,758.01],[13.91,760.06],[15.29,762.54],[16.08,766.15],[16.54,770.04],[21.93,770.12],[21.31,1219.69],[-13.01,1219.08]],"breakwater":[[-13.01,1219.08],[-13.05,1221.2],[-13.09,1223.33],[21.23,1223.95],[21.29,1221.31],[21.31,1219.69],[-13.01,1219.08]],"canal_lawn":[[-9.14,621.09],[-11.92,624.66],[-12.99,631.9],[-15.05,639.27],[-18.83,645.83],[-27.3,653.38],[-33.21,658.57],[-38.52,665.67],[-41.01,672.34],[-41.95,680.39],[-41.45,688.88],[-37.62,696.76],[-29.06,708.67],[-24.9,717.16],[-22.11,724.41],[-21.48,733.53],[-21.32,752.34],[-22.71,1217.6],[-17.15,1218.45],[-13.05,1221.2],[21.29,1221.31],[32.22,1220.54],[31.62,1057.89],[31.5,1039.96],[29.92,802.27],[29.52,741.17],[30.4,723.19],[37.87,706.3],[42.86,700.29],[46.69,693.56],[48.92,689.34],[50.14,682.64],[50.43,678.95],[50.22,676.47],[45.39,663.58],[28.61,649.51],[23.2,640.71],[20.43,633.81],[18.72,623.71],[18.75,619.54],[15.59,617.61],[-9.14,621.09]],"tapis_vert":[[-15.29,342.67],[20.97,342.39],[18.54,611.53],[-12.34,616.26],[-15.29,342.67]],"parterres":[[[-21.18,230.99],[-18.78,232.97],[-16.42,234.45],[-14.12,235.65],[-11.66,236.64],[-11.69,245.62],[-7.29,245.64],[-7.22,314.16],[-14.17,314.31],[-14.17,317.92],[-55.34,318.12],[-55.49,314.1],[-62.1,314.29],[-62.76,246.18],[-58.99,246.06],[-58.76,243.17],[-58.4,241.1],[-57.67,238.64],[-56.57,235.83],[-55.39,233.41],[-53.9,231.17],[-52.4,229.36],[-50.26,227.11],[-48.2,225.52],[-46.33,224.28],[-44.49,222.93],[-44.5,218.47],[-31.44,218.45],[-31.32,222.9],[-27.42,222.89],[-26.4,224.71],[-24.66,227.37],[-22.91,229.39],[-21.18,230.99]],[[26.36,230.92],[24.0,232.95],[21.66,234.46],[19.39,235.7],[17.02,236.73],[16.99,245.71],[12.6,245.7],[13.34,314.41],[20.89,314.37],[20.88,317.99],[62.08,317.41],[62.16,313.4],[68.79,313.46],[68.22,245.36],[64.46,245.41],[64.16,242.41],[63.77,240.35],[62.98,237.9],[61.83,235.12],[60.6,232.71],[59.08,230.51],[57.55,228.72],[55.37,226.51],[53.29,224.95],[51.39,223.75],[48.87,222.75],[48.86,218.28],[36.4,218.3],[36.25,222.77],[32.29,222.78],[31.46,224.54],[29.78,227.23],[28.06,229.28],[26.36,230.92]]],"banks":[[[-48.04,219.74],[-48.28,213.97],[-42.67,213.61],[-43.25,196.57],[-27.11,179.05],[-16.79,178.9],[-16.82,168.72],[-54.65,168.85],[-57.04,173.17],[-59.49,176.41],[-62.86,180.38],[-66.23,183.7],[-69.7,186.55],[-70.44,187.09],[-70.15,239.79],[-62.25,239.98],[-61.27,236.14],[-60.1,233.06],[-58.26,229.77],[-55.48,226.18],[-52.41,223.03],[-48.04,219.74]],[[53.67,218.78],[53.87,213.0],[48.27,212.68],[48.75,195.63],[32.53,178.2],[22.21,178.1],[22.18,167.93],[60.01,167.85],[62.42,172.17],[64.9,175.39],[68.28,179.34],[71.67,182.64],[75.15,185.47],[75.9,186.02],[75.88,238.72],[67.97,238.95],[66.97,235.11],[65.78,232.03],[63.93,228.76],[61.14,225.18],[58.05,222.05],[53.67,218.78]]],"latona_lawn":[[-35.48,209.17],[-33.2,209.08],[-31.05,208.99],[-31.27,202.39],[-18.98,201.98],[-16.81,199.45],[-13.66,197.11],[-7.71,194.05],[-1.51,192.8],[5.19,192.65],[10.5,193.28],[16.53,195.19],[20.84,197.72],[24.49,200.53],[35.44,200.17],[35.66,206.76],[38.33,206.66],[40.63,206.56],[40.27,196.04],[26.62,196.34],[23.76,194.09],[19.44,191.64],[15.12,189.35],[10.88,188.08],[6.57,187.55],[-0.13,187.73],[-5.33,188.81],[-10.4,190.64],[-14.52,192.67],[-19.04,195.3],[-22.33,197.74],[-35.84,198.63],[-35.76,200.95],[-35.48,209.17]],"hedges":[[[-81.14,335.58],[-82.27,211.54],[-87.43,211.65],[-86.34,200.65],[-82.66,190.4],[-73.86,182.36],[-65.87,174.9],[-63.12,169.7],[-63.42,155.72]],[[66.1,158.39],[66.43,169.91],[75.35,177.3],[81.56,186.27],[87.85,197.67],[92.08,213.35],[86.1,213.31],[86.32,345.52],[32.71,345.93],[25.26,346.0]],[[-81.04,345.05],[-68.12,345.16]],[[-60.9,345.22],[-26.54,345.77],[-19.97,345.72]],[[66.43,169.91],[86.03,170.13],[84.85,75.04]],[[84.72,67.61],[83.46,-85.65],[35.77,-85.22]],[[-63.12,169.7],[-82.87,170.0],[-83.44,75.02]],[[-83.53,68.42],[-83.84,-55.89]],[[-83.81,-63.27],[-83.75,-84.36],[-34.87,-85.0]],[[-20.06,349.74],[-17.05,613.91]],[[25.06,350.45],[23.18,607.8]]],"rows":[[[[17.58,-71.04],[18.62,-582.02]],25.0],[[[29.69,-79.16],[30.31,-582.11]],25.0],[[[-16.3,-581.75],[-17.5,-68.2]],25.0],[[[-27.83,-581.66],[-28.11,-78.36]],25.0],[[[-29.67,898.01],[-29.32,771.36]],0.0],[[[39.82,1039.96],[38.24,802.28]],0.0],[[[-72.69,318.85],[-72.88,246.4]],0.0],[[[-72.87,238.09],[-73.0,192.57]],0.0],[[[78.81,237.82],[78.69,192.29]],0.0],[[[79.01,318.57],[78.8,246.12]],0.0],[[[21.74,332.4],[76.96,332.57]],0.0],[[[-71.41,332.11],[-19.38,332.27]],0.0],[[[77.68,135.86],[77.64,17.02]],0.0],[[[67.65,135.58],[67.62,16.74]],0.0],[[[68.02,-8.63],[68.04,-60.91]],0.0],[[[77.65,-8.66],[77.68,-60.94]],0.0],[[[-66.25,-6.61],[-66.39,-55.17]],0.0],[[[-76.71,-6.84],[-76.86,-55.4]],0.0],[[[-66.12,136.36],[-66.15,17.51]],0.0],[[[-76.8,136.49],[-76.83,17.65]],0.0],[[[-76.32,-78.09],[-28.11,-78.36]],0.0],[[[-76.49,-68.78],[-27.98,-68.61]],0.0],[[[29.69,-79.16],[77.11,-79.39]],0.0],[[[29.93,-70.51],[77.34,-70.17]],0.0],[[[28.6,350.21],[26.83,607.19]],0.0],[[[-23.36,349.6],[-20.34,614.43]],0.0]],"yews":[[-115.83,73.67,0.0,""],[14.41,246.73,1.5,"needleleaved"],[14.42,250.88,1.5,"needleleaved"],[14.44,255.02,1.5,"needleleaved"],[14.46,259.16,1.5,"needleleaved"],[14.48,263.3,1.5,"needleleaved"],[14.5,267.45,1.5,"needleleaved"],[14.52,271.6,1.5,"needleleaved"],[14.54,276.7,1.5,"needleleaved"],[14.56,280.75,1.5,"needleleaved"],[14.59,284.8,1.5,"needleleaved"],[14.61,288.84,1.5,"needleleaved"],[14.63,292.89,1.5,"needleleaved"],[14.64,296.94,1.5,"needleleaved"],[14.66,300.99,1.5,"needleleaved"],[14.68,305.03,1.5,"needleleaved"],[14.7,309.08,1.5,"needleleaved"],[14.72,313.13,1.5,"needleleaved"],[-8.7,246.64,1.5,"needleleaved"],[-8.68,250.78,1.5,"needleleaved"],[-8.66,254.93,1.5,"needleleaved"],[-8.65,259.07,1.5,"needleleaved"],[-8.63,263.21,1.5,"needleleaved"],[-8.6,267.35,1.5,"needleleaved"],[-8.58,271.5,1.5,"needleleaved"],[-8.56,276.61,1.5,"needleleaved"],[-8.54,280.65,1.5,"needleleaved"],[-8.52,284.71,1.5,"needleleaved"],[-8.5,288.75,1.5,"needleleaved"],[-8.48,292.8,1.5,"needleleaved"],[-8.46,296.85,1.5,"needleleaved"],[-8.44,300.89,1.5,"needleleaved"],[-8.42,304.94,1.5,"needleleaved"],[-8.4,308.99,1.5,"needleleaved"],[-8.39,313.04,1.5,"needleleaved"],[-2.25,41.72,0.0,""],[8.93,41.96,0.0,""],[-69.41,123.17,0.0,"broadleaved"],[-68.91,108.94,0.0,"broadleaved"],[-75.06,73.36,0.0,"broadleaved"],[-69.59,72.95,0.0,"broadleaved"],[-68.95,117.24,0.0,"broadleaved"],[-69.4,102.22,0.0,"broadleaved"],[-75.03,86.24,0.0,"broadleaved"],[-69.54,85.72,0.0,"broadleaved"],[-69.72,94.36,0.0,"broadleaved"],[-75.3,94.66,0.0,"broadleaved"],[-75.14,109.16,0.0,"broadleaved"],[-74.76,102.45,0.0,"broadleaved"],[-74.8,117.48,0.0,"broadleaved"],[-74.23,123.29,0.0,"broadleaved"],[-74.07,130.62,0.0,"broadleaved"],[-69.49,130.62,0.0,"broadleaved"]],"statues":[[51.06,39.35],[-51.16,39.26],[-8.92,84.91],[53.43,85.19],[43.37,73.09],[42.99,155.4],[21.31,155.31],[-19.16,155.13],[-40.92,155.03],[-40.55,72.71],[-18.8,72.81],[21.68,73.0],[53.17,143.48],[11.99,143.29],[11.81,85.0],[-8.73,143.2],[-49.95,143.02],[-49.68,84.73],[-77.86,151.07],[-64.48,151.34],[68.38,152.16],[81.76,152.43],[1.67,39.31],[-24.06,39.29],[29.86,39.34],[0.84,11.24]],"steps":[[[[2.74,51.66],[2.73,57.94]],7,"down"],[[[51.06,39.35],[58.61,39.2]],7,"down"],[[[50.88,51.75],[50.85,58.03]],7,"down"],[[[30.04,51.71],[30.02,57.99]],7,"down"],[[[-21.34,51.62],[-21.34,57.89]],7,"down"],[[[2.49,178.14],[2.51,168.93]],22,"up"],[[[58.58,51.77],[50.88,51.75]],7,"up"],[[[-57.86,51.54],[-50.9,51.56]],7,"up"],[[[-50.9,51.56],[-50.93,57.83]],7,"down"]],"levels":{"x0":-120.0,"z0":-620.0,"step":20.0,"nx":13,"nz":95,"elev0":534.8,"h":"-10.4 -8.5 -7.7 -7.7 -8.2 -8.4 -7.8 -6.8 -6.0 -5.0 -4.0 -3.0 -2.1 -8.4 -7.0 -6.3 -6.5 -7.1 -7.5 -7.1 -6.0 -5.0 -4.0 -2.8 -1.5 -0.4 -7.1 -5.8 -5.2 -5.4 -6.0 -6.3 -6.0 -5.1 -4.1 -2.9 -1.4 0.1 1.3 -5.1 -4.0 -3.6 -3.9 -4.5 -4.8 -4.8 -4.3 -3.5 -2.0 -0.2 1.4 2.6 -2.6 -2.0 -1.9 -2.4 -3.1 -3.4 -3.6 -3.7 -2.9 -1.3 0.8 2.5 3.7 -0.1 0.1 -0.4 -1.1 -1.7 -2.1 -2.5 -2.8 -2.1 -0.4 1.7 3.6 4.7 1.5 1.9 1.2 0.3 -0.4 -1.0 -1.4 -1.6 -1.2 0.4 2.7 4.7 5.6 2.5 2.7 2.2 1.6 0.7 -0.0 -0.2 -0.5 -0.5 0.9 3.2 5.3 6.0 3.3 3.6 3.3 2.7 1.6 0.6 0.4 0.2 0.1 1.1 3.0 4.9 5.7 4.0 4.6 4.5 3.6 2.0 0.7 0.5 0.6 0.5 1.1 2.4 3.8 4.8 4.6 5.1 5.1 4.1 2.3 0.7 0.4 0.5 0.7 1.0 1.7 2.8 3.7 5.9 6.2 5.8 4.6 2.7 1.0 0.2 0.1 0.4 0.5 0.8 1.7 2.4 7.1 7.5 7.0 5.7 3.5 1.1 -0.1 -0.3 -0.3 -0.3 -0.2 0.3 0.8 8.4 8.6 7.8 6.1 3.5 0.9 -0.6 -1.1 -1.0 -0.9 -0.9 -0.9 -0.6 9.9 9.8 8.9 6.9 4.1 1.2 -0.8 -1.8 -1.7 -1.4 -1.4 -1.6 -1.5 11.2 11.0 10.0 8.0 5.1 1.9 -0.7 -2.0 -2.2 -1.7 -1.5 -1.7 -1.9 12.6 12.3 11.0 8.8 5.6 2.5 0.0 -1.6 -1.9 -1.6 -1.4 -1.6 -1.8 13.7 13.2 11.8 9.4 6.2 3.2 0.9 -1.0 -1.5 -1.3 -1.1 -1.1 -1.3 14.1 13.6 12.3 10.3 7.3 4.0 1.2 -0.7 -1.1 -0.8 -0.5 -0.5 -0.5 14.0 13.3 12.4 10.6 7.7 4.5 1.7 0.1 -0.2 0.0 0.2 0.3 0.4 13.6 12.6 11.7 10.1 7.7 4.9 2.7 1.6 1.1 0.9 1.0 1.1 1.1 12.3 11.2 10.3 9.1 7.4 5.6 4.0 2.9 2.3 1.9 1.9 1.9 1.9 10.5 9.3 8.7 7.9 6.9 5.8 4.8 4.0 3.3 3.0 3.0 2.7 2.6 8.5 7.8 7.4 7.0 6.6 6.0 5.4 4.9 4.5 4.2 3.9 3.7 3.4 6.3 6.3 6.2 6.2 6.3 5.9 5.6 5.5 5.5 5.1 4.8 4.5 4.2 4.4 4.8 5.2 5.6 5.9 5.8 5.7 5.9 6.3 6.0 5.6 5.2 4.8 3.2 4.0 4.5 5.0 5.4 5.5 5.6 5.9 6.5 6.5 6.2 5.8 5.4 2.6 3.4 4.0 4.5 4.8 5.1 5.4 5.7 6.2 6.4 6.4 6.0 5.6 2.0 3.2 3.8 4.2 4.5 4.8 5.1 5.3 5.7 5.9 6.1 6.1 5.7 1.8 3.2 3.5 3.9 4.1 4.4 4.7 4.9 5.2 5.5 5.8 6.1 5.8 2.0 3.2 3.5 3.6 3.8 4.0 4.3 4.5 4.8 5.1 5.5 5.8 5.7 2.3 3.2 3.3 3.3 3.5 3.7 3.8 4.1 4.3 4.6 4.9 5.4 5.4 2.7 3.0 3.1 2.9 2.7 2.6 2.6 2.8 3.1 3.7 4.3 4.8 5.1 2.8 2.7 2.5 1.9 1.2 0.7 0.6 0.8 1.2 1.9 2.9 3.9 4.4 2.3 1.9 1.4 0.5 -0.4 -0.9 -1.2 -1.0 -0.4 0.5 1.7 3.0 3.8 1.4 1.2 0.7 -0.4 -1.6 -2.2 -2.6 -2.5 -1.7 -0.7 0.6 2.1 3.4 0.5 0.4 -0.0 -1.1 -2.3 -3.2 -3.6 -3.5 -2.9 -1.8 -0.3 1.5 3.2 -0.3 -0.3 -0.5 -1.6 -2.9 -4.0 -4.4 -4.3 -3.9 -2.7 -0.5 1.6 3.5 -0.6 -0.5 -0.6 -1.5 -3.1 -4.5 -5.2 -5.1 -4.5 -3.1 -0.7 1.9 4.2 -0.4 -0.3 -0.4 -1.4 -3.2 -4.9 -5.8 -5.4 -4.7 -3.3 -1.1 1.6 4.2 -0.5 -0.2 -0.3 -1.3 -3.3 -5.0 -5.8 -5.5 -4.6 -3.4 -1.5 1.1 3.8 -0.6 -0.3 -0.5 -1.6 -3.4 -5.0 -5.6 -5.5 -4.9 -3.9 -2.2 0.3 3.0 -0.7 -0.5 -0.8 -2.0 -3.6 -5.0 -5.5 -5.5 -5.3 -4.4 -2.6 -0.1 2.9 -1.0 -0.9 -1.2 -2.3 -3.9 -5.0 -5.4 -5.8 -5.9 -4.4 -2.5 -0.1 3.1 -1.2 -1.4 -1.9 -2.8 -4.1 -4.9 -5.3 -5.8 -5.9 -4.5 -2.5 0.0 3.4 -1.6 -1.9 -2.5 -3.3 -4.2 -4.8 -5.1 -5.5 -5.3 -3.9 -2.0 0.2 3.5 -2.0 -2.5 -3.0 -3.6 -4.1 -4.5 -4.8 -4.8 -4.3 -2.8 -1.1 0.9 3.7 -2.4 -2.8 -3.2 -3.5 -3.8 -4.0 -4.2 -4.1 -3.2 -1.8 -0.0 1.9 4.2 -2.6 -3.1 -3.4 -3.5 -3.6 -3.7 -3.7 -3.2 -2.1 -0.3 1.4 3.1 4.9 -3.0 -3.4 -3.7 -3.7 -3.5 -3.3 -3.0 -2.0 -0.5 1.4 2.9 4.2 5.7 -3.3 -3.7 -4.0 -3.8 -3.4 -3.0 -2.2 -1.0 0.7 2.3 3.7 4.8 6.2 -3.6 -3.9 -4.1 -3.9 -3.5 -2.9 -1.9 -0.4 1.4 3.0 3.9 4.7 5.6 -3.8 -3.9 -4.1 -4.1 -3.8 -3.0 -1.9 -0.6 1.0 2.7 3.6 4.2 4.6 -4.7 -4.3 -4.3 -4.3 -3.9 -3.3 -2.4 -1.3 -0.2 0.9 2.1 3.0 3.3 -6.3 -5.7 -5.4 -5.1 -4.5 -3.9 -3.0 -2.2 -1.5 -0.7 0.5 1.4 1.7 -8.1 -7.3 -6.8 -6.3 -5.5 -4.6 -3.8 -3.0 -2.5 -1.7 -0.7 0.1 0.3 -9.8 -8.6 -7.8 -7.2 -6.4 -5.4 -4.5 -3.7 -2.9 -2.0 -1.2 -0.8 -0.6 -10.8 -9.6 -8.7 -7.9 -7.1 -6.1 -5.2 -4.2 -3.3 -2.4 -1.8 -1.3 -0.7 -11.1 -10.0 -9.1 -8.1 -7.3 -6.4 -5.5 -4.5 -3.7 -3.0 -2.4 -1.5 -0.6 -10.9 -10.0 -8.9 -8.0 -7.3 -6.6 -5.7 -4.9 -4.2 -3.4 -2.8 -1.8 -0.8 -10.3 -9.4 -8.5 -7.7 -7.1 -6.6 -6.0 -5.3 -4.5 -3.8 -3.2 -2.3 -1.0 -9.4 -8.7 -8.0 -7.3 -7.0 -6.9 -6.4 -5.8 -4.9 -4.4 -4.1 -3.3 -1.5 -9.3 -8.8 -8.3 -7.9 -7.6 -7.4 -7.0 -6.5 -5.8 -5.6 -5.2 -4.0 -1.7 -10.4 -9.8 -9.3 -8.9 -8.6 -8.3 -7.7 -7.3 -6.7 -6.4 -5.9 -4.5 -2.0 -11.4 -10.8 -10.2 -9.8 -9.5 -9.2 -8.7 -8.0 -7.5 -6.9 -6.1 -4.7 -2.7 -12.2 -11.7 -11.1 -10.8 -10.5 -10.1 -9.5 -8.8 -8.2 -7.4 -6.3 -5.1 -3.6 -13.0 -12.7 -12.3 -11.8 -11.4 -11.1 -10.7 -10.2 -9.4 -8.4 -7.4 -6.2 -4.5 -13.9 -13.8 -13.4 -12.9 -12.5 -12.2 -11.8 -11.4 -10.7 -9.7 -8.9 -7.8 -6.2 -14.6 -14.6 -14.4 -14.0 -13.4 -13.0 -12.7 -12.3 -11.6 -10.9 -10.4 -9.7 -8.4 -14.9 -15.0 -14.8 -14.4 -14.0 -13.6 -13.3 -12.9 -12.4 -12.1 -11.9 -11.5 -10.7 -15.1 -15.2 -15.0 -14.6 -14.3 -14.0 -13.8 -13.6 -13.5 -13.4 -13.4 -13.1 -12.8 -14.9 -14.9 -14.8 -14.5 -14.3 -14.2 -14.1 -14.1 -14.3 -14.5 -14.5 -14.5 -14.4 -14.2 -14.3 -14.3 -14.2 -14.2 -14.3 -14.5 -14.6 -14.8 -15.0 -15.3 -15.5 -15.7 -13.3 -13.5 -13.6 -13.7 -14.0 -14.3 -14.6 -14.9 -15.1 -15.4 -15.8 -16.1 -16.3 -12.1 -12.5 -12.7 -13.0 -13.5 -14.0 -14.4 -14.9 -15.2 -15.5 -15.9 -16.3 -16.6 -11.1 -11.4 -11.8 -12.1 -12.7 -13.3 -13.8 -14.5 -15.0 -15.5 -15.9 -16.3 -16.8 -10.7 -10.8 -11.0 -11.3 -12.0 -12.7 -13.5 -14.1 -14.9 -15.6 -16.1 -16.5 -17.0 -10.7 -10.5 -10.5 -10.7 -11.5 -12.4 -13.3 -14.1 -15.1 -15.8 -16.3 -16.7 -17.2 -10.8 -10.5 -10.3 -10.4 -11.2 -12.2 -13.1 -14.0 -15.2 -15.9 -16.4 -16.9 -17.2 -11.1 -10.8 -10.5 -10.4 -11.1 -12.1 -13.0 -13.9 -15.0 -15.7 -16.2 -16.7 -17.0 -11.8 -11.4 -10.8 -10.5 -11.4 -12.2 -12.9 -13.7 -14.5 -15.3 -15.8 -16.1 -16.2 -12.7 -12.2 -11.6 -11.2 -11.6 -12.3 -12.9 -13.5 -14.0 -14.7 -15.1 -15.3 -15.2 -13.8 -13.2 -12.5 -11.9 -12.0 -12.4 -12.8 -13.3 -13.7 -14.2 -14.5 -14.6 -14.4 -14.9 -14.2 -13.4 -12.5 -12.3 -12.5 -12.8 -13.0 -13.2 -13.6 -13.8 -13.8 -13.5 -15.8 -15.1 -14.1 -13.0 -12.6 -12.7 -12.8 -12.8 -12.7 -12.8 -12.9 -12.8 -12.7 -16.5 -15.9 -14.7 -13.5 -13.2 -13.0 -12.7 -12.5 -12.2 -11.8 -11.9 -11.8 -11.6 -16.9 -16.2 -15.3 -14.2 -13.6 -13.2 -12.8 -12.3 -11.7 -10.9 -10.9 -10.7 -10.3 -17.2 -16.3 -15.6 -14.7 -14.0 -13.4 -12.8 -12.2 -11.4 -10.4 -9.8 -9.3 -8.7 -17.3 -16.4 -15.8 -15.0 -14.2 -13.5 -12.9 -12.1 -11.3 -10.2 -9.0 -8.1 -7.4 -17.6 -16.7 -15.8 -15.0 -14.4 -13.8 -13.1 -12.3 -11.5 -10.4 -8.9 -7.4 -6.6 -17.7 -16.9 -16.0 -15.1 -14.5 -14.0 -13.5 -12.9 -12.2 -11.0 -9.2 -7.4 -6.3 -17.8 -16.9 -16.2 -15.5 -14.9 -14.4 -13.9 -13.3 -12.3 -11.0 -9.2 -7.4 -6.2 -18.3 -17.3 -16.5 -15.9 -15.3 -14.7 -14.2 -13.6 -12.4 -11.0 -9.3 -7.6 -6.5 -18.8 -17.9 -17.1 -16.3 -15.5 -14.9 -14.4 -13.8 -12.8 -11.4 -9.8 -8.3 -7.3 -19.0 -18.1 -17.2 -16.4 -15.7 -15.1 -14.6 -14.1 -13.3 -12.0 -10.5 -9.5 -8.6"}}'''


if __name__ == "__main__":
    main()
