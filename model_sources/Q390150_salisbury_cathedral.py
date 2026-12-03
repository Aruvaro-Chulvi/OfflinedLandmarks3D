"""
Salisbury Cathedral (Q390150), the Cathedral Church of the Blessed Virgin Mary, Salisbury, England — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Early English Gothic, founded 28 April 1220 by bishop Richard Poore, canon Elias of Dereham and
master mason Nicholas of Ely; nave, transepts and choir finished 1258, cloister from c. 1240, chapter house
c. 1263–1284, the tower and spire c. 1310–1330 (Richard of Farleigh); public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 149498084 (outline) and its building:parts, in model x/z for heading 270.6° and the origin
  at the centre of the spire (part 929166111): nave and choir vessel ±7.0 m from the axis (929009819, 36 m with
  a 10 m roof), aisles to ±13.45 m (929009816, 20 m with a 7 m roof), the north aisle buttresses (0.8 × 1.9 m),
  the north porch (929009813, 18 m), the main transept to x −32.7/+33.0 (929009817, 36 m) with its east aisle
  (929009814), the eastern transept to x −23.1/+23.8 (929009818) with its east aisle (929009809), the
  crossing tower 14 × 14 m (929009807, 69 m), the octagonal spire 10 m across from 69 to 123 m (929166111),
  the retrochoir aisles (929009811/12) and the Trinity Chapel to z −75.9 (929009810), the west screen
  (929166113, 29 m) and its corner turrets 4.5 m square (929166115/116, 30 m).
- OpenStreetMap: the cloister (929009805/929009815, 8 m; garth 227235091, 43 × 43 m inside walks 57 × 56 m),
  the library over the east walk (929009806, 11 m), the octagonal chapter house (205140178, 18 m, 20 m across)
  with its vestibule and stair turret (930582823), the link to the nave with its glass roof (929166112,
  929756989), the vestry/muniment room (929009808, 9 m) and its turret (930582821); the Close (27490177) and
  the grass east of the church (227235302), the footways (22931619, 27490332, 27490550), the tree rows
  (503236373, 503238336, 503238340) and the trees mapped as nodes, the two cloister trees (4935840323,
  13302597850).
- Wikipedia (en): spire 123 m (404 ft), base of the spire at 69 m (225 ft), the west front about 33 m high and
  wide, a screen front with stair turrets topped by spirelets, two niched buttresses and a central triple
  window, five tiers of niches; Chilmark stone, lancet windows; 450 tons of lead.
- Heights measured on near-frontal Commons photos scaled by the OSM widths (±5–10 %): the screen top 26.6 m,
  the turret tops 28.5 m and their spirelets to 36 m, the gable to 33.6 m (cross 35 m), the central lancets
  13.1–22.7 m; aisle walls 12.5 m, nave eaves 25.5 m, ridge 35 m.
Pale grey Chilmark stone, light grey lead roofs.

Axes (docs/MODEL_SPEC.md): +Y up, the west front faces +Z, +X points to 180.6° (the south side, where the
cloister and the chapter house are), origin on the ground under the spire.

    python model_sources/Q390150_salisbury_cathedral.py   -> models/Q390150/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, tube, extrude, cap, walls, triangulate, ring_area,  # noqa: E402
                     crumple, noise3, write_glb)

rng = np.random.default_rng(1220)

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = np.array((0.80, 0.78, 0.71))       # Chilmark stone, pale grey
STONE_L = (0.87, 0.85, 0.78)               # mouldings, pinnacles, statues
STONE_D = (0.60, 0.58, 0.52)               # recesses, niches
DARK = (0.22, 0.22, 0.22)                  # open arcades, belfry openings
GLASS = (0.16, 0.18, 0.24)
LEAD = (0.53, 0.55, 0.58)                  # lead roofs
LEAD_D = (0.47, 0.49, 0.52)
COPPER = (0.42, 0.56, 0.50)
DOOR = (0.28, 0.20, 0.14)
GOLD = (0.80, 0.66, 0.30)
GRASS = (0.35, 0.50, 0.23)
GARTH_C = (0.33, 0.52, 0.22)
PATH = (0.55, 0.54, 0.52)
GLASSR = (0.40, 0.46, 0.50)

# ── Levels (m above the ground at the origin) ───────────────────────────────
FOUND = -3.0
AISLE_H = 12.5          # aisle walls (parapet on top)
AISLE_IN = 18.0         # lean-to aisle roofs rise to here against the clerestory
EAVE = 25.5             # clerestory walls of nave, choir and transepts
RIDGE = 35.0            # ridge of the high roofs
RIDGE_E = 33.0          # ridge of the narrower eastern transept
TOWER_TOP = 69.0        # base of the spire (OSM, Wikipedia: 225 ft)
SPIRE_TOP = 121.4       # top of the stone, cross to 123 m
NW = 7.0                # half width of the nave and choir vessel
AW = 13.45              # half width with the aisles
Z_W = 67.85             # back of the west screen
Z_F = 69.85             # face of the west front
Z_E = -53.0             # east wall of the presbytery
# main transept vessel z −7.0..6.85 (x −32.7..33.0), east aisle to z −14.0
# eastern transept vessel z −34.6..−24.2 (x −23.1..23.8), east aisle to z −41.65

# ── OpenStreetMap plans (model x/z, heading 270.6°, origin 51.064962, −1.797334; © OpenStreetMap contributors, ODbL) ──
OUTLINE = [(23.82, -24.18), (13.45, -24.22), (13.46, -19.32), (15.36, -19.32), (15.35, -18.5), (13.45, -18.53),
    (13.45, -13.8), (33.08, -13.7), (33.04, -6.68), (32.97, 7.01), (32.22, 7.01), (24.72, 6.98), (13.45, 6.91),
    (13.44, 58.47), (13.41, 65.22), (17.05, 65.2), (17.04, 69.88), (12.55, 69.87), (-12.61, 69.81), (-17.09, 69.8),
    (-17.13, 65.29), (-13.45, 65.26), (-13.45, 60.44), (-15.35, 60.41), (-15.34, 59.61), (-13.45, 59.62),
    (-13.44, 54.71), (-15.29, 54.69), (-15.29, 53.87), (-13.44, 53.89), (-13.44, 48.8), (-15.31, 48.81),
    (-15.29, 48.01), (-13.45, 48.02), (-13.44, 43.5), (-25.48, 43.46), (-25.56, 38.25), (-25.6, 35.26),
    (-13.43, 35.37), (-13.43, 31.22), (-15.36, 31.21), (-15.36, 30.4), (-13.43, 30.43), (-13.43, 25.39),
    (-15.38, 25.37), (-15.36, 24.56), (-13.42, 24.59), (-13.42, 19.51), (-15.38, 19.49), (-15.38, 18.69),
    (-13.43, 18.71), (-13.43, 13.57), (-15.34, 13.55), (-15.33, 12.75), (-13.43, 12.77), (-13.42, 6.85),
    (-32.71, 6.8), (-32.71, -7.02), (-32.72, -14.16), (-13.4, -13.94), (-13.41, -18.64), (-15.34, -18.66),
    (-15.33, -19.47), (-13.41, -19.45), (-13.4, -24.19), (-23.11, -24.17), (-23.08, -34.6), (-23.1, -41.64),
    (-13.39, -41.61), (-13.4, -44.1), (-15.34, -44.12), (-15.32, -44.94), (-13.4, -44.91), (-13.39, -49.7),
    (-15.3, -49.72), (-15.3, -50.52), (-13.39, -50.5), (-13.39, -52.89), (-13.54, -64.46), (-9.68, -64.43),
    (-9.72, -75.96), (9.96, -75.7), (9.91, -64.25), (13.4, -64.29), (13.45, -52.96), (13.46, -50.87),
    (15.26, -50.88), (15.26, -50.08), (13.46, -50.08), (13.46, -45.27), (15.28, -45.29), (15.29, -44.49),
    (13.46, -44.48), (13.46, -41.63), (23.78, -41.65), (23.74, -34.62)]
CHAPTER = [(52.2, 1.83), (58.58, 1.86), (65.05, -3.98), (65.31, -11.86), (59.44, -18.21), (51.35, -18.16),
    (45.53, -12.22), (45.54, -4.65)]
CH_C = (55.42, -8.18)                       # centre of the chapter house octagon
CH_A = 9.95                                 # its apothem
CLOISTER_OUT = (24.72, 81.6, 9.3, 65.22)    # x0, x1, z0, z1
GARTH = (32.3, 75.4, 16.1, 59.2)
MUNIMENT = [(32.91, -29.85), (29.4, -31.83), (27.73, -32.39), (27.95, -34.12), (28.43, -38.97), (31.44, -41.96),
    (36.05, -42.02), (39.02, -38.85), (38.87, -34.32), (35.79, -31.23)]
CLOSE = [(9.96, -75.7), (-9.72, -75.96), (-9.68, -64.43), (-13.54, -64.46), (-13.39, -52.89), (-13.39, -41.61),
    (-23.1, -41.64), (-23.11, -24.17), (-13.4, -24.19), (-13.4, -13.94), (-32.72, -14.16), (-32.71, 6.8),
    (-13.42, 6.85), (-13.43, 35.37), (-25.6, 35.26), (-25.48, 43.46), (-13.44, 43.5), (-13.45, 65.26),
    (-17.13, 65.29), (-17.09, 69.8), (12.55, 69.87), (17.04, 69.88), (81.68, 70.03), (93.38, 75.57),
    (106.22, 82.33), (206.39, 64.39), (279.04, 43.13), (284.75, 41.95), (288.42, 47.81), (304.32, 96.62),
    (302.59, 115.35), (289.86, 116.78), (184.83, 141.79), (129.32, 146.84), (99.05, 148.48), (63.66, 147.32),
    (-63.64, 130.16), (-116.74, 122.13), (-124.75, 117.91), (-126.48, 108.87), (-114.94, 111.55),
    (-114.81, 107.97), (-113.32, 64.98), (-113.25, 63.14), (-113.38, 43.77), (-102.37, 41.73), (-96.97, 39.29),
    (-93.07, 34.91), (-89.3, 25.55), (-88.65, 16.94), (-89.09, 14.89), (-91.22, 13.14), (-105.2, 12.58),
    (-113.9, 13.96), (-113.86, 13.25), (-106.8, -107.86), (-103.27, -111.13), (-90.04, -110.41),
    (-61.33, -108.85), (28.14, -103.26), (37.14, -102.73), (34.54, -75.91)]
GRASS_SE = [(13.4, -64.29), (33.45, -64.18), (34.54, -75.91), (37.14, -102.73), (37.66, -106.71), (48.13, -104.96),
    (77.78, -86.22), (80.37, -81.47), (78.41, -32.4), (75.63, -29.53), (51.66, -29.44), (43.71, -25.35),
    (36.05, -18.61), (33.08, -13.7), (23.82, -24.18), (23.78, -41.65), (13.46, -41.63)]
LAWN_BOX = (-114.0, 85.0, -112.0, 128.0)
PATHS = [   # footways (asphalt)
    [(85.0, 76.1), (78.98, 74.21), (29.7, 73.41), (-0.47, 73.39), (-20.42, 73.1), (-108.98, 61.75), (-113.0, 61.2)],
    [(-105.66, -110.87), (-73.36, -42.15), (-59.38, -11.64), (-35.44, 40.59), (-20.42, 73.1)],
    [(-0.47, 73.39), (-1.5, 128.0)],
]
TREE_ROWS = [
    [(-107.52, 117.72), (-7.53, 133.94), (70.8, 141.18), (72.43, 81.87), (32.45, 80.6)],
    [(-28.37, 78.32), (-69.91, 71.72)],
    [(34.27, -99.55), (-4.44, -101.43), (-34.97, -103.38), (-89.69, -106.15)],
]
TREES = [(-101.66, 67.93), (28.16, -87.77), (63.89, -89.0), (74.91, -75.59), (72.89, -53.43), (65.06, -48.85)]
CEDARS = [(59.8, 39.05), (50.18, 39.88)]


# ── Small helpers ────────────────────────────────────────────────────────────
def stone(k=1.0):
    return tuple(np.clip(STONE * k * (1 + rng.normal(0, 0.012)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=8, rings=5):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def ngon(cx, cz, apo, n=8, rot=None):
    """A regular polygon with flat sides facing ±x/±z (for n = 8) and apothem apo."""
    R = apo / math.cos(math.pi / n)
    r0 = math.pi / n if rot is None else rot
    return [(cx + R * math.cos(r0 + 2 * math.pi * k / n), cz + R * math.sin(r0 + 2 * math.pi * k / n)) for k in range(n)]


def obox(p, q, y0, y1, w, c):
    """A box along the segment p→q (plan), w thick, from y0 to y1."""
    (x0, z0), (x1, z1) = p, q
    L = math.hypot(x1 - x0, z1 - z0)
    a = math.atan2(-(z1 - z0), x1 - x0)
    return box(L, y1 - y0, w, c).R(0, a, 0).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def ccw(ring):
    return list(ring) if ring_area(ring) > 0 else list(ring)[::-1]


def centroid(ring):
    P = np.asarray(ring, float)
    return float(P[:, 0].mean()), float(P[:, 1].mean())


def fr(p, n):
    """A wall frame at plan point p with outward normal n: (origin, tangent, normal); u runs along the tangent."""
    nn = np.array([n[0], 0.0, n[1]], float)
    nn /= np.linalg.norm(nn)
    return np.array([p[0], 0.0, p[1]], float), np.array([nn[2], 0.0, -nn[0]]), nn


def plane_poly(pts_uv, origin, t, n, c):
    pts, tris = triangulate(pts_uv)
    o = np.asarray(origin, float)
    V = np.array([o + u * np.asarray(t) + np.array([0, v, 0]) for u, v in pts])
    m = Mesh(V, tris, c)
    if np.dot(np.cross(t, [0.0, 1.0, 0.0]), n) < 0:
        m.f = m.f[:, ::-1]
    return m


def poly_on(F, pts, eps, c):
    o, t, n = F
    return plane_poly(pts, o + n * eps, t, n, c)


def rect_on(F, s, y0, w, h, eps, c):
    return poly_on(F, [(s - w / 2, y0), (s + w / 2, y0), (s + w / 2, y0 + h), (s - w / 2, y0 + h)], eps, c)


def lancet_pts(s, y0, w, h, sharp=0.9, seg=4):
    R = max(sharp, 0.5) * w
    rise = math.sqrt(max(R * R - (R - w / 2) ** 2, 0.0))
    ys = y0 + h - rise
    aa = math.acos(max(-1.0, min(1.0, (w / 2 - R) / R)))
    pts = [(s - w / 2, y0), (s + w / 2, y0)]
    cr = s + w / 2 - R
    pts += [(cr + R * math.cos(a), ys + R * math.sin(a)) for a in np.linspace(0, math.pi - aa, seg + 1)]
    cl = s - w / 2 + R
    pts += [(cl + R * math.cos(a), ys + R * math.sin(a)) for a in np.linspace(aa, math.pi, seg + 1)[1:]]
    out = []
    for p in pts:
        if not out or math.dist(out[-1], p) > 1e-4:
            out.append(p)
    if math.dist(out[0], out[-1]) < 1e-4:
        out.pop()
    return out


def lancet_on(F, s, y0, w, h, eps, c, sharp=0.9):
    return poly_on(F, lancet_pts(s, y0, w, h, sharp), eps, c)


def disc_on(F, s, y, r, eps, c, seg=12):
    return poly_on(F, [(s + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, seg, endpoint=False)], eps, c)


def slab(F, pts_uv, thick, c, off=0.0):
    """A solid plate: a polygon drawn in a wall plane (u, height), thick along the frame's normal."""
    o, t, n = F
    pts, tris = triangulate(pts_uv)
    k = len(pts)

    def P(u, v, w):
        return o + t * u + np.array([0, v, 0]) + n * w

    V = [P(u, v, off + thick / 2) for u, v in pts] + [P(u, v, off - thick / 2) for u, v in pts]
    f = [tuple(tr) for tr in tris] + [(a + k, c_ + k, b + k) for a, b, c_ in tris]
    m = Mesh(V, f, c)
    if np.dot(np.cross(m.v[f[0][1]] - m.v[f[0][0]], m.v[f[0][2]] - m.v[f[0][0]]), n) < 0:
        m.f = m.f[:, ::-1]
    R = ccw(pts.tolist())
    rim = []
    for i in range(len(R)):
        (u0, v0), (u1, v1) = R[i], R[(i + 1) % len(R)]
        a, b = P(u0, v0, off + thick / 2), P(u1, v1, off + thick / 2)
        cc, d = P(u1, v1, off - thick / 2), P(u0, v0, off - thick / 2)
        rim.append(Mesh([a, b, cc, d], [(0, 2, 1), (0, 3, 2)], c))
    return merge([m] + rim)


def gable_z(z0, z1, hw, y0, y1, c, xc=0.0):
    """Two roof slopes along z (ridge at x = xc)."""
    V = [(xc - hw, y0, z0), (xc - hw, y0, z1), (xc, y1, z1), (xc, y1, z0),
         (xc + hw, y0, z0), (xc + hw, y0, z1), (xc, y1, z1), (xc, y1, z0)]
    return Mesh(V, [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)], c)


def gable_x(x0, x1, hw, y0, y1, c, zc=0.0):
    V = [(x0, y0, zc - hw), (x1, y0, zc - hw), (x1, y1, zc), (x0, y1, zc),
         (x0, y0, zc + hw), (x1, y0, zc + hw), (x1, y1, zc), (x0, y1, zc)]
    return Mesh(V, [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)], c)


def lean_x(xi, xo, z0, z1, yi, yo, c=LEAD):
    """A lean-to roof along z, from the wall at x = xi (height yi) down to x = xo (height yo)."""
    return Mesh([(xi, yi, z0), (xi, yi, z1), (xo, yo, z1), (xo, yo, z0)], [(0, 1, 2), (0, 2, 3)], c)


def lean_z(zi, zo, x0, x1, yi, yo, c=LEAD):
    return Mesh([(x0, yi, zi), (x1, yi, zi), (x1, yo, zo), (x0, yo, zo)], [(0, 1, 2), (0, 2, 3)], c)


def pyramid(ring, y0, y1, c, apex=None):
    cx, cz = centroid(ring) if apex is None else apex
    R = ccw(ring)
    V = [(x, y0, z) for x, z in R] + [(cx, y1, cz)]
    k = len(R)
    return Mesh(V, [(i, k, (i + 1) % k) for i in range(k)], c)


def parapet(ring, y, h, w, c, closed=True):
    R = ccw(ring)
    ms = []
    n = len(R) if closed else len(R) - 1
    for i in range(n):
        p, q = np.array(R[i]), np.array(R[(i + 1) % len(R)])
        L = np.linalg.norm(q - p)
        if L < 0.3:
            continue
        e = (q - p) / L
        nrm = np.array([e[1], -e[0]])
        ms.append(obox(p - nrm * w / 2, q - nrm * w / 2, y, y + h, w, c))
    return merge(ms)


def octo(cx, cz, r, y0, y1, c, rot=math.pi / 8):
    return cyl(r, r, y1 - y0, c, seg=8).R(0, rot, 0).T(cx, y0, cz)


def pinnacle(cx, cz, y0, r, h, c=STONE_L, seg=8):
    """An octagonal or square pinnacle: a short shaft and a tall spirelet."""
    return merge([cyl(r, r, h * 0.3, c, seg=seg).T(cx, y0, cz),
                  cyl(r * 1.08, 0.03, h * 0.7, c, seg=seg).T(cx, y0 + h * 0.3, cz)])


def turret(cx, cz, r, y0, y1, h_sp, c=None, spire_c=STONE_L, minis=True):
    """An octagonal stair turret with a stone spirelet and four little pinnacles round its foot."""
    c = c or stone(1.0)
    ms = [octo(cx, cz, r, y0, y1, c), octo(cx, cz, r * 1.12, y1 - 0.6, y1, STONE_L),
          cyl(r * 0.95, 0.04, h_sp, spire_c, seg=8).R(0, math.pi / 8, 0).T(cx, y1, cz)]
    if minis:
        for k in range(4):
            a = math.pi / 4 + k * math.pi / 2
            ms.append(pinnacle(cx + r * 1.05 * math.cos(a), cz + r * 1.05 * math.sin(a), y1, 0.22, h_sp * 0.3))
    return merge(ms)


def figure(x, y, z, h, c=STONE_L):
    r = h * 0.15
    body = cyl(r, r * 0.7, h * 0.8, c, seg=5)
    head = sphere(r * 0.62, c, 5, 3).T(0, h * 0.8 + r * 0.5, 0)
    return merge([body, head]).T(x, y, z)


# ── Trees ────────────────────────────────────────────────────────────────────
def blob(cx, cy, cz, r, flat, col, seed, seg=6, rings=4):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.3, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def limb(p0, p1, r0, r1, col, seg=5, bend=0.0, n=2):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = []
    pts = [p0 + (p1 - p0) * t + np.array([0, bend * math.sin(math.pi * t), 0]) for t in np.linspace(0, 1, n + 1)]
    for k in range(n):
        r = r0 + (r1 - r0) * (k + 0.5) / n
        out.append(tube([pts[k], pts[k + 1]], r, col, seg))
    return out


def bark(col, seed):
    rr = np.random.default_rng(seed)
    return tuple(np.clip(np.asarray(col) * (0.92 + 0.16 * rr.random()), 0, 1))


def cedar(x, z, y, h, crown, seed):
    """Lebanon cedar: a massive trunk that forks into ascending limbs carrying wide flat tables of foliage."""
    rr = np.random.default_rng(seed)
    BK = bark((0.36, 0.31, 0.27), seed)
    FOL = (0.17, 0.27, 0.22)
    out = [cyl(1.4, 1.0, 1.5, BK, 8).T(x, y, z)]
    fork = (x, y + h * 0.3, z)
    out += limb((x, y + 1.4, z), fork, 1.0, 0.85, BK, 7)
    tops = []
    for j in range(4):
        a = j * 2 * math.pi / 4 + rr.normal(0, 0.3)
        d = crown * (0.15 + 0.08 * rr.random())
        top = (x + d * math.cos(a), y + h * (0.6 + 0.2 * rr.random()), z + d * math.sin(a))
        out += limb(fork, top, 0.55, 0.25, BK, 6)
        tops.append(top)
    tiers = [(0.32, 6, 0.45), (0.46, 6, 0.42), (0.6, 5, 0.36), (0.73, 5, 0.28), (0.85, 3, 0.18), (0.96, 1, 0.0)]
    for ti, (t, npad, rad) in enumerate(tiers):
        for j in range(npad):
            a = j * 2 * math.pi / npad + ti * 0.7 + rr.normal(0, 0.25)
            d = crown * rad * (0.6 + 0.4 * rr.random())
            py = y + h * t + rr.normal(0, 0.4)
            px, pz = x + d * math.cos(a), z + d * math.sin(a)
            if rad > 0.2:
                src = min(tops, key=lambda p: (p[0] - px) ** 2 + (p[2] - pz) ** 2)
                out += limb((src[0], min(src[1], py - 0.5), src[2]), (px, py - 0.4, pz), 0.25, 0.1, BK, 4, n=1)
            pr = crown * (0.13 + 0.04 * rr.random()) * (1 - 0.35 * t)
            for b in range(2):
                ba = rr.uniform(0, 2 * math.pi); bd = pr * 0.5 * rr.random()
                out.append(blob(px + bd * math.cos(ba), py + rr.normal(0, 0.15), pz + bd * math.sin(ba),
                                pr * (0.8 + 0.3 * rr.random()), 0.3, FOL, seed + ti * 31 + j * 5 + b))
    return out


def broadleaf(x, z, y, h, crown, seed):
    """A broad-leaved tree of the Close (lime, plane, beech): a trunk, a few boughs, a rounded crown of clumps."""
    rr = np.random.default_rng(seed)
    BK = bark((0.36, 0.32, 0.27), seed)
    FOL = tuple(np.clip(np.array((0.24, 0.36, 0.16)) * (0.9 + 0.2 * rr.random()), 0, 1))
    out = limb((x, y, z), (x, y + h * 0.5, z), 0.45, 0.32, BK, 6)
    cy, ry, rxz = y + h * 0.64, h * 0.33, crown / 2
    for k in range(9):
        u = rr.normal(size=3); u /= np.linalg.norm(u)
        u[1] = abs(u[1]) * 0.8 - 0.15
        f = 0.55 + 0.3 * rr.random()
        p = (x + u[0] * rxz * f, cy + u[1] * ry * f, z + u[2] * rxz * f)
        if k < 4:
            out += limb((x, y + h * 0.45, z), p, 0.22, 0.1, BK, 4, n=1)
        out.append(blob(*p, crown * (0.3 + 0.08 * rr.random()), 0.8, FOL, seed + k))
    return out


# ── Lawn helpers ─────────────────────────────────────────────────────────────
def clip_box(P, box_):
    """Sutherland–Hodgman clip of a polygon to an axis-aligned box (x0, x1, z0, z1)."""
    x0, x1, z0, z1 = box_
    for axis, lim, keep_lo in ((0, x0, False), (0, x1, True), (1, z0, False), (1, z1, True)):
        out = []
        n = len(P)
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            ina = a[axis] <= lim if keep_lo else a[axis] >= lim
            inb = b[axis] <= lim if keep_lo else b[axis] >= lim
            if ina:
                out.append(a)
            if ina != inb:
                t = (lim - a[axis]) / (b[axis] - a[axis])
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        P = out
    clean = []
    for p in P:
        if not clean or math.dist(clean[-1], p) > 0.05:
            clean.append(p)
    return clean


def inside(P, x, z):
    c = False
    n = len(P)
    for i in range(n):
        (xa, za), (xb, zb) = P[i], P[(i + 1) % n]
        if (za > z) != (zb > z) and x < xa + (z - za) * (xb - xa) / (zb - za):
            c = not c
    return c


def path_strip(pts, w, y, c):
    ms = []
    for p, q in zip(pts, pts[1:]):
        ms.append(obox(p, q, y - 0.3, y, w, c))
    for p in pts[1:-1]:
        ms.append(cyl(w / 2, w / 2, 0.3, c, seg=8).T(p[0], y - 0.3, p[1]))
    return merge(ms)


# ── Building ─────────────────────────────────────────────────────────────────
N_BUTT = [13.15, 19.1, 25.0, 30.8, 48.4, 54.3, 60.0]          # north aisle buttresses (OSM), z
S_BUTT = [13.15, 19.1, 25.0, 30.8, 36.7, 42.6, 48.4, 54.3, 60.0]
P_BUTT = [-19.0, -44.6, -50.3]                                 # presbytery buttresses (OSM, both sides)


def bays(edges):
    return [(a + b) / 2 for a, b in zip(edges, edges[1:])]


def build():
    parts = {k: [] for k in ("stone", "decor", "glass", "roofs", "spire", "metal", "statues", "ground", "trees")}
    S, D, G, Rf, Sp, Me, St, Gr, Tr = (parts[k] for k in ("stone", "decor", "glass", "roofs", "spire", "metal",
                                                           "statues", "ground", "trees"))

    # ── Bodies: aisles (the whole outline), then the high vessels ────────
    S.append(walls(OUTLINE, FOUND, AISLE_H, stone()))
    S.append(cap(OUTLINE, AISLE_H - 0.6, LEAD_D))
    S.append(parapet(OUTLINE, AISLE_H, 0.9, 0.4, STONE_L))
    S.append(B(-AW + 0.5, AW - 0.5, FOUND, 0.4, -53, 67, STONE_D))           # floor plinth (hidden)
    vessels = [rect(-NW, NW, Z_E, Z_W), rect(-32.7, 33.0, -7.0, 6.85), rect(-23.1, 23.8, -34.6, -24.2)]
    for P in vessels:
        S.append(extrude(P, AISLE_H - 1.0, EAVE, stone(1.01), top_c=LEAD_D))
        S.append(parapet(P, EAVE, 0.8, 0.35, STONE_L))
    # corbel table under the clerestory parapet
    for P in vessels:
        S.append(parapet(P, EAVE - 0.5, 0.5, 0.6, STONE_L))

    # ── High roofs: nave + choir, main and eastern transepts ─────────────
    Rf.append(gable_z(Z_E, Z_W - 0.3, NW + 0.2, EAVE, RIDGE, LEAD))
    Rf.append(gable_x(-32.4, 32.7, 6.95 + 0.2, EAVE, RIDGE, LEAD, zc=-0.07))
    Rf.append(gable_x(-22.8, 23.5, 5.2 + 0.2, EAVE, RIDGE_E, LEAD, zc=-29.4))
    Me.append(B(-0.15, 0.15, RIDGE, RIDGE + 0.4, Z_E, Z_W - 0.5, LEAD_D))
    # gable walls of the high roofs: presbytery east end and the four transept fronts
    for F, hw, yr in ((fr((0, Z_E), (0, -1)), NW, RIDGE),
                      (fr((-32.7, -0.07), (-1, 0)), 6.95, RIDGE), (fr((33.0, -0.07), (1, 0)), 6.95, RIDGE),
                      (fr((-23.1, -29.4), (-1, 0)), 5.2, RIDGE_E), (fr((23.8, -29.4), (1, 0)), 5.2, RIDGE_E)):
        S.append(slab(F, [(-hw - 0.3, EAVE - 0.2), (hw + 0.3, EAVE - 0.2), (0, yr + 1.2)], 1.0, stone(1.02), off=-0.3))
        S.append(B(-0.12, 0.12, 0, 2.2, -0.12, 0.12, STONE_L).T(*(F[0] + F[2] * 0.1 + np.array([0, yr + 1.0, 0]))))
        S.append(B(-0.8, 0.8, 0, 0.25, -0.12, 0.12, STONE_L).R(0, math.atan2(F[1][2], F[1][0]) * -1, 0)
                 .T(*(F[0] + F[2] * 0.1 + np.array([0, yr + 2.4, 0]))))
        # lancets in the gable and a roundel
        for k in (-1, 0, 1):
            G.append(lancet_on(F, k * hw * 0.28, EAVE + 1.0, hw * 0.16, (yr - EAVE) * (0.55 if k else 0.7), 0.2, GLASS))
        D.append(disc_on(F, 0, EAVE + (yr - EAVE) * 0.82, hw * 0.1, 0.22, STONE_D))

    # ── Aisle roofs (lead lean-tos) ──────────────────────────────────────
    for sx in (-1, 1):
        for z0, z1 in ((6.85, Z_W - 0.3), (-24.2, -14.0), (-53.0, -41.65)):
            Rf.append(lean_x(sx * NW, sx * (AW - 0.3), z0, z1, AISLE_IN, AISLE_H + 0.3))
    # east aisles of the transepts
    for (x0, x1), zi, zo in (((-32.4, 32.7), -7.0, -13.85), ((-22.8, 23.5), -34.6, -41.4)):
        Rf.append(lean_z(zi, zo, x0, x1, AISLE_IN, AISLE_H + 0.3))
    # retrochoir aisles and the Trinity Chapel (lower gabled roofs)
    Rf.append(gable_z(-75.6, Z_E + 0.1, 10.1, AISLE_H, 20.0, LEAD, xc=0.12))
    for xc in (-11.6, 11.68):
        Rf.append(gable_z(-64.2, Z_E + 0.1, 2.05, AISLE_H, 15.0, LEAD, xc=xc))
    F = fr((0.12, -75.83), (0, -1))
    S.append(slab(F, [(-10.0, AISLE_H - 0.3), (10.0, AISLE_H - 0.3), (0, 21.2)], 0.8, stone(1.02), off=-0.2))
    for k, (w, h) in zip((-1, 0, 1), ((1.6, 7.5), (1.9, 9.0), (1.6, 7.5))):
        G.append(lancet_on(F, k * 3.0, 2.2, w, h, 0.12, GLASS))
    G.append(lancet_on(F, 0, 13.5, 1.2, 4.5, 0.25, GLASS))
    for sx in (-1, 1):
        F = fr((sx * 9.84, -70.2), (sx, 0))
        for s in (-2.8, 2.8):
            G.append(lancet_on(F, s, 2.2, 1.6, 7.5, 0.12, GLASS))
        F = fr((sx * 11.6, -64.4), (0, -1))
        S.append(slab(F, [(-2.0, AISLE_H - 0.3), (2.0, AISLE_H - 0.3), (0, 15.6)], 0.6, stone(1.02), off=-0.15))
        G.append(lancet_on(F, 0, 2.2, 1.7, 8.0, 0.12, GLASS))
    for sx, x in ((-1, -9.7), (1, 9.93)):
        S.append(octo(x, -75.8, 0.9, FOUND, 15.5, stone(0.99)))
        S.append(pinnacle(x, -75.8, 15.5, 0.75, 4.5))

    # ── North porch ──────────────────────────────────────────────────────
    Rf.append(gable_x(-25.8, -13.4, 4.3, AISLE_H, 18.0, LEAD, zc=39.4))
    F = fr((-25.55, 39.4), (-1, 0))
    S.append(slab(F, [(-4.4, AISLE_H - 0.3), (4.4, AISLE_H - 0.3), (0, 18.8)], 0.8, stone(1.03), off=-0.2))
    D.append(lancet_on(F, 0, 0, 4.2, 7.2, 0.12, STONE_D))
    D.append(rect_on(F, 0, 0, 2.6, 3.6, 0.16, DOOR))
    D.append(lancet_on(F, 0, 8.6, 1.6, 4.8, 0.14, STONE_D))
    for k in (-1, 1):
        D.append(lancet_on(F, k * 1.7, 9.0, 0.8, 3.0, 0.14, STONE_D))
        S.append(pinnacle(-25.6, 39.4 + k * 4.1, AISLE_H + 0.9, 0.45, 4.5))
    for z in (36.7, 42.6):
        S.append(B(-27.0, -25.4, FOUND, 9.5, z - 0.45, z + 0.45, stone(0.98)))

    # ── Buttresses with pinnacles and small flying buttresses ────────────
    def buttress(x_out_sign, z, x_wall, flyer=True, depth=1.9):
        x0 = x_wall
        x1 = x_wall + x_out_sign * depth
        lo, hi = sorted((x0, x1))
        S.append(B(lo, hi, FOUND, AISLE_H - 1.5, z - 0.42, z + 0.42, stone(0.98)))
        S.append(B(lo + (0.6 if x_out_sign < 0 else 0), hi - (0.6 if x_out_sign > 0 else 0), AISLE_H - 1.5, AISLE_H + 2.2,
                   z - 0.38, z + 0.38, stone(0.99)))
        xp = x0 + x_out_sign * (depth * 0.45)
        S.append(pinnacle(xp, z, AISLE_H + 2.2, 0.42, 4.6, seg=4))
        if flyer:
            xw = x_out_sign * NW
            F = fr((xp, z), (0, 1))
            o, t, n = F
            L = abs(xw - xp)
            sgn = 1 if np.dot(t, [xw - xp, 0, 0]) > 0 else -1
            S.append(slab(F, [(0, AISLE_H + 3.0), (sgn * L, EAVE - 5.2), (sgn * L, EAVE - 3.2), (0, AISLE_H + 4.4)],
                          0.45, stone(1.02)))

    for z in N_BUTT:
        buttress(-1, z, -AW)
    for z in S_BUTT:
        buttress(1, z, AW)
    for z in P_BUTT:
        buttress(-1, z, -AW)
        buttress(1, z, AW)

    # ── Windows: aisles (pairs of lancets) and clerestory (triplets) ─────
    n_edges = [6.85, 13.15, 19.1, 25.0, 30.8, 36.7, 42.6, 48.4, 54.3, 60.0, 65.2]
    nave_bays = bays(n_edges)
    pres_bays = [-16.6, -21.6, -43.05, -47.45, -51.65]
    for sx in (-1, 1):
        for z in nave_bays + pres_bays:
            porch = sx < 0 and 35.0 < z < 44.0
            F = fr((sx * AW, z), (sx, 0))
            if not porch:
                for s in (-1.05, 1.05):
                    D.append(lancet_on(F, s, 2.4, 1.5, 7.6, 0.08, STONE_D))
                    G.append(lancet_on(F, s, 2.6, 1.15, 7.2, 0.14, GLASS))
            F = fr((sx * NW, z), (sx, 0))
            for s, h in ((-1.5, 4.6), (0.0, 5.6), (1.5, 4.6)):
                G.append(lancet_on(F, s, AISLE_IN + 0.6, 1.05, h, 0.12, GLASS))
            D.append(rect_on(F, 0, AISLE_IN + 0.3, 4.8, 0.3, 0.1, STONE_L))
    # transepts: west walls full height (two tiers), east aisle walls and clerestory
    for x in (-29.5, -23.0, -16.6, 16.7, 23.1, 29.6):
        F = fr((x, 6.85), (0, 1))
        for s in (-1.0, 1.0):
            G.append(lancet_on(F, s, 2.5, 1.2, 7.4, 0.12, GLASS))
        for s, h in ((-1.5, 5.6), (0.0, 6.8), (1.5, 5.6)):
            G.append(lancet_on(F, s, 15.0, 1.05, h, 0.12, GLASS))
        F = fr((x, -14.0), (0, -1))
        for s in (-1.0, 1.0):
            G.append(lancet_on(F, s, 2.5, 1.2, 7.4, 0.12, GLASS))
        F = fr((x, -7.0), (0, -1))
        for s, h in ((-1.5, 4.6), (0.0, 5.6), (1.5, 4.6)):
            G.append(lancet_on(F, s, AISLE_IN + 0.6, 1.05, h, 0.12, GLASS))
    for x in (-20.4, -16.1, 16.2, 20.8):
        F = fr((x, -24.2), (0, 1))
        for s in (-0.9, 0.9):
            G.append(lancet_on(F, s, 2.5, 1.1, 7.4, 0.12, GLASS))
        for s, h in ((-1.3, 5.2), (0.0, 6.3), (1.3, 5.2)):
            G.append(lancet_on(F, s, 15.0, 0.95, h, 0.12, GLASS))
        F = fr((x, -41.65), (0, -1))
        for s in (-0.9, 0.9):
            G.append(lancet_on(F, s, 2.5, 1.1, 7.4, 0.12, GLASS))
        F = fr((x, -34.6), (0, -1))
        for s, h in ((-1.3, 4.6), (0.0, 5.6), (1.3, 4.6)):
            G.append(lancet_on(F, s, AISLE_IN + 0.6, 0.95, h, 0.12, GLASS))
    # transept fronts: tall lancets in two tiers, the aisle bay, corner turrets with spirelets
    for xf, zc, hw, zs, (za0, za1) in ((-32.71, -0.07, 6.95, (-7.0, 6.85), (-14.1, -7.0)),
                                      (33.0, -0.07, 6.95, (-7.0, 6.85), (-13.7, -7.0)),
                                      (-23.1, -29.4, 5.2, (-34.6, -24.2), (-41.6, -34.6)),
                                      (23.8, -29.4, 5.2, (-34.6, -24.2), (-41.6, -34.6))):
        sx = 1 if xf > 0 else -1
        F = fr((xf, zc), (sx, 0))
        k3 = hw * 0.36
        for s, h in ((-k3, 8.0), (0.0, 9.2), (k3, 8.0)):
            G.append(lancet_on(F, s, 2.5, hw * 0.24, h, 0.12, GLASS))
        for s, h in ((-k3, 7.2), (0.0, 8.4), (k3, 7.2)):
            G.append(lancet_on(F, s, 14.2, hw * 0.22, h, 0.12, GLASS))
        D.append(rect_on(F, 0, 12.8, 2 * hw, 0.4, 0.1, STONE_L))
        Fa = fr((xf, (za0 + za1) / 2), (sx, 0))
        for s in (-0.9, 0.9):
            G.append(lancet_on(Fa, s, 2.5, 1.15, 7.4, 0.12, GLASS))
        for z in zs:
            S.append(turret(xf + sx * 0.3, z, 1.35, FOUND, EAVE + 3.5, 8.5))
        S.append(B(min(xf, xf + sx * 1.1), max(xf, xf + sx * 1.1), FOUND, AISLE_H + 1.0, za0 - 0.4, za0 + 0.4, stone(0.98)))
    # the presbytery east wall above the retrochoir roofs: three lancets
    F = fr((0, Z_E), (0, -1))
    for s, h in ((-2.4, 4.0), (0.0, 4.8), (2.4, 4.0)):
        G.append(lancet_on(F, s, 20.4, 1.3, h, 0.12, GLASS))
    for x in (-NW, NW):
        S.append(turret(x, Z_E - 0.3, 1.0, AISLE_H, EAVE + 2.5, 6.0, minis=False))

    # ── The crossing tower and the spire ─────────────────────────────────
    T = 7.0
    S.append(B(-T, T, EAVE - 1.0, 49.0, -T, T, stone(1.0)))
    S.append(B(-T + 0.3, T - 0.3, 49.0, TOWER_TOP - 1.2, -T + 0.3, T - 0.3, stone(1.01)))
    for y, d in ((40.8, 0.25), (48.6, 0.35), (57.8, 0.2), (TOWER_TOP - 1.6, 0.35)):
        S.append(B(-T - d, T + d, y, y + 0.5, -T - d, T + d, STONE_L))
    S.append(parapet(rect(-T, T, -T, T), TOWER_TOP - 1.2, 1.2, 0.4, STONE_L))
    for nrm in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        F = fr((nrm[0] * T, nrm[1] * T), nrm)
        # lower stage: a band of blind lancets with three open pairs
        for k in range(-4, 5):
            D.append(lancet_on(F, k * 1.3, 36.8, 0.85, 3.6, 0.1, STONE_D))
        for s in (-3.6, 0.0, 3.6):
            for d in (-0.6, 0.6):
                D.append(lancet_on(F, s + d, 42.0, 0.9, 6.0, 0.1, DARK))
        # upper stage: two tall double windows with blind arcading
        F2 = fr((nrm[0] * (T - 0.3), nrm[1] * (T - 0.3)), nrm)
        for s in (-2.9, 2.9):
            D.append(lancet_on(F2, s, 50.0, 3.4, 13.8, 0.1, STONE_D))
            for d in (-0.8, 0.8):
                D.append(lancet_on(F2, s + d, 50.6, 1.2, 10.8, 0.16, DARK))
            D.append(disc_on(F2, s, 62.2, 0.7, 0.17, STONE_L, seg=8))
        for s in (-5.6, 0.0, 5.6):
            D.append(lancet_on(F2, s, 51.0, 0.9, 11.0, 0.08, STONE_D))
        for k in range(-5, 6):
            D.append(lancet_on(F2, k * 1.15, 64.3, 0.75, 2.4, 0.1, STONE_D))
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = sx * (T - 0.2), sz * (T - 0.2)
            S.append(octo(cx, cz, 1.25, EAVE, TOWER_TOP + 0.6, stone(1.02)))
            S.append(octo(cx, cz, 1.4, TOWER_TOP - 1.6, TOWER_TOP - 1.0, STONE_L))
            S.append(pinnacle(cx, cz, TOWER_TOP + 0.6, 1.0, 10.5))
            for k in range(3):                          # the cluster of little pinnacles round the big one
                a = math.atan2(sz, sx) + (k - 1) * 0.9
                S.append(pinnacle(cx - 1.3 * math.cos(a) * 0.9, cz - 1.3 * math.sin(a) * 0.9, TOWER_TOP, 0.35, 5.5))
    for nrm in ((0, 1), (0, -1), (1, 0), (-1, 0)):        # pinnacles in the middle of each parapet
        for s in (-2.5, 2.5):
            px = nrm[0] * (T - 0.2) + (s if nrm[0] == 0 else 0)
            pz = nrm[1] * (T - 0.2) + (s if nrm[1] == 0 else 0)
            S.append(pinnacle(px, pz, TOWER_TOP, 0.32, 4.5))
    # the octagonal spire: flat faces to ±x/±z, apothem 5.0 m at the foot (OSM part 929166111)
    apo = 5.0
    Rc = apo / math.cos(math.pi / 8)
    Sp.append(cyl(Rc, 0.25, SPIRE_TOP - TOWER_TOP, stone(1.0), seg=8).R(0, math.pi / 8, 0).T(0, TOWER_TOP, 0))
    for yb in (79.5, 92.5, 104.0):                        # carved bands of the spire
        t = (yb - TOWER_TOP) / (SPIRE_TOP - TOWER_TOP)
        r = Rc + (0.25 - Rc) * t
        Sp.append(cyl(r + 0.12, r + 0.02, 1.4, STONE_D, seg=8).R(0, math.pi / 8, 0).T(0, yb, 0))
        Sp.append(cyl(r + 0.16, r + 0.16, 0.25, STONE_L, seg=8).R(0, math.pi / 8, 0).T(0, yb + 1.4, 0))
    for k in range(8):                                    # ribs on the arrises
        a = k * math.pi / 4
        p0 = (Rc * math.cos(a), TOWER_TOP, Rc * math.sin(a))
        p1 = (0.25 * math.cos(a), SPIRE_TOP, 0.25 * math.sin(a))
        Sp.append(tube([p0, p1], 0.16, STONE_L, 4))
    for nrm in ((0, 1), (0, -1), (1, 0), (-1, 0)):        # lucarnes on the four cardinal faces
        F = fr((nrm[0] * apo, nrm[1] * apo), nrm)
        Sp.append(slab(F, [(-1.5, TOWER_TOP), (1.5, TOWER_TOP), (1.5, 73.5), (0, 76.0), (-1.5, 73.5)], 1.6, stone(1.04), off=0.2))
        D.append(lancet_on(F, 0, TOWER_TOP + 0.6, 1.4, 3.6, 1.05, DARK))
        Sp.append(pinnacle(*(F[0] + F[2] * 0.6 + np.array([0, 0, 0]))[[0, 2]], 75.6, 0.18, 1.6))
    Me.append(sphere(0.35, GOLD, 8, 5).T(0, SPIRE_TOP + 0.1, 0))
    Me.append(B(-0.08, 0.08, SPIRE_TOP + 0.3, 123.0, -0.08, 0.08, GOLD))
    Me.append(B(-0.55, 0.55, 122.0, 122.18, -0.08, 0.08, GOLD))

    # ── The west front (screen façade) ───────────────────────────────────
    S.append(B(-12.6, 12.55, FOUND, 26.6, Z_W - 0.8, Z_F, stone(1.03)))
    S.append(parapet(rect(-12.6, 12.55, Z_W - 0.8, Z_F), 26.6, 0.9, 0.4, STONE_L))
    Fw = fr((0, Z_F), (0, 1))
    S.append(slab(Fw, [(-6.4, 26.4), (6.4, 26.4), (0, 33.6)], 1.6, stone(1.04), off=-0.6))
    S.append(B(-0.12, 0.12, 33.4, 35.0, Z_F - 0.7, Z_F - 0.5, STONE_L))
    S.append(B(-0.6, 0.6, 34.2, 34.42, Z_F - 0.7, Z_F - 0.5, STONE_L))
    for k, s in enumerate((-2.1, -0.7, 0.7, 2.1)):                   # four lancets of the gable
        D.append(lancet_on(Fw, s, 27.0, 0.9, 2.6 if k in (0, 3) else 3.2, 0.12, STONE_D))
    D.append(disc_on(Fw, 0, 31.2, 0.9, 0.12, STONE_D, seg=10))
    # the two niched buttresses with their pinnacles
    for xb in (-5.95, 5.95):
        S.append(B(xb - 0.75, xb + 0.75, FOUND, 27.4, Z_F - 0.5, Z_F + 0.7, stone(1.02)))
        S.append(pinnacle(xb, Z_F + 0.1, 27.4, 0.7, 5.0))
    # corner turrets: square, 4.5 m, with octagonal spirelets
    for xa, xb in ((-17.1, -12.6), (12.55, 17.05)):
        S.append(B(xa, xb, FOUND, 28.5, 65.25, Z_F, stone(1.02)))
        S.append(parapet(rect(xa, xb, 65.25, Z_F), 28.5, 0.6, 0.3, STONE_L))
        cx, cz = (xa + xb) / 2, (65.25 + Z_F) / 2
        S.append(cyl(2.1, 0.05, 7.4, STONE_L, seg=8).R(0, math.pi / 8, 0).T(cx, 28.6, cz))
        for sx in (-1, 1):
            for sz in (-1, 1):
                S.append(pinnacle(cx + sx * 1.9, cz + sz * 1.9, 29.1, 0.3, 3.2))
        Fe = fr((xb if xa > 0 else xa, cz), (1 if xa > 0 else -1, 0))   # niches round the outer face too
        for y0 in (8.0, 13.2, 18.0, 22.6):
            for s in (-1.1, 1.1):
                D.append(lancet_on(Fe, s, y0, 1.0, 3.2, 0.08, STONE_D))
                q = Fe[0] + Fe[1] * s + Fe[2] * 0.25
                St.append(figure(float(q[0]), y0 + 0.3, float(q[2]), 2.4))
    # niches with statues: turret fronts, side bays, buttresses (five tiers, Wikipedia: 73 statues)
    tiers = (8.0, 13.2, 18.0, 22.6)
    for xc, w, n, rows in ((-14.85, 4.5, 2, tiers), (14.8, 4.5, 2, tiers), (-5.95, 1.5, 1, tiers), (5.95, 1.5, 1, tiers),
                          (-9.3, 6.5, 4, (18.0, 22.6)), (9.25, 6.5, 4, (18.0, 22.6)), (0.0, 10.4, 7, (23.0,))):
        zf = Z_F + (0.7 if w < 2 else 0.0)
        for y0 in rows:
            for k in range(n):
                s = xc - w / 2 + (k + 0.5) * w / n
                D.append(lancet_on(fr((s, zf), (0, 1)), 0, y0, min(1.1, w / n * 0.75), 3.2, 0.08, STONE_D))
                St.append(figure(s, y0 + 0.3, zf + 0.25, 2.4))
        for y in (7.4, 12.6, 17.4, 22.0):                             # string courses
            if not (abs(xc) < 1 and y < 22.5):
                D.append(rect_on(fr((xc, zf), (0, 1)), 0, y, w + 0.1, 0.35, 0.1, STONE_L))
    # the great triple window of the nave and the side windows of the aisles
    for s, w, h in ((-2.65, 1.8, 8.2), (0.0, 2.6, 9.6), (2.65, 1.8, 8.2)):
        D.append(lancet_on(Fw, s, 13.0, w + 0.5, h + 0.4, 0.08, STONE_D))
        G.append(lancet_on(Fw, s, 13.1, w, h, 0.14, GLASS))
    for xc in (-9.3, 9.25):
        F = fr((xc, Z_F), (0, 1))
        for y0, h in ((5.3, 4.6), (12.9, 4.2)):
            D.append(lancet_on(F, 0, y0 - 0.2, 3.3, h + 0.6, 0.08, STONE_D))
            for s in (-0.75, 0.75):
                G.append(lancet_on(F, s, y0, 1.15, h, 0.14, GLASS))
        D.append(lancet_on(F, 0, 0.0, 1.6, 3.2, 0.1, STONE_D))                 # side doorways
        D.append(rect_on(F, 0, 0.0, 1.2, 2.4, 0.14, DOOR))
    # the central porch: a gabled triple doorway projecting from the screen
    S.append(B(-4.3, 4.3, FOUND, 7.0, Z_F - 0.2, Z_F + 1.3, stone(1.04)))
    Fp = fr((0, Z_F + 1.3), (0, 1))
    S.append(slab(Fp, [(-4.3, 6.8), (4.3, 6.8), (0, 10.0)], 0.6, STONE_L, off=-0.3))
    D.append(lancet_on(Fp, 0, 0.0, 4.6, 6.2, 0.08, STONE_D, sharp=0.8))
    D.append(rect_on(Fp, 0, 0.0, 3.6, 3.8, 0.12, DOOR))
    D.append(rect_on(Fp, 0, 0.0, 0.35, 3.8, 0.16, STONE_L))
    for s in (-3.25, 3.25):
        D.append(lancet_on(Fp, s, 0.0, 1.1, 4.0, 0.1, STONE_D))
    St.append(figure(0.0, 7.6, Z_F + 1.0, 2.3))
    D.append(poly_on(Fw, [(-1.0, 29.0), (0, 30.8), (1.0, 29.0), (0, 27.2)], 0.14, STONE_L))     # mandorla
    D.append(rect_on(Fw, 0, 0.0, 25.1, 0.8, 0.05, STONE_D))                                   # plinth course

    # ── South side: the link to the cloister (plumbery) with its glazed roof ──
    S.append(extrude(rect(13.45, 24.72, 6.98, 58.48), FOUND, 6.0, stone(0.97), top_c=LEAD_D))
    Me.append(Mesh([(16.8, 6.1, 17.5), (16.8, 6.1, 55.0), (23.8, 9.0, 55.0), (23.8, 9.0, 17.5)], [(0, 1, 2), (0, 2, 3)], GLASSR))
    Me.append(B(23.6, 23.85, 6.0, 9.0, 17.5, 55.0, GLASSR))
    S.append(extrude(rect(13.41, 24.72, 58.48, 65.22), FOUND, 7.5, stone(0.98), top_c=LEAD_D))

    # ── The cloister: four walks round the garth, lead roofs, open traceried arcades ──
    x0, x1, z0, z1 = CLOISTER_OUT
    g0, g1, h0, h1 = GARTH
    outer = rect(x0, x1, z0, z1)
    garth = rect(g0, g1, h0, h1)
    S.append(extrude(outer, FOUND, 6.0, stone(0.99), holes=[garth], top_c=LEAD_D))
    S.append(parapet(outer, 6.0, 0.7, 0.4, STONE_L))
    mid = rect((x0 + g0) / 2, (x1 + g1) / 2, (z0 + h0) / 2, (z1 + h1) / 2)
    o_r = rect(x0 + 0.3, x1 - 0.3, z0 + 0.3, z1 - 0.3)
    i_r = rect(g0 - 0.3, g1 + 0.3, h0 - 0.3, h1 + 0.3)
    V, f = [], []
    for ring_a, ya, ring_b, yb in ((o_r, 6.0, mid, 8.3), (mid, 8.3, i_r, 6.0)):
        for i in range(4):
            a0, a1 = ring_a[i], ring_a[(i + 1) % 4]
            b0, b1 = ring_b[i], ring_b[(i + 1) % 4]
            o = len(V)
            V += [(a0[0], ya, a0[1]), (a1[0], ya, a1[1]), (b1[0], yb, b1[1]), (b0[0], yb, b0[1])]
            f += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    Rf.append(Mesh(V, f, LEAD))
    for nrm, (p, q), fixed in (((-1, 0), (h0, h1), g1), ((1, 0), (h0, h1), g0), ((0, -1), (g0, g1), h1), ((0, 1), (g0, g1), h0)):
        L = q - p
        n = 10
        for k in range(n):
            c = p + (k + 0.5) * L / n
            pos = (fixed, c) if nrm[0] != 0 else (c, fixed)
            F = fr(pos, nrm)
            D.append(lancet_on(F, 0, 0.5, 3.1, 4.1, 0.06, STONE_D, sharp=0.75))
            for s in (-0.78, 0.0, 0.78):
                D.append(lancet_on(F, s, 0.6, 0.6, 2.6 if s else 2.8, 0.1, DARK))
            D.append(disc_on(F, 0, 3.6, 0.55, 0.1, DARK, seg=8))
            D.append(disc_on(F, 0, 5.3, 0.3, 0.1, STONE_D, seg=6))
    Gr.append(cap(garth, 0.06, GARTH_C))
    # the library over the east walk (1445), its roof along the walk
    S.append(extrude(rect(32.23, 53.1, 9.25, 16.2), 5.8, 8.8, stone(1.0), top_c=LEAD_D))
    Rf.append(gable_x(32.0, 53.3, 3.8, 8.8, 11.2, LEAD, zc=12.72))
    for x in (36.0, 40.5, 45.0, 49.5):
        G.append(lancet_on(fr((x, 16.2), (0, 1)), 0, 6.4, 1.0, 1.9, 0.08, GLASS))

    # ── The chapter house: octagon with great windows, buttresses with pinnacles, low lead roof ──
    cx, cz = CH_C
    ring = ngon(cx, cz, CH_A)
    S.append(extrude(ring, FOUND, 16.0, stone(1.0), top_c=LEAD_D))
    S.append(parapet(ring, 16.0, 0.9, 0.4, STONE_L))
    Rf.append(pyramid(ngon(cx, cz, CH_A - 0.4), 16.2, 19.0, LEAD))
    for k in range(8):
        a = k * math.pi / 4                         # face normals at 0, 45, 90… degrees
        nrm = (math.cos(a), math.sin(a))
        p = (cx + CH_A * nrm[0], cz + CH_A * nrm[1])
        if nrm[1] > 0.9:                            # the face towards the vestibule
            continue
        F = fr(p, nrm)
        D.append(lancet_on(F, 0, 3.6, 6.0, 10.8, 0.08, STONE_D))
        for s in (-2.1, -0.7, 0.7, 2.1):
            G.append(lancet_on(F, s, 3.9, 1.15, 7.2, 0.12, GLASS))
        for s in (-1.4, 1.4):
            D.append(disc_on(F, s, 12.3, 0.9, 0.13, GLASS, seg=10))
        D.append(disc_on(F, 0, 13.4, 1.0, 0.13, GLASS, seg=10))
        ac = a + math.pi / 8                        # corner buttresses
        R0 = CH_A / math.cos(math.pi / 8)
        pc = (cx + R0 * math.cos(ac), cz + R0 * math.sin(ac))
        pe = (cx + (R0 + 2.0) * math.cos(ac), cz + (R0 + 2.0) * math.sin(ac))
        S.append(obox(pc, pe, FOUND, 13.0, 1.2, stone(0.98)))
        S.append(obox(pc, ((pc[0] + pe[0]) / 2, (pc[1] + pe[1]) / 2), 13.0, 16.4, 1.0, stone(0.99)))
        S.append(pinnacle(cx + (R0 + 0.3) * math.cos(ac), cz + (R0 + 0.3) * math.sin(ac), 16.6, 0.55, 5.0))
    # the vestibule from the east walk, and the stair turret
    S.append(extrude(rect(52.2, 58.6, 1.8, 9.3), FOUND, 9.0, stone(0.99), top_c=LEAD_D))
    Rf.append(gable_z(1.0, 9.3, 3.4, 9.0, 11.3, LEAD, xc=55.4))
    S.append(octo(51.04, 2.28, 1.75, FOUND, 13.0, stone(1.0)))
    S.append(cyl(1.9, 0.05, 3.0, LEAD_D, seg=8).R(0, math.pi / 8, 0).T(51.04, 13.0, 2.28))

    # ── The vestry and muniment room on the south of the eastern transept ──
    S.append(extrude(MUNIMENT, FOUND, 7.0, stone(0.98), top_c=LEAD_D))
    S.append(parapet(MUNIMENT, 7.0, 0.6, 0.35, STONE_L))
    Rf.append(pyramid(MUNIMENT, 7.2, 10.0, COPPER))
    S.append(extrude(rect(23.7, 29.0, -34.3, -30.6), FOUND, 6.5, stone(0.98), top_c=LEAD_D))
    S.append(octo(29.0, -33.1, 1.2, FOUND, 11.0, stone(1.0)))
    S.append(cyl(1.3, 0.05, 2.4, LEAD_D, seg=8).R(0, math.pi / 8, 0).T(29.0, 11.0, -33.1))
    for k, a in enumerate((0.3, 1.2, 2.1, 3.0, 4.2)):
        F = fr((33.4 + 5.0 * math.cos(-a), -35.9 + 5.0 * math.sin(-a)), (math.cos(-a), math.sin(-a)))
        G.append(lancet_on(F, 0, 2.2, 1.0, 3.2, 0.5, GLASS))

    # ── The Close: lawns, footways, trees ────────────────────────────────
    lawn = clip_box(CLOSE, LAWN_BOX)
    Gr.append(cap(lawn, 0.04, GRASS))
    Gr.append(cap(GRASS_SE, 0.04, GRASS))
    Gr.append(cap([(9.96, -75.7), (34.54, -75.91), (33.45, -64.18), (9.91, -64.25)], 0.04, GRASS))   # burial ground (930582819)
    for pts in PATHS:
        Gr.append(path_strip(pts, 3.0, 0.1, PATH))
    k = 0
    for row in TREE_ROWS:
        for p, q in zip(row, row[1:]):
            L = math.dist(p, q)
            n = max(1, int(L / 11.0))
            for i in range(n + (1 if q == row[-1] else 0)):
                t = i / n
                x, z = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
                if not (LAWN_BOX[0] < x < LAWN_BOX[1] and LAWN_BOX[2] < z < LAWN_BOX[3]):
                    continue
                k += 1
                rr = np.random.default_rng(900 + k)
                Tr += broadleaf(x + rr.normal(0, 0.8), z + rr.normal(0, 0.8), 0.0, 15 + 5 * rr.random(), 10 + 4 * rr.random(), 900 + k)
    for i, (x, z) in enumerate(TREES):
        Tr += broadleaf(x, z, 0.0, 17.0, 13.0, 700 + i)
    for i, (x, z) in enumerate(CEDARS):
        Tr += cedar(x, z, 0.0, 19.0 - i, 22.0, 300 + i * 17)
    return parts, lawn


def main():
    parts, lawn = build()
    mats = {"glass": {"metallic": 0.35, "roughness": 0.2}, "lead": {"metallic": 0.3, "roughness": 0.6},
            "metal": {"metallic": 0.7, "roughness": 0.4}}
    out = [("stone", merge(parts["stone"])), ("decor", merge(parts["decor"])), ("statues", merge(parts["statues"])),
           ("spire", merge(parts["spire"])), ("glass", merge(parts["glass"]), {"material": "glass"}),
           ("roofs", merge(parts["roofs"]), {"material": "lead"}), ("metal", merge(parts["metal"]), {"material": "metal"}),
           ("close", merge(parts["ground"])), ("trees", merge(parts["trees"]))]
    dst = ROOT / "models" / "Q390150"
    dst.mkdir(parents=True, exist_ok=True)
    tris, size = write_glb(dst / "model.glb", out, materials=mats)
    allm = merge([o[1] for o in out])
    lo, hi = allm.v.min(0), allm.v.max(0)
    print(f"model.glb: {tris} triangles, {size / 1e6:.2f} MB, x {lo[0]:.1f}..{hi[0]:.1f} y {lo[1]:.1f}..{hi[1]:.1f} "
          f"z {lo[2]:.1f}..{hi[2]:.1f}")
    for name, m, *_ in out:
        print(f"  {name}: {m.tris}")


if __name__ == "__main__":
    main()
