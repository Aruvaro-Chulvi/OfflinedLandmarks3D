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
  steps, the Latona fountain on its tiers of red and grey marble with its frogs and jets, the two broderie parterres with their round fountains,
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
  Versailles garden front (Q2946).
- Corrected on photographs: the three columned avant-corps of the garden front and those of the side fronts, the
  statues in front of the attic, the three gilded gates; the gravel of the middle walk, missing in the first version.
- Simplified: trophies, reliefs and fountain figures; the figures in the water of both basins are placed evenly.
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
import archkit as A  # noqa: E402
import townkit as K  # noqa: E402
from archkit import add, at, band, bx, deck, limb, op, save, up  # noqa: E402
from meshkit import Mesh, box, cap, crumple, extrude, lathe, noise3, offset, ring_area, triangulate, walls  # noqa: E402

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


def tint(c, k=0.02):
    return tuple(np.clip(np.asarray(c, float) * (1 + rng.normal(0, k)), 0, 1))


def stone(k=1.0):
    return tuple(np.clip(STONE * k * (1 + rng.normal(0, 0.015)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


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


# ── The levels and lawns of the gardens ──────────────────────────────────────
COURT = ((-20.4, 20.2), (-60.0, 11.4))     # the Ehrenhof between the wings (x range, z range)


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
            if COURT[0][0] < cx < COURT[0][1] and -52 < cz < 12:
                continue
            K4 = [(X[c], Z[c]) for c in ((j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i))]
            if cz > 600 and (all(inside(*q, D["canal_lawn"]) for q in K4) or any(inside(*q, D[k]) for q in K4 for k in ("canal", "apollo"))):
                continue                                       # the Grand Canal and the basin of Apollo lie lower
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
    out.append(surface(ccw(D["canal_lawn"]), [offset(canal, 0.03), offset(apollo, 0.28)], 0.06, GRASS, seed=31, dens=20.0))
    out.append(surface(ccw([(-24.0, 1219.5), (-13.0, 1219.5), (-13.0, 1221.0), (22.0, 1221.0), (22.0, 1219.9), (34.0, 1219.9), (34.0, 1224.0), (-24.0, 1224.0)]), [], 0.03, GRASS_D, seed=32))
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
            out.append(B(x - w / 2, x + w / 2, -2.0, -1.1 * k / 7, z, z + 6.0 / 7,
                         stone(1.04 - 0.04 * (k % 2))))
    # the great flight: x −17…21, z 169–178 (22 steps), between the two lawn banks
    n = 22
    for k in range(n):
        z0 = 169.0 + 9.0 * k / n
        y = -1.1 - 3.8 * k / n
        out.append(B(-17.0, 21.0, y - 1.0, y + 0.0, z0, z0 + 9.0 / n + 0.02, stone(1.04 - 0.05 * (k % 2))))
    for x in (-17.6, 21.6):                                   # the cheek walls
        out.append(B(x - 0.6, x + 0.6, -6.0, -0.6, 169.0, 178.5, STONE_L))
    return out


# ── Drawing with archkit ─────────────────────────────────────────────────────
C3 = lambda *c: np.array(c, float)                              # noqa: E731
RN = np.random.default_rng(1878)
W1, W2, W3 = C3(0.86, 0.775, 0.59), C3(0.90, 0.84, 0.70), C3(0.73, 0.66, 0.51)         # stucco, dressed stone, its shadow
GR_, GLS, WB = C3(0.56, 0.53, 0.47), C3(0.19, 0.22, 0.26), C3(0.93, 0.93, 0.90)
SLT, GD, IRN = C3(0.235, 0.265, 0.325), C3(0.86, 0.66, 0.26), C3(0.15, 0.15, 0.16)
BRZ, LED = C3(0.215, 0.205, 0.18), C3(0.44, 0.44, 0.425)
MRB, RCK = C3(0.86, 0.85, 0.81), C3(0.25, 0.235, 0.205)
MATS = [(SAND, "plaster"), (GRASS, "cesped"), (GRASS_D, "cesped"), (BOX, "jardin"), (HEDGE, "jardin"), (FLOWER, "jardin"), (MARBLE, "piedra"), (STONE_L, "piedra"), (tuple(STONE), "piedra"),
        (WATER, "water"), ((0.50, 0.49, 0.45), "piedra"), (STONE_D, "piedra")]


def route(ms):
    """Each piece of the gardens goes to the material of its colour."""
    P = np.array([m[0] for m in MATS], float)
    for m in ms:
        if m is None or isinstance(m, list) or not len(m.f):
            continue
        cv = np.broadcast_to(np.asarray(m.c, float), (len(m.v), 3))
        k = np.argmin(((cv[m.f].mean(1)[:, None] - P[None]) ** 2).sum(-1), 1)
        for i in np.unique(k):
            u, r = np.unique(m.f[k == i], return_inverse=True)
            c = cv[u] * (np.array((0.62, 0.62, 0.52)) if MATS[i][1] == "water" else 0.94)
            A.mesh(MATS[i][1], Mesh(m.v[u], r.reshape(-1, 3), c))


# ── The façades: Mansart's garden front of Versailles, once more ─────────────
E_IT = 19.0
OUT = [(-51.1, -51.5), (-51.1, 39.4), (51.1, 39.4), (51.1, -51.5), (22.6, -51.5), (22.6, -22.0), (20.1, -22.0), (20.1, 11.3), (-20.4, 11.3), (-20.4, -20.5), (-22.3, -20.5), (-22.3, -51.5)]


def lites(o, w0, rows=3, fan_=True):
    """Glass and white glazing bars of an arched window."""
    u, w, a, b, r = o
    A.flat("glass", A.shape(o, 0.0, 4), GLS * RN.uniform(0.85, 1.3), w0)
    for q in ((-0.02,) if w < 1.6 else (-w / 6, w / 6)):
        A.rect("plaster", u + q - 0.045, u + q + 0.045, a, b - (0.15 if abs(q) < 0.1 else 0.1), WB, w0 + 0.04)
    for k in range(1, rows + 1):
        y = a + (b - r - a) * k / (rows if r else rows + 1)
        A.rect("plaster", u - w / 2, u + w / 2, y - 0.04, y + 0.04, WB, w0 + 0.035)


def cartouche(u, y, w, s=1.0, c=W3):
    """The mask between sprays of leaves over an arch."""
    A.ball("plaster", u, y + 0.12 * s, w + 0.05, 0.27 * s, c * 1.05, 6)
    for q in (-1, 1):
        A.bar("plaster", (u + q * 0.15 * s, y + 0.3 * s), (u + q * 0.95 * s, y + 0.12 * s), 0.3 * s, c, w + 0.13); A.bar("plaster", (u + q * 0.85 * s, y + 0.2 * s), (u + q * 1.25 * s, y - 0.3 * s), 0.22 * s, c * 0.95, w + 0.1); A.bar("plaster", (u + q * 0.1 * s, y - 0.1 * s), (u + q * 0.55 * s, y - 0.02), 0.2 * s, c * 1.05, w + 0.15)


def trophy(u, y, w, s=1.0, c=W2 * 0.96):
    """A trophy of arms on the balustrade: cuirass, helmet, shield and flags."""
    A.lat("plaster", [(0.38 * s, y), (0.62 * s, y + 0.75 * s), (0.5 * s, y + 1.15 * s), (0.2 * s, y + 1.3 * s), (0.32 * s, y + 1.6 * s), (0.0, y + 2.1 * s)], c, 6, u, w)
    for q in (-1, 1):
        for a, b, t in ((1.05, 1.5, 0.3), (1.3, 0.72, 0.42)):
            for d in (0.12, -0.12):
                add("plaster", [(u + q * 0.25 * s, y + 0.2 * s, w + d), (u + q * a * s, y + (b - t) * s + 0.2, w + d), (u + q * a * 0.92 * s, y + (b + t * 0.5) * s + 0.2, w + d), (u + q * 0.3 * s, y + 0.95 * s, w + d)], c * (1.0 if a < 1.6 else 0.92), (0, 0, d))


def vase(u, y, w, s=1.0, c=W2, mat="plaster", seg=7):
    A.lat(mat, [(0.26 * s, y), (0.14 * s, y + 0.18 * s), (0.42 * s, y + 0.7 * s), (0.46 * s, y + 1.05 * s), (0.22 * s, y + 1.3 * s), (0.3 * s, y + 1.42 * s), (0.08 * s, y + 1.6 * s), (0.0, y + 1.85 * s)], c, seg, u, w)


def baluster_row(u0, u1, y, h, w, c=W2, step=0.68, mat="plaster", t=0.2):
    bx(mat, u0, u1, y, y + 0.16, w - t - 0.04, w + 0.02, c, "zZY"); bx(mat, u0, u1, y + h - 0.17, y + h, w - t - 0.08, w + 0.07, c, "zZYy")
    n = max(1, int((u1 - u0) / step))
    for i in range(n):
        u = u0 + (u1 - u0) * (i + 0.5) / n
        bx(mat, u - 0.11, u + 0.11, y + 0.16, y + h - 0.17, w - t + 0.02, w - 0.03, c * 0.97, "xXZ")


def column(u, w, y0, y1, r=0.4, c=W2, seg=8):
    """An Ionic column on its base, with the volutes of the capital."""
    bx("plaster", u - r * 1.4, u + r * 1.4, y0, y0 + 0.22, w - r * 1.4, w + r * 1.4, c, "xXzZY")
    A.lat("plaster", [(r * 1.3, y0 + 0.22), (r * 1.3, y0 + 0.4), (r * 1.02, y0 + 0.5), (r, y0 + 0.6), (r * 0.98, y0 + (y1 - y0) * 0.4), (r * 0.84, y1 - 0.55), (r * 1.05, y1 - 0.35)], c, seg, u, w)
    bx("plaster", u - r * 1.25, u + r * 1.25, y1 - 0.2, y1, w - r * 1.25, w + r * 1.25, c, "xXzZy")
    for q in (-1, 1):
        A.disc("plaster", u + q * r * 1.0, y1 - 0.36, r * 0.42, c * 1.04, w + r * 1.1, 8)


def bay(u, g, rich, niche=False, door=False, w=0.0):
    """One bay, from the ground to the balustrade."""
    if door:                                                    # the gilded gates of the middle
        o = op(u, 2.35, 0.1, 6.0, 1.17)
        A.recess("plaster", o, 0.5, W3, GLS * 0.6, w, pane=True, pmat="glass", n=4)
        for i in range(7):
            q = u - 1.05 + 2.1 * i / 6
            bx("gilt", q - 0.04, q + 0.04, 0.1, 5.0 + 0.9 * math.sqrt(max(0, 1 - ((q - u) / 1.17) ** 2)), w - 0.3, w - 0.24, GD, "xXZ")
        for y in (0.6, 2.6, 4.8):
            bx("gilt", u - 1.15, u + 1.15, y, y + 0.14, w - 0.28, w - 0.2, GD, "yYZ")
    else:
        o = op(u, 2.1, 0.75, 6.0, 1.05)
        A.recess("plaster", o, 0.35, W3 * 1.1, GLS, w, pane=False, n=4)
        lites(o, w - 0.34, 3)
    band("plaster", op(u, 2.35 if door else 2.1, 0.75, 6.0, 1.17 if door else 1.05), 0.24, W2, w + 0.07, n=4); bx("plaster", u - 0.22, u + 0.22, 5.85, 6.65, w, w + 0.28, W2, "xXyYZ")
    if niche:
        o = op(u, 1.5, 9.2, 13.0, 0.75)
        A.recess("plaster", o, 0.6, W3, W3 * 0.8, w, n=4); band("plaster", o, 0.2, W2, w + 0.08, n=4); A.figure("plaster", u, 9.25, w - 0.15, 2.5, W2 * 1.04, 0, 3, None, None, robe=True)
        A.lat("plaster", [(0.35, 16.2), (0.55, 16.9), (0.45, 17.4), (0.2, 17.55), (0.28, 17.8), (0.0, 18.2)], W2, 6, u, w + 0.05)
        for s_ in (-1, 1):
            A.bar("plaster", (u - 0.65 * s_, 16.2), (u + 0.75 * s_, 18.0), 0.16, W3, w + 0.08 + 0.02 * s_)
        return
    o = op(u, 2.1, 8.85, 13.6, 1.05)
    A.recess("plaster", o, 0.4, W3 * 1.1, GLS, w, pane=False, n=4)
    lites(o, w - 0.39, 4); band("plaster", o, 0.24, W2, w + 0.09, n=4); baluster_row(u - 1.0, u + 1.0, 8.35, 0.95, w + 0.1, W2, 0.52, t=0.16)
    cartouche(u, 13.75, w, 0.9)
    q = op(u, 1.35, 16.25, 18.0, 0)
    lites(q, w + 0.03, 1); band("plaster", q, 0.22, W2, w + 0.13); bx("plaster", u - 0.95, u + 0.95, 16.0, 16.2, w, w + 0.24, W2, "xXyYZ")
    if rich:
        A.bar("plaster", (u - 0.75, 18.3), (u, 18.12), 0.16, W3, w + 0.14); A.bar("plaster", (u, 18.12), (u + 0.75, 18.3), 0.16, W3, w + 0.14)


def front(L, n, porches=(), niches=(), doors=(), rich=True, statues=True):
    """A whole front of n bays; porches = [(first, last bay)] carry columns and statues before the attic."""
    a, g = -L / 2, L / n
    us = [a + g * (i + 0.5) for i in range(n)]
    pr = {i for p, q in porches for i in range(p, q + 1)}
    f = 0.0
    lo = [op(u, 2.35, 0.1, 6.0, 1.17) if i in doors else op(u, 2.1, 0.75, 6.0, 1.05) for i, u in enumerate(us)]
    hi = [op(u, 1.5, 9.2, 13.0, 0.75) if i in niches else op(u, 2.1, 8.85, 13.6, 1.05) for i, u in enumerate(us)]
    A.wall("sillares", -L / 2, L / 2, FOUND, 7.3, W1, f, lo, 4); A.wall("plaster", -L / 2, L / 2, 7.3, 14.9, W1 * 1.02, f, hi, 4); A.rect("plaster", -L / 2, L / 2, 14.9, E_IT, W1 * 1.02, f)
    for i, u in enumerate(us):
        bay(u, g, rich, i in niches, i in doors, f)
    for y, h in ((6.55, 0.09), (5.0, 0.07), (3.9, 0.07), (2.8, 0.07), (1.7, 0.07)):         # the joints of the ground floor
        for i in range(n + 1):
            u0, u1 = (a if i == 0 else us[i - 1] + 1.32), (L / 2 if i == n else us[i] - 1.32)
            if y > 6.5:
                u0, u1 = max(a, u0 - 1.3), min(L / 2, u1 + 1.3)
            A.rect("plaster", u0, u1, y, y + h, W3 * 0.92, f + 0.02)
    for i in range(n + 1):                                      # pilasters of the main floor, piers of the attic
        u = min(max(a + g * i, a + 0.45), L / 2 - 0.45)
        if rich:
            bx("plaster", u - 0.36, u + 0.36, 8.2, 14.3, f, f + 0.13, W2, "xXZ"); bx("plaster", u - 0.46, u + 0.46, 14.0, 14.35, f, f + 0.22, W2, "xXyYZ")
            if i - 1 not in pr and i not in pr or not porches:
                A.rect("plaster", u - 0.55, u + 0.55, 16.1, 18.2, W2, f + 0.05); A.disc("plaster", u, 17.35, 0.46, W3, f + 0.09, 8); A.disc("plaster", u, 17.35, 0.3, W2, f + 0.11, 8); A.bar("plaster", (u - 0.42, 16.75), (u, 16.45), 0.13, W3, f + 0.09); A.bar("plaster", (u, 16.45), (u + 0.42, 16.75), 0.13, W3, f + 0.09)
    bx("plaster", -L / 2 - 0.1, L / 2 + 0.1, 0.0, 0.7, f, f + 0.16, GR_, "xXYZ")
    A.cornice("plaster", -L / 2 - 0.05, L / 2 + 0.05, 7.2, 0.6, 0.35, W2, f, ends=True); A.rect("plaster", -L / 2, L / 2, 7.8, 8.25, W2, f + 0.1); A.cornice("plaster", -L / 2 - 0.05, L / 2 + 0.05, 14.8, 0.9, 0.7, W2, f, ends=True); A.cornice("plaster", -L / 2 - 0.05, L / 2 + 0.05, E_IT - 0.55, 0.55, 0.45, W2, f, ends=True)
    m = int(L / 0.62)
    if rich:
        for i in range(m):                                      # the dentils of the great cornice
            u = a + L * (i + 0.5) / m
            bx("plaster", u - 0.13, u + 0.13, 14.95, 15.2, f + 0.1, f + 0.42, W2 * 1.02, "yZ")
    P = 1.5
    for p, q in porches:
        u0, u1 = a + g * p, a + g * (q + 1)
        for i in range(p, q + 2):
            u = a + g * i
            for d in ((0.5, 1.45) if i == p else (-0.5, -1.45) if i == q + 1 else (0,)):
                column(u + d * 0.88, P - 0.55, 8.2, 14.8, 0.4)
        bx("plaster", u0, u1, 6.9, 8.2, 0, P, W1, "xXyYZ"); bx("plaster", u0 - 0.15, u1 + 0.15, 7.2, 7.8, 0, P + 0.25, W2, "xXyYZ"); bx("plaster", u0, u1, 14.8, 15.4, 0, P, W2, "xXyZ"); bx("plaster", u0 - 0.3, u1 + 0.3, 15.4, 15.85, 0, P + 0.45, W2, "xXyYZ")
        bx("sillares", u0, u1, 0, 0.01, 0, P * 0.6, W1, "Y")
        for i in range(p, q + 2):                               # the ground-floor piers under the columns
            u = min(max(a + g * i, u0 + 0.75), u1 - 0.75)
            bx("sillares", u - 0.75, u + 0.75, FOUND, 6.9, 0, P, W1, "xXZ")
            for y in (1.7, 2.8, 3.9, 5.0, 6.2):
                A.rect("plaster", u - 0.75, u + 0.75, y, y + 0.07, W3 * 0.92, P + 0.02)
            j = int(RN.integers(1, 9))
            A.figure("plaster", u, 15.85, P - 0.5, 2.6, W2 * 1.05, 0, 4 if j % 2 else -4, None, None, robe=j % 3 > 0, held="spear" if j % 4 == 0 else None, seg=4)
    for i in range(n):                                          # the balustrade against the sky
        baluster_row(a + g * i + 0.42, a + g * (i + 1) - 0.42, E_IT, 1.3, 0.1)
    for i in range(n + 1):
        u = min(max(a + g * i, a + 0.45), L / 2 - 0.45)
        bx("plaster", u - 0.42, u + 0.42, E_IT, E_IT + 1.36, -0.42, 0.2, W2, "xXzZY")
        if rich:
            if any(i == (p + q + 1) // 2 or i in (p, q + 1) for p, q in porches):
                trophy(u, E_IT + 1.36, -0.1, 1.1)
            else:
                vase(u, E_IT + 1.36, -0.1, 0.95)


def palace():
    for i, (a, b) in enumerate(zip(OUT, OUT[1:] + OUT[:1])):
        L = math.dist(a, b)
        n = np.array((b[1] - a[1], a[0] - b[0])) / L            # outwards or inwards, decided by the plan
        m = (np.array(a) + b) / 2
        p, q = (a, b) if K.in_poly(m[0] + n[0] * 0.3, m[1] + n[1] * 0.3, OUT) else (b, a)
        with A.side(p, q):
            if L > 95:
                front(L, 23, ((3, 5), (9, 13), (17, 19)), (9, 13), (10, 11, 12))
            elif L > 85:
                front(L, 20, ((3, 5), (14, 16)), (), ())
            elif L > 39:
                court_back(L)
            elif L > 28:
                front(L, 7 if L > 32 else 6, (), (), (), rich=False)
            else:
                A.rect("sillares", -L / 2, L / 2, FOUND, 7.3, W1); A.rect("plaster", -L / 2, L / 2, 7.3, E_IT, W1 * 1.02)
                A.cornice("plaster", -L / 2, L / 2, 7.2, 0.6, 0.35, W2, 0, ends=True); A.cornice("plaster", -L / 2, L / 2, 14.8, 0.9, 0.7, W2, 0, ends=True); A.cornice("plaster", -L / 2, L / 2, E_IT - 0.55, 0.55, 0.45, W2, 0, ends=True); baluster_row(-L / 2 + 0.2, L / 2 - 0.2, E_IT, 1.3, 0.1)
    roofs()


def court_back(L):
    """The back of the Ehrenhof: nine bays, the balcony of the King's bedroom on its eight columns, the clock."""
    front(L, 9, (), (), (4,), rich=False)
    g = L / 9
    c = 8.3
    # the shallow middle, framed by rusticated strips
    for q in (-1, 1):
        bx("plaster", *sorted((q * c, q * (c - 1.3))), 7.8, E_IT + 1.3, 0, 0.32, W1 * 1.03, "xXZ")
        for y in np.arange(8.4, 18.6, 0.75):
            A.rect("plaster", *sorted((q * c, q * (c - 1.3))), y, y + 0.07, W3, 0.34)
    y0, yb, d = MARMOR_Y, 6.0, 2.3
    for u in (-6.3, -5.2, -2.6, -1.8, 1.8, 2.6, 5.2, 6.3):
        A.lat("plaster", [(0.42, y0), (0.42, y0 + 0.35), (0.31, y0 + 0.45), (0.27, yb - 0.4), (0.4, yb - 0.15), (0.4, yb)], C3(0.71, 0.56, 0.46), 9, u, d - 0.4)
    bx("plaster", -6.9, 6.9, yb, yb + 0.75, 0, d, W2, "xXyYZ"); bx("plaster", -7.1, 7.1, yb + 0.75, yb + 0.95, 0, d + 0.2, W2, "xXyYZ")
    yr = yb + 0.95
    for a, b in ((-7.0, 7.0),):
        bx("hierro", a, b, yr, yr + 0.08, d - 0.03, d + 0.03, IRN, "yYzZ"); bx("gilt", a, b, yr + 0.95, yr + 1.05, d - 0.05, d + 0.05, GD, "yYzZ")
        for i in range(27):
            u = a + 0.25 + 0.5 * i
            gold = i % 9 in (3, 4, 5)
            for s in (-1, 1):
                A.bar("gilt" if gold else "hierro", (u - 0.2, yr + 0.1), (u + 0.2, yr + 0.93), 0.08 if gold else 0.05, GD if gold else IRN, d + 0.01) if s > 0 else A.bar("gilt" if gold else "hierro", (u + 0.2, yr + 0.1), (u - 0.2, yr + 0.93), 0.08 if gold else 0.05, GD if gold else IRN, d + 0.015)
    # the clock between figures, the eagle over it
    y = E_IT + 1.3
    bx("plaster", -c - 0.2, c + 0.2, E_IT - 0.1, y, -0.6, 0.45, W2, "xXzYZ")
    S = W2 * 0.92
    A.disc("gilt", 0, y + 1.45, 1.08, GD, 0.62, 18); A.disc("plaster", 0, y + 1.45, 0.88, C3(0.20, 0.36, 0.34), 0.65, 18); A.disc("gilt", 0, y + 1.45, 0.42, GD, 0.68, 12)
    A.bar("gilt", (0, y + 1.45), (0.45, y + 1.9), 0.09, GD * 1.1, 0.7); A.bar("gilt", (0, y + 1.45), (-0.1, y + 2.2), 0.07, GD * 1.1, 0.7)
    bx("plaster", -1.2, 1.2, y, y + 2.5, -0.5, 0.58, S, "xXzYZ")
    for q in (-1, 1):
        for i in range(4):
            A.ball("plaster", q * (1.4 + 0.75 * i), y + 0.75 - 0.17 * i, 0.1, 0.72 - 0.11 * i, S * (0.95 + 0.04 * i), 7)
        A.figure("plaster", q * 2.0, y + 0.7, 0.1, 2.0, S * 1.06, 0, q * 32, None, None, robe=True)
        A.figure("plaster", q * 6.4, y, 0, 2.2, S * 1.05, 0, q * 14, None, None, robe=True); A.figure("plaster", q * 7.5, y, 0, 1.6, S, 0, -q * 18, None, None); A.ball("plaster", q * 5.6, y + 0.4, 0, 0.55, S, 6)
    A.ball("plaster", 0, y + 2.85, 0.1, 0.55, S, 7); A.lat("plaster", [(0.2, y + 2.9), (0.36, y + 3.5), (0.22, y + 4.1), (0.26, y + 4.35), (0.0, y + 4.65)], S * 1.05, 7, 0, 0.1)
    for q in (-1, 1):
        for i in range(4):
            a, b = 0.2 + 0.1 * i, 1.35 + 0.28 * i
            A.bar("plaster", (q * a, y + 3.7), (q * b, y + 4.1 + 0.33 * i), 0.3, S * (0.94 + 0.04 * i), 0.12)


def roofs():
    """The low roofs behind the balustrade, ribbed, with the glazed roofs of the two staircases and the skylights."""
    P = [(-50.6, -51.0), (-50.6, 38.9), (50.6, 38.9), (50.6, -51.0), (23.1, -51.0), (23.1, -21.5), (20.6, -21.5), (20.6, 11.8), (-20.9, 11.8), (-20.9, -20.0), (-22.8, -20.0), (-22.8, -51.0)]
    k, cap, base = 0.45, 2.5, E_IT + 0.25
    for Q, m, d in K.hipped(P):
        H = [float(np.dot(m, q)) - d for q in Q]
        for S, top in ((Q, False),) if max(H) * k <= cap else ((K.clip(Q, -m, -d - cap / k), False), (K.clip(Q, m, d + cap / k), True)):
            if len(S) < 3:
                continue
            t = (-m[1], m[0])
            s = [float(np.dot(t, q)) for q in S]
            step = 2.4
            for a in np.arange(math.floor(min(s) / step), math.ceil(max(s) / step)) * step:      # the sheets between the standing seams
                T = K.clip(K.clip(S, np.array(t), a), -np.array(t), -a - step)
                if len(T) > 2:
                    up("slate", [(q[0], base + (cap if top else (float(np.dot(m, q)) - d) * k), q[1]) for q in T], SLT * RN.uniform(0.9, 1.12))
    y = base + cap
    for x0, x1, z0, z1, h in ((-45.5, -27.0, -46.0, -31.0, 2.6), (27.5, 45.8, -46.0, -31.0, 2.6), (-40.0, -32.5, -12.5, -5.5, 1.3), (32.0, 40.0, -12.5, -5.5, 1.3), (-28.0, -21.0, 22.0, 29.0, 1.2), (20.0, 27.0, 22.0, 29.0, 1.2), (-3.0, 3.0, 22.5, 28.5, 1.1)):
        bx("plaster", x0, x1, y - 0.3, y + 0.8, z0, z1, C3(0.55, 0.57, 0.58), "xXzZ")
        G = C3(0.52, 0.60, 0.64)
        cz = (z0 + z1) / 2
        n = max(3, int((x1 - x0) / 1.5))
        for i in range(n):
            a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            for z in (z0 - 0.15, z1 + 0.15):
                up("plaster", [(a, y + 0.8, z), (b, y + 0.8, z), (b, y + 0.8 + h, cz), (a, y + 0.8 + h, cz)], G * RN.uniform(0.86, 1.14))
                limb("plaster", (a, y + 0.84, z), (a, y + 0.84 + h, cz), 0.05, 0.05, WB, 3)
        for x, s in ((x0, -1), (x1, 1)):
            add("plaster", [(x, y + 0.8, z0), (x, y + 0.8, z1), (x, y + 0.8 + h, cz)], G * 0.9, (s, 0, 0))
        limb("plaster", (x0, y + 0.85 + h, cz), (x1, y + 0.85 + h, cz), 0.09, 0.09, WB, 4)
    for x, z in ((-36, 20), (36, 20), (-12, 17), (12, 17), (-45, -20), (45, -20)):
        bx("plaster", x - 0.9, x + 0.9, y - 0.5, y + 1.9, z - 0.55, z + 0.55, W1); bx("plaster", x - 1.0, x + 1.0, y + 1.9, y + 2.1, z - 0.65, z + 0.65, W2)
    for x in (-34.0, 0.0, 34.0):                                # the flags of the garden front
        limb("hierro", (x, E_IT + 1, 38.0), (x, E_IT + 8.5, 38.0), 0.07, 0.04, IRN, 5)
        for s in (-1, 1):
            for i, c in enumerate((C3(0.90, 0.90, 0.90), C3(0.22, 0.45, 0.72))):
                add("tela", [(x + 0.06, E_IT + 7.3 + 0.55 * i, 38), (x + 2.2, E_IT + 7.0 + 0.55 * i, 38.3), (x + 2.2, E_IT + 7.55 + 0.55 * i, 38.3), (x + 0.06, E_IT + 7.85 + 0.55 * i, 38)], c, (0, 0, s))


MARMOR_Y = 0.9
MARMOR_Z0 = -14.0


def court():
    """The Ehrenhof: gravel, five steps, and the black-and-white marble of the Marmorhof."""
    x0, x1 = -20.35, 20.05
    deck("plaster", [(-22.3, -51.5), (22.6, -51.5), (22.6, MARMOR_Z0 - 3.0), (-22.3, MARMOR_Z0 - 3.0)], -0.01, C3(0.74, 0.71, 0.63))
    for k in range(5):
        z = MARMOR_Z0 - 3.0 + 0.6 * k
        bx("piedra", x0, x1, -0.5, MARMOR_Y * (k + 1) / 5, z, z + 0.62, GR_ * (1.25 - 0.06 * (k % 2)), "zY")
    deck("piedra", [(x0, MARMOR_Z0), (x1, MARMOR_Z0), (x1, 11.3), (x0, 11.3)], MARMOR_Y, MRB)
    c = 1.35
    for i in range(int((x1 - x0) / c)):
        for j in range(int((11.3 - MARMOR_Z0) / c)):
            if (i + j) % 2:
                a, b = x0 + 0.1 + i * c, MARMOR_Z0 + 0.1 + j * c
                deck("piedra", [(a, b), (a + c, b), (a + c, b + c), (a, b + c)], MARMOR_Y + 0.02, C3(0.17, 0.17, 0.18))
    n = 8
    for i in range(n):                                          # lamps and tubs along the court
        vase((x0 + 1.2) if i % 2 else (x1 - 1.2), 0.0 if i < 4 else MARMOR_Y, -46 + 7.6 * i, 0.8, W2, "piedra")


# ── Fountains ────────────────────────────────────────────────────────────────
def spray(p, q, h, r=0.06, c=C3(0.90, 0.94, 0.96), n=4):
    """An arc of water from p to q rising h."""
    p, q = np.array(p, float), np.array(q, float)
    P = [p + (q - p) * t + np.array((0, 4 * h * t * (1 - t), 0)) for t in np.linspace(0, 1, n + 1)]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        limb("plaster", tuple(a), tuple(b), r * (1 + 0.5 * i / n), r * (1 + 0.5 * (i + 1) / n), c, 3)


def jet(x, y, z, h, r=0.22):
    A.lat("plaster", [(r * 0.5, 0), (r * 0.8, h * 0.5), (r * 1.7, h * 0.85), (r, h * 0.96), (0, h)], C3(0.91, 0.95, 0.97), 6, x, z, y)
    for i in range(6):
        a = i * 1.047
        limb("plaster", (x + r * math.cos(a), y + h * 0.86, z + r * math.sin(a)), (x + r * 3.2 * math.cos(a), y + h * 0.42, z + r * 3.2 * math.sin(a)), r * 0.45, r * 0.25, C3(0.88, 0.92, 0.94), 3)


def recline(x, y, z, ang, s=1.0, c=LED):
    """A river god leaning on his urn, on a marble step."""
    with at(ang, x, z, y):
        bx("piedra", -2.0 * s, 2.0 * s, 0, 0.45, -0.75 * s, 0.75 * s, MRB, "xXzZY")
        b = 0.45
        limb("bronce", (-0.35 * s, b + 0.35 * s, 0), (-0.95 * s, b + 1.25 * s, 0), 0.36 * s, 0.42 * s, c, 7); A.ball("bronce", -1.08 * s, b + 1.72 * s, 0.05, 0.27 * s, c * 1.05, 7)
        limb("bronce", (-0.3 * s, b + 0.35 * s, 0.12), (0.75 * s, b + 0.62 * s, 0.2), 0.3 * s, 0.2 * s, c, 5); limb("bronce", (0.75 * s, b + 0.62 * s, 0.2), (1.65 * s, b + 0.15 * s, 0.25), 0.2 * s, 0.11 * s, c, 6); limb("bronce", (-0.3 * s, b + 0.3 * s, -0.1), (1.7 * s, b + 0.18 * s, -0.12), 0.27 * s, 0.12 * s, c * 0.95, 6)
        limb("bronce", (-0.95 * s, b + 1.2 * s, 0.3), (-1.35 * s, b + 0.6 * s, 0.35), 0.14 * s, 0.1 * s, c, 5); limb("bronce", (-0.85 * s, b + 1.2 * s, -0.25), (0.05 * s, b + 0.95 * s, -0.1), 0.14 * s, 0.09 * s, c, 5); A.lat("bronce", [(0.2 * s, 0), (0.42 * s, 0.35 * s), (0.25 * s, 0.75 * s), (0.32 * s, 0.85 * s)], c * 0.95, 7, -1.5 * s, 0.1, b)
        A.figure("bronce", 0.55 * s, b + 0.35 * s, -0.25, 1.15 * s, c * 1.04, 0, 8, seg=3)


def rock_fountain(cx, cz, yw, kind):
    """Fama and Fortuna, after La Granja: a crag of piled blocks, tritons and beasts at its foot, the goddess on top."""
    q = np.random.default_rng(7 if kind == "fama" else 9)
    A.lat("roca", [(4.0, -0.5), (3.3, 1.2), (2.4, 3.2), (1.6, 5.2), (0.9, 6.6), (0.0, 7.1)], RCK * 0.6, 9, cx, cz, yw)
    for y, r, n, s in ((0.1, 4.7, 13, 1.25), (1.35, 4.0, 11, 1.15), (2.6, 3.35, 9, 1.05), (3.85, 2.7, 8, 0.95), (5.0, 2.0, 6, 0.9), (6.1, 1.25, 5, 0.8)):
        for i in range(n):
            a = 2 * math.pi * (i + q.uniform(-0.2, 0.2)) / n + y
            A.boulder("roca", cx + r * math.cos(a), yw + y, cz + r * math.sin(a), s * q.uniform(0.8, 1.15), RCK * q.uniform(0.8, 1.35), int(q.integers(1, 9999)), 5, (1.0, 0.8, 1.0))
    for i in range(7):                                          # the figures climbing on the rock
        a = i * 0.9 + 0.3
        r, y = (3.9, 1.6) if i % 2 else (2.5, 4.6)
        A.figure("bronce", cx + r * math.cos(a), yw + y, cz + r * math.sin(a), 2.0, BRZ, 90 - math.degrees(a), 24 if i % 2 else -20, ((0.30, 0.80, 0.08), (0.42, 0.98, 0.1)), None, seg=4)
    y = yw + 7.1
    if kind == "fama":                                          # Fame on her winged horse, blowing the trumpet
        A.horse("bronce", cx, y - 0.3, cz, 2.6, BRZ, ang=90, rear=0.55, seg=5); A.figure("bronce", cx, y + 1.6, cz, 2.9, BRZ * 1.1, 0, 6, ((0.22, 0.86, 0.1), (0.30, 1.05, 0.2)), None, robe=True, wings=0.9, held="trumpet")
        for s in (-1, 1):
            add("bronce", [(cx - 0.2, y + 1.7, cz + 0.3 * s), (cx - 1.9, y + 3.1, cz + 1.5 * s), (cx - 1.5, y + 1.9, cz + 1.2 * s)], BRZ * 1.2, (0, 1, 0.3 * s)); add("bronce", [(cx - 0.2, y + 1.7, cz + 0.3 * s), (cx - 1.9, y + 3.1, cz + 1.5 * s), (cx - 1.5, y + 1.9, cz + 1.2 * s)], BRZ, (0, -1, -0.3 * s))
        top = y + 4.8
    else:                                                       # Fortune with the horn over her head, on the wheel
        A.disc("bronce", cx, y + 0.6, 0.8, BRZ * 1.1, cz + 0.4, 12); A.figure("bronce", cx, y + 0.5, cz, 3.5, BRZ * 1.12, 0, 5, ((0.24, 0.92, 0.05), (0.10, 1.14, 0.05)), None, robe=True); A.lat("bronce", [(0.1, 0), (0.3, 0.5), (0.45, 0.75), (0.0, 0.8)], BRZ * 1.2, 7, cx + 0.3, cz, y + 4.1)
        top = y + 4.9
    limb("plaster", (cx, top, cz), (cx, top + 8.5, cz), 0.16, 0.07, C3(0.92, 0.95, 0.97), 5)
    for i in range(12):
        a = i * math.pi / 6 + 0.2
        spray((cx + 4.8 * math.cos(a), yw + 0.6, cz + 4.8 * math.sin(a)), (cx + 8.4 * math.cos(a), yw + 0.3, cz + 8.4 * math.sin(a)), 3.4 if i % 2 else 2.2, 0.09)


def sea_group(x, y, z, a):
    """A small group of a triton and a dolphin in the water."""
    A.boulder("roca", x, y, z, 0.9, RCK, int(abs(x * 7 + z)), 6); A.figure("bronce", x, y + 0.5, z, 1.5, BRZ, a, 10, seg=4); A.ball("bronce", x + 0.8, y + 0.35, z + 0.4, 0.42, BRZ, 6, (1.6, 0.8, 0.8))
    spray((x, y + 1.9, z), (x + 2.2 * math.sin(math.radians(a)), y + 0.2, z + 2.2 * math.cos(math.radians(a))), 0.9, 0.06, n=4)


def latona(cx, cz, yw, hx, hz):
    """The Latona fountain: four oval tiers of coloured marble with white lips, frogs and turtles, the goddess on top."""
    G = C3(0.50, 0.46, 0.40)
    for k, (f, top) in enumerate(((0.52, 0.9), (0.39, 1.8), (0.27, 2.7), (0.15, 3.6))):
        rx, rz = hx * f * 1.05, hz * f * 1.25
        T = [i * math.pi / 14 for i in range(28)]
        for t0, t1 in zip(T, T[1:] + T[:1]):
            e = lambda t, r, y: (cx + (rx + r) * math.cos(t), y, cz + (rz + r) * math.sin(t))        # noqa: E731, B023
            n = (math.cos((t0 + t1) / 2 if t1 else t0 + 0.11), 0, math.sin((t0 + t1) / 2 if t1 else t0 + 0.11))
            add("piedra", [e(t0, 0, yw - 0.6), e(t1, 0, yw - 0.6), e(t1, 0, yw + top - 0.25), e(t0, 0, yw + top - 0.25)], C3(0.52, 0.33, 0.28) if k % 2 == 0 else C3(0.40, 0.39, 0.38), n); add("piedra", [e(t0, 0.3, yw + top - 0.25), e(t1, 0.3, yw + top - 0.25), e(t1, 0.3, yw + top), e(t0, 0.3, yw + top)], MRB, n)
            up("piedra", [e(t0, 0.3, yw + top), e(t1, 0.3, yw + top), e(t1, -0.5, yw + top), e(t0, -0.5, yw + top)], MRB)
        deck("water", [(cx + (rx - 0.45) * math.cos(t), cz + (rz - 0.45) * math.sin(t)) for t in T], yw + top - 0.06, C3(0.33, 0.42, 0.40))
        m = 14 - 3 * k
        for i in range(m):
            a = 2 * math.pi * (i + 0.5 * (k % 2)) / m
            x, z = cx + (rx + 0.1) * math.cos(a), cz + (rz + 0.1) * math.sin(a)
            A.ball("bronce", x, yw + top + 0.16, z, 0.36, G, 6, (1.0, 0.75, 1.0))
            spray((x, yw + top + 0.3, z), (x + 2.4 * math.cos(a), yw + max(0.2, top - 0.9), z + 2.4 * math.sin(a)), 1.0, 0.055, n=4)
    bx("piedra", cx - 0.9, cx + 0.9, yw + 3.5, yw + 4.0, cz - 0.9, cz + 0.9, MRB)
    A.figure("marmol", cx, yw + 4.0, cz, 3.1, MRB * 1.05, 0, 3, ((0.25, 0.85, 0.05), (0.2, 1.05, 0.05)), None, robe=True); A.figure("marmol", cx + 0.9, yw + 4.0, cz + 0.2, 1.7, MRB * 1.05, 0, -14); A.figure("marmol", cx - 0.9, yw + 4.0, cz + 0.2, 1.7, MRB * 1.05, 0, 14)
    for i in range(16):
        a = 2 * math.pi * i / 16
        x, z = cx + hx * 0.76 * math.cos(a), cz + hz * 0.76 * math.sin(a)
        A.ball("bronce", x, yw + 0.35, z, 0.42, G, 6, (1.0, 0.7, 1.3)); spray((x, yw + 0.6, z), (cx + hx * 0.5 * math.cos(a), yw + 1.0, cz + hz * 0.5 * math.sin(a)), 2.6, 0.06, n=5)


def basin(P, kind, rim_w=0.6):
    P = ccw(P)
    P = K.simplify(P, 0.05, 0.3)
    Pd = densify(P, 6.0)
    lv = L(np.array([p[0] for p in Pd]), np.array([p[1] for p in Pd]))
    yw, ylo = float(lv.max()) + 0.15, float(lv.min()) - 0.8
    c = C3(0.83, 0.81, 0.76)
    A.mould("piedra", P, [(rim_w, ylo), (rim_w, yw + 0.12), (rim_w - 0.1, yw + 0.2), (rim_w - 0.1, yw + 0.38), (rim_w + 0.06, yw + 0.5), (rim_w - 0.05, yw + 0.62), (0.02, yw + 0.62), (0.0, yw + 0.1)], c)
    deck("water", P, yw + 0.22, C3(0.20, 0.25, 0.19))
    cx, cz, hx, hz = centre(P)
    if kind in ("fama", "fortuna"):
        rock_fountain(cx, cz, yw, kind)
        for i in range(8):
            a = i * math.pi / 4 + 0.39
            sea_group(cx + hx * 0.62 * math.cos(a), yw, cz + hz * 0.62 * math.sin(a), 90 - math.degrees(a))
        for x, z, a in ((cx - 10.7, cz - hz - 0.4, 180), (cx + 10.7, cz - hz - 0.4, 180), (cx - 10.7, cz + hz + 0.4, 0), (cx + 10.7, cz + hz + 0.4, 0), (cx - hx - 0.4, cz - 14, -90), (cx - hx - 0.4, cz + 14, -90), (cx + hx + 0.4, cz - 14, 90), (cx + hx + 0.4, cz + 14, 90)):
            recline(x, yw + 0.45, z, a, 1.0, LED if kind == "fama" else C3(0.36, 0.33, 0.30))
    elif kind == "latona":
        latona(cx, cz, yw, hx, hz)
    elif kind == "marble":
        A.lat("piedra", [(1.5, 0), (1.2, 0.5), (0.5, 0.8), (0.4, 1.5), (1.7, 2.0), (1.8, 2.15), (0.4, 2.2), (0.3, 2.8), (0.9, 3.1), (0.95, 3.2), (0.0, 3.25)], MRB, 12, cx, cz, yw); A.figure("marmol", cx, yw + 3.2, cz, 1.7, MRB * 1.05, 90 if cx < 0 else -90, 5)
        for i in range(8):
            a = i * math.pi / 4
            spray((cx + 1.7 * math.cos(a), yw + 2.1, cz + 1.7 * math.sin(a)), (cx + 2.6 * math.cos(a), yw + 0.3, cz + 2.6 * math.sin(a)), 0.3, 0.05, n=3)
    else:
        A.lat("piedra", [(1.4, 0), (1.0, 0.5), (0.0, 0.7)], MRB, 10, cx, cz, yw); jet(cx, yw + 0.4, cz, 7.0, 0.3)
        for i in range(12):
            a = i * math.pi / 6
            spray((cx + 1.2 * math.cos(a), yw + 0.5, cz + 1.2 * math.sin(a)), (cx + 4.0 * math.cos(a), yw + 0.3, cz + 4.0 * math.sin(a)), 2.4, 0.06, n=4)


def waters():
    basin(D["fama"], "fama", 1.0); basin(D["fortuna"], "fortuna", 1.0); basin(D["latona"], "latona", 0.8)
    for P in D["marble_fountains"]:
        basin(P, "marble", 0.5)
    for P in D["round_fountains"]:
        basin(P, "round", 0.6)
    out = []
    P = ccw(D["apollo"])
    y = float(L(0, 680))
    out.append(cap(P, y - 0.5, WATER)); out.append(walls(offset(P, 0.3), y - 1.6, y + 0.05, GRASS_D, hole=True))
    P = ccw(D["canal"])
    out.append(cap(P, CANAL_Y, WATER))
    Pd = densify(P, 12.0)
    ys = L(np.array([p[0] for p in Pd]), np.array([p[1] for p in Pd]))
    Vw, Fw = [], []
    for i in range(len(Pd)):
        j = (i + 1) % len(Pd)
        if Pd[i][1] > 1218 and Pd[j][1] > 1218:
            continue
        o = len(Vw)
        Vw += [(Pd[i][0], CANAL_Y - 1.5, Pd[i][1]), (Pd[j][0], CANAL_Y - 1.5, Pd[j][1]), (Pd[j][0], ys[j] + 0.05, Pd[j][1]), (Pd[i][0], ys[i] + 0.05, Pd[i][1])]
        Fw += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    out.append(Mesh(Vw, Fw, (0.50, 0.49, 0.45))); out.append(extrude(ccw(D["breakwater"]), CANAL_Y - 1.5, CANAL_Y + 0.9, stone(0.85)))
    route(out)


# ── Garden ornament, trees, people ───────────────────────────────────────────
def ornaments():
    for x, z in D["statues"]:
        if 38.0 < z < 41.0 or abs(z - 11.24) < 1.0 or 70 < z < 157 and abs(x) < 60:
            continue
        y = float(L(x, z))
        bx("piedra", x - 0.75, x + 0.75, y - 0.3, y + 0.35, z - 0.75, z + 0.75, MRB * 0.9); bx("piedra", x - 0.58, x + 0.58, y + 0.35, y + 1.6, z - 0.58, z + 0.58, MRB); bx("piedra", x - 0.7, x + 0.7, y + 1.6, y + 1.8, z - 0.7, z + 0.7, MRB)
        A.figure("marmol", x, y + 1.8, z, 2.4, MRB * 1.05, 0, 4 if x > 0 else -4, None, None, robe=int(abs(z)) % 2 == 0, seg=4)
    for x in np.arange(-46.0, 47.0, 5.75):                      # the tubs along the terrace
        bx("madera", x - 0.5, x + 0.5, 0.0, 0.85, 48.5, 49.5, C3(0.24, 0.36, 0.28), "xXzZY"); limb("madera", (x, 0.8, 49.0), (x, 1.9, 49.0), 0.07, 0.06, C3(0.33, 0.27, 0.2), 4); A.clump(x, 2.4, 49.0, 0.85, C3(0.23, 0.38, 0.17), int(abs(x) * 3), 6)
    for i in range(9):                                          # the café under its parasols
        x, z = -46.5 + 3.6 * (i % 5) + (1.8 if i > 4 else 0), 42.6 + 3.2 * (i // 5)
        limb("madera", (x, 0, z), (x, 2.5, z), 0.05, 0.05, WB, 4)
        P = [(x + 1.7 * math.cos(t), z + 1.7 * math.sin(t)) for t in np.linspace(0.39, 0.39 + 2 * math.pi, 9)]
        for a, b in zip(P, P[1:]):
            up("tela", [(a[0], 2.45, a[1]), (b[0], 2.45, b[1]), (x, 3.1, z)], C3(0.93, 0.92, 0.88))
        A.prism("madera", 0.5, 0.5, 0.68, 0.74, C3(0.55, 0.42, 0.3), 7, x + 0.5, z)
    q = np.random.default_rng(5)
    C = [C3(0.25, 0.33, 0.50), C3(0.62, 0.25, 0.28), C3(0.86, 0.84, 0.80), C3(0.28, 0.28, 0.31), C3(0.35, 0.52, 0.52), C3(0.75, 0.6, 0.35)]
    for i in range(52):
        x, z = (q.uniform(-48, 48), q.uniform(43, 51)) if i < 14 else (q.uniform(-6, 12), q.uniform(62, 166)) if i < 28 else (q.uniform(-10, 14), q.uniform(180, 200)) if i < 34 else (q.uniform(-5, 11), q.uniform(238, 340)) if i < 46 else (q.uniform(-16, 16), q.uniform(-48, -20))
        y, h = float(L(x, z)) if z > 0 else 0.0, q.uniform(0.92, 1.06)
        limb("tela", (x, y, z), (x, y + 0.85 * h, z), 0.13, 0.16, C[int(q.integers(6))] * 0.7, 4); limb("tela", (x, y + 0.85 * h, z), (x, y + 1.46 * h, z), 0.2, 0.18, C[int(q.integers(6))], 4); A.ball("tela", x, y + 1.62 * h, z, 0.13, C3(0.72, 0.56, 0.46), 4)


def round_tree(x, y0, z, h, r, c, seed, n):
    """A lime of the avenues: a trunk and a dense crown of a few overlapping rough masses."""
    q = np.random.default_rng(seed)
    A.lat("madera", [(0.38, y0 - 1.5), (0.27, y0 + h * 0.4)], C3(0.33, 0.27, 0.21), 4, x, z)
    a0 = q.uniform(0, 6.28)
    for i in range(n):
        a = a0 + 2 * math.pi * i / n
        rr, y = r * (1.0 if n == 1 else q.uniform(0.78, 0.92)), h * (0.6 if n == 1 else 0.5 + 0.18 * i / (n - 1)) + q.uniform(-0.3, 0.3)
        m = lathe([(rr * 0.6, -rr * 0.8), (rr, -rr * 0.1), (rr * 0.78, rr * 0.62), (0.0, rr * 1.02)], c, 7 if n > 1 else 6).S(1, 1.35 if n == 1 else 1.18, 1).R(0, a, 0)
        crumple(m, rr * 0.2, 0.8 / rr, seed + i)
        k = 0 if n == 1 else r * 0.34
        m.T(x + k * math.cos(a), y0 + y, z + k * math.sin(a))
        t = np.clip((m.v[:, 1] - y0 - h * 0.3) / (h * 0.65), 0, 1)
        m.c = np.clip(np.outer(0.68 + 0.5 * t + 0.2 * (noise3(m.v, 0.8, seed) - 0.5), c), 0, 1)
        A.mesh("jardin", m)


def trees():
    k, canal = 0, ccw(D["canal"])
    F = C3(0.25, 0.38, 0.165)
    for line, h in D["rows"]:
        P, acc = np.array(line, float), 3.0
        for a, b in zip(P, P[1:]):
            Lg = float(np.linalg.norm(b - a))
            while acc < Lg:
                p = a + (b - a) * acc / Lg
                near = -75 < p[1] < 350
                acc += 8.2 if near else 11.5
                if inside(p[0], p[1], canal):
                    continue
                y = float(L(*p)) if p[1] > -70 else float(dsm(*p))
                hh = min(h or 19.0, 22) * RN.uniform(0.85, 1.1)
                round_tree(p[0], y, p[1], hh, hh * (0.25 if near else 0.27), F * RN.uniform(0.86, 1.14), 300 + k, 2 if near else 1); k += 1
            acc -= Lg
    for x, z, h, leaf in D["yews"]:
        y = float(L(x, z))
        if "needle" in leaf:
            g = C3(0.15, 0.26, 0.11) * RN.uniform(0.9, 1.12)
            A.lat("jardin", [(0.6, 0.0), (0.82, 0.35), (0.75, 1.0), (0.45, 1.75), (0.15, 2.25), (0.0, 2.35)], g, 8, x, z, y)
        elif "broad" in leaf:
            round_tree(x, y, z, 17.0, 4.6, F, 900 + k, 3); k += 1
    print("trees", k)


def surface(outer, holes, dy, c, seed=0, var=0.08, dens=10.0):
    """A lawn laid on the ground, cut where the level of the gardens changes its slope so that it follows it exactly."""
    zs = np.unique(np.concatenate([np.arange(39.4, 1224.1, 8.0), KZ[1:-1], [616.0, 642.0, 722.0]]))
    V, F = [], []
    for Q in K.convex_pieces(ccw(outer), [ccw(h) for h in holes]):
        lo, hi = min(q[1] for q in Q), max(q[1] for q in Q)
        for a, b in zip(zs, zs[1:]):
            if b < lo or a > hi:
                continue
            T = K.clip(K.clip(list(map(tuple, Q)), np.array((0.0, 1.0)), a), np.array((0.0, -1.0)), -b)
            if len(T) < 3:
                continue
            o = len(V)
            T = ccw(T)
            V += [(q[0], float(L(q[0], q[1])) + dy, q[1]) for q in T]; F += [(o, o + i + 1, o + i) for i in range(1, len(T) - 1)]
    V = np.array(V)
    return Mesh(V, F, np.clip(np.outer(1 + var * (noise3(V, 0.04, seed) - 0.5) * 2, c), 0, 1))


def broderie():
    """The scrolls of pale gravel laid in the lawns of the two parterres, and the borders of box and flowers."""
    out = []
    W = (0.90, 0.88, 0.82)
    for P in D["parterres"]:
        P = ccw(P)
        cx, cz, hx, hz = centre(P)
        s0 = 1 if cx < 0 else -1
        for qz in (-1, 1):
            for qx in (-1, 1):
                ox, oz = cx + qx * hx * 0.48, cz + qz * hz * 0.55
                S = spiral(ox, oz, 1.2, 8.2, (0.0 if qx > 0 else math.pi), 1.7 * math.pi * qz * qx * s0)
                out.append(box_line(S, 0.16, 0.95, c=W)); out.append(box_line(spiral(ox, oz, 0.3, 5.0, (0.0 if qx < 0 else math.pi), 1.3 * math.pi * qz * qx * s0), 0.24, 0.4))
        out.append(box_line(offset(P, -4.2), 0.15, 0.9, c=W, closed=True))
    return out


def main():
    load_data()
    axis_profile()
    palace()
    court()
    route([ground()] + lawns() + broderie() + hedges() + stairs())
    waters()
    ornaments()
    trees()
    save(QID, None, vary=0.06, freq=0.05, plain=("gilt", "glass", "tela", "water"), join={"tela": "madera", "marmol": "piedra", "hierro": "madera", "glass": "madera", "roca": "piedra"})


# ── Data: OpenStreetMap elements (© OpenStreetMap contributors, ODbL) in model metres; levels of the ground ──
DATA_JSON = r'''{"palace":[[-51.1,-51.28],[-51.14,39.36],[-24.04,39.39],[1.69,39.42],[18.89,39.45],[29.87,39.46],[51.08,39.48],[51.12,-51.69],[22.58,-51.73],[22.57,-44.45],[23.61,-44.45],[23.61,-28.03],[22.09,-28.03],[22.1,-21.97],[20.05,-21.97],[20.1,11.26],[0.85,11.27],[-20.33,11.29],[-20.37,-20.47],[-21.26,-20.47],[-21.26,-26.18],[-22.35,-26.19],[-22.36,-45.34],[-21.35,-45.34],[-21.35,-51.25]],"fama":[[-8.92,84.91],[-8.73,143.2],[-12.12,143.18],[-12.72,147.02],[-15.04,149.63],[-19.14,151.48],[-19.16,155.13],[-40.92,155.03],[-40.9,151.38],[-44.23,149.76],[-46.59,146.75],[-46.97,143.03],[-49.95,143.02],[-49.68,84.73],[-47.49,84.73],[-46.39,81.17],[-43.88,78.33],[-40.57,76.99],[-40.55,72.71],[-18.8,72.81],[-18.82,77.09],[-15.52,78.44],[-13.15,80.98],[-11.86,84.9],[-8.92,84.91]],"fortuna":[[53.43,85.19],[53.17,143.48],[50.05,143.47],[49.46,147.32],[47.16,149.9],[43.01,151.75],[42.99,155.4],[21.31,155.31],[21.33,151.66],[18.03,150.08],[15.67,147.1],[15.28,143.31],[11.99,143.29],[11.81,85.0],[14.69,85.02],[15.78,81.56],[18.26,78.73],[21.66,77.26],[21.68,73.0],[43.37,73.09],[43.34,77.37],[46.55,78.8],[48.94,81.32],[50.22,85.18],[53.43,85.19]],"latona":[[-13.71,222.41],[-15.96,219.22],[-16.61,215.05],[-15.57,211.39],[-12.67,207.98],[-8.35,205.66],[-3.6,204.2],[-0.57,203.79],[2.48,203.63],[6.65,203.96],[9.36,204.64],[12.35,205.64],[15.14,207.37],[17.3,208.99],[18.82,210.98],[19.8,213.27],[20.05,216.09],[19.43,219.09],[18.1,221.18],[15.64,223.33],[12.24,225.44],[8.0,227.02],[2.98,227.53],[-2.91,227.16],[-9.19,225.37],[-13.71,222.41]],"round_fountains":[[[-33.55,283.78],[-35.18,283.98],[-36.83,283.9],[-38.44,283.54],[-39.95,282.9],[-41.34,282.01],[-42.55,280.89],[-43.55,279.58],[-44.3,278.11],[-44.79,276.55],[-44.99,274.91],[-44.92,273.27],[-44.55,271.66],[-43.92,270.14],[-43.02,268.76],[-41.9,267.55],[-40.6,266.55],[-39.14,265.8],[-37.56,265.31],[-35.93,265.1],[-34.28,265.18],[-32.68,265.55],[-31.16,266.18],[-29.78,267.07],[-28.57,268.19],[-27.57,269.5],[-26.82,270.96],[-26.33,272.54],[-26.12,274.17],[-26.2,275.82],[-26.56,277.42],[-27.19,278.94],[-28.09,280.33],[-29.21,281.53],[-30.52,282.53],[-31.98,283.29],[-33.55,283.78]],[[42.32,283.6],[40.68,283.8],[39.04,283.72],[37.43,283.36],[35.91,282.72],[34.53,281.83],[33.32,280.71],[32.32,279.4],[31.57,277.94],[31.07,276.37],[30.87,274.73],[30.95,273.09],[31.31,271.48],[31.95,269.97],[32.84,268.58],[33.96,267.37],[35.27,266.37],[36.73,265.62],[38.3,265.13],[39.94,264.93],[41.58,265.0],[43.19,265.37],[44.71,266.01],[46.09,266.89],[47.3,268.01],[48.3,269.32],[49.05,270.78],[49.54,272.36],[49.75,274.0],[49.67,275.64],[49.31,277.24],[48.67,278.76],[47.78,280.15],[46.66,281.36],[45.35,282.35],[43.89,283.11],[42.32,283.6]]],"marble_fountains":[[[-78.55,168.25],[-78.56,156.11],[-75.92,156.11],[-75.93,152.08],[-67.75,152.07],[-67.75,155.88],[-64.65,155.88],[-64.64,168.23],[-78.55,168.25]],[[67.83,169.14],[67.78,157.02],[70.4,157.01],[70.38,152.98],[78.56,152.93],[78.57,156.74],[81.68,156.72],[81.74,169.08],[67.83,169.14]]],"apollo":[[21.4,697.97],[20.31,700.35],[17.78,703.28],[15.17,705.42],[11.99,707.16],[8.53,708.3],[4.95,708.78],[1.33,708.59],[-2.2,707.74],[-5.51,706.25],[-8.49,704.19],[-11.03,701.61],[-13.13,698.72],[-13.65,697.79],[-23.7,697.74],[-23.66,690.43],[-25.75,690.41],[-27.69,690.14],[-29.55,689.52],[-31.27,688.56],[-32.77,687.32],[-34.01,685.81],[-34.98,684.1],[-35.61,682.24],[-35.88,680.29],[-35.8,678.33],[-35.33,676.42],[-34.56,674.63],[-33.44,673.02],[-32.07,671.62],[-30.45,670.51],[-28.65,669.72],[-26.74,669.27],[-24.78,669.17],[-23.55,669.17],[-23.51,663.21],[-13.46,663.27],[-12.85,662.34],[-10.8,659.36],[-8.24,656.79],[-5.24,654.75],[-1.92,653.29],[1.62,652.46],[5.24,652.31],[8.83,652.81],[12.27,653.98],[15.43,655.75],[18.22,658.07],[20.54,660.85],[21.71,663.45],[32.71,663.51],[32.69,669.39],[34.85,669.41],[36.8,669.68],[38.65,670.31],[40.36,671.27],[41.88,672.53],[43.12,674.04],[44.08,675.75],[44.68,677.62],[44.96,679.56],[44.86,681.51],[44.4,683.42],[43.6,685.22],[42.5,686.83],[41.11,688.21],[39.48,689.32],[37.69,690.11],[35.79,690.56],[33.82,690.63],[32.58,690.63],[32.54,698.03],[21.4,697.97]],"canal":[[-13.01,1219.08],[-11.58,769.66],[-6.73,769.73],[-6.36,766.17],[-5.59,762.58],[-3.76,759.52],[-1.07,757.18],[1.78,755.91],[4.86,755.48],[8.62,756.13],[11.95,758.01],[13.91,760.06],[15.29,762.54],[16.08,766.15],[16.54,770.04],[21.93,770.12],[21.31,1219.69],[-13.01,1219.08]],"breakwater":[[-13.01,1219.08],[-13.05,1221.2],[-13.09,1223.33],[21.23,1223.95],[21.29,1221.31],[21.31,1219.69],[-13.01,1219.08]],"canal_lawn":[[-9.14,621.09],[-11.92,624.66],[-12.99,631.9],[-15.05,639.27],[-18.83,645.83],[-27.3,653.38],[-33.21,658.57],[-38.52,665.67],[-41.01,672.34],[-41.95,680.39],[-41.45,688.88],[-37.62,696.76],[-29.06,708.67],[-24.9,717.16],[-22.11,724.41],[-21.48,733.53],[-21.32,752.34],[-22.71,1217.6],[-17.15,1218.45],[-13.05,1221.2],[21.29,1221.31],[32.22,1220.54],[31.62,1057.89],[31.5,1039.96],[29.92,802.27],[29.52,741.17],[30.4,723.19],[37.87,706.3],[42.86,700.29],[46.69,693.56],[48.92,689.34],[50.14,682.64],[50.43,678.95],[50.22,676.47],[45.39,663.58],[28.61,649.51],[23.2,640.71],[20.43,633.81],[18.72,623.71],[18.75,619.54],[15.59,617.61],[-9.14,621.09]],"tapis_vert":[[-15.29,342.67],[20.97,342.39],[18.54,611.53],[-12.34,616.26],[-15.29,342.67]],"parterres":[[[-21.18,230.99],[-18.78,232.97],[-16.42,234.45],[-14.12,235.65],[-11.66,236.64],[-11.69,245.62],[-7.29,245.64],[-7.22,314.16],[-14.17,314.31],[-14.17,317.92],[-55.34,318.12],[-55.49,314.1],[-62.1,314.29],[-62.76,246.18],[-58.99,246.06],[-58.76,243.17],[-58.4,241.1],[-57.67,238.64],[-56.57,235.83],[-55.39,233.41],[-53.9,231.17],[-52.4,229.36],[-50.26,227.11],[-48.2,225.52],[-46.33,224.28],[-44.49,222.93],[-44.5,218.47],[-31.44,218.45],[-31.32,222.9],[-27.42,222.89],[-26.4,224.71],[-24.66,227.37],[-22.91,229.39],[-21.18,230.99]],[[26.36,230.92],[24.0,232.95],[21.66,234.46],[19.39,235.7],[17.02,236.73],[16.99,245.71],[12.6,245.7],[13.34,314.41],[20.89,314.37],[20.88,317.99],[62.08,317.41],[62.16,313.4],[68.79,313.46],[68.22,245.36],[64.46,245.41],[64.16,242.41],[63.77,240.35],[62.98,237.9],[61.83,235.12],[60.6,232.71],[59.08,230.51],[57.55,228.72],[55.37,226.51],[53.29,224.95],[51.39,223.75],[48.87,222.75],[48.86,218.28],[36.4,218.3],[36.25,222.77],[32.29,222.78],[31.46,224.54],[29.78,227.23],[28.06,229.28],[26.36,230.92]]],"banks":[[[-48.04,219.74],[-48.28,213.97],[-42.67,213.61],[-43.25,196.57],[-27.11,179.05],[-16.79,178.9],[-16.82,168.72],[-54.65,168.85],[-57.04,173.17],[-59.49,176.41],[-62.86,180.38],[-66.23,183.7],[-69.7,186.55],[-70.44,187.09],[-70.15,239.79],[-62.25,239.98],[-61.27,236.14],[-60.1,233.06],[-58.26,229.77],[-55.48,226.18],[-52.41,223.03],[-48.04,219.74]],[[53.67,218.78],[53.87,213.0],[48.27,212.68],[48.75,195.63],[32.53,178.2],[22.21,178.1],[22.18,167.93],[60.01,167.85],[62.42,172.17],[64.9,175.39],[68.28,179.34],[71.67,182.64],[75.15,185.47],[75.9,186.02],[75.88,238.72],[67.97,238.95],[66.97,235.11],[65.78,232.03],[63.93,228.76],[61.14,225.18],[58.05,222.05],[53.67,218.78]]],"latona_lawn":[[-35.48,209.17],[-33.2,209.08],[-31.05,208.99],[-31.27,202.39],[-18.98,201.98],[-16.81,199.45],[-13.66,197.11],[-7.71,194.05],[-1.51,192.8],[5.19,192.65],[10.5,193.28],[16.53,195.19],[20.84,197.72],[24.49,200.53],[35.44,200.17],[35.66,206.76],[38.33,206.66],[40.63,206.56],[40.27,196.04],[26.62,196.34],[23.76,194.09],[19.44,191.64],[15.12,189.35],[10.88,188.08],[6.57,187.55],[-0.13,187.73],[-5.33,188.81],[-10.4,190.64],[-14.52,192.67],[-19.04,195.3],[-22.33,197.74],[-35.84,198.63],[-35.76,200.95],[-35.48,209.17]],"hedges":[[[-81.14,335.58],[-82.27,211.54],[-87.43,211.65],[-86.34,200.65],[-82.66,190.4],[-73.86,182.36],[-65.87,174.9],[-63.12,169.7],[-63.42,155.72]],[[66.1,158.39],[66.43,169.91],[75.35,177.3],[81.56,186.27],[87.85,197.67],[92.08,213.35],[86.1,213.31],[86.32,345.52],[32.71,345.93],[25.26,346.0]],[[-81.04,345.05],[-68.12,345.16]],[[-60.9,345.22],[-26.54,345.77],[-19.97,345.72]],[[66.43,169.91],[86.03,170.13],[84.85,75.04]],[[84.72,67.61],[83.46,-85.65],[35.77,-85.22]],[[-63.12,169.7],[-82.87,170.0],[-83.44,75.02]],[[-83.53,68.42],[-83.84,-55.89]],[[-83.81,-63.27],[-83.75,-84.36],[-34.87,-85.0]],[[-20.06,349.74],[-17.05,613.91]],[[25.06,350.45],[23.18,607.8]]],"rows":[[[[17.58,-71.04],[18.62,-582.02]],25.0],[[[29.69,-79.16],[30.31,-582.11]],25.0],[[[-16.3,-581.75],[-17.5,-68.2]],25.0],[[[-27.83,-581.66],[-28.11,-78.36]],25.0],[[[-29.67,898.01],[-29.32,771.36]],0.0],[[[39.82,1039.96],[38.24,802.28]],0.0],[[[-72.69,318.85],[-72.88,246.4]],0.0],[[[-72.87,238.09],[-73.0,192.57]],0.0],[[[78.81,237.82],[78.69,192.29]],0.0],[[[79.01,318.57],[78.8,246.12]],0.0],[[[21.74,332.4],[76.96,332.57]],0.0],[[[-71.41,332.11],[-19.38,332.27]],0.0],[[[77.68,135.86],[77.64,17.02]],0.0],[[[67.65,135.58],[67.62,16.74]],0.0],[[[68.02,-8.63],[68.04,-60.91]],0.0],[[[77.65,-8.66],[77.68,-60.94]],0.0],[[[-66.25,-6.61],[-66.39,-55.17]],0.0],[[[-76.71,-6.84],[-76.86,-55.4]],0.0],[[[-66.12,136.36],[-66.15,17.51]],0.0],[[[-76.8,136.49],[-76.83,17.65]],0.0],[[[-76.32,-78.09],[-28.11,-78.36]],0.0],[[[-76.49,-68.78],[-27.98,-68.61]],0.0],[[[29.69,-79.16],[77.11,-79.39]],0.0],[[[29.93,-70.51],[77.34,-70.17]],0.0],[[[28.6,350.21],[26.83,607.19]],0.0],[[[-23.36,349.6],[-20.34,614.43]],0.0]],"yews":[[-115.83,73.67,0.0,""],[14.41,246.73,1.5,"needleleaved"],[14.42,250.88,1.5,"needleleaved"],[14.44,255.02,1.5,"needleleaved"],[14.46,259.16,1.5,"needleleaved"],[14.48,263.3,1.5,"needleleaved"],[14.5,267.45,1.5,"needleleaved"],[14.52,271.6,1.5,"needleleaved"],[14.54,276.7,1.5,"needleleaved"],[14.56,280.75,1.5,"needleleaved"],[14.59,284.8,1.5,"needleleaved"],[14.61,288.84,1.5,"needleleaved"],[14.63,292.89,1.5,"needleleaved"],[14.64,296.94,1.5,"needleleaved"],[14.66,300.99,1.5,"needleleaved"],[14.68,305.03,1.5,"needleleaved"],[14.7,309.08,1.5,"needleleaved"],[14.72,313.13,1.5,"needleleaved"],[-8.7,246.64,1.5,"needleleaved"],[-8.68,250.78,1.5,"needleleaved"],[-8.66,254.93,1.5,"needleleaved"],[-8.65,259.07,1.5,"needleleaved"],[-8.63,263.21,1.5,"needleleaved"],[-8.6,267.35,1.5,"needleleaved"],[-8.58,271.5,1.5,"needleleaved"],[-8.56,276.61,1.5,"needleleaved"],[-8.54,280.65,1.5,"needleleaved"],[-8.52,284.71,1.5,"needleleaved"],[-8.5,288.75,1.5,"needleleaved"],[-8.48,292.8,1.5,"needleleaved"],[-8.46,296.85,1.5,"needleleaved"],[-8.44,300.89,1.5,"needleleaved"],[-8.42,304.94,1.5,"needleleaved"],[-8.4,308.99,1.5,"needleleaved"],[-8.39,313.04,1.5,"needleleaved"],[-2.25,41.72,0.0,""],[8.93,41.96,0.0,""],[-69.41,123.17,0.0,"broadleaved"],[-68.91,108.94,0.0,"broadleaved"],[-75.06,73.36,0.0,"broadleaved"],[-69.59,72.95,0.0,"broadleaved"],[-68.95,117.24,0.0,"broadleaved"],[-69.4,102.22,0.0,"broadleaved"],[-75.03,86.24,0.0,"broadleaved"],[-69.54,85.72,0.0,"broadleaved"],[-69.72,94.36,0.0,"broadleaved"],[-75.3,94.66,0.0,"broadleaved"],[-75.14,109.16,0.0,"broadleaved"],[-74.76,102.45,0.0,"broadleaved"],[-74.8,117.48,0.0,"broadleaved"],[-74.23,123.29,0.0,"broadleaved"],[-74.07,130.62,0.0,"broadleaved"],[-69.49,130.62,0.0,"broadleaved"]],"statues":[[51.06,39.35],[-51.16,39.26],[-8.92,84.91],[53.43,85.19],[43.37,73.09],[42.99,155.4],[21.31,155.31],[-19.16,155.13],[-40.92,155.03],[-40.55,72.71],[-18.8,72.81],[21.68,73.0],[53.17,143.48],[11.99,143.29],[11.81,85.0],[-8.73,143.2],[-49.95,143.02],[-49.68,84.73],[-77.86,151.07],[-64.48,151.34],[68.38,152.16],[81.76,152.43],[1.67,39.31],[-24.06,39.29],[29.86,39.34],[0.84,11.24]],"steps":[[[[2.74,51.66],[2.73,57.94]],7,"down"],[[[51.06,39.35],[58.61,39.2]],7,"down"],[[[50.88,51.75],[50.85,58.03]],7,"down"],[[[30.04,51.71],[30.02,57.99]],7,"down"],[[[-21.34,51.62],[-21.34,57.89]],7,"down"],[[[2.49,178.14],[2.51,168.93]],22,"up"],[[[58.58,51.77],[50.88,51.75]],7,"up"],[[[-57.86,51.54],[-50.9,51.56]],7,"up"],[[[-50.9,51.56],[-50.93,57.83]],7,"down"]],"levels":{"x0":-120.0,"z0":-620.0,"step":20.0,"nx":13,"nz":95,"elev0":534.8,"h":"-10.4 -8.5 -7.7 -7.7 -8.2 -8.4 -7.8 -6.8 -6.0 -5.0 -4.0 -3.0 -2.1 -8.4 -7.0 -6.3 -6.5 -7.1 -7.5 -7.1 -6.0 -5.0 -4.0 -2.8 -1.5 -0.4 -7.1 -5.8 -5.2 -5.4 -6.0 -6.3 -6.0 -5.1 -4.1 -2.9 -1.4 0.1 1.3 -5.1 -4.0 -3.6 -3.9 -4.5 -4.8 -4.8 -4.3 -3.5 -2.0 -0.2 1.4 2.6 -2.6 -2.0 -1.9 -2.4 -3.1 -3.4 -3.6 -3.7 -2.9 -1.3 0.8 2.5 3.7 -0.1 0.1 -0.4 -1.1 -1.7 -2.1 -2.5 -2.8 -2.1 -0.4 1.7 3.6 4.7 1.5 1.9 1.2 0.3 -0.4 -1.0 -1.4 -1.6 -1.2 0.4 2.7 4.7 5.6 2.5 2.7 2.2 1.6 0.7 -0.0 -0.2 -0.5 -0.5 0.9 3.2 5.3 6.0 3.3 3.6 3.3 2.7 1.6 0.6 0.4 0.2 0.1 1.1 3.0 4.9 5.7 4.0 4.6 4.5 3.6 2.0 0.7 0.5 0.6 0.5 1.1 2.4 3.8 4.8 4.6 5.1 5.1 4.1 2.3 0.7 0.4 0.5 0.7 1.0 1.7 2.8 3.7 5.9 6.2 5.8 4.6 2.7 1.0 0.2 0.1 0.4 0.5 0.8 1.7 2.4 7.1 7.5 7.0 5.7 3.5 1.1 -0.1 -0.3 -0.3 -0.3 -0.2 0.3 0.8 8.4 8.6 7.8 6.1 3.5 0.9 -0.6 -1.1 -1.0 -0.9 -0.9 -0.9 -0.6 9.9 9.8 8.9 6.9 4.1 1.2 -0.8 -1.8 -1.7 -1.4 -1.4 -1.6 -1.5 11.2 11.0 10.0 8.0 5.1 1.9 -0.7 -2.0 -2.2 -1.7 -1.5 -1.7 -1.9 12.6 12.3 11.0 8.8 5.6 2.5 0.0 -1.6 -1.9 -1.6 -1.4 -1.6 -1.8 13.7 13.2 11.8 9.4 6.2 3.2 0.9 -1.0 -1.5 -1.3 -1.1 -1.1 -1.3 14.1 13.6 12.3 10.3 7.3 4.0 1.2 -0.7 -1.1 -0.8 -0.5 -0.5 -0.5 14.0 13.3 12.4 10.6 7.7 4.5 1.7 0.1 -0.2 0.0 0.2 0.3 0.4 13.6 12.6 11.7 10.1 7.7 4.9 2.7 1.6 1.1 0.9 1.0 1.1 1.1 12.3 11.2 10.3 9.1 7.4 5.6 4.0 2.9 2.3 1.9 1.9 1.9 1.9 10.5 9.3 8.7 7.9 6.9 5.8 4.8 4.0 3.3 3.0 3.0 2.7 2.6 8.5 7.8 7.4 7.0 6.6 6.0 5.4 4.9 4.5 4.2 3.9 3.7 3.4 6.3 6.3 6.2 6.2 6.3 5.9 5.6 5.5 5.5 5.1 4.8 4.5 4.2 4.4 4.8 5.2 5.6 5.9 5.8 5.7 5.9 6.3 6.0 5.6 5.2 4.8 3.2 4.0 4.5 5.0 5.4 5.5 5.6 5.9 6.5 6.5 6.2 5.8 5.4 2.6 3.4 4.0 4.5 4.8 5.1 5.4 5.7 6.2 6.4 6.4 6.0 5.6 2.0 3.2 3.8 4.2 4.5 4.8 5.1 5.3 5.7 5.9 6.1 6.1 5.7 1.8 3.2 3.5 3.9 4.1 4.4 4.7 4.9 5.2 5.5 5.8 6.1 5.8 2.0 3.2 3.5 3.6 3.8 4.0 4.3 4.5 4.8 5.1 5.5 5.8 5.7 2.3 3.2 3.3 3.3 3.5 3.7 3.8 4.1 4.3 4.6 4.9 5.4 5.4 2.7 3.0 3.1 2.9 2.7 2.6 2.6 2.8 3.1 3.7 4.3 4.8 5.1 2.8 2.7 2.5 1.9 1.2 0.7 0.6 0.8 1.2 1.9 2.9 3.9 4.4 2.3 1.9 1.4 0.5 -0.4 -0.9 -1.2 -1.0 -0.4 0.5 1.7 3.0 3.8 1.4 1.2 0.7 -0.4 -1.6 -2.2 -2.6 -2.5 -1.7 -0.7 0.6 2.1 3.4 0.5 0.4 -0.0 -1.1 -2.3 -3.2 -3.6 -3.5 -2.9 -1.8 -0.3 1.5 3.2 -0.3 -0.3 -0.5 -1.6 -2.9 -4.0 -4.4 -4.3 -3.9 -2.7 -0.5 1.6 3.5 -0.6 -0.5 -0.6 -1.5 -3.1 -4.5 -5.2 -5.1 -4.5 -3.1 -0.7 1.9 4.2 -0.4 -0.3 -0.4 -1.4 -3.2 -4.9 -5.8 -5.4 -4.7 -3.3 -1.1 1.6 4.2 -0.5 -0.2 -0.3 -1.3 -3.3 -5.0 -5.8 -5.5 -4.6 -3.4 -1.5 1.1 3.8 -0.6 -0.3 -0.5 -1.6 -3.4 -5.0 -5.6 -5.5 -4.9 -3.9 -2.2 0.3 3.0 -0.7 -0.5 -0.8 -2.0 -3.6 -5.0 -5.5 -5.5 -5.3 -4.4 -2.6 -0.1 2.9 -1.0 -0.9 -1.2 -2.3 -3.9 -5.0 -5.4 -5.8 -5.9 -4.4 -2.5 -0.1 3.1 -1.2 -1.4 -1.9 -2.8 -4.1 -4.9 -5.3 -5.8 -5.9 -4.5 -2.5 0.0 3.4 -1.6 -1.9 -2.5 -3.3 -4.2 -4.8 -5.1 -5.5 -5.3 -3.9 -2.0 0.2 3.5 -2.0 -2.5 -3.0 -3.6 -4.1 -4.5 -4.8 -4.8 -4.3 -2.8 -1.1 0.9 3.7 -2.4 -2.8 -3.2 -3.5 -3.8 -4.0 -4.2 -4.1 -3.2 -1.8 -0.0 1.9 4.2 -2.6 -3.1 -3.4 -3.5 -3.6 -3.7 -3.7 -3.2 -2.1 -0.3 1.4 3.1 4.9 -3.0 -3.4 -3.7 -3.7 -3.5 -3.3 -3.0 -2.0 -0.5 1.4 2.9 4.2 5.7 -3.3 -3.7 -4.0 -3.8 -3.4 -3.0 -2.2 -1.0 0.7 2.3 3.7 4.8 6.2 -3.6 -3.9 -4.1 -3.9 -3.5 -2.9 -1.9 -0.4 1.4 3.0 3.9 4.7 5.6 -3.8 -3.9 -4.1 -4.1 -3.8 -3.0 -1.9 -0.6 1.0 2.7 3.6 4.2 4.6 -4.7 -4.3 -4.3 -4.3 -3.9 -3.3 -2.4 -1.3 -0.2 0.9 2.1 3.0 3.3 -6.3 -5.7 -5.4 -5.1 -4.5 -3.9 -3.0 -2.2 -1.5 -0.7 0.5 1.4 1.7 -8.1 -7.3 -6.8 -6.3 -5.5 -4.6 -3.8 -3.0 -2.5 -1.7 -0.7 0.1 0.3 -9.8 -8.6 -7.8 -7.2 -6.4 -5.4 -4.5 -3.7 -2.9 -2.0 -1.2 -0.8 -0.6 -10.8 -9.6 -8.7 -7.9 -7.1 -6.1 -5.2 -4.2 -3.3 -2.4 -1.8 -1.3 -0.7 -11.1 -10.0 -9.1 -8.1 -7.3 -6.4 -5.5 -4.5 -3.7 -3.0 -2.4 -1.5 -0.6 -10.9 -10.0 -8.9 -8.0 -7.3 -6.6 -5.7 -4.9 -4.2 -3.4 -2.8 -1.8 -0.8 -10.3 -9.4 -8.5 -7.7 -7.1 -6.6 -6.0 -5.3 -4.5 -3.8 -3.2 -2.3 -1.0 -9.4 -8.7 -8.0 -7.3 -7.0 -6.9 -6.4 -5.8 -4.9 -4.4 -4.1 -3.3 -1.5 -9.3 -8.8 -8.3 -7.9 -7.6 -7.4 -7.0 -6.5 -5.8 -5.6 -5.2 -4.0 -1.7 -10.4 -9.8 -9.3 -8.9 -8.6 -8.3 -7.7 -7.3 -6.7 -6.4 -5.9 -4.5 -2.0 -11.4 -10.8 -10.2 -9.8 -9.5 -9.2 -8.7 -8.0 -7.5 -6.9 -6.1 -4.7 -2.7 -12.2 -11.7 -11.1 -10.8 -10.5 -10.1 -9.5 -8.8 -8.2 -7.4 -6.3 -5.1 -3.6 -13.0 -12.7 -12.3 -11.8 -11.4 -11.1 -10.7 -10.2 -9.4 -8.4 -7.4 -6.2 -4.5 -13.9 -13.8 -13.4 -12.9 -12.5 -12.2 -11.8 -11.4 -10.7 -9.7 -8.9 -7.8 -6.2 -14.6 -14.6 -14.4 -14.0 -13.4 -13.0 -12.7 -12.3 -11.6 -10.9 -10.4 -9.7 -8.4 -14.9 -15.0 -14.8 -14.4 -14.0 -13.6 -13.3 -12.9 -12.4 -12.1 -11.9 -11.5 -10.7 -15.1 -15.2 -15.0 -14.6 -14.3 -14.0 -13.8 -13.6 -13.5 -13.4 -13.4 -13.1 -12.8 -14.9 -14.9 -14.8 -14.5 -14.3 -14.2 -14.1 -14.1 -14.3 -14.5 -14.5 -14.5 -14.4 -14.2 -14.3 -14.3 -14.2 -14.2 -14.3 -14.5 -14.6 -14.8 -15.0 -15.3 -15.5 -15.7 -13.3 -13.5 -13.6 -13.7 -14.0 -14.3 -14.6 -14.9 -15.1 -15.4 -15.8 -16.1 -16.3 -12.1 -12.5 -12.7 -13.0 -13.5 -14.0 -14.4 -14.9 -15.2 -15.5 -15.9 -16.3 -16.6 -11.1 -11.4 -11.8 -12.1 -12.7 -13.3 -13.8 -14.5 -15.0 -15.5 -15.9 -16.3 -16.8 -10.7 -10.8 -11.0 -11.3 -12.0 -12.7 -13.5 -14.1 -14.9 -15.6 -16.1 -16.5 -17.0 -10.7 -10.5 -10.5 -10.7 -11.5 -12.4 -13.3 -14.1 -15.1 -15.8 -16.3 -16.7 -17.2 -10.8 -10.5 -10.3 -10.4 -11.2 -12.2 -13.1 -14.0 -15.2 -15.9 -16.4 -16.9 -17.2 -11.1 -10.8 -10.5 -10.4 -11.1 -12.1 -13.0 -13.9 -15.0 -15.7 -16.2 -16.7 -17.0 -11.8 -11.4 -10.8 -10.5 -11.4 -12.2 -12.9 -13.7 -14.5 -15.3 -15.8 -16.1 -16.2 -12.7 -12.2 -11.6 -11.2 -11.6 -12.3 -12.9 -13.5 -14.0 -14.7 -15.1 -15.3 -15.2 -13.8 -13.2 -12.5 -11.9 -12.0 -12.4 -12.8 -13.3 -13.7 -14.2 -14.5 -14.6 -14.4 -14.9 -14.2 -13.4 -12.5 -12.3 -12.5 -12.8 -13.0 -13.2 -13.6 -13.8 -13.8 -13.5 -15.8 -15.1 -14.1 -13.0 -12.6 -12.7 -12.8 -12.8 -12.7 -12.8 -12.9 -12.8 -12.7 -16.5 -15.9 -14.7 -13.5 -13.2 -13.0 -12.7 -12.5 -12.2 -11.8 -11.9 -11.8 -11.6 -16.9 -16.2 -15.3 -14.2 -13.6 -13.2 -12.8 -12.3 -11.7 -10.9 -10.9 -10.7 -10.3 -17.2 -16.3 -15.6 -14.7 -14.0 -13.4 -12.8 -12.2 -11.4 -10.4 -9.8 -9.3 -8.7 -17.3 -16.4 -15.8 -15.0 -14.2 -13.5 -12.9 -12.1 -11.3 -10.2 -9.0 -8.1 -7.4 -17.6 -16.7 -15.8 -15.0 -14.4 -13.8 -13.1 -12.3 -11.5 -10.4 -8.9 -7.4 -6.6 -17.7 -16.9 -16.0 -15.1 -14.5 -14.0 -13.5 -12.9 -12.2 -11.0 -9.2 -7.4 -6.3 -17.8 -16.9 -16.2 -15.5 -14.9 -14.4 -13.9 -13.3 -12.3 -11.0 -9.2 -7.4 -6.2 -18.3 -17.3 -16.5 -15.9 -15.3 -14.7 -14.2 -13.6 -12.4 -11.0 -9.3 -7.6 -6.5 -18.8 -17.9 -17.1 -16.3 -15.5 -14.9 -14.4 -13.8 -12.8 -11.4 -9.8 -8.3 -7.3 -19.0 -18.1 -17.2 -16.4 -15.7 -15.1 -14.6 -14.1 -13.3 -12.0 -10.5 -9.5 -8.6"}}'''


if __name__ == "__main__":
    main()
