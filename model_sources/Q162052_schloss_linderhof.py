"""
Linderhof Palace — Schloss Linderhof (Q162052), Graswang valley near Ettal (Bavaria, Germany) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: King Ludwig II of Bavaria's "royal villa", built round the old hunting lodge 1870–1874 and closed by
the south wing with the Hall of Mirrors in 1874–1878, by Georg von Dollmann (d. 1895); the bedroom enlarged in
1885–1886 by Julius Hofmann (d. 1896). Gardens by the court garden director Carl von Effner (d. 1884), 1874–1880.
Public domain.

What is modelled (from 300–1000 m, what a pilot sees):
- The small white palace in the second-Rococo style: two storeys, the rusticated ground floor and the main floor
  with its columns, niches and statues, the cornice and the balustrade with vases and statues all round, the
  central avant-corps of the south (entrance) front with its three arched doors, the gilded balcony, the attic
  with three oval windows, the sculpture group of the Bavarian arms and the Atlas carrying the celestial globe on
  top; the side avant-corps, the bedroom wing to the north; the low dark roofs of the south wing and the three
  dark bell-shaped roofs over the old block behind, with the white chimneys.
- The formal garden laid out as a cross round the palace, along the north–south axis that climbs both slopes:
  * south: the forecourt with its balustrade and vases, the stairs down to the Water Parterre with its basin and
    the gilded Flora group with its jet (drawn about 13 m high; the real one, every half hour, reaches ~22–25 m), the
    rows of clipped limes and the flower borders; the Königslinde; then the Terrace Gardens up the southern
    hill: the Naiad fountain under the first terrace, the terraces with their fountains and parterres, the
    stairs and the round Temple of Venus at the top;
  * north: the parterre with the Neptune fountain at the foot of its wall, the cascade of 30 marble steps
    between the hornbeam arbours up to the arch and the upper basin, the two small trellis pavilions, the
    Music Pavilion on its hill, and the great semicircular hornbeam arbour round the lawns of the slope;
  * west: the parterre with the Fama fountain and the trellis arbours round Cupid with dolphins;
    east: the parterre with Cupid's fountain, the steps and the trellis pavilion;
- The Venus Grotto (~235 m north-east, inside ~300 m) as a simple exterior: its artificial rock hill with the
  rocky entrance. The Moorish Kiosk (~300 m east, its own Wikidata item Q1911517) is left out.
- Simplified: the figures and the stucco of the façades, the trellis arbours of the west parterre (solid hedges).
- The forest of the valley sides is left to Offlined ("surround": forest), the rest of the landscape park to the map.

Measurements (see meta.json for the sources):
- OpenStreetMap (© OpenStreetMap contributors, ODbL): way 843412150 (the palace, 24.9 × 30.1 m; its long axis at
  179.5°, so the entrance front faces 179.5°, south); the garden elements below (fountains, pools, flower beds,
  hedges with their heights, retaining walls, walls, the arbours tagged as roofs of plants, pergolas, the step
  flights with their step counts, the lime trees, the Königslinde, the Temple of Venus with its building:parts,
  the Music Pavilion, the vases) in model metres, and relation 21275822 (Venusgrotte).
- Heights measured on near-frontal photos (Wikimedia Commons) scaled by the OSM width of the south front (21.3 m):
  ground floor to ~4.0 m, main cornice ~8.4–8.6 m, balustrade ~9.4 m, attic ~10.6 m, the sculpture group ~13 m,
  the top of the Atlas globe ~16.3 m; the bell roofs ~13–14.3 m, the chimneys ~15 m.
- Levels: the steps of the garden counted in OSM (×0.14–0.165 m a step): forecourt 0, Water Parterre −2.8,
  north and side parterres +1.7, the Terrace Gardens up to the Temple of Venus at +11.8 m; the cascade, the upper
  basin and the Music Pavilion follow the terrain (Terrain Tiles / EU-DEM via tools/terrain.py, read from
  models/Q162052/terrain.json), as do the lawns between the arbours and the Venus Grotto.

Axes (docs/MODEL_SPEC.md): +Y up, the entrance front faces +Z (heading 179.5°, south), +X to the east; origin on
the ground at the centroid of the OSM outline of the palace; y = 0 is the forecourt in front of the south front
(ground_at [0, 20]).

    python model_sources/Q162052_schloss_linderhof.py   -> models/Q162052/model.glb
"""
from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, quad, extrude, offset, crumple, noise3, cap  # noqa: E402
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, deck, limb, op, save  # noqa: E402

QID = "Q162052"
HEADING = 179.5
rng = np.random.default_rng(1874)

STUCCO = np.array((0.91, 0.88, 0.81))
STUCCO_D = (0.85, 0.82, 0.75)
STONE = np.array((0.80, 0.78, 0.72))
MARBLE = (0.92, 0.91, 0.88)
ROOF = (0.21, 0.23, 0.26)
ROOF_L = (0.27, 0.29, 0.32)
GILT = (0.86, 0.67, 0.25)
GLASS = (0.15, 0.17, 0.20)
NICHE = (0.78, 0.75, 0.68)
GRAVEL = (0.84, 0.82, 0.76)
GRASS = np.array((0.38, 0.55, 0.23))
LAWN = (0.36, 0.56, 0.22)
HEDGE = (0.19, 0.34, 0.14)
TRELLIS = (0.20, 0.37, 0.25)
WATER = (0.28, 0.43, 0.46)
FALL = (0.66, 0.77, 0.80)            # water running down the cascade
FLOWER_R = (0.76, 0.22, 0.25)
FLOWER_P = (0.56, 0.38, 0.72)
FLOWER_B = (0.30, 0.40, 0.78)
ROCK = (0.50, 0.48, 0.44)
BRONZE = (0.40, 0.40, 0.37)
DARK = (0.10, 0.10, 0.10)
FOUND = -4.0

# Levels (m, relative to the forecourt) — from the step counts in OSM
L_N = 1.7          # north, west and east parterres (11 steps up from the forecourt)
L_P = -2.8         # Water Parterre (17 steps down)
L_A1 = -1.82       # landing of the Königslinde (7 steps up)
L_A2 = -0.56       # landing of the Naiad fountain (9 steps)
L_T1 = 2.10        # first terrace (19 steps)
L_T2A = 5.18       # front of the oval terrace (22 steps)
L_T2B = 6.44       # the oval terrace with its parterres (9 steps)
L_L3 = 9.80        # landing under the temple (24 steps)
L_TOP = 11.76      # the hill of the Temple of Venus (14 steps)
L_E1 = 3.2         # trellis pavilion of the east parterre (24 low steps)
L_E2 = 4.0         # round end of the east axis (13 low steps)
CASC_Z0, CASC_Y0 = -41.5, 6.2      # foot of the cascade (top of the Neptune wall)
CASC_Z1, CASC_Y1 = -121.5, 23.2    # top of the cascade (foot of the arch)
L_POOL = 27.6      # upper basin
L_MUSIK = 32.0     # Music Pavilion


# ── Helpers ──────────────────────────────────────────────────────────────────
def tint(c, k=0.025):
    return tuple(np.clip(np.asarray(c, float) * (1 + rng.normal(0, k)), 0, 1))


def stucco(k=1.0):
    return tuple(np.clip(STUCCO * k * (1 + rng.normal(0, 0.012)), 0, 1))


def stone(k=1.0):
    return tuple(np.clip(STONE * k * (1 + rng.normal(0, 0.02)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1)); z0, z1 = sorted((z0, z1))
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ngon(cx, cz, r, n=20, a0=0.0):
    return [(cx + r * math.cos(a0 + a), cz + r * math.sin(a0 + a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def inside_v(X, Z, P):
    """Point-in-polygon for arrays X, Z."""
    P = np.asarray(P, float)
    res = np.zeros(np.shape(X), bool)
    n = len(P)
    for i in range(n):
        x0, z0 = P[i]; x1, z1 = P[(i + 1) % n]
        cond = (z0 > Z) != (z1 > Z)
        xi = x0 + (Z - z0) * (x1 - x0) / ((z1 - z0) if z1 != z0 else 1e-12)
        res ^= cond & (X < xi)
    return res


def inside(x, z, P):
    return bool(inside_v(np.array([x]), np.array([z]), P)[0])


def clip_half(P, z_cut, keep_below):
    """Clip a polygon by the line z = z_cut, keeping z <= z_cut (keep_below) or z >= z_cut."""
    out = []
    n = len(P)
    def ok(p):
        return p[1] <= z_cut if keep_below else p[1] >= z_cut
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        if ok(a):
            out.append(a)
        if ok(a) != ok(b):
            t = (z_cut - a[1]) / (b[1] - a[1])
            out.append((a[0] + t * (b[0] - a[0]), z_cut))
    return out


def resample(pts, step):
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    n = max(2, int(math.ceil(d[-1] / step)) + 1)
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])], 1)


def seg_dist(X, Z, polys):
    """Distance from points to a set of polylines."""
    best = np.full(np.shape(X), 1e9)
    for pl in polys:
        pl = np.asarray(pl, float)
        for (ax, az), (bx, bz) in zip(pl[:-1], pl[1:]):
            dx, dz = bx - ax, bz - az
            L2 = dx * dx + dz * dz or 1e-9
            t = np.clip(((X - ax) * dx + (Z - az) * dz) / L2, 0, 1)
            best = np.minimum(best, np.hypot(X - ax - t * dx, Z - az - t * dz))
    return best


def sweep(pts, prof, gfn, c, closed=False, caps=True):
    """A body swept along a polyline [(x, z)] on the ground: prof = [(lateral u, height v above the ground)]
    (a hedge, an arbour, a wall, a balustrade); gfn(x, z) gives the ground under each station."""
    P = np.asarray(pts, float)
    n = len(P)
    V, F = [], []
    m = len(prof)
    for i in range(n):
        if closed:
            t = P[(i + 1) % n] - P[i - 1]
        else:
            t = P[min(i + 1, n - 1)] - P[max(i - 1, 0)]
        t = t / (np.linalg.norm(t) or 1)
        nn = np.array([t[1], -t[0]])
        g = gfn(P[i][0], P[i][1])
        for u, v in prof:
            V.append((P[i][0] + nn[0] * u, g + v, P[i][1] + nn[1] * u))
    rng_i = range(n) if closed else range(n - 1)
    for i in rng_i:
        i2 = (i + 1) % n
        for j in range(m - 1):
            a, b = i * m + j, i * m + j + 1
            c2, d = i2 * m + j, i2 * m + j + 1
            F += [(a, c2, d), (a, d, b)]
    if caps and not closed:
        for i, flip in ((0, True), (n - 1, False)):
            for j in range(1, m - 1):
                tri = (i * m, i * m + j, i * m + j + 1)
                F.append(tri[::-1] if flip else tri)
    return Mesh(V, F, c)


def flat(y):
    return lambda x, z: y


def pedestal_vase(x, y, z, s=1.0):
    return [B(x - 0.35 * s, x + 0.35 * s, y, y + 0.9 * s, z - 0.35 * s, z + 0.35 * s, stone(1.06))] + vase(x, y + 0.9 * s, z, s)


# ── Terrain (models/Q162052/terrain.json, made by tools/terrain.py) ──────────
_T = None


def dem_rel(x, z):
    """Terrain height relative to the forecourt (ground_at [0, 20]) at model x, z (arrays)."""
    global _T
    if _T is None:
        p = ROOT / "models" / QID / "terrain.json"
        if not p.exists():
            _T = False
        else:
            t = json.loads(p.read_text("utf-8"))
            n = t["n"]
            q = np.frombuffer(base64.b64decode(t["h"]), "<i2").reshape(n, n).astype(np.float64)
            h = np.where(q == -32768, np.nan, t["off"] + q / 10)
            _T = (t, h)
    X, Z = np.asarray(x, float), np.asarray(z, float)
    if _T is False:
        return 1.7 + 0.2 * np.maximum(0, -Z - 15)
    t, h = _T
    n = t["n"]
    H = math.radians(HEADING); HX = math.radians(HEADING - 90)

    def at(X, Z):
        e = X * math.sin(HX) + Z * math.sin(H); nn = X * math.cos(HX) + Z * math.cos(H)
        fi = (e - t["x0"]) / t["c"]; fj = (t["y0"] - nn) / t["c"]
        i0 = np.clip(np.floor(fi).astype(int), 0, n - 2); j0 = np.clip(np.floor(fj).astype(int), 0, n - 2)
        tx = np.clip(fi - i0, 0, 1); tz = np.clip(fj - j0, 0, 1)
        return (h[j0, i0] * (1 - tx) * (1 - tz) + h[j0, i0 + 1] * tx * (1 - tz)
                + h[j0 + 1, i0] * (1 - tx) * tz + h[j0 + 1, i0 + 1] * tx * tz)
    return at(X, Z) - at(np.array(0.0), np.array(20.0))


# ── The palace ───────────────────────────────────────────────────────────────
# OSM way 843412150, made symmetric (the two halves differ by < 0.3 m): the main block ±10.65 × −11.4…13.3, the
# south avant-corps ±4.7 to 14.75, the side avant-corps ±12.47 (z −5.95…0.25, chamfered back to the wall), the
# bedroom wing ±5.7 to −15.3 on the north.
PLAN = [(-4.7, 14.75), (4.7, 14.75), (4.7, 13.3), (10.65, 13.3), (10.65, 3.3), (11.7, 0.25), (12.47, 0.25),
        (12.47, -5.95), (11.7, -5.95), (10.6, -9.0), (10.6, -11.4), (5.7, -11.4), (5.7, -15.3), (-5.7, -15.3),
        (-5.7, -11.4), (-10.6, -11.4), (-10.6, -9.0), (-11.7, -5.95), (-12.47, -5.95), (-12.47, 0.25), (-11.7, 0.25),
        (-10.65, 3.3), (-10.65, 13.3), (-4.7, 13.3)]
GF = 0.3            # floor of the palace above the forecourt
SC = 4.0            # string course between the storeys
COR0, COR = 8.2, 8.6
BAL = 9.45


def window(u, y0, y1, w, face, axis="z", arched=False, c=(0.80, 0.81, 0.81), frame=True):
    """A window on a façade plane: face = the plane coordinate (z or x) and its outward sign in axis."""
    pos, sgn = face
    n = ("+z" if sgn > 0 else "-z") if axis == "z" else ("+x" if sgn > 0 else "-x")
    h = y1 - y0
    out = []

    def Q(cu, cy, ww, hh, col, eps):
        return quad(cu, cy, pos, ww, hh, n, col, eps=eps) if axis == "z" else quad(pos, cy, cu, ww, hh, n, col, eps=eps)

    def BX(a0, a1, b0, b1, d0, d1, col):
        o0, o1 = sorted((pos + d0 * sgn, pos + d1 * sgn))
        return B(a0, a1, b0, b1, o0, o1, col) if axis == "z" else B(o0, o1, b0, b1, a0, a1, col)
    out.append(Q(u, (y0 + y1) / 2, w, h, c, 0.03))
    if arched:
        r = w / 2
        seg = 8
        V = [(u, y1, 0)] + [(u + r * math.cos(a), y1 + r * math.sin(a), 0) for a in np.linspace(0, math.pi, seg + 1)]
        V = np.array(V)
        if axis == "z":
            V = np.stack([V[:, 0], V[:, 1], np.full(len(V), pos + 0.03 * sgn)], 1)
        else:
            V = np.stack([np.full(len(V), pos + 0.03 * sgn), V[:, 1], V[:, 0]], 1)
        F = [(0, i + 1, i + 2) for i in range(seg)]
        m = Mesh(V, F, c)
        out.append(m)
        out.append(BX(u - r - 0.15, u + r + 0.15, y1 + r, y1 + r + 0.25, 0, 0.1, stucco(1.03)))
    if frame:
        top = y1 + (w / 2 if arched else 0)
        out.append(BX(u - w / 2 - 0.14, u - w / 2, y0, top, 0, 0.08, stucco(1.03)))
        out.append(BX(u + w / 2, u + w / 2 + 0.14, y0, top, 0, 0.08, stucco(1.03)))
        out.append(BX(u - w / 2 - 0.22, u + w / 2 + 0.22, y0 - 0.16, y0, 0, 0.14, stucco(1.04)))
        if not arched:
            out.append(BX(u - w / 2 - 0.25, u + w / 2 + 0.25, y1, y1 + 0.3, 0, 0.12, stucco(1.04)))
    return out


# ── OpenStreetMap elements in model metres (© OpenStreetMap contributors, ODbL) ──
D = {
    "POOL": [(-8.1, 43.5), (-1.3, 43.5), (-1.2, 44.0), (-0.7, 44.6), (0.1, 45.0), (0.6, 45.1), (1.2, 45.0), (1.8, 44.7), (2.4, 44.0), (2.5, 43.5), (9.6, 43.6), (9.7, 68.8), (8.4, 69.5), (7.4, 70.8), (7.0, 72.5), (5.4, 72.5), (5.5, 75.1), (4.6, 77.1), (3.0, 78.3), (0.8, 78.8), (-1.5, 78.4), (-3.2, 77.1), (-4.2, 75.2), (-4.2, 72.6), (-5.7, 72.6), (-6.1, 70.8), (-7.0, 69.5), (-8.3, 68.7), (-8.1, 43.5)],
    "NEPTUNE": [(-3.6, -34.0), (-3.6, -39.6), (-2.7, -40.6), (0.4, -40.6), (3.4, -40.6), (4.4, -39.6), (4.6, -34.1), (3.7, -33.9), (3.3, -33.2), (2.6, -33.2), (2.1, -32.6), (1.0, -32.0), (-0.2, -32.1), (-1.1, -32.6), (-1.6, -33.2), (-2.3, -33.1), (-2.7, -33.8), (-3.6, -34.0)],
    "TOPPOOL": [(6.8, -138.3), (8.6, -137.9), (10.0, -136.7), (10.8, -135.1), (10.8, -133.2), (9.9, -131.6), (8.5, -130.5), (6.7, -130.1), (6.6, -126.6), (-0.5, -126.7), (-7.7, -126.8), (-7.6, -130.3), (-9.4, -130.7), (-10.8, -131.9), (-11.6, -133.5), (-11.6, -135.3), (-10.8, -137.0), (-9.3, -138.1), (-7.5, -138.5), (-7.5, -141.7), (6.8, -141.5), (6.8, -138.3)],
    "AMOR_E": [(48.6, -3.0), (48.7, -3.8), (49.2, -4.5), (49.9, -5.1), (50.7, -5.3), (51.5, -5.3), (52.3, -5.0), (52.9, -4.4), (53.3, -3.7), (53.4, -2.9), (53.3, -2.0), (52.8, -1.3), (52.2, -0.8), (51.3, -0.5), (50.5, -0.6), (49.7, -0.9), (49.1, -1.4), (48.7, -2.2), (48.6, -3.0)],
    "FAMA": [(-30.9, -4.1), (-31.6, -3.7), (-31.8, -3.2), (-31.6, -2.6), (-30.9, -2.4), (-30.9, -1.7), (-30.0, -1.7), (-29.7, -1.1), (-29.2, -0.9), (-28.6, -1.2), (-28.4, -1.7), (-27.5, -1.7), (-27.5, -2.5), (-27.1, -2.7), (-26.9, -3.2), (-27.1, -3.7), (-27.6, -3.9), (-27.6, -4.8), (-28.4, -4.8), (-28.7, -5.4), (-29.2, -5.6), (-29.9, -5.3), (-30.1, -4.8), (-30.9, -4.8), (-30.9, -4.1)],
    "NAIAD": [(-1.4, 109.1), (-1.2, 108.4), (-0.7, 107.7), (0.5, 107.3), (1.7, 107.3), (2.9, 107.7), (3.5, 108.4), (3.6, 109.2), (3.5, 109.9), (3.1, 110.6), (1.7, 111.2), (0.6, 111.2), (-0.6, 110.7), (-1.2, 110.0), (-1.4, 109.1)],
    "FTN_E": [(16.3, 114.9), (15.8, 115.0), (15.5, 115.4), (15.5, 115.9), (15.8, 116.3), (16.3, 116.5), (16.3, 117.0), (19.6, 117.0), (19.5, 116.5), (20.1, 116.4), (20.4, 115.9), (20.4, 115.4), (20.0, 115.0), (19.5, 114.9), (19.5, 114.4), (16.3, 114.4), (16.3, 114.9)],
    "FTN_W": [(-14.5, 115.0), (-14.0, 115.1), (-13.7, 115.5), (-13.7, 116.1), (-14.0, 116.4), (-14.5, 116.6), (-14.5, 117.1), (-17.7, 117.2), (-17.7, 116.6), (-18.2, 116.4), (-18.5, 116.0), (-18.5, 115.6), (-18.1, 115.2), (-17.7, 115.0), (-17.7, 114.5), (-14.5, 114.5), (-14.5, 115.0)],
    "WATER_W": [(-57.7, -5.2), (-53.1, -5.1), (-53.1, -4.3), (-52.8, -4.3), (-52.3, -3.9), (-52.2, -3.4), (-52.4, -2.9), (-52.8, -2.6), (-53.2, -2.6), (-53.2, -2.0), (-57.8, -2.0), (-57.7, -5.2)],
    "PERG_W1": [(-48.4, 4.1), (-48.4, 4.8), (-46.7, 4.8), (-45.4, 4.8), (-45.4, 1.7), (-48.4, 1.7), (-48.4, 2.1), (-49.7, 2.1), (-50.9, 1.4), (-52.5, -0.2), (-53.2, -2.0), (-57.8, -2.0), (-57.8, 0.4), (-54.1, 0.5), (-53.6, 1.7), (-51.9, 3.4), (-49.9, 4.1), (-48.4, 4.1)],
    "PERG_W2": [(-48.3, -11.0), (-46.6, -11.0), (-45.2, -11.0), (-45.3, -7.7), (-48.3, -7.8), (-48.3, -8.3), (-49.7, -8.2), (-51.4, -7.4), (-52.5, -6.4), (-53.1, -5.1), (-57.7, -5.2), (-57.7, -7.7), (-54.0, -7.6), (-53.1, -8.8), (-51.6, -9.8), (-49.7, -10.3), (-48.3, -10.3), (-48.3, -11.0)],
    "PERG_N1": [(-10.8, -120.2), (-10.9, -118.1), (-10.9, -115.9), (-6.5, -115.9), (-6.5, -120.2), (-10.8, -120.2)],
    "PERG_N2": [(6.5, -120.1), (6.5, -115.9), (10.8, -115.9), (10.8, -118.0), (10.8, -120.1), (6.5, -120.1)],
    "ARC_W": [(-10.9, -115.9), (-10.9, -118.1), (-10.8, -120.2), (-22.0, -116.2), (-32.6, -110.9), (-42.6, -104.4), (-51.7, -96.9), (-60.0, -88.5), (-67.3, -79.1), (-73.4, -69.1), (-78.4, -58.4), (-82.2, -47.2), (-84.7, -35.7), (-85.9, -24.0), (-85.8, -12.2), (-84.3, -0.5), (-82.1, -0.8), (-79.9, -1.1), (-81.3, -12.2), (-81.5, -23.5), (-80.4, -34.6), (-78.1, -45.6), (-74.6, -56.3), (-69.9, -66.5), (-64.1, -76.1), (-57.2, -85.1), (-49.5, -93.2), (-40.8, -100.4), (-31.4, -106.7), (-21.4, -111.9), (-10.9, -115.9)],
    "ARC_E": [(100.4, -13.1), (98.8, -24.4), (96.2, -35.5), (92.6, -46.3), (88.0, -56.7), (82.4, -66.6), (75.9, -76.0), (68.6, -84.7), (66.6, -86.7), (60.5, -92.7), (51.6, -100.0), (42.1, -106.4), (32.1, -111.9), (21.6, -116.4), (10.8, -120.1), (10.8, -118.0), (10.8, -115.9), (21.1, -112.2), (31.0, -107.8), (40.6, -102.5), (49.5, -96.3), (57.9, -89.3), (65.5, -81.6), (72.4, -73.2), (78.5, -64.2), (83.7, -54.6), (88.0, -44.6), (91.3, -34.3), (93.7, -23.7), (95.0, -12.9), (97.7, -13.0), (100.4, -13.1)],
    "TUN_E": [(6.5, -115.9), (6.2, -46.9), (10.5, -46.9), (10.8, -115.9), (6.5, -115.9)],
    "TUN_W": [(-10.9, -115.9), (-11.1, -46.9), (-6.8, -46.9), (-6.5, -115.9), (-10.9, -115.9)],
    "MUSIK": [(-2.6, -171.4), (-1.9, -171.4), (-1.5, -171.4), (-0.7, -171.4), (-0.0, -171.4), (0.4, -171.4), (1.3, -171.4), (1.6, -171.0), (4.0, -168.6), (4.0, -167.7), (4.0, -167.3), (4.0, -166.7), (4.0, -166.2), (3.9, -165.7), (3.9, -164.9), (3.9, -164.8), (1.5, -162.4), (1.2, -162.1), (0.2, -162.1), (-0.1, -162.1), (-1.3, -162.1), (-1.7, -162.1), (-2.7, -162.1), (-3.1, -162.6), (-5.4, -164.9), (-5.4, -165.6), (-5.4, -166.0), (-5.4, -166.8), (-5.4, -167.4), (-5.4, -167.9), (-5.4, -168.7), (-4.1, -170.0), (-3.0, -171.0), (-2.6, -171.4)],
    "VENUS": [(-1.8, 182.9), (-0.7, 183.8), (0.5, 184.4), (0.7, 184.4), (1.9, 184.4), (2.4, 184.3), (3.2, 184.1), (4.4, 183.2), (5.3, 182.0), (5.6, 181.2), (5.7, 180.4), (5.6, 179.6), (5.4, 178.8), (5.1, 178.1), (4.7, 177.6), (4.6, 177.5), (3.7, 176.7), (2.6, 176.2), (1.8, 176.1), (1.0, 176.1), (-0.3, 176.4), (-1.3, 177.1), (-2.2, 178.2), (-2.7, 179.4), (-2.7, 180.7), (-2.4, 181.9), (-1.8, 182.9)],
    "HEDGE_W1": [(-46.7, 4.5), (-46.7, 4.8), (-46.7, 6.8), (-42.0, 6.8), (-42.0, 4.5), (-31.8, 4.5), (-31.8, 6.9), (-26.9, 6.9), (-26.9, 4.6), (-21.5, 4.6), (-21.5, 5.9), (-21.5, 12.7), (-22.5, 12.6), (-22.5, 15.0), (-21.6, 15.0), (-21.6, 21.3)],
    "HEDGE_W2": [(-46.6, -10.4), (-46.6, -11.0), (-46.6, -12.7), (-41.9, -12.7), (-42.0, -10.4), (-31.8, -10.4), (-31.7, -12.7), (-26.8, -12.6), (-26.8, -10.4), (-21.9, -10.4), (-21.9, -12.8), (-20.9, -12.8)],
    "HEDGE_E1": [(59.5, 3.1), (59.5, 0.6), (56.0, 0.5), (53.4, 2.4), (53.4, 5.4), (35.9, 5.5), (36.0, 6.4), (30.5, 6.5), (30.5, 5.5), (22.1, 5.5), (22.1, 5.8), (22.1, 12.5), (23.1, 12.5), (23.1, 14.8), (22.1, 14.8), (22.2, 21.4), (23.5, 21.4)],
    "HEDGE_E2": [(16.5, -12.3), (16.5, -10.7), (30.5, -10.7), (30.5, -11.6), (35.9, -11.7), (35.9, -10.7), (53.4, -10.8), (53.4, -7.9), (56.1, -5.7), (59.5, -5.7), (59.5, -8.0)],
    "HEDGE_S_W": [(-21.6, 73.5), (-21.5, 57.5), (-21.3, 28.3)],
    "HEDGE_S_E": [(26.4, 71.2), (23.3, 71.2), (23.4, 27.5)],
    "HEDGE_N_E": [(12.0, -19.5), (12.0, -24.5), (11.3, -27.1), (10.2, -29.1), (8.6, -30.7), (6.7, -32.4), (6.2, -33.8)],
    "HEDGE_N_W": [(-5.2, -34.0), (-5.7, -32.4), (-7.4, -30.8), (-9.1, -28.8), (-10.3, -26.7), (-11.0, -24.4), (-11.0, -19.5)],
    "HEDGE_NE2": [(12.0, -19.5), (18.5, -19.5), (21.6, -19.5), (21.6, -13.8)],
    "HEDGE_NW2": [(-11.0, -19.5), (-17.4, -19.6), (-20.9, -19.6), (-20.9, -12.8), (-17.5, -12.8), (-17.5, -15.8)],
    "FB_N_W": [(-10.3, -15.0), (-14.0, -15.0), (-14.9, -15.3), (-15.5, -15.8), (-15.8, -16.8), (-15.6, -17.6), (-15.0, -18.3), (-14.0, -18.6), (-10.4, -18.6), (-9.4, -18.4), (-8.7, -17.7), (-8.4, -16.8), (-8.7, -15.8), (-9.4, -15.2), (-10.3, -15.0)],
    "FB_N_E": [(14.8, -15.0), (11.2, -15.0), (10.3, -15.2), (9.7, -15.8), (9.4, -16.8), (9.6, -17.6), (10.2, -18.3), (11.2, -18.5), (14.8, -18.5), (15.7, -18.4), (16.5, -17.7), (16.8, -16.8), (16.5, -15.8), (15.8, -15.1), (14.8, -15.0)],
    "FB_E_ROUND": [(101.4, -8.0), (99.6, -8.7), (97.7, -8.8), (95.8, -8.3), (94.2, -7.3), (93.1, -5.7), (92.5, -3.9), (92.6, -2.0), (93.2, -0.2), (94.5, 1.2), (96.1, 2.2), (98.0, 2.7), (99.9, 2.5), (101.6, 1.7), (103.0, 0.3), (103.8, -1.3), (104.1, -3.2), (103.8, -5.1), (102.8, -6.8), (101.4, -8.0)],
    "FB_E": [(19.3, -2.6), (18.4, -2.2), (17.9, -1.4), (17.7, -0.6), (17.8, 0.3), (18.3, 1.2), (19.3, 1.8), (20.2, 2.0), (20.2, 2.8), (47.1, 2.8), (47.1, 0.7), (46.2, -0.2), (45.7, -0.9), (45.3, -2.0), (43.5, -2.0), (42.7, -2.7), (42.7, -3.2), (43.5, -3.9), (45.3, -4.0), (45.6, -5.0), (46.2, -6.1), (47.1, -6.9), (47.1, -8.9), (20.2, -9.0), (20.2, -7.9), (19.2, -7.8), (18.4, -7.2), (17.8, -6.3), (17.7, -5.3), (18.0, -4.5), (18.5, -3.8), (19.3, -3.4), (19.3, -2.6)],
    "FB_W1": [(-28.4, 1.2), (-28.4, 2.3), (-16.9, 2.4), (-16.9, -2.4), (-24.6, -2.5), (-24.9, -1.4), (-25.5, -0.4), (-26.3, 0.4), (-27.3, 0.9), (-28.4, 1.2)],
    "FB_W2": [(-29.8, -7.7), (-29.8, -9.1), (-43.2, -9.2), (-43.2, -4.1), (-33.5, -4.0), (-33.2, -5.1), (-32.6, -6.0), (-31.8, -6.8), (-30.9, -7.4), (-29.8, -7.7)],
    "FB_W3": [(-16.8, -3.8), (-24.6, -3.9), (-24.9, -5.0), (-25.4, -6.0), (-26.2, -6.8), (-27.2, -7.4), (-28.3, -7.7), (-28.3, -9.0), (-16.8, -8.9), (-16.8, -3.8)],
    "FB_W4": [(-43.2, -2.7), (-33.6, -2.6), (-33.3, -1.5), (-32.7, -0.5), (-31.9, 0.3), (-30.9, 0.9), (-29.9, 1.2), (-29.9, 2.3), (-43.3, 2.1), (-43.2, -2.7)],
    "FB_W_END": [(-48.4, 1.7), (-50.7, -0.6), (-50.7, -5.9), (-48.3, -7.8), (-48.3, -8.3), (-49.7, -8.2), (-51.4, -7.4), (-52.5, -6.4), (-53.1, -5.1), (-53.1, -4.3), (-52.8, -4.3), (-52.3, -3.9), (-52.2, -3.4), (-52.4, -2.9), (-52.8, -2.6), (-53.2, -2.6), (-53.2, -2.0), (-52.5, -0.2), (-50.9, 1.4), (-49.7, 2.1), (-48.4, 2.1), (-48.4, 1.7)],
    "FB_P_E": [(11.9, 56.4), (11.9, 41.4), (3.7, 41.4), (3.7, 42.5), (10.8, 42.5), (10.7, 56.4), (11.9, 56.4)],
    "FB_P": [(-9.3, 58.3), (-9.3, 69.6), (-7.9, 70.0), (-7.2, 70.9), (-6.7, 72.1), (-6.6, 73.5), (-5.4, 73.5), (-5.3, 75.0), (-4.9, 76.4), (-4.1, 77.7), (-3.0, 78.8), (-1.6, 79.5), (-0.2, 79.9), (1.4, 79.9), (2.8, 79.6), (4.2, 78.8), (5.3, 77.8), (6.1, 76.6), (6.6, 75.1), (6.7, 73.6), (7.7, 73.6), (7.8, 72.0), (8.4, 70.8), (9.4, 69.9), (10.7, 69.4), (10.7, 58.3), (11.9, 58.3), (11.9, 70.7), (10.7, 70.7), (9.7, 71.0), (8.9, 72.4), (8.9, 74.8), (7.6, 74.8), (7.2, 76.7), (6.3, 78.4), (5.0, 79.7), (3.4, 80.7), (1.5, 81.2), (-0.4, 81.2), (-2.3, 80.7), (-3.9, 79.7), (-5.2, 78.3), (-6.1, 76.6), (-6.4, 74.7), (-7.5, 74.7), (-7.6, 72.5), (-8.2, 71.1), (-9.3, 70.6), (-10.4, 70.6), (-10.4, 58.3), (-9.3, 58.3)],
    "FB_P_W": [(-9.2, 56.4), (-10.4, 56.3), (-10.3, 41.3), (-2.4, 41.3), (-2.4, 42.5), (-9.2, 42.5), (-9.2, 56.4)],
    "FB_T2_E": [(17.3, 142.8), (18.0, 142.8), (18.0, 143.4), (18.1, 143.3), (18.6, 143.1), (19.2, 143.1), (19.7, 143.2), (20.2, 143.5), (20.6, 143.9), (20.8, 144.4), (20.9, 144.9), (20.9, 145.4), (20.7, 146.0), (20.3, 146.4), (19.9, 146.7), (19.4, 146.9), (18.8, 146.9), (18.3, 146.8), (18.0, 146.7), (18.0, 147.2), (17.3, 147.2), (17.3, 147.9), (5.6, 148.0), (5.6, 147.1), (4.4, 147.2), (4.4, 143.3), (5.5, 143.3), (5.5, 142.3), (17.3, 142.1), (17.3, 142.8)],
    "FB_T2_W": [(-3.7, 147.2), (-3.7, 148.0), (-15.4, 148.1), (-15.4, 147.4), (-16.1, 147.4), (-16.1, 146.7), (-16.3, 146.9), (-16.8, 147.0), (-17.3, 147.1), (-17.9, 146.9), (-18.4, 146.7), (-18.7, 146.3), (-19.0, 145.8), (-19.1, 145.3), (-19.1, 144.7), (-18.9, 144.2), (-18.5, 143.8), (-18.1, 143.5), (-17.6, 143.3), (-17.0, 143.2), (-16.5, 143.4), (-16.1, 143.5), (-16.2, 143.1), (-15.5, 143.1), (-15.5, 142.5), (-3.8, 142.4), (-3.8, 143.4), (-2.6, 143.4), (-2.5, 147.2), (-3.7, 147.2)],
    "RW_FRONT_E": [(3.1, 32.8), (3.1, 30.5), (4.8, 30.5), (4.8, 27.8), (14.4, 27.7), (14.5, 34.6)],
    "RW_FRONT_W": [(-13.3, 35.0), (-13.4, 28.1), (-4.0, 28.0), (-3.9, 30.6), (-2.2, 30.6), (-2.2, 32.8)],
    "RW_S": [(14.0, 76.5), (12.4, 79.4), (10.2, 81.8), (7.2, 83.8), (2.8, 85.2), (-0.9, 85.2), (-4.9, 84.1), (-8.2, 82.1), (-10.4, 79.8), (-12.0, 77.2)],
    "RW_NAIAD": [(15.6, 109.1), (4.3, 109.1), (4.0, 110.2), (3.3, 111.1), (1.7, 111.9), (0.4, 111.9), (-1.1, 111.2), (-1.7, 110.4), (-2.0, 109.1), (-13.2, 109.1)],
    "RW_T2_W": [(-0.9, 143.3), (-0.9, 141.5), (-1.8, 141.5), (-1.8, 140.3), (-16.7, 140.3), (-16.7, 141.2), (-18.4, 141.3), (-20.0, 142.2), (-21.0, 143.5), (-21.3, 145.2), (-20.9, 147.1), (-19.9, 148.3), (-18.5, 149.0), (-16.6, 149.2)],
    "RW_T2_E": [(18.8, 149.2), (20.3, 149.0), (21.8, 148.2), (22.8, 146.9), (23.2, 145.1), (22.8, 143.5), (21.8, 142.3), (20.2, 141.4), (18.7, 141.3), (18.7, 140.2), (3.4, 140.3), (3.4, 141.5), (2.6, 141.5), (2.6, 143.3)],
    "RW_TOP_W": [(-1.9, 156.4), (-0.8, 156.4), (-0.8, 163.5), (-10.8, 163.4), (-10.9, 189.9)],
    "RW_TOP_E": [(12.5, 179.0), (12.5, 163.6), (2.8, 163.5), (2.8, 156.4), (3.9, 156.4)],
    "RW_TOP_X": [(8.5, 167.2), (-7.0, 167.1)],
    "RW_137": [(15.4, 136.9), (-12.7, 137.1)],
    "RW_1": [(-21.3, 28.3), (-18.6, 28.2), (-18.5, 34.8)],
    "RW_2": [(19.9, 34.5), (19.8, 27.6), (23.4, 27.5)],
    "RW_3": [(8.3, 36.6), (7.1, 34.4), (4.8, 32.8), (3.1, 32.8)],
    "RW_4": [(-2.2, 32.8), (-3.8, 33.0), (-5.9, 34.8), (-7.0, 36.9)],
    "WALL_1": [(3.9, 156.4), (13.9, 156.3), (17.1, 155.8), (20.4, 154.0), (23.4, 151.7), (25.7, 148.8), (27.2, 145.3), (27.7, 141.6), (27.3, 137.9), (25.8, 134.4), (23.6, 131.4), (20.6, 129.1), (17.1, 127.6), (14.6, 127.0), (4.1, 127.0), (4.0, 125.8), (5.1, 125.0), (5.5, 123.8), (6.9, 123.7), (6.8, 122.7), (7.5, 122.2), (29.3, 122.3), (29.3, 120.9)],
    "WALL_2": [(-27.1, 121.0), (-27.1, 122.6), (-5.7, 122.4), (-4.5, 122.9), (-4.4, 123.8), (-3.4, 123.8), (-3.0, 125.0), (-2.1, 125.7), (-2.1, 127.0), (-12.8, 127.0), (-16.6, 127.5), (-20.1, 128.9), (-23.1, 131.2), (-25.4, 134.1), (-26.9, 137.6), (-27.4, 141.3), (-27.0, 145.0), (-25.5, 148.5), (-23.3, 151.5), (-20.3, 154.0), (-16.9, 155.6), (-13.2, 156.3), (-1.9, 156.4)],
    "WALL_3": [(29.3, 120.9), (31.5, 120.3), (33.3, 118.8), (34.3, 116.7), (34.2, 114.4), (33.1, 112.3), (31.3, 110.9), (29.0, 110.5)],
    "WALL_4": [(-26.8, 110.9), (-29.2, 111.3), (-31.0, 112.7), (-32.0, 114.7), (-32.0, 117.0), (-31.0, 119.0), (-29.3, 120.4), (-27.1, 121.0)],
    "WALL_5": [(4.6, 104.9), (20.1, 104.9), (20.1, 109.1), (28.9, 109.1), (29.0, 110.5)],
    "WALL_6": [(-26.8, 110.9), (-26.9, 109.1), (-19.0, 109.1), (-19.0, 104.9), (-2.8, 104.9)],
    "WALL_T2_E": [(2.5, 150.1), (18.8, 150.1), (18.8, 149.2)],
    "WALL_T2_W": [(-16.6, 149.2), (-16.6, 150.2), (-0.9, 150.2)],
}
GROTTO = [(56.8, -246.4), (73.4, -256.2), (94.2, -248.7), (100.2, -225.6), (95.9, -215.1), (92.1, -207.2), (80.2, -203.9), (69.8, -205.8), (44.9, -210.8), (41.2, -216.1), (40.0, -222.4), (42.1, -236.5)]  # relation 21275822
TREES_OSM = [(-237.9, 68.1), (-10.0, 97.9), (-35.9, 106.8), (-12.7, 40.6), (-18.7, 40.6), (-18.7, 45.6), (-12.7, 45.7), (-12.7, 50.7), (-18.7, 50.6), (-18.7, 55.6), (-12.7, 55.7), (-12.7, 60.7), (-18.7, 60.6), (-18.7, 65.6), (-12.7, 65.7), (-12.7, 70.7), (-18.7, 70.6), (19.9, 71.1), (19.9, 66.1), (19.9, 61.1), (19.9, 56.0), (19.9, 51.0), (19.9, 46.0), (19.9, 41.0), (14.0, 40.9), (14.0, 45.9), (14.0, 50.9), (14.0, 56.0), (14.0, 61.0), (14.0, 66.0), (14.0, 71.0)]
PATHS = [
    [(-53, 29), (-49, 33), (-42, 36), (-38, 42), (-38, 58), (-36, 58)],
    [(-16, 23), (-16, 28)],
    [(-44, 27), (-84, 5)],
    [(129, -222), (121, -220), (111, -212), (109, -206), (103, -191), (103, -190), (90, -166), (88, -162), (87, -160), (70, -140), (63, -127), (63, -115), (65, -93), (67, -87), (67, -83)],
    [(6, -17), (16, -10), (16, 4), (17, 6)],
    [(9, -118), (11, -118), (21, -114), (32, -110), (41, -104), (51, -98), (59, -91), (67, -83), (74, -74), (80, -65), (86, -56), (90, -45), (94, -35), (96, -24), (98, -13)],
    [(-9, -118), (-11, -118), (-22, -114), (-32, -109), (-41, -102), (-51, -95), (-58, -87), (-66, -78), (-72, -68), (-77, -57), (-80, -47), (-83, -35), (-84, -24), (-84, -12), (-82, -1), (-84, 5)],
    [(-9, -124), (-15, -130), (-18, -134), (-19, -137), (-19, -142), (-18, -146), (-16, -149), (-13, -151), (-10, -153), (0, -155), (11, -154), (14, -152), (17, -150), (19, -146), (20, -142), (20, -139), (19, -135), (14, -130), (9, -124)],
    [(6, -202), (2, -186), (-1, -172)],
    [(65, 197), (54, 157)],
    [(120, 93), (106, 104), (95, 116), (82, 130), (54, 157), (48, 162), (32, 173), (20, 178), (11, 180)],
    [(-16, 39), (-5, 39), (6, 39), (17, 39)],
    [(97, -212), (96, -214), (93, -218), (81, -229), (64, -227), (45, -210)],
    [(45, -210), (39, -204)],
    [(1, 144), (-2, 144), (-4, 142), (-15, 142), (-17, 142), (-18, 143), (-19, 143), (-20, 144), (-20, 145), (-20, 146), (-19, 147), (-18, 148), (-17, 148), (-15, 149), (1, 149), (17, 149), (19, 148), (20, 148), (21, 147), (22, 145), (22, 144), (21, 143), (20, 143), (19, 142), (17, 141), (5, 141), (4, 144), (1, 144)],
    [(-9, 169), (-10, 170), (-10, 189), (-9, 191), (-8, 191), (10, 191), (11, 190), (11, 189), (11, 180), (11, 170), (11, 169), (10, 169), (-8, 168), (-9, 169)],
    [(-16, -10), (-29, -10), (-44, -10), (-44, -3), (-45, 3), (-29, 3), (-16, 4)],
    [(69, -3), (70, -3), (70, -6), (77, -6), (77, -3)],
    [(-5, -167), (-9, -167), (-11, -167), (-12, -166), (-13, -164), (-13, -162), (-12, -160), (-11, -159), (-9, -158), (0, -155), (9, -158), (11, -159), (12, -160), (13, -162), (13, -164), (11, -166), (9, -167), (4, -167)],
    [(-88, 51), (-111, 84), (-111, -180), (-86, -179), (-74, -180), (-59, -182), (-38, -190), (-20, -196), (-6, -200), (6, -202), (8, -202), (39, -204)],
    [(-119, 140), (-115, 133), (-106, 124), (-99, 118), (-91, 111), (-83, 106), (-60, 93), (-45, 85), (-28, 78), (-16, 74)],
    [(-16, 111), (-4, 111), (-2, 113), (1, 113), (4, 113), (7, 111), (18, 111), (26, 111), (28, 112), (29, 113), (30, 114), (30, 117), (29, 118), (28, 119), (27, 120), (25, 120), (1, 120), (-24, 120), (-26, 120), (-27, 119), (-28, 118), (-28, 116), (-28, 114), (-28, 113), (-26, 112), (-24, 111), (-16, 111)],
    [(16, 107), (18, 107), (18, 111)],
    [(5, 107), (1, 105), (-3, 107)],
    [(77, 58), (73, 64), (65, 68), (55, 71), (42, 73), (27, 73)],
    [(-16, 23), (-16, 10)],
    [(-88, 51), (-76, 40), (-63, 33), (-53, 29), (-44, 27), (-33, 25), (-23, 24)],
    [(28, 26), (30, 23), (33, 21), (38, 21), (54, 23), (61, 26), (61, 29), (70, 29), (71, 28), (72, 26), (80, 25), (89, 24), (100, 24), (98, 4)],
    [(-13, 107), (-16, 107), (-16, 111)],
    [(91, -6), (93, -8), (95, -10), (98, -10), (100, -10), (102, -9), (104, -8), (105, -6), (106, -4), (105, -1), (104, 1), (103, 3), (100, 4), (98, 4), (96, 4), (94, 3), (92, 1), (91, -1), (91, -3), (91, -6)],
    [(-16, 74), (-15, 76), (-14, 79), (-12, 81), (-9, 84), (-6, 86), (-3, 87), (1, 88), (4, 87), (9, 86), (12, 83), (15, 80), (16, 78), (18, 73), (23, 73)],
    [(18, 73), (17, 39), (17, 34)],
    [(105, 66), (77, 58)],
    [(77, 58), (64, 51), (40, 31), (30, 26), (28, 26), (21, 23), (17, 23)],
    [(-5, -17), (6, -17)],
    [(1, 144), (1, 149)],
    [(5, 139), (1, 139), (-2, 139)],
    [(-3, 136), (1, 136), (5, 136)],
    [(18, 135), (18, 139)],
    [(-15, 136), (-15, 139)],
    [(1, 120), (1, 113)],
    [(1, 100), (1, 94)],
    [(-12, 94), (1, 94), (16, 94), (18, 96), (18, 98), (16, 100), (1, 100), (-12, 100), (-15, 98), (-15, 96), (-12, 94)],
    [(-16, -10), (-5, -17), (-5, -26), (-4, -28), (-2, -29), (0, -30), (3, -29), (5, -28), (6, -26), (6, -17)],
    [(-26, -3), (-26, -5), (-27, -6), (-28, -7), (-29, -7), (-30, -7), (-31, -6), (-32, -5), (-33, -4), (-33, -3), (-33, -2), (-32, -1), (-31, 0), (-30, 0), (-29, 0), (-28, 0), (-27, 0), (-26, -1), (-26, -2), (-26, -3)],
    [(-29, 0), (-29, 3)],
    [(17, 10), (17, 23)],
    [(-29, -7), (-29, -10)],
    [(50, -7), (50, -7), (49, -6), (48, -6), (47, -5), (47, -4), (47, -3), (47, -2), (47, -1), (48, 0), (49, 0), (50, 1), (51, 1), (52, 1), (53, 1), (54, 0), (54, -1), (55, -2), (55, -3), (55, -4), (54, -5), (54, -6), (53, -6), (52, -7), (50, -7)],
    [(0, 31), (0, 23)],
    [(89, -3), (91, -3)],
    [(70, -3), (70, 0), (77, 0), (77, -3)],
    [(17, 28), (17, 23)],
    [(-16, 35), (-16, 39), (-16, 58), (-16, 74)],
    [(61, 26), (61, 23), (70, 23), (71, 24), (72, 26)],
    [(123, 54), (114, 48), (108, 42), (101, 34), (100, 24)],
    [(-29, 57), (-22, 58), (-16, 58)],
    [(-26, -3), (-16, -3)],
    [(-44, -3), (-33, -3)],
    [(50, -7), (50, -10), (16, -10)],
    [(16, 4), (50, 4), (51, 1)],
    [(-16, 6), (-16, 4), (-16, -3), (-16, -10)],
    [(-23, 24), (-16, 23), (0, 23), (17, 23)],
    [(-44, -10), (-50, -9), (-52, -8), (-54, -6), (-61, -6), (-62, -4), (-61, -1), (-54, 0), (-52, 1), (-50, 3), (-45, 3)],
    [(-62, -4), (-65, -4)],
    [(9, -118), (9, -124), (-9, -124), (-9, -118)],
    [(4, -167), (2, -167), (-1, -167), (-3, -167), (-5, -167)],
    [(-1, -171), (-1, -167)],
    [(109, -206), (90, -197), (80, -196), (39, -204)],
    [(80, -196), (80, -203)],
]


def poly(name):
    P = list(D[name])
    if len(P) > 2 and abs(P[0][0] - P[-1][0]) < 1e-6 and abs(P[0][1] - P[-1][1]) < 1e-6:
        P = P[:-1]
    return P




# ── The ground of the garden ────────────────────────────────────────────────
def semi_end(x0, x1, z_end, cx, r, z_cut):
    """Rectangle x0..x1 up to z_end, closed by a half disc (centre cx, z_end) clipped at z_cut."""
    arc = [(cx + r * math.cos(a), z_end + r * math.sin(a)) for a in np.linspace(0, math.pi, 25)]
    P = [(x0, 28.0), (x1, 28.0), (x1, z_end)] + arc + [(x0, z_end)]
    return clip_half(P, z_cut, True)


def oval():
    w2 = poly("WALL_2"); w1 = poly("WALL_1")
    west = w2[w2.index((-12.8, 127.0)):]                     # (−12.8, 127) … (−1.9, 156.4)
    east = w1[:w1.index((14.6, 127.0)) + 1]                  # (3.9, 156.4) … (14.6, 127)
    return west + east


def t1_poly():
    P = []
    P += [(29.2 + 5.2 * math.cos(a), 115.7 + 5.2 * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 9)]
    P += [(-29.2 + 5.2 * math.cos(a), 115.7 + 5.2 * math.sin(a)) for a in np.linspace(math.pi / 2, 1.5 * math.pi, 9)]
    return [(x, min(max(z, 109.1), 122.3)) for x, z in P]


OVAL = None
PLATFORMS = []     # (name, polygon, level, top colour, wall colour)


def platforms():
    global OVAL
    OVAL = oval()
    P = [
        ("forecourt", rect(-21.5, 23.4, 5.9, 28.0), 0.0, GRAVEL, STONE),
        ("stair_head", rect(-3.9, 4.8, 27.9, 30.6), 0.0, GRAVEL, STONE),
        ("north", [(-58.5, 5.9), (-58.5, -12.8), (-21.0, -12.8), (-21.0, -41.2), (22.0, -41.2), (22.0, -12.8),
                   (55.0, -12.8), (55.0, 5.9)], L_N, GRAVEL, STONE),
        ("east1", rect(68.8, 77.2, -7.0, 1.0), L_E1, GRAVEL, STONE),
        ("east2a", rect(88.9, 93.0, -5.2, -0.9), L_E2, GRAVEL, STONE),
        ("east2", ngon(98.3, -3.1, 8.0, 24), L_E2, GRAVEL, STONE),
        ("parterre", semi_end(-21.5, 23.4, 76.0, 0.95, 22.45, 88.0), L_P, GRAVEL, STONE),
        ("landing1", rect(-16.0, 17.0, 92.0, 101.5), L_A1, GRAVEL, STONE),
        ("landing2", rect(-19.0, 20.0, 104.9, 109.1), L_A2, GRAVEL, STONE),
        ("terrace1", t1_poly(), L_T1, GRAVEL, STONE),
        ("t1_east", rect(15.6, 20.1, 104.9, 109.1), L_T1, GRAVEL, STONE),
        ("t1_west", rect(-19.0, -13.2, 104.9, 109.1), L_T1, GRAVEL, STONE),
        ("t2_strip_e", rect(4.1, 29.3, 122.3, 127.0), L_T2A, LAWN, STONE),
        ("t2_strip_w", rect(-27.1, -2.1, 122.3, 127.0), L_T2A, LAWN, STONE),
        ("t2a", clip_half(OVAL, 137.0, True), L_T2A, LAWN, STONE),
        ("t2b", clip_half(OVAL, 137.0, False), L_T2B, GRAVEL, STONE),
        ("landing3", rect(-10.9, 12.5, 163.5, 167.2), L_L3, GRAVEL, STONE),
        ("temple_hill", rect(-10.9, 12.5, 167.2, 190.0), L_TOP, LAWN, STONE),
        ("pool_top", rect(-13.0, 12.0, -140.5, -125.5), L_POOL, GRAVEL, STONE),
        ("musik", ngon(-0.7, -166.7, 8.0, 20), L_MUSIK, GRAVEL, STONE),
    ]
    PLATFORMS[:] = P
    out = []
    for name, Pg, lv, top, wall in P:
        Xv = np.array([p[0] for p in Pg]); Zv = np.array([p[1] for p in Pg])
        base = min(lv - 2.5, float(np.nanmin(dem_rel(Xv, Zv))) - 1.5)
        out.append(extrude(Pg, base, lv, stone(0.98) if wall is STONE else wall, top_c=tint(top, 0.01)))
    return out


def casc_y(z):
    t = np.clip((CASC_Z0 - np.asarray(z, float)) / (CASC_Z0 - CASC_Z1), 0, 1)
    return CASC_Y0 + t * (CASC_Y1 - CASC_Y0)


def south_axis(z):
    zs = [86, 92, 101, 105, 110, 122, 128, 137, 150, 157, 165, 170, 190, 200, 215]
    ys = [-3.0, -2.4, -1.95, -0.9, 1.6, 1.9, 4.6, 5.0, 6.1, 6.4, 9.4, 11.4, 11.4, 8.6, 4.5]
    return np.interp(z, zs, ys)


def ground_h(X, Z):
    """The lawns of the garden: the terrain, shaped along the axis to the cascade, the upper basin, the hill
    of the Music Pavilion and the Terrace Gardens."""
    X = np.asarray(X, float); Z = np.asarray(Z, float)
    d = dem_rel(X, Z)
    g = np.array(d, float)
    ax = np.abs(X)
    # north: the corridor of the cascade, the upper basin and the pavilion hill
    w = np.clip((ax - 14.0) / 18.0, 0, 1)
    prof = np.where(Z > CASC_Z0, L_N + (CASC_Y0 - L_N) * np.clip((-Z - 20.0) / (-CASC_Z0 - 20.0), 0, 1),
                    np.where(Z > CASC_Z1, casc_y(Z),
                             np.interp(Z, [-182, -176, -158, -152, -140.5, -125.5, CASC_Z1],
                                       [L_MUSIK - 3.0, L_MUSIK - 0.2, L_MUSIK - 0.2, L_MUSIK - 2.4, L_POOL - 0.2, L_POOL - 0.2, CASC_Y1])))
    north = Z < -12.0
    g = np.where(north, prof * (1 - w) + d * w, g)
    g = np.where(north & (Z > -60), np.maximum(g, L_N + 0.15), g)
    # south: the hill of the terrace gardens, falling off to the sides
    s = south_axis(Z) - 0.11 * np.maximum(0.0, np.abs(X - 1.0) - 16.0)
    south = (Z > 84.0)
    g = np.where(south, np.maximum(d, s), g)
    g = np.where((Z > -43.8) & (Z < -30) & (X > -14) & (X < 15), L_N - 0.4, g)            # behind the Neptune wall
    # under the platforms the lawn stays hidden
    for name, Pg, lv, top, wall in PLATFORMS:
        m = inside_v(X, Z, Pg)
        g = np.where(m, np.minimum(g, lv - 0.35), g)
    return g


GP = None   # outline of the modelled ground


def garden_outline():
    """The outline of the formal garden that the model covers (also the footprint, see meta.json)."""
    cx, cz = 7.3, -10.0

    def grow(P, d):
        out = []
        for x, z in P:
            v = np.array([x - cx, z - cz]); L = np.linalg.norm(v)
            out.append(tuple(np.round(np.array([cx, cz]) + v * (L + d) / L, 1)))
        return out
    arc_w = grow(poly("ARC_W")[2:16], 3.0)          # (−10.8, −120.2) … (−84.3, −0.5)
    arc_e = grow(poly("ARC_E")[0:15], 3.0)          # (100.4, −13.1) … (10.8, −120.1)
    P = ([(-24.5, 28.0), (-24.5, 86.0), (-31.0, 99.0), (-37.5, 106.0), (-38.0, 123.0), (-34.0, 157.0),
          (-17.0, 196.0), (16.0, 196.0), (31.0, 170.0), (38.0, 140.0), (38.0, 104.0), (29.0, 97.0), (26.5, 86.0),
          (26.5, 24.0), (57.0, 8.5), (109.5, 8.5), (109.5, -13.0)]
         + arc_e
         + [(15.0, -126.0), (16.0, -150.0), (12.5, -160.0), (11.0, -175.0), (5.0, -180.5), (-7.0, -180.5),
            (-13.0, -175.0), (-16.5, -160.0), (-18.0, -150.0), (-15.0, -126.0)]
         + arc_w[::-1][::-1]
         + [(-87.5, 8.5), (-26.0, 8.5)])
    return P


def resample_n(pts, n):
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])], 1)


def arc_centres():
    w, e = poly("ARC_W"), poly("ARC_E")
    ow, iw = w[2:16], [w[0]] + w[16:30][::-1]
    oe, ie = e[0:15], e[16:30][::-1]
    cw = (resample_n(ow, 48) + resample_n(iw, 48)) / 2
    ce = (resample_n(oe, 48) + resample_n(ie, 48)) / 2
    return cw, ce


def gfun(x, z):
    return float(ground_h(np.array([x]), np.array([z]))[0])


def lawn_grid():
    """One height field over the garden outline (2.5 m cells), lawn green with gravel along the paths."""
    cell = 2.5
    x0, x1, z0, z1 = -92.5, 112.5, -187.5, 200.0
    xs = np.arange(x0, x1 + 0.01, cell); zs = np.arange(z0, z1 + 0.01, cell)
    X, Z = np.meshgrid(xs, zs)
    Y = ground_h(X, Z)
    ins = inside_v(X, Z, GP)
    cov = np.zeros_like(ins)
    for name, Pg, lv, top, wall in PLATFORMS:
        cov |= inside_v(X, Z, offset(Pg, -0.6))
    nz, nx = X.shape
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    F = []
    for j in range(nz - 1):
        for i in range(nx - 1):
            a = j * nx + i
            corners = (a, a + 1, a + nx, a + nx + 1)
            cin = [ins.ravel()[k] for k in corners]
            if sum(cin) < 3:
                continue
            if all(cov.ravel()[k] for k in corners):
                continue
            F += [(a, a + nx, a + 1), (a + 1, a + nx, a + nx + 1)]
    m = Mesh(V, F, tuple(GRASS))
    dpath = seg_dist(V[:, 0], V[:, 2], PATHS)
    k = 0.86 + 0.2 * noise3(V, 0.08, 7)
    col = np.outer(k, GRASS)
    gv = np.clip((2.4 - dpath) / 1.2, 0, 1)[:, None]
    col = col * (1 - gv) + np.array(GRAVEL) * 0.97 * gv
    m.c = np.clip(col, 0, 1)
    # drop the unused vertices
    used = np.unique(m.f)
    remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    return Mesh(m.v[used], remap[m.f], m.c[used])


def stairs(x0, x1, z0, z1, ya, yb, n, axis="z", c=None):
    """n steps going from ya at z0 (or x0) to yb at z1 (or x1)."""
    out = []
    base = min(ya, yb) - 3.0
    for k in range(n):
        top = ya + (yb - ya) * (k + 1) / n if yb > ya else ya + (yb - ya) * k / n
        if axis == "z":
            za, zb = z0 + (z1 - z0) * k / n, z0 + (z1 - z0) * (k + 1) / n
            out.append(B(x0, x1, base, top, za, zb, c or stone(1.02)))
        else:
            xa, xb = x0 + (x1 - x0) * k / n, x0 + (x1 - x0) * (k + 1) / n
            out.append(B(xa, xb, base, top, z0, z1, c or stone(1.02)))
    return out


HEDGE_PROF = lambda w, h: [(-w / 2, -1.0), (-w / 2, h - 0.25), (-w / 2 + 0.2, h), (w / 2 - 0.2, h), (w / 2, h - 0.25), (w / 2, -1.0)]
ARBOUR_PROF = lambda w, h: [(-w / 2, -1.5), (-w / 2, h * 0.78), (-w / 2 + w * 0.2, h * 0.96), (0.0, h), (w / 2 - w * 0.2, h * 0.96), (w / 2, h * 0.78), (w / 2, -1.5)]


def hedge(pts, y, h, w=0.9, c=HEDGE):
    m = sweep(pts, HEDGE_PROF(w, h), flat(y), tint(c, 0.04))
    return m


def leafy(m, seed, c):
    """Foliage shading: lighter on top, noisy."""
    def f(v):
        k = 0.82 + 0.3 * noise3(v, 0.35, seed)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(f)


# ── Garden features ─────────────────────────────────────────────────────────
def south_garden(gilt, water):
    parts = []
    # forecourt: balustrade with vases on its south edge, the stairs down to the Water Parterre
    for xa, xb in ((-21.3, -13.4), (-4.0, -3.9), (4.8, 14.4), (19.9, 23.4)):
        if xb - xa > 0.5:
            parts.append(balustrade([(xa, 28.0), (xb, 28.0)], flat(0.0)))
    parts.append(balustrade([(-13.4, 28.1), (-4.0, 28.0)], flat(0.0)))
    for x, z in ((4.8, 27.8), (-13.4, 28.1), (-4.0, 28.0), (14.4, 27.7), (-18.6, 28.2), (19.8, 27.6)):
        parts += pedestal_vase(x, 0.0, z, 1.1)
    parts += stairs(-2.2, 3.1, 30.6, 33.3, 0.0, -1.0, 6)                       # 6 steps on the axis
    for sx, xa, xb in ((-1, -7.2, -2.2), (1, 3.1, 8.3)):                       # the two flights of 11 steps
        parts += stairs(xa, xb, 33.3, 39.3, -1.0, L_P, 11)
    for xa, xb in ((-18.5, -13.4), (14.5, 19.8)):                              # the side flights of 17 steps
        parts += stairs(xa, xb, 27.8, 34.6, 0.0, L_P, 17)
    for nm in ("RW_1", "RW_2", "RW_3", "RW_4", "RW_FRONT_E", "RW_FRONT_W"):
        pts = poly(nm)
        parts.append(sweep(pts, [(-0.25, -3.0), (-0.25, 0.9), (0.25, 0.9), (0.25, -3.0)],
                           lambda x, z: (0.0 if z < 31 else -1.0 if z < 34 else L_P + 0.6), stone(1.05)))
    # forecourt to north: two stairs of 11 steps and the balustrades
    for xa, xb in ((15.0, 18.5), (-17.5, -14.3)):
        parts += stairs(xa, xb, 10.2, 5.9, 0.0, L_N, 11)
    for xa, xb in ((10.65, 15.0), (18.5, 23.4), (-21.5, -17.5), (-14.3, -10.65)):
        parts.append(balustrade([(xa, 5.75), (xb, 5.75)], flat(L_N)))

    # the Water Parterre: the basin with the Flora group, flower borders, lawns and clipped limes, hedges
    P = poly("POOL")
    parts += pool(P, L_P, rim_h=0.5, rim_w=0.5)
    rock = sphere(2.4, ROCK, 12, 6).S(1.35, 0.55, 1.0)
    crumple(rock, 0.35, 0.6, 3)
    parts.append(rock.T(0.7, L_P + 0.3, 61.2))
    flora(0.7, L_P + 1.4, 61.2)
    for nm, col in (("FB_P_E", FLOWER_R), ("FB_P_W", FLOWER_R), ("FB_P", FLOWER_P)):
        parts += flowerbed(poly(nm), L_P, col, lawn=False)
    for xa, xb in ((-21.0, -10.6), (12.0, 23.0)):
        parts.append(cap(rect(xa, xb, 37.5, 74.0), L_P + 0.04, LAWN))
    for i, (x, z) in enumerate(TREES_OSM):
        if 35 < z < 75 and abs(x) < 25:
            parts += clipped_lime(x, z, L_P, 100 + i)
    for nm in ("HEDGE_S_W", "HEDGE_S_E"):
        parts.append(hedge(poly(nm), L_P, 4.0))
    parts.append(sweep(poly("RW_S"), [(-0.3, -1.0), (-0.3, 0.55), (0.3, 0.55), (0.3, -1.0)], flat(L_P), stone(1.05)))
    # the Königslinde and the steps up the south axis
    parts += deciduous(-10.0, 97.9, L_A1, 24.0, 21.0, 1650, clumps=22)
    parts += stairs(-1.5, 3.5, 88.0, 92.0, L_P, L_A1, 7)
    parts += stairs(-1.5, 3.5, 101.5, 104.9, L_A1, L_A2, 9)
    # the Naiad fountain at the foot of the first terrace, the lateral stairs of 19 steps
    parts += pool(poly("NAIAD"), L_A2, rim_h=0.45, rim_w=0.35)
    parts.append(quad(1.1, L_A2 + 1.9, 109.1, 2.6, 2.6, "+z", NICHE, eps=0.03))
    parts += statue(0.2, L_A2 + 0.5, 109.6, 1.4, MARBLE) + statue(2.0, L_A2 + 0.5, 109.6, 1.4, MARBLE)
    parts.append(sphere(0.35, MARBLE, 8, 5).T(1.1, L_A2 + 2.9, 109.4))                      # bust of Marie Antoinette
    parts += stairs(4.6, 15.6, 105.3, 108.6, L_A2, L_T1, 19, axis="x")
    parts += stairs(-2.6, -13.2, 105.3, 108.6, L_A2, L_T1, 19, axis="x")
    parts.append(balustrade([(-13.2, 109.35), (-2.0, 109.35)], flat(L_T1)))
    parts.append(balustrade([(4.3, 109.35), (15.6, 109.35)], flat(L_T1)))
    parts.append(balustrade([(-26.8, 109.3), (-19.0, 109.3)], flat(L_T1)))
    parts.append(balustrade([(20.1, 109.3), (28.9, 109.3)], flat(L_T1)))
    # first terrace: the two fountains
    for nm in ("FTN_E", "FTN_W"):
        parts += pool(poly(nm), L_T1, rim_h=0.4, rim_w=0.3)
    # the 22 steps to the oval terrace, its balustrades, the 9 steps to the upper part
    parts += stairs(-2.1, 4.1, 121.0, 127.4, L_T1, L_T2A, 22)
    parts.append(balustrade([(7.5, 122.5), (29.3, 122.5)], flat(L_T2A)))
    parts.append(balustrade([(-27.1, 122.5), (-5.7, 122.5)], flat(L_T2A)))
    parts += stairs(-1.5, 3.5, 135.0, 137.6, L_T2A, L_T2B, 9)
    zc = 137.25
    xs_oval = [p[0] for p in clip_half(OVAL, 137.3, False) if abs(p[1] - 137.3) < 0.01]
    xw, xe = min(xs_oval), max(xs_oval)
    parts.append(balustrade([(xw + 0.4, zc), (-1.6, zc)], flat(L_T2B)))
    parts.append(balustrade([(3.6, zc), (xe - 0.4, zc)], flat(L_T2B)))
    for x in (xw + 0.4, -1.6, 3.6, xe - 0.4):
        parts += pedestal_vase(x, L_T2B, zc, 1.0)
    # the oval terrace: two parterres with their round basins, low scroll walls, the wall to the stair
    for nm in ("FB_T2_E", "FB_T2_W"):
        parts += flowerbed(poly(nm), L_T2B, FLOWER_R, lawn=True, border=0.8)
    for sx in (-1, 1):
        parts += pool(ngon(sx * 19.0 + (0.9 if sx > 0 else -0.9) * 0, 145.0, 1.7, 16), L_T2B + 0.06, rim_h=0.35, rim_w=0.25)
    for nm in ("RW_T2_W", "RW_T2_E"):
        parts.append(sweep(poly(nm), [(-0.25, -0.5), (-0.25, 0.5), (0.25, 0.5), (0.25, -0.5)], flat(L_T2B), stone(1.04)))
    for nm in ("WALL_T2_E", "WALL_T2_W"):
        parts.append(sweep(poly(nm), [(-0.25, -0.5), (-0.25, 1.0), (0.25, 1.0), (0.25, -0.5)], flat(L_T2B), stone(1.04)))
    # the 24 steps between their walls, the landing, the 14 steps, the hill of the temple
    parts += stairs(-0.8, 2.8, 156.4, 163.5, L_T2B, L_L3, 24)
    for x in (-1.05, 3.05):
        parts.append(sweep([(x, 155.0), (x, 163.5)], [(-0.25, -2.0), (-0.25, 0.9), (0.25, 0.9), (0.25, -2.0)],
                           lambda xx, z: L_T2B + (L_L3 - L_T2B) * min(1.0, max(0.0, (z - 156.4) / 7.1)), stone(1.04)))
    parts.append(balustrade([(-10.9, 163.7), (-1.05, 163.7)], flat(L_L3)))
    parts.append(balustrade([(3.05, 163.7), (12.5, 163.7)], flat(L_L3)))
    parts += stairs(-7.0, 8.5, 165.0, 167.4, L_L3, L_TOP, 14)
    parts.append(balustrade([(-10.9, 167.35), (-7.2, 167.35)], flat(L_TOP)))
    parts.append(balustrade([(8.7, 167.35), (12.5, 167.35)], flat(L_TOP)))
    parts += venus_temple(1.5, 180.3, L_TOP, gilt)
    parts.append(cap(ngon(1.5, 180.3, 9.0, 20), L_TOP + 0.03, GRAVEL))
    return parts


def north_garden(gilt, water):
    parts = []
    # the north parterre: lawn with the blue Bourbon lily, flower beds, hedges, the Neptune fountain and its wall
    lawn = [(-11.0, -19.5), (12.0, -19.5), (12.0, -24.5), (11.3, -27.1), (10.2, -29.1), (8.6, -30.7), (6.7, -32.4),
            (-5.7, -32.4), (-7.4, -30.8), (-9.1, -28.8), (-10.3, -26.7), (-11.0, -24.4)]
    parts.append(cap(lawn, L_N + 0.04, LAWN))
    lily = [(0.5, -21.0), (1.6, -23.0), (3.6, -22.0), (4.6, -24.0), (2.6, -26.0), (1.4, -25.2), (1.6, -29.0), (0.5, -30.0),
            (-0.6, -29.0), (-0.4, -25.2), (-1.6, -26.0), (-3.6, -24.0), (-2.6, -22.0), (-0.6, -23.0)]
    bed(lily, L_N + 0.05, [C3(0.25, 0.32, 0.75), C3(0.33, 0.38, 0.80), C3(0.42, 0.36, 0.76)], 0.5)
    for nm in ("FB_N_W", "FB_N_E"):
        parts += flowerbed(poly(nm), L_N, FLOWER_P, lawn=False)
    for nm, h in (("HEDGE_N_E", 1.0), ("HEDGE_N_W", 1.0), ("HEDGE_NE2", 1.5), ("HEDGE_NW2", 1.5)):
        parts.append(hedge(poly(nm), L_N, h, 0.7))
    parts += pool(poly("NEPTUNE"), L_N, rim_h=0.45, rim_w=0.4)
    wall = [(-13.5, -35.8), (-10.6, -41.6), (11.6, -41.6), (14.5, -35.8)]
    parts.append(sweep(wall, [(-0.6, -1.0), (-0.6, CASC_Y0 - L_N + 0.3), (0.6, CASC_Y0 - L_N + 0.3), (0.6, -1.0)], flat(L_N), stone(0.95)))
    parts.append(quad(0.4, L_N + 2.2, -40.9, 6.5, 4.2, "+z", (0.42, 0.41, 0.38), eps=0.05))          # the rocky niche
    rock = sphere(1.8, ROCK, 10, 6).S(2.0, 0.6, 0.9)
    crumple(rock, 0.3, 0.7, 11)
    parts.append(rock.T(0.4, L_N + 0.2, -37.8))
    neptune(0.4, L_N, -37.2)
    for sx in (-1, 1):
        parts.append(sphere(0.45, stone(1.0), 7, 4).S(1.4, 1.0, 1.0).T(sx * 2.6, CASC_Y0 + 0.75, -41.2))  # putti on the wall
        parts += statue(sx * 13.0, L_N + 1.0, -33.0, 2.0, MARBLE)
        parts.append(B(sx * 13.0 - 0.4, sx * 13.0 + 0.4, L_N, L_N + 1.0, -33.4, -32.6, stone(1.05)))
    # the cascade: 30 marble steps, the water channel, parapets with vases
    n = 30
    for k in range(n):
        za = CASC_Z0 + (CASC_Z1 - CASC_Z0) * k / n
        zb = CASC_Z0 + (CASC_Z1 - CASC_Z0) * (k + 1) / n
        yt = CASC_Y0 + (CASC_Y1 - CASC_Y0) * (k + 1) / n
        parts.append(B(-2.3, 2.3, yt - 3.5, yt, za, zb, MARBLE))
        water.append(cap(rect(-2.2, 2.2, zb, za), yt + 0.02, FALL))
        water.append(quad(0.0, yt - 0.27, za, 4.4, 0.54, "+z", (0.80, 0.86, 0.88), eps=0.03))
        for sx in (-1, 1):
            parts.append(B(sx * 2.3, sx * 3.5, yt - 3.0, yt + 0.6, za, zb, MARBLE))
            if k % 3 == 1:
                parts += vase(sx * 2.9, yt + 0.6, (za + zb) / 2, 0.9, MARBLE)
    # the arch at the top, the upper basin, the two trellis kiosks
    parts.append(B(-5.0, 5.0, CASC_Y1 - 1.0, L_POOL, CASC_Z1 - 4.0, CASC_Z1, MARBLE))
    parts += window(0.0, CASC_Y1, CASC_Y1 + 1.8, 3.0, (CASC_Z1, 1), arched=True, c=(0.20, 0.19, 0.17))
    parts.append(balustrade([(-4.8, CASC_Z1 - 0.3), (4.8, CASC_Z1 - 0.3)], flat(L_POOL)))
    for sx in (-1, 1):
        parts += pedestal_vase(sx * 4.8, L_POOL, CASC_Z1 - 0.3, 1.1)
        parts += pedestal_vase(sx * 3.8, CASC_Y1 - 0.2, CASC_Z1 + 1.0, 1.4)
    parts += pool(poly("TOPPOOL"), L_POOL, rim_h=0.45, rim_w=0.45)
    for nm in ("PERG_N1", "PERG_N2"):
        P = poly(nm)
        cx = sum(p[0] for p in P) / len(P); cz = sum(p[1] for p in P) / len(P)
        parts += trellis_kiosk(cx, cz, gfun(cx, cz), 2.0, 4.0)
    # the hornbeam arbours beside the cascade and the great half-circle arbour round the slope
    for nm in ("TUN_E", "TUN_W"):
        P = poly(nm)
        xm = sum(p[0] for p in P) / len(P)
        pts = resample([(xm, -47.0), (xm, -115.6)], 4.0)
        parts.append(leafy(sweep(pts, ARBOUR_PROF(4.3, 5.0), gfun, HEDGE), 21, HEDGE))
    cw, ce = arc_centres()
    for c in (cw, ce):
        parts.append(leafy(sweep(c, ARBOUR_PROF(3.0, 4.2), gfun, HEDGE), 22, HEDGE))
    # the Music Pavilion on its hill
    parts += music_pavilion(-0.7, -166.7, L_MUSIK)
    return parts


def side_gardens(gilt, water):
    parts = []
    # west parterre: four flower beds round the Fama fountain, the 4 m hedges, the trellis arbours round the
    # basin of Cupid with dolphins at the end
    for nm in ("FB_W1", "FB_W2", "FB_W3", "FB_W4"):
        parts += flowerbed(poly(nm), L_N, FLOWER_R, lawn=True, border=0.6)
    parts += flowerbed(poly("FB_W_END"), L_N, FLOWER_P, lawn=False)
    parts += pool(poly("FAMA"), L_N, rim_h=0.4, rim_w=0.35)
    gilt.extend(statue(-29.3, L_N + 0.4, -2.9, 1.6, GILT))
    for nm in ("HEDGE_W1", "HEDGE_W2", "HEDGE_E1", "HEDGE_E2"):
        parts.append(hedge(poly(nm), L_N, 4.0))
    for nm in ("PERG_W1", "PERG_W2"):
        parts.append(extrude(poly(nm), L_N - 0.5, L_N + 3.6, tuple(np.array(TRELLIS) * 0.85), top_c=TRELLIS))
    parts += pool(poly("WATER_W"), L_N, rim_h=0.4, rim_w=0.3)
    gilt.append(sphere(0.45, GILT, 8, 5).S(1.2, 1.0, 1.0).T(-55.3, L_N + 0.8, -3.6))
    gilt.extend(statue(-55.3, L_N + 1.1, -3.6, 1.0, GILT))
    parts.append(sphere(0.4, MARBLE, 7, 4).T(-57.2, L_N + 2.6, -3.6))                            # bust of Louis XIV
    parts.append(B(-57.8, -56.9, L_N, L_N + 2.2, -4.0, -3.2, stone(1.05)))
    # east parterre: the great flower bed, Venus and Adonis, Cupid's fountain, the steps, the trellis pavilion
    parts += flowerbed(poly("FB_E"), L_N, FLOWER_R, lawn=True, border=0.7)
    parts.append(B(32.9, 33.9, L_N, L_N + 1.4, -3.3, -2.3, stone(1.05)))
    parts += statue(33.2, L_N + 1.4, -2.8, 1.8, MARBLE) + statue(33.7, L_N + 1.4, -2.6, 1.6, MARBLE)
    parts += pool(poly("AMOR_E"), L_N, rim_h=0.45, rim_w=0.4)
    gilt.extend(statue(51.0, L_N + 0.4, -2.9, 1.3, GILT))
    gilt.append(sphere(0.35, GILT, 7, 4).S(1.6, 0.6, 1.0).T(51.0, L_N + 1.5, -2.9))
    parts += stairs(55.0, 68.8, -4.3, -1.0, L_N, L_E1, 24, axis="x")
    parts += trellis_kiosk(73.0, -3.0, L_E1, 3.3, 4.6)
    parts.append(sphere(0.35, MARBLE, 7, 4).T(73.0, L_E1 + 1.9, -3.0))                           # bust of Louis XVI
    parts.append(cyl(0.3, 0.3, 1.5, stone(1.05), 8).T(73.0, L_E1, -3.0))
    parts += stairs(77.2, 88.9, -4.4, -1.4, L_E1, L_E2, 13, axis="x")
    parts += flowerbed(poly("FB_E_ROUND"), L_E2, FLOWER_R, lawn=True, border=0.9)
    parts += stairs(105.7, 107.6, -4.6, -1.6, L_E2, L_E2 + 0.45, 3, axis="x")
    return parts


def grotto():
    """The Venus Grotto (OSM relation 21275822): the artificial rock hill over the cave, simple exterior, with its
    rocky entrance towards the path from the palace."""
    P = [tuple(p) for p in json.loads(json.dumps(GROTTO))]
    cx = sum(p[0] for p in P) / len(P); cz = sum(p[1] for p in P) / len(P)
    xs = np.arange(34.0, 107.0, 2.5); zs = np.arange(-262.0, -197.0, 2.5)
    X, Z = np.meshgrid(xs, zs)
    ring = offset(P, 6.0)
    ins = inside_v(X, Z, ring)
    core = inside_v(X, Z, P)
    D0 = dem_rel(X, Z)
    # distance to the outline, for a rounded hill
    dist = seg_dist(X, Z, [P + [P[0]]])
    hgt = np.where(core, np.minimum(1.0, dist / 14.0) ** 0.7 * 11.0, 0.0)
    base = np.where(ins & ~core, -np.minimum(1.0, dist / 6.0) * 0.0, 0.0)
    Y = D0 + hgt + base
    nz, nx = X.shape
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    F = []
    for j in range(nz - 1):
        for i in range(nx - 1):
            a = j * nx + i
            if sum(ins.ravel()[k] for k in (a, a + 1, a + nx, a + nx + 1)) < 3:
                continue
            F += [(a, a + nx, a + 1), (a + 1, a + nx, a + nx + 1)]
    m = Mesh(V, F, ROCK)
    n1 = noise3(V, 0.12, 5)
    slope_rock = np.clip((hgt.ravel() > 0.5) * (n1 > 0.5), 0, 1)
    col = np.where(slope_rock[:, None] > 0, np.outer(0.85 + 0.3 * n1, ROCK), np.outer(0.85 + 0.3 * n1, (0.33, 0.47, 0.22)))
    m.c = np.clip(col, 0, 1)
    used = np.unique(m.f)
    remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    m = Mesh(m.v[used], remap[m.f], m.c[used])
    out = [m]
    # the rocky entrance on the side towards the palace (south-west)
    ex, ez = 52.5, -222.0
    ey = float(dem_rel(np.array(ex), np.array(ez)))
    for k, (dx, dz, r) in enumerate(((-2.6, 0.4, 2.2), (2.6, 0.2, 2.3), (0.0, -0.6, 2.4), (-1.2, 1.0, 1.4), (1.5, 1.2, 1.5))):
        b = sphere(r, ROCK, 9, 5).S(1.0, 1.25, 0.9)
        crumple(b, r * 0.3, 0.8, 40 + k)
        out.append(b.T(ex + dx, ey + r * 0.9 + (2.2 if k == 2 else 0.0), ez + dz))
    out.append(quad(ex, ey + 1.5, ez + 1.2, 2.6, 3.0, "+z", DARK, eps=0.6).R(0, 0, 0))
    return out


def park_trees():
    """A moderate number of trees in the garden (positions from photos where OSM has none, approximate)."""
    out = []
    spots = [(-42.0, -64.0, 22, 16), (-62.0, -32.0, 20, 15), (52.0, -72.0, 23, 17), (72.0, -40.0, 21, 15),
             (-30.0, -100.0, 19, 13), (34.0, -102.0, 19, 13), (-31.0, 146.0, 20, 14), (31.0, 178.0, 18, 11),
             (-26.0, 182.0, 22, 12), (-35.9, 106.8, 24, 9)]
    for i, (x, z, h, cr) in enumerate(spots):
        y = gfun(x, z)
        if i == len(spots) - 1:
            out += conifer(x, z, y, h, cr / 2, 900 + i)
        else:
            out += deciduous(x, z, y, h, cr, 700 + i)
    return out


def footprint():
    """The footprint for meta.json: the garden outline plus the way to the Venus Grotto."""
    P = list(GP)
    i = P.index((11.0, -175.0))
    wedge = [(20.0, -192.0), (36.0, -203.0), (55.0, -196.0), (82.0, -195.0), (104.0, -206.0), (107.0, -228.0),
             (102.0, -252.0), (74.0, -263.0), (52.0, -256.0), (36.0, -242.0), (32.0, -218.0), (16.0, -196.0)]
    return P[:i + 1] + wedge + P[i + 1:]


# ── Drawing with archkit ─────────────────────────────────────────────────────
C3 = lambda *c: np.array(c, float)                              # noqa: E731
RN = np.random.default_rng(1878)
ST, SG = C3(0.90, 0.85, 0.775), C3(0.80, 0.745, 0.68)           # the white-washed stucco, the greyer rusticated ground floor
SH, GL, GD = C3(0.73, 0.68, 0.61), C3(0.80, 0.85, 0.89), C3(0.86, 0.66, 0.24)          # hollows, blinds behind the glass, gilding
LD, IR = C3(0.17, 0.185, 0.215), C3(0.13, 0.12, 0.11)           # the dark sheet roofs, wrought iron
GR = C3(0.25, 0.42, 0.17)
MATS = [(GRAVEL, "plaster"), (STONE, "sillares"), (GRASS, "cesped"), (LAWN, "cesped"), (HEDGE, "jardin"), (TRELLIS, "jardin"), (WATER, "water"), (FALL, "water"), ((0.80, 0.86, 0.88), "water"),
        (FLOWER_R, "jardin"), (FLOWER_P, "jardin"), (FLOWER_B, "jardin"), (GILT, "gilt"), (ROCK, "piedra"), (BRONZE, "bronce"), (MARBLE, "marmol"), (DARK, "bronce"), (NICHE, "sillares"), ((0.42, 0.41, 0.38), "piedra"), ((0.20, 0.19, 0.17), "bronce")]


def route(ms):
    """Each piece drawn by the garden functions goes to the material of its colour."""
    K = np.array([m[0] for m in MATS], float)
    for m in ms:
        if isinstance(m, list) or not len(m.f):
            continue
        c = np.broadcast_to(np.asarray(m.c, float), (len(m.v), 3))[m.f[:, 0]]
        k = np.argmin(((c[:, None] - K[None]) ** 2).sum(-1), 1)
        for i in np.unique(k):
            F = m.f[k == i]
            u, r = np.unique(F, return_inverse=True)
            col = np.broadcast_to(np.asarray(m.c, float), (len(m.v), 3))[u]
            if MATS[i][1] == "water":
                col = np.where(col[:, :1] > 0.6, col, C3(0.27, 0.37, 0.27))
            A.mesh(MATS[i][1], Mesh(m.v[u], r.reshape(-1, 3), col))


def mat_of(c):
    c = np.asarray(c, float)
    return "gilt" if c[2] < 0.4 and c[0] > 0.7 else "bronce" if c[0] < 0.5 else "piedra"


# ── The pieces of the garden, drawn anew ─────────────────────────────────────
def statue(x, y, z, h=1.8, c=MARBLE, seg=6, face=0.0):
    k = int(abs(x * 7 + z * 13 + y)) % 4
    la, ra = [(((0.17, 0.62, 0.05), (0.2, 0.8, 0.1)), ((-0.18, 0.6, 0.0), (-0.12, 0.46, 0.1))), (((0.19, 0.62, 0.0), (0.12, 0.48, 0.12)), ((-0.2, 0.8, 0.02), (-0.16, 1.02, 0.05))),
              (((0.18, 0.6, 0.02), (0.08, 0.66, 0.14)), ((-0.17, 0.6, 0.0), (-0.18, 0.42, 0.04))), (((0.22, 0.75, 0.0), (0.3, 0.93, 0.05)), ((-0.18, 0.62, 0.04), (-0.06, 0.55, 0.13)))][k]
    A.figure(mat_of(c), x, y, z, h, np.asarray(c, float) * RN.uniform(0.94, 1.0), face, la=la, ra=ra, robe=k != 1, seg=5)
    return []


def vase(x, y, z, s=1.0, c=None):
    c = C3(0.24, 0.24, 0.23) if c is None else np.asarray(c, float)
    A.lat("piedra" if c[0] > 0.5 else "bronce", [(0.17 * s, 0), (0.2 * s, 0.06 * s), (0.08 * s, 0.22 * s), (0.27 * s, 0.4 * s), (0.31 * s, 0.68 * s), (0.36 * s, 0.76 * s), (0.27 * s, 0.77 * s)], c, 8, x, z, y)
    A.clump(x, y + 0.85 * s, z, 0.33 * s, [GR, GR, C3(0.72, 0.25, 0.28)][int(abs(x + z)) % 3], int(abs(x * 31 + z * 17)), 4)
    return []


def balustrade(pts, gfn, c=None, closed=False):
    """Plinth, turned balusters and rail."""
    c = np.asarray(c if c is not None else stone(1.05), float)
    P = [tuple(p) for p in pts] + ([tuple(pts[0])] if closed else [])
    for a, b in zip(P, P[1:]):
        L = math.dist(a, b)
        if L < 0.1:
            continue
        g = gfn((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        with A.side(a, b), at(0, 0, 0, g):
            bx("sillares", -L / 2, L / 2, -0.05, 0.16, -0.17, 0.17, c, "zZY"); bx("sillares", -L / 2, L / 2, 0.74, 0.9, -0.19, 0.19, c * 1.03, "zZYy")
            n = max(1, int(round(L / 0.36)))
            for i in range(n):
                u = (i + 0.5) * L / n - L / 2
                if i % 9 == 4 or n < 3:
                    bx("sillares", u - 0.17, u + 0.17, 0.16, 0.74, -0.15, 0.15, c, "xXzZ")
                else:
                    A.prism("sillares", 0.085, 0.085, 0.16, 0.42, c * 0.97, 4, u, 0, ""); A.prism("sillares", 0.045, 0.05, 0.42, 0.74, c * 0.97, 4, u, 0, "")
    return []


def deciduous(x, z, y, h, crown, seed, col=(0.24, 0.38, 0.17), clumps=14):
    A.leafy(x, z, y, h, crown / 2, C3(0.27, 0.40, 0.17) * RN.uniform(0.92, 1.1), seed, 46 if h > 23 else 26, 0.24)
    return []


def conifer(x, z, y, h, r, seed):
    A.fir(x, z, y, h, r, C3(0.14, 0.26, 0.15), seed, tiers=13, n=8)
    return []


def clipped_lime(x, z, y, seed):
    limb("madera", (x, y - 0.2, z), (x, y + 2.6, z), 0.12, 0.09, C3(0.34, 0.29, 0.23), 5)
    A.clump(x, y + 3.2, z, 1.85, C3(0.28, 0.43, 0.18), seed, 8, 0.75); A.clump(x + 0.2, y + 4.1, z - 0.2, 1.2, C3(0.31, 0.46, 0.20), seed + 5, 6, 0.7)
    return []


def pool(P, y, rim_h=0.45, rim_w=0.45, c=None, water=0.3):
    P = [tuple(p) for p in P]
    P = P if A.ring_area(P) > 0 else P[::-1]
    c = C3(0.62, 0.60, 0.55)
    Q = offset(P, -rim_w)
    A.mould("sillares", P, [(0.0, y - 0.6), (0.0, y + rim_h * 0.55), (0.09, y + rim_h * 0.65), (0.09, y + rim_h * 0.9), (0.0, y + rim_h)], c)
    if len(Q) == len(P):
        A.loop("sillares", P, y + rim_h, Q, y + rim_h, c * 1.08, "up"); A.loop("sillares", Q, y - 0.2, Q, y + rim_h, c * 0.8, "in")
    else:
        A.mesh("sillares", extrude(P, y - 0.2, y + rim_h, c, holes=[Q]))
    deck("water", Q, y + water, C3(0.27, 0.37, 0.27))
    return []


TUFT = [C3(0.76, 0.17, 0.24), C3(0.82, 0.35, 0.45), C3(0.70, 0.13, 0.20), C3(0.52, 0.30, 0.62), C3(0.85, 0.75, 0.70)]


def tuft(x, z, y, r, c, k=0.0):
    K = [(x + r * math.cos(q + k), z + r * math.sin(q + k)) for q in (0, 2.09, 4.19)]
    A.fan("jardin", K + K[:1], y, (x, y + 0.28, z), c * RN.uniform(0.85, 1.1))


def bed(P, y, cs, step=0.75):
    """Flowers filling a bed."""
    X, Z = np.array(P).T
    for i, x in enumerate(np.arange(X.min(), X.max(), step)):
        for z in np.arange(Z.min() + (i % 2) * step / 2, Z.max(), step):
            if inside(x, z, P):
                tuft(x + RN.uniform(-0.12, 0.12), z + RN.uniform(-0.12, 0.12), y, step * 0.5, cs[int(RN.integers(len(cs)))], i + z)


def flowerbed(P, y, col=FLOWER_R, lawn=True, border=0.7):
    P = [tuple(p) for p in P]
    P = P if A.ring_area(P) > 0 else P[::-1]
    Q = offset(P, -border)
    if lawn:
        deck("cesped", P, y + 0.06, C3(0.36, 0.52, 0.22))
    A.mesh("jardin", extrude(P, y, y + 0.16, C3(0.40, 0.27, 0.20) if lawn else C3(0.33, 0.40, 0.2), holes=[Q] if lawn else []))
    if not lawn:
        bed(P, y + 0.14, TUFT[2:] + [C3(0.45, 0.30, 0.62)] if col is FLOWER_P else TUFT)
        return []
    R = offset(P, -border / 2)
    for a, b in zip(R, R[1:] + R[:1]):
        L = math.dist(a, b)
        n = int(L / 0.62)
        for i in range(n):
            t = (i + RN.uniform(0.2, 0.8)) / n
            x, z, r = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, border * 0.42
            c = TUFT[int(RN.integers(5))] * RN.uniform(0.85, 1.1)
            tuft(x, z, y + 0.14, r, c, i)
    return []


def lattice(L, y0, y1, c, step=0.45, mat="jardin"):
    """A trellis screen in the local wall, seen from both sides."""
    for w in (0.03, -0.03):
        s = 1 if w > 0 else -1
        n, m = max(2, int(L / step)), max(2, int((y1 - y0) / step))
        for i in range(n + 1):
            u = -L / 2 + L * i / n
            add(mat, [(u - 0.05, y0, w), (u + 0.05, y0, w), (u + 0.05, y1, w), (u - 0.05, y1, w)], c, (0, 0, s))
        for j in range(m + 1):
            y = y0 + (y1 - y0) * j / m
            add(mat, [(-L / 2, y - 0.05, w), (L / 2, y - 0.05, w), (L / 2, y + 0.05, w), (-L / 2, y + 0.05, w)], c * 0.93, (0, 0, s))


TG = C3(0.17, 0.36, 0.25)


def kiosk_ring(cx, cz, R, n, y, h, door=lambda k: False, c=TG):
    Q = [(cx + R * math.cos(a), cz + R * math.sin(a)) for a in (np.arange(n) + 0.5) * 2 * math.pi / n]
    for k, (a, b, L) in enumerate(A.sides(Q)):
        with A.side(a, b), at(0, 0, 0, y):
            for u in (-L / 2 + 0.16, L / 2 - 0.16):
                bx("jardin", u - 0.16, u + 0.16, 0, h, -0.16, 0.16, c * 1.05, "xXzZ")
            bx("jardin", -L / 2, L / 2, h - 0.35, h, -0.2, 0.2, c * 1.1, "zZYy")
            if door(k):
                band("jardin", op(0, L * 0.6, 0, h - 0.6, L * 0.3), 0.14, c * 1.2, 0.05)
            else:
                lattice(L - 0.6, 0.1, h - 0.4, c)
    return Q


def trellis_kiosk(cx, cz, y, s, h, c=TRELLIS):
    kiosk_ring(cx, cz, s * 1.2, 8, y, h, lambda k: k % 2 == 0)
    A.lat("jardin", [(s * 1.45, 0), (s * 1.38, 0.25 * s), (s * 1.0, 0.62 * s), (s * 0.45, 0.85 * s), (s * 0.3, 1.05 * s), (s * 0.34, 1.15 * s), (0, 1.5 * s)], TG * 0.95, 8, cx, cz, y + h)
    A.ball("gilt", cx, y + h + 1.55 * s, cz, 0.18, GD, 6)
    return []


def music_pavilion(cx, cz, y):
    A.prism("sillares", 5.0, 5.0, y - 0.8, y + 0.4, SG, 8, cx, cz)
    kiosk_ring(cx, cz, 4.7, 8, y + 0.4, 5.0, lambda k: k % 2 == 0)
    A.lat("jardin", [(5.5, 0), (5.2, 0.35), (4.3, 0.8), (3.2, 1.1), (2.6, 1.2)], TG * 0.95, 8, cx, cz, y + 5.4)
    kiosk_ring(cx, cz, 2.6, 8, y + 6.5, 1.5)
    A.lat("jardin", [(3.0, 0), (2.5, 0.45), (1.3, 0.9), (0.7, 1.0)], TG * 0.95, 8, cx, cz, y + 8.0)
    kiosk_ring(cx, cz, 0.8, 8, y + 8.9, 0.8, lambda k: True)
    A.lat("jardin", [(1.0, 0), (0.6, 0.4), (0.0, 0.8)], TG, 8, cx, cz, y + 9.7); A.ball("gilt", cx, y + 10.6, cz, 0.2, GD, 6)
    return []


def venus_temple(cx, cz, y, gilt):
    M = C3(0.87, 0.85, 0.80)
    for r, h in ((4.3, 0.3), (3.85, 0.6), (3.4, 0.9)):
        A.lat("sillares", [(r, -1.0), (r, h), (0, h)], M * 0.95, 24, cx, cz, y)
    for k in range(6):
        a = k * math.pi / 3 + math.pi / 2
        A.column("piedra", cx + 2.75 * math.cos(a), cz + 2.75 * math.sin(a), y + 0.9, y + 4.6, 0.27, M, "corinthian", 10)
    A.lat("piedra", [(2.4, 0), (3.1, 0), (3.1, 0.25), (3.02, 0.28), (3.02, 0.62), (3.35, 0.8), (3.4, 0.95), (3.0, 1.0)], M, 28, cx, cz, y + 4.6)
    A.lat("piedra", [(2.4, 0.0), (1.6, 0.8), (0.0, 1.2)], M * 0.8, 20, cx, cz, y + 4.6)
    A.lat("lead", [(3.05, 0), (2.98, 0.45), (2.62, 0.95), (1.9, 1.35), (1.0, 1.58), (0.0, 1.62)], C3(0.42, 0.44, 0.45), 24, cx, cz, y + 5.6)
    for k in range(24):
        a = k * math.pi / 12
        A.ball("gilt", cx + 3.12 * math.cos(a), y + 5.75, cz + 3.12 * math.sin(a), 0.17, GD, 5)
    A.lat("gilt", [(0.7, 0), (0.45, 0.35), (0.3, 0.7), (0.5, 0.85)], GD, 8, cx, cz, y + 7.1)
    for s in (-1, 1):
        A.figure("gilt", cx + 0.25 * s, y + 7.9, cz, 1.2, GD, 90 - 90 * s, wings=0.4)
    A.prism("marmol", 0.62, 0.55, y + 0.9, y + 1.7, M, 8, cx, cz)
    A.figure("marmol", cx, y + 1.7, cz, 2.2, M * 1.05, 180, la=((0.2, 0.7, 0.0), (0.16, 0.95, 0.05)), robe=True); A.figure("marmol", cx - 0.55, y + 1.7, cz + 0.2, 1.0, M, 180, wings=0.3); A.figure("marmol", cx + 0.55, y + 1.7, cz + 0.2, 1.0, M, 180, wings=0.3)
    return []


def flora(x, y, z):
    """The gilded group of the Water Parterre and its jet."""
    A.figure("gilt", x, y + 0.2, z - 0.2, 2.5, GD, 0, la=((0.2, 0.66, 0.05), (0.3, 0.85, 0.1)), ra=((-0.2, 0.62, 0.05), (-0.3, 0.5, 0.12)), ll=((0.12, 0.3, 0.2), (0.14, 0.04, 0.26)), rl=((-0.1, 0.3, 0.2), (-0.16, 0.05, 0.3)))
    A.ball("gilt", x, y + 0.7, z - 0.3, 0.75, GD, 8, (1.1, 0.8, 0.9))
    for k in range(6):
        a = k * math.pi / 3 + 0.4
        with at(90 - math.degrees(a), x + 1.75 * math.cos(a), z + 1.35 * math.sin(a), y - 0.35):
            A.figure("gilt", 0, 0, 0, 1.15, GD * RN.uniform(0.9, 1.05), 0, 20 - 40 * (k % 2), la=((0.25, 0.75, 0.05), (0.3, 1.0, 0.1)), ll=((0.13, 0.28, 0.15), (0.2, 0.05, 0.05)), wings=0.35 if k % 2 else 0.0)
            A.ball("gilt", 0, 0.1, -0.1, 0.4, GD * 0.95, 6, (1.3, 0.6, 1.0))
    P = [(0.09, 0.0), (0.16, 4.0), (0.28, 8.0), (0.42, 11.0), (0.3, 12.3), (0.0, 13.0)]
    A.lat("water", P, C3(0.90, 0.94, 0.96), 7, x, z + 1.4, y)
    for k in range(9):
        a = k * 2 * math.pi / 9
        limb("water", (x + 0.25 * math.cos(a), y + 11.8, z + 1.4 + 0.25 * math.sin(a)), (x + 0.8 * math.cos(a), y + 6 + (k % 3), z + 1.4 + 0.8 * math.sin(a)), 0.13, 0.04, C3(0.90, 0.94, 0.96), 4)


def neptune(x, y, z):
    BZ = C3(0.30, 0.33, 0.29)
    A.figure("bronce", x, y + 1.5, z - 0.6, 2.7, BZ, 0, ra=((-0.2, 0.78, 0.0), (-0.24, 1.0, 0.1)), held="spear")
    for s in (-1, 0, 1):
        with at(s * 28, x + s * 2.0, z + 0.9 - abs(s) * 0.5, y + 0.3):
            limb("bronce", (0, 0.3, -0.9), (0, 0.9, 0.0), 0.42, 0.4, BZ, 7); limb("bronce", (0, 0.9, 0.0), (0, 1.75, 0.55), 0.36, 0.2, BZ, 7); limb("bronce", (0, 1.75, 0.5), (0, 1.5, 1.05), 0.2, 0.11, BZ, 6)
            for q in (-1, 1):
                limb("bronce", (q * 0.2, 0.8, 0.2), (q * 0.3, 1.0, 0.85), 0.12, 0.08, BZ, 5); limb("bronce", (q * 0.3, 1.0, 0.85), (q * 0.3, 0.6, 1.1), 0.08, 0.08, BZ, 5)
            limb("water", (0, 1.5, 1.05), (0, 0.2, 2.2), 0.05, 0.12, C3(0.88, 0.93, 0.95), 5)


# ── The palace ───────────────────────────────────────────────────────────────
def scrolls(u0, u1, y0, y1, w, seed=0, d=0.13, cell=0.12, c=None):
    """A trophy or cartouche of stucco between u0 and u1: an oval shield and curling sprays."""
    m, h, W = (u0 + u1) / 2, y1 - y0, u1 - u0
    q = np.random.default_rng(seed)
    caps = [(m, y0 + h * 0.4, m, y0 + h * 0.62, h * 0.24, h * 0.2, 1.0)]
    for s in (-1, 1):
        for a, r, k in ((0.12, 0.35, 0.75), (0.5, 0.42, 0.6), (0.85, 0.3, 0.5)):
            t = q.uniform(-0.1, 0.1)
            caps.append((m + s * W * 0.14, y0 + h * a, m + s * W * (r + 0.05), y0 + h * (a + t + 0.12), h * 0.11, h * 0.05, k))
            caps.append((m + s * W * r, y0 + h * (a + 0.12), m + s * W * (r - 0.1), y0 + h * min(0.95, a + 0.26), h * 0.06, h * 0.03, k))
    A.relief("plaster", u0, u1, y0, y1, w, ST if c is None else c, caps, d, cell)


def tall(u, w, y0, y1, arch=False, blind=True, bal=False):
    """A window of the main floor: moulded frame, blinds or glazing bars, a cornice or a scallop over it."""
    o = op(u, w, y0, y1 + (w / 2 if arch else 0), w / 2 if arch else 0)
    A.flat("plaster" if blind else "glass", A.shape(o, 0.0), GL if blind else C3(0.30, 0.34, 0.38), 0.015)
    band("plaster", o, 0.17, ST * 1.04, 0.13)
    for q in (0.0,) if blind else (-w / 6, w / 6):
        bx("plaster", u + q - 0.03, u + q + 0.03, y0, y1, 0, 0.05, ST, "xXZ")
    for q in ((0.72,) if blind else (0.25, 0.5, 0.75)):
        bx("plaster", u - w / 2, u + w / 2, y0 + (y1 - y0) * q - 0.03, y0 + (y1 - y0) * q + 0.03, 0, 0.05, ST, "yYZ")
    if arch:
        for a in (0.8, 1.57, 2.34):
            A.bar("plaster", (u, y1), (u + w / 2 * math.cos(a), y1 + w / 2 * math.sin(a)), 0.05, ST, 0.05)
        bx("plaster", u - 0.16, u + 0.16, y1 + w / 2 - 0.05, y1 + w / 2 + 0.42, 0, 0.24, ST * 1.05, "xXyYZ")
    else:
        A.cornice("plaster", u - w / 2 - 0.3, u + w / 2 + 0.3, y1 + 0.2, 0.2, 0.22, ST * 1.05, ends=True)
    bx("plaster", u - w / 2 - 0.25, u + w / 2 + 0.25, y0 - 0.18, y0, 0, 0.2, ST * 1.05, "xXyYZ")


def ground(u, w=0.95, y0=1.35, y1=2.95):
    o = op(u, w, y0, y1, 0)
    A.flat("glass", A.shape(o, 0.0), C3(0.15, 0.17, 0.2), 0.06); band("sillares", o, 0.16, SG * 1.1, 0.13)
    bx("plaster", u - 0.035, u + 0.035, y0, y1, 0, 0.1, ST, "xXZ"); bx("plaster", u - w / 2, u + w / 2, 2.35, 2.42, 0, 0.1, ST, "yYZ")
    bx("sillares", u - 0.16, u + 0.16, y1, y1 + 0.4, 0, 0.16, SG * 1.12, "xXyYZ")


def niche(u, y0, h, w=0.85, hh=1.75, k=0):
    o = op(u, w, y0, y0 + h, w / 2)
    A.recess("plaster", o, 0.22, SH, SH * 0.92, 0.24, pane=True); band("plaster", o, 0.13, ST * 1.03, 0.27)
    bx("plaster", u - w / 2 - 0.12, u + w / 2 + 0.12, y0 - 0.3, y0, 0, 0.42, ST * 1.03, "xXyYZ")
    with at(0, u, 0.24, y0):
        statue(0.0, 0, 0.0, hh, C3(0.88, 0.84, 0.77))


def order(u, w=0.36, r=0.235, y0=4.45, y1=7.6):
    """A column girt with bands, under its break of the entablature."""
    with at(0, u, w):
        bx("plaster", -r * 1.5, r * 1.5, 4.18, y0, -r * 1.5, r * 1.5, ST, "xXZY")
        A.lat("plaster", [(r * 1.4, y0), (r * 1.4, y0 + 0.08), (r * 1.05, y0 + 0.18), (r, y1 - 0.5)], ST * 1.02, 10)
        for q in (0.22, 0.47, 0.72):
            y = y0 + (y1 - y0) * q
            A.prism("plaster", r * 1.14, r * 1.14, y, y + 0.34, ST * 0.98, 10, caps="tb")
        A.lat("plaster", [(r * 0.95, y1 - 0.5), (r * 1.25, y1 - 0.4), (r * 1.05, y1 - 0.3), (r * 1.55, y1 - 0.1), (r * 1.3, y1 - 0.08)], ST * 0.95, 8)
        bx("plaster", -r * 1.5, r * 1.5, y1 - 0.08, y1, -r * 1.5, r * 1.5, ST * 1.03, "xXZyY")


def ressaut(u0, u1, d):
    """The entablature breaking forward over the columns."""
    for a, b, e in ((7.6, 7.72, 0.0), (7.72, 8.1, -0.05), (8.1, 8.3, 0.1), (8.3, 8.46, 0.26), (8.46, 8.6, 0.34)):
        bx("plaster", u0 - e, u1 + e, a, b, 0, d + e, ST * (1.03 if e >= 0 else 0.97), "xXZyY")


def railing(u0, u1, y, w, gold=True):
    """The wrought iron and gilding of a balcony."""
    for a, b, m in ((0.02, 0.1, 0), (0.86, 0.95, 0)):
        bx("hierro", u0, u1, y + a, y + b, w - 0.05, w + 0.05, IR, "yYzZ")
    n = max(2, int((u1 - u0) / 0.42))
    for i in range(n):
        u, r = u0 + (u1 - u0) * (i + 0.5) / n, (u1 - u0) / n / 2
        for s in (1, -1):
            for k in range(6):
                a, b = k * math.pi / 3, (k + 1) * math.pi / 3
                f = lambda t, q: (u + q * r * 0.95 * math.cos(t), y + 0.48 + q * 0.36 * math.sin(t), w + 0.02 * s)      # noqa: E731
                add("gilt" if gold else "hierro", [f(a, 1), f(b, 1), f(b, 0.72), f(a, 0.72)], GD if gold else IR, (0, 0, s))
        A.ball("gilt" if gold else "hierro", u, y + 0.48, w, 0.09, GD if gold else IR, 5)


def balcony(u, w, y, d, gold):
    bx("plaster", u - w / 2, u + w / 2, y - 0.2, y, 0, d, ST, "xXZyY")
    for s in (-1, 1):
        bx("plaster", *sorted((u + s * w * 0.36 - 0.12, u + s * w * 0.36 + 0.12)), y - 0.75, y - 0.2, 0, d * 0.6, ST * 0.95, "xXZy")
    railing(u - w / 2 + 0.05, u + w / 2 - 0.05, y, d - 0.06, gold)
    for s in (-1, 1):
        with at(s * 90, u + s * (w / 2 - 0.05), 0):
            railing(*((-d + 0.05, 0) if s > 0 else (0, d - 0.05)), y, 0, gold)


def eye(u, y, a, b, w=0.02, c=None):
    P = [(u + a * math.cos(t), y + b * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 15)[:-1]]
    Q = [(u + (a + 0.13) * math.cos(t), y + (b + 0.13) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 15)]
    A.flat("glass" if c is None else "plaster", P, C3(0.17, 0.19, 0.22) if c is None else c, w); A.strip("plaster", P + P[:1], Q, ST * 1.05, w + 0.08)


def atlas(u, y, w, h):
    A.figure("sillares", u, y, w, h, SG * 1.1, 0, la=((0.2, 0.83, 0.05), (0.1, 1.02, 0.1)), ra=((-0.2, 0.83, 0.05), (-0.1, 1.02, 0.1)), ll=((0.05, 0.3, 0.04), (0.03, 0.12, 0.02)), rl=((-0.05, 0.3, 0.04), (-0.03, 0.12, 0.02)))
    A.prism("sillares", 0.16, 0.3, y - 0.3, y + h * 0.42, SG * 1.05, 6, u, w)


def south_centre(L):
    for s in (-1, 1):
        tall(s * 2.2, 1.45, 4.7, 6.55, True)
        for u in (4.25, 3.45, 1.2):
            order(s * u)
        ressaut(*sorted((s * 3.05, s * 4.62)), 0.62); ressaut(*sorted((s * 0.85, s * 1.55)), 0.62)
        for u in (1.12, 3.32):
            atlas(s * u, 1.75, 0.35, 2.05)
    niche(0, 4.75, 2.65, 1.25, 2.1); A.lat("plaster", [(0.05, 0), (0.6, 0.25), (0.62, 0.3)], ST, 9, 0, 0.2, 6.9)
    for u in (-2.2, 0.0, 2.2):
        o = op(u, 1.45, GF, 3.35, 0.72)
        A.flat("hierro", A.shape(o, 0.0), C3(0.07, 0.06, 0.06), 0.07); band("sillares", o, 0.28, SG * 1.1, 0.12)
        for q in (-0.36, 0.36):
            for y in np.arange(0.6, 2.9, 0.42):
                A.disc("gilt", u + q, y, 0.13, GD, 0.1, 6)
            A.bar("gilt", (u + q, 0.4), (u + q, 2.95), 0.05, GD, 0.09)
        A.bar("gilt", (u, GF), (u, 3.2), 0.07, GD, 0.1); A.disc("gilt", u, 2.95, 0.22, GD, 0.11, 8)
        bx("sillares", u - 0.2, u + 0.2, 3.3, 3.85, 0, 0.35, SG * 1.12, "xXyYZ")
    for k in range(3):
        bx("losas", -3.8 + 0.25 * k, 3.8 - 0.25 * k, -0.4, 0.1 * (k + 1), 0, 1.3 - 0.35 * k, SG, "xXZY")
    bx("plaster", -4.5, 4.5, 3.88, 4.18, 0, 1.0, ST, "xXZyY")
    for a, b, d in ((-3.55, -1.55, 1.0), (-1.2, 1.2, 1.12), (1.55, 3.55, 1.0)):
        railing(a, b, 4.18, d)
    for u in (-3.75, -1.37, 1.37, 3.75):
        bx("plaster", u - 0.18, u + 0.18, 4.18, 5.2, 0.75, 1.12, ST * 1.03, "xXzZY")
    for s in (-1, 1):
        with at(s * 90, s * 3.9, 0):
            railing(*((-0.9, -0.05) if s > 0 else (0.05, 0.9)), 4.18, 0.0)
    # the attic: oval windows, winged figures, cornice; four women; the gable with the arms of Bavaria
    A.rect("plaster", -4.6, 4.6, COR, 10.3, ST, -0.1)
    for u in (-2.2, 0.0, 2.2):
        eye(u, 9.4, 0.5, 0.3, -0.08)
    for u, q in ((-1.15, 14), (1.15, -14)):
        with at(0, u, 0.35, COR + 0.05):
            A.figure("plaster", 0, 0, 0, 1.55, ST * 1.02, 0, q, wings=0.55, robe=True)
    for s in (-1, 1):
        for u in (3.45, 4.3):
            statue_at(s * u, COR + 0.05, 0.25, 1.35)
            bx("plaster", s * u - 0.3, s * u + 0.3, 10.68, 11.1, -0.95, -0.35, ST, "xXzZY"); statue_at(s * u, 11.1, -0.65, 1.75)
        with at(0, s * 2.45, -0.7, 0):
            vase(0, 12.0, 0, 0.95, ST * 1.02)
    G = [(-3.0, 10.68), (3.0, 10.68), (2.85, 11.2), (2.55, 11.45), (2.6, 11.95), (2.0, 12.1), (1.55, 12.45), (1.2, 12.95), (0.6, 13.15), (0.0, 13.25)]
    G = G + [(-u, y) for u, y in G[2:9][::-1]]
    A.flat("plaster", G, ST * 0.98, -0.25); add_back(G, -1.0)
    P = G[1:] + G[:1]
    for (a, b), (c, d) in zip(P, P[1:]):
        if b == d == 10.68:
            continue
        n = (d - b, a - c)
        add("plaster", [(a, b, 0.05), (c, d, 0.05), (c, d, -1.0), (a, b, -1.0)], ST * 1.04, (n[0], n[1], 0))
    H = [(u * 0.93, 10.68 + (y - 10.68) * 0.93) for u, y in G[1:]]
    A.strip("plaster", H + [(-3.0 * 0.93, 10.68)], list(G[1:]) + [G[0]], ST * 1.06, 0.05)
    scrolls(-2.5, 2.5, 10.75, 12.75, -0.2, 3, 0.34, 0.13)
    for s in (-1, 1):
        with at(0, s * 0.95, 0.1, 11.35):
            A.figure("plaster", 0, 0, 0, 1.7, ST * 1.03, 0, -s * 38, la=((0.2, 0.75, 0.0), (0.3, 0.9, 0.1)), wings=0.75, robe=True)
    A.ball("plaster", 0, 11.75, 0.1, 0.55, ST * 1.05, 10, (0.85, 1.05, 0.4)); A.lat("gilt", [(0.3, 0), (0.42, 0.25), (0.1, 0.45)], GD, 8, 0, 0.05, 12.45)
    A.prism("plaster", 0.6, 0.42, 13.1, 13.75, ST, 6, 0, -0.5)
    A.figure("plaster", 0, 13.75, -0.5, 2.1, ST * 1.02, 0, la=((0.2, 0.82, 0.0), (0.12, 1.05, 0.05)), ra=((-0.2, 0.82, 0.0), (-0.12, 1.05, 0.05)))
    A.ball("plaster", 0, 16.35, -0.5, 0.78, ST * 0.95, 12, (0.95, 1.1, 0.95))


def add_back(G, w):
    p2, tr = A.triangulate(G)
    for t in tr:
        add("plaster", [(p2[i][0], p2[i][1], w) for i in t], ST * 0.95, (0, 0, -1))


def statue_at(u, y, w, h):
    with at(0, u, w, y):
        A.figure("plaster", 0, 0, 0, h, C3(0.88, 0.84, 0.77), 0, la=((0.18, 0.62, 0.04), (0.1, 0.72 if int(u * 7) % 2 else 0.45, 0.12)), ra=((-0.18, 0.6, 0.0), (-0.16, 0.42, 0.05)), robe=True)


def palace():
    segs = list(A.sides(PLAN))
    for a, b, L in segs:
        mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        ax = abs(mx)
        with A.side(a, b):
            # the ground floor in deep courses, the string course, the main floor
            for i in range(9):
                y = FOUND if i == 0 else 0.45 * i - 0.05
                y1 = 0.36 if i == 0 else 0.45 * (i + 1) - 0.09
                A.rect("sillares", -L / 2 - 0.04, L / 2 + 0.04, y, y1, SG * RN.uniform(0.97, 1.03) * (0.9 if i == 0 else 1), 0.04); A.rect("sillares", -L / 2 - 0.01, L / 2 + 0.01, y1 - 0.06, y1 + 0.1, SG * 0.72, 0.01)
            A.rect("plaster", -L / 2, L / 2, 4.1, 7.75, ST * RN.uniform(0.985, 1.01), 0.0)
            if ax < 0.1 and mz > 14:
                south_centre(L)
            elif ax < 0.1:                                      # the bedroom wing to the north
                for u in (-3.3, 0.0, 3.3):
                    tall(u, 1.45, 4.55, 7.0, blind=False); ground(u); railing(u - 0.95, u + 0.95, 4.3, 0.45); bx("plaster", u - 1.0, u + 1.0, 4.12, 4.3, 0, 0.5, ST, "xXZyY")
                for u in (-5.2, -1.65, 1.65, 5.2):
                    bx("plaster", u - 0.33, u + 0.33, 4.2, 7.7, 0, 0.12, ST * 1.02, "xXZ"); bx("plaster", u - 0.4, u + 0.4, 7.25, 7.7, 0, 0.2, ST * 1.04, "xXZy")
                    for y in np.arange(4.5, 7.1, 0.55):
                        bx("plaster", u - 0.37, u + 0.37, y, y + 0.36, 0, 0.17, ST, "xXyYZ")
            elif mz > 13:                                       # the wings of the entrance front
                if L > 5:
                    tall(0, 1.35, 4.8, 6.75); ground(0); scrolls(-0.95, 0.95, 7.0, 7.65, 0.02, 5)
                    for u in (-2.0, 2.0):
                        niche(u, 4.85, 1.95, 0.8, 1.6); scrolls(u - 0.6, u + 0.6, 7.0, 7.65, 0.02, 7)
                    for u in (-2.75, -1.2, 1.2, 2.75):
                        for y in np.arange(4.35, 7.0, 0.5):
                            bx("plaster", u - 0.24, u + 0.24, y, y + 0.38, 0, 0.1, ST, "xXyYZ")
            elif abs(ax - 10.65) < 0.05 and L > 8:
                for u in (-2.6, 2.6):
                    tall(u, 1.35, 4.8, 7.0); ground(u)
                for u in (-4.6, 4.6, 0):
                    bx("plaster", u - 0.36, u + 0.36, 4.2, 7.7, 0, 0.1, ST * 1.02, "xXZ")
                    for y in np.arange(4.35, 7.4, 0.5):
                        bx("plaster", u - 0.4, u + 0.4, y, y + 0.36, 0, 0.15, ST, "xXyYZ")
            elif ax > 12 and L > 5:                                       # the rounded pavilions of the side fronts
                for u in (-1.95, 1.95):
                    tall(u, 1.3, 4.5, 6.6); ground(u); balcony(u, 1.75, 4.2, 0.65, False); scrolls(u - 0.7, u + 0.7, 7.0, 7.6, 0.02, 9)
                niche(0, 4.8, 2.4, 1.1, 1.85)
                for u in (-2.85, -0.98, 0.98, 2.85):
                    order(u, 0.22, 0.2)
                ressaut(-3.0, -2.6, 0.45); ressaut(2.6, 3.0, 0.45); ressaut(-1.2, 1.2, 0.45)
            elif L > 4 and mz < -11:
                tall(0, 1.3, 4.8, 7.0, blind=False); ground(0)
                for u in (-1.75, 1.75):
                    niche(u, 4.85, 1.95, 0.8, 1.6) if L > 4.5 else None
            elif L > 2.9 and mz > 0:
                tall(0, 1.1, 4.8, 6.9); ground(0)
            elif L > 2.2:
                tall(0, 0.95, 4.8, 6.9)
    A.mould("plaster", PLAN, [(0.0, 3.86), (0.14, 3.9), (0.14, 4.12), (0.0, 4.2)], ST * 1.02)
    A.mould("plaster", PLAN, [(0.0, 7.6), (0.1, 7.62), (0.1, 7.74), (0.02, 7.76), (0.02, 8.06), (0.14, 8.1), (0.14, 8.26), (0.4, 8.32), (0.44, COR), (0.0, COR)], ST * 1.03)
    for a, b, L in segs:                                        # modillions under the cornice
        with A.side(a, b):
            n = max(1, int(L / 0.42))
            for i in range(n):
                u = (i + 0.5) * L / n - L / 2
                bx("plaster", u - 0.08, u + 0.08, 8.14, 8.31, 0.12, 0.36, ST, "xXyZ")
    deck("lead", PLAN, COR + 0.02, LD * 1.5)
    ring = offset(PLAN, 0.2)
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        if (mz > 14.5 and abs(mx) < 4) or abs(mx) > 12 or mz < -11.8:
            continue
        balustrade([a, b], flat(COR), ST * 1.03)
    for x, z in ring:
        if z > -11.9 and z < 14:
            bx("plaster", x - 0.28, x + 0.28, COR, 9.6, z - 0.28, z + 0.28, ST * 1.03); vase(x, 9.6, z, 0.75, ST * 1.02) if abs(z) > 3 else None
    # attics: over the entrance, over the side pavilions and over the bedroom
    bx("plaster", -4.6, 4.6, COR, 10.3, 11.6, 14.65, ST, "xXz")
    A.mould("plaster", rect(-4.6, 4.6, 11.6, 14.65), [(0.0, 10.2), (0.12, 10.25), (0.3, 10.42), (0.34, 10.66), (0.0, 10.68)], ST * 1.04, top=ST)
    for s in (-1, 1):
        R = [(s * 8.4, -5.9), (s * 11.6, -5.9), (s * 12.35, -5.2), (s * 12.35, -0.5), (s * 11.6, 0.2), (s * 8.4, 0.2)]
        for a, b, L in A.sides(R):
            with A.side(a, b):
                A.rect("plaster", -L / 2, L / 2, COR, 10.2, ST)
                if L > 4 and abs(a[0]) > 12:
                    for u in (-1.5, 1.5):
                        eye(u, 9.4, 0.42, 0.28)
                    scrolls(-0.8, 0.8, 9.0, 10.15, 0.02, 11, 0.2)
                    for u in (-1.9, 1.9, -0.5, 0.5):
                        statue_at(u, 10.55, -0.35, 1.25)
        A.mould("plaster", R, [(0.0, 10.1), (0.1, 10.15), (0.26, 10.3), (0.3, 10.5), (0.0, 10.55)], ST * 1.04, top=ST * 0.95)
    N = rect(-5.65, 5.65, -15.25, -2.0)
    for a, b, L in A.sides(N):
        with A.side(a, b):
            A.rect("plaster", -L / 2, L / 2, COR, 10.5, ST)
            for u in np.linspace(-L / 2, L / 2, 4 if L < 12 else 5)[:-1] + L / (6 if L < 12 else 8):
                eye(u, 9.55, 0.75, 0.42, 0.03, ST * 0.88)
    A.mould("plaster", N, [(0.0, 10.4), (0.1, 10.45), (0.28, 10.6), (0.32, 10.82), (0.0, 10.85)], ST * 1.04, top=LD * 1.3)
    # roofs: standing seams on the bells, glazed ridge, iron stairs and the chimneys
    bell(0.0, -8.6, 5.3, 6.3, 10.85, 3.3, 2.9)
    for s in (-1, 1):
        bell(s * 8.2, -5.0, 3.6, 6.3, COR + 0.3, 4.3, 2.4)
    A.hip("lead", [(-10.2, 13.0), (10.2, 13.0), (10.2, 3.2), (-10.2, 3.2)], COR + 0.1, 1.6, LD * 1.15, inset=(4.5, 4.5))
    for x, z in ((6.3, 1.2), (6.3, -11.0), (10.2, 2.0)):
        for s in (-1, 1):
            X = s * x
            bx("plaster", X - 0.5, X + 0.5, COR, 14.9, z - 0.65, z + 0.65, ST); A.mould("plaster", rect(X - 0.5, X + 0.5, z - 0.65, z + 0.65), [(0.0, 14.5), (0.12, 14.6), (0.12, 14.75), (0.24, 14.85), (0.24, 15.05), (0.0, 15.1)], ST * 1.04, top=ST)
            bx("plaster", X - 0.33, X + 0.33, 15.1, 15.7, z - 0.45, z + 0.45, ST); bx("lead", X - 0.45, X + 0.45, 15.7, 15.8, z - 0.57, z + 0.57, LD)


def bell(cx, cz, ax, az, y0, h, D):
    """A swelling roof of dark sheet with its seams, flat on top with a low glazed pyramid."""
    P = [((ax - D * (1 - math.cos(t))), (az - D * (1 - math.cos(t))), y0 + h * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)]
    for k, ((a0, b0, ya), (a1, b1, yb)) in enumerate(zip(P, P[1:])):
        for s in (-1, 1):
            c = LD * (0.92 + 0.07 * k)
            add("lead", [(cx - a0, ya, cz + s * b0), (cx + a0, ya, cz + s * b0), (cx + a1, yb, cz + s * b1), (cx - a1, yb, cz + s * b1)], c, (0, 1 + k, 3 * s)); add("lead", [(cx + s * a0, ya, cz - b0), (cx + s * a0, ya, cz + b0), (cx + s * a1, yb, cz + b1), (cx + s * a1, yb, cz - b1)], c, (3 * s, 1 + k, 0))
            for q in (-0.6, -0.2, 0.2, 0.6):                    # the raised seams
                for (p, r, n) in (((cx + q * a0, ya, cz + s * b0), (cx + q * a1, yb, cz + s * b1), (0, 1, s)), ((cx + s * a0, ya, cz + q * b0), (cx + s * a1, yb, cz + q * b1), (s, 1, 0))):
                    d = 0.05
                    e = (d, 0) if n[0] == 0 else (0, d)
                    f = lambda v, g: (v[0] + g * e[0] + n[0] * 0.05, v[1] + 0.04, v[2] + g * e[1] + n[2] * 0.05)                 # noqa: E731
                    add("lead", [f(p, -1), f(p, 1), f(r, 1), f(r, -1)], LD * 1.7, n)
            for q in (-1, 1):
                limb("lead", (cx + s * a0, ya, cz + q * b0), (cx + s * a1, yb, cz + q * b1), 0.09, 0.09, LD * 1.5, 4)
    a, b, y = P[-1]
    R = rect(cx - a, cx + a, cz - b, cz + b)
    A.mould("lead", R, [(0.1, y - 0.1), (0.15, y + 0.05), (0.0, y + 0.12)], LD * 1.4)
    m = min(a, b)
    A.hip("lead", [(cx - a, cz + b), (cx + a, cz + b), (cx + a, cz - b), (cx - a, cz - b)] if a >= b else [(cx + a, cz + b), (cx + a, cz - b), (cx - a, cz - b), (cx - a, cz + b)], y + 0.1, m * 0.45, LD * 1.9, inset=(m, m))


def visitors():
    q = np.random.default_rng(6)
    cl = [C3(0.25, 0.33, 0.50), C3(0.62, 0.25, 0.28), C3(0.86, 0.84, 0.80), C3(0.3, 0.3, 0.33), C3(0.35, 0.55, 0.55), C3(0.75, 0.6, 0.35)]
    S = [(q.uniform(-8, 8), q.uniform(18, 26), 0.0) for _ in range(16)] + [(q.uniform(-17, 17), q.uniform(80, 85), L_P) for _ in range(7)] + [(q.uniform(-3, 5), q.uniform(140, 153), L_T2B) for _ in range(6)] + [(q.uniform(25, 47), 2.6, L_N) for _ in range(5)] + [(q.uniform(-6, 6), q.uniform(-18.6, -16.6), L_N) for _ in range(5)] + [(-10.2, q.uniform(42, 70), L_P) for _ in range(4)]
    for x, z, y in S:
        h = q.uniform(0.92, 1.06)
        with at(0, x, z, y + 0.02):
            limb("tela", (0, 0, 0), (0, 0.85 * h, 0), 0.12, 0.15, cl[int(q.integers(6))] * 0.7, 5); limb("tela", (0, 0.85 * h, 0), (0, 1.45 * h, 0), 0.18, 0.17, cl[int(q.integers(6))], 5)
            A.ball("tela", 0, 1.62 * h, 0, 0.12, C3(0.74, 0.58, 0.48), 5)
    for u in np.arange(-6.5, 6.6, 1.3):                         # the barrier of the queue
        A.prism("hierro", 0.04, 0.04, 0, 1.0, IR, 5, u, 18.0)
        if u < 6:
            limb("hierro", (u, 0.9, 18.0), (u + 1.3, 0.9, 18.0), 0.02, 0.02, IR, 3)
    for x in (-3.4, 4.3, -8.4, 9.3):                            # orange trees in tubs on the terraces
        for z, y in ((29.2, 0.0), (41.4, L_P), (110.3, L_T1), (138.6, L_T2B)):
            A.prism("teja", 0.32, 0.42, y, y + 0.7, C3(0.60, 0.33, 0.22), 8, x, z); limb("madera", (x, y + 0.7, z), (x, y + 1.6, z), 0.04, 0.03, C3(0.35, 0.28, 0.2), 4); A.clump(x, y + 1.95, z, 0.6, GR, int(abs(x) * 9 + z), 6, 0.8)


def lawns():
    m = lawn_grid()
    c = np.asarray(m.c)[m.f].mean(1)
    e = m.v[m.f]
    n = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0])
    g = (c[:, 2] > 0.45) & (np.abs(n[:, 1]) > 0.93 * np.linalg.norm(n, axis=1))
    for k, mat in ((g, "plaster"), (~g, "cesped")):
        u, r = np.unique(m.f[k], return_inverse=True)
        A.mesh(mat, Mesh(m.v[u], r.reshape(-1, 3), np.tile(np.array(GRAVEL) * 0.95, (len(u), 1)) if mat == "plaster" else np.minimum(np.asarray(m.c)[u], np.array(GRASS) * 1.12)))


def main():
    global GP
    plat = platforms()
    GP = garden_outline()
    gilt, water = [], []
    palace()
    route(plat + south_garden(gilt, water) + north_garden(gilt, water) + side_gardens(gilt, water))
    route(gilt); route(water)
    deck("cesped", rect(-10.6, 11.6, -46.0, -42.0), CASC_Y0 + 0.02, GRASS)
    lawns()
    route(park_trees() + grotto())
    visitors()
    save(QID, [[round(x, 1), round(z, 1)] for x, z in footprint()], vary=0.07, freq=0.05, plain=("gilt", "water", "glass", "tela"), join={"tela": "hierro", "glass": "hierro", "teja": "hierro", "losas": "sillares", "piedra": "sillares", "bronce": "hierro"})


if __name__ == "__main__":
    main()
