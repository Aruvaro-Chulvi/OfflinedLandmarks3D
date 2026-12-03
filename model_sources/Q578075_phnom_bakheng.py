"""
Phnom Bakheng (Q578075), Angkor, Siem Reap, Cambodia — the temple mountain on its hill, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the state temple of Yasodharapura, built c. 900 for King Yasovarman I (reigned 889–910); the
architect is not known. Public domain.

What is modelled:
- The hilltop: the levelled summit of the natural hill (about 65 m above the plain) as a height field, its
  earth and grass inside the enclosure, the forest floor outside it and the upper slopes going down about 30 m
  all round, with a lip of earth along the edge. The rest of the hill is Offlined's terrain, covered with forest
  by "surround" in meta.json.
- The laterite enclosure on the hilltop (OSM way 228284538, about 196 × 131 m, the pyramid set towards the west)
  with the ruined cruciform gopuras of the east and west and the smaller ones of the north and south.
- The pyramid: five sandstone tiers (76 m square at the base, 48 m at the top, 13 m high, 2.6 m each, with
  plinth and cornice mouldings), the raised top platform (30 m, OSM part way 618068976) and the four axial
  stairways in their projecting bays, a pair of seated lions on every tier and at the foot of each stairway.
- The five sanctuary towers on the top platform in quincunx (OSM ways 228284531–228284535: the central one 12 m
  across with its porches, the corner ones 7 m), their upper parts ruined.
- The 60 small sandstone towers on the tiers (12 on each tier: the corners and two flanking every stairway) and
  the 44 small brick towers round the foot of the pyramid on their laterite bases (OSM ways 228284486 …
  228284530), most of them ruined stumps; 109 towers in all, as built.
- The two libraries in the east court (OSM ways 228284536/7), ruined.
- The two old stairways down the hill: the east one on the axis of the temple (from the east gopura along the
  spur, then down the slope to the plain by the road) and the north one (OSM ways 401650599 and 401650597), with
  a pair of lions at the foot of each. Trees on the hilltop (simple tropical trees).
- Not modelled: carvings, the modern wooden stairs and platforms of the World Monuments Fund works, the visitor
  path that winds up the hill, the Nandi pavilion and the small shrine pedestals in the courts, the lower part
  of the hill (Offlined's terrain).

Measurements (see meta.json for the sources):
- OpenStreetMap: the building relation 6945341 (outline way 618068981: 76.4 × 71.9 m; tiers ways 618068980 …
  618068976: 69 × 65, 62 × 57, 54 × 51, 47 × 43, 30 × 29 m), the five sanctuaries (ways 228284531–228284535),
  the small towers round the foot (ring of about 97 × 92 m), the libraries, the enclosure (way 228284538), the
  axial steps (ways 618343724–618343729) and the old stairways down the hill (401650597, 401650599 north).
  The tiers in OSM are drawn a few metres off centre and about 7 % shorter north–south: the pyramid is made
  square and concentric with the quincunx (76 m base, the published figure), the plan symmetric.
- Heights: the pyramid 13 m (five tiers of 2.6 m; Freeman & Jacques), the top platform 1.6 m. Estimated
  (±20–30 %) on the Commons photos: the remaining height of the sanctuaries (central about 11 m, corner towers
  about 9 m above the platform), the tier towers (4–6.5 m), the brick towers (stumps of 1.5–3 m, a few up to
  7 m), the libraries (5 m), the enclosure wall (1.4 m) and the gopuras.
- The hill: from SRTM (Terrain Tiles, through tools/terrain.py): the summit levelled in a rectangle of about
  140 × 215 m with a spur to the east, the slopes falling ~10 m in the first 30 m and ~23 m in 60 m; profiles
  of the two stairways (east: −2 m at 150 m from the centre, −22 m at 240 m, −41 m at 345 m; north: −15 m at
  110 m, −30 m at 155 m, −50 m at 230 m). SRTM is a surface model (trees and the temple included): ±10 m.

Colours: dark grey sandstone with lichen, red-brown laterite, orange-red brick, red-brown earth of the courts.

Axes (docs/MODEL_SPEC.md): +Y up, the main (east) front faces +Z (heading 90°), +X points north. Origin at the
centre of the central sanctuary (OSM way 228284531), y = 0 the levelled summit (the court east of the pyramid).

    python model_sources/Q578075_phnom_bakheng.py   -> models/Q578075/model.glb (+ triangles and footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, extrude, crumple, noise3, fbm, sstep, write_glb  # noqa: E402

rng = np.random.default_rng(900)
QID = "Q578075"

# ── Colours ─────────────────────────────────────────────────────────────
SAND = (0.52, 0.50, 0.45)              # grey sandstone of Bakheng
SAND_L = (0.62, 0.59, 0.52)            # sunlit mouldings, treads
SAND_O = (0.60, 0.53, 0.42)            # ochre sandstone
SAND_D = (0.28, 0.27, 0.24)            # doors, shadowed openings
LAT = (0.55, 0.36, 0.25)               # laterite
LAT_D = (0.45, 0.30, 0.22)
BRICK = (0.62, 0.38, 0.27)
BRICK_D = (0.50, 0.31, 0.23)
EARTH = (0.60, 0.47, 0.35)             # red-brown earth of the courts
GRASS = (0.45, 0.52, 0.28)
FLOOR = (0.31, 0.34, 0.19)             # forest floor
LIP = (0.42, 0.34, 0.25)
TREES = [(0.18, 0.33, 0.15), (0.22, 0.38, 0.17), (0.16, 0.29, 0.14), (0.26, 0.41, 0.19), (0.20, 0.35, 0.13)]
TRUNK = (0.40, 0.35, 0.28)

# ── Plan (model axes: x north, z east) ──────────────────────────────────
TIER_H = 2.6
A = [38.0 - 3.5 * i for i in range(5)]          # half-widths of the five tiers: 38, 34.5, 31, 27.5, 24
TOP = 5 * TIER_H                                 # top of the fifth tier: 13 m
PLAT, PLAT_H = 15.0, 1.6                         # the raised top platform (half-width, height)
STAIR_W = 4.4                                    # the axial stairways
BAY = 4.2                                        # half-width of the stair bays
ENC_X, ENC_Z0, ENC_Z1 = 64.5, -91.5, 104.0       # the enclosure (centre line of the wall)
RING_X, RING_Z = 46.0, 48.5                      # the ring of brick towers round the foot


# ── Helpers ─────────────────────────────────────────────────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def sq(h):
    return rect(-h, h, -h, h)


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    a = sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))
    return P if a > 0 else P[::-1]


def cross_ring(cx, cz, lx, lz, wx, wz):
    """A cross: a bar along x (half-length lx, half-width wz) and a bar along z (half-length lz, half-width wx)."""
    P = [(wx, lz), (-wx, lz), (-wx, wz), (-lx, wz), (-lx, -wz), (-wx, -wz), (-wx, -lz), (wx, -lz), (wx, -wz),
         (lx, -wz), (lx, wz), (wx, wz)]
    return ccw([(cx + x, cz + z) for x, z in P])


def redent(cx, cz, h, r):
    return cross_ring(cx, cz, h, h, h - r, h - r)


def loft(r0, y0, r1, y1, c, top=False):
    """Side surface between two rings with the same number of points, and a top cap."""
    r0, r1 = ccw(r0), ccw(r1)
    n = len(r0)
    v, f = [], []
    for i in range(n):
        j = (i + 1) % n
        o = len(v)
        v += [(r0[i][0], y0, r0[i][1]), (r0[j][0], y0, r0[j][1]), (r1[j][0], y1, r1[j][1]), (r1[i][0], y1, r1[i][1])]
        f += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    ms = [Mesh(v, f, c)]
    if top:
        ms.append(cap(r1, y1, c))
    return merge(ms)


def bud(t):
    t = np.clip(t, 0, 1)
    return (1 - t ** 2.1) ** 0.6 * (1 + 0.10 * np.sin(math.pi * t))


def prasat(cx, cz, y0, y1, w0, ntier=6, c=SAND, finial=True, trunc=1.0, antefix=True):
    """A Khmer tower (as in Q43473 Angkor Wat): tiers of a redented plan along a lotus-bud profile, antefixes on
    every ledge, a lotus finial. trunc < 1 stops it lower (a ruined tower)."""
    ms = []
    H = y1 - y0
    body = 0.9 * H
    for i in range(ntier):
        t0, t1 = i / ntier, (i + 0.72) / ntier
        if t0 >= trunc:
            break
        wa, wb = w0 * bud(t0), w0 * bud(t1) * 0.96
        ya, yb = y0 + body * t0, y0 + body * t1
        yc = y0 + body * (i + 1) / ntier
        ms.append(loft(redent(cx, cz, wa, wa * 0.24), ya, redent(cx, cz, wb, wb * 0.24), yb, c))
        wl = wb * 1.04
        ms.append(loft(redent(cx, cz, wl, wl * 0.24), yb, redent(cx, cz, wl, wl * 0.24), yc, SAND_L if i % 2 else c,
                       top=True))
        if antefix:
            a = wl * 0.92
            hh = (yc - yb) * 1.9 + 0.2
            r = max(0.14, wl * 0.11)
            for px, pz in ((a, a), (-a, a), (a, -a), (-a, -a), (0, wl), (0, -wl), (wl, 0), (-wl, 0)):
                ms.append(cyl(r, 0.0, hh, c, seg=4, caps=False).R(0, math.pi / 4, 0).T(cx + px, yc, cz + pz))
    if finial and trunc >= 1.0:
        wt = w0 * bud(0.97)
        ms.append(lathe([(wt * 0.9, y0 + body), (wt * 1.05, y0 + body + 0.3 * (H - body)),
                         (wt * 0.5, y0 + body + 0.7 * (H - body)), (0.05, y1)], SAND_L, seg=8).T(cx, 0, cz))
    elif trunc < 1.0:
        k = min(ntier, int(math.ceil(trunc * ntier)))
        wl = w0 * bud((k - 1 + 0.72) / ntier) * 0.96 * 1.04
        ms.append(cap(redent(cx, cz, wl * 0.8, wl * 0.2), y0 + body * k / ntier + 0.01, SAND_D))
    return ms


def turn(ms, ang):
    """Rotate meshes built for the east (+z) side to another side: 0 east, pi/2 north, pi west, -pi/2 south."""
    return [m.copy().R(0, ang, 0) for m in ms]


SIDES = (0.0, math.pi / 2, math.pi, -math.pi / 2)


def lion(scale=1.0, c=SAND):
    """A seated guardian lion facing +z, on the ground at the origin (about 1.5 m tall at scale 1)."""
    s = scale
    ms = [B(-0.30 * s, 0.30 * s, 0.0, 0.55 * s, -0.55 * s, 0.05 * s, c),                 # haunches
          B(-0.26 * s, 0.26 * s, 0.0, 1.00 * s, -0.10 * s, 0.30 * s, c),                 # chest and front legs
          B(-0.10 * s, 0.10 * s, 0.0, 0.20 * s, 0.25 * s, 0.50 * s, c),                  # paws
          B(-0.31 * s, 0.31 * s, 0.85 * s, 1.40 * s, -0.12 * s, 0.32 * s, SAND_L),       # mane
          B(-0.20 * s, 0.20 * s, 0.92 * s, 1.30 * s, 0.30 * s, 0.55 * s, c),             # face
          B(-0.12 * s, 0.12 * s, 0.95 * s, 1.10 * s, 0.55 * s, 0.66 * s, SAND_D)]        # open jaws
    return merge(ms)


def lion_on(x, y, z, ang, scale=1.0, plinth=0.35):
    ms = [B(-0.45 * scale, 0.45 * scale, -0.3, plinth, -0.7 * scale, 0.7 * scale, SAND_L)]
    ms.append(lion(scale).T(0, plinth, 0))
    return [m.R(0, ang, 0).T(x, y, z) for m in ms]


# ── The hill ────────────────────────────────────────────────────────────
PLATEAU = (-70.0, 70.0, -100.0, 116.0)          # levelled summit
SPUR = (-26.0, 26.0, 116.0, 166.0)              # the east spur, falling 3 m

GROUND_AT = (0.0, 55.0)                         # meta.json ground_at: the east court


def _terrain():
    """The relief of the area (models/Q578075/terrain.json, from tools/terrain.py: SRTM through Terrain Tiles), as
    a function of model (x, z) giving the height above y = 0 (the terrain at GROUND_AT, as Offlined sets it).
    None if the file is not there yet (then an analytic hill is used)."""
    f = ROOT / "models" / QID / "terrain.json"
    if not f.exists():
        return None
    from review_ground import load_terrain
    _, at = load_terrain(f.parent)
    base = float(at(GROUND_AT[1], GROUND_AT[0]))           # heading 90°: east = z, north = x
    return lambda X, Z: np.nan_to_num(at(Z, X), nan=-60.0) - base


TER = _terrain()


def prof(table, d):
    ds, ys = zip(*table)
    return np.interp(d, ds, ys)


def rdist(X, Z, r):
    x0, x1, z0, z1 = r
    dx = np.maximum(np.maximum(x0 - X, X - x1), 0)
    dz = np.maximum(np.maximum(z0 - Z, Z - z1), 0)
    return np.hypot(dx, dz)


def fall(s):
    """Height below the edge of the summit at s metres out: a rounded shoulder, then a 0.42 slope."""
    return -0.42 * (s - 6.0 * (1 - np.exp(-s / 6.0)))


def slope(X, Z):
    """The hill without the stairways: the levelled summit at y = 0, then the relief of the area (blended over
    the first 14 m), never above the summit."""
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    s = rdist(X, Z, PLATEAU)
    if TER is None:
        ya = fall(s)
        yb = -3.0 * np.clip((Z - SPUR[3] + 50.0) / 50.0, 0, 1) + fall(rdist(X, Z, SPUR))
        return np.maximum(ya, yb)
    return np.clip(s / 14.0, 0, 1) * np.minimum(TER(X, Z), 0.0)


def stair_table(along_z, d0, d1):
    """Profile of an old stairway along an axis: the ground under it, smoothed and always going down."""
    ds = np.arange(d0, d1 + 0.01, 5.0)
    xz = (np.zeros_like(ds), ds) if along_z else (ds, np.zeros_like(ds))
    y = slope(*xz)
    y = np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    y[0] = 0.0
    y = np.minimum.accumulate(np.minimum(y, 0.0))
    return [(float(d), float(v)) for d, v in zip(ds, y)]


# the old stairways (distance along the axis from the centre, height): east from the east gopura to the plain by
# the road, north from the north gopura (OSM ways 401650599, 401650597)
EAST = stair_table(True, ENC_Z1, 345.0)
NORTH = stair_table(False, ENC_X, 235.0)


def hill(X, Z):
    y = slope(X, Z)
    y = y + 0.6 * (fbm(np.stack([X, np.zeros_like(X), Z], -1).reshape(-1, 3), 0.03, 5, 2).reshape(X.shape) - 0.5) *         np.clip(rdist(X, Z, PLATEAU) / 10.0, 0, 1)
    # the slots of the two stairways
    for table, along_z, w in ((EAST, True, STAIR_W), (NORTH, False, STAIR_W)):
        d, lat = (Z, np.abs(X)) if along_z else (X, np.abs(Z))
        on = (d >= table[0][0]) & (d <= table[-1][0] + 2)
        ys = prof(table, d) - 0.35 + np.maximum(lat - (w / 2 + 0.8), 0) * 0.9
        y = np.where(on, np.minimum(y, ys), y)
    return y


def hill_ground():
    """The summit and the upper slopes as one height field (4 m cells) down to about −31 m, with an earth lip."""
    c = 4.0
    xs = np.arange(-152.0, 152.0 + 0.1, c)
    zs = np.arange(-204.0, 264.0 + 0.1, c)
    X, Z = np.meshgrid(xs, zs)
    Y = hill(X, Z)
    nx, nz = len(xs), len(zs)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    keep_v = (Y.ravel() >= -31.0)
    F = []
    for j in range(nz - 1):
        for i in range(nx - 1):
            a = j * nx + i
            q = (a, a + nx, a + 1, a + nx + 1)
            if all(keep_v[k] for k in q):
                F += [(a, a + nx, a + 1), (a + 1, a + nx, a + nx + 1)]
    F = np.array(F)
    # colours: earth and grass inside the enclosure, forest floor outside
    n = fbm(V, 0.05, 17, 3)
    inside = (np.abs(V[:, 0]) < ENC_X) & (V[:, 2] > ENC_Z0) & (V[:, 2] < ENC_Z1)
    col = np.where(inside[:, None],
                   np.array(EARTH) * (1 - sstep(0.45, 0.7, n))[:, None] + np.array(GRASS) * sstep(0.45, 0.7, n)[:, None],
                   np.array(FLOOR) * (0.85 + 0.3 * n)[:, None])
    near = rdist(V[:, 0], V[:, 2], (-ENC_X - 6, ENC_X + 6, ENC_Z0 - 6, ENC_Z1 + 6))
    edge = np.clip(1 - near / 6.0, 0, 1) * (~inside)
    col = col * (1 - edge[:, None] * 0.6) + np.array(EARTH) * 0.85 * edge[:, None] * 0.6
    ground = Mesh(V, F, np.clip(col, 0, 1))
    # the lip: the boundary edges of the kept cells, a wall of earth 7 m down
    from collections import Counter
    cnt = Counter()
    for a, b, cc in F:
        for e in ((a, b), (b, cc), (cc, a)):
            cnt[tuple(sorted(e))] += 1
    lv, lf = [], []
    for a, b, cc in F:
        for p, q in ((a, b), (b, cc), (cc, a)):
            if cnt[tuple(sorted((p, q)))] == 1:
                o = len(lv)
                P, Q = V[p], V[q]
                lv += [P, Q, Q - (0, 7.0, 0), P - (0, 7.0, 0)]
                lf += [(o, o + 3, o + 1), (o + 1, o + 3, o + 2)]
    lipm = Mesh(np.array(lv), np.array(lf), LIP)
    # turn the lip outwards: compare with the direction away from the summit
    Vl, Fl = lipm.v, lipm.f
    nr = np.cross(Vl[Fl[:, 1]] - Vl[Fl[:, 0]], Vl[Fl[:, 2]] - Vl[Fl[:, 0]])
    cen = Vl[Fl].mean(1)
    out = cen - np.array([0.0, 0.0, 10.0])
    out[:, 1] = 0
    flip = np.einsum("ij,ij->i", nr, out) < 0
    Fl[flip] = Fl[flip][:, ::-1]
    return ground, lipm


def hill_stair(table, along_z, w=STAIR_W, step=0.3):
    """An old stone stairway down the hill following a profile: treads of sandstone on a laterite bed."""
    ms = []
    d0, d1 = table[0][0], table[-1][0]
    ds = np.arange(d0, d1 + 0.01, 0.5)
    yq = np.round(prof(table, ds) / step) * step
    i = 0
    while i < len(ds) - 1:
        j = i
        while j + 1 < len(ds) - 1 and yq[j + 1] == yq[i]:
            j += 1
        a, b, y = ds[i], ds[j + 1], yq[i]
        for y0, y1, c in ((y - 3.5, y - 0.22, LAT), (y - 0.22, y, SAND_L)):
            if along_z:
                ms.append(B(-w / 2, w / 2, y0, y1, a, b + 0.02, c))
            else:
                ms.append(B(a, b + 0.02, y0, y1, -w / 2, w / 2, c))
        i = j + 1
    # side kerbs of laterite blocks along the flights
    for s in (-1, 1):
        for k in range(len(table) - 1):
            (da, ya), (db, yb) = table[k], table[k + 1]
            p0 = (s * (w / 2 + 0.35), ya + 0.25, da) if along_z else (da, ya + 0.25, s * (w / 2 + 0.35))
            p1 = (s * (w / 2 + 0.35), yb + 0.25, db) if along_z else (db, yb + 0.25, s * (w / 2 + 0.35))
            ms.append(tube([p0, p1], 0.42, LAT_D, seg=4))
    # the pair of lions at the foot, looking down the stairway
    dE, yE = table[-1]
    ang = 0.0 if along_z else math.pi / 2
    for s in (-1, 1):
        if along_z:
            ms += lion_on(s * (w / 2 + 1.6), yE, dE - 1.0, ang, 1.5, 0.6)
        else:
            ms += lion_on(dE - 1.0, yE, s * (w / 2 + 1.6), ang, 1.5, 0.6)
    return ms


# ── Enclosure, gopuras, libraries ───────────────────────────────────────
def enclosure():
    ms = []
    t, h = 0.6, 1.4
    gx, gz = 9.0, 4.0                                # gaps: gopuras of the east/west, north/south

    def wall(p0, p1):
        (x0, z0), (x1, z1) = p0, p1
        if abs(x1 - x0) < 1e-6:
            ms.append(B(x0 - t, x0 + t, -1.5, h, min(z0, z1), max(z0, z1), LAT))
        else:
            ms.append(B(min(x0, x1), max(x0, x1), -1.5, h, z0 - t, z0 + t, LAT))
    # east and west sides (along x), gap at x = 0
    for z in (ENC_Z0, ENC_Z1):
        wall((-ENC_X - t, z), (-gx, z)); wall((gx, z), (ENC_X + t, z))
    # north and south sides (along z), gap at z = 0
    for x in (-ENC_X, ENC_X):
        wall((x, ENC_Z0 + t), (x, -gz)); wall((x, gz), (x, ENC_Z1 - t))
    # gopuras, ruined: a laterite base, sandstone walls standing 1–2.5 m, the dark rubble of the fallen roof
    for z in (ENC_Z0, ENC_Z1):
        ring = cross_ring(0.0, z, 9.5, 7.5, 3.6, 3.4)
        ms.append(extrude(ring, -1.5, 0.8, LAT, top_c=LAT_D))
        inner = cross_ring(0.0, z, 8.3, 6.3, 2.6, 2.4)
        ms.append(extrude(inner, 0.8, 2.6, SAND, top_c=SAND_D))
        for s in (-1, 1):
            ms.append(B(-1.0, 1.0, 0.8, 2.3, z + s * 6.3, z + s * 6.35, SAND_D))       # doorways
        ms.append(B(-2.0, 2.0, 0.0, 0.8, z + (8.6 if z > 0 else -8.6) - 1.1, z + (8.6 if z > 0 else -8.6) + 1.1, SAND_L))
    for x in (-ENC_X, ENC_X):
        ring = cross_ring(x, 0.0, 5.0, 6.5, 2.8, 2.5)
        ms.append(extrude(ring, -1.5, 0.7, LAT, top_c=LAT_D))
        ms.append(extrude(cross_ring(x, 0.0, 4.0, 5.4, 2.0, 1.7), 0.7, 2.0, SAND, top_c=SAND_D))
    return ms


def libraries():
    """The two libraries of the east court (OSM ways 228284536/7), opening to the west; ruined roofs."""
    ms = []
    for sx in (-1, 1):
        cx, cz = sx * 21.5, 82.0
        ms.append(extrude(rect(cx - 4.0, cx + 4.0, cz - 5.0, cz + 5.0), -1.0, 0.9, LAT, top_c=LAT_D))
        body = rect(cx - 3.2, cx + 3.2, cz - 4.1, cz + 4.1)
        ms.append(extrude(body, 0.9, 4.2, BRICK, top=False))
        ms.append(loft(body, 4.2, rect(cx - 2.6, cx + 2.6, cz - 3.5, cz + 3.5), 4.9, BRICK_D, top=False))
        ms.append(cap(rect(cx - 2.6, cx + 2.6, cz - 3.5, cz + 3.5), 4.9, SAND_D))
        ms.append(B(cx - 0.8, cx + 0.8, 0.9, 3.1, cz - 4.18, cz - 4.1, SAND_D))           # west door
        ms.append(B(cx - 1.1, cx + 1.1, 0.0, 0.9, cz - 6.2, cz - 5.0, LAT))               # its step
        for s in (-1, 1):                                                                # vents
            ms.append(B(cx + s * 3.22 - 0.05, cx + s * 3.22 + 0.05, 2.4, 3.2, cz - 1.0, cz + 1.0, SAND_D))
    return ms


# ── The pyramid ─────────────────────────────────────────────────────────
def pyramid():
    ms = []
    for i, a in enumerate(A):
        y0, y1 = i * TIER_H, (i + 1) * TIER_H
        yb = -3.0 if i == 0 else y0
        ms.append(extrude(sq(a + 0.35), yb, y0 + 0.45, SAND, top=False))                   # plinth moulding
        ms.append(loft(sq(a + 0.35), y0 + 0.45, sq(a), y0 + 0.75, SAND_L))
        ms.append(extrude(sq(a), y0 + 0.75, y1 - 0.55, SAND_O if i % 2 else SAND, top=False))
        ms.append(loft(sq(a), y1 - 0.55, sq(a + 0.25), y1 - 0.3, SAND_L))                   # cornice
        ms.append(extrude(sq(a + 0.25), y1 - 0.3, y1, SAND, top_c=SAND_L))
        # band of small false windows / niches under the cornice, in each face
        for ang in SIDES:
            for u in (-0.62, -0.38, 0.38, 0.62):
                ms += turn([B(u * a - 0.5, u * a + 0.5, y0 + 0.95, y1 - 0.8, a - 0.02, a + 0.06, SAND_D)], ang)
    # the raised top platform, redented, with its own mouldings
    ring = redent(0.0, 0.0, PLAT, 1.2)
    ms.append(extrude(ring, TOP - 0.3, TOP + PLAT_H - 0.3, SAND))
    ms.append(loft(ring, TOP + PLAT_H - 0.3, redent(0.0, 0.0, PLAT + 0.2, 1.25), TOP + PLAT_H, SAND_L, top=True))
    return ms


def stairway_east():
    """The east stairway in its bay (built for +z, turned for the other sides): one steep flight from the ground
    to the top tier, the stepped cheeks of the bay and a pair of lions on every tier; the short flight up the top
    platform."""
    ms = []
    d_out = A[0] + 3.5                                       # foot of the stairs: 41.5 m from the centre
    n = 44
    for k in range(n):                                       # 44 steps of 0.295 m
        ya = TOP * (k + 1) / n
        za = d_out - (d_out - A[4]) * k / n
        ms.append(B(-STAIR_W / 2, STAIR_W / 2, -1.5 if k == 0 else TOP * k / n - 0.6, ya, A[4] - 0.5, za, SAND_L if k % 2 else SAND))
    # cheeks: for every tier a block of the bay reaching 3.5 m out from the tier face
    for i, a in enumerate(A):
        y0, y1 = i * TIER_H, (i + 1) * TIER_H
        for s in (-1, 1):
            xa, xb = sorted((s * STAIR_W / 2, s * BAY))
            ms.append(B(xa, xb, -1.5 if i == 0 else y0, y1, A[4] - 0.5, a + 3.5, SAND))
            ms.append(B(xa - 0.1, xb + 0.1, y1 - 0.25, y1 + 0.05, a + 0.4, a + 3.6, SAND_L))
            # the lions of this tier, on the outer end of the cheek, looking out
            ms += lion_on(s * (STAIR_W / 2 + 0.95), y1, a + 2.6, 0.0, 1.0, 0.25)
    # lions at the foot
    for s in (-1, 1):
        ms += lion_on(s * (STAIR_W / 2 + 1.0), 0.0, d_out + 1.2, 0.0, 1.15, 0.4)
    # flight up the top platform
    for k in range(6):
        ms.append(B(-2.0, 2.0, TOP - 0.3, TOP + PLAT_H * (k + 1) / 6, PLAT - 0.5, PLAT + 2.2 - 2.2 * k / 6, SAND_L))
    return ms


def sanctuaries():
    """The quincunx on the top platform (OSM ways 228284531–228284535), the upper parts ruined."""
    ms = []
    y0 = TOP + PLAT_H
    # central sanctuary: redented cella with four porches, the tower kept to its lower tiers
    cw = 4.6
    ms.append(extrude(redent(0, 0, cw, 1.0), y0 - 0.2, y0 + 0.8, SAND_L))
    ms.append(extrude(redent(0, 0, cw - 0.3, 0.9), y0 + 0.8, y0 + 6.2, SAND_O, top=False))
    ms.append(loft(redent(0, 0, cw - 0.3, 0.9), y0 + 6.2, redent(0, 0, cw, 1.0), y0 + 6.7, SAND_L, top=True))
    for ang in SIDES:
        por = [B(-1.5, 1.5, y0 - 0.2, y0 + 4.6, cw - 0.5, cw + 1.4, SAND),
               B(-1.7, 1.7, y0 + 4.6, y0 + 5.0, cw - 0.5, cw + 1.6, SAND_L),
               B(-0.75, 0.75, y0 + 0.3, y0 + 3.4, cw + 1.4, cw + 1.48, SAND_D)]
        ms += turn(por, ang)
    ms += prasat(0, 0, y0 + 6.7, y0 + 15.0, cw - 0.6, ntier=6, c=SAND, trunc=0.25)
    # corner sanctuaries
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = sx * 10.0, sz * 10.0
            w = 3.0
            ms.append(extrude(redent(cx, cz, w + 0.4, 0.8), y0 - 0.2, y0 + 0.7, SAND_L))
            ms.append(extrude(redent(cx, cz, w, 0.7), y0 + 0.7, y0 + 4.6, SAND, top=False))
            ms.append(loft(redent(cx, cz, w, 0.7), y0 + 4.6, redent(cx, cz, w + 0.3, 0.75), y0 + 5.0, SAND_L, top=True))
            ms.append(B(cx - 0.6, cx + 0.6, y0 + 0.7, y0 + 3.0, cz + w + 0.02, cz + w + 0.1, SAND_D))    # east door
            ms.append(B(cx - 1.1, cx + 1.1, y0 - 0.2, y0 + 3.6, cz + w - 0.3, cz + w + 0.6, SAND))
            trunc = 0.55 if sx == sz else 0.4
            ms += prasat(cx, cz, y0 + 5.0, y0 + 13.5, w - 0.3, ntier=5, c=SAND, trunc=trunc)
    return ms


def tier_towers():
    """Twelve small towers on every tier: the corners and two flanking each stairway."""
    ms = []
    for i in range(5):
        y = (i + 1) * TIER_H
        c = (A[i] - 1.8) if i < 4 else (A[4] - 2.0)
        pos = [(sx * c, sz * c) for sx in (-1, 1) for sz in (-1, 1)]
        for s in (-1, 1):
            pos += [(s * 10.2, c), (s * 10.2, -c), (c, s * 10.2), (-c, s * 10.2)]
        for (x, z) in pos:
            w = 1.25 if i < 4 else 1.45
            r = rng.random()
            body = rng.uniform(1.6, 2.1)
            ms.append(extrude(redent(x, z, w + 0.2, 0.35), y - 0.1, y + 0.35, SAND_L))
            ms.append(extrude(redent(x, z, w, 0.3), y + 0.35, y + 0.35 + body, SAND, top=r < 0.25))
            # the door, on the face looking out of the pyramid (towers face away from the centre)
            if abs(z) >= abs(x):
                zf = z + math.copysign(w + 0.02, z)
                ms.append(B(x - 0.35, x + 0.35, y + 0.4, y + 0.35 + body * 0.75, zf - 0.04, zf + 0.04, SAND_D))
            else:
                xf = x + math.copysign(w + 0.02, x)
                ms.append(B(xf - 0.04, xf + 0.04, y + 0.4, y + 0.35 + body * 0.75, z - 0.35, z + 0.35, SAND_D))
            if r >= 0.25:                                   # roof tiers, whole or broken
                top = y + 0.35 + body + rng.uniform(2.4, 3.8)
                tr = 1.0 if r > 0.7 else rng.uniform(0.4, 0.75)
                ms += prasat(x, z, y + 0.35 + body, top, w * 0.95, ntier=4, c=SAND, trunc=tr, antefix=False)
            else:
                ms.append(cap(redent(x, z, w * 0.8, 0.25), y + 0.36 + body, SAND_D))
    return ms


def brick_towers():
    """The 44 small brick towers round the foot of the pyramid on laterite bases (four corners and ten on every
    side, the middle of each side left free for the stairway); most stand as stumps."""
    ms = []
    pos = [(sx * RING_X, sz * RING_Z) for sx in (-1, 1) for sz in (-1, 1)]
    for off in (11.5, 18.5, 25.5, 32.5, 39.5):          # along the east and west rows (x)
        for s in (-1, 1):
            pos += [(s * off, RING_Z), (s * off, -RING_Z)]
    for off in (12.0, 19.5, 27.0, 34.5, 42.0):          # along the north and south rows (z)
        for s in (-1, 1):
            pos += [(RING_X, s * off), (-RING_X, s * off)]
    # shared laterite bases: groups of two or three along each row
    for s in (-1, 1):
        for (a, b) in ((9.0, 21.0), (23.0, 42.0)):
            ms.append(B(a * s if s > 0 else -b, b if s > 0 else -a, -1.0, 0.8, RING_Z - 2.9, RING_Z + 2.9, LAT))
            ms.append(B(a * s if s > 0 else -b, b if s > 0 else -a, -1.0, 0.8, -RING_Z - 2.9, -RING_Z + 2.9, LAT))
        for (a, b) in ((9.5, 22.0), (24.5, 44.5)):
            ms.append(B(RING_X - 2.9, RING_X + 2.9, -1.0, 0.8, a if s > 0 else -b, b if s > 0 else -a, LAT))
            ms.append(B(-RING_X - 2.9, -RING_X + 2.9, -1.0, 0.8, a if s > 0 else -b, b if s > 0 else -a, LAT))
    for x, z in pos:
        corner = abs(abs(x) - RING_X) < 0.1 and abs(abs(z) - RING_Z) < 0.1
        w = 2.1
        if corner:
            ms.append(B(x - 3.0, x + 3.0, -1.0, 0.8, z - 3.0, z + 3.0, LAT))
        r = rng.random()
        h = rng.uniform(1.5, 3.0) if r < 0.75 else rng.uniform(4.0, 5.2)
        ms.append(extrude(redent(x, z, w + 0.3, 0.4), 0.8, 1.3, LAT_D))
        ms.append(extrude(redent(x, z, w, 0.35), 1.3, 1.3 + h, BRICK if rng.random() < 0.6 else BRICK_D, top=False))
        ms.append(cap(redent(x, z, w, 0.35), 1.3 + h, BRICK_D))
        if h > 3.0:                                         # the door of a standing one, to the east
            ms.append(B(x - 0.5, x + 0.5, 1.4, 1.3 + min(h - 0.6, 2.4), z + w + 0.02, z + w + 0.1, SAND_D))
            if r > 0.88:
                ms += prasat(x, z, 1.3 + h, 1.3 + h + 2.6, w * 0.9, ntier=3, c=BRICK_D, trunc=0.7, antefix=False)
    return ms


# ── Trees on the hilltop ────────────────────────────────────────────────
def sphere(r, c, seg=8, rings=4):
    pr = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(pr, c, seg)


def tree(x, z, y, h, crown, seed):
    """A tropical broadleaf tree: a tall trunk and a few irregular clumps of foliage."""
    rr = np.random.default_rng(seed)
    col = np.array(TREES[seed % len(TREES)])
    ms = [tube([(x, y - 0.5, z), (x + rr.uniform(-0.6, 0.6), y + h - crown * 0.9, z + rr.uniform(-0.6, 0.6))],
               max(0.3, h * 0.025), TRUNK, seg=5)]
    for k in range(5):
        a = rr.uniform(0, 2 * math.pi)
        d = crown * (0.1 if k == 0 else 0.6)
        r = crown * (0.7 if k == 0 else rr.uniform(0.5, 0.62))
        cy = y + h - crown * 0.5 - (0 if k == 0 else rr.uniform(0.8, 2.6))
        m = sphere(r, col, 7, 4).S(1, 0.6, 1)
        crumple(m, r * 0.25, 1.2 / r, seed + k)
        m.T(x + d * math.cos(a), cy, z + d * math.sin(a))
        lo = cy - r * 0.62

        def tint(v, lo=lo, r=r, sd=seed + k):
            t = np.clip((v[:, 1] - lo) / (1.24 * r + 1e-6), 0, 1)
            kk = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, sd) - 0.5)
            return np.clip(np.outer(kk, col), 0, 1)
        ms.append(m.paint(tint))
    return ms


def trees():
    ms = []
    placed = []

    def free(x, z):
        if abs(x) < 52 and abs(z) < 56:
            return False                                   # the pyramid and its ring of towers
        if abs(abs(x) - 21.5) < 8 and abs(z - 82) < 9:
            return False                                   # libraries
        if abs(x) < 9 and z > 40:
            return False                                   # the way to the east gopura
        if abs(z) < 8 and abs(x) > 40:
            return False                                   # north and south gopuras
        if abs(abs(x) - ENC_X) < 3 or abs(z - ENC_Z0) < 3 or abs(z - ENC_Z1) < 3:
            return False                                   # the wall
        if abs(x) < 6 and z > ENC_Z1:
            return False                                   # the east stairway
        if abs(z) < 6 and x > ENC_X:
            return False                                   # the north stairway
        return all(math.hypot(x - a, z - b) > 9 for a, b in placed)

    tries = 0
    while len(placed) < 90 and tries < 6000:
        tries += 1
        x = rng.uniform(-100, 100); z = rng.uniform(-125, 175)
        inside = abs(x) < ENC_X and ENC_Z0 < z < ENC_Z1
        y = float(hill(np.array([x]), np.array([z]))[0])
        if y < -24 or not free(x, z):
            continue
        if inside and rng.random() > 0.35:
            continue                                       # the courts are open, a few big trees
        placed.append((x, z))
        h = rng.uniform(15, 25) if not inside else rng.uniform(12, 20)
        ms += tree(x, z, y, h, rng.uniform(5.5, 8.5), len(placed) * 7 + 3)
    return ms


# ── Build ────────────────────────────────────────────────────────────────
def weather(m, seed, amount=0.5):
    """Grey sandstone with patches and dark lichen streaks running down (as in Q43473)."""
    p = m.v
    k = 0.88 + 0.22 * fbm(p, 0.11, seed, 3)
    st = sstep(0.50, 0.74, fbm(p, (0.30, 0.035, 0.30), seed + 5, 3))
    pa = sstep(0.55, 0.80, fbm(p, 0.045, seed + 9, 2))
    a = np.clip(amount * (0.65 * st + 0.45 * pa), 0, 0.75)[:, None]
    dark = np.array([0.22, 0.23, 0.20])
    m.c = np.clip(m.c * k[:, None] * (1 - a) + dark * a, 0, 1)
    return m


def build():
    ground, lipm = hill_ground()
    stairs_hill = hill_stair(EAST, True) + hill_stair(NORTH, False)
    sides = []
    st = stairway_east()
    for ang in SIDES:
        sides += turn(st, ang)
    temple = pyramid() + sides + sanctuaries()
    small = tier_towers()
    bricks = brick_towers() + libraries()
    encl = enclosure()
    return [("pyramid", weather(merge(temple), 7, 0.85)),
            ("tier_towers", weather(merge(small), 9, 0.8)),
            ("brick_towers_libraries", weather(merge(bricks), 11, 0.5)),
            ("enclosure", weather(merge(encl), 13, 0.5)),
            ("hill_stairways", weather(merge(stairs_hill), 15, 0.6)),
            ("hilltop", ground), ("hill_edge", lipm),
            ("trees", merge(trees()))]


FOOTPRINT = [(-73.0, -103.0), (73.0, -103.0), (73.0, 119.0), (28.0, 119.0), (28.0, 168.0), (-28.0, 168.0),
             (-28.0, 119.0), (-73.0, 119.0)]


def main():
    parts = build()
    out_dir = ROOT / "models" / QID
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for p in parts:
        m = p[1]
        used = np.unique(m.f)
        remap = np.full(len(m.v), -1); remap[used] = np.arange(len(used))
        named.append((p[0], Mesh(m.v[used], remap[m.f], m.c[used])) + tuple(p[2:]))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.9)
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [[round(x, 1), round(z, 1)] for x, z in FOOTPRINT]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for p in named:
        print(f"  {p[0]:24s} {len(p[1].f):7d}")
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
