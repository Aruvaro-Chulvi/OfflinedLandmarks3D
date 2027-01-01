"""
Phnom Bakheng (Q578075), Angkor, Siem Reap, Cambodia — the temple mountain on its hill, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the state temple of Yasodharapura, built c. 900 for King Yasovarman I (reigned 889–910); the
architect is not known. Public domain.

What is modelled:
- The temple mountain: five tiers (76 m at the foot, 13 m high) with their mouldings, the four stairways between stepped
  cheeks with a lion on every step, the raised platform on the top.
- The sixty small sandstone towers of the tiers and the forty-four of brick round the foot, some whole and others stumps;
  the five sanctuaries of the top, ruined at their real heights.
- The two libraries, the laterite enclosure with its ruined gopuras, the bull Nandi under its thatched shelter.
- The hill on the real relief with its old stairways and its forest; visitors waiting for the sunset.
- Not modelled: the scaffolding of the restoration, the elephant path, the Buddha's footprint.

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

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import egyptkit as E  # noqa: E402
import khmerkit as H  # noqa: E402
import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, fbm  # noqa: E402

QID = "Q578075"
ROOT = Path(__file__).resolve().parent.parent
TIER_H = 2.6
TOP = 5 * TIER_H                                 # top of the fifth tier: 13 m
PLAT, PLAT_H = 15.0, 1.6                         # the raised top platform (half-width, height)
STAIR_W = 4.4                                    # the axial stairways
BAY = 4.2                                        # half-width of the stair bays
ENC_X, ENC_Z0, ENC_Z1 = 64.5, -91.5, 104.0       # the enclosure (centre line of the wall)
RING_X, RING_Z = 46.0, 48.5                      # the ring of brick towers round the foot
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


FOOTPRINT = [(-73.0, -103.0), (73.0, -103.0), (73.0, 119.0), (28.0, 119.0), (28.0, 168.0), (-28.0, 168.0),
             (-28.0, 119.0), (-73.0, 119.0)]


H.LITE, H.RIB = True, 1.6
H.STONE = np.array((0.54, 0.505, 0.435))
H.LIGHT = np.array((0.63, 0.59, 0.50))
H.RNG = np.random.default_rng(907)
OCHRE = np.array((0.64, 0.53, 0.38))
BRICK = np.array((0.64, 0.36, 0.23))
EARTH = np.array((0.62, 0.50, 0.37))
GRASS = np.array((0.42, 0.51, 0.24))
FLOOR = np.array((0.30, 0.33, 0.18))
HALF = [38.0 - 3.5 * i for i in range(5)]                     # half widths of the five tiers
LAT = H.LATERITE


def Y(x, z):
    return float(hill(np.array([[float(x)]]), np.array([[float(z)]]))[0, 0])


def hill_ground():
    """The summit and the upper slopes down to about -31 m, with a skirt of earth at the edge."""
    c = 5.0
    xs, zs = np.arange(-155.0, 155.1, c), np.arange(-205.0, 265.1, c)
    X, Z = np.meshgrid(xs, zs)
    V = np.stack([X.ravel(), hill(X, Z).ravel(), Z.ravel()], 1)
    nx = len(xs)
    keep = V[:, 1] >= -31.0
    F = [f for j in range(len(zs) - 1) for i in range(nx - 1) for q in [j * nx + i] if keep[[q, q + 1, q + nx, q + nx + 1]].all() for f in ((q, q + nx, q + 1), (q + 1, q + nx, q + nx + 1))]
    n = np.clip((fbm(V, 0.045, 17, 3) - 0.38) * 3.0, 0, 1)[:, None]
    inside = (np.abs(V[:, 0]) < ENC_X + 2) & (V[:, 2] > ENC_Z0 - 2) & (V[:, 2] < ENC_Z1 + 2)
    d = rdist(V[:, 0], V[:, 2], (-48, 48, -50, 62))
    worn = np.clip(1 - d / 22, 0, 1)[:, None]
    C = np.where(inside[:, None], EARTH * (1 - n * (1 - 0.7 * worn)) + GRASS * n * (1 - 0.7 * worn), FLOOR * (0.85 + 0.4 * n))
    path = (np.abs(V[:, 0]) < 9) & (V[:, 2] > 50) & (V[:, 2] < 122)
    C[path] = C[path] * 0.3 + EARTH * 0.7
    A.mesh("suelo", Mesh(V, F, np.clip(C, 0, 1)))
    from collections import Counter
    cnt = Counter(tuple(sorted(e)) for f in F for e in zip(f, f[1:] + f[:1]))
    for f in F:
        for p, q in zip(f, f[1:] + f[:1]):
            if cnt[tuple(sorted((p, q)))] == 1:
                P, Q = V[p], V[q]
                A.add("suelo", [P, Q, Q - (0, 7.0, 0), P - (0, 7.0, 0)], (0.36, 0.33, 0.20), (P[0], 0, P[2] - 10))


def old_stair(table, ang, w=4.4):
    """An old stairway down the hill: worn treads between kerbs of laterite, a pair of lions at its foot."""
    ds = np.arange(table[0][0], table[-1][0] + 0.01, 0.5)
    yq = np.round(prof(table, ds) / 0.34) * 0.34
    with at(ang):
        i = 0
        while i < len(ds) - 1:
            j = i
            while j + 1 < len(ds) - 1 and yq[j + 1] == yq[i] and ds[j + 1] - ds[i] < 6:
                j += 1
            c = H.tone(H.STONE if H.RNG.random() < 0.7 else LAT, 0.12)
            bx("mamposteria", -w / 2, w / 2, yq[i] - 0.7, yq[i], ds[i], ds[j + 1] + 0.05, c, "ZY")
            i = j + 1
        for s in (-1, 1):
            for (da, ya), (db, yb) in zip(table[::2], table[2::2]):
                x0, x1 = sorted((s * w / 2, s * (w / 2 + 0.8)))
                k = H.tone(LAT, 0.12)
                A.add("mamposteria", [(x0, ya + 0.35, da), (x1, ya + 0.35, da), (x1, yb + 0.35, db), (x0, yb + 0.35, db)], k, (0, 1, 0))
                for x, q in ((x0, -1), (x1, 1)):
                    A.add("mamposteria", [(x, ya - 1.6, da), (x, ya + 0.35, da), (x, yb + 0.35, db), (x, yb - 1.6, db)], k * 0.9, (q, 0, 0))
            H.lion(s * (w / 2 + 1.7), table[-1][0] - 1, table[-1][1] + 0.3, 0, 1.5)


def mini(x, z, y, w, top, ang=0.0, trunc=1.0, c=None, mat="sillares", dy=2.0, door_c=None, n=4):
    """One of the small towers: a cross-shaped body with its door, cornice and a few receding tiers, whole or broken."""
    c = H.tone(H.STONE if c is None else c, 0.14)
    R = H.RNG
    with at(ang + R.uniform(-1.5, 1.5), x, z):
        r = lambda h: np.array(H.cross(0, 0, h, h, h * 0.62, h * 0.62)) * R.uniform(0.97, 1.015, (12, 1))      # noqa: E731
        P = [(r(w * 1.15), y - 0.15), (r(w * 1.15), y + 0.3), (r(w), y + 0.42), (r(w), y + dy), (r(w * 1.17), y + dy + 0.28), (r(w * 1.12), y + dy + 0.5)]
        C = [c * 0.95, c * 1.1, c, c * 1.12, c]
        y0, hh = y + dy + 0.5, top - y - dy - 0.5
        for i in range(n):
            t = i / n
            if t >= trunc:
                break
            a, b = w * (1 - t ** 1.7) ** 0.7 * 0.92, w * (1 - ((i + 1) / n) ** 1.7) ** 0.7 * 0.92 if i < n - 1 else w * 0.3
            e = hh / n
            P += [(r(a), y0 + e * i + 0.02), (r(a * 0.97), y0 + e * (i + 0.6)), (r(a * 1.13), y0 + e * (i + 0.8)), (r(max(b, 0.2 * w)), y0 + e * (i + 1))]
            C += [c * 0.9, c * 0.85, c * 1.1, c * 1.02]
        H.skin(mat, P, C, c * 0.85)
        if trunc < 1:
            for _ in range(3):
                s, u, v = w * R.uniform(0.18, 0.34), R.uniform(-0.5, 0.5) * w, R.uniform(-0.5, 0.5) * w
                bx(mat, u - s, u + s, P[-1][1] - 0.2, P[-1][1] + R.uniform(0.25, 1.0), v - s, v + s, H.tone(c, 0.12), "xXzZY")
        elif n:
            A.lat(mat, [(0.34 * w, 0), (0.4 * w, 0.12 * w), (0.2 * w, 0.36 * w), (0.0, 0.62 * w)], c * 1.1, 6, 0, 0, P[-1][1])
        H.door(0, 0.55 * w, dy * 0.74, y + 0.36, w * 1.0, H.LIGHT if door_c is None else door_c, lintel=True)


def enclosure():
    R = 0
    for p in (((-ENC_X, ENC_Z1), (-9, ENC_Z1)), ((9, ENC_Z1), (ENC_X, ENC_Z1)), ((ENC_X, ENC_Z1), (ENC_X, 5)), ((ENC_X, -5), (ENC_X, ENC_Z0)), ((ENC_X, ENC_Z0), (9, ENC_Z0)), ((-9, ENC_Z0), (-ENC_X, ENC_Z0)), ((-ENC_X, ENC_Z0), (-ENC_X, -5)), ((-ENC_X, 5), (-ENC_X, ENC_Z1))):
        R += 1
        E.ruin("mamposteria", p, 1.2, 0.0, 0.7, 2.1, LAT, R, seg=5.0, gap=0.05)
    for a, x, z, L, l2 in ((0, 0, ENC_Z1, 7.5, 9.5), (180, 0, ENC_Z0, 7.5, 9.5), (90, ENC_X, 0, 5.0, 6.5), (270, -ENC_X, 0, 5.0, 6.5)):       # the gopuras, in ruins
        with at(a, x, z):
            H.plinth(H.cross(0, 0, l2, L, 3.6, 3.4), 0, 0.8, LAT, top=LAT * 0.9, mat="mamposteria", k=0.6)
            for s in (-1, 1):
                with at(0, 0, s * (L - 1.2) - 0.35, 0.8):
                    H.door(0, 1.5, 2.5, 0, 0.7)
                    with at(180):
                        H.door(0, 1.5, 2.5, 0, 0.0)
                    bx("sillares", -1.5, 1.5, 2.9, 3.5, -0.05, 0.75, H.LIGHT)
                    for q in (-1, 1):
                        bx("sillares", min(q * 0.78, q * 1.3), max(q * 0.78, q * 1.3), 0, 2.9, 0, 0.7, H.STONE)
            E.ruin("sillares", [(-l2 + 1, 2.3), (-2.8, 2.3)], 0.9, 0.8, 0.6, 2.6, H.STONE, a, seg=2.2, found=0.1)
            E.ruin("sillares", [(2.8, 2.3), (l2 - 1, 2.3)], 0.9, 0.8, 0.5, 2.2, H.STONE, a + 1, seg=2.2, found=0.1)
            E.ruin("sillares", [(-l2 + 1, -2.3), (-2.8, -2.3)], 0.9, 0.8, 0.5, 1.8, H.STONE, a + 2, seg=2.2, found=0.1)
            E.ruin("sillares", [(2.8, -2.3), (l2 - 1, -2.3)], 0.9, 0.8, 0.4, 2.4, H.STONE, a + 3, seg=2.2, found=0.1)
            H.steps(0, 0, 0, 0, 0.8, L + 0.4, 1.0, 3.0, cheek=False)


def libraries():
    """The two libraries of the east court: thick sandstone walls with their slits, the roof broken towards one end."""
    for s in (-1, 1):
        with at(0, s * 21.5, 82.0):
            H.plinth([(-4, -5), (4, -5), (4, 5), (-4, 5)], 0, 0.9, LAT, mat="mamposteria", k=0.6)
            c = H.STONE * 0.5 + OCHRE * 0.5
            P = [(-3.2, -4.1), (3.2, -4.1), (3.2, 4.1), (-3.2, 4.1)]
            G = lambda d: H.grown(P, d)                         # noqa: E731
            H.skin("sillares", [(G(0.3), 0.9), (G(0.3), 1.3), (G(0), 1.5), (G(0), 4.2), (G(0.35), 4.5), (G(0.35), 4.85), (G(-0.2), 5.0), (G(-0.35), 5.9), (G(-0.05), 6.2), (G(-0.7), 6.35), (G(-1.5), 7.3)],
                   [c, c * 1.1, c, c * 1.1, c, c * 0.9, c * 0.95, c * 1.1, c, c * 0.9], c * 0.8)
            for z in (-3.0, 3.0):
                bx("sillares", -1.6, 1.6, 7.0, 7.3 + (1.6 if z * s > 0 else 0.5), z - 0.4, z + 0.4, c * 0.95, "xXzZY")
            with at(180):
                H.door(0, 1.3, 2.3, 0.95, 4.1); H.steps(0, 0, 0, 0, 0.9, 5.4, 1.3, 2.6, cheek=False)
            H.door(0, 1.3, 2.3, 0.95, 4.1)
            for q in (-1, 1):
                with at(90 * q):
                    for r in range(3):
                        for k in range(6):
                            A.rect("sillares", -2.6 + k * 0.95, -2.35 + k * 0.95, 2.1 + 0.55 * r, 2.4 + 0.55 * r, H.DARK, 3.23)


def pyramid():
    """The five tiers, the raised platform on the top, and the four stairways between their stepped cheeks."""
    for i, a in enumerate(HALF):
        c = H.STONE * (0.6 if i % 2 else 0.8) + OCHRE * (0.4 if i % 2 else 0.2)
        H.plinth(H.rring(-a, a, -a, a, 6.5), TIER_H * i, TIER_H * (i + 1), c, top=H.LIGHT * 0.9, found=2.5 if i == 0 else 0.1,
                 prof=((0.35, 0.0), (0.35, 0.16), (0.0, 0.28), (0.0, 0.78), (0.3, 0.9), (0.3, 1.0)))
    H.plinth(H.star(PLAT, a=0.72, m=0.9), TOP, TOP + PLAT_H, prof=H.PLINTH, top=H.LIGHT * 0.95, k=0.7, found=0.1)
    for d in range(4):
        H.steps(90 * d, 0, 0, 0, TOP, HALF[4], 17.6, STAIR_W, n=42, cheek=False)
        H.steps(90 * d, 0, 0, TOP, TOP + PLAT_H, PLAT + 0.3, 2.0, 3.4)
        with at(90 * d):
            for i, a in enumerate(HALF):
                for s in (-1, 1):
                    x0, x1 = sorted((s * STAIR_W / 2, s * BAY))
                    y = TIER_H * (i + 1)
                    bx("sillares", x0, x1, TIER_H * i - (2 if i == 0 else 0), y - 0.3, a - 0.2, a + 3.4, H.tone(H.STONE, 0.1), "xXZ")
                    bx("sillares", x0 - 0.08, x1 + 0.08, y - 0.3, y + 0.03, a - 0.2, a + 3.55, H.LIGHT, "xXZY")
                    H.lion(s * (STAIR_W / 2 + 1.0), a + 2.5, y, 0, 1.0)
            for s in (-1, 1):
                H.lion(s * 3.3, HALF[0] + 4.9, 0.1, 0, 1.2)


def towers():
    R = H.RNG
    for i in range(5):                                        # twelve on every tier
        y, c = (i + 1) * TIER_H, HALF[i] - (1.8 if i < 4 else 2.0)
        pos = [(sx * c, sz * c, 0 if sz > 0 else 180) for sx in (-1, 1) for sz in (-1, 1)]
        for s in (-1, 1):
            pos += [(s * 10.2, c, 0), (s * 10.2, -c, 180), (c, s * 10.2, 90), (-c, s * 10.2, 270)]
        for x, z, a in pos:
            r = R.random()
            mini(x, z, y, 1.4, y + R.uniform(5.6, 6.6), a, 1.0 if r > 0.42 else R.choice([0.2, 0.45, 0.7]), H.STONE * 0.75 + OCHRE * 0.25, n=4 if r > 0.1 else 0)
    pos = [(sx * RING_X, sz * RING_Z, 0 if sz > 0 else 180) for sx in (-1, 1) for sz in (-1, 1)]
    for off in (11.5, 18.5, 25.5, 32.5, 39.5):
        for s in (-1, 1):
            pos += [(s * off, RING_Z, 0), (s * off, -RING_Z, 180)]
    for off in (12.0, 19.5, 27.0, 34.5, 42.0):
        for s in (-1, 1):
            pos += [(RING_X, s * off, 90), (-RING_X, s * off, 270)]
    for s in (-1, 1):                                          # the shared laterite bases of the brick towers
        for a, b in ((8.5, 21.5), (22.5, 42.5)):
            for d, r in ((0, RING_Z), (90, RING_X), (180, RING_Z), (270, RING_X)):
                with at(d):
                    x0, x1 = sorted((s * a, s * b))
                    H.plinth([(x0, r - 2.9), (x1, r - 2.9), (x1, r + 2.9), (x0, r + 2.9)], 0, 0.8, LAT, top=EARTH * 0.9, mat="mamposteria", k=0.5)
    for x, z, a in pos:                                       # 44 brick towers, most of them stumps
        r = R.random()
        mini(x, z, 0.8, 2.25, 0.8 + R.uniform(7.5, 9.0), a, 0.0 if r < 0.4 else (0.2 if r < 0.7 else (0.45 if r < 0.88 else 0.8)), BRICK * R.uniform(0.85, 1.05), "mamposteria", dy=R.uniform(1.9, 3.4))
        if r < 0.55:
            E.rocks("mamposteria", 5, lambda q: (x + q.uniform(-3.4, 3.4), 0.7, z + q.uniform(-3.4, 3.4)), 0.8, BRICK, int(R.integers(1 << 20)))
            A.clump(x, 3.3 + r * 4, z, 0.8, (0.48, 0.45, 0.22), int(R.integers(1 << 20)), 5, 0.9)


def sanctuaries():
    y = TOP + PLAT_H
    c = H.STONE * 0.45 + OCHRE * 0.55
    H.shrine(0, 0, y, y + 7.6, 4.7, c, dw=1.7, dh=3.6, ped=False)
    for d in range(4):
        with at(90 * d, 0, 0):
            bx("sillares", -2.5, 2.5, y + 4.9, y + 6.1, 4.7, 5.6, c * 1.05)
            for s in (-1, 1):
                H.pillar(s * 2.0, 5.25, y, y + 4.9, 0.34, c * 1.1)
    R = np.random.default_rng(6)
    for _ in range(22):                                        # the broken top of its walls
        a = R.uniform(0, 6.28)
        q, s = R.uniform(2.6, 4.2), R.uniform(0.4, 0.95)
        u, v = q * math.cos(a), q * math.sin(a)
        bx("sillares", u - s, u + s, y + 7.3, y + 7.6 + R.uniform(0.3, 1.7), v - s * 0.8, v + s * 0.8, H.tone(c, 0.12), "xXzZY")
    for i, (sx, sz) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        cx, cz = sx * 10.0, sz * 10.0
        H.shrine(cx, cz, y, y + 4.8, 2.9, c, doors=(0, 2), dw=1.2, dh=2.5)
        H.prasat(cx, cz, y + 4.8, y + 12.5, 2.75, 5, c=c, trunc=(0.42, 0.3, 0.6, 0.15)[i], worn=0.06)


def courts():
    E.rocks("sillares", 130, lambda R: (lambda a, r: (r * 53 * math.cos(a), 0.0, 6 + r * 60 * math.sin(a)))(R.uniform(0, 6.28), R.uniform(1.0, 1.12)), 1.1, H.STONE, 4)
    E.rocks("sillares", 60, lambda R: (R.choice([-1, 1]) * R.uniform(9, 40), 0.0, R.uniform(62, 98)), 1.2, H.STONE, 5)
    E.rocks("mamposteria", 50, lambda R: (R.uniform(-40, 40), 0.0, R.uniform(-62, -54)), 0.9, BRICK, 6)
    with at(0, 0, 70.5):                                        # the bull Nandi under its thatched shelter
        for sx in (-1, 1):
            for sz in (-1, 1):
                bx("madera", sx * 1.9 - 0.09, sx * 1.9 + 0.09, 0, 2.7, sz * 2.3 - 0.09, sz * 2.3 + 0.09, (0.36, 0.27, 0.19), "xXzZ")
        for s in (-1, 1):
            A.add("madera", [(s * 2.5, 2.5, -3.0), (s * 2.5, 2.5, 3.0), (0, 4.0, 3.0), (0, 4.0, -3.0)], (0.45, 0.37, 0.25), (s, 1, 0)); A.add("madera", [(s * 2.5, 2.48, -3.0), (s * 2.5, 2.48, 3.0), (0, 3.95, 3.0), (0, 3.95, -3.0)], (0.2, 0.16, 0.12), (-s, -1, 0))
        A.limb("sillares", (0, 0.55, 0.9), (0, 0.65, -0.9), 0.5, 0.55, H.LIGHT, 6); A.ball("sillares", 0, 1.25, -1.15, 0.33, H.LIGHT, 6); bx("sillares", -0.6, 0.6, 0, 0.3, -1.5, 1.3, H.STONE)
    R = np.random.default_rng(9)
    for i, (x, z, h, r) in enumerate([(-56, 62, 17, 8), (55, 70, 15, 7), (50, 92, 20, 9), (-50, 94, 18, 8), (-57, -60, 19, 9), (55, -66, 22, 10), (28, -78, 16, 8), (-24, -80, 14, 7), (57, 24, 11, 5), (-58, 8, 12, 6), (36, 62, 8, 4), (-34, 66, 9, 4.5)]):
        H.jungle(x, z, 0.0, h, r, 300 + i, n=5, leaves=6)
    k = 0
    for x in np.arange(-150, 151, 14.0):                         # the forest of the slopes
        for z in np.arange(-200, 262, 14.0):
            p, q = x + R.uniform(-5, 5), z + R.uniform(-5, 5)
            if abs(p) < ENC_X + 6 and ENC_Z0 - 6 < q < ENC_Z1 + 6 or abs(p) < 8 and q > 90 or abs(q) < 8 and p > 60:
                continue
            y = Y(p, q)
            if y < -27 or R.random() < 0.12:
                continue
            H.jungle(p, q, y - 0.3, R.uniform(14, 25), R.uniform(8, 11.5), k, n=3, leaves=5); k += 1
            if k % 2:                                            # undergrowth
                A.clump(p + R.uniform(-6, 6), Y(p, q) + 1.0, q + R.uniform(-6, 6), R.uniform(2.5, 4.5), np.array((0.20, 0.30, 0.12)) * R.uniform(0.8, 1.2), k, 5, 0.6)
    top = TOP + PLAT_H
    for _ in range(34):                                          # waiting for the sunset
        a = R.uniform(0, 6.28)
        O.visitor(7.2 * math.cos(a) * 1.0, top, 7.2 * math.sin(a), R) if R.random() < 0.3 else O.visitor(R.uniform(-21, 21), TOP, R.choice([-1, 1]) * R.uniform(18, 21), R)
    for _ in range(14):
        O.visitor(R.uniform(-5, 5), 0.02, R.uniform(50, 100), R)
    H.monk(3.4, 64, 0); H.monk(4.3, 64.8, 0)


def main():
    pyramid(); towers(); sanctuaries(); libraries(); enclosure()
    old_stair(EAST, 0); old_stair(NORTH, 90)
    H.lichen(0.62, mats=("sillares",)); H.lichen(0.35, mats=("mamposteria",))
    hill_ground(); courts()
    A.save(QID, FOOTPRINT, vary=0.1, freq=0.05, join={"tela": "madera"})


if __name__ == "__main__":
    main()
