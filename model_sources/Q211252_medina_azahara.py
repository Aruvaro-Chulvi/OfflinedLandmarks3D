"""
Medina Azahara, Madinat al-Zahra (Q211252), Córdoba — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the palace-city of the caliphs Abd al-Rahman III and al-Hakam II (936–1010), destroyed in 1010–1013;
excavated since 1911 and partly rebuilt in the 20th century (Salón Rico roofed by Félix Hernández). Public domain.

What is modelled: the excavated core of the alcázar (about 320 × 290 m) as an archaeological site, on its terraces.
- The ground: the palace stands on three terraces on the foot of the Sierra Morena. Each terrace (or band of hillside)
  is a solid platform whose top is a plane fitted to the IGN MDT05 inside it (levels relative to the ground at
  ground_at, 188.0 m): the upper residential area (+16 to +35 m, on the slope), the Dar al-Yund (+12 m), the middle
  terrace with the houses and the courtyard (+7 to +15 m), the strip of the Salón Rico (+1 to +2 m), the Jardín Alto in
  front of it (+1 to −2 m), the Jardín Bajo to the west (−6 to −15 m) and the Plaza de Armas to the east. Where two
  platforms meet, the side of the higher one is its retaining wall.
- The ruins: every wall of OpenStreetMap inside the site (409 ways, saved in Q211252_osm.json) as low walls of
  calcarenite 0.7–2 m high on their terrace (pillars as short piers; walls drawn as areas extruded as they are), the
  north city wall with its towers, the walls of the gardens with their buttresses, the hedges of the gardens and the
  mapped trees.
- Rebuilt parts, by hand: the Salón de Abd al-Rahman III (Salón Rico): OSM way 78379713, 37.6 × 27.6 m (Wikipedia:
  38 × 28 m), the rear block of five naves under five hipped tile roofs (eaves 9.4 m) and the transverse front nave
  (eaves 8.6 m) with the arcade of five horseshoe arches and the two side doors (heights measured on «Hall of Abd
  al-Rahman III - Madinat al-Zahra.JPG», scaled by the OSM width); the pool in front of it (OSM way 228238431, 19.5 ×
  18 m) on its raised paved platform; the Dar al-Yund (house of the army), with its naves divided by arcades, the
  transverse nave and the arcade of its front on the courtyard, walls rebuilt to about 7 m; the Gran Pórtico, 111.27 m
  long, 2.92 m thick, 9.46 m high, 15 bays (Wikipedia), of which the five central ones are rebuilt (the central
  horseshoe arch and four segmental arches; OSM ways 850837795/96) and the rest are stumps.
Not included: the mosque (outside the walled precinct, on the slope to the south-east), the Dar al-Sadaka, the
museum (a separate building 1.5 km away) and the unexcavated city.

Axes (docs/MODEL_SPEC.md): +Y up, the façade of the Salón Rico faces +Z (163.1°, south-south-east, over the garden),
+X to 73.1°; origin at the centre of the Salón Rico; y = 0 is the Jardín Alto at ground_at (-40, 40).

    python model_sources/Q211252_medina_azahara.py   -> models/Q211252/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, quad, extrude, crumple, noise3, write_glb  # noqa: E402

D = json.loads((Path(__file__).resolve().parent / "Q211252_osm.json").read_text("utf-8"))
rng = np.random.default_rng(936)

STONE = np.array((0.80, 0.68, 0.50))        # golden calcarenite
STONE_L = (0.88, 0.80, 0.66)                # restored ashlar
WHITE = (0.92, 0.89, 0.82)                  # marble, stucco
RED = (0.66, 0.30, 0.22)                    # red voussoirs
TILE = (0.58, 0.45, 0.37)                   # old Arab tiles
DARK = (0.18, 0.15, 0.13)                   # inside, through the arches
FLOOR_C = (0.80, 0.73, 0.60)                # excavated floors, beaten earth and slabs
HILL = (0.66, 0.59, 0.42)                   # dry grass of the unexcavated slopes
SOIL = (0.50, 0.47, 0.32)                   # garden beds
BAJO_C = (0.62, 0.57, 0.40)
PAVE = (0.84, 0.80, 0.70)
WOOD = (0.47, 0.37, 0.27)                   # the wooden decks of the Dar al-Yund
HEDGE = (0.20, 0.31, 0.15)
WATER = (0.20, 0.38, 0.40)


def stone(k=1.0, s=0.04):
    return tuple(np.clip(STONE * k * (1 + rng.normal(0, s)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


# ── The ground: terraces ─────────────────────────────────────────────────────
# (name, x0, x1, z0, z1, a, bx, bz, colour): top y = a + bx·x + bz·z, planes fitted to the IGN MDT05 (relative to
# 188.0 m); checked in this order, the first that contains a point gives its level.
TER = [
    ("anden", -16, 17, 13, 44, 1.0, 0, 0, PAVE),
    ("salon", -22, 22, -12, 13, 1.0, 0, 0, PAVE),
    ("salw", -145, -22, -12, 13, 2.0, 0, 0, FLOOR_C),
    ("sale", 22, 78, -12, 13, 1.6, 0, 0, FLOOR_C),
    ("garden", -78, 78, 13, 143, 1.276, 0.0069, -0.025, SOIL),
    ("bajo", -180, -78, 13, 143, -4.21, 0.0131, -0.062, BAJO_C),
    ("mide", -30, 78, -90, -12, 9.44, -0.0288, -0.0172, FLOOR_C),
    ("midw", -90, -30, -100, -12, 5.82, 0.0, -0.0991, FLOOR_C),
    ("west2", -145, -90, -60, -12, -2.53, -0.0703, -0.1066, FLOOR_C),
    ("west1", -145, -90, -100, -60, -20.87, -0.1161, -0.2909, FLOOR_C),
    ("yund", -5, 50, -125, -90, 12.0, 0, 0, FLOOR_C),
    ("yundw", -30, -5, -125, -90, -11.40, -0.2471, -0.2079, HILL),
    ("yunde", 50, 78, -125, -90, 8.04, -0.0854, -0.0704, FLOOR_C),
    ("north", -30, 78, -145, -125, -24.98, -0.0972, -0.3385, HILL),
    ("up2", -205, -30, -118, -100, 0.11, -0.0732, -0.1522, FLOOR_C),
    ("up1", -205, -30, -140, -118, -22.60, -0.0844, -0.3393, HILL),
    ("east", 78, 115, -130, 13, 7.21, -0.0577, -0.0582, FLOOR_C),
]
POOL = [tuple(p) for p in D["pool"][0][1][:-1]]
POOL_Y = 0.0                    # water of the pool, 1 m below its platform


def level(x, z):
    """The top of the terrace at (x, z), or None outside the model."""
    for _, x0, x1, z0, z1, a, bx, bz, _c in TER:
        if x0 <= x <= x1 and z0 <= z <= z1:
            return a + bx * x + bz * z
    return None


def terrace(name, x0, x1, z0, z1, a, bx, bz, col, outline=None, holes=()):
    corners = [a + bx * x + bz * z for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
    found = min(corners) - 5.0
    ring = outline or rect(x0, x1, z0, z1)
    m = extrude(ring, found, 100.0, stone(0.93), holes=holes, top_c=col)
    m.warp(lambda v: np.where((v[:, 1] > 99)[:, None],
                              np.stack([v[:, 0], a + bx * v[:, 0] + bz * v[:, 2], v[:, 2]], 1), v))
    # a band of stone at the top of the sides, the rest of the retaining walls a little darker below
    return m


def ground():
    parts = []
    for t in TER:
        name = t[0]
        if name == "garden":                       # three pieces round the paved platform of the pool
            for ring in (rect(-78, -16, 13, 143), rect(17, 78, 13, 143), rect(-16, 17, 44, 143)):
                parts.append(terrace(*t, outline=ring))
        elif name == "anden":
            parts.append(terrace(*t, holes=[POOL]))
        else:
            parts.append(terrace(*t))
    # the pool: its walls, its floor and the water, 1 m below the platform
    from meshkit import walls as _walls, cap as _cap
    parts.append(_walls(POOL, -2.0, 1.0, stone(1.05), hole=True))
    parts.append(_cap(POOL, -1.6, (0.30, 0.42, 0.40)))
    parts.append(_cap(POOL, POOL_Y, WATER))
    for k in range(5):                             # steps down into it, in the north-west corner
        parts.append(B(-8.6, -6.4, -1.6, 1.0 - 0.2 * (k + 1), 20.9 + 0.35 * k, 21.25 + 0.35 * k, stone(1.06)))
    return merge(parts)


# ── Walls of the ruins (OpenStreetMap) ───────────────────────────────────────
SALON = (-19.5, 19.5, -15.0, 14.0)
YUND = (-2.5, 46.5, -123.5, -89.0)
POR_C = np.array((82.35, -70.7))                       # centre of the Gran Pórtico (its central arch)
POR_D = np.array((2.1, 36.0)) / math.hypot(2.1, 36.0)  # its direction (OSM ways 850837795/96)
POR_N = np.array((POR_D[1], -POR_D[0]))                # towards the Plaza de Armas (east)
POR_L = 111.27


def in_box(x, z, b):
    return b[0] <= x <= b[1] and b[2] <= z <= b[3]


def skip(x, z):
    if in_box(x, z, SALON) or in_box(x, z, YUND):
        return True
    q = np.array((x, z)) - POR_C
    return abs(q @ POR_N) < 3.2 and abs(q @ POR_D) < POR_L / 2 + 1


def ruin_h(x, z, lo=0.7, hi=2.0):
    """A height for a ruined wall, the same for neighbouring walls (low-frequency noise)."""
    n = float(noise3(np.array([[x, 0.0, z]]), 0.06, 7)[0])
    return lo + (hi - lo) * n


def levels_around(x0, z0, x1, z1, side=1.5):
    L = math.hypot(x1 - x0, z1 - z0) or 1
    nx, nz = -(z1 - z0) / L * side, (x1 - x0) / L * side
    pts = [(x0, z0), (x1, z1), ((x0 + x1) / 2, (z0 + z1) / 2),
           ((x0 + x1) / 2 + nx, (z0 + z1) / 2 + nz), ((x0 + x1) / 2 - nx, (z0 + z1) / 2 - nz)]
    v = [level(x, z) for x, z in pts]
    return [a for a in v if a is not None]


def seg_wall(p, q, t, base, top, c):
    (x0, z0), (x1, z1) = p, q
    L = math.hypot(x1 - x0, z1 - z0)
    if L < 0.05 or top - base < 0.05:
        return None
    a = math.atan2(-(z1 - z0), x1 - x0)
    return box(L + t * 0.5, top - base, t, c).R(0, a, 0).T((x0 + x1) / 2, base, (z0 + z1) / 2)


def split(P, step=4.0):
    out = [P[0]]
    for a, b in zip(P, P[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(math.ceil(L / step)))
        for k in range(1, n + 1):
            out.append((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
    return out


def area(P):
    return 0.5 * sum(P[i - 1][0] * P[i][1] - P[i][0] * P[i - 1][1] for i in range(len(P)))


def perim(P):
    return sum(math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]) for i in range(len(P)))


def zone_h(x, z):
    """Ruin heights by zone: the Dar al-Yund courtyard piers, the upper houses, the rest."""
    if -20 <= x <= 50 and -92 <= z <= -40:
        return 2.2, 3.2
    if z < -95:
        return 1.2, 2.6
    return 0.6, 1.8


def osm_walls():
    parts = []
    for wid, P in D["wall"]:
        P = [tuple(p) for p in P]
        mx = sum(p[0] for p in P) / len(P); mz = sum(p[1] for p in P) / len(P)
        if skip(mx, mz):
            continue
        lv = [level(x, z) for x, z in P]
        if all(v is None for v in lv):
            continue
        lo_h, hi_h = zone_h(mx, mz)
        closed = len(P) > 3 and P[0] == P[-1]
        if closed:
            ring = P[:-1]
            A = abs(area(ring))
            if A < 8.0 or 2 * A / perim(ring) < 1.6:      # a pier, or a wall drawn as an area
                lvs = [v for v in lv if v is not None]
                h = ruin_h(mx, mz, lo_h + (0.8 if A < 8 else 0), hi_h + (0.8 if A < 8 else 0))
                parts.append(extrude(ring, min(lvs) - 0.6, max(lvs) + h, stone(), top_c=stone(1.05)))
                continue
        Q = split(P)
        t = 0.75
        for a, b in zip(Q, Q[1:]):
            lvs = levels_around(a[0], a[1], b[0], b[1])
            if not lvs:
                continue
            lo, hi = min(lvs), max(lvs)
            h = ruin_h((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, lo_h, hi_h)
            top = hi + (min(h, 1.0) if hi - lo > 1.5 else h)
            parts.append(seg_wall(a, b, t, lo - 0.6, top, stone()))
    return merge(parts)


def city_walls():
    """The north wall of the alcázar with its towers, and the walls of the gardens with their buttresses (OSM
    barrier=city_wall: the line follows the face of the towers)."""
    parts = []
    for wid, P in D["city_wall"]:
        P = [tuple(p) for p in P]
        mz = sum(p[1] for p in P) / len(P)
        north = mz < -100
        for a, b in zip(split(P, 3.0), split(P, 3.0)[1:]):
            lvs = levels_around(a[0], a[1], b[0], b[1], 2.0)
            if not lvs:
                continue
            lo, hi = min(lvs), max(lvs)
            top = hi + (ruin_h(a[0], a[1], 3.0, 4.5) if north else 1.2)
            parts.append(seg_wall(a, b, 1.8, lo - 1.5, top, stone(0.97)))
    return merge(parts)


def hedges():
    parts = []
    for wid, P in D["hedge"]:
        Q = split([tuple(p) for p in P], 3.0)
        for a, b in zip(Q, Q[1:]):
            lv = level((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if lv is None:
                continue
            c = tuple(np.clip(np.array(HEDGE) * (1 + rng.normal(0, 0.06)), 0, 1))
            parts.append(seg_wall(a, b, 0.8, lv - 0.2, lv + 1.0, c))
    return merge(parts)


# ── Vertical slabs with openings (arcades, façades) ──────────────────────────
def horseshoe(uc, w, v0, vs, phi=0.45, n=14):
    """An opening with a horseshoe arch: jambs w apart from v0 to the springing vs, the arc closing below its
    centre by the angle phi."""
    R = w / 2 / math.cos(phi)
    cy = vs + R * math.sin(phi)
    pts = [(uc - w / 2, v0), (uc - w / 2, vs)]
    pts += [(uc + R * math.cos(a), cy + R * math.sin(a)) for a in np.linspace(math.pi + phi, -phi, n)[1:-1]]
    pts += [(uc + w / 2, vs), (uc + w / 2, v0)]
    return pts[::-1]


def segmental(uc, w, v0, vs, rise, n=9):
    R = (w * w / 4 + rise * rise) / (2 * rise)
    cy = vs + rise - R
    a0 = math.atan2(vs - cy, w / 2)
    pts = [(uc - w / 2, v0), (uc - w / 2, vs)]
    pts += [(uc + R * math.cos(a), cy + R * math.sin(a)) for a in np.linspace(math.pi - a0, a0, n)[1:-1]]
    pts += [(uc + w / 2, vs), (uc + w / 2, v0)]
    return pts[::-1]


def vslab(p0, p1, base, outer, holes, t, c, top_c=None):
    """A wall standing on the line p0 -> p1 (x, z), its elevation given in (u along the line, v up from base)."""
    m = extrude(outer, -t / 2, t / 2, c, holes=holes, top=True, bottom=True, top_c=top_c)
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array((-d[1], d[0]))
    u, w, v = m.v[:, 0], m.v[:, 1], m.v[:, 2]
    m.v = np.stack([p0[0] + u * d[0] + w * n[0], base + v, p0[1] + u * d[1] + w * n[1]], 1)
    m.f = m.f[:, ::-1]
    return m


def arch_trim(p0, p1, base, uc, w, vs, off, c, phi=0.45, r=0.13):
    """The voussoir band round a horseshoe arch, on the face at offset off."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array((-d[1], d[0]))
    R = w / 2 / math.cos(phi) + 0.25
    cy = vs + R * math.sin(phi) - 0.25 * math.sin(phi)
    pts = []
    for a in np.linspace(math.pi + phi, -phi, 16):
        u, v = uc + R * math.cos(a), cy + R * math.sin(a)
        xz = p0 + d * u + n * off
        pts.append((xz[0], base + v, xz[1]))
    return tube(pts, r, c, 5)


# ── Salón Rico ───────────────────────────────────────────────────────────────
FLOOR = 1.0
EAVE_F, EAVE_R = FLOOR + 8.6, FLOOR + 9.4


def hip(ax, az, y0, rise, along="z", c=TILE):
    """A hipped roof over ±ax × ±az, its ridge along z (or x)."""
    if along == "z":
        bx, bz = 0.0, max(az - ax, 0.01)
    else:
        bx, bz = max(ax - az, 0.01), 0.0
    lo = [(-ax, y0, -az), (ax, y0, -az), (ax, y0, az), (-ax, y0, az)]
    hi = [(-bx, y0 + rise, -bz), (bx, y0 + rise, -bz), (bx, y0 + rise, bz), (-bx, y0 + rise, bz)]
    F = []
    for i in range(4):
        j = (i + 1) % 4
        F += [(i, 4 + j, j), (i, 4 + i, 4 + j)]
    return Mesh(lo + hi, F, c)


def salon():
    parts = []
    F = -3.0
    zr0, zr1 = -14.27, 5.0           # rear block, x ±16.1
    zf0, zf1 = 5.0, 13.35            # front transverse nave, x ±18.8
    parts.append(extrude(rect(-16.1, 16.1, zr0, zr1 + 0.5), F, EAVE_R, stone(1.0, 0.0), top_c=TILE))
    parts.append(extrude(rect(-18.8, 18.8, zf0, zf1 - 1.2), F, EAVE_F, stone(1.0, 0.0), top_c=TILE))
    # the façade, 1.2 m thick, with the arcade of five horseshoe arches and a door at each end
    outer = [(-18.8, F - FLOOR), (18.8, F - FLOOR), (18.8, EAVE_F - FLOOR), (-18.8, EAVE_F - FLOOR)]
    outer = [(u, v + FLOOR) for u, v in outer]
    bay = 2.15
    holes = [horseshoe(k * bay, 1.55, FLOOR, FLOOR + 3.05) for k in range(-2, 3)]
    holes += [horseshoe(s * 13.2, 1.5, FLOOR, FLOOR + 2.7) for s in (-1, 1)]
    p0, p1 = (-1.0, zf1 - 0.6), (1.0, zf1 - 0.6)          # u = x along the façade
    parts.append(vslab((0, zf1 - 0.6), (1, zf1 - 0.6), 0.0, outer, holes, 1.2, stone(1.0, 0.0), top_c=TILE))
    parts.append(quad(0, FLOOR + 2.3, zf1 - 1.18, 12.0, 4.6, "+z", DARK, eps=0.0))     # the dark inside
    for s in (-1, 1):
        parts.append(quad(s * 13.2, FLOOR + 1.7, zf1 - 1.18, 1.6, 3.4, "+z", DARK, eps=0.0))
    # the restored panel above the arcade, the voussoirs, the capitals, the frames of the doors
    parts.append(quad(0, FLOOR + 5.4, zf1, 13.2, 5.2, "+z", STONE_L, eps=0.03))
    parts.append(quad(0, FLOOR + 2.0, zf1, 13.2, 0.05, "+z", STONE_L, eps=0.0))
    for k in range(-2, 3):
        parts.append(arch_trim((0, zf1), (1, zf1), 0.0, k * bay, 1.55, FLOOR + 3.05, 0.06, RED, r=0.11))
        parts.append(B(k * bay + bay / 2 - 0.35, k * bay + bay / 2 + 0.35, FLOOR + 2.75, FLOOR + 3.0,
                       zf1 - 0.1, zf1 + 0.15, WHITE) if k < 2 else None)
    for s in (-1, 1):
        parts.append(quad(s * 13.2, FLOOR + 2.4, zf1, 4.0, 4.4, "+z", STONE_L, eps=0.03))
        parts.append(arch_trim((0, zf1), (1, zf1), 0.0, s * 13.2, 1.5, FLOOR + 2.7, 0.07, WHITE, r=0.1))
    # cornices of white stone and the roofs: five hipped roofs over the naves, one across the front nave
    parts.append(extrude(rect(-16.4, 16.4, zr0 - 0.3, zr1), EAVE_R - 0.3, EAVE_R, WHITE))
    parts.append(extrude(rect(-19.1, 19.1, zf0 - 0.3, zf1 + 0.3), EAVE_F - 0.3, EAVE_F, WHITE))
    w = 32.2 / 5
    for k in range(5):
        x = -16.1 + w * (k + 0.5)
        parts.append(hip(w / 2 + 0.12, (zr1 - zr0) / 2 + 0.3, EAVE_R, 1.35).T(x, 0, (zr0 + zr1) / 2 - 0.3))
    parts.append(hip(19.1, (zf1 - zf0) / 2 + 0.3, EAVE_F, 1.75, along="x").T(0, 0, (zf0 + zf1) / 2))
    # the inside floor seen through the arches, and a step of marble along the front
    parts.append(B(-18.0, 18.0, FLOOR - 0.3, FLOOR + 0.02, zf1, zf1 + 1.0, WHITE))
    return merge([p for p in parts if p is not None])


# ── Dar al-Yund (the house of the army) ──────────────────────────────────────
def dar_al_yund():
    parts = []
    Y = 12.0
    x0, x1, zn, zt, zf = -1.0, 45.0, -122.0, -97.0, -90.5
    parts.append(B(x0, x1, Y - 0.3, Y + 0.12, zn, zf, WOOD))
    # outer walls (west, east, north), rebuilt to about 7 m, a big horseshoe arch in each side wall
    for x in (x0, x1):
        L = zf - zn
        outer = [(0, -4.0), (L, -4.0), (L, 6.4), (L * 0.55, 7.3), (0, 7.0)]
        holes = [horseshoe(L * 0.35, 3.4, 0.1, 4.2)]
        parts.append(vslab((x, zn), (x, zf), Y, outer, holes, 1.3, stone(1.0), top_c=stone(1.05)))
    outer = [(0, -4.0), (x1 - x0, -4.0), (x1 - x0, 6.8), (0, 7.2)]
    parts.append(vslab((x0, zn), (x1, zn), Y, outer, [], 1.3, stone(1.0), top_c=stone(1.05)))
    # the arcades between the naves, on columns
    for x in (7.0, 15.0, 23.0, 31.0, 38.6):
        L = zt - zn; n = 6; bay = L / n
        outer = [(0, -0.5), (L, -0.5), (L, 5.9), (0, 5.9)]
        holes = [horseshoe(bay * (k + 0.5), bay - 0.75, 0.1, 3.3) for k in range(n)]
        parts.append(vslab((x, zn), (x, zt), Y, outer, holes, 0.75, stone(1.03), top_c=stone(1.06)))
    # the arcade between the naves and the transverse nave, and the front on the courtyard
    centres = [3.0, 11.0, 19.0, 27.0, 34.8, 41.8]
    for z, sp, top, w in ((zt, 3.9, 7.0, 3.5), (zf, 3.4, 6.4, 3.2)):
        outer = [(0, -0.5), (x1 - x0, -0.5), (x1 - x0, top), (0, top)]
        holes = [horseshoe(c - x0, w, 0.1, sp) for c in centres]
        parts.append(vslab((x0, z), (x1, z), Y, outer, holes, 1.0, stone(1.02), top_c=stone(1.06)))
        for c in centres:
            parts.append(arch_trim((x0, z), (x1, z), Y, c - x0, w, sp, 0.52, STONE_L, r=0.12))
    # the courtyard in front: open, its floor of beaten earth with the rows of piers from OSM
    return merge(parts)


# ── Gran Pórtico ─────────────────────────────────────────────────────────────
def portico():
    parts = []
    bay = POR_L / 15
    p0 = POR_C - POR_D * POR_L / 2
    p1 = POR_C + POR_D * POR_L / 2
    base = level(*POR_C) - 0.2
    H, T = 9.46, 2.92
    # the five central bays, rebuilt: horseshoe arch in the middle, segmental arches beside it
    u0 = 5 * bay
    outer = [(u0 - 1.4, -3.5), (u0 + 5 * bay + 1.4, -3.5), (u0 + 5 * bay + 1.4, H), (u0 - 1.4, H)]
    holes = []
    for k in range(5):
        uc = u0 + bay * (k + 0.5)
        if k == 2:
            holes.append(horseshoe(uc, 4.3, 0.0, 5.4))
        else:
            holes.append(segmental(uc, 4.6, 0.0, 5.3, 1.6))
    parts.append(vslab(p0, p1, base, outer, holes, T, stone(1.02), top_c=stone(1.05)))
    d, n = POR_D, POR_N
    for k in range(5):                                       # the red-and-white voussoirs on both faces
        uc = u0 + bay * (k + 0.5)
        for s in (-1, 1):
            if k == 2:
                parts.append(arch_trim(p0, p1, base, uc, 4.3, 5.4, s * (T / 2 + 0.05), RED, r=0.16))
            else:
                R = (4.6 ** 2 / 4 + 1.6 ** 2) / 3.2 + 0.3
                cy = 5.3 + 1.6 - R + 0.3
                a0 = math.atan2(5.3 - cy, 2.3 + 0.3)
                pts = []
                for a in np.linspace(math.pi - a0, a0, 10):
                    xz = p0 + d * (uc + R * math.cos(a)) + n * s * (T / 2 + 0.05)
                    pts.append((xz[0], base + cy + R * math.sin(a), xz[1]))
                parts.append(tube(pts, 0.16, RED, 5))
    # the other ten bays: the stumps of their piers on a low plinth
    for k in list(range(0, 6)) + list(range(10, 16)):
        if 5 <= k <= 10 and k not in (5, 10):
            continue
        if k in (5, 10):
            continue
        u = k * bay
        c = p0 + d * u
        lv = level(c[0], c[1]) or base
        h = 0.9 + 1.2 * float(noise3(np.array([[c[0], 0, c[1]]]), 0.2, 3)[0])
        a = math.atan2(-d[1], d[0])
        parts.append(box(2.8, h + 2.5, T, stone()).R(0, a, 0).T(c[0], lv - 2.5, c[1]))
    for k in (0, 10):                                        # the plinth along the two ruined halves
        ua, ub = k * bay, (k + 5) * bay
        ca, cb = p0 + d * ua, p0 + d * ub
        for j in range(5):
            qa = ca + (cb - ca) * j / 5; qb = ca + (cb - ca) * (j + 1) / 5
            lv = level((qa[0] + qb[0]) / 2, (qa[1] + qb[1]) / 2) or base
            parts.append(seg_wall(qa, qb, T, lv - 2.0, lv + 0.5, stone(0.97)))
    return merge(parts)


# ── Trees (positions from OpenStreetMap) ─────────────────────────────────────
def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def blob(cx, cy, cz, r, flat, col, seed, seg=9, rings=5):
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


BARK = (0.36, 0.29, 0.22)


def oak(x, z, y, h, crown, seed):
    """Holm oak or olive: a short trunk and a broad, rounded, dark crown of a few clumps."""
    rr = np.random.default_rng(seed)
    FOL = (0.22, 0.30, 0.17)
    out = [cyl(0.3, 0.22, h * 0.45, BARK, 6).T(x, y, z)]
    for k in range(4):
        a = rr.uniform(0, 2 * math.pi); d = crown * 0.2 * rr.random()
        out.append(blob(x + d * math.cos(a), y + h * (0.6 + 0.12 * rr.random()), z + d * math.sin(a),
                        crown * (0.3 + 0.08 * rr.random()), 0.7, FOL, seed + k))
    return out


def cypress(x, z, y, h, seed):
    FOL = (0.13, 0.24, 0.12)
    m = lathe([(0.0, 0), (0.55, 0.5), (0.85, h * 0.3), (0.75, h * 0.65), (0.35, h * 0.92), (0.0, h)], FOL, 9)
    crumple(m, 0.18, 1.2, seed)
    return [m.T(x, y, z)]


def palm(x, z, y, h, seed):
    rr = np.random.default_rng(seed)
    lean = rr.normal(0, 0.4, 2)
    top = (x + lean[0], y + h, z + lean[1])
    out = [tube([(x, y, z), (x + lean[0] * 0.4, y + h * 0.5, z + lean[1] * 0.4), top], 0.25, (0.45, 0.38, 0.30), 6)]
    out.append(blob(top[0], top[1] + 0.1, top[2], 1.0, 0.8, (0.26, 0.36, 0.16), seed, 7, 4))
    for k in range(9):
        a = k * 2 * math.pi / 9 + rr.normal(0, 0.2)
        mid = (top[0] + 1.4 * math.cos(a), top[1] + 0.45, top[2] + 1.4 * math.sin(a))
        tip = (top[0] + 3.0 * math.cos(a), top[1] - 0.9, top[2] + 3.0 * math.sin(a))
        out.append(tube([top, mid, tip], 0.32, (0.30, 0.40, 0.18), 4).S(1, 1, 1))
    return out


def trees():
    parts = []
    for i, (nid, x, z) in enumerate(D["tree"]):
        y = level(x, z)
        if y is None or in_box(x, z, SALON):
            continue
        seed = 300 + i * 7
        if -20 <= x <= 50 and -90 <= z <= -40:
            parts += palm(x, z, y, 8 + 3 * (i % 3) / 2, seed)
        elif z > 13 and (i % 4 == 0):
            parts += cypress(x, z, y, 10 + (i % 3), seed)
        elif z > 13:
            parts += oak(x, z, y, 5.5, 5.0, seed)
        else:
            parts += oak(x, z, y, 7.0, 7.5, seed)
    return merge(parts)


def main():
    out = ROOT / "models" / "Q211252"
    out.mkdir(parents=True, exist_ok=True)
    m = merge([ground(), osm_walls(), city_walls(), hedges(), salon(), dar_al_yund(), portico(), trees()])
    tris, size = write_glb(out / "model.glb", [("medina_azahara", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
