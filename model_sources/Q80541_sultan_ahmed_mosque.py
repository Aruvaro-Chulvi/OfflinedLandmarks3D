"""
Sultan Ahmed Mosque, the Blue Mosque (Q80541), Istanbul — the prayer hall with its cascade of domes, the six
minarets, the courtyard and the outer precinct with its walls, gates and gardens, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Sedefkâr Mehmed Ağa (died 1617), pupil of Mimar Sinan, for Sultan Ahmed I, 1609–1616.
Public domain.

What is modelled:
- The prayer hall (65 × 59 m on OpenStreetMap; 64 × 72 m in Wikipedia): grey stone walls with three rows of
  windows, cornice and balustrade, the qibla wall on the south-east, the side entrances under tall portals and
  the two-storey arcaded galleries along the north-east and south-west sides.
- The cascade of domes: the central dome (Ø 23.5 m inside, crown 43 m) on its drum of 28 windows and
  buttresses over a square base; the four semi-domes on their rings of 14 windows, each with three exedrae
  (small half-domes) at its foot; the four corner domes on window drums; the four great octagonal «elephant
  foot» turrets over the piers and four small turrets at the corners of the roof; lead-grey domes with gilded
  finials.
- The six minarets: four at the corners of the hall with three balconies each (≈ 64 m to the finial) and two at
  the outer corners of the courtyard with two balconies (≈ 54 m, OSM): square bases, fluted shafts, lead cones.
- The courtyard (65 × 55 m with its porticos, OSM): outer walls with windows and balustrade, the arcade of
  pointed arches on columns round the open court, 30 small lead domes over the bays, the tall portals of the
  hall and of the north-west entrance (with its small dome on a drum) and the two side portals; the hexagonal
  şadırvan in the middle.
- The imperial pavilion (Hünkâr Kasrı) on the east corner (OSM way 530509287), simplified.
- The outer precinct: its ground following the terrain (lawns, the paved walks, the platform round the mosque),
  the low stone wall with grilled windows on the Hippodrome (north-west), north-east and south-west sides, the
  gates (the Hippodrome gate on the axis, gates A on the north-east and on the south-west), the small corner
  building, and the trees (the 23 OpenStreetMap trees inside the precinct plus others on the lawns).
- Not modelled: the interiors, the tomb, madrasa and the other buildings of the külliye outside the precinct
  (tomb of Ahmed I, madrasa, Arasta bazaar), the Hippodrome, Hagia Sophia (its own model Q12506).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 18055570 (outline 65.4 × 114.1 m, the open court) and its 86 building:parts;
  long axis 133.8°/313.8° → heading 313.8° (the courtyard front faces the Hippodrome, north-west). The origin is
  the centre of the central dome (parts 400562088, 399370328, the turrets 473420154/473433860–62 and the
  semi-domes), 26.3 m south-east of the centroid of the outline.
- Heights: Wikipedia (dome Ø 23.5 m, 43 m high; 28 windows in the dome, 14 in each semi-dome); the OSM balcony
  rings of the minarets (30–31, 36–37, 43–44 m) and minaret heights (64 / 54 m); the other levels measured on
  Commons photos (the courtyard at dusk, the side portals, the views from the Hippodrome) — see meta.json notes.
- Ground: SRTM via tools/terrain.py: the precinct falls ≈ 5 m from the Hippodrome wall to the south-east; the
  hall floor and the courtyard are one level (y = 0, the ground in front of the north-west gate).

Axes (docs/MODEL_SPEC.md): +Y up, the courtyard front faces +Z (north-west, heading 313.8°), +X points to 223.8°
(south-west). Origin at the centre of the central dome.

    python model_sources/Q80541_sultan_ahmed_mosque.py   -> models/Q80541/model.glb (+ footprint in meta.json)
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
from meshkit import Mesh, merge, box, cyl, lathe, tube, extrude, cap, triangulate, crumple, noise3, fbm, write_glb, METAL  # noqa: E402

QID = "Q80541"
rng = np.random.default_rng(1609)

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = (0.79, 0.79, 0.77)            # grey limestone and marble of the walls
STONE_D = (0.66, 0.66, 0.64)          # in the shade of the porticos and galleries
TRIM = (0.88, 0.88, 0.85)             # cornices, balustrades, columns
LEAD = (0.55, 0.58, 0.62)             # lead domes
LEAD_D = (0.46, 0.49, 0.53)           # flat lead roofs, ribs
CONE = (0.40, 0.44, 0.50)             # the lead cones of the minarets
WIN = (0.15, 0.16, 0.18)
DOOR = (0.20, 0.21, 0.18)             # bronze-clad doors
ARCH = (0.86, 0.80, 0.74)             # voussoirs
GOLD = (0.83, 0.66, 0.30)
MARBLE = (0.86, 0.85, 0.82)           # courtyard pavement
PAVE = (0.70, 0.69, 0.66)             # walks of the precinct
LAWN = (0.40, 0.52, 0.28)
BRICK = (0.62, 0.38, 0.30)
TRUNK = (0.45, 0.40, 0.33)
TREES = [(0.25, 0.41, 0.19), (0.29, 0.45, 0.21), (0.22, 0.37, 0.18)]
CYPRESS = (0.15, 0.29, 0.14)
WATER = (0.29, 0.43, 0.50)

FOUND = -6.0

# ── Plan (OpenStreetMap relation 18055570 and its parts, model metres, origin = centre of the dome) ──
HX = 32.7                                 # outline: x ±32.7
HZ0, HZ1 = -30.9, 28.0                    # prayer hall (outline; north-west wall at the courtyard)
BX = 28.6                                 # the hall body; the galleries stand between BX and HX
CZ1 = 83.2                                # north-west wall of the courtyard
IX, IZ0, IZ1 = 23.3, 36.4, 74.5           # open court (relation inner way 1316198873)
CRT = (0.0, 55.45)                        # centre of the court: the şadırvan
HALL_MIN = [(30.7, -28.5), (-30.7, -28.5), (-30.7, 25.5), (30.7, 25.5)]    # 398738731/34/36/38 (symmetrised)
COURT_MIN = [(-31.4, 82.3), (31.4, 82.3)]                                  # 398738740/42
SEMI_R = 11.75
SEMI = [(0.0, -SEMI_R), (0.0, SEMI_R), (-SEMI_R, 0.0), (SEMI_R, 0.0)]
CORNER_DOMES = [(-22.3, -21.5), (22.3, -21.5), (-22.3, 21.8), (22.3, 21.8)]   # 473433863–65, 398745128
PIERS = [(-15.0, -15.0), (15.0, -15.0), (-15.0, 15.0), (15.0, 15.0)]        # elephant-foot turrets
SMALL_TURRETS = [(26.4, -15.0), (-26.6, -14.5), (26.4, 16.0), (-26.6, 16.5)]  # 474455802/06, 474459842/45
KASRI = [(-61.0, -20.4), (-61.4, -41.9), (-50.9, -42.0), (-50.7, -28.9), (-40.6, -29.1), (-40.5, -22.9),
         (-42.5, -22.8), (-42.4, -18.9), (-45.8, -18.8), (-45.9, -20.6)]   # way 530509287
PRECINCT = [(57.4, -42.9), (68.7, 95.3), (69.5, 102.5), (59.8, 103.6), (-5.1, 110.9), (-87.5, 120.2),
            (-92.0, 114.0), (-93.6, 93.8), (-96.9, 41.2), (-99.6, -0.9), (-62.4, -43.0), (-36.0, -43.0)]
WALL_NW = [(69.5, 102.5), (59.8, 103.6), (-5.1, 110.9), (-87.5, 120.2)]       # way 1395779279
WALL_NE = [(-92.0, 114.0), (-93.6, 93.8), (-96.7, 44.8), (-96.9, 41.2), (-99.6, -0.9)]   # way 407941424
WALL_SW = [(57.4, -42.9), (68.7, 95.3), (69.5, 102.5)]                      # edge of the park 333534274
GATES = [(0.0, 110.3, 7.0, 10.0), (-96.9, 42.0, 5.0, 7.5), (63.0, 25.0, 5.0, 7.5)]   # (x, z, width, height)
CORNER_HOUSE = [(-94.6, 121.0), (-87.5, 120.2), (-88.3, 113.4), (-95.4, 114.2)]   # way 1395779278
OSM_TREES = [(42.4, 18.7), (54.0, -36.1), (56.0, 6.0), (55.9, 35.9), (57.7, 55.3), (60.8, 83.9), (49.8, 94.9),
             (33.8, 104.8), (44.1, 68.0), (19.7, 106.9), (2.6, 109.6), (-12.5, 114.4), (-32.7, 116.4),
             (-49.1, 118.6), (-71.4, 120.7), (-56.9, 85.3), (-61.0, 67.7), (-75.9, 54.0), (-59.8, 45.3),
             (-74.6, 3.3), (-90.9, 12.8), (-80.9, 22.6)]
FOOTPRINT = [(58.5, -44.0), (70.0, 95.0), (70.8, 103.5), (-5.0, 112.2), (-96.0, 122.2), (-97.0, 114.0),
             (-98.3, 41.0), (-101.0, -1.0), (-63.0, -44.0)]


# ── Terrain (models/Q80541/terrain.json, model y with 0 at ground_at) ────────
def _terrain():
    D = ROOT / "models" / QID
    t = json.loads((D / "terrain.json").read_text(encoding="utf-8"))
    meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
    n = t["n"]
    q = np.frombuffer(base64.b64decode(t["h"]), "<i2").reshape(n, n).astype(float)
    H = np.where(q == -32768, np.nan, t["off"] + q / 10.0)
    H = np.where(np.isnan(H), np.nanmean(H), H)
    th = math.pi - math.radians(meta["heading"]); c, s_ = math.cos(th), math.sin(th)

    def T(x, z):
        x = np.asarray(x, float); z = np.asarray(z, float)
        e = x * c + z * s_; no = -(-x * s_ + z * c)
        fi = np.clip((e - t["x0"]) / t["c"], 0, n - 1.0001); fj = np.clip((t["y0"] - no) / t["c"], 0, n - 1.0001)
        i0 = np.floor(fi).astype(int); j0 = np.floor(fj).astype(int); a = fi - i0; b = fj - j0
        return H[j0, i0] * (1 - a) * (1 - b) + H[j0, i0 + 1] * a * (1 - b) + H[j0 + 1, i0] * (1 - a) * b + H[j0 + 1, i0 + 1] * a * b
    ga = meta.get("ground_at") or [0, 0]
    t0 = float(T(*ga))

    def smooth(x, z):                       # a 3 × 3 average over 8 m: the SRTM cells are noisy
        acc = 0.0
        for dx in (-8.0, 0.0, 8.0):
            for dz in (-8.0, 0.0, 8.0):
                acc = acc + T(np.asarray(x, float) + dx, np.asarray(z, float) + dz)
        return acc / 9.0 - t0
    return smooth


_TC = []


def ground_y(x, z):
    if not _TC:
        _TC.append(_terrain())
    return _TC[0](x, z)


# ── Small helpers (as in Q652046 / Q12506) ───────────────────────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def oquad(pts, c, out):
    P = np.array(pts, float)
    m = Mesh(P, [(0, 1, 2), (0, 2, 3)], c)
    n = np.cross(P[1] - P[0], P[2] - P[0])
    if np.dot(n, out) < 0:
        m.f = m.f[:, ::-1]
    return m


def arched_win(axis, coord, sgn, u, y0, y1, w, c=WIN, n=4):
    r = w / 2
    pts = [(u - r, y0), (u + r, y0), (u + r, y1 - r)]
    pts += [(u + r * math.cos(t), y1 - r + r * math.sin(t)) for t in np.linspace(0, math.pi, n + 2)[1:-1]]
    pts += [(u - r, y1 - r)]
    p2, tr = triangulate(pts)
    off = coord + sgn * 0.06
    if axis == "x":
        v = np.stack([np.full(len(p2), off), p2[:, 1], p2[:, 0]], 1); out = (sgn, 0, 0)
    else:
        v = np.stack([p2[:, 0], p2[:, 1], np.full(len(p2), off)], 1); out = (0, 0, sgn)
    m = Mesh(v, tr, c)
    a, b, cc = v[tr[0, 0]], v[tr[0, 1]], v[tr[0, 2]]
    if np.dot(np.cross(b - a, cc - a), out) < 0:
        m.f = m.f[:, ::-1]
    return m


def rev(prof, c, cx=0.0, cz=0.0, a0=0.0, a1=2 * math.pi, seg=24):
    full = abs((a1 - a0) - 2 * math.pi) < 1e-9
    n = seg if full else seg + 1
    a = np.linspace(a0, a1, seg, endpoint=False) if full else np.linspace(a0, a1, n)
    v, f = [], []
    for r, y in prof:
        v += [(cx + r * math.cos(t), y, cz + r * math.sin(t)) for t in a]
    for i in range(len(prof) - 1):
        for j in range(seg):
            k = (j + 1) % n
            p, q = i * n + j, i * n + k
            f += [(p, p + n, q + n), (p, q + n, q)]
    return Mesh(v, f, c)


def half_wall(r, y0, y1, c, cx, cz, a0, a1):
    p0 = (cx + r * math.cos(a0), cz + r * math.sin(a0))
    p1 = (cx + r * math.cos(a1), cz + r * math.sin(a1))
    mid = (a0 + a1) / 2
    return oquad([(p0[0], y0, p0[1]), (p1[0], y0, p1[1]), (p1[0], y1, p1[1]), (p0[0], y1, p0[1])], c,
                 (-math.cos(mid), 0, -math.sin(mid)))


def dome_prof(R, y0, H, n=8, r_top=0.0):
    ts = np.linspace(math.pi / 2, 0, n + 1)
    return [(max(R * math.sin(t), r_top), y0 + H * math.cos(t)) for t in ts]


def ring_windows(cx, cz, r, y0, y1, n, w, a0=0.0, a1=2 * math.pi, c=WIN):
    ms = []
    step = (a1 - a0) / n
    for i in range(n):
        a = a0 + step * (i + 0.5)
        ca, sa = math.cos(a), math.sin(a)
        tx, tz = -sa, ca
        rr = r + 0.07
        px, pz = cx + rr * ca, cz + rr * sa
        ms.append(oquad([(px - tx * w / 2, y0, pz - tz * w / 2), (px + tx * w / 2, y0, pz + tz * w / 2),
                         (px + tx * w / 2, y1, pz + tz * w / 2), (px - tx * w / 2, y1, pz - tz * w / 2)], c, (ca, 0, sa)))
    return ms


def finial(x, y, z, s=1.0):
    """The gilded alem: stacked balls and the crescent, s = scale (1 ≈ 3.3 m)."""
    ms = [cyl(0.06 * s, 0.06 * s, 2.6 * s, GOLD, 6, caps=False).T(x, y, z)]
    for yb, rb in ((0.55, 0.32), (1.25, 0.26), (1.85, 0.2)):
        ms.append(lathe([(1e-3, -rb), (rb * 0.87, -rb * 0.5), (rb, 0), (rb * 0.87, rb * 0.5), (1e-3, rb)],
                        GOLD, 8).S(s).T(x, y + yb * s, z))
    pts = [(x + 0.55 * s * math.sin(t), y + (2.75 + 0.55 * math.cos(t)) * s, z) for t in np.linspace(-2.3, 2.3, 9)]
    ms.append(tube(pts, 0.08 * s, GOLD, 5))
    return ms


def small_dome(cx, cz, y0, r, h, c=LEAD, seg=12, fin=0.3, drum=0.0):
    ms = []
    if drum:
        ms.append(rev([(r + 0.1, y0), (r + 0.1, y0 + drum), (r - 0.05, y0 + drum)], STONE, cx, cz, seg=seg))
        y0 += drum
    ms.append(rev(dome_prof(r, y0, h, 5), c, cx, cz, seg=seg))
    if fin:
        ms += finial(cx, y0 + h - 0.1, cz, fin)
    return ms


def turret(cx, cz, y0, y1, r, dome_h, fin=0.45, win=True):
    """An octagonal domed turret (the elephant-foot turrets and the little roof turrets)."""
    ms = [rev([(r, y0), (r, y1)], STONE, cx, cz, seg=8),
          rev([(r + 0.25, y1), (r + 0.25, y1 + 0.45), (r - 0.1, y1 + 0.45)], TRIM, cx, cz, seg=8)]
    if win:
        ms += ring_windows(cx, cz, r, y0 + (y1 - y0) * 0.55, y0 + (y1 - y0) * 0.85, 8, r * 0.4)
    ms.append(rev(dome_prof(r + 0.05, y1 + 0.45, dome_h, 5), LEAD, cx, cz, seg=12))
    ms += finial(cx, y1 + 0.35 + dome_h, cz, fin)
    return ms


def inside(px, pz, P):
    P = np.asarray(P, float); px = np.atleast_1d(px).astype(float); pz = np.atleast_1d(pz).astype(float)
    ins = np.zeros(len(px), bool)
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        m = (zi > pz) != (zj > pz)
        xc = (xj - xi) * (pz - zi) / np.where(zj - zi == 0, 1e-12, zj - zi) + xi
        ins ^= m & (px < xc)
    return ins


def seg_dist(px, pz, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a
    t = np.clip(((px - a[0]) * d[0] + (pz - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(px - a[0] - t * d[0], pz - a[1] - t * d[1])


def balustrade(ring, y, h=1.1, closed=True):
    """A stone balustrade: a plinth, posts and a rail along a ring of (x, z) points."""
    ms = []
    n = len(ring)
    for i in range(n if closed else n - 1):
        (x0, z0), (x1, z1) = ring[i], ring[(i + 1) % n]
        L = math.hypot(x1 - x0, z1 - z0)
        a = math.atan2(x1 - x0, z1 - z0)
        mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
        ms.append(box(0.5, 0.3, L, TRIM).R(0, a, 0).T(mx, y, mz))
        ms.append(box(0.45, 0.22, L, TRIM).R(0, a, 0).T(mx, y + h - 0.22, mz))
        k = max(1, int(L / 1.6))
        for j in range(k + 1):
            t = j / k
            ms.append(box(0.3, h - 0.5, 0.3, TRIM).T(x0 + (x1 - x0) * t, y + 0.3, z0 + (z1 - z0) * t))
    return ms


# ── The prayer hall ──────────────────────────────────────────────────────────
H_WALL = 18.0         # cornice of the hall
H_ROOF = 18.5


def hall():
    ms = []
    rect = [(-BX, HZ0), (BX, HZ0), (BX, HZ1), (-BX, HZ1)]
    ms.append(extrude(rect, FOUND, H_WALL, STONE, top=False))
    ms.append(extrude([(-BX - 0.4, HZ0 - 0.4), (BX + 0.4, HZ0 - 0.4), (BX + 0.4, HZ1 + 0.4), (-BX - 0.4, HZ1 + 0.4)],
                      H_WALL, H_ROOF, TRIM, top_c=LEAD_D))
    ms += balustrade([(-BX - 0.2, HZ0 - 0.2), (BX + 0.2, HZ0 - 0.2), (BX + 0.2, HZ1 + 0.2), (-BX - 0.2, HZ1 + 0.2)],
                     H_ROOF)
    ms.append(extrude([(-BX - 0.25, HZ0 - 0.25), (BX + 0.25, HZ0 - 0.25), (BX + 0.25, HZ1 + 0.25), (-BX - 0.25, HZ1 + 0.25)],
                      FOUND, 0.6, STONE_D, top=False))
    # windows: the qibla wall (three rows), the side walls above the galleries, the courtyard wall above the portico
    us = np.linspace(-23.0, 23.0, 9)
    for u in us:
        ms.append(arched_win("z", HZ0, -1, float(u), 2.2, 6.0, 1.9, n=1))
        ms.append(arched_win("z", HZ0, -1, float(u), 8.0, 12.2, 1.9))
        if abs(u) > 4:
            ms.append(arched_win("z", HZ0, -1, float(u), 13.8, 16.6, 1.5))
    for x, s in ((-BX, -1), (BX, 1)):
        for u in np.linspace(-22.0, 20.0, 8):
            ms.append(arched_win("x", x, s, float(u), 12.4, 16.6, 1.8))
        for u in (-28.0, 24.0):
            ms.append(arched_win("x", x, s, u, 2.2, 6.0, 1.6, n=1))
            ms.append(arched_win("x", x, s, u, 8.0, 12.0, 1.6))
    for u in np.linspace(-22.0, 22.0, 7):
        if abs(u) > 4:
            ms.append(arched_win("z", HZ1, 1, float(u), 11.6, 16.4, 1.8))
    # the mihrab: a shallow projection in the middle of the qibla wall
    ms.append(B(-4.5, 4.5, FOUND, 14.5, HZ0 - 1.2, HZ0, STONE))
    ms.append(B(-4.8, 4.8, 14.5, 15.1, HZ0 - 1.5, HZ0, TRIM))
    return ms


def galleries():
    """The two-storey arcaded galleries along the north-east and south-west sides, with the side portals."""
    ms = []
    z0, z1 = -25.6, 22.6
    for s in (-1, 1):
        xo = s * (HX - 0.3)
        x0, x1 = sorted((s * BX, s * HX))
        ms.append(B(x0, x1, FOUND, 0.6, z0, z1, STONE_D))
        ms.append(B(x0, x1, 4.6, 5.2, z0, z1, TRIM))                    # floor of the upper storey
        ms.append(B(x0 - 0.15, x1 + 0.15, 10.3, 10.9, z0 - 0.15, z1 + 0.15, TRIM))
        ms.append(B(x0, x1, 10.9, 11.4, z0, z1, LEAD_D))
        # ground storey: piers with arched openings; upper storey: columns and pointed arches
        zs = np.linspace(z0 + 0.4, z1 - 0.4, 13)
        for z in zs:
            if abs(z) < 4.5:
                continue
            ms.append(B(xo - 0.35, xo + 0.35, 0.6, 4.6, float(z) - 0.6, float(z) + 0.6, STONE))
            ms.append(cyl(0.22, 0.22, 4.4, TRIM, 6, caps=False).T(xo, 5.2, float(z)))
        for za, zb in zip(zs[:-1], zs[1:]):
            if abs((za + zb) / 2) < 4.5:
                continue
            r = (zb - za) / 2
            mz = (za + zb) / 2
            for yb, kk in ((2.9, 0.9), (8.2, 1.0)):
                arc = [(xo, yb + r * kk * math.sin(t), mz - r * math.cos(t)) for t in np.linspace(0, math.pi, 7)]
                ms.append(tube(arc, 0.16, TRIM, 4))
        # the dark inner wall of the gallery (the hall wall behind the arcade)
        ms.append(oquad([(s * (BX + 0.08), 0.6, z0), (s * (BX + 0.08), 0.6, z1), (s * (BX + 0.08), 10.3, z1),
                         (s * (BX + 0.08), 10.3, z0)], STONE_D, (s, 0, 0)))
        # the side portal (tourist entrance) in the middle, tall, with its muqarnas niche
        px0, px1 = sorted((s * (BX - 0.1), s * (HX + 0.9)))
        ms.append(B(px0, px1, FOUND, 17.0, -4.4, 4.4, STONE))
        ms.append(B(px0 - 0.2, px1 + 0.2, 16.6, 17.4, -4.6, 4.6, TRIM))
        ms.append(arched_win("x", s * (HX + 0.9), s, 0.0, 0.6, 12.5, 5.2, STONE_D, n=6))
        ms.append(arched_win("x", s * (HX + 0.9) + s * 0.04, s, 0.0, 0.6, 5.8, 2.6, DOOR, n=5))
    return ms


# ── The cascade of domes ─────────────────────────────────────────────────────
def domes():
    ms = []
    # corner domes on octagonal window drums
    for cx, cz in CORNER_DOMES:
        ms.append(rev([(4.9, H_ROOF), (4.9, 21.4)], STONE, cx, cz, seg=8))
        ms += ring_windows(cx, cz, 4.9, 19.3, 21.0, 8, 1.0)
        ms.append(rev([(5.15, 21.4), (5.15, 21.8), (4.6, 21.8)], TRIM, cx, cz, seg=8))
        ms.append(rev(dome_prof(4.6, 21.8, 3.6, 6), LEAD, cx, cz, seg=16))
        ms += finial(cx, 25.3, cz, 0.42)
    # the four semi-domes, each with its three exedrae at the foot
    R = SEMI_R + 0.25
    for cx, cz in SEMI:
        out = math.atan2(cz, cx)
        a0, a1 = out - math.pi / 2, out + math.pi / 2
        for da in (-math.radians(62), 0.0, math.radians(62)):
            a = out + da
            ex, ez = cx + (R - 0.6) * math.cos(a), cz + (R - 0.6) * math.sin(a)
            b0, b1 = a - math.pi / 2, a + math.pi / 2
            re = 4.0 if da else 4.6
            ms.append(rev([(re, H_ROOF), (re, 21.3)], STONE, ex, ez, b0, b1, 10))
            ms += ring_windows(ex, ez, re, 19.2, 20.9, 5, 0.85, b0, b1)
            ms.append(rev([(re + 0.25, 21.3), (re + 0.25, 21.6), (re - 0.2, 21.6)], TRIM, ex, ez, b0, b1, 10))
            ms.append(rev(dome_prof(re - 0.1, 21.6, re * 0.62, 5), LEAD, ex, ez, b0, b1, 12))
        ms.append(rev([(R, H_ROOF), (R, 24.6)], STONE, cx, cz, a0, a1, 22))
        ms += ring_windows(cx, cz, R, 22.2, 24.2, 14, 1.15, a0, a1)
        for i in range(1, 14):
            a = a0 + math.pi * i / 14
            ms.append(B(-0.35, 0.35, 21.6, 24.9, -0.55, 0.55, STONE).R(0, -a, 0).T(cx + (R + 0.3) * math.cos(a), 0,
                                                                                cz + (R + 0.3) * math.sin(a)))
        ms.append(rev([(R + 0.4, 24.6), (R + 0.4, 25.0), (R - 0.4, 25.0)], TRIM, cx, cz, a0, a1, 22))
        prof = dome_prof(R - 0.2, 25.0, 6.2, 8)
        ms.append(rev(prof, LEAD, cx, cz, a0, a1, 24))
        ms.append(half_wall(R, H_ROOF, 31.2, STONE, cx, cz, a0, a1))
        for i in range(1, 12):                    # lead ribs
            a = a0 + math.pi * i / 12
            pts = [(cx + (r + 0.08) * math.cos(a), y + 0.03, cz + (r + 0.08) * math.sin(a)) for r, y in prof[:-2]]
            ms.append(tube(pts, 0.1, LEAD_D, 4))
    # the square base of the central dome (pendentives and the four great arches), the elephant-foot turrets
    S = 12.6
    ms.append(extrude([(-S, -S), (S, -S), (S, S), (-S, S)], H_ROOF, 27.0, STONE, top_c=LEAD_D))
    ms.append(extrude([(-S - 0.35, -S - 0.35), (S + 0.35, -S - 0.35), (S + 0.35, S + 0.35), (-S - 0.35, S + 0.35)],
                      26.6, 27.3, TRIM, top_c=LEAD_D))
    for cx, cz in PIERS:
        ms += turret(cx, cz, H_ROOF, 28.8, 2.7, 2.5, 0.5)
    for cx, cz in SMALL_TURRETS:
        ms += turret(cx, cz, H_ROOF, 21.6, 1.05, 1.2, 0.25, win=False)
    # the drum with 28 windows and its buttresses
    Rd = 12.8
    ms.append(cyl(Rd, Rd, 6.3, STONE, 56, caps=False).T(0, 27.3, 0))
    ms += ring_windows(0.0, 0.0, Rd, 28.6, 32.4, 28, 1.25)
    for i in range(28):
        a = 2 * math.pi * i / 28
        ms.append(B(-0.45, 0.45, 27.3, 33.4, -0.75, 0.75, STONE).R(0, -a, 0).T((Rd + 0.45) * math.cos(a), 0,
                                                                              (Rd + 0.45) * math.sin(a)))
    ms.append(rev([(Rd + 0.6, 33.2), (Rd + 0.6, 33.7), (Rd - 0.6, 33.7)], TRIM, seg=56))
    # the central dome: lead shell with ribs, the crown ring and the gilded finial (crown 43 m)
    prof = dome_prof(Rd - 0.4, 33.7, 9.3, 12)
    ms.append(rev(prof, LEAD, seg=56))
    for i in range(28):
        a = 2 * math.pi * (i + 0.5) / 28
        pts = [((r + 0.1) * math.cos(a), y + 0.04, (r + 0.1) * math.sin(a)) for r, y in prof[:-3]]
        ms.append(tube(pts, 0.13, LEAD_D, 4))
    ms.append(cyl(0.9, 0.6, 0.6, LEAD, 10).T(0, 42.85, 0))
    ms += finial(0.0, 43.3, 0.0, 1.1)
    return ms


# ── Minarets ─────────────────────────────────────────────────────────────────
def balcony(x, z, y, r_shaft, r_b):
    """A şerefe: corbelled cone under it, the floor, a parapet."""
    return [rev([(r_shaft, y - 1.6), (r_b, y), (r_b, y + 0.15), (r_shaft, y + 0.15)], STONE, x, z, seg=16),
            rev([(r_b, y + 0.15), (r_b, y + 1.15), (r_b - 0.15, y + 1.15), (r_b - 0.15, y + 0.15)], TRIM, x, z, seg=16)]


def minaret(x, z, base_top, balconies, shaft_top, cone_top, fin_s):
    ms = [B(x - 2.3, x + 2.3, FOUND, base_top, z - 2.3, z + 2.3, STONE),
          B(x - 2.5, x + 2.5, base_top - 0.4, base_top + 0.2, z - 2.5, z + 2.5, TRIM)]
    ms.append(rev([(2.3, base_top + 0.2), (1.95, base_top + 2.2)], STONE, x, z, seg=16))
    y = base_top + 2.2
    r = 1.8
    for yb in balconies:
        ms.append(rev([(r, y), (r, yb - 1.6)], STONE, x, z, seg=16))
        ms += balcony(x, z, yb, r, r + 1.15)
        y = yb + 0.15
        r -= 0.08
    ms.append(rev([(r - 0.1, y), (r - 0.1, shaft_top - 0.3), (r + 0.2, shaft_top)], STONE, x, z, seg=16))
    ms.append(rev([(r + 0.2, shaft_top), (0.05, cone_top)], CONE, x, z, seg=16))
    ms += finial(x, cone_top - 0.2, z, fin_s)
    return ms


def minarets():
    ms = []
    for x, z in HALL_MIN:            # three balconies (OSM rings 473823707–14 at 30–31, 36–37, 43–44 m)
        ms += minaret(x, z, H_ROOF + 1.1, (30.5, 37.0, 43.5), 51.5, 61.4, 0.7)
    for x, z in COURT_MIN:           # two balconies (OSM rings 473823716/19), 54 m
        ms += minaret(x, z, 12.6, (30.5, 37.0), 44.0, 52.4, 0.6)
    return ms


# ── The courtyard ────────────────────────────────────────────────────────────
C_WALL = 11.2


def courtyard():
    ms = []
    outer = [(-HX, HZ1), (HX, HZ1), (HX, CZ1), (-HX, CZ1)]
    inner = [(-IX, IZ0), (IX, IZ0), (IX, IZ1), (-IX, IZ1)]
    for wall, out in (([(-HX, HZ1), (-HX, CZ1)], (-1, 0, 0)), ([(-HX, CZ1), (HX, CZ1)], (0, 0, 1)),
                      ([(HX, CZ1), (HX, HZ1)], (1, 0, 0))):
        (ax, az), (bx, bz) = wall
        ms.append(oquad([(ax, FOUND, az), (bx, FOUND, bz), (bx, C_WALL, bz), (ax, C_WALL, az)], STONE, out))
        ins = (-out[0], 0, -out[2])
        sh = 0.9
        ms.append(oquad([(ax + ins[0] * sh, 0.0, az + ins[2] * sh), (bx + ins[0] * sh, 0.0, bz + ins[2] * sh),
                         (bx + ins[0] * sh, 9.6, bz + ins[2] * sh), (ax + ins[0] * sh, 9.6, az + ins[2] * sh)],
                        STONE_D, ins))
    ms.append(extrude(outer, 9.6, C_WALL, STONE, holes=[inner], top_c=LEAD_D))
    ms.append(extrude([(-HX - 0.3, HZ1), (HX + 0.3, HZ1), (HX + 0.3, CZ1 + 0.3), (-HX - 0.3, CZ1 + 0.3)],
                      C_WALL - 0.4, C_WALL + 0.1, TRIM, holes=[[(-IX + 0.2, IZ0 + 0.2), (IX - 0.2, IZ0 + 0.2),
                                                               (IX - 0.2, IZ1 - 0.2), (-IX + 0.2, IZ1 - 0.2)]],
                      top_c=LEAD_D))
    ms += balustrade([(-HX - 0.1, HZ1 + 0.3), (-HX - 0.1, CZ1 + 0.1), (HX + 0.1, CZ1 + 0.1), (HX + 0.1, HZ1 + 0.3)],
                     C_WALL + 0.1, closed=False)
    ms.append(cap(outer, 0.05, STONE_D, holes=[inner]))
    ms.append(cap(inner, 0.04, MARBLE))
    # two rows of windows on the outer walls
    for z in np.linspace(HZ1 + 4.5, CZ1 - 4.5, 7):
        for x, s in ((-HX, -1), (HX, 1)):
            if abs(z - CRT[1]) < 5:
                continue
            ms.append(arched_win("x", x, s, float(z), 1.4, 4.8, 1.6, n=1))
            ms.append(arched_win("x", x, s, float(z), 6.0, 9.6, 1.5))
    for x in np.linspace(-HX + 4.5, HX - 4.5, 8):
        if abs(x) < 6:
            continue
        ms.append(arched_win("z", CZ1, 1, float(x), 1.4, 4.8, 1.6, n=1))
        ms.append(arched_win("z", CZ1, 1, float(x), 6.0, 9.6, 1.5))
    # the arcade round the court: columns and pointed arches
    def run(p0, p1, n):
        P0, P1 = np.array(p0, float), np.array(p1, float)
        pts = [P0 + (P1 - P0) * t for t in np.linspace(0, 1, n + 1)]
        for p in pts:
            ms.append(cyl(0.42, 0.42, 5.4, TRIM, 8, caps=False).T(p[0], 0.4, p[1]))
            ms.append(B(p[0] - 0.6, p[0] + 0.6, 0.0, 0.4, p[1] - 0.6, p[1] + 0.6, STONE_D))
            ms.append(B(p[0] - 0.55, p[0] + 0.55, 5.8, 6.3, p[1] - 0.55, p[1] + 0.55, TRIM))
        for a, b in zip(pts[:-1], pts[1:]):
            r = float(np.linalg.norm(b - a)) / 2
            d = (b - a) / (2 * r)
            mid = (a + b) / 2
            arc = [(mid[0] - d[0] * r * math.cos(t), 6.3 + r * 0.95 * math.sin(t) * (1 + 0.25 * math.sin(t)),
                    mid[1] - d[1] * r * math.cos(t)) for t in np.linspace(0, math.pi, 9)]
            ms.append(tube(arc, 0.26, ARCH, 4))
        # the spandrel wall over the arches
        nrm = np.array([P1[1] - P0[1], -(P1[0] - P0[0])], float)
        nrm /= np.linalg.norm(nrm)
        if np.dot(nrm, np.array(CRT) - (P0 + P1) / 2) < 0:
            nrm = -nrm
        ms.append(oquad([(P0[0], 9.4, P0[1]), (P1[0], 9.4, P1[1]), (P1[0], 9.6, P1[1]), (P0[0], 9.6, P0[1])],
                        STONE, (nrm[0], 0, nrm[1])))
    run((-IX, IZ0), (IX, IZ0), 6)
    run((IX, IZ0), (IX, IZ1), 6)
    run((IX, IZ1), (-IX, IZ1), 6)
    run((-IX, IZ1), (-IX, IZ0), 6)
    for P0, P1 in (((-IX, IZ0), (IX, IZ0)), ((IX, IZ0), (IX, IZ1)), ((IX, IZ1), (-IX, IZ1)), ((-IX, IZ1), (-IX, IZ0))):
        n = np.array([P1[1] - P0[1], -(P1[0] - P0[0])], float); n /= np.linalg.norm(n)
        if np.dot(n, np.array(CRT) - (np.array(P0) + np.array(P1)) / 2) < 0:
            n = -n
        for y0, y1 in ((6.3, 9.4),):
            ms.append(oquad([(P0[0] - n[0] * 0.3, y0 + 2.4, P0[1] - n[1] * 0.3), (P1[0] - n[0] * 0.3, y0 + 2.4, P1[1] - n[1] * 0.3),
                             (P1[0] - n[0] * 0.3, y1, P1[1] - n[1] * 0.3), (P0[0] - n[0] * 0.3, y1, P0[1] - n[1] * 0.3)],
                            STONE, (n[0], 0, n[1])))
    # the 30 domes over the bays (9 on the hall side and the front, 6 more on each side)
    xs = np.linspace(-28.0, 28.0, 9)
    zs = np.linspace(32.2, 78.8, 8)
    pos = [(float(x), 32.2) for x in xs] + [(float(x), 78.8) for x in xs if abs(x) > 1]
    pos += [(s * 28.0, float(z)) for s in (-1, 1) for z in zs[1:-1]]
    for x, z in pos:
        big = (z < 40 and abs(x) < 1)
        ms += small_dome(x, z, C_WALL - 0.3, 3.3 if big else 2.85, 2.6 if big else 2.25, seg=14, fin=0.3,
                         drum=1.0 if big else 0.6)
    # the portal of the prayer hall (in the middle of the hall-side portico)
    ms.append(B(-4.2, 4.2, 0.0, 16.6, HZ1, IZ0 - 0.2, STONE))
    ms.append(B(-4.4, 4.4, 16.2, 17.0, HZ1, IZ0, TRIM))
    ms.append(arched_win("z", IZ0 - 0.2, 1, 0.0, 0.0, 12.0, 5.0, STONE_D, n=6))
    ms.append(arched_win("z", IZ0 - 0.16, 1, 0.0, 0.0, 5.6, 2.6, DOOR, n=5))
    # the north-west portal (main entrance from the Hippodrome) with its small dome on a drum
    ms.append(B(-4.6, 4.6, FOUND, 17.6, CZ1 - 3.0, CZ1 + 1.6, STONE))
    ms.append(B(-4.8, 4.8, 17.2, 18.0, CZ1 - 3.2, CZ1 + 1.8, TRIM))
    ms.append(arched_win("z", CZ1 + 1.6, 1, 0.0, 0.0, 13.0, 5.4, STONE_D, n=6))
    ms.append(arched_win("z", CZ1 + 1.64, 1, 0.0, 0.0, 6.0, 2.8, DOOR, n=5))
    ms.append(arched_win("z", CZ1 - 3.0, -1, 0.0, 0.0, 7.0, 3.4, STONE_D, n=5))
    ms += small_dome(0.0, CZ1 - 0.7, 18.0, 3.2, 2.6, seg=16, fin=0.4, drum=1.8)
    # the two side portals of the courtyard (a portico dome stands behind each)
    for s in (-1, 1):
        x0, x1 = sorted((s * (HX - 1.0), s * (HX + 1.4)))
        ms.append(B(x0, x1, FOUND, 15.6, CRT[1] - 4.2, CRT[1] + 4.2, STONE))
        ms.append(B(x0 - 0.2, x1 + 0.2, 15.2, 16.0, CRT[1] - 4.4, CRT[1] + 4.4, TRIM))
        ms.append(arched_win("x", s * (HX + 1.4), s, CRT[1], 0.0, 11.5, 5.0, STONE_D, n=6))
        ms.append(arched_win("x", s * (HX + 1.44), s, CRT[1], 0.0, 5.6, 2.6, DOOR, n=5))
        ms.append(arched_win("x", s * (HX - 1.0), -s, CRT[1], 0.0, 6.5, 3.2, STONE_D, n=5))
    return ms


def sadirvan():
    """The hexagonal ablution fountain in the middle of the court."""
    cx, cz = CRT
    ms = [rev([(3.6, 0.0), (3.6, 0.35), (0.0, 0.35)], MARBLE, cx, cz, seg=6)]
    for i in range(6):
        a = 2 * math.pi * i / 6
        ms.append(cyl(0.26, 0.26, 4.0, TRIM, 8, caps=False).T(cx + 2.75 * math.cos(a), 0.35, cz + 2.75 * math.sin(a)))
    ms.append(rev([(2.95, 4.35), (3.05, 4.35), (3.05, 5.3), (2.6, 5.3)], TRIM, cx, cz, seg=6))
    ms.append(rev([(1.7, 0.35), (1.7, 1.5), (1.5, 1.5), (1.5, 1.2), (0.0, 1.2)], TRIM, cx, cz, seg=6))
    ms.append(rev([(1.45, 1.25), (0.0, 1.25)], WATER, cx, cz, seg=6))
    ms.append(cyl(0.35, 0.25, 1.2, TRIM, 8).T(cx, 1.2, cz))
    ms.append(rev(dome_prof(2.7, 5.3, 2.2, 6), LEAD, cx, cz, seg=18))
    ms += finial(cx, 7.4, cz, 0.35)
    return ms


# ── The imperial pavilion ────────────────────────────────────────────────────
def kasri():
    ms = []
    g = lambda x, z: float(ground_y(x, z))
    P = KASRI
    ms.append(extrude(P, FOUND, 9.8, STONE, top=False))
    ms.append(extrude([(x, z) for x, z in P], 9.8, 10.4, TRIM, top_c=LEAD_D))
    # a low hipped lead roof over the two wings
    for (x0, x1, z0, z1) in ((-61.1, -50.9, -41.9, -20.5), (-50.9, -40.6, -29.0, -21.0)):
        cxm, czm = (x0 + x1) / 2, (z0 + z1) / 2
        hw, hd = (x1 - x0) / 2 - 0.2, (z1 - z0) / 2 - 0.2
        rd = min(hw, hd) * 0.55
        v = [(x0 + 0.2, 10.4, z0 + 0.2), (x1 - 0.2, 10.4, z0 + 0.2), (x1 - 0.2, 10.4, z1 - 0.2), (x0 + 0.2, 10.4, z1 - 0.2)]
        if hw > hd:
            v += [(cxm - (hw - hd), 10.4 + rd, czm), (cxm + (hw - hd), 10.4 + rd, czm)]
            f = [(0, 4, 1), (1, 4, 5), (1, 5, 2), (2, 5, 3), (3, 5, 4), (3, 4, 0)]
        else:
            v += [(cxm, 10.4 + rd, czm - (hd - hw)), (cxm, 10.4 + rd, czm + (hd - hw))]
            f = [(0, 4, 1), (1, 4, 2), (2, 4, 5), (2, 5, 3), (3, 5, 0), (0, 5, 4)]
        m = Mesh(v, f, LEAD)
        cen = np.array([cxm, 10.0, czm])
        for k, tri in enumerate(m.f):
            a, b, c = m.v[tri]
            if np.dot(np.cross(b - a, c - a), (a + b + c) / 3 - cen) < 0:
                m.f[k] = tri[::-1]
        ms.append(m)
    # windows in two rows
    for z in np.linspace(-39.5, -23.0, 5):
        ms.append(arched_win("x", -61.2, -1, float(z), 2.0, 4.6, 1.3, n=1))
        ms.append(arched_win("x", -61.2, -1, float(z), 6.0, 8.6, 1.3))
    for x in (-58.0, -54.0):
        ms.append(arched_win("z", -41.95, -1, x, 6.0, 8.6, 1.3))
    # the bridge to the imperial loge of the hall
    ms.append(B(-40.6, -HX, 5.0, 10.0, -27.5, -23.5, STONE))
    ms.append(B(-40.8, -HX, 9.8, 10.4, -27.7, -23.3, TRIM))
    for x in (-38.5, -35.5):
        ms.append(arched_win("z", -23.5, 1, x, 6.2, 8.8, 1.3))
    return ms


# ── The precinct ─────────────────────────────────────────────────────────────
PATHS = [((0.0, CZ1), (0.0, 110.3), 3.5), ((-HX, CRT[1]), (-96.9, 42.0), 2.5), ((HX, CRT[1]), (63.0, 25.0), 2.5),
         ((-HX - 1, 0.0), (-62.0, 0.0), 2.2), ((HX + 1, 0.0), (60.0, -5.0), 2.2), ((-HX, 95.0), (HX, 95.0), 2.0)]


def sheet_y(X, Z):
    """Height of the precinct ground: the terrain, brought down to the platform (y <= 0) round the mosque."""
    X = np.asarray(X, float); Z = np.asarray(Z, float)
    Yg = np.minimum(ground_y(X, Z), 4.0)
    dx = np.maximum(np.abs(X) - HX, 0.0)
    dz = np.maximum(np.maximum(HZ0 - Z, Z - CZ1), 0.0)
    d = np.hypot(dx, dz)
    w = np.clip((d - 4.0) / 10.0, 0, 1)
    Yg = np.where(d <= 4.0, np.minimum(Yg, 0.0) - 0.02, Yg * w + np.minimum(Yg, 0.0) * (1 - w))
    return np.where((np.abs(X) <= HX) & (Z >= HZ0) & (Z <= CZ1), -0.3, Yg)


def clip_rect(P, x0, x1, z0, z1):
    """Sutherland-Hodgman: the polygon P clipped by the rectangle."""
    def clip(pts, inside_fn, cut):
        out = []
        for i in range(len(pts)):
            a, b = pts[i - 1], pts[i]
            ia, ib = inside_fn(a), inside_fn(b)
            if ib:
                if not ia:
                    out.append(cut(a, b))
                out.append(b)
            elif ia:
                out.append(cut(a, b))
        return out

    def cx(v):
        return lambda a, b: (v, a[1] + (b[1] - a[1]) * (v - a[0]) / (b[0] - a[0]))

    def cz(v):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (v - a[1]) / (b[1] - a[1]), v)
    pts = list(P)
    for fn, cut in ((lambda p: p[0] >= x0, cx(x0)), (lambda p: p[0] <= x1, cx(x1)),
                    (lambda p: p[1] >= z0, cz(z0)), (lambda p: p[1] <= z1, cz(z1))):
        pts = clip(pts, fn, cut)
        if len(pts) < 3:
            return []
    return pts


def ground_sheet(cell=3.0):
    """The ground inside the precinct: lawns, walks and the paved platform round the mosque, on the terrain."""
    A = np.array(PRECINCT, float)
    xs = np.arange(A[:, 0].min() - cell, A[:, 0].max() + cell, cell)
    zs = np.arange(A[:, 1].min() - cell, A[:, 1].max() + cell, cell)
    X, Z = np.meshgrid(xs, zs)
    ins = inside(X.ravel(), Z.ravel(), PRECINCT).reshape(X.shape)
    V, F, C = [], [], []
    ny, nx = X.shape
    for j in range(ny - 1):
        for i in range(nx - 1):
            x0, z0 = X[j, i], Z[j, i]
            x1, z1 = x0 + cell, z0 + cell
            cxm, czm = x0 + cell / 2, z0 + cell / 2
            if abs(cxm) < HX - 1.5 and HZ0 + 1.5 < czm < CZ1 - 1.5:
                continue
            full = ins[j, i] and ins[j, i + 1] and ins[j + 1, i] and ins[j + 1, i + 1]
            if full:
                poly = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
            else:
                poly = clip_rect(PRECINCT, x0, x1, z0, z1)
                if len(poly) < 3:
                    continue
                cxm = float(np.mean([p[0] for p in poly])); czm = float(np.mean([p[1] for p in poly]))
            ddx = max(abs(cxm) - HX, 0.0); ddz = max(HZ0 - czm, czm - CZ1, 0.0)
            near = math.hypot(ddx, ddz) < 7.0
            on_path = any(seg_dist(cxm, czm, a, b) < w_ for a, b, w_ in PATHS)
            on_kasri = inside([cxm], [czm], KASRI)[0]
            col = PAVE if (near or on_path or on_kasri) else LAWN
            P2 = np.array(poly, float)
            if full:
                tris = np.array([(0, 2, 1), (0, 3, 2)])
            else:
                pts2, tris = triangulate(poly)
                P2 = np.asarray(pts2, float)
                tris = np.asarray(tris)
                if len(tris) == 0:
                    continue
            Y = sheet_y(P2[:, 0], P2[:, 1])
            o = len(V)
            for k in range(len(P2)):
                V.append((P2[k, 0], float(Y[k]), P2[k, 1])); C.append(col)
            for t in tris:
                a_, b_, c_ = P2[t[0]], P2[t[1]], P2[t[2]]
                ny_ = (c_[0] - a_[0]) * (b_[1] - a_[1]) - (c_[1] - a_[1]) * (b_[0] - a_[0])
                F.append((o + t[0], o + t[1], o + t[2]) if ny_ > 0 else (o + t[0], o + t[2], o + t[1]))
    return Mesh(V, F, np.array(C, float))


def precinct_wall(P, h=4.6, t=0.9):
    """The low stone wall with its grilled windows, following the ground, and its coping."""
    ms = []
    g = lambda x, z: float(ground_y(x, z))
    for (x0, z0), (x1, z1) in zip(P[:-1], P[1:]):
        L = math.hypot(x1 - x0, z1 - z0)
        k = max(1, int(L / 4.0))
        dxu, dzu = (x1 - x0) / L, (z1 - z0) / L
        nx, nz = dzu, -dxu
        for j in range(k):
            ta, tb = j / k, (j + 1) / k
            ax, az = x0 + (x1 - x0) * ta, z0 + (z1 - z0) * ta
            bx, bz = x0 + (x1 - x0) * tb, z0 + (z1 - z0) * tb
            mx, mz = (ax + bx) / 2, (az + bz) / 2
            if any(math.hypot(mx - gx, mz - gz) < gw / 2 + 0.8 for gx, gz, gw, gh in GATES):
                continue
            ga, gb = g(ax, az), g(bx, bz)
            y0a, y0b = ga - 2.0, gb - 2.0
            for s in (-1, 1):
                ox, oz = nx * s * t / 2, nz * s * t / 2
                ms.append(oquad([(ax + ox, y0a, az + oz), (bx + ox, y0b, bz + oz), (bx + ox, gb + h, bz + oz),
                                 (ax + ox, ga + h, az + oz)], STONE, (nx * s, 0, nz * s)))
                # a grilled window in the middle of every bay
                wa, wb = 0.28, 0.72
                pa = (ax + (bx - ax) * wa + ox * 1.06, az + (bz - az) * wa + oz * 1.06)
                pb = (ax + (bx - ax) * wb + ox * 1.06, az + (bz - az) * wb + oz * 1.06)
                gm = (ga + gb) / 2
                ms.append(oquad([(pa[0], gm + 1.3, pa[1]), (pb[0], gm + 1.3, pb[1]), (pb[0], gm + 3.7, pb[1]),
                                 (pa[0], gm + 3.7, pa[1])], WIN, (nx * s, 0, nz * s)))
            ms.append(oquad([(ax + nx * t / 2, ga + h, az + nz * t / 2), (bx + nx * t / 2, gb + h, bz + nz * t / 2),
                             (bx - nx * t / 2, gb + h, bz - nz * t / 2), (ax - nx * t / 2, ga + h, az - nz * t / 2)],
                            TRIM, (0, 1, 0)))
    return ms


def gates():
    ms = []
    g = lambda x, z: float(ground_y(x, z))
    for gx, gz, gw, gh in GATES:
        # the wall direction at the gate
        best = None
        for P in (WALL_NW, WALL_NE, WALL_SW):
            for a, b in zip(P[:-1], P[1:]):
                d = float(seg_dist(gx, gz, a, b))
                if best is None or d < best[0]:
                    best = (d, a, b)
        _, a, b = best
        ang = math.atan2(b[0] - a[0], b[1] - a[1])
        y0 = g(gx, gz)
        W = gw + 3.2
        m = [box(W, gh + 2.0, 3.0, STONE).T(0, -2.0, 0), box(W + 0.4, 0.6, 3.4, TRIM).T(0, gh - 0.4, 0)]
        p2, tr = triangulate([(-gw / 2, -0.01), (gw / 2, -0.01), (gw / 2, gh - 2.0 - gw / 2)]
                             + [(gw / 2 * math.cos(t), gh - 2.0 - gw / 2 + gw / 2 * math.sin(t)) for t in np.linspace(0, math.pi, 8)[1:-1]]
                             + [(-gw / 2, gh - 2.0 - gw / 2)])
        for s in (-1, 1):
            v = np.stack([p2[:, 0], p2[:, 1], np.full(len(p2), s * 1.53)], 1)
            mm = Mesh(v, tr if s > 0 else tr[:, ::-1], DOOR if gw < 6 else STONE_D)
            m.append(mm)
        if gw >= 6:                                    # the Hippodrome gate: a little dome over it
            m += small_dome(0.0, 0.0, gh + 0.2, 2.4, 1.9, seg=12, fin=0.3, drum=0.8)
        ms += [k.R(0, ang, 0).T(gx, y0, gz) for k in m]
    # the small building at the north corner (way 1395779278): stone below, brick and stone above, lead roof
    y0 = g(-91.4, 117.2)
    ms.append(extrude(CORNER_HOUSE, y0 - 2.0, y0 + 4.6, STONE, top=False))
    ms.append(extrude(CORNER_HOUSE, y0 + 4.6, y0 + 8.2, BRICK, top_c=LEAD_D))
    return ms


def plane_tree(x, z, y, h, crown, seed):
    """A plane or lime tree: a trunk, a few boughs and a crown of crumpled clumps (as in Q953919)."""
    rr = np.random.default_rng(seed)
    col = TREES[int(rr.integers(0, len(TREES)))]
    out = [tube([(x, y - 1.0, z), (x, y + h * 0.45, z)], 0.35 + 0.02 * h, TRUNK, 6)]
    cy = y + h * 0.62
    for k in range(5):
        a = 2 * math.pi * k / 5 + rr.uniform(-0.4, 0.4)
        rxz = crown * 0.28 * (0.8 + 0.4 * rr.random())
        p = (x + rxz * math.cos(a), cy + rr.uniform(-0.15, 0.25) * h * 0.3, z + rxz * math.sin(a))
        out.append(tube([(x, y + h * 0.4, z), p], 0.18, TRUNK, 4))
        out.append(blob(*p, crown * 0.33, 0.75, col, seed * 7 + k))
    out.append(blob(x, cy + h * 0.18, z, crown * 0.36, 0.7, col, seed * 7 + 9))
    return out


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def blob(cx, cy, cz, r, flat, col, seed, seg=8, rings=4):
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


def cypress(x, z, y, h):
    return [cyl(0.25, 0.2, 1.5, TRUNK, 5).T(x, y - 1, z),
            lathe([(0.01, 0.0), (1.2, 1.4), (1.3, h * 0.45), (0.85, h * 0.8), (0.01, h)], CYPRESS, 7).T(x, y, z)]


def trees():
    ms = []
    spots = [p for p in OSM_TREES if inside([p[0]], [p[1]], PRECINCT)[0]]
    # more trees on the lawns, kept off the walks, the platform and each other
    k = 0
    while len(spots) < 52 and k < 4000:
        k += 1
        x = rng.uniform(-95, 66); z = rng.uniform(-40, 116)
        if not inside([x], [z], PRECINCT)[0]:
            continue
        ddx = max(abs(x) - HX, 0.0); ddz = max(HZ0 - z, z - CZ1, 0.0)
        if math.hypot(ddx, ddz) < 12.0 or inside([x], [z], KASRI)[0] or abs(x + 51) < 14 and -46 < z < -15:
            continue
        if any(seg_dist(x, z, a, b) < w_ + 4.0 for a, b, w_ in PATHS):
            continue
        if any(math.hypot(x - px, z - pz) < 9.0 for px, pz in spots):
            continue
        spots.append((float(x), float(z)))
    for i, (x, z) in enumerate(spots):
        y = float(ground_y(x, z))
        if i % 9 == 4:
            ms += cypress(x, z, y, rng.uniform(10, 14))
        else:
            ms += plane_tree(x, z, y, rng.uniform(13, 19), rng.uniform(10, 15), 100 + i)
    return ms, len(spots)


# ── Assembly ─────────────────────────────────────────────────────────────────
def build():
    tr, n_trees = trees()
    print(n_trees, "trees")
    return [("hall", merge(hall() + galleries())), ("domes", merge(domes())), ("minarets", merge(minarets())),
            ("courtyard", merge(courtyard() + sadirvan())), ("pavilion", merge(kasri())),
            ("precinct", merge([ground_sheet()] + precinct_wall(WALL_NW) + precinct_wall(WALL_NE)
                               + precinct_wall(WALL_SW) + gates())),
            ("trees", merge(tr))]


def main():
    parts = build()
    out_dir = ROOT / "models" / QID
    out_dir.mkdir(parents=True, exist_ok=True)
    named, special = [], {"gilt": [], "water": []}
    for name, m in parts:
        for key, col in (("gilt", GOLD), ("water", WATER)):
            hit = np.all(np.abs(m.c[m.f] - np.array(col)).max(axis=2) < 1e-6, axis=1)
            if hit.any():
                special[key].append(Mesh(m.v, m.f[hit], m.c)); m = Mesh(m.v, m.f[~hit], m.c)
        if name != "trees":
            k = 0.95 + 0.05 * fbm(m.v, 0.08, 7, 2)
            m.c = np.clip(m.c * k[:, None], 0, 1)
        used = np.unique(m.f)
        remap = np.full(len(m.v), -1); remap[used] = np.arange(len(used))
        named.append((name, Mesh(m.v[used], remap[m.f], m.c[used])))
    for key in ("gilt", "water"):
        if not special[key]:
            continue
        w = merge(special[key])
        used = np.unique(w.f)
        remap = np.full(len(w.v), -1); remap[used] = np.arange(len(used))
        named.append((key, Mesh(w.v[used], remap[w.f], w.c[used]), {"material": key}))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.85,
                           materials={"gilt": METAL, "water": {"metallic": 0.0, "roughness": 0.12}})
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [[round(float(x), 1), round(float(z), 1)] for x, z in FOOTPRINT]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
