"""
Mosque of Muhammad Ali, Citadel of Cairo (Q652046) — the Alabaster Mosque, its courtyard and the terrace of the
Citadel on the Muqattam spur, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: commissioned by Muhammad Ali Pasha, founded 1830, built mainly 1832–1848 in the Ottoman style of the
Istanbul imperial mosques (Yeni Cami, Sultan Ahmed); the architect is usually given as Yusuf Bushnak of Istanbul
(Wikipedia en calls him unknown, «probably a Greek or an Armenian»); decoration finished 1857; domes rebuilt to the
same shape 1935–1939. The clock tower was a gift of Louis-Philippe (c. 1846). Public domain.

What is modelled:
- The prayer hall (≈ 49.6 × 49.7 m, OSM): its block in two tones (the alabaster cladding of the lower walls, the
  buff limestone above), three rows of windows, the projecting corner bases with the two domed corner turrets on
  the qibla side, the mihrab apse on the south-east with its half-dome; the side porticos (columns, arches and
  small domes) along the north-east and south-west walls.
- The cascade of domes: the four corner domes on window drums, the four semi-domes on their window rings, the
  square base of the central dome with its four domed turrets, the drum with 24 windows and buttresses, the central
  dome (Ø 23 m outside, Ø 21 m inside) with its lead ribs (crown 50.8 m) and the gilded finial (to 54.6 m).
- The two pencil minarets at the junction of the hall and the courtyard (82 m to the tip of the cone, 84 m with the
  finial): square bases, fluted shafts, two balconies, lead cones.
- The courtyard (sahn, 45.6 × 45.8 m open, 56 × 55.6 m with its arcades, OSM): the arcades on columns all round
  with a small lead dome over every bay, the marble pavement, the side gates; the octagonal ablution fountain
  in the middle under its wide carved wooden canopy and lead cupola; the clock tower of Louis-Philippe over the
  middle of the north-west arcade (stone base, cast-iron tower with four dials, a gallery and a cupola).
- Around it: the upper terrace of the southern enclosure of the Citadel at the level of the mosque, paved, with
  palms, the lion fountain and the viewpoint; the lower garden terrace on the north-east with its lawns (OSM); the
  ruins of the Qasr al-Ablaq on the slope below the north-west front (a stepped stone mass); the south-west and
  west curtain wall of the Citadel above the cliff (OSM way 1475401194, from the Ablaq bastion to ≈ 200 m south),
  with crenellations and its round towers, and the rock of the escarpment below it down towards the city.
- Not modelled: the interiors, the tomb of Muhammad Ali, the Gawhara Palace, the Police and Military museums,
  the northern enclosure and its walls (Burj al-Wastani, Bab al-Qulla, Burj al-Muqattam, ≈ 150 m north-east),
  the streets of the Citadel.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 446128 (outline 56.1 × 104.4 m and the courtyard) and its building:parts
  1104471451–1104471470 (hall, apse, semi-domes, corner domes, dome base, minarets, corner turrets); the
  fountain way 618096002; the city wall 1475401194 and the Qasr al-Ablaq way 1234924074; lawns 108122059,
  1232876084–86, 1234304522; the viewpoint node 321398125 and the fountain node 1240930538.
- The edges of the outline run at 132.7° / 312.7° within 0.2°: heading 312.7° (the courtyard front with the clock
  tower faces north-west, towards the city); the origin is the centre of the central dome (part 1104471467).
- Heights (Wikipedia en): central dome Ø 21 m, apex 52 m; minarets over 80 m, bases 3 m wide. Commons photos for
  the proportions of the hall (cornice ≈ 21 m), the semi-domes and corner domes, the arcades (≈ 9.5 m) and the
  clock tower; OSM parts for the roof plan (semi-domes Ø 20.7 m, corner domes Ø 8.9 m, central square 25 m,
  octagon 23.5 m, apse 21.4 × 7.8 m, corner turrets 4 × 4 m).
- Ground: SRTM (terrain.json): the plateau around the mosque is within ±4 m of the hall floor, the north-east
  garden falls 3–6 m, the slope of the Ablaq ruins 12–25 m and the city below the south-west wall 40–55 m.
  "ground": "keep"; y = 0 is the hall floor, the courtyard and the upper terrace (ground_at on the south-west plaza).

Axes (docs/MODEL_SPEC.md): +Y up, the courtyard front faces +Z (north-west, heading 312.7°), +X points to 222.7°
(south-west, to the cliff and the city). Origin at the centre of the central dome.

    python model_sources/Q652046_mosque_of_muhammad_ali.py   -> models/Q652046/model.glb (+ footprint in meta.json)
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
from meshkit import Mesh, merge, box, cyl, lathe, tube, extrude, cap, triangulate, fbm, write_glb, METAL  # noqa: E402
from meshkit import _orient  # noqa: E402

QID = "Q652046"
rng = np.random.default_rng(1848)

# ── Colours ──────────────────────────────────────────────────────────────────
ALAB = (0.93, 0.90, 0.83)             # alabaster cladding
ALAB_D = (0.80, 0.77, 0.70)           # alabaster in the shade of the arcades
LIME = (0.84, 0.73, 0.56)             # buff limestone of the upper walls
TRIM = (0.95, 0.93, 0.87)             # cornices
LEAD = (0.70, 0.72, 0.74)             # lead domes
LEAD_D = (0.56, 0.58, 0.61)           # ribs, flat lead roofs
WIN = (0.16, 0.17, 0.20)
DOOR = (0.30, 0.22, 0.15)
GOLD = (0.83, 0.66, 0.30)
WOOD = (0.34, 0.25, 0.17)             # the carved canopy of the fountain
IRON = (0.40, 0.44, 0.38)             # the cast-iron clock tower
DIAL = (0.95, 0.94, 0.88)
MARBLE = (0.90, 0.89, 0.85)           # courtyard pavement
PAVE = (0.80, 0.74, 0.62)             # terrace paving
WALLC = (0.72, 0.61, 0.45)            # Citadel masonry
WALLC_D = (0.62, 0.52, 0.38)
ROCK = (0.62, 0.52, 0.39)             # the Muqattam limestone
RUIN = (0.66, 0.56, 0.42)             # the Ablaq palace ruins
LAWN = (0.40, 0.52, 0.27)
PALM = (0.24, 0.40, 0.18)
TRUNK = (0.42, 0.33, 0.23)
WATER = (0.29, 0.43, 0.50)

FOUND = -4.0

# ── Plan (OpenStreetMap relation 446128 and its parts, model metres, origin = centre of the dome) ──
HX, HZ0, HZ1 = 24.8, -24.7, 25.0          # prayer hall (part 1104471452)
OX = 28.1                                  # outer line of the porticos and the courtyard (outline)
CZ1 = 80.6                                 # north-west wall of the courtyard (outline)
IX, IZ0, IZ1 = 22.8, 29.2, 75.0            # open court (relation inner ring)
MINARETS = [(-21.7, 22.5), (22.7, 21.9)]   # parts 1104471455/56 (4 × 4 m)
QTURRETS = [(-22.1, -22.0), (22.1, -22.3)]   # parts 1104471453/54
SEMI = [(0.0, -10.9), (0.1, 10.7), (-10.6, 0.1), (11.0, 0.0)]   # 1104471463–66, Ø 20.7
CORNER_DOMES = [(-15.8, -16.2), (16.0, -16.3), (-15.5, 16.4), (16.6, 16.2)]   # 1104471459–62, Ø 8.9
SADIRVAN = (-0.9, 51.3)                    # way 618096002
CLOCK = (0.0, 77.8)
VIEWPOINT = (88.7, -5.2)                   # node 321398125
LION_FOUNTAIN = (96.8, -26.4)              # node 1240930538

UPPER = [(-36.0, -40.0), (140.6, -40.0), (118.6, -15.6), (120.4, -13.8), (110.7, -3.3), (109.6, -2.9),
         (99.4, 9.1), (97.2, 10.0), (94.9, 8.9), (91.5, 5.5), (78.8, 11.6), (75.5, 14.2), (73.1, 17.8),
         (72.0, 22.0), (72.4, 26.3), (74.1, 30.2), (27.6, 55.8), (27.7, 80.5), (-28.2, 80.1), (-28.0, 86.5),
         (-36.0, 86.5)]
LOWER = [(-95.0, -40.0), (-36.0, -40.0), (-36.0, 86.5), (-85.0, 86.8), (-95.0, 86.8)]
LOWER_Y = -4.0
ABLAQ = [(87.8, 55.2), (105.5, 43.6), (123.6, 67.6), (117.1, 72.1), (76.8, 100.3), (58.8, 73.3), (33.2, 86.7),
         (35.5, 92.5), (30.0, 95.3), (36.7, 112.2), (-21.9, 149.8), (-26.6, 141.9), (-28.3, 142.9), (-30.4, 138.6),
         (-33.3, 132.8), (-43.1, 136.9), (-45.6, 131.2), (-63.3, 135.8), (-68.3, 134.6), (-71.4, 131.9),
         (-76.2, 132.2), (-75.4, 127.6), (-77.1, 120.9), (-82.5, 120.5), (-84.9, 86.8), (-28.0, 86.5),
         (-28.2, 80.1), (27.7, 80.5), (27.6, 55.8), (74.1, 30.2)]
WALL = [(137.2, 83.5), (135.6, 81.7), (132.4, 84.4), (130.5, 82.2),
        (127.5, 85.2), (117.1, 72.1), (123.6, 67.6), (105.5, 43.6), (87.8, 55.2), (74.1, 30.2), (72.4, 26.3),
        (72.0, 22.0), (73.1, 17.8), (75.5, 14.2), (78.8, 11.6), (91.5, 5.5), (94.9, 8.9), (97.2, 10.0),
        (99.4, 9.1), (109.6, -2.9), (120.4, -13.8), (146.4, -47.5), (147.9, -51.0), (150.4, -57.5),
        (151.3, -60.2), (150.2, -62.6), (120.0, -96.9), (120.6, -99.2), (126.7, -103.3), (128.4, -105.7),
        (127.7, -108.6), (122.2, -116.0), (126.0, -120.0), (127.5, -125.0), (126.1, -130.1), (124.7, -132.4),
        (135.6, -139.9), (136.7, -142.0), (131.0, -151.0), (141.2, -158.6), (143.4, -163.1), (141.8, -167.9),
        (120.4, -203.1)]                     # way 1475401194, the stretch south-west and west of the mosque
TOWERS = [(149.0, -57.0, 5.5), (124.6, -105.0, 4.5), (122.0, -125.0, 6.5), (138.5, -163.0, 5.5),
          (96.6, 7.6, 3.2), (134.3, 84.0, 4.0)]      # round towers where the wall swells (x, z, r)
GRASS = [
    [(-52, 10), (-69, 23), (-72, 29), (-71, 36), (-68, 38), (-53, 50), (-48, 51), (-42, 50), (-39, 46), (-38, 43),
     (-38, 14), (-42, 10), (-47, 8)],
    [(-57, 56), (-57, 74), (-37, 74), (-37, 56), (-43, 59), (-51, 59)],
    [(-86, 52), (-90, 52), (-91, 38), (-85, 39), (-76, 43), (-61, 54), (-61, 74), (-85, 73)],
    [(-89, 11), (-91, 13), (-91, 23), (-84, 21), (-75, 17), (-68, 10), (-66, 8)],
]                                           # ways 108122059, 1232876085, 1232876086, 1234304522 (lower garden)
FOOTPRINT = [(-96, -41), (142, -41), (121, -14), (111, -3), (100, 10), (91, 5), (78, 11),
             (71.5, 22), (74, 30), (88, 55), (105.5, 43), (124.5, 67.5), (118, 73), (77, 101), (59, 74), (34, 87),
             (37, 112), (-22, 151), (-45, 132), (-77, 122), (-86, 121), (-86, 88), (-96, 88)]


# ── Terrain (models/Q652046/terrain.json, model y with 0 at ground_at) ──────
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
    return lambda x, z: T(x, z) - t0


_TC = []


def ground_y(x, z):
    if not _TC:
        _TC.append(_terrain())
    return _TC[0](x, z)


# ── Small helpers (as in Q12506) ─────────────────────────────────────────────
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


def wedge(ring, y0f, topf, c, top_c=None):
    """A prism whose top follows topf(x, z) and whose foot follows y0f(x, z)."""
    P = _orient(ring, True)
    v, f = [], []
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i], P[(i + 1) % len(P)]
        o = len(v)
        v += [(x0, y0f(x0, z0), z0), (x1, y0f(x1, z1), z1), (x1, topf(x1, z1), z1), (x0, topf(x0, z0), z0)]
        f += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    m = Mesh(v, f, c)
    pts, tris = triangulate(P)
    tv = np.stack([pts[:, 0], [topf(float(x), float(z)) for x, z in pts], pts[:, 1]], 1)
    return merge([m, Mesh(tv, tris[:, ::-1], c if top_c is None else top_c)])


def finial(x, y, z, s=1.0):
    ms = [cyl(0.06 * s, 0.06 * s, 2.6 * s, GOLD, 6, caps=False).T(x, y, z)]
    for yb, rb in ((0.55, 0.32), (1.25, 0.26), (1.85, 0.2)):
        ms.append(lathe([(1e-3, -rb), (rb * 0.87, -rb * 0.5), (rb, 0), (rb * 0.87, rb * 0.5), (1e-3, rb)],
                        GOLD, 8).S(s).T(x, y + yb * s, z))
    pts = [(x + 0.55 * s * math.sin(t), y + (2.75 + 0.55 * math.cos(t)) * s, z) for t in np.linspace(-2.3, 2.3, 9)]
    ms.append(tube(pts, 0.08 * s, GOLD, 5))
    return ms


def small_dome(cx, cz, y0, r, h, c=LEAD, seg=12, fin=0.25):
    ms = [rev(dome_prof(r, y0, h, 5), c, cx, cz, seg=seg)]
    if fin:
        ms += [cyl(0.05, 0.05, 0.9 * fin / 0.25, GOLD, 4, caps=False).T(cx, y0 + h - 0.1, cz)]
    return ms


def turret(cx, cz, y0, y1, r, dome_h, c=LIME):
    """An octagonal domed turret (corner turrets of the hall and of the dome base)."""
    ms = [rev([(r, y0), (r, y1)], c, cx, cz, seg=8),
          rev([(r + 0.25, y1), (r + 0.25, y1 + 0.4), (r - 0.1, y1 + 0.4)], TRIM, cx, cz, seg=8)]
    ms += ring_windows(cx, cz, r, y0 + (y1 - y0) * 0.35, y0 + (y1 - y0) * 0.8, 8, r * 0.45)
    ms.append(rev(dome_prof(r + 0.05, y1 + 0.4, dome_h, 5), LEAD, cx, cz, seg=12))
    ms += finial(cx, y1 + 0.3 + dome_h, cz, 0.32)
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


# ── The prayer hall ──────────────────────────────────────────────────────────
def hall():
    ms = []
    rect = [(-HX, HZ0), (HX, HZ0), (HX, HZ1), (-HX, HZ1)]
    ms.append(extrude(rect, FOUND, 11.0, ALAB, top=False))
    ms.append(extrude(rect, 11.0, 21.0, LIME, top_c=LEAD_D))
    ms.append(extrude([(-HX - 0.4, HZ0 - 0.4), (HX + 0.4, HZ0 - 0.4), (HX + 0.4, HZ1 + 0.4), (-HX - 0.4, HZ1 + 0.4)],
                      20.6, 21.4, TRIM, top_c=LEAD_D))
    ms.append(extrude([(-HX - 0.2, HZ0 - 0.2), (HX + 0.2, HZ0 - 0.2), (HX + 0.2, HZ1 + 0.2), (-HX - 0.2, HZ1 + 0.2)],
                      10.8, 11.3, TRIM, top=False))
    # projecting corner bases (OSM: 5 × 5 m at the four corners)
    for sx in (-1, 1):
        for sz in (-1, 1):
            x0, x1 = sorted((sx * (HX - 4.9), sx * (HX + 0.1)))
            zc = HZ0 if sz < 0 else HZ1
            z0, z1 = sorted((zc - sz * 4.9, zc + sz * 0.1))
            ms.append(B(x0 - 0.1, x1 + 0.1, FOUND, 22.2, z0 - 0.1, z1 + 0.1, LIME))
            ms.append(B(x0 - 0.1, x1 + 0.1, FOUND, 11.0, z0 - 0.12, z1 + 0.12, ALAB))
    # three rows of windows on the four walls
    us = np.linspace(-18.0, 18.0, 9)
    for row, (y0, y1, w, arch) in enumerate(((3.0, 7.5, 1.8, False), (9.5, 13.5, 1.7, False), (15.0, 19.0, 1.8, True))):
        for u in us:
            for x, s in ((-HX, -1), (HX, 1)):
                if arch:
                    ms.append(arched_win("x", x, s, float(u), y0, y1, w))
                else:
                    ms.append(arched_win("x", x, s, float(u), y0, y1, w, n=1))
            for z, s in ((HZ0, -1), (HZ1, 1)):
                if s < 0 and abs(u) < 12 and row < 2:
                    continue                        # the apse
                if s > 0 and abs(u) < 3 and row == 0:
                    ms.append(arched_win("z", z, s, 0.0, 0.0, 7.5, 3.6, DOOR))
                    continue
                ms.append(arched_win("z", z, s, float(u), y0, y1, w, n=4 if arch else 1))
    # the mihrab apse on the south-east (parts 1104471457/58) and its half-dome (1104471451)
    ms.append(extrude([(-10.7, -31.2), (10.4, -31.2), (10.4, HZ0 + 0.1), (-10.7, HZ0 + 0.1)], FOUND, 10.5, ALAB,
                      top_c=LEAD_D))
    ms.append(B(-10.9, 10.6, 10.0, 10.9, -31.4, HZ0, TRIM))
    for xx in (-6.0, 0.0, 6.0):
        ms.append(arched_win("z", -31.2, -1, xx, 3.0, 8.0, 1.6))
    ms.append(rev([(7.2, 10.9), (7.2, 13.5)], LIME, -0.15, HZ0, math.pi, 2 * math.pi, 14))
    ms.append(rev(dome_prof(7.2, 13.5, 4.6, 6), LEAD, -0.15, HZ0, math.pi, 2 * math.pi, 14))
    ms.append(half_wall(7.2, 10.9, 18.2, LIME, -0.15, HZ0, math.pi, 2 * math.pi))
    # the two corner turrets of the qibla side
    for cx, cz in QTURRETS:
        ms += turret(cx, cz, 22.2, 27.0, 1.9, 2.4)
    return ms


def porticos():
    """The arcades along the north-east and south-west walls of the hall: columns, arches, small domes."""
    ms = []
    zs = np.linspace(HZ0 + 1.2, HZ1, 11)
    for s in (-1, 1):
        xo = s * (OX - 0.4)
        x0, x1 = sorted((s * HX, s * OX))
        ms.append(B(x0, x1, 8.2, 9.4, HZ0 + 1.0, HZ1, ALAB))
        ms.append(B(x0, x1, FOUND, 0.4, HZ0 + 1.0, HZ1, ALAB_D))
        for z in zs:
            ms.append(cyl(0.32, 0.32, 5.6, ALAB, 8, caps=False).T(xo, 0.4, float(z)))
        for za, zb in zip(zs[:-1], zs[1:]):
            r = (zb - za) / 2
            pts = [(xo, 6.0 + r * 0.9 * math.sin(t), (za + zb) / 2 - r * math.cos(t)) for t in np.linspace(0, math.pi, 7)]
            ms.append(tube(pts, 0.22, TRIM, 4))
            ms += small_dome(s * (HX + OX) / 2, float((za + zb) / 2), 9.4, 1.45, 1.3, seg=10, fin=0.2)
    return ms


def domes():
    ms = []
    # corner domes on window drums
    for cx, cz in CORNER_DOMES:
        ms.append(rev([(4.45, 21.0), (4.45, 24.0)], LIME, cx, cz, seg=16))
        ms += ring_windows(cx, cz, 4.45, 22.0, 23.5, 8, 0.9)
        ms.append(rev([(4.7, 24.0), (4.7, 24.4), (4.3, 24.4)], TRIM, cx, cz, seg=16))
        ms.append(rev(dome_prof(4.4, 24.4, 3.8, 6), LEAD, cx, cz, seg=16))
        ms += finial(cx, 28.1, cz, 0.4)
    # semi-domes, open towards the centre
    R = 10.35
    for cx, cz in SEMI:
        mid = math.atan2(cz, cx)
        a0, a1 = mid - math.pi / 2, mid + math.pi / 2
        ms.append(rev([(R, 21.0), (R, 26.6)], LIME, cx, cz, a0, a1, 20))
        ms += ring_windows(cx, cz, R, 23.0, 25.8, 9, 1.2, a0, a1)
        for i in range(1, 9):
            a = a0 + math.pi * i / 9
            ms.append(B(-0.4, 0.4, 21.0, 26.9, -0.6, 0.6, LIME).R(0, -a, 0).T(cx + (R + 0.3) * math.cos(a), 0,
                                                                              cz + (R + 0.3) * math.sin(a)))
        ms.append(rev([(R + 0.35, 26.6), (R + 0.35, 27.0), (R - 0.5, 27.0)], TRIM, cx, cz, a0, a1, 20))
        ms.append(rev(dome_prof(R - 0.1, 27.0, 7.4, 8), LEAD, cx, cz, a0, a1, 24))
        ms.append(half_wall(R, 21.0, 34.4, LIME, cx, cz, a0, a1))
    # the square base of the central dome (1104471468) and its four turrets
    S = 12.4
    ms.append(extrude([(-S, -S), (S, -S), (S, S), (-S, S)], 21.0, 31.0, LIME, top_c=LEAD_D))
    ms.append(extrude([(-S - 0.35, -S - 0.35), (S + 0.35, -S - 0.35), (S + 0.35, S + 0.35), (-S - 0.35, S + 0.35)],
                      30.6, 31.3, TRIM, top_c=LEAD_D))
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms += turret(sx * S, sz * S, 31.3, 38.0, 1.6, 2.2)
    # the drum with 24 windows and buttresses
    Rd = 11.75
    ms.append(cyl(Rd, Rd, 7.4, LIME, 48, caps=False).T(0, 31.3, 0))
    ms += ring_windows(0.0, 0.0, Rd, 33.0, 36.8, 24, 1.3)
    for i in range(24):
        a = 2 * math.pi * i / 24
        ms.append(B(-0.45, 0.45, 31.3, 38.2, -0.8, 0.8, LIME).R(0, -a, 0).T((Rd + 0.5) * math.cos(a), 0,
                                                                           (Rd + 0.5) * math.sin(a)))
    ms.append(rev([(Rd + 0.5, 38.7), (Rd + 0.5, 39.2), (Rd - 0.8, 39.2)], TRIM, seg=48))
    ms.append(cyl(Rd + 0.5, Rd + 0.5, 0.5, LIME, 48, caps=False).T(0, 38.2, 0))
    # the central dome: lead shell with ribs, lantern ring and the finial (apex ≈ 52 m)
    prof = dome_prof(Rd - 0.25, 39.2, 11.6, 12)
    ms.append(rev(prof, LEAD, seg=48))
    for i in range(32):
        a = 2 * math.pi * (i + 0.5) / 32
        pts = [((r + 0.1) * math.cos(a), y + 0.04, (r + 0.1) * math.sin(a)) for r, y in prof[:-3]]
        ms.append(tube(pts, 0.13, LEAD_D, 4))
    ms.append(cyl(0.9, 0.6, 0.7, LEAD, 10).T(0, 50.6, 0))
    ms += finial(0.0, 51.2, 0.0, 1.0)
    return ms


def minarets():
    ms = []
    for x, z in MINARETS:
        ms.append(B(x - 2.5, x + 2.5, FOUND, 11.0, z - 2.5, z + 2.5, ALAB))
        ms.append(B(x - 2.4, x + 2.4, 11.0, 22.6, z - 2.4, z + 2.4, LIME))
        ms.append(B(x - 2.7, x + 2.7, 22.6, 23.1, z - 2.7, z + 2.7, TRIM))
        ms.append(rev([(2.5, 23.1), (1.75, 25.5)], LIME, x, z, seg=16))
        ms.append(rev([(1.75, 25.5), (1.62, 52.0)], LIME, x, z, seg=16))
        for yb, rs in ((52.0, 1.62), (64.0, 1.5)):
            ms.append(rev([(rs, yb - 1.8), (2.55, yb), (2.55, yb + 0.2), (rs, yb + 0.2)], TRIM, x, z, seg=16))
            ms.append(rev([(2.55, yb + 0.2), (2.55, yb + 1.2), (2.4, yb + 1.2), (2.4, yb + 0.2)], ALAB, x, z, seg=16))
        ms.append(rev([(1.5, 52.2), (1.5, 64.0)], LIME, x, z, seg=16))
        ms.append(rev([(1.38, 64.2), (1.38, 71.0), (1.62, 71.3)], LIME, x, z, seg=16))
        ms.append(rev([(1.62, 71.3), (0.05, 82.0)], LEAD, x, z, seg=16))
        ms += finial(x, 81.8, z, 0.55)
    return ms


# ── The courtyard ────────────────────────────────────────────────────────────
def courtyard():
    ms = []
    outer = [(-OX, HZ1), (OX, HZ1), (OX, CZ1), (-OX, CZ1)]
    inner = [(-IX, IZ0), (IX, IZ0), (IX, IZ1), (-IX, IZ1)]
    # outer walls (closed, alabaster), the arcade roof, the floors
    ms.append(extrude([(-OX, HZ0 + 1.0), (-HX, HZ0 + 1.0), (-HX, HZ1), (-OX, HZ1)], FOUND, 0.4, ALAB_D, top=False))
    for wall in ([(-OX, HZ1), (-OX, CZ1)], [(-OX, CZ1), (OX, CZ1)], [(OX, CZ1), (OX, HZ1)]):
        (ax, az), (bx, bz) = wall
        out = (0, 0, 1) if az == bz else ((-1, 0, 0) if ax < 0 else (1, 0, 0))
        ms.append(oquad([(ax, FOUND, az), (bx, FOUND, bz), (bx, 9.4, bz), (ax, 9.4, az)], ALAB, out))
    ms.append(extrude(outer, 8.2, 9.4, ALAB, holes=[inner], top_c=LEAD_D))
    ms.append(extrude(outer, 9.4, 9.8, TRIM, holes=[[(-IX + 0.3, IZ0 + 0.3), (IX - 0.3, IZ0 + 0.3), (IX - 0.3, IZ1 - 0.3),
                                                    (-IX + 0.3, IZ1 - 0.3)]], top_c=LEAD_D))
    ms.append(cap(outer, 0.05, ALAB_D, holes=[inner]))
    ms.append(cap(inner, 0.04, MARBLE))
    # windows of the outer walls (between the bays)
    for z in np.linspace(HZ1 + 4.0, CZ1 - 4.0, 10):
        for x, s in ((-OX, -1), (OX, 1)):
            if abs(z - (IZ0 + IZ1) / 2) < 3:
                ms.append(arched_win("x", x, s, float(z), 0.0, 6.5, 3.2, DOOR))
                continue
            ms.append(arched_win("x", x, s, float(z), 2.0, 6.0, 1.5, n=1))
    for x in np.linspace(-OX + 4.0, OX - 4.0, 10):
        ms.append(arched_win("z", CZ1, 1, float(x), 2.0, 6.0, 1.5, n=1))
    # side gates: a raised portal block on the north-east and south-west sides
    for s in (-1, 1):
        zc = (IZ0 + IZ1) / 2
        x0, x1 = sorted((s * (OX - 1.0), s * (OX + 0.8)))
        ms.append(B(x0, x1, FOUND, 11.2, zc - 4.0, zc + 4.0, ALAB))
        ms.append(B(x0 - 0.2, x1 + 0.2, 10.8, 11.5, zc - 4.2, zc + 4.2, TRIM))
        ms.append(arched_win("x", s * (OX + 0.8), s, zc, 0.0, 7.5, 3.6, DOOR))
    # the arcade: columns and arches round the court, the hall front included
    def run(p0, p1, n):
        P0, P1 = np.array(p0, float), np.array(p1, float)
        pts = [P0 + (P1 - P0) * t for t in np.linspace(0, 1, n + 1)]
        for p in pts:
            ms.append(cyl(0.34, 0.34, 5.6, ALAB, 8, caps=False).T(p[0], 0.4, p[1]))
            ms.append(B(p[0] - 0.5, p[0] + 0.5, 0.0, 0.4, p[1] - 0.5, p[1] + 0.5, ALAB_D))
        for a, b in zip(pts[:-1], pts[1:]):
            r = float(np.linalg.norm(b - a)) / 2
            d = (b - a) / (2 * r)
            mid = (a + b) / 2
            arc = [(mid[0] - d[0] * r * math.cos(t), 6.0 + r * 0.95 * math.sin(t), mid[1] - d[1] * r * math.cos(t))
                   for t in np.linspace(0, math.pi, 7)]
            ms.append(tube(arc, 0.22, TRIM, 4))
    run((-IX, IZ0), (IX, IZ0), 10)
    run((IX, IZ0), (IX, IZ1), 10)
    run((IX, IZ1), (-IX, IZ1), 10)
    run((-IX, IZ1), (-IX, IZ0), 10)
    # a small lead dome over every bay
    xs = np.linspace(-25.4, 25.4, 12)
    for x in xs:
        for z in ((HZ1 + IZ0) / 2, (IZ1 + CZ1) / 2):
            if abs(x - CLOCK[0]) < 3 and z > 70:
                continue
            ms += small_dome(float(x), float(z), 9.8, 1.9, 1.7, seg=12)
    for z in np.linspace((HZ1 + IZ0) / 2 + 4.6, (IZ1 + CZ1) / 2 - 4.6, 10):
        for x in (-(OX + IX) / 2, (OX + IX) / 2):
            ms += small_dome(float(x), float(z), 9.8, 1.9, 1.7, seg=12)
    return ms


def fountain():
    """The ablution fountain: octagonal marble kiosk under a wide carved wooden canopy and a lead cupola."""
    cx, cz = SADIRVAN
    ms = [rev([(7.0, 0.0), (7.0, 0.45), (0.0, 0.45)], ALAB_D, cx, cz, seg=8)]
    for i in range(8):
        a = 2 * math.pi * (i + 0.5) / 8
        ms.append(cyl(0.32, 0.32, 5.3, ALAB, 8, caps=False).T(cx + 4.9 * math.cos(a), 0.45, cz + 4.9 * math.sin(a)))
    ms.append(rev([(5.3, 5.75), (5.3, 7.0), (4.6, 7.0)], ALAB, cx, cz, seg=8))
    ms.append(rev([(2.6, 0.45), (2.6, 4.6), (0.0, 4.6)], ALAB, cx, cz, seg=8))
    ms.append(rev(dome_prof(2.5, 4.6, 1.8, 4), ALAB_D, cx, cz, seg=8))
    # the canopy: overhanging carved eaves and a pyramidal wooden roof
    ms.append(rev([(4.5, 7.0), (6.6, 7.2), (6.7, 7.9), (6.4, 8.1), (3.2, 9.3), (3.0, 9.4)], WOOD, cx, cz, seg=8))
    ms.append(rev([(6.62, 6.9), (6.62, 7.25)], GOLD, cx, cz, seg=8))
    ms.append(rev([(2.9, 9.4), (2.9, 10.0)], WOOD, cx, cz, seg=8))
    ms.append(rev(dome_prof(3.0, 10.0, 2.6, 6), LEAD, cx, cz, seg=16))
    ms += finial(cx, 12.5, cz, 0.45)
    return ms


def clock_tower():
    """Louis-Philippe's clock tower over the north-west arcade."""
    cx, cz = CLOCK
    ms = [B(cx - 3.2, cx + 3.2, 9.4, 13.6, cz - 2.8, cz + 2.8, ALAB),
          B(cx - 3.4, cx + 3.4, 13.4, 13.9, cz - 3.0, cz + 3.0, TRIM)]
    # the iron tower: an octagonal shaft, four dials, a gallery, an open belvedere, a cupola
    ms.append(rev([(2.3, 13.9), (2.1, 21.0)], IRON, cx, cz, seg=8))
    for a, out in ((0, (1, 0, 0)), (math.pi / 2, (0, 0, 1)), (math.pi, (-1, 0, 0)), (1.5 * math.pi, (0, 0, -1))):
        px, pz = cx + 2.25 * math.cos(a), cz + 2.25 * math.sin(a)
        ms.append(rev([(0.75, 0.0), (0.01, 0.0)], DIAL, 0, 0, seg=12).R(math.pi / 2, 0, 0)
                  .R(0, -a + math.pi / 2, 0).T(px, 18.6, pz))
    ms.append(rev([(2.1, 21.0), (2.9, 21.2), (2.9, 21.5), (2.0, 21.5)], IRON, cx, cz, seg=8))
    ms.append(rev([(2.9, 21.5), (2.9, 22.4), (2.8, 22.4), (2.8, 21.5)], IRON, cx, cz, seg=8))
    for i in range(8):
        a = 2 * math.pi * (i + 0.5) / 8
        ms.append(cyl(0.14, 0.14, 3.4, IRON, 5, caps=False).T(cx + 1.7 * math.cos(a), 21.5, cz + 1.7 * math.sin(a)))
    ms.append(rev([(2.3, 24.9), (2.3, 25.3), (1.6, 25.6)], IRON, cx, cz, seg=8))
    ms.append(rev(dome_prof(1.6, 25.6, 2.0, 5), IRON, cx, cz, seg=8))
    ms += finial(cx, 27.4, cz, 0.35)
    for i in range(4):                                       # the little pinnacles round the gallery
        a = 2 * math.pi * (i + 0.5) / 4
        ms.append(cyl(0.18, 0.02, 1.6, IRON, 5).T(cx + 2.7 * math.cos(a), 22.4, cz + 2.7 * math.sin(a)))
    return ms


# ── The Citadel around it ────────────────────────────────────────────────────
def skirt(ring, top_f, bot_f, c, ref):
    """Vertical faces along a ring (each vertex its own top and bottom), facing away from ref (x, z)."""
    ms = []
    n = len(ring)
    for i in range(n):
        (x0, z0), (x1, z1) = ring[i], ring[(i + 1) % n]
        mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
        nx, nz = (z1 - z0), -(x1 - x0)
        if inside(np.array([mx + nx * 0.01]), np.array([mz + nz * 0.01]), ref)[0]:
            nx, nz = -nx, -nz
        ms.append(oquad([(x0, bot_f(x0, z0), z0), (x1, bot_f(x1, z1), z1), (x1, top_f(x1, z1), z1),
                         (x0, top_f(x0, z0), z0)], c, (nx, 0, nz)))
    return ms


def subdivide(ring, step, closed=True):
    out = []
    n = len(ring)
    for i in range(n if closed else n - 1):
        (x0, z0), (x1, z1) = ring[i], ring[(i + 1) % n]
        k = max(1, int(math.hypot(x1 - x0, z1 - z0) / step))
        out += [(x0 + (x1 - x0) * t / k, z0 + (z1 - z0) * t / k) for t in range(k)]
    if not closed:
        out.append(ring[-1])
    return out


def terraces():
    ms = []
    up = subdivide(UPPER, 12.0)
    low = subdivide(LOWER, 12.0)
    g = lambda x, z: float(ground_y(x, z))
    ms.append(cap(up, -0.03, PAVE))
    ms += skirt(up, lambda x, z: -0.03, lambda x, z: min(g(x, z), 0.0) - 4.0, WALLC_D, UPPER)
    ms.append(cap(low, LOWER_Y, PAVE))
    ms += skirt(low, lambda x, z: LOWER_Y, lambda x, z: min(g(x, z), LOWER_Y) - 4.0, WALLC_D, LOWER)
    # parapet along the step between the upper terrace and the lower garden
    ms.append(B(-36.6, -35.8, -0.03, 1.0, -40.0, 86.5, WALLC))
    for P in GRASS:
        ms.append(cap(P, LOWER_Y + 0.03, LAWN))
    # the ruins of the Qasr al-Ablaq on the slope below the north-west front
    ab = subdivide(ABLAQ, 8.0)
    ms.append(ablaq_top(5.0))
    ms += skirt(ab, lambda x, z: ablaq_y(x, z) + 1.0, lambda x, z: min(g(x, z), -3.0) - 8.0, WALLC, ABLAQ)
    # the lion fountain and the viewpoint
    lx, lz = LION_FOUNTAIN
    ms.append(rev([(4.6, -0.03), (4.6, 0.9), (4.2, 0.9), (4.2, 0.5), (0.0, 0.5)], ALAB, lx, lz, seg=16))
    ms.append(rev([(4.15, 0.55), (0.0, 0.55)], WATER, lx, lz, seg=16))
    ms.append(rev([(1.0, 0.5), (0.8, 2.2), (0.3, 2.6), (0.01, 3.0)], ALAB, lx, lz, seg=10))
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        ms.append(B(-0.5, 0.5, 0.9, 1.9, -0.9, 0.9, ALAB_D).R(0, -a, 0).T(lx + 3.4 * math.cos(a), 0, lz + 3.4 * math.sin(a)))
    # palms on the terrace and in the lower garden
    for x, z in ((40.0, 12.0), (36.0, -14.0), (52.0, -32.0), (64.0, -8.0), (78.0, -34.0), (85.0, 12.0), (60.0, 18.0),
                 (-33.0, -34.0), (-32.0, -10.0), (-32.0, 40.0), (-48.0, 30.0), (-64.0, 66.0), (-80.0, 20.0),
                 (108.0, -30.0), (36.0, -36.0)):
        y0 = 0.0 if inside([x], [z], UPPER)[0] else LOWER_Y
        ms += palm(x, z, y0)
    return ms


def ablaq_y(x, z):
    return np.minimum(-3.0, ground_y(x, z) + 3.0)


def ablaq_top(cell):
    """The roofless rooms of the Qasr al-Ablaq: a sheet on the slope (3 m above the terrain, never above -3 m),
    in squares of ruin stone and darker sunken rooms."""
    A = np.array(ABLAQ, float)
    xs = np.arange(A[:, 0].min(), A[:, 0].max() + cell, cell)
    zs = np.arange(A[:, 1].min(), A[:, 1].max() + cell, cell)
    X, Z = np.meshgrid(xs[:-1] + cell / 2, zs[:-1] + cell / 2)
    keep = inside(X.ravel(), Z.ravel(), ABLAQ)
    V, F, C = [], [], []
    for k in np.nonzero(keep)[0]:
        cx, cz = X.ravel()[k], Z.ravel()[k]
        q = [(cx - cell / 2, cz - cell / 2), (cx + cell / 2, cz - cell / 2), (cx + cell / 2, cz + cell / 2),
             (cx - cell / 2, cz + cell / 2)]
        o = len(V)
        h = int(abs(math.sin(cx * 12.9898 + cz * 78.233)) * 43758.5453) % 5
        col = WALLC_D if h == 0 else RUIN
        for qx, qz in q:
            V.append((qx, float(ablaq_y(qx, qz)), qz)); C.append(col)
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    return Mesh(V, F, np.array(C, float))


def palm(x, z, y0):
    h = rng.uniform(9.0, 14.0)
    lean = rng.uniform(-0.6, 0.6, 2)
    pts = [(x + lean[0] * t * t, y0 - 1.0 + (h + 1.0) * t, z + lean[1] * t * t) for t in np.linspace(0, 1, 5)]
    ms = [tube(pts, 0.28, TRUNK, 6)]
    tx, ty, tz = pts[-1]
    for i in range(9):
        a = 2 * math.pi * i / 9 + rng.uniform(-0.2, 0.2)
        L = rng.uniform(3.2, 4.2)
        ca, sa = math.cos(a), math.sin(a)
        fr = [(tx, ty, tz), (tx + ca * L * 0.5, ty + 0.6, tz + sa * L * 0.5), (tx + ca * L, ty - 1.2, tz + sa * L)]
        w = 0.5
        P = []
        for k, (px, py, pz) in enumerate(fr):
            ww = w * (0.3 if k == 0 else 1.0 if k == 1 else 0.15)
            P += [(px - sa * ww, py, pz + ca * ww), (px + sa * ww, py, pz - ca * ww)]
        ms.append(Mesh(P, [(0, 2, 3), (0, 3, 1), (2, 4, 5), (2, 5, 3)], PALM))
    return ms


def citadel_wall():
    """The curtain wall above the cliff (way 1475401194) with its merlons, round towers and the rock below it."""
    ms = []
    g = lambda x, z: float(ground_y(x, z))
    P = subdivide(WALL, 8.0, closed=False)
    t = 2.6
    tops, bots, fronts, outs = [], [], [], []
    for i, (x, z) in enumerate(P):
        a = np.array(P[max(i - 1, 0)]); b = np.array(P[min(i + 1, len(P) - 1)])
        d = (b - a) / (np.linalg.norm(b - a) or 1)
        n = np.array([d[1], -d[0]])
        # n points inside the Citadel (towards the terrace, the Ablaq or the mosque)
        def citadel(q):
            return bool(inside([q[0]], [q[1]], UPPER)[0] or inside([q[0]], [q[1]], ABLAQ)[0])
        p = np.array([x, z])
        if citadel(p - n * 6) and not citadel(p + n * 6):
            n = -n
        elif not citadel(p + n * 6) and not citadel(p - n * 6) and np.dot(n, -p) < 0:
            n = -n
        lin = g(x + n[0] * 8, z + n[1] * 8)
        if inside([x + n[0] * 3], [z + n[1] * 3], UPPER)[0]:
            lin = 0.0
        elif inside([x + n[0] * 3], [z + n[1] * 3], ABLAQ)[0]:
            lin = min(-3.0, g(x, z) + 4.0)
        lout = g(x - n[0] * 10, z - n[1] * 10)
        tops.append(lin + (1.3 if lin == 0.0 else 7.0))
        bots.append(min(lout, lin) - 3.0)
        outs.append(-n)
    for i in range(len(P) - 1):
        (x0, z0), (x1, z1) = P[i], P[i + 1]
        n0, n1 = outs[i], outs[i + 1]
        o0 = np.array([x0, z0]) + n0 * t / 2; o1 = np.array([x1, z1]) + n1 * t / 2
        i0 = np.array([x0, z0]) - n0 * t / 2; i1 = np.array([x1, z1]) - n1 * t / 2
        nn = (n0 + n1) / 2
        ms.append(oquad([(o0[0], bots[i], o0[1]), (o1[0], bots[i + 1], o1[1]), (o1[0], tops[i + 1], o1[1]),
                         (o0[0], tops[i], o0[1])], WALLC, (nn[0], 0, nn[1])))
        ms.append(oquad([(i0[0], bots[i], i0[1]), (i1[0], bots[i + 1], i1[1]), (i1[0], tops[i + 1], i1[1]),
                         (i0[0], tops[i], i0[1])], WALLC_D, (-nn[0], 0, -nn[1])))
        ms.append(oquad([(o0[0], tops[i], o0[1]), (o1[0], tops[i + 1], o1[1]), (i1[0], tops[i + 1], i1[1]),
                         (i0[0], tops[i], i0[1])], WALLC, (0, 1, 0)))
        # merlons on the outer edge
        L = math.hypot(x1 - x0, z1 - z0)
        ang = math.atan2(x1 - x0, z1 - z0)
        for k in range(int(L / 2.6)):
            s = (k + 0.5) * 2.6 / L
            px, pz = o0[0] + (o1[0] - o0[0]) * s - nn[0] * 0.4, o0[1] + (o1[1] - o0[1]) * s - nn[1] * 0.4
            py = tops[i] + (tops[i + 1] - tops[i]) * s
            ms.append(box(0.8, 1.0, 1.3, WALLC).R(0, ang, 0).T(px, py, pz))
        # the escarpment: rock from the foot of the wall down and out towards the city
        r0 = np.array([x0, z0]) + n0 * 26; r1 = np.array([x1, z1]) + n1 * 26
        y0r = min(g(*r0) - 0.5, bots[i] - 2.0); y1r = min(g(*r1) - 0.5, bots[i + 1] - 2.0)
        f0 = max(bots[i] + 0.5, g(*o0) - 1.0); f1 = max(bots[i + 1] + 0.5, g(*o1) - 1.0)
        ms.append(oquad([(o0[0], f0, o0[1]), (o1[0], f1, o1[1]), (r1[0], y1r, r1[1]),
                         (r0[0], y0r, r0[1])], ROCK, (nn[0], 1.0, nn[1])))
    for x, z, r in TOWERS:
        lin = 0.0 if inside([x], [z], UPPER)[0] else g(x, z)
        top = (lin if lin == 0.0 else lin + 7.0) + 3.0
        bot = g(x, z) - 14.0
        ms.append(cyl(r, r, top - bot, WALLC, 16, caps=True).T(x, bot, z))
        for k in range(8):
            a = 2 * math.pi * k / 8
            ms.append(box(0.9, 1.0, 0.8, WALLC).R(0, -a, 0).T(x + (r - 0.4) * math.cos(a), top, z + (r - 0.4) * math.sin(a)))
    return ms


# ── Assembly ─────────────────────────────────────────────────────────────────
def build():
    # (the feet of the wall and the rock stop at -58 m, below the city at the foot of the cliff)
    return [("hall", merge(hall() + porticos())), ("domes", merge(domes())), ("minarets", merge(minarets())),
            ("courtyard", merge(courtyard() + fountain() + clock_tower())),
            ("citadel", merge(terraces() + citadel_wall()).warp(lambda v: np.c_[v[:, 0], np.maximum(v[:, 1], -58.0), v[:, 2]]))]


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
        k = 0.95 + 0.05 * fbm(m.v, 0.08, 7, 2)
        if name == "citadel":
            k = 0.86 + 0.16 * fbm(m.v, 0.05, 11, 3)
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
