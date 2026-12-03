"""
Süleymaniye Mosque (Q178643), Istanbul — the prayer hall with its central dome and two semi-domes, the four
minarets, the courtyard, the cemetery with the tombs of Süleyman and Hürrem, the terraced precinct over the Golden
Horn and the buildings of the külliye round it, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Mimar Sinan (died 1588), for Sultan Süleyman I, 1550–1557. Public domain.

What is modelled:
- The prayer hall (59 × 60 m on OpenStreetMap; 58.5 × 57.5 m inside in Wikipedia): light stone walls with three
  rows of windows on the qibla wall, the cornice at 21 m with its balustrade; on the north-east and south-west
  sides the two-storey colonnaded galleries with their wide eaves between the great buttress towers, and the
  side entrances at the four corners (three arches under three small domes, a big arch of windows above).
- The cascade of domes: the central dome (Ø 26.5 m inside, crown 53 m) on its drum of 32 windows between
  buttresses; the square base with the great tympanum arches full of windows on the two sides; the two
  semi-domes on the qibla axis on their rings of windows; the four buttress turrets with their small domes at
  the corners of the dome; the rows of smaller domes of alternating sizes over the side aisles; corner turrets;
  the external buttresses of the qibla wall; lead-grey domes with gilded finials.
- The four minarets at the corners of the courtyard: the two beside the hall with three balconies (cap 63.8 m,
  76 m with the cap and finial) and the two at the courtyard entrance with two balconies — ten balconies in all.
- The courtyard (65 × 54 m with its porticos, OSM): outer walls with two rows of windows, the arcade of pointed
  arches on columns round the open court (the portico in front of the hall higher), 28 portico domes, the hall
  portal under its larger dome, the tall north-west gate and the two side gates; the rectangular marble
  fountain in the middle.
- The cemetery behind the qibla wall: its walls, the octagonal tomb of Süleyman with its colonnade, drum and
  dome, the smaller octagonal tomb of Hürrem, two small buildings, gravestones and cypresses.
- The precinct: the garden terrace round the mosque (lawns, paved walks), its low walls with grilled windows and
  three gates, the high retaining wall of the terrace on the Golden Horn side (north-east), trees.
- The külliye along the streets, as simple stone blocks under rows of small lead domes with their courts: the
  first and second madrasas (south-west), the third and fourth madrasas stepping down the slope (north-east), the
  guest-house (tabhane), the soup kitchen (imaret) and the hospital (darüşşifa) on the north-west, the
  Darülhadis and the bath (hamam) on the south-east, and a few small outbuildings and the round kiosk.
- Not modelled: the interiors, Mimar Sinan's tomb and the shops of the Tiryaki Çarşısı, the streets, the
  medical school, the other neighbourhood buildings.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 1564032 (outline 64.8 × 114.4 m, long axis 137.7°/317.7°, open court 44 × 30 m),
  its dome part 121471149 (Ø ≈ 29 m outside, height 53 m), the minarets 642004946/48/50/198 and their bases;
  heading 317.7° (the courtyard front faces north-west). Origin = the centre of the prayer hall and of its dome,
  27.2 m south-east of the centroid of the outline (41.0160594, 28.9640426).
- Heights: Wikipedia (dome Ø 26.5 m, 53 m high; minarets 63.8 m without the caps, 76 m with them); the other
  levels measured on the Commons photo from the Galata Tower (side elevation, scaled by the 53 m of the dome) and
  on the photos of the side façade and of the courtyard.
- Ground: SRTM via tools/terrain.py (models/Q178643/terrain.json): the mosque terrace ≈ 57.5–59 m; the ground
  falls to ≈ 50 m beyond the retaining wall on the north-east and ≈ 42–47 m under the third and fourth madrasas;
  the madrasas on the south-west stand ≈ 2–4 m higher.

Axes (docs/MODEL_SPEC.md): +Y up, the courtyard front faces +Z (north-west, heading 317.7°), +X points to 227.7°
(south-west), −X to the Golden Horn. Origin at the centre of the central dome; y = 0 = the courtyard and terrace.

    python model_sources/Q178643_suleymaniye_mosque.py   -> models/Q178643/model.glb (+ footprint in meta.json)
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
from meshkit import (Mesh, merge, box, cyl, lathe, tube, extrude, cap, triangulate, crumple, noise3, fbm,  # noqa: E402
                     offset, write_glb, METAL)

QID = "Q178643"
rng = np.random.default_rng(1557)

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = (0.83, 0.80, 0.72)            # the light yellowish limestone of Sinan's walls
STONE_D = (0.68, 0.65, 0.58)          # in the shade of porticos and galleries
TRIM = (0.90, 0.88, 0.82)             # cornices, balustrades, columns
LEAD = (0.58, 0.61, 0.65)             # lead domes
LEAD_D = (0.48, 0.51, 0.55)           # flat lead roofs, ribs, eaves
CONE = (0.38, 0.42, 0.48)             # the lead cones of the minarets
WIN = (0.15, 0.16, 0.18)
DOOR = (0.24, 0.19, 0.14)
ARCH = (0.80, 0.55, 0.47)             # red-and-white voussoirs
GOLD = (0.83, 0.66, 0.30)
MARBLE = (0.88, 0.87, 0.84)
PAVE = (0.71, 0.69, 0.64)
LAWN = (0.40, 0.52, 0.28)
LAWN_C = (0.36, 0.47, 0.26)           # the cemetery grass
GRAVE = (0.86, 0.85, 0.80)
KSTONE = (0.80, 0.76, 0.67)           # the külliye buildings
TRUNK = (0.45, 0.40, 0.33)
TREES = [(0.25, 0.41, 0.19), (0.29, 0.45, 0.21), (0.22, 0.37, 0.18)]
CYPRESS = (0.15, 0.29, 0.14)
WATER = (0.29, 0.43, 0.50)

FOUND = -6.0

# ── Plan (OpenStreetMap relation 1564032 and the ways round it, model metres) ──
HX = 32.4                                  # outline x ±32.4
WX = 29.6                                  # the hall walls above the galleries
HZ0, HZ1 = -30.0, 30.0                     # the prayer hall
CZ1 = 84.4                                 # north-west wall of the courtyard
IX, IZ0, IZ1 = 22.0, 41.5, 71.5            # the open court (inner way 524005340, symmetrised)
CRT = (0.0, 56.5)
FOUNTAIN = (0.0, 57.0)                     # node 4506862292
HALL_MIN = [(-34.5, 32.2), (34.7, 32.3)]   # 642004950 / 642004198 (three balconies)
COURT_MIN = [(-34.6, 78.1), (34.6, 78.5)]  # 642004948 / 642004946 (two balconies)
CORE = 15.5                                # half-side of the square under the dome (the four piers)
TOMB_S = (-1.5, -57.5)                     # Süleyman, way 110324638
TOMB_H = (-19.8, -79.1)                    # Hürrem, way 110324617
CEM = [(-34.9, -30.0), (32.5, -29.9), (32.5, -98.5), (3.3, -98.8), (-34.9, -98.9)]       # way 111002511
PRECINCT = [(-69.0, -87.3), (-44.4, -90.8), (-34.9, -98.9), (32.5, -98.5), (61.7, -89.6), (69.4, -80.9),
            (70.3, -37.3), (71.7, 25.0), (73.5, 108.4), (72.5, 118.2), (-67.7, 124.1), (-68.7, 95.2),
            (-69.1, 52.3), (-68.3, -36.8)]                                                # way 111002457
WALL_SW = [(3.3, -98.8), (32.5, -98.5), (36.9, -88.7), (61.7, -89.6), (69.4, -80.9), (70.3, -37.3),
           (71.7, 25.0), (73.5, 108.4), (72.5, 118.2)]                                   # way 111002424
WALL_NW = [(72.5, 118.2), (-67.7, 124.1)]
WALL_NE = [(-67.7, 124.1), (-68.7, 95.2), (-69.1, 52.3), (-68.3, -36.8), (-69.0, -87.3)]
WALL_SE = [(-69.0, -87.3), (-44.4, -90.8), (-34.9, -98.9), (3.3, -98.8)]                # way 111002443
RETAIN = [(-73.8, 124.0), (-73.6, 81.7), (-73.9, 52.4), (-73.7, 15.5), (-73.9, -36.8), (-74.2, -87.2)]  # 1335334424
GATES = [(0.0, 121.0, 6.0, 8.5), (71.0, 57.0, 4.5, 7.0), (-68.9, 57.0, 4.5, 7.0)]      # (x, z, width, height)

# the külliye (OSM outlines, model x/z): (name, outer, courts, wall height above the ground, dome radius)
KULLIYE = [
    ("tabhane", [(-42.9, 181.6), (-43.2, 136.2), (9.5, 136.0), (9.8, 181.4)],                 # rel. 1558805
     [[(-28.5, 166.7), (-28.9, 151.1), (-3.7, 151.5), (-3.6, 167.7)]], 8.0, 3.0),
    ("imaret", [(21.4, 183.4), (21.1, 172.2), (20.2, 133.3), (73.0, 132.0), (73.6, 156.4), (89.2, 156.1),
                (89.8, 181.7), (61.6, 182.4)],                                                # rel. 1558808
     [[(37.3, 146.2), (57.4, 145.8), (57.8, 168.8), (37.7, 169.1)]], 8.5, 3.1),
    ("darussifa", [(92.6, 176.4), (92.5, 161.7), (98.1, 161.6), (98.1, 133.6), (92.2, 133.4), (92.1, 122.4),
                   (141.1, 123.6), (142.6, 135.2), (148.9, 135.2), (149.2, 175.0), (131.7, 175.4)],  # rel. 1558807
     [[(112.0, 162.7), (135.2, 162.9), (135.3, 148.1), (112.1, 147.9)]], 8.0, 3.0),
    ("madrasa_1", [(105.3, 66.7), (130.2, 66.4), (130.1, 59.8), (141.1, 59.6), (141.0, 51.3), (135.6, 51.4),
                   (135.5, 41.6), (133.1, 41.6), (133.0, 34.5), (141.8, 34.3), (141.7, 23.1), (122.7, 23.3),
                   (122.7, 27.5), (100.0, 27.8), (100.0, 23.4), (93.8, 23.5), (93.8, 24.1), (95.1, 117.1),
                   (106.0, 116.9)],                                                           # rel. 7567587
     [[(100.1, 57.0), (99.8, 37.1), (122.9, 36.8), (123.1, 56.6)]], 7.5, 2.9),
    ("madrasa_2", [(93.5, 21.1), (92.8, -40.3), (116.1, -40.5), (127.9, -40.7), (128.1, -26.0), (99.7, -25.7),
                   (99.7, -23.1), (124.3, -23.4), (124.4, -11.0), (134.8, -11.1), (134.9, 0.4), (132.5, 0.5),
                   (132.6, 9.7), (141.4, 9.6), (141.5, 20.6)],                                # rel. 7567586
     [[(98.5, 7.2), (98.2, -12.7), (121.4, -13.0), (121.6, 7.0)]], 7.5, 2.9),
    ("annex_a", [(126.6, 67.7), (126.8, 82.9), (106.1, 83.2), (105.9, 68.0)], [], 6.5, 2.4),   # 524005341
    ("annex_b", [(127.2, 108.6), (126.8, 82.9), (126.6, 67.7), (141.4, 67.4), (142.0, 108.4)], [], 6.5, 2.4),  # 524005342
    ("annex_c", [(142.2, 118.4), (108.3, 118.6), (108.2, 105.0), (127.1, 104.8), (127.2, 108.6), (142.0, 108.4)],
     [], 6.5, 2.4),                                                                           # 110321115
    ("annex_d", [(141.1, 66.2), (130.3, 66.4), (130.2, 59.9), (141.0, 59.8)], [], 6.0, 2.2),   # 524043988
    ("annex_e", [(141.1, -18.9), (129.0, -18.6), (128.7, -31.1), (140.8, -31.4)], [], 6.0, 2.2),  # 110324629
    # the third and fourth madrasas and the school of medicine, stepping down the slope (rel. 7567583)
    ("madrasa_3a", [(-122.2, -73.7), (-82.0, -73.5), (-82.1, -40.0), (-122.5, -40.0)],
     [[(-110.2, -46.8), (-110.0, -62.8), (-96.2, -62.6), (-96.4, -46.6)]], 7.0, 2.9),
    ("madrasa_3b", [(-122.5, -40.0), (-82.1, -40.0), (-82.2, -20.0), (-122.6, -20.0)],
     [[(-113.2, -24.8), (-113.0, -34.0), (-90.2, -33.7), (-90.3, -24.5)]], 7.0, 2.9),
    ("madrasa_4", [(-122.6, -20.0), (-82.2, -20.0), (-82.6, 14.2), (-122.8, 13.9)],
     [[(-111.4, 2.0), (-111.2, -16.0), (-89.5, -15.8), (-89.7, 2.3)]], 7.0, 2.9),
    ("darulhadis", [(-63.0, -102.7), (-62.8, -97.5), (-44.4, -97.3), (-44.5, -86.9), (-74.2, -87.2),
                    (-74.5, -103.8), (-71.8, -106.3), (-9.4, -167.8), (-3.1, -160.6)], [], 6.5, 2.3),  # 526149362
    ("hamam", [(-92.5, -124.3), (-79.2, -110.5), (-90.5, -100.1), (-107.7, -89.8), (-116.6, -98.9)], [], 7.0, 2.6),  # 110430944
    ("outbuilding", [(-82.1, -80.6), (-93.6, -80.5), (-93.7, -90.0), (-82.3, -96.2)], [], 5.5, 2.2),  # 1335331315
]
TERRACE_SHOPS = [(-68.8, 81.7), (-73.6, 81.7), (-73.9, 52.4), (-69.1, 52.3)]                 # 1335334425
KIOSK = (89.7, -52.4, 4.3)                                                                    # 110017014
LANDUSE = [(-73.8, 127.6), (-73.6, 81.7), (-73.9, 52.4), (-73.7, 15.5), (-78.2, 15.4), (-123.5, 14.6),
           (-123.4, -74.7), (-118.5, -98.5), (-92.5, -126.5), (-79.0, -111.0), (-7.3, -171.3), (109.0, -41.6),
           (144.5, -42.3), (144.5, -39.5), (146.0, 120.3), (150.2, 180.8), (-3.7, 182.8), (-41.9, 183.3)]  # 1322957320 + the hamam


# ── Terrain (models/Q178643/terrain.json, model y with 0 at ground_at) ───────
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

    def smooth(x, z):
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


def gy(x, z):
    return float(ground_y(x, z))


# ── Small helpers (as in Q80541 / Q12506) ────────────────────────────────────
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
    small = s < 0.4                      # the small domes get a lighter finial (one ball)
    ms = [cyl(0.06 * s, 0.06 * s, 2.6 * s, GOLD, 4 if small else 6, caps=False).T(x, y, z)]
    for yb, rb in (((1.0, 0.3),) if small else ((0.55, 0.32), (1.25, 0.26), (1.85, 0.2))):
        ms.append(lathe([(1e-3, -rb), (rb * 0.87, -rb * 0.5), (rb, 0), (rb * 0.87, rb * 0.5), (1e-3, rb)],
                        GOLD, 6 if small else 8).S(s).T(x, y + yb * s, z))
    pts = [(x + 0.55 * s * math.sin(t), y + (2.75 + 0.55 * math.cos(t)) * s, z) for t in np.linspace(-2.3, 2.3, 6 if small else 9)]
    ms.append(tube(pts, 0.08 * s, GOLD, 3 if small else 5))
    return ms


def small_dome(cx, cz, y0, r, h, c=LEAD, seg=12, fin=0.3, drum=0.0, rings=5, drum_c=STONE):
    ms = []
    if drum:
        ms.append(rev([(r + 0.1, y0), (r + 0.1, y0 + drum), (r - 0.05, y0 + drum)], drum_c, cx, cz, seg=seg))
        y0 += drum
    ms.append(rev(dome_prof(r, y0, h, rings), c, cx, cz, seg=seg))
    if fin:
        ms += finial(cx, y0 + h - 0.1, cz, fin)
    return ms


def turret(cx, cz, y0, y1, r, dome_h, fin=0.45, win=True):
    """An octagonal domed turret (the buttress turrets at the corners of the dome)."""
    ms = [rev([(r, y0), (r, y1)], STONE, cx, cz, seg=8, a0=math.pi / 8, a1=math.pi / 8 + 2 * math.pi),
          rev([(r + 0.25, y1), (r + 0.25, y1 + 0.45), (r - 0.1, y1 + 0.45)], TRIM, cx, cz, seg=8,
              a0=math.pi / 8, a1=math.pi / 8 + 2 * math.pi)]
    if win:
        ms += ring_windows(cx, cz, r * 0.93, y0 + (y1 - y0) * 0.6, y0 + (y1 - y0) * 0.85, 8, r * 0.35)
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


def poly_dist(px, pz, P):
    return min(float(seg_dist(px, pz, P[i - 1], P[i])) for i in range(len(P)))


def balustrade(ring, y, h=1.0, closed=True, step=1.8):
    ms = []
    n = len(ring)
    for i in range(n if closed else n - 1):
        (x0, z0), (x1, z1) = ring[i], ring[(i + 1) % n]
        L = math.hypot(x1 - x0, z1 - z0)
        a = math.atan2(x1 - x0, z1 - z0)
        mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
        ms.append(box(0.5, 0.3, L, TRIM).R(0, a, 0).T(mx, y, mz))
        ms.append(box(0.45, 0.22, L, TRIM).R(0, a, 0).T(mx, y + h - 0.22, mz))
        k = max(1, int(L / step))
        for j in range(k + 1):
            t = j / k
            ms.append(box(0.28, h - 0.5, 0.28, TRIM).T(x0 + (x1 - x0) * t, y + 0.3, z0 + (z1 - z0) * t))
    return ms


def wall_run(x0, z0, x1, z1, y0, y1, t, c, cap_c=None):
    L = math.hypot(x1 - x0, z1 - z0)
    a = math.atan2(x1 - x0, z1 - z0)
    ms = [box(t, y1 - y0, L, c).R(0, a, 0).T((x0 + x1) / 2, y0, (z0 + z1) / 2)]
    if cap_c:
        ms.append(box(t + 0.3, 0.3, L + 0.3, cap_c).R(0, a, 0).T((x0 + x1) / 2, y1, (z0 + z1) / 2))
    return ms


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


def plane_tree(x, z, y, h, crown, seed):
    rr = np.random.default_rng(seed)
    col = TREES[int(rr.integers(0, len(TREES)))]
    out = [tube([(x, y - 1.0, z), (x, y + h * 0.45, z)], 0.35 + 0.02 * h, TRUNK, 6)]
    cy = y + h * 0.62
    for k in range(4):
        a = 2 * math.pi * k / 4 + rr.uniform(-0.4, 0.4)
        rxz = crown * 0.28 * (0.8 + 0.4 * rr.random())
        p = (x + rxz * math.cos(a), cy + rr.uniform(-0.15, 0.25) * h * 0.3, z + rxz * math.sin(a))
        out.append(tube([(x, y + h * 0.4, z), p], 0.18, TRUNK, 4))
        out.append(blob(*p, crown * 0.34, 0.75, col, seed * 7 + k))
    out.append(blob(x, cy + h * 0.18, z, crown * 0.36, 0.7, col, seed * 7 + 9))
    return out


def cypress(x, z, y, h):
    return [cyl(0.25, 0.2, 1.5, TRUNK, 5).T(x, y - 1, z),
            lathe([(0.01, 0.0), (1.1, 1.3), (1.2, h * 0.45), (0.8, h * 0.8), (0.01, h)], CYPRESS, 7).T(x, y, z)]


# ── The prayer hall ──────────────────────────────────────────────────────────
H_WALL = 21.0         # cornice of the hall
H_ROOF = 21.5


def hall():
    ms = []
    rect = [(-WX, HZ0), (WX, HZ0), (WX, HZ1), (-WX, HZ1)]
    ms.append(extrude(rect, FOUND, H_WALL, STONE, top=False))
    ms.append(extrude([(-WX - 0.45, HZ0 - 0.45), (WX + 0.45, HZ0 - 0.45), (WX + 0.45, HZ1 + 0.45), (-WX - 0.45, HZ1 + 0.45)],
                      H_WALL, H_ROOF, TRIM, top_c=LEAD_D))
    ms += balustrade([(-WX - 0.2, HZ0 - 0.2), (WX + 0.2, HZ0 - 0.2), (WX + 0.2, HZ1 + 0.2), (-WX - 0.2, HZ1 + 0.2)],
                     H_ROOF)
    # the qibla wall (south-east): three rows of windows between its outer buttresses
    for u in np.linspace(-25.0, 25.0, 11):
        if abs(abs(u) - CORE) < 2.6:
            continue
        ms.append(arched_win("z", HZ0, -1, float(u), 2.5, 6.6, 1.9, n=1))
        ms.append(arched_win("z", HZ0, -1, float(u), 9.0, 13.6, 1.9))
        ms.append(arched_win("z", HZ0, -1, float(u), 15.2, 19.2, 1.6))
    # the mihrab projection
    ms.append(B(-4.0, 4.0, FOUND, 16.0, HZ0 - 1.4, HZ0, STONE))
    ms.append(B(-4.3, 4.3, 16.0, 16.6, HZ0 - 1.7, HZ0, TRIM))
    # the outer buttresses of the qibla wall, rising above the cornice (Wikipedia: fully outside on this side)
    for x in (-CORE, CORE):
        ms.append(B(x - 2.3, x + 2.3, FOUND, 26.0, HZ0 - 3.0, HZ0 + 0.5, STONE))
        ms.append(B(x - 2.5, x + 2.5, 26.0, 26.6, HZ0 - 3.2, HZ0 + 0.5, TRIM))
    # the side walls above the galleries and the porches: windows under arches
    for s in (-1, 1):
        x = s * WX
        for u in np.linspace(-11.0, 11.0, 5):
            ms.append(arched_win("x", x, s, float(u), 13.0, 17.6, 1.8))
        for zc in (-24.75, 24.75):
            for du in (-3.2, 0.0, 3.2):
                ms.append(arched_win("x", x, s, zc + du, 14.8, 19.4 if du == 0 else 18.4, 1.8))
            arc = [(x + s * 0.12, 13.6 + 5.3 * math.sin(t), zc - 5.3 * math.cos(t)) for t in np.linspace(0, math.pi, 9)]
            ms.append(tube(arc, 0.22, TRIM, 4))
    # the courtyard wall of the hall, above the portico
    for u in (-24.0, -18.0, -10.0, 10.0, 18.0, 24.0):
        ms.append(arched_win("z", HZ1, 1, u, 16.2, 19.8, 1.6))
    return ms


def side_fronts():
    """The NE and SW façades: buttress towers, two-storey galleries with their eaves, corner entrance porches."""
    ms = []
    for s in (-1, 1):
        xo = s * HX
        x0, x1 = sorted((s * WX, xo))
        # the great buttress towers between the porches and the galleries
        for zc in (-17.0, 17.0):
            bx0, bx1 = sorted((s * (WX - 1.5), s * HX))
            ms.append(B(bx0, bx1, FOUND, 27.0, zc - 2.5, zc + 2.5, STONE))
            ms.append(B(bx0 - 0.25, bx1 + 0.25, 27.0, 27.6, zc - 2.75, zc + 2.75, TRIM))
            ms.append(arched_win("x", xo, s, zc, 22.5, 25.0, 1.0, n=1))
            ms += small_dome(s * (HX - 2.2), zc, 27.6, 1.8, 1.5, seg=10, fin=0.22, drum=0.5)
        # the galleries: arcade below, colonnade above, deep lead eaves
        z0, z1 = -14.5, 14.5
        ms.append(B(x0, x1, FOUND, 0.7, z0, z1, STONE_D))
        ms.append(B(x0, x1, 5.6, 6.2, z0, z1, TRIM))
        ex0, ex1 = sorted((s * WX, s * (HX + 1.3)))
        ms.append(B(ex0, ex1, 10.6, 11.0, z0 - 0.4, z1 + 0.4, LEAD_D))
        zs = np.linspace(z0 + 0.4, z1 - 0.4, 11)
        for z in zs:
            ms.append(B(xo - 0.35, xo + 0.35, 0.7, 5.6, float(z) - 0.55, float(z) + 0.55, STONE))
            ms.append(cyl(0.2, 0.2, 4.4, TRIM, 6, caps=False).T(xo - s * 0.2, 6.2, float(z)))
        for za, zb in zip(zs[:-1], zs[1:]):
            r = (zb - za) / 2
            mz = (za + zb) / 2
            arc = [(xo + s * 0.05, 3.9 + r * 0.95 * math.sin(t), mz - r * math.cos(t)) for t in np.linspace(0, math.pi, 7)]
            ms.append(tube(arc, 0.16, ARCH, 4))
        ms.append(B(xo - 0.3, xo + 0.3, 6.2, 7.2, z0, z1, TRIM))          # the parapet of the upper storey
        ms.append(oquad([(s * (WX + 0.08), 0.7, z0), (s * (WX + 0.08), 0.7, z1), (s * (WX + 0.08), 10.6, z1),
                         (s * (WX + 0.08), 10.6, z0)], STONE_D, (s, 0, 0)))
        # the corner porches of the side entrances: three arches, three small domes
        for zc in (-24.75, 24.75):
            px0, px1 = sorted((s * WX, s * (HX - 0.4)))
            pz0, pz1 = zc - 5.25, zc + 5.25
            ms.append(B(px0, px1, FOUND, 12.6, pz0, pz1, STONE))
            ms.append(B(px0 - 0.2, px1 + 0.2, 12.6, 13.1, pz0 - 0.2, pz1 + 0.2, TRIM))
            for du in (-3.4, 0.0, 3.4):
                ms.append(arched_win("x", s * (HX - 0.4), s, zc + du, 0.0, 8.0 if du == 0 else 7.2, 2.8, STONE_D, n=5))
                ms += small_dome(s * (WX + 1.4), zc + du, 13.1, 1.5, 1.2, seg=10, fin=0.18, drum=0.4)
            ms.append(arched_win("x", s * (HX - 0.36), s, zc, 0.0, 4.2, 1.8, DOOR, n=4))
    return ms


# ── The cascade of domes ─────────────────────────────────────────────────────
AISLE = [(-22.5, 4.4), (-11.4, 3.2), (0.0, 5.3), (11.4, 3.2), (22.5, 4.4)]     # (z, radius) of the side-aisle domes
D_BASE, D_TOP = 34.0, 42.5     # the drum of the main dome
SEMI_Z = CORE                  # the semi-domes stand on the front and back of the square


def domes():
    ms = []
    # the side-aisle domes (alternating sizes) on low drums
    for s in (-1, 1):
        for z, r in AISLE:
            dr = 1.6 if r > 4 else 1.0
            ms.append(rev([(r + 0.25, H_ROOF), (r + 0.25, H_ROOF + dr), (r - 0.05, H_ROOF + dr)], STONE,
                          s * 22.5, z, seg=16))
            ms += ring_windows(s * 22.5, z, r + 0.25, H_ROOF + 0.35, H_ROOF + dr - 0.25, 8 if r > 4 else 6, 0.7)
            ms.append(rev(dome_prof(r, H_ROOF + dr, r * 0.62, 6), LEAD, s * 22.5, z, seg=16))
            ms += finial(s * 22.5, H_ROOF + dr + r * 0.62 - 0.1, z, 0.28 if r > 4 else 0.2)
    # corner turrets of the hall roof
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms += turret(sx * 27.9, sz * 28.1, H_ROOF, 24.6, 1.5, 1.4, 0.2, win=False)
    # the square base: tympanum walls with their arch of windows on the two sides, the lead roof
    S = CORE
    ms.append(extrude([(-S, -S), (S, -S), (S, S), (-S, S)], H_ROOF, D_BASE, STONE, top_c=LEAD_D))
    ms.append(extrude([(-S - 0.4, -S - 0.4), (S + 0.4, -S - 0.4), (S + 0.4, S + 0.4), (-S - 0.4, S + 0.4)],
                      D_BASE - 0.5, D_BASE + 0.2, TRIM, top_c=LEAD_D))
    for s in (-1, 1):
        x = s * S
        for u in np.linspace(-9.6, 9.6, 5):
            ms.append(arched_win("x", x, s, float(u), 23.6, 27.4, 1.7))
        for u in np.linspace(-6.0, 6.0, 4):
            ms.append(arched_win("x", x, s, float(u), 28.6, 31.6, 1.5))
        ms.append(arched_win("x", x, s, 0.0, 30.0, 32.6, 1.2, n=3))
        arc = [(x + s * 0.15, H_ROOF + 12.6 * math.sin(t), -12.6 * math.cos(t)) for t in np.linspace(0, math.pi, 13)]
        ms.append(tube(arc, 0.35, TRIM, 4))
    # the two semi-domes on their rings of windows (front and back, on the qibla axis)
    R = 13.0
    for sz in (-1, 1):
        cz = sz * SEMI_Z
        out = math.pi / 2 * sz
        a0, a1 = out - math.pi / 2, out + math.pi / 2
        ms.append(rev([(R, H_ROOF), (R, 26.2)], STONE, 0.0, cz, a0, a1, 22))
        ms += ring_windows(0.0, cz, R, 23.2, 25.6, 11, 1.3, a0, a1)
        for i in range(1, 11):
            a = a0 + math.pi * i / 11
            ms.append(B(-0.3, 0.3, H_ROOF, 26.4, -0.5, 0.5, STONE).R(0, -a, 0).T((R + 0.25) * math.cos(a), 0,
                                                                              cz + (R + 0.25) * math.sin(a)))
        ms.append(rev([(R + 0.4, 26.2), (R + 0.4, 26.6), (R - 0.4, 26.6)], TRIM, 0.0, cz, a0, a1, 22))
        prof = dome_prof(R - 0.2, 26.6, 7.2, 8)
        ms.append(rev(prof, LEAD, 0.0, cz, a0, a1, 24))
        for i in range(1, 12):
            a = a0 + math.pi * i / 12
            pts = [((r + 0.08) * math.cos(a), y + 0.03, cz + (r + 0.08) * math.sin(a)) for r, y in prof[:-2]]
            ms.append(tube(pts, 0.1, LEAD_D, 4))
    # the four buttress turrets at the corners of the dome
    for sx in (-1, 1):
        for sz in (-1, 1):
            ms += turret(sx * (S + 0.3), sz * (S + 0.3), H_ROOF, 36.4, 2.9, 2.6, 0.5)
    # the drum with 32 windows between buttresses
    Rd = 14.8
    ms.append(cyl(Rd, Rd, D_TOP - D_BASE, STONE, 64, caps=False).T(0, D_BASE, 0))
    ms += ring_windows(0.0, 0.0, Rd, D_BASE + 3.0, D_TOP - 1.4, 32, 1.25)
    for i in range(32):
        a = 2 * math.pi * i / 32
        ms.append(B(-0.45, 0.45, D_BASE, D_TOP - 0.4, -0.8, 0.8, STONE).R(0, -a, 0).T((Rd + 0.45) * math.cos(a), 0,
                                                                                      (Rd + 0.45) * math.sin(a)))
    ms.append(rev([(Rd + 0.7, D_TOP - 0.5), (Rd + 0.7, D_TOP), (Rd - 0.6, D_TOP)], TRIM, seg=64))
    # the central dome: lead shell with ribs, crown 53 m, the gilded finial
    prof = dome_prof(Rd - 0.4, D_TOP, 53.0 - D_TOP, 12)
    ms.append(rev(prof, LEAD, seg=64))
    for i in range(32):
        a = 2 * math.pi * (i + 0.5) / 32
        pts = [((r + 0.1) * math.cos(a), y + 0.04, (r + 0.1) * math.sin(a)) for r, y in prof[:-3]]
        ms.append(tube(pts, 0.13, LEAD_D, 4))
    ms.append(cyl(0.9, 0.6, 0.6, LEAD, 10).T(0, 52.85, 0))
    ms += finial(0.0, 53.3, 0.0, 1.15)
    return ms


# ── Minarets ─────────────────────────────────────────────────────────────────
def balcony(x, z, y, r_shaft, r_b):
    return [rev([(r_shaft, y - 1.8), (r_b, y), (r_b, y + 0.15), (r_shaft, y + 0.15)], STONE, x, z, seg=16),
            rev([(r_b, y + 0.15), (r_b, y + 1.15), (r_b - 0.15, y + 1.15), (r_b - 0.15, y + 0.15)], TRIM, x, z, seg=16)]


def minaret(x, z, base_top, balconies, shaft_top, cone_top, fin_s):
    ms = [B(x - 2.3, x + 2.3, FOUND, base_top, z - 2.3, z + 2.3, STONE),
          B(x - 2.5, x + 2.5, base_top - 0.4, base_top + 0.2, z - 2.5, z + 2.5, TRIM)]
    ms.append(rev([(2.3, base_top + 0.2), (1.95, base_top + 2.4)], STONE, x, z, seg=16))
    y = base_top + 2.4
    r = 1.9
    for yb in balconies:
        ms.append(rev([(r, y), (r, yb - 1.8)], STONE, x, z, seg=16))
        ms += balcony(x, z, yb, r, r + 1.2)
        y = yb + 0.15
        r -= 0.1
    ms.append(rev([(r - 0.05, y), (r - 0.05, shaft_top - 0.3), (r + 0.25, shaft_top)], STONE, x, z, seg=16))
    ms.append(rev([(r + 0.25, shaft_top), (0.05, cone_top)], CONE, x, z, seg=16))
    ms += finial(x, cone_top - 0.2, z, fin_s)
    return ms


def minarets():
    ms = []
    for x, z in HALL_MIN:           # three balconies, 63.8 m without the cap, 76 m with it (Wikipedia)
        ms += minaret(x, z, 14.0, (41.0, 48.5, 56.0), 63.8, 73.6, 0.85)
    for x, z in COURT_MIN:          # two balconies
        ms += minaret(x, z, 11.5, (38.0, 45.5), 50.5, 58.5, 0.7)
    return ms


# ── The courtyard ────────────────────────────────────────────────────────────
C_WALL = 11.0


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
    ms.append(cap(outer, 0.05, STONE_D, holes=[inner]))
    ms.append(cap(inner, 0.04, MARBLE))
    # the hall-side portico is higher: its own roof at 13.4 m
    ms.append(B(-HX, HX, C_WALL, 13.4, HZ1, IZ0, STONE))
    ms.append(B(-HX - 0.3, HX + 0.3, 13.0, 13.6, HZ1, IZ0 + 0.3, TRIM))
    # two rows of windows on the outer walls
    for z in np.linspace(HZ1 + 6.0, CZ1 - 4.5, 7):
        for x, s in ((-HX, -1), (HX, 1)):
            if abs(z - CRT[1]) < 4.5:
                continue
            ms.append(arched_win("x", x, s, float(z), 1.4, 4.6, 1.5, n=1))
            ms.append(arched_win("x", x, s, float(z), 6.0, 9.4, 1.4))
    for x in np.linspace(-HX + 4.5, HX - 4.5, 8):
        if abs(x) < 8.5:
            continue
        ms.append(arched_win("z", CZ1, 1, float(x), 1.4, 4.6, 1.5, n=1))
        ms.append(arched_win("z", CZ1, 1, float(x), 6.0, 9.4, 1.4))

    # the arcade round the court: columns and pointed red-and-white arches
    def run(p0, p1, n, col_h, top):
        P0, P1 = np.array(p0, float), np.array(p1, float)
        pts = [P0 + (P1 - P0) * t for t in np.linspace(0, 1, n + 1)]
        for p in pts:
            ms.append(cyl(0.45, 0.45, col_h, TRIM, 8, caps=False).T(p[0], 0.4, p[1]))
            ms.append(B(p[0] - 0.6, p[0] + 0.6, 0.0, 0.4, p[1] - 0.6, p[1] + 0.6, STONE_D))
            ms.append(B(p[0] - 0.6, p[0] + 0.6, 0.4 + col_h, 0.9 + col_h, p[1] - 0.6, p[1] + 0.6, TRIM))
        yb = 0.9 + col_h
        for a, b in zip(pts[:-1], pts[1:]):
            r = float(np.linalg.norm(b - a)) / 2
            d = (b - a) / (2 * r)
            mid = (a + b) / 2
            arc = [(mid[0] - d[0] * r * math.cos(t), yb + r * 0.95 * math.sin(t) * (1 + 0.25 * math.sin(t)),
                    mid[1] - d[1] * r * math.cos(t)) for t in np.linspace(0, math.pi, 9)]
            ms.append(tube(arc, 0.28, ARCH, 4))
        nrm = np.array([P1[1] - P0[1], -(P1[0] - P0[0])], float)
        nrm /= np.linalg.norm(nrm)
        if np.dot(nrm, np.array(CRT) - (P0 + P1) / 2) < 0:
            nrm = -nrm
        Q0, Q1 = P0 - nrm * 0.3, P1 - nrm * 0.3
        ms.append(oquad([(Q0[0], yb + 2.6, Q0[1]), (Q1[0], yb + 2.6, Q1[1]), (Q1[0], top, Q1[1]), (Q0[0], top, Q0[1])],
                        STONE, (nrm[0], 0, nrm[1])))
    run((-IX, IZ0), (IX, IZ0), 7, 7.0, 13.4)          # the hall side, higher
    run((IX, IZ0), (IX, IZ1), 5, 5.6, 9.6)
    run((IX, IZ1), (-IX, IZ1), 7, 5.6, 9.6)
    run((-IX, IZ1), (-IX, IZ0), 5, 5.6, 9.6)
    # the 28 portico domes
    xs = [-27.2] + [float(x) for x in np.linspace(-IX + 22 / 7, IX - 22 / 7, 7)] + [27.2]
    zs = [float(z) for z in np.linspace(IZ0 + 3.0, IZ1 - 3.0, 5)]
    for x in xs:
        big = abs(x) < 1
        if big:     # the dome in front of the hall portal, larger, on a drum
            ms += small_dome(x, 35.75, 13.6, 3.6, 3.0, seg=16, fin=0.38, drum=1.6)
        else:
            ms += small_dome(x, 35.75, 13.6, 2.9, 2.3, seg=14, fin=0.3, drum=0.7)
        ms += small_dome(x, 78.0, C_WALL + 0.1, 2.9, 2.3, seg=14, fin=0.3, drum=0.6)
    for s in (-1, 1):
        for z in zs:
            ms += small_dome(s * 27.2, z, C_WALL + 0.1, 2.8, 2.2, seg=14, fin=0.28, drum=0.6)
    # the portal of the prayer hall, its cresting above the portico
    ms.append(B(-4.6, 4.6, 0.0, 17.2, HZ1, HZ1 + 1.6, STONE))
    ms.append(B(-4.8, 4.8, 17.2, 17.8, HZ1, HZ1 + 1.8, TRIM))
    for k in range(9):
        ms.append(B(-4.4 + k * 1.1 - 0.3, -4.4 + k * 1.1 + 0.3, 17.8, 18.6, HZ1 + 1.0, HZ1 + 1.6, TRIM))
    # the north-west gate: projecting and higher than the walls, the timekeeper's rooms either side
    gz0, gz1 = CZ1 - 3.0, CZ1 + 2.2
    ms.append(B(-8.0, 8.0, FOUND, 16.5, gz0, gz1, STONE))
    ms.append(B(-8.3, 8.3, 16.5, 17.1, gz0 - 0.3, gz1 + 0.3, TRIM))
    ms += balustrade([(-8.1, gz1 + 0.1), (8.1, gz1 + 0.1)], 17.1, h=0.8, closed=False)
    ms.append(arched_win("z", gz1, 1, 0.0, 0.0, 13.0, 5.2, STONE_D, n=6))
    ms.append(arched_win("z", gz1 + 0.04, 1, 0.0, 0.0, 6.0, 2.8, DOOR, n=5))
    for x in (-6.0, 6.0):
        ms.append(arched_win("z", gz1, 1, x, 2.0, 5.2, 1.3, n=1))
        ms.append(arched_win("z", gz1, 1, x, 8.0, 11.4, 1.3))
    ms.append(arched_win("z", gz0, -1, 0.0, 0.0, 8.0, 3.6, STONE_D, n=5))
    # the two side gates of the courtyard
    for s in (-1, 1):
        x0, x1 = sorted((s * (HX - 1.0), s * (HX + 1.2)))
        ms.append(B(x0, x1, FOUND, 13.8, CRT[1] - 3.8, CRT[1] + 3.8, STONE))
        ms.append(B(x0 - 0.2, x1 + 0.2, 13.8, 14.4, CRT[1] - 4.0, CRT[1] + 4.0, TRIM))
        ms.append(arched_win("x", s * (HX + 1.2), s, CRT[1], 0.0, 10.0, 4.4, STONE_D, n=6))
        ms.append(arched_win("x", s * (HX + 1.24), s, CRT[1], 0.0, 5.0, 2.4, DOOR, n=5))
    return ms


def fountain():
    """The rectangular marble fountain with its flat roof (Wikipedia: «a rectangular marble enclosure»)."""
    cx, cz = FOUNTAIN
    ms = [B(cx - 3.0, cx + 3.0, 0.0, 0.35, cz - 2.0, cz + 2.0, MARBLE),
          B(cx - 2.7, cx + 2.7, 0.35, 1.5, cz - 1.7, cz + 1.7, MARBLE),
          B(cx - 2.85, cx + 2.85, 3.3, 3.75, cz - 1.85, cz + 1.85, MARBLE),
          B(cx - 2.6, cx + 2.6, 3.75, 4.15, cz - 1.6, cz + 1.6, TRIM)]
    for x in (-2.6, -0.9, 0.9, 2.6):
        for z in (-1.6, 1.6):
            ms.append(B(cx + x - 0.15, cx + x + 0.15, 1.5, 3.3, cz + z - 0.15, cz + z + 0.15, MARBLE))
    for z in (-1.55, 1.55):
        for x in (-1.75, 0.0, 1.75):
            ms.append(arched_win("z", cz + z, 1 if z > 0 else -1, cx + x, 1.6, 3.1, 1.3, WIN, n=3))
    return ms


# ── The cemetery and the tombs ───────────────────────────────────────────────
def octagon(cx, cz, R):
    return [(cx + R * math.cos(math.pi / 8 + k * math.pi / 4), cz + R * math.sin(math.pi / 8 + k * math.pi / 4))
            for k in range(8)]


def tomb(cx, cz, R, wall_h, drum_h, dome_h, peristyle=None):
    ms = []
    P = octagon(cx, cz, R)
    ms.append(extrude(P, FOUND, wall_h, STONE, top=False))
    ms.append(extrude(octagon(cx, cz, R + 0.35), wall_h, wall_h + 0.5, TRIM, top_c=LEAD_D))
    for k in range(8):
        a = k * math.pi / 4 + math.pi / 4
        ap = R * math.cos(math.pi / 8)
        px, pz = cx + (ap + 0.05) * math.cos(a), cz + (ap + 0.05) * math.sin(a)
        tx, tz = -math.sin(a), math.cos(a)
        for y0, y1, w in ((1.6, 4.6, R * 0.34), (wall_h - 4.2, wall_h - 1.0, R * 0.3)):
            ms.append(oquad([(px - tx * w / 2, y0, pz - tz * w / 2), (px + tx * w / 2, y0, pz + tz * w / 2),
                             (px + tx * w / 2, y1, pz + tz * w / 2), (px - tx * w / 2, y1, pz - tz * w / 2)],
                            WIN, (math.cos(a), 0, math.sin(a))))
    rd = R * 0.86
    y0 = wall_h + 0.5
    ms.append(rev([(rd, y0), (rd, y0 + drum_h), (rd + 0.3, y0 + drum_h), (rd + 0.3, y0 + drum_h + 0.35),
                   (rd - 0.1, y0 + drum_h + 0.35)], STONE, cx, cz, seg=16))
    ms += ring_windows(cx, cz, rd, y0 + 0.4, y0 + drum_h - 0.3, 16, 0.6)
    yd = y0 + drum_h + 0.35
    ms.append(rev(dome_prof(rd - 0.05, yd, dome_h, 8), LEAD, cx, cz, seg=24))
    ms += finial(cx, yd + dome_h - 0.1, cz, 0.5)
    if peristyle:
        Rp, hp = peristyle
        for k in range(24):
            a = 2 * math.pi * (k + 0.5) / 24
            ms.append(cyl(0.28, 0.28, hp, TRIM, 6, caps=False).T(cx + Rp * math.cos(a), 0.3, cz + Rp * math.sin(a)))
        ms.append(rev([(Rp + 0.9, hp + 0.3), (Rp + 0.9, hp + 0.7), (R, hp + 2.4), (R, hp + 0.3), (Rp + 0.9, hp + 0.3)],
                      LEAD_D, cx, cz, seg=8, a0=math.pi / 8, a1=math.pi / 8 + 2 * math.pi))
        ms.append(extrude(octagon(cx, cz, Rp + 0.9), -1.0, 0.3, MARBLE, top_c=MARBLE))
    return ms


def cemetery():
    ms = []
    # the ground of the cemetery (grass) is part of the precinct sheet; walls on the three outer sides
    ms += tomb(TOMB_S[0], TOMB_S[1], 6.3, 11.0, 2.4, 5.2, peristyle=(8.2, 6.2))
    ms += tomb(TOMB_H[0], TOMB_H[1], 6.5, 9.0, 1.8, 4.4)
    # two small buildings (ways 110324623, 110324650)
    for x0, x1, z0, z1, h, dr in ((-28.5, -20.7, -61.0, -50.9, 6.0, 2.8), (-8.2, 3.3, -98.8, -89.0, 6.5, 3.6)):
        g = 0.0
        ms.append(B(x0, x1, FOUND, g + h, z0, z1, STONE))
        ms.append(B(x0 - 0.25, x1 + 0.25, g + h, g + h + 0.4, z0 - 0.25, z1 + 0.25, TRIM))
        ms += small_dome((x0 + x1) / 2, (z0 + z1) / 2, g + h + 0.4, dr, dr * 0.7, seg=14, fin=0.3, drum=0.6)
    # gravestones (upright slabs with turban tops) and cypresses
    k = 0; n = 0
    while n < 110 and k < 6000:
        k += 1
        x = rng.uniform(-33.5, 31.0); z = rng.uniform(-97.5, -32.0)
        if math.hypot(x - TOMB_S[0], z - TOMB_S[1]) < 11.0 or math.hypot(x - TOMB_H[0], z - TOMB_H[1]) < 8.5:
            continue
        if -30.0 < x < -19.0 and -63.0 < z < -48.0 or -10.0 < x < 5.5 and z < -87.0 or abs(x) < 2.0:
            continue
        if abs(x - CORE) < 3.5 and z > -34.5 or abs(x + CORE) < 3.5 and z > -34.5:
            continue
        a = rng.uniform(-0.25, 0.25)
        h = rng.uniform(0.9, 1.6)
        ms.append(box(0.5, h, 0.14, GRAVE).R(0, a, 0).T(x, -0.4, z))
        ms.append(cyl(0.22, 0.18, 0.3, GRAVE, 6).T(x, h - 0.4, z))
        n += 1
    for x, z in ((-30.0, -40.0), (-28.0, -88.0), (-10.0, -72.0), (12.0, -45.0), (20.0, -70.0), (27.0, -92.0),
                 (8.0, -80.0), (-31.0, -70.0), (26.0, -36.0), (-14.0, -38.0), (14.0, -94.0), (-5.0, -78.0)):
        ms += cypress(x, z, 0.0, rng.uniform(10.0, 14.0))
    return ms


# ── The precinct ─────────────────────────────────────────────────────────────
PATHS = [((0.0, CZ1), (0.0, 121.0), 3.0), ((-HX, CRT[1]), (-68.9, 57.0), 2.5), ((HX, CRT[1]), (71.0, 57.0), 2.5),
         ((-HX, 0.0), (-66.0, 0.0), 2.0), ((HX, 0.0), (69.0, 0.0), 2.0), ((-HX - 4, 32.0), (-HX - 4, -28.0), 2.5),
         ((HX + 4, 32.0), (HX + 4, -28.0), 2.5), ((-44.0, -30.0), (-44.0, 110.0), 2.0), ((46.0, -80.0), (46.0, 110.0), 2.0)]


def sheet_y(X, Z):
    """The terrace: the terrain, kept between −0.6 and +1.5 m, level (0) round the mosque."""
    X = np.asarray(X, float); Z = np.asarray(Z, float)
    Yg = np.clip(ground_y(X, Z), -0.6, 1.5)
    dx = np.maximum(np.abs(X) - HX, 0.0)
    dz = np.maximum(np.maximum(HZ0 - Z, Z - CZ1), 0.0)
    d = np.hypot(dx, dz)
    w = np.clip((d - 6.0) / 12.0, 0, 1)
    incem = inside(X.ravel(), Z.ravel(), CEM).reshape(X.shape)
    Y = Yg * w
    return np.where(incem, -0.05, Y)


def clip_rect(P, x0, x1, z0, z1):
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
            if abs(cxm) < WX - 1.0 and HZ0 + 1.0 < czm < CZ1 - 1.0:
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
            near = math.hypot(ddx, ddz) < 5.0 and czm > HZ0 - 1.0
            on_path = any(seg_dist(cxm, czm, a, b) < w_ for a, b, w_ in PATHS)
            incem = inside([cxm], [czm], CEM)[0]
            col = LAWN_C if incem and not near else (PAVE if (near or on_path) else LAWN)
            if incem and abs(cxm) < 2.5:
                col = PAVE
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


def precinct_wall(P, h=3.6, t=0.8, base=None):
    """The low stone wall with its grilled windows, on the terrace, and its coping."""
    ms = []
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
            ga, gb = float(sheet_y(np.array([ax]), np.array([az]))[0]), float(sheet_y(np.array([bx]), np.array([bz]))[0])
            ya = base if base is not None else min(ga, gy(ax, az)) - 2.0
            yb = base if base is not None else min(gb, gy(bx, bz)) - 2.0
            for s in (-1, 1):
                ox, oz = nx * s * t / 2, nz * s * t / 2
                ms.append(oquad([(ax + ox, ya, az + oz), (bx + ox, yb, bz + oz), (bx + ox, gb + h, bz + oz),
                                 (ax + ox, ga + h, az + oz)], STONE, (nx * s, 0, nz * s)))
                wa, wb = 0.3, 0.7
                pa = (ax + (bx - ax) * wa + ox * 1.06, az + (bz - az) * wa + oz * 1.06)
                pb = (ax + (bx - ax) * wb + ox * 1.06, az + (bz - az) * wb + oz * 1.06)
                gm = (ga + gb) / 2
                ms.append(oquad([(pa[0], gm + 1.2, pa[1]), (pb[0], gm + 1.2, pb[1]), (pb[0], gm + 3.0, pb[1]),
                                 (pa[0], gm + 3.0, pa[1])], WIN, (nx * s, 0, nz * s)))
            ms.append(oquad([(ax + nx * t / 2, ga + h, az + nz * t / 2), (bx + nx * t / 2, gb + h, bz + nz * t / 2),
                             (bx - nx * t / 2, gb + h, bz - nz * t / 2), (ax - nx * t / 2, ga + h, az - nz * t / 2)],
                            TRIM, (0, 1, 0)))
    return ms


def retaining_wall():
    """The high wall of the terrace on the Golden Horn side, from the terrace down to the street below."""
    ms = []
    for (x0, z0), (x1, z1) in zip(RETAIN[:-1], RETAIN[1:]):
        L = math.hypot(x1 - x0, z1 - z0)
        k = max(1, int(L / 6.0))
        for j in range(k):
            ax, az = x0 + (x1 - x0) * j / k, z0 + (z1 - z0) * j / k
            bx, bz = x0 + (x1 - x0) * (j + 1) / k, z0 + (z1 - z0) * (j + 1) / k
            ya = min(gy(ax - 6.0, az), 0.0) - 3.0
            yb = min(gy(bx - 6.0, bz), 0.0) - 3.0
            top_a = float(sheet_y(np.array([ax + 5.0]), np.array([az]))[0]) + 0.3
            top_b = float(sheet_y(np.array([bx + 5.0]), np.array([bz]))[0]) + 0.3
            for s, c in ((-1, STONE_D), (1, STONE_D)):
                ox = s * 0.9
                ms.append(oquad([(ax + ox, ya, az), (bx + ox, yb, bz), (bx + ox, top_b, bz), (ax + ox, top_a, az)],
                                c, (s, 0, 0)))
            ms.append(oquad([(ax - 0.9, top_a, az), (bx - 0.9, top_b, bz), (bx + 0.9, top_b, bz), (ax + 0.9, top_a, az)],
                            STONE, (0, 1, 0)))
        # buttresses every 12 m on the outer face
        for j in range(int(L / 12.0) + 1):
            t = j * 12.0 / L
            px, pz = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
            yb = min(gy(px - 6.0, pz), 0.0) - 3.0
            ms.append(B(px - 2.0, px - 0.8, yb, -1.5, pz - 0.9, pz + 0.9, STONE_D))
    # the terrace fill between the wall and the precinct wall (lawn strip)
    strip = [(-73.6, 124.0), (-67.7, 124.1), (-68.7, 95.2), (-69.1, 52.3), (-68.3, -36.8), (-69.0, -87.3), (-74.2, -87.2),
             (-73.9, -36.8), (-73.7, 15.5), (-73.9, 52.4), (-73.6, 81.7)]
    ms.append(cap(strip, 0.0, LAWN))
    # the low shops on the edge of the terrace (way 1335334425)
    ms.append(extrude(TERRACE_SHOPS, -6.0, 3.8, STONE, top_c=LEAD_D))
    for z in np.linspace(55.0, 79.0, 7):
        ms.append(arched_win("x", -73.9, -1, float(z), -3.4, 0.4, 1.8, DOOR, n=3))
    return ms


def gates():
    ms = []
    for gx, gz, gw, gh in GATES:
        best = None
        for P in (WALL_NW, WALL_NE, WALL_SW):
            for a, b in zip(P[:-1], P[1:]):
                d = float(seg_dist(gx, gz, a, b))
                if best is None or d < best[0]:
                    best = (d, a, b)
        _, a, b = best
        ang = math.atan2(b[0] - a[0], b[1] - a[1])
        y0 = float(sheet_y(np.array([gx]), np.array([gz]))[0])
        W = gw + 3.2
        m = [box(W, gh + 3.0, 3.0, STONE).T(0, -3.0, 0), box(W + 0.4, 0.6, 3.4, TRIM).T(0, gh - 0.4, 0)]
        p2, tr = triangulate([(-gw / 2, -0.01), (gw / 2, -0.01), (gw / 2, gh - 2.0 - gw / 2)]
                             + [(gw / 2 * math.cos(t), gh - 2.0 - gw / 2 + gw / 2 * math.sin(t)) for t in np.linspace(0, math.pi, 8)[1:-1]]
                             + [(-gw / 2, gh - 2.0 - gw / 2)])
        for s in (-1, 1):
            v = np.stack([p2[:, 0], p2[:, 1], np.full(len(p2), s * 1.53)], 1)
            m.append(Mesh(v, tr if s > 0 else tr[:, ::-1], STONE_D))
        if gw >= 6:
            m += small_dome(0.0, 0.0, gh + 0.2, 2.4, 1.9, seg=12, fin=0.3, drum=0.8)
        ms += [k.R(0, ang, 0).T(gx, y0, gz) for k in m]
    return ms


def trees():
    ms = []
    spots = []
    k = 0
    while len(spots) < 46 and k < 6000:
        k += 1
        x = rng.uniform(-66, 70); z = rng.uniform(-86, 121)
        if not inside([x], [z], PRECINCT)[0] or inside([x], [z], CEM)[0]:
            continue
        ddx = max(abs(x) - HX, 0.0); ddz = max(HZ0 - z, z - CZ1, 0.0)
        if math.hypot(ddx, ddz) < 11.0:
            continue
        if any(seg_dist(x, z, a, b) < w_ + 3.5 for a, b, w_ in PATHS):
            continue
        if any(math.hypot(x - px, z - pz) < 10.0 for px, pz in spots):
            continue
        spots.append((float(x), float(z)))
    for i, (x, z) in enumerate(spots):
        y = float(sheet_y(np.array([x]), np.array([z]))[0])
        if i % 6 == 3:
            ms += cypress(x, z, y, rng.uniform(10, 14))
        else:
            ms += plane_tree(x, z, y, rng.uniform(12, 18), rng.uniform(9, 14), 300 + i)
    return ms, len(spots)


# ── The külliye ──────────────────────────────────────────────────────────────
def ring_ccw(P):
    P = list(P)
    a = sum(P[i - 1][0] * P[i][1] - P[i][0] * P[i - 1][1] for i in range(len(P)))
    return P if a > 0 else P[::-1]


def walk(ring, step):
    """Points every `step` metres along a closed ring (corners included)."""
    P = list(ring)
    out = []
    for i in range(len(P)):
        (ax, az), (bx, bz) = P[i - 1], P[i]
        L = math.hypot(bx - ax, bz - az)
        k = max(1, int(round(L / step)))
        for j in range(k):
            t = j / k
            out.append((ax + (bx - ax) * t, az + (bz - az) * t))
    return out


def domed_block(name, outer, courts, h, r, big=()):
    ms = []
    gs = [gy(x, z) for x, z in outer]
    base = min(gs) - 3.0
    roof = float(np.mean(gs)) + h
    if name == "hamam":
        roof = float(np.mean(gs)) + 5.5
    ms.append(extrude(outer, base, roof, KSTONE, holes=courts, top=True, top_c=LEAD_D))
    ms.append(extrude(offset(outer, 0.3), roof - 0.1, roof + 0.35, TRIM, holes=[offset(c, -0.3) for c in courts],
                      top_c=LEAD_D))
    # windows: a row under the cornice on the outer walls
    P = ring_ccw(outer)
    for i in range(len(P)):
        (ax, az), (bx, bz) = P[i - 1], P[i]
        L = math.hypot(bx - ax, bz - az)
        if L < 4.0:
            continue
        nx, nz = (bz - az) / L, -(bx - ax) / L      # outward for a counter-clockwise ring (x right, z up)
        k = int(L / 4.0)
        for j in range(k):
            t = (j + 0.5) / k
            px, pz = ax + (bx - ax) * t + nx * 0.06, az + (bz - az) * t + nz * 0.06
            tx, tz = (bx - ax) / L, (bz - az) / L
            w = 1.1
            ms.append(oquad([(px - tx * w / 2, roof - 3.6, pz - tz * w / 2), (px + tx * w / 2, roof - 3.6, pz + tz * w / 2),
                             (px + tx * w / 2, roof - 1.4, pz + tz * w / 2), (px - tx * w / 2, roof - 1.4, pz - tz * w / 2)],
                            WIN, (nx, 0, nz)))
    # court floors and a portico round each court
    for c in courts:
        cg = min(float(np.mean([gy(x, z) for x, z in c])), roof - 3.5)
        ms.append(cap(c, cg, PAVE))
        Pc = ring_ccw(c)
        for i in range(len(Pc)):
            (ax, az), (bx, bz) = Pc[i - 1], Pc[i]
            L = math.hypot(bx - ax, bz - az)
            k = max(1, int(L / 3.2))
            for j in range(k + 1):
                t = j / k
                ms.append(cyl(0.22, 0.22, 3.6, TRIM, 6, caps=False).T(ax + (bx - ax) * t, cg, az + (bz - az) * t))
        ms.append(extrude(offset(c, 0.0), cg + 3.6, cg + 4.0, TRIM, holes=[], top=False))
    # the rows of small domes: one over every cell along the outer walls, the small portico domes round the
    # courts, and a grid over what is left of the roof
    sp = 2 * r + 0.9
    grown = [offset(c, r + 0.4) for c in courts]
    porch = [offset(c, 4.2) for c in courts]
    placed = []
    n = 0

    def put(x, z, y, rr, seg=8):
        nonlocal n
        placed.append((x, z, rr))
        n += 1
        return small_dome(x, z, y, rr, rr * 0.62, seg=seg, fin=0.0, drum=0.0, rings=4)

    def free(x, z, rr):
        return all(math.hypot(x - px, z - pz) > rr + pr + 0.5 for px, pz, pr in placed)
    # the larger domes first: classrooms, the kitchen, the hot room of the bath
    for bx, bz, R in big:
        placed.append((bx, bz, R + 0.3))
        ms += small_dome(bx, bz, roof + 0.35, R, R * 0.66, seg=16, fin=0.3, drum=1.3, drum_c=KSTONE)
    for x, z in walk(offset(outer, -(r + 0.6)), sp):
        if any(inside([x], [z], g)[0] for g in porch):
            continue
        if free(x, z, r):
            ms += put(x, z, roof + 0.35, r)
    for c in courts:
        cg = min(float(np.mean([gy(x, z) for x, z in c])), roof - 3.5)
        for x, z in walk(offset(c, 1.9), 3.8):
            if inside([x], [z], offset(outer, -1.2))[0] and free(x, z, 1.5):
                ms += put(x, z, cg + 4.0, 1.5)
    xs = [p_[0] for p_ in outer]; zs = [p_[1] for p_ in outer]
    shrunk = offset(outer, -(r + 0.6))
    for x in np.arange(min(xs) + r, max(xs) - r, sp):
        for z in np.arange(min(zs) + r, max(zs) - r, sp):
            if not inside([x], [z], shrunk)[0] or any(inside([x], [z], g)[0] for g in porch):
                continue
            if free(float(x), float(z), r):
                ms += put(float(x), float(z), roof + 0.35, r)
    return ms, n


def kulliye():
    ms = []
    tot = 0
    big = {"madrasa_1": [(99.5, 108.0, 4.2)], "madrasa_2": [(137.5, 15.0, 3.8)], "madrasa_4": [(-86.6, -5.0, 3.6)],
           "darussifa": [(95.2, 147.6, 3.4)], "imaret": [(81.0, 168.0, 4.0)], "tabhane": [(-15.6, 140.5, 3.4)],
           "hamam": [(-99.0, -106.0, 6.0)]}
    for name, outer, courts, h, r in KULLIYE:
        m, n = domed_block(name, outer, courts, h, r, big.get(name, ()))
        ms += m
        tot += n
    # the round kiosk (way 110017014)
    kx, kz, kr = KIOSK
    g = gy(kx, kz)
    ms.append(cyl(kr, kr, 6.0 + 2.5, STONE, 16, caps=False).T(kx, g - 2.5, kz))
    ms += ring_windows(kx, kz, kr, g + 1.5, g + 4.0, 8, 1.2)
    ms.append(rev([(kr + 0.4, g + 6.0), (kr + 0.4, g + 6.5), (kr - 0.1, g + 6.5)], TRIM, kx, kz, seg=16))
    ms += small_dome(kx, kz, g + 6.5, kr - 0.1, 2.8, seg=16, fin=0.3)
    return ms, tot


# ── Assembly ─────────────────────────────────────────────────────────────────
def build():
    tr, n_trees = trees()
    kul, n_dom = kulliye()
    print(n_trees, "trees,", n_dom, "külliye domes")
    return [("hall", merge(hall() + side_fronts())), ("domes", merge(domes())), ("minarets", merge(minarets())),
            ("courtyard", merge(courtyard() + fountain())), ("cemetery", merge(cemetery())),
            ("precinct", merge([ground_sheet()] + precinct_wall(WALL_SW) + precinct_wall(WALL_NW)
                               + precinct_wall(WALL_NE) + precinct_wall(WALL_SE) + gates() + retaining_wall()
                               + precinct_wall([(-34.9, -30.0), (-34.9, -98.9)], h=3.0)       # the cemetery walls
                               + precinct_wall([(32.5, -29.9), (32.5, -98.5)], h=3.0))),
            ("kulliye", merge(kul)), ("trees", merge(tr))]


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
        mj["footprint"] = [[round(float(x), 1), round(float(z), 1)] for x, z in offset(LANDUSE, 1.5)]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
