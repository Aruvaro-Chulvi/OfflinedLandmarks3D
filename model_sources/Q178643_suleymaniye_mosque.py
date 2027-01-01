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
import archkit as A  # noqa: E402
import ottoground as O_G  # noqa: E402
import ottokit as O  # noqa: E402
import townkit as K  # noqa: E402
from archkit import add, at, bx, deck, op, save  # noqa: E402
from meshkit import offset  # noqa: E402
from ottoground import ccw  # noqa: E402

QID = "Q178643"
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


# (as in Q80541 / Q12506) ────────────────────────────────────


def inside(px, pz, P):
    P = np.asarray(P, float); px = np.atleast_1d(px).astype(float); pz = np.atleast_1d(pz).astype(float)
    ins = np.zeros(len(px), bool)
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        m = (zi > pz) != (zj > pz)
        xc = (xj - xi) * (pz - zi) / np.where(zj - zi == 0, 1e-12, zj - zi) + xi
        ins ^= m & (px < xc)
    return ins


AISLE = [(-22.5, 4.4), (-11.4, 3.2), (0.0, 5.3), (11.4, 3.2), (22.5, 4.4)]     # (z, radius) of the side-aisle domes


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


STONE, TRIM, SHADE, LEAD, LEAD_D = O.STONE, O.TRIM, O.SHADE, O.LEAD, O.LEAD_D
C3 = O.C3
W = O.WALL
RQ = np.random.default_rng(1557)
H_WALL, H_ROOF, C_WALL = 21.0, 21.5, 11.0
HF = 34.2                                 # the front of the hall behind the portico
ZC = CRT[1]
GRASS, PAVING = C3(0.235, 0.33, 0.135), C3(0.65, 0.63, 0.585)
CLAD = C3(0.40, 0.425, 0.455)             # the lead that covers the drums


def plinth(L, y=0.0, w=0.0, h=0.9):
    """The footing of a wall with its moulding."""
    bx("piedra", -L / 2 - 0.25, L / 2 + 0.25, y - 0.4, y + h, w, w + 0.25, STONE * 0.92, "ZY")


def blind_arch(u, wd, y0, top, wins, d=0.45):
    """A great relieving arch of the side walls filled with lattice windows [(du, width, sill, head)]. Returns its opening."""
    o = op(u, wd, y0, top, wd * 0.56)
    A.recess(W, o, d, STONE * 0.9, STONE * 0.94, 0, pane=True, n=7)
    A.band("piedra", o, 0.3, TRIM, 0.07, n=7)
    for du, ww, s, h in wins:
        O.window(u + du, s, h, ww, hole=False, w0=-d, fw=0.08)
    return o


def pier(u, out, hw=1.75, steps=((0.0, 0.0),)):
    """A great buttress pier against a side wall, stepping back towards the top under little lead slopes."""
    y0, w1 = FOUND, out
    for yt, back in steps:
        bx(W, u - hw, u + hw, y0, yt, 0, w1, STONE * 1.01, "xXZ")
        A.cornice("piedra", u - hw - 0.02, u + hw + 0.02, yt - 0.35, 0.35, 0.22, TRIM, w1, ends=True)
        w2 = back
        add("lead", [(u - hw - 0.15, yt, w1 + 0.15), (u + hw + 0.15, yt, w1 + 0.15), (u + hw + 0.15, yt + 0.7, w2), (u - hw - 0.15, yt + 0.7, w2)], LEAD, (0, 1, 0.3))
        for s in (-1, 1):
            add("lead", [(u + s * (hw + 0.15), yt, w1 + 0.15), (u + s * (hw + 0.15), yt, w2), (u + s * (hw + 0.15), yt + 0.7, w2)], LEAD_D, (s, 0, 0))
        y0, w1 = yt, w2


def gate(WD, out, top, arch, dh, big):
    O.portal(WD, 0.42, top, out, arch, (WD * 0.27, dh * 0.86), niche=1.6)
    for s in (-1, 1):
        add(W, [(s * WD / 2, FOUND, out), (s * WD / 2, FOUND, -1.0), (s * WD / 2, top, -1.0), (s * WD / 2, top, out)], STONE, (s, 0, 0))
        n = op(s * WD * 0.40, WD * 0.075, 2.0, 5.2, WD * 0.03)
        A.flat("piedra", A.shape(n, 0, 3), SHADE, out + 0.03); A.band("piedra", n, 0.1, TRIM, out + 0.06, n=3)
    add("lead", [(-WD / 2 - 0.4, top, out + 0.4), (WD / 2 + 0.4, top, out + 0.4), (WD / 2 + 0.4, top, -1.0), (-WD / 2 - 0.4, top, -1.0)], LEAD_D, (0, 1, 0)); add(W, [(-WD / 2, C_WALL - 0.4, -1.0), (WD / 2, C_WALL - 0.4, -1.0), (WD / 2, top, -1.0), (-WD / 2, top, -1.0)], STONE, (0, 0, -1))
    O.crest(WD, top, out + 0.2, 0.95 if big else 0.8, 0.85)
    for i in range(4):
        h = 0.42 - 0.17 * i
        bx("marmol", -WD * 0.42 - 0.4 * i, WD * 0.42 + 0.4 * i, h - 0.6, h, out - 1.7 if i == 0 else out + 0.4 * i, out + 0.45 + 0.4 * i, O.MARBLE * (0.9 + 0.03 * (i % 2)), "xXZY")


# ── The prayer hall ──────────────────────────────────────────────────────────
def hall():
    L = HF - HZ0
    zc = (HF + HZ0) / 2
    for s in (-1, 1):                                           # the side walls; u = −s·(z − zc)
        with at(90 * s, s * WX, zc):
            u = lambda z: -s * (z - zc)                         # noqa: E731, B023
            al = [blind_arch(u(0), 10.4, 12.3, 18.6, ((0, 2.1, 12.9, 17.6), (-2.9, 1.8, 12.9, 16.2), (2.9, 1.8, 12.9, 16.2)))]
            for z in (-10.2, 10.2):
                al.append(blind_arch(u(z), 6.6, 12.3, 16.9, ((-1.35, 1.5, 12.9, 15.5), (1.35, 1.5, 12.9, 15.5))))
            for z in (-24.4, 24.6):                             # the deep arches over the corner porches
                al.append(blind_arch(u(z), 10.0, 12.6, 19.9, ((0, 2.5, 13.9, 18.7), (-3.1, 1.7, 14.4, 17.4), (3.1, 1.7, 14.4, 17.4)), 1.4))
            A.wall(W, -L / 2, L / 2, FOUND, H_WALL, STONE, 0, al, 7)
            for z in (-12.7, -11.1, -9.1, -7.5, 7.5, 9.1, 11.1, 12.7):       # the little niches under the cornice
                O.window(u(z), 18.3, 19.6, 0.62, hole=False, bars=False, frame=0.14)
            A.cornice("piedra", -L / 2 - 0.4, L / 2 + 0.4, H_ROOF - 0.6, 0.6, 0.45, TRIM, 0, ends=True)
            for z0, z1 in ((-29.8, -20.0), (-14.0, 14.0), (20.0, 29.5)):
                with at(0, (u(z0) + u(z1)) / 2, 0.2):
                    O.pierced(z1 - z0, H_ROOF, 1.0)
            for z in (-17.0, 17.0):                             # the buttress towers with their square lanterns
                hw, o = 2.7, HX - WX + 0.6
                bx(W, u(z) - hw, u(z) + hw, FOUND, 23.0, -3.0, o, STONE * 1.01, "xXZz"); A.cornice("piedra", u(z) - hw, u(z) + hw, 22.5, 0.5, 0.35, TRIM, o, ends=True)
                add("lead", [(u(z) - hw - 0.3, 23.0, o + 0.3), (u(z) + hw + 0.3, 23.0, o + 0.3), (u(z) + hw + 0.3, 23.0, -3.2), (u(z) - hw - 0.3, 23.0, -3.2)], LEAD_D, (0, 1, 0))
                with at(0, u(z), o - 2.5):
                    for a in range(4):
                        with at(90 * a, 0, 0):
                            A.rect(W, -2.1, 2.1, 23.0, 25.9, STONE, 2.1); A.rect("glass", -0.45, 0.45, 23.9, 25.2, O.GLASS, 2.14); A.band("piedra", op(0, 0.9, 23.9, 25.2, 0), 0.14, TRIM, 2.17); A.cornice("piedra", -2.1, 2.1, 25.6, 0.45, 0.3, TRIM, 2.1, ends=True)
                            add("lead", [(-2.4, 26.05, 2.4), (2.4, 26.05, 2.4), (0, 26.5, 0)], LEAD_D, (0, 1, 0))
                    O.dome(0, 0, 26.1, 1.95, 1.7, 16, 4, 0.4, ribs=8)
                O.window(u(z), 19.6, 20.9, 0.8, hole=False, w0=o, bars=False)
    with at(180, 0, HZ0):                                       # the qibla wall between its six great buttresses
        al = []
        for u in (-22.6, -19.2, -12.6, -9.0, 9.0, 12.6, 19.2, 22.6):
            al += [O.low_window(u, 2.3, 5.6, 1.8), O.window(u, 8.6, 12.6, 1.7), O.window(u, 14.6, 18.6, 1.6)]
        al += [O.window(0, 13.9, 18.9, 2.1), O.window(-3.1, 14.4, 17.9, 1.5), O.window(3.1, 14.4, 17.9, 1.5)]
        A.wall(W, -WX, WX, FOUND, H_WALL, STONE, 0, al, 4)
        for u, hw, o in ((-28.0, 1.7, 3.8), (-16.0, 1.9, 4.2), (-6.0, 1.3, 3.2), (6.0, 1.3, 3.2), (16.0, 1.9, 4.2), (28.0, 1.7, 3.8)):
            pier(u, o, hw, steps=((11.5, o * 0.72), (17.5, o * 0.45), (H_WALL + (2.2 if hw > 1.8 else 0.4), 0.0)))
        bx(W, -3.6, 3.6, FOUND, 12.4, 0, 1.4, STONE, "xXZ"); bx("lead", -3.8, 3.8, 12.4, 12.65, 0, 1.6, LEAD, "xXZY")
        for u in (-2.0, 0, 2.0):
            O.window(u, 7.2, 10.8, 1.1, hole=False, w0=1.4)
        A.cornice("piedra", -WX - 0.4, WX + 0.4, H_ROOF - 0.6, 0.6, 0.45, TRIM, 0, ends=True)
        for u in (-22.0, 0, 22.0):
            with at(0, u, 0.2):
                O.pierced(8.0, H_ROOF, 1.0)
    with at(0, 0, HF):                                          # the front over the portico, with the raised middle
        A.rect(W, -WX, WX, 11.0, H_WALL - 2.6, STONE); A.cornice("piedra", -WX - 0.3, WX + 0.3, H_WALL - 3.1, 0.5, 0.4, TRIM, 0, ends=True)
        bx(W, -9.4, 9.4, H_WALL - 2.6, 26.2, -6.5, -0.6, STONE, "xXZz"); A.cornice("piedra", -9.4, 9.4, 25.7, 0.55, 0.4, TRIM, -0.6, ends=True); bx("lead", -9.7, 9.7, 26.25, 26.45, -6.6, -0.3, LEAD, "xXzZY")
        for s in (-1, 1):
            bx("piedra", s * 9.0 - 0.45, s * 9.0 + 0.45, H_WALL - 2.6, 25.7, -0.6, -0.3, TRIM * 0.97, "xXZ")
            for u in (1.35, 4.2):
                A.disc("piedra", s * u, 24.0, 0.62, TRIM, -0.55, 12); A.disc("glass", s * u, 24.0, 0.42, O.GLASS, -0.52, 10)
        for u in (-24.0, -18.5, -12.6, 12.6, 18.5, 24.0):
            O.window(u, 14.9, 17.4, 1.5, hole=False)
    deck("lead", [(-WX - 0.3, HZ1 - 3), (WX + 0.3, HZ1 - 3), (WX + 0.3, HF + 0.3), (-WX - 0.3, HF + 0.3)], H_WALL - 2.6, LEAD_D)
    with at(0, 0, HZ1 - 0.2):
        A.rect(W, -WX, WX, H_WALL - 2.6, H_WALL, STONE); A.cornice("piedra", -WX - 0.4, WX + 0.4, H_ROOF - 0.6, 0.6, 0.4, TRIM, 0, ends=True)
    deck("lead", [(-WX - 0.4, HZ0 - 0.4), (WX + 0.4, HZ0 - 0.4), (WX + 0.4, HZ1 + 0.2), (-WX - 0.4, HZ1 + 0.2)], H_ROOF, LEAD_D)


def side_fronts():
    """The galleries between the towers (an arcade, and a colonnade above under deep eaves) and the porches of the corners."""
    d = HX - WX
    for s in (-1, 1):
        z0, z1, n = -14.2, 14.2, 9
        L = z1 - z0
        with at(90 * s, s * HX, 0):
            bx(W, -L / 2, L / 2, FOUND, 1.5, -d, 0.35, STONE * 0.95, "xXZY")
            for i in range(12):                                 # the taps along the foot
                u = -L / 2 + L * (i + 0.5) / 12
                A.flat("piedra", A.shape(op(u, 1.1, 0.15, 1.3, 0.5), 0, 3), SHADE, 0.38); A.rect("bronce", u - 0.06, u + 0.06, 0.55, 0.68, C3(0.45, 0.36, 0.2), 0.42)
            bx("piedra", -L / 2, L / 2, -0.5, 0.28, 0.35, 1.5, STONE, "xXZY")
            O.arcade(L, n, 1.5, 4.2, 5.75, 6.6, 0.5, r=0.25, vs=9, cor=0.14, c=O.MARBLE * 0.93)
            bx("piedra", -L / 2, L / 2, 6.6, 6.9, -d, 0.14, TRIM, "xXZYy"); O.pierced(L, 6.9, 0.95, 0.0, 1.6)
            m = 18                                              # the slighter colonnade of the upper floor
            g = L / m
            us = [-L / 2 + g * (i + 0.5) for i in range(m)]
            ops = [op(u, g - 0.5, 9.0, 9.75, g * 0.45) for u in us]
            A.wall("piedra", -L / 2, L / 2, 9.0, 10.7, O.MARBLE * 0.93, 0, ops, 3)
            for i, u in enumerate(us + [L / 2 + g / 2]):
                O.pillar(max(min(u - g / 2, L / 2 - 0.25), -L / 2 + 0.25), -0.2, 6.9, 9.0, 0.16)
            add("lead", [(-L / 2 - 0.3, 10.7, 2.0), (L / 2 + 0.3, 10.7, 2.0), (L / 2 + 0.3, 12.1, -d), (-L / 2 - 0.3, 12.1, -d)], LEAD, (0, 1, 0.3)); add("madera", [(-L / 2 - 0.3, 10.66, 2.0), (L / 2 + 0.3, 10.66, 2.0), (L / 2 + 0.3, 10.72, -d), (-L / 2 - 0.3, 10.72, -d)], O.WOOD * 1.7, (0, -1, 0))
            bx("lead", -L / 2 - 0.3, L / 2 + 0.3, 10.56, 10.74, 1.92, 2.02, LEAD_D, "xXZy")
            for i in range(n):
                u = -L / 2 + L * (i + 0.5) / n
                for y0, y1, w in ((1.5, 4.0, 1.5), (7.2, 9.3, 1.1)):
                    A.rect("glass", u - w / 2, u + w / 2, y0, y1, O.GLASS, -d + 0.05); A.band("piedra", op(u, w, y0, y1, 0), 0.17, TRIM, -d + 0.09)
        for zm in (-24.4, 24.6):                                # a porch: three arches (the middle one higher), three domes
            with at(90 * s, s * (HX + 0.2), zm):
                hw = 4.95
                bx("piedra", -hw, hw, FOUND, 0.95, -d, 0.2, STONE, "xXZY")
                ops = [op(-3.3, 2.7, 5.7, 7.6, 1.6), op(0, 3.1, 5.7, 8.7, 2.3), op(3.3, 2.7, 5.7, 7.6, 1.6)]
                A.wall("piedra", -hw, hw, 5.7, 10.4, STONE * 1.03, 0, ops, 6); A.cornice("piedra", -hw, hw, 9.95, 0.45, 0.3, TRIM, 0, ends=True)
                for o in ops:
                    O.voussoirs(o, 0.38, 0.04, 9)
                for u in (-hw + 0.3, -1.78, 1.78, hw - 0.3):
                    O.pillar(u, -0.35, 0.95, 5.7, 0.27 if abs(u) > 2 else 0.31)
                add("piedra", [(-hw, 9.0, 0), (hw, 9.0, 0), (hw, 9.0, -d), (-hw, 9.0, -d)], SHADE, (0, -1, 0))
                deck("lead", [(-hw, -d), (hw, -d), (hw, 0.25), (-hw, 0.25)], 10.4, LEAD_D)
                for u, r in ((-3.35, 1.35), (0, 1.75), (3.35, 1.35)):
                    A.prism("piedra", r + 0.12, r + 0.12, 10.4, 10.75, TRIM, 8, u, -d / 2 + 0.1); O.dome(u, -d / 2 + 0.1, 10.75, r, r * 0.85, 14, 4, 0.25, ribs=7)
                A.rect("madera", -1.1, 1.1, 0.95, 4.9, O.WOOD, -d + 0.12); A.band("marmol", op(0, 2.2, 0.95, 4.9, 0), 0.32, O.MARBLE, -d + 0.16)
                A.rect("piedra", -1.1, 1.1, 5.4, 6.2, C3(0.06, 0.13, 0.11), -d + 0.12); A.band("gilt", op(0, 2.2, 5.4, 6.2, 0), 0.07, O.GOLD, -d + 0.15)
                for u in (-3.3, 3.3):
                    A.rect("glass", u - 0.75, u + 0.75, 1.6, 4.1, O.GLASS, -d + 0.08); A.band("piedra", op(u, 1.5, 1.6, 4.1, 0), 0.18, TRIM, -d + 0.12)
                for i in range(6):
                    h = 0.95 - 0.16 * i
                    bx("marmol", -2.6 - 0.3 * i, 2.6 + 0.3 * i, h - 0.9, h, 0.2 + 0.36 * i - 0.3, 0.55 + 0.36 * i, O.MARBLE * (0.92 if i % 2 else 0.88), "xXZY")


# ── The cascade of domes ─────────────────────────────────────────────────────
def domes():
    S, R = CORE, 13.0
    for s in (-1, 1):
        for z, r in AISLE:
            h = H_ROOF + (2.5 if r > 4 else 1.5)
            x = s * 22.4
            if r > 4:
                O.drum(x, z, H_ROOF, h, r + 0.35, 12, 1.0, H_ROOF + 0.5, h - 0.65, cor=0.25, bars=False)
            else:
                A.prism(W, r + 0.25, r + 0.25, H_ROOF, h, STONE, 8, x, z, caps=""); A.prism("piedra", r + 0.45, r + 0.45, h - 0.25, h, TRIM, 8, x, z)
            O.dome(x, z, h, r, r * 0.74, 28 if r > 4 else 20, 5, 0.55 if r > 4 else 0.42, ribs=14 if r > 4 else 10)
    for z, a in ((-S, 180), (S, 0)):                            # the two half domes, their exedrae and the lead skirts
        O.half_dome(0, z, 27.6, R, a, 13, 1.45, 28.9, 31.6, 32.4, 4.5, 40, 16, 0.5, ((-56, 5.2, H_ROOF, 5, 24.0, 26.0, 26.9, 2.7), (56, 5.2, H_ROOF, 5, 24.0, 26.0, 26.9, 2.7)), c=CLAD, mat="lead", bw=0.5)
        T = np.radians(np.linspace(a - 90, a + 90, 15))
        for t0, t1 in zip(T, T[1:]):
            n = (math.sin((t0 + t1) / 2), 0, math.cos((t0 + t1) / 2))
            p = lambda r, y, t: (r * math.sin(t), y, z + r * math.cos(t))                                       # noqa: E731, B023
            add(W, [p(R + 1.1, H_ROOF, t0), p(R + 1.1, H_ROOF, t1), p(R + 1.1, 26.9, t1), p(R + 1.1, 26.9, t0)], STONE, n); add("lead", [p(R + 1.25, 26.9, t0), p(R + 1.25, 26.9, t1), p(R - 0.1, 28.2, t1), p(R - 0.1, 28.2, t0)], LEAD * RQ.uniform(0.9, 1.0), (n[0], 1, n[2]))
    for k in range(4):                                          # the square under the dome: its great arches step up to the drum
        with at(90 * k, 0, 0):
            side = k % 2 == 1
            al, F = [], S + (1.2 if side else 0.0)
            if side:                                            # the tympana of the sides, full of windows
                o = op(0, 25.0, H_ROOF, 35.2, 13.0)
                A.recess(W, o, 0.9, STONE * 0.92, STONE * 0.97, F, pane=True, n=12); A.band("piedra", o, 0.8, TRIM * 0.96, F + 0.05, n=12)
                for u, y0, y1 in [(u, 24.3, 27.8) for u in (-9.3, -6.2, -3.1, 0, 3.1, 6.2, 9.3)] + [(u, 29.2, 32.2) for u in (-4.5, -1.5, 1.5, 4.5)]:
                    O.window(u, y0, y1, 1.7, hole=False, w0=F - 0.9)
                al = [o]
            A.wall(W, -S, S, H_ROOF, 33.0 if not side else 35.9, STONE, F, al, 12)
            for s in (-1, 1):
                for u0, u1, h in ((0, 5.8, 38.0), (5.8, 8.3, 37.0), (8.3, 10.6, 35.8), (10.6, 12.8, 34.4)):
                    a, b = sorted((s * u0, s * u1))
                    bx(W, a, b, 32.4 if not side else max(h - 2.2, 33.0), h, S - 3.5, F + 0.25, STONE * 1.02, "xXZ"); bx("lead", a - (0.1 if a else 0), b + (0.1 if b else 0), h, h + 0.3, S - 3.5, F + 0.45, LEAD, "xXZY")
    deck("lead", [(1.4 - S, -S), (S - 1.4, -S), (S - 1.4, S), (1.4 - S, S)], 33.0, LEAD_D)
    for sx in (-1, 1):
        for sz in (-1, 1):
            O.turret(sx * 17.2, sz * 17.2, H_ROOF, 36.9, 4.0, 3.9, 0.7, ribs=16, mids=(29.5,), win=False)
            with at(math.degrees(math.atan2(sx, sz)), 0, 0):    # the props of the drum, clad in lead
                for da in (-17, 17):
                    with at(da, 0, 0):
                        for w0, w1, h in ((16.8, 18.9, 39.2), (14.6, 16.8, 42.4)):
                            bx("lead", -0.95, 0.95, 32.5, h, w0, w1, CLAD, "xXZ"); add("lead", [(-1.05, h, w1 + 0.1), (1.05, h, w1 + 0.1), (1.05, h + 0.7, w0), (-1.05, h + 0.7, w0)], LEAD, (0, 1, 0.3))
                            for s in (-1, 1):
                                add("lead", [(s * 0.95, h, w1), (s * 0.95, h, w0), (s * 0.95, h + 0.65, w0)], CLAD, (s, 0, 0))
            O.turret(sx * 27.2, sz * 27.4, H_ROOF, 24.0, 1.5, 1.5, 0.35, win=False, ribs=8)
    Rd = 14.8
    O.drum(0, 0, 33.0, 43.6, Rd, 32, 1.45, 39.5, 42.7, butt=0.85, by=42.7, cor=0.5, c=CLAD, mat="lead", bw=0.6)
    O.dome(0, 0, 43.6, Rd - 0.25, 9.3, 64, 10, 0, ribs=32, lip=0.45)
    A.lat("lead", [(1.5, 52.6), (1.1, 53.05), (0.5, 53.3)], LEAD_D, 12); A.lat("gilt", [(1.1, 53.0), (0.95, 53.7), (0.35, 54.5), (0.12, 54.9)], O.GOLD, 10)
    O.alem(0, 54.8, 0, 1.15)


def minarets():
    for x, z in HALL_MIN:
        O.minaret(x, z, FOUND, 3.0, 14.0, (41.0, 48.5, 56.0), 63.8, 73.6, 2.3, 0.8, foot=3.4)
        bx(W, x - 3.05, x + 3.05, FOUND, 1.2, z - 3.05, z + 3.05, STONE * 0.94, "xXzZY")
    for x, z in COURT_MIN:
        O.minaret(x, z, FOUND, 2.6, 11.5, (38.0, 45.5), 50.5, 58.5, 1.95, 0.7, foot=2.8)
        bx(W, x - 2.65, x + 2.65, FOUND, 1.0, z - 2.65, z + 2.65, STONE * 0.94, "xXzZY")


# ── The courtyard ────────────────────────────────────────────────────────────
def courtyard():
    LX, LZ = 2 * IX, IZ1 - IZ0
    y0 = 0.42
    cols = [O.MARBLE, C3(0.56, 0.42, 0.37), O.MARBLE * 0.96, C3(0.57, 0.545, 0.53)]
    for a, x, z, L, n, back in ((0, 0, IZ0, LX, 7, IZ0 - HF), (180, 0, IZ1, LX, 7, CZ1 - IZ1 - 2.6), (90, -IX, ZC, LZ, 5, HX - IX - 2.0), (-90, IX, ZC, LZ, 5, HX - IX - 2.0)):
        ys, ap, top = (6.9, 10.3, 12.3) if a == 0 else (5.5, 8.6, 10.2)
        g = L / n
        with at(a, x, z):
            O.arcade(L, n, y0, ys, ap, top, 0.9, r=0.4, cols=cols, ends=(True, False), vs=15)
            bx("marmol", -L / 2, L / 2, -0.4, y0, -1.1, 0.0, O.MARBLE * 0.93, "ZY"); bx("marmol", -L / 2, L / 2, -0.4, 0.21, -0.1, 0.45, O.MARBLE * 0.93, "ZY")
            for i in range(n + 2):
                u = -L / 2 + g * (i - 0.5)
                for du in (-1.5, 1.5):
                    if abs(u + du) > L / 2 + back - 1.0 or (a in (0, 180) and abs(u) < 1) or (a in (90, -90) and abs(u) < 1):
                        continue
                    for s0, s1 in ((1.0, 3.7), (6.0, 7.9)):
                        if a and s0 > 2:
                            s0, s1 = 5.3, 7.1
                        o = op(u + du, 1.35, s0, s1, 0)
                        A.rect("glass", o[0] - 0.67, o[0] + 0.67, s0, s1, O.GLASS, -back + 0.05); A.band("piedra", o, 0.17, TRIM, -back + 0.09)
                        if s0 < 2:
                            A.rect("piedra", o[0] - 0.75, o[0] + 0.75, 4.15, 4.75, C3(0.13, 0.22, 0.36), -back + 0.06)          # the tile panels over the windows
            A.rect(W, -L / 2 - back, L / 2 + back, -0.3, top - 0.5, SHADE * 1.12, -back)
            add("plaster", [(-L / 2 - back, top - 0.6, -0.9), (L / 2 + back, top - 0.6, -0.9), (L / 2 + back, top - 0.6, -back), (-L / 2 - back, top - 0.6, -back)], C3(0.60, 0.57, 0.52), (0, -1, 0))
            if a == 0:
                hw = 3.3
                bx("piedra", -hw, hw, top - 0.05, 14.0, -0.9, 0.2, O.MARBLE * 0.96, "xXzZY")
                A.rect("piedra", -2.9, 2.9, 12.35, 13.6, C3(0.055, 0.11, 0.085), 0.24); A.band("gilt", op(0, 5.8, 12.35, 13.6, 0), 0.09, O.GOLD, 0.27); A.cornice("piedra", -hw, hw, 13.75, 0.35, 0.2, TRIM, 0.2, ends=True)
                for i in range(15):
                    u = -2.6 + 5.2 * i / 14
                    A.bar("gilt", (u - 0.1, 12.5 + 0.1 * (i % 3)), (u + 0.09, 13.2 + 0.12 * (i % 2)), 0.07, O.GOLD, 0.27); A.bar("gilt", (u - 0.16, 12.65 + 0.25 * (i % 2)), (u + 0.2, 12.72 + 0.25 * (i % 2)), 0.06, O.GOLD, 0.275)
                with at(0, 0, -back):
                    O.portal(6.0, 0.42, 11.6, 1.0, 10.0, (2.3, 4.3), O.MARBLE * 0.9)
    inner = [(-IX, IZ0), (IX, IZ0), (IX, IZ1), (-IX, IZ1)]
    deck("losas", inner, 0.0, O.MARBLE * 0.88)
    e, f = HX - 1.5, 1.0
    for P in ([(-e, HF), (e, HF), (e, IZ0 - f), (-e, IZ0 - f)], [(-e, IZ1 + f), (e, IZ1 + f), (e, CZ1 - 2), (-e, CZ1 - 2)], [(-e, IZ0 - f), (-IX - f, IZ0 - f), (-IX - f, IZ1 + f), (-e, IZ1 + f)], [(IX + f, IZ0 - f), (e, IZ0 - f), (e, IZ1 + f), (IX + f, IZ1 + f)]):
        deck("losas", P, y0, O.MARBLE * 0.8)
    deck("lead", [(-HX, IZ0), (HX, IZ0), (HX, CZ1), (-HX, CZ1)], C_WALL - 0.45, LEAD_D, holes=[[(-IX + 0.02, IZ0 + 0.02), (IX - 0.02, IZ0 + 0.02), (IX - 0.02, IZ1 + 0.02), (-IX + 0.02, IZ1 + 0.02)]])
    deck("lead", [(-HX, HF), (HX, HF), (HX, IZ0 + 0.1), (-HX, IZ0 + 0.1)], 12.35, LEAD_D)
    for s in (-1, 1):
        with at(0, s * (HX + IX) / 2, IZ0 + 0.1):
            A.rect(W, -(HX - IX) / 2, (HX - IX) / 2, C_WALL - 0.5, 12.35, STONE)
    gx, gz = LX / 7, LZ / 5
    X = [-27.0] + [gx * (i - 3) for i in range(7)] + [27.0]

    def one(x, z, h, r, H, k=8):
        A.prism(W, r + 0.22, r + 0.22, h - 0.7 if k == 8 else h - 1.9, h, STONE, k, x, z, caps=""); A.prism("piedra", r + 0.36, r + 0.36, h - 0.24, h, TRIM, k, x, z); O.dome(x, z, h, r, H, 14, 4, 0.42, ribs=7)
    for x in X:
        mid = abs(x) < 1
        one(x, 37.9, 12.9 if not mid else 14.5, 2.85 if not mid else 3.1, 2.25 if not mid else 2.5, 8 if not mid else 12)
        if not mid:
            one(x, 77.3, C_WALL + 0.1, 2.85, 2.25)
    for s in (-1, 1):
        for i in range(5):
            one(s * 27.0, IZ0 + gz * (i + 0.5), C_WALL + 0.1, 2.8, 2.2)


def outer_court():
    """The outside of the court: plain walls with two rows of windows, the pierced parapet, and the three gates."""
    for s in (-1, 1):
        z0, z1 = HF - 0.5, CZ1
        L, zm = z1 - z0, (z0 + z1) / 2
        with at(90 * s, s * HX, zm):
            ug = -s * (ZC - zm)
            al = []
            for z in (39.0, 43.4, 47.8, 65.2, 69.6, 74.0):
                u = -s * (z - zm)
                al.append(O.window(u, 6.3, 9.0, 1.4)); al.append(O.low_window(u, 1.6, 4.0, 1.4))
            A.wall(W, -L / 2, L / 2, FOUND, C_WALL, STONE, 0, al, 4); plinth(L)
            A.cornice("piedra", -L / 2, L / 2, C_WALL - 0.45, 0.45, 0.35, TRIM); O.pierced(L, C_WALL, 1.0, 0.05)
        with at(90 * s, s * HX, ZC):
            gate(7.6, 1.2, 13.4, 10.2, 4.8, False)
    L = 2 * HX
    with at(0, 0, CZ1):
        al = []
        for k in (-1, 1):
            for d in (11.8, 16.4, 21.0, 25.6):
                al.append(O.window(k * d, 6.3, 9.0, 1.4)); al.append(O.low_window(k * d, 1.6, 4.0, 1.4))
        A.wall(W, -L / 2, L / 2, FOUND, C_WALL, STONE, 0, al, 4); plinth(L)
        A.cornice("piedra", -L / 2, L / 2, C_WALL - 0.45, 0.45, 0.35, TRIM); O.pierced(L, C_WALL, 1.0, 0.05)
        for s in (-1, 1):                                       # the lodges of the great gate: three floors of windows
            u0, u1 = sorted((s * 4.4, s * 8.6))
            al = [o for y0, y1 in ((1.4, 3.6), (5.6, 7.9), (10.2, 12.4)) for o in (O.window(s * 6.5 - 0.95, y0, y1, 1.1, bars=False, w0=2.0), O.window(s * 6.5 + 0.95, y0, y1, 1.1, bars=False, w0=2.0))]
            A.wall(W, u0, u1, FOUND, 15.4, STONE, 2.0, al, 3); A.cornice("piedra", u0, u1, 15.0, 0.45, 0.35, TRIM, 2.0, ends=True)
            for y in (4.6, 9.1):
                bx("piedra", u0, u1, y, y + 0.25, 2.0, 2.12, TRIM, "ZYy")
            add(W, [(s * 8.6, FOUND, 2.0), (s * 8.6, FOUND, -4.4), (s * 8.6, 15.4, -4.4), (s * 8.6, 15.4, 2.0)], STONE, (s, 0, 0)); add(W, [(u0, C_WALL - 0.5, -4.4), (u1, C_WALL - 0.5, -4.4), (u1, 15.4, -4.4), (u0, 15.4, -4.4)], STONE, (0, 0, -1))
            add("lead", [(u0 - 0.3, 15.45, 2.3), (u1 + 0.3, 15.45, 2.3), (u1 + 0.3, 15.45, -4.6), (u0 - 0.3, 15.45, -4.6)], LEAD_D, (0, 1, 0))
            with at(0, s * 6.5, 2.05):
                O.pierced(4.2, 15.45, 0.9)
        gate(8.8, 2.7, 17.4, 13.6, 5.6, True)
        add(W, [(-4.4, C_WALL - 0.5, -4.4), (4.4, C_WALL - 0.5, -4.4), (4.4, 15.4, -4.4), (-4.4, 15.4, -4.4)], STONE, (0, 0, -1)); add("lead", [(-4.4, 15.4, -1.0), (4.4, 15.4, -1.0), (4.4, 15.4, -4.6), (-4.4, 15.4, -4.6)], LEAD_D, (0, 1, 0))


def fountain():
    """The marble box of the court with its grilles of gilt bronze and its cresting."""
    x, z = FOUNTAIN
    bx("marmol", x - 3.3, x + 3.3, -0.3, 0.25, z - 2.3, z + 2.3, O.MARBLE * 0.9, "xXzZY")
    for a, L, w in ((0, 5.4, 1.7), (180, 5.4, 1.7), (90, 3.4, 2.7), (-90, 3.4, 2.7)):
        with at(a, x, z):
            n = 3 if L > 4 else 2
            g = L / n
            al = [op(-L / 2 + g * (i + 0.5), g - 0.5, 1.35, 3.0, 0.55) for i in range(n)]
            A.wall("marmol", -L / 2, L / 2, 0.25, 3.6, O.MARBLE, w, al, 4); A.cornice("marmol", -L / 2, L / 2, 3.5, 0.4, 0.25, O.MARBLE, w, ends=True); O.crest(L, 3.9, w + 0.15, 0.4, 0.42, 0.1)
            for o in al:
                A.recess("marmol", o, 0.25, O.MARBLE * 0.85, O.GLASS, w, pane=True, pmat="glass"); A.band("marmol", o, 0.1, O.TRIM, w + 0.04)
                for k in range(1, 6):
                    v = o[0] - o[1] / 2 + o[1] * k / 6
                    A.rect("gilt", v - 0.02, v + 0.02, 1.35, 2.75, O.GOLD * 0.7, w - 0.15)
                A.rect("piedra", o[0] - o[1] / 2, o[0] + o[1] / 2, 0.55, 1.1, O.MARBLE * 0.93, w + 0.03)
    deck("lead", [(x - 2.6, z - 1.6), (x + 2.6, z - 1.6), (x + 2.6, z + 1.6), (x - 2.6, z + 1.6)], 3.92, LEAD_D)


# ── The cemetery and the tombs ───────────────────────────────────────────────
def tomb(x, z, R, wall, dr, H, per):
    ap = R * O.cos(22.5)
    for k in range(8):
        with O.facet(x, z, 45 * k, ap):
            h = R * O.sin(22.5)
            door = k == 4 and per or k == 2 and not per
            al = [O.window(-h * 0.48, wall - 4.6, wall - 1.5, h * 0.5, bars=False), O.window(h * 0.48, wall - 4.6, wall - 1.5, h * 0.5, bars=False)]
            if door:
                al = [al[0], al[1]]
                A.rect("madera", -0.9, 0.9, 0.3, 3.4, O.WOOD, 0.04); A.band("marmol", op(0, 1.8, 0.3, 3.4, 0.5), 0.28, O.MARBLE, 0.08)
            else:
                al += [O.low_window(-h * 0.48, 1.3, 3.6, h * 0.52), O.low_window(h * 0.48, 1.3, 3.6, h * 0.52)]
            A.wall(W, -h, h, -2.0, wall, STONE * 1.05, 0, al, 3); A.cornice("piedra", -h, h, wall - 0.5, 0.5, 0.4, TRIM, 0, ends=True); O.crest(2 * h, wall, 0.25, 0.55, 0.6, 0.12)
    A.prism("lead", R + 0.1, R * 0.8, wall, wall + 0.7, LEAD_D, 8, x, z)
    O.drum(x, z, wall + 0.5, wall + 0.5 + dr, R * 0.85, 16, 0.7, wall + 1.0, wall + dr - 0.35, cor=0.25, bars=False); O.dome(x, z, wall + 0.5 + dr, R * 0.83, H, 32, 7, 0.8, ribs=16)
    if per:                                                     # the colonnade that goes round the tomb of Süleyman
        Rp = R + 2.5
        A.prism("marmol", Rp + 1.3, Rp + 1.3, -1.0, 0.1, O.MARBLE * 0.9, 8, x, z); A.prism("marmol", Rp + 0.9, Rp + 0.9, 0.1, 0.3, O.MARBLE, 8, x, z)
        for k in range(8):
            with O.facet(x, z, 45 * k, Rp * O.cos(22.5)):
                h = Rp * O.sin(22.5)
                O.arcade(2 * h, 3, 0.3, 3.6, 4.55, 5.2, 0.4, r=0.2, ends=(True, False), vs=7, cor=0.1)
                e = 1.0
                q = (h + e * O.sin(22.5) / O.cos(22.5), h - (Rp - R) * O.sin(22.5))
                add("lead", [(-q[0], 5.15, e), (q[0], 5.15, e), (q[1], 6.3, -(Rp - R) * O.cos(22.5)), (-q[1], 6.3, -(Rp - R) * O.cos(22.5))], LEAD * (0.95 + 0.03 * (k % 3)), (0, 1, 0.3)); add("madera", [(-q[0], 5.12, e), (q[0], 5.12, e), (q[1], 5.12, -(Rp - R) * O.cos(22.5)), (-q[1], 5.12, -(Rp - R) * O.cos(22.5))], O.WOOD * 1.8, (0, -1, 0))


def cemetery():
    tomb(*TOMB_S, 6.3, 10.6, 2.6, 5.0, True)
    tomb(*TOMB_H, 6.5, 8.8, 1.9, 4.5, False)
    for x0, x1, z0, z1, h, r in ((-28.5, -20.7, -61.0, -50.9, 5.6, 3.2), (-8.2, 3.3, -98.8, -89.0, 6.2, 4.0)):
        for a, L, w in ((0, x1 - x0, (z1 - z0) / 2), (180, x1 - x0, (z1 - z0) / 2), (90, z1 - z0, (x1 - x0) / 2), (-90, z1 - z0, (x1 - x0) / 2)):
            with at(a, (x0 + x1) / 2, (z0 + z1) / 2):
                al = [O.low_window(u, 1.4, 3.6, 1.2, w0=w) for u in (-L / 4, L / 4)]
                A.wall(W, -L / 2, L / 2, -2.5, h, STONE, w, al, 3); A.cornice("piedra", -L / 2, L / 2, h - 0.4, 0.4, 0.3, TRIM, w, ends=True)
        deck("lead", [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], h, LEAD_D)
        A.prism(W, r + 0.2, r + 0.2, h, h + 1.0, STONE, 12, (x0 + x1) / 2, (z0 + z1) / 2, caps=""); O.dome((x0 + x1) / 2, (z0 + z1) / 2, h + 1.0, r, r * 0.75, 22, 5, 0.5, ribs=11)
    q = np.random.default_rng(66)
    n = k = 0
    while n < 85 and k < 6000:                                 # the gravestones: slabs with turbans or flowers on top, two to a grave
        k += 1
        x, z = q.uniform(-33.0, 30.5), q.uniform(-97.0, -36.5)
        if math.hypot(x - TOMB_S[0], z - TOMB_S[1]) < 12.0 or math.hypot(x - TOMB_H[0], z - TOMB_H[1]) < 9 or abs(x) < 2.6 or (-30.5 < x < -18.5 and -63.5 < z < -48) or (-10.5 < x < 6 and z < -86):
            continue
        h, c = q.uniform(0.9, 1.7), O.MARBLE * q.uniform(0.85, 1.02)
        with at(90 + q.uniform(-14, 14), x, z):
            bx("marmol", -0.24, 0.24, -0.3, h, -0.07, 0.07, c, "xXzZY")
            if q.random() < 0.55:
                A.lat("marmol", [(0.1, h), (0.24, h + 0.12), (0.22, h + 0.32), (0.0, h + 0.45)], c, 6)
            bx("marmol", -0.4, 0.4, -0.3, 0.22, -1.9, -0.12, c * 0.95, "xXzY")
        n += 1
    for i, (x, z) in enumerate(((-30.0, -40.0), (-28.0, -88.0), (-10.0, -72.0), (12.0, -45.0), (20.0, -70.0), (27.0, -92.0), (8.0, -80.0), (-31.0, -70.0), (26.0, -38.0), (-14.0, -40.0), (14.0, -94.0), (-5.0, -79.0), (17.0, -56.0), (-26.0, -46.0))):
        O.cypress(x, z, 0.0, q.uniform(11, 17), 800 + i)


# ── The precinct ─────────────────────────────────────────────────────────────
def low(x, z):
    """The street below the terrace on the side of the Golden Horn."""
    return min(float(gy(x - 7.0, z)), 0.0)


def precinct():
    skip = lambda xa, xb, za, zb: xa > -WX + 1 and xb < WX - 1 and za > HZ0 + 1 and zb < CZ1 - 1          # noqa: E731
    GR.lay("cesped", PRECINCT, 0.0, GRASS, 3, 0.16, skip)
    m = 5.0
    for P in ([(-HX - m, CZ1 - 1), (HX + m, CZ1 - 1), (HX + m, CZ1 + m + 1), (-HX - m, CZ1 + m + 1)], [(-HX - m, HZ0 - 0.5), (-WX + 1, HZ0 - 0.5), (-WX + 1, CZ1 - 1), (-HX - m, CZ1 - 1)], [(WX - 1, HZ0 - 0.5), (HX + m, HZ0 - 0.5), (HX + m, CZ1 - 1), (WX - 1, CZ1 - 1)]):
        GR.lay("losas", P, 0.08, PAVING, 5, 0.1)
    for k, (a, b, w) in enumerate(PATHS):
        if abs(a[0]) in (36.4,):
            continue
        GR.path("losas", [a, b], 2 * w, 0.11 + 0.015 * k, PAVING * (0.97 + 0.01 * (k % 4)), seed=6 + k)
    GR.path("losas", [(0, -31.5), (0, -46)], 3.6, 0.1, PAVING); GR.path("losas", [(0, -69), (0, -88.5)], 3.0, 0.1, PAVING)
    g = [(gx, gz, gw / 2 + 1.5) for gx, gz, gw, gh in GATES] + [(3.3, -98.8, 1.6)]
    for P in (WALL_SW, WALL_NW, WALL_SE, WALL_NE):
        O_G.grilled_wall(P, GR.y, STONE, TRIM, g, h=3.5, sill=1.1, head=2.8, bay=5.0)
    for P in ([(-34.9, -32.0), (-34.9, -98.0)], [(32.5, -32.0), (32.5, -97.6)]):
        O_G.grilled_wall(P, lambda x, z: 0.0, STONE, TRIM, [(P[0][0], -38.0, 2.2)], h=3.3, sill=1.1, head=2.6, bay=5.0)
    for x in (-34.9, 32.5):
        archway(x, -38.0, 90, 2.6, 4.6)
    for (gx, gz, gw, gh), a in zip(GATES, (2.4, 90, -90)):
        archway(gx, gz, a, gw, gh, dome=gw >= 6, d=1.5)
    for (x0, z0), (x1, z1) in zip(RETAIN, RETAIN[1:]):          # the high wall over the street, with its buttresses
        L = math.hypot(x1 - x0, z1 - z0)
        k = max(1, int(L / 6.0))
        for j in range(k):
            a, b = (np.array((x0 + (x1 - x0) * t / k, z0 + (z1 - z0) * t / k)) for t in (j, j + 1))
            ya, yb = low(*a) - 3.0, low(*b) - 3.0
            for s, top in ((-1, 0.95), (1, 0.95)):
                add(W, [(a[0] + s * 0.8, ya if s < 0 else -1.5, a[1]), (b[0] + s * 0.8, yb if s < 0 else -1.5, b[1]), (b[0] + s * 0.8, top, b[1]), (a[0] + s * 0.8, top, a[1])], STONE * 0.88, (s, 0, 0))
            add("piedra", [(a[0] - 0.95, 0.95, a[1]), (b[0] - 0.95, 0.95, b[1]), (b[0] + 0.95, 0.95, b[1]), (a[0] + 0.95, 0.95, a[1])], TRIM, (0, 1, 0)); add("piedra", [(a[0] - 0.95, 0.65, a[1]), (b[0] - 0.95, 0.65, b[1]), (b[0] - 0.95, 0.95, b[1]), (a[0] - 0.95, 0.95, a[1])], TRIM, (-1, 0, 0))
        for j in range(int(L / 9.0) + 1):
            t = min(1.0, j * 9.0 / L)
            x, z = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
            y = low(x, z) - 3
            if y < -6:
                bx(W, x - 2.2, x - 0.7, y, -2.2, z - 0.85, z + 0.85, STONE * 0.9, "xzZ"); add("lead", [(x - 2.3, -2.2, z - 0.95), (x - 2.3, -2.2, z + 0.95), (x - 0.75, -1.0, z + 0.95), (x - 0.75, -1.0, z - 0.95)], LEAD_D, (-0.3, 1, 0))
    deck("cesped", ccw([(-73.0, 124.0), (-67.7, 124.1), (-68.7, 95.2), (-69.1, 52.3), (-68.3, -36.8), (-69.0, -87.3), (-73.4, -87.2), (-73.1, -36.8), (-72.9, 15.5), (-73.1, 52.4), (-72.8, 81.7)]), 0.0, GRASS)
    for a, b, L in A.sides(ccw(TERRACE_SHOPS)):
        with A.side(a, b):
            A.rect(W, -L / 2, L / 2, -7.0, 3.8, STONE); A.cornice("piedra", -L / 2, L / 2, 3.5, 0.35, 0.3, TRIM, ends=True)
            if L > 10 and a[0] < -71:
                for i in range(7):
                    u = -L / 2 + L * (i + 0.5) / 7
                    o = op(u, 2.4, -3.6, 0.4, 1.3)
                    A.flat("madera", A.shape(o, 0, 4), O.WOOD * 1.5, 0.04); A.band("piedra", o, 0.25, TRIM, 0.08)
                    O.window(u, 1.5, 3.0, 0.9, hole=False, bars=False)
    deck("lead", ccw(TERRACE_SHOPS), 3.85, LEAD_D)


def archway(x, z, a, gw, gh, dome=False, d=0.75):
    """A gate of the precinct: a wall with its two-coloured arch, its inscription and a row of leaf merlons."""
    y = GR.y(x, z)
    hw = gw / 2 + (1.6 if d > 1 else 0.9)
    o = op(0, gw * 0.66, 0.0, gh * 0.68, gw * 0.36)
    Q = [tuple(p) for p in A.curve(o[1], o[3], o[4], 0, 6)]
    Q = [(math.copysign(o[1] / 2, Q[0][0]), 0.0)] + Q + [(math.copysign(o[1] / 2, Q[-1][0]), 0.0)]
    for t in (0, 180):
        with at(a, x, z, y), at(t, 0, 0):
            A.wall(W, -hw, hw, -3.0, gh, STONE, d, [o], 6); O.voussoirs(o, 0.42, d + 0.05, 11); A.cornice("piedra", -hw, hw, gh - 0.45, 0.45, 0.3, TRIM, d, ends=True); O.crest(2 * hw, gh, d - 0.05, 0.6, 0.65, 0.15)
            A.rect("piedra", -gw * 0.3, gw * 0.3, gh * 0.76, gh * 0.87, C3(0.06, 0.14, 0.11), d + 0.03); A.band("gilt", op(0, gw * 0.6, gh * 0.76, gh * 0.87, 0), 0.06, O.GOLD, d + 0.06)
            for (ua, ya), (ub, yb) in zip(Q, Q[1:]):
                add("piedra", [(ua, ya, d), (ub, yb, d), (ub, yb, 0), (ua, ya, 0)], STONE * 0.82, (-(ua + ub), -0.3 if min(ya, yb) > 1 else 0, 0))
    with at(a, x, z, y):
        for s in (-1, 1):
            add(W, [(s * hw, -3, d), (s * hw, -3, -d), (s * hw, gh, -d), (s * hw, gh, d)], STONE, (s, 0, 0))
        add("lead", [(-hw, gh, d), (hw, gh, d), (hw, gh, -d), (-hw, gh, -d)], LEAD_D, (0, 1, 0))
    if dome:
        A.prism(W, 1.7, 1.7, y + gh, y + gh + 0.9, STONE, 12, x, z, caps=""); O.dome(x, z, y + gh + 0.9, 1.65, 1.4, 18, 4, 0.35, ribs=9)


def trees():
    q = np.random.default_rng(1550)
    spots, n = [], 0
    while len(spots) < 42 and n < 6000:
        n += 1
        x, z = q.uniform(-66, 70), q.uniform(-86, 121)
        d = math.hypot(max(abs(x) - HX, 0), max(HZ0 - z, z - CZ1, 0))
        if not K.in_poly(x, z, PRECINCT) or K.in_poly(x, z, CEM) or d < 11 or any(O_G.seg_dist(x, z, a, b) < w + 3.2 for a, b, w in PATHS) or any(math.hypot(x - a, z - b) < 9 for a, b in spots) or any(O_G.seg_dist(x, z, a, b) < 4 for P in (WALL_SW, WALL_NW, WALL_NE, WALL_SE) for a, b in zip(P, P[1:])):
            continue
        spots.append((x, z))
    for i, (x, z) in enumerate(spots):
        if i % 6 == 3:
            O.cypress(x, z, GR.y(x, z), q.uniform(11, 16), 900 + i)
        else:
            O.plane_tree(x, z, GR.y(x, z), q.uniform(11, 17), q.uniform(4.0, 6.0), 700 + i, C3(0.22, 0.33, 0.14) if i % 3 else C3(0.27, 0.36, 0.145), n=5, seg=6)
    for _ in range(16):
        x, z = q.uniform(-19, 19), q.uniform(43, 70)
        if abs(x) > 4.5 or abs(z - 57) > 4:
            O.visitor(x, 0.02, z, q)
    for a, b, w in PATHS:
        for _ in range(2):
            t = q.uniform(0.1, 0.9)
            x, z = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            if abs(x) > HX + 4 or z > CZ1 + 4:
                O.visitor(x + q.uniform(-1, 1), GR.y(x, z) + 0.15, z + q.uniform(-1, 1), q)


# ── The külliye ──────────────────────────────────────────────────────────────
def walk(ring, step):
    out = []
    for i in range(len(ring)):
        (ax, az), (bx_, bz) = ring[i - 1], ring[i]
        k = max(1, int(round(math.hypot(bx_ - ax, bz - az) / step)))
        out += [(ax + (bx_ - ax) * j / k, az + (bz - az) * j / k) for j in range(k)]
    return out


def small(x, z, y, r, seed):
    """A little lead dome over a cell, on its kerb."""
    c = LEAD * np.random.default_rng(seed).uniform(0.9, 1.06)
    n = 7 if r < 1.5 else 9
    P = [(r + 0.06, y), (r * 0.82, y + r * 0.42), (0.0, y + r * 0.74)]
    for k in range(n):
        a, b = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        for (r0, y0), (r1, y1) in zip(P, P[1:]):
            q = [(x + r0 * math.sin(a), y0, z + r0 * math.cos(a)), (x + r0 * math.sin(b), y0, z + r0 * math.cos(b)), (x + r1 * math.sin(b), y1, z + r1 * math.cos(b)), (x + r1 * math.sin(a), y1, z + r1 * math.cos(a))]
            add("lead", q if r1 else q[:3], c, (math.sin((a + b) / 2), 0.5, math.cos((a + b) / 2)))


def domed_block(name, outer, courts, h, r, big=()):
    outer, courts = ccw(outer), [ccw(c) for c in courts]
    gs = [float(gy(x, z)) for x, z in outer]
    base, roof = min(gs) - 3.0, float(np.mean(gs)) + (5.5 if name == "hamam" else h)
    C = (STONE * 0.5 + C3(0.66, 0.61, 0.53) * 0.5) * RQ.uniform(0.96, 1.03)
    for a, b, L in A.sides(outer):
        with A.side(a, b):
            A.rect(W, -L / 2, L / 2, base, roof, C); A.cornice("piedra", -L / 2, L / 2, roof - 0.35, 0.4, 0.3, TRIM * 0.95, ends=True)
            if L < 4:
                continue
            k = int(L / 4.9)
            gm = min(float(gy(*a)), float(gy(*b)))
            for j in range(k):
                u = -L / 2 + L * (j + 0.5) / k
                o = op(u, 0.95, roof - 3.3, roof - 1.5, 0.55)
                A.flat("piedra", A.shape(o, 0.17, 2), TRIM * 0.96, 0.03); A.flat("glass", A.shape(o, 0, 2), O.GLASS * 1.2, 0.06)
                if roof - 5.4 > gm + 1.2 and j % 2 == 0:
                    A.rect("piedra", u - 0.66, u + 0.66, roof - 6.46, roof - 4.54, TRIM * 0.96, 0.03); A.rect("glass", u - 0.5, u + 0.5, roof - 6.3, roof - 4.7, O.GLASS, 0.06)
    deck("lead", offset(outer, 0.3), roof + 0.05, LEAD_D, holes=[offset(c, 2.9) for c in courts])
    grown = [offset(c, 4.4) for c in courts]
    placed = [(x, z, R + 0.3) for x, z, R in big]
    free = lambda x, z, q: all(math.hypot(x - a, z - b) > q + p + 0.45 for a, b, p in placed)                  # noqa: E731
    for c in courts:                                            # the court: its portico on columns under smaller domes
        cg = min(float(np.mean([gy(x, z) for x, z in c])), roof - 4.3)
        deck("losas", offset(c, 3.0), cg, PAVING)
        for a, b, L in A.sides(c[::-1]):
            a, b = (a, b) if True else (b, a)
        for (ax, az), (bx_, bz) in zip(c, c[1:] + c[:1]):
            L = math.hypot(bx_ - ax, bz - az)
            ang = math.degrees(math.atan2(-(bz - az), (bx_ - ax)))
            n = max(2, int(round(L / 3.6)))
            mx, mz = (ax + bx_) / 2, (az + bz) / 2
            cx, cz = np.mean(c, 0)
            for t in (ang, ang + 180):                          # facing the middle of the court
                if math.sin(math.radians(t)) * (cx - mx) + math.cos(math.radians(t)) * (cz - mz) > 0:
                    with at(t, mx, mz, cg):
                        g = L / n
                        ops = [op(-L / 2 + g * (i + 0.5), g - 0.6, 2.5, 3.4, (g - 0.6) * 0.45) for i in range(n)]
                        A.wall("piedra", -L / 2, L / 2, 2.5, 4.1, STONE, 0, ops, 3)
                        for i in range(n):
                            bx("piedra", -L / 2 + g * i - 0.19, -L / 2 + g * i + 0.19, 0, 2.5, -0.38, 0, O.MARBLE * 0.95, "xXzZ")
                        A.rect(W, -L / 2 - 2.9, L / 2 + 2.9, 0, roof - cg, SHADE * 1.1, -2.9)
                        for i in range(n):
                            u = -L / 2 + g * (i + 0.5)
                            A.rect("madera" if i % 2 else "glass", u - 0.5, u + 0.5, 0.0 if i % 2 else 0.9, 2.2, O.WOOD if i % 2 else O.GLASS, -2.85)
                        add("lead", [(-L / 2 - 0.3, 4.1, 0.25), (L / 2 + 0.3, 4.1, 0.25), (L / 2 + 2.9, 4.1, -2.9), (-L / 2 - 2.9, 4.1, -2.9)], LEAD_D, (0, 1, 0))
        for i, (x, z) in enumerate(walk(offset(c, 1.45), 3.6)):
            if free(x, z, 1.2):
                placed.append((x, z, 1.2)); small(x, z, cg + 4.1, 1.25, i)
    for x, z, R in big:
        A.prism(W, R + 0.25, R + 0.25, roof, roof + 1.6, C, 12, x, z, caps=""); A.prism("piedra", R + 0.4, R + 0.4, roof + 1.35, roof + 1.6, TRIM, 12, x, z); O.dome(x, z, roof + 1.6, R, R * 0.7, 24, 5, 0.45, ribs=12)
        for k in range(6):
            with O.facet(x, z, 60 * k + 15, (R + 0.25) * 0.99):
                A.rect("glass", -0.3, 0.3, roof + 0.4, roof + 1.15, O.GLASS, 0.05)
    shrunk = offset(outer, -(r + 0.5))
    sp = 2 * r + 0.8
    xs, zs = [p[0] for p in outer], [p[1] for p in outer]
    cand = walk(shrunk, sp) + [(x, z) for x in np.arange(min(xs) + r, max(xs) - r, sp) for z in np.arange(min(zs) + r, max(zs) - r, sp)]
    for i, (x, z) in enumerate(cand):
        if (i < len(walk(shrunk, sp)) or K.in_poly(x, z, shrunk)) and not any(K.in_poly(x, z, g) for g in grown) and free(x, z, r):
            placed.append((x, z, r)); small(x, z, roof + 0.05, r, i + 7)
            if i % 2 == 0 and name.startswith(("madrasa", "tab")):           # the chimneys of the cells
                px, pz = x + r * 0.95, z + r * 0.95
                if K.in_poly(px, pz, outer) and not any(K.in_poly(px, pz, g) for g in grown):
                    bx("piedra", px - 0.3, px + 0.3, roof, roof + 2.3, pz - 0.3, pz + 0.3, STONE * 0.95, "xXzZ"); A.prism("lead", 0.44, 0.02, roof + 2.3, roof + 3.0, LEAD_D, 4, px, pz)


def kulliye():
    big = {"madrasa_1": [(99.5, 108.0, 4.2)], "madrasa_2": [(137.5, 15.0, 3.8)], "madrasa_4": [(-86.6, -5.0, 3.6)], "darussifa": [(95.2, 147.6, 3.4)], "imaret": [(81.0, 168.0, 4.0)], "tabhane": [(-15.6, 140.5, 3.4)], "hamam": [(-99.0, -106.0, 6.0)]}
    for name, outer, courts, h, r in KULLIYE:
        domed_block(name, outer, courts, h, r, big.get(name, ()))
    x, z, r = KIOSK
    g = float(gy(x, z))
    O.drum(x, z, g - 2.5, g + 6.3, r, 12, 1.0, g + 1.6, g + 4.3, cor=0.35); O.dome(x, z, g + 6.3, r - 0.15, 2.9, 24, 6, 0.5, ribs=12)


GR = None


def main():
    global GR
    GR = O_G.Ground(sheet_y, (-76.0, 79.0, -101.0, 129.0), 7.0)
    hall(); side_fronts(); domes(); minarets(); courtyard(); outer_court(); fountain(); cemetery(); precinct(); trees(); kulliye()
    save(QID, None, vary=0.07, freq=0.10, plain=("gilt", "glass", "tela"), join={"tela": "madera", "hierro": "madera", "marmol": "piedra", "bronce": "piedra", "ladrillo": "piedra", "plaster": "piedra"})


if __name__ == "__main__":
    main()
