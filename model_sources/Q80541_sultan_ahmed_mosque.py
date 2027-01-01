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
import archkit as A  # noqa: E402
import ottoground as O_G  # noqa: E402
import ottokit as O  # noqa: E402
import townkit as K  # noqa: E402
from archkit import add, at, bx, deck, op, save  # noqa: E402
from ottoground import ccw  # noqa: E402

QID = "Q80541"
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


STONE, TRIM, SHADE, LEAD, LEAD_D = O.STONE, O.TRIM, O.SHADE, O.LEAD, O.LEAD_D
C3 = O.C3
W = O.WALL
RQ = np.random.default_rng(1609)
H_WALL, H_ROOF, C_WALL = 18.0, 18.5, 11.2
BRICK, GRASS, PAVING = C3(0.55, 0.33, 0.25), C3(0.235, 0.33, 0.135), C3(0.62, 0.605, 0.565)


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


# ── The prayer hall ──────────────────────────────────────────────────────────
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


def hall():
    L = HZ1 - HZ0
    zc = (HZ1 + HZ0) / 2
    for s in (-1, 1):                                           # the side walls; u = −s·(z − zc)
        with at(90 * s, s * BX, zc):
            u = lambda z: -s * (z - zc)                         # noqa: E731, B023
            top = 11.7
            al = [blind_arch(u(0.6), 9.4, top + 0.2, 17.2, ((0, 1.9, 12.4, 16.6), (-2.6, 1.6, 12.4, 15.2), (2.6, 1.6, 12.4, 15.2)))]
            for z in (-8.6, 9.8):
                al.append(blind_arch(u(z), 5.4, top + 0.2, 15.9, ((-1.05, 1.2, 12.3, 14.5), (1.05, 1.2, 12.3, 14.5))))
            for z in (-21.2, 21.6):
                al.append(blind_arch(u(z), 7.2, top + 0.2, 16.9, ((0, 1.6, 12.4, 16.2), (-2.1, 1.2, 12.4, 14.9), (2.1, 1.2, 12.4, 14.9))))
            A.wall(W, -L / 2, L / 2, FOUND, H_WALL, STONE, 0, al, 7)
            for z in (-15.0, 15.8):
                pier(u(z), HX - BX + 0.5, steps=((13.0, 2.6), (H_WALL + 1.2, 0.0)))
            plinth(L)
            A.cornice("piedra", -L / 2 - 0.4, L / 2 + 0.4, H_ROOF - 0.6, 0.6, 0.45, TRIM, 0, ends=True)
            for z0, z1 in ((-12.9, 13.7),):
                with at(0, (u(z0) + u(z1)) / 2, 0.15):
                    O.pierced(abs(z1 - z0), H_ROOF, 1.1)
    with at(180, 0, HZ0):                                       # the qibla wall: three rows of windows between buttresses
        us = [-23.4, -19.2, -10.6, -7.0, 7.0, 10.6, 19.2, 23.4]
        al = []
        for u in us:
            al += [O.low_window(u, 1.8, 4.9, 1.9), O.window(u, 7.8, 11.6, 1.8), O.window(u, 13.2, 16.6, 1.6)]
        al += [O.window(0, 12.9, 16.8, 2.0), O.window(-3.3, 13.2, 16.4, 1.5), O.window(3.3, 13.2, 16.4, 1.5)]
        A.wall(W, -BX, BX, FOUND, H_WALL, STONE, 0, al, 4)
        plinth(2 * BX)
        for u in (-15.0, 15.0):
            pier(u, 2.0, steps=((12.6, 1.3), (H_WALL + 1.2, 0.0)))
        for u in (-26.9, 26.9):
            pier(u, 1.2, 1.1, steps=((14.0, 0.0),))
        bx(W, -4.8, 4.8, FOUND, 12.0, 0, 1.3, STONE, "xXZ"); A.cornice("piedra", -4.8, 4.8, 11.6, 0.4, 0.25, TRIM, 1.3, ends=True)          # the back of the mihrab
        bx("lead", -5.0, 5.0, 12.0, 12.2, 0, 1.6, LEAD, "xXZY")
        for u in (-2.6, 0, 2.6):
            O.window(u, 6.6, 10.4, 1.3, hole=False, w0=1.3)
        A.cornice("piedra", -BX - 0.4, BX + 0.4, H_ROOF - 0.6, 0.6, 0.45, TRIM, 0, ends=True)
        with at(0, 0, 0.15):
            O.pierced(26.0, H_ROOF, 1.1)
    with at(0, 0, HZ1):                                         # the wall over the portico of the court
        al = [op(u, 2.4, 3.2 + 9.9, 3.2 + 12.3, 1.2) for u in (-22.4, -14.2, 14.2, 22.4)]
        for o in al:
            A.recess("piedra", o, 0.3, STONE * 0.8, O.GRILLE, 0, pane=True, pmat="piedra", n=5); A.band("piedra", o, 0.22, TRIM, 0.05, n=5)
            for k in range(3):                                  # the pierced star
                a = k * 60
                A.bar("glass", (o[0] - 0.8 * O.cos(a), 14.3 - 0.8 * O.sin(a)), (o[0] + 0.8 * O.cos(a), 14.3 + 0.8 * O.sin(a)), 0.16, O.GLASS, -0.26)
        A.wall(W, -BX, BX, C_WALL - 1.0, H_WALL, STONE, 0, al, 5)
        A.cornice("piedra", -BX - 0.4, BX + 0.4, H_ROOF - 0.6, 0.6, 0.45, TRIM, 0, ends=True)
        for u in (-15.8, 15.8):
            bx(W, u - 1.7, u + 1.7, 11.0, H_WALL + 1.0, 0, 0.9, STONE, "xXZ"); bx("lead", u - 1.85, u + 1.85, H_WALL + 1.0, H_WALL + 1.25, -0.6, 1.05, LEAD, "xXZzY")
    P = [(-BX - 0.4, HZ0 - 0.4), (BX + 0.4, HZ0 - 0.4), (BX + 0.4, HZ1 + 0.4), (-BX - 0.4, HZ1 + 0.4)]
    deck("lead", P, H_ROOF, LEAD_D)


def galleries():
    """The two storeys of arcades along the sides, under a lead lean-to, between the buttress piers."""
    d = HX - BX
    for s in (-1, 1):
        for z0, z1, n in ((-25.8, -16.8, 3), (-13.2, 14.0, 9), (17.6, 22.7, 2)):
            L, zm = z1 - z0, (z0 + z1) / 2
            with at(90 * s, s * HX, zm):
                bx("piedra", -L / 2, L / 2, FOUND, 0.55, -d, 0.3, STONE * 0.92, "xXZY")
                O.arcade(L, n, 0.55, 3.0, 4.35, 5.2, 0.5, r=0.27, vs=7, cor=0.14, c=O.MARBLE * 0.92)
                O.arcade(L, n, 5.75, 8.5, 9.9, 10.75, 0.42, r=0.2, vs=7, cor=0.2, c=O.MARBLE * 0.95)
                bx("piedra", -L / 2, L / 2, 5.2, 5.5, -d, 0.12, TRIM, "xXZYy")
                O.pierced(L, 5.5, 0.95, -0.02, 2.0)
                add("lead", [(-L / 2 - 0.2, 10.75, 0.75), (L / 2 + 0.2, 10.75, 0.75), (L / 2 + 0.2, 11.65, -d), (-L / 2 - 0.2, 11.65, -d)], LEAD, (0, 1, 0.3)); add("madera", [(-L / 2 - 0.2, 10.72, 0.75), (L / 2 + 0.2, 10.72, 0.75), (L / 2 + 0.2, 10.72, -d), (-L / 2 - 0.2, 10.72, -d)], O.WOOD * 1.6, (0, -1, 0))
                bx("lead", -L / 2 - 0.2, L / 2 + 0.2, 10.62, 10.78, 0.7, 0.78, LEAD_D, "xXZy")
                g = L / n
                for i in range(n):                              # the windows and the taps in the shade behind the arches
                    u = -L / 2 + g * (i + 0.5)
                    A.rect("glass", u - 0.62, u + 0.62, 6.0, 8.3, O.GLASS, -d + 0.05); A.band("piedra", op(u, 1.24, 6.0, 8.3, 0), 0.16, TRIM, -d + 0.09)
                    if n == 9 and i == 4:
                        A.rect("madera", u - 0.95, u + 0.95, 0.55, 3.4, O.WOOD, -d + 0.05); A.band("marmol", op(u, 1.9, 0.55, 3.4, 0.4), 0.26, O.MARBLE, -d + 0.09)
                    else:
                        A.rect("glass", u - 0.62, u + 0.62, 1.4, 3.3, O.GLASS, -d + 0.05); A.band("piedra", op(u, 1.24, 1.4, 3.3, 0), 0.16, TRIM, -d + 0.09)
            for k, (h, w) in enumerate(((0.38, 0.75), (0.2, 1.2))):
                with at(90 * s, s * HX, zm):
                    bx("piedra", -L / 2, L / 2, -1.0, h, 0.3 if k == 0 else 0.75, w, STONE, "xXZY")


# ── The cascade of domes ─────────────────────────────────────────────────────
def domes():
    for x, z in CORNER_DOMES:
        O.drum(x, z, H_ROOF, 21.5, 5.05, 8, 1.7, 19.0, 20.8, cor=0.35)
        O.dome(x, z, 21.5, 4.75, 3.7, 32, 6, 0.95, ribs=16)
    for x, z, a in ((0, -SEMI_R, 180), (0, SEMI_R, 0), (-SEMI_R, 0, -90), (SEMI_R, 0, 90)):
        O.half_dome(x, z, 21.0, SEMI_R + 0.25, a, 15, 1.25, 22.3, 24.3, 25.1, 5.2, 40, 15, 0.45,
                    ((-60, 4.1, H_ROOF, 5, 19.2, 20.7, 21.3, 2.5), (0, 4.7, H_ROOF, 5, 19.2, 20.8, 21.5, 2.9), (60, 4.1, H_ROOF, 5, 19.2, 20.7, 21.3, 2.5)))
        R = SEMI_R + 0.25                                       # the lead skirt between the ring of windows and the exedrae
        T = np.radians(np.linspace(a - 90, a + 90, 19))
        for t0, t1 in zip(T, T[1:]):
            q = [(x + r * math.sin(t), y, z + r * math.cos(t)) for r, y, t in ((R + 2.6, H_ROOF + 0.6, t0), (R + 2.6, H_ROOF + 0.6, t1), (R - 0.05, 22.0, t1), (R - 0.05, 22.0, t0))]
            add("lead", q, LEAD * RQ.uniform(0.9, 1.0), (math.sin((t0 + t1) / 2), 1.0, math.cos((t0 + t1) / 2)))
            add(W, [(p[0], y, p[2]) for p, y in ((q[0], H_ROOF - 0.1), (q[1], H_ROOF - 0.1), (q[1], H_ROOF + 0.6), (q[0], H_ROOF + 0.6))], STONE, (math.sin((t0 + t1) / 2), 0, math.cos((t0 + t1) / 2)))
    S = 12.6
    for k in range(4):
        with at(90 * k, 0, 0):
            A.rect(W, -S, S, H_ROOF, 27.0, STONE, S)
            A.cornice("piedra", -S - 0.3, S + 0.3, 26.7, 0.6, 0.35, TRIM, S, ends=True)
            for s in (-1, 1):                                   # the stepped backs of the great arches
                for u0, u1, h in ((4.4, 6.4, 31.0), (6.4, 8.2, 30.1), (8.2, 9.9, 29.1), (9.9, 11.6, 28.1)):
                    a, b = sorted((s * u0, s * u1))
                    bx(W, a, b, 25.5, h, 9.5, S + 0.9, STONE * 1.02, "xXZ"); bx("lead", a - 0.08, b + 0.08, h, h + 0.22, 9.5, S + 1.05, LEAD, "xXZY")
    deck("lead", [(-S - 0.35, -S - 0.35), (S + 0.35, -S - 0.35), (S + 0.35, S + 0.35), (-S - 0.35, S + 0.35)], 27.3, LEAD_D)
    for (x, z), a in zip(PIERS, (-135, 135, -45, 45)):          # the towers over the four great piers, and their props
        O.turret(x, z, H_ROOF, 30.6, 2.95, 2.9, 0.62, ribs=12, mids=(24.6,))
        with at(a, 0, 0):
            for w0, w1, h in ((16.6, 18.6, 30.6), (13.2, 16.6, 32.6)):
                bx(W, -1.1, 1.1, 27.0, h, w0, w1, STONE, "xXZ"); add("lead", [(-1.25, h, w1 + 0.15), (1.25, h, w1 + 0.15), (1.25, h + 0.8, w0), (-1.25, h + 0.8, w0)], LEAD, (0, 1, 0.3))
                for s in (-1, 1):
                    add(W, [(s * 1.1, h, w1), (s * 1.1, h, w0), (s * 1.1, h + 0.75, w0)], STONE, (s, 0, 0))
    for x, z in SMALL_TURRETS:
        x = math.copysign(27.0, x); z = math.copysign(15.4 if z > 0 else 15.0, z) + (0.4 if z > 0 else 0)
        bx(W, x - 1.9, x + 1.9, H_ROOF, 20.6, z - 1.9, z + 1.9, STONE, "xXzZ"); bx("lead", x - 2.05, x + 2.05, 20.6, 20.85, z - 2.05, z + 2.05, LEAD, "xXzZY")
        O.turret(x, z, 20.8, 23.3, 1.25, 1.35, 0.3, win=False, ribs=8)
    for x in (-15.8, 15.8):
        for z in (HZ1 - 1.6, HZ0 + 1.6):
            O.turret(x, z, H_ROOF, 22.4, 1.45, 1.5, 0.36, win=False, ribs=8)
    Rd = 12.85
    O.drum(0, 0, 27.3, 35.2, Rd, 28, 1.35, 30.2, 33.8, butt=0.75, by=33.9, cor=0.55)
    O.dome(0, 0, 35.2, Rd - 0.3, 7.7, 56, 10, 0, ribs=28, lip=0.4)
    A.lat("lead", [(1.5, 42.6), (1.1, 43.05), (0.5, 43.3)], LEAD_D, 12); A.lat("gilt", [(0.95, 43.0), (0.8, 43.6), (0.3, 44.3), (0.12, 44.6)], O.GOLD, 10)
    O.alem(0, 44.5, 0, 1.15)


def minarets():
    for x, z in HALL_MIN:
        O.minaret(x, z, FOUND, 2.45, H_ROOF + 0.9, (30.5, 37.0, 43.5), 51.0, 61.4, 1.95, 0.72)
        bx(W, x - 2.5, x + 2.5, FOUND, 1.0, z - 2.5, z + 2.5, STONE * 0.94, "xXzZY")
    for x, z in COURT_MIN:
        O.minaret(x, z, FOUND, 2.3, 12.6, (30.5, 37.0), 44.0, 52.6, 1.8, 0.62)
        bx(W, x - 2.35, x + 2.35, FOUND, 1.0, z - 2.35, z + 2.35, STONE * 0.94, "xXzZY")


# ── The courtyard ────────────────────────────────────────────────────────────
def courtyard():
    zc = CRT[1]
    y0, ys, ap, top = 0.42, 5.7, 9.05, 10.75
    LX, LZ = 2 * IX, IZ1 - IZ0
    cols = [O.MARBLE, C3(0.63, 0.55, 0.51), O.MARBLE * 0.97, C3(0.68, 0.70, 0.70)]
    for a, x, z, L, n, back in ((0, 0, IZ0, LX, 7, IZ0 - HZ1), (180, 0, IZ1, LX, 7, CZ1 - IZ1 - 0.9), (90, -IX, zc, LZ, 6, HX - IX - 0.9), (-90, IX, zc, LZ, 6, HX - IX - 0.9)):
        with at(a, x, z):
            O.arcade(L, n, y0, ys, ap, top, 0.85, r=0.36, cols=cols, ends=(True, False), vs=13)
            g = L / n
            for k, (w, h) in enumerate(((0.45, 0.21), (0.0, y0))):
                bx("marmol", -L / 2, L / 2, -0.4, h, -1.0, w, O.MARBLE * 0.93, "ZY")
            for i in range(n + 2):                              # what is seen under the arches: two rows of windows
                u = -L / 2 + g * (i - 0.5)
                for du in (-1.55, 1.55):
                    if abs(u + du) > L / 2 + back - 1.0 or (a in (0, 180) and abs(u) < 1 and True) or (a in (90, -90) and abs(u) < g * 0.4):
                        continue
                    for s0, s1 in ((1.0, 3.6), (5.5, 7.4)):
                        o = op(u + du, 1.35, s0, s1, 0)
                        A.rect("glass", o[0] - 0.67, o[0] + 0.67, s0, s1, O.GLASS, -back + 0.05); A.band("piedra", o, 0.17, TRIM, -back + 0.09)
                        for k in (-0.33, 0, 0.33):
                            A.rect("hierro", o[0] + k - 0.025, o[0] + k + 0.025, s0, s1, C3(0.06, 0.06, 0.07), -back + 0.08)
            Lb = 2 * HX - 1.8 if a in (0, 180) else CZ1 - HZ1 - 0.9
            ub = 0 if a in (0, 180) else (-1 if a == 90 else 1) * ((HZ1 + CZ1 - 0.9) / 2 - zc)
            A.rect(W, ub - Lb / 2, ub + Lb / 2, -0.3, 10.2, SHADE * 1.12, -back)
            if a == 0:                                          # the raised middle of the portico with the gilt inscription
                hw = 3.55
                A.flat("piedra", [(-hw, top - 0.05), (hw, top - 0.05), (hw, 13.0), (0, 13.75), (-hw, 13.0)], O.MARBLE * 0.96, 0.18)
                bx("piedra", -hw, hw, top - 0.05, 13.0, -0.9, 0.18, O.MARBLE * 0.96, "xXz")
                A.rect("piedra", -2.9, 2.9, 11.2, 12.55, C3(0.055, 0.13, 0.10), 0.22); A.band("gilt", op(0, 5.8, 11.2, 12.55, 0), 0.09, O.GOLD, 0.25)
                for i in range(15):
                    u = -2.6 + 5.2 * i / 14
                    A.bar("gilt", (u - 0.1, 11.4 + 0.12 * (i % 3)), (u + 0.09, 12.15 + 0.13 * (i % 2)), 0.07, O.GOLD, 0.25)
                    A.bar("gilt", (u - 0.16, 11.55 + 0.25 * (i % 2)), (u + 0.2, 11.62 + 0.25 * (i % 2)), 0.06, O.GOLD, 0.255)
                for s in (-1, 1):
                    A.bar("piedra", (-s * (hw + 0.1), 13.05), (0, 13.85), 0.3, TRIM, 0.3)
                with at(0, 0, -back):
                    O.portal(6.4, 0.1, 9.9, 1.0, 8.4, (2.3, 4.1), O.MARBLE * 0.9)
    inner = [(-IX, IZ0), (IX, IZ0), (IX, IZ1), (-IX, IZ1)]
    big = [(-HX + 0.9, HZ1), (HX - 0.9, HZ1), (HX - 0.9, CZ1 - 0.9), (-HX + 0.9, CZ1 - 0.9)]
    ins = [(-IX - 0.85, IZ0 - 0.85), (IX + 0.85, IZ0 - 0.85), (IX + 0.85, IZ1 + 0.85), (-IX - 0.85, IZ1 + 0.85)]
    deck("losas", big, y0, O.MARBLE * 0.8, holes=[[(p[0] * 0.999, p[1]) for p in ins]])
    deck("losas", inner, 0.0, O.MARBLE * 0.88)
    with at(0, 0, 0):
        for P in ([(-HX + 0.9, HZ1), (HX - 0.9, HZ1), (HX - 0.9, IZ0 - 0.85), (-HX + 0.9, IZ0 - 0.85)], [(-HX + 0.9, IZ1 + 0.85), (HX - 0.9, IZ1 + 0.85), (HX - 0.9, CZ1 - 0.9), (-HX + 0.9, CZ1 - 0.9)],
                  [(-HX + 0.9, IZ0 - 0.85), (-IX - 0.85, IZ0 - 0.85), (-IX - 0.85, IZ1 + 0.85), (-HX + 0.9, IZ1 + 0.85)], [(IX + 0.85, IZ0 - 0.85), (HX - 0.9, IZ0 - 0.85), (HX - 0.9, IZ1 + 0.85), (IX + 0.85, IZ1 + 0.85)]):
            add("plaster", [(p[0], 9.95, p[1]) for p in P], C3(0.60, 0.57, 0.52), (0, -1, 0))
    deck("lead", [(-HX, HZ1), (HX, HZ1), (HX, CZ1), (-HX, CZ1)], C_WALL - 0.35, LEAD_D, holes=[[(-IX + 0.02, IZ0 - 0.02), (IX - 0.02, IZ0 - 0.02), (IX - 0.02, IZ1 + 0.02), (-IX + 0.02, IZ1 + 0.02)]])
    gx, gz = LX / 7, LZ / 6                                     # thirty domes over the bays
    X, Z = [-28.0] + [gx * (i - 3) for i in range(7)] + [28.0], [32.2] + [IZ0 + gz * (i + 0.5) for i in range(6)] + [78.8]
    for x in X:
        for z in Z:
            if abs(x) > 27 or z < 33 or z > 78:
                mid = abs(x) < 1 and z < 33
                if abs(x) < 1 and z > 78:
                    continue
                r = 3.05 if not mid else 3.2
                h = C_WALL + (0.25 if not mid else 2.0)
                A.prism(W, r + 0.22, r + 0.22, C_WALL - 0.4, h, STONE, 8 if not mid else 12, x, z, caps=""); A.prism("piedra", r + 0.34, r + 0.34, h - 0.24, h, TRIM, 8 if not mid else 12, x, z)
                O.dome(x, z, h, r, 2.35 if not mid else 2.5, 18, 4, 0.42, ribs=9)


def outer_court():
    """The outside of the court: two rows of windows, the taps under their lean-to, the pierced parapet and the gates."""
    zc = CRT[1]
    for s in (-1, 1):
        L = CZ1 - HZ1
        zm = (CZ1 + HZ1) / 2
        with at(90 * s, s * HX, zm):
            ug = -s * (zc - zm)
            us = [ug + k * d for k in (-1, 1) for d in (6.6, 10.4, 14.2, 18.0, 21.8) if abs(ug + k * d) < L / 2 - 3.4]
            al = []
            for u in us:
                al.append(O.window(u, 6.1, 9.4, 1.6, fw=0.06)); al.append(O.low_window(u, 1.0, 3.3, 1.35, tymp=False))
            A.wall(W, -L / 2, L / 2, FOUND, C_WALL, STONE, 0, al, 4)
            A.cornice("piedra", -L / 2, L / 2, C_WALL - 0.45, 0.45, 0.35, TRIM)
            O.pierced(L, C_WALL, 1.05, 0.05)
            for k in (-1, 1):                                   # the ablution arcades
                b = L / 2 - 3.6
                u0, u1 = sorted((ug + k * 5.0, k * b))
                l = u1 - u0
                n = max(3, int(round(l / 2.9)))
                with at(0, (u0 + u1) / 2, 2.9):
                    bx("piedra", -l / 2, l / 2, -3.0, 0.32, -2.9, 0.35, STONE, "xXZY")
                    O.arcade(l, n, 0.32, 2.75, 4.0, 4.55, 0.42, r=0.2, vs=7, cor=0.12, c=O.MARBLE * 0.93)
                    add("lead", [(-l / 2 - 0.2, 4.5, 0.7), (l / 2 + 0.2, 4.5, 0.7), (l / 2 + 0.2, 5.5, -2.9), (-l / 2 - 0.2, 5.5, -2.9)], LEAD, (0, 1, 0.3)); add("madera", [(-l / 2 - 0.2, 4.47, 0.7), (l / 2 + 0.2, 4.47, 0.7), (l / 2 + 0.2, 4.47, -2.9), (-l / 2 - 0.2, 4.47, -2.9)], O.WOOD * 1.7, (0, -1, 0))
                    for e in (-1, 1):
                        add("piedra", [(e * l / 2, 4.5, 0), (e * l / 2, 4.5, -2.9), (e * l / 2, 5.45, -2.9)], STONE, (e, 0, 0))
        with at(90 * s, s * HX, zc):                            # the side gate
            gate(8.4, 1.4, 13.6, 10.6, 5.0, False)
    L = 2 * HX
    with at(0, 0, CZ1):
        us = [k * d for k in (-1, 1) for d in (7.4, 11.6, 15.8, 20.0, 24.2)]
        al = []
        for u in us:
            al.append(O.window(u, 6.1, 9.4, 1.7, fw=0.06)); al.append(O.low_window(u, 1.2, 4.2, 1.5))
        A.wall(W, -L / 2, L / 2, FOUND, C_WALL, STONE, 0, al, 4); plinth(L)
        A.cornice("piedra", -L / 2, L / 2, C_WALL - 0.45, 0.45, 0.35, TRIM); O.pierced(L, C_WALL, 1.05, 0.05)
        gate(9.4, 1.7, 15.6, 12.4, 5.6, True)
    for x, z in ((0, 78.8),):
        O.drum(x, z, 13.2, 17.0, 3.75, 12, 0.9, 14.6, 16.2, cor=0.3); O.dome(x, z, 17.0, 3.5, 2.9, 28, 6, 0.7, ribs=14)
        bx(W, x - 4.0, x + 4.0, C_WALL - 0.4, 13.2, z - 4.0, z + 4.4, STONE, "xXz"); deck("lead", [(x - 4.1, z - 4.1), (x + 4.1, z - 4.1), (x + 4.1, z + 4.4), (x - 4.1, z + 4.4)], 13.2, LEAD)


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


def sadirvan():
    cx, cz = CRT
    A.prism("marmol", 4.3, 4.3, -0.4, 0.2, O.MARBLE * 0.92, 6, cx, cz); A.prism("marmol", 3.85, 3.85, 0.2, 0.4, O.MARBLE, 6, cx, cz)
    R = 3.35
    for i in range(6):
        with O.facet(cx, cz, 60 * i, R * O.cos(30)):
            O.arcade(R, 1, 0.4, 2.85, 4.15, 5.15, 0.4, r=0.2, vs=9, ends=(True, False), cor=0.22)
            A.rect("piedra", -R * 0.34, R * 0.34, 0.4, 1.55, O.MARBLE * 0.86, -0.75); A.rect("bronce", -0.09, 0.09, 1.0, 1.15, O.GOLD * 0.6, -0.7)
            A.rect("glass", -R * 0.34, R * 0.34, 1.55, 3.0, C3(0.22, 0.24, 0.24), -0.78)
            for k in range(1, 6):
                u = -R * 0.34 + R * 0.68 * k / 6
                A.rect("gilt", u - 0.02, u + 0.02, 1.55, 3.0, O.GOLD * 0.8, -0.74)
            O.crest(R, 5.15, 0.05, 0.32, 0.45, 0.1)
    A.prism("piedra", R * 0.98, R * 0.98, 4.6, 4.65, TRIM * 0.8, 6, cx, cz)
    O.dome(cx, cz, 5.15, 2.75, 2.1, 24, 5, 0.45, ribs=12)


def kasri():
    """The imperial pavilion: a stone ground floor, the floor above in courses of brick and stone, and its wide eaves."""
    P = ccw(KASRI)
    y0, ym, y1 = GR.y(-55, -35), 5.0, 9.8
    for a, b, L in A.sides(P):
        with A.side(a, b):
            n = max(1, int(L / 3.0)) if L > 2.5 else 0
            us = [-L / 2 + L * (i + 0.5) / n for i in range(n)]
            al = [O.low_window(u, 6.1, 8.0, 1.25, tymp=False) for u in us]
            A.rect(W, -L / 2, L / 2, min(y0, 0) - 5, ym, STONE)
            h = (y1 - ym) / 8
            A.wall("piedra", -L / 2, L / 2, ym, y1, STONE * 1.03, 0, al, 4)
            for k in range(8):
                yb = ym + h * (k + 0.55)
                e = sorted([-L / 2, L / 2] + [q for u in us for q in (u - 0.86, u + 0.86)]) if 5.9 < yb + 0.15 < 8.3 else [-L / 2, L / 2]
                for u0, u1 in zip(e[::2], e[1::2]):
                    A.rect("ladrillo", u0, u1, yb, yb + h * 0.45, BRICK, 0.03)
            for u in us:
                O.window(u, 2.0, 4.0, 1.1, hole=False, bars=False)
                t = op(u, 1.5, 8.25, 9.2, 0.6)
                A.flat("ladrillo", A.shape(t, 0, 3), BRICK * 0.9, 0.05); A.band("piedra", t, 0.13, TRIM, 0.08, n=3)
            A.cornice("piedra", -L / 2, L / 2, ym - 0.3, 0.3, 0.15, TRIM)
    for (x0, x1, z0, z1) in ((-61.2, -50.8, -41.95, -18.9), (-50.8, -40.5, -29.0, -18.9)):
        o = 1.5
        a0, a1, b0, b1 = x0 - o, x1 + (o if x1 > -45 or True else 0), z0 - o, z1 + o
        r = 1.9
        lw = min(a1 - a0, b1 - b0) / 2
        if b1 - b0 > a1 - a0:
            t0, t1 = ((a0 + a1) / 2, b0 + lw), ((a0 + a1) / 2, b1 - lw)
        else:
            t0, t1 = (a0 + lw, (b0 + b1) / 2), (a1 - lw, (b0 + b1) / 2)
        y = y1 + 0.15
        T0, T1 = (t0[0], y + r, t0[1]), (t1[0], y + r, t1[1])
        C = [(a0, y, b0), (a1, y, b0), (a1, y, b1), (a0, y, b1)]
        faces = ([(C[0], C[1], T0), (C[1], C[2], T1, T0), (C[2], C[3], T1), (C[3], C[0], T0, T1)] if b1 - b0 > a1 - a0 else [(C[0], C[1], T1, T0), (C[1], C[2], T1), (C[2], C[3], T0, T1), (C[3], C[0], T0)])
        for f, k in zip(faces, (0.95, 1.03, 1.0, 0.92)):
            add("lead", f, LEAD * k, (0, 1, 0))
        add("madera", [(p[0], y - 0.12, p[2]) for p in C], O.WOOD * 1.8, (0, -1, 0))
        for p, q in zip(C, C[1:] + C[:1]):
            n = np.array((q[2] - p[2], 0, -(q[0] - p[0])))
            add("madera", [(p[0], y - 0.12, p[2]), (q[0], y - 0.12, q[2]), (q[0], y, q[2]), (p[0], y, p[2])], O.WOOD * 2.0, n)
    bx(W, -41.0, -HX + 0.5, 4.8, 10.1, -27.5, -23.5, STONE, "zZ"); bx("lead", -41.0, -HX + 0.5, 10.1, 10.4, -27.9, -23.1, LEAD, "zZY")
    for a, z in ((0, -23.5), (180, -27.5)):
        with at(a, -36.8, z):
            for u in (-2.2, 2.2):
                O.window(u, 6.2, 8.9, 1.2, hole=False)
            t = op(0, 5.0, -4.0, 4.2, 2.4)
            A.flat(W, A.shape(t, 0, 5), SHADE * 0.8, 0.02)
    bx(W, -41.0, -HX + 0.5, FOUND, 4.8, -27.5, -23.5, STONE, "zZ")


# ── The precinct ─────────────────────────────────────────────────────────────
def precinct():
    skip = lambda xa, xb, za, zb: xa > -HX + 1 and xb < HX - 1 and za > HZ0 + 1 and zb < CZ1 - 1          # noqa: E731
    GR.lay("cesped", PRECINCT, 0.0, GRASS, 3, 0.16, skip)
    m = 6.5
    for P in ([(-HX - m, HZ0 - m), (HX + m, HZ0 - m), (HX + m, HZ0 + 1), (-HX - m, HZ0 + 1)], [(-HX - m, CZ1 - 1), (HX + m, CZ1 - 1), (HX + m, CZ1 + m + 2), (-HX - m, CZ1 + m + 2)],
              [(-HX - m, HZ0 + 1), (-HX + 1, HZ0 + 1), (-HX + 1, CZ1 - 1), (-HX - m, CZ1 - 1)], [(HX - 1, HZ0 + 1), (HX + m, HZ0 + 1), (HX + m, CZ1 - 1), (HX - 1, CZ1 - 1)]):
        GR.lay("losas", P, 0.08, PAVING, 5, 0.1)
    for k, (a, b, w) in enumerate(PATHS):
        GR.path("losas", [a, b], 2 * w, 0.11 + 0.02 * k, PAVING * (0.97 + 0.01 * k), seed=6 + k)
    GR.lay("losas", [(-66, -42.6), (-39.2, -42.6), (-39.2, -14.0), (-64, -14.0)], 0.25, PAVING * 0.96, 15)
    for k, (gx, gz, gw, gh) in enumerate(GATES):
        pass
    g = [(gx, gz, gw / 2 + 1.5) for gx, gz, gw, gh in GATES]
    for P in (WALL_NW, WALL_NE, WALL_SW):
        O_G.grilled_wall(P, GR.y, STONE, TRIM, g)
    for (gx, gz, gw, gh), a in zip(GATES, (6.5, -90, 90)):
        y = GR.y(gx, gz)
        hw = gw / 2 + 1.6
        for t in (0, 180):
            with at(a, gx, gz, y), at(t, 0, 0):
                o = op(0, gw * 0.62, 0.0, gh * 0.66, gw * 0.36)
                A.wall(W, -hw, hw, -3.0, gh, STONE, 1.5, [o], 6); O.voussoirs(o, 0.5, 1.55, 11); A.cornice("piedra", -hw, hw, gh - 0.5, 0.5, 0.35, TRIM, 1.5, ends=True)
                Q = A.curve(o[1], o[3], o[4], 0, 6)
                Q = [(-o[1] / 2, 0.0)] + [tuple(p) for p in Q] + [(o[1] / 2, 0.0)] if Q[0][0] < 0 else [(o[1] / 2, 0.0)] + [tuple(p) for p in Q] + [(-o[1] / 2, 0.0)]
                for (ua, ya), (ub, yb) in zip(Q, Q[1:]):
                    add("piedra", [(ua, ya, 1.5), (ub, yb, 1.5), (ub, yb, 0), (ua, ya, 0)], STONE * 0.82, (-(ua + ub), -0.3 if min(ya, yb) > 1 else 0, 0))
                O.crest(2 * hw, gh, 1.45, 0.8, 0.8, 0.2)
                A.rect("piedra", -gw * 0.3, gw * 0.3, gh * 0.76, gh * 0.86, C3(0.06, 0.14, 0.11), 1.53); A.band("gilt", op(0, gw * 0.6, gh * 0.76, gh * 0.86, 0), 0.07, O.GOLD, 1.56)
        with at(a, gx, gz, y):
            for s in (-1, 1):
                add(W, [(s * hw, -3, 1.5), (s * hw, -3, -1.5), (s * hw, gh, -1.5), (s * hw, gh, 1.5)], STONE, (s, 0, 0))
            add("lead", [(-hw, gh, 1.5), (hw, gh, 1.5), (hw, gh, -1.5), (-hw, gh, -1.5)], LEAD_D, (0, 1, 0))
        if gw >= 6:
            A.prism(W, 2.0, 2.0, y + gh, y + gh + 1.0, STONE, 12, gx, gz, caps=""); A.prism("piedra", 2.15, 2.15, y + gh + 0.8, y + gh + 1.0, TRIM, 12, gx, gz); O.dome(gx, gz, y + gh + 1.0, 1.95, 1.6, 18, 5, 0.35, ribs=9)
    y = GR.y(-91.4, 117.2)
    P = ccw(CORNER_HOUSE)
    for a, b, L in A.sides(P):
        with A.side(a, b):
            A.rect(W, -L / 2, L / 2, y - 3, y + 4.6, STONE); A.rect("ladrillo", -L / 2, L / 2, y + 4.6, y + 8.2, BRICK)
            for u in (-L / 5, L / 5):
                O.window(u, y + 5.4, y + 7.4, 1.0, hole=False, bars=False)
            for k in range(3):
                A.rect("piedra", -L / 2, L / 2, y + 5.0 + 1.2 * k, y + 5.2 + 1.2 * k, TRIM * 0.95, 0.02)
            A.cornice("piedra", -L / 2, L / 2, y + 7.9, 0.35, 0.3, TRIM, ends=True)
    cx, cz = np.mean(P, 0)
    with at(0, cx, cz):
        for (x0, z0), (x1, z1) in zip(P, P[1:] + P[:1]):
            add("lead", [((x0 - cx) * 1.08, y + 8.25, (z0 - cz) * 1.08), ((x1 - cx) * 1.08, y + 8.25, (z1 - cz) * 1.08), (0, y + 10.0, 0)], LEAD, (0, 1, 0))


def trees():
    ok = lambda x, z: K.in_poly(x, z, PRECINCT)                 # noqa: E731
    spots = [p for p in OSM_TREES if ok(*p)]
    q = np.random.default_rng(1609)
    n = 0
    while len(spots) < 58 and n < 5000:
        n += 1
        x, z = q.uniform(-95, 66), q.uniform(-40, 116)
        d = math.hypot(max(abs(x) - HX, 0), max(HZ0 - z, z - CZ1, 0))
        if not ok(x, z) or d < 11 or (-67 < x < -36 and z < -11) or any(O_G.seg_dist(x, z, a, b) < w + 3.4 for a, b, w in PATHS) or any(math.hypot(x - a, z - b) < 8.5 for a, b in spots):
            continue
        if any(O_G.seg_dist(x, z, a, b) < 4 for P in (WALL_NW, WALL_NE, WALL_SW) for a, b in zip(P, P[1:])):
            continue
        spots.append((x, z))
    for i, (x, z) in enumerate(spots):
        y = GR.y(x, z)
        if i % 6 == 4:
            O.cypress(x, z, y, q.uniform(11, 16), 900 + i)
        else:
            O.plane_tree(x, z, y, q.uniform(11, 17), q.uniform(4.0, 5.6), 700 + i, C3(0.225, 0.335, 0.14) if i % 3 else C3(0.27, 0.36, 0.145), n=5, seg=7)


def people():
    q = np.random.default_rng(5)
    for _ in range(26):
        x, z = q.uniform(-20, 20), q.uniform(38.5, 72.5)
        if math.hypot(x - CRT[0], z - CRT[1]) > 5.5:
            O.visitor(x, 0.02, z, q)
    for a, b, w in PATHS:
        for _ in range(5):
            t = q.uniform(0.12, 0.9)
            x, z = a[0] + (b[0] - a[0]) * t + q.uniform(-1, 1) * w * 0.7, a[1] + (b[1] - a[1]) * t + q.uniform(-1, 1) * w * 0.5
            if abs(x) > HX + 4.5 or z > CZ1 + 4.5:
                O.visitor(x, GR.y(x, z) + 0.12, z, q)


GR = None


def main():
    global GR
    GR = O_G.Ground(sheet_y, (-105.0, 75.0, -47.0, 125.0), 5.0)
    hall(); galleries(); domes(); minarets(); courtyard(); outer_court(); sadirvan(); kasri(); precinct(); trees(); people()
    save(QID, None, vary=0.07, freq=0.10, plain=("gilt", "glass", "tela"), join={"tela": "madera", "hierro": "madera", "marmol": "piedra", "bronce": "piedra", "ladrillo": "piedra", "plaster": "piedra"})


if __name__ == "__main__":
    main()
