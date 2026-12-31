"""
Hagia Sophia, Istanbul (Q12506) — the great church-mosque, its minarets, tombs and precinct, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Anthemius of Tralles (died 534) and Isidore of Miletus (died c. 537), for Justinian I, 532–537;
the dome rebuilt higher by Isidore the Younger in 562; Ottoman buttresses, the two western minarets and the tomb
of Selim II by Mimar Sinan (died 1588); the other minarets under Mehmed II and Bayezid II (15th c.), the tombs of
Murad III (Davud Ağa, 1594–99) and Mehmed III (Dalgıç Ahmed Ağa, 1608), the şadırvan of Mahmud I (1740).
Public domain.

What is modelled:
- The church: the masonry walls of aisles and galleries with their wide latticed windows and the lead vaults over the
  bays; the square base of the dome with the two huge arches of the north and south sides, their soffits and the red
  tympana set deep under them with two rows of windows; the four great buttress towers with their round-topped
  turrets; the dome on its ring of 40 windows between dark lead-clad buttresses; the semi-domes, exedrae and apse;
  the west gallery front with its stepped stone buttresses, the great west window between two domed turrets, the
  exonarthex; the Ottoman buttresses and annexes.
- The four minarets, each with one balcony: the two western ones by Sinan on long tapering bases, the one of
  Bayezid II, and the one of Mehmed II in red brick.
- The precinct (south and west of the church): the tombs (türbe) of Selim II, Murad III and Mehmed III with
  their porches, drums, lead domes and finials, the tomb of the princes (Şehzadeler), the old baptistery (tomb
  of Mustafa I and İbrahim), the şadırvan of Mahmud I (eight columns under a wide lead roof, the marble basin
  inside), the primary school (sıbyan mektebi), an Ottoman outbuilding beside the şadırvan, the round
  skeuophylakion on the north side, the precinct walls and railing, trees.
- The ground of the precinct (since 2026-11-28; before, the game saw through it and drew its own): it follows the
  terrain the game uses (models/Q12506/terrain.json, SRTM), paved in the west courtyard and lawn in the gardens
  elsewhere, with OpenStreetMap's grass, gardens, paved areas and paths (model_sources/Q12506_ground_osm.json) on
  top, and its 11 mapped trees added to the ones placed by hand (which now stand on that ground too).
- Not modelled: the interiors, the streets and squares outside the railing, the archaeological
  remains of Theodosius' church in front of the west façade, the modern ticket and security buildings.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 109862851 (the outline, 83 points) and its 56 building:parts (main body 776020497,
  nave 776020492, dome base 776020498, buttress towers 776020495/6, dome 776067032 Ø 32.9 m, drum 305585921,
  semi-domes 776067030/1 Ø 32.9 m, exedrae 776067024/5, 776086648/9 Ø 12.5 m, apse 776086647, narthex
  776067034, exonarthex 776067033, west buttresses 776020484–87 and 776067028/9, minarets 776020481–91,
  776211441, 227758675, 335371711–15, Ottoman buttresses 776086635–46); the tombs: ways 709381141 (Selim II),
  109836395 (Murad III), 109836394 (Mehmed III), 132277807 (Şehzadeler) and their dome parts 776211438–40;
  the şadırvan 109738930, the sıbyan mektebi 109738926, the outbuilding 109738924, the skeuophylakion 776274478;
  the railing 109794387 and the north wall 103339336, which close the precinct with the east front.
  The edges of the parts run at 303.1° (the narthex, the nave and the buttress towers agree within 0.2°), which is
  the heading of the west front; the origin is the centre of the dome (part 776067032).
- Heights (Wikipedia en, «Hagia Sophia»): dome 55.6 m above the floor at its crown, Ø 31–33 m, 40 windows round
  its base; building 82 × 73 m, 55 m high; the two western minarets 60 m. OpenStreetMap parts: aisles 25 m,
  buttress towers 36 m, dome base 41 m, window ring 40–46 m, dome cap 40–56 m, semi-domes 23–39 m, exedrae to
  30 m, narthex 25 m, exonarthex 9 m, west buttresses 12 m, tomb domes 16–23 m, the school 12 m, the tombs 16–17 m.
  Estimated (±10–25 %): the nave roof 26 m, the window ring of the dome 41–46 m and the shell 46–56.3 m, the
  semi-dome rings 26–33 m and shells 33–40 m, the exedra rings and shells (25.9–31 m), the apse (21 m + half-dome
  to 27.5 m), the slopes of the Ottoman buttresses (12–24 m), the annexes 7 m; the minarets of Bayezid II (55 m,
  balcony at 44 m) and of Mehmed II (53 m, balcony at 42 m), the balcony of Sinan's minarets (44.5 m; one each, as photographs show);
  the drums of the tombs, the şadırvan roof (to 9.5 m), the skeuophylakion (11 m), the walls and the trees.
- Ground: EU-DEM 25 m via OpenTopoData: the west courtyard and the şadırvan ≈ 40 m, the tombs ≈ 40.5–41.5 m,
  the north-west corner of the precinct ≈ 35.5 m, the east front ≈ 46–48 m. The site is kept as it is
  ("ground": "keep"); y = 0 is the courtyard by the şadırvan (= the floor of the church, entered level from the
  west); every wall goes down to −6 m.
Colours: the pinkish-ochre plaster of the walls (Fossati, 1847–49, and later), lead-grey domes and roofs, white
stone of the minarets and tombs, red brick of the south-east minaret, gilded finials.

Axes (docs/MODEL_SPEC.md): +Y up, the west front (exonarthex, Imperial Gate) faces +Z (heading 303.1°, from the
OSM parts), +X points to 213.1° (south-south-west): the tombs lie at +X. Origin at the centre of the dome.

    python model_sources/Q12506_hagia_sophia.py   -> models/Q12506/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from archkit import *  # noqa: E402,F403
from meshkit import Mesh, merge, box, cyl, lathe, tube, extrude, fbm  # noqa: E402

rng = np.random.default_rng(537)
HEADING = 303.1

# ── Colours ──────────────────────────────────────────────────────────────────
PINKW = (0.715, 0.61, 0.565)         # the pink plaster of the upper walls
PINKD = (0.62, 0.52, 0.475)
MASON = (0.655, 0.60, 0.55)          # stone and brick in courses: the lower walls
STONEB = (0.68, 0.66, 0.615)         # the grey stone buttresses
RED = (0.545, 0.315, 0.255)           # tympana and apse
TRIM = (0.77, 0.725, 0.65)
LEAD = (0.61, 0.635, 0.655)
LEAD_D = (0.47, 0.49, 0.515)
DARKL = (0.285, 0.30, 0.325)          # the lead-clad ring of the dome
WIN = (0.13, 0.135, 0.15)
GRID = (0.68, 0.66, 0.615)
DOOR = (0.24, 0.17, 0.13)
STONE = (0.755, 0.73, 0.675)
STONE_D = (0.64, 0.615, 0.565)
BRICK = (0.575, 0.41, 0.335)
BRICK_D = (0.535, 0.39, 0.325)
GOLD = (0.80, 0.63, 0.28)
RAIL = (0.30, 0.31, 0.32)
WALLC = (0.68, 0.64, 0.565)
TRUNK = (0.36, 0.29, 0.22)
CYPRESS = (0.17, 0.28, 0.16)
TREES = [(0.26, 0.38, 0.20), (0.29, 0.41, 0.22), (0.24, 0.35, 0.19)]
WATER = (0.29, 0.43, 0.50)
PAVE = (0.68, 0.66, 0.61)
LAWN = (0.38, 0.47, 0.27)
PL, MA, ST, LE = "plaster", "mamposteria", "sillares", "lead"

FOUND = -6.0        # walls go down to here (lowest ground around: −4.6)
TY = 0.5            # ground of the tombs above y = 0 (EU-DEM, ±1 m)

# ── Plans (OpenStreetMap, model metres, heading 303.1°, origin = centre of the dome) ──
OUTLINE = [(-37.9, -31.9), (-37.8, -19.9), (-54.8, -20.3), (-57.2, -1.3), (-47.0, -0.7), (-47.4, 4.2), (-37.8, 4.5),
           (-37.7, 8.2), (-49.3, 7.4), (-50.1, 22.2), (-37.6, 22.3), (-37.8, 28.7), (-54.1, 28.6), (-54.3, 43.6),
           (-54.3, 50.6), (-43.0, 50.9), (-43.0, 57.8), (-35.5, 57.7), (-35.5, 65.0), (-41.0, 65.0), (-41.0, 71.1),
           (-25.7, 71.1), (-25.8, 57.8), (-13.4, 57.7), (-13.3, 61.9), (-11.0, 61.9), (-10.9, 57.8), (-6.1, 57.8),
           (-6.1, 61.8), (-3.7, 61.7), (-3.8, 57.7), (1.1, 57.7), (1.1, 61.8), (3.5, 61.9), (3.8, 57.7),
           (7.8, 57.7), (7.8, 62.1), (10.8, 62.0), (10.9, 57.6), (21.6, 57.6), (21.2, 71.9), (30.6, 72.0),
           (30.7, 69.4), (43.5, 69.6), (43.6, 59.0), (54.7, 59.2), (54.9, 48.1), (52.6, 48.1), (52.8, 41.4),
           (74.0, 42.1), (74.4, 35.5), (62.3, 35.1), (62.3, 18.2), (54.8, 17.9), (54.9, 9.2), (36.5, 9.2),
           (36.4, 6.7), (48.4, 6.6), (48.2, -1.7), (36.7, -1.5), (37.3, -8.7), (47.8, -8.9), (47.5, -18.7),
           (37.3, -18.8), (37.4, -25.7), (47.4, -25.7), (47.5, -30.2), (60.9, -29.5), (61.4, -44.9), (39.0, -46.1),
           (39.0, -49.8), (-15.2, -51.7), (-14.7, -61.8), (-26.3, -62.5), (-36.1, -63.2), (-36.1, -55.4),
           (-43.4, -56.1), (-43.3, -48.5), (-41.9, -48.5), (-41.9, -31.8)]
# main body (aisles + galleries), squared: OSM 776020497 runs x −37.8 … 36.1–37.3, z −38.2 … 39.2
MX0, MX1, MZ0, MZ1 = -37.6, 36.8, -38.2, 39.2
NX = 22.6                               # nave and dome base: x ±22.6 (776020492, 776020498)
DZ0, DZ1 = -19.2, 20.8                  # dome base square (776020498)
DOME_C = (0.0, 0.5)                     # centre of the dome cap (776067032), Ø 32.9
SEMI = [(0.0, -18.9, -1), (0.0, 18.3, 1)]                    # semi-domes (776067030 east, 776067031 west)
EXEDRAE = [(13.9, 25.85, 18.3), (-14.25, 25.75, 18.3), (14.35, -25.75, -18.9), (-13.85, -25.85, -18.9)]
TOWERS = [(-17.9, -10.6), (12.0, 19.3)]                      # buttress towers (776020495/6), z ranges
NARTHEX = (-37.4, 36.5, 39.15, 50.15)                        # 776067034
EXO = (-35.6, 29.3, 50.15, 57.7)                             # 776067033
WEST_BUTTRESSES = [(-28.1, -25.7), (-13.3, -10.9), (-6.2, -3.7), (1.1, 3.7), (7.8, 11.1), (21.9, 24.8)]
BUTTRESSES = [                                               # Ottoman buttresses (x outer side)
    [(-47.4, 4.2), (-46.4, -10.0), (-37.9, -9.9), (-37.8, 4.5)],                       # 776086643
    [(-37.6, 22.3), (-50.1, 22.2), (-49.3, 7.4), (-37.7, 8.2)],                        # 776086644
    [(-37.9, -9.9), (-55.5, -10.1), (-54.8, -20.3), (-37.8, -19.9)],                   # 776086646
    [(-49.5, 40.9), (-49.6, 34.3), (-37.9, 34.1), (-37.7, 40.7)],                      # 776086635
    [(36.4, 6.7), (36.7, -1.5), (48.2, -1.7), (48.4, 6.6)],                            # 776086639
    [(50.2, 20.1), (36.4, 20.0), (36.4, 11.8), (50.2, 11.9)],                          # 776086640
    [(47.4, -25.7), (36.4, -25.7), (36.3, -38.2), (47.6, -37.9), (47.5, -30.2)],       # 776086641
    [(47.8, -8.9), (37.3, -8.7), (37.3, -18.8), (47.5, -18.7)],                        # 776086642
]
APSE = [(-2.9, -43.9), (2.8, -43.8), (6.8, -39.7), (6.7, -34.1), (2.6, -30.1), (-3.1, -30.2), (-7.0, -34.3),
        (-6.9, -40.0)]                                                                  # 776086647
EAST_BLOCK = [(-22.3, -38.0), (-22.2, -50.5), (-7.3, -50.4), (-7.4, -37.9)]            # 776086637
NE_ANNEX = [(-36.1, -63.2), (-26.3, -62.5), (-14.7, -61.8), (-15.1, -53.7), (-36.1, -55.4)]   # 776086638
MINARETS = {"NW": (-39.25, 53.95), "SW": (33.05, 53.85), "SE": (32.9, -42.95), "NE": (-39.65, -52.3)}
BAPTISTERY = [(62.0, 32.7), (58.5, 36.0), (49.2, 35.7), (46.1, 32.6), (46.0, 23.3), (49.2, 20.2), (59.0, 20.2),
              (62.1, 23.6)]                                                             # 776086636
SELIM_BODY = [(79.7, -1.5), (66.2, -2.9), (64.2, -5.6), (65.2, -20.1), (68.7, -22.6), (82.5, -21.6), (85.7, -18.2),
              (83.8, -3.6)]                                                             # 709381141
SELIM_PORCH = [(64.6, -6.3), (56.7, -6.8), (57.9, -20.8), (65.2, -20.1)]
MURAD_BODY = [(87.6, 16.3), (78.8, 10.0), (79.8, -0.8), (89.7, -5.3), (98.5, 1.0), (97.5, 11.9)]   # 109836395
MURAD_PORCH = [(78.8, 10.0), (72.3, 9.4), (73.3, -1.5), (79.8, -0.8)]
MEHMED_C = (81.65, -33.5)                                                               # 109836394, 776211438
MEHMED_PORCH = (63.9, 72.4, -44.3, -25.4)
SEHZADE = [(81.4, 18.4), (78.6, 20.3), (75.2, 19.6), (73.3, 16.7), (74.0, 13.3), (76.8, 11.4), (80.2, 12.1),
           (82.1, 15.0)]                                                                # 132277807
SADIRVAN_C = (67.5, 62.35)                                                              # 109738930, Ø 15.4
SCHOOL = [(85.4, 42.8), (85.9, 32.6), (96.2, 33.2), (95.7, 43.4)]                      # 109738926
OUTBUILDING = [(79.2, 68.1), (81.5, 55.0), (91.6, 56.7), (89.3, 69.9)]                 # 109738924
SKEUO_C, SKEUO_R = (-50.95, -29.8), 7.8                                                 # 776274478
RAILING = [(-84.5, 44.0), (-86.6, 68.0), (-89.7, 101.1), (-18.0, 99.8), (54.6, 96.0), (96.2, 85.2), (96.5, 79.6),
           (97.1, 75.3), (98.3, 50.0), (101.8, -42.8), (64.8, -44.8), (61.4, -44.9)]  # 109794387
NORTH_WALL = [(-54.3, 43.6), (-63.0, 43.7), (-84.5, 44.0), (-83.0, 26.3), (-73.4, -42.0), (-72.2, -49.9),
              (-70.5, -51.1), (-67.5, -53.1), (-63.3, -56.2), (-43.4, -56.1)]           # 103339336
GATES = [(-45.0, 100.5, 8.0), (97.6, 65.0, 6.0)]        # gaps in the railing: (x, z, width) — west gate, south gate



# ── Helpers kept from the first version (precinct and ground) ────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def oquad(pts, c, out):
    """A quad whose front faces the direction out."""
    P = np.array(pts, float)
    m = Mesh(P, [(0, 1, 2), (0, 2, 3)], c)
    n = np.cross(P[1] - P[0], P[2] - P[0])
    if np.dot(n, out) < 0:
        m.f = m.f[:, ::-1]
    return m


def rev(prof, c, cx=0.0, cz=0.0, a0=0.0, a1=2 * math.pi, seg=24):
    """Surface of revolution of prof [(r, y)] (bottom -> top, outside first) about the vertical axis at (cx, cz),
    over the angles a0 … a1 (a full turn by default). Same winding as meshkit.lathe: normals point out."""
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


def ring_cap(r_out, r_in, y, c, cx=0.0, cz=0.0, a0=0.0, a1=2 * math.pi, seg=24):
    """A flat annulus (or a disc, r_in = 0) facing up."""
    return rev([(r_out, y), (r_in, y)], c, cx, cz, a0, a1, seg)


def dome_prof(R, y0, H, n=8, r_top=0.0):
    """A shallow dome: r = R sin t, y = y0 + H cos t (t from 90° to 0)."""
    ts = np.linspace(math.pi / 2, 0, n + 1)
    return [(max(R * math.sin(t), r_top), y0 + H * math.cos(t)) for t in ts]


def ring_windows(cx, cz, r, y0, y1, n, w, a0=0.0, a1=2 * math.pi, c=WIN):
    """n dark window panes round a drum (tangent quads just outside radius r), evenly over a0 … a1."""
    ms = []
    step = (a1 - a0) / n
    for i in range(n):
        a = a0 + step * (i + 0.5)
        ca, sa = math.cos(a), math.sin(a)
        tx, tz = -sa, ca
        rr = r + 0.07
        px, pz = cx + rr * ca, cz + rr * sa
        pts = [(px - tx * w / 2, y0, pz - tz * w / 2), (px + tx * w / 2, y0, pz + tz * w / 2),
               (px + tx * w / 2, y1, pz + tz * w / 2), (px - tx * w / 2, y1, pz - tz * w / 2)]
        ms.append(oquad(pts, c, (ca, 0, sa)))
    return ms


def finial(x, y, z, s=1.0):
    """The gilded alem: stacked balls and the crescent, s = scale (1 ≈ 4 m)."""
    ms = [cyl(0.06 * s, 0.06 * s, 2.6 * s, GOLD, 6, caps=False).T(x, y, z)]
    for yb, rb in ((0.55, 0.32), (1.25, 0.26), (1.85, 0.2)):
        ms.append(lathe([(1e-3, -rb), (rb * 0.87, -rb * 0.5), (rb, 0), (rb * 0.87, rb * 0.5), (1e-3, rb)],
                        GOLD, 8).S(s).T(x, y + yb * s, z))
    pts = [(x + 0.55 * s * math.sin(t), y + (2.75 + 0.55 * math.cos(t)) * s, z)
           for t in np.linspace(-2.3, 2.3, 9)]
    ms.append(tube(pts, 0.08 * s, GOLD, 5))
    return ms


def wall_run(x0, z0, x1, z1, y0, h, t, c, cap_c=None):
    L = math.hypot(x1 - x0, z1 - z0)
    a = math.atan2(x1 - x0, z1 - z0)
    ms = [box(t, h - y0, L, c).T(0, y0, 0)]
    if cap_c is not None:
        ms.append(box(t + 0.3, 0.25, L, cap_c).T(0, h, 0))
    return [m.R(0, a, 0).T((x0 + x1) / 2, 0, (z0 + z1) / 2) for m in ms]


def poly_center(P):
    P = np.array(P, float)
    return float(P[:, 0].mean()), float(P[:, 1].mean())


def regular(cx, cz, R, n, rot=0.0):
    return [(cx + R * math.cos(rot + 2 * math.pi * i / n), cz + R * math.sin(rot + 2 * math.pi * i / n)) for i in range(n)]


def tree(x, z, y0=0.0, kind=None):
    k = kind if kind is not None else int(rng.integers(0, 3))
    if k == 0:                                           # cypress
        h = rng.uniform(9, 13)
        return [cyl(0.25, 0.2, 1.5, TRUNK, 5).T(x, y0 - 1, z),
                lathe([(0.01, 0.0), (1.3, 1.5), (1.4, h * 0.45), (0.9, h * 0.8), (0.01, h)], CYPRESS, 7).T(x, y0, z)]
    h = rng.uniform(8, 13); r = rng.uniform(3.5, 5.5)
    col = TREES[int(rng.integers(0, len(TREES)))]
    crown = lathe([(0.01, -r * 0.85), (r * 0.75, -r * 0.5), (r, 0), (r * 0.8, r * 0.55), (0.01, r * 0.9)], col, 8)
    return [cyl(0.35, 0.28, h - r, TRUNK, 6).T(x, y0 - 1, z), crown.T(x, y0 + h - r * 0.5, z)]


def precinct():
    ms = []
    # şadırvan of Mahmud I (1740): eight columns, a wide lead roof, the marble basin inside
    cx, cz = SADIRVAN_C
    ms.append(rev([(7.4, -1.0), (7.4, TY + 0.4), (0.0, TY + 0.4)], STONE_D, cx, cz, seg=8))
    for i in range(8):
        a = 2 * math.pi * (i + 0.5) / 8
        ms.append(cyl(0.3, 0.3, 4.6, STONE, 8).T(cx + 5.9 * math.cos(a), TY + 0.4, cz + 5.9 * math.sin(a)))
    ms.append(rev([(3.4, TY + 0.4), (3.4, TY + 2.0), (3.1, TY + 2.0), (3.1, TY + 0.4)], STONE, cx, cz, seg=8))
    ms.append(ring_cap(3.1, 0.0, TY + 1.7, WATER, cx, cz, seg=8))
    ms.append(rev([(0.9, TY + 1.7), (0.6, TY + 3.2), (0.01, TY + 3.4)], STONE, cx, cz, seg=8))
    ms.append(rev([(6.4, TY + 4.9), (8.1, TY + 5.0), (8.1, TY + 5.5), (6.3, TY + 7.4), (2.0, TY + 8.6),
                   (0.01, TY + 8.9)], LEAD, cx, cz, seg=20))
    ms += finial(cx, TY + 8.8, cz, 0.3)
    # sıbyan mektebi (primary school of Mahmud I)
    ms.append(extrude(SCHOOL, FOUND, TY + 8.0, STONE, top_c=LEAD_D))
    sx, sz = poly_center(SCHOOL)
    ms.append(rev(dome_prof(4.2, TY + 8.0, 2.8, 6), LEAD, sx, sz, seg=20))
    ms += finial(sx, TY + 10.7, sz, 0.3)
    # the Ottoman outbuilding beside the şadırvan
    ms.append(extrude(OUTBUILDING, FOUND, TY + 6.0, STONE, top_c=LEAD_D))
    ox, oz = poly_center(OUTBUILDING)
    ms.append(rev(dome_prof(4.3, TY + 6.0, 2.4, 6), LEAD, ox, oz, seg=20))
    # skeuophylakion (round treasury of the church, north side)
    cx, cz = SKEUO_C
    ms.append(cyl(SKEUO_R, SKEUO_R, 9.0 - FOUND, BRICK_D, 24).T(cx, FOUND, cz))
    ms += ring_windows(cx, cz, SKEUO_R, 5.0, 7.5, 8, 1.2)
    ms.append(rev(dome_prof(SKEUO_R + 0.2, 9.0, 2.2, 5), LEAD, cx, cz, seg=24))
    # the railing (on a low wall) and the north wall, with gaps at the gates
    for i in range(len(RAILING) - 1):
        (x0, z0), (x1, z1) = RAILING[i], RAILING[i + 1]
        L = math.hypot(x1 - x0, z1 - z0)
        cuts = [0.0, 1.0]
        for gx, gz, gw in GATES:
            t = ((gx - x0) * (x1 - x0) + (gz - z0) * (z1 - z0)) / (L * L)
            d = abs((gx - x0) * (z1 - z0) - (gz - z0) * (x1 - x0)) / L
            if 0 < t < 1 and d < 2.0:
                cuts = [0.0, t - gw / 2 / L, t + gw / 2 / L, 1.0]
                for s in (-1, 1):
                    px, pz = x0 + (x1 - x0) * (t + s * gw / 2 / L), z0 + (z1 - z0) * (t + s * gw / 2 / L)
                    ms.append(B(px - 0.6, px + 0.6, -2.0, 3.2, pz - 0.6, pz + 0.6, STONE))
        for k in range(0, len(cuts), 2):
            ax, az = x0 + (x1 - x0) * cuts[k], z0 + (z1 - z0) * cuts[k]
            bx, bz = x0 + (x1 - x0) * cuts[k + 1], z0 + (z1 - z0) * cuts[k + 1]
            ms += wall_run(ax, az, bx, bz, -3.0, 0.9, 0.6, WALLC, STONE)
            ms += wall_run(ax, az, bx, bz, 2.05, 2.15, 0.1, RAIL)
            ms += wall_run(ax, az, bx, bz, 1.2, 1.3, 0.1, RAIL)
            Ls = math.hypot(bx - ax, bz - az)
            for t in np.linspace(0, 1, max(2, int(Ls / 2.5) + 1)):
                px, pz = ax + (bx - ax) * t, az + (bz - az) * t
                ms.append(box(0.1, 1.05, 0.1, RAIL).T(px, 1.15, pz))
    for i in range(len(NORTH_WALL) - 1):
        (x0, z0), (x1, z1) = NORTH_WALL[i], NORTH_WALL[i + 1]
        ms += wall_run(x0, z0, x1, z1, -4.0, 3.5, 0.9, WALLC, STONE)
    # trees of the precinct (the gardens round the tombs and the west courtyard)
    spots = [(48.0, 52.0, 0), (52.0, 80.0, 1), (66.0, 84.0, 2), (82.0, 80.0, 0), (30.0, 88.0, 1), (10.0, 90.0, 0),
             (-12.0, 90.0, 1), (-35.0, 90.0, 0), (-58.0, 92.0, 2), (-76.0, 82.0, 1), (-78.0, 60.0, 0),
             (-70.0, 18.0, 1), (-66.0, -10.0, 0), (-64.0, -40.0, 2), (92.0, 24.0, 1), (95.0, -18.0, 0),
             (96.0, 60.0, 2), (68.0, 30.0, 0), (96.0, -36.0, 1), (66.0, 46.0, 0), (-68.0, 38.0, 0)]
    for x, z, k in spots:
        ms += tree(x, z, float(ground_y(x, z)), k)
    return ms


def _terrain():
    """The terrain the game puts here (models/Q12506/terrain.json), as model y (0 at ground_at)."""
    import base64
    t = json.loads((ROOT / "models" / "Q12506" / "terrain.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "models" / "Q12506" / "meta.json").read_text(encoding="utf-8"))
    n = t["n"]
    H = np.frombuffer(base64.b64decode(t["h"]), "<i2").reshape(n, n).astype(float) / 10.0 + t["off"]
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


_T_CACHE = []


def ground_y(x, z):
    if not _T_CACHE:
        _T_CACHE.append(_terrain())
    return _T_CACHE[0](x, z)


def _osm_ground():
    j = json.loads((ROOT / "model_sources" / "Q12506_ground_osm.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "models" / "Q12506" / "meta.json").read_text(encoding="utf-8"))
    lat0, lon0 = meta["position"]["lat"], meta["position"]["lon"]
    th = math.pi - math.radians(meta["heading"]); c, s_ = math.cos(th), math.sin(th)
    ke = 111320.0 * math.cos(math.radians(lat0))

    def xz(ll):
        A = np.array(ll, float).reshape(-1, 2)
        e = (A[:, 1] - lon0) * ke; so = (lat0 - A[:, 0]) * 110574.0
        return np.stack([c * e - s_ * so, s_ * e + c * so], 1)
    return ([xz(g["ll"]) for g in j["grass"]], [xz(g["ll"]) for g in j["paved_areas"]],
            [xz(g["ll"]) for g in j["paths"]], [tuple(xz(g["ll"])[0]) for g in j["trees"]])


def _inside(px, pz, P):
    P = np.asarray(P, float); ins = np.zeros(len(px), bool)
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        m = (zi > pz) != (zj > pz)
        xc = (xj - xi) * (pz - zi) / np.where(zj - zi == 0, 1e-12, zj - zi) + xi
        ins ^= m & (px < xc)
    return ins


def _dist_lines(px, pz, lines):
    d = np.full(len(px), np.inf)
    for L in lines:
        for k in range(len(L) - 1):
            (ax, az), (bx, bz) = L[k], L[k + 1]
            dx, dz = bx - ax, bz - az; l2 = dx * dx + dz * dz
            if l2 < 1e-9:
                continue
            t = np.clip(((px - ax) * dx + (pz - az) * dz) / l2, 0, 1)
            d = np.minimum(d, np.hypot(px - ax - dx * t, pz - az - dz * t))
    return d


def precinct_ground(cell=2.0):
    """A sheet over the precinct (inside the footprint, outside the buildings) on the terrain, 0.05 m above it,
    paved in the west courtyard and lawn elsewhere, with OSM's grass, paved areas and paths; and OSM's trees."""
    F = np.array(FOOTPRINT, float)
    x0, z0 = F.min(0); x1, z1 = F.max(0)
    xs = np.arange(x0, x1 + cell, cell); zs = np.arange(z0, z1 + cell, cell)
    X, Z = np.meshgrid(xs[:-1] + cell / 2, zs[:-1] + cell / 2)
    cx, cz = X.ravel(), Z.ravel()
    keep = _inside(cx, cz, F)
    for P in [OUTLINE, BAPTISTERY, SELIM_BODY, SELIM_PORCH, MURAD_BODY, MURAD_PORCH, SEHZADE, SCHOOL, OUTBUILDING]:
        keep &= ~_inside(cx, cz, P)
    for (qx, qz), r in ((SKEUO_C, SKEUO_R), (SADIRVAN_C, 7.6), (MEHMED_C, 9.0)):
        keep &= np.hypot(cx - qx, cz - qz) > r
    x0m, x1m, z0m, z1m = MEHMED_PORCH
    keep &= ~((cx > x0m) & (cx < x1m) & (cz > z0m) & (cz < z1m))
    nx = len(xs)
    idx = {}
    V, Fc = [], []

    def vid(i, j):
        k = (i, j)
        if k not in idx:
            idx[k] = len(V); V.append((xs[i], 0.0, zs[j]))
        return idx[k]
    for k in np.nonzero(keep)[0]:
        j, i = divmod(int(k), nx - 1)
        a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
        Fc += [(a, c, b), (a, d, c)]
    V = np.array(V, float)
    V[:, 1] = ground_y(V[:, 0], V[:, 2]) + 0.05
    grass, paved, paths, otrees = _osm_ground()
    vx, vz = V[:, 0], V[:, 2]
    west = vz > EXO[3] + 2.0                                     # the west courtyard, in front of the exonarthex
    col = np.where(west[:, None], np.array(PAVE), np.array(LAWN))
    for P in grass:
        col = np.where(_inside(vx, vz, P)[:, None], np.array(LAWN), col)
    for P in paved:
        col = np.where(_inside(vx, vz, P)[:, None], np.array(PAVE), col)
    col = np.where((_dist_lines(vx, vz, paths) < 1.3)[:, None], np.array(PAVE), col)
    k = fbm(V, 0.07, 5, 2)
    g = Mesh(V, Fc, LAWN)
    g.c = np.clip(col * (0.9 + 0.18 * k[:, None]), 0, 1)
    # make every face look up
    n = np.cross(V[g.f[:, 1]] - V[g.f[:, 0]], V[g.f[:, 2]] - V[g.f[:, 0]])
    flip = n[:, 1] < 0
    g.f[flip] = g.f[flip][:, ::-1]
    trees = []
    hand = [(48.0, 52.0), (52.0, 80.0), (66.0, 84.0), (82.0, 80.0), (30.0, 88.0), (10.0, 90.0), (-12.0, 90.0),
            (-35.0, 90.0), (-58.0, 92.0), (-76.0, 82.0), (-78.0, 60.0), (-70.0, 18.0), (-66.0, -10.0), (-64.0, -40.0),
            (92.0, 24.0), (95.0, -18.0), (96.0, 60.0), (68.0, 30.0), (96.0, -36.0), (66.0, 46.0), (-68.0, 38.0)]
    for i_, (x, z) in enumerate(otrees):
        if not _inside(np.array([x]), np.array([z]), F)[0] or min(math.hypot(x - a, z - b) for a, b in hand) < 4.0:
            continue
        trees += tree(x, z, float(ground_y(x, z)), i_ % 3)
    print(f"precinct ground: {len(Fc) // 2} cells of {cell:g} m, {len(trees) // 2 if trees else 0} OSM trees")
    return [g] + trees


# ── Openings and vaults ──────────────────────────────────────────────────────
def lattice(o, w0, k=1.0, c=GRID):
    """The plaster lattice of the Ottoman windows, in front of the dark pane."""
    u, w, y0, ap, r = o
    n = max(1, int(round(w / k)))
    for i in range(1, n):
        x = -w / 2 + i * w / n
        top = ap - r + (r * math.sqrt(max(0.0, 1 - (2 * x / w) ** 2)) if r else 0)
        rect(PL, u + x - 0.06, u + x + 0.06, y0, top, c, w0)
    y = y0 + k
    while y < ap - 0.3:
        h = w / 2 if y < ap - r else w / 2 * math.sqrt(max(0.0, 1 - ((y - ap + r) / max(r, 0.01)) ** 2))
        rect(PL, u - h, u + h, y - 0.06, y + 0.06, c, w0 + 0.01)
        y += k


def pane(o, w0=0.0, d=0.35, mat=PL, frame=TRIM, k=1.0, t=0.25, n=6, inner=None):
    recess(mat, o, d, inner or frame, WIN, w0, n=n)
    if t:
        band(mat, o, t, frame, w0 + 0.08, n=n)
    if k:
        lattice(o, w0 - d + 0.04, k)


def awin(u, w, y0, y1, r=None):
    return op(u, w, y0, y1, w / 2 if r is None else r)


def vault(u, w, y, h, w0, w1, mat=MA, c=MASON, n=10, face=True, win=True, y0=None):
    """A lead barrel vault from w1 (behind) to w0 (front), closed by a gable wall with a three-light window."""
    P = [(u - w / 2 * math.cos(t), y + h * math.sin(t)) for t in np.linspace(0, math.pi, n + 1)]
    for a, b in zip(P, P[1:]):
        add(LE, [(a[0], a[1], w1), (b[0], b[1], w1), (b[0], b[1], w0 + 0.25), (a[0], a[1], w0 + 0.25)], LEAD, (a[0] + b[0] - 2 * u, a[1] + b[1] - 2 * y + 0.5, 0))
    if face:
        flat(mat, P[::-1], c, w0)
        with at(180):                                      # and its back
            flat(mat, [(-x, v) for x, v in P], c, -w1)
        strip(mat, [(u + (x - u) * 0.9, y + (v - y) * 0.9) for x, v in P], P, BRICK, w0 + 0.12)
    if win:
        o = op(u, w * 0.66, y - (h * 0.35 if y0 is None else y - y0), y + h * 0.72, h * 0.72)
        flat("glass", shape(o, 0, 8), WIN, w0 + 0.05)
        lattice(o, w0 + 0.08, 0.75)
        for q in (-1, 1):
            rect(PL, u + q * w * 0.11 - 0.14, u + q * w * 0.11 + 0.14, o[2], y + h * 0.66, TRIM, w0 + 0.12)


def block(x0, x1, z0, z1, y0, y1, c, mat=PL, top=LEAD_D, faces="nsew"):
    for k, (a, b) in {"w": ((x0, z1), (x1, z1)), "s": ((x1, z1), (x1, z0)), "e": ((x1, z0), (x0, z0)), "n": ((x0, z0), (x0, z1))}.items():
        if k in faces:
            L = math.dist(a, b)
            with side(a, b):
                rect(mat, -L / 2, L / 2, y0, y1, c)
    if top is not None:
        deck(LE, [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y1, top)


def sloped(P, y0, yf, mat, c, top_mat, top_c):
    """A mass over the plan P whose top follows yf(x, z)."""
    for a, b, L in sides(P):
        with side(a, b):
            flat(mat, [(-L / 2, y0), (L / 2, y0), (L / 2, yf(*b)), (-L / 2, yf(*a))], c)
    up(top_mat, [(x, yf(x, z), z) for x, z in P], top_c)


# ── The church ───────────────────────────────────────────────────────────────
ZC, RA = (TOWERS[0][1] + TOWERS[1][0]) / 2, 10.9        # the great arches of the north and south sides


def annexes():
    for a, b, L in sides(OUTLINE):
        with side(a, b):
            al = [awin((i - (int(L / 5) - 1) / 2) * 5, 1.5, 2.2, 5.0) for i in range(int(L / 5))]
            rect(MA, -L / 2, L / 2, FOUND, 6.6, MASON)
            for o in al:
                flat("glass", shape(o, 0, 3), WIN, 0.04)
                band(MA, o, 0.2, TRIM, 0.1, True, n=3)
            cornice(ST, -L / 2, L / 2, 6.2, 0.4, 0.3, TRIM)
    deck(LE, OUTLINE, 6.6, LEAD_D)
    sloped(EAST_BLOCK, FOUND, lambda x, z: 14.0 if z < -45 else 15.5, ST, STONEB, LE, LEAD)
    sloped(NE_ANNEX, FOUND, lambda x, z: 10.6 + 0.12 * (z + 63.2), MA, MASON, LE, LEAD)


def aisles():
    """The outer walls of aisles and galleries: masonry, two rows of latticed windows, lead vaults over the bays."""
    E = 20.4
    for s, X in ((1, MX1), (-1, MX0)):
        with side((X, MZ1), (X, MZ0)) if s > 0 else side((X, MZ0), (X, MZ1)):
            m = (MZ0 + MZ1) / 2
            f = lambda z: (m - z) * s                      # noqa: E731,B023
            L = MZ1 - MZ0
            bays = [f(z) for z in (-33.2, -24.0, -5.0, 6.4, 25.4, 34.4)]
            al = [awin(u + q, 1.9, y0, y1) for u in bays for q in (-2.6, 0, 2.6) for y0, y1 in ((7.6, 11.0), (13.0, 17.6))]
            wall(MA, -L / 2, L / 2, FOUND, E, MASON, 0.0, al, n=3)
            for o in al:
                pane(o, mat=MA, frame=BRICK, k=1.0, n=3)
            cornice(ST, -L / 2, L / 2, 11.9, 0.35, 0.25, TRIM)
            cornice(ST, -L / 2, L / 2, E - 0.3, 0.3, 0.35, TRIM)
            for u in bays:
                vault(u, 8.2, E, 4.0, 0.05, -(abs(X) - NX))
        xi, xo = s * NX, X
        up(LE, [(xo, E + 0.02, MZ0), (xo, E + 0.02, MZ1), (xi, 23.4, MZ1), (xi, 23.4, MZ0)], LEAD_D)
    with side((MX1, MZ0), (MX0, MZ0)):                     # the east wall, with its two great lunettes
        h, m = (MX1 - MX0) / 2, (MX0 + MX1) / 2
        al = [awin(m - x, 2.0, y0, y1) for x in (-31.5, -28.0, 12.5, 16.5, 27.5, 31.0) for y0, y1 in ((7.4, 11.0), (12.6, 16.4))]
        wall(MA, -h, h, FOUND, E, MASON, 0.0, al, n=3)
        for o in al:
            pane(o, mat=MA, frame=BRICK, k=1.0, n=3)
        cornice(ST, -h, h, E - 0.3, 0.3, 0.35, TRIM)
        for x in (-29.6, 29.4):
            vault(m - x, 11.0, E - 1.0, 5.2, 0.1, -12.0)


def nave():
    """The raised nave under the semi-domes and the square base of the dome with its great arches."""
    block(-NX, NX, MZ0, NARTHEX[2], 20.0, 26.0, PINKW)
    for x, s in ((-NX, -1), (NX, 1)):
        for z in (-34.0, -30.5, -27.0, 26.0, 29.5, 33.0):
            with at(90 * s, x, z):
                pane_flat(awin(0, 1.4, 23.6, 25.4))
    for s in (-1, 1):
        with at(0 if s > 0 else 180, 0, (DZ1 if s > 0 else DZ0)):
            rect(PL, -NX, NX, 26.0, 41.0, PINKW)
            cornice(PL, -NX, NX, 40.3, 0.7, 0.5, TRIM)
            for u in (-21.0, -19.6, 19.6, 21.0):
                rect(PL, u - 0.22, u + 0.22, 35.4, 38.6, PINKD, 0.05)
        with at(90 * s, s * NX, ZC):
            z0, z1 = (ZC - DZ1, ZC - DZ0) if s > 0 else (DZ0 - ZC, DZ1 - ZC)
            o = op(0, 2 * RA, 23.0, 26.4 + RA, RA)
            wall(PL, z0, z1, 23.0, 41.0, PINKW, 0.0, [o], n=14)
            cornice(PL, z0, z1, 40.3, 0.7, 0.5, TRIM)
            band(PL, o, 0.7, TRIM, 0.12, n=14)
            recess(PL, o, 4.4, PINKD, RED, 0.0, 1.0, pmat=PL, n=14)
            d = -4.4
            for i in range(7):
                pane_flat(awin((i - 3) * 2.75, 1.45, 26.6, 29.4), d + 0.04, 0.3)
            for i in range(5):
                q = i - 2
                pane_flat(awin(q * 2.75, 1.6 if abs(q) < 2 else 1.4, 31.0, 34.4 if abs(q) < 2 else 33.2), d + 0.04, 0.3)
            rect(PL, -RA + 0.1, RA - 0.1, 30.1, 30.4, TRIM, d + 0.1)
    deck(LE, [(-NX - 0.3, DZ0 - 0.3), (NX + 0.3, DZ0 - 0.3), (NX + 0.3, DZ1 + 0.3), (-NX - 0.3, DZ1 + 0.3)], 41.0, LEAD_D)
    for x, z in ((1, 1), (1, -1), (-1, 1), (-1, -1)):      # the little lead roofs of the corners
        X, Z = x * (NX - 2.6), (DZ1 - 2.6 if z > 0 else DZ0 + 2.6)
        prism(PL, 2.3, 2.3, 41.0, 42.0, PINKW, 4, X, Z)
        prism(LE, 2.6, 0.1, 42.0, 43.4, LEAD_D, 4, X, Z)


def pane_flat(o, w0=0.04, t=0.22, frame=TRIM, n=5):
    flat("glass", shape(o, 0, n), WIN, w0)
    band(PL, o, t, frame, w0 + 0.1, True, n=n)
    if o[1] > 1.3:
        lattice(o, w0 + 0.03, 0.7)


def towers():
    """The four buttress towers, each ending in a tall turret with a round top."""
    for za, zb in TOWERS:
        zm, h = (za + zb) / 2, (zb - za) / 2
        for s, X in ((1, MX1), (-1, MX0)):
            xi, xt = s * NX, X - s * 5.0
            for q in (-1, 1):
                with side(*(((xi, zm + h), (X, zm + h)) if s > 0 else ((X, zm + h), (xi, zm + h)))) if q > 0 else side(*(((X, zm - h), (xi, zm - h)) if s > 0 else ((xi, zm - h), (X, zm - h)))):
                    L = abs(X - xi)
                    e = s if q > 0 else -s                 # the side of the turret
                    T = [(-L / 2 * e, 19.0), (L / 2 * e, 19.0), (L / 2 * e, 36.4), ((L / 2 - 5.0) * e, 36.4), ((L / 2 - 5.0) * e, 34.4), (-L / 2 * e, 37.0)]
                    flat(PL, T if e > 0 else T[::-1], PINKW)
                    for y in (24.0, 29.0):
                        rect("glass", 1.6 * e - 0.2, 1.6 * e + 0.2, y, y + 1.1, WIN, 0.04)
                    bx(PL, *sorted((-L / 2 * e, (L / 2 - 5.0) * e)), 33.6, 34.1, 0, 0.25, TRIM, "yYZ")
            with at(90 * s, X, zm):
                P = [(-h * math.cos(t), 36.4 + 0.95 * h * math.sin(t)) for t in np.linspace(0, math.pi, 13)]
                flat(PL, [(-h, 19.0), (h, 19.0)] + P[::-1], PINKW)
                disc(PL, 0, 36.6, 1.5, TRIM, 0.06, 18)
                ring(PL, 0, 36.6, 1.5, 1.85, PINKD, 0.1, 18)
                for y in (24.0, 28.0, 32.0):
                    rect("glass", -0.22, 0.22, y, y + 0.9, WIN, 0.05)
                for a, b in zip(P, P[1:]):
                    add(LE, [(a[0], a[1], -5.0), (b[0], b[1], -5.0), (b[0], b[1], 0.25), (a[0], a[1], 0.25)], LEAD_D, (a[0] + b[0], 1.0, 0))
            with at(-90 * s, xt, zm):
                flat(PL, [(-h, 34.0), (h, 34.0)] + [(h * math.cos(t), 36.4 + 0.95 * h * math.sin(t)) for t in np.linspace(0, math.pi, 13)], PINKW)
            up(LE, [(xt, 34.4, zm - h - 0.2), (xt, 34.4, zm + h + 0.2), (xi, 37.0, zm + h + 0.2), (xi, 37.0, zm - h - 0.2)], LEAD_D)


def main_dome():
    cx, cz, R = DOME_C[0], DOME_C[1], 16.2
    for k in range(40):
        with at(k * 9 + 4.5, cx, cz):
            h = R * math.tan(math.pi / 40)
            rect(LE, -h, h, 41.0, 46.0, DARKL, R)
            o = awin(0, 1.35, 41.9, 44.9)
            flat("glass", shape(o, 0, 5), (0.33, 0.36, 0.38), R + 0.04)
            band(LE, o, 0.22, np.array(DARKL) * 1.4, R + 0.16, True, n=5)
            lattice(o, R + 0.07, 0.65, (0.52, 0.53, 0.53))
            bx(LE, -h - 0.12, h + 0.12, 45.6, 46.2, R - 0.4, R + 1.0, DARKL, "yYZ")
        with at(k * 9, cx, cz):
            w, r0, r1 = 0.52, R - 0.3, R + 2.3
            for q in (-1, 1):
                add(LE, [(q * w, 41.0, r0), (q * w, 41.0, r1), (q * w, 44.4, r1), (q * w, 45.8, r0 + 1.2), (q * w, 45.8, r0)], DARKL, (q, 0, 0))
            rect(LE, -w, w, 41.0, 44.4, DARKL, r1)
            up(LE, [(-w - 0.12, 44.45, r1 + 0.12), (w + 0.12, 44.45, r1 + 0.12), (w + 0.12, 45.95, r0 + 1.0), (-w - 0.12, 45.95, r0 + 1.0)], np.array(DARKL) * 1.25)
    ts = np.linspace(math.pi / 2, 0.02, 13)
    P = [(16.0 * math.sin(t), 46.1 + 10.2 * math.cos(t)) for t in ts]
    for i, (a, b) in enumerate(zip(P, P[1:])):             # sheets of lead in slightly different tones
        mesh(LE, rev([a, b], np.array(LEAD) * (1.0 if i % 2 else 0.955), cx, cz, seg=40))
    for k in range(40):
        t = 2 * math.pi * k / 40
        for (r0, y0), (r1, y1) in zip(P[:9], P[1:10]):
            w = 0.09
            q = [(cx + (r + 0.09) * math.cos(t) - e * w * math.sin(t), y + 0.06, cz + (r + 0.09) * math.sin(t) + e * w * math.cos(t)) for r, y, e in ((r0, y0, -1), (r0, y0, 1), (r1, y1, 1), (r1, y1, -1))]
            add(LE, q, LEAD_D, (math.cos(t), 0.6, math.sin(t)))
    lat("gilt", [(1.3, 56.1), (1.45, 56.7), (0.9, 57.5), (0.35, 58.0), (0.6, 58.6), (0.3, 59.1), (0.45, 59.6), (0.15, 60.1), (0.1, 61.6)], GOLD, 10, cx, cz)
    with at(0, cx, cz):
        ring("gilt", 0, 62.0, 0.32, 0.5, GOLD, 0.0, 12)
        with at(180):
            ring("gilt", 0, 62.0, 0.32, 0.5, GOLD, 0.0, 12)


def half(cx, cz, R, y0, y1, H, mid, nw, wy, ww, c, seg, dome_c=LEAD, but=True):
    """Half a drum with its windows and little buttresses, under half a lead dome; mid = the angle it faces."""
    a0, a1 = mid - math.pi / 2, mid + math.pi / 2
    mesh(PL, rev([(R, y0), (R, y1)], c, cx, cz, a0, a1, seg))
    mesh(PL, rev([(R, y1 - 0.4), (R + 0.45, y1 - 0.25), (R + 0.45, y1 + 0.1), (R - 0.5, y1 + 0.12)], TRIM, cx, cz, a0, a1, seg))
    D = dome_prof(R, y1 + 0.1, H, 8)
    for i, (a, b) in enumerate(zip(D, D[1:])):
        mesh(LE, rev([a, b], np.array(dome_c) * (1.0 if i % 2 else 0.955), cx, cz, a0, a1, seg))
    for i in range(nw):
        t = a0 + (i + 0.5) * math.pi / nw
        with at(math.degrees(math.atan2(math.cos(t), math.sin(t))), cx, cz):
            pane_flat(awin(0, ww, *wy), R + 0.05)
    if but:
        for i in range(1, nw):
            t = a0 + i * math.pi / nw
            with at(math.degrees(math.atan2(math.cos(t), math.sin(t))), cx, cz):
                w, r0, r1 = 0.6, R - 0.3, R + 1.5
                rect(PL, -w, w, y0, y1 - 1.4, PINKD, r1)
                for q in (-1, 1):
                    add(PL, [(q * w, y0, r0), (q * w, y0, r1), (q * w, y1 - 1.4, r1), (q * w, y1 + 0.1, r0)], PINKD, (q, 0, 0))
                up(LE, [(-w - 0.1, y1 - 1.35, r1 + 0.1), (w + 0.1, y1 - 1.35, r1 + 0.1), (w + 0.1, y1 + 0.35, r0), (-w - 0.1, y1 + 0.35, r0)], LEAD_D)


def semi_domes():
    for cx, cz, s in SEMI:
        half(cx, cz, 16.3, 26.0, 32.6, 7.0, math.pi / 2 * s, 7, (29.0, 31.8), 1.6, PINKW, 35)
        for R, y in ((16.5, 32.7),):                       # the wall that closes it against the base of the dome
            with at(0 if s > 0 else 180, cx, cz):
                pass
    for ex, ez, sz in EXEDRAE:
        half(ex, ez, 6.3, 21.5, 27.2, 3.6, math.atan2(ez - sz, ex), 5, (24.4, 26.6), 1.3, PINKW, 15, but=False)
    # the apse: three tall red faces with great windows, its half-dome and the lead ring of little windows
    P = [(x, z) for x, z in APSE]
    for a, b, L in sides(P):
        with side(a, b):
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            al = [awin(0, 2.7, 5.4, 9.4), awin(0, 2.7, 12.0, 19.0)] if m[1] < -38 else []
            wall(PL, -L / 2, L / 2, FOUND, 22.4, RED, 0.0, al, n=6)
            for o in al:
                pane(o, d=0.4, frame=np.array(RED) * 1.12, k=0.8, n=6)
            for q in (-1, 1):
                a_, b_ = sorted((q * L / 2, q * (L / 2 - 0.8)))
                rect(PL, a_, b_, FOUND, 22.4, np.array(RED) * 1.12, 0.12)
            cornice(PL, -L / 2, L / 2, 21.8, 0.6, 0.5, TRIM, 0.0, True)
    mesh(LE, rev(dome_prof(7.6, 22.4, 4.6, 7), LEAD, 0.0, -37.0, math.pi, 2 * math.pi, 16))
    for x, z in ((-9.5, -44.0), (9.5, -44.0)):             # the two battered stone buttresses beside the apse
        slab_x(x - 1.3, x + 1.3, [(z - 6.5, FOUND), (z - 5.6, 14.0), (z + 6, 17.5), (z + 6, FOUND)], ST, STONEB)


def slab_x(x0, x1, P, mat, c, top=None):
    """A buttress between x0 and x1 with the profile P [(z, y)]."""
    m = np.mean(np.array(P), 0)
    for x, n in ((x0, -1), (x1, 1)):
        add_poly(mat, [(x, y, z) for z, y in P], c, (n, 0, 0))
    for (z0, y0), (z1, y1) in zip(P, P[1:] + P[:1]):
        if min(y0, y1) <= FOUND + 0.1 and abs(y0 - y1) < 0.1:
            continue
        n = np.array([0, (z1 - z0), -(y1 - y0)], float)
        mid = np.array([(z0 + z1) / 2 - m[0], (y0 + y1) / 2 - m[1]])
        if n[2] * mid[0] + n[1] * mid[1] < 0:
            n = -n
        add(mat, [(x0, y0, z0), (x1, y0, z0), (x1, y1, z1), (x0, y1, z1)], np.array(c) * (1.1 if n[1] > 0.3 * abs(n[2]) else 1.0) if top is None else top, tuple(n))


def add_poly(mat, P3, c, n):
    """A polygon (not always convex) in a plane x = const."""
    s = 1 if n[0] > 0 else -1
    with at(90 * s, P3[0][0], 0):
        Q = [(-s * z, y) for _, y, z in P3]
        flat(mat, Q, c)


def west():
    """The west front: the gallery over the narthex, its stepped buttresses, the exonarthex and the great window."""
    x0, x1, z0, z1 = NARTHEX
    m, h = (x0 + x1) / 2, (x1 - x0) / 2
    T = 20.2
    with side((x0, z1), (x1, z1)):
        us = [(i - 3.5) * 9.1 for i in range(8)]
        al = [op(u, 5.6, 12.4, 17.8, 2.3) for u in us]
        wall(MA, -h, h, FOUND, T, MASON, 0.0, al, n=8)
        for o in al:
            pane(o, d=0.5, mat=MA, frame=BRICK, k=0.8, t=0.5, n=8)
            for q in (-1, 1):
                rect(PL, o[0] + q * 0.95 - 0.16, o[0] + q * 0.95 + 0.16, 12.4, 17.3, TRIM, -0.36)
            rect(PL, o[0] - 2.8, o[0] + 2.8, 14.1, 14.4, TRIM, -0.35)
        cornice(ST, -h, h, T - 0.4, 0.4, 0.45, TRIM)
        cornice(ST, -h, h, 11.0, 0.35, 0.25, TRIM)
    for x, s in ((x0, -1), (x1, 1)):
        with at(90 * s, x, (z0 + z1) / 2):
            rect(MA, -5.5, 5.5, FOUND, T, MASON)
            vault(0, 9.0, T, 3.4, 0.05, -14.0)
    up(LE, [(x0, T, z1), (x1, T, z1), (x1, 23.4, z0 - 0.1), (x0, 23.4, z0 - 0.1)], LEAD)
    ex0, ex1, ez0, ez1 = EXO
    with side((ex0, ez1), (ex1, ez1)):
        w = (ex1 - ex0) / 2
        c = (ex0 + ex1) / 2
        us = [x - c for x in (-32.0, -22.0, -17.6, -8.6, 4.5, 13.0, 18.0, 26.5)]
        al = [op(u, 3.0, 3.0, 6.6, 1.4) for u in us] + [awin(-1.1 - c, 3.2, 0.0, 5.6)]
        wall(MA, -w, w, FOUND, 8.4, MASON, 0.0, al, n=7)
        for o in al[:-1]:
            pane(o, mat=MA, frame=BRICK, k=0.8, t=0.35, n=7)
        recess("madera", al[-1], 0.6, TRIM, DOOR, n=7)
        band(ST, al[-1], 0.5, TRIM, 0.15, n=7)
        cornice(ST, -w, w, 8.0, 0.4, 0.4, TRIM)
    for x, s in ((ex0, -1), (ex1, 1)):
        with at(90 * s, x, (ez0 + ez1) / 2):
            rect(MA, -3.8, 3.8, FOUND, 8.4, MASON)
    up(LE, [(ex0, 8.4, ez1 + 0.3), (ex1, 8.4, ez1 + 0.3), (ex1, 10.2, ez0), (ex0, 10.2, ez0)], LEAD)
    for i, (xa, xb) in enumerate(WEST_BUTTRESSES):
        top = 21.5 if i in (2, 3) else 18.6
        slab_x(xa, xb, [(50.2, FOUND), (50.2, top), (52.4, top), (52.6, top - 3.4), (56.6, top - 6.0), (57.0, top - 7.6), (61.2, 7.4), (62.0, 6.2), (62.0, FOUND)], ST, STONEB)
    with at(0, 0, 38.4):                                   # the great west window between its two turrets
        vault(0, 17.4, 25.0, 8.6, 0.0, -8.0, PL, PINKW, 14, True, False)
        rect(PL, -8.7, 8.7, 23.0, 25.0, PINKW)
        o = op(0, 13.0, 24.8, 31.6, 6.4)
        flat("glass", shape(o, 0, 10), WIN, 0.05)
        lattice(o, 0.09, 0.85)
        for q in (-1, 1):
            rect(PL, q * 2.4 - 0.4, q * 2.4 + 0.4, 24.8, 30.9, TRIM, 0.16)
        rect(PL, -6.4, 6.4, 27.4, 27.8, TRIM, 0.17)
    for cx, cz in ((10.35, 36.6), (-10.15, 36.6)):
        prism(PL, 1.9, 1.9, 24.0, 31.6, PINKW, 12, cx, cz)
        prism(PL, 2.15, 2.15, 31.2, 31.7, TRIM, 12, cx, cz)
        lat(LE, [(2.05, 31.7), (1.75, 32.8), (1.0, 33.6), (0.0, 34.0)], LEAD, 12, cx, cz)


def buttresses():
    for P in BUTTRESSES:
        xs = [p[0] for p in P]
        xin, xout = (MX0, min(xs)) if xs[0] < 0 else (MX1, max(xs))
        span = abs(xout - xin)
        sloped(P, FOUND, lambda x, z: 20.0 - 6.0 * min(abs(x - xin) / span, 1.0), ST, STONEB, ST, np.array(STONEB) * 1.05)  # noqa: B023


# ── Minarets ─────────────────────────────────────────────────────────────────
def minaret(key):
    x, z = MINARETS[key]
    K = {"NW": (3.75, 11.0, 26.5, 2.35, 44.5, 52.0, 61.0, ST, STONE), "SW": (3.75, 11.0, 26.5, 2.35, 44.5, 52.0, 61.0, ST, STONE),
         "NE": (3.7, 12.0, 17.0, 2.15, 41.0, 46.2, 54.6, ST, STONE), "SE": (3.7, 10.5, 15.0, 2.0, 41.5, 46.0, 54.5, "ladrillo", BRICK)}[key]
    hb, yb, yf, r, yc, yt, ytop, mat, c = K
    P = [(x - hb, z - hb), (x + hb, z - hb), (x + hb, z + hb), (x - hb, z + hb)]
    for a, b, L in sides(P):
        with side(a, b):
            rect(ST, -L / 2, L / 2, FOUND, yb, STONE if key != "SE" else STONEB)
            cornice(ST, -L / 2, L / 2, yb - 0.5, 0.5, 0.3, TRIM)
    deck(ST, P, yb, STONE_D)
    n = 12
    base = STONE if key != "SE" else STONEB
    prism(ST, hb * 1.0, r + 0.35, yb, yf, base, n, x, z)
    prism(ST, r + 0.55, r + 0.55, yf, yf + 0.7, TRIM, n, x, z)
    for k in range(n):                                     # the fluted shaft
        a = 2 * math.pi * k / n
        for (t0, r0), (t1, r1), s in (((a, r), (a + math.pi / n, r * 0.955), 1.0), ((a + math.pi / n, r * 0.955), (a + 2 * math.pi / n, r), 0.93)):
            p, q = (x + r0 * math.cos(t0), z + r0 * math.sin(t0)), (x + r1 * math.cos(t1), z + r1 * math.sin(t1))
            add(mat, [(p[0], yf + 0.7, p[1]), (q[0], yf + 0.7, q[1]), (q[0], yc - 1.6, q[1]), (p[0], yc - 1.6, p[1])], np.array(c) * s, (math.cos((t0 + t1) / 2), 0, math.sin((t0 + t1) / 2)))
    lat(ST, [(r, yc - 1.8), (r + 0.25, yc - 1.5), (r + 0.2, yc - 1.2), (r + 0.65, yc - 0.8), (r + 0.6, yc - 0.5), (r + 1.05, yc), (r + 1.05, yc + 1.15), (r + 0.85, yc + 1.15), (r + 0.85, yc + 0.1), (r * 0.8, yc + 0.1)], TRIM, 16, x, z)
    for k in range(16):
        with at(k * 22.5 + 11.25, x, z):
            rect(ST, -0.3, 0.3, yc + 0.25, yc + 0.95, STONE_D, (r + 1.05) * math.cos(math.pi / 16) + 0.03)
    prism(mat, r * 0.82, r * 0.82, yc, yt, c, 12, x, z)
    prism(ST, r * 0.95, r * 0.95, yt - 0.5, yt, TRIM, 12, x, z)
    prism(LE, r * 1.02, 0.06, yt, ytop, (0.43, 0.46, 0.50), 12, x, z)
    lat("gilt", [(0.1, ytop - 0.5), (0.24, ytop), (0.08, ytop + 0.3), (0.2, ytop + 0.7), (0.06, ytop + 1.0), (0.05, ytop + 1.9)], GOLD, 6, x, z)
    with at(0, x, z):
        rect("glass", -0.4, 0.4, yc + 0.1, yc + 2.0, WIN, r * 0.82 + 0.03)


# ── Tombs ────────────────────────────────────────────────────────────────────
def tomb(P, y1, R, H, centre, rows=2, mat="marmol", c=STONE, w=1.35):
    cx, cz = centre
    for a, b, L in sides(P):
        with side(a, b):
            if L > 4.5:
                k = 1 if L < 9 else 2
                us = [(i - (k - 1) / 2) * L / k * 0.9 for i in range(k)]
                al = []
                for u in us:
                    al.append(op(u, w, TY + 1.4, TY + 4.2, 0))
                    if rows > 1:
                        al.append(op(u, w, TY + 6.2, TY + 9.4, w * 0.62))
                wall(mat, -L / 2, L / 2, FOUND, y1, c, 0.0, al, n=3)
                for o in al:
                    pane(o, d=0.35, mat=mat, frame=TRIM, k=0.7, n=3)
            else:
                rect(mat, -L / 2, L / 2, FOUND, y1, c)
            cornice(mat, -L / 2, L / 2, y1 - 0.6, 0.6, 0.5, TRIM, 0.0, True)
            if rows > 1:
                cornice(mat, -L / 2, L / 2, TY + 5.2, 0.25, 0.15, TRIM)
    deck(LE, P, y1, LEAD_D)
    d = 1.9 if R > 5 else 0.9
    prism(mat, R + 0.35, R + 0.35, y1, y1 + d, c, 16, cx, cz)
    prism(mat, R + 0.75, R + 0.75, y1 + d, y1 + d + 0.35, TRIM, 16, cx, cz)
    if R > 5:
        for k in range(16):
            with at(k * 22.5 + 11.25, cx, cz):
                pane_flat(awin(0, 0.9, y1 + 0.35, y1 + 1.6), (R + 0.35) * math.cos(math.pi / 16) + 0.03, 0.15)
    D = dome_prof(R + 0.2, y1 + d + 0.35, H, 8)
    for i, (a, b) in enumerate(zip(D, D[1:])):
        mesh(LE, rev([a, b], np.array(LEAD) * (1.0 if i % 2 else 0.955), cx, cz, seg=24))
    y = y1 + d + 0.3 + H
    lat("gilt", [(0.5, y - 0.1), (0.62, y + 0.4), (0.2, y + 0.9), (0.32, y + 1.3), (0.08, y + 1.7), (0.05, y + 2.7)], GOLD, 8, cx, cz)


def portico(P, y1, n):
    """A portico of pointed arches on columns along its outer side, the second one of the ring P."""
    a, b = P[1], P[2]
    L = math.dist(a, b)
    m = np.mean(np.array(P), 0)
    if np.dot(np.array([b[1] - a[1], a[0] - b[0]]), (np.array(a) + b) / 2 - m) > 0:
        a, b = b, a
    with side(a, b):
        g = L / n
        al = [op(-L / 2 + (i + 0.5) * g, g - 0.7, TY + 0.4, y1 - 1.3, (g - 0.7) * 0.55) for i in range(n)]
        wall("marmol", -L / 2, L / 2, TY + 3.4, y1, STONE, 0.0, [op(o[0], o[1], TY + 3.4, o[3], min(o[4], o[3] - TY - 3.5)) for o in al], n=5)
        for i in range(n + 1):
            u = min(max(-L / 2 + i * g, -L / 2 + 0.35), L / 2 - 0.35)
            lat("marmol", [(0.4, TY + 0.4), (0.4, TY + 0.7), (0.27, TY + 0.9), (0.25, TY + 2.7), (0.42, TY + 3.4)], TRIM, 8, u, -0.35)
        cornice("marmol", -L / 2, L / 2, y1 - 0.5, 0.5, 0.45, TRIM, 0.0, True)
    for p, q, l in sides(P):
        with side(p, q):
            rect("marmol", -l / 2, l / 2, FOUND, TY + 0.4, STONE_D)
            rect("marmol", -l / 2, l / 2, y1 - 1.2, y1, STONE)
    deck("marmol", P, TY + 0.4, STONE_D)
    deck(LE, P, y1, LEAD)


def tombs():
    tomb(SELIM_BODY, TY + 12.6, 8.0, 6.0, (75.05, -12.4))
    portico(SELIM_PORCH, TY + 7.6, 5)
    tomb(MURAD_BODY, TY + 13.4, 8.0, 6.2, (88.55, 5.55))
    portico(MURAD_PORCH, TY + 7.8, 3)
    tomb(regular(*MEHMED_C, 10.6, 8, math.pi / 8), TY + 13.4, 8.2, 6.2, MEHMED_C)
    x0, x1, z0, z1 = MEHMED_PORCH
    portico([(x1, z0), (x0, z0), (x0, z1), (x1, z1)], TY + 7.8, 5)
    tomb(SEHZADE, TY + 7.6, 3.8, 3.0, poly_center(SEHZADE), 1, w=1.1)
    tomb(BAPTISTERY, 10.6, 6.7, 4.4, poly_center(BAPTISTERY), 2, MA, MASON, 1.6)


FOOTPRINT = [(-43.4, -57.1), (-63.6, -57.2), (-71.2, -52.0), (-74.4, -42.0), (-84.0, 26.3), (-85.5, 44.0),
             (-87.6, 68.0), (-90.7, 102.1), (-18.0, 100.8), (54.8, 97.0), (97.2, 86.0), (99.3, 50.0),
             (102.8, -43.8), (92.5, -44.3), (88.0, -45.5), (61.4, -46.0), (40.0, -47.1), (40.0, -50.8),
             (-14.2, -52.7), (-13.7, -62.8), (-36.1, -64.3), (-37.1, -57.0)]


def place(parts):
    """The precinct of the first version, sorted by material."""
    M = {"gilt": [GOLD], "water": [WATER], LE: [LEAD, LEAD_D], "hierro": [RAIL], "madera": [TRUNK], "jardin": [CYPRESS] + TREES, MA: [WALLC], "ladrillo": [BRICK_D], "glass": [WIN]}
    m = merge(parts)
    left = np.ones(len(m.f), bool)
    for mat, cols in M.items():
        hit = np.zeros(len(m.f), bool)
        for c in cols:
            hit |= np.all(np.abs(m.c[m.f] - np.array(c)).max(axis=2) < 1e-6, axis=1)
        hit &= left
        if hit.any():
            put_mesh(mat, m, hit)
        left &= ~hit
    put_mesh("marmol", m, left)


def put_mesh(mat, m, keep):
    f = m.f[keep]
    used = np.unique(f)
    k = np.full(len(m.v), -1)
    k[used] = np.arange(len(used))
    mesh(mat, Mesh(m.v[used], k[f], m.c[used]))


def main():
    for f in (annexes, aisles, nave, towers, main_dome, semi_domes, west, buttresses, tombs):
        f()
    for k in MINARETS:
        minaret(k)
    place(precinct())
    g = precinct_ground()
    mesh("suelo", g[0])
    if len(g) > 1:
        place(g[1:])
    save("Q12506", footprint=[[round(x, 1), round(z, 1)] for x, z in FOOTPRINT], freq=0.08)


if __name__ == "__main__":
    main()
