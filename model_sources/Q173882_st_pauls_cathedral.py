"""
St Paul's Cathedral, London (Q173882) — the cathedral and its churchyard, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Sir Christopher Wren (1632–1723), 1675–1710 (the west towers finished 1708, the dome 1710).
Public domain.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 369161987 (the whole outline, 156.6 m from the west steps of the portico to the apse,
  86.5 m across the transept porches) and its building:parts. The long sides of the nave, the transepts and the
  crossing all run at 84.0° / 264.0° (the min-rectangle of the outline says 73.2°, but that rectangle is skewed
  by the west towers; every long wall of the parts is at 84.0° ± 0.3°), so the west front faces 264.0°.
  The origin is the centre of the dome (the circle of the 32 mapped peristyle columns), 51.5137868 −0.0983105.
- The body: relation 9235275 (the outline of the two-storey walls, 31 m, with every projection of the paired
  pilasters), drawn symmetric about the axis from its south half (OSM is within ±0.7 m of symmetric).
  Behind its upper storey (a screen wall, as Wren built it to hide the buttresses) the aisle roofs at 22 m
  (ways 664669344…52); the nave and choir under a low lead roof 31–35 m (664642004) ending in the apse, the
  transepts 31–35 m (398708101), their pediments to 35.5 m (664647541/664646817), the semicircular porches of
  six columns (the 12 column parts 664648687… and 1147334230…, 0–15 m, r 6.5 m) with their half-domes to
  ~22 m (399171088/89) and steps (664646814/18).
- The west front: the two towers (ways 1221646873/74, 13.9 m square; parts 664630391/95/88/89/87: 41, 52, 61,
  65, 68 m), the portico of six pairs of Corinthian columns below (0–15 m, at 85.8 m from the dome) and four
  pairs of Composite columns above (0–30 m parts), the pediment to 36 m (664642006), the floor of the portico
  2.5 m (664659207) and the 14 steps down to the churchyard (ways 126465541 and 227235615), the side walls
  (664659180/85).
- The dome: the plain drum 31–41 m, r 20.5 m (61381786); the 32 columns of the peristyle 41–52 m at r 19.7 m
  with the 8 filled bays (the parts 664529613… and 664533509…); the entablature and the Stone Gallery 52–56 m,
  r 20.8 m (398708092); the attic 41–66 m, r 16.7 m (398708095); the lead dome 66–85 m, r 16.0 m (664613340);
  the Golden Gallery 83–86 m (664613341); the lantern 86–95 m (398708100), its little dome to 102 m
  (664613339), the finial (398708094), the golden ball and the cross to 111 m (664613338, 664534351).
  Wikipedia: the cross at 365 ft (111 m), the parapet of the walls about 110 ft (33.5 m), the Stone Gallery
  at 53 m and the Golden Gallery at 85 m.
- Heights of the orders measured on «St Pauls Cathedral from West - Feb 2007.jpg» (frontal, scaled by the
  54.8 m of the west front between the towers): plinth to 2.5 m, the lower order to 14.3 m, its entablature to
  17.2 m, the upper order to 28.6 m, the cornice at 31 m and the balustrade to 33 m; the pediment to 36.5 m.
- The churchyard: OpenStreetMap ways 1367424158 (St Paul's Churchyard), the lawns 1216264601…05, 1216260993,
  172652485, 1216009119/20, the railing 1373331437, Queen Anne's statue (way 629776387, the 1886 copy by
  Richard Belt of Francis Bird's group of 1712), St Paul's Cross (node 1163955070) and the mapped trees
  (London planes and other broadleaved trees; heights not mapped: 12–20 m from the photos).
Colours: Portland stone, lead roofs and dome, the gilded ball, cross and tower finials, the grey paving and the
grass of the churchyard.

Axes (docs/MODEL_SPEC.md): +Y up, the west front faces +Z (264.0°), +X points to 174.0° (south).
y = 0 is the churchyard at the foot of the west steps.

    python model_sources/Q173882_st_pauls_cathedral.py   -> models/Q173882/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403

AS, ST, SC, PB, GL, IR, GR = "sillares", "stone", "plaster", "lead", "glass", "hierro", "losas"
STONE, LIGHT, SHADE, DEEP = (0.80, 0.785, 0.735), (0.875, 0.86, 0.81), (0.68, 0.665, 0.62), (0.50, 0.485, 0.45)
CARVE, OCHRE = (0.87, 0.85, 0.80), (0.76, 0.66, 0.47)          # the ochre plaster of the filled bays of the peristyle
LEAD, LEAD_D, ROOF = (0.60, 0.63, 0.665), (0.47, 0.50, 0.54), (0.50, 0.53, 0.56)
PANE, IRON, GOLD, WOOD = (0.15, 0.165, 0.19), (0.10, 0.10, 0.11), (0.80, 0.63, 0.26), (0.20, 0.15, 0.12)
PAVE, SETT, GRASS, MARBLE = (0.62, 0.605, 0.57), (0.52, 0.505, 0.48), (0.33, 0.50, 0.22), (0.90, 0.89, 0.86)

FOUND = -3.0
Y_PL, Y_LC, Y_LE, Y_UB, Y_UC, Y_COR, Y_BAL = 2.5, 14.3, 17.2, 18.3, 28.6, 31.0, 33.0
Y_AISLE = 22.0
Z_WALL, Z_COL = 77.4, 85.8

BODY_HALF = [
    (14.38, 77.45), (14.37, 73.85), (13.76, 73.86), (13.75, 70.56), (17.14, 70.54), (17.14, 71.16), (23.97, 71.13),
    (23.97, 70.52), (27.59, 70.5), (27.58, 54.06), (26.91, 54.04), (26.92, 53.51), (22.9, 53.45), (22.88, 53.9),
    (19.62, 53.86), (19.62, 53.32), (18.87, 53.32), (18.98, 46.77), (19.54, 46.78), (19.61, 42.58), (18.96, 42.57),
    (19.08, 35.76), (19.51, 35.77), (19.56, 32.49), (19.05, 32.48), (19.16, 25.55), (19.73, 25.58), (19.77, 24.81),
    (21.94, 24.91), (21.91, 25.61), (25.08, 25.75), (25.12, 24.9), (25.9, 24.93), (26.04, 21.66), (25.2, 21.63),
    (25.3, 19.41), (25.87, 19.44), (25.9, 18.67), (32.52, 18.96), (32.5, 19.39), (36.3, 19.56), (36.35, 18.6),
    (37.03, 18.64), (37.05, 17.98), (37.72, 18.01), (37.9, 13.82), (37.28, 13.79), (37.44, 9.09), (38.21, 9.1),
    (38.22, -9.39), (37.33, -9.39), (37.35, -13.66), (37.95, -13.66), (37.95, -18.15), (37.22, -18.14),
    (37.23, -18.58), (36.46, -18.59), (36.44, -18.92), (32.58, -18.92), (32.58, -18.26), (25.84, -18.25),
    (25.84, -19.03), (25.24, -19.04), (25.24, -20.94), (25.72, -20.95), (25.72, -24.6), (25.14, -24.61),
    (25.14, -25.22), (21.67, -25.22), (21.67, -24.57), (19.64, -24.56), (19.64, -25.29), (18.89, -25.29),
    (18.89, -32.08), (19.4, -32.08), (19.4, -35.7), (18.89, -35.69), (18.88, -42.77), (19.4, -42.77), (19.4, -46.38),
    (18.88, -46.37), (18.88, -52.85), (19.53, -52.85), (19.53, -56.48), (18.97, -56.48), (18.97, -59.02),
    (19.47, -59.02), (19.47, -62.97), (18.81, -62.97), (18.81, -63.25), (17.6, -63.25), (17.6, -63.63),
    (13.62, -63.63), (13.62, -62.88), (9.58, -62.88), (8.77, -63.58), (8.31, -65.23), (7.36, -66.69), (6.38, -67.63),
    (5.2, -68.6), (3.23, -69.6), (1.67, -69.85), (0.0, -69.9)]

INNER_HALF = [(0.0, 77.0), (13.2, 77.0), (13.2, 69.9), (26.4, 69.9), (26.4, 52.3), (17.8, 52.3), (17.8, 26.7),
              (24.0, 26.7), (24.0, 17.6), (36.6, 17.6), (36.6, -17.5), (24.0, -17.5), (24.0, -24.0), (17.8, -24.0),
              (17.8, -61.8), (8.6, -61.8), (7.4, -64.3), (5.4, -66.6), (2.9, -68.2), (0.0, -68.7)]

PRECINCT = [(-40.0, 121.0), (-20.0, 124.0), (10.0, 124.0), (27.0, 121.0), (31.4, 82.0), (36.0, 64.0), (44.0, 30.0),
            (44.0, -18.0), (42.3, -26.4), (39.3, -60.7), (41.0, -87.7), (19.6, -86.2), (-25.5, -84.9), (-23.6, -103.0),
            (-30.3, -97.5), (-37.9, -95.2), (-54.2, -93.7), (-56.9, -88.6), (-59.6, -88.5), (-61.2, -51.2),
            (-62.0, 14.9), (-45.0, 15.3), (-44.0, 60.0), (-43.0, 100.0)]
LAWNS = [
    # way/1216264604
    [(-18.4, -58.5), (-28.1, -58.5), (-30.5, -57.8), (-32.2, -56.1), (-34.8, -51.4), (-37.7, -49.4), (-37.6, -45.1),
     (-38.6, -43.0), (-41.5, -40.4), (-44.7, -39.7), (-46.7, -39.9), (-48.2, -37.0), (-49.1, -31.3), (-47.5, -12.8),
     (-42.3, -14.9), (-37.7, -14.9), (-37.7, -17.7), (-36.0, -18.3), (-36.0, -18.8), (-32.1, -18.7), (-32.1, -18.1),
     (-25.2, -18.0), (-25.2, -18.7), (-24.7, -18.7), (-24.6, -20.8), (-25.2, -20.8), (-25.0, -24.4), (-24.6, -24.4),
     (-24.6, -25.2), (-18.8, -24.6), (-18.8, -25.3), (-18.1, -25.3), (-18.2, -32.0), (-19.1, -32.0), (-19.1, -35.9),
     (-18.4, -35.9), (-18.5, -42.5), (-19.1, -42.5), (-19.1, -45.9), (-18.5, -45.9), (-18.5, -52.6), (-19.1, -52.6)],
    # way/1216264605
    [(-50.6, -14.8), (-50.9, 3.3), (-49.4, 8.6), (-45.2, 15.3), (-62.0, 14.9), (-61.2, -51.2), (-59.6, -88.5),
     (-56.9, -88.6), (-49.3, -80.0), (-47.9, -76.0), (-49.7, -70.1), (-50.8, -63.3), (-50.2, -58.9), (-48.4, -53.8),
     (-50.4, -52.2), (-51.8, -50.0), (-52.4, -47.5), (-52.0, -45.0), (-49.7, -41.6), (-51.4, -33.6), (-51.6, -27.8)],
    # way/1216264603
    [(-30.4, -71.3), (-29.6, -67.6), (-29.7, -61.9), (-32.4, -59.0), (-35.9, -53.7), (-38.8, -51.6), (-41.8, -54.0),
     (-46.0, -54.6), (-48.5, -62.1), (-48.6, -64.0), (-45.3, -77.1), (-46.2, -79.5), (-45.7, -80.5), (-44.0, -81.2),
     (-41.6, -80.4), (-33.2, -74.3)],
    # way/1216264602
    [(19.6, -68.6), (14.3, -70.0), (6.7, -74.4), (1.7, -75.7), (-4.8, -74.9), (-10.8, -71.6), (-17.1, -69.4),
     (-26.9, -69.0), (-32.1, -77.0), (-54.3, -90.5), (-54.2, -93.7), (-37.9, -95.2), (-30.3, -97.5), (-23.6, -103.0),
     (-25.5, -84.9), (19.6, -86.2)],
    # way/1216264601
    [(44.1, -24.0), (44.7, -18.7), (37.2, -18.1), (36.5, -18.9), (32.6, -18.9), (32.6, -18.2), (25.9, -18.2),
     (25.9, -19.0), (25.2, -19.0), (25.7, -24.6), (25.1, -24.6), (25.1, -25.2), (21.7, -25.2), (21.7, -24.5),
     (19.6, -24.5), (19.6, -25.2), (18.9, -25.2), (19.4, -35.6), (18.9, -35.6), (19.4, -46.3), (18.9, -46.3),
     (18.9, -52.7), (19.5, -52.7), (19.0, -58.9), (19.5, -58.9), (19.5, -62.5), (23.4, -61.0), (25.2, -59.5),
     (27.8, -55.8), (28.2, -53.3), (27.9, -48.0), (26.9, -39.9), (28.3, -34.4), (30.4, -31.6), (35.5, -26.7),
     (37.6, -25.5)],
    # way/1216260993
    [(42.3, -26.4), (38.5, -27.5), (33.0, -31.5), (31.6, -33.0), (29.2, -38.1), (29.0, -41.7), (30.4, -57.6),
     (31.3, -59.5), (33.7, -61.0), (37.9, -60.5)],
    # way/172652485
    [(22.0, -87.0), (21.7, -67.9), (29.3, -65.8), (38.7, -64.5), (41.0, -87.7)],
    # way/1216009119
    [(32.0, 40.3), (31.2, 45.0), (33.9, 46.5), (33.1, 47.8), (30.0, 46.3), (27.2, 48.7), (27.9, 51.5), (26.6, 51.9),
     (25.5, 49.0), (21.2, 48.5), (19.3, 50.9), (19.2, 52.1), (26.9, 52.2), (27.7, 52.6), (27.6, 53.5), (33.7, 54.4),
     (36.9, 32.2), (28.1, 31.0), (27.6, 34.4), (28.2, 34.4), (29.4, 32.5), (30.6, 33.1), (29.1, 35.6), (30.7, 38.7),
     (31.8, 39.0), (34.4, 38.3), (34.8, 39.7)],
    # way/1216009120
    [(23.6, 34.3), (23.2, 34.3), (22.4, 31.6), (21.2, 31.8), (21.8, 34.9), (20.0, 36.2), (20.1, 31.6), (19.6, 31.5),
     (19.6, 29.6), (24.0, 30.4)],
]
FLOWERBEDS = [
    [(42.3, -26.4), (43.7, -26.6), (40.9, -45.9), (39.3, -60.7), (37.9, -60.5), (39.6, -45.8)],      # way/1216260994
    [(43.5, 33.9), (41.3, 50.7), (39.8, 58.8), (37.4, 67.8), (32.9, 81.4), (32.5, 81.5), (33.8, 76.7), (33.6, 71.2),
     (34.1, 67.5), (35.2, 64.5), (36.6, 60.9), (38.1, 55.5), (39.4, 48.4), (40.6, 40.1), (41.7, 33.6)],  # way/60206800
]
RAILING = [(-38.4, 15.2), (-45.2, 15.3), (-50.5, 15.2), (-62.0, 14.9), (-62.2, 0.3), (-61.8, -15.0), (-61.2, -51.2),
           (-59.6, -88.5), (-56.9, -88.6), (-54.3, -90.5), (-54.2, -93.7), (-37.9, -95.2), (-30.3, -97.5),
           (-23.6, -103.0)]                                    # way/1373331437
TREES = [  # (x, z, kind) — OSM natural=tree nodes inside the churchyard
    (-52.0, -38.1, "b"), (-52.9, -23.5, "b"), (-54.1, -11.7, "b"), (-50.5, -64.6, "b"), (-54.9, -80.3, "b"),
    (-47.5, -93.5, "b"), (-38.3, -92.5, "b"), (-37.0, -98.5, "b"), (-33.6, -67.4, "n"), (-31.3, -39.4, "b"),
    (-34.0, -24.2, "b"), (-42.7, -20.0, "b"), (-19.0, -79.9, "b"), (-9.0, -79.5, "b"), (-2.3, -80.1, "b"),
    (-27.6, -101.1, "b"), (39.4, -56.1, "b"), (38.9, 57.5, "b"), (41.8, 39.3, "b"), (-40.7, 71.1, "p"),
    (-40.7, 90.2, "b"), (-39.5, 97.4, "b"), (-38.4, 109.7, "b"), (-35.3, 120.1, "b")]
QUEEN_ANNE = (0.0, 113.0)          # way/629776387, railing r 3.7 m
PAULS_CROSS = (-44.8, -47.3)       # node/1163955070



BODY = BODY_HALF + [(-x, z) for x, z in reversed(BODY_HALF) if x > 0.01]
INNER = INNER_HALF + [(-x, z) for x, z in reversed(INNER_HALF) if x > 0.01]
TOWER = [(-6.95, 6.9), (-3.35, 6.9), (-3.35, 6.1), (3.3, 6.1), (3.3, 6.9), (6.95, 6.9), (6.95, 3.4), (6.25, 3.4), (6.25, -3.6), (6.95, -3.6),
         (6.95, -7.0), (3.3, -7.0), (3.3, -6.4), (-3.5, -6.4), (-3.5, -7.0), (-6.95, -7.0), (-6.95, -3.7), (-6.35, -3.7), (-6.35, 3.4), (-6.95, 3.4)]
TOWER_C = (20.75, 77.4)
R = np.random.default_rng(1710)


# ── The two orders ───────────────────────────────────────────────────────────
def entablature(ring_, y0, y1, out, mod=True, skip=(), step=1.15):
    """Architrave, garlanded frieze and cornice round a plan, with its modillions."""
    h = y1 - y0
    mould(ST, ring_, [(0.16, y0), (0.16, y0 + 0.30 * h), (0.28, y0 + 0.34 * h), (0.12, y0 + 0.36 * h), (0.12, y0 + 0.64 * h), (0.3, y0 + 0.70 * h), (out * 0.88, y0 + 0.78 * h),
                      (out * 0.88, y0 + 0.88 * h), (out, y0 + 0.94 * h), (out, y1), (0.0, y1 + 0.04)],
          [LIGHT, LIGHT, SHADE, STONE, SHADE, SHADE, LIGHT, LIGHT, LIGHT, SHADE], skip=skip)
    if mod:
        for a, b, L in sides(ring_):
            if L < 1.2:
                continue
            with side(a, b):
                n = max(1, int(L / step))
                for k in range(n):
                    x = -L / 2 + (k + 0.5) * L / n
                    bx(ST, x - 0.2, x + 0.2, y0 + 0.62 * h, y0 + 0.77 * h, 0.12, out * 0.8, LIGHT, "xXZ")


def parapet(L, y0, y1, w=0.0, step=0.62):
    """The balustrade over the cornice, with its solid dies."""
    bx(ST, -L / 2, L / 2, y0, y0 + 0.35, w - 0.55, w, LIGHT, "zZY"); bx(ST, -L / 2, L / 2, y1 - 0.28, y1, w - 0.62, w + 0.08, LIGHT, "zZYy")
    if L < 2.5:
        bx(ST, -L / 2, L / 2, y0 + 0.35, y1 - 0.28, w - 0.5, w - 0.04, STONE, "zZ"); return
    n = max(1, int(round(L / 6.0))); g = L / n
    for i in range(n):
        a = -L / 2 + i * g
        for p in ((a, a + 0.45), (a + g - 0.45, a + g)):
            bx(ST, p[0], p[1], y0 + 0.35, y1 - 0.28, w - 0.52, w - 0.03, STONE, "xXzZ")
        m = max(1, int((g - 0.9) / step))
        for k in range(m):
            x = a + 0.45 + (k + 0.5) * (g - 0.9) / m
            prism(ST, 0.15, 0.09, y0 + 0.35, y1 - 0.28, LIGHT, 4, x, w - 0.28, caps="")


def swag(u, y, w, wd, d=0.6):
    P = [(u - wd / 2 + wd * t, y - d * math.sin(math.pi * t), w + 0.12) for t in np.linspace(0, 1, 5)]
    skin(SC, P, [0.1, 0.2, 0.26, 0.2, 0.1], CARVE, 4)


LOW, UPP = lambda u: op(u, 2.5, 4.4, 10.7, 1.25), lambda u: op(u, 1.35, 20.7, 24.3, 0.675)      # noqa: E731


def bay_lower(u):
    o = LOW(u)
    recess(AS, o, 0.7, SHADE, PANE, pmat=GL, n=5)
    band(ST, o, 0.38, LIGHT, 0.16, n=5)
    bx(ST, u - 1.75, u + 1.75, 4.0, 4.4, 0, 0.32, LIGHT, "xXZYy")
    for q in (-0.42, 0.42):
        rect(IR, u + q - 0.04, u + q + 0.04, 4.4, 10.4, IRON, -0.66)
    for y in np.arange(5.4, 10.3, 1.0):
        rect(IR, u - 1.25, u + 1.25, y, y + 0.06, IRON, -0.655)
    bx(SC, u - 0.32, u + 0.32, 10.5, 11.6, 0, 0.42, CARVE, "xXZYy")                # the cherub's head on the keystone
    for s in (-1, 1):
        swag(u + s * 1.15, 11.7, 0.0, 1.6, 0.5)
    bx(ST, u - 1.35, u + 1.35, 2.9, 3.7, 0, 0.1, LIGHT, "xXZYy")


def bay_upper(u):
    """Wren's aedicules on the screen walls: a niche between columns under a pediment, a small window in its pedestal."""
    o = UPP(u)
    recess(AS, o, 0.5, SHADE, SHADE, pmat=ST, n=4)
    rect(GL, u - 0.62, u + 0.62, 18.75, 19.75, PANE, 0.05)
    band(ST, op(u, 1.24, 18.75, 19.75, 0), 0.2, LIGHT, 0.12)
    bx(ST, u - 1.85, u + 1.85, 20.0, 20.3, 0, 0.55, LIGHT, "xXZYy")
    for s in (-1, 1):
        x = u + s * 1.3
        bx(ST, x - 0.32, x + 0.32, 20.3, 20.65, 0, 0.5, LIGHT, "xXZY")
        prism(ST, 0.24, 0.2, 20.65, 24.6, LIGHT, 8, x, 0.24, caps="")
        bx(SC, x - 0.3, x + 0.3, 24.55, 25.0, 0, 0.52, CARVE, "xXZ")
    bx(ST, u - 1.75, u + 1.75, 25.0, 25.5, 0, 0.55, LIGHT, "xXZy")
    for s in (-1, 1):
        add(ST, [(u + s * 2.0, 25.5, 0.66), (u, 26.75, 0.66), (u, 27.05, 0.66), (u + s * 2.0, 25.8, 0.66)], LIGHT, (0, 0, 1))
        add(ST, [(u + s * 2.0, 25.8, 0.66), (u, 27.05, 0.66), (u, 27.05, 0), (u + s * 2.0, 25.8, 0)], LIGHT, (s * 0.6, 1, 0))
        add(ST, [(u + s * 2.0, 25.5, 0.66), (u, 26.75, 0.66), (u, 26.75, 0), (u + s * 2.0, 25.5, 0)], SHADE, (0, -1, 0))
    flat(ST, [(u - 2.0, 25.5), (u + 2.0, 25.5), (u, 26.75)], STONE, 0.3)


def pil(u, w, low=True, upp=True):
    if low:
        pilaster(ST, u, Y_PL, Y_LC, w, 0.2, LIGHT, order="corinthian", cmat=SC, cc=CARVE)
    if upp:
        pilaster(ST, u, Y_UB, Y_UC, w * 0.93, 0.18, LIGHT, order="corinthian", cmat=SC, cc=CARVE)


def facade(a, b, L, low=True, upp=True):
    """One side of the plan: rusticated wall, pilasters on the piers, windows in the bays."""
    with side(a, b):
        us = []
        if L >= 4.8:
            nb = max(1, int(round(L / 7.0))); bw = L / nb
            us = [-L / 2 + bw * (k + 0.5) for k in range(nb)]
        wall(AS, -L / 2, L / 2, Y_PL, Y_LC + 0.1, STONE, 0.0, [LOW(u) for u in us] if low else [], 5)
        wall(AS, -L / 2, L / 2, Y_LE, Y_UC + 0.1, STONE, 0.0, [UPP(u) for u in us] if upp else [], 4)
        if 2.4 <= L < 4.8:
            for q in (-0.23, 0.23):
                pil(q * L, min(1.05, L * 0.3), low, upp)
        for i, u in enumerate(us):
            if low:
                bay_lower(u)
            if upp:
                bay_upper(u)
            if i:
                for q in (-0.75, 0.75):
                    pil(u - bw / 2 + q, 0.95, low, upp)


def plinth(ring_, skip=()):
    mould(AS, ring_, [(0.55, FOUND), (0.55, 1.1), (0.35, 1.3), (0.35, 2.1), (0.12, 2.4), (0.0, Y_PL)], [SHADE, SHADE, STONE, LIGHT, LIGHT], skip=skip)
    mould(ST, ring_, [(0.0, Y_LE), (0.14, Y_LE + 0.02), (0.14, Y_UB - 0.2), (0.0, Y_UB)], [LIGHT, LIGHT, LIGHT], skip=skip)


def body():
    S = list(sides(BODY))
    mid = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b, L in S]
    plinth(BODY)
    entablature(BODY, Y_LC, Y_LE, 0.75, step=1.3); entablature(BODY, Y_UC, Y_COR, 0.85, step=1.3)
    for (a, b, L), m in zip(S, mid):
        west = m[1] > 70
        tr = abs(m[0]) > 37.5 and abs(m[1]) < 7.5
        if west:
            with side(a, b):
                rect(AS, -L / 2, L / 2, Y_PL, Y_COR, STONE)
            continue
        facade(a, b, L, not tr, not tr)
        with side(a, b):
            if not tr:
                parapet(L, Y_COR, Y_BAL)
            else:
                transept_end(L)
    loop(ST, INNER, Y_AISLE - 0.2, INNER, Y_COR, SHADE, "in")
    deck(ST, BODY, Y_COR + 0.03, LIGHT, holes=[INNER])
    deck(PB, INNER, Y_AISLE, ROOF)
    for z in (34.1, 44.7, -33.9, -44.6, -54.7):                                   # Wren's hidden flying buttresses over the aisles
        for s in (-1, 1):
            for q in (-0.6, 0.6):
                add(ST, [(s * 8.0, 29.5, z + q), (s * 17.8, 25.0, z + q), (s * 17.8, Y_AISLE, z + q), (s * 13, Y_AISLE, z + q), (s * 8.0, 27, z + q)], SHADE, (0, 0, q))
            add(ST, [(s * 8.0, 29.5, z - 0.6), (s * 17.8, 25.0, z - 0.6), (s * 17.8, 25.0, z + 0.6), (s * 8.0, 29.5, z + 0.6)], STONE, (s * 0.4, 1, 0))


def transept_end(L):
    """The wall behind the porch: the great door between reliefs, the tall window above it, the pediment with the phoenix."""
    rect("madera", -1.9, 1.9, Y_PL, 9.6, WOOD, 0.05); band(ST, op(0, 3.8, Y_PL, 9.6, 0), 0.55, LIGHT, 0.3)
    cornice(ST, -3.0, 3.0, 10.3, 0.5, 0.6, LIGHT, 0, True)
    for u in (-0.95, 0.95):
        for y in (3.0, 5.2, 7.4):
            rect("madera", u - 0.65, u + 0.65, y, y + 1.8, np.array(WOOD) * 1.5, 0.08)
    o = op(0, 4.0, 19.0, 27.4, 1.3)
    flat(GL, shape(o, 0, 6), PANE, 0.06); band(ST, o, 0.5, LIGHT, 0.3, foot=True, n=6)
    for u in (-1, 0, 1):
        rect(IR, u - 0.05, u + 0.05, 19.0, 26.7, IRON, 0.09)
    for y in np.arange(20.2, 27, 1.2):
        rect(IR, -2, 2, y, y + 0.07, IRON, 0.095)
    for s in (-1, 1):
        for q in (4.0, 5.6, 8.2):
            if q + 0.5 < L / 2:
                pil(s * q, 0.95, False)
        swag(s * 2.6, 28.1, 0.05, 1.8, 0.5)
    pediment(ST, 9.7, Y_COR, 35.6, LIGHT, out=0.9, h=0.95, n=11, cmat=ST)
    disc(SC, 0, 32.85, 1.35, CARVE, 0.12, 14)
    skin(SC, [(0, 32.0, 0.3), (0, 32.9, 0.45), (0, 33.7, 0.35)], [0.35, 0.4, 0.15], CARVE, 5)
    for s in (-1, 1):
        for k in range(4):
            limb(SC, (s * 0.2, 32.7 + 0.12 * k, 0.3), (s * (1.9 - 0.25 * k), 32.7 + 0.35 * k, 0.2), 0.16, 0.08, CARVE, 4)
        add(PB, [(s * 9.7, Y_COR, 0.9), (0, 35.6, 0.9), (0, 35.6, -2.4), (s * 9.7, Y_COR, -2.4)], ROOF, (s, 2, 0))
    add(ST, [(-9.7, Y_COR, -2.4), (9.7, Y_COR, -2.4), (0, 35.6, -2.4)], SHADE, (0, 0, -1))
    for u, h, y in ((0, 3.5, 35.4), (-9.2, 3.1, Y_COR + 1.0), (9.2, 3.1, Y_COR + 1.0)):
        bx(ST, u - 0.6, u + 0.6, y - 1.0, y + 0.3, -0.75, 0.55, LIGHT, "xXzZY")
        figure(SC, u, y + 0.3, -0.1, h, CARVE, 0, 4 if u < 0 else -4, robe=True, la=((0.2, 0.68, 0.1), (0.3, 0.86, 0.12)))


def roofs():
    """The high vessels behind the screen walls, seen from the air: clerestory windows and low lead roofs."""
    def vessel(hw, z0, z1):
        for s in (-1, 1):
            with side((s * hw, -s * 0 + (z1 if s > 0 else z0)), (s * hw, z0 if s > 0 else z1)):
                L = z1 - z0
                rect(ST, -L / 2, L / 2, Y_AISLE - 0.3, Y_COR, STONE)
                cornice(ST, -L / 2, L / 2, Y_COR - 0.5, 0.6, 0.45, LIGHT)
                n = int(L / 7)
                for k in range(n):
                    o = op(-L / 2 + (k + 0.5) * L / n, 2.6, 25.6, 29.6, 1.1)
                    flat(GL, shape(o, 0, 4), PANE, 0.04); band(ST, o, 0.25, LIGHT, 0.1, foot=True)
            q = hw + 0.5
            add(PB, [(s * q, Y_COR + 0.1, z0), (s * q, Y_COR + 0.1, z1), (0, 35.0, z1), (0, 35.0, z0)], ROOF, (s, 2, 0))
            for z in np.arange(z0 + 1.6, z1, 2.4):                                 # the rolls of the lead
                y = lambda x: 35.0 - (35.0 - Y_COR - 0.1) * x / q + 0.09               # noqa: E731
                add(PB, [(s * q, y(q), z), (s * q, y(q), z + 0.16), (0, y(0), z + 0.16), (0, y(0), z)], LEAD_D, (s, 2, 0))
    vessel(8.2, 23.0, 84.0); vessel(8.2, -62.0, -23.0)
    with at(90):
        vessel(8.1, 23.0, 36.4)
    with at(-90):
        vessel(8.1, 23.0, 36.4)
    arc = [(x, z) for x, z in BODY_HALF if z < -62.5]                              # the apse with its half cone
    arc = [(8.7, -62.0)] + [(x * 0.97, z + 0.25) for x, z in arc] + [(-x * 0.97, z + 0.25) for x, z in reversed(arc) if x > 0.01] + [(-8.7, -62.0)]
    for p, q in zip(arc, arc[1:]):
        add(PB, [(p[0], Y_COR + 0.2, p[1]), (q[0], Y_COR + 0.2, q[1]), (0, 35.0, -62.0)], ROOF, (0, 1, 0))
    K = [(23.7, 23.7), (23.7, -23.7), (-23.7, -23.7), (-23.7, 23.7)]                  # the crossing, a square block under the drum
    mould(ST, K, [(0, Y_AISLE - 0.3), (0, Y_COR - 0.4), (0.4, Y_COR), (0.4, Y_COR + 0.4), (0, Y_COR + 0.5)], [STONE, SHADE, LIGHT, LIGHT])
    mesh(PB, lathe([(33.5, Y_COR + 0.5), (29.0, 32.6)], ROOF, 4).R(0, math.pi / 4, 0)); deck(PB, [(20.5, 20.5), (20.5, -20.5), (-20.5, -20.5), (-20.5, 20.5)], 32.6, ROOF)
    W = [(26.4, 53.6), (26.4, 70.5), (13.6, 70.5), (13.6, 77.0), (-13.6, 77.0), (-13.6, 70.5), (-26.4, 70.5), (-26.4, 53.6)]
    loop(ST, W, Y_AISLE - 0.3, W, Y_COR + 0.3, STONE, "out"); deck(PB, W, Y_COR + 0.3, ROOF)
    for s in (-1, 1):
        hip(PB, [(s * 20.2 + 5.8, 54.5), (s * 20.2 + 5.8, 69.8), (s * 20.2 - 5.8, 69.8), (s * 20.2 - 5.8, 54.5)], Y_COR + 0.35, 1.6, ROOF)


# ── The dome ─────────────────────────────────────────────────────────────────
R_DRUM, R_COL, R_IN, R_DOME = 20.5, 19.7, 16.7, 16.0


def dome():
    lat(AS, [(R_DRUM, Y_COR), (R_DRUM, 40.0)], STONE, 64)
    lat(ST, [(R_DRUM, 39.9), (R_DRUM + 0.5, 40.3), (R_DRUM + 0.5, 40.9), (R_IN, 41.0)], LIGHT, 64)
    lat(ST, [(R_DRUM, 35.9), (R_DRUM + 0.22, 36.0), (R_DRUM + 0.22, 36.4), (R_DRUM, 36.5)], LIGHT, 64)
    for k in range(8):
        for q in (-5.2, 5.2):
            with at(45 * k + 22.5 + q):
                rect(GL, -0.7, 0.7, 33.0, 34.8, PANE, R_DRUM + 0.05); band(ST, op(0, 1.4, 33.0, 34.8, 0), 0.22, LIGHT, R_DRUM + 0.12, foot=True)
    lat(AS, [(R_IN, 41.0), (R_IN, 52.4)], STONE, 64)
    for k in range(32):                                                          # the peristyle
        with at(5.625 + 11.25 * k):
            with at(0, 0, R_COL):
                column(ST, 0, 0, 41.0, 52.0, 0.66, LIGHT, "corinthian", 10, cmat=SC, cc=CARVE)
        with at(11.25 * k):
            if k % 4 == 2:                                                         # the eight filled bays with their niches
                w0, w1 = R_IN - 0.2, R_COL + 0.1
                o = op(0, 1.5, 43.6, 48.6, 0.75)
                with at(0, 0, w1):
                    wall(SC, -1.45, 1.45, 41.0, 52.0, OCHRE, 0, [o], 4)
                    recess(SC, o, 0.7, OCHRE, np.array(OCHRE) * 0.72, pmat=SC); band(ST, o, 0.24, LIGHT, 0.1)
                    bx(ST, -1.2, 1.2, 43.1, 43.6, 0, 0.3, LIGHT, "xXZYy"); rect(ST, -0.9, 0.9, 49.8, 50.9, LIGHT, 0.08); swag(0, 51.4, 0.05, 1.8, 0.4)
                bx(AS, -1.45, 1.45, 41.0, 52.0, w0, w1, STONE, "xX")
            else:
                with at(0, 0, R_IN):
                    rect(GL, -0.85, 0.85, 42.2, 46.8, PANE, 0.05); band(ST, op(0, 1.7, 42.2, 46.8, 0), 0.26, LIGHT, 0.16, foot=True)
                    rect(IR, -0.04, 0.04, 42.2, 46.8, IRON, 0.08)
                    for y in (43.4, 44.5, 45.6):
                        rect(IR, -0.85, 0.85, y, y + 0.06, IRON, 0.085)
                    disc(GL, 0, 48.9, 0.6, PANE, 0.05, 10)
                    ring(ST, 0, 48.9, 0.6, 0.85, LIGHT, 0.12, 10)
    lat(ST, [(R_IN, 51.9), (R_COL + 0.6, 52.0), (R_COL + 0.6, 52.8), (R_COL + 0.72, 52.85), (R_COL + 0.72, 53.3), (R_COL + 0.95, 53.4), (R_COL + 1.5, 53.7),
             (R_COL + 1.5, 54.05), (R_IN, 54.1)], LIGHT, 64)
    for k in range(128):
        with at(360 * k / 128):
            bx(ST, -0.17, 0.17, 53.25, 53.66, R_COL + 0.6, R_COL + 1.3, LIGHT, "xXZ")
    rb = 20.55                                                                    # the Stone Gallery
    lat(ST, [(rb + 0.2, 54.0), (rb + 0.2, 54.4), (rb - 0.4, 54.4)], LIGHT, 64); lat(ST, [(rb - 0.4, 55.5), (rb + 0.25, 55.5), (rb + 0.25, 55.8), (rb - 0.4, 55.8), (rb - 0.4, 55.5)], LIGHT, 64)
    for k in range(32):
        with at(5.625 + 11.25 * k):
            bx(ST, -0.5, 0.5, 54.4, 55.5, rb - 0.35, rb + 0.18, STONE, "xXzZ")
        for j in range(5):
            with at(5.625 + 11.25 * (k + (j + 1) / 6)):
                bx(ST, -0.13, 0.13, 54.4, 55.5, rb - 0.2, rb + 0.05, LIGHT, "xXzZ")
    # the attic: square windows between pilasters
    H = R_IN * math.tan(math.pi / 32)
    for k in range(32):
        with at(11.25 * k):
            with at(0, 0, R_IN):
                o = op(0, 1.35, 58.8, 60.7, 0)
                wall(AS, -H, H, 54.1, 64.4, STONE, 0, [o])
                recess(ST, o, 0.5, SHADE, PANE, pmat=GL); band(ST, o, 0.24, LIGHT, 0.12, foot=True)
                rect(ST, -0.95, 0.95, 61.8, 63.0, LIGHT, 0.06)
        with at(5.625 + 11.25 * k):
            bx(ST, -0.42, 0.42, 57.2, 64.3, R_IN - 0.2, R_IN + 0.35, LIGHT, "xXZ")
    lat(ST, [(R_IN + 0.05, 56.6), (R_IN + 0.45, 56.8), (R_IN + 0.45, 57.1), (R_IN + 0.05, 57.2)], LIGHT, 64)
    lat(ST, [(R_IN, 64.2), (R_IN + 0.4, 64.4), (R_IN + 0.95, 64.8), (R_IN + 0.95, 65.2), (R_IN + 0.3, 65.3), (R_IN + 0.3, 66.0), (R_DOME, 66.1)], LIGHT, 64)
    # the lead dome: 32 broad rounded ribs and the channels between them, as real relief
    ys, bh = 66.0, 19.0 / math.sqrt(1 - (4.1 / R_DOME) ** 2)
    ts = np.linspace(0, math.acos(4.1 / R_DOME), 15)
    seg = 32 * 5
    a = np.arange(seg) * 2 * math.pi / seg + 0.5 * 2 * math.pi / seg
    prof = np.array([0.0, 0.30, 0.42, 0.30, 0.0])[np.arange(seg) % 5]
    V, C = [], []
    for i, t in enumerate(ts):
        r, y = R_DOME * math.cos(t), ys + bh * math.sin(t)
        d = prof * (0.35 + 0.65 * r / R_DOME) * (0.0 if i == 0 else 1.0)
        V += [((r + e) * math.sin(q), y + 0.5 * e, (r + e) * math.cos(q)) for q, e in zip(a, d)]
        C += [np.array(LEAD if e > 0.05 else LEAD_D) * (1 + 0.02 * (-1) ** i) for e in prof]
    F = []
    for i in range(len(ts) - 1):
        for j in range(seg):
            k = (j + 1) % seg
            F += [(i * seg + j, i * seg + k, (i + 1) * seg + k), (i * seg + j, (i + 1) * seg + k, (i + 1) * seg + j)]
    mesh(PB, Mesh(np.array(V), np.array(F), np.array(C)))
    for i in range(32):                                                          # the rounded feet of the channels
        with at(360 * i / 32 + 0.0):
            with at(0, 0, R_DOME):
                skin(PB, [(-0.55, 66.9, 0.12), (0, 66.55, 0.25), (0.55, 66.9, 0.12)], [0.14, 0.17, 0.14], LEAD, 4)
    lantern(ys + bh * math.sin(ts[-1]))


def lantern(y0):
    lat(ST, [(4.1, y0 - 0.4), (4.9, y0 + 0.1), (4.9, y0 + 0.4), (3.0, y0 + 0.45)], LIGHT, 32)
    for y in (y0 + 0.9, y0 + 1.45):                                               # the Golden Gallery
        lat(IR, [(4.62, y), (4.72, y), (4.72, y + 0.08), (4.62, y + 0.08), (4.62, y)], IRON, 24)
    for k in range(32):
        with at(11.25 * k):
            bx(IR, -0.04, 0.04, y0 + 0.4, y0 + 1.5, 4.63, 4.7, IRON, "xXzZ")
    lat(ST, [(3.5, y0 + 0.4), (3.5, y0 + 1.5), (3.7, y0 + 1.6), (3.7, y0 + 1.9), (2.0, y0 + 1.95)], STONE, 24)
    y1 = y0 + 1.9
    prism(AS, 2.35, 2.35, y1, y1 + 6.2, STONE, 8, caps="")
    for k in range(4):
        with at(90 * k):                                                          # tall windows with coupled columns at the diagonals
            with at(0, 0, 2.35):
                o = op(0, 1.1, y1 + 0.8, y1 + 4.6, 0.55)
                flat(GL, shape(o, 0, 4), PANE, 0.04); band(ST, o, 0.2, LIGHT, 0.12, foot=True)
        with at(45 + 90 * k):
            bx(ST, -1.0, 1.0, y1, y1 + 0.7, 2.2, 3.5, LIGHT, "xXZY"); bx(ST, -1.05, 1.05, y1 + 5.4, y1 + 6.4, 2.2, 3.6, LIGHT, "xXZYy")
            for q in (-0.62, 0.62):
                column(ST, q, 3.0, y1 + 0.7, y1 + 5.4, 0.27, LIGHT, "corinthian", 8, cmat=SC, cc=CARVE)
            lat(SC, [(0.3, y1 + 6.4), (0.2, y1 + 6.7), (0.42, y1 + 7.2), (0.3, y1 + 7.6), (0.05, y1 + 8.4)], CARVE, 6, 0, 3.0)
    lat(ST, [(2.4, y1 + 6.1), (3.1, y1 + 6.2), (3.1, y1 + 6.5), (2.0, y1 + 6.6)], LIGHT, 16)
    y2 = y1 + 6.5
    prism(AS, 1.85, 1.85, y2, y2 + 2.5, STONE, 8, caps="")
    for k in range(8):
        with at(45 * k):
            disc(GL, 0, y2 + 1.3, 0.42, PANE, 1.88, 10); ring(ST, 0, y2 + 1.3, 0.42, 0.6, LIGHT, 1.93, 10)
    lat(ST, [(1.95, y2 + 2.4), (2.4, y2 + 2.6), (2.4, y2 + 2.9), (1.9, y2 + 2.95)], LIGHT, 16)
    lat(PB, [(2.0, y2 + 2.9), (2.0, y2 + 4.0), (1.7, y2 + 5.4), (1.1, y2 + 6.6), (0.5, y2 + 7.3)], LEAD_D, 16)
    y3 = y2 + 7.2                                                                 # the golden finial, ball and cross
    lat("gilt", [(0.75, y3), (0.7, y3 + 0.5), (0.35, y3 + 0.9), (0.3, y3 + 2.4), (0.55, y3 + 3.0), (0.4, 104.6), (0.28, 105.4)], GOLD, 10)
    ball("gilt", 0, 106.3, 0, 1.0, GOLD, 12)
    bx("gilt", -0.18, 0.18, 107.1, 111.0, -0.18, 0.18, GOLD); bx("gilt", -1.35, 1.35, 109.15, 109.6, -0.17, 0.17, GOLD)
    for u, y in ((-1.35, 109.37), (1.35, 109.37), (0, 111.0)):
        ball("gilt", u, y, 0, 0.3, GOLD, 6)


# ── The west front: towers and the two-storey portico ────────────────────────
def tower(s):
    """The south (s = 1) or north (s = −1) west tower; the clock is on the south one."""
    with at(0, s * TOWER_C[0], TOWER_C[1]):
        plinth(TOWER)
        entablature(TOWER, Y_LC, Y_LE, 0.75, step=1.3); entablature(TOWER, Y_UC, Y_COR, 0.85, step=1.3)
        for a, b, L in sides(TOWER):
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            hid = m[0] * s < -5 or m[1] < -5
            if hid:
                with side(a, b):
                    rect(AS, -L / 2, L / 2, Y_PL, Y_UC, STONE)
            else:
                facade(a, b, L)
            with side(a, b):
                if L > 1:
                    parapet(L, Y_COR, Y_BAL)
        deck(PB, TOWER, Y_COR + 0.1, ROOF)
        # the clock stage, its corners cut away, seated figures at the angles of the balustrade
        K = [(-5.5, 4.2), (-4.2, 5.5), (4.2, 5.5), (5.5, 4.2), (5.5, -4.2), (4.2, -5.5), (-4.2, -5.5), (-5.5, -4.2)]
        mould(AS, K, [(0, Y_COR), (0, 39.0)], [STONE]); entablature(K, 39.0, 41.0, 0.75, step=1.0)
        deck(ST, K, 41.02, LIGHT)
        for q in range(4):
            with at(90 * q):
                with at(0, 0, 5.5):
                    if s > 0:
                        disc("reloj", 0, 35.7, 2.35, (0.13, 0.13, 0.15), 0.08, 28); ring("gilt", 0, 35.7, 2.1, 2.4, GOLD, 0.13, 28); ring("gilt", 0, 35.7, 1.35, 1.45, GOLD, 0.13, 20)
                        for k in range(12):
                            e = math.radians(30 * k)
                            bar("gilt", (1.5 * math.cos(e), 35.7 + 1.5 * math.sin(e)), (2.02 * math.cos(e), 35.7 + 2.02 * math.sin(e)), 0.16, GOLD, 0.13)
                        bar("gilt", (0, 35.7), (0.9, 36.7), 0.16, GOLD, 0.15); bar("gilt", (0, 35.7), (-0.3, 37.5), 0.12, GOLD, 0.16)
                    else:
                        disc(GL, 0, 35.7, 1.45, (0.07, 0.07, 0.08), 0.05, 24); ring(ST, 0, 35.7, 1.45, 1.8, SHADE, 0.12, 24)
                    ring(ST, 0, 35.7, 2.4 if s > 0 else 1.8, 2.85, LIGHT, 0.28, 28)
                    for u in (-3.6, 3.6):
                        bx(ST, u - 0.45, u + 0.45, Y_COR, 39.0, 0, 0.22, LIGHT, "xXZ")
                with at(45, 0, 0):
                    person(SC, 0, Y_BAL + 0.1, 8.7, 3.0, CARVE, 0, "sit")
                    bx(ST, -0.8, 0.8, Y_COR, Y_BAL + 0.1, 8.0, 9.4, STONE, "xXzZY")
        # the belfry: a round core with four openings, coupled columns bulging in the diagonals
        lat(AS, [(3.7, 41.0), (3.7, 50.4)], STONE, 24)
        for q in range(4):
            with at(90 * q):
                o = op(0, 2.0, 42.6, 48.8, 1.0)
                flat(GL, shape(o, 0, 5), (0.09, 0.09, 0.10), 3.74); band(ST, o, 0.3, LIGHT, 3.84, n=5)
                for y in np.arange(43.4, 48.2, 0.8):
                    rect("madera", -0.95, 0.95, y, y + 0.16, SHADE, 3.8)
            for d in (-33, -14, 14, 33):
                with at(90 * q + 45 + d * 0.8):
                    with at(0, 0, 4.9 if abs(d) < 20 else 4.55):
                        column(ST, 0, 0, 41.6, 50.2, 0.37, LIGHT, "corinthian", 8, cmat=SC, cc=CARVE)
        lat(ST, [(5.5, 41.0), (5.5, 41.6), (3.7, 41.62)], STONE, 24)
        lat(ST, [(3.7, 50.2), (5.35, 50.2), (5.35, 51.0), (5.45, 51.05), (5.45, 51.5), (6.1, 51.8), (6.1, 52.2), (4.2, 52.25)], LIGHT, 32)
        for q in range(8):
            with at(45 * q + 22.5):
                lat(SC, [(0.4, 52.2), (0.24, 52.5), (0.52, 53.1), (0.42, 53.6), (0.14, 53.9), (0.05, 54.6)], CARVE, 6, 0, 5.2)
        lat(AS, [(3.6, 52.2), (3.6, 53.4), (3.8, 53.5), (3.8, 53.8), (2.6, 53.85)], STONE, 24)
        lat(AS, [(2.5, 53.8), (2.5, 57.4)], STONE, 16)
        for q in range(8):
            with at(45 * q):
                o = op(0, 0.95, 54.4, 56.7, 0.47)
                flat(GL, shape(o, 0, 3), (0.09, 0.09, 0.10), 2.55); band(ST, o, 0.16, LIGHT, 2.62, n=3)
            with at(45 * q + 22.5):                                             # the scrolled buttresses of the upper stage
                for e in (-0.14, 0.14):
                    add(ST, [(e, 53.8, 2.4), (e, 53.8, 3.5), (e, 54.9, 3.25), (e, 56.2, 2.95), (e, 57.4, 2.9), (e, 57.4, 2.4)], STONE, (e, 0, 0))
                for (y0, w0), (y1, w1) in (((53.8, 3.5), (54.9, 3.25)), ((54.9, 3.25), (56.2, 2.95)), ((56.2, 2.95), (57.4, 2.9))):
                    add(ST, [(-0.14, y0, w0), (0.14, y0, w0), (0.14, y1, w1), (-0.14, y1, w1)], LIGHT, (0, 0.2, 1))
        lat(ST, [(2.5, 57.3), (3.4, 57.6), (3.4, 58.0), (2.8, 58.05)], LIGHT, 24)
        lat(PB, [(2.95, 58.0), (3.0, 58.8), (2.7, 60.0), (2.0, 61.3), (1.2, 62.4), (0.75, 63.4), (0.62, 64.3), (0.8, 64.4), (0.8, 64.6), (0.3, 64.65)], LEAD_D, 16)
        lat("gilt", [(0.3, 64.6), (0.28, 65.0), (0.72, 65.6), (0.78, 66.3), (0.5, 67.1), (0.18, 67.7), (0.0, 68.0)], GOLD, 8)


def portico():
    hw = 17.4
    bx(GR, -hw, hw, FOUND, Y_PL, Z_WALL, 87.0, SHADE, "xXZY")
    n = 14
    for k in range(n):
        y = Y_PL - k * Y_PL / n
        z = 87.0 + k * 0.81
        w = 16.9 if z < 91 else 24.5
        bx(GR, -w, w, FOUND if k == 5 else y - 0.24, y, z - 0.3, z + 0.81, LIGHT if k % 2 else PAVE, "xXZY")
    for s in (-1, 1):
        bx(AS, *sorted((s * 16.9 - 0.5, s * 16.9 + 0.5)), FOUND, Y_PL + 1.1, 84.0, 91.0, STONE, "xXzZ"); bx(ST, s * 16.9 - 0.6, s * 16.9 + 0.6, Y_PL + 1.1, Y_PL + 1.4, 83.9, 91.1, LIGHT)
        for k in range(3):
            lamp(s * (8.0 + 7.5 * k), 96.0 + 3.0 * (k == 2), 0.4 if k < 2 else 0.0)
        for x in (2.35, 4.13, 8.40, 10.23, 14.50, 16.41):
            column(ST, s * x, Z_COL, Y_PL, Y_LC, 0.68, LIGHT, "corinthian", 12, cmat=SC, cc=CARVE, flutes=True)
        for x in (2.35, 4.13, 8.40, 10.23):
            bx(ST, s * x - 0.85, s * x + 0.85, Y_LE, Y_UB, Z_COL - 0.85, Z_COL + 0.85, LIGHT, "xXzZY")
            column(ST, s * x, Z_COL, Y_UB, Y_UC, 0.6, LIGHT, "corinthian", 12, cmat=SC, cc=CARVE, flutes=True)
    low = [(-hw, Z_WALL), (hw, Z_WALL), (hw, 86.5), (-hw, 86.5)]
    add(ST, [(-hw, Y_LC, Z_WALL), (hw, Y_LC, Z_WALL), (hw, Y_LC, 86.5), (-hw, Y_LC, 86.5)], SHADE, (0, -1, 0))
    entablature(low, Y_LC, Y_LE, 0.8, step=1.1); deck(ST, low, Y_LE + 0.03, SHADE)
    for x in np.arange(-15, 15.1, 3.0):
        for q, c, d in ((1.2, LIGHT, 0.03), (0.85, DEEP, 0.05)):
            add(ST, [(x - q, Y_LC - d, 82.2 - 1.9 * q), (x + q, Y_LC - d, 82.2 - 1.9 * q), (x + q, Y_LC - d, 82.2 + 1.9 * q), (x - q, Y_LC - d, 82.2 + 1.9 * q)], c, (0, -1, 0))
    # the wall behind: the Great West Door, two side doors, reliefs
    with at(0, 0, Z_WALL):
        rect(AS, -hw, hw, Y_PL, Y_LC, STONE, 0.02)
        for u, w, h in ((0, 4.6, 8.6), (-11.4, 2.7, 6.0), (11.4, 2.7, 6.0)):
            rect("madera", u - w / 2, u + w / 2, Y_PL, Y_PL + h, WOOD, 0.06); band(ST, op(u, w, Y_PL, Y_PL + h, 0), 0.5, LIGHT, 0.32)
            cornice(ST, u - w / 2 - 0.9, u + w / 2 + 0.9, Y_PL + h + 0.6, 0.5, 0.6, LIGHT, 0, True)
            for i in (-1, 1):
                for y in np.linspace(Y_PL + 0.4, Y_PL + h - 0.3, 5)[:-1]:
                    rect("madera", u + i * w / 4 - w / 6, u + i * w / 4 + w / 6, y, y + (h - 0.7) / 4 - 0.3, np.array(WOOD) * 1.6, 0.09)
        for u in (-6.3, 6.3, 0):
            rect(SC, u - 1.7, u + 1.7, 11.9, 13.8, SHADE, 0.05); band(ST, op(u, 3.4, 11.9, 13.8, 0), 0.2, LIGHT, 0.16, foot=True)
            for i in range(4):
                figure(SC, u - 1.2 + 0.8 * i, 11.95, 0.15, 1.65, CARVE, 0, R.uniform(-8, 8), robe=i % 2 == 0, seg=4, flat_z=0.5)
        # the upper loggia
        rect(AS, -10.9, 10.9, Y_LE, Y_UC, STONE, 0.02)
        o = op(0, 4.2, 18.6, 26.6, 1.6)
        flat(GL, shape(o, 0, 5), PANE, 0.06); band(ST, o, 0.45, LIGHT, 0.25, foot=True)
        for u in (-1, 0, 1):
            rect(IR, u - 0.05, u + 0.05, 18.6, 26.2, IRON, 0.09)
        for y in np.arange(19.8, 26, 1.2):
            rect(IR, -2.1, 2.1, y, y + 0.07, IRON, 0.095)
        for u in (-6.3, 6.3):
            o = op(u, 1.9, 19.2, 24.6, 0.95)
            flat(GL, shape(o, 0, 4), PANE, 0.06); band(ST, o, 0.35, LIGHT, 0.2, foot=True)
    for s in (-1, 1):                                                          # the walls and terraces beside the upper order
        a, b = sorted((s * 10.9, s * 13.8))
        bx(AS, a, b, Y_LE, Y_UC, Z_WALL, 84.0, STONE, "xXZ")
        with at(0, s * 12.35, 84.0):
            pil(-0.7 * s, 0.9, False)
        with at(0, s * 13.95, 86.4):
            parapet(5.9, Y_LE, Y_LE + 1.35)
    up = [(-10.9, Z_WALL), (10.9, Z_WALL), (10.9, 86.4), (-10.9, 86.4)]
    add(ST, [(-10.9, Y_UC, Z_WALL), (10.9, Y_UC, Z_WALL), (10.9, Y_UC, 86.4), (-10.9, Y_UC, 86.4)], SHADE, (0, -1, 0))
    entablature(up, Y_UC, Y_COR, 0.85, step=1.0)
    for s in (-1, 1):
        a, b = sorted((s * 10.9, s * 13.8))
        entablature([(a, Z_WALL), (b, Z_WALL), (b, 84.0), (a, 84.0)], Y_UC, Y_COR, 0.85, step=1.0); deck(PB, [(a, Z_WALL), (b, Z_WALL), (b, 84.0), (a, 84.0)], Y_COR + 0.03, ROOF)
    for x in np.arange(-8.7, 8.8, 2.9):
        for q, c, d in ((1.15, LIGHT, 0.03), (0.8, DEEP, 0.05)):
            add(ST, [(x - q, Y_UC - d, 82 - 1.9 * q), (x + q, Y_UC - d, 82 - 1.9 * q), (x + q, Y_UC - d, 82 + 1.9 * q), (x - q, Y_UC - d, 82 + 1.9 * q)], c, (0, -1, 0))
    # the pediment: Francis Bird's Conversion of St Paul; St Paul, St Peter and St James on it
    top = 36.6
    with at(0, 0, 86.4):
        pediment(ST, 11.75, Y_COR, top, LIGHT, out=0.95, h=1.15, n=13, cmat=ST)
        for s in (-1, 1):
            add(PB, [(s * 11.75, Y_COR, 0.95), (0, top, 0.95), (0, top, -2.6), (s * 11.75, Y_COR, -2.6)], ROOF, (s, 2, 0))
        add(ST, [(-11.75, Y_COR, -2.6), (11.75, Y_COR, -2.6), (0, top, -2.6)], SHADE, (0, 0, -1))
        for u, h, e in ((-7.2, 1.25, 20), (-5.4, 1.8, -8), (-1.4, 2.7, 25), (0.4, 3.2, -10), (4.0, 2.2, 12), (5.6, 1.75, -14), (7.3, 1.2, -30)):
            figure(SC, u, Y_COR + 0.1, 0.3, h, CARVE, 0, e, robe=u in (-5.4, 0.4, 5.6), seg=5, la=((0.22, 0.72, 0.1), (0.36, 0.86, 0.12)))
        for u, h in ((-3.4, 1.35), (2.3, 1.45), (-6.3, 0.9)):
            horse(SC, u, Y_COR + 0.1, 0.35, h, CARVE, 0 if u < 0 else 180, 0.6)
        for r_ in np.linspace(20, 160, 9):                                      # the rays over the falling saint
            e = math.radians(r_)
            bar(SC, (0.2 + 1.2 * math.cos(e), 33.2 + 0.7 * math.sin(e)), (0.2 + 2.4 * math.cos(e), 33.2 + 1.5 * math.sin(e)), 0.12, CARVE, 0.12)
        for u, h, y in ((0, 3.9, top), (-10.4, 3.4, Y_COR + 1.2), (10.4, 3.4, Y_COR + 1.2)):
            bx(ST, u - 0.65, u + 0.65, y - 1.1, y + 0.25, -0.9, 0.5, LIGHT, "xXzZY")
            figure(SC, u, y + 0.25, -0.2, h, CARVE, 0, -5 if u < 0 else 5, robe=True, ra=((-0.2, 0.68, 0.12), (-0.26, 0.9, 0.16)), held=None)


def lamp(x, z, y=0.0):
    prism(IR, 0.28, 0.22, y - 0.6, y + 0.7, IRON, 8, x, z); prism(IR, 0.09, 0.07, y + 0.7, y + 4.0, IRON, 6, x, z, caps="")
    prism(GL, 0.2, 0.32, y + 4.0, y + 4.7, (0.85, 0.84, 0.76), 6, x, z, caps=""); prism(IR, 0.38, 0.05, y + 4.7, y + 5.05, IRON, 6, x, z)


def porch(ang):
    """The half-round porch of a transept: six columns, entablature, balustraded gallery and the lead half dome."""
    with at(ang):
        def half(r, n=24):
            a0 = math.acos(min(1, 2.0 / r))
            return [(r * math.sin(t), 36.0 + r * math.cos(t)) for t in np.linspace(-a0, a0, n + 1)]
        for k, r in enumerate((9.0, 8.4, 7.8, 7.2)):
            P = half(r)
            y = 0.6 + 0.633 * k
            loop(GR, P, FOUND if k == 0 else y - 0.64, P, y, LIGHT if k % 2 else PAVE, "out"); deck(GR, P, y, PAVE)
        for a in (-68.0, -41.5, -14.8, 14.8, 41.5, 68.0):
            b = math.radians(a)
            column(ST, 6.3 * math.sin(b), 36.0 + 6.3 * math.cos(b), Y_PL, Y_LC, 0.66, LIGHT, "corinthian", 12, cmat=SC, cc=CARVE, flutes=True)
        P = half(6.95)
        entablature(P, Y_LC, Y_LE, 0.85, step=1.1)
        mesh(ST, cap(P, Y_LC, SHADE, up=False)); deck(ST, P, Y_LE + 0.03, SHADE)
        ts = np.linspace(0, 1.4, 7)
        for t0, t1 in zip(ts, ts[1:]):
            A, B = half(max(2.01, 6.5 * math.cos(t0))), half(max(2.01, 6.5 * math.cos(t1)))
            loop(PB, A, Y_LE + 0.7 + 3.6 * math.sin(t0), B, Y_LE + 0.7 + 3.6 * math.sin(t1), LEAD_D if int(t0 * 10) % 2 else ROOF, "up")
        A = half(6.6); loop(ST, A, Y_LE, A, Y_LE + 0.7, STONE, "out")


# ── The churchyard ───────────────────────────────────────────────────────────
def railing(pts, h=1.7, c=IRON, tip=IRON, pitch=0.6):
    for p, q in zip(pts, pts[1:]):
        L = math.dist(p, q)
        with side(p, q):
            bx(ST, -L / 2, L / 2, -0.3, 0.4, -0.22, 0.22, SHADE, "zZYxX")
            for y in (0.6, h - 0.12):
                bx(IR, -L / 2, L / 2, y, y + 0.06, -0.03, 0.03, c, "zZY")
            n = max(1, int(L / pitch))
            for k in range(n):
                u = -L / 2 + (k + 0.5) * L / n
                for w in (-0.03, 0.03):
                    add(IR, [(u - 0.035, 0.4, w), (u + 0.035, 0.4, w), (u + 0.02, h + 0.12, w), (u - 0.02, h + 0.12, w)], tip, (0, 0, w))


def churchyard():
    loop(GR, PRECINCT, -1.5, PRECINCT, 0.0, SHADE, "out"); deck(GR, PRECINCT, 0.0, PAVE)
    for P in LAWNS:
        deck("suelo", P, 0.07, np.array(GRASS) * R.uniform(0.95, 1.06))
    for P in FLOWERBEDS:
        deck("suelo", P, 0.09, (0.34, 0.41, 0.20))
        for a, b in zip(P[:len(P) // 2], P[1:]):
            clump((a[0] + b[0]) / 2, 0.1, (a[1] + b[1]) / 2, 0.9, (0.30, 0.44, 0.18), int(R.integers(1e6)), 5)
    deck(GR, [(-26.0, 98.5), (26.0, 98.5), (26.0, 101.0), (-26.0, 101.0)], 0.04, SETT)
    railing(RAILING)
    for a in np.linspace(-26, 26, 14):                                          # the bollards of the forecourt
        lat(IR, [(0.2, 0), (0.16, 0.15), (0.13, 0.9), (0.18, 1.0), (0.0, 1.15)], IRON, 6, a, 119.3)
    # Queen Anne (Francis Bird 1712, copy of 1886) with Britannia, France, America and Ireland
    qx, qz = QUEEN_ANNE
    railing([(qx + 3.9 * math.cos(t), qz - 3.9 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)], 1.5)
    prism(ST, 3.0, 3.0, -0.2, 0.5, LIGHT, 8, qx, qz); prism(ST, 2.4, 2.4, 0.5, 1.0, LIGHT, 8, qx, qz)
    bx(ST, qx - 1.05, qx + 1.05, 1.0, 4.3, qz - 1.05, qz + 1.05, MARBLE, "xXzZ"); mould(ST, [(qx - 1.05, qz - 1.05), (qx + 1.05, qz - 1.05), (qx + 1.05, qz + 1.05), (qx - 1.05, qz + 1.05)],
                                                                                     [(0, 4.1), (0.3, 4.4), (0.3, 4.7)], MARBLE, top=MARBLE)
    for k in range(4):
        with at(45 + 90 * k, qx, qz):
            bx(ST, -0.6, 0.6, 1.0, 1.7, 1.1, 2.1, MARBLE, "xXZY"); person(SC, 0, 1.6, 1.65, 2.3, MARBLE, 0, "sit")
    person(SC, qx, 4.7, qz, 3.2, MARBLE, 0, "stand", arm=1)
    limb("gilt", (qx + 0.75, 6.4, qz + 0.4), (qx + 0.75, 8.2, qz + 0.4), 0.05, 0.04, GOLD, 4)
    # St Paul's Cross (Blomfield and Mackennal, 1910)
    px, pz = PAULS_CROSS
    for r, y in ((2.6, 0.3), (2.2, 0.6), (1.8, 0.9)):
        prism(ST, r, r, y - 0.3, y, LIGHT, 8, px, pz)
    bx(ST, px - 1.1, px + 1.1, 0.9, 4.2, pz - 1.1, pz + 1.1, STONE, "xXzZ"); bx(ST, px - 1.3, px + 1.3, 4.2, 4.6, pz - 1.3, pz + 1.3, LIGHT)
    column(ST, px, pz, 4.6, 12.4, 0.6, LIGHT, "tuscan", 12); bx(ST, px - 0.8, px + 0.8, 12.4, 12.9, pz - 0.8, pz + 0.8, LIGHT)
    figure("gilt", px, 12.9, pz, 2.6, GOLD, 90, robe=True, la=((0.2, 0.7, 0.1), (0.3, 0.9, 0.12)))
    for i, (x, z, kind) in enumerate(TREES):
        g = np.random.default_rng(900 + i)
        if kind == "n":
            fir(x, z, 0.0, 12.0, 3.2, (0.18, 0.31, 0.17), i, tiers=8)
        else:
            h = 20.0 if kind == "p" else 12.0 + 6.0 * g.random()
            leafy(x, z, 0.0, h, h * 0.36, np.array((0.29, 0.43, 0.17)) * g.uniform(0.92, 1.12), 40 + i, n=15, trunk=0.3)


def main():
    body(); roofs(); dome()
    tower(1); tower(-1); portico(); porch(90); porch(-90)
    churchyard()
    save("Q173882", vary=0.08, join={"reloj": "glass", "madera": "plaster", "hierro": "glass"})


if __name__ == "__main__":
    main()
