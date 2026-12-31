"""
Catedral de Sevilla (Q231606), Santa María de la Sede, with the Giralda (Q834479) and the Patio de los Naranjos,
Seville (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the Gothic cathedral raised 1433–1506 on the site of the Almohad great mosque (Ahmad ibn Baso, 1172),
a hall-like rectangle of five naves with side chapels, taller central nave and transept; the Renaissance Capilla Real
(Martín de Gainza, Hernán Ruiz, 1551–1575), the Sacristía Mayor (Diego de Riaño, Martín de Gainza, 1528–1547) and
the oval Sala Capitular (Hernán Ruiz, from 1558) on the south-east; the Iglesia del Sagrario (Miguel de Zumárraga,
1618–1662) on the west of the patio. Of the mosque remain the Patio de los Naranjos (the ablutions court, with the
Puerta del Perdón) and the minaret, the Giralda (Ahmad ibn Baso and Ali al-Gumari, 1184–1198), crowned in
1558–1568 by Hernán Ruiz the Younger's Renaissance bell tower and the bronze Giraldillo (Bartolomé Morel, 1568).
Public domain.

Modelled as it stands today: every window with its tracery, the vaults seen from the air with the colours of the
orthophoto, the flying buttresses, the three Gothic fronts, the Renaissance chapels and sacristies on the east and
south, the Giralda with its sebka net and its bell stages, the Patio de los Naranjos and the Sagrario. Interiors are not modelled; statues and tracery are simplified.

Measurements (see meta.json for the sources):
- Plan and heights: OpenStreetMap relation 5641600 and its 54 building:parts (© OpenStreetMap contributors, ODbL):
  outline, the patio and the small south-west courtyard; nave and transept 36 m, aisles 25.4 m, crossing 42–43.4 m
  with corner towers to 49 m, Capilla Real 32 m / dome 37 m / lantern 41.4 m, apse 25.4 m, side chapels 18 m,
  turrets 40 m, west porch 24.4 m, side porches 20 m, Concepción porch 27 m, Sagrario 25.4 m with its dome to 43 m,
  Sacristía Mayor 20 m / dome 28.8 m / lantern 33 m, Sala Capitular 15 m / lantern 18.6 m, offices 12 m, south-west
  annex 9.8 m, patio ranges 16 m, Puerta del Perdón 24 m, Giralda stages 60.45 / 65.3 / 74.4 / 81 / 87 m.
- The bays and piers of the body from the PNOA orthophoto: outer walls at x = ±38.3, chapel/aisle line ±30.4,
  aisle/aisle line ±19.5, nave walls ±9.0; five bays of 12 m west of the transept, the transept 17 m wide, four
  bays east of it (10.5, 11, 11 and 8.5 m: the last one the row of east chapels).
- Giralda: es.wikipedia (Giralda, «Dimensiones»: shaft 50.85 m and 13.5–13.6 m square, bell body to 60.45 m,
  terrace to 65.30 m, clock body 6.8 m square to 74.40 m, carambolas 4.5 m across to 81 m, penacho to 87 m,
  Giraldillo 3.5 m — 7.5 m with its pedestal — total 94.69 m).
- The chapel tier (19 m) is not in OSM (its parts give 25.4 m for chapels and aisles together): measured on
  photographs, ±2 m.
- Ground: IGN MDT05 — the ground round the cathedral lies between 9 and 11 m above sea level, flat for the game.

Axes (docs/MODEL_SPEC.md): +Y up, the west front (Puerta de la Asunción, Avenida de la Constitución) faces +Z
(heading 265°, square to the OSM outline), +X points to 175° (south), so the patio and the Giralda are on the −X
side and the Capilla Real at −Z. Origin at the centre of the crossing (OSM way 378332093).

    python model_sources/Q231606_catedral_de_sevilla.py   -> models/Q231606/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import granadakit as G  # noqa: E402
import toledokit as T  # noqa: E402
from granadakit import BRICK, COBBLE, DARK, IRON, TILE, WATER, WHITE, WOOD, arr, rect_ring  # noqa: E402

from ground_fill import pnoa_colour  # noqa: E402

S, M = "sillares", "arenisca"
W = arr((0.895, 0.825, 0.705))                               # the golden limestone
WL = arr((0.925, 0.865, 0.755))
WT = arr((0.80, 0.735, 0.63))                                # weathered tops: parapets and pinnacles
WS = arr((0.93, 0.875, 0.775))                               # the paler Sagrario
GL = arr((0.17, 0.18, 0.21))
BR = arr((0.86, 0.755, 0.62))                                # the brick of the Giralda
BL = arr((0.90, 0.81, 0.685))
BD = arr((0.70, 0.585, 0.465))
BELL = arr((0.92, 0.86, 0.75))
TL_ = arr((0.70, 0.55, 0.43))
MB = arr((0.90, 0.88, 0.83))
BRZ = arr((0.42, 0.40, 0.31))
DOME = arr((0.76, 0.70, 0.60))
R = np.random.default_rng(231606)

FOUND = -3.0
XO, XC, XA, XN = 38.3, 30.4, 19.5, 9.0                 # outer walls, chapel/aisle, aisle/aisle, nave walls
XT = 41.2                                              # transept fronts
ZW, ZE, ZE_CH = 68.4, -49.6, -41.1                     # west wall, east wall, east end of the aisles
ZT0, ZT1 = 8.4, -8.6                                   # transept: west and east sides
Y_CH, Y_AI, Y_NV, Y_CR = 19.0, 25.4, 36.0, 42.0
ZW_BAYS = [68.4, 56.4, 44.4, 32.4, 20.4, 8.4]
ZE_BAYS = [-8.6, -19.1, -30.1, -41.1]
ZLINES = ZW_BAYS + ZE_BAYS + [ZE]
XLINES = [-XO, -XC, -XA, -XN, XN, XA, XC, XO]

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 265°) ──────
PATIO = [(-83.2, 52.0), (-83.6, 18.5), (-83.5, 14.2), (-83.5, 9.8), (-83.8, -26.1), (-38.2, -26.4), (-38.2, -24.3),
         (-38.2, -12.4), (-41.5, -11.6), (-42.1, -9.7), (-44.3, -8.7), (-44.3, -6.4), (-42.1, -5.4), (-42.0, 0.4),
         (-42.0, 6.2), (-44.2, 7.2), (-44.2, 9.5), (-41.9, 10.5), (-41.3, 12.2), (-38.1, 13.0), (-37.8, 51.8)]
SW_COURT = [(38.5, 41.4), (38.4, 29.1), (45.8, 29.1), (50.8, 29.0), (50.9, 41.3)]
SW_ANNEX = [(38.7, 69.2), (45.3, 69.2), (45.3, 56.6), (61.5, 56.5), (65.9, 52.0), (65.6, 8.5), (53.6, 9.4), (47.9, 9.8),
            (46.0, 11.9), (45.8, 29.1), (50.8, 29.0), (50.9, 41.3), (38.5, 41.4), (38.6, 67.1)]          # way/378332095
WEST_PORCH = [(-22.5, 68.3), (-22.6, 69.6), (-22.0, 70.0), (-21.0, 70.1), (-21.1, 71.0), (-19.7, 71.1), (-19.8, 72.2),
              (-18.9, 72.3), (-18.8, 73.8), (-9.7, 73.6), (-9.7, 75.8), (-6.0, 75.7), (-5.9, 73.0), (0.4, 72.9),
              (6.7, 72.8), (6.7, 75.6), (10.4, 75.6), (10.4, 73.4), (19.4, 73.3), (19.5, 72.0), (20.5, 72.1),
              (20.6, 71.0), (22.0, 71.1), (22.1, 69.9), (23.4, 68.7), (23.4, 67.7), (9.3, 68.3), (-8.3, 68.2)]  # 378332099
PORCH_S = [(38.6, 67.1), (26.3, 67.6), (27.8, 69.8), (27.9, 70.8), (29.3, 70.9), (29.3, 71.7), (38.7, 71.9),
           (38.7, 69.2)]                                                                                     # 378332109
PORCH_N = [(-37.8, 68.4), (-37.6, 72.2), (-28.8, 72.2), (-28.6, 71.2), (-26.9, 71.2), (-26.8, 69.9), (-26.1, 70.0),
           (-25.5, 69.4), (-25.4, 68.4)]                                                                     # 378332110
SALA_CAP = [(40.9, -54.7), (41.5, -56.5), (42.7, -57.8), (44.5, -58.6), (46.2, -59.0), (48.1, -59.2), (50.1, -58.9),
            (51.7, -58.0), (53.1, -56.9), (53.5, -55.7), (53.6, -54.2), (52.8, -52.7), (51.6, -51.8), (50.0, -51.1),
            (48.0, -50.8), (46.1, -50.8), (44.3, -51.1), (42.9, -51.7), (41.6, -52.9)]                       # 378538907
S_ANNEX = [(28.0, -50.1), (27.9, -61.8), (59.9, -61.7), (65.1, -57.4), (65.5, -9.6), (45.5, -9.9), (46.0, -9.0),
           (45.8, -7.9), (45.4, -7.1), (44.8, -6.5), (43.9, -6.5), (43.8, -0.5), (43.7, 5.5), (44.7, 5.6),
           (45.5, 6.2), (46.1, 7.1), (46.3, 8.0), (47.9, 9.8), (46.0, 11.9), (46.0, 8.4), (41.4, 8.4), (41.2, -8.7),
           (38.5, -8.7), (38.4, -20.6), (58.2, -20.7), (58.1, -23.6), (60.2, -23.6), (60.1, -40.4), (58.1, -40.4),
           (58.0, -43.3), (38.1, -43.0), (38.0, -50.3)]                                                       # 378538911
SACRISTIA = [(38.1, -43.0), (58.0, -43.3), (58.1, -40.4), (60.1, -40.4), (60.2, -23.6), (58.1, -23.6), (58.2, -20.7),
             (38.4, -20.6)]                                                                                  # 378538934
APSE_N = [(-20.2, -49.4), (-20.3, -54.3), (-19.3, -57.1), (-17.2, -58.6), (-13.8, -58.7), (-11.0, -58.6), (-9.9, -58.7),
          (-8.9, -61.1), (-7.3, -59.9), (-7.3, -57.9), (-9.4, -57.9), (-9.3, -49.5)]                         # 378737969
APSE_S = [(8.5, -50.0), (8.4, -57.5), (6.0, -57.6), (6.0, -59.8), (7.2, -61.3), (8.7, -58.9), (9.8, -58.9), (12.5, -59.0),
          (14.5, -58.9), (16.2, -58.6), (17.8, -57.5), (18.6, -55.3), (18.9, -50.1)]                         # 378332100
APSE_E = [(6.0, -59.8), (6.0, -57.6), (-7.3, -57.9), (-7.3, -59.9), (-8.9, -61.1), (-7.2, -63.0), (-4.7, -64.5),
          (-1.8, -65.1), (2.3, -64.8), (4.6, -63.9), (6.2, -62.8), (7.2, -61.3)]                             # 378737970
N_RANGE_W = [(-94.8, 18.5), (-83.6, 18.5), (-83.2, 52.0), (-95.0, 52.0)]                                    # 378737975
PERDON = [(-94.8, 18.5), (-83.6, 18.5), (-83.5, 14.2), (-83.5, 9.8), (-94.8, 9.7)]                          # 378737982
N_RANGE_E = [(-94.8, 9.7), (-94.7, -42.1), (-85.1, -42.2), (-85.1, -27.5), (-83.8, -26.1), (-83.5, 9.8)]    # 378737985
E_RANGE_1 = [(-38.3, -34.4), (-38.3, -42.8), (-47.0, -42.7), (-85.1, -42.2), (-85.1, -34.1)]               # 378737983
E_RANGE_2 = [(-38.2, -26.4), (-38.3, -34.4), (-85.1, -34.1), (-85.1, -27.5), (-83.8, -26.1)]               # 378737984
N_PORCH = [(-38.1, 13.0), (-38.1, 9.0), (-40.9, 9.1), (-41.0, -8.2), (-38.2, -8.3), (-38.2, -12.4), (-41.5, -11.6),
           (-42.1, -9.7), (-44.3, -8.7), (-44.3, -6.4), (-42.1, -5.4), (-42.0, 6.2), (-44.2, 7.2), (-44.2, 9.5),
           (-41.9, 10.5), (-41.3, 12.2)]                                                                     # 378926437
SAGRARIO = [(-95.0, 72.9), (-95.0, 52.0), (-37.8, 51.8), (-37.8, 68.4), (-37.6, 72.2)]                      # 928784394
CAP_REAL = (-9.4, 8.6, -57.9, -41.0)                       # x0, x1, z0, z1 of way 378332105 (32 m)
CR_C = (-0.45, -49.55)                                     # centre of its dome (ways 378538894, 378538890)
GX, GZ, GW = -39.9, -49.7, 13.6                            # the Giralda (way 310065910 and its stages)
SAG_DOME = (-77.95, 62.8)                                  # dome of the Sagrario (way 378332108)
SAC_DOME = (49.05, -31.75)                                 # dome of the Sacristía Mayor (way 378538901)
SALA_C = (47.25, -54.95)                                   # Sala Capitular (ways 378538907, 378538882)
at, side, sides = A.at, A.side, A.sides


def gothic(L, w, sill, top, y0, y1, lights=3, c=W, w0=0.0, d=0.75, t=0.2):
    o = A.op(0, w, sill, top, 0.66 * w)
    A.wall(S, -L / 2, L / 2, y0, y1, c, w0, [o])
    A.window(M, o, d, c, GL, lights=lights, t=t, mould=0.32, k=0.9, w0=w0, cm=WL)


def rail(L, y, w=0.0, h=1.35, tips=1.25, c=WT):
    """The openwork parapet of the Gothic roofs with its row of little fleurons."""
    A.cornice(M, -L / 2, L / 2, y - 0.55, 0.55, 0.35, WL, w)
    A.balustrade(M, -L / 2, L / 2, y, h, c, w + 0.1, step=1.0, th=0.24)
    n = max(1, round(L / tips))
    for i in range(n):
        u = -L / 2 + (i + 0.5) * L / n
        A.prism(M, 0.17, 0.0, y + h, y + h + 0.75, c, 4, u, w, caps="")


def pin(x, z, y, s, h, crock=2, c=WT):
    A.pinnacle(M, x, z, y, s, h, c, shaft=0.36, crock=crock)


def vault(x0, x1, z0, z1, y, rise, n=6):
    """The back of a vault: four ridges climbing to the middle and hollow flanks, in the colour of the orthophoto."""
    xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
    c = np.mean([COL(xm + a * (x1 - x0), zm + b * (z1 - z0)) for a in (-.2, 0, .2) for b in (-.2, 0, .2)], 0)
    c = np.clip(np.asarray(c) * 1.22, 0.42, 0.93)
    g = np.linspace(-1, 1, n + 1)
    P = np.array([[(xm + u * (x1 - x0) / 2, y + rise * (0.25 * (1 - u * u) * (1 - v * v) + 0.75 * (1 - abs(u) ** 1.2) * (1 - abs(v) ** 1.2)), zm + v * (z1 - z0) / 2) for u in g] for v in g])
    for i in range(n):
        for j in range(n):
            q = (P[i, j], P[i, j + 1], P[i + 1, j + 1], P[i + 1, j])
            tr = ((0, 1, 2), (0, 2, 3)) if (i < n / 2) == (j < n / 2) else ((0, 1, 3), (1, 2, 3))
            for t in tr:
                A.add("hormigon_claro", [tuple(q[k]) for k in t], c * R.uniform(0.96, 1.03), (0, 1, 0))


# ── The Gothic body ──────────────────────────────────────────────────────────
ZB = [(a, b) for a, b in zip(ZLINES[1:], ZLINES)]
BAYS = [b for b in ZB if not (b[0] < 0 < b[1]) and b[0] > ZE]


def body():
    for z0, z1 in BAYS:
        zm, L = (z0 + z1) / 2, z1 - z0
        for s in (-1, 1):
            with at(90 * s, s * XO, zm):                     # chapels
                if s < 0 and z1 > 50:
                    A.rect(S, -L / 2, L / 2, FOUND, Y_CH, W)
                elif s > 0:
                    if -43 < zm < -20:
                        A.rect(S, -L / 2, L / 2, 10, Y_CH, W)
                    else:
                        gothic(L, min(4.0, L - 5), 10.9 if z0 > 0 else 13.0, 17.3, FOUND, Y_CH, 4)
                else:
                    gothic(L, 3.6, 13.6 if zm < -26 else 6.0, 16.6, FOUND, Y_CH, 3)
                rail(L, Y_CH)
            with at(90 * s, s * XC, zm):                     # aisles
                gothic(L, min(4.6, L - 5), Y_CH + 1.3, Y_AI - 0.9, Y_CH - 0.5, Y_AI, 3)
                rail(L, Y_AI)
            with at(90 * s, s * XN, zm):                     # nave
                gothic(L, min(4.8, L - 4.5), Y_AI + 1.5, Y_NV - 1.6, Y_AI - 0.5, Y_NV, 4)
                rail(L, Y_NV)
            a, b = sorted((s * XO, s * XC)); vault(a, b, z0, z1, Y_CH, 1.5, 4)
            a, b = sorted((s * XC, s * XA)); vault(a, b, z0, z1, Y_AI, 2.6)
            a, b = sorted((s * XA, s * XN)); vault(a, b, z0, z1, Y_AI, 2.6)
        vault(-XN, XN, z0, z1, Y_NV, 2.6)
    for z in ZLINES[1:-2]:                                   # the transverse walls over the roofs
        for s in (-1, 1):
            if z in (ZT0, ZT1):
                continue
            a, b = sorted((s * XC, s * XN))
            A.bx(M, a, b, Y_AI, Y_AI + 0.75, z - 0.35, z + 0.35, WT, "zZY")
            a, b = sorted((s * XO, s * XC))
            A.bx(M, a, b, Y_CH, Y_CH + 0.7, z - 0.35, z + 0.35, WT, "zZY")
        A.bx(M, -XN, XN, Y_NV, Y_NV + 0.7, z - 0.3, z + 0.3, WT, "zZY")
    # the transept arms
    for s in (-1, 1):
        for x0, x1 in ((XN, XA), (XA, XC), (XC, XT)):
            xm, L = s * (x0 + x1) / 2, x1 - x0
            for f, z in ((0, ZT0), (180, ZT1)):
                with at(f, xm, z):
                    gothic(L, 4.7, Y_AI + 1.5, Y_NV - 1.6, FOUND if x0 == XC else Y_CH - 1, Y_NV, 4)
                    rail(L, Y_NV)
            a, b = sorted((s * x0, s * x1)); vault(a, b, ZT1, ZT0, Y_NV, 2.6)
            A.bx(M, s * x0 - 0.3, s * x0 + 0.3, Y_NV, Y_NV + 0.7, ZT1, ZT0, WT, "xXY")
    # the east end behind the Capilla Real
    for s in (-1, 1):
        for x0, x1 in ((9.0, XA), (XA, XC), (XC, XO)):
            xm, L = s * (x0 + x1) / 2, x1 - x0
            with at(180, xm, ZE):
                gothic(L, 3.2, 13.2 if s > 0 and x0 > 25 else 6.0, 16.4, FOUND, Y_CH, 3)
                rail(L, Y_CH)
            a, b = sorted((s * x0, s * x1)); vault(a, b, ZE, ZE_CH, Y_CH, 1.4, 4)
            if x0 < XC:
                with at(180, xm, ZE_CH):
                    gothic(L, 4.0, Y_CH + 1.6, Y_AI - 0.9, Y_CH - 0.5, Y_AI, 3)
                    rail(L, Y_AI)
        with at(90 * s, s * XO, (ZE + ZE_CH) / 2):
            A.rect(S, -4.25, 4.25, FOUND, Y_CH, W); rail(8.5, Y_CH)
    with at(180, 0, ZE_CH):
        gothic(2 * XN, 5.0, 32.4, 34.2, Y_AI - 1, Y_NV, 4)
        rail(2 * XN, Y_NV)
    # two chapels outside the south wall
    for z0, z1 in ((ZT0, 20.4), (20.4, 29.1)):
        vault(XO, 45.8, z0, z1, 17.0, 1.2, 4)
        with at(90, 45.8, (z0 + z1) / 2):
            gothic(z1 - z0, 2.6, 11.0, 15.6, FOUND, 17.0, 2); rail(z1 - z0, 17.0)
    for f, z in ((0, 29.1), (180, ZT0)):
        with at(f, (XO + 45.8) / 2, z):
            A.rect(S, -3.75, 3.75, FOUND, 17.0, W); rail(7.5, 17.0)


def buttresses():
    for s in (-1, 1):
        for z in ZLINES:
            if z in (ZT0, ZT1, ZW):
                continue
            with at(90 * s, s * XO, z):
                A.buttress(M, 0, 0.95, [(1.7, FOUND, 11.0), (1.3, 11.0, Y_CH + 0.6)], W)
            A.bx(M, s * XO - 0.7, s * XO + 0.7, Y_CH, Y_CH + 1.9, z - 0.8, z + 0.8, WT)
            pin(s * XO, z, Y_CH + 1.9, 0.6, 7.4)
            if z <= ZE_CH - 0.5:
                continue
            A.bx(M, s * XC - 0.9, s * XC + 0.9, Y_CH, Y_AI + 1.9, z - 0.9, z + 0.9, W)
            pin(s * XC, z, Y_AI + 1.9, 0.72, 8.4)
            if z > ZE_CH + 1:
                A.bx(M, s * XA - 0.8, s * XA + 0.8, Y_AI, Y_AI + 5.4, z - 0.8, z + 0.8, W)
                pin(s * XA, z, Y_AI + 5.4, 0.62, 6.6)
                with at(90 * s, 0, z):
                    A.flyer(M, 0, (XC - 0.8, Y_AI + 0.3), (XA + 0.7, Y_AI + 4.6), 0.42, WT, th=0.75, sag=0.3, n=5)
                    A.flyer(M, 0, (XA - 0.7, Y_AI + 4.5), (XN + 0.1, Y_NV - 2.4), 0.42, WT, th=0.8, sag=0.3, n=5)
                with at(90 * s, s * XN, z):
                    A.bx(M, -0.55, 0.55, Y_AI, Y_NV + 1.4, 0, 0.75, W, "xXZY")
            pin(s * (XN + 0.3), z, Y_NV + 1.4, 0.45, 5.2)
        for x in (XC, XA):
            with at(180, s * x, ZE):
                A.buttress(M, 0, 0.9, [(1.7, FOUND, 11.0), (1.3, 11.0, Y_CH + 0.6)], W)
            A.bx(M, s * x - 0.8, s * x + 0.8, Y_CH, Y_CH + 1.9, ZE - 0.7, ZE + 0.7, WT)
            pin(s * x, ZE, Y_CH + 1.9, 0.6, 7.4)
        for z in (ZT0, ZT1):                                 # transept: piers of the long walls
            q = 1 if z > 0 else -1
            for x in (XA, XC):
                A.bx(M, s * x - 0.65, s * x + 0.65, Y_CH, Y_NV + 1.4, min(z, z + q * 0.8), max(z, z + q * 0.8), W)
                pin(s * x, z + q * 0.3, Y_NV + 1.4, 0.5, 6.0)
            # the round stair turrets of the corners with their crowns of niches
            x = s * XT
            zz = z + q * 0.7
            A.prism(S, 1.75, 1.75, FOUND, 26.5, W, 8, x, zz)
            A.prism(M, 1.95, 1.95, 26.5, 27.1, WL, 8, x, zz, "tb")
            A.prism(S, 1.55, 1.55, 27.1, 36.2, W, 12, x, zz)
            for y in (31.0, 36.2):
                A.prism(M, 1.8, 1.8, y, y + 0.5, WL, 12, x, zz, "tb")
            A.prism(M, 1.35, 1.35, 36.7, 41.0, WT, 8, x, zz)
            for k in range(8):
                with at(45 * k, x, zz):
                    A.slab(M, [(-0.55, 40.2), (0.55, 40.2), (0, 42.6)], 1.36, 1.5, WL)
                    A.recess(M, A.op(0, 0.6, 37.2, 39.8), 0.0, WT, DARK, 1.37, n=2)
                with at(45 * k + 22.5, x, zz):
                    pin(0, 1.5, 36.7, 0.16, 5.2, 0)
            A.prism(M, 1.2, 0.0, 41.0, 48.6, WT, 8, x, zz, "")
            for k in range(8):
                for i in range(4):
                    with at(45 * k + 22.5, x, zz):
                        r = 1.28 * (1 - (i + 0.6) / 4.6)
                        A.add(M, [(-0.12, 41 + 7.6 * (i + 0.6) / 4.6, r), (0.12, 41 + 7.6 * (i + 0.6) / 4.6, r), (0, 41.55 + 7.6 * (i + 0.6) / 4.6, r + 0.4)], WT, (0, 1, 1))


# ── The fronts ──
def figure(u, y, w, h, c=WL):
    A.lat(M, [(0.17 * h, 0), (0.14 * h, 0.45 * h), (0.16 * h, 0.72 * h), (0.05 * h, 0.83 * h), (0.08 * h, 0.92 * h), (0, h)], c, 5, u, w, y)


def ribs(us, y0, y1, w, c=WL, wid=0.2, d=0.16):
    for u in us:
        A.bx(M, u - wid / 2, u + wid / 2, y0, y1, w, w + d, c, "xXZ")
    A.rect(M, min(us), max(us), y0, y1, W * 0.84, w + 0.02)
    for a, b in zip(us, us[1:]):
        g = b - a
        q = A.curve(g - wid, y1, 0.75 * g, (a + b) / 2, 2)
        A.flat(M, [(b, y1 - 0.75 * g), (b, y1 + 0.02), (a, y1 + 0.02), (a, y1 - 0.75 * g)] + q[::-1], c, w + d)


def portal(L, w, top, y1, steps=6, gab=0.0, c=W, dep=0.42):
    """A Gothic door: nested archivolts with their statues, tympanum, trumeau, leaves and a steep gablet."""
    o = A.op(0, w, 0.0, top, 0.72 * w)
    A.wall(S, -L / 2, L / 2, FOUND, y1, c, 0.0, [o])
    b = o
    for k in range(steps):
        b = A.recess(M, b, dep, (WL, W)[k % 2], DARK, -dep * k, k=0.92, pane=False)
        for q in (-1, 1):
            figure(q * (b[1] / 2 + 0.14), 2.3, -dep * (k + 0.55), 1.9)
            A.prism(M, 0.2, 0.32, 1.5, 2.3, WL, 5, q * (b[1] / 2 + 0.14), -dep * (k + 0.55))
    d = -dep * steps
    A.flat(M, A.shape(b), W, d)
    v = b[1] / 2
    h = b[3] - b[4] * 0.95
    for q in (-1, 1):
        A.bx("madera", min(q * 0.25, q * (v - 0.2)), max(q * 0.25, q * (v - 0.2)), 0, h - 0.5, d, d + 0.08, WOOD, "xXZY")
    A.bx(M, -0.25, 0.25, 0, h - 0.4, d, d + 0.35, WL, "xXZ")
    A.bx(M, -v, v, h - 0.5, h, d, d + 0.3, WL, "ZYy")
    for y, n in ((h + 0.15, 5), (h + 1.9, 3)):
        for i in range(n):
            u = (i - (n - 1) / 2) * v * 0.36
            if y + 1.4 < b[3] - 0.6:
                figure(u, y, d + 0.2, 1.4)
    A.band(M, o, 0.45, WL, 0.12)
    if gab:
        a = w / 2 + 0.7
        y0 = o[3] - 0.45 * w
        for q in (-1, 1):
            A.slab(M, [(q * a, y0), (q * a, y0 + 0.9), (0, gab), (0, gab - 1.3)], 0.0, 0.5, WL)
            for i in range(7):
                f = (i + 0.7) / 7.5
                A.prism(M, 0.2, 0.0, y0 + 0.75 + (gab - y0) * f * 0.95, y0 + 1.7 + (gab - y0) * f * 0.95, WL, 4, q * a * (1 - f), 0.3, "")
        A.ring(M, 0, o[3] + (gab - o[3]) * 0.36, 0.45, 0.8, WL, 0.2, 12)
        pin(0, 0.3, gab - 0.4, 0.22, 2.6, 0, WL)


def skirted(ring, y0, y1, skip, c=W):
    for a, b, L in sides(ring):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if skip(m, L):
            continue
        with side(a, b):
            A.rect(S, -L / 2, L / 2, y0, y1, c)
            if L > 0.8:
                rail(L, y1)


def fronts():
    front = [(-14.25, 73.7, 9.1), (0.4, 72.9, 12.6), (14.9, 73.35, 9.0)]
    skirted(WEST_PORCH, FOUND, 24.4, lambda m, L: m[1] < 68.6 or (m[1] > 72.7 and L > 5 and abs(m[1] - 75.7) > 0.5))
    A.deck("hormigon_claro", WEST_PORCH, 24.4, W * 0.95)
    for i, (x, z, L) in enumerate(front):
        with at(0, x, z):
            if i == 1:
                portal(L, 9.4, 13.6, 24.4, 7, 18.6)
                ribs(np.linspace(-5.6, 5.6, 15), 18.9, 23.4, 0.0)
                for q in (-1, 1):
                    ribs(q * np.linspace(4.7, 6.2, 3)[::q], 8.0, 13.0, 0.0)
            else:
                portal(L, 6.6, 9.8, 24.4, 5, 13.6)
                A.ring(M, 0, 17.6, 2.5, 2.95, WL, 0.12, 20)
                A.rose(M, 0, 17.6, 2.5, WL, GL, 0.05, petals=8, t=0.16, seg=20)
                ribs(np.linspace(-4, 4, 10), 20.6, 23.4, 0.0)
            rail(L, 24.4)
    for P, h in ((PORCH_N, 20.0), (PORCH_S, 20.0)):
        skirted(P, FOUND, h, lambda m, L: m[1] < 68.6)
        A.deck("hormigon_claro", P, h, W * 0.95)
        zs = max(p[1] for p in P)
        xs = [p[0] for p in P if abs(p[1] - zs) < 0.6]
        xm = (min(xs) + max(xs)) / 2
        with at(0, xm, zs):
            o = A.op(0, 2.8, 8.0, 15.5)
            A.band(M, o, 0.4, WL, 0.1); A.recess(M, o, 0.0, W, GL, 0.05); A.tracery(M, o, WL, 0.09, 3, 0.18)
    # the great buttresses of the nave, faced with niches
    for x0, x1 in ((-9.7, -6.0), (6.7, 10.4)):
        x = (x0 + x1) / 2
        A.bx(S, x0, x1, FOUND, 30.0, 68.4, 75.7, W, "xXzZ")
        A.up(M, [(x0, 30.0, 75.7), (x1, 30.0, 75.7), (x1, 34.0, 72.6), (x0, 34.0, 72.6)], WT)
        for q in (x0, x1):
            A.add(S, [(q, 30, 68.4), (q, 30, 75.7), (q, 34, 72.6), (q, 34, 68.4)], W, (q - x, 0, 0))
        A.bx(S, x0, x1, 34.0, 39.0, 68.4, 72.6, W)
        for y in (4.0, 11.0, 18.0, 24.0, 29.5):
            with at(0, x, 75.7):
                A.cornice(M, -1.85, 1.85, y, 0.6, 0.35, WL, 0.0, ends=True)
        with at(0, x, 75.7):
            for y0, y1 in ((4.8, 10.8), (11.8, 17.8), (18.8, 23.8)):
                ribs([-1.6, -0.53, 0.53, 1.6], y0, y1, 0.0)
                for u in (-1.06, 0, 1.06):
                    figure(u, y0 + 1.6, 0.25, 2.2)
        pin(x, 70.6, 39.0, 1.15, 12.0, 4)
        for dx in (-1.45, 1.45):
            for z in (72.2, 69.0):
                pin(x + dx, z, 39.0, 0.35, 6.4, 1)
            pin(x + dx, 75.0, 29.0, 0.35, 6.5, 1)
    for x in (-XA, XA, -XC, XC):
        A.bx(S, x - 1.0, x + 1.0, FOUND, Y_AI + 2.4, ZW, ZW + 3.6, W)
        pin(x, ZW + 1.8, Y_AI + 2.4, 0.85, 9.4, 3)
        for dx in (-0.8, 0.8):
            pin(x + dx, ZW + 3.2, Y_AI + 2.4, 0.22, 4.0, 0)
    for s in (-1, 1):
        A.bx(S, s * XO - 1.2, s * XO + 1.2, FOUND, Y_CH + 2.4, ZW - 1.2, ZW + 1.2, W)
        pin(s * XO, ZW, Y_CH + 2.4, 0.95, 9.0, 3)
        for x0, x1, y in ((XC, XO, Y_CH), (XA, XC, Y_AI), (XN, XA, Y_AI)):
            with at(0, s * (x0 + x1) / 2, ZW):
                A.rect(S, -(x1 - x0) / 2, (x1 - x0) / 2, FOUND, y, W); rail(x1 - x0, y)
    with at(0, 0, ZW):                                       # the front of the nave with its rose
        big_rose(2 * XN, 24, Y_NV, 30.6, 3.9)
        rail(2 * XN, Y_NV)
    # the transept fronts
    for s in (-1, 1):
        with at(90 * s, s * XT, -0.1):
            big_rose(17.0, 22.0, Y_NV, 30.0, 4.3)
            rail(14.0, Y_NV)
            for u in (-4.0, 0, 4.0):
                pin(u, 0, Y_NV + 1.3, 0.32, 5.0, 1)
        q = N_PORCH if s < 0 else [(41.2, -8.7), (43.8, -8.0), (43.8, 7.8), (41.2, 8.4)]
        top = 27.0 if s < 0 else 22.0
        xf = -42.0 if s < 0 else 43.8
        skirted(q, FOUND, top, lambda m, L: abs(m[0]) < 41.25 or abs(m[0] - xf) < 0.2)
        A.deck("hormigon_claro", q, top, W * 0.95)
        with at(90 * s, xf, 0.4 if s < 0 else -0.1):
            LL = 11.6 if s < 0 else 15.8
            portal(LL, 8.4, 11.6, top, 6, 19.6 if s < 0 else 17.0, WL)
            ribs(np.linspace(-LL / 2 + .3, LL / 2 - .3, 14 if s < 0 else 18), 20.4 if s < 0 else 17.4, top - 0.9, 0.0)
            for k in (-1, 1):
                ribs(k * np.linspace(4.5, LL / 2 - 0.2, 3 if s < 0 else 5)[::k], 5.0, 15.0, 0.0)
            rail(LL, top)
            for u in np.linspace(-LL / 2 + 0.4, LL / 2 - 0.4, 6):
                pin(u, 0.1, top, 0.28, 5.0, 1)


def big_rose(L, y0, y1, yc, r):
    """A rose window at the back of a deep arched recess."""
    o = A.op(0, 2 * r + 2.2, yc - r - 1.0, min(yc + r + 1.1, y1 - 0.9), r + 1.1)
    A.wall(S, -L / 2, L / 2, y0, y1, W, 0.0, [o])
    b = A.recess(M, o, 1.1, W, W, 0.0, k=0.93, n=6)
    A.rose(M, 0, yc, r, WL, GL, -1.05, petals=12, t=0.2, seg=28)
    A.band(M, o, 0.4, WL, 0.1, n=6)


def crossing():
    x0, x1, z0, z1 = -7.6, 7.6, -7.6, 7.8
    for a, L, x, z in ((0, x1 - x0, 0, z1), (180, x1 - x0, 0, z0), (90, z1 - z0, x1, 0.1), (-90, z1 - z0, x0, 0.1)):
        with at(a, x, z):
            al = [A.op(0, 1.9, Y_NV + 1.0, Y_NV + 5.0), A.op(-2.7, 1.3, Y_NV + 1.0, Y_NV + 3.7), A.op(2.7, 1.3, Y_NV + 1.0, Y_NV + 3.7)]
            A.wall(S, -L / 2, L / 2, Y_NV - 1, Y_CR, W, 0.0, al)
            for o in al:
                A.window(M, o, 0.6, W, GL, lights=2, t=0.13, mould=0.22, cm=WL)
            rail(L, Y_CR, h=1.8)
            rail(L * 0.9, Y_CR + 2.0, -0.7, h=1.2)
            for u in (-2.6, 2.6):
                pin(u, 0.0, Y_CR + 1.7, 0.3, 4.2, 1)
    vault(x0, x1, z0, z1, Y_CR + 0.1, 1.8)
    for x in (x0 - 0.4, x1 + 0.4):
        for z in (z0 - 0.4, z1 + 0.4):
            A.prism(M, 1.25, 1.25, Y_NV, 43.4, W, 8, x, z)
            A.prism(M, 1.4, 1.4, 43.4, 43.9, WL, 8, x, z, "tb")
            pin(x, z, 43.9, 0.75, 9.6, 4)
            for k in range(4):
                with at(90 * k + 45, x, z):
                    pin(0, 1.15, 41.2, 0.24, 5.6, 1)


# ── Renaissance pieces ──
def flame(x, z, y, s=1.0, c=WT):
    """The candelabrum that crowns every pilaster."""
    A.bx(M, x - 0.36 * s, x + 0.36 * s, y, y + 1.15, z - 0.36 * s, z + 0.36 * s, c)
    A.lat(M, [(0.2 * s, 0), (0.36 * s, 0.4 * s), (0.27 * s, 1.0 * s), (0.17 * s, 1.35 * s), (0.27 * s, 1.55 * s), (0, 2.4 * s)], c, 5, x, z, y + 1.15)


def rbal(L, y, w=0.0, n=None, s=1.0):
    A.balustrade(M, -L / 2, L / 2, y, 1.15, WT, w, step=0.85, th=0.26)
    n = max(1, round(L / 5.6)) if n is None else n
    for i in range(n):
        flame(-L / 2 + i * L / n, w - 0.15, y, s)


def facade(L, top, us, win=True, c=W):
    """A bay system: plinth, pilasters, entablature and windows with little pediments."""
    h = L / 2
    ops = []
    for u in us if win else ():
        ops += [A.op(u, 1.25, top * 0.42, top * 0.42 + 2.3, 0)]
    A.wall(S, -h, h, FOUND, top, c, 0.0, ops)
    A.bx(M, -h - 0.25, h + 0.25, FOUND, 1.9, 0, 0.28, WL, "xXZY")
    A.cornice(M, -h - 0.1, h + 0.1, top * 0.3, 0.3, 0.2, WL)
    for o in ops:
        A.recess(M, o, 0.4, c, GL, 0.0)
        u = o[0]
        for k in (-0.35, 0, 0.35):
            A.rect("hierro", u + k - 0.03, u + k + 0.03, o[2], o[3], IRON, -0.12)
        for y in (0.6, 1.2, 1.8):
            A.rect("hierro", u - 0.62, u + 0.62, o[2] + y - 0.03, o[2] + y + 0.03, IRON, -0.11)
        for q in (-1, 1):
            A.bx(M, u + q * 0.8 - 0.16, u + q * 0.8 + 0.16, o[2] - 0.2, o[3] + 0.1, 0, 0.16, WL, "xXZ")
        A.bx(M, u - 1.1, u + 1.1, o[2] - 0.4, o[2] - 0.12, 0, 0.26, WL, "xXZYy")
        A.bx(M, u - 1.1, u + 1.1, o[3] + 0.1, o[3] + 0.42, 0, 0.28, WL, "xXZYy")
        A.slab(M, [(u + 1.15 * math.cos(t), o[3] + 0.42 + 0.7 * math.sin(t)) for t in np.linspace(0, math.pi, 7)], 0, 0.22, WL)
    n = max(1, round(L / 4.8))
    for i in range(n + 1):
        u = -h + 0.45 + (L - 0.9) * i / n
        A.pilaster(M, u, top * 0.34, top - 1.3, 0.75, 0.22, WL, 0.0, "tuscan")
        A.bx(M, u - 0.5, u + 0.5, 0.0, top * 0.3, 0.2, 0.36, WL, "xXZ")
    A.bx(M, -h, h, top - 1.35, top - 1.0, 0, 0.3, WL, "ZYy")
    A.cornice(M, -h - 0.4, h + 0.4, top - 0.5, 0.5, 0.6, WL, 0.0)


def rows(L, step=4.8):
    n = max(1, round(L / step))
    return [-L / 2 + 0.45 + (L - 0.9) * (i + 0.5) / n for i in range(n)]


def annexes():
    for P, y in ((S_ANNEX, 12.0), (SW_ANNEX, 9.8)):
        for a, b, L in sides(P):
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            out = m[0] > 60 or m[1] < -57 or (y < 10 and m[1] > 52) or (9 < abs(m[1]) < 10 and m[0] > 45) or (y < 10 and abs(m[1] - 9) < 1.5 and m[0] > 47)
            with side(a, b):
                if out and L > 1.5:
                    east = m[1] < -61 and L > 20
                    if east:                                 # the wall of the Sala Capitular: two great round windows
                        facade(L, y, [u for u in rows(L) if u > 2.0])
                        for u in (-10.4, -5.6):
                            A.disc(M, u, 7.8, 1.35, GL, 0.03, 18)
                            A.ring(M, u, 7.8, 1.25, 1.75, WL, 0.12, 18)
                    else:
                        us = rows(L)
                        facade(L, y, us if y < 10 else [u for k, u in enumerate(us) if not (L > 30 and k < 4)])
                    rbal(L, y, 0.3)
                else:
                    A.rect(S, -L / 2, L / 2, FOUND, y + 1.0, W)
        ring = P
        A.deck("hormigon_claro", ring, y, arr((0.80, 0.73, 0.63)))
    A.deck("losas", SW_COURT, 0.05, arr((0.78, 0.74, 0.68)))
    for a, b, L in sides(SW_COURT[::-1]):                    # the little court
        with side(b, a):
            A.rect(S, -L / 2, L / 2, 0, 9.8, W)
    # the glass roof over it
    A.deck("glass", [(p[0], p[1]) for p in SW_COURT], 9.9, arr((0.72, 0.74, 0.74)))
    # the canopy of the visitors' entrance before the Puerta del Príncipe
    cx, cz = 53.0, -0.2
    P = [(cx + 9.6 * math.cos(t) * k, cz + 8.6 * math.sin(t) * k) for t, k in ((2 * math.pi * (i + .5) / 8, 1.0) for i in range(8))]
    for i in range(8):
        a, b = P[i], P[(i + 1) % 8]
        A.add("tela", [(a[0], 7.4, a[1]), (b[0], 7.4, b[1]), (cx, 9.0, cz)], arr((0.93, 0.92, 0.88)) * (1.0 if i % 2 else 0.97), (0, 1, 0))
        A.limb("hierro", (a[0], 0, a[1]), (a[0], 7.45, a[1]), 0.09, 0.07, IRON * 3, 5)
        A.limb("hierro", (a[0], 7.47, a[1]), (cx, 9.05, cz), 0.07, 0.07, IRON * 3, 4)
    with at(90, 65.0, 0):                                    # railing towards the square
        for u in np.arange(-8.4, 8.5, 0.42):
            A.bx("hierro", u - 0.03, u + 0.03, 0.3, 3.2, -0.03, 0.03, IRON, "xXzZ")
        for y in (0.4, 2.8):
            A.bx("hierro", -8.6, 8.6, y, y + 0.08, -0.04, 0.04, IRON, "zZY")
        for u in (-8.6, -2.9, 2.9, 8.6):
            A.bx(M, u - 0.45, u + 0.45, FOUND, 3.6, -0.45, 0.45, WL); flame(u, 0, 3.4, 0.8)
    # the Sacristía Mayor
    for a, b, L in sides(SACRISTIA):
        with side(a, b):
            h = L / 2
            al = [A.op(u, 1.9, 14.2, 17.6, 0.95) for u in ((-L / 4, L / 4) if L > 15 else ())]
            A.wall(S, -h, h, 10.0, 20.0, W, 0.0, al)
            for o in al:
                A.recess(M, o, 0.45, W, GL); A.band(M, o, 0.3, WL, 0.08)
            A.cornice(M, -h - 0.3, h + 0.3, 19.4, 0.6, 0.5, WL)
            rbal(L, 20.0, 0.2)
    A.deck("hormigon_claro", SACRISTIA, 20.0, arr((0.78, 0.72, 0.62)))
    x, z = SAC_DOME
    A.prism(M, 7.7, 7.7, 20.0, 21.2, WL, 24, x, z)
    A.lat("ladrill", [(7.4 * math.cos(t), 21.2 + 7.7 * math.sin(t)) for t in np.linspace(0, 1.32, 9)], arr((0.85, 0.735, 0.575)), 24, x, z)
    for k in range(8):
        with at(45 * k, x, z):
            for t0, t1 in zip(np.linspace(0, 1.32, 7), np.linspace(0, 1.32, 7)[1:]):
                p, q = (7.55 * math.cos(t0), 21.2 + 7.8 * math.sin(t0)), (7.55 * math.cos(t1), 21.2 + 7.8 * math.sin(t1))
                A.up(M, [(-0.32, p[1], p[0]), (0.32, p[1], p[0]), (0.32, q[1], q[0]), (-0.32, q[1], q[0])], WL)
        if k % 2:
            with at(45 * k, x, z):
                flame(0, 10.6, 20.0, 1.5)
    lantern(x, z, 28.6, 1.8, 2.9, WL)
    # the oval dome of the Sala Capitular
    x, z = SALA_C
    n = 24
    for (r0, y0), (r1, y1) in zip([(1.0, 12.0), (1.0, 13.0), (0.9, 14.2), (0.66, 15.2), (0.34, 15.9)], [(1.0, 13.0), (0.9, 14.2), (0.66, 15.2), (0.34, 15.9), (0.18, 16.1)]):
        for i in range(n):
            t0, t1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            A.add("hormigon_claro", [(x + 6.3 * r0 * math.cos(t0), y0, z + 4.2 * r0 * math.sin(t0)), (x + 6.3 * r0 * math.cos(t1), y0, z + 4.2 * r0 * math.sin(t1)),
                                     (x + 6.3 * r1 * math.cos(t1), y1, z + 4.2 * r1 * math.sin(t1)), (x + 6.3 * r1 * math.cos(t0), y1, z + 4.2 * r1 * math.sin(t0))], arr((0.84, 0.77, 0.66)), (math.cos((t0 + t1) / 2), 0.6, math.sin((t0 + t1) / 2)))
    lantern(x, z, 15.9, 1.2, 1.9, WL)


def lantern(x, z, y, r, h, c, cap=None):
    """An open round lantern: posts, dark within, cornice and its cap."""
    A.prism(M, r + 0.25, r + 0.25, y, y + 0.35, c, 16, x, z)
    A.prism(M, r - 0.35, r - 0.35, y + 0.35, y + h, DARK * 1.6, 8, x, z, "")
    for k in range(8):
        with at(45 * k, x, z):
            w = 2 * r * math.tan(math.pi / 8)
            o = A.op(0, w * 0.6, y + 0.4, y + h - 0.35, w * 0.3)
            A.wall(M, -w / 2, w / 2, y + 0.3, y + h, c, r, [o])
            A.recess(M, o, 0.3, c, DARK, r, pane=False, n=3)
        with at(45 * k + 22.5, x, z):
            A.bx(M, -0.12, 0.12, y + 0.35, y + h, r, r + 0.25, c, "xXZ")
    A.prism(M, r + 0.4, r + 0.4, y + h, y + h + 0.3, c, 16, x, z, "tb")
    if cap is None:
        A.lat(M, [(r + 0.15, 0), (r * 0.95, 0.35 * r), (r * 0.6, 0.75 * r), (0.15, 1.0 * r), (0.1, 1.3 * r), (0.2, 1.45 * r), (0, 1.7 * r)], DOME, 16, x, z, y + h + 0.3)
        A.prism("hierro", 0.05, 0.03, y + h + 0.3 + 1.6 * r, y + h + 1.6 + 1.6 * r, IRON, 4, x, z)


def capilla_real():
    x0, x1, z0, z1 = CAP_REAL
    cx, cz = CR_C
    ring = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    for a, b, L in sides(ring):
        with side(a, b):
            h = L / 2
            al = [A.op(u, 2.6, 22.5, 28.5, 1.3) for u in (-h * 0.45, h * 0.45)]
            A.wall(S, -h, h, FOUND, 32.0, W, 0.0, al)
            for o in al:
                A.recess(M, o, 0.6, W, GL, n=5); A.band(M, o, 0.4, WL, 0.1, n=5)
                A.rect(M, o[0] - 0.09, o[0] + 0.09, 22.5, 28.4, WL, -0.4)
            for u in (-h + 0.6, 0, h - 0.6):
                A.pilaster(M, u, 18.6, 30.2, 0.95, 0.28, WL, 0.0, "tuscan")
            A.cornice(M, -h - 0.4, h + 0.4, 17.9, 0.6, 0.4, WL)
            A.bx(M, -h, h, 30.2, 30.6, 0, 0.35, WL, "ZYy")
            A.cornice(M, -h - 0.5, h + 0.5, 31.3, 0.7, 0.7, WL)
            rbal(L, 32.0, 0.2, 4)
    A.deck("hormigon_claro", ring, 32.0, arr((0.82, 0.74, 0.63)))
    for k in range(5):                                       # the dome on its steps
        A.prism(M, 7.7 - 0.42 * k, 7.7 - 0.42 * k, 32.0 + 0.42 * k, 32.42 + 0.42 * k, DOME * (1.0 + 0.03 * (k % 2)), 32, cx, cz)
    A.lat("mamposter", [(6.0 * math.cos(t), 34.1 + 3.1 * math.sin(t)) for t in np.linspace(0, 1.25, 7)], DOME, 32, cx, cz)
    lantern(cx, cz, 36.7, 2.25, 3.3, BELL, cap=1)
    n = 16                                                   # its cupola of blue and white tiles
    P = [(2.5, 40.3), (2.42, 40.9), (2.05, 41.6), (1.35, 42.15), (0.25, 42.45)]
    for i in range(n):
        t0, t1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        for j, ((r0, y0), (r1, y1)) in enumerate(zip(P, P[1:])):
            c = arr((0.30, 0.42, 0.66)) if (i + j) % 2 else arr((0.90, 0.91, 0.90))
            A.add("azulejo", [(cx + r0 * math.cos(t0), y0, cz + r0 * math.sin(t0)), (cx + r0 * math.cos(t1), y0, cz + r0 * math.sin(t1)), (cx + r1 * math.cos(t1), y1, cz + r1 * math.sin(t1)), (cx + r1 * math.cos(t0), y1, cz + r1 * math.sin(t0))], c, (math.cos((t0 + t1) / 2), 0.6, math.sin((t0 + t1) / 2)))
    A.lat("bronce", [(0.25, 0), (0.32, 0.3), (0, 0.6)], BRZ, 8, cx, cz, 42.4)
    A.prism("hierro", 0.06, 0.04, 42.9, 44.4, IRON, 4, cx, cz)
    A.bx("hierro", cx - 0.4, cx + 0.4, 43.8, 43.9, cz - 0.04, cz + 0.04, IRON)
    # the round apse and the two side chapels, in three storeys
    for P, top, ys, keep in ((APSE_E, 25.4, (9.4, 17.6), lambda m: m[1] < -59.95), (APSE_N, 18.0, (9.4,), lambda m: m[1] < -50.5 and not (m[0] > -9.8)), (APSE_S, 18.0, (9.4,), lambda m: m[1] < -50.5 and m[0] > 8.8)):
        for a, b, L in sides(P):
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            with side(a, b):
                h = L / 2
                if not keep(m):
                    A.rect(S, -h, h, FOUND, top, W); continue
                A.rect(S, -h, h, FOUND, top, W)
                A.bx(M, -h - 0.1, h + 0.1, FOUND, 2.0, 0, 0.35, WL, "xXZY")
                for y in ys + (top - 0.8,):
                    A.bx(M, -h - 0.05, h + 0.05, y - 1.2, y - 0.9, 0, 0.2, WL, "ZYy")
                    A.cornice(M, -h - 0.25, h + 0.25, y, 0.8, 0.6, WL)
                y0 = 2.0
                for y in ys + (top - 0.8,):
                    for u in (-h + 0.3, h - 0.3):
                        A.pilaster(M, u, y0, y - 1.2, 0.5, 0.2, WL, 0.0, "tuscan")
                    if L > 2.4:                              # a coat of arms or a window in each panel
                        ym = (y0 + y - 1.2) / 2
                        if y == ys[-1] or (y > 20):
                            A.slab(M, [(-0.65, ym + 1.1), (0.65, ym + 1.1), (0.65, ym - 0.3), (0, ym - 1.2), (-0.65, ym - 0.3)], 0, 0.25, WL)
                            A.ring(M, 0, ym, 0.95, 1.2, WL, 0.12, 12)
                        elif y > 12:
                            o = A.op(0, 1.1, ym - 1.4, ym + 1.6, 0.55)
                            A.recess(M, o, 0.0, W, GL, 0.02); A.band(M, o, 0.25, WL, 0.1)
                    y0 = y + 0.8
                rbal(L, top, 0.35, 1, 0.85)
        A.deck("hormigon_claro", P, top, arr((0.84, 0.76, 0.65)))
    n = 14
    pr = [(7.0, 25.4), (6.7, 26.9), (5.5, 28.5), (3.4, 29.7), (0.3, 30.2)]
    for i in range(n):
        t0, t1 = math.pi * i / n, math.pi * (i + 1) / n
        for (r0, y0), (r1, y1) in zip(pr, pr[1:]):
            A.add("mamposter", [(-0.6 + r0 * math.cos(t0), y0, -57.8 - r0 * math.sin(t0)), (-0.6 + r0 * math.cos(t1), y0, -57.8 - r0 * math.sin(t1)), (-0.6 + r1 * math.cos(t1), y1, -57.8 - r1 * math.sin(t1)), (-0.6 + r1 * math.cos(t0), y1, -57.8 - r1 * math.sin(t0))], DOME * 1.05, (math.cos((t0 + t1) / 2), 0.6, -math.sin((t0 + t1) / 2)))
    for x in (-11.0, 10.2):                                  # the two belfries beside the block
        z = -56.6
        A.bx(S, x - 1.75, x + 1.75, FOUND, 32.0, z - 1.75, z + 1.75, W, "xXzZ")
        for y in (17.9, 25.0, 31.3):
            A.mould(M, rect_ring(x - 1.75, x + 1.75, z - 1.75, z + 1.75), [(0, y), (0.4, y + 0.35), (0.4, y + 0.7), (0, y + 0.7)], WL)
        A.up(M, [(x - 1.75, 32, z - 1.75), (x + 1.75, 32, z - 1.75), (x + 1.75, 32, z + 1.75), (x - 1.75, 32, z + 1.75)], WL)
        for k in range(4):
            with at(90 * k, x, z):
                o = A.op(0, 1.3, 32.4, 35.4, 0.65)
                A.wall(M, -1.4, 1.4, 32.0, 36.2, WL, 1.4, [o]); A.recess(M, o, 0.5, W, DARK, 1.4)
                A.cornice(M, -1.6, 1.6, 36.2, 0.4, 0.3, WL, 1.4)
                pin(1.35, 1.35, 36.6, 0.2, 2.2, 0)
        A.prism(M, 1.3, 0.0, 36.6, 41.6, WT, 4, x, z, "")
        A.prism("hierro", 0.05, 0.03, 41.4, 42.9, IRON, 4, x, z)


# ── The Giralda ──
def sebka(u0, u1, y0, y1, w, nu=3, c=BL, t=0.2):
    """The net of lozenges in raised brick over a darker ground, on two blind arches."""
    A.rect("ladrill", u0, u1, y0, y1, BD, w + 0.02)
    A.bx("ladrill", u0 - 0.18, u0, y0, y1 + 0.18, w, w + 0.14, c, "xXZ")
    A.bx("ladrill", u1, u1 + 0.18, y0, y1 + 0.18, w, w + 0.14, c, "xXZ")
    A.bx("ladrill", u0, u1, y1, y1 + 0.18, w, w + 0.14, c, "ZYy")
    ya = y0 + 2.6
    g = (u1 - u0) / 2
    for k in range(2):
        um = u0 + (k + 0.5) * g
        o = A.op(um, g - 0.42, y0, ya, 0.62 * g)
        A.band("ladrill", o, 0.2, c, w + 0.12, n=4)
        A.bx(M, um - g / 2 - 0.09, um - g / 2 + 0.09, y0, ya - 0.62 * g, w, w + 0.2, MB, "xXZ")
    A.bx(M, u1 - 0.18, u1, y0, ya - 0.62 * g, w, w + 0.2, MB, "xXZ")
    du = (u1 - u0) / nu
    nv = max(2, round((y1 - ya) / (du * 1.35)))
    dv = (y1 - ya) / nv
    for j in range(nv):
        for i in range(nu):
            a, b = u0 + i * du, ya + j * dv
            m = a + du / 2
            for p, q, r_ in (((a, b + dv * 0.5), (a + du * 0.28, b + dv * 0.72), (m, b + dv)), ((m, b + dv), (a + du * 0.72, b + dv * 0.72), (a + du, b + dv * 0.5)),
                             ((a, b + dv * 0.5), (a + du * 0.28, b + dv * 0.28), (m, b)), ((m, b), (a + du * 0.72, b + dv * 0.28), (a + du, b + dv * 0.5))):
                A.bar("ladrill", p, q, t, c, w + 0.12)
                A.bar("ladrill", q, r_, t, c, w + 0.12)


def ajimez(y, w, twin=True, balcony=True):
    """A Moorish window: alfiz, twin horseshoe arches on a white column, and the later balcony."""
    A.rect("ladrill", -1.75, 1.75, y - 0.3, y + 4.2, BL, w + 0.03)
    for a, b, c0, d in ((-1.85, -1.65, y - 0.3, y + 4.3), (1.65, 1.85, y - 0.3, y + 4.3), (-1.85, 1.85, y + 4.2, y + 4.4)):
        A.bx("ladrill", a, b, c0, d, w, w + 0.13, BD * 1.1, "xXZYy")
    for u in ((-0.55, 0.55) if twin else (0.0,)):
        o = A.op(u, 0.85 if twin else 1.3, y, y + (2.5 if twin else 3.0), 0.55)
        A.recess("ladrill", o, 0.0, BD, DARK, w + 0.05, n=4)
        A.band("ladrill", o, 0.18, MB, w + 0.1, n=4)
    if twin:
        A.lat("marmol", [(0.1, 0), (0.1, 1.7), (0.18, 1.95)], MB, 6, 0, w + 0.14, y)
    A.band("ladrill", A.op(0, 2.7, y + 1.9, y + 3.8, 1.35), 0.22, BD * 1.1, w + 0.1, n=5)
    if balcony:
        A.bx("marmol", -1.45, 1.45, y - 0.55, y - 0.25, w, w + 0.95, MB, "xXZYy")
        A.balustrade("marmol", -1.4, 1.4, y - 0.25, 0.95, MB, w + 0.9, step=0.4, th=0.14)
        for q in (-1, 1):
            with at(90 * q, q * 1.4, w + 0.45):
                A.rect("marmol", -0.42, 0.42, y - 0.25, y + 0.7, MB, 0.0)


def lily(x, z, y, s=1.0):
    A.lat("bronce", [(0.3 * s, 0), (0.55 * s, 0.5 * s), (0.5 * s, 0.9 * s), (0.2 * s, 1.3 * s), (0.28 * s, 1.5 * s), (0, 1.6 * s)], BRZ, 8, x, z, y)
    A.prism("bronce", 0.05 * s, 0.03 * s, y + 1.5 * s, y + 3.4 * s, BRZ, 4, x, z)
    for k in range(4):
        with at(90 * k + 45, x, z):
            A.add("bronce", [(0, y + 2.0 * s, 0.03), (0.02, y + 2.9 * s, 0.75 * s), (-0.02, y + 2.6 * s, 0.6 * s)], BRZ, (1, 0.2, 0))
            A.add("bronce", [(0, y + 2.0 * s, 0.03), (0.02, y + 2.9 * s, 0.75 * s), (-0.02, y + 2.6 * s, 0.6 * s)], BRZ, (-1, 0.2, 0))


def giralda():
    h = GW / 2
    with at(0, GX, GZ):
        for k in range(4):
            with at(90 * k):
                A.rect(S, -h, h, FOUND, 2.4, W * 0.97, h + 0.05)
                A.rect("ladrill", -h, h, 2.4, 50.85, BR, h)
                for y, tw, bal in ((8.0, False, True), (15.0, True, False), (21.6, False, True), (27.6, True, True), (33.6, True, True), (39.6, True, True)):
                    ajimez(y, h, tw, bal)
                for u in (-4.6, 4.6):                        # slits below
                    A.rect("ladrill", u - 0.15, u + 0.15, 5.0, 6.6, DARK, h + 0.03)
                for s in (-1, 1):
                    a, b = sorted((s * 2.35, s * 5.95))
                    sebka(a, b, 22.6, 33.6, h)
                    sebka(a, b, 35.0, 46.0, h)
                A.cornice("ladrill", -h - 0.1, h + 0.1, 46.5, 0.35, 0.2, BL, h)
                A.rect("ladrill", -h, h, 46.8, 50.0, BD * 1.12, h + 0.03)
                g = GW / 10
                for i in range(-1, 10):                      # the frieze of crossing arches
                    a, b = max(-h, -h + i * g), min(h, -h + (i + 2) * g)
                    o = A.op(-h + (i + 1) * g, 2 * g - 0.2, 46.9, 49.7, g - 0.1)
                    if 0 <= i <= 8:
                        A.band("ladrill", o, 0.18, BL, h + 0.1 + 0.02 * (i % 2), n=4)
                    if i >= 0:
                        A.lat("marmol", [(0.09, 0), (0.09, 1.5), (0.16, 1.7)], MB, 5, -h + i * g + 0.1, h + 0.12, 46.9)
                A.cornice(M, -h - 0.45, h + 0.45, 50.3, 0.75, 0.55, BELL, h)
                # the bell stage of Hernán Ruiz
                al = [A.op(0, 2.5, 52.3, 58.2, 1.25)] + [A.op(u, 1.35, 52.3, 56.9, 0) for u in (-4.75, -2.55, 2.55, 4.75)]
                A.wall(M, -h, h, 50.85, 60.45, BELL, h, al)
                for o in al:
                    A.recess(M, o, 1.0, BELL * 0.9, DARK, h, n=5)
                    A.balustrade("hierro", o[0] - o[1] / 2, o[0] + o[1] / 2, 52.3, 0.9, IRON * 2, h - 0.1, step=0.35, th=0.05)
                    r = 0.85 if o[1] > 2 else 0.5
                    A.lat("bronce", [(r, 0), (r * 0.8, r * 0.35), (r * 0.6, r * 1.2), (r * 0.35, r * 1.5), (0, r * 1.55)], BRZ, 10, o[0], h - 0.45, 54.2 if o[1] > 2 else 54.4)
                    A.bx("madera", o[0] - o[1] / 2, o[0] + o[1] / 2, 54.2 + r * 1.55, 54.5 + r * 1.55, h - 0.6, h - 0.3, WOOD, "zZYy")
                A.band(M, al[0], 0.35, WL, h + 0.1, n=5)
                for u in (-3.65, -1.55, 1.55, 3.65):
                    A.column(M, u, h + 0.12, 52.3, 57.0, 0.24, WL, "tuscan", 8)
                for u in (-6.2, 6.2):
                    A.pilaster(M, u, 51.2, 58.0, 0.85, 0.25, WL, h, "tuscan")
                for u in (-4.75, -2.55, 2.55, 4.75):
                    A.disc(M, u, 58.35, 0.42, DARK, h + 0.03, 12); A.ring(M, u, 58.35, 0.4, 0.6, WL, h + 0.08, 12)
                A.cornice(M, -h - 0.45, h + 0.45, 59.4, 1.0, 0.75, WL, h)
                A.balustrade(M, -h - 0.4, h + 0.4, 60.45, 1.15, BELL, h + 0.4, step=0.45, th=0.24)
        A.deck("hormigon_claro", rect_ring(-h, h, -h, h), 60.46, BELL * 0.95)
        for sx in (-1, 1):
            for sz in (-1, 1):
                A.bx(M, sx * h - 0.55, sx * h + 0.55, 60.45, 61.8, sz * h - 0.55, sz * h + 0.55, BELL)
                lily(sx * h, sz * h, 61.8, 1.45)
        for k in range(4):
            with at(90 * k):
                A.wall(M, -3.9, 3.9, 60.45, 65.3, BELL, 3.9, [])
                A.disc("marmol", 0, 63.0, 0.85, MB, 3.93, 16); A.ring("bronce", 0, 63.0, 0.8, 1.0, BRZ, 3.98, 16)
                for u in (-2.6, 2.6):
                    o = A.op(u, 0.9, 61.6, 63.9, 0.45)
                    A.recess(M, o, 0.0, BELL, DARK, 3.92); A.band(M, o, 0.18, WL, 4.0)
                A.cornice(M, -4.2, 4.2, 64.7, 0.7, 0.45, WL, 3.9)
                A.balustrade(M, -4.1, 4.1, 65.35, 0.95, BELL, 4.15, step=0.4, th=0.18)
                o = A.op(0, 2.6, 66.4, 71.2, 1.3)            # the stage of the stars
                A.wall(M, -3.3, 3.3, 65.3, 74.4, BELL, 3.3, [o])
                A.recess(M, o, 0.8, BELL * 0.9, DARK, 3.3, n=5); A.band(M, o, 0.3, WL, 3.38, n=5)
                for u in (-2.75, -1.85, 1.85, 2.75):
                    A.column(M, u, 3.42, 65.8, 71.6, 0.2, WL, "tuscan", 8)
                A.cornice(M, -3.6, 3.6, 71.7, 0.5, 0.35, WL, 3.3)
                A.rect(M, -3.0, 3.0, 72.5, 73.3, arr((0.55, 0.47, 0.36)), 3.33)
                for i in range(9):                           # TVRRIS FORTISSIMA NOMEN DNI
                    A.rect(M, -2.75 + i * 0.65, -2.4 + i * 0.65, 72.65, 73.15, BELL, 3.36)
                A.cornice(M, -3.75, 3.75, 73.7, 0.7, 0.5, WL, 3.3)
                A.balustrade(M, -3.6, 3.6, 74.4, 0.85, BELL, 3.6, step=0.4, th=0.16)
            for y, r in ((65.3, 4.1), (74.4, 3.55)):
                with at(90 * k + 45):
                    flame(0, r * 1.4, y, 0.6, BELL)
        A.up(M, [(-3.3, 74.4, -3.3), (3.3, 74.4, -3.3), (3.3, 74.4, 3.3), (-3.3, 74.4, 3.3)], BELL)
        A.up(M, [(-3.9, 65.3, -3.9), (3.9, 65.3, -3.9), (3.9, 65.3, 3.9), (-3.9, 65.3, 3.9)], BELL)
        A.prism(M, 2.7, 2.7, 74.4, 75.0, WL, 16)                # the round stage of the carambolas
        A.prism(M, 1.75, 1.75, 75.0, 80.4, BELL * 0.93, 8, caps="")
        for k in range(8):
            with at(45 * k):
                A.recess(M, A.op(0, 0.85, 75.4, 78.6, 0.42), 0.0, BELL, DARK, 1.77, n=3)
            with at(45 * k + 22.5):
                A.column(M, 0, 2.2, 75.0, 79.6, 0.19, WL, "tuscan", 7)
                A.ball("bronce", 0, 81.2, 2.5, 0.26, BRZ, 6)
        A.prism(M, 2.55, 2.55, 79.6, 80.9, WL, 16, caps="tb")
        A.lat(M, [(1.9, 80.9), (1.85, 82.2), (1.45, 83.2), (1.6, 83.5), (1.3, 84.4), (0.8, 85.4), (0.95, 85.7), (0.5, 86.5), (0.3, 87.0)], BELL, 16)
        A.ball("bronce", 0, 87.7, 0, 0.72, BRZ, 12)
        A.prism("bronce", 0.22, 0.16, 88.3, 90.7, BRZ, 6)
        A.ball("bronce", 0, 89.4, 0, 0.4, BRZ, 8)
        A.lat("bronce", [(0.65, 0), (0.55, 0.9), (0.33, 1.8), (0.38, 2.3), (0.12, 2.75), (0.2, 2.95), (0.17, 3.2), (0, 3.4)], BRZ, 9, 0, 0, 90.7)
        A.limb("bronce", (0, 90.9, -0.85), (0, 95.2, -0.85), 0.05, 0.04, BRZ, 4)
        A.limb("bronce", (0, 93.1, -0.2), (0, 93.0, -0.85), 0.09, 0.07, BRZ, 4)
        A.limb("bronce", (0, 93.1, 0.2), (0, 92.6, 0.95), 0.09, 0.07, BRZ, 4)
        A.limb("bronce", (0, 92.6, 0.95), (0, 94.0, 1.15), 0.05, 0.02, BRZ, 4)
        for q in (-1, 1):
            A.add("bronce", [(0, 93.4, -0.85), (0, 95.1, -0.85), (0, 94.9, -2.3), (0, 94.2, -2.6), (0, 93.6, -2.2)], BRZ, (q, 0, 0))


# ── The patio, its ranges and the Sagrario ──
def gable(P, axis, eave, ridge):
    x0, x1 = min(p[0] for p in P), max(p[0] for p in P)
    z0, z1 = min(p[1] for p in P), max(p[1] for p in P)
    if axis == "z":
        A.hip("teja", [(x0 - .3, z1), (x0 - .3, z0), (x1 + .3, z0), (x1 + .3, z1)], eave, ridge - eave, TL_)
        for q, z in ((0, z1), (180, z0)):
            with at(q, (x0 + x1) / 2, z):
                A.flat("ladrill", [(-(x1 - x0) / 2, eave), ((x1 - x0) / 2, eave), (0, ridge)], BL)
    else:
        A.hip("teja", [(x0, z0 - .3), (x1, z0 - .3), (x1, z1 + .3), (x0, z1 + .3)], eave, ridge - eave, TL_)
        for q, x in ((90, x1), (-90, x0)):
            with at(q, x, (z0 + z1) / 2):
                A.flat("ladrill", [(-(z1 - z0) / 2, eave), ((z1 - z0) / 2, eave), (0, ridge)], BL)


PL = arr((0.90, 0.81, 0.65))


def stepped(L, y, c=PL):
    A.cornice("ladrill", -L / 2, L / 2, y - 0.3, 0.3, 0.12, c)
    n = max(1, round(L / 1.9))
    for i in range(n):
        u = -L / 2 + (i + 0.5) * L / n
        A.bx("plaster", u - 0.62, u + 0.62, y, y + 0.55, -0.55, 0, c, "xXzZY")
        A.bx("plaster", u - 0.38, u + 0.38, y + 0.55, y + 1.05, -0.55, 0, c, "xXzZY")
        A.bx("plaster", u - 0.16, u + 0.16, y + 1.05, y + 1.45, -0.55, 0, c, "xXzZY")


def court_wall(L, y, step=5.1, upper=False):
    """The Almohad galleries: pointed horseshoe arches between brick piers."""
    n = max(1, round(L / step))
    al = [T.op("ph", -L / 2 + (i + 0.5) * L / n, 3.1, 0, 5.6) for i in range(n)]
    ed = [-L / 2 + i * L / n for i in range(n + 1)]
    for o, a, b in zip(al, ed, ed[1:]):
        P = T.outline(o)
        A.flat("ladrill", [(a, FOUND), (P[0][0], FOUND)] + P + [(P[-1][0], FOUND), (b, FOUND), (b, y), (a, y)], BL)
        T.reveal("ladrill", o, 1.6, BR, DARK * 1.5)
        T.arch("ladrill", o, 0.35, BR, 0.05)
        if upper:
            q = A.op((a + b) / 2, 1.3, 8.0, 10.2, 0)
            A.recess("ladrill", q, 0.0, BL, GL, 0.02); A.band("ladrill", q, 0.2, WL, 0.07)
    for a in ed:
        A.bx("ladrill", a - 0.45, a + 0.45, FOUND, y - 1.2, 0, 0.5, BR, "xXZY")


def patio():
    A.deck("suelo", PATIO, 0.04, arr((0.80, 0.70, 0.58)))
    xs, zs = (-79.8, -73.2, -66.7, -60.3, -53.8, -47.0), (-21.2, -14.5, -8.2, -2.2, 3.9, 10.2, 18.6, 24.6, 31.0, 37.8, 43.6)
    for x in xs:
        A.up("losas", [(x - 0.22, 0.07, -24), (x + 0.22, 0.07, -24), (x + 0.22, 0.07, 49), (x - 0.22, 0.07, 49)][::-1], arr((0.62, 0.52, 0.42)))
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            if (j == 5 and i in (2, 3)) or (x > -48 and -9 < z < 8):
                continue
            x_, z_ = x + R.uniform(-0.3, 0.3), z + R.uniform(-0.3, 0.3)
            A.limb("madera", (x_, 0, z_), (x_, 2.2, z_), 0.16, 0.12, arr((0.42, 0.34, 0.27)), 5)
            r = R.uniform(1.75, 2.2)
            A.clump(x_, 2.7, z_, r, (0.30, 0.42, 0.20), 40 * i + j, 6, 0.95)
            A.clump(x_ + 0.2, 3.9, z_, r * 0.72, (0.34, 0.47, 0.22), 40 * i + j + 700, 5, 0.9)
    x, z = -63.2, 14.4                                       # the fountain
    A.prism("marmol", 2.6, 2.6, 0, 0.55, MB, 8, x, z, "")
    A.prism("marmol", 2.25, 2.25, 0.2, 0.55, MB * 0.9, 8, x, z, "")
    for k in range(8):
        with at(45 * k, x, z):
            A.up("marmol", [(-1.08, 0.55, 2.6), (1.08, 0.55, 2.6), (0.93, 0.55, 2.25), (-0.93, 0.55, 2.25)], MB)
    A.prism("water", 2.25, 2.25, 0.38, 0.42, WATER, 8, x, z)
    A.lat("marmol", [(0.35, 0), (0.25, 0.9), (0.3, 1.1), (1.15, 1.4), (1.2, 1.55), (0.9, 1.45), (0, 1.4)], MB, 12, x, z)
    # the ranges
    for P in (N_RANGE_W, N_RANGE_E):
        z0, z1 = min(p[1] for p in P), max(p[1] for p in P)
        L, zm = z1 - z0, (z0 + z1) / 2
        with at(-90, -94.8, zm):                             # Calle Alemanes: buttresses, merlons, ashlar foot
            A.rect("plaster", -L / 2, L / 2, 3.2, 12.6, PL)
            A.rect("sillares", -L / 2, L / 2, FOUND, 3.2, W * 0.95, 0.05)
            n = max(1, round(L / 6.0))
            for i in range(n + 1):
                u = -L / 2 + 0.8 + (L - 1.6) * i / n
                A.bx("ladrill", u - 0.75, u + 0.75, FOUND, 11.6, 0, 1.0, BL, "xXZY")
            stepped(L, 12.6)
            for i in range(n):
                u = -L / 2 + 0.8 + (L - 1.6) * (i + 0.5) / n
                o = A.op(u, 1.0, 6.5, 8.6, 0)
                A.recess("plaster", o, 0.0, PL, GL, 0.02); A.band("plaster", o, 0.2, WL, 0.06)
        zb = -26.1 if z0 < 0 else z0
        with at(90, -83.6, (zb + z1) / 2):
            court_wall(z1 - zb, 12.6, upper=False)
        gable([(-94.2, z0), (-83.5, z0), (-83.5, z1), (-94.2, z1)], "z", 12.6, 15.6)
    for P in (E_RANGE_1, E_RANGE_2):
        z0, z1 = min(p[1] for p in P), max(p[1] for p in P)
        gable([(-85.1, z0), (-40.0 if z0 < -40 else -38.3, z0), (-38.3, z1), (-85.1, z1)], "x", 12.6, 15.6)
    with at(0, -61.1, -26.2):
        court_wall(45.6, 12.6, upper=True)
    with at(180, -70.9, -42.5):
        A.rect("ladrill", -23.9, 23.9, FOUND, 12.6, BL)
        A.rect("sillares", -23.9, 23.9, FOUND, 2.6, W * 0.95, 0.05)
        for u in np.linspace(-20, 20, 7):
            for y, h in ((2.8, 1.9), (7.4, 2.4)):
                o = A.op(u, 1.3, y, y + h, 0)
                A.recess("ladrill", o, 0.0, BL, GL, 0.07 if y < 3 else 0.02); A.band("ladrill", o, 0.22, WL, 0.1)
        for u in np.linspace(-23.3, 23.3, 8):
            A.bx("ladrill", u - 0.6, u + 0.6, FOUND, 11.8, 0, 0.7, BL, "xXZY")
        stepped(47.8, 12.6)
    # the Puerta del Perdón
    for a, b, L in sides(PERDON):
        with side(a, b):
            if L > 8 and abs(a[0] - b[0]) < 1:
                o = T.op("ph", 0, 4.6, 0, 9.2)
                P = T.outline(o)
                A.flat("plaster", [(-L / 2, FOUND), (P[0][0], FOUND)] + P + [(P[-1][0], FOUND), (L / 2, FOUND), (L / 2, 17), (-L / 2, 17)], PL)
                T.reveal("ladrill", o, 1.4, BL, DARK * 1.6)
                for i, t in enumerate((0.5, 1.0)):
                    T.arch("marmol" if i else "bronce", o, t, WL if i else arr((0.62, 0.48, 0.28)), 0.12 - 0.04 * i)
                for q in (-1, 1):
                    A.bx("plaster", q * 3.75 - 0.2, q * 3.75 + 0.2, 0, 11.4, 0, 0.22, WL, "xXZY")
                    figure(q * 3.2, 9.6, 0.4, 2.6)
                A.bx("plaster", -4.0, 4.0, 11.2, 11.6, 0, 0.3, WL, "xXZYy")
                A.slab("arenisca", [(-2.0, 12.0), (2.0, 12.0), (2.0, 15.0), (0, 16.4), (-2.0, 15.0)], 0, 0.2, WL)
            else:
                A.rect("plaster", -L / 2, L / 2, FOUND, 17, PL)
            if L > 3:
                stepped(L, 17.0)
    A.deck("hormigon_claro", PERDON, 17.0, arr((0.80, 0.72, 0.6)))
    with at(-90, -93.6, 14.1):                               # its bell gable
        al = [A.op(u, 1.3, 18.4, 21.0, 0.65) for u in (-1.6, 1.6)] + [A.op(0, 1.1, 22.0, 24.0, 0.55)]
        A.slab("plaster", [(-3.4, 17), (3.4, 17), (3.4, 21.6), (1.6, 22.0), (1.6, 24.2), (0, 25.4), (-1.6, 24.2), (-1.6, 22.0), (-3.4, 21.6)], -1.2, 0, PL)
        for o in al:
            for w in (0.03,):
                A.recess("plaster", o, 0.0, PL, DARK, w); A.band("plaster", o, 0.2, WL, w + 0.05)
            A.lat("bronce", [(0.42, 0), (0.3, 0.4), (0.2, 0.7), (0, 0.75)], BRZ, 8, o[0], 0.12, o[3] - 1.4)
        A.prism("hierro", 0.05, 0.03, 25.3, 26.9, IRON, 4, 0, -0.6)


def sagrario():
    for a, b, L in sides(SAGRARIO):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        with side(a, b):
            h = L / 2
            if m[0] > -45 and L < 20:
                A.rect(S, -h, h, FOUND, 25.4, WS); continue
            n = max(1, round(L / 5.2))
            us = [-h + (i + 0.5) * L / n for i in range(n)]
            al = [A.op(u, 1.5, 3.4, 5.4, 0) for u in us] + [A.op(u, 1.7, 11.4, 14.4, 0.85) for u in us] + [A.op(u, 1.4, 19.4, 21.4, 0) for u in us]
            A.rect(S, -h, h, FOUND, 25.4, WS)
            for o in al:
                A.recess(M, o, 0.0, WS, GL, 0.02); A.band(M, o, 0.3, WL, 0.12, foot=True)
            for y in (8.6, 16.8):
                A.cornice(M, -h - 0.2, h + 0.2, y, 0.7, 0.45, WL)
            A.cornice(M, -h - 0.4, h + 0.4, 24.4, 1.0, 0.7, WL)
            A.bx(M, -h, h, FOUND, 1.6, 0, 0.3, WL, "xXZY")
            for i in range(n + 1):
                u = -h + 0.45 + (L - 0.9) * i / n
                for y0, y1 in ((1.6, 8.6), (9.3, 16.8), (17.5, 24.4)):
                    A.pilaster(M, u, y0, y1, 0.8, 0.22, WS * 1.01, 0.0, "tuscan")
            rbal(L, 25.4, 0.3, n)
            if L > 50 and m[1] > 60:                         # its door to the avenue
                u = 3.0
                A.bx("madera", u - 1.4, u + 1.4, 0, 5.2, 0.02, 0.34, WOOD, "xXZY")
                for q in (-1, 1):
                    A.column(M, u + q * 2.0, 0.6, 0.2, 6.0, 0.3, WL, "tuscan", 8)
                A.bx(M, u - 2.6, u + 2.6, 6.0, 6.7, 0, 0.95, WL, "xXZYy")
                A.slab(M, [(u - 2.7, 6.7), (u + 2.7, 6.7), (u, 8.3)], 0, 0.8, WL)
    A.deck("hormigon_claro", SAGRARIO, 25.4, arr((0.90, 0.82, 0.70)))
    x, z = SAG_DOME
    A.bx(M, x - 7.9, x + 7.9, 25.4, 26.6, z - 7.9, z + 7.9, arr((0.70, 0.65, 0.57)))
    A.prism(M, 7.5, 7.5, 26.6, 28.4, WS, 24, x, z)
    A.lat("mamposter", [(7.3 * math.cos(t), 28.4 + 5.2 * math.sin(t)) for t in np.linspace(0, 1.25, 8)], DOME * 0.97, 32, x, z)
    for k in range(8):
        with at(45 * k, x, z):
            tt = np.linspace(0, 1.25, 6)
            for t0, t1 in zip(tt, tt[1:]):
                A.up(M, [(-0.25, 28.4 + 5.3 * math.sin(t0), 7.45 * math.cos(t0)), (0.25, 28.4 + 5.3 * math.sin(t0), 7.45 * math.cos(t0)), (0.25, 28.4 + 5.3 * math.sin(t1), 7.45 * math.cos(t1)), (-0.25, 28.4 + 5.3 * math.sin(t1), 7.45 * math.cos(t1))], WL)
    lantern(x, z, 33.3, 2.1, 4.0, WS)


FOOT = [(-95.3, -43), (-47.2, -43), (-47.2, -57), (-32.5, -57), (-21, -57.5), (-8.5, -65.3), (8, -65.3), (28, -62.2), (60, -62.2), (66, -57.6), (66, 52.3),
        (62, 57.2), (46, 57.2), (46, 72), (24, 74), (10.5, 76), (-10, 76), (-20, 74), (-95.3, 73.2)]


def tree():
    """The great tree of the south-west corner."""
    A.leafy(55.5, 66.0, 0.0, 11.0, 5.6, (0.24, 0.35, 0.18), 5, 22, 0.5)


def main():
    global COL
    COL = pnoa_colour("Q231606", -100, -75, 75, 85, 0.5)
    for f in (body, buttresses, fronts, crossing, annexes, capilla_real, giralda, patio, sagrario, tree):
        f()
        n = sum(len(x) for v in A.D.values() for x in v[1])
        print(f"  … {f.__name__}: {n}")
    A.save("Q231606", FOOT, vary=0.08, freq=0.05,
           join=dict(sillares="arenisca", mamposter="arenisca", stone="arenisca", losas="hormigon_claro", suelo="hormigon_claro", azulejo="marmol", plaster="marmol", water="marmol", glass="marmol", teja="ladrill", bronce="hierro"))


if __name__ == "__main__":
    main()
