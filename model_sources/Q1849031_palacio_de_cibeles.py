"""
Palacio de Cibeles (Q1849031), the former Palacio de Comunicaciones, Plaza de Cibeles, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Antonio Palacios (1874–1945) and Joaquín Otamendi (1874–1960), 1904–1919; sculpture by Ángel
García Díaz. Glass roof over the old courtyard by Schlaich Bergermann und Partner (2008–2009) during the
conversion into the city hall and CentroCentro (Arquimática, 2003–2011). Still protected (Otamendi died in 1960).

Measurements (see meta.json for the sources):
- OpenStreetMap way 16322055: outline (11 789 m², 133 × 119 m), and its building:part ways with levels; the
  main façade is the cut corner that faces the Plaza de Cibeles, 50 m long between the two corner towers,
  facing 308.5° (from the outline; it looks straight at the fountain). Origin: centroid of the outline.
- What is modelled (December 2026): the fronts with their two-storey ground floor, giant pilasters, rows of windows
  and arched loggia, pierced balustrades and pinnacles; the two octagonal corner towers and their crowns; the central
  projection with its great arch, the attic, the tower base with its large lunettes, the octagonal shaft with
  three-light windows, clocks and a crown of pinnacles; the slate ranges, terraces, glass courts and the glass vault.
- Heights, checked with the IGN laser surface model (towers 40-43 m, tower base 42-44 m, ranges 24-36 m) and with frontal photos (Wikimedia Commons «Fachada desde Plaza-Palacio de Comunicaciones.JPG»,
  «Palacio de Cibeles, Madrid, España.jpg») scaled by the 55 m between the corner towers (±5 %): main cornice
  27 m, attic 33.5 m, corner towers 38.6 m and about 45 m with their pinnacles, central tower base 42.7 m, shaft to
  58 m, pinnacles to about 67 m, flagpole 70 m (es.wikipedia: «torreón central de setenta metros»).
- Roofs from the PNOA orthophoto (IGN) and photos from the mirador: grey slate/zinc mansards behind white
  balustrades, the big glass gridshell over the old courtyard (OSM part 331693280, about 3 000 m²), three glass
  lanterns round the tower and a glass gable; the rear range along the old Pasaje de Alarcón (no OSM part)
  is a 24 m block 19.6 m deep.
White Novelda stone (biocalcarenite), dark slate, glass.

Axes (docs/MODEL_SPEC.md): +Y up, the main façade (to the Plaza de Cibeles) faces +Z, origin on the ground at
the centroid of the outline.

    python model_sources/Q1849031_palacio_de_cibeles.py   -> models/Q1849031/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from archkit import *  # noqa: E402,F403
from meshkit import Mesh, offset, ring_area, triangulate  # noqa: E402

STONE = (0.93, 0.905, 0.86)             # Novelda stone
LIGHT = (0.97, 0.95, 0.91)
SHADE = (0.80, 0.775, 0.73)
SLATE, SLATE_L = (0.335, 0.365, 0.41), (0.40, 0.43, 0.475)
ZINC = (0.58, 0.61, 0.64)
TERR = (0.62, 0.58, 0.52)              # the flat terraces
PLANT = (0.66, 0.67, 0.68)
GLASS_C, GLASS_D = (0.42, 0.53, 0.60), (0.35, 0.46, 0.54)
WIN = (0.15, 0.175, 0.20)
IRON = (0.20, 0.21, 0.23)
CLOCK = (0.88, 0.875, 0.85)
ST = "marmol"
FOUND, BASE = -3.0, 18.0

# ── OpenStreetMap data (© OpenStreetMap contributors, ODbL), in model x/z for heading 308.5 ──────────
# way 16322055: the outline
OUTLINE = [(22.67, 41.94), (7.00, 42.19), (3.02, 42.25), (2.94, 43.03), (-7.65, 43.43), (-7.66, 42.41),
    (-11.72, 42.31), (-27.45, 41.92), (-25.92, 45.65), (-27.84, 48.60), (-31.59, 48.70), (-32.09, 49.94),
    (-39.34, 54.08), (-45.59, 48.51), (-44.96, 47.00), (-60.96, 33.08), (-61.79, 32.35), (-67.64, 27.27),
    (-73.48, 22.19), (-78.01, 18.24), (-79.02, 19.10), (-85.41, 13.22), (-84.51, 12.51), (-88.53, 8.99),
    (-82.94, 4.39), (-80.22, 2.14), (-73.07, -3.76), (-69.81, 0.32), (-61.95, -5.97), (-65.36, -10.12),
    (-48.87, -23.71), (-37.27, -33.27), (-34.41, -35.63), (-23.55, -44.59), (-17.37, -49.69), (-11.94, -54.16),
    (-9.76, -55.96), (-8.82, -56.73), (-5.51, -59.46), (0.88, -64.72), (4.37, -67.60), (5.30, -68.37),
    (13.93, -75.48), (25.19, -59.31), (29.66, -52.89), (34.25, -46.29), (49.12, -24.94), (66.73, 0.33),
    (70.75, 6.11), (75.52, 12.97), (80.19, 19.66), (77.46, 26.94), (70.71, 31.14), (69.64, 29.47), (40.76, 47.47),
    (41.66, 49.51), (34.70, 53.84), (27.58, 50.10), (26.90, 48.42), (23.07, 48.51), (20.97, 45.25)]
# its building:part ways: (id, levels, roof, outline). Parts of fewer than 5 levels that are not glass
# roofs stay inside the 18 m base and are left out.
PARTS = [
    (331666154, 7, "", [(6.18, 31.59), (7.83, 31.59), (7.83, 32.57), (7.84, 36.26), (-12.60, 36.34),
        (-12.57, 32.16), (-12.58, 31.69), (-10.60, 31.65), (-10.54, 32.22), (-8.43, 34.46), (3.81, 34.42),
        (6.19, 31.93)]),
    (331666156, 8, "", [(0.37, 31.61), (6.18, 31.59), (6.21, 19.90), (4.05, 17.65), (-8.67, 17.78),
        (-10.74, 19.82), (-10.60, 31.65), (-5.14, 31.62), (-8.15, 28.61), (-8.12, 23.20), (-5.08, 20.25),
        (0.73, 20.16), (3.60, 23.23), (3.49, 28.78)]),
    (331666158, 5, "", [(40.76, 47.47), (38.33, 41.42), (37.95, 41.33), (37.73, 37.52), (42.38, 34.57),
        (43.40, 36.16), (50.38, 31.80), (49.33, 30.23), (53.92, 27.31), (54.94, 28.73), (60.59, 25.18),
        (59.67, 23.75), (64.06, 21.01), (69.64, 29.47)]),
    (331666159, 6, "", [(17.00, 32.21), (16.97, 39.13), (7.00, 39.35), (7.00, 42.19), (3.02, 42.26), (2.94, 43.03),
        (-7.65, 43.43), (-7.66, 42.41), (-11.72, 42.31), (-11.66, 39.68), (-21.74, 39.40), (-21.74, 32.10),
        (-12.57, 32.16), (-12.60, 36.34), (7.84, 36.26), (7.83, 32.57)]),
    (331666163, 6, "", [(59.00, 13.26), (55.53, 7.96), (66.73, 0.33), (70.74, 6.12), (65.27, 9.62), (70.08, 16.45),
        (75.52, 12.98), (80.19, 19.66), (77.46, 26.94), (70.71, 31.14), (69.64, 29.47), (64.06, 21.01),
        (59.67, 23.75), (53.92, 27.31), (49.33, 30.23), (42.38, 34.57), (37.73, 37.52), (37.95, 41.33),
        (38.33, 41.42), (40.76, 47.47), (41.65, 49.51), (34.70, 53.85), (27.58, 50.10), (26.90, 48.42),
        (28.81, 44.87), (27.02, 41.97), (29.66, 41.80), (29.82, 31.55), (35.31, 28.11), (53.54, 16.67)]),
    (331666170, 6, "", [(75.52, 12.98), (70.08, 16.45), (65.27, 9.62), (70.74, 6.12)]),
    (331666172, 4, "glass_gabled", [(35.31, 28.11), (25.20, 11.76), (42.49, 0.03), (53.54, 16.67)]),
    (331666174, 7, "", [(27.02, 41.97), (22.66, 41.94), (20.97, 45.25), (23.06, 48.51), (26.90, 48.42),
        (28.81, 44.87)]),
    (331666175, 4, "glass_mansard", [(4.37, 15.66), (4.24, 10.49), (4.18, 7.93), (0.36, 4.42), (-0.50, 4.33),
        (-0.52, 3.80), (-4.96, 3.86), (-9.45, 7.82), (-9.47, 10.52), (-9.52, 15.72)]),
    (331666177, 4, "glass_mansard", [(25.35, 28.46), (25.26, 23.52), (21.69, 20.40), (21.29, 20.04), (7.88, 19.98),
        (7.83, 31.59), (7.83, 32.57), (17.00, 32.21), (21.59, 32.03)]),
    (331666179, 4, "glass_mansard", [(-12.57, 32.16), (-12.58, 31.69), (-12.56, 19.84), (-21.43, 19.83),
        (-26.43, 19.82), (-30.19, 23.10), (-30.21, 28.67), (-26.75, 32.07), (-21.74, 32.10)]),
    (331666181, 8, "", [(6.18, 31.59), (0.37, 31.61), (-5.14, 31.62), (-10.60, 31.65), (-10.54, 32.22),
        (-8.43, 34.46), (3.81, 34.42), (6.19, 31.93)]),
    (331666184, 9, "", [(0.37, 31.61), (3.49, 28.78), (3.60, 23.23), (0.73, 20.16), (-5.08, 20.25), (-8.12, 23.20),
        (-8.15, 28.61), (-5.14, 31.62)]),
    (331692042, 5, "", [(25.00, 11.52), (20.64, 4.46), (20.67, 10.53), (13.32, 10.53), (12.31, 10.53),
        (12.41, 15.14), (7.83, 15.18), (7.83, 15.64), (7.88, 19.98), (21.29, 20.04), (21.69, 20.40),
        (25.15, 14.61)]),
    (331692045, 5, "", [(25.20, 11.76), (25.00, 11.52), (25.15, 14.61), (21.69, 20.40), (25.26, 23.52),
        (25.35, 28.46), (21.59, 32.03), (17.00, 32.21), (16.97, 39.13), (7.00, 39.35), (7.00, 42.19),
        (22.66, 41.94), (27.02, 41.97), (29.66, 41.80), (29.82, 31.55), (35.31, 28.11)]),
    (331693266, 5, "", [(-26.75, 32.07), (-26.81, 33.07), (-24.92, 33.15), (-24.98, 38.86), (-30.93, 38.85),
        (-30.97, 41.79), (-27.45, 41.93), (-11.72, 42.31), (-11.66, 39.68), (-21.74, 39.40), (-21.74, 32.10)]),
    (331693267, 8, "", [(43.66, -21.17), (40.06, -18.71), (40.35, -18.29), (44.05, -13.12), (20.54, 3.10),
        (20.64, 4.46), (25.00, 11.52), (25.20, 11.76), (42.49, 0.03), (47.84, -3.52), (43.81, -9.58),
        (51.60, -14.96), (49.87, -17.48), (47.47, -15.79)]),
    (331693268, 5, "", [(-4.96, 3.86), (-9.45, 7.82), (-9.47, 10.52), (-18.36, 10.45), (-18.38, 5.27),
        (-7.12, -4.11), (4.02, -3.94), (13.30, 5.68), (13.32, 10.53), (12.31, 10.53), (4.24, 10.49), (4.18, 7.93),
        (0.36, 4.42), (-0.50, 4.33), (-0.52, 3.80)]),
    (331693269, 5, "", [(-21.24, 10.45), (-21.38, 15.28), (-21.43, 19.83), (-26.43, 19.82), (-29.55, 14.90),
        (-35.13, 19.37), (-35.14, 21.74), (-37.90, 22.10), (-45.14, 28.24), (-38.21, 34.33), (-35.23, 34.37),
        (-35.30, 41.76), (-42.48, 41.56), (-43.40, 43.53), (-58.33, 29.40), (-51.04, 23.47), (-25.03, 2.14),
        (-24.88, 10.46)]),
    (331693270, 6, "", [(-30.97, 41.79), (-31.64, 41.81), (-33.75, 45.29), (-31.59, 48.71), (-32.10, 49.94),
        (-39.35, 54.08), (-45.59, 48.51), (-44.96, 47.00), (-43.40, 43.53), (-42.48, 41.56), (-35.30, 41.76),
        (-35.23, 34.37), (-35.14, 21.74), (-35.13, 19.37), (-29.55, 14.90), (-26.43, 19.82), (-30.19, 23.10),
        (-30.21, 28.67), (-26.75, 32.07), (-26.81, 33.07), (-24.92, 33.15), (-24.98, 38.86), (-30.93, 38.85)]),
    (331693271, 5, "", [(-58.33, 29.40), (-61.79, 32.36), (-44.96, 47.00), (-43.40, 43.53)]),
    (331693272, 7, "", [(25.18, -39.87), (20.97, -45.86), (16.53, -52.20), (25.18, -59.31), (29.65, -52.89),
        (34.25, -46.29)]),
    (331693273, 8, "", [(50.74, -18.09), (49.87, -17.48), (47.47, -15.79), (43.66, -21.17), (46.94, -23.48)]),
    (331693274, 5, "", [(-12.50, 15.73), (-12.49, 15.21), (-21.38, 15.28), (-21.43, 19.83), (-12.56, 19.84)]),
    (331693276, 5, "", [(53.54, 16.67), (42.49, 0.03), (47.84, -3.52), (55.53, 7.96), (59.00, 13.26)]),
    (331693277, 7, "", [(40.06, -18.71), (43.66, -21.17), (46.94, -23.48), (49.12, -24.94), (34.25, -46.29),
        (25.18, -39.87)]),
    (331693278, 7, "", [(-27.45, 41.93), (-25.92, 45.65), (-27.84, 48.61), (-31.59, 48.71), (-33.75, 45.29),
        (-31.64, 41.81), (-30.97, 41.79)]),
    (331693279, 7, "", [(-21.38, 15.28), (-21.24, 10.45), (-18.36, 10.45), (-9.47, 10.52), (-9.52, 15.72),
        (-12.50, 15.73), (-12.49, 15.21)]),
    (331693280, 4, "glass_round", [(13.32, 10.53), (13.30, 5.68), (4.02, -3.94), (-7.12, -4.11), (-18.38, 5.27),
        (-18.36, 10.45), (-21.24, 10.45), (-24.88, 10.46), (-25.03, 2.14), (-51.04, 23.47), (-55.87, 17.63),
        (-60.81, 11.66), (-52.84, 5.08), (16.53, -52.20), (20.97, -45.86), (25.18, -39.87), (40.06, -18.71),
        (40.35, -18.29), (44.05, -13.12), (20.54, 3.10), (20.64, 4.46), (20.67, 10.53)]),
    (331693281, 11, "", [(-0.59, 22.06), (-3.83, 21.99), (-6.17, 24.24), (-6.20, 25.87), (-6.21, 27.49),
        (-3.96, 29.84), (-2.36, 29.87), (-0.71, 29.90), (1.62, 27.65), (1.64, 26.11), (1.67, 24.40)]),
    (331693282, 7, "", [(55.53, 7.96), (47.84, -3.52), (43.81, -9.58), (51.60, -14.96), (49.87, -17.48),
        (50.74, -18.09), (46.94, -23.48), (49.12, -24.94), (66.73, 0.33)]),
    (464810792, 6, "", [(-72.55, 13.65), (-72.97, 14.02), (-78.01, 18.24), (-79.02, 19.10), (-85.41, 13.23),
        (-84.51, 12.52), (-79.58, 8.36), (-77.88, 6.94)]),
    (464810793, 5, "", [(-69.48, 18.77), (-72.34, 16.28), (-71.52, 15.47), (-72.97, 14.02), (-78.01, 18.24),
        (-73.48, 22.20)]),
    (464810794, 5, "", [(-60.81, 11.66), (-69.48, 18.77), (-73.48, 22.20), (-67.64, 27.28), (-61.79, 32.36),
        (-58.33, 29.40), (-51.04, 23.47), (-55.87, 17.63)]),
    (464810795, 5, "", [(-61.96, -5.97), (-69.81, 0.32), (-73.07, -3.76), (-80.22, 2.15), (-82.94, 4.39),
        (-79.58, 8.36), (-77.88, 6.94), (-72.55, 13.65), (-72.97, 14.02), (-71.52, 15.47), (-72.34, 16.28),
        (-69.48, 18.77), (-60.81, 11.66), (-52.84, 5.08)]),
    (464810797, 7, "", [(-34.34, -28.03), (-37.21, -25.75), (-32.91, -20.34), (-30.11, -22.71)]),
    (464810798, 8, "", [(-22.90, -37.45), (-23.71, -36.78), (-27.53, -33.63), (-23.59, -28.57), (-18.88, -32.35)]),
    (965320611, 7, "glass_hipped", [(-41.70, -22.20), (-56.82, -9.52), (-51.71, -3.38), (-36.45, -15.87)]),
]
# pinnacles mapped as tiny building:part ways: (id, levels, x, z)
PINNACLES = [
    (444486820, 12, -3.69, 22.75), (444486821, 8, 23.03, 42.56), (444486822, 7, 37.83, 42.05), (444486823, 8, 21.72, 45.23),
    (444486824, 7, -39.26, 53.33), (444486825, 8, 28.08, 44.88), (444486826, 8, 23.42, 47.88), (444486827, 12, 0.87, 27.49),
    (444486829, 8, 26.52, 47.85), (444486830, 7, 29.36, 42.54), (444486831, 7, -44.89, 48.34), (444486832, 7, 34.73, 53.02),
    (444486833, 12, -5.52, 24.64), (444486834, 7, -34.74, 42.34), (444486835, 12, -0.75, 22.81), (444486837, 7, 40.65, 49.22),
    (444486839, 12, -3.58, 29.27), (444486840, 12, 1.04, 24.8), (444486841, 12, -1.25, 29.38), (444486842, 8, 26.68, 42.61),
    (444486843, 7, -42.14, 42.16), (444486844, 12, -5.61, 27.26), (444486845, 7, -32.73, 49.44), (444486846, 7, 28.17, 49.58),
    (965165353, 8, -28.03, 42.68), (965165354, 8, -31.2, 42.53), (965165355, 8, -32.9, 45.25), (965165356, 8, -31.2, 47.98),
    (965165357, 8, -28.21, 47.86), (965165358, 8, -26.76, 45.54),
]


PART = {k: P for k, _, _, P in PARTS}
SHAFT, T_L, T_R = 331666184, 331693278, 331666174
BLOCK = [(4.05, 17.65), (6.21, 19.9), (6.19, 31.93), (3.81, 34.42), (-8.43, 34.46), (-10.54, 32.22), (-10.74, 19.82), (-8.67, 17.78)]
ALARCON = [(-65.36, -10.12), (13.93, -75.48), (25.17, -59.34), (-52.88, 5.00)]      # rear range (no building:part)
PAV_L = [(-30.97, 41.79), (-31.64, 41.81), (-33.75, 45.29), (-31.59, 48.71), (-32.10, 49.94), (-39.35, 54.08), (-45.59, 48.51), (-44.96, 47.00),
         (-43.40, 43.53), (-42.48, 41.56)]
REST_L = [(-30.97, 41.79), (-42.48, 41.56), (-35.30, 41.76), (-35.23, 34.37), (-35.14, 21.74), (-35.13, 19.37), (-29.55, 14.90), (-26.43, 19.82),
          (-30.19, 23.10), (-30.21, 28.67), (-26.75, 32.07), (-26.81, 33.07), (-24.92, 33.15), (-24.98, 38.86), (-30.93, 38.85)]
PAV_R = [(29.66, 41.80), (37.95, 41.33), (38.33, 41.42), (40.76, 47.47), (41.65, 49.51), (34.70, 53.85), (27.58, 50.10), (26.90, 48.42), (28.81, 44.87), (27.02, 41.97)]
RANGE_R = [(29.66, 41.80), (29.82, 31.55), (35.31, 28.11), (53.54, 16.67), (59.00, 13.26), (64.06, 21.01), (59.67, 23.75), (53.92, 27.31), (49.33, 30.23),
           (42.38, 34.57), (37.73, 37.52), (37.95, 41.33)]
PAV_E = [(59.00, 13.26), (55.53, 7.96), (66.73, 0.33), (70.74, 6.12), (75.52, 12.98), (80.19, 19.66), (77.46, 26.94), (70.71, 31.14), (69.64, 29.47), (64.06, 21.01)]
# the solid parts: (outline, height of the wall head, paving)
SOLID = [(PAV_L, 30.0, TERR), (REST_L, 25.0, TERR), (PAV_R, 30.0, TERR), (RANGE_R, 26.0, TERR), (PAV_E, 30.0, TERR), (ALARCON, 28.0, PLANT),
         (PART[331666154], 33.5, TERR), (PART[331666159], 33.5, TERR), (PART[331666158], 26.0, TERR), (PART[331692045], 26.0, TERR),
         (PART[331692042], 26.0, TERR), (PART[331693266], 26.0, TERR), (PART[331693267], 30.0, TERR), (PART[331693268], 24.0, SHADE),
         (PART[331693269], 25.0, TERR), (PART[331693271], 25.0, TERR), (PART[331693272], 30.0, PLANT), (PART[331693273], 32.0, TERR),
         (PART[331693276], 26.0, TERR), (PART[331693277], 30.0, PLANT), (PART[331693279], 26.0, TERR), (PART[331693274], 26.0, TERR),
         (PART[331693282], 30.0, TERR), (PART[464810792], 28.0, TERR), (PART[464810793], 25.0, TERR), (PART[464810794], 25.0, TERR),
         (PART[464810795], 25.0, TERR), (PART[464810797], 32.0, PLANT), (PART[464810798], 34.0, PLANT), (BLOCK, 42.7, TERR),
         (PART[T_L], 38.5, TERR), (PART[T_R], 38.5, TERR)]
PORTICO = (-11.72, 7.0)                # the central projection


def inside(x, z, P):
    r = False
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            r = not r
    return r


def height(x, z):
    """The height of what stands at (x, z)."""
    h = [y for P, y, _ in SOLID if inside(x, z, P)]
    return max(h) if h else (BASE if inside(x, z, OUTLINE) else 0.0)


def seen(P, H):
    """The pieces of the walls of a part that show over its neighbours: (a, b, L, y0)."""
    for a, b, L in sides(P):
        n = (-(b[1] - a[1]) / L, (b[0] - a[0]) / L)
        y = [max(height(a[0] + (b[0] - a[0]) * t + n[0] * e, a[1] + (b[1] - a[1]) * t + n[1] * e) for e in (0.3, 0.8)) for t in (0.15, 0.5, 0.85)]
        if min(y) < H - 0.1:
            yield a, b, L, min(y)


# ── The fronts ───────────────────────────────────────────────────────────────
def win(u, w, y0, y1, r=0.0, w0=0.0, t=0.22, sill=True, n=4):
    o = op(u, w, y0, y1, r)
    flat("glass", shape(o, 0, n), WIN, w0 + 0.03)
    band(ST, o, t, LIGHT, w0 + 0.16, n=n)
    if sill:
        bx(ST, u - w / 2 - t, u + w / 2 + t, y0 - 0.3, y0, w0, w0 + 0.32, LIGHT, "xXYZ")


def shield(u, y, h, w0):
    """The carved shields and garlands of the fronts, as a small relief."""
    prism_ = [(0, -0.5), (0.32, -0.2), (0.36, 0.3), (0.16, 0.5), (-0.16, 0.5), (-0.36, 0.3), (-0.32, -0.2)]
    slab(ST, [(u + a * h, y + b * h) for a, b in prism_], w0, w0 + 0.28, LIGHT)


def facade(L, H, y0=FOUND, ends=True, crown=True):
    """One stretch of front, in the axes of its wall: bays of about 3.7 m."""
    h = L / 2
    rect(ST, -h, h, y0, H, STONE)
    n = max(1, int(round(L / 3.75)))
    g = L / n
    if L < 2.0:
        n = 0
    bx(ST, -h, h, FOUND, 1.0, 0, 0.3, SHADE, "YZxX")
    for i in range(n):
        u = -h + (i + 0.5) * g
        w = min(1.9, g - 1.5)
        win(u, w, 1.5, 5.4, sill=False, t=0.18)
        win(u, w, 6.2, 8.5, sill=False, t=0.18)
        win(u, w - 0.15, 11.0, 14.6, 0.0)
        if i % 2 == 0:
            bx(ST, u - w / 2 - 0.45, u + w / 2 + 0.45, 14.95, 15.35, 0, 0.5, LIGHT, "yYxXZ")
        win(u, w - 0.35, 16.6, 18.6, sill=False)
        if H < 28:
            for q in (-1, 1):
                win(u + q * 0.72, 0.95, 20.9, 23.2, sill=False, t=0.16)
        else:
            win(u, w - 0.35, 20.6, 22.5, sill=False)
            win(u, w - 0.2, 25.0, 27.7, (w - 0.2) / 2)
    for i in range(n + 1):
        u = min(max(-h + i * g, -h + 0.42), h - 0.42)
        bx(ST, u - 0.42, u + 0.42, 1.0, 8.9, 0, 0.32, STONE, "xXZ")
        bx(ST, u - 0.36, u + 0.36, 10.4, 19.4, 0, 0.34, LIGHT, "xXZ")
        bx(ST, u - 0.55, u + 0.55, 19.0, 19.5, 0, 0.5, LIGHT, "xXyZ")
        if 0 < i < n and i % 2:
            shield(u, 21.9 if H < 28 else 23.7, 1.5, 0)
    cornice(ST, -h, h, 9.0, 1.1, 0.5, LIGHT)
    cornice(ST, -h, h, 19.5, 0.7, 0.4, LIGHT)
    if H >= 28:
        cornice(ST, -h, h, 24.0, 0.35, 0.25, LIGHT)
    if crown:
        head(L, H, max(1, n))


def head(L, H, n=1, pin=True, y=None):
    """Cornice, pierced balustrade and pinnacles."""
    h = L / 2
    cornice(ST, -h, h, H - 1.0, 1.0, 0.75, LIGHT)
    balustrade(ST, -h, h, H, 1.15, LIGHT, 0.1, 1.3)
    g = L / n
    for i in range(n + 1):
        if i % 2 == 0 or i == n:
            u = min(max(-h + i * g, -h + 0.3), h - 0.3)
            bx(ST, u - 0.34, u + 0.34, H, H + 1.5, -0.4, 0.25, LIGHT, "xXzZY")
            if pin and 0 < i < n:
                lat(ST, [(0.3, H + 1.5), (0.34, H + 1.9), (0.12, H + 2.2), (0.2, H + 2.6), (0.0, H + 3.2)], LIGHT, 5, u, -0.08)


def finial(x, z, y, h, s=0.5):
    """The candelabra pinnacles of Palacios: a square pier, knops and a crowned top."""
    prism(ST, s * 1.25, s * 1.05, y, y + 0.32 * h, LIGHT, 4, x, z, caps="", turn=45)
    lat(ST, [(s * 1.3, y + 0.32 * h), (s * 0.75, y + 0.38 * h), (s * 0.55, y + 0.56 * h), (s * 0.95, y + 0.6 * h), (s * 0.45, y + 0.65 * h),
             (s * 0.36, y + 0.84 * h), (s * 0.78, y + 0.89 * h), (s * 0.3, y + 0.94 * h), (0.0, y + h)], LIGHT, 6, x, z)


def fronts():
    for a, b, L in sides(OUTLINE):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        n = (-(b[1] - a[1]) / L, (b[0] - a[0]) / L)
        if m[1] > 42.2 and PORTICO[0] - 0.1 < m[0] < PORTICO[1] + 0.1:
            continue
        H = height(m[0] - n[0] * 0.7, m[1] - n[1] * 0.7)
        tower = H > 38
        with side(a, b):
            if tower or L < 2.2:
                rect(ST, -L / 2, L / 2, FOUND, 30.0 if tower else H, STONE)
                if not tower:
                    cornice(ST, -L / 2, L / 2, 9.0, 1.1, 0.5, LIGHT)
                    head(L, H, 1, False)
            else:
                facade(L, H)
    deck(ST, OUTLINE, BASE, TERR)


def massing():
    """The walls that rise over their neighbours, the terraces and their parapets."""
    for P, H, c in SOLID:
        if P is BLOCK or P in (PART[T_L], PART[T_R]):
            continue
        attic = P is PART[331666159]
        deck(ST, P, H, c)
        for a, b, L, y0 in seen(P, H):
            if y0 < BASE - 1 or (attic and max(a[1], b[1]) > 42.2):
                continue                                   # the fronts are drawn apart
            with side(a, b):
                h = L / 2
                rect(ST, -h, h, max(y0 - 0.1, BASE - 0.1), H, STONE)
                if L > 1.2:
                    bx(ST, -h, h, H - 0.5, H + 0.85, -0.3, 0.3, LIGHT, "yYzZ")
                if L > 4 and H - y0 > 3:
                    n = int(L / (2.1 if attic else 3.7))
                    for i in range(n):
                        u = (i - (n - 1) / 2) * L / n
                        y = y0 + 1.6
                        while y + 1.9 < H - 0.6:
                            win(u, 1.35, y, y + 1.9, t=0.16, sill=False) if attic else (rect("glass", u - 0.7, u + 0.7, y, y + 1.9, WIN, 0.04), rect(ST, u - 0.85, u + 0.85, y - 0.25, y, LIGHT, 0.06))
                            y += 3.6


# ── The centre: great arch, attic, tower ─────────────────────────────────────
def centre():
    ring_ = [(7.0, 39.4), (7.0, 42.25), (3.02, 42.25), (2.94, 43.2), (-7.66, 43.2), (-7.66, 42.31), (-11.72, 42.31), (-11.7, 39.4)]
    H = 33.5
    for a, b, L in sides(ring_, False) if ring_area(ring_) < 0 else sides(ring_[::-1], False):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        with side(a, b):
            h = L / 2
            if L > 8:                                      # the middle: three doors, the great arched window, the loggia
                D = op(0, 7.6, 1.0, 21.0, 3.8)
                loggia = [op((i - 2) * 1.95, 1.25, 28.2, 31.2, 0) for i in range(5)]
                wall(ST, -h, h, FOUND, 24.0, STONE, 0.0, [D], n=9)
                wall(ST, -h, h, 24.0, H, STONE, 0.0, loggia)
                recess(ST, D, 1.6, LIGHT, SHADE, n=9)
                for k, t in ((0, 0.55), (1, 0.4)):
                    band(ST, shape_grow(D, 0.55 * k), t, LIGHT if k == 0 else STONE, 0.3 - 0.12 * k, n=9)
                G = op(0, 6.2, 9.0, 20.4, 3.1)
                flat("glass", shape(G, 0, 8), WIN, -1.55)
                for x in (-1.55, 0, 1.55):
                    rect(ST, x - 0.14, x + 0.14, 9.0, 20.2 - abs(x) * 0.35, LIGHT, -1.45)
                for y in (12.4, 15.8, 17.4):
                    rect(ST, -3.1, 3.1, y - 0.14, y + 0.14, LIGHT, -1.44)
                for k in (-1, 0, 1):
                    o = op(k * 2.35, 1.7, 0.6, 6.4, 0.85)
                    flat("madera", shape(o, 0, 5), (0.24, 0.19, 0.15), -1.54)
                    band(ST, o, 0.22, LIGHT, -1.4, n=5)
                bx(ST, -3.8, 3.8, 7.4, 8.3, -1.6, -0.9, LIGHT, "yYZ")
                for o in loggia:
                    recess(ST, o, 0.7, SHADE, WIN)
                for i in range(6):
                    u = (i - 2.5) * 1.95
                    bx(ST, u - 0.3, u + 0.3, 27.6, 31.5, 0, 0.28, LIGHT, "xXZ")
                shield(0, 23.6, 2.4, 0.1)
                for q in (-1, 1):
                    bx(ST, q * 4.75 - 0.45, q * 4.75 + 0.45, FOUND, 26.0, 0, 0.4, LIGHT, "xXZY")
            elif L > 3:                                    # the giant piers with their shields and statues
                rect(ST, -h, h, FOUND, H, STONE)
                for q in (-1, 1):
                    bx(ST, q * (h - 0.5) - 0.42, q * (h - 0.5) + 0.42, FOUND, H - 1.2, 0, 0.4, LIGHT, "xXZ")
                for y0, y1 in ((1.6, 5.8), (11.0, 14.8), (16.6, 18.8)):
                    win(0, 1.3, y0, y1, sill=y0 > 10)
                shield(0, 22.0, 2.0, 0.05)
                shield(0, 29.6, 2.9, 0.15)
            else:
                rect(ST, -h, h, FOUND, H, STONE)
            for y, t, d in ((9.0, 1.1, 0.55), (19.5, 0.5, 0.35), (25.6, 1.0, 0.7), (H - 1.2, 1.2, 0.8)):
                if L > 8 and y == 19.5:
                    continue
                if L > 8 and y == 9.0:
                    for q in (-1, 1):
                        cornice(ST, *sorted((q * 4.4, q * h)), y, t, d, LIGHT)
                    continue
                cornice(ST, -h, h, y, t, d, LIGHT)
            bx(ST, -h, h, H, H + 1.1, -0.4, 0.1, LIGHT, "zZY")
    for x in (4.95, -9.65):                                # the groups with the globe over the piers
        z = 41.4
        prism(ST, 1.5, 1.4, H, H + 1.6, LIGHT, 4, x, z, turn=45)
        lat(ST, [(1.15, H + 1.6), (1.3, H + 2.6), (0.85, H + 4.4), (1.0, H + 4.9), (1.15, H + 5.6), (0.8, H + 6.3), (0.4, H + 6.6), (0.5, H + 7.0), (0.0, H + 7.5)], LIGHT, 8, x, z)
        for k in range(4):
            with at(k * 90 + 45, x, z):
                lat(ST, [(0.32, H + 1.6), (0.36, H + 2.9), (0.24, H + 3.6), (0.3, H + 4.2), (0.0, H + 4.7)], STONE, 5, 0, 1.2)
    with at(0, -2.3, 41.0):                                # the flag over the front
        bx("hierro", -0.06, 0.06, H, H + 8.0, -0.06, 0.06, (0.75, 0.75, 0.75))
        for q in (0, 180):
            with at(q):
                s = 1 if q == 0 else -1
                for y0, y1, c in ((5.6, 6.2, (0.60, 0.13, 0.13)), (6.2, 7.3, (0.80, 0.62, 0.16)), (7.3, 7.9, (0.60, 0.13, 0.13))):
                    rect("plaster", *sorted((0.06 * s, 3.2 * s)), H + y0, H + y1, c, 0.02)


def shape_grow(o, d):
    return op(o[0], o[1] + 2 * d, o[2], o[3] + d, o[4] + d)


def tower():
    H = 42.7
    deck(ST, BLOCK, H, TERR)
    for a, b, L in sides(BLOCK):                           # the base: lunettes on the four fronts, chamfered corners
        with side(a, b):
            h = L / 2
            y0 = 24.0
            if L > 8:
                o = op(0, 7.4, 33.9, 39.4, 3.7)
                wall(ST, -h, h, y0, H, STONE, 0.0, [o], n=9)
                recess(ST, o, 1.2, LIGHT, WIN, pmat="glass", n=9)
                band(ST, o, 0.8, LIGHT, 0.25, n=9)
                for x in (-1.3, 1.3):
                    rect(ST, x - 0.25, x + 0.25, 33.9, 38.7, LIGHT, -1.0)
                rect(ST, -3.5, 3.5, 36.2, 36.5, LIGHT, -1.05)
                for q in (-1, 1):
                    bx(ST, q * (h - 0.8) - 0.8, q * (h - 0.8) + 0.8, y0, H - 0.8, 0, 0.35, STONE, "xXZ")
                    prism(ST, 0.85, 0.7, H + 0.2, H + 2.9, LIGHT, 4, q * (h - 1.0), -0.6, turn=45)
                    prism(ST, 0.6, 0.5, H + 2.9, H + 3.6, LIGHT, 4, q * (h - 1.0), -0.6, turn=45)
            else:
                rect(ST, -h, h, y0, H, STONE)
                win(0, 0.7, 34.4, 36.0, sill=False)
                shield(0, 38.4, 1.7, 0)
            cornice(ST, -h, h, H - 1.6, 1.0, 0.45, LIGHT)
            balustrade(ST, -h, h, H, 1.15, LIGHT, 0.2, 0.9)
    P = PART[SHAFT]
    T = 58.0
    cx, cz = np.mean(np.array(P), 0)
    main_ = [e for e in sides(P)]
    for a, b, L in main_:
        with side(a, b):
            h = L / 2
            if L > 5:                                      # the three tall lights and the clock
                al = [op((i - 1) * 1.42, 0.95, 45.2, 53.2, 0.62) for i in range(3)]
                wall(ST, -h, h, H, T, STONE, 0.0, al, n=3)
                for o in al:
                    recess(ST, o, 0.8, SHADE, WIN, n=3)
                    band(ST, o, 0.13, LIGHT, 0.12, n=3)
                    bx(ST, o[0] - 0.48, o[0] + 0.48, 49.0, 49.5, -0.5, 0.05, LIGHT, "yYZ")
                for i in range(4):
                    u = (i - 1.5) * 1.42
                    bx(ST, u - 0.2, u + 0.2, H + 2.0, 51.6, 0, 0.2, LIGHT, "xXZ")
                    lat(ST, [(0.24, 51.5), (0.42, 52.2), (0.42, 52.4)], LIGHT, 6, u, 0.1)
                bx(ST, -1.75, 1.75, 54.4, 58.6, 0, 0.45, LIGHT, "xXyYZ")
                ring(ST, 0, 56.4, 1.35, 1.62, SHADE, 0.6, 20)
                disc("plaster", 0, 56.4, 1.35, CLOCK, 0.52, 20)
                for k in range(12):
                    t = math.pi * k / 6
                    bar("hierro", (1.05 * math.cos(t), 56.4 + 1.05 * math.sin(t)), (1.24 * math.cos(t), 56.4 + 1.24 * math.sin(t)), 0.08, IRON, 0.56)
                bar("hierro", (0, 56.4), (0.0, 57.4), 0.12, IRON, 0.57)
                bar("hierro", (0, 56.4), (0.62, 56.05), 0.15, IRON, 0.58)
                slab(ST, [(-1.9, T + 0.8), (1.9, T + 0.8), (1.0, T + 2.0), (0.6, T + 2.9), (-0.6, T + 2.9), (-1.0, T + 2.0)], -0.3, 0.35, LIGHT)
                shield(0, T + 2.0, 1.6, 0.35)
            else:
                rect(ST, -h, h, H, T, STONE)
                for q in (-1, 1):
                    bx(ST, q * (h - 0.45) - 0.4, q * (h - 0.45) + 0.4, H + 1.5, 53.4, 0, 0.22, LIGHT, "xXZ")
                shield(0, 52.0, 1.7, 0)
                shield(0, T + 1.7, 1.3, 0.2)
            cornice(ST, -h, h, 53.7, 0.7, 0.4, LIGHT, 0.0, True)
            cornice(ST, -h, h, T - 0.4, 0.9, 0.55, LIGHT, 0.0, True)
            bx(ST, -h, h, T + 0.5, T + 1.4, -0.4, 0.05, LIGHT, "zZY")
    deck(ST, P, T + 0.5, TERR)
    for x, z in P:
        d = math.hypot(x - cx, z - cz)
        ux, uz = (x - cx) / d, (z - cz) / d
        finial(x - ux * 0.3, z - uz * 0.3, T + 0.5, 8.4, 0.62)
        for q in (-1, 1):
            finial(x - ux * 0.5 - q * uz * 0.95, z - uz * 0.5 + q * ux * 0.95, T + 0.5, 4.6, 0.36)
    bx("hierro", cx - 0.08, cx + 0.08, T + 0.5, 70.0, cz - 0.08, cz + 0.08, (0.72, 0.72, 0.72))


def corner_towers():
    for k in (T_L, T_R):
        P = offset(PART[k] if ring_area(PART[k]) > 0 else PART[k][::-1], 1.0)
        cx, cz = np.mean(np.array(P), 0)
        for a, b, L in sides(P):
            with side(a, b):
                h = L / 2
                m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                free = height(m[0] + (m[0] - cx) * 0.25, m[1] + (m[1] - cz) * 0.25) < 1
                rect(ST, -h, h, FOUND if free else 24.0, 38.6, STONE)
                if free:
                    for y0, y1 in ((1.5, 5.4), (6.2, 8.5), (11.0, 14.6), (16.6, 18.6), (20.6, 22.5)):
                        win(0, 1.3, y0, y1, sill=y0 > 10)
                    cornice(ST, -h, h, 9.0, 1.1, 0.5, LIGHT, 0, True)
                    cornice(ST, -h, h, 19.5, 0.7, 0.4, LIGHT, 0, True)
                    shield(0, 26.6, 2.4, 0)
                    for q in (-1, 1):
                        bx(ST, q * (h - 0.35) - 0.32, q * (h - 0.35) + 0.32, 10.4, 29.0, 0, 0.25, LIGHT, "xXZ")
                cornice(ST, -h, h, 29.2, 0.9, 0.6, LIGHT, 0, True)
                for q in (-1, 1):
                    win(q * 0.72, 0.95, 32.6, 36.4, 0.2, sill=False, t=0.17)
                bx(ST, -0.18, 0.18, 32.0, 36.6, 0, 0.3, LIGHT, "xXZ")
                cornice(ST, -h, h, 31.6, 0.4, 0.3, LIGHT, 0, True)
                cornice(ST, -h, h, 37.7, 1.0, 0.7, LIGHT, 0, True)
                bx(ST, -h, h, 38.6, 40.0, -0.45, 0.05, LIGHT, "zZY")
                shield(0, 39.7, 1.7, 0.05)
        deck(ST, P, 38.6, TERR)
        for x, z in P:
            finial(x + (cx - x) * 0.07, z + (cz - z) * 0.07, 38.7, 6.6, 0.5)
            finial(x + (cx - x) * 0.32, z + (cz - z) * 0.32, 38.7, 3.8, 0.34)
    # the pinnacles of the pavilions
    for P, i in ((PAV_L, (4, 5, 6)), (PAV_R, (4, 5, 6)), (PAV_E, (4, 5, 6, 7))):
        c = np.mean(np.array(P), 0)
        for k in i:
            x, z = P[k]
            finial(x + (c[0] - x) * 0.06, z + (c[1] - z) * 0.06, 30.0, 6.8, 0.62)


# ── Roofs ────────────────────────────────────────────────────────────────────
def slate(P, y, h, inset=(None, None)):
    """A slate range with its zinc ridge, over a low kerb."""
    for a, b, L in sides(P):
        with side(a, b):
            rect(ST, -L / 2, L / 2, y - 0.6, y + 0.9, STONE)
    r0, r1 = hip("slate", P, y + 0.9, h, SLATE, inset)
    d = np.subtract(r1, r0)
    n = np.array((-d[1], d[0])) / max(np.hypot(*d), 1e-6) * 0.22
    y2 = y + h + 0.98
    up("lead", [(r0[0] - n[0], y2, r0[1] - n[1]), (r1[0] - n[0], y2, r1[1] - n[1]), (r1[0] + n[0], y2, r1[1] + n[1]), (r0[0] + n[0], y2, r0[1] + n[1])], ZINC)


def frustum(mat, P, y0, y1, k, c, c2):
    m = np.mean(np.array(P), 0)
    Q = [tuple(m + (np.array(p) - m) * k) for p in P]
    for i in range(len(P)):
        j = (i + 1) % len(P)
        up(mat, [(*np.insert(P[i], 1, y0),), (*np.insert(P[j], 1, y0),), (*np.insert(Q[j], 1, y1),), (*np.insert(Q[i], 1, y1),)], c if i % 2 else c2)
    deck(mat, Q, y1, c)
    for a, b, L in sides(P):
        with side(a, b):
            bx(ST, -L / 2, L / 2, y0 - 0.3, y0 + 0.4, -0.35, 0.1, LIGHT, "zZY")


def roofs():
    slate([(29.82, 31.55), (59.0, 13.26), (63.0, 19.5), (33.8, 38.0)], 26.0, 4.6)
    slate([(20.9, 3.4), (45.2, -13.2), (49.6, -6.0), (25.4, 11.0)], 30.0, 4.4)
    slate([(47.5, -21.5), (64.0, 1.8), (57.0, 6.6), (42.4, -17.0)], 30.0, 4.6)
    slate([(-66.4, 21.6), (-44.6, 40.6), (-38.6, 34.2), (-60.6, 14.8)], 25.0, 3.6)
    slate([(-50.2, 23.4), (-26.2, 3.7), (-25.2, 9.6), (-45.2, 26.6)], 25.0, 3.0)
    slate([(-24.6, 11.0), (-9.8, 11.0), (-9.8, 15.4), (-24.6, 15.4)], 26.0, 2.6)
    slate([(8.2, 15.6), (8.2, 11.0), (24.6, 11.8), (22.6, 18.6)], 26.0, 2.8)
    slate([(-77.0, 13.8), (-60.0, 0.4), (-56.4, 5.4), (-72.6, 18.0)], 25.0, 3.0)
    O = [(-18.36, 10.45), (-18.38, 5.27), (-7.12, -4.11), (4.02, -3.94), (13.3, 5.68), (13.32, 10.53)]
    N = [(-9.47, 10.52), (-9.45, 7.82), (-4.96, 3.86), (0.36, 4.42), (4.18, 7.93), (4.24, 10.49)]
    mix = lambda p, q, t: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)  # noqa: E731
    for i in range(5):                                     # the range round the apse of glass
        a, b, c, d = O[i], O[i + 1], N[i + 1], N[i]
        for (t0, y0), (t1, y1), col in (((0.12, 24.9), (0.5, 28.4), SLATE), ((0.5, 28.4), (0.9, 24.9), SLATE_L)):
            up("slate", [(*np.insert(mix(a, d, t0), 1, y0),), (*np.insert(mix(b, c, t0), 1, y0),), (*np.insert(mix(b, c, t1), 1, y1),), (*np.insert(mix(a, d, t1), 1, y1),)], col)
    # plant and skylights on the rear and the right-hand ranges
    d = np.array((79.29, -65.36)) / math.hypot(79.29, 65.36)
    o, n = np.array((-65.36, -10.12)), np.array((d[1], -d[0])) * -1
    ang = math.degrees(math.atan2(n[0], n[1]))
    for i in range(15):
        q = o + d * (34 + i * 4.3) + n * (9 if i % 3 else 7)
        with at(ang, *q):
            bx("steel", -1.3, 1.3, 28.0, 30.2, -3.0, 3.0, PLANT, "xXzZY")
            for k in (-1.6, 0, 1.6):
                bx("hierro", -0.7, 0.7, 30.2, 30.25, k - 0.6, k + 0.6, IRON, "Y")
    e = np.array((14.87, 21.35)) / math.hypot(14.87, 21.35)
    for i in range(6):
        a = np.array((24.0, -50.6)) + e * i * 5.4
        w = np.array((-e[1], e[0])) * 2.0
        P = [tuple(a - w), tuple(a + e * 4.8 - w), tuple(a + e * 4.8 + w), tuple(a + w)]
        hip("glass", P, 30.1, 1.6, GLASS_D)


def clip(P, n, d):
    """The part of the polygon P where n·p <= d."""
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        da, db = n[0] * a[0] + n[1] * a[1] - d, n[0] * b[0] + n[1] * b[1] - d
        if da <= 0:
            out.append(a)
        if da * db < 0:
            t = da / (da - db)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def dist(p, P):
    r = 1e9
    for i in range(len(P)):
        a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)])
        ab = b - a
        t = np.clip(np.dot(np.array(p) - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        r = min(r, float(np.hypot(*(np.array(p) - a - ab * t))))
    return r


def gridshell(P, y0, rise, reach, cell=4.2):
    """The glass gridshell of the old courtyard, in triangles, with the steel of its main lines."""
    u = np.array((77.34, -63.86)) / math.hypot(77.34, 63.86)
    v = np.array((-u[1], u[0]))
    Y = lambda p: y0 + rise * (1 - math.exp(-dist(p, P) / reach))  # noqa: E731
    A = np.array(P)
    s, t = A @ u, A @ v
    for i in range(int((s.max() - s.min()) / cell) + 1):
        s0 = s.min() + i * cell
        S = clip(clip(list(map(tuple, P)), -u, -s0), u, s0 + cell)
        for j in range(int((t.max() - t.min()) / cell) + 1):
            t0 = t.min() + j * cell
            C = clip(clip(S, -v, -t0), v, t0 + cell) if len(S) > 2 else []
            C = [p for k, p in enumerate(C) if math.dist(p, C[k - 1]) > 1e-3]
            if len(C) < 3 or abs(ring_area(C)) < 0.05:
                continue
            dg = (u - v) if (i + j) % 2 else (u + v)       # the cell in two triangles, in two tones
            dg = np.array((-dg[1], dg[0]))
            m = u * (s0 + cell / 2) + v * (t0 + cell / 2)
            for q, col in ((1, GLASS_C), (-1, GLASS_D)):
                T = clip(C, dg * q, float(dg @ m) * q)
                T = [p for k, p in enumerate(T) if math.dist(p, T[k - 1]) > 1e-3]
                if len(T) < 3 or abs(ring_area(T)) < 0.02:
                    continue
                pts, tr = triangulate(T)
                for f in tr:
                    up("glass", [(pts[k][0], Y(pts[k]), pts[k][1]) for k in f], col)
            for a, b in ((u * s0 + v * t0, u * (s0 + cell) + v * t0), (u * s0 + v * t0, u * s0 + v * (t0 + cell))):
                if inside(*a, P) and inside(*b, P) and inside(*((a + b) / 2), P):
                    w = np.array((-(b - a)[1], (b - a)[0])) / cell * 0.09
                    ya, yb = Y(a) + 0.07, Y(b) + 0.07
                    up("steel", [(a[0] - w[0], ya, a[1] - w[1]), (b[0] - w[0], yb, b[1] - w[1]), (b[0] + w[0], yb, b[1] + w[1]), (a[0] + w[0], ya, a[1] + w[1])], (0.78, 0.80, 0.81))


def glass():
    gridshell(PART[331693280], 21.0, 6.0, 7.0)
    frustum("glass", PART[331666177], 20.0, 23.4, 0.55, GLASS_C, GLASS_D)
    frustum("glass", PART[331666179], 20.0, 23.4, 0.55, GLASS_C, GLASS_D)
    frustum("glass", PART[331666175], 20.0, 23.0, 0.5, GLASS_C, GLASS_D)
    frustum("glass", PART[965320611], 28.1, 30.4, 0.6, GLASS_C, GLASS_D)
    P = PART[331666172]
    hip("glass", [P[1], P[2], P[3], P[0]], 21.5, 3.6, GLASS_C, (0.0, 0.0))
    for k in np.linspace(0.08, 0.92, 9):
        a, b = np.array(P[1]) + (np.array(P[2]) - P[1]) * k, np.array(P[0]) + (np.array(P[3]) - P[0]) * k
        m, e = (a + b) / 2, (np.array(P[2]) - P[1]) / math.dist(P[1], P[2]) * 0.1
        for q in (a, b):
            up("steel", [(q[0] - e[0], 21.57, q[1] - e[1]), (q[0] + e[0], 21.57, q[1] + e[1]), (m[0] + e[0], 25.17, m[1] + e[1]), (m[0] - e[0], 25.17, m[1] - e[1])], (0.78, 0.80, 0.81))


def main():
    for f in (fronts, massing, centre, tower, corner_towers, roofs, glass):
        f()
    save("Q1849031", freq=0.05)


if __name__ == "__main__":
    main()
