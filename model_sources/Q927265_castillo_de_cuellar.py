"""
Castillo de Cuéllar, or Castillo de los Duques de Alburquerque (Q927265), on the high western edge of the walled
town of Cuéllar, Segovia (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: a castle-palace begun on two stretches of the town walls; works from the 13th to the 18th century,
mostly Gothic and Renaissance. Álvaro de Luna built the keep and the north and east fronts (from 1433–1453, Juan
Guas, Hanequin de Bruselas); Beltrán de la Cueva added the barbican (falsabraga) in 1465; the dukes of Alburquerque
turned it into a palace in the 16th century (Juan de Álava, Juan and Rodrigo Gil de Hontañón: the Renaissance
gallery of the courtyard, 1559, and the loggia of the south front, 1552–1557); the east range is of the 17th
century. Restored from 1972 to the 1990s. Public domain.

What is modelled:
- The three ranges round the courtyard (the north side was never built, only its crenellated curtain): the south
  range (the palace) with its upper loggia, machicolation band and windows on the outside and the two-storey
  Renaissance arcade with its lintelled top gallery on the courtyard; the east range (armoury) with its band of
  machicolations, its top row of small windows and the corbelled turret in the middle; the west range (service)
  with three corbelled bartizans; tiled roofs and chimneys.
- The round keep (torre del homenaje, about 12 m across, 20 m, a low tiled roof inside the merlons) at the
  north-east corner; the tower-gate (Torre-Puerta) at the south-east corner with the Mudéjar arch, its round
  corner turret and the corbelled bartizan; the great artillery tower (Torreón de Santo Domingo, about 22 m across)
  on the west front; the slender turret at the north-west corner; the north curtain with its merlons.
- The barbican (falsabraga) along the east and north fronts with its six round flanking towers, the gate of the
  liza; the stretches of the town walls joined to the castle: south from the tower-gate and north-east along the
  road (about 90 m).
- The courtyard floor, the liza, the moat and the slopes round the castle (IGN MDT05) and a few trees on the slope
  of the Huerta del Duque.
- Not modelled: the rest of the town walls and the Huerta, the esplanade and its gardens, interiors, railings,
  the masonry detail, the heraldry.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 844194135 (the castle, its courtyard and towers), 1246850662 (the barbican and its
  towers), 1246850659/1246850660/1246850664/1137820375 (the old town walls in the castle), 469638353 and
  609808839 (the town walls) (© OpenStreetMap contributors, ODbL), checked on the PNOA orthophoto (IGN, CC BY 4.0).
- Heights: the keep 20 m (Wikipedia); the rest measured on Wikimedia Commons photographs scaled by the OSM
  widths (±10 %).
- Ground: IGN MDT05 (5 m): y = 0 is the esplanade in front of the east front (882.0 m); the courtyard is about
  1 m higher, the moat 3–4 m lower and the Huerta, to the south, falls to about −14 m.

Axes (docs/MODEL_SPEC.md): +Y up, the east front (towards the esplanade, the barbican and the entrance) faces +Z
(heading 101.6°, square to the east range of the OSM outline), +X points to 11.6° (north). Origin at the
centroid of OSM way 844194135 (the middle of the courtyard).

    python model_sources/Q927265_castillo_de_cuellar.py   -> models/Q927265/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, cap, extrude, offset, ring_area, fbm, noise3,  # noqa: E402
                     crumple, tube, write_glb)

HEADING = 101.6

STONE = (0.80, 0.75, 0.64)       # the pale limestone ashlar of Cuéllar
STONE_L = (0.88, 0.84, 0.74)     # dressed stone, copings, corbels
STONE_D = (0.70, 0.65, 0.55)
RUBBLE = (0.76, 0.72, 0.62)      # rubble masonry of the walls and the barbican
PLASTER = (0.86, 0.79, 0.69)     # the sgraffito render of the south front
TILE = (0.66, 0.38, 0.27)
TILE_D = (0.55, 0.31, 0.22)
DARK = (0.12, 0.10, 0.09)
SHADE = (0.30, 0.26, 0.22)       # inside the loggias
DOOR = (0.30, 0.20, 0.13)
BRICK = (0.72, 0.45, 0.32)
PAVING = (0.78, 0.74, 0.66)
GRAVEL = (0.80, 0.76, 0.66)
GRASS = (0.45, 0.50, 0.27)
GRASS_D = (0.38, 0.43, 0.24)
DRY = (0.70, 0.64, 0.47)
EARTH = (0.66, 0.59, 0.46)

# IGN MDT05 (CC BY 4.0): metres above y = 0 (882.0 m) on a 5 m grid in the model axes: rows z0.., columns x0..
DEM = json.loads(r"""{"x0":-110,"z0":-110,"step":5.0,"h":[[-17.0,-17.0,-17.0,-17.0,-16.9,-16.2,-16.0,-16.0,-15.8,-15.1,-14.3,-13.2,-12.3,-11.3,-9.7,-7.8,-6.4,-5.4,-3.8,-2.5,-1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.2,-1.0,-0.9,-0.7,-0.4,-0.7,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0],[-17.0,-17.0,-17.0,-17.0,-17.0,-16.4,-16.0,-16.0,-15.5,-15.0,-14.3,-12.8,-12.0,-11.5,-10.0,-8.2,-6.6,-5.2,-3.7,-2.7,-1.4,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.0,-0.3,-0.2,-0.3,-0.9,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.1],[-17.0,-17.0,-17.0,-17.0,-17.0,-16.6,-16.0,-16.0,-15.7,-15.0,-14.5,-12.8,-12.0,-11.6,-9.8,-8.6,-6.7,-5.0,-3.9,-2.9,-1.8,0.0,0.0,0.0,0.0,0.0,0.0,0.2,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.6,-0.9,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.5],[-17.0,-17.0,-17.0,-17.0,-17.0,-16.8,-16.0,-16.0,-15.7,-15.0,-14.9,-12.9,-12.0,-11.8,-10.0,-8.5,-7.0,-5.2,-4.1,-3.1,-1.6,-0.2,0.0,0.0,0.0,0.5,0.8,0.9,0.3,0.0,0.0,0.0,0.0,0.0,0.0,-0.6,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.4],[-17.0,-17.0,-17.0,-17.0,-17.0,-16.6,-16.0,-16.0,-15.2,-15.0,-14.6,-12.7,-12.0,-11.2,-10.0,-8.4,-6.7,-5.3,-4.2,-3.3,-1.7,-0.4,-0.0,0.0,0.3,0.8,1.0,1.0,0.7,0.3,0.0,0.0,0.0,0.0,0.0,-0.4,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.2],[-17.0,-17.0,-17.0,-17.0,-17.0,-16.3,-16.0,-16.0,-15.3,-15.0,-14.4,-12.8,-12.0,-11.3,-9.8,-8.2,-6.6,-5.0,-3.8,-3.3,-2.1,-0.6,-0.0,0.1,0.6,1.0,1.0,1.0,1.0,0.7,0.0,0.0,0.0,0.0,-0.0,-0.2,-0.9,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0],[-17.0,-17.0,-17.0,-17.0,-16.9,-16.3,-16.0,-16.0,-15.5,-15.0,-14.4,-12.8,-12.0,-11.2,-9.6,-8.0,-6.5,-4.6,-3.0,-2.8,-2.5,-0.9,-0.1,0.2,0.9,1.0,1.0,1.0,1.0,0.9,0.1,0.0,-0.2,-0.4,-0.6,-0.1,-0.9,-1.0,-1.0,-1.0,-1.0,-1.0,-1.3,-1.5,-1.7],[-17.0,-17.0,-17.0,-17.0,-16.7,-16.0,-16.0,-15.8,-15.1,-15.0,-14.2,-12.4,-11.9,-10.9,-9.7,-8.0,-6.8,-5.0,-3.2,-2.2,-2.4,-1.7,-0.9,-0.1,0.9,1.0,1.0,1.0,1.0,1.0,0.8,0.2,-0.8,-1.0,-1.0,-0.9,-1.0,-1.0,-1.0,-1.0,-1.0,-1.1,-1.7,-1.9,-2.0],[-17.0,-17.0,-17.0,-17.0,-16.8,-16.0,-16.0,-15.9,-15.0,-14.8,-14.0,-12.7,-12.1,-11.3,-10.4,-8.7,-7.3,-6.1,-4.5,-2.8,-2.2,-2.0,-1.4,-0.5,0.3,0.4,0.7,0.9,0.7,0.8,1.0,0.3,-0.6,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.5,-2.0,-2.0,-2.0],[-17.0,-17.0,-17.0,-17.0,-16.2,-16.0,-15.6,-15.3,-14.9,-14.3,-14.0,-13.2,-12.8,-12.1,-11.5,-10.1,-8.8,-7.6,-6.0,-4.4,-3.5,-2.7,-2.1,-1.6,-1.1,-0.6,-0.0,-0.0,-0.2,-0.3,-0.3,-0.7,-0.9,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.2,-1.9,-2.0,-2.0,-2.0],[-16.8,-16.6,-16.4,-16.2,-15.9,-15.7,-15.2,-14.6,-14.2,-14.0,-13.8,-13.2,-13.0,-12.5,-12.0,-11.4,-10.8,-9.5,-8.0,-7.0,-5.8,-4.7,-3.8,-3.3,-2.7,-2.2,-1.5,-1.2,-1.3,-1.5,-1.6,-1.7,-1.2,-1.2,-1.1,-1.0,-1.0,-1.2,-1.1,-1.0,-1.2,-1.9,-2.0,-2.0,-2.0],[-16.4,-16.0,-16.0,-15.6,-15.1,-15.0,-15.0,-14.6,-14.0,-14.0,-13.6,-13.1,-13.0,-12.6,-12.0,-12.0,-11.7,-10.9,-10.4,-9.7,-8.3,-7.1,-6.1,-6.1,-5.0,-4.2,-3.5,-3.0,-2.4,-2.4,-2.1,-2.0,-1.9,-1.9,-1.6,-1.2,-1.2,-1.8,-1.5,-1.6,-1.7,-2.0,-2.0,-2.0,-2.0],[-16.1,-16.0,-16.0,-15.7,-15.1,-14.9,-14.6,-14.3,-14.0,-14.0,-13.5,-12.6,-12.1,-11.7,-11.3,-11.3,-11.3,-11.0,-10.9,-10.9,-10.1,-9.4,-8.8,-8.9,-7.9,-6.9,-5.9,-5.3,-4.2,-3.7,-3.0,-2.5,-2.3,-2.1,-2.0,-1.8,-1.8,-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-2.2,-2.5],[-16.8,-16.4,-16.0,-15.8,-15.1,-14.9,-14.1,-14.0,-14.0,-13.8,-12.6,-11.1,-10.0,-9.3,-8.7,-9.1,-9.6,-10.0,-9.8,-10.2,-10.0,-10.0,-9.7,-9.2,-8.9,-8.7,-7.9,-7.5,-6.9,-5.9,-5.0,-4.2,-3.7,-3.1,-2.6,-2.1,-2.0,-2.0,-2.0,-2.0,-2.0,-2.1,-2.0,-2.3,-2.8],[-17.2,-17.0,-16.2,-15.5,-15.0,-14.8,-14.1,-14.0,-14.0,-13.2,-11.3,-9.6,-8.0,-7.4,-7.2,-7.5,-7.7,-7.7,-7.8,-8.1,-8.4,-8.4,-8.6,-8.7,-8.7,-8.7,-8.5,-8.1,-8.0,-7.8,-7.1,-6.7,-6.1,-5.3,-4.6,-3.8,-3.0,-2.5,-2.4,-2.5,-2.7,-2.7,-2.4,-2.6,-3.4],[-18.1,-17.5,-16.5,-15.4,-14.4,-13.7,-13.2,-12.8,-12.4,-11.5,-10.2,-8.4,-7.3,-7.0,-7.0,-7.0,-6.8,-6.3,-6.1,-6.0,-5.9,-6.0,-6.5,-7.0,-7.1,-7.2,-7.6,-7.7,-7.8,-7.9,-7.9,-7.6,-7.2,-6.8,-6.4,-6.0,-5.0,-4.2,-3.5,-3.1,-3.0,-3.0,-3.0,-3.0,-3.8],[-18.6,-18.3,-16.4,-13.5,-12.3,-11.8,-11.3,-10.9,-10.6,-10.3,-9.4,-8.1,-7.2,-7.0,-6.9,-6.7,-6.4,-5.9,-5.2,-4.5,-3.5,-3.3,-3.7,-4.1,-4.3,-4.5,-5.0,-5.9,-6.5,-7.4,-7.9,-8.0,-7.8,-7.2,-7.0,-7.0,-6.8,-6.2,-4.9,-3.9,-3.3,-3.1,-3.2,-3.4,-3.8],[-19.3,-19.1,-16.9,-12.0,-10.5,-10.1,-10.0,-10.0,-10.0,-10.0,-9.8,-8.8,-7.2,-6.3,-6.1,-6.0,-5.6,-5.2,-4.1,-2.9,-1.5,-1.3,-1.4,-1.8,-1.5,-1.9,-2.4,-3.0,-4.2,-5.7,-6.9,-7.2,-7.1,-7.0,-7.0,-7.0,-7.0,-6.9,-6.0,-5.1,-4.3,-3.6,-3.6,-3.9,-4.0],[-20.1,-19.9,-18.2,-12.1,-10.2,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-9.2,-7.5,-6.3,-6.0,-5.8,-5.1,-4.1,-2.6,-1.2,0.0,-0.1,-0.2,-0.1,-0.0,-0.3,-0.9,-1.2,-2.0,-3.1,-4.3,-5.6,-6.5,-6.9,-7.0,-7.0,-7.0,-7.0,-6.6,-5.9,-5.4,-4.7,-4.2,-4.0,-4.0],[-20.2,-20.0,-19.2,-13.0,-10.4,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-9.2,-7.6,-6.5,-6.1,-5.5,-4.6,-3.1,-1.7,-0.1,0.8,0.8,0.4,0.2,0.3,0.4,0.4,0.2,-0.2,-0.7,-1.6,-3.1,-4.8,-6.3,-6.9,-7.0,-7.0,-7.0,-6.8,-6.2,-5.9,-5.5,-4.4,-4.0,-4.0],[-20.4,-20.0,-17.8,-12.7,-10.3,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-8.9,-7.3,-6.2,-6.0,-5.3,-4.1,-2.6,-1.1,0.2,0.9,1.0,0.9,0.8,1.0,1.0,1.0,1.0,1.0,0.9,-0.1,-1.2,-2.5,-4.4,-6.1,-6.9,-7.0,-7.0,-6.7,-6.2,-6.0,-5.8,-4.6,-4.2,-4.5],[-20.6,-20.1,-16.8,-12.3,-10.3,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-9.1,-7.2,-6.2,-5.8,-5.0,-3.9,-2.4,-0.9,0.6,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.1,1.6,1.4,0.7,-0.1,-0.9,-2.4,-4.7,-6.4,-6.9,-6.9,-6.3,-6.0,-6.0,-5.5,-4.5,-4.7,-5.0],[-20.7,-20.1,-18.0,-12.7,-10.3,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-9.4,-7.4,-6.2,-5.9,-5.1,-3.9,-2.3,-0.6,0.7,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.6,1.8,1.3,0.8,0.3,-0.9,-2.7,-4.3,-5.4,-5.9,-6.0,-6.0,-6.0,-5.6,-5.1,-5.0,-5.0],[-20.8,-20.2,-19.1,-12.9,-10.2,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-9.3,-7.3,-6.1,-5.9,-5.1,-3.6,-2.1,-0.6,0.5,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.5,1.4,1.1,1.0,0.9,0.5,-0.5,-1.8,-3.4,-4.9,-5.8,-6.0,-6.0,-5.7,-5.2,-5.0,-5.0],[-20.4,-20.0,-20.0,-14.0,-10.6,-10.0,-10.0,-10.0,-10.0,-10.0,-10.0,-9.3,-7.3,-6.1,-5.5,-4.7,-3.6,-2.2,-0.8,0.3,0.9,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,0.5,-0.4,-1.6,-3.2,-4.9,-5.5,-5.9,-5.8,-5.3,-5.0,-5.0],[-20.1,-20.0,-19.8,-15.2,-11.2,-10.1,-10.0,-10.0,-10.0,-9.9,-9.6,-8.6,-6.9,-5.9,-5.2,-4.6,-3.8,-2.5,-1.0,0.1,0.8,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,0.9,0.3,-0.4,-1.0,-2.4,-3.9,-4.9,-5.7,-5.3,-5.0,-5.0],[-20.0,-19.8,-18.8,-14.8,-11.0,-10.0,-10.0,-10.0,-9.8,-9.1,-7.9,-6.8,-6.1,-5.8,-5.2,-4.7,-4.0,-3.0,-1.8,-0.4,0.5,0.6,0.5,0.6,0.8,0.8,0.9,1.4,1.3,1.0,1.0,1.0,1.0,0.9,0.7,0.2,0.0,-0.1,-1.1,-2.2,-3.7,-5.0,-5.1,-5.0,-5.0],[-19.7,-19.2,-17.7,-13.4,-10.4,-10.0,-10.0,-9.9,-9.4,-8.4,-7.3,-6.4,-6.0,-5.5,-5.0,-4.4,-3.8,-3.1,-2.3,-1.2,-0.5,-0.4,-0.6,-0.7,-0.4,-0.3,0.1,0.8,1.0,0.9,1.0,1.0,0.6,0.2,0.1,0.0,0.0,0.0,-0.5,-1.2,-2.4,-3.8,-4.7,-5.0,-5.1],[-18.9,-18.7,-18.0,-13.2,-10.3,-10.0,-10.0,-9.7,-8.8,-7.7,-7.1,-6.4,-6.0,-5.4,-5.0,-4.4,-3.5,-3.0,-2.5,-1.6,-1.4,-1.7,-1.9,-1.9,-1.7,-1.6,-1.5,-0.7,-0.1,0.2,0.5,0.5,0.2,0.0,0.0,0.0,0.0,0.0,-0.4,-0.9,-1.7,-3.4,-4.7,-5.1,-5.4],[-18.9,-18.4,-18.1,-13.8,-10.7,-10.0,-10.0,-9.5,-8.5,-7.6,-7.1,-6.5,-5.9,-5.3,-4.6,-4.1,-3.4,-3.1,-2.9,-2.8,-3.0,-3.3,-3.4,-3.4,-3.4,-3.3,-3.1,-2.5,-1.7,-1.1,-0.6,-0.2,0.0,0.0,-0.0,-0.3,-0.6,-0.9,-1.2,-1.7,-2.5,-4.1,-4.9,-5.1,-5.6],[-18.7,-18.1,-17.9,-14.6,-11.3,-10.1,-10.0,-9.6,-8.8,-8.0,-7.4,-6.6,-5.8,-5.0,-4.3,-3.7,-3.2,-3.0,-3.0,-3.3,-3.8,-4.0,-4.0,-4.0,-4.0,-3.9,-3.9,-3.7,-3.5,-3.0,-2.3,-1.1,-0.2,0.0,-0.1,-0.6,-1.4,-2.2,-2.9,-3.2,-3.8,-4.6,-5.0,-5.0,-5.4],[-18.3,-18.0,-17.4,-14.9,-11.7,-10.4,-10.2,-9.7,-8.6,-7.6,-7.0,-6.3,-5.8,-5.1,-4.2,-3.4,-3.1,-3.3,-3.6,-3.9,-4.0,-4.0,-4.0,-3.9,-3.5,-3.5,-3.6,-3.7,-3.8,-3.5,-2.8,-1.2,-0.2,0.0,-0.1,-0.7,-1.8,-3.2,-3.9,-4.0,-4.0,-4.4,-4.8,-4.8,-5.1],[-18.2,-17.5,-16.4,-14.7,-12.7,-11.5,-10.9,-9.8,-8.4,-7.3,-6.9,-6.2,-5.4,-4.9,-4.8,-4.2,-3.5,-3.8,-4.0,-3.9,-3.8,-3.7,-3.5,-3.3,-3.0,-2.7,-2.3,-2.3,-2.4,-2.0,-1.2,-0.4,-0.0,0.0,-0.4,-1.0,-2.0,-3.2,-3.9,-4.0,-4.0,-4.1,-3.9,-3.8,-4.6],[-17.9,-17.0,-15.6,-14.3,-13.0,-11.6,-10.4,-9.2,-7.7,-6.1,-5.3,-4.7,-3.5,-3.0,-3.5,-3.8,-3.8,-3.8,-3.7,-3.5,-3.0,-2.8,-2.5,-2.3,-2.1,-1.4,-0.8,-0.6,-0.4,-0.3,-0.1,-0.0,0.0,-0.0,-0.4,-1.1,-2.0,-3.0,-3.8,-4.0,-4.0,-3.7,-2.8,-2.4,-3.6],[-17.6,-16.5,-15.4,-14.2,-12.8,-11.5,-10.0,-8.5,-6.5,-4.6,-3.7,-2.9,-1.6,-1.3,-1.8,-2.4,-3.1,-3.2,-3.0,-2.4,-2.0,-1.8,-1.5,-1.3,-1.0,-0.4,-0.1,0.0,0.0,0.0,0.0,0.0,0.0,-0.1,-0.7,-1.4,-2.2,-3.0,-3.6,-4.0,-4.0,-3.5,-2.5,-2.4,-3.6],[-17.8,-16.6,-15.1,-13.7,-12.5,-11.2,-9.5,-7.7,-5.6,-3.5,-2.2,-1.2,-1.0,-1.0,-1.3,-1.8,-2.1,-2.4,-2.3,-1.9,-1.4,-1.1,-1.0,-0.9,-0.4,-0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.1,-0.7,-1.6,-2.5,-3.0,-3.5,-4.0,-3.8,-3.2,-2.9,-3.4,-4.3],[-17.5,-16.1,-14.7,-13.4,-12.2,-10.9,-9.1,-7.1,-4.9,-3.1,-1.7,-1.0,-0.9,-1.0,-1.1,-1.2,-1.2,-1.4,-1.5,-1.3,-1.1,-1.0,-0.8,-0.4,-0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.4,-1.0,-1.7,-2.6,-3.0,-3.4,-3.8,-3.4,-3.0,-3.3,-4.2,-5.3],[-17.1,-15.7,-14.6,-13.4,-12.1,-10.7,-9.2,-7.4,-5.0,-3.2,-1.7,-0.6,-0.6,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-0.8,-0.3,-0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.2,-0.7,-1.3,-2.3,-2.9,-3.0,-3.0,-3.0,-3.0,-3.1,-3.8,-4.9,-5.7],[-16.7,-15.4,-14.2,-13.1,-11.9,-10.6,-9.4,-7.9,-5.5,-3.5,-2.0,-0.6,-0.5,-1.0,-0.7,-0.6,-0.8,-0.8,-1.0,-1.0,-0.6,-0.2,-0.0,0.0,0.0,0.0,0.0,0.0,-0.0,-0.0,-0.1,-0.3,-0.7,-0.9,-1.5,-2.5,-3.0,-3.0,-3.0,-3.0,-3.1,-3.5,-4.4,-5.1,-5.5],[-16.6,-15.2,-13.7,-12.6,-11.6,-10.6,-9.7,-8.3,-6.1,-4.2,-2.5,-0.9,-0.4,-0.6,-0.6,-0.2,-0.1,-0.2,-0.4,-0.4,-0.1,-0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.1,-0.6,-0.9,-0.9,-1.0,-1.1,-1.7,-2.6,-3.0,-3.0,-3.0,-3.0,-3.2,-4.0,-4.8,-5.0,-4.9],[-16.7,-15.0,-13.8,-12.8,-11.8,-10.9,-9.9,-8.7,-7.0,-5.0,-2.9,-1.2,-0.3,-0.1,-0.2,-0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.1,-0.6,-1.0,-1.0,-1.0,-1.1,-1.6,-2.5,-3.0,-3.0,-3.0,-3.0,-3.6,-4.2,-4.3,-4.2,-4.4],[-17.0,-15.2,-14.0,-13.0,-12.1,-11.1,-10.0,-9.0,-7.8,-5.6,-3.4,-1.5,-0.4,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.0,-0.3,-0.9,-1.0,-1.0,-1.0,-1.3,-1.9,-2.4,-3.0,-3.0,-3.0,-3.4,-3.9,-4.0,-4.0,-4.0,-4.0],[-17.4,-15.6,-14.2,-13.2,-12.3,-11.2,-9.9,-8.9,-8.2,-6.2,-3.8,-1.9,-0.5,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.3,-0.9,-1.0,-1.0,-1.0,-1.3,-1.9,-2.3,-2.8,-3.0,-3.2,-3.7,-4.0,-4.0,-4.0,-4.0,-4.0],[-17.8,-15.9,-14.5,-13.5,-12.5,-11.5,-10.4,-9.5,-8.4,-6.5,-4.3,-2.3,-0.7,-0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.2,-0.8,-1.0,-1.0,-1.1,-1.5,-1.9,-2.2,-2.7,-3.0,-3.2,-3.6,-3.9,-3.9,-3.6,-3.3,-3.4],[-18.2,-16.3,-14.8,-13.7,-12.7,-11.7,-10.8,-9.8,-8.5,-7.0,-5.1,-2.8,-1.0,-0.2,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.2,-0.6,-1.0,-1.0,-1.1,-1.3,-1.6,-2.1,-2.5,-3.0,-3.0,-3.2,-3.4,-3.7,-3.5,-3.0,-3.0]]}""")
DEM_H = np.array(DEM["h"], float)


def dem(x, z):
    """The real ground (m relative to y = 0) at model points (arrays), bilinear on the MDT05 grid."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    fi = (x - DEM["x0"]) / DEM["step"]
    fj = (z - DEM["z0"]) / DEM["step"]
    ni, nj = DEM_H.shape[1], DEM_H.shape[0]
    i0 = np.clip(np.floor(fi).astype(int), 0, ni - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, nj - 2)
    u, v = np.clip(fi - i0, 0, 1), np.clip(fj - j0, 0, 1)
    return (DEM_H[j0, i0] * (1 - u) * (1 - v) + DEM_H[j0, i0 + 1] * u * (1 - v) + DEM_H[j0 + 1, i0] * (1 - u) * v
            + DEM_H[j0 + 1, i0 + 1] * u * v)


def gd(x, z):
    return float(dem(np.array([x]), np.array([z]))[0])


# ── Helpers ──────────────────────────────────────────────────────────────────
def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    if len(P) > 1 and math.dist(P[0], P[-1]) < 1e-6:
        P = P[:-1]
    return P if ring_area(P) > 0 else P[::-1]


def inside_v(X, Z, P):
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    ins = np.zeros(X.shape, bool)
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        cond = (zi > Z) != (zj > Z)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = (xj - xi) * (Z - zi) / (zj - zi) + xi
        ins ^= cond & (X < xc)
    return ins


def circ(cx, cz, r, n=24):
    return [(cx + r * math.cos(2 * math.pi * k / n), cz + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


def sphere(r, c, seg=10, rings=5):
    prof = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    return lathe(prof, c, seg)


class Face:
    """Pieces on a wall: local (u along the wall, y up, w outwards)."""

    def __init__(self, a, t, n):
        self.a, self.t, self.n = np.asarray(a, float), np.asarray(t, float), np.asarray(n, float)

    def P(self, u, y, w):
        p = self.a + self.t * u + self.n * w
        return (p[0], y, p[1])

    def poly(self, pts, c, w=0.05):
        V = [self.P(u, y, w) for u, y in pts]
        F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
        m = Mesh(V, F, c)
        a, b, cc = np.array(V[0]), np.array(V[1]), np.array(V[2])
        nn = np.cross(b - a, cc - a)
        if np.dot([nn[0], nn[2]], self.n) < 0:
            m.f = m.f[:, ::-1]
        return m

    def rect(self, u0, u1, y0, y1, c, w=0.05):
        return self.poly([(u0, y0), (u1, y0), (u1, y1), (u0, y1)], c, w)

    def slab(self, u0, u1, y0, y1, w0, w1, c):
        P = [self.P(u, y, w) for w in (w0, w1) for y in (y0, y1) for u in (u0, u1)]
        quads = [(4, 5, 7, 6), (1, 0, 2, 3), (0, 4, 6, 2), (5, 1, 3, 7), (6, 7, 3, 2), (0, 1, 5, 4)]
        V, F = [], []
        for q in quads:
            o = len(V); V += [P[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        m = Mesh(V, F, c)
        ctr = np.mean(np.array(P), 0)
        for k in range(0, len(F), 2):
            a, b, cc = (np.array(V[i]) for i in F[k])
            if np.dot(np.cross(b - a, cc - a), (a + b + cc) / 3 - ctr) < 0:
                m.f[k] = m.f[k][::-1]; m.f[k + 1] = m.f[k + 1][::-1]
        return m


def seg_face(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / L
    return Face(a, t, np.array([t[1], -t[0]])), L


def face_out(a, b, inner):
    """The face of the wall a–b whose w axis points away from the point inner."""
    f, L = seg_face(a, b)
    mid = (np.asarray(a, float) + np.asarray(b, float)) / 2
    if np.dot(f.n, mid - np.asarray(inner, float)) < 0:
        f, L = seg_face(b, a)
    return f, L


def arch_pts(u, y0, ys, half, seg=6, pointed=False):
    pts = [(u - half, y0), (u + half, y0)]
    if pointed:                                        # two arcs of radius 1.4 half meeting at the apex
        R = 1.4 * half
        c1, c2 = u - half + R, u + half - R
        aR = math.acos((R - half) / R)
        pts += [(c2 + R * math.cos(a), ys + R * math.sin(a)) for a in np.linspace(0, aR, seg)]
        pts += [(c1 + R * math.cos(a), ys + R * math.sin(a)) for a in np.linspace(math.pi - aR, math.pi, seg)[1:]]
        return pts
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)[1:-1]]
    return pts


def edges(P, closed=True):
    n = len(P)
    for i in range(n if closed else n - 1):
        yield P[i], P[(i + 1) % n]


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


# ── Plan (model metres; OSM way 844194135 and the PNOA orthophoto) ───────────
SOUTH = [(-19.36, -16.84), (-21.29, 23.4), (-10.6, 24.75), (-5.2, 24.8), (-5.41, 19.22), (-3.36, -15.69),
         (-6.0, -19.0)]
EAST = [(-5.41, 19.22), (-5.2, 24.8), (31.18, 25.08), (30.88, 18.96)]
WEST = [(-3.36, -15.69), (-1.0, -24.4), (10.47, -23.89), (28.4, -18.86), (28.22, -11.11)]
GATE_TOWER = [(-25.24, 23.4), (-25.67, 40.56), (-16.15, 39.94), (-15.3, 23.6)]
KEEP_C, KEEP_R = (40.1, 25.4), 5.95
SD_C, SD_R = (-10.0, -27.2), 11.2                      # Torreón de Santo Domingo
NW_C, NW_R = (38.7, -14.8), 2.9
TURRET_C, TURRET_R = (-13.0, 27.3), 3.4                # the round turret of the tower-gate
COURT = [(-5.41, 19.22), (-3.36, -15.69), (28.22, -11.11), (36.7, -12.6), (36.5, 19.6), (34.3, 22.6),
         (33.9, 25.0), (31.18, 25.08), (30.88, 18.96)]
# the whole castle seen from above (OSM way 844194135, outer ring, the round towers simplified)
OUT_PTS = ([(31.18, 25.08), (16.36, 25.18), (10.55, 24.94), (-10.57, 24.72)]
           + [(TURRET_C[0] + TURRET_R * math.cos(a), TURRET_C[1] + TURRET_R * math.sin(a))
              for a in np.linspace(math.radians(40), math.radians(200), 6)]
           + [(-15.75, 36.34), (-16.15, 39.94), (-25.67, 40.56), (-25.24, 23.68), (-21.29, 23.4), (-19.36, -16.84)]
           + [(SD_C[0] + SD_R * math.cos(a), SD_C[1] + SD_R * math.sin(a))
              for a in np.linspace(math.radians(118), math.radians(398), 14)]
           + [(10.47, -23.89), (36.06, -16.71)]
           + [(NW_C[0] + NW_R * math.cos(a), NW_C[1] + NW_R * math.sin(a))
              for a in np.linspace(math.radians(200), math.radians(450), 7)]
           + [(39.3, 18.99)]
           + [(KEEP_C[0] + KEEP_R * math.cos(a), KEEP_C[1] + KEEP_R * math.sin(a))
              for a in np.linspace(math.radians(-130), math.radians(180), 14)])
OUT = ccw(OUT_PTS)
Y_COURT = 1.0                                          # the courtyard (paved)

# the barbican (OSM way 1246850662) from its south end to where it meets the town wall on the north, without the
# round towers, which are drawn as cylinders
BARB = [(-37.22, 43.48), (-33.0, 44.95), (-29.25, 46.67), (-19.14, 43.86), (-16.15, 39.94), (-15.75, 36.34),
        (-14.51, 35.88), (-12.84, 35.02), (-11.3, 33.98), (-10.5, 32.37), (-9.75, 30.56), (24.07, 31.07),
        (27.16, 34.16), (32.18, 35.09), (40.87, 34.86), (43.95, 31.33), (44.39, 29.54)]
BARB_N = [(45.74, 23.49), (51.59, 21.49), (50.87, 16.46), (43.0, 11.8), (49.58, -5.66)]
BARB_TOWERS = [(-31.6, 47.4, 2.5), (-16.2, 42.6, 2.8), (7.1, 31.2, 2.4), (29.6, 35.7, 2.5), (43.3, 33.8, 2.4),
               (53.6, 19.2, 2.9)]
# the town walls: south from the tower-gate (OSM 1137820375, 469638353) and north-east along the road (609808839)
TOWN_S = [(-25.67, 40.56), (-37.22, 43.48), (-39.22, 43.74), (-59.86, 65.5), (-61.37, 68.48), (-61.5, 73.6),
          (-60.29, 81.23), (-58.58, 87.45), (-55.03, 99.16)]
TOWN_N = [(39.23, -11.97), (49.58, -5.66), (82.24, 15.32), (97.09, 27.0), (102.89, 33.13), (107.58, 41.0)]

TREES = [(-34.0, -2.0, 9, 7), (-37.0, 8.0, 8, 6), (-31.0, -13.0, 9, 7), (-41.0, 18.0, 10, 7), (-35.0, 15.6, 8, 6),
         (-44.0, -6.0, 9, 7), (-47.0, 4.0, 8, 6), (-29.0, 28.0, 7, 5)]


# ── Generic pieces ───────────────────────────────────────────────────────────
def merlon_row(f, u0, u1, y, w0, w1, c=STONE_L, step=2.3, mw=1.15, mh=1.15):
    out = []
    n = max(1, int((u1 - u0) / step))
    for i in range(n):
        um = u0 + (i + 0.5) * (u1 - u0) / n
        out.append(f.slab(um - mw / 2, um + mw / 2, y, y + mh, w0, w1, c))
    return out


def wall_line(pts, th, top_fn, base_fn, c=RUBBLE, merlons=True, piece=6.0, ref=None, coping=True):
    """A free-standing wall along the polyline pts, th thick, centred on it. top_fn(x, z) and base_fn(x, z) give
    the top and the foot of each piece (long runs are split so they step with the ground)."""
    out = []
    for a, b in edges(pts, closed=False):
        f, L = seg_face(a, b) if ref is None else face_out(a, b, ref)
        if L < 0.05:
            continue
        k = max(1, int(math.ceil(L / piece)))
        for j in range(k):
            u0, u1 = L * j / k, L * (j + 1) / k
            p = f.a + f.t * (u0 + u1) / 2
            y1, y0 = top_fn(p[0], p[1]), base_fn(p[0], p[1])
            e0 = -0.03 if j else 0.0
            out.append(f.slab(u0 + e0, u1, y0, y1, -th / 2, th / 2, c))
            if coping:
                out.append(f.slab(u0 + e0, u1, y1, y1 + 0.25, -th / 2 - 0.05, th / 2 + 0.05, STONE_L))
            if merlons:
                out += merlon_row(f, u0, u1, y1 + 0.25, th / 2 - 0.6, th / 2 + 0.05, STONE_L, 2.2, 1.0, 1.1)
    # a pillar at every bend, so the pieces close
    for p in pts[1:-1]:
        y1, y0 = top_fn(*p), base_fn(*p)
        out.append(cyl(th * 0.55, th * 0.55, y1 + 0.25 - y0, c, 8).T(p[0], y0, p[1]))
    return out


def rtower(cx, cz, r, y0, y1, c=STONE, seg=20, merlons=True, corbels=True, roof=None, wins=(), bell=None):
    """A round tower from y0 to y1 with a corbelled parapet and merlons; roof = height of a conical tiled roof;
    bell = (y) the foot of a corbelled cone under a hanging turret (y0 is then the top of the cone)."""
    out = [cyl(r, r, y1 - y0, c, seg, caps=False).T(cx, y0, cz)]
    if bell is not None:
        out.append(lathe([(0.15, bell), (r * 0.45, bell + (y0 - bell) * 0.45), (r * 0.8, y0 - (y0 - bell) * 0.15),
                          (r, y0)], STONE_L, seg).T(cx, 0, cz))
        for k in range(4):
            yk = bell + (y0 - bell) * (0.3 + 0.18 * k)
            rk = 0.15 + (r - 0.15) * (0.3 + 0.18 * k) ** 0.8
            out.append(cyl(rk + 0.08, rk + 0.08, 0.18, STONE_D, seg, caps=False).T(cx, yk, cz))
    R2 = r + (0.45 if corbels else 0.1)
    if corbels:
        out.append(lathe([(r, y1 - 1.3), (R2, y1 - 0.35), (R2, y1 + 0.75)], STONE_L, seg).T(cx, 0, cz))
        nc = int(2 * math.pi * r / 1.1)
        for k in range(nc):
            th = 2 * math.pi * k / nc
            out.append(box(0.32, 0.9, 0.5, STONE_D).R(0, -(th + math.pi / 2), 0)
                       .T(cx + (r + 0.2) * math.cos(th), y1 - 1.4, cz + (r + 0.2) * math.sin(th)))
    else:
        out.append(cyl(R2, R2, 0.75, STONE_L, seg, caps=False).T(cx, y1, cz))
    inner = circ(cx, cz, R2 - 0.55, seg)
    out.append(cap(circ(cx, cz, R2, seg), y1 + 0.75, STONE_L, holes=[inner]))
    out.append(cap(circ(cx, cz, R2 - 0.5, seg), y1 + 0.2, STONE_D if roof is None else TILE_D))
    if merlons:
        nm = max(6, int(2 * math.pi * R2 / 2.0))
        for k in range(nm):
            th = 2 * math.pi * (k + 0.5) / nm
            out.append(box(min(1.0, 2 * math.pi * R2 / nm * 0.55), 1.0, 0.5, STONE_L).R(0, -(th + math.pi / 2), 0)
                       .T(cx + (R2 - 0.25) * math.cos(th), y1 + 0.75, cz + (R2 - 0.25) * math.sin(th)))
    if roof:
        out.append(lathe([(R2 - 0.45, y1 + 0.2), (0.05, y1 + 0.2 + roof)], TILE, seg).T(cx, 0, cz))
    for th, y, h in wins:
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
        out.append(f.rect(-0.35, 0.35, y, y + h, DARK, 0.07))
    return out


def quad_roof(P, eave, pitch, hip=True, over=0.5, c=TILE):
    """A tiled roof on a four-sided block: the ridge along the longer pair of sides, hipped or gabled."""
    P = [np.array(p, float) for p in offset(ccw(P), over)]
    L = [np.linalg.norm(P[(i + 1) % 4] - P[i]) for i in range(4)]
    k = 0 if L[0] + L[2] < L[1] + L[3] else 1          # the short sides are k and k + 2
    a0, a1 = P[k], P[(k + 1) % 4]                       # short side 1
    b0, b1 = P[(k + 2) % 4], P[(k + 3) % 4]             # short side 2
    m1, m2 = (a0 + a1) / 2, (b0 + b1) / 2
    w = (L[k] + L[(k + 2) % 4]) / 2
    rise = w / 2 * math.tan(math.radians(pitch))
    d = (m2 - m1) / np.linalg.norm(m2 - m1)
    r1, r2 = (m1 + d * w / 2, m2 - d * w / 2) if hip else (m1, m2)
    Y = eave + rise

    def V3(p, y):
        return (p[0], y, p[1])
    V = [V3(a0, eave), V3(a1, eave), V3(b0, eave), V3(b1, eave), V3(r1, Y), V3(r2, Y)]
    F = [(1, 2, 5), (1, 5, 4), (3, 0, 4), (3, 4, 5), (0, 1, 4), (2, 3, 5)]
    out = [flip_up(Mesh(V, F[:4] + (F[4:] if hip else []), c))]
    if not hip:
        out.append(Mesh([V3(a0, eave), V3(a1, eave), V3(r1, Y), V3(b0, eave), V3(b1, eave), V3(r2, Y)],
                        [(0, 1, 2), (0, 2, 1), (3, 4, 5), (3, 5, 4)], STONE))
    return out, Y


def chimney(x, z, y, h=2.2):
    return [box(0.9, h, 0.9, STONE).T(x, y - 1.0, z), box(1.15, 0.3, 1.15, STONE_L).T(x, y + h - 1.0, z)]


# ── The ranges ───────────────────────────────────────────────────────────────
def south_range():
    """The palace: the south front with its upper loggia, the Renaissance arcade on the courtyard."""
    EAVE = 15.5
    out = [extrude(SOUTH, -7.0, EAVE, PLASTER, top_c=TILE_D)]
    inner = (-12.0, 4.0)
    # the south front
    f, L = face_out((-19.36, -16.84), (-21.29, 23.4), inner)
    out.append(f.slab(0.0, L, 10.4, 11.3, 0.0, 0.55, STONE_L))            # the machicolation band
    n = int(L / 1.2)
    for j in range(n):
        u = (j + 0.5) * L / n
        out.append(f.slab(u - 0.18, u + 0.18, 9.6, 10.4, 0.0, 0.45, STONE_D))
    out.append(f.rect(1.2, L - 1.2, 11.3, 15.2, SHADE, 0.04))             # the loggia
    out.append(f.slab(1.2, L - 1.2, 11.3, 12.25, 0.0, 0.35, STONE_L))      # its balustrade
    na = 15
    for j in range(na + 1):
        u = 1.2 + j * (L - 2.4) / na
        out.append(f.slab(u - 0.22, u + 0.22, 12.25, 15.2, 0.0, 0.25, STONE_L))
    for j in range(na):
        u = 1.2 + (j + 0.5) * (L - 2.4) / na
        half = (L - 2.4) / na / 2 - 0.2
        out.append(f.poly([(u - half, 14.6), (u + half, 14.6), (u + half, 15.2), (u - half, 15.2)], STONE_L, 0.12))
    for y, h in ((-1.2, 1.4), (2.6, 1.8), (6.6, 2.2)):
        for u in np.linspace(4.0, L - 4.0, 7):
            out.append(f.slab(u - 0.75, u + 0.75, y - 0.2, y + h + 0.2, 0.0, 0.08, STONE_L))
            out.append(f.rect(u - 0.55, u + 0.55, y, y + h, DARK, 0.1))
    # the courtyard front: two storeys of nine round arches and a lintelled gallery above (Rodrigo Gil, 1559)
    g, Lg = face_out((-5.41, 19.22), (-3.36, -15.69), inner)
    floors = ((Y_COURT, Y_COURT + 4.6), (Y_COURT + 4.9, Y_COURT + 9.0))
    for y0, y1 in floors:
        out.append(g.rect(0.6, Lg - 0.6, y0, y1, SHADE, 0.05))
        for j in range(10):
            u = 0.9 + j * (Lg - 1.8) / 9
            out.append(g.slab(u - 0.35, u + 0.35, y0, y1, 0.0, 0.5, STONE_L))
        for j in range(9):
            u = 0.9 + (j + 0.5) * (Lg - 1.8) / 9
            half = (Lg - 1.8) / 9 / 2 - 0.35
            ys = y1 - half - 0.2
            pts = [(u - half, ys), (u - half, y1), (u + half, y1), (u + half, ys)]
            pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, 7)[1:-1]]
            out.append(g.poly(pts, STONE_L, 0.25))
        out.append(g.slab(0.4, Lg - 0.4, y1, y1 + 0.35, 0.0, 0.6, STONE_L))
        out.append(g.slab(0.6, Lg - 0.6, y1 + 0.35, y1 + 1.15, 0.0, 0.3, STONE_L))   # balustrade
    y0 = Y_COURT + 9.9
    out.append(g.rect(0.6, Lg - 0.6, y0, y0 + 2.6, SHADE, 0.05))
    for j in range(19):
        u = 0.9 + j * (Lg - 1.8) / 18
        out.append(g.slab(u - 0.25, u + 0.25, y0, y0 + 2.6, 0.0, 0.35, STONE_L))
    out.append(g.slab(0.4, Lg - 0.4, y0 + 2.6, y0 + 3.3, 0.0, 0.45, STONE_L))
    # the roof: hipped, ridge along the range
    r, Y = quad_roof([(-19.36, -16.84), (-21.29, 23.4), (-5.2, 24.8), (-3.36, -15.69)], EAVE, 24, hip=True, over=0.6)
    out += r
    for x, z in ((-12.0, -5.0), (-13.0, 12.0)):
        out += chimney(x, z, Y - 0.6)
    return out


def east_range():
    """The armoury (17th century): machicolation band, top row of small windows, the corbelled turret."""
    EAVE = 14.0
    out = [extrude(EAST, -5.0, EAVE, STONE, top_c=TILE_D)]
    f, L = face_out((-5.2, 24.8), (31.18, 25.08), (12.0, 20.0))
    out.append(f.slab(0.0, L, 9.4, 10.3, 0.0, 0.6, STONE_L))
    n = int(L / 1.1)
    for j in range(n):
        u = (j + 0.5) * L / n
        out.append(f.slab(u - 0.18, u + 0.18, 8.6, 9.4, 0.0, 0.5, STONE_D))
    for u in np.linspace(2.0, L - 2.0, 14):
        out.append(f.rect(u - 0.35, u + 0.35, 11.8, 12.7, DARK, 0.06))
    for u in np.linspace(4.0, L - 4.0, 5):
        out.append(f.rect(u - 0.45, u + 0.45, 5.0, 6.6, DARK, 0.06))
    g, Lg = face_out((-5.41, 19.22), (30.88, 18.96), (12.0, 22.0))
    for u in np.linspace(3.0, Lg - 3.0, 9):
        for y, h in ((Y_COURT + 0.0, 2.4), (Y_COURT + 5.0, 1.8), (Y_COURT + 9.2, 1.6)):
            out.append(g.rect(u - 0.55, u + 0.55, y, y + h, DARK if y > Y_COURT else DOOR, 0.06))
    r, Y = quad_roof(EAST, EAVE, 26, hip=False, over=0.5)
    out += r
    out += chimney(5.0, 22.0, Y - 0.5)
    # the corbelled turret in the middle of the front
    out += rtower(13.4, 26.1, 2.6, 7.5, 16.8, STONE, 16, bell=4.2, wins=[(math.pi / 2, 12.5, 1.1)])
    return out


def west_range():
    """The service range: plain front over the slope, three corbelled bartizans (escaraguaitas)."""
    EAVE = 12.5
    out = [extrude(WEST, -9.0, EAVE, STONE, top_c=TILE_D)]
    inner = (12.0, -14.0)
    for a, b in ((( -1.0, -24.4), (10.47, -23.89)), ((10.47, -23.89), (28.4, -18.86))):
        f, L = face_out(a, b, inner)
        out.append(f.slab(0.0, L, EAVE - 0.6, EAVE, 0.0, 0.3, STONE_L))
        for u in np.linspace(2.0, L - 2.0, max(2, int(L / 4))):
            for y, h in ((3.5, 1.2), (7.5, 1.6), (10.3, 1.0)):
                out.append(f.rect(u - 0.4, u + 0.4, y, y + h, DARK, 0.06))
    for a, b, t in (((-1.0, -24.4), (10.47, -23.89), 0.75), ((10.47, -23.89), (28.4, -18.86), 0.35),
                    ((10.47, -23.89), (28.4, -18.86), 0.8)):
        f, L = face_out(a, b, inner)
        p = f.a + f.t * L * t + f.n * 1.0
        out += rtower(p[0], p[1], 1.35, 10.5, 14.6, STONE_L, 12, corbels=False, bell=8.0)
    r, Y = quad_roof([(-3.36, -15.69), (-1.0, -24.4), (28.4, -18.86), (28.22, -11.11)], EAVE, 26, hip=True, over=0.5)
    out += r
    out += chimney(14.0, -16.0, Y - 0.6)
    # the courtyard front: the stone-flagged corridor of 1558 (an open gallery on the upper floor)
    g, Lg = face_out((-3.36, -15.69), (28.22, -11.11), inner)
    y0 = Y_COURT + 7.6
    out.append(g.rect(1.0, Lg - 1.0, y0, y0 + 3.0, SHADE, 0.05))
    for j in range(13):
        u = 1.0 + j * (Lg - 2.0) / 12
        out.append(g.slab(u - 0.2, u + 0.2, y0, y0 + 3.0, 0.0, 0.3, STONE_L))
    out.append(g.slab(1.0, Lg - 1.0, y0, y0 + 1.0, 0.0, 0.25, STONE_L))
    for u in np.linspace(3.0, Lg - 3.0, 8):
        out.append(g.rect(u - 0.5, u + 0.5, Y_COURT + 3.0, Y_COURT + 4.6, DARK, 0.06))
    # the curtain from the range to the north-west turret
    f, L = face_out((28.4, -18.86), (36.06, -16.71), (32.0, -12.0))
    out.append(f.slab(-0.5, L, -8.0, 12.0, -2.6, 0.0, RUBBLE))
    out.append(f.slab(-0.5, L, 12.0, 12.3, -2.7, 0.1, STONE_L))
    out += merlon_row(f, -0.5, L, 12.3, -0.6, 0.05)
    return out


def gate_tower():
    """The tower-gate (Torre-Puerta) at the south-east corner: the Mudéjar arch, the hipped roof, the turrets."""
    EAVE = 19.5
    P = GATE_TOWER
    out = [extrude(P, -7.0, EAVE, STONE, top_c=TILE_D)]
    inner = (-20.5, 32.0)
    for a, b in edges(ccw(P)):
        f, L = face_out(a, b, inner)
        out.append(f.slab(0.0, L, EAVE - 2.2, EAVE - 1.4, 0.0, 0.5, STONE_L))
        n = int(L / 1.1)
        for j in range(n):
            u = (j + 0.5) * L / n
            out.append(f.slab(u - 0.18, u + 0.18, EAVE - 3.0, EAVE - 2.2, 0.0, 0.4, STONE_D))
        for u in np.linspace(1.8, L - 1.8, max(2, int(L / 2.6))):
            out.append(f.rect(u - 0.3, u + 0.3, EAVE - 1.2, EAVE - 0.5, DARK, 0.06))
    # the south face: the great Mudéjar arch with its frame, the covered balcony above
    f, L = face_out((-25.24, 23.4), (-25.67, 40.56), inner)
    yb = gd(-28.0, 32.0)
    uc = 9.0
    out.append(f.poly(arch_pts(uc, yb - 0.5, yb + 4.6, 3.2, 8, pointed=True), BRICK, 0.06))
    out.append(f.poly(arch_pts(uc, yb - 0.5, yb + 4.4, 2.5, 8, pointed=True), DARK, 0.1))
    out.append(f.slab(uc - 3.9, uc + 3.9, yb + 9.6, yb + 10.0, 0.0, 0.25, STONE_L))       # the alfiz
    for s in (-1, 1):
        out.append(f.slab(uc + s * 3.9 - 0.2, uc + s * 3.9 + 0.2, yb - 0.5, yb + 10.0, 0.0, 0.25, STONE_L))
    out.append(f.slab(3.0, 9.5, 12.0, 14.6, -0.4, 0.9, STONE))
    out.append(f.rect(3.2, 9.3, 12.3, 14.4, SHADE, 0.92))
    out.append(f.slab(2.8, 9.7, 14.6, 14.9, -0.4, 1.2, TILE))
    for u, y in ((13.0, 6.0), (13.0, 10.5), (5.0, 7.5)):
        out.append(f.rect(u - 0.45, u + 0.45, y, y + 1.6, DARK, 0.06))
    r, Y = quad_roof(P, EAVE, 26, hip=True, over=0.45)
    out += r
    # the round turret on its north side (OSM) and the corbelled bartizan on the south-east corner
    out += rtower(TURRET_C[0], TURRET_C[1], TURRET_R, -6.0, 17.5, STONE, 22,
                  wins=[(math.radians(30), 9.0, 1.4), (math.radians(100), 13.0, 1.2)])
    out += rtower(-25.4, 40.2, 2.0, 13.0, 20.6, STONE, 16, bell=8.8, roof=2.0)
    return out


def keep():
    cx, cz = KEEP_C
    wins = [(math.radians(a), y, 1.4) for a, y in ((0, 14.0), (60, 9.0), (110, 15.5), (170, 12.0), (-60, 11.0))]
    out = rtower(cx, cz, KEEP_R, -5.0, 20.2, STONE, 26, roof=3.2, wins=wins)
    # the plinth (batter) at the foot
    out.append(lathe([(KEEP_R + 0.6, -5.0), (KEEP_R + 0.6, gd(cx, cz + 7) + 0.5), (KEEP_R, gd(cx, cz + 7) + 1.8)],
                     STONE_D, 26).T(cx, 0, cz))
    return out


def santo_domingo():
    cx, cz = SD_C
    wins = [(math.radians(a), 8.5, 1.0) for a in (110, 160, 200, 250, 290, 330)]
    out = rtower(cx, cz, SD_R, -11.0, 12.6, RUBBLE, 32, wins=wins)
    out.append(lathe([(SD_R + 0.9, -11.0), (SD_R + 0.9, gd(cx - 3, cz - 12) + 1.0), (SD_R, gd(cx - 3, cz - 12) + 2.5)],
                     STONE_D, 32).T(cx, 0, cz))
    return out


def north_curtain():
    """The crenellated curtain on the north (the north range was never built), the north-west turret, and the
    short wall between the east range and the keep."""
    out = []
    f, L = face_out((39.23, -11.97), (39.3, 18.99), (30.0, 4.0))
    out.append(f.slab(-1.5, L + 0.5, -4.0, 12.0, -2.6, 0.0, STONE))
    out.append(f.slab(-1.5, L + 0.5, 11.2, 12.0, 0.0, 0.45, STONE_L))
    n = int(L / 1.1)
    for j in range(n):
        u = (j + 0.5) * L / n
        out.append(f.slab(u - 0.18, u + 0.18, 10.4, 11.2, 0.0, 0.4, STONE_D))
    out.append(f.slab(-1.5, L + 0.5, 12.0, 12.5, -2.6, 0.45, STONE_L))
    out += merlon_row(f, -1.5, L + 0.5, 12.5, -0.3, 0.45, STONE_L, 2.0, 1.05, 1.2)
    # the lines of beam holes of Álvaro de Luna's lost range, on the courtyard side
    g, Lg = face_out((36.82, -13.1), (36.5, 19.6), (30.0, 4.0))
    for y in (5.0, 9.0):
        for u in np.linspace(1.0, Lg - 1.0, 22):
            out.append(g.rect(u - 0.15, u + 0.15, y, y + 0.3, DARK, 0.04))
    out += rtower(NW_C[0], NW_C[1], NW_R, -6.0, 14.4, STONE, 16, wins=[(math.radians(20), 10.0, 1.0)])
    h, Lh = face_out((31.18, 25.08), (34.2, 25.08), (33.0, 22.0))
    out.append(h.slab(0.0, Lh, -4.0, 10.0, -1.5, 0.0, STONE))
    out.append(h.slab(0.0, Lh, 10.0, 10.3, -1.6, 0.1, STONE_L))
    return out


def courtyard():
    out = [cap(COURT, Y_COURT, PAVING)]
    # the grass at the north end and the well-head
    out.append(cap([(30.0, -11.0), (36.0, -12.0), (35.8, 18.5), (30.0, 18.5)], Y_COURT + 0.03, GRASS))
    out.append(cyl(1.0, 1.0, 0.9, STONE_L, 12).T(14.0, Y_COURT, 2.0))
    return out


# ── The barbican and the town walls ──────────────────────────────────────────
def outer_ground(x, z):
    """The lowest ground within 4 m of a point: the foot of an outer wall."""
    return min(gd(x + dx, z + dz) for dx in (-4, 0, 4) for dz in (-4, 0, 4))


def barbican():
    out = []
    top = lambda x, z: max(outer_ground(x, z) + 5.2, gd(x, z) + 2.4)           # noqa: E731
    base = lambda x, z: outer_ground(x, z) - 2.5                                # noqa: E731
    out += wall_line(BARB, 1.5, top, base, RUBBLE, merlons=False, piece=8.0)
    out += wall_line(BARB_N, 1.5, top, base, RUBBLE, merlons=False, piece=8.0)
    for cx, cz, r in BARB_TOWERS:
        y1 = top(cx, cz) + 0.6
        out += rtower(cx, cz, r, outer_ground(cx, cz) - 2.5, y1, RUBBLE, 16, merlons=False, corbels=False,
                      wins=[(math.atan2(cz - 10.0, cx - 5.0), y1 - 2.6, 0.6)])
    # the gate of the liza, in the north stretch, under a raised block
    a, b = (50.87, 16.46), (43.0, 11.8)
    f, L = face_out(a, b, KEEP_C)
    y0 = gd(48.0, 13.0)
    out.append(f.slab(L / 2 - 2.4, L / 2 + 2.4, y0 - 2.0, y0 + 7.0, -1.2, 0.6, STONE))
    out.append(f.slab(L / 2 - 2.5, L / 2 + 2.5, y0 + 7.0, y0 + 7.3, -1.3, 0.7, STONE_L))
    out += merlon_row(f, L / 2 - 2.4, L / 2 + 2.4, y0 + 7.3, 0.0, 0.6, STONE_L, 1.6, 0.9, 1.0)
    out.append(f.poly(arch_pts(L / 2, y0 - 0.1, y0 + 2.6, 1.4, 8), DARK, 0.65))
    out.append(f.slab(L / 2 - 1.0, L / 2 + 1.0, y0 + 4.2, y0 + 5.4, 0.6, 0.8, STONE_L))
    # the liza between the east front and the barbican: its floor
    liza = [(-9.5, 24.8), (31.18, 25.08), (34.0, 29.0), (40.5, 33.0), (32.0, 33.6), (27.2, 32.6), (24.0, 30.2),
            (-9.6, 29.7)]
    out.append(cap(ccw(liza), gd(10.0, 28.0) + 0.05, GRAVEL))
    return out


def town_walls():
    out = []
    top = lambda x, z: gd(x, z) + 8.0                                           # noqa: E731
    base = lambda x, z: outer_ground(x, z) - 3.0                                # noqa: E731
    out += wall_line(TOWN_S, 2.4, top, base, RUBBLE, merlons=True, piece=6.0)
    out += wall_line(TOWN_N, 2.4, top, base, RUBBLE, merlons=True, piece=6.0)
    # square towers along the north-east stretch (orthophoto)
    for t in (0.42, 0.8):
        a, b = TOWN_N[2], TOWN_N[3]
        p = lerp(TOWN_N[1], TOWN_N[2], t) if t < 0.5 else lerp(a, b, t)
        f, L = seg_face(TOWN_N[1], TOWN_N[2]) if t < 0.5 else seg_face(a, b)
        q = f.a + f.t * (t * L)
        y = gd(*p) + 9.5
        out.append(f.slab(t * L - 2.5, t * L + 2.5, outer_ground(*p) - 3.0, y, -1.2, 3.6, RUBBLE))
        out.append(f.slab(t * L - 2.6, t * L + 2.6, y, y + 0.25, -1.3, 3.7, STONE_L))
        out += merlon_row(f, t * L - 2.5, t * L + 2.5, y + 0.25, 3.0, 3.65, STONE_L, 2.0, 1.0, 1.1)
        del q
    return out


# ── Trees (the slope of the Huerta del Duque) ────────────────────────────────
def blob(cx, cy, cz, r, flat, col, seed, seg=9, rings=5):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.32, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def limb(p0, p1, r0, r1, col, seg=6, n=2):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = []
    pts = [p0 + (p1 - p0) * t for t in np.linspace(0, 1, n + 1)]
    for k in range(n):
        r = r0 + (r1 - r0) * (k + 0.5) / n
        out.append(tube([pts[k], pts[k + 1]], r, col, seg))
    return out


def broadleaf(x, z, y, h, crown, seed):
    rr = np.random.default_rng(seed)
    BK = (0.36, 0.30, 0.24); FOL = (0.27, 0.36, 0.17)
    out = limb((x, y - 0.5, z), (x, y + h * 0.5, z), 0.3, 0.18, BK, 6)
    cy, rxz, ry = y + h * 0.62, crown / 2, h * 0.32
    for k in range(8):
        u = rr.normal(size=3); u /= np.linalg.norm(u)
        u[1] = abs(u[1]) * 0.8 - 0.2
        p = (x + u[0] * rxz * 0.6, cy + u[1] * ry * 0.7, z + u[2] * rxz * 0.6)
        out.append(blob(*p, crown * (0.30 + 0.06 * rr.random()), 0.8, FOL, seed + k))
    return out


def trees():
    out = []
    for x, z, h, cr in TREES:
        out += broadleaf(x, z, gd(x, z), h, cr, int(abs(x * 31 + z * 7)) + 5)
    return out


# ── The ground: courtyard, liza, moat and slopes (IGN MDT05) ─────────────────
def nearest_on(X, Z, P, closed=True):
    P = np.asarray(P, float)
    A = P if closed else P[:-1]
    B = np.roll(P, -1, 0) if closed else P[1:]
    pts = np.stack([X.ravel(), Z.ravel()], 1)
    d = np.full(len(pts), np.inf)
    for a, b in zip(A, B):
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        q = a + t[:, None] * ab
        d = np.minimum(d, np.linalg.norm(pts - q, axis=1))
    return d.reshape(X.shape)


def ground():
    step = 2.5
    xs = np.arange(-75.0, 112.6, step)
    zs = np.arange(-62.5, 105.1, step)
    X, Z = np.meshgrid(xs, zs)
    real = sum(dem(X + dx, Z + dz) for dx in (-2, 0, 2) for dz in (-2, 0, 2)) / 9.0
    ins = inside_v(X, Z, OUT)
    d = np.minimum.reduce([nearest_on(X, Z, OUT), nearest_on(X, Z, BARB + BARB_N, False),
                           nearest_on(X, Z, TOWN_S, False), nearest_on(X, Z, TOWN_N, False)])
    T = np.where(ins, np.minimum(real, Y_COURT) - 0.6, real - 0.1)     # inside: hidden under the floors
    keep_v = ins | (d < 16.0) | ((Z > 25.0) & (Z < 66.0) & (X > -30.0) & (X < 58.0))
    pad = np.pad(keep_v, 1, constant_values=False)
    edge = keep_v & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    T = np.where(edge, real - 1.2, T)
    nxx = len(xs)
    V = np.stack([X.ravel(), T.ravel(), Z.ravel()], 1)
    F = []
    kv = keep_v.ravel()
    for j in range(len(zs) - 1):
        for i in range(nxx - 1):
            a, b, c, e = j * nxx + i, j * nxx + i + 1, (j + 1) * nxx + i, (j + 1) * nxx + i + 1
            if kv[[a, b, c, e]].all():
                F += [(a, c, b), (b, c, e)]
    m = flip_up(Mesh(V, F, EARTH))
    gz, gx = np.gradient(T, zs, xs)
    slope = np.hypot(gx, gz).ravel()
    g = fbm(V, 0.12, 5, 2)
    col = np.tile(np.array(DRY), (len(V), 1))
    col[g > 0.5] = GRASS_D
    col[g > 0.62] = GRASS
    col[slope > 0.45] = EARTH
    Xr, Zr = X.ravel(), Z.ravel()
    espl = (Zr > 52.0) & (np.abs(T.ravel()) < 1.2)
    col[espl] = np.where((g[espl] > 0.6)[:, None], np.array(GRASS), np.array(GRAVEL))
    col[ins.ravel()] = PAVING
    m.c = col
    used = np.unique(m.f)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    return [Mesh(m.v[used], remap[m.f], m.c[used])]


def build():
    parts = {
        "south_range": south_range(),
        "east_range": east_range(),
        "west_range": west_range(),
        "gate_tower": gate_tower(),
        "keep": keep(),
        "santo_domingo": santo_domingo(),
        "north_curtain": north_curtain() + courtyard(),
        "barbican": barbican(),
        "town_walls": town_walls(),
        "trees": trees(),
        "ground": ground(),
    }
    return [(k, merge(v)) for k, v in parts.items()]


def main():
    out_dir = ROOT / "models" / "Q927265"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in build():
        if name not in ("ground", "trees"):
            k = 0.95 + 0.08 * fbm(m.v, 0.13, 7, 2)
            m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.9)
    allv = np.vstack([m.v for _, m in named])
    print(f"model.glb: {tris} triangles, {size / 1e6:.2f} MB; x {allv[:, 0].min():.1f}..{allv[:, 0].max():.1f}, "
          f"y {allv[:, 1].min():.1f}..{allv[:, 1].max():.1f}, z {allv[:, 2].min():.1f}..{allv[:, 2].max():.1f}")


if __name__ == "__main__":
    main()
