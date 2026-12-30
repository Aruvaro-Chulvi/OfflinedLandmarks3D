"""
Alcázar de Segovia (Q557337), the castle-palace on the rocky spur where the Eresma and the Clamores meet,
Segovia (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: a fortress since the 12th century; the Torre de Juan II (1440s–1460s) on the front towards the town;
the palace ranges round the Patio de Armas (Herrerian, late 16th century) and the Patio del Reloj; the steep slate
roofs and spires (chapiteles) put on under Philip II (Gaspar de Vega, Juan de Herrera, Francisco de Mora); burnt in
1862 and rebuilt in the following decades. Public domain.

What is modelled:
- The Torre de Juan II: the square keep (21.8 × 10 m) with its string courses, its corbelled band and merlons, and
  its twelve round turrets (garitones) on stepped corbels with their scaled caps (OSM gives each one), its windows
  and the Mudejar twin window.
- The barbican in front of it (the low front with its round bastions and rounded coping, the gate), the two round
  corner towers on the moat with their slate spires, and the other round towers of the front.
- The palace ranges round the Patio de Armas (open, paved, with its two floors of arcades and the fountain) and the
  Patio del Reloj (open, paved), with steep slate hipped roofs and dormers, rows of windows on the outer fronts going
  down the rock; the northern pavilion with its four slender corner turrets with spires, the big round tower of the
  prow with its corbelled crown and spire, the prow terrace (the ship's bow) with its crenellated parapet, the wall
  running down to the small round turret on the west and the turret at the tip.
- The dry moat in front, 20 m deep (the bottom from the IGN MDT05), its counterscarp with the balustrade and a strip
  of the Plaza de la Reina Victoria Eugenia, and the stone bridge on two arches with the timber deck of the
  drawbridge at the gate.
- The rock of the spur: a skirt of bare rock round the whole castle falling from the foot of the walls in cliffs and
  then down to the real ground of the valley slopes (IGN MDT05), so the castle stands on its crag in 3D Map Flight.
- Not modelled: interiors, the esgrafiado patterns of the walls (only their colour), coats of arms, chimneys, the
  gardens below the prow.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 6708094 and its 38 building:part ways (© OpenStreetMap contributors, ODbL): outline,
  courtyards, the keep and its 12 turrets, the round towers and spires, levels and roof shapes.
- Heights: measured on Wikimedia Commons photographs scaled by the OSM widths (±10 %): keep body 30.5 m above the
  entrance, merlons 33 m, turrets to 36.3 m (the popular "80 m" is counted from the valley); ranges 14 m to the
  eaves; northern pavilion 18 m; round towers 12–21 m with spires of 6–10 m.
- Ground: IGN MDT05 (5 m) round the castle: y = 0 is the Plaza de la Reina Victoria Eugenia and the entrance
  (977 m), the moat bottom about 957 m, the valley slopes 925–945 m round the spur.

Axes (docs/MODEL_SPEC.md): +Y up, the front of the Torre de Juan II (south-east, towards the moat and the town)
faces +Z (heading 119.15°, square to the keep), +X points to 29.15°. Origin at the centroid of OSM relation 6708094.

    python model_sources/Q557337_alcazar_de_segovia.py   -> models/Q557337/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, cap, walls, extrude, offset, ring_area, fbm, write_glb  # noqa: E402

rng = np.random.default_rng(1862)
HEADING = 119.15

RENDER = (0.84, 0.70, 0.56)      # the pinkish render with esgrafiado of the outer fronts
RENDER_L = (0.89, 0.80, 0.66)    # stone dressings, string courses, cornices
KEEP_C = (0.86, 0.75, 0.59)      # the keep
TURRET = (0.90, 0.83, 0.67)      # turrets and corbels (paler ashlar)
GRANITE = (0.78, 0.77, 0.73)     # the Herrerian Patio de Armas
SLATE = (0.29, 0.32, 0.36)
SLATE_D = (0.24, 0.26, 0.30)
LEAD = (0.50, 0.50, 0.50)        # finials
DECK = (0.58, 0.55, 0.50)        # flat roofs and terraces
PAVING = (0.76, 0.72, 0.64)
ROCK = (0.63, 0.56, 0.45)
ROCK_D = (0.50, 0.45, 0.36)
EARTH = (0.56, 0.50, 0.38)
SCRUB = (0.40, 0.43, 0.28)
TIMBER = (0.40, 0.29, 0.18)
DARK = (0.10, 0.09, 0.09)

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes ──────────────────
D = json.loads(r"""{"OUT":[[-29.23,44.63],[-28.0,41.74],[-26.54,38.35],[-27.62,37.27],[-28.03,35.82],[-27.68,34.34],[-26.66,33.22],[-25.13,32.75],[-25.36,-9.88],[-15.38,-9.9],[-15.35,-16.36],[-15.26,-31.32],[-11.84,-42.64],[-12.52,-43.55],[-12.37,-44.68],[-11.42,-45.36],[-10.65,-52.63],[-11.36,-53.48],[-11.28,-54.62],[-10.43,-55.37],[-10.46,-57.86],[-22.14,-64.9],[-22.77,-65.28],[-23.17,-65.18],[-23.99,-65.68],[-24.21,-66.62],[-23.71,-67.44],[-22.78,-67.66],[-21.96,-67.15],[-21.83,-66.69],[-21.25,-66.31],[-9.39,-59.39],[-3.2,-66.26],[7.33,-73.66],[7.27,-74.62],[7.9,-75.34],[8.85,-75.41],[9.58,-74.78],[9.65,-73.81],[9.01,-73.09],[11.56,-58.69],[13.61,-58.94],[14.16,-55.04],[12.34,-54.7],[13.75,-42.14],[14.08,-37.31],[16.18,-37.17],[18.94,-22.5],[22.23,-2.77],[24.05,27.84],[24.98,35.8],[26.08,35.96],[27.0,37.01],[26.94,38.3],[25.88,39.28],[27.76,47.23],[29.37,47.29],[30.49,47.94],[31.16,48.83],[31.47,49.99],[31.31,51.2],[30.69,52.23],[29.91,52.86],[28.86,53.18],[27.35,52.99],[26.12,52.09],[25.48,50.7],[25.56,49.34],[12.44,48.73],[12.61,49.56],[12.4,50.12],[11.67,50.63],[10.89,50.59],[10.37,50.23],[10.06,49.54],[10.35,48.58],[8.99,48.52],[7.77,48.53],[6.98,48.48],[6.48,48.45],[5.58,48.49],[5.9,49.35],[5.52,50.21],[4.65,50.52],[3.85,50.18],[3.5,49.12],[3.89,48.41],[-10.75,47.83],[-10.66,48.76],[-11.42,49.62],[-12.49,49.63],[-13.27,48.68],[-13.0,47.56],[-26.94,47.16],[-27.11,48.65],[-28.0,49.88],[-29.37,50.52],[-30.88,50.41],[-32.14,49.58],[-32.84,48.23],[-32.81,46.72],[-32.04,45.41],[-30.73,44.65]],"C0":[[-22.05,41.8],[-22.07,36.37],[-13.68,36.35],[-13.68,37.5],[-13.66,40.53],[-13.67,41.83]],"C1":[[9.87,42.02],[17.89,42.0],[17.8,40.85],[12.8,40.86],[12.82,38.21],[9.81,38.22]],"C2":[[-12.85,22.35],[-13.28,2.57],[-1.01,2.34],[-0.58,22.12]],"C3":[[-4.95,-16.16],[-5.22,-30.03],[-3.08,-37.97],[3.01,-37.48],[3.48,-30.63],[4.14,-21.78],[4.54,-16.35]],"P0":[[-4.95,-16.16],[-5.22,-30.03],[-3.08,-37.97],[3.01,-37.48],[3.48,-30.63],[4.14,-21.78],[4.54,-16.35]],"P1":[[-12.85,22.35],[-13.28,2.57],[-1.01,2.34],[-0.58,22.12]],"P2":[[-3.2,-66.26],[7.33,-73.66],[8.06,-73.02],[9.01,-73.09],[11.56,-58.69],[13.61,-58.94],[14.16,-55.04],[12.34,-54.7],[13.75,-42.14],[10.67,-41.96],[9.91,-42.82],[10.71,-50.43],[11.56,-51.18],[11.63,-52.32],[10.88,-53.17],[9.74,-53.25],[8.9,-52.53],[5.08,-52.95],[4.73,-55.67],[3.48,-57.52],[1.56,-58.64],[-0.65,-58.81],[-2.71,-58.01],[-4.22,-56.4],[-4.82,-54.03],[-8.54,-54.43],[-9.29,-55.29],[-1.05,-64.1]],"P3":[[-23.99,-65.68],[-23.17,-65.18],[-22.77,-65.28],[-22.24,-65.4],[-21.73,-66.22],[-21.83,-66.69],[-21.96,-67.15],[-22.78,-67.66],[-23.71,-67.44],[-24.21,-66.62]],"P4":[[14.08,-37.31],[13.75,-42.14],[10.67,-41.96],[2.75,-41.23],[3.01,-37.48],[3.48,-30.63],[14.48,-31.36]],"P5":[[8.16,43.42],[9.19,42.98],[9.59,41.96],[9.15,40.95],[8.16,40.54],[7.13,40.95],[7.16,43.01]],"P6":[[8.15,37.44],[9.22,37.01],[9.63,35.99],[9.19,34.97],[8.13,34.56],[7.17,34.98],[7.18,37.03]],"P7":[[7.58,34.01],[7.16,32.93],[6.14,32.52],[5.13,32.94],[4.71,34.02],[5.13,34.98],[7.17,34.98]],"P8":[[1.85,34.01],[1.43,33.0],[0.41,32.59],[-0.61,33.01],[-1.02,34.01],[-0.6,35.05],[1.43,35.04]],"P9":[[-4.55,34.01],[-4.97,33.04],[-6.0,32.62],[-7.01,33.04],[-7.43,34.02],[-7.0,35.08],[-4.97,35.08]],"P10":[[-10.22,34.01],[-10.65,32.99],[-11.66,32.56],[-12.68,32.99],[-13.1,34.02],[-12.67,35.02],[-10.63,35.02]],"P11":[[-13.69,34.63],[-14.69,35.06],[-15.1,36.08],[-14.66,37.1],[-13.68,37.5],[-12.63,37.07],[-12.67,35.02]],"P12":[[-13.66,40.53],[-14.72,40.97],[-15.13,41.99],[-14.7,43.0],[-13.66,43.41],[-12.68,43.0],[-12.69,40.94]],"P13":[[4.71,44.0],[5.13,45.05],[6.15,45.48],[7.17,45.05],[7.58,44.0],[7.16,43.01],[5.13,43.01]],"P14":[[-0.96,44.0],[-0.54,44.98],[0.48,45.4],[1.49,44.98],[1.92,44.0],[1.49,42.94],[-0.55,42.94]],"P15":[[-7.35,44.0],[-6.94,45.0],[-5.92,45.41],[-4.9,45.0],[-4.48,44.0],[-4.91,42.96],[-6.94,42.95]],"P16":[[-13.09,44.0],[-12.67,45.04],[-11.65,45.46],[-10.64,45.05],[-10.22,44.0],[-10.64,43.01],[-12.68,43.0]],"P17":[[24.05,27.84],[8.09,28.74],[8.13,34.02],[8.13,34.56],[8.14,36.31],[8.15,37.44],[8.16,40.54],[8.16,42.06],[9.87,42.02],[9.81,38.22],[12.82,38.21],[12.8,40.86],[17.8,40.85],[17.67,38.23],[23.55,38.02],[23.78,36.61],[24.98,35.8]],"P18":[[14.61,35.41],[17.6,38.08],[21.59,37.86],[24.25,34.86],[24.01,30.87],[21.02,28.2],[17.03,28.42],[14.37,31.41]],"P19":[[-22.07,36.37],[-22.05,41.8],[-28.0,41.74],[-26.54,38.35],[-25.64,36.38],[-25.11,36.38]],"P20":[[-13.67,41.83],[-22.05,41.8],[-28.0,41.74],[-29.23,44.63],[-28.14,45.13],[-27.33,46.03],[-26.94,47.16],[-13.0,47.56],[-13.27,48.68],[-12.49,49.63],[-11.42,49.62],[-10.66,48.76],[-10.75,47.83],[3.89,48.41],[3.5,49.12],[3.85,50.18],[4.65,50.52],[5.52,50.21],[5.9,49.35],[5.58,48.49],[6.48,48.45],[6.98,48.48],[7.77,48.53],[8.99,48.52],[10.35,48.58],[10.06,49.54],[10.37,50.23],[10.89,50.59],[11.67,50.63],[12.4,50.12],[12.61,49.56],[12.44,48.73],[25.56,49.34],[26.38,47.98],[27.76,47.23],[25.88,39.28],[24.46,39.16],[23.55,38.02],[17.67,38.23],[17.8,40.85],[17.89,42.0],[9.87,42.02],[8.16,42.06],[8.16,43.42],[8.17,44.0],[7.58,44.0],[4.71,44.0],[1.92,44.0],[-0.96,44.0],[-4.48,44.0],[-7.35,44.0],[-10.22,44.0],[-13.09,44.0],[-13.66,44.0],[-13.66,43.41]],"P21":[[-13.66,44.0],[-13.09,44.0],[-10.22,44.0],[-7.35,44.0],[-4.48,44.0],[-0.96,44.0],[1.92,44.0],[4.71,44.0],[7.58,44.0],[8.17,44.0],[8.16,43.42],[8.16,42.06],[8.16,40.54],[8.15,37.44],[8.14,36.31],[8.13,34.56],[8.13,34.02],[7.58,34.01],[4.71,34.02],[1.85,34.01],[-1.02,34.01],[-4.55,34.01],[-7.43,34.02],[-10.22,34.01],[-13.1,34.02],[-13.69,34.01],[-13.69,34.63],[-13.68,36.35],[-13.68,37.5],[-13.66,40.53],[-13.67,41.83],[-13.66,43.41]],"P22":[[25.88,39.28],[26.94,38.3],[27.0,37.01],[26.08,35.96],[24.98,35.8],[23.78,36.61],[23.55,38.02],[24.46,39.16]],"P23":[[29.37,47.29],[27.76,47.23],[26.38,47.98],[25.56,49.34],[25.48,50.7],[26.12,52.09],[27.35,52.99],[28.86,53.18],[29.91,52.86],[30.69,52.23],[31.31,51.2],[31.47,49.99],[31.16,48.83],[30.49,47.94]],"P24":[[8.06,-73.02],[9.01,-73.09],[9.65,-73.81],[9.58,-74.78],[8.85,-75.41],[7.9,-75.34],[7.27,-74.62],[7.33,-73.66]],"P25":[[-22.78,33.76],[-23.89,32.97],[-25.13,32.75],[-26.66,33.22],[-27.68,34.34],[-28.03,35.82],[-27.62,37.27],[-26.54,38.35],[-25.18,38.76],[-23.77,38.49],[-22.64,37.61],[-22.07,36.37],[-22.13,34.95]],"P26":[[-29.23,44.63],[-30.73,44.65],[-32.04,45.41],[-32.81,46.72],[-32.84,48.23],[-32.14,49.58],[-30.88,50.41],[-29.37,50.52],[-28.0,49.88],[-27.11,48.65],[-26.94,47.16],[-27.33,46.03],[-28.14,45.13]],"P27":[[-13.28,2.57],[-12.85,22.35],[-0.58,22.12],[8.06,22.47],[8.09,28.74],[8.14,36.31],[-13.68,36.35],[-22.07,36.37],[-25.11,36.38],[-25.13,32.75],[-25.36,-9.88],[-15.38,-9.9],[-4.95,-9.92],[-1.58,-9.92],[-1.61,-1.42],[-1.01,2.34]],"P28":[[22.23,-2.77],[-1.61,-1.42],[-1.01,2.34],[-0.58,22.12],[0.21,29.18],[8.09,28.74],[24.05,27.84]],"P29":[[-11.84,-42.64],[-15.26,-31.32],[-15.35,-16.36],[-15.38,-9.9],[-4.95,-9.92],[-4.95,-16.16],[-5.22,-30.03],[-3.08,-37.97],[-1.71,-43.04],[-11.4,-44.08],[-11.64,-43.28]],"P30":[[18.94,-22.5],[4.14,-21.78],[4.54,-16.35],[-4.95,-16.16],[-15.35,-16.36],[-15.38,-9.9],[-15.26,-0.92],[-1.61,-1.42],[22.23,-2.77]],"P31":[[18.94,-22.5],[4.14,-21.78],[3.48,-30.63],[3.01,-37.48],[4.21,-37.31],[14.08,-37.31],[16.18,-37.17]],"P32":[[-9.46,-52.55],[-8.61,-53.3],[-8.54,-54.43],[-9.29,-55.29],[-10.43,-55.37],[-11.28,-54.62],[-11.36,-53.48],[-10.65,-52.63]],"P33":[[-10.71,-42.49],[-9.81,-43.08],[-9.65,-44.31],[-10.35,-45.22],[-11.42,-45.36],[-12.37,-44.68],[-12.52,-43.55],[-11.84,-42.64]],"P34":[[9.75,-40.07],[10.61,-40.82],[10.67,-41.96],[9.91,-42.82],[8.78,-42.89],[7.93,-42.14],[7.86,-40.99],[8.62,-40.15]],"P35":[[10.71,-50.43],[11.56,-51.18],[11.63,-52.32],[10.88,-53.17],[9.74,-53.25],[8.9,-52.53],[8.82,-51.36],[9.57,-50.5]],"P36":[[5.08,-52.95],[8.9,-52.53],[10.91,-52.31],[10.71,-50.43],[9.91,-42.82],[9.7,-40.79],[7.86,-40.99],[4.63,-41.34],[4.21,-37.31],[3.01,-37.48],[-3.08,-37.97],[-6.67,-38.49],[-6.23,-42.69],[-9.81,-43.08],[-11.64,-43.28],[-11.42,-45.36],[-10.65,-52.63],[-10.44,-54.64],[-8.54,-54.43],[-4.82,-54.03]],"P37":[[-4.82,-54.03],[-5.01,-51.3],[4.75,-50.23],[5.08,-52.95],[4.73,-55.67],[3.48,-57.52],[1.56,-58.64],[-0.65,-58.81],[-2.71,-58.01],[-4.22,-56.4]]}""")
# IGN MDT05 (CC BY 4.0), metres above y = 0 (977 m) on a 5 m grid in the model axes: rows z0.., columns x0..
DEM = json.loads(r"""{"x0":-75.0,"z0":-110.0,"step":5,"h":[[-45.5,-48.7,-53.1,-57.0,-59.4,-61.2,-61.5,-59.8,-57.5,-53.7,-48.9,-45.5,-43.3,-42.5,-42.2,-41.6,-41.6,-43.4,-49.4,-60.1,-65.0,-66.2,-66.9,-67.0,-66.8,-66.1,-66.0,-66.0,-66.0,-66.0,-65.6],[-47.0,-50.8,-55.7,-59.4,-60.0,-61.0,-60.2,-57.6,-53.7,-49.4,-46.3,-43.6,-42.1,-40.9,-39.6,-39.5,-41.0,-44.6,-50.5,-58.3,-64.1,-65.8,-66.8,-67.0,-66.6,-66.0,-66.0,-66.0,-66.0,-66.0,-65.5],[-48.2,-52.7,-58.3,-60.3,-60.8,-60.6,-58.3,-54.0,-49.7,-45.4,-43.7,-41.9,-40.5,-39.0,-37.9,-38.5,-41.4,-45.7,-51.2,-57.2,-62.0,-64.5,-65.8,-66.8,-66.9,-66.1,-66.0,-66.0,-66.0,-66.0,-65.7],[-50.1,-55.0,-59.9,-60.9,-61.0,-59.7,-55.7,-50.5,-46.8,-43.6,-42.2,-40.6,-38.7,-37.1,-36.5,-38.4,-42.5,-46.8,-51.4,-56.1,-60.7,-62.9,-65.0,-65.8,-66.3,-66.5,-66.4,-66.0,-66.0,-65.9,-65.4],[-51.4,-55.6,-60.4,-61.0,-60.9,-58.4,-53.1,-49.5,-45.7,-43.1,-41.2,-39.3,-37.5,-36.1,-37.1,-39.4,-43.1,-46.7,-51.2,-55.6,-60.1,-62.8,-63.6,-64.4,-64.6,-65.9,-66.3,-66.0,-66.0,-65.7,-65.1],[-51.2,-56.1,-60.7,-61.6,-60.8,-57.4,-51.5,-47.9,-44.6,-42.5,-40.3,-37.5,-36.7,-36.8,-38.1,-40.2,-43.2,-46.5,-50.7,-55.3,-59.1,-62.7,-63.0,-63.2,-63.5,-64.5,-65.0,-65.4,-66.0,-66.0,-65.2],[-51.5,-55.5,-60.6,-61.4,-60.0,-55.0,-49.4,-45.9,-43.5,-41.6,-38.6,-36.5,-36.3,-37.2,-38.6,-40.8,-43.3,-45.6,-49.2,-53.4,-57.1,-60.6,-62.9,-63.0,-63.0,-63.9,-64.0,-65.0,-65.9,-66.0,-65.7],[-54.0,-57.5,-59.9,-61.2,-58.4,-52.0,-47.1,-44.4,-42.0,-39.5,-37.5,-36.0,-36.1,-37.5,-38.9,-41.0,-43.0,-44.9,-47.1,-50.4,-54.2,-58.0,-61.4,-61.4,-61.8,-62.5,-63.2,-64.3,-65.8,-66.5,-66.1],[-59.3,-59.8,-59.9,-59.9,-54.9,-48.9,-45.8,-43.1,-40.0,-37.1,-36.2,-35.6,-35.6,-37.0,-38.6,-40.4,-42.1,-43.5,-44.7,-47.3,-50.7,-53.5,-56.4,-58.0,-59.2,-60.7,-61.8,-63.7,-65.4,-66.2,-66.1],[-60.5,-61.0,-60.1,-58.1,-52.6,-47.5,-44.6,-41.9,-38.7,-36.2,-35.2,-35.0,-35.1,-36.0,-37.7,-39.4,-41.1,-41.9,-42.4,-44.1,-46.0,-47.9,-51.6,-54.1,-56.0,-58.5,-60.9,-63.4,-65.0,-65.9,-66.0],[-60.1,-60.0,-60.0,-56.0,-50.7,-46.7,-43.8,-41.0,-37.8,-35.8,-35.0,-35.0,-35.0,-35.5,-36.7,-38.3,-39.4,-39.9,-40.1,-41.1,-42.5,-44.2,-47.6,-51.2,-53.5,-56.6,-59.3,-62.5,-64.1,-65.2,-65.5],[-59.1,-60.0,-59.0,-54.7,-49.8,-45.9,-42.6,-39.5,-37.0,-35.6,-35.0,-35.0,-35.0,-35.0,-35.9,-36.6,-37.3,-37.8,-38.4,-39.1,-39.8,-42.0,-45.7,-49.2,-51.8,-54.9,-58.3,-61.1,-62.6,-63.9,-64.4],[-58.7,-60.0,-59.2,-53.6,-48.8,-45.2,-42.2,-39.2,-36.5,-35.1,-34.6,-34.8,-34.8,-34.8,-34.8,-34.8,-35.3,-35.2,-35.9,-36.7,-38.2,-40.8,-44.4,-47.8,-51.3,-54.5,-57.7,-60.2,-61.5,-63.0,-64.1],[-59.3,-59.9,-58.0,-52.8,-47.8,-44.4,-41.7,-38.9,-36.1,-34.4,-33.9,-34.0,-33.8,-33.6,-33.4,-33.0,-33.3,-33.7,-33.9,-34.9,-37.1,-39.6,-43.5,-47.2,-50.8,-54.0,-57.3,-59.8,-61.3,-63.2,-64.7],[-60.0,-59.3,-56.5,-51.7,-47.2,-44.0,-41.0,-38.0,-35.0,-33.4,-32.9,-33.1,-32.9,-32.4,-31.9,-31.7,-31.9,-31.8,-32.1,-33.4,-35.7,-38.9,-42.9,-46.7,-50.7,-54.4,-57.5,-59.9,-61.5,-62.9,-64.0],[-60.0,-58.8,-55.2,-50.5,-46.1,-43.9,-41.1,-38.1,-35.0,-33.0,-32.2,-32.1,-32.0,-31.5,-31.2,-30.6,-30.7,-30.7,-31.3,-32.1,-34.2,-37.3,-41.8,-46.6,-51.1,-54.9,-57.5,-59.7,-61.6,-62.5,-63.1],[-59.9,-58.9,-54.6,-49.6,-45.9,-43.6,-40.8,-37.6,-34.5,-32.7,-32.0,-31.6,-31.2,-31.0,-30.9,-30.5,-30.0,-30.0,-30.1,-30.5,-32.6,-35.9,-39.7,-44.5,-50.4,-54.5,-57.2,-59.6,-61.3,-62.4,-62.9],[-59.4,-58.2,-53.3,-48.9,-45.9,-43.1,-40.0,-37.0,-34.1,-32.2,-31.3,-30.9,-30.9,-30.8,-30.9,-30.2,-30.0,-29.9,-29.9,-29.9,-31.2,-34.6,-37.9,-41.9,-48.2,-52.8,-56.0,-58.9,-60.7,-61.8,-62.7],[-58.9,-58.5,-52.6,-48.4,-45.4,-42.1,-39.0,-36.3,-33.5,-31.0,-30.3,-29.8,-30.0,-29.9,-29.8,-29.8,-29.4,-29.0,-29.2,-28.9,-30.2,-32.9,-36.7,-40.5,-45.6,-51.2,-54.3,-56.9,-59.0,-60.5,-61.6],[-58.6,-56.8,-52.1,-47.6,-44.2,-40.3,-38.1,-35.3,-32.3,-29.7,-28.6,-28.3,-28.6,-28.9,-29.0,-29.0,-28.5,-28.0,-27.8,-27.7,-28.8,-31.1,-35.1,-38.4,-43.9,-49.4,-52.0,-54.4,-56.6,-58.7,-60.4],[-58.5,-55.3,-51.2,-47.0,-43.0,-39.0,-36.5,-34.0,-31.1,-28.5,-27.1,-27.2,-27.5,-27.7,-28.0,-28.1,-27.7,-27.2,-26.7,-26.3,-27.2,-29.8,-33.3,-37.2,-42.1,-46.5,-49.1,-51.8,-54.4,-56.7,-58.8],[-58.5,-54.5,-50.0,-45.6,-41.9,-38.5,-35.8,-33.1,-30.3,-28.0,-27.1,-26.9,-26.8,-26.9,-26.8,-27.0,-26.8,-26.3,-25.8,-25.5,-26.1,-28.0,-32.1,-35.6,-39.7,-43.5,-46.5,-49.4,-52.2,-54.9,-57.3],[-56.9,-53.3,-48.7,-44.4,-40.7,-37.6,-35.0,-32.3,-29.5,-27.5,-26.7,-26.3,-25.9,-26.0,-25.9,-25.8,-25.8,-25.5,-25.0,-24.5,-24.7,-26.7,-30.7,-34.7,-38.1,-41.2,-44.4,-47.2,-50.2,-53.1,-55.7],[-54.9,-51.0,-46.6,-42.9,-39.1,-36.6,-34.3,-31.2,-28.0,-26.2,-25.1,-25.2,-25.1,-24.8,-24.9,-24.9,-25.0,-24.6,-24.1,-24.0,-24.3,-25.6,-29.1,-33.5,-36.5,-39.7,-42.8,-45.8,-48.8,-51.6,-54.2],[-52.7,-49.0,-44.1,-41.0,-37.8,-35.5,-33.1,-30.1,-26.6,-24.6,-24.2,-24.5,-24.7,-24.3,-24.1,-24.1,-24.1,-24.1,-23.9,-23.9,-23.9,-25.1,-28.1,-31.6,-34.9,-38.1,-41.3,-44.6,-47.5,-50.1,-52.8],[-50.5,-46.2,-42.0,-38.9,-36.0,-33.6,-31.2,-28.6,-24.8,-23.3,-23.4,-23.8,-24.0,-23.8,-23.4,-23.1,-23.6,-23.7,-23.4,-23.3,-23.5,-24.2,-26.5,-30.0,-33.4,-36.7,-39.7,-42.7,-45.8,-48.6,-51.2],[-47.8,-43.3,-40.0,-37.4,-34.6,-32.3,-29.5,-26.6,-23.8,-22.4,-22.8,-23.0,-23.3,-23.1,-23.0,-23.0,-23.1,-23.0,-22.5,-22.5,-22.3,-23.0,-25.2,-28.6,-31.9,-34.9,-38.2,-40.9,-43.8,-46.6,-49.2],[-45.3,-41.0,-38.5,-36.0,-33.6,-30.6,-27.9,-25.5,-23.2,-22.1,-22.1,-22.3,-22.6,-22.8,-22.9,-23.0,-23.0,-22.5,-21.7,-21.3,-21.3,-22.3,-24.4,-27.3,-30.2,-33.5,-36.7,-39.5,-42.2,-44.9,-47.4],[-42.4,-39.4,-37.1,-34.6,-32.5,-29.5,-26.6,-24.3,-22.2,-21.2,-21.2,-21.7,-21.9,-22.1,-22.2,-22.4,-22.6,-22.0,-21.0,-20.8,-21.1,-22.6,-24.5,-26.3,-28.6,-31.6,-35.0,-37.9,-41.1,-43.9,-46.4],[-40.0,-37.5,-35.4,-33.2,-30.8,-28.6,-25.7,-22.5,-20.4,-20.4,-20.8,-21.1,-21.2,-21.2,-21.1,-21.7,-21.7,-21.0,-20.0,-20.2,-21.0,-22.1,-23.7,-25.3,-27.1,-29.8,-33.2,-36.4,-39.4,-42.5,-45.4],[-38.0,-35.8,-34.0,-32.2,-30.2,-27.4,-24.1,-21.1,-19.3,-19.6,-20.8,-20.5,-20.0,-20.1,-20.2,-20.5,-20.4,-19.9,-18.5,-18.4,-19.9,-21.5,-23.1,-24.5,-26.1,-28.5,-32.0,-35.1,-38.1,-41.1,-44.1],[-36.0,-34.3,-32.8,-31.3,-29.1,-25.5,-21.9,-19.1,-17.9,-19.1,-20.0,-19.9,-19.2,-18.6,-18.4,-19.5,-20.0,-18.7,-16.9,-16.5,-18.5,-21.1,-22.8,-23.7,-25.2,-27.6,-31.1,-34.3,-37.1,-39.7,-42.4],[-35.1,-33.0,-31.6,-30.0,-27.0,-23.0,-19.6,-17.0,-15.8,-17.5,-19.6,-20.1,-19.0,-18.1,-18.5,-19.5,-19.4,-17.9,-16.4,-16.0,-19.2,-21.4,-22.4,-23.0,-24.4,-26.9,-30.5,-33.9,-36.0,-38.4,-40.9],[-34.2,-32.1,-30.4,-28.2,-25.2,-21.0,-17.9,-14.9,-11.9,-14.5,-18.7,-20.5,-20.7,-20.6,-20.5,-19.3,-15.5,-14.7,-16.9,-19.4,-20.6,-21.3,-21.8,-21.9,-23.1,-25.8,-28.9,-32.0,-34.8,-37.3,-39.6],[-32.5,-30.9,-30.0,-28.7,-23.7,-19.0,-15.8,-12.6,-10.5,-12.7,-14.8,-16.4,-17.7,-18.5,-19.5,-17.3,-9.9,-7.0,-15.9,-19.6,-19.5,-19.6,-19.6,-19.9,-21.5,-23.7,-26.4,-29.7,-32.8,-35.6,-37.8],[-30.9,-30.2,-28.5,-25.2,-20.5,-16.1,-13.0,-10.2,-8.2,-8.8,-9.1,-9.7,-10.6,-11.7,-12.2,-9.7,-4.5,-5.3,-12.2,-14.1,-13.7,-14.2,-15.5,-16.6,-18.9,-21.4,-24.2,-27.6,-30.5,-33.1,-35.9],[-29.8,-28.7,-25.9,-21.8,-17.0,-13.5,-9.5,-4.9,-4.5,-5.8,-6.0,-5.6,-5.5,-4.7,-4.4,-3.0,-1.4,-2.5,-5.6,-5.4,-4.3,-6.8,-10.3,-13.5,-16.4,-19.1,-22.0,-25.0,-28.0,-30.8,-33.9],[-27.9,-26.2,-22.5,-18.0,-13.4,-8.2,-3.8,-0.9,-0.8,-3.2,-4.3,-2.8,-1.9,-1.1,-0.7,-0.3,-0.1,-0.2,-0.7,-0.8,-0.8,-1.9,-5.7,-10.9,-14.6,-17.0,-19.8,-22.8,-25.9,-28.9,-31.9],[-25.6,-22.0,-18.1,-14.1,-9.5,-4.1,-1.2,-0.1,-0.0,-0.8,-1.2,-0.7,-0.2,0.0,0.0,0.2,0.2,-0.0,-0.0,-0.0,0.0,0.0,-3.0,-7.9,-11.8,-15.1,-18.2,-21.0,-24.1,-27.1,-29.8],[-20.2,-16.3,-13.3,-10.1,-6.3,-2.3,-0.3,-0.0,0.0,0.0,-0.1,0.1,0.4,0.2,0.1,0.5,0.1,0.0,0.0,0.0,0.0,0.1,-1.5,-4.8,-8.5,-12.4,-15.9,-19.3,-22.3,-25.2,-28.0],[-14.3,-11.2,-9.1,-6.5,-3.6,-0.8,-0.1,0.1,0.3,0.2,0.0,0.2,0.9,0.5,0.6,0.6,0.2,0.1,0.5,0.5,0.6,0.9,0.0,-1.8,-4.0,-7.3,-13.4,-17.4,-20.3,-23.0,-25.6],[-11.8,-8.7,-6.3,-3.7,-1.4,-0.3,0.0,0.2,0.8,0.5,0.6,0.9,0.8,0.5,0.7,0.9,0.7,0.9,1.0,0.9,1.0,1.0,0.8,0.2,-0.4,-4.4,-10.1,-14.6,-18.1,-20.7,-23.4]]}""")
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


def R(k):
    return [tuple(p) for p in D[k]]


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    if len(P) > 1 and math.dist(P[0], P[-1]) < 1e-6:
        P = P[:-1]
    return P if ring_area(P) > 0 else P[::-1]


def inside(x, z, P):
    ins = False
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def fit_circle(P):
    P = np.asarray(P, float)
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(c[0]), float(c[1]), float(math.sqrt(c[2] + c[0] ** 2 + c[1] ** 2))


def circ(cx, cz, r, n=24):
    return [(cx + r * math.cos(2 * math.pi * k / n), cz + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


def flip_out(m, ctr):
    """Make every face look away from the point ctr (x, z)."""
    tri = m.v[m.f]
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    mid = tri.mean(1)
    bad = (nn[:, 0] * (mid[:, 0] - ctr[0]) + nn[:, 2] * (mid[:, 2] - ctr[1])) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def sphere(r, c, seg=10, rings=5):
    prof = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    return lathe(prof, c, seg)


# ── Pieces on a wall: local (u along the wall, y up, w outwards) ────────────
class Face:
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

    def pyramid(self, u0, u1, y, w0, w1, h, c):
        P = [self.P(u0, y, w0), self.P(u1, y, w0), self.P(u1, y, w1), self.P(u0, y, w1)]
        top = self.P((u0 + u1) / 2, y + h, (w0 + w1) / 2)
        return flip_up(Mesh(P + [top], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], c))


def edges(P):
    P = ccw(P)
    for i in range(len(P)):
        a, b = np.array(P[i], float), np.array(P[(i + 1) % len(P)], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-3:
            continue
        t = (b - a) / L
        yield a, b, L, t, np.array([t[1], -t[0]])          # outward normal (ccw ring)


def arch_pts(u, y0, ys, half, seg=6):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)[1:-1]]
    return pts


# ── Plan ─────────────────────────────────────────────────────────────────────
OUT = ccw(R("OUT"))
PATIO_ARMAS = ccw(R("C2"))
PATIO_RELOJ = ccw(R("C3"))
WELL_W, WELL_E = ccw(R("C0")), ccw(R("C1"))
# the palace ranges (OSM parts 27–31 and 4), closed into one mass round the two patios
MAIN = ccw([(-25.11, 36.38), (-25.13, 32.75), (-25.36, -9.88), (-15.38, -9.9), (-15.35, -16.36), (-15.26, -31.32),
            (-11.84, -42.64), (-11.4, -44.08), (-1.71, -43.04), (2.75, -41.23), (10.67, -41.96), (13.75, -42.14),
            (14.08, -37.31), (16.18, -37.17), (18.94, -22.5), (22.23, -2.77), (24.05, 27.84), (8.09, 28.74),
            (8.14, 36.31), (-13.68, 36.35), (-22.07, 36.37)])
FRONT_E = ccw(R("P17"))
FRONT_W = ccw(R("P19"))
BARBICAN = ccw(R("P20"))
PAVILION = ccw(R("P36"))
PROW = ccw(R("P2"))
KEEP = (-13.68, 8.16, 34.01, 44.0)          # x0, x1, z0, z1 of the Torre de Juan II (OSM part way 1176897232)
TURRETS = [fit_circle(R("P%d" % k)) for k in range(5, 17)]

FOUND = -9.5          # the walls go down into the rock of the spur
EAVE = 14.0           # palace ranges
PAV_EAVE = 18.0       # northern pavilion
BARB_TOP = 6.0        # barbican walk
PROW_Y = 0.5          # the prow terrace

OCC = []              # outlines that hide a window: (polygon, y0, y1)


def hidden(x, z, y):
    return any(y0 <= y <= y1 and inside(x, z, P) for P, y0, y1 in OCC)


def windows(P, rows, spacing, c=DARK, w=1.1, h=1.9, only=None, arch=False, min_len=5.0):
    out = []
    for a, b, L, t, n in edges(P):
        if L < min_len or (only and not only(a, b, n)):
            continue
        f = Face(a, t, n)
        k = max(1, int((L - 2.5) // spacing))
        for y in rows:
            for j in range(k):
                u = L / 2 + (j - (k - 1) / 2) * spacing
                p = a + t * u + n * 1.2
                if hidden(p[0], p[1], y + h / 2):
                    continue
                if arch:
                    out.append(f.poly(arch_pts(u, y, y + h - w / 2, w / 2, 5), c, 0.05))
                else:
                    out.append(f.poly([(u - w / 2, y), (u + w / 2, y), (u + w / 2, y + h), (u - w / 2, y + h)], c, 0.05))
    return out


def cornice(P, y, h=0.45, d=0.3, c=RENDER_L):
    O = offset(P, d)
    return merge([walls(O, y, y + h, c), cap(O, y + h, c, holes=[P]), cap(O, y, c, holes=[P], up=False)])


# ── Roofs ────────────────────────────────────────────────────────────────────
def quad_roof(A, B, C, Dd, eave, pitch=44.0, hip=(True, True), c=SLATE, dormer_step=4.6, dormers=True):
    """A slate roof on the quad A-B-C-D (A-B and D-C the long eaves): ridge along the middle, hipped or gabled ends,
    dormers on the long slopes."""
    A, B, C, Dd = (np.asarray(p, float) for p in (A, B, C, Dd))
    M1, M2 = (A + Dd) / 2, (B + C) / 2
    L = float(np.linalg.norm(M2 - M1))
    hw = (float(np.linalg.norm(Dd - A)) + float(np.linalg.norm(C - B))) / 4
    tg = math.tan(math.radians(pitch))
    rh = hw * tg
    e = (M2 - M1) / L
    r1 = M1 + e * (min(hw, L / 2 - 0.3) if hip[0] else 0.0)
    r2 = M2 - e * (min(hw, L / 2 - 0.3) if hip[1] else 0.0)
    V = [(A[0], eave, A[1]), (B[0], eave, B[1]), (C[0], eave, C[1]), (Dd[0], eave, Dd[1]),
         (r1[0], eave + rh, r1[1]), (r2[0], eave + rh, r2[1])]
    F = [(0, 1, 5), (0, 5, 4), (2, 3, 4), (2, 4, 5), (3, 0, 4), (1, 2, 5)]
    out = [flip_up(Mesh(V, F, c))]
    for gable, (p, q, r) in ((not hip[0], (A, Dd, r1)), (not hip[1], (B, C, r2))):
        if gable:
            G = [(p[0], eave, p[1]), (q[0], eave, q[1]), (r[0], eave + rh, r[1])]
            out.append(Mesh(G, [(0, 1, 2), (0, 2, 1)], RENDER))
    out.append(eave_line([A, B, C, Dd], eave))
    if dormers:
        for P0, P1, Q in ((A, B, M1), (C, Dd, M2)):
            Ls = float(np.linalg.norm(P1 - P0))
            t = (P1 - P0) / Ls
            n = np.array([t[1], -t[0]])
            mid = (P0 + P1) / 2
            if np.dot(n, (A + B + C + Dd) / 4 - mid) > 0:
                n = -n                                         # n: outwards from the roof
            k = int((Ls - 2 * hw * 0.6) // dormer_step)
            for j in range(k):
                u = Ls / 2 + (j - (k - 1) / 2) * dormer_step
                out += dormer(P0 + t * u, t, n, eave, tg, c)
    return out


def eave_line(Q, y, c=RENDER_L):
    out = []
    for i in range(4):
        a, b = np.asarray(Q[i], float), np.asarray(Q[(i + 1) % 4], float)
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        f = Face(a, t, n)
        out.append(f.slab(-0.2, L + 0.2, y - 0.45, y, -0.4, 0.35, c))
    return merge(out)


def dormer(p, t, n, eave, tg, c, w=1.25, h=1.5, back=2.2, inset=1.6):
    """A slate dormer standing on the slope inset metres in from the eave at p (t along the eave, n outwards)."""
    f = Face(p - n * inset, t, n)
    y0 = eave + inset * tg - 0.3
    out = [f.slab(-w / 2, w / 2, y0, y0 + h, -back, 0.0, SLATE_D),
           f.poly([(-w * 0.32, y0 + 0.3), (w * 0.32, y0 + 0.3), (w * 0.32, y0 + h - 0.15), (-w * 0.32, y0 + h - 0.15)],
                  (0.25, 0.30, 0.26), 0.03)]
    # its little gabled roof
    V = [f.P(-w / 2 - 0.12, y0 + h, 0.15), f.P(w / 2 + 0.12, y0 + h, 0.15), f.P(0, y0 + h + 0.75, 0.15),
         f.P(-w / 2 - 0.12, y0 + h, -back), f.P(w / 2 + 0.12, y0 + h, -back), f.P(0, y0 + h + 0.75, -back)]
    out.append(flip_up(Mesh(V, [(0, 2, 5), (0, 5, 3), (1, 4, 5), (1, 5, 2)], c)))
    out.append(Mesh(V[:3], [(0, 1, 2), (0, 2, 1)], SLATE_D))
    return out


def hip_rect(cx, cz, w, d, eave, pitch, c=SLATE, dormers=True):
    """A hipped roof on an axis-aligned rectangle (w along x, d along z)."""
    if w >= d:
        A, B, C, Dd = (cx - w / 2, cz - d / 2), (cx + w / 2, cz - d / 2), (cx + w / 2, cz + d / 2), (cx - w / 2, cz + d / 2)
    else:
        A, B, C, Dd = (cx - w / 2, cz - d / 2), (cx - w / 2, cz + d / 2), (cx + w / 2, cz + d / 2), (cx + w / 2, cz - d / 2)
    return quad_roof(A, B, C, Dd, eave, pitch, c=c, dormers=dormers)


def spire(cx, cz, r, y, h, c=SLATE, seg=20, flare=0.45, finial=True):
    """A slate chapitel: a cone with a flared, bell-like foot and a finial with a ball and a cross."""
    prof = [(r + flare, 0.0), (r * 0.80, h * 0.14), (r * 0.52, h * 0.42), (r * 0.24, h * 0.75), (0.0, h)]
    out = [lathe(prof, c, seg).T(cx, y, cz), cyl(r + flare, 0.0, 0.01, c, seg).T(cx, y - 0.01, cz)]
    out[-1].f = out[-1].f[:, ::-1]
    if finial:
        fh = max(1.4, h * 0.16)
        out += [cyl(0.07, 0.05, fh, LEAD, 6).T(cx, y + h - 0.2, cz),
                sphere(0.22, LEAD, 8, 4).T(cx, y + h + fh * 0.35, cz),
                box(0.06, 0.06, 0.7, LEAD).T(cx, y + h + fh * 0.78, cz)]
    return out


def round_tower(cx, cz, r, y0, y1, cone_h, c=RENDER, corbel=True, seg=24, rows=(), nwin=3, a0=0.3):
    OCC.append((circ(cx, cz, r + 0.3, 12), y0, y1 + cone_h * 0.5))
    out = [cyl(r, r, y1 - y0, c, seg, caps=False).T(cx, y0, cz)]
    if corbel:
        out += [cyl(r, r + 0.35, 0.7, RENDER_L, seg, caps=False).T(cx, y1 - 1.6, cz),
                cyl(r + 0.35, r + 0.35, 0.9, RENDER_L, seg, caps=False).T(cx, y1 - 0.9, cz)]
        rr = r + 0.35
    else:
        out.append(cyl(r + 0.15, r + 0.15, 0.35, RENDER_L, seg, caps=False).T(cx, y1 - 0.35, cz))
        rr = r + 0.15
    out.append(cap(circ(cx, cz, rr, seg), y1, SLATE_D))
    for y in rows:
        for k in range(nwin):
            th = a0 + 2 * math.pi * k / nwin
            nn = np.array([math.cos(th), math.sin(th)])
            p = np.array([cx, cz]) + nn * (r + 1.0)
            if hidden(p[0], p[1], y + 0.8) or inside(p[0], p[1], MAIN):
                continue
            f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
            out.append(f.poly([(-0.45, y), (0.45, y), (0.45, y + 1.6), (-0.45, y + 1.6)], DARK, 0.06))
    out += spire(cx, cz, r, y1, cone_h, seg=seg)
    return out


# ── The palace ranges ────────────────────────────────────────────────────────
def palace():
    out = [extrude(MAIN, FOUND, EAVE, RENDER, holes=[PATIO_ARMAS, PATIO_RELOJ], top_c=SLATE_D)]
    # the Herrerian Patio de Armas: granite walls, two floors of arcades, paving, the fountain
    out.append(walls(PATIO_ARMAS, 0.0, EAVE, GRANITE, hole=True))
    out.append(cap(PATIO_ARMAS, 0.02, PAVING))
    for a, b, L, t, n in edges(PATIO_ARMAS):
        f = Face(a, -t, -n)                     # facing into the patio
        k = max(3, int(round(L / 3.3)))
        for j in range(k):
            u = -(j + 0.5) * L / k
            hw = L / k * 0.36
            out.append(f.poly(arch_pts(u, 0.02, 3.9, hw, 6), DARK, 0.05))
            out.append(f.poly([(u - hw, 6.6), (u + hw, 6.6), (u + hw, 10.2), (u - hw, 10.2)], (0.20, 0.19, 0.18), 0.05))
        out.append(f.slab(-L, 0, 5.4, 5.9, -0.05, 0.25, RENDER_L))
        out.append(f.slab(-L, 0, 6.0, 6.7, -0.05, 0.12, GRANITE))
    cx, cz = np.mean(np.array(PATIO_ARMAS), 0)
    out += [cyl(1.6, 1.6, 0.6, GRANITE, 20).T(cx, 0.0, cz), cyl(0.3, 0.12, 1.8, RENDER_L, 8).T(cx, 0.6, cz)]
    # the Patio del Reloj
    out.append(cap(PATIO_RELOJ, 0.02, PAVING))
    out += windows(PATIO_RELOJ, [1.0, 5.8, 10.0], 3.6, w=1.0, h=1.8, min_len=4.0)
    # cornice of the outer fronts and rows of windows down the rock
    out.append(cornice(MAIN, EAVE - 0.6))
    return out


def roofs():
    out = []
    # west of the Patio de Armas
    out += quad_roof((-25.36, -9.88), (-25.13, 36.37), (-12.9, 36.36), (-13.3, -9.9), EAVE, 44)
    # between the Patio de Armas and the keep
    out += quad_roof((-13.3, 22.3), (8.1, 22.5), (8.12, 34.0), (-13.3, 34.0), EAVE, 44, hip=(False, True))
    # east of the Patio de Armas: the wide range (roof:levels 3 in OSM)
    out += quad_roof((-1.0, 2.4), (0.0, 28.3), (24.0, 27.84), (22.54, 2.4), EAVE, 36)
    # the cross range between the two patios
    out += quad_roof((-15.4, 2.4), (22.54, 2.4), (19.96, -16.4), (-15.4, -16.4), EAVE, 42)
    # west and east of the Patio del Reloj, and its north side
    out += quad_roof((-15.35, -16.36), (-11.6, -43.2), (-1.71, -43.0), (-4.95, -16.2), EAVE, 44)
    out += quad_roof((4.5, -16.4), (3.0, -37.4), (14.1, -37.3), (19.96, -16.4), EAVE, 44)
    out += quad_roof((4.2, -37.3), (14.08, -37.31), (13.75, -42.14), (4.6, -41.3), EAVE, 44, dormers=False)
    return out


def front_blocks():
    out = []
    # east of the keep (OSM part 17) round its light well, and its big round tower (part 18)
    out.append(extrude(FRONT_E, FOUND, EAVE, RENDER, holes=[WELL_E], top_c=SLATE_D))
    out.append(walls(WELL_E, 0.0, EAVE, RENDER_L, hole=True))
    out.append(cap(WELL_E, BARB_TOP, PAVING))
    out.append(cornice(FRONT_E, EAVE - 0.6))
    out += quad_roof((8.1, 28.74), (24.05, 27.84), (25.5, 38.2), (8.16, 38.2), EAVE, 44, hip=(True, True))
    OCC.append((FRONT_E, FOUND, EAVE + 4))
    # west of the keep (part 19) and the light well between it and the keep
    out.append(extrude(FRONT_W, FOUND, EAVE, RENDER, top_c=SLATE_D))
    out.append(cornice(FRONT_W, EAVE - 0.6))
    out += quad_roof((-28.0, 41.74), (-22.05, 41.8), (-22.07, 36.37), (-25.64, 36.38), EAVE, 50, dormers=False)
    out.append(cap(WELL_W, BARB_TOP, PAVING))
    out.append(walls(WELL_W, BARB_TOP, EAVE, RENDER_L, hole=True))
    OCC.append((FRONT_W, FOUND, EAVE + 4))
    return out


def towers():
    out = []
    c18 = fit_circle(R("P18"))
    out += round_tower(c18[0], c18[1], c18[2], FOUND, 19.0, 10.5, rows=(9.5, 14.0), nwin=4)
    c22 = fit_circle(R("P22"))
    out += round_tower(c22[0], c22[1], c22[2], FOUND, 15.5, 6.0, corbel=False, seg=16)
    c25 = fit_circle(R("P25"))
    out += round_tower(c25[0], c25[1], c25[2], FOUND, 16.5, 9.0, rows=(8.5, 12.5), nwin=3)
    # the two corner towers on the moat, standing from its bottom
    for k in ("P23", "P26"):
        cx, cz, r = fit_circle(R(k))
        out += round_tower(cx, cz, r, -21.0, 12.0, 8.5, rows=(3.0, 7.5), nwin=3, a0=1.2)
    return out


# ── The Torre de Juan II ─────────────────────────────────────────────────────
K_TOP, K_MACH, K_PAR, K_MER = 30.5, 1.3, 1.1, 1.4
T_CORBEL, T_SHAFT, T_TOP = 21.5, 24.0, 34.3


def keep():
    x0, x1, z0, z1 = KEEP
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    OCC.append((offset(P, 0.3), -30, 40))
    out = [extrude(P, FOUND, K_TOP, KEEP_C, top_c=DECK)]
    for y in (12.6, 19.4):
        out.append(cornice(P, y, 0.35, 0.18, RENDER_L))
    # the corbelled band, a solid parapet and the merlons
    O = offset(P, 0.55)
    out.append(merge([walls(O, K_TOP - K_MACH, K_TOP + K_PAR, RENDER_L), cap(O, K_TOP - K_MACH, RENDER_L, holes=[P], up=False)]))
    I = offset(P, -0.15)
    out.append(merge([walls(I, K_TOP, K_TOP + K_PAR, RENDER_L, hole=True), cap(O, K_TOP + K_PAR, RENDER_L, holes=[I])]))
    for a, b, L, t, n in edges(O):
        f = Face(a, t, n)
        k = max(2, int(L / 2.5))
        for j in range(k):
            u = (j + 0.5) * L / k
            out.append(f.slab(u - 0.6, u + 0.6, K_TOP + K_PAR, K_TOP + K_PAR + K_MER, -0.7, 0.0, RENDER_L))
        # the corbels under the band
        for j in range(int(L / 1.2)):
            u = (j + 0.5) * L / int(L / 1.2)
            out.append(f.slab(u - 0.18, u + 0.18, K_TOP - K_MACH - 0.7, K_TOP - K_MACH, -0.55, 0.0, RENDER_L))
    # windows: the front (+z), the back and the ends; the Mudejar twin window on the front
    fr = Face((x0, z1), (1, 0), (0, 1))
    for u, y, w, h in ((4.0, 8.0, 0.9, 1.6), (9.5, 4.0, 1.1, 1.2), (12.5, 15.5, 1.1, 1.6), (16.5, 15.5, 1.1, 1.6),
                       (6.0, 21.2, 1.1, 1.6), (10.9, 21.2, 1.1, 1.6), (15.8, 21.2, 1.1, 1.6)):
        out.append(fr.poly([(u - w / 2, y), (u + w / 2, y), (u + w / 2, y + h), (u - w / 2, y + h)], DARK, 0.04))
    out.append(fr.poly([(3.6, 13.6), (6.4, 13.6), (6.4, 17.6), (3.6, 17.6)], RENDER_L, 0.03))
    for u in (4.4, 5.6):
        out.append(fr.poly(arch_pts(u, 14.2, 16.3, 0.45, 5), DARK, 0.06))
    bk = Face((x1, z0), (-1, 0), (0, -1))
    for u in (4.0, 11.0, 18.0):
        for y in (16.0, 21.5):
            out.append(bk.poly([(u - 0.55, y), (u + 0.55, y), (u + 0.55, y + 1.6), (u - 0.55, y + 1.6)], DARK, 0.04))
    for f in (Face((x1, z1), (0, -1), (1, 0)), Face((x0, z0), (0, 1), (-1, 0))):
        for y in (15.5, 21.5):
            out.append(f.poly([(4.4, y), (5.6, y), (5.6, y + 1.6), (4.4, y + 1.6)], DARK, 0.04))
    # the twelve turrets (garitones) on their stepped corbels, with scaled caps
    for cx, cz, r in TURRETS:
        r = max(r, 1.4)
        out.append(lathe([(0.0, T_CORBEL - 1.2), (0.35, T_CORBEL - 0.9), (r * 0.55, T_CORBEL - 0.1),
                          (r * 0.55, T_CORBEL + 0.3), (r * 0.8, T_CORBEL + 0.9), (r * 0.8, T_CORBEL + 1.3),
                          (r + 0.12, T_SHAFT - 0.4), (r + 0.12, T_SHAFT)], TURRET, 16).T(cx, 0, cz))
        out.append(cyl(r, r, T_TOP - T_SHAFT, TURRET, 16, caps=False).T(cx, T_SHAFT, cz))
        out.append(cyl(r + 0.22, r + 0.22, 0.8, RENDER_L, 16, caps=False).T(cx, T_TOP - 0.8, cz))
        out.append(lathe([(r + 0.22, 0.0), (r + 0.1, 0.35), (r * 0.92, 0.9), (r * 0.7, 1.45), (r * 0.38, 1.85),
                          (0.12, 2.05), (0.0, 2.1)], (0.80, 0.74, 0.62), 16).T(cx, T_TOP, cz))
        out.append(cyl(0.05, 0.03, 2.6, LEAD, 5).T(cx, T_TOP + 2.0, cz))
    return out


# ── The barbican, the prow and the walls ─────────────────────────────────────
def barbican():
    out = [extrude(BARBICAN, -21.0, BARB_TOP, RENDER, top_c=PAVING)]
    O = offset(BARBICAN, 0.05)
    # the rounded coping along the front and the sides (not against the keep and the ranges)
    for a, b, L, t, n in edges(BARBICAN):
        mid = (a + b) / 2 + n * 1.0
        if inside(mid[0], mid[1], FRONT_E) or inside(mid[0], mid[1], FRONT_W) or (KEEP[0] - 0.5 < mid[0] < KEEP[1] + 0.5 and KEEP[2] - 0.5 < mid[1] < KEEP[3] + 1.2) or inside(mid[0], mid[1], WELL_W) or inside(mid[0], mid[1], WELL_E):
            continue
        f = Face(a, t, n)
        out.append(f.slab(-0.1, L + 0.1, BARB_TOP, BARB_TOP + 1.0, -0.9, 0.15, RENDER_L))
        out.append(f.slab(-0.1, L + 0.1, BARB_TOP + 1.0, BARB_TOP + 1.35, -0.75, 0.0, RENDER_L))
    # the half-round bastions of the front (their OSM bumps) carried up with domed tops
    for cx, cz in ((-11.9, 48.6), (4.7, 49.4), (11.2, 49.6)):
        out.append(cyl(1.2, 1.2, BARB_TOP + 1.4 + 21.0, RENDER, 14, caps=False).T(cx, -21.0, cz))
        out.append(sphere(1.25, RENDER_L, 12, 6).S(1, 0.55, 1).T(cx, BARB_TOP + 1.4, cz))
    # the gate (towards the bridge) with its stone frame and the arms above
    g = Face((5.9, 48.49), (1, 0.0), (0, 1))
    out.append(g.slab(0.8, 4.4, -0.2, 4.6, -0.05, 0.25, RENDER_L))
    out.append(g.poly([(1.6, 0.0), (3.6, 0.0), (3.6, 3.4), (1.6, 3.4)], DARK, 0.3))
    out.append(g.slab(1.6, 3.6, 4.6, 6.6, -0.05, 0.35, RENDER_L))
    out += windows(BARBICAN, [-6.0, -12.0], 7.0, w=0.8, h=1.0,
                   only=lambda a, b, n: n[1] > 0.9 and min(a[1], b[1]) > 47.0)
    return out


def prow():
    out = [extrude(PROW, -13.0, PROW_Y, RENDER, top_c=PAVING)]
    # the crenellated parapet round the terrace (not against the pavilion and the round tower)
    for a, b, L, t, n in edges(PROW):
        mid = (a + b) / 2 + n * 1.0
        if inside(mid[0], mid[1], PAVILION) or inside(mid[0], mid[1], MAIN) or mid[1] > -54.5 and abs(mid[0]) < 6:
            continue
        f = Face(a, t, n)
        out.append(f.slab(0.0, L, PROW_Y, PROW_Y + 1.1, -0.6, 0.0, RENDER))
        out.append(f.slab(-0.05, L + 0.05, PROW_Y + 1.1, PROW_Y + 1.3, -0.7, 0.08, RENDER_L))
        k = int(L / 2.0)
        for j in range(k):
            u = (j + 0.5) * L / k
            out.append(f.slab(u - 0.38, u + 0.38, PROW_Y + 1.3, PROW_Y + 2.3, -0.6, 0.0, RENDER_L))
            out.append(f.pyramid(u - 0.38, u + 0.38, PROW_Y + 2.3, -0.6, 0.0, 0.35, RENDER_L))
    # the round turret at the tip of the bow
    cx, cz, r = fit_circle(R("P24"))
    out += round_tower(cx, cz, r, -14.0, PROW_Y + 4.5, 3.6, corbel=False, seg=14)
    # the wall down to the small round turret on the west (OSM outline) and that turret
    a, b = np.array((-9.9, -58.6)), np.array((-22.1, -65.9))
    L = float(np.linalg.norm(b - a)); t = (b - a) / L; n = np.array([t[1], -t[0]])
    f = Face(a, t, n)
    out.append(f.slab(0.0, L, -14.0, PROW_Y + 1.0, -0.75, 0.75, RENDER))
    for j in range(int(L / 2.0)):
        u = (j + 0.5) * L / int(L / 2.0)
        out.append(f.slab(u - 0.38, u + 0.38, PROW_Y + 1.0, PROW_Y + 2.0, -0.5, 0.5, RENDER_L))
        out.append(f.pyramid(u - 0.38, u + 0.38, PROW_Y + 2.0, -0.5, 0.5, 0.35, RENDER_L))
    cx, cz, r = fit_circle(R("P3"))
    out += round_tower(cx, cz, r, -16.0, PROW_Y + 3.2, 3.0, corbel=False, seg=14)
    return out


def pavilion():
    out = [extrude(PAVILION, FOUND - 2.0, PAV_EAVE, RENDER, top_c=SLATE_D), cornice(PAVILION, PAV_EAVE - 0.6)]
    out += quad_roof((-10.9, -54.5), (10.9, -52.4), (9.7, -40.8), (-11.6, -43.1), PAV_EAVE, 48)
    OCC.append((PAVILION, FOUND, PAV_EAVE + 3))
    # the big round tower of the prow: shaft, corbelled crown, spire
    P37 = R("P37")
    cx, cz, r = fit_circle([P37[k] for k in (3, 4, 5, 6, 7, 8, 9)])
    out += round_tower(cx, cz, r, -13.0, 20.0, 10.5, rows=(4.0, 9.0, 14.0), nwin=4, a0=-1.2, seg=28)
    # the four slender corner turrets of the pavilion
    for k in ("P32", "P33", "P34", "P35"):
        tx, tz, tr = fit_circle(R(k))
        out += round_tower(tx, tz, max(tr, 1.2), FOUND - 2.0, PAV_EAVE + 2.6, 6.2, corbel=False, seg=14,
                           rows=(PAV_EAVE - 3.0,), nwin=2)
    return out


def palace_windows():
    out = []
    side = lambda a, b, n: True       # noqa: E731
    out += windows(MAIN, [2.6, 6.8, 10.8], 4.2, only=side)
    out += windows(MAIN, [-4.2], 5.5, w=0.9, h=1.4, only=lambda a, b, n: abs(n[0]) > 0.6)
    out += windows(FRONT_E, [2.6, 6.8, 10.8], 4.2, min_len=4.0)
    out += windows(FRONT_W, [8.0, 11.0], 3.0, min_len=3.0)
    out += windows(PAVILION, [3.0, 7.5, 12.0], 3.6, min_len=3.0)
    return out


# ── The moat, the bridge, the counterscarp and the rock of the spur ──────────
MOAT_Z0, MOAT_Z1, MOAT_X0, MOAT_X1 = 50.7, 67.0, -42.0, 33.0
BR_X0, BR_X1 = 5.6, 10.8


def moat_floor(x):
    return np.where(x > -24.0, -20.0, -20.0 + (-24.0 - x) * 0.45)


def bridge():
    """The stone bridge over the moat on two arches; the last span by the gate is the timber drawbridge deck."""
    def prof(u0, u1, v0, v1):
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    outer = [(52.0, -20.6), (67.0, -20.6), (67.0, 0.0), (52.0, 0.0)]
    holes = []
    for a0, a1 in ((52.9, 58.9), (60.5, 66.1)):
        r = (a1 - a0) / 2
        H = [(a0, -20.6 + 0.4), (a1, -20.6 + 0.4)]
        H += [((a0 + a1) / 2 + r * math.cos(t), -7.5 + r * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
        holes.append(ccw(H))
    m = extrude(ccw(outer), BR_X0, BR_X1, RENDER_L, holes=holes, bottom=True, top_c=PAVING)
    m.v = m.v[:, [1, 2, 0]]                   # (u, x, v) -> model (x, y, z): a cyclic swap keeps the faces outwards
    out = [m]
    # the timber deck of the drawbridge between the gate and the first pier, its chains
    out.append(box(BR_X1 - BR_X0 - 0.6, 0.35, 3.6, TIMBER).T((BR_X0 + BR_X1) / 2, -0.35, 50.3))
    out.append(box(BR_X1 - BR_X0 + 0.2, 1.4, 1.2, RENDER_L).T((BR_X0 + BR_X1) / 2, -1.4, 51.6))
    # parapets with stone balls
    for x in (BR_X0 + 0.22, BR_X1 - 0.22):
        out.append(box(0.44, 1.0, 15.0, RENDER_L).T(x, 0.0, 59.5))
        for z in (52.2, 59.6, 66.8):
            out.append(box(0.6, 1.3, 0.6, RENDER_L).T(x, 0.0, z))
            out.append(sphere(0.38, RENDER_L, 10, 5).T(x, 1.65, z))
    return out


def counterscarp():
    """The wall of the moat on the town side, the balustrade with stone balls, and the strip of the square."""
    out = [box(MOAT_X1 - MOAT_X0 + 6.0, 21.5, 1.2, RENDER_L).T((MOAT_X0 + MOAT_X1) / 2, -21.0, MOAT_Z1 + 0.6)]
    for x0, x1 in ((MOAT_X0 - 3.0, BR_X0 - 0.4), (BR_X1 + 0.4, MOAT_X1 + 3.0)):
        out.append(box(x1 - x0, 0.9, 0.5, RENDER_L).T((x0 + x1) / 2, 0.0, MOAT_Z1 + 0.3))
        for x in np.arange(x0 + 0.5, x1, 5.0):
            out.append(box(0.6, 1.2, 0.6, RENDER_L).T(x, 0.0, MOAT_Z1 + 0.3))
            out.append(sphere(0.36, RENDER_L, 10, 5).T(x, 1.55, MOAT_Z1 + 0.3))
    return out


def outline_dist(X, Z, P):
    """Distance from the points to the ring P, negative inside."""
    P = np.asarray(P, float)
    A, B = P, np.roll(P, -1, 0)
    pts = np.stack([X.ravel(), Z.ravel()], 1)
    d = np.full(len(pts), np.inf)
    for a, b in zip(A, B):
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
    ins = np.array([inside(x, z, P) for x, z in pts])
    return np.where(ins, -d, d).reshape(X.shape)


def rock():
    """The crag: bare rock falling from the foot of the walls, then down to the real ground (MDT05) of the slopes;
    the bottom of the moat and the strip of the square in front."""
    xs = np.arange(-72.5, 72.6, 2.5)
    zs = np.sort(np.r_[np.arange(-105.0, 85.1, 2.5), MOAT_Z0, MOAT_Z1, MOAT_Z1 + 0.05])
    X, Z = np.meshgrid(xs, zs)
    d = outline_dist(X, Z, OUT)
    real = dem(X, Z) - 1.0
    top = np.where(Z > -40.0, -7.5, -7.5 + (Z + 40.0) / 35.0 * 3.5)          # the rock under the walls
    nz = fbm(np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1), 0.09, 21, 3).reshape(X.shape) - 0.5
    dd = np.maximum(d, 0.0)
    crag = top - (22.0 * (1 - np.exp(-dd / 5.0)) + 0.55 * dd) + nz * np.minimum(dd, 4.0) * 1.2
    T = np.maximum(real, crag)
    w = np.clip((d - 26.0) / 8.0, 0, 1)
    T = T * (1 - w) + real * w
    moat = (Z >= MOAT_Z0) & (Z <= MOAT_Z1) & (X > MOAT_X0) & (X < MOAT_X1 + 4.0)
    T = np.where(moat, np.minimum(T, moat_floor(X)), T)
    sq = (Z > MOAT_Z1) & (Z <= 82.0)
    plaza = -np.maximum(np.abs(X + 3.0) - 36.0, 0.0) * 0.9
    T = np.where(sq, np.maximum(np.minimum(plaza, 0.0), real), T)
    T = np.where(d < -1.5, top, T)
    keep_v = ((d < 36.0) | ((Z > 47.0) & (np.abs(X + 3.0) < 52.0))) & (T > -52.0)
    # the outer edge of the skirt tucks a few metres under the slope, so it never shows a gap below it
    pad = np.pad(keep_v, 1, constant_values=False)
    rim = keep_v & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    T = np.where(rim & (d > 3.0), np.maximum(real - 4.0, -59.5), T)
    nx = len(xs)
    V, F, C = [], [], []
    for j in range(len(zs)):
        for i in range(nx):
            V.append((X[j, i], T[j, i], Z[j, i]))
    V = np.array(V)
    for j in range(len(zs) - 1):
        for i in range(nx - 1):
            a, b, c, e = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            if not (keep_v.ravel()[[a, b, c, e]].all()):
                continue
            if (d.ravel()[[a, b, c, e]] < -2.5).all():
                continue                                   # under the castle
            F += [(a, c, b), (b, c, e)]
    m = flip_up(Mesh(V, F, ROCK))
    # colour: rock on the steep, earth and scrub where it is gentle, paving on the square, earth in the moat
    used = np.unique(m.f)
    col = np.tile(np.array(ROCK), (len(V), 1))
    g = fbm(V, 0.15, 5, 2)
    slope = np.zeros(len(V))
    Tg = T
    gz, gx = np.gradient(Tg, zs, xs)
    slope = np.hypot(gx, gz).ravel()
    col[g > 0.55] = ROCK_D
    gentle = slope < 0.7
    col[gentle] = np.where((g[gentle] > 0.5)[:, None], np.array(SCRUB), np.array(EARTH))
    Zr, Xr = Z.ravel(), X.ravel()
    col[(Zr > MOAT_Z1) & (np.abs(Xr + 3.0) < 37.0)] = PAVING
    col[(Zr >= MOAT_Z0) & (Zr <= MOAT_Z1) & (slope < 0.7)] = EARTH
    m.c = col
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    m = Mesh(m.v[used], remap[m.f], m.c[used])      # only the vertices the faces use
    return [m]


def build():
    parts = {
        "palace": palace() + roofs() + palace_windows(),
        "front": front_blocks() + towers(),
        "keep": keep(),
        "barbican": barbican(),
        "pavilion_prow": pavilion() + prow(),
        "bridge_moat": bridge() + counterscarp(),
        "rock": rock(),
    }
    return [(k, merge(v)) for k, v in parts.items()]


def main():
    out_dir = ROOT / "models" / "Q557337"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in build():
        if name != "rock":
            k = 0.95 + 0.07 * fbm(m.v, 0.11, 7, 2)
            m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.88)
    allv = np.vstack([m.v for _, m in named])
    print(f"model.glb: {tris} triangles, {size / 1e6:.2f} MB; x {allv[:, 0].min():.1f}..{allv[:, 0].max():.1f}, "
          f"y {allv[:, 1].min():.1f}..{allv[:, 1].max():.1f}, z {allv[:, 2].min():.1f}..{allv[:, 2].max():.1f}")


if __name__ == "__main__":
    main()
