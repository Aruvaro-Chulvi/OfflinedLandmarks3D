"""
Plaza Mayor de Madrid (Q1123493) — the ring of buildings around the square, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The square: Juan Gómez de Mora (1586–1648), 1617–1619, after a first plan by Juan de Herrera (1530–1597) and the
Casa de la Panadería begun by Diego Sillero (1590); rebuilt after the fires of 1631 (Gómez de Mora), 1672 (Tomás
Román) and 1790 (Juan de Villanueva, 1739–1811, who lowered the houses from five to three floors and closed the
corners with the arches; works went on until 1854 under Antonio López Aguado and Custodio Moreno). Public domain.
The present murals of the Casa de la Panadería (Carlos Franco, 1992) are NOT reproduced: the façade only gets a
warmer colour and abstract colour panels.

What is modelled: the houses around the square and, since 2026-11-28, the square itself (without its floor the
game saw through the open square and drew its own ground there, grass and trees):
- The paving of 1961, "ajedrezado" setts of three stones (porphyry, limestone and red Ávila granite, es.wikipedia
  «Historia de la plaza Mayor de Madrid»), measured on the IGN PNOA orthophoto (CC BY 4.0, scne.es; ~0.1 m/px):
  a grid of dark porphyry bands about 2.7 m wide, every 16.3 m east–west (±8.15, ±24.45, ±40.75, ±57.05 m from
  the statue) and every 11.5 m north–south (±5.75, ±17.25, ±28.75, ±40.25 m); a thinner light limestone band
  (~1.2 m) halfway between them both ways; the fields of pinkish-grey granite setts in between.
- The equestrian statue of Felipe III in the middle (Giambologna and Pietro Tacca, 1616, here since 1848, pedestal
  by Sabino de Medina; public domain) on its fenced base of about 8.5 × 5.8 m (orthophoto): the horse walks east,
  left foreleg raised, the king holds the baton up (photos). The heights (3.75 m of pedestal, about 4.5 m of
  horse and rider) are estimates.
- The four big lampposts on round bases at the crossings of the dark bands (±24.45, ±17.25 m; orthophoto), and
  the two dark ventilation grilles of the car park south-east of the statue (orthophoto). The lamps' design is
  generic.
- The café terraces against the porticoes ("instalan terrazas junto a los soportales", es.wikipedia): the groups
  of large square white parasols where the orthophoto shows them (they change with the season).

Measurements (see meta.json for the sources):
- OpenStreetMap: the square is relation 16657232 (outer way 4263036 = the line of the façades). Its four corners
  give a quadrilateral of 120.9 × 84.1–84.7 m (es.wikipedia: 120.9 × 93 m), turned 3.3° from east–west. The
  open ground floor (building:part with building:min_level=1 all around, 54 pieces) is 5.7–6.2 m deep: the
  portico. The towers of the Casa de la Panadería (north) and of the Casa de la Carnicería (south) are notches
  of the outline, 5.6–6.0 m wide, projecting 0.3 m into the square. The ten entrances are the pedestrian ways
  that cross the outline (Calle de Toledo, Botoneras, Escalerilla de Piedra = Arco de Cuchilleros, Zaragoza,
  Gerona, Sal, Felipe III, Arco del Triunfo, Siete de Julio, Ciudad Rodrigo), all tunnel=building_passage.
- The houses behind the portico: the 27 OSM buildings that touch the outline (ways 2541458xx, 2542899xx,
  2543155xx/6xx, 2543292xx, relations 3406930 Casa de la Carnicería and 18352546), minus the 6 m band of the
  portico range, simplified to ±0.18 m (embedded below as DATA). Which of their walls face a street (windows) and
  which are party walls was decided against the neighbouring OSM buildings. Since 2026-12-29 each has its real
  eaves and ridge ("eave", "ridge": IGN MDSnE025, height of the buildings, 2.5 m, over the IGN MDT; CC BY 4.0
  scne.es; the surface is rounded to 1 m, so ±1 m), the level of its street ("gy", IGN MDT) and its courtyards
  ("courts": Catastro INSPIRE building parts of up to two floors, Dirección General del Catastro). The tiled roofs
  rise from the street and fall to the courtyards, with the dormers the orthophoto shows; their exact ridges,
  the windows and the colours of the street walls are illustrative.
- Heights, measured on near-orthographic photos (Wikimedia Commons, «Plaza Mayor de Madrid - 01.jpg» of the
  Panadería, «Casa de la Carnicería (Plaza Mayor de Madrid) 01.jpg», ±5 %): portico lintel 4.4, first-floor
  balconies 6.2, second 10.1, third 13.9, cornice 17.4–18.0, slate roof ridge about 21; window bays 3.1 m in the houses, 3.5 m in
  the Panadería and the Carnicería (nine between the towers of each).
  Panadería towers: body 22.7, slate cap 25.2, lantern to 28.6, spire to 35.6, cross 38.3 m. Carnicería
  towers: body 22.5 (OSM height 22.5), spire tip 31.8, cross 33.6 m.
- Arches: six large ones (Toledo, Gerona, Sal, Felipe III, Siete de Julio, Ciudad Rodrigo), rising through
  the first floor; Zaragoza, Botoneras and the Arco del Triunfo (under the west tower of the Panadería) are
  plain openings at the back of the portico. Arco de Cuchilleros: at the south-west corner a passage over the
  stone steps (OSM way 254329273, 18 m long) to a granite arch about 8 m high on Calle de Cuchilleros, some
  6 m below the square. The ground falls to the west (Cava de San Miguel) and south-west, so the foundations
  go down to 9–12 m there (3 m elsewhere).
Materials: red-ochre (almagre) plaster, granite porticoes, string courses and window frames, white shutters,
black iron balconies, slate roofs with dormers; the outer façades in ochres and creams.

Axes (docs/MODEL_SPEC.md): +Y up; origin on the ground in the middle of the square; the main façade is the
Casa de la Panadería, on the north side, which faces south into the square: so +Z points south (heading
176.7°, square to the north side of the square) and +X points east. The Panadería is at z ≈ −42 with its
façade facing +Z; the Casa de la Carnicería is at z ≈ +42 facing −Z. Being a ring, the "front view" from +Z
looks at the back of the south range.

    python model_sources/Q1123493_plaza_mayor_madrid.py   -> models/Q1123493/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, quad, tube, cap, extrude, ring_area, write_glb, METAL  # noqa: E402

rng = np.random.default_rng(1619)

# ── Colours ──────────────────────────────────────────────────────────────────
RED = (0.60, 0.26, 0.19)               # almagre
RED_C = (0.60, 0.25, 0.19)             # Casa de la Carnicería
PAINT = (0.84, 0.60, 0.47)             # Casa de la Panadería (painted façade, average tone)
MURALS = [(0.86, 0.66, 0.52), (0.80, 0.55, 0.45), (0.76, 0.64, 0.58), (0.88, 0.71, 0.52), (0.74, 0.60, 0.58)]
GRANITE = (0.69, 0.68, 0.65)
GRANITE_D = (0.58, 0.575, 0.55)
FRAME = (0.84, 0.81, 0.74)             # light stone window frames
SHUTTER = (0.91, 0.90, 0.86)
GLASS_C = (0.13, 0.14, 0.16)
IRON = (0.08, 0.08, 0.09)
SLATE = (0.25, 0.27, 0.30)
SLATE_D = (0.19, 0.20, 0.225)
LEAD = (0.42, 0.44, 0.46)
TILE = [(0.70, 0.43, 0.31), (0.65, 0.40, 0.29), (0.73, 0.46, 0.33), (0.61, 0.40, 0.30)]
OCHRES = [(0.87, 0.74, 0.52), (0.88, 0.80, 0.64), (0.80, 0.56, 0.40), (0.70, 0.40, 0.29), (0.86, 0.73, 0.55),
          (0.84, 0.68, 0.48)]
BROWN = (0.27, 0.18, 0.12)             # wooden eaves
SOFFIT = (0.80, 0.77, 0.70)
SHOP = (0.80, 0.76, 0.68)
DOOR = (0.24, 0.18, 0.14)
GILT = (0.86, 0.68, 0.26)
PAVE = (0.61, 0.545, 0.495)              # the fields of granite setts (orthophoto)
PAVE_D = (0.42, 0.41, 0.40)            # dark porphyry bands (orthophoto)
BRONZE = (0.17, 0.235, 0.205)            # green patina (photos)
PARASOL = (0.93, 0.92, 0.89)           # the terraces' square white parasols
PAVE_L = (0.76, 0.71, 0.63)            # light limestone bands
GRILLE = (0.16, 0.16, 0.17)
TABLE = (0.35, 0.33, 0.31)
CLOCK = (0.93, 0.92, 0.88)

F = -50.0                              # sentinel for "down to the foundations" (see found())

# ── Plan (model metres; from OpenStreetMap, see the docstring) ───────────────
Q = [(-60.820, -42.146), (60.055, -42.151), (61.100, 41.897), (-59.870, 42.530)]   # NW, NE, SE, SW
D = 6.0                                 # depth of the portico range (the open ground floor of OSM is 5.7–6.2)
PD = 5.6                                # back of the portico
SIDE_NAMES = ("N", "E", "S", "W")
TOWERS = [  # side, u0, u1, kind
    (0, 38.49, 44.50, "pan"), (0, 76.19, 82.12, "pan"),
    (2, 39.72, 45.27, "carn"), (2, 75.91, 81.47, "carn")]
SPECIAL = [(0, 38.49, 82.12, "pan"), (2, 39.72, 81.47, "carn")]
ENTRANCES = [  # name, side, u (along the side), width, big arch?
    ("Calle de Toledo", 2, 88.45, 5.0, True), ("Calle Botoneras", 2, 10.1, 3.6, False),
    ("Arco de Cuchilleros", 2, 119.15, 3.0, False),
    ("Calle de Zaragoza", 1, 45.35, 4.0, False), ("Calle de Gerona", 1, 76.0, 5.0, True),
    ("Calle de la Sal", 1, 10.4, 5.0, True),
    ("Calle de Felipe III", 0, 108.45, 5.0, True), ("Arco del Triunfo", 0, 42.1, 2.4, False),
    ("Calle del Siete de Julio", 0, 14.65, 5.0, True),
    ("Calle Ciudad Rodrigo", 3, 75.3, 5.0, True)]
JW = 1.0                                # jambs of the big arches
FLOORS = [(6.25, 2.6), (10.15, 2.5), (14.0, 2.3)]   # (sill, window height) of the three floors
TOP = 17.5                              # walls of the range end here, inside the cornice (17.4–18.0)
EAVE, RIDGE = 18.0, 21.2

# The houses behind the portico range (OSM buildings minus the 6 m band; x, z in metres), which of their
# edges face a street ("1": windows), and the cleared area (footprint, outer outline).
DATA = json.loads(r"""{
"pieces": [
{"id":"way/254145870","name":"","P":[[-75.9,-41.4],[-76.5,-41.8],[-76.3,-42.6],[-73.0,-50.8],[-71.2,-56.7],[-60.1,-58.3],[-59.8,-58.0],[-58.9,-48.5],[-59.1,-48.3],[-67.0,-48.2],[-66.9,-38.5],[-67.1,-38.3]],"win":"000000000001","eave":17.4,"ridge":20.3,"courts":[[[-65.49,-51.0],[-62.33,-51.26],[-62.3,-54.71],[-64.1,-54.59]]],"gy":[0,0,0,-1,-2,-1,-1,0,0,0,0,0]},
{"id":"way/254145873","name":"Casa de la Panadería","P":[[-17.4,-48.3],[-17.6,-48.5],[-17.6,-54.7],[-18.1,-55.0],[-18.2,-64.5],[-18.0,-64.7],[-9.7,-64.8],[-9.5,-64.6],[-9.3,-57.9],[8.9,-57.9],[8.9,-65.2],[9.1,-65.4],[20.1,-65.5],[20.5,-65.2],[20.5,-58.3],[19.8,-58.0],[19.8,-54.6],[20.2,-54.3],[20.2,-52.3],[19.5,-52.0],[19.6,-48.5],[19.4,-48.3]],"win":"0001000111000100000000","eave":19.4,"ridge":23.3,"courts":[[[-8.09,-49.69],[-6.38,-49.82],[-6.37,-52.93],[-8.07,-52.92]],[[15.86,-50.54],[15.71,-56.89],[12.65,-56.84],[12.73,-53.83],[14.18,-53.97],[14.32,-50.52]]],"gy":[0,-1,-1,-1,-2,-2,-2,-2,-2,-2,-2,-3,-3,-2,-1,-1,-1,-1,0,-1,0,0]},
{"id":"way/254145875","name":"","P":[[28.1,-48.3],[27.2,-52.2],[22.7,-52.2],[22.3,-54.7],[20.1,-54.6],[19.9,-54.8],[19.9,-57.8],[20.6,-58.1],[20.6,-60.4],[20.8,-60.6],[23.0,-60.6],[23.2,-61.8],[26.8,-61.8],[27.1,-61.3],[27.3,-59.4],[39.4,-60.2],[39.7,-59.9],[41.0,-49.3],[40.8,-48.3]],"win":"0011000000000000100","eave":20.4,"ridge":22.3,"courts":[],"gy":[-1,0,-1,-1,-1,-1,-2,-2,-2,-2,-2,-2,-2,-2,-2,-4,-2,-1,-1]},
{"id":"way/254145877","name":"","P":[[19.9,-48.3],[19.7,-48.5],[19.6,-51.8],[19.8,-52.0],[27.0,-52.1],[27.3,-51.8],[27.8,-48.8],[27.6,-48.3]],"win":"00000000","eave":19.1,"ridge":21.3,"courts":[],"gy":[0,-1,-1,-1,-1,-1,0,0]},
{"id":"way/254145878","name":"","P":[[-43.6,-48.3],[-43.9,-48.9],[-44.1,-54.1],[-43.9,-54.3],[-32.0,-54.6],[-31.8,-54.4],[-31.7,-50.3],[-31.9,-48.3]],"win":"01000000","eave":17.4,"ridge":21.3,"courts":[],"gy":[0,-1,-1,-2,-1,-1,0,0]},
{"id":"way/254145885","name":"","P":[[-31.4,-48.3],[-31.6,-48.5],[-31.7,-52.5],[-28.9,-52.8],[-28.9,-58.1],[-27.7,-58.4],[-21.2,-58.8],[-21.0,-58.6],[-20.9,-54.7],[-17.9,-54.7],[-17.7,-54.5],[-17.6,-49.3],[-17.9,-48.3]],"win":"0011000110000","eave":19.4,"ridge":22.3,"courts":[],"gy":[0,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1,0,0]},
{"id":"way/254145886","name":"","P":[[-58.6,-48.3],[-59.1,-51.4],[-57.3,-51.8],[-57.5,-54.6],[-56.6,-54.9],[-49.7,-55.5],[-49.4,-55.2],[-48.8,-49.8],[-49.0,-48.3]],"win":"001000100","eave":17.4,"ridge":19.3,"courts":[],"gy":[-1,-1,-1,-1,-1,-1,-1,-1,0]},
{"id":"way/254289936","name":"","P":[[66.8,-7.2],[66.6,-7.4],[66.5,-18.3],[66.7,-18.5],[78.6,-18.6],[78.8,-18.4],[78.8,-15.4],[83.6,-15.2],[84.9,-14.5],[85.3,-14.1],[85.2,-13.7],[81.0,-7.1]],"win":"000000000010","eave":16.6,"ridge":21.3,"courts":[[[73.86,-13.94],[73.9,-11.6],[76.36,-11.57],[77.01,-12.53],[76.95,-12.98],[76.33,-13.91]]],"gy":[0,0,0,0,0,0,0,0,0,0,0,0]},
{"id":"way/254289939","name":"","P":[[66.5,-35.6],[66.2,-36.1],[66.2,-40.6],[66.4,-40.8],[78.2,-40.9],[78.4,-41.9],[82.9,-42.0],[82.2,-54.0],[82.4,-54.9],[95.4,-54.9],[95.7,-53.0],[95.8,-47.9],[101.8,-47.3],[102.7,-47.0],[103.0,-43.0],[99.3,-37.6],[68.0,-35.6]],"win":"00000000000000110","eave":19.4,"ridge":21.3,"courts":[[[87.61,-50.29],[86.59,-50.24],[86.62,-49.35],[86.81,-46.78],[87.15,-46.76],[91.42,-47.07],[91.31,-49.64],[91.19,-50.53],[90.17,-50.48]]],"gy":[0,0,0,0,0,0,0,-2,-1,-1,-1,-1,-1,-1,-1,0,0]},
{"id":"way/254289941","name":"","P":[[66.7,-18.7],[66.5,-18.9],[66.3,-29.1],[66.5,-29.3],[81.0,-30.0],[81.3,-28.7],[81.4,-24.9],[81.0,-24.7],[79.0,-25.1],[78.8,-19.0],[77.6,-18.8],[77.4,-19.0],[77.3,-21.6],[75.3,-21.6],[74.9,-18.8],[70.9,-18.7]],"win":"0001000010010100","eave":18.4,"ridge":20.3,"courts":[],"gy":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},
{"id":"way/254289947","name":"","P":[[66.4,-41.0],[66.2,-41.2],[66.0,-48.3],[49.2,-48.3],[48.1,-54.3],[49.0,-54.6],[61.0,-55.7],[61.3,-55.2],[61.4,-53.5],[62.3,-53.4],[64.9,-53.7],[64.8,-56.1],[65.6,-56.4],[76.9,-57.4],[77.3,-55.6],[81.6,-56.3],[82.2,-54.0],[82.8,-42.3],[82.6,-42.1],[78.2,-42.1],[78.0,-41.1],[72.1,-41.0]],"win":"0001000001100000000000","eave":19.9,"ridge":23.3,"courts":[],"gy":[0,0,0,-1,-4,-2,-2,-1,-2,-2,-1,-2,-2,-2,-2,-1,0,0,0,0,0,0]},
{"id":"way/254315565","name":"","P":[[22.4,55.0],[21.5,54.7],[21.4,48.4],[21.6,48.2],[47.1,48.1],[47.3,48.3],[46.8,52.1],[46.5,52.4],[26.1,51.6],[26.3,55.1],[26.1,55.3]],"win":"00000100100","eave":18.4,"ridge":21.3,"courts":[],"gy":[-1,-1,0,0,0,0,0,-1,-1,-1,-1]},
{"id":"way/254315570","name":"","P":[[-98.6,-7.8],[-90.0,-16.3],[-89.5,-15.9],[-82.9,-22.2],[-73.6,-27.4],[-71.9,-31.6],[-67.1,-29.9],[-66.8,-29.6],[-66.7,-15.5],[-66.9,-15.3],[-74.7,-15.2],[-75.0,-15.7],[-80.4,-15.7],[-92.4,-1.3]],"win":"00000100000001","eave":18.4,"ridge":23.3,"courts":[],"gy":[-3,-2,-1,0,0,0,0,0,0,0,-1,-1,-2,-3]},
{"id":"way/254315575","name":"","P":[[65.4,58.1],[65.6,55.9],[54.1,53.4],[53.4,53.0],[54.2,48.4],[54.5,48.0],[67.3,47.9],[67.2,37.3],[67.4,37.1],[78.7,42.9],[72.7,57.1],[72.2,57.5],[70.6,57.8],[68.7,59.0]],"win":"00010000100000","eave":16.6,"ridge":22.3,"courts":[],"gy":[0,0,0,0,0,0,0,0,0,1,1,1,1,0]},
{"id":"way/254315580","name":"","P":[[67.1,30.4],[66.8,11.9],[66.8,6.9],[67.0,6.7],[79.2,9.6],[76.4,17.2],[75.9,17.4],[75.0,17.1],[74.6,18.0],[72.2,17.6],[72.2,22.3],[73.1,22.4],[73.3,22.8],[71.6,26.5],[72.0,27.1],[69.9,31.6]],"win":"0001000011000001","eave":20.4,"ridge":22.3,"courts":[],"gy":[0,0,0,0,1,0,0,1,0,1,0,0,0,0,0,0]},
{"id":"way/254315582","name":"","P":[[-75.2,26.3],[-75.6,24.9],[-76.1,22.9],[-75.9,22.3],[-67.8,21.7],[-66.3,21.9],[-66.2,25.7],[-66.4,25.9],[-74.2,26.2],[-74.8,26.5]],"win":"0000000000","eave":20.1,"ridge":22.3,"courts":[],"gy":[-5,-4,-4,-3,-2,0,0,-2,-4,-4]},
{"id":"way/254315584","name":"","P":[[-73.4,32.4],[-75.0,26.8],[-74.3,26.4],[-66.4,26.1],[-66.2,26.3],[-66.2,32.2],[-66.4,32.4]],"win":"1000000","eave":19.4,"ridge":22.3,"courts":[],"gy":[-5,-4,-2,0,0,0,-3]},
{"id":"way/254315592","name":"","P":[[-76.4,21.9],[-77.9,16.9],[-80.9,12.7],[-80.5,12.3],[-66.6,11.4],[-66.4,11.6],[-66.3,14.7],[-66.3,21.3],[-67.7,21.6],[-75.3,21.9],[-75.9,22.2]],"win":"11000000000","eave":19.4,"ridge":21.3,"courts":[],"gy":[-4,-4,-4,-2,0,0,0,0,-2,-4,-5]},
{"id":"way/254315594","name":"","P":[[-56.6,60.0],[-56.9,59.6],[-57.1,48.8],[-56.9,48.6],[-48.2,48.6],[-48.0,48.8],[-47.8,57.2],[-48.7,57.5],[-53.9,57.9],[-53.9,59.8],[-54.1,60.0]],"win":"00000001000","eave":17.2,"ridge":21.5,"courts":[],"gy":[-6,-4,-1,0,0,-2,-3,-4,-4,-6,-6]},
{"id":"way/254315595","name":"","P":[[-73.1,40.7],[-73.3,40.5],[-73.5,32.8],[-73.3,32.6],[-66.4,32.6],[-66.2,32.8],[-66.1,39.7],[-66.3,39.9],[-68.9,39.9],[-69.2,40.7]],"win":"0100000000","eave":19.6,"ridge":21.3,"courts":[],"gy":[-5,-4,-4,-2,0,0,-2,-2,-2,-4]},
{"id":"way/254315596","name":"","P":[[-81.5,12.0],[-86.5,4.8],[-77.4,-4.0],[-66.7,-4.7],[-66.5,-4.5],[-66.4,11.0],[-67.3,11.3],[-80.4,12.1],[-80.8,12.6]],"win":"100000000","eave":17.4,"ridge":22.3,"courts":[[[-74.92,-1.05],[-74.91,1.73],[-76.6,3.08],[-77.88,1.56],[-75.79,-0.77],[-75.43,-1.08]]],"gy":[-4,-3,-1,0,0,0,-3,-4,-4]},
{"id":"way/254315597","name":"","P":[[66.9,-0.6],[66.7,-0.8],[66.6,-6.8],[66.8,-7.0],[80.6,-6.9],[80.8,-6.5],[76.0,1.3]],"win":"0000011","eave":18.4,"ridge":21.3,"courts":[],"gy":[0,0,0,0,0,0,0]},
{"id":"way/254315603","name":"","P":[[-41.7,58.8],[-42.0,58.1],[-44.2,57.1],[-47.5,57.3],[-47.7,57.1],[-47.9,48.8],[-46.8,48.5],[-32.2,48.5],[-31.9,49.0],[-30.6,56.9],[-31.0,57.2],[-34.1,57.8],[-41.3,58.8]],"win":"0110000010000","eave":21.4,"ridge":23.3,"courts":[],"gy":[-3,-3,-3,-4,-3,0,0,0,-1,-2,-2,-2,-3]},
{"id":"way/254329219","name":"","P":[[-72.9,47.4],[-73.2,45.9],[-73.3,41.1],[-73.1,40.9],[-69.0,40.9],[-68.7,40.0],[-66.3,40.0],[-66.1,40.2],[-66.0,43.7],[-66.0,47.2],[-66.2,47.4]],"win":"01000000000","eave":19.4,"ridge":21.3,"courts":[],"gy":[-5,-5,-4,-3,-4,0,0,-1,-1,-3,-5]},
{"id":"way/254329273","name":"Arco de Cuchilleros","P":[[-60.3,60.8],[-60.5,60.6],[-61.1,49.3],[-60.9,48.6],[-57.4,48.6],[-57.2,48.8],[-57.2,57.4],[-56.9,60.2],[-57.4,60.8]],"win":"000000001","eave":16.9,"ridge":19.6,"courts":[],"gy":[-6,-5,-3,-1,0,-3,-4,-6,-6]},
{"id":"relation/3406930","name":"Casa de la Carnicería","P":[[-2.9,83.2],[-3.2,77.3],[-5.0,62.4],[-5.7,57.6],[-7.1,51.2],[-10.2,51.5],[-10.6,50.2],[-12.1,50.2],[-21.9,50.8],[-22.8,51.4],[-23.1,51.1],[-23.4,48.6],[-23.2,48.4],[21.1,48.2],[21.4,49.0],[21.4,55.2],[21.2,55.7],[21.0,67.0],[22.2,67.7],[22.7,68.7],[23.1,82.5],[22.9,82.7],[10.7,82.7],[-1.0,83.4]],"win":"100000000010000000010110","eave":16.6,"ridge":20.3,"courts":[[[15.4,74.3],[15.2,63.2],[-0.3,63.1],[0.7,74.2],[1.0,74.8]],[[2.4,55.0],[-1.1,54.9],[-1.2,58.4],[2.3,58.5]]],"gy":[-3,-2,-2,-1,-1,-1,-1,-1,-1,-1,-1,0,0,0,-1,-1,-1,-2,-1,-2,-3,-3,-3,-3]},
{"id":"relation/18352546","name":"","P":[[-92.4,-1.3],[-80.6,-15.4],[-80.4,-15.6],[-75.2,-15.6],[-74.9,-15.0],[-66.9,-15.1],[-66.6,-14.3],[-66.6,-5.1],[-67.4,-4.8],[-77.3,-4.2],[-86.5,4.8]],"win":"00000000001","eave":17.4,"ridge":23.3,"courts":[],"gy":[-3,-1,-1,0,0,0,0,0,-1,-3,-4]}],
"fp": [[-2.9,84.6],[23.2,83.8],[24.2,82.8],[23.8,68.7],[22.1,66.6],[22.3,57.1],[23.3,56.1],[26.4,56.5],[28.3,52.7],[46.8,53.5],[49.2,48.9],[51.8,48.9],[52.8,49.9],[52.2,53.3],[53.2,54.3],[63.0,56.4],[65.1,59.2],[68.7,60.1],[73.6,57.5],[79.9,42.8],[69.3,37.0],[68.3,36.0],[68.3,33.5],[71.0,31.8],[74.6,22.4],[73.3,20.1],[77.3,17.6],[80.4,9.4],[79.4,8.4],[68.9,6.0],[67.8,4.9],[67.7,1.9],[69.0,0.9],[76.1,2.5],[86.5,-14.2],[84.1,-16.1],[80.9,-16.4],[79.9,-17.4],[80.0,-22.6],[82.5,-24.5],[82.3,-30.2],[81.3,-31.2],[68.5,-30.4],[67.5,-31.4],[67.5,-33.6],[69.5,-34.7],[99.4,-36.5],[104.1,-43.0],[103.8,-47.3],[102.8,-48.3],[97.9,-48.7],[96.8,-49.8],[96.7,-55.0],[95.7,-56.0],[83.3,-56.0],[81.9,-57.5],[78.8,-56.9],[77.1,-58.6],[64.6,-57.4],[62.8,-55.5],[61.3,-56.9],[48.0,-55.6],[47.0,-54.6],[47.7,-50.2],[46.7,-49.2],[42.9,-49.2],[41.9,-50.2],[40.8,-59.9],[39.7,-61.4],[29.1,-60.6],[27.1,-63.0],[22.6,-62.6],[20.1,-66.6],[8.8,-66.5],[7.8,-65.5],[7.9,-60.0],[6.9,-59.0],[-7.3,-59.0],[-8.3,-60.0],[-8.4,-65.0],[-9.4,-66.0],[-18.3,-65.8],[-19.3,-64.8],[-19.3,-60.4],[-20.3,-59.4],[-20.9,-60.0],[-29.0,-59.4],[-31.0,-55.1],[-31.7,-55.8],[-44.2,-55.4],[-45.2,-54.4],[-45.0,-50.2],[-46.0,-49.2],[-47.8,-50.2],[-48.4,-55.7],[-49.4,-56.7],[-57.6,-55.9],[-59.8,-59.5],[-71.4,-57.8],[-72.4,-56.8],[-77.7,-41.6],[-68.8,-37.9],[-67.8,-36.9],[-67.7,-32.6],[-69.0,-31.6],[-72.1,-32.8],[-75.2,-27.6],[-82.9,-23.3],[-99.7,-7.8],[-87.5,4.9],[-78.8,17.3],[-74.6,32.4],[-74.2,47.6],[-73.2,48.6],[-66.9,48.5],[-65.9,49.6],[-63.1,49.5],[-62.1,50.5],[-61.6,61.0],[-60.6,62.0],[-53.8,61.1],[-51.8,58.8],[-44.2,58.2],[-42.0,60.0],[-30.5,58.2],[-29.5,57.2],[-30.6,50.8],[-29.6,49.4],[-25.3,49.3],[-23.1,52.5],[-12.1,51.3],[-10.5,52.7],[-8.7,52.4],[-6.8,57.6],[-4.0,83.6]]}""")


def found(x, z):
    """Foundation depth: the ground falls to the west (Cava de San Miguel) and the south-west (Cuchilleros)."""
    w = np.clip((-x - 35.0) / 28.0, 0, 1)
    sw = np.clip((z - 30.0) / 30.0, 0, 1) * np.clip(-x / 60.0, 0, 1)
    return -3.0 - 6.0 * w - 3.0 * sw


# ── Helpers ──────────────────────────────────────────────────────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    """Axis-aligned box from its extents."""
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def jit(c, k=0.025):
    return tuple(np.clip(np.asarray(c) * (1 + rng.normal(0, k)), 0, 1))


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def prism(P, y0, y1, edge_c, top_c=None, bottom_c=None, hole=False):
    """Prism over polygon P [(x, z)] with one colour per wall (edge_c(i, a, b) -> colour)."""
    P = [tuple(p) for p in P]
    if ring_area(P) < 0:
        P = P[::-1]
    v, f, c = [], [], []
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i], P[(i + 1) % len(P)]
        if math.hypot(x1 - x0, z1 - z0) < 1e-6:
            continue
        o = len(v)
        v += [(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)]
        f += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
        c += [edge_c(i, P[i], P[(i + 1) % len(P)])] * 4
    ms = [Mesh(v, np.array(f)[:, ::-1] if hole else f, np.array(c))]
    if top_c is not None:
        ms.append(cap(P, y1, top_c, up=True))
    if bottom_c is not None:
        ms.append(cap(P, y0, bottom_c, up=False))
    return merge(ms)


def clip(P, a, b):
    """Convex polygon in local (u, v) clipped to a ≤ u ≤ b."""
    def half(P, k, s):
        out = []
        for i in range(len(P)):
            p, q = P[i], P[(i + 1) % len(P)]
            fp, fq = s * (p[0] - k), s * (q[0] - k)
            if fp >= 0:
                out.append(p)
            if (fp >= 0) != (fq >= 0):
                t = fp / (fp - fq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        return out
    if a > -1e8:
        P = half(P, a, 1)
    if b < 1e8 and P:
        P = half(P, b, -1)
    return P


def arch_block(x0, x1, ys, ytop, z0, z1, c, seg=20):
    """The wall over a semicircular arch (front and back faces) and its soffit (as in the Puerta de Alcalá)."""
    r, xc = (x1 - x0) / 2, (x0 + x1) / 2
    arc = [(xc + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, 0, seg + 1)]
    out = []
    for z in (z0, z1):
        V = [(x, y, z) for x, y in arc] + [(x0, ytop, z), (x1, ytop, z)]
        TL, TR, h = seg + 1, seg + 2, seg // 2
        Fc = [(TL, i, i + 1) for i in range(h)] + [(TL, h, TR)] + [(TR, i, i + 1) for i in range(h, seg)]
        out.append(Mesh(V, Fc, c))
    V, Fc = [], []
    for x, y in arc:
        V += [(x, y, z0), (x, y, z1)]
    for i in range(seg):
        a = 2 * i
        Fc += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    out.append(Mesh(V, Fc, c))
    return merge(out)


def drop_backs(m):
    """Takes away the faces glued to a wall (w = 0, or just behind it): the backs of frames, slabs, corbels and string
    courses, which nobody sees and only cost triangles and flicker."""
    z = m.v[m.f][:, :, 2]
    a, b, c_ = (m.v[m.f[:, k]] for k in range(3))
    nz = np.cross(b - a, c_ - a)[:, 2]
    glued = (np.ptp(z, axis=1) < 1e-6) & (nz < 0) & (np.isclose(z[:, 0], 0.0) | np.isclose(z[:, 0], -0.12) | np.isclose(z[:, 0], 0.07) | np.isclose(z[:, 0], 0.16))
    m.f = m.f[~glued]
    return m


def railing(x0, x1, y0, h, z, c=IRON, step=0.4):
    """Iron railing seen from the front: top and bottom bars and thin balusters (facing +z)."""
    out = [B(x0, x1, y0 + h - 0.05, y0 + h, z - 0.03, z + 0.03, c), B(x0, x1, y0, y0 + 0.05, z - 0.02, z + 0.02, c)]
    n = max(2, int((x1 - x0) / step))
    for k in range(n + 1):
        x = x0 + (x1 - x0) * k / n
        out.append(quad(x, y0 + h / 2, z, 0.035, h, "+z", c, eps=0.0))
    return out


# ── Sides of the square: local frames ────────────────────────────────────────
class Side:
    """Local frame of one side: u along the façade (to the right of someone in the square looking at it),
    y up, w towards the square (the façade line is w = 0, the range is w < 0)."""

    def __init__(self, i):
        self.i = i
        A, Bp = np.array(Q[i]), np.array(Q[(i + 1) % 4])
        self.A, self.L = A, float(np.linalg.norm(Bp - A))
        self.t = (Bp - A) / self.L
        self.m = np.array([-self.t[1], self.t[0]])            # into the square

    def local(self, p):
        q = np.asarray(p, float) - self.A
        return float(q @ self.t), float(q @ self.m)

    def world(self, mesh):
        n = mesh.copy()
        lx, lz = mesh.v[:, 0].copy(), mesh.v[:, 2].copy()
        n.v[:, 0] = self.A[0] + lx * self.t[0] + lz * self.m[0]
        n.v[:, 2] = self.A[1] + lx * self.t[1] + lz * self.m[1]
        return n


SIDES = [Side(i) for i in range(4)]


def offset_quad(d):
    """The quadrilateral of the façades moved outwards by d (inwards if d < 0), mitred corners."""
    lines = [(s.A - s.m * d, s.t) for s in SIDES]
    out = []
    for i in range(4):
        p1, t1 = lines[i - 1]
        p2, t2 = lines[i]
        k = np.linalg.solve(np.array([t1, -t2]).T, p2 - p1)
        out.append(tuple(map(float, p1 + t1 * k[0])))
    return out


def trapezoid(s, d0, d1):
    """Local (u, w) outline of the band between depths d0 and d1 of side s, mitred with its neighbours."""
    a, b = offset_quad(d0), offset_quad(d1)
    i, j = s.i, (s.i + 1) % 4
    return [s.local(a[i]), s.local(a[j]), s.local(b[j]), s.local(b[i])]


def edge_colour(inner_c, outer_c, end_c, d0, d1):
    def fn(i, p, q):
        if abs(p[1] + d0) < 0.05 and abs(q[1] + d0) < 0.05:
            return jit(inner_c, 0.01)
        if abs(p[1] + d1) < 0.05 and abs(q[1] + d1) < 0.05:
            return outer_c
        return end_c
    return fn


# ── Façade elements (local coordinates) ──────────────────────────────────────
def window(xc, sill, h, w=1.15, frame=FRAME, z=0.0, shut=None):
    """A balcony door in its stone frame: the white louvred shutters closed, or folded back over the dark glass
    with its white sashes (photos: about half and half)."""
    shut = (rng.random() < 0.5) if shut is None else shut
    out = [B(xc - w / 2 - 0.24, xc + w / 2 + 0.24, sill - 0.05, sill + h + 0.26, z, z + 0.07, frame)]
    if shut:
        out.append(quad(xc, sill + h / 2, z + 0.07, w, h, "+z", jit(SHUTTER, 0.02), eps=0.02))
        out.append(quad(xc, sill + h / 2, z + 0.07, 0.05, h, "+z", GRANITE_D, eps=0.035))
    else:
        out.append(quad(xc, sill + h / 2, z + 0.07, w, h, "+z", GLASS_C, eps=0.02))
        out.append(quad(xc, sill + h / 2, z + 0.07, 0.10, h, "+z", SHUTTER, eps=0.035))
        out.append(quad(xc, sill + h * 0.68, z + 0.07, w, 0.08, "+z", SHUTTER, eps=0.035))
        for sx in (-1, 1):                                  # the leaves, folded back on the frame
            out.append(quad(xc + sx * (w / 2 + 0.13), sill + h / 2, z + 0.07, 0.34, h, "+z", jit(SHUTTER, 0.02), eps=0.05))
    return out


def bays(a, b, step):
    n = max(1, int(round((b - a) / step)))
    return [a + (k + 0.5) * (b - a) / n for k in range(n)], (b - a) / n


def portico_house(a, b, has_left, has_right, dy=0.0):
    """Lintelled granite portico between u = a and b: square pillars, zapatas, the lintel."""
    out = []
    cs, bay = bays(a, b, 3.1)
    xs = [a + k * bay for k in range(len(cs) + 1)]
    for k, x in enumerate(xs):
        if (k == 0 and not has_left) or (k == len(xs) - 1 and not has_right):
            continue
        out += [B(x - 0.38, x + 0.38, -1.0, 4.1 + dy, -0.76, 0.02, jit(GRANITE)),
                B(x - 0.48, x + 0.48, -0.5, 0.32 + dy, -0.86, 0.08, GRANITE_D),
                B(x - 0.78, x + 0.78, 4.1 + dy, 4.42 + dy, -0.76, 0.02, GRANITE)]
    out.append(B(a, b, 4.4 + dy, 5.95 + dy, -0.62, 0.06, jit(GRANITE, 0.01)))
    return out


def portico_arches(a, b, openings):
    """Arcade of round arches on granite piers (Panadería, Carnicería): openings = [(centre, width)]."""
    out = []
    edges = [a] + [e for c, w in openings for e in (c - w / 2, c + w / 2)] + [b]
    for k in range(0, len(edges), 2):
        x0, x1 = edges[k], edges[k + 1]
        if x1 - x0 > 0.05:
            out.append(B(x0, x1, -1.0, 5.0, -0.75, 0.05, jit(GRANITE)))
    for c, w in openings:
        out.append(arch_block(c - w / 2, c + w / 2, 3.6, 5.0, -0.75, 0.05, GRANITE, 16))
        out.append(B(c - w / 2 - 0.12, c + w / 2 + 0.12, 3.45, 3.6, -0.8, 0.09, GRANITE_D))  # impost
    out.append(B(a - 0.1, b + 0.1, 5.0, 5.95, -0.3, 0.09, jit(GRANITE, 0.01)))
    return out


def upper_facade(a, b, kind, skip_f1=(), centre_aedicule=False, step=3.1, balc1=True):
    """Windows, balconies, string courses and pilaster strips of the three floors between u = a and b."""
    out = []
    cs, bay = bays(a, b, step)
    # continuous balconies on the first and second floors, single ones on the third
    for (sill, h), cont in zip(FLOORS, (balc1, True, False)):
        if cont:
            out.append(B(a + 0.1, b - 0.1, sill - 0.2, sill, 0.0, 0.62, jit(GRANITE, 0.01)))
            out += railing(a + 0.15, b - 0.15, sill, 1.0, 0.58)
    for k, xc in enumerate(cs):
        for fi, (sill, h) in enumerate(FLOORS):
            if fi == 0 and any(lo <= xc <= hi for lo, hi in skip_f1):
                continue
            if centre_aedicule and fi < 2 and k == len(cs) // 2:
                continue
            out += window(xc, sill, h)
            if kind == "pan":                                     # stone pediments over the windows (photo)
                out += [B(xc - 1.0, xc + 1.0, sill + h + 0.26, sill + h + 0.55, 0.0, 0.16, GRANITE_D),
                        B(xc - 1.12, xc + 1.12, sill + h + 0.55, sill + h + 0.68, 0.0, 0.28, GRANITE)]
                for sx in (-1, 1):
                    out.append(B(xc + sx * 0.98 - 0.12, xc + sx * 0.98 + 0.12, sill, sill + h + 0.3, 0.0, 0.1, GRANITE))
            if fi == 1:                                           # corbels under the continuous balcony
                for sx in (-0.25, 0.25):
                    out.append(B(xc + sx * bay - 0.13, xc + sx * bay + 0.13, sill - 0.55, sill - 0.2, 0.0, 0.42, FRAME))
            if fi == 2:
                out.append(B(xc - 0.95, xc + 0.95, sill - 0.16, sill, 0.0, 0.48, GRANITE))
                out += railing(xc - 0.9, xc + 0.9, sill, 1.0, 0.45, step=0.3)
            if kind == "pan" and k < len(cs) - 1:                 # colour panels between the windows
                out.append(quad(xc + bay / 2, sill + h / 2, 0.0, bay - 2.35, h + 0.5, "+z", MURALS[int(rng.integers(len(MURALS)))], eps=0.03))
    if kind != "pan":                                             # string courses at the balconies' level
        for y in (9.95, 13.8):
            out.append(B(a, b, y - 0.12, y + 0.1, 0.0, 0.09, GRANITE))
    # granite string course under the cornice and pilaster strips every three bays
    out.append(B(a, b, 16.85, 17.05, 0.0, 0.1, GRANITE))
    if kind != "pan":
        for k in range(0, len(cs) + 1, 3):
            x = a + k * bay
            out.append(B(x - 0.24, x + 0.24, 5.95, 16.85, 0.0, 0.05, jit(GRANITE, 0.015)))
    return out


def dormers(a, b, every):
    out = []
    cs, bay = bays(a, b, 3.5 if every == 1 else 3.1)
    for k, xc in enumerate(cs):
        if k % every:
            continue
        w0, w1 = -0.75, -2.7
        out.append(B(xc - 0.62, xc + 0.62, 18.3, 20.0, w1, w0, SLATE_D))
        out.append(quad(xc, 19.2, w0, 1.2, 1.55, "+z", FRAME, eps=0.02))
        out.append(quad(xc, 19.2, w0, 0.85, 1.25, "+z", GLASS_C if rng.random() < 0.5 else SHUTTER, eps=0.04))
        out.append(B(xc - 0.78, xc + 0.78, 20.0, 20.12, w1, w0 + 0.18, LEAD))       # flat lead top (photos)
    return out


# ── Towers ───────────────────────────────────────────────────────────────────
def tower(u0, u1, kind):
    """Tower of the Panadería or Carnicería (local frame of its side): body, quoins, slate cap, lantern, spire."""
    pan = kind == "pan"
    body_c = PAINT if pan else RED_C
    top, cap_t, lan_t, spire_t, cross_t = (22.7, 25.2, 28.6, 35.6, 38.3) if pan else (22.5, 24.4, 26.6, 31.8, 33.6)
    w0, w1 = -5.6, 0.3
    xc, zc = (u0 + u1) / 2, (w0 + w1) / 2
    hx, hz = (u1 - u0) / 2, (w1 - w0) / 2
    out = [B(u0, u1, 5.05, top, w0, w1, body_c)]
    for x in (u0, u1 - 0.55):                                           # quoins
        out.append(B(x - 0.02, x + 0.57, 5.95, top - 0.5, w1 - 0.55, w1 + 0.05, GRANITE))
        out.append(B(x - 0.02, x + 0.57, 17.55, top - 0.5, w0 - 0.05, w0 + 0.55, GRANITE))
    for x in (u0 + 0.1, u1 - 0.95):                                     # piers under the projecting tower
        out.append(B(x, x + 0.85, -1.0, 5.1, -0.7, w1 + 0.02, jit(GRANITE)))
    out.append(B(u0 - 0.35, u1 + 0.35, top - 0.55, top + 0.05, w0 - 0.35, w1 + 0.35, GRANITE))   # cornice
    # windows: the three floors of the range, one above the roof on the front, back and sides
    for sill, h in FLOORS:
        out += window(xc, sill, h, z=w1)
        out.append(B(xc - 0.95, xc + 0.95, sill - 0.18, sill, w1, w1 + 0.5, GRANITE))
        out += railing(xc - 0.9, xc + 0.9, sill, 1.0, w1 + 0.47, step=0.3)
        if pan:
            for sx in (-1, 1):
                out.append(quad(xc + sx * 1.9, sill + h / 2, w1, 1.1, h + 0.6, "+z", MURALS[int(rng.integers(len(MURALS)))], eps=0.03))
    out += window(xc, 19.0, 2.2, z=w1)
    out += railing(xc - 0.8, xc + 0.8, 19.0, 0.9, w1 + 0.4, step=0.3)
    back = window(xc, 19.0, 2.2)
    for m in back:
        m.v[:, 2] = w0 - m.v[:, 2]
        m.f = m.f[:, ::-1]
    out += back
    for sgn, ux in ((-1, u0), (1, u1)):                                  # side windows (face ±x)
        for m in window(zc, 19.0, 2.0, w=1.1):
            n = m.copy()
            v = n.v.copy()
            n.v[:, 0] = ux + sgn * v[:, 2]
            n.v[:, 2] = v[:, 0]
            if sgn > 0:
                n.f = n.f[:, ::-1]
            out.append(n)
    # slate cap, clocks, lantern, spire, ball and cross (profiles measured on the photos)
    def sq(prof, c):                                                     # square tower roof: [(half-width factor, y)]
        ms = []
        for (k0, y0), (k1, y1) in zip(prof, prof[1:]):
            m = cyl(math.sqrt(2), math.sqrt(2) * k1 / k0, y1 - y0, c, 4, caps=False).R(0, math.pi / 4, 0)
            m.v[:, 0] *= (hx + 0.45) * k0
            m.v[:, 2] *= (hz + 0.45) * k0
            ms.append(m.T(xc, y0, zc))
        return ms
    t0 = top + 0.05
    if pan:
        out += sq([(1.0, t0), (0.80, t0 + 0.75), (0.66, t0 + 1.7), (0.40, cap_t)], SLATE)
        for ry in range(4):                                              # a round clock dormer on each side
            r_ = (hz if ry % 2 == 0 else hx) + 0.45
            d_ = [B(-1.05, 1.05, 0.3, 2.35, r_ * 0.35, r_ * 0.86, SLATE_D),
                  B(-1.2, 1.2, 2.35, 2.5, r_ * 0.3, r_ * 0.95, LEAD),
                  cyl(0.86, 0.86, 0.08, GRANITE, 20).R(math.pi / 2, 0, 0).T(0, 1.3, r_ * 0.86),
                  cyl(0.74, 0.74, 0.05, CLOCK, 20).R(math.pi / 2, 0, 0).T(0, 1.3, r_ * 0.86 + 0.08),
                  quad(0.0, 1.56, r_ * 0.86 + 0.13, 0.07, 0.52, "+z", IRON, eps=0.02),
                  quad(0.2, 1.3, r_ * 0.86 + 0.13, 0.4, 0.07, "+z", IRON, eps=0.02)]
            out.append(merge(d_).R(0, ry * math.pi / 2, 0).T(xc, t0, zc))
        # the octagonal lantern in two stages with its mouldings, and the slender spire
        out.append(lathe([(1.55, cap_t - 0.9), (1.35, cap_t), (1.62, cap_t + 0.12), (1.62, cap_t + 0.38), (1.2, cap_t + 0.5),
                          (1.12, cap_t + 1.9), (1.4, cap_t + 2.05), (1.4, cap_t + 2.25), (1.08, cap_t + 2.4), (1.02, lan_t - 0.35),
                          (1.45, lan_t - 0.12), (1.45, lan_t + 0.12)], LEAD, 8).T(xc, 0, zc))
        out.append(lathe([(1.45, lan_t + 0.12), (0.98, lan_t + 0.55), (0.62, lan_t + 2.6), (0.34, lan_t + 4.8), (0.07, spire_t)], SLATE, 8).T(xc, 0, zc))
        lo_, hi_ = cap_t + 0.7, cap_t + 1.75
    else:
        out += sq([(1.0, t0), (0.72, t0 + 0.55), (0.52, t0 + 1.25)], SLATE)
        out.append(lathe([(1.95, t0 + 0.9), (1.9, t0 + 2.0), (2.05, t0 + 2.1), (2.05, t0 + 2.25), (1.45, t0 + 2.6), (1.05, t0 + 4.0),
                          (0.62, t0 + 6.4), (0.06, spire_t)], SLATE, 8).T(xc, 0, zc))
        for ry in range(4):                                              # small dormers at the foot of the spire
            out.append(merge([B(-0.42, 0.42, 1.05, 2.1, 1.2, 2.3, SLATE_D), B(-0.52, 0.52, 2.1, 2.2, 1.1, 2.42, LEAD),
                              quad(0, 1.6, 2.3, 0.6, 0.8, "+z", GLASS_C, eps=0.02)]).R(0, ry * math.pi / 2, 0).T(xc, t0, zc))
        lo_ = None
    if lo_:
        for k in range(8):                                               # openings of the lantern
            q = quad(0, (lo_ + hi_) / 2, 0, 0.42, hi_ - lo_, "+z", GLASS_C, eps=0.0)
            out.append(q.T(0, 0, 1.12).R(0, (k + 0.5) * math.pi / 4, 0).T(xc, 0, zc))
    out.append(sphere(0.34, GILT, 10, 6).T(xc, spire_t + 0.25, zc))
    out.append(B(xc - 0.05, xc + 0.05, spire_t + 0.5, cross_t, zc - 0.05, zc + 0.05, IRON))
    out.append(B(xc - 0.55, xc + 0.55, cross_t - 0.85, cross_t - 0.75, zc - 0.05, zc + 0.05, IRON))
    out.append(B(xc - 0.4, xc + 0.7, cross_t - 1.75, cross_t - 1.6, zc - 0.03, zc + 0.03, IRON))      # weather vane
    return out


# ── The portico range of one side ────────────────────────────────────────────
def side_range(s):
    """Everything of the 6 m deep range along side s, in its local frame."""
    L = s.L
    out_local, gilt = [], []
    ents = [e for e in ENTRANCES if e[1] == s.i]
    specials = [sp for sp in SPECIAL if sp[0] == s.i]
    big = [(u - w / 2 - JW, u + w / 2 + JW, name, w) for name, _, u, w, b in ents if b]
    # pieces along u: (a, b, kind); the end pieces run to ±inf so that the mitred corners are kept
    cuts = []
    for a, b, *_ in big:
        cuts.append((a, b, "arch"))
    for _, a, b, kind in specials:
        cuts.append((a, b, kind))
    cuts.sort()
    pieces, u = [], -1e9
    for a, b, kind in cuts:
        if a > u:
            pieces.append((u, a, "house"))
        pieces.append((a, b, kind))
        u = b
    pieces.append((u, 1e9, "house"))
    band = trapezoid(s, 0.0, D)
    dy = 0.03 * (s.i % 2)                                   # keeps the corner overlaps of two sides apart
    for pi_, (a, b, kind) in enumerate(pieces):
        P = clip(band, a, b)
        if len(P) < 3:
            continue
        fa, fb = max(a, 0.0), min(b, L)                          # the part of the façade on the square
        if kind == "arch":
            name, w = next((n, ww) for aa, bb, n, ww in big if abs(aa - a) < 1e-6)
            out_local.append(prism(P, 10.0, TOP, edge_colour(RED, jit(OCHRES[1]), RED, 0.0, D), None, SOFFIT))
            x0, x1 = a + JW, b - JW
            ys = 10.0 - 0.45 - w / 2
            out_local.append(arch_block(x0, x1, ys, 10.0, -D, 0.06, GRANITE, 20))
            out_local.append(tube([((x0 + x1) / 2 + (w / 2 + 0.25) * math.cos(t), ys + (w / 2 + 0.25) * math.sin(t), 0.1)
                                   for t in np.linspace(math.pi, 0, 17)], 0.16, GRANITE_D, 6))
            for j0, j1 in ((a, x0), (x1, b)):
                out_local.append(B(j0, j1, F, 10.0, -0.9, 0.06, jit(GRANITE)))           # jambs on the square
                out_local.append(B(j0, j1, F, 10.0, -D, -5.1, jit(GRANITE)))             # jambs on the street
                out_local.append(B(j0, j1, 4.6, 10.0, -5.1, -0.9, SHOP))                  # wall over the portico
                out_local.append(B(j0 - 0.05, j1 + 0.05, ys - 0.2, ys, -0.95, 0.12, GRANITE_D))  # imposts
            out_local += upper_facade(a, b, "house", skip_f1=[(a - 1, b + 1)], step=3.5, balc1=False)
            for z_ in (-D,):                                                             # windows on the street
                for xc in bays(a, b, 3.4)[0]:
                    for sill, h in FLOORS[1:]:
                        for m in window(xc, sill, h, frame=FRAME):
                            m.v[:, 2] = z_ - m.v[:, 2]
                            m.f = m.f[:, ::-1]
                            out_local.append(m)
            continue
        pan, carn = kind == "pan", kind == "carn"
        face_c = PAINT if pan else (RED_C if carn else RED)
        bottom = 5.0 if (pan or carn) else 4.6
        out_local.append(prism(P, bottom, TOP, edge_colour(face_c, jit(OCHRES[0]), RED, 0.0, D), None, SOFFIT))
        if pan or carn:
            ts = [(u0, u1) for si, u0, u1, k in TOWERS if si == s.i and k == kind]
            mid0, mid1 = ts[0][1], ts[1][0]
            cs, bay = bays(mid0, mid1, 3.5)
            openings = [((u0 + u1) / 2, 2.6) for u0, u1 in ts] + [(c, bay - 1.05) for c in cs]
            out_local += portico_arches(fa, fb, sorted(openings))
            out_local += upper_facade(mid0, mid1, kind, centre_aedicule=pan, step=3.5)
            for u0, u1 in ts:
                out_local += tower(u0 + 0.35, u1 - 0.35, kind)
            out_local += dormers(mid0, mid1, 1)
            if pan:                                   # the central aedicule with the royal arms, and the crown
                xc = (mid0 + mid1) / 2
                out_local += [B(xc - 1.45, xc + 1.45, 5.95, 13.7, 0.0, 0.16, GRANITE),
                              B(xc - 1.15, xc + 1.15, 6.4, 13.3, 0.16, 0.22, PAINT),
                              cyl(0.75, 0.75, 0.12, GRANITE_D, 16).R(math.pi / 2, 0, 0).S(1, 1.3, 1).T(xc, 9.9, 0.34),
                              B(xc - 1.6, xc + 1.6, 13.65, 13.92, 0.0, 0.3, GRANITE),
                              B(xc - 0.9, xc + 0.9, 18.0, 19.2, -0.75, -0.45, GRANITE)]
                gilt += [cyl(0.55, 0.75, 0.55, GILT, 12).T(xc, 19.2, -0.6),
                         lathe([(0.75, 0), (0.45, 0.5), (0.2, 0.8), (0, 0.85)], GILT, 12).T(xc, 19.75, -0.6),
                         sphere(0.13, GILT, 8, 5).T(xc, 20.65, -0.6)]
        else:
            has_l = pi_ == 0 or pieces[pi_ - 1][2] == "house"
            has_r = pi_ == len(pieces) - 1 or pieces[pi_ + 1][2] == "house"
            out_local += portico_house(fa, fb, has_l, has_r, dy)
            out_local += upper_facade(fa + 0.75, fb - 0.75, "house")
            out_local += dormers(fa + (3.0 if pi_ == 0 else 0.0), fb - (3.0 if pi_ == len(pieces) - 1 else 0.0), 2)
    # the back wall of the portico (shop fronts), interrupted by every passage
    strip = trapezoid(s, PD, D + 0.3)
    gaps = sorted((u - w / 2 - (JW if b else 0.0), u + w / 2 + (JW if b else 0.0)) for _, _, u, w, b in ents)
    u, segs = -1e9, []
    for a, b in gaps:
        segs.append((u, a))
        u = b
    segs.append((u, 1e9))
    for a, b in segs:
        P = clip(strip, a, b)
        if len(P) >= 3:
            out_local.append(prism(P, F, 4.75, edge_colour(SHOP, OCHRES[0], GRANITE_D, PD, D + 0.3), None))
            for xc in bays(max(a, 0.5), min(b, L - 0.5), 3.5)[0]:
                out_local.append(quad(xc, 1.5, -PD, 1.9, 3.0, "+z", DOOR, eps=0.03))
    # the iron railing along the eaves
    out_local.append(B(0.6, L - 0.6, EAVE + 0.85, EAVE + 0.9, 0.42, 0.47, IRON))
    for k in range(1, int(L / 0.9)):
        out_local.append(quad(k * 0.9, EAVE + 0.45, 0.445, 0.04, 0.9, "+z", IRON, eps=0.0))
    return s.world(drop_backs(merge(out_local))), s.world(merge(gilt)) if gilt else None


# ── Roofs, cornice ───────────────────────────────────────────────────────────
def roofs():
    cin, cout = offset_quad(-0.55), offset_quad(D + 0.35)
    out = []
    # cornice ring (17.4–18.0)
    out.append(prism(cout, 17.4, EAVE, lambda *a: GRANITE, None, None))
    out.append(prism(cin, 17.4, EAVE, lambda *a: GRANITE, None, None))
    from meshkit import cap as _cap
    out.append(_cap(cout, EAVE, GRANITE, holes=[cin], up=True))
    out.append(_cap(cout, 17.4, GRANITE, holes=[cin], up=False))
    e_in, ridge, e_out = offset_quad(-0.45), offset_quad(3.0), offset_quad(D + 0.3)
    for i in range(4):
        j = (i + 1) % 4
        for p0, p1, y0, y1, c in ((e_in, ridge, EAVE, RIDGE, SLATE), (ridge, e_out, RIDGE, EAVE, jit(SLATE, 0.02))):
            V = [(p0[i][0], y0, p0[i][1]), (p0[j][0], y0, p0[j][1]), (p1[j][0], y1, p1[j][1]), (p1[i][0], y1, p1[i][1])]
            m = Mesh(V, [(0, 1, 2), (0, 2, 3)], c)
            n = np.cross(np.subtract(V[1], V[0]), np.subtract(V[2], V[0]))
            if n[1] < 0:
                m.f = m.f[:, ::-1]
            out.append(m)
    # the Casa de la Panadería is higher and deeper than its neighbours (photo, IGN surface model): its own roof
    s0, (_, u0, u1, _k) = SIDES[0], SPECIAL[0]
    u0, u1, k_ = u0 + 3.0, u1 - 3.0, (RIDGE - EAVE) / 3.45
    yr = EAVE + 4.75 * k_
    V = [(u0, EAVE, 0.45), (u1, EAVE, 0.45), (u1, yr, -4.3), (u0, yr, -4.3), (u1, EAVE - 0.4, -8.9), (u0, EAVE - 0.4, -8.9)]
    V = [(x, y + 0.04, z) for x, y, z in V]
    out.append(s0.world(merge([Mesh(V, [(0, 1, 2), (0, 2, 3), (3, 2, 4), (3, 4, 5)], SLATE),
                               Mesh(V, [(1, 4, 2), (0, 3, 5)], SLATE_D)])))
    # gable ends are not needed (the ring closes); chimneys on the ridge
    for s in SIDES:
        for u in np.arange(9.0, s.L - 5, 13.0):
            if any(si == s.i and u0 - 2 < u < u1 + 2 for si, u0, u1, _ in TOWERS):
                continue
            ch = B(u - 0.45, u + 0.45, RIDGE - 1.0, RIDGE + 1.0, -3.5, -2.6, jit(OCHRES[3], 0.05))
            cp = B(u - 0.55, u + 0.55, RIDGE + 1.0, RIDGE + 1.15, -3.6, -2.5, GRANITE_D)
            out.append(s.world(merge([ch, cp])))
    return merge(out)


# ── The houses behind the range ──────────────────────────────────────────────
def seg_dist(X, Z, a, b):
    """Distance from the points (X, Z) to the segment a–b."""
    t = (b[0] - a[0], b[1] - a[1])
    u = np.clip(((X - a[0]) * t[0] + (Z - a[1]) * t[1]) / (t[0] ** 2 + t[1] ** 2), 0, 1)
    return np.hypot(X - a[0] - u * t[0], Z - a[1] - u * t[1])


def inside(X, Z, P):
    r = np.zeros(np.shape(X), bool)
    for (x0, z0), (x1, z1) in zip(P, P[1:] + P[:1]):
        if z0 != z1:
            r ^= ((z0 > Z) != (z1 > Z)) & (X < (x1 - x0) * (Z - z0) / (z1 - z0) + x0)
    return r


def tin(hf, P, holes, tol=0.16, most=90):
    """Triangulated roof over a polygon with courtyards: Delaunay (Bowyer–Watson) of the outline, then the point of
    the height field that is worst approximated, one at a time, until the error is below tol."""
    ring = []
    for R_ in [P] + holes:
        for a, b in zip(R_, R_[1:] + R_[:1]):
            n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / 1.6)))
            ring += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    x0, z0 = np.min(P, 0) - 300
    x1, z1 = np.max(P, 0) + 300
    pts = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    T = [(0, 1, 2), (0, 2, 3)]

    def circ(t):
        (ax, ay), (bx, by), (cx, cy) = (pts[i] for i in t)
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by)) or 1e-12
        A, B_, C = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
        ux = (A * (by - cy) + B_ * (cy - ay) + C * (ay - by)) / d
        uy = (A * (cx - bx) + B_ * (ax - cx) + C * (bx - ax)) / d
        return ux, uy, (ax - ux) ** 2 + (ay - uy) ** 2

    circs = [circ(t) for t in T]

    def insert(p):
        nonlocal T, circs
        bad = [k for k, (ux, uy, r2) in enumerate(circs) if (p[0] - ux) ** 2 + (p[1] - uy) ** 2 < r2 * (1 - 1e-9)]
        edges = {}
        for k in bad:
            a, b, c = T[k]
            for e in ((a, b), (b, c), (c, a)):
                if e[::-1] in edges:
                    del edges[e[::-1]]
                else:
                    edges[e] = 1
        s_ = set(bad)
        T = [t for k, t in enumerate(T) if k not in s_]
        circs = [q for k, q in enumerate(circs) if k not in s_]
        pts.append(p)
        for a, b in edges:
            t = (a, b, len(pts) - 1)
            T.append(t)
            circs.append(circ(t))

    for k, (x, z) in enumerate(ring):                             # (a hair of jitter: no four points on a circle)
        insert((x + 1e-5 * math.sin(k * 7.1), z + 1e-5 * math.cos(k * 3.3)))
    X, Z = np.meshgrid(np.arange(x0 + 300.2, x1 - 300, 0.4), np.arange(z0 + 300.2, z1 - 300, 0.4))
    X, Z = X.ravel(), Z.ravel()
    ok = inside(X, Z, P)
    for h in holes:
        ok &= ~inside(X, Z, h)
    X, Z = X[ok], Z[ok]
    H = hf(X, Z)
    Y = np.full(len(X), np.nan)

    def fill(tris):                                               # the height of the triangles at the sample points
        nonlocal Y
        for t in tris:
            (ax, ay), (bx, by), (cx, cy) = (pts[i] for i in t)
            d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(d) < 1e-9:
                continue
            l0 = ((by - cy) * (X - cx) + (cx - bx) * (Z - cy)) / d
            l1 = ((cy - ay) * (X - cx) + (ax - cx) * (Z - cy)) / d
            m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l0 + l1 <= 1 + 1e-6)
            pa, pb, pc_ = (float(hf(np.array(pts[i][0]), np.array(pts[i][1]))) for i in t)
            Y[m] = l0[m] * pa + l1[m] * pb + (1 - l0[m] - l1[m]) * pc_

    fill(T)
    for _ in range(most):
        err = np.nan_to_num(np.abs(Y - H))
        k = int(np.argmax(err)) if len(err) else 0
        if not len(err) or err[k] < tol:
            break
        insert((float(X[k]), float(Z[k])))
        fill([t for t in T if t[2] == len(pts) - 1])
    keep = []
    for a, b, c in T:
        if min(a, b, c) < 4:
            continue
        gx, gz = (np.mean([pts[i][j] for i in (a, b, c)]) for j in (0, 1))
        if inside(gx, gz, P) and not any(inside(gx, gz, h) for h in holes):
            up = (pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) - (pts[c][0] - pts[a][0]) * (pts[b][1] - pts[a][1])
            keep.append((a, c, b) if up > 0 else (a, b, c))
    x, z = np.array(pts).T
    return Mesh(np.stack([x, np.where(np.arange(len(x)) < 4, 0, hf(x, z)), z], 1), keep, (1, 1, 1))


def dist(X, Z, es):
    return np.min([seg_dist(X, Z, a, b) for a, b in es], 0) if es else np.full(np.shape(X), 1e9)


def roof_shape(pc):
    """Outline, walls and roof of one house: P, win, gy, courtyards, street walls, the height field hf(X, Z)…"""
    P, win, gy = [tuple(p) for p in pc["P"]], list(pc["win"]), list(pc["gy"])
    if ring_area(P) < 0:
        n = len(P)
        P = P[::-1]
        win, gy = [win[(n - 2 - i) % n] for i in range(n)], [gy[(n - 2 - i) % n] for i in range(n)]
    holes = [[tuple(p) for p in hh] for hh in pc["courts"]]
    holes = [h if ring_area(h) > 0 else h[::-1] for h in holes]
    eave, ridge = pc["eave"], pc["ridge"]
    E_ = [(P[i], P[(i + 1) % len(P)]) for i in range(len(P))]
    street = [e for i, e in enumerate(E_) if win[i] == "1"]
    if not street:                                                # no street wall: it falls away from the square
        street = [max(E_, key=lambda e: math.hypot(e[0][0] + e[1][0], e[0][1] + e[1][1]))]
    lots = [e for h in holes for e in zip(h, h[1:] + h[:1])]
    x, z = np.array(P).T
    gx, gz = np.meshgrid(np.linspace(x.min(), x.max(), 50), np.linspace(z.min(), z.max(), 50))
    sel = inside(gx, gz, P)
    far = float(np.max(np.minimum(dist(gx, gz, street), dist(gx, gz, lots) + 1.5)[sel]))
    run = float(np.clip(far * 0.62, 2.2, 6.5))                    # from the eaves to the ridge
    rise = min(ridge - eave, run * 0.55)                          # Spanish tile roofs: up to about 29°
    base = min(ridge - rise, eave + 1.2)

    def hf(X, Z):
        d = dist(X, Z, street)
        h = base + rise * np.where(d < run, d / run, np.maximum(1 - (d - run) / run * 0.75, 0.35))
        return np.minimum(h, base + 0.6 * rise + rise * dist(X, Z, lots) / run)

    return dict(P=P, win=win, gy=gy, holes=holes, E=E_, street=street, lots=lots, gx=gx, gz=gz, sel=sel, run=run, rise=rise, base=base, hf=hf)


def hidden_below(x, z, me, shapes, ring):
    """How high the neighbour (another house, or the range of the square) hides a party wall at (x, z), just outside
    it: only what stands above is built (two walls a hand apart are of no use, and they flicker)."""
    if inside(x, z, ring) and not inside(x, z, [tuple(q) for q in offset_quad(0.5)]):
        return EAVE - 1.0
    for s_ in shapes:
        if s_ is not me and s_["base"] and inside(x, z, s_["P"]) and not any(inside(x, z, h) for h in s_["holes"]):
            return float(s_["hf"](np.array(x), np.array(z))) - 0.8
    return None


def houses():
    """The houses behind the range: walls up to the real eaves, tiled roofs that rise from the street and fall towards
    the courtyards, wooden eaves, dormers, chimneys, and balconied windows on the walls that face a street."""
    out = []
    shapes = [roof_shape(pc) for pc in DATA["pieces"]]
    ring = [tuple(q) for q in offset_quad(D + 0.3)]
    for k, pc in enumerate(DATA["pieces"]):
        name = pc["name"]
        pan, carn = name == "Casa de la Panadería", name == "Casa de la Carnicería"
        cuch = name == "Arco de Cuchilleros"
        red = carn or cuch or pc["id"] in ("way/254315594", "way/254329219")
        wall = jit(RED_C if carn else ((0.68, 0.36, 0.27) if red else OCHRES[k % len(OCHRES)]), 0.02)
        roof = SLATE if pan else TILE[k % len(TILE)]
        sh = shapes[k]
        P, win, gy, holes, E_, street, lots = (sh[q] for q in ("P", "win", "gy", "holes", "E", "street", "lots"))
        gx, gz, sel, run, rise, base, hf = (sh[q] for q in ("gx", "gz", "sel", "run", "rise", "base", "hf"))
        y0 = 3.0 if cuch else F
        rm = tin(hf, P, holes)
        rm.c = np.tile(np.array(jit(roof, 0.02)), (len(rm.v), 1))
        out.append(rm)
        wall_h = jit(OCHRES[1], 0.02)
        for hh, hole in [(P, False)] + [(h, True) for h in holes]:                       # walls up to the roof
            for i, (a, b) in enumerate(zip(hh, hh[1:] + hh[:1])):
                n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / 1.6)))
                q = np.array([(a[0] + (b[0] - a[0]) * j / n, a[1] + (b[1] - a[1]) * j / n) for j in range(n + 1)])
                yt = hf(q[:, 0], q[:, 1])
                L_ = math.hypot(b[0] - a[0], b[1] - a[1])
                nx, nz = (b[1] - a[1]) / L_ * 0.45, -(b[0] - a[0]) / L_ * 0.45      # just outside the wall
                for j in range(n):
                    yb = y0
                    if not hole and win[i] != "1":
                        mx_, mz_ = (q[j] + q[j + 1]) / 2
                        hb = hidden_below(mx_ + nx, mz_ + nz, sh, shapes, ring)
                        if hb is not None:
                            yb = min(max(hb, y0), yt[j] - 0.3, yt[j + 1] - 0.3)
                    V = [(q[j][0], yb, q[j][1]), (q[j + 1][0], yb, q[j + 1][1]), (q[j + 1][0], yt[j + 1], q[j + 1][1]), (q[j][0], yt[j], q[j][1])]
                    f_ = [(0, 2, 1), (0, 3, 2)]
                    out.append(Mesh(V, np.array(f_)[:, ::-1] if hole else f_, wall_h if hole else wall))
        for h in holes:
            out.append(cap(h, 0.0, GRANITE_D, up=True))
        if cuch:
            out.append(cap(P, y0, SOFFIT, up=False))
        # the street walls: granite base, floors of balconies, the wooden eaves, dormers
        for i, (a, b) in enumerate(E_):
            a, b = np.array(a), np.array(b)
            L = float(np.linalg.norm(b - a))
            if win[i] != "1" or L < 2.2:
                continue
            t = (b - a) / L
            n = np.array([t[1], -t[0]])                           # outwards for a counter-clockwise ring

            def put(m):                                           # local (u, y, out) -> the wall
                drop_backs(m)
                v = m.v.copy()
                m.v[:, 0] = a[0] + v[:, 0] * t[0] + v[:, 2] * n[0]
                m.v[:, 2] = a[1] + v[:, 0] * t[1] + v[:, 2] * n[1]
                m.f = m.f[:, ::-1]
                return m

            yg = max(float(gy[i]), float(found(*((a + b) / 2))) + 1.0) if not cuch else 3.0
            nf = max(3, int(round((base - 0.7 - yg - 3.6) / 3.05))) if not cuch else 4
            g0 = 3.8 if not cuch else 0.6
            fh = (base - 0.7 - yg - g0) / nf
            loc = []
            if not cuch:
                loc += [B(0, L, F, yg + 0.9, -0.12, 0.10, jit(GRANITE_D)), B(0, L, yg + 3.45, yg + 3.65, -0.12, 0.14, GRANITE)]
            nw = max(1, int(L / 2.9))
            for kk in range(nw):
                xc = L * (kk + 0.5) / nw
                if not cuch:                                      # shops and doors
                    loc += [B(xc - 1.0, xc + 1.0, yg + 0.1, yg + 3.05, -0.12, 0.13, GRANITE),
                            quad(xc, yg + 1.45, 0.13, 1.6, 2.8, "+z", DOOR if kk % 3 else GLASS_C, eps=0.02)]
                for fl in range(nf):
                    sill = yg + g0 + fl * fh
                    h_ = min(2.15, fh - 0.75)
                    loc += [quad(xc, sill + h_ / 2, 0.0, 1.35, h_ + 0.25, "+z", FRAME, eps=0.04),
                            quad(xc, sill + h_ / 2, 0.0, 0.95, h_, "+z", jit(SHUTTER, 0.02) if rng.random() < 0.35 else GLASS_C, eps=0.07),
                            B(xc - 0.8, xc + 0.8, sill - 0.14, sill, -0.12, 0.42, GRANITE_D),        # balcony
                            B(xc - 0.8, xc + 0.8, sill + 0.93, sill + 0.98, 0.36, 0.41, IRON)]
                    loc += [quad(xc + (j - 2) * 0.38, sill + 0.47, 0.39, 0.035, 0.94, "+z", IRON, eps=0.0) for j in range(5)]
            loc.append(B(-0.25, L + 0.25, base - 0.32, base - 0.02, -0.12, 0.55, BROWN))              # eaves
            sl = rise / run
            e_ = [(-0.25, base - 0.02 - 0.6 * sl + 0.32, 0.6), (L + 0.25, base - 0.02 - 0.6 * sl + 0.32, 0.6),
                  (L + 0.25, base + 0.3 * sl + 0.32, -0.3), (-0.25, base + 0.3 * sl + 0.32, -0.3)]
            e_ = [(x, max(y - 0.30, base), z) for x, y, z in e_]
            loc.append(Mesh(e_, [(0, 1, 2), (0, 2, 3)], jit(roof, 0.02)))
            if L > 6 and not cuch:                                # dormers in the street slope (orthophoto)
                nd = max(1, int(L / 5.8))
                for kk in range(nd):
                    xc = L * (kk + 0.5) / nd
                    yb, d0 = base + 1.1 * sl, 1.1
                    ok_ = np.array([a + t * (xc + s_) - n * 3.2 for s_ in (-0.9, 0.9)])
                    if not inside(ok_[:, 0], ok_[:, 1], P).all():
                        continue
                    ln = min(1.35 / max(sl, 0.2), 3.4)
                    loc += [B(xc - 0.62, xc + 0.62, yb - 0.3, yb + 1.3, -d0 - ln, -d0, wall),
                            quad(xc, yb + 0.72, -d0, 0.8, 0.95, "+z", GLASS_C if kk % 2 else SHUTTER, eps=0.03)]
                    V = [(xc - 0.85, yb + 1.28, -d0 + 0.25), (xc + 0.85, yb + 1.28, -d0 + 0.25), (xc, yb + 1.72, -d0 + 0.25),
                         (xc - 0.85, yb + 1.28, -d0 - ln), (xc + 0.85, yb + 1.28, -d0 - ln), (xc, yb + 1.72, -d0 - ln)]
                    loc.append(Mesh(V, [(0, 1, 2), (0, 2, 5), (0, 5, 3), (1, 4, 5), (1, 5, 2)], jit(roof, 0.03)))
            out += [put(m) for m in loc]
        # chimneys: a few per house, near the ridge
        if not pan:
            cand = np.stack([gx[sel], gz[sel]], 1)
            d = dist(cand[:, 0], cand[:, 1], street)
            d2 = np.minimum(dist(cand[:, 0], cand[:, 1], lots), dist(cand[:, 0], cand[:, 1], E_))
            cand = cand[(np.abs(d - run) < 1.0) & (d2 > 0.8)]
            for _ in range(min(4, 1 + int(abs(ring_area(P)) / 90)) if len(cand) else 0):
                x, z = cand[int(rng.integers(len(cand)))]
                y = float(hf(np.array(x), np.array(z)))
                w_ = float(rng.uniform(0.35, 0.6))
                out += [B(x - w_, x + w_, y - 0.8, y + 1.25, z - 0.35, z + 0.35, jit(OCHRES[1], 0.04)),
                        B(x - w_ - 0.08, x + w_ + 0.08, y + 1.25, y + 1.37, z - 0.43, z + 0.43, jit(TILE[0], 0.05))]
        if cuch:
            out += cuchilleros_arch()
    return merge(out)


def cuchilleros_arch():
    """The granite arch over the Escalerilla de Piedra on Calle de Cuchilleros (south end of the passage)."""
    x0, x1, z0, z1 = -60.3, -57.6, 59.95, 61.05
    ys = -0.2                                   # opening about 8 m high from the street, some 6.5 m below the square
    steps = []
    for k in range(34):                         # the Escalerilla de Piedra: down to the street (about −6 m)
        za, y = 49.2 + k * 0.36, -0.176 * (k + 1)
        steps.append(B(-61.0, -57.2, y - 0.6, y, za, za + 0.40, jit(GRANITE, 0.03)))
    side = [B(-61.3, -61.0, F, 3.0, 48.6, z1, SHOP), B(-57.2, -56.9, F, 3.0, 48.6, z1, SHOP)]
    return steps + side + [arch_block(x0, x1, ys, 3.0, z0, z1, GRANITE, 20),
            B(-61.25, x0, F, 3.0, z0, z1, jit(GRANITE)), B(x1, -56.65, F, 3.0, z0, z1, jit(GRANITE)),
            B(-61.3, -56.6, 3.0, 4.4, z0, z1 + 0.05, GRANITE),
            tube([((x0 + x1) / 2 + 1.6 * math.cos(t), ys + 1.6 * math.sin(t), z1 + 0.04) for t in np.linspace(math.pi, 0, 15)], 0.13, GRANITE_D, 6)]


# ── The square: paving, the statue of Felipe III, café terraces ─────────────
def centre():
    return sum(q[0] for q in Q) / 4, sum(q[1] for q in Q) / 4


def at(u, w):
    """A point of the square from the statue: u metres east, w metres south (along the sides of the square)."""
    cx, cz = centre()
    t = SIDES[0].t                                                # the north side, west to east
    n = np.array([-t[1], t[0]])                                   # southwards
    return float(cx + u * t[0] + w * n[0]), float(cz + u * t[1] + w * n[1])


def loft(rings, c, seg=12):
    """A body through elliptical sections in the vertical plane of the horse: rings = [(x, y, half-depth across the
    axis in that plane, half-width in z)], the sections square to the path."""
    pts = np.array([(r[0], r[1]) for r in rings], float)
    v, f = [], []
    for i, (x, y, ra, rz) in enumerate(rings):
        t = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        t /= np.linalg.norm(t) or 1
        n = np.array([-t[1], t[0]])
        for k in range(seg):
            a = 2 * math.pi * k / seg
            v.append((x + n[0] * ra * math.cos(a), y + n[1] * ra * math.cos(a), rz * math.sin(a)))
    for i in range(len(rings) - 1):
        for k in range(seg):
            j = (k + 1) % seg
            p, q = i * seg + k, i * seg + j
            f += [(p, p + seg, q + seg), (p, q + seg, q)]
    for i, flip in ((0, False), (len(rings) - 1, True)):
        o = len(v)
        v.append((rings[i][0], rings[i][1], 0.0))
        for k in range(seg):
            p, q = i * seg + k, i * seg + (k + 1) % seg
            f.append((o, q, p) if flip else (o, p, q))
    m = Mesh(v, np.array(f), c)
    a, b, d = (m.v[m.f[:, k]] for k in range(3))                 # outwards whatever the direction of the path
    if np.einsum("ij,ij->i", a, np.cross(b, d)).sum() < 0:
        m.f = m.f[:, ::-1]
    return m


def octagon(hx, hz, ch):
    """A rectangle with its corners cut (the plan of the pedestal)."""
    return [(hx, -hz + ch), (hx, hz - ch), (hx - ch, hz), (-hx + ch, hz), (-hx, hz - ch), (-hx, -hz + ch), (-hx + ch, -hz), (hx - ch, -hz)]


def statue():
    """Equestrian statue of Felipe III (Giambologna and Tacca, 1616) on Sabino de Medina's pedestal: the horse walks
    east, its left foreleg raised, the king holds the baton up (photos and orthophoto). Heights estimated ±10 %."""
    cx, cz = centre()
    LIME = (0.80, 0.77, 0.70)
    PINK = (0.71, 0.58, 0.47)
    out = [B(-4.25, 4.25, 0.0, 0.22, -2.9, 2.9, GRANITE), B(-3.0, 3.0, 0.22, 0.5, -1.75, 1.75, GRANITE_D)]
    for hx, hz, y0, y1, c in ((2.35, 1.25, 0.5, 1.25, LIME), (2.15, 1.08, 1.25, 1.45, LIME), (1.98, 0.95, 1.45, 3.15, PINK),
                              (2.08, 1.04, 3.15, 3.5, PINK), (2.3, 1.24, 3.5, 3.75, LIME)):
        P = octagon(hx, hz, 0.42)
        P = P if ring_area(P) > 0 else P[::-1]
        out.append(extrude(P, y0, y1, c, top_c=c))
    for z, s_ in ((0.95, "+z"), (-0.95, "-z")):                   # marble reliefs on the long sides
        out.append(quad(0, 2.3, z, 2.1, 1.1, s_, LIME, eps=0.03))
    for k in range(2):                                            # the iron fence round it
        for z in (-2.7, 2.7):
            out.append(B(-4.05, 4.05, 0.42 + 1.1 * k, 0.47 + 1.1 * k, z - 0.025, z + 0.025, IRON))
        for x in (-4.05, 4.05):
            out.append(B(x - 0.025, x + 0.025, 0.42 + 1.1 * k, 0.47 + 1.1 * k, -2.7, 2.7, IRON))
    for x in np.arange(-4.05, 4.06, 0.27):
        out += [cyl(0.022, 0.012, 1.75, IRON, 4, caps=False).T(x, 0.22, z) for z in (-2.7, 2.7)]
    for z in np.arange(-2.43, 2.44, 0.27):
        out += [cyl(0.022, 0.012, 1.75, IRON, 4, caps=False).T(x, 0.22, z) for x in (-4.05, 4.05)]
    b = BRONZE
    h = [loft([(-1.42, 2.02, 0.12, 0.10), (-1.34, 1.98, 0.42, 0.36), (-1.05, 1.92, 0.60, 0.50), (-0.55, 1.86, 0.58, 0.52),
               (0.05, 1.82, 0.56, 0.52), (0.6, 1.90, 0.60, 0.47), (0.98, 2.0, 0.55, 0.40), (1.2, 2.06, 0.25, 0.2)], b, 14),       # barrel
         loft([(0.72, 2.0, 0.55, 0.36), (1.05, 2.45, 0.46, 0.27), (1.28, 2.85, 0.36, 0.20), (1.42, 3.2, 0.27, 0.15), (1.5, 3.42, 0.16, 0.10)], b),  # neck
         loft([(1.36, 3.42, 0.16, 0.11), (1.52, 3.36, 0.22, 0.145), (1.72, 3.1, 0.18, 0.12), (1.9, 2.82, 0.12, 0.09), (1.97, 2.7, 0.10, 0.08)], b),  # head
         loft([(0.62, 2.62, 0.10, 0.05), (0.95, 3.0, 0.13, 0.06), (1.22, 3.42, 0.12, 0.06), (1.42, 3.58, 0.05, 0.04)], b, 8),                # mane
         loft([(-1.38, 2.2, 0.08, 0.08), (-1.62, 2.1, 0.14, 0.12), (-1.72, 1.55, 0.17, 0.15), (-1.70, 0.9, 0.16, 0.14), (-1.66, 0.38, 0.05, 0.05)], b)]  # tail
    for sz in (-1, 1):
        h.append(cyl(0.05, 0.01, 0.17, b, 5).T(1.42, 3.52, sz * 0.09))                                                               # ears
    legs = [  # (z, path of the leg: x, y, half-depth, half-width)
        (0.27, [(0.82, 1.75, 0.24, 0.17), (0.86, 1.1, 0.12, 0.10), (0.84, 0.95, 0.12, 0.10), (0.84, 0.3, 0.07, 0.07), (0.88, 0.14, 0.09, 0.08), (0.92, 0.0, 0.13, 0.11)]),
        (-0.27, [(0.86, 1.8, 0.24, 0.17), (1.22, 1.42, 0.14, 0.11), (1.5, 1.32, 0.12, 0.10), (1.5, 0.95, 0.075, 0.07), (1.34, 0.68, 0.08, 0.08), (1.22, 0.58, 0.12, 0.11)]),
        (0.29, [(-1.05, 1.75, 0.38, 0.20), (-0.92, 1.2, 0.20, 0.13), (-1.18, 0.86, 0.12, 0.09), (-1.12, 0.32, 0.075, 0.07), (-1.04, 0.14, 0.09, 0.08), (-0.98, 0.0, 0.13, 0.11)]),
        (-0.29, [(-1.05, 1.75, 0.38, 0.20), (-1.12, 1.2, 0.20, 0.13), (-1.48, 0.88, 0.12, 0.09), (-1.48, 0.32, 0.075, 0.07), (-1.42, 0.14, 0.09, 0.08), (-1.36, 0.0, 0.13, 0.11)])]
    h += [loft(p, b, 8).T(0, 0, z) for z, p in legs]
    r = [B(-0.55, 0.42, 1.75, 2.42, -0.56, 0.56, b),                                                                                  # saddle cloth
         loft([(-0.08, 2.35, 0.30, 0.30), (-0.05, 2.62, 0.22, 0.26), (-0.02, 2.95, 0.24, 0.31), (0.0, 3.16, 0.16, 0.26), (0.02, 3.24, 0.09, 0.10)], b),   # torso
         loft([(-0.22, 3.12, 0.10, 0.30), (-0.42, 2.75, 0.10, 0.36), (-0.6, 2.4, 0.08, 0.40), (-0.72, 2.2, 0.03, 0.40)], b, 10),              # cape
         cyl(0.24, 0.24, 0.08, b, 12).T(0.03, 3.22, 0), sphere(0.165, b, 10, 6).T(0.05, 3.44, 0),                                     # ruff, head
         cyl(0.27, 0.25, 0.05, b, 12).T(0.05, 3.53, 0), cyl(0.17, 0.13, 0.2, b, 10).T(0.04, 3.56, 0),                                 # hat
         tube([(0.02, 3.08, 0.30), (0.28, 2.85, 0.44), (0.62, 3.0, 0.36)], 0.075, b, 7),                                               # right arm, forward
         cyl(0.035, 0.035, 0.95, b, 6).R(0, 0, -0.35).T(0.5, 2.7, 0.36),                                                               # the baton
         tube([(0.02, 3.08, -0.30), (0.12, 2.75, -0.42), (0.5, 2.62, -0.2)], 0.075, b, 7)]
    for sz in (-1, 1):                                                                                                                # legs, boots
        r += [tube([(-0.05, 2.38, sz * 0.3), (0.38, 2.12, sz * 0.56), (0.42, 1.62, sz * 0.6), (0.38, 1.3, sz * 0.6)], 0.11, b, 8),
              B(0.3, 0.62, 1.2, 1.32, sz * 0.6 - 0.07, sz * 0.6 + 0.07, b)]
    return merge(out + [merge(h + r).S(1.18).T(0, 3.75, 0)]).T(cx, 0, cz)


def lamp(u, w):
    """One of the four big lampposts (photo): two round stone steps to sit on, a moulded cast-iron column and a head
    of four scrolled arms with lanterns and a fifth on top, about 8 m."""
    x, z = at(u, w)
    GL = (0.93, 0.90, 0.80)

    def lantern(y):
        return [cyl(0.15, 0.27, 0.62, GL, seg=6).T(0, y, 0), cyl(0.33, 0.05, 0.3, IRON, seg=6).T(0, y + 0.62, 0),
                cyl(0.05, 0.02, 0.2, IRON, seg=5).T(0, y + 0.92, 0), cyl(0.05, 0.17, 0.14, IRON, seg=6).T(0, y - 0.14, 0)]

    out = [cyl(2.0, 2.0, 0.38, GRANITE_D, seg=24), cyl(1.35, 1.35, 0.45, GRANITE, seg=20).T(0, 0.38, 0),
           lathe([(0.55, 0.83), (0.55, 1.1), (0.36, 1.25), (0.30, 1.9), (0.38, 2.0), (0.2, 2.15), (0.14, 5.4), (0.22, 5.5), (0.22, 5.65), (0.09, 5.8), (0.07, 6.7)], IRON, 10)]
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        ex, ez = math.cos(a), math.sin(a)
        out.append(tube([(0, 5.55, 0), (ex * 0.45, 5.35, ez * 0.45), (ex * 0.95, 5.55, ez * 0.95), (ex * 1.15, 5.95, ez * 1.15)], 0.045, IRON, 5))
        out += [m.T(ex * 1.15, 0, ez * 1.15) for m in lantern(6.05)]
    return merge(out + lantern(6.8)).T(x, 0, z)


# Groups of terrace parasols seen on the orthophoto: (u0, u1, w0, w1) in metres from the statue (east, south)
TERRACES = [(-60, -48, -37, -30.5), (-46, -39.5, -37, -30.5), (-39, -21.5, -37, -30.5), (36, 41.5, -42, -36.5),
            (45.5, 56, -42, -36.5),
            (-59, -46, -19.5, -8.5), (-58, -45, -5, 6), (-57.5, -45.5, 8.5, 30),
            (45.5, 58, -27, -20.5), (45.5, 58, -20.5, -9.5), (46, 58.5, -8, 2.5), (47, 59, 3, 15.5), (48, 59, 15.5, 21.5),
            (-55.5, -28.5, 27.5, 37), (-18.5, -8, 27.5, 37), (23.5, 57.5, 27.5, 37)]


def terraces():
    """Café terraces against the porticoes: large square white parasols in the groups of the orthophoto, a table
    and chairs under each (illustrative: they change with the season)."""
    out = []
    for u0, u1, w0, w1 in TERRACES:
        nu, nw = max(1, round((u1 - u0) / 5.6)), max(1, round((w1 - w0) / 5.6))
        su, sw = (u1 - u0) / nu, (w1 - w0) / nw
        for i in range(nu):
            for j in range(nw):
                u, w = u0 + (i + 0.5) * su, w0 + (j + 0.5) * sw
                x, z = at(u, w)
                half = min(su, sw) / 2 - 0.15
                out += [cyl(0.06, 0.06, 2.9, TABLE, seg=4, caps=False).T(x, 0, z),
                        cyl(half * 1.414, 0.05, 0.5, PARASOL, seg=4).R(0, math.pi / 4, 0).T(x, 2.55, z),   # canopy
                        cyl(half * 1.414, half * 1.414, 0.12, PARASOL, seg=4, caps=False).R(0, math.pi / 4, 0).T(x, 2.43, z)]
                for dx, dz in ((-1.2, -1.1), (1.2, 1.1)):
                    tx, tz = x + dx, z + dz
                    out += [cyl(0.4, 0.4, 0.05, TABLE, seg=6).T(tx, 0.72, tz), cyl(0.05, 0.05, 0.72, TABLE, seg=3, caps=False).T(tx, 0, tz),
                            B(tx - 0.8, tx - 0.4, 0, 0.45, tz - 0.2, tz + 0.2, TABLE), B(tx + 0.4, tx + 0.8, 0, 0.45, tz - 0.2, tz + 0.2, TABLE)]
    return merge(out)


def square():
    """The paving of 1961 (orthophoto): granite fields, light limestone bands, a grid of dark porphyry bands; the
    four lampposts and the two grilles of the car park."""
    # the slab, its top in a grid: Offlined tells by the vertices what is ground, and in one big quad the corner over the
    # slope of Cuchilleros spoilt half of the square at night
    slab = extrude(offset_quad(PD), -0.8, 0.0, PAVE_D, top_c=PAVE)
    slab.f = slab.f[np.ptp(slab.v[slab.f][:, :, 1], axis=1) > 0.1]
    q0, q1, q2, q3 = (np.array(p, float) for p in offset_quad(PD))
    nu, nw = 12, 9
    V = [(q0 * (1 - i / nu) + q1 * (i / nu)) * (1 - j / nw) + (q3 * (1 - i / nu) + q2 * (i / nu)) * (j / nw) for j in range(nw + 1) for i in range(nu + 1)]
    F_ = [t for j in range(nw) for i in range(nu) for k in [j * (nu + 1) + i] for t in ((k, k + nu + 1, k + 1), (k + 1, k + nu + 1, k + nu + 2))]
    out = [slab, Mesh([(x, 0.0, z) for x, z in V], F_, PAVE)]
    U, Wd = 60.2, 42.0                                             # half-size of the open square from the statue
    def band(u0, u1, w0, w1, y, c):
        P = [at(u0, w0), at(u1, w0), at(u1, w1), at(u0, w1)]
        out.append(cap(P if ring_area(P) > 0 else P[::-1], y, c))
    for k in range(-3, 4):                                         # light bands, halfway (and through the statue)
        band(k * 16.3 - 0.6, k * 16.3 + 0.6, -Wd, Wd, 0.008, PAVE_L)
        band(-U, U, k * 11.5 - 0.6, k * 11.5 + 0.6, 0.009, PAVE_L)
    for k in range(-4, 4):                                         # dark bands, between them (±8.15 … ±57.05)
        u = (k + 0.5) * 16.3
        if abs(u) < U:
            band(u - 1.35, u + 1.35, -Wd, Wd, 0.014, PAVE_D)
    for k in range(-4, 4):
        w = (k + 0.5) * 11.5
        if abs(w) < Wd:
            band(-U, U, w - 1.4, w + 1.4, 0.015, PAVE_D)
    band(1.2, 7.8, 12.05, 15.55, 0.02, GRILLE)                    # the car park's grilles (orthophoto)
    band(25.45, 31.75, 11.95, 15.45, 0.02, GRILLE)
    for u in (-24.45, 24.45):
        for w in (-17.25, 17.25):
            out.append(lamp(u, w))
    return merge(out)


# ── Footprint: the whole outline, the square included (its floor is part of the model now) ─
def footprint():
    outer = [tuple(p) for p in DATA["fp"]]
    if ring_area(outer) < 0:
        outer = outer[::-1]
    return [[round(x, 2), round(z, 2)] for x, z in outer]


def finishes(m):
    """Splits the model by finish: smooth plaster (warm-coloured walls), slate (its two greys) and the rest (granite,
    tiles, paving…), which the app dresses each in its own way (docs/MODEL_SPEC.md)."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    ny = np.abs(n[:, 1]) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)
    col = m.c[m.f[:, 0]]
    sl = np.zeros(len(m.f), bool)
    for k in (SLATE, SLATE_D):
        sl |= np.linalg.norm(col - np.array(k), axis=1) < 0.05
    sl &= ny > 0.2
    pl = ~sl & (ny < 0.3) & (col[:, 0] > 1.22 * col[:, 2]) & (col[:, 0] > 0.45)
    out = []
    for sel in (~sl & ~pl, pl, sl):
        f = m.f[sel]
        u, inv = np.unique(f, return_inverse=True)
        out.append(Mesh(m.v[u], inv.reshape(-1, 3), m.c[u]))
    return out


def main():
    out = ROOT / "models" / "Q1123493"
    out.mkdir(parents=True, exist_ok=True)
    parts, gilt = [], []
    for s in SIDES:
        m, g = side_range(s)
        parts.append(m)
        if g is not None:
            gilt.append(g)
    parts.append(roofs())
    parts.append(houses())
    parts += [square(), statue(), terraces()]
    stone = merge(parts)
    gold = merge(gilt)
    for m in (stone, gold):
        sel = np.isclose(m.v[:, 1], F)
        if sel.any():
            m.v[sel, 1] = found(m.v[sel, 0], m.v[sel, 2])
    stone, plaster, slate = finishes(stone)
    tris, size = write_glb(out / "model.glb", [("slate", slate, {"material": "slate"}), ("plaza_mayor", stone),
                                               ("plaster", plaster, {"material": "plaster"}), ("gilt", gold, {"material": "gilt"})],
                           roughness=0.9, materials={"gilt": METAL, "plaster": {"metallic": 0.0, "roughness": 0.95},
                                                     "slate": {"metallic": 0.0, "roughness": 0.75}})
    allv = np.vstack([stone.v, plaster.v, slate.v])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")
    meta = out / "meta.json"
    if meta.exists():                                     # keep the footprint of meta.json in step with the plan
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["footprint"] = footprint()
        mj["triangles"] = tris
        meta.write_text(json.dumps(mj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"meta.json: footprint {len(mj['footprint'])} points, triangles {tris}")


if __name__ == "__main__":
    main()
