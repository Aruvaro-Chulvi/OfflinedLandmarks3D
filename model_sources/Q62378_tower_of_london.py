"""
Tower of London (Q62378), London — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The castle: the White Tower begun by William the Conqueror (c. 1078, finished c. 1100), the inner ward of
Richard I and Henry III (1190s–1270s), the outer ward, St Thomas's Tower and Tower Wharf of Edward I
(1275–1285); the Waterloo Block (1845), the Chapel of St Peter ad Vincula (1519–1520), the Queen's House
(c. 1540). Public domain (see meta.json "rights").

Measurements (see meta.json for the sources):
- OpenStreetMap: the White Tower (way 369135772, relation 12604832) and its building:parts — the main body,
  30.4 m east–west (36.7 m with the apse of St John's Chapel) × 35.4 m north–south, three square corner
  turrets (north-west, south-west, south-east) and the round one at the north-east; the 13 towers of the inner
  curtain (Bell, Beauchamp, Devereux, Flint, Bowyer, Brick, Martin, Constable, Broad Arrow, Salt, Lanthorn,
  Wakefield, Bloody) and its wall segments; the outer curtain (way 509001534, its outer face), Legge's Mount,
  Brass Mount and the North Bastion, the casemates; the Byward and Middle Towers, St Thomas's Tower (Traitors'
  Gate), the Cradle, Well and Develin Towers; the Waterloo Block, the Royal Fusiliers' headquarters, the Chapel of
  St Peter ad Vincula, the Queen's House and the houses on Tower Green, the New Armouries and the Hospital Block,
  with their heights and roof shapes where mapped; the lawns, the moat («The Ditch», way 370870752), its
  retaining walls, the river edge of Tower Wharf (way 256565162) and the mapped trees.
- The White Tower measured on the south elevation by F. Nash, engraved by J. Basire (Society of Antiquaries,
  1815, with a scale in feet): the merlons 27.8 m above the ground on the south (Wikipedia: 27 m at the southern
  battlements), the crenels 26.5 m, the turrets 32.9 m to their cornice, the lead cupolas to ~38 m and the
  weather vanes to ~41 m; four pilaster buttresses between the corners, two rows of round-headed windows and the
  arcade of the gallery of the upper floor. The cupolas' ogee shape and the vanes from a 2020s photograph of the
  south front (Commons, «White Tower, Tower of London, viewed from the south.jpg»).
- Estimated from photographs (±15 %): the inner curtain 9 m above its ward and its towers 14–15 m (where OSM
  gives no height); the outer curtain 4.2 m above the outer ward; the ground levels (below).

Ground (tools/terrain.py, Terrain Tiles 5.9 m, and photographs): y = 0 is the ground at the White Tower, 9.6 m
above sea level. The inner ward slopes from +2.3 m on the north (Waterloo Block) to −2 m on the south; Water Lane
(the outer ward on the river side) and the Byward entrance are at −3.4…−4.2 m, Tower Wharf at −4.6 m, the
grassed moat at −6.3 m and Tower Hill above the north counterscarp at about +2 m. meta.json "ground": "keep".

Axes (docs/MODEL_SPEC.md): +Y up, the south front of the White Tower (towards the Thames, heading 184.3°) faces
+Z, +X points east (94.3°). Origin on the ground at the centre of the White Tower.

    python model_sources/Q62378_tower_of_london.py   -> models/Q62378/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, tube, cap, walls, extrude, offset, ring_area,  # noqa: E402
                     triangulate, fbm, noise3, crumple, sstep)
import archkit as A  # noqa: E402
from archkit import at, side, op  # noqa: E402

rng = np.random.default_rng(1078)

RAG = (0.70, 0.65, 0.545)          # Kentish ragstone of the curtains and towers
RAG_D = (0.60, 0.565, 0.49)        # foundations, lower courses
WT = (0.735, 0.685, 0.585)           # the White Tower (ragstone, much renewed)
PORT = (0.87, 0.85, 0.785)          # Portland / Caen dressings: quoins, pilasters, copings
PALE = (0.84, 0.80, 0.69)          # Waterloo Block and Fusiliers (Gothic Revival stone)
BRICK = (0.60, 0.35, 0.26)
RENDER = (0.86, 0.84, 0.78)        # timber-framed houses (plaster between the beams)
TILE = (0.56, 0.31, 0.23)
LEAD = (0.50, 0.52, 0.54)
SLATE = (0.42, 0.43, 0.46)
DARK = (0.10, 0.10, 0.11)
WOOD = (0.36, 0.25, 0.16)
GRASS = (0.40, 0.55, 0.26)
GRASS_D = (0.36, 0.50, 0.24)
PAVE = (0.70, 0.67, 0.60)          # setts, gravel and flagstones
WHARF = (0.66, 0.64, 0.60)
GILT = (0.80, 0.64, 0.25)
IRON = (0.12, 0.12, 0.13)
LEAF = (0.27, 0.40, 0.17)
BARK = (0.40, 0.34, 0.27)
BEAM = (0.16, 0.13, 0.11)          # tarred timbers of the houses on Tower Green
WHITE = (0.90, 0.89, 0.85)
# material by colour: rubble ragstone, dressed stone, lead, slate, tiles…
MAT = {RAG: "rubble", RAG_D: "rubble", WT: "rubble", PORT: "stone", PALE: "rough_ashlar", BRICK: "brick", RENDER: "plaster", TILE: "teja",
       LEAD: "lead", SLATE: "slate", DARK: "glass", WOOD: "wood", GRASS: "suelo", GRASS_D: "suelo", PAVE: "suelo", WHARF: "suelo", GILT: "gilt",
       IRON: "hierro"}


def emit(ms, mat=None):
    """Hand meshkit pieces to archkit, each in the material of its colour."""
    for m in ms:
        if len(m.f):
            c = np.round(np.asarray(m.c)[0], 3)
            A.mesh(mat or MAT.get(tuple(float(v) for v in c), "stone"), m)


D = json.loads(r"""{"369135772":{"p":[[10.3,-17.8],[10.7,-18.7],[11.3,-19.4],[11.9,-19.8],[12.5,-20.1],[13.5,-20.3],[14.6,-20.1],[15.4,-19.8],[16.0,-19.3],[16.4,-18.8],[16.8,-18.2],[17.0,-17.6],[17.1,-17.0],[16.9,-15.9],[16.7,-15.2],[16.2,-14.6],[15.6,-14.0],[15.0,-13.7],[15.0,-11.9],[14.7,-11.9],[14.3,4.9],[16.1,5.3],[18.1,6.8],[19.4,8.9],[19.9,11.3],[19.3,13.7],[17.9,15.7],[15.8,17.0],[15.1,17.2],[15.1,18.0],[10.6,18.0],[10.6,17.7],[-12.4,17.3],[-12.5,18.0],[-17.5,17.8],[-17.3,12.8],[-16.7,12.8],[-15.8,-14.0],[-16.5,-14.1],[-16.3,-19.1],[-11.2,-19.0],[-11.2,-18.2]],"t":{"building":"castle","name":"White Tower","roof:material":"metal"}},"932808903":{"p":[[-15.6,-18.2],[14.8,-17.7],[14.3,4.9],[16.1,5.3],[18.1,6.8],[19.4,8.9],[19.9,11.3],[19.3,13.7],[17.9,15.7],[15.8,17.0],[13.2,17.7],[-16.8,17.2]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"22","roof:material":"metal"}},"932980667":{"p":[[10.4,-17.3],[-15.1,-17.7],[-16.3,16.7],[13.2,17.2],[15.6,16.6],[17.5,15.3],[18.8,13.5],[19.4,11.3],[19.0,9.1],[17.8,7.1],[16.0,5.8],[13.7,5.3],[14.2,-12.4],[14.5,-12.4],[14.5,-13.8],[15.0,-13.8],[15.0,-11.9],[14.7,-11.9],[14.3,4.9],[16.1,5.3],[18.1,6.8],[19.4,8.9],[19.9,11.3],[19.3,13.7],[17.9,15.7],[15.8,17.0],[13.2,17.7],[-16.8,17.2],[-15.6,-18.2],[10.5,-17.8]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"23","min_height":"22","roof:material":"metal"}},"717251841":{"p":[[-17.5,17.8],[-17.3,12.8],[-12.3,13.0],[-12.5,18.0]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"32","roof:height":"2","roof:material":"copper","roof:shape":"pyramidal"}},"717251842":{"p":[[10.3,-17.8],[10.7,-18.7],[11.3,-19.4],[11.9,-19.8],[12.5,-20.1],[13.5,-20.3],[14.6,-20.1],[15.4,-19.8],[16.0,-19.3],[16.4,-18.8],[16.8,-18.2],[17.0,-17.6],[17.1,-17.0],[16.9,-15.9],[16.7,-15.2],[16.2,-14.6],[15.6,-14.0],[14.9,-13.6],[14.2,-13.4],[13.2,-13.3],[11.8,-13.8],[10.7,-14.8],[10.2,-16.2]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"35","roof:height":"4","roof:material":"copper","roof:shape":"dome"}},"717251843":{"p":[[-16.5,-14.1],[-16.3,-19.1],[-11.2,-19.0],[-11.4,-13.9]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"32","roof:height":"2","roof:material":"copper","roof:shape":"pyramidal"}},"717251844":{"p":[[10.6,18.0],[10.7,13.6],[15.2,13.7],[15.1,18.0]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"32","roof:height":"2","roof:material":"copper","roof:shape":"pyramidal"}},"369135775":{"p":[[-12.1,20.0],[-12.1,17.3],[-9.1,17.4],[-9.1,18.0],[-5.9,18.1],[-5.9,17.5],[-4.0,17.5],[-4.0,18.0],[-0.7,18.1],[1.5,18.1],[1.5,20.3],[4.8,20.4],[4.8,21.4],[4.8,22.6],[-0.8,22.5],[-0.7,20.3],[-4.0,20.2]],"t":{"building":"stairway","building:material":"wood"}},"932980673":{"p":[[1.5,20.3],[4.8,20.4],[4.8,21.4],[4.8,22.6],[1.4,22.5]],"t":{"building:material":"wood","building:part":"yes","height":"2","roof:height":"2","roof:material":"wood","roof:shape":"skillion"}},"932980674":{"p":[[-4.0,18.0],[-0.7,18.1],[-0.7,20.3],[-4.0,20.2]],"t":{"building:material":"wood","building:part":"yes","height":"4","roof:height":"2","roof:material":"wood","roof:shape":"skillion"}},"932980675":{"p":[[-9.1,18.0],[-5.9,18.1],[-5.9,20.1],[-9.1,20.1]],"t":{"building:material":"wood","building:part":"yes","height":"6","roof:height":"2","roof:material":"wood","roof:shape":"skillion"}},"932980676":{"p":[[-0.8,22.5],[-0.7,18.1],[1.5,18.1],[1.4,22.5]],"t":{"building:material":"wood","building:part":"yes","height":"2","roof:material":"wood"}},"932980677":{"p":[[-5.9,17.5],[-4.0,17.5],[-4.0,20.2],[-5.9,20.1]],"t":{"building:material":"wood","building:part":"yes","height":"4","roof:material":"wood"}},"932980678":{"p":[[-12.1,17.3],[-9.1,17.4],[-9.1,20.1],[-12.1,20.0]],"t":{"building:material":"wood","building:part":"yes","height":"6","roof:material":"wood"}},"369135027":{"p":[[-103.3,42.9],[-107.1,41.1],[-108.5,37.1],[-106.7,33.3],[-102.7,31.9],[-101.6,32.2],[-98.7,32.9],[-95.6,33.6],[-97.7,40.1],[-98.5,39.9],[-99.1,41.1],[-99.3,41.5]],"t":{"building":"castle","building:colour":"#dfd8bf","name":"Bell Tower"}},"369135026":{"p":[[-88.6,-23.9],[-87.3,-28.4],[-83.2,-27.3],[-85.0,-20.3],[-85.2,-19.4],[-86.8,-13.1],[-88.0,-8.4],[-91.8,-9.4],[-91.0,-12.4],[-93.3,-13.5],[-94.8,-15.2],[-95.5,-17.4],[-95.4,-19.7],[-94.4,-21.8],[-92.7,-23.3],[-90.5,-24.0]],"t":{"building":"yes","building:colour":"#dfd8bf","building:levels":"4","building:material":"stone","name":"Beauchamp Tower"}},"369143424":{"p":[[-67.3,-71.5],[-67.6,-73.1],[-68.4,-75.2],[-69.9,-77.0],[-72.0,-78.0],[-74.2,-78.1],[-76.4,-77.3],[-78.1,-75.8],[-79.1,-73.8],[-79.3,-71.5],[-78.5,-69.3],[-77.0,-67.6],[-75.0,-66.6],[-72.7,-66.5],[-68.9,-67.0],[-63.9,-67.9],[-64.6,-71.9]],"t":{"building":"castle","building:colour":"#dfd8bf","building:levels":"3","building:material":"stone","name":"Devereux Tower"}},"369143087":{"p":[[-26.1,-79.3],[-26.7,-80.4],[-27.6,-81.6],[-29.0,-82.7],[-30.8,-83.2],[-32.4,-83.3],[-34.2,-82.8],[-36.0,-81.7],[-37.1,-80.1],[-37.7,-78.6],[-37.8,-77.0],[-37.7,-75.9],[-36.9,-71.3],[-24.8,-73.3],[-25.6,-78.0]],"t":{"building":"castle","building:colour":"#dfd8bf","building:levels":"3","building:material":"stone","name":"Flint Tower"}},"369143068":{"p":[[11.8,-87.4],[12.2,-86.1],[12.4,-84.7],[12.6,-82.7],[12.9,-79.5],[13.1,-78.2],[9.4,-77.8],[9.2,-79.5],[2.9,-78.6],[2.4,-82.5],[2.1,-84.5],[2.3,-85.9],[2.7,-87.1],[3.5,-88.3],[4.5,-89.2],[5.7,-89.8],[7.2,-90.1],[8.4,-90.0],[9.5,-89.6],[10.7,-88.9],[11.3,-88.2]],"t":{"building":"castle","building:colour":"#dfd8bf","building:levels":"3","building:material":"stone","name":"Bowyer Tower"}},"369142725":{"p":[[43.0,-72.6],[43.9,-76.0],[44.6,-79.1],[44.8,-80.7],[44.4,-82.7],[44.0,-84.0],[43.3,-85.0],[42.1,-86.0],[40.3,-86.6],[38.5,-86.6],[36.9,-86.0],[35.8,-85.0],[34.7,-83.6],[33.9,-81.6],[33.3,-78.2],[32.6,-75.1],[33.4,-74.8],[33.3,-74.6],[42.2,-72.5],[42.3,-72.8]],"t":{"building":"castle","building:colour":"#dfd8bf","building:levels":"3","building:material":"stone","name":"Brick Tower"}},"369142726":{"p":[[64.2,-67.7],[64.5,-62.8],[67.9,-63.1],[67.7,-65.5],[70.0,-65.3],[72.1,-66.0],[73.8,-67.6],[74.9,-69.6],[75.0,-71.9],[74.2,-74.1],[72.7,-75.8],[70.7,-76.8],[68.4,-76.9],[66.2,-76.2],[64.5,-74.7],[63.5,-72.6],[63.4,-71.7],[62.1,-71.9],[61.3,-68.4]],"t":{"building":"castle","building:colour":"#dfd8bf","building:levels":"3","building:material":"stone","name":"Martin Tower"}},"369139029":{"p":[[71.5,-33.6],[72.6,-33.4],[73.6,-32.9],[74.5,-32.2],[75.1,-31.3],[75.5,-30.2],[75.7,-29.1],[75.6,-28.0],[75.3,-27.0],[74.7,-26.1],[73.9,-25.3],[73.0,-24.7],[71.9,-24.4],[70.4,-24.3],[67.2,-24.1],[67.0,-24.1],[66.5,-33.4],[70.0,-33.7]],"t":{"building":"castle","building:colour":"#dfd8bf","building:levels":"3","building:material":"stone","name":"Constable Tower"}},"369139028":{"p":[[72.8,7.2],[73.9,7.1],[75.1,7.3],[76.0,7.7],[76.8,8.3],[77.5,9.1],[77.9,10.0],[78.2,11.0],[78.1,12.1],[77.8,13.1],[77.2,14.0],[76.5,14.7],[75.6,15.1],[74.6,15.3],[73.7,15.4],[73.8,17.0],[70.7,17.2],[70.5,13.8],[70.0,6.7],[72.8,6.5]],"t":{"building":"castle","building:colour":"#dfd8bf","building:levels":"3","building:material":"stone","name":"Broad Arrow Tower"}},"933937198":{"p":[[71.6,65.2],[73.9,64.5],[77.4,64.2],[77.3,62.5],[78.2,62.6],[79.2,63.0],[80.2,63.7],[80.9,64.5],[81.4,65.5],[81.7,66.5],[81.7,67.5],[81.5,68.6],[81.0,69.5],[80.3,70.4],[79.5,71.0],[78.5,71.4],[77.5,71.6],[76.4,71.6],[75.4,71.3],[74.5,70.8],[73.6,69.9],[73.2,68.8],[73.0,67.5],[72.1,67.8]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"16","roof:colour":"grey"}},"933937199":{"p":[[73.6,60.4],[77.1,60.1],[77.4,64.2],[73.9,64.5]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"19.5","roof:colour":"grey"}},"933937201":{"p":[[28.8,81.0],[27.9,81.7],[26.8,82.2],[25.6,82.4],[24.0,82.3],[23.2,82.1],[22.5,81.7],[21.3,80.8],[20.8,80.1],[20.4,79.5],[20.1,78.7],[19.9,78.0],[19.9,77.2],[19.9,76.4],[20.1,75.7],[20.4,74.9],[20.8,74.2],[21.2,73.5],[21.9,73.0],[22.5,72.5],[24.0,71.9],[25.6,71.8],[27.1,72.2],[28.2,72.7],[29.1,73.5],[29.6,74.6],[30.2,75.6],[30.5,77.2],[30.5,77.9],[30.3,78.8],[30.0,79.5],[29.6,80.1]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"18","roof:colour":"grey"}},"933937200":{"p":[[25.9,73.1],[24.6,73.4],[23.6,72.7],[23.5,72.2],[23.3,71.4],[24.0,70.4],[25.2,70.1],[26.3,70.8],[26.6,72.0]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"22","roof:colour":"grey"}},"369135029":{"p":[[-41.8,51.7],[-40.1,51.2],[-38.2,51.0],[-36.7,51.3],[-35.4,51.9],[-34.2,52.6],[-33.4,53.3],[-32.3,54.8],[-31.6,56.5],[-31.5,57.1],[-29.2,57.7],[-30.2,60.7],[-31.5,60.2],[-32.2,61.8],[-33.3,63.4],[-34.1,64.1],[-34.7,64.6],[-35.6,65.1],[-36.5,65.5],[-38.4,65.8],[-39.3,65.7],[-40.3,65.7],[-41.5,65.2],[-42.1,65.0],[-43.7,63.9],[-44.9,62.5],[-45.8,60.8],[-46.1,59.0],[-46.1,58.1],[-46.0,57.2],[-45.5,55.5],[-44.6,53.9],[-43.4,52.6]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"12","name":"Wakefield Tower","roof:colour":"grey"}},"933937202":{"p":[[-42.9,46.8],[-46.8,57.9],[-54.9,55.1],[-51.0,44.0]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"12","roof:colour":"grey"}},"933937203":{"p":[[-46.7,55.7],[-47.5,55.5],[-48.0,54.7],[-47.7,53.9],[-46.9,53.5],[-46.1,53.7],[-45.7,54.5],[-46.0,55.3]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"15","min_height":"12","roof:colour":"grey"}},"369135044":{"p":[[-98.5,39.9],[-99.1,41.1],[-54.9,55.1],[-54.5,54.0],[-78.8,46.2],[-83.3,44.8],[-87.8,43.4],[-97.7,40.1]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369135032":{"p":[[-89.9,-2.3],[-90.7,-2.5],[-91.7,1.5],[-90.9,1.7],[-91.5,3.9],[-92.8,9.0],[-97.9,29.7],[-98.7,32.9],[-101.6,32.2],[-91.8,-9.4],[-88.4,-8.5],[-89.1,-5.7]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369143426":{"p":[[-81.4,-50.1],[-76.4,-67.3],[-75.0,-66.6],[-73.9,-66.5],[-78.8,-50.2]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369143427":{"p":[[-37.1,-72.4],[-37.7,-75.9],[-64.5,-71.6],[-63.9,-68.0],[-56.8,-69.2]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369143089":{"p":[[-25.6,-77.8],[2.4,-82.5],[2.9,-78.6],[-24.9,-74.0]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369143069":{"p":[[32.6,-75.1],[12.9,-79.5],[12.6,-82.7],[33.3,-78.2]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369142727":{"p":[[61.3,-68.4],[43.0,-72.6],[43.9,-76.0],[62.1,-71.9]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369142729":{"p":[[66.5,-33.4],[66.5,-33.5],[65.9,-42.8],[64.5,-62.8],[67.9,-63.1],[70.0,-33.7]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369139031":{"p":[[67.2,-24.1],[70.4,-24.3],[72.8,6.5],[70.0,6.7]],"t":{"building":"castle","building:material":"stone","height":"6"}},"369139034":{"p":[[70.7,17.2],[73.8,17.0],[77.2,60.0],[74.2,60.2],[74.0,57.4]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369139035":{"p":[[30.2,75.6],[29.6,74.6],[29.1,73.5],[46.3,70.1],[47.2,69.9],[71.6,65.2],[72.1,67.8],[47.9,72.5],[30.4,76.0]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"369135042":{"p":[[-29.2,57.7],[-9.7,63.8],[21.2,73.5],[20.8,74.2],[20.4,74.9],[20.1,75.7],[20.0,76.0],[16.7,74.9],[-10.7,66.6],[-30.2,60.7]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6"}},"509001534":{"p":[[-123.9,30.1],[-121.2,21.0],[-117.0,6.7],[-106.9,-27.5],[-91.2,-80.7],[-91.6,-82.7],[-91.9,-84.8],[-92.0,-86.8],[-91.7,-89.2],[-90.8,-91.1],[-89.6,-93.2],[-88.0,-94.7],[-86.1,-95.8],[-84.2,-96.5],[-82.2,-97.1],[-80.2,-97.2],[-78.2,-97.0],[-76.1,-96.6],[10.4,-115.3],[17.5,-116.8],[24.2,-114.5],[79.2,-95.6],[81.8,-93.7],[84.5,-94.8],[86.9,-95.7],[89.5,-95.9],[92.3,-95.4],[94.7,-94.4],[97.1,-92.9],[99.2,-90.7],[100.5,-88.4],[101.4,-86.3],[102.0,-84.1],[102.3,-82.1],[102.2,-79.6],[101.7,-77.5],[100.8,-75.5],[99.9,-74.1],[98.5,-72.7],[96.9,-71.5],[94.8,-70.5],[95.1,-40.4],[99.0,-40.6],[99.1,-36.9],[95.1,-36.7],[96.3,79.5],[96.5,88.8],[105.2,88.6],[105.3,93.4],[95.8,93.6],[86.1,93.7],[83.1,93.8],[83.2,96.4],[78.5,96.5],[78.4,93.9],[57.9,94.2],[54.6,94.3],[56.2,94.2],[54.4,94.2],[44.5,94.4],[43.0,94.4],[43.0,96.9],[37.7,97.0],[37.7,94.4],[31.5,94.5],[-40.3,73.0],[-40.9,74.9],[-41.6,74.7],[-43.9,81.9],[-43.4,82.3],[-43.1,82.8],[-42.9,83.3],[-42.8,83.9],[-42.9,84.4],[-43.1,85.0],[-43.5,85.4],[-44.0,85.8],[-44.5,86.0],[-45.0,86.1],[-45.6,86.0],[-46.1,85.8],[-46.6,85.5],[-47.0,85.1],[-47.2,84.6],[-47.4,84.0],[-47.4,83.5],[-57.5,80.4],[-68.0,77.3],[-68.3,77.7],[-68.8,78.0],[-69.3,78.2],[-69.8,78.3],[-70.3,78.3],[-70.8,78.1],[-71.3,77.8],[-71.7,77.4],[-71.9,76.9],[-72.0,76.4],[-72.0,75.8],[-71.9,75.3],[-71.6,74.8],[-71.2,74.4],[-70.7,74.1],[-70.2,73.9],[-69.6,73.9],[-69.0,74.1],[-65.9,64.1],[-103.8,52.3],[-117.8,48.0],[-118.7,51.4],[-122.7,53.7],[-124.5,49.6],[-123.6,46.3],[-126.9,45.3],[-128.0,46.9],[-129.8,47.6],[-131.7,47.5],[-133.3,46.3],[-134.1,44.6],[-133.9,42.6],[-132.8,41.1],[-131.0,40.2],[-129.1,40.4],[-127.8,36.2],[-129.4,35.1],[-130.2,33.3],[-130.0,31.4],[-128.8,29.8],[-127.1,29.0],[-125.1,29.2]],"t":{}},"193463786":{"p":[[-76.1,-96.6],[-75.6,-94.4],[-74.2,-88.9],[-79.8,-85.0],[-82.6,-78.2],[-91.2,-80.7],[-91.6,-82.7],[-91.9,-84.8],[-92.0,-86.8],[-91.7,-89.2],[-90.8,-91.1],[-89.6,-93.2],[-88.0,-94.7],[-86.1,-95.8],[-84.2,-96.5],[-82.2,-97.1],[-80.2,-97.2],[-78.2,-97.0]],"t":{"building":"yes","building:colour":"#dfd8bf","building:material":"stone","height":"10","name":"Legge's Mount"}},"925643342":{"p":[[78.3,-83.7],[81.8,-93.7],[84.5,-94.8],[86.9,-95.7],[89.5,-95.9],[92.3,-95.4],[94.7,-94.4],[97.1,-92.9],[99.2,-90.7],[100.5,-88.4],[102.0,-84.1],[102.3,-82.1],[102.2,-79.6],[101.7,-77.5],[100.8,-75.5],[99.9,-74.1],[98.5,-72.7],[96.9,-71.5],[94.8,-70.5],[92.7,-70.4],[84.7,-70.3],[84.5,-78.2]],"t":{"building":"yes","building:colour":"#dfd8bf","height":"10","name":"Brass Mount"}},"933458081":{"p":[[-118.4,32.3],[-116.8,32.8],[-119.7,41.8],[-121.2,41.4],[-120.8,40.0],[-119.5,35.9]],"t":{"building:part":"roof","height":"6","roof:material":"metal"}},"933458082":{"p":[[-122.0,41.1],[-121.2,41.4],[-119.7,41.8],[-117.0,42.6],[-117.6,44.6],[-118.6,47.8],[-122.8,46.5],[-123.6,46.3],[-122.4,42.3]],"t":{"building:part":"yes","height":"12","min_height":"6"}},"933458083":{"p":[[-123.6,34.7],[-119.5,35.9],[-120.8,40.0],[-121.2,41.4],[-121.6,42.5],[-122.4,42.3],[-125.6,41.3]],"t":{"building:material":"timber_framed","building:part":"yes","height":"12","roof:colour":"lightgrey","roof:material":"metal"}},"933458084":{"p":[[-122.0,41.1],[-121.2,41.4],[-119.7,41.8],[-117.0,42.6],[-117.6,44.6],[-118.6,47.8],[-117.8,48.0],[-118.7,51.4],[-122.7,53.7],[-124.5,49.6],[-123.6,46.3],[-122.4,42.3]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"6"}},"933458085":{"p":[[-131.7,47.5],[-133.3,46.3],[-134.1,44.6],[-133.9,42.6],[-132.8,41.1],[-131.0,40.2],[-129.1,40.4],[-127.8,36.2],[-129.3,35.1],[-130.2,33.3],[-130.0,31.4],[-128.8,29.8],[-127.1,29.0],[-125.1,29.2],[-122.8,31.0],[-118.4,32.3],[-119.5,35.9],[-123.6,34.7],[-125.6,41.3],[-122.4,42.3],[-121.6,42.5],[-122.8,46.5],[-123.6,46.3],[-126.9,45.3],[-128.0,46.8],[-129.8,47.6]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"12","roof:colour":"lightgrey","roof:material":"metal"}},"933458087":{"p":[[-159.3,18.9],[-158.2,19.2],[-159.5,23.0],[-160.1,24.9],[-160.8,27.1],[-161.9,30.4],[-165.2,29.3],[-166.2,30.9],[-167.8,31.8],[-169.6,31.7],[-171.1,30.8],[-172.0,29.2],[-171.9,27.4],[-171.0,25.8],[-169.4,25.0],[-167.6,25.0],[-166.8,22.6],[-166.1,20.5],[-167.6,19.5],[-168.5,17.9],[-168.4,16.1],[-167.5,14.6],[-165.9,13.7],[-164.1,13.8],[-162.5,14.7],[-161.7,16.3],[-161.7,18.1]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"9","roof:colour":"grey"}},"933458088":{"p":[[-165.0,25.7],[-160.8,27.1],[-161.9,30.4],[-165.2,29.3],[-166.1,29.0]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"12","min_height":"9"}},"933458089":{"p":[[-161.8,18.1],[-161.7,18.1],[-159.3,18.9],[-158.2,19.2],[-159.5,23.0],[-163.0,21.9]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"12","min_height":"9"}},"933458078":{"p":[[-65.7,63.6],[-64.1,64.1],[-63.0,64.5],[-64.0,67.8],[-65.9,67.2],[-68.5,75.9],[-45.1,83.1],[-42.5,74.4],[-41.6,74.7],[-43.9,81.9],[-43.4,82.3],[-43.1,82.8],[-42.9,83.3],[-42.8,83.9],[-42.9,84.4],[-43.1,85.0],[-43.5,85.4],[-44.0,85.8],[-44.5,86.0],[-45.0,86.1],[-45.6,86.0],[-46.1,85.8],[-46.6,85.5],[-47.0,85.1],[-47.2,84.6],[-47.4,84.0],[-47.4,83.5],[-68.0,77.3],[-68.3,77.7],[-68.8,78.0],[-69.3,78.2],[-69.8,78.3],[-70.3,78.3],[-70.8,78.1],[-71.3,77.8],[-71.7,77.4],[-71.9,76.9],[-72.0,76.4],[-72.0,75.8],[-71.9,75.3],[-71.6,74.8],[-71.2,74.4],[-70.7,74.1],[-70.2,73.9],[-69.6,73.9],[-69.0,74.1],[-65.9,64.1]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"9"}},"933458079":{"p":[[-65.9,67.2],[-45.1,73.6],[-42.5,74.4],[-45.1,83.1],[-68.5,75.9]],"t":{"building:material":"timber_framed","building:part":"yes","height":"10","min_height":"5","roof:height":"1","roof:material":"copper","roof:shape":"gabled"}},"933458080":{"p":[[-39.6,70.6],[-40.2,72.5],[-40.3,73.0],[-40.9,74.9],[-41.6,74.7],[-42.5,74.4],[-45.1,73.6],[-43.8,69.3],[-42.8,69.6],[-40.7,70.2]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"14"}},"370870746":{"p":[[-40.7,70.2],[-42.8,69.6],[-42.1,67.2],[-41.5,65.2],[-40.3,65.7],[-39.3,65.7],[-40.0,67.8]],"t":{"building":"bridge","building:colour":"#dfd8bf","building:material":"stone","height":"9","min_height":"4"}},"933937187":{"p":[[43.0,94.4],[43.0,96.9],[37.7,97.0],[37.7,94.4],[35.2,94.5],[35.2,94.0],[35.1,91.8],[35.1,90.7],[35.1,90.1],[35.5,90.0],[43.9,90.0],[44.4,90.0],[44.4,90.4],[44.5,93.8],[44.5,94.4]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"9"}},"933937188":{"p":[[35.5,94.0],[35.2,94.0],[34.6,94.0],[34.0,93.3],[34.0,92.5],[34.0,92.4],[34.6,91.8],[35.1,91.8],[35.5,91.8],[36.1,92.4],[36.1,93.3]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"13"}},"933937196":{"p":[[83.0,90.4],[83.1,93.8],[83.2,96.4],[78.5,96.5],[78.4,93.9],[78.4,93.3],[78.3,90.6],[80.2,90.5]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"8"}},"933937197":{"p":[[86.0,90.3],[86.1,93.7],[83.1,93.8],[83.0,90.4]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"11"}},"933937195":{"p":[[77.9,83.0],[79.7,82.8],[80.2,90.5],[78.3,90.6]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"ruins","height":"3","roof:colour":"#dfd8bf","roof:material":"stone"}},"370865636":{"p":[[95.8,93.1],[95.8,93.6],[105.3,93.4],[105.2,88.6],[96.5,88.8],[95.7,88.8]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"8","name":"Develin Tower"}},"370870749":{"p":[[-103.8,52.3],[-117.8,48.0],[-118.6,47.8],[-117.6,44.6],[-102.8,49.1],[-102.9,49.7]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"6","roof:height":"1","roof:shape":"hipped"}},"933942623":{"p":[[-102.9,49.7],[-74.3,58.8],[-74.9,60.8],[-103.6,51.8]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"3"}},"933942624":{"p":[[-65.7,63.6],[-65.9,64.1],[-103.8,52.3],[-103.6,51.8]],"t":{"building":"castle","building:colour":"#dfd8bf","building:material":"stone","height":"4"}},"936720731":{"p":[[-117.0,6.7],[-106.9,-27.5],[-98.0,-24.9],[-107.9,9.3]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"6"}},"936720739":{"p":[[-106.9,-27.5],[-91.2,-80.7],[-82.6,-78.2],[-98.0,-24.9]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"6"}},"936720740":{"p":[[-121.2,21.0],[-112.0,23.6],[-114.9,33.4],[-116.8,32.8],[-118.4,32.3],[-122.8,31.0],[-123.9,30.1]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"6"}},"936720741":{"p":[[-121.2,21.0],[-117.0,6.7],[-107.9,9.3],[-112.0,23.6]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"8"}},"936720733":{"p":[[70.7,-96.2],[23.4,-112.4],[24.2,-114.5],[71.4,-98.3]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"7"}},"936720734":{"p":[[-75.6,-94.4],[-76.1,-96.6],[10.4,-115.3],[10.8,-113.0]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"7"}},"936720735":{"p":[[67.5,-87.8],[20.9,-105.4],[23.4,-112.4],[70.7,-96.2]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"5"}},"936720736":{"p":[[70.7,-96.2],[71.4,-98.3],[79.2,-95.6],[81.8,-93.7],[78.3,-83.7],[67.5,-87.8]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"8"}},"936720737":{"p":[[20.9,-105.4],[16.7,-107.0],[12.2,-106.0],[10.8,-113.0],[10.4,-115.3],[17.5,-116.8],[24.2,-114.5],[23.4,-112.4]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"8","name":"North Bastion"}},"936720738":{"p":[[12.2,-106.0],[-73.8,-87.3],[-74.2,-88.9],[-75.6,-94.4],[10.8,-113.0]],"t":{"building:material":"stone","building:part":"yes","height":"5"}},"933937192":{"p":[[92.7,-70.4],[93.3,-16.2],[93.4,-5.1],[93.8,31.3],[93.9,45.1],[94.2,79.5],[95.6,79.5],[95.7,85.1],[87.8,85.4],[87.0,45.2],[86.8,31.4],[86.0,-5.0],[85.8,-16.1],[84.7,-70.3]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"5"}},"933937193":{"p":[[95.1,-40.4],[99.0,-40.6],[99.1,-36.9],[95.1,-36.7],[96.3,79.5],[95.6,79.5],[94.2,79.5],[93.9,45.1],[93.8,31.3],[93.4,-5.1],[93.3,-16.2],[92.7,-70.4],[94.8,-70.5]],"t":{"building:colour":"#dfd8bf","building:material":"stone","building:part":"yes","height":"7","roof:colour":"grey"}},"933937194":{"p":[[86.0,-5.0],[93.4,-5.1],[93.3,-16.2],[85.8,-16.1]],"t":{"building:material":"stone","building:part":"yes","height":"7","min_height":"5"}},"193601887":{"p":[[87.0,45.2],[93.9,45.1],[93.8,31.3],[86.8,31.4]],"t":{"building:material":"stone","building:part":"yes","height":"7","min_height":"5"}},"932849968":{"p":[[-6.5,-71.5],[-5.3,-71.6],[-5.2,-70.3],[-6.4,-70.2]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"23","min_height":"18"}},"932849969":{"p":[[2.1,-72.1],[4.5,-72.2],[4.7,-69.8],[2.2,-69.7]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"23","min_height":"18"}},"932849970":{"p":[[2.0,-50.3],[3.5,-50.4],[3.6,-48.3],[0.6,-48.1],[-2.7,-47.9],[-2.8,-50.0],[-1.4,-50.1],[-2.4,-66.1],[1.1,-66.3]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"18","min_height":"14"}},"932849971":{"p":[[-6.5,-71.5],[-5.3,-71.6],[2.1,-72.1],[4.5,-72.2],[4.7,-69.8],[4.8,-67.2],[4.9,-66.5],[1.1,-66.3],[-2.4,-66.1],[-6.2,-65.8],[-6.2,-66.5],[-6.4,-70.2]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"18"}},"932849972":{"p":[[7.0,-52.0],[8.5,-50.7],[8.6,-48.6],[7.2,-47.1],[5.2,-47.0],[3.6,-48.3],[3.5,-50.4],[4.9,-51.9]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"20"}},"932849973":{"p":[[-4.3,-51.4],[-2.8,-50.0],[-2.7,-47.9],[-4.0,-46.4],[-6.1,-46.3],[-7.7,-47.6],[-7.8,-49.7],[-6.4,-51.2]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"20"}},"932849974":{"p":[[-40.5,-62.0],[39.7,-67.1],[40.5,-54.6],[-39.8,-49.4]],"t":{"building:part":"roof","height":"18","min_height":"14","roof:colour":"grey","roof:height":"4","roof:shape":"gabled"}},"932849975":{"p":[[-41.8,-64.1],[-6.2,-66.5],[4.8,-67.2],[40.8,-69.6],[40.9,-68.4],[41.0,-66.5],[41.1,-65.6],[41.1,-64.8],[41.2,-63.1],[41.3,-61.4],[41.5,-59.6],[41.5,-58.4],[41.9,-52.5],[35.5,-52.1],[-35.0,-47.5],[-40.8,-47.1],[-41.2,-53.3],[-41.3,-54.5],[-41.5,-58.2],[-41.6,-59.5],[-41.7,-61.5],[-41.8,-63.0]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"14"}},"932849976":{"p":[[-44.6,-53.0],[-41.2,-53.3],[-35.5,-53.7],[-35.0,-47.5],[-34.7,-44.6],[-43.9,-44.1]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"20"}},"932849977":{"p":[[35.1,-58.0],[41.5,-58.4],[44.1,-58.6],[44.7,-49.6],[35.7,-49.1],[35.5,-52.1]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"20"}},"932882373":{"p":[[62.6,-33.3],[62.1,-42.6],[65.9,-42.8],[66.5,-33.5]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"13"}},"932882374":{"p":[[47.6,-23.7],[47.0,-35.8],[55.5,-36.3],[56.1,-24.3]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"16"}},"932882375":{"p":[[46.1,-24.4],[46.1,-25.6],[46.9,-26.5],[47.5,-26.5],[48.0,-26.6],[48.9,-25.8],[48.9,-24.6],[48.2,-23.8],[47.0,-23.7]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"20"}},"932882376":{"p":[[45.6,-33.7],[45.5,-34.8],[46.3,-35.7],[47.5,-35.8],[48.3,-35.1],[48.4,-33.9],[47.6,-33.0],[46.5,-32.9]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"20"}},"932882377":{"p":[[62.0,-44.3],[62.6,-33.3],[57.2,-32.9],[52.4,-32.7],[51.8,-43.7],[56.6,-44.0]],"t":{"building:colour":"#fffdd0","building:part":"yes","height":"15","roof:colour":"grey","roof:height":"2","roof:material":"stone","roof:shape":"gabled"}},"932882378":{"p":[[48.6,-16.1],[47.0,-43.4],[51.8,-43.7],[56.6,-44.0],[57.2,-32.9],[57.5,-27.6],[58.2,-16.7],[53.2,-16.4]],"t":{"building:colour":"#fffdd0","building:part":"yes","height":"15","roof:colour":"grey","roof:height":"2","roof:material":"stone","roof:shape":"gabled"}},"932882379":{"p":[[62.8,-27.9],[63.4,-17.1],[58.2,-16.7],[53.2,-16.4],[52.5,-27.3],[57.5,-27.6]],"t":{"building:colour":"#fffdd0","building:part":"yes","height":"15","roof:colour":"grey","roof:height":"2","roof:material":"stone","roof:shape":"gabled"}},"932882384":{"p":[[-69.8,-40.5],[-71.5,-54.9],[-53.4,-56.9],[-52.5,-49.7],[-48.0,-50.2],[-47.2,-43.0]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"7","roof:colour":"lightgrey","roof:material":"metal"}},"629768767":{"p":[[-74.3,-48.5],[-73.9,-45.1],[-70.4,-45.5],[-70.8,-48.9]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"tower","height":"12","roof:colour":"grey"}},"932882383":{"p":[[-73.5,-48.0],[-71.5,-48.2],[-71.2,-46.2],[-73.2,-45.9]],"t":{"building:colour":"#fffdd0","building:material":"stone","building:part":"yes","height":"16","min_height":"12","roof:colour":"lightgrey","roof:height":"1","roof:material":"metal","roof:shape":"pyramidal"}},"932897913":{"p":[[70.5,13.8],[70.7,17.2],[74.0,57.4],[66.1,58.0],[59.9,58.5],[59.1,47.4],[57.5,25.5],[56.7,14.8]],"t":{"building:material":"brick","building:part":"yes","height":"16","roof:height":"7.5","roof:material":"roof_tiles","roof:shape":"half-hipped"}},"932897914":{"p":[[49.8,48.1],[59.1,47.4],[65.3,47.0],[66.1,58.0],[59.9,58.5],[50.6,59.2]],"t":{"building:material":"brick","building:part":"yes","height":"14","roof:height":"5.5","roof:material":"roof_tiles","roof:shape":"half-hipped"}},"932897915":{"p":[[51.0,15.2],[62.6,14.3],[63.4,25.1],[57.5,25.5],[51.8,26.0]],"t":{"building:material":"brick","building:part":"yes","height":"14","roof:height":"5.5","roof:material":"roof_tiles","roof:shape":"half-hipped"}},"932897916":{"p":[[64.3,8.4],[64.4,11.4],[59.6,11.7],[59.4,8.7]],"t":{"building:material":"brick","building:part":"yes","height":"13","roof:height":"1","roof:material":"roof_tiles","roof:shape":"hipped"}},"932897917":{"p":[[56.6,-3.4],[63.7,-3.8],[64.0,1.3],[56.9,1.8]],"t":{"building:material":"brick","building:part":"yes","height":"14"}},"932897918":{"p":[[52.6,12.2],[51.2,-12.2],[58.8,-12.7],[60.3,11.7]],"t":{"building:material":"brick","building:part":"yes","height":"16","roof:height":"4","roof:material":"roof_tiles","roof:shape":"gabled"}},"932897919":{"p":[[52.6,-14.2],[54.5,-14.3],[54.7,-12.4],[52.7,-12.3]],"t":{"building:material":"brick","building:part":"yes","height":"18"}},"932897920":{"p":[[49.8,12.4],[48.3,-12.0],[56.0,-12.5],[57.5,11.9]],"t":{"building:material":"brick","building:part":"yes","height":"16","roof:height":"4","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043558":{"p":[[-75.7,36.5],[-72.8,37.5],[-75.6,46.0],[-78.4,45.1],[-77.5,42.2],[-76.6,39.4]],"t":{"building":"house","building:material":"brick","building:part":"yes","height":"8","roof:height":"2","roof:material":"roof_tiles","roof:shape":"gabled"}},"369135031":{"p":[[-97.9,29.7],[-92.8,9.0],[-87.2,10.4],[-86.5,10.6],[-87.0,13.0],[-88.2,17.4],[-89.3,22.0],[-90.5,26.5],[-91.7,31.5],[-94.5,30.7],[-94.9,30.6]],"t":{"building:material":"timber_framed","building:part":"yes","height":"12","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043555":{"p":[[-87.0,13.0],[-88.2,17.4],[-91.4,16.6],[-90.3,12.2]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","min_height":"9","roof:height":"2.6","roof:material":"roof_tiles","roof:orientation":"across","roof:shape":"gabled"}},"933043556":{"p":[[-88.2,17.4],[-89.3,22.0],[-92.5,21.2],[-91.4,16.6]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","min_height":"9","roof:height":"2.6","roof:material":"roof_tiles","roof:orientation":"across","roof:shape":"gabled"}},"933043554":{"p":[[-89.3,22.0],[-90.5,26.5],[-93.6,25.7],[-92.5,21.2]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","min_height":"9","roof:height":"2.6","roof:material":"roof_tiles","roof:orientation":"across","roof:shape":"gabled"}},"933043551":{"p":[[-89.3,22.0],[-88.0,22.3],[-89.2,27.0],[-85.9,28.0],[-86.9,31.4],[-81.7,33.1],[-82.1,34.5],[-84.7,33.7],[-89.5,32.2],[-91.7,31.5],[-94.5,30.7],[-89.2,9.9],[-87.2,10.4],[-86.5,10.6],[-87.0,13.0],[-88.2,17.4]],"t":{"building:levels":"1","building:material":"brick","building:part":"yes","height":"3"}},"933043553":{"p":[[-90.5,26.5],[-91.7,31.5],[-94.5,30.7],[-94.9,30.6],[-93.6,25.7]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","min_height":"9","roof:height":"3","roof:material":"roof_tiles","roof:orientation":"across","roof:shape":"gabled"}},"933043557":{"p":[[-94.5,30.7],[-91.7,31.5],[-89.5,32.2],[-92.6,41.8],[-97.7,40.1],[-95.6,33.6]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043561":{"p":[[-89.5,32.2],[-84.7,33.7],[-87.8,43.3],[-92.6,41.8]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043562":{"p":[[-84.7,33.7],[-82.1,34.5],[-80.2,35.1],[-83.3,44.8],[-87.8,43.3]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043559":{"p":[[-78.4,45.1],[-85.4,42.8],[-83.6,37.0],[-76.6,39.4],[-77.5,42.2]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043560":{"p":[[-80.2,35.1],[-75.7,36.5],[-76.6,39.4],[-77.5,42.2],[-82.0,40.8]],"t":{"building:material":"timber_framed","building:part":"yes","height":"11","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043563":{"p":[[-69.5,45.2],[-66.2,46.2],[-67.3,49.9],[-75.9,47.1],[-72.2,35.6],[-67.0,37.2]],"t":{"building":"house","building:material":"brick","building:part":"yes","height":"9"}},"933043547":{"p":[[-68.4,37.9],[-71.5,47.8],[-74.6,46.8],[-71.5,37.0]],"t":{"building:material":"brick","building:part":"yes","height":"13","min_height":"9","roof:height":"2","roof:material":"roof_tiles","roof:shape":"hipped"}},"933043546":{"p":[[-68.3,48.8],[-73.4,47.2],[-72.8,45.0],[-67.6,46.6]],"t":{"building:material":"brick","building:part":"yes","height":"13","min_height":"9","roof:height":"2","roof:material":"roof_tiles","roof:shape":"hipped"}},"933043564":{"p":[[-66.9,36.9],[-62.0,38.4],[-63.9,44.5],[-68.8,43.0]],"t":{"building:material":"timber_framed","building:part":"yes","height":"9","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043565":{"p":[[-59.6,39.2],[-61.6,45.2],[-66.4,43.7],[-64.4,37.7],[-61.9,38.5]],"t":{"building:material":"timber_framed","building:part":"yes","height":"9","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043566":{"p":[[-61.6,45.2],[-63.1,50.0],[-65.3,49.4],[-67.0,48.8],[-65.5,44.0]],"t":{"building:material":"timber_framed","building:part":"yes","height":"9","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043567":{"p":[[-62.0,38.4],[-57.1,39.9],[-60.6,50.9],[-65.5,49.3]],"t":{"building:material":"timber_framed","building:part":"yes","height":"9","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043545":{"p":[[-83.4,-4.2],[-85.3,3.1],[-87.2,10.4],[-92.8,9.0],[-91.5,3.9],[-90.9,1.7],[-90.4,-0.3],[-89.9,-2.3],[-89.1,-5.7]],"t":{"building:material":"brick","building:part":"yes","height":"12","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043548":{"p":[[-84.8,1.1],[-90.4,-0.3],[-89.9,-2.3],[-89.1,-5.7],[-83.4,-4.2],[-84.5,0.0]],"t":{"building:material":"brick","building:part":"yes","height":"12","min_height":"6","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043549":{"p":[[-85.9,5.3],[-87.2,10.4],[-92.8,9.0],[-91.5,3.9]],"t":{"building:material":"brick","building:part":"yes","height":"12","min_height":"6","roof:height":"3","roof:material":"roof_tiles","roof:shape":"gabled"}},"933043550":{"p":[[-84.8,1.1],[-85.3,3.1],[-85.9,5.3],[-91.5,3.9],[-90.9,1.7],[-90.4,-0.3]],"t":{"building:material":"brick","building:part":"yes","height":"12","min_height":"6","roof:height":"3","roof:shape":"gabled"}},"369143429":{"p":[[-76.3,-30.9],[-77.7,-25.8],[-83.2,-27.3],[-87.3,-28.4],[-85.9,-33.6],[-82.4,-32.6],[-77.5,-31.3]],"t":{"building:part":"yes","height":"12"}},"933300396":{"p":[[-82.7,-45.3],[-81.3,-50.1],[-77.8,-50.3],[-78.6,-47.0],[-75.5,-46.0],[-75.1,-43.2],[-79.3,-44.4]],"t":{"building:part":"yes","height":"7"}},"933300397":{"p":[[-80.3,-31.8],[-81.1,-28.9],[-84.3,-29.8],[-83.5,-32.7]],"t":{"building:part":"yes","height":"15","min_height":"12","roof:colour":"grey","roof:height":"0.6","roof:shape":"pyramidal"}},"933300398":{"p":[[-79.3,-44.4],[-82.4,-32.6],[-85.9,-33.6],[-82.7,-45.3]],"t":{"building:material":"brick","building:part":"yes","height":"11","roof:height":"1","roof:material":"roof_tiles","roof:shape":"gabled"}},"933300399":{"p":[[-79.3,-44.4],[-82.4,-32.6],[-77.5,-31.3],[-74.4,-43.0],[-75.1,-43.2]],"t":{"building:part":"yes","height":"9","roof:material":"roof_tiles"}},"369135035":{"p":[[-35.9,51.6],[-33.9,24.7],[-32.6,24.7],[-34.6,51.9]],"t":{"building":"ruins","building:colour":"#dfd8bf","building:material":"stone","height":"4","name":"Wall of the Innermost Ward"}},"369136189":{"p":[[28.0,17.3],[29.5,17.2],[30.5,16.8],[30.9,15.7],[30.9,14.3],[32.4,14.3],[32.4,15.9],[32.2,16.9],[31.7,17.7],[30.9,18.4],[29.8,18.7],[28.0,18.7]],"t":{"building":"ruins","building:colour":"#dfd8bf","building:material":"stone","height":"5","name":"Wardrobe Tower"}},"1002587185":{"p":[[-35.2,10.6],[-17.6,11.4],[-17.3,6.5],[-18.3,5.5],[-19.0,5.2],[-20.7,4.8],[-22.4,5.0],[-23.6,5.5],[-24.6,6.3],[-24.6,7.2],[-28.7,7.2],[-29.5,6.1],[-30.4,5.5],[-31.3,5.1],[-32.5,5.0],[-34.1,5.5],[-35.0,6.3],[-35.4,7.0],[-35.8,9.2]],"t":{"name":"Coldharbour Gate"}},"1002587184":{"p":[[23.1,-16.2],[28.1,5.7],[28.3,12.4],[29.9,12.5],[31.0,12.7],[31.9,13.1],[32.4,14.3],[32.4,15.9],[32.2,16.9],[31.7,17.7],[30.9,18.4],[29.8,18.7],[28.0,18.7],[28.1,36.7],[25.7,36.8],[26.1,10.2],[24.0,10.2],[23.7,4.5],[25.8,4.8],[21.0,-16.2]],"t":{}},"160628294":{"p":[[-12.9,19.5],[-20.0,19.4],[-18.5,-16.2],[-24.0,-16.3],[-24.7,-5.0],[-35.2,-5.3],[-40.2,48.4],[-11.9,56.3],[-10.0,50.8],[0.9,54.2],[0.4,56.0],[22.6,63.3],[32.9,63.4],[35.5,24.1],[-3.1,23.9],[-2.9,20.8],[-12.9,20.6]],"t":{"name":"Inmost Ward"}},"160628311":{"p":[[-75.4,-12.3],[-65.5,-10.2],[-66.5,-5.2],[-59.5,-3.8],[-58.5,-8.7],[-51.8,-7.2],[-56.5,27.4],[-57.9,29.1],[-60.1,30.2],[-74.3,27.0],[-76.8,24.9],[-78.8,22.1],[-80.4,18.2],[-81.3,13.6],[-80.7,9.1]],"t":{"name":"Tower Green"}},"160628315":{"p":[[-70.0,-35.0],[-50.0,-37.1],[-50.1,-24.8],[-50.9,-17.1],[-57.4,-18.5],[-56.3,-24.0],[-62.4,-25.1],[-63.6,-19.6],[-73.2,-21.4]],"t":{}},"369135777":{"p":[[17.1,-16.2],[16.9,-15.9],[16.7,-15.2],[16.2,-14.6],[15.6,-14.0],[15.0,-13.7],[15.0,-11.9],[14.7,-11.9],[14.3,4.9],[16.1,5.3],[18.1,6.8],[19.4,8.9],[19.9,11.3],[19.3,13.7],[17.9,15.7],[15.8,17.0],[15.1,17.2],[15.1,18.0],[15.0,20.2],[36.3,20.5],[35.5,8.9],[33.0,-16.2],[23.1,-16.2],[21.0,-16.2]],"t":{}},"370870752":{"p":[[94.8,-70.5],[96.9,-71.5],[98.5,-72.7],[99.9,-74.1],[100.8,-75.5],[101.7,-77.5],[102.2,-79.6],[102.3,-82.1],[102.0,-84.1],[101.4,-86.3],[100.5,-88.4],[99.2,-90.7],[97.1,-92.9],[94.7,-94.4],[92.3,-95.4],[89.5,-95.9],[86.9,-95.7],[84.5,-94.8],[81.8,-93.7],[79.2,-95.6],[24.2,-114.5],[17.5,-116.8],[10.4,-115.3],[-76.1,-96.6],[-78.2,-97.0],[-80.2,-97.2],[-82.2,-97.1],[-84.2,-96.5],[-86.1,-95.8],[-88.0,-94.7],[-89.6,-93.2],[-90.8,-91.1],[-91.7,-89.2],[-92.0,-86.8],[-91.9,-84.8],[-91.6,-82.7],[-91.2,-80.7],[-106.9,-27.5],[-117.0,6.7],[-121.2,21.0],[-123.9,30.1],[-125.1,29.2],[-127.1,29.0],[-128.8,29.8],[-130.0,31.4],[-130.1,33.0],[-154.3,24.0],[-154.1,18.5],[-152.2,12.6],[-117.5,-105.4],[-114.6,-111.2],[-111.0,-114.7],[-105.4,-116.7],[18.6,-142.3],[21.1,-142.5],[25.3,-141.7],[100.1,-116.0],[103.0,-114.5],[104.8,-112.9],[106.2,-110.3],[107.2,-107.7],[107.2,-104.7],[106.3,-68.0],[108.3,-64.2],[113.8,-61.1],[120.5,-57.6],[125.6,-55.7],[118.9,79.7],[117.7,94.1],[117.0,97.7],[116.2,102.0],[113.9,107.6],[59.2,106.3],[57.9,106.2],[57.5,106.2],[56.0,106.0],[53.5,105.9],[32.4,105.8],[28.9,105.6],[-18.5,91.9],[-37.1,86.1],[-38.8,91.7],[-58.8,85.8],[-76.2,80.8],[-74.0,73.4],[-119.8,59.4],[-118.7,57.8],[-125.0,56.0],[-129.3,56.6],[-136.5,56.1],[-147.2,53.7],[-162.1,50.1],[-163.9,44.9],[-164.5,39.5],[-163.9,34.0],[-161.9,30.4],[-154.9,32.7],[-148.6,32.3],[-139.2,36.4],[-131.0,40.2],[-132.8,41.1],[-133.9,42.6],[-134.1,44.6],[-133.3,46.3],[-131.7,47.5],[-129.8,47.6],[-128.0,46.9],[-126.9,45.3],[-123.6,46.3],[-124.5,49.6],[-122.7,53.7],[-118.7,51.4],[-117.8,48.0],[-103.8,52.3],[-65.9,64.1],[-69.0,74.1],[-69.6,73.9],[-70.2,73.9],[-70.7,74.1],[-71.2,74.4],[-71.6,74.8],[-71.9,75.3],[-72.0,75.8],[-72.0,76.4],[-71.9,76.9],[-71.7,77.4],[-71.3,77.8],[-70.8,78.1],[-70.3,78.3],[-69.8,78.3],[-69.3,78.2],[-68.8,78.0],[-68.3,77.7],[-68.0,77.3],[-57.5,80.4],[-47.4,83.5],[-47.4,84.0],[-47.2,84.6],[-47.0,85.1],[-46.6,85.5],[-46.1,85.8],[-45.6,86.0],[-45.0,86.1],[-44.5,86.0],[-44.0,85.8],[-43.5,85.4],[-43.1,85.0],[-42.9,84.4],[-42.8,83.9],[-42.9,83.3],[-43.1,82.8],[-43.4,82.3],[-43.9,81.9],[-41.6,74.7],[-40.9,74.9],[-40.3,73.0],[31.5,94.5],[37.7,94.4],[37.7,97.0],[43.0,96.9],[43.0,94.4],[44.5,94.4],[54.4,94.2],[56.2,94.2],[56.8,94.2],[57.9,94.2],[78.4,93.9],[78.5,96.5],[83.2,96.4],[83.1,93.8],[86.1,93.7],[95.8,93.6],[105.3,93.4],[105.2,88.6],[96.5,88.8],[96.3,79.5],[95.1,-36.7],[99.1,-36.9],[99.0,-40.6],[95.1,-40.4]],"t":{"name":"The Ditch"}},"237302811":{"p":[[53.5,105.9],[32.4,105.8],[28.9,105.6],[-18.5,91.9],[-37.1,86.1],[-38.8,91.7],[-58.8,85.8],[-76.2,80.8],[-74.0,73.4],[-119.8,59.4],[-118.7,57.8],[-125.0,56.0],[-129.3,56.6],[-136.5,56.1],[-147.2,53.7],[-162.1,50.1],[-163.9,44.9],[-164.5,39.5],[-163.9,34.0],[-161.9,30.4]],"t":{}},"256565162":{"p":[[-127.7,82.3],[-127.7,83.6],[-117.6,86.1],[-114.1,83.8],[-95.3,88.4],[-78.5,91.1],[-61.3,95.4],[-20.2,106.8],[1.5,111.8],[18.7,120.7],[34.2,128.5],[40.2,130.2],[66.7,135.5],[102.5,143.2],[104.6,143.7]],"t":{}},"933458086":{"p":[[-161.9,30.4],[-154.9,32.7],[-148.6,32.3],[-139.2,36.4],[-131.0,40.2]],"t":{}},"237302812":{"p":[[-168.5,17.9],[-176.0,15.5],[-173.8,7.0],[-172.9,3.8],[-181.4,1.0],[-178.1,-11.0],[-174.5,-24.2],[-150.5,-16.0],[-125.5,-93.0],[-119.7,-113.5],[-116.3,-118.1],[-111.8,-120.9],[21.1,-149.9],[126.8,-114.7],[126.1,-107.0],[127.8,-103.5],[130.8,-101.3]],"t":{}},"731587578":{"p":[[130.8,-101.3],[129.6,-66.1],[129.4,-62.5],[125.9,-19.8],[123.5,19.8],[121.7,58.4],[120.3,98.2]],"t":{}},"trees":[[94.3,136.3],[80.7,133.3],[59.2,126.5],[40.9,121.4],[25.6,116.1],[41.5,76.8],[62.4,78.1],[16.1,76.5],[38.1,62.1],[-72.2,74.7],[-86.3,72.8],[-103.7,67.2],[-117.1,67.7],[31.9,51.4],[14.7,45.7],[19.4,36.7],[-49.0,38.7],[-53.5,26.9],[-70.6,10.5],[-65.0,5.1],[-30.3,-5.8],[-34.7,-12.3],[31.1,-14.0],[-25.6,-15.7],[29.9,-21.9],[-52.1,-19.9],[-183.6,-7.4],[-68.2,-28.4],[-50.7,-35.8],[-60.2,-34.5],[-184.8,-27.3],[-179.0,-47.8],[-176.1,-56.2],[-173.9,-64.3],[-124.4,-115.7],[105.4,-140.9],[-117.1,-124.2],[100.5,-147.8],[86.9,-148.0],[-103.4,-134.8],[69.2,-151.1],[-84.3,-139.6],[-94.2,-138.9],[-53.2,-143.4],[-63.1,-142.6],[-43.9,-145.5],[100.0,-160.4],[49.9,-156.8],[26.2,-155.5],[39.8,-158.9],[69.8,-163.1],[52.7,-165.3],[-180.3,-37.5],[-51.6,16.2],[-51.8,2.1],[-45.9,-4.0],[-121.5,79.1],[-108.9,80.0],[-98.1,84.9],[-87.8,88.3],[-93.1,72.2],[68.7,130.0],[16.9,113.2],[33.7,118.5],[-126.4,63.8],[-74.4,-7.9],[43.8,42.9]]}""")


def R(i):
    return [tuple(p) for p in D[str(i)]["p"]]


def T(i):
    return D[str(i)]["t"]


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def centroid(P):
    P = np.asarray(P, float)
    return float(P[:, 0].mean()), float(P[:, 1].mean())


def lerp(a, b, t):
    return a + (b - a) * t


# ── Ground levels (model y) ──────────────────────────────────────────────────
# the inner curtain on the river side, between the inner ward (north of it) and Water Lane (south of it)
SL_X = np.array([-140.0, -102, -60, -38, -30, 25, 77, 120])
SL_Z = np.array([40.0, 40, 50, 59, 61, 75, 66, 66])
MOAT = -6.3
WHARF_Y = -4.6
ENTRY = -3.3          # Middle Tower, the causeway and the Byward Tower


def g(x, z):
    """The ground inside the outer curtain at a model point."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    inner = np.clip(-0.042 * z, -2.0, 2.3)
    zl = np.interp(x, SL_X, SL_Z)
    t = sstep(zl - 2.0, zl + 4.0, z)
    south = np.interp(x, [-140.0, -60.0, 0.0], [ENTRY - 0.1, -4.0, -4.2])
    return inner * (1 - t) + south * t


def gf(x, z):
    return float(g(x, z))


# ── Small helpers ────────────────────────────────────────────────────────────
def orient_out(m, ctr):
    """Turn every triangle so that its normal points away from ctr."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    bad = np.einsum("ij,ij->i", n, (a + b + c) / 3 - np.asarray(ctr, float)) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


def sphere(r, c, seg=8, rings=5):
    prof = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    return lathe(prof, c, seg)


def circle(cx, cz, r, n=24):
    return [(cx + r * math.cos(2 * math.pi * k / n), cz + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def simplify(P, tol):
    """Douglas–Peucker on a closed ring."""
    P = [tuple(p) for p in P]

    def dp(pts):
        if len(pts) < 3:
            return pts
        a, b = np.array(pts[0]), np.array(pts[-1])
        ab = b - a
        L = np.linalg.norm(ab) or 1e-9
        d = [abs(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])) / L for p in pts[1:-1]]
        k = int(np.argmax(d)) + 1
        if d[k - 1] > tol:
            return dp(pts[:k + 1])[:-1] + dp(pts[k:])
        return [pts[0], pts[-1]]
    i = max(range(len(P)), key=lambda k: (P[k][0], P[k][1]))
    Q = P[i:] + P[:i]
    j = max(range(len(Q)), key=lambda k: math.dist(Q[0], Q[k]))
    return dp(Q[:j + 1])[:-1] + dp(Q[j:] + [Q[0]])[:-1]


def pip(x, z, P):
    """Point(s) in polygon (vectorised over points)."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    P = np.asarray(P, float)
    ins = np.zeros(np.broadcast(x, z).shape, bool)
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        cond = (zi > z) != (zj > z)
        xc = (xj - xi) * (z - zi) / ((zj - zi) if zj != zi else 1e-12) + xi
        ins ^= cond & (x < xc)
    return ins


def refine(pts, tris, maxlen):
    """Split triangles (sharing midpoints) until no edge is longer than maxlen."""
    pts = [tuple(p) for p in pts]
    tris = [tuple(t) for t in tris]
    for _ in range(8):
        mids = {}
        out = []
        changed = False
        for a, b, c in tris:
            la, lb, lc = math.dist(pts[a], pts[b]), math.dist(pts[b], pts[c]), math.dist(pts[c], pts[a])
            if max(la, lb, lc) <= maxlen:
                out.append((a, b, c)); continue
            changed = True

            def mid(i, j):
                k = (min(i, j), max(i, j))
                if k not in mids:
                    mids[k] = len(pts)
                    pts.append(((pts[i][0] + pts[j][0]) / 2, (pts[i][1] + pts[j][1]) / 2))
                return mids[k]
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        tris = out
        if not changed:
            break
    return np.array(pts, float), np.array(tris, np.int64)


def draped(P, yfn, c, maxlen=6.0, holes=()):
    """A polygon laid on a height function (lawns, paving)."""
    pts, tris = triangulate(P, holes)
    pts, tris = refine(pts, tris, maxlen)
    y = yfn(pts[:, 0], pts[:, 1])
    m = Mesh(np.stack([pts[:, 0], y, pts[:, 1]], 1), tris[:, ::-1], c)
    return flip_up(m)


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

    def slab(self, u0, u1, y0, y1, w0, w1, c, y0b=None, y1b=None):
        """A block; y0b/y1b: the bottom/top at u1 when it slopes along the wall."""
        y0b = y0 if y0b is None else y0b
        y1b = y1 if y1b is None else y1b
        P = []
        for w in (w0, w1):
            for yy in ((y0, y0b), (y1, y1b)):
                for u, yv in ((u0, yy[0]), (u1, yy[1])):
                    P.append(self.P(u, yv, w))
        quads = [(4, 5, 7, 6), (1, 0, 2, 3), (0, 4, 6, 2), (5, 1, 3, 7), (6, 7, 3, 2), (0, 1, 5, 4)]
        V, F = [], []
        for q in quads:
            o = len(V); V += [P[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        return orient_out(Mesh(V, F, c), np.mean(np.array(P), 0))


def edges(P):
    P = ccw(P)
    for i in range(len(P)):
        a, b = np.array(P[i], float), np.array(P[(i + 1) % len(P)], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-3:
            continue
        t = (b - a) / L
        yield a, b, L, t, np.array([t[1], -t[0]])          # outward normal (ccw ring)


def merlons_poly(P, y, depth=0.6, h=1.0, step=2.3, mw=1.2, c=RAG, skip=None, minlen=1.6):
    """Merlons with a sloping coping on the outer edge of every side of the ring P (flat top at y)."""
    for a, b, L, t, n in edges(P):
        if L < minlen or (skip and skip(a, b, n)):
            continue
        k = max(1, int(round(L / step)))
        w = min(mw, L / k * 0.6) / 2
        with side(b, a):
            for j in range(k):
                u = (j + 0.5) * L / k - L / 2
                A.bx(MAT.get(c, "rubble"), u - w, u + w, y, y + h, -depth, 0.0, c, "xXzZ")
                A.up("stone", [(u - w - 0.05, y + h - 0.02, 0.08), (u + w + 0.05, y + h - 0.02, 0.08), (u + w + 0.05, y + h + 0.22, -depth / 2), (u - w - 0.05, y + h + 0.22, -depth / 2)], PORT)
                A.up("stone", [(u - w - 0.05, y + h - 0.02, -depth - 0.05), (u + w + 0.05, y + h - 0.02, -depth - 0.05), (u + w + 0.05, y + h + 0.22, -depth / 2), (u - w - 0.05, y + h + 0.22, -depth / 2)], PORT)
    return []


def parapet(P, y, th=0.55, h=0.9, c=RAG, cop=PORT, merl=True, mstep=2.3, mh=1.0):
    """A solid parapet whose outer face is the ring P, with merlons above it."""
    I = offset(P, -th)
    out = [walls(P, y, y + h, c), walls(I, y, y + h, c, hole=True), cap(P, y + h, cop, holes=[I])]
    if merl:
        out += merlons_poly(P, y + h, depth=th, h=mh, step=mstep, c=c)
    return out


def windows(P, rows, spacing, w=0.9, h=1.5, c=DARK, minlen=5.0, margin=1.6, skip=None, arch=True, ground=0.0, kind=RAG):
    """Windows along the sides of a ring, with their dressed surrounds; rows are heights above `ground`."""
    if kind == PALE:
        w, h, arch = 1.35, 2.3, False
    if kind in (BRICK, RENDER):
        w, h, arch = 1.05, 1.75, False
    fr = WHITE if kind in (BRICK, RENDER) else PORT
    for a, b, L, t, n in edges(P):
        if L < minlen or (skip and skip(a, b, n)):
            continue
        k = max(1, int((L - 2 * margin) // spacing) + 1)
        span = (k - 1) * spacing
        with side(b, a):
            for y in rows:
                for j in range(k):
                    o = op(-span / 2 + j * spacing, w, ground + y, ground + y + h, w / 2 if arch else 0.0)
                    A.flat("glass", A.shape(o, 0.0, 2), DARK, 0.04)
                    A.band("stone", o, 0.16 if w < 1.2 else 0.24, fr, 0.09, foot=True, n=2)
                    if w > 0.8:
                        A.rect("stone", o[0] - 0.05, o[0] + 0.05, o[2], o[3] - (w / 3 if arch else 0), fr, 0.07)
                        A.rect("stone", o[0] - w / 2, o[0] + w / 2, o[2] + 0.55 * h, o[2] + 0.55 * h + 0.09, fr, 0.071)
                    if kind == PALE:                            # the label over the windows of the Waterloo Block
                        A.bx("stone", o[0] - 1.05, o[0] + 1.05, o[3] + 0.28, o[3] + 0.5, 0.0, 0.2, PORT, "ZYy")
    return []


def timbers(P, y0, y1):
    """The black timber frame of the houses on Tower Green."""
    for a, b, L, t, n in edges(P):
        if L < 2.2:
            continue
        with side(b, a):
            k = max(2, int(round(L / 1.25)))
            for i in range(k + 1):
                u = min(max(-L / 2 + i * L / k, -L / 2 + 0.1), L / 2 - 0.1)
                A.rect("wood", u - 0.1, u + 0.1, y0, y1, BEAM, 0.05)
            y = y0
            while y < y1 - 0.3:
                A.rect("wood", -L / 2, L / 2, y, y + 0.22, BEAM, 0.055)
                y += 2.7
            A.rect("wood", -L / 2, L / 2, y1 - 0.2, y1, BEAM, 0.055)
            for i in range(1, k, 2):
                y = y0 + 0.95
                while y + 1.2 < y1 - 0.2:
                    u = -L / 2 + (i + 0.5) * L / k
                    w = min(0.5, L / k * 0.38)
                    A.rect("glass", u - w, u + w, y, y + 1.15, DARK, 0.06)
                    for x_ in (u - w, u, u + w):
                        A.rect("stone", x_ - 0.05, x_ + 0.05, y, y + 1.15, WHITE, 0.075)
                    A.rect("stone", u - w, u + w, y + 0.55, y + 0.62, WHITE, 0.076)
                    y += 2.7
            for q in (-1, 1):
                A.bar("wood", (q * (L / 2 - 0.1), y0 + 0.2), (q * (L / 2 - L / k), min(y1, y0 + 2.7)), 0.16, BEAM, 0.052)


def foot(P, lo, y, c=RAG, top=None):
    """Battered foot, string course and quoins of a tower."""
    R_ = [q for q in ccw(P)]
    A.mould(MAT.get(c, "rubble"), R_, [(0.75, lo), (0.55, y + 0.4), (0.0, y + 2.6)], RAG_D if c == RAG else c)
    if top:
        A.mould("stone", R_, [(0.0, top - 0.35), (0.2, top - 0.2), (0.2, top), (0.0, top + 0.1)], PORT)


def min_rect(P):
    P = np.asarray(P, float)
    best = None
    for i in range(len(P)):
        e = P[(i + 1) % len(P)] - P[i]
        L = np.linalg.norm(e)
        if L < 1e-6:
            continue
        u = e / L; v = np.array([-u[1], u[0]])
        a, b = P @ u, P @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, a.min(), a.max(), b.min(), b.max())
    area, u, v, a0, a1, b0, b1 = best
    if a1 - a0 < b1 - b0:                       # u along the long side
        u, v, a0, a1, b0, b1 = v, -u, b0, b1, -a1, -a0
    c = u * (a0 + a1) / 2 + v * (b0 + b1) / 2
    return c, u, v, (a1 - a0) / 2, (b1 - b0) / 2, area


def rect_roof(P, e, rh, shape, c, across=False, over=0.35):
    """Gabled / hipped / pyramidal roof on the smallest rectangle around P, eaves at e."""
    ctr, u, v, L, W, _ = min_rect(P)
    if across:
        u, v, L, W = v, -u, W, L
    L += over; W += over
    q = lambda a, b, y: (ctr[0] + u[0] * a + v[0] * b, y, ctr[1] + u[1] * a + v[1] * b)  # noqa: E731
    top = e + rh
    if shape == "gabled":
        V = [q(-L, -W, e), q(L, -W, e), q(L, 0, top), q(-L, 0, top), q(-L, W, e), q(L, W, e),
             q(-L + over, -W + over, e), q(-L + over, W - over, e), q(-L + over, 0, top - rh * over / W),
             q(L - over, -W + over, e), q(L - over, W - over, e), q(L - over, 0, top - rh * over / W)]
        F = [(0, 1, 2), (0, 2, 3), (4, 3, 2), (4, 2, 5), (6, 7, 8), (9, 10, 11)]
        m = Mesh(V, F, c)
    else:
        r = 0.0 if shape == "pyramidal" else max(L - W, 0.0)
        if shape == "pyramidal":
            V = [q(-L, -W, e), q(L, -W, e), q(L, W, e), q(-L, W, e), q(0, 0, top)]
            F = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
        else:
            V = [q(-L, -W, e), q(L, -W, e), q(L, W, e), q(-L, W, e), q(-r, 0, top), q(r, 0, top)]
            F = [(0, 1, 5), (0, 5, 4), (2, 3, 4), (2, 4, 5), (1, 2, 5), (3, 0, 4)]
        m = Mesh(V, F, c)
    return orient_out(m, (ctr[0], e - 5 * max(rh, 1), ctr[1]))


def skeleton_roof(P, e, rh, c, maxlen=1.6):
    """Any outline: the roof rises at the same pitch from every eave (a hip roof on any shape)."""
    pts, tris = triangulate(P)
    pts, tris = refine(pts, tris, maxlen)
    Q = np.asarray(ccw(P), float)
    d = np.full(len(pts), np.inf)
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]
        ab = b - a
        t = np.clip(((pts - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
    dm = d.max() or 1
    y = e + rh * d / dm
    m = Mesh(np.stack([pts[:, 0], y, pts[:, 1]], 1), tris[:, ::-1], c)
    return flip_up(m)


def is_rect(P):
    _, _, _, L, W, area = min_rect(P)
    return abs(ring_area(ccw(P))) / max(area, 1e-6) > 0.86


def dome_roof(P, e, rh, c, seg=16):
    cx, cz = centroid(P)
    r = float(np.mean([math.dist((cx, cz), p) for p in P]))
    prof = [(r * math.cos(a), e + rh * math.sin(a)) for a in np.linspace(0, math.pi / 2, 6)]
    prof[-1] = (0.0, e + rh)
    return lathe(prof, c, seg).T(cx, 0, cz)


# ── A building part from OpenStreetMap ───────────────────────────────────────
def part(P, h, mh=0.0, roof="flat", rh=0.0, col=RAG, rcol=LEAD, across=False, merl=False, base=None,
         found=3.0, mcol=None, win=None, ground=None):
    P = ccw(P)
    cx, cz = centroid(P)
    g0 = gf(cx, cz) if ground is None else ground
    lo = min(gf(x, z) for x, z in P) - found if base is None else base
    out = []
    y0 = g0 + mh if mh > 0 else lo
    e = g0 + h - (rh if roof not in ("flat",) else 0.0)
    if roof in ("gabled", "hipped", "half-hipped", "pyramidal") and rh > 0:
        out.append(walls(P, y0, e, col))
        if is_rect(P) or roof == "pyramidal":
            shape = "hipped" if roof == "half-hipped" else roof
            if roof == "gabled":
                # gable ends: walls up to the ridge
                out.append(rect_roof(P, e, rh, "gabled", rcol, across))
                out += gable_ends(P, e, rh, col, across)
            else:
                out.append(rect_roof(P, e, rh, shape, rcol, across))
            out.append(cap(P, e, col))
        else:
            out.append(skeleton_roof(P, e, rh, rcol))
    elif roof == "dome" and rh > 0:
        out.append(walls(P, y0, e, col)); out.append(cap(P, e, col))
        out.append(dome_roof(P, e, rh, rcol))
    else:
        top = g0 + h
        out.append(walls(P, y0, top, col))
        if merl:
            out.append(cap(offset(P, -0.5), top - 0.4, rcol))
            out += parapet(P, top - 0.4, c=col, cop=mcol or PORT)
        else:
            out.append(cap(P, top, rcol))
    if win:
        rows, sp = win
        out += windows(P, rows, sp, ground=g0, kind=col)
    if merl and col in (RAG, PALE) and h > 7 and not mh:
        foot(P, lo, g0, col, g0 + h - 0.9)
    if merl and col == PALE and h > 7:                         # the corbel table under the parapet
        for a, b, L, t, n in edges(P):
            if L > 2.5:
                with side(b, a):
                    k = int(L / 0.85)
                    for i in range(k):
                        u = -L / 2 + (i + 0.5) * L / k
                        A.bx("stone", u - 0.16, u + 0.16, g0 + h - 1.9, g0 + h - 1.2, 0.0, 0.3, PORT, "xXZy")
    if col == RENDER:
        timbers(P, max(y0, g0), e if roof != "flat" and rh > 0 else g0 + h)
        if roof == "gabled" and rh > 0 and is_rect(P):
            ctr, u, v, l_, w_, _ = min_rect(P)
            if across:
                u, v, l_, w_ = v, -u, w_, l_
            for s_ in (-1, 1):
                with at(math.degrees(math.atan2(s_ * u[0], s_ * u[1])), ctr[0] + s_ * u[0] * l_, ctr[1] + s_ * u[1] * l_):
                    A.rect("wood", -0.1, 0.1, e, e + rh - 0.2, BEAM, 0.05)
                    for q_ in (-1, 1):
                        A.bar("wood", (q_ * w_, e + 0.05), (0, e + rh - 0.05), 0.24, BEAM, 0.06)
                        A.bar("wood", (q_ * w_ * 0.5, e), (q_ * w_ * 0.5, e + rh * 0.45), 0.18, BEAM, 0.05)
    return out


def gable_ends(P, e, rh, c, across=False):
    ctr, u, v, L, W, _ = min_rect(P)
    if across:
        u, v, L, W = v, -u, W, L
    q = lambda a, b, y: (ctr[0] + u[0] * a + v[0] * b, y, ctr[1] + u[1] * a + v[1] * b)  # noqa: E731
    out = []
    for s in (-1, 1):
        m = Mesh([q(s * L, -W, e), q(s * L, W, e), q(s * L, 0, e + rh)], [(0, 1, 2)], c)
        out.append(orient_out(m, (ctr[0], e, ctr[1])))
    return out


def osm_part(i, **kw):
    t = T(i)
    h = float(t.get("height", kw.pop("h", 10)))
    kw.pop("h", None)
    mh = float(t.get("min_height", 0))
    roof = t.get("roof:shape", "flat")
    rh = float(t.get("roof:height", 0))
    if roof in ("gabled", "hipped", "half-hipped", "pyramidal", "dome") and rh == 0:
        rh = 3.0
    if roof == "skillion":
        roof, h = "flat", h - rh / 2
    mat = t.get("building:material", "")
    colr = t.get("building:colour", "")
    col = kw.pop("col", None)
    if col is None:
        col = {"brick": BRICK, "timber_framed": RENDER, "wood": WOOD}.get(mat)
        if col is None:
            col = PALE if colr == "#fffdd0" else RAG
    rm = t.get("roof:material", "")
    rcol = kw.pop("rcol", None)
    if rcol is None:
        rcol = TILE if rm == "roof_tiles" else (WOOD if rm == "wood" else LEAD)
    across = t.get("roof:orientation") == "across"
    return part(R(i), h, mh, roof, rh, col, rcol, across, **kw)


# ── The White Tower ──────────────────────────────────────────────────────────
WT_BODY = ccw(R(932808903))
WT_TUR = {"nw": ccw(R(717251843)), "sw": ccw(R(717251841)), "se": ccw(R(717251844)), "ne": ccw(R(717251842))}
WT_S = -0.7               # the ground on the south front (z = 17)
WT_CREN = WT_S + 26.5     # bottom of the crenels
WT_MER = WT_S + 27.8      # top of the merlons
WT_TT = WT_S + 32.9       # top of the turret cornices


def in_turret(x, z, pad=0.6):
    for P in WT_TUR.values():
        xs = [p[0] for p in P]; zs = [p[1] for p in P]
        if min(xs) - pad <= x <= max(xs) + pad and min(zs) - pad <= z <= max(zs) + pad:
            return True
    return False


def cupola(cx, cz, y, r):
    """The lead ogee cupola of a turret with its ball, the cardinal arms and the gilded vane with its crown."""
    A.lat("lead", [(r * 1.22, y), (r * 1.12, y + 0.35), (r * 1.06, y + 0.9), (r * 0.95, y + 1.6), (r * 0.74, y + 2.3), (r * 0.46, y + 2.9), (r * 0.24, y + 3.5),
                   (r * 0.12, y + 4.2), (0.13, y + 5.0)], LEAD, 16, cx, cz)
    for k in range(8):
        a = math.pi * k / 4
        q = [(r * 1.13, y + 0.35), (r * 0.96, y + 1.6), (r * 0.47, y + 2.9), (r * 0.13, y + 4.2)]
        for (r0, y0), (r1, y1) in zip(q, q[1:]):
            A.limb("lead", (cx + r0 * math.sin(a), y0, cz + r0 * math.cos(a)), (cx + r1 * math.sin(a), y1, cz + r1 * math.cos(a)), 0.06, 0.05, SLATE, 3)
    A.ball("lead", cx, y + 5.3, cz, 0.42, LEAD, 8)
    A.prism("hierro", 0.06, 0.04, y + 5.6, y + 9.0, IRON, 4, cx, cz, caps="")
    for a in (0, 90):
        with at(a, cx, cz):
            A.bx("hierro", -0.75, 0.75, y + 6.6, y + 6.68, -0.04, 0.04, IRON, "zZYy")
    for a in (0, 180):
        with at(a, cx, cz):
            q = 1 if a == 0 else -1
            A.rect("gilt", min(0.05 * q, 1.0 * q), max(0.05 * q, 1.0 * q), y + 7.5, y + 8.4, GILT, 0.02)
            A.rect("gilt", min(-0.5 * q, -0.05 * q), max(-0.5 * q, -0.05 * q), y + 7.85, y + 8.05, GILT, 0.02)
    A.lat("gilt", [(0.06, y + 8.5), (0.24, y + 8.75), (0.2, y + 8.95), (0.0, y + 9.15)], GILT, 6, cx, cz)


def quoins(a, b, L, y0, y1, w=0.0):
    """Portland stone quoins, long and short, at both ends of a wall."""
    n = max(1, int((y1 - y0) / 0.95)); g = (y1 - y0) / n
    for i in range(n):
        l = 1.15 if i % 2 else 0.7
        for q in (-1, 1):
            u0, u1 = sorted((q * L / 2, q * (L / 2 - l)))
            A.rect("stone", u0, u1, y0 + i * g, y0 + (i + 1) * g - 0.03, PORT, w + 0.05)


def norman(o, d=0.55, arch=0.32):
    """A round-headed window with its Portland surround."""
    A.recess("stone", o, d, PORT, DARK, 0.0, 0.8, pmat="glass", n=3)
    A.band("stone", o, arch, PORT, 0.07, foot=True, n=3)


def white_tower():
    B = WT_BODY
    S, lo = WT_S, WT_S - 3.5
    A.mould("rubble", B, [(1.1, lo), (0.9, S + 0.6), (0.5, S + 1.6)], RAG_D)
    A.mould("stone", B, [(0.5, S + 1.6), (0.0, S + 2.2)], PORT)
    I = offset(B, -1.2)
    emit([cap(I, S + 23.6, LEAD)] + parapet_inner(B, S + 23.6, WT_CREN), None)
    merlons_poly(B, WT_CREN, depth=0.75, h=WT_MER - WT_CREN - 0.1, step=2.7, mw=1.5, c=WT)
    for a, b, L, t, n in edges(B):
        with side(b, a):
            if L > 12:
                k = 5
                al, blind = [], []
                south = n[1] > 0.9
                cs = [8.9, 15.7, 22.4, 28.4] if south else [L * (j + 0.5) / k for j in range(k)]
                ps = [0.95, 5.0, 12.3, 19.0, 25.6, L - 0.95] if south else [min(max(L * j / k, 0.95), L - 0.95) for j in range(k + 1)]
                for j, u in enumerate(cs):
                    u -= L / 2
                    door = south and j == 0
                    al.append(op(u, 1.75 if not door else 2.3, S + 5.6 if not door else S + 4.6, S + 8.9, 0.87 if not door else 1.15))
                    al.append(op(u, 1.55, S + 13.0, S + 15.5, 0.77))
                    if (south and j < 2) or (not south and j == 2):
                        for du in (-1.75, -0.8, 0.8, 1.75):      # the arcade of the gallery
                            o = op(u + du, 0.72, S + 18.2, S + 20.2, 0.36)
                            A.flat("glass", A.shape(o, 0.0, 2), DARK, 0.04)
                            A.band("stone", o, 0.17, PORT, 0.08, foot=True, n=2)
                    else:
                        al.append(op(u, 1.4, S + 18.0, S + 20.3, 0.7))
                    blind.append(op(u, 3.3, S + 11.2, S + 16.6, 1.65))
                A.wall("rubble", -L / 2, L / 2, lo, S + 25.2, WT, 0.0, al, 3)
                for o in al:
                    norman(o)
                for o in blind:
                    A.band("stone", o, 0.3, PORT, 0.1, n=5)
                for y in (S + 10.4,):
                    A.cornice("stone", -L / 2, L / 2, y, 0.3, 0.22, PORT)
                for u in ps:                                     # the pilaster buttresses
                    u -= L / 2
                    for d, y0, y1 in ((0.75, S + 1.0, S + 10.6), (0.55, S + 10.6, S + 17.0), (0.35, S + 17.0, S + 24.6)):
                        A.bx("rubble", u - 0.55, u + 0.55, y0, y1, 0.0, d, WT, "Z")
                        for q in (-1, 1):
                            u0, u1 = sorted((u + q * 0.55, u + q * 0.98))
                            A.bx("stone", u0, u1, y0, y1, 0.0, d, PORT, "xXZ")
                        A.up("stone", [(u - 0.98, y1, d), (u + 0.98, y1, d), (u + 0.98, y1 + 0.5, 0.0), (u - 0.98, y1 + 0.5, 0.0)], PORT)
            else:
                rows = [op(0.0, min(1.3, 0.4 * L), y0, y1, min(1.3, 0.4 * L) / 2) for y0, y1 in ((S + 5.8, S + 8.4), (S + 13.0, S + 15.4), (S + 18.0, S + 20.2))] if L > 1.9 else []
                A.wall("rubble", -L / 2, L / 2, lo, S + 25.2, WT, 0.0, rows, 3)
                for o in rows:
                    norman(o, 0.4, 0.22)
                for q in (-1, 1):
                    u0, u1 = sorted((q * L / 2, q * (L / 2 - min(0.45, L / 5))))
                    A.rect("stone", u0, u1, S + 2.2, S + 24.6, PORT, 0.12)
                A.cornice("stone", -L / 2, L / 2, S + 10.4, 0.3, 0.2, PORT)
            A.cornice("stone", -L / 2, L / 2, S + 25.2, 0.35, 0.2, PORT)
            A.rect("rubble", -L / 2, L / 2, S + 25.2, WT_CREN, WT, 0.02)
    for k, P in WT_TUR.items():
        cx, cz = centroid(P)
        if k == "ne":
            r = float(np.mean([math.dist((cx, cz), p) for p in P]))
            A.lat("rubble", [(r + 0.9, lo), (r + 0.7, S + 0.6), (r, S + 2.2), (r, WT_TT - 0.4)], WT, 20, cx, cz)
            for y in (S + 10.4, S + 17.0, S + 25.2, WT_TT - 1.0):
                A.lat("stone", [(r, y), (r + 0.18, y + 0.12), (r + 0.18, y + 0.35), (r, y + 0.45)], PORT, 20, cx, cz)
            A.lat("stone", [(r, WT_TT - 0.7), (r + 0.4, WT_TT - 0.3), (r + 0.4, WT_TT), (r * 0.7, WT_TT + 0.1)], SLATE, 20, cx, cz)
            cupola(cx, cz, WT_TT, r * 0.80)
            for y0, h in ((S + 6.5, 2.0), (S + 13.5, 1.8), (S + 21, 1.5), (S + 26.6, 1.8), (S + 29.6, 1.3)):
                for q in range(8):
                    with at(45 * q, cx, cz):
                        o = op(0.0, 0.8, y0, y0 + h, 0.4)
                        A.flat("glass", A.shape(o, 0.0, 2), DARK, r + 0.03)
                        A.band("stone", o, 0.2, PORT, r + 0.08, foot=True, n=2)
        else:
            A.mould("rubble", P, [(0.8, lo), (0.6, S + 0.6), (0.0, S + 2.2)], RAG_D)
            emit([walls(P, S, WT_TT - 0.45, WT)])
            A.mould("lead", P, [(0.0, WT_TT - 0.7), (0.5, WT_TT - 0.25), (0.5, WT_TT), (0.0, WT_TT + 0.35)], SLATE, top=LEAD)
            r = min(min_rect(P)[3], min_rect(P)[4]) * 0.84
            cupola(cx, cz, WT_TT + 0.3, r)
            for a, b, L, t, n in edges(P):
                if L < 2.5:
                    continue
                with side(b, a):
                    quoins(a, b, L, S + 2.2, WT_TT - 0.8)
                    for y in (S + 10.4, S + 25.0):
                        A.cornice("stone", -L / 2, L / 2, y, 0.3, 0.16, PORT, ends=True)
                    for us, y0, w, h in (((0.0,), S + 13.4, 0.65, 1.7), ((-0.95, 0.95), S + 27.2, 0.75, 1.6), ((-0.95, 0.95), S + 30.6, 0.5, 0.95)):
                        for u in us:
                            o = op(u, w, y0, y0 + h, w / 2)
                            A.flat("glass", A.shape(o, 0.0, 2), DARK, 0.05)
                            A.band("stone", o, 0.17, PORT, 0.1, foot=True, n=2)
    fx, fz = centroid(WT_TUR["sw"])                              # the flagstaff
    fx, fz = fx - 0.5, fz - 6.0
    A.prism("hierro", 0.13, 0.07, S + 23.6, S + 44.5, WHITE, 6, fx, fz, caps="")
    A.ball("gilt", fx, S + 44.6, fz, 0.2, GILT, 6)
    BL, RD, WH = (0.09, 0.15, 0.42), (0.75, 0.09, 0.12), (0.94, 0.94, 0.93)
    for a in (0, 180):
        q = 1 if a == 0 else -1
        with at(a, fx, fz):
            f = lambda u0, u1, y0, y1, c, w: A.rect("tela", min(q * u0, q * u1), max(q * u0, q * u1), y0, y1, c, w)  # noqa: B023,E731
            y = S + 41.5
            f(0.15, 4.95, y, y + 2.4, BL, 0.02)
            for p0, p1 in (((0.15, y), (4.95, y + 2.4)), ((0.15, y + 2.4), (4.95, y))):
                A.bar("tela", (q * p0[0], p0[1]), (q * p1[0], p1[1]), 0.42, WH, 0.03); A.bar("tela", (q * p0[0], p0[1]), (q * p1[0], p1[1]), 0.15, RD, 0.035)
            f(0.15, 4.95, y + 0.8, y + 1.6, WH, 0.04); f(2.15, 2.95, y, y + 2.4, WH, 0.04)
            f(0.15, 4.95, y + 0.96, y + 1.44, RD, 0.045); f(2.31, 2.79, y, y + 2.4, RD, 0.045)
    # the timber stair to the first-floor entrance on the south (OSM way 369135775)
    out = []
    for i, hh in ((932980673, 2.2), (932980676, 2.2), (932980674, 4.0), (932980677, 4.0), (932980675, 4.6), (932980678, 4.6)):
        P = ccw(R(i))
        out.append(cap(P, S + hh, (0.42, 0.30, 0.20)))
        for x, z in P:
            A.bx("wood", x - 0.12, x + 0.12, S - 0.5, S + hh + 1.0, z - 0.12, z + 0.12, BEAM, "xXzZY")
        for a, b, L, t, n in edges(P):
            with side(b, a):
                for y in (hh - 0.25, hh + 0.5, hh + 0.95):
                    A.bx("wood", -L / 2, L / 2, S + y, S + y + 0.12, -0.06, 0.06, WOOD, "zZY")
    emit(out, "wood")
    return [], R(369135775)


def parapet_inner(B, y0, y1):
    """The inner face of the parapet round the roof."""
    I = offset(B, -1.2)
    return [walls(I, y0, y1, WT, hole=True), cap(B, y1, PORT, holes=[I])]


def arch_pts(u, y0, w, h, seg=4):
    pts = [(u - w / 2, y0), (u + w / 2, y0), (u + w / 2, y0 + h - w / 2)]
    pts += [(u + w / 2 * math.cos(q), y0 + h - w / 2 + w / 2 * math.sin(q)) for q in np.linspace(0, math.pi, seg + 2)[1:-1]]
    pts += [(u - w / 2, y0 + h - w / 2)]
    return pts


def slit(cx, cz, r, ang, y0, w=0.5, h=1.3):
    n = np.array([math.cos(ang), math.sin(ang)])
    a = np.array([cx, cz]) + n * (r + 0.02)
    f = Face(a, np.array([-n[1], n[0]]), n)
    return f.poly(arch_pts(0, y0, w, h, 3), DARK, 0.03)


# ── Inner curtain and its towers ─────────────────────────────────────────────
ORIGIN = np.array([0.0, 0.0])
INNER_WALLS = [369135044, 369135032, 369143426, 369143427, 369143089, 369143069, 369142727, 369142729,
               369139031, 369139034, 369139035, 369135042]
TOWERS = {  # outline: height above the ward (m), from OSM where mapped, else estimated from photographs
    369135027: 15.0, 369135026: 15.5, 369143424: 14.0, 369143087: 13.0, 369143068: 13.0, 369142725: 14.0,
    369142726: 14.5, 369139029: 14.0, 369139028: 14.0, 369135029: 13.5}
TOWER_PARTS = [933937198, 933937199, 933937201, 933937200, 933937202, 933937203]   # Salt, Lanthorn, Bloody
CURTAIN_IN = 9.0


def inner_curtain():
    out = []
    for i in INNER_WALLS:
        P = ccw(R(i))
        cx, cz = centroid(P)
        g0 = gf(cx, cz)
        lo = min(gf(x, z) for x, z in P) - 4.5
        top = g0 + CURTAIN_IN
        out.append(walls(P, lo, top, RAG))
        out.append(cap(P, top, PAVE))
        cdir = np.array([cx, cz]) - ORIGIN
        # merlons on the outer side (away from the White Tower), a low parapet on the inner side
        out += merlons_poly(P, top, depth=0.6, h=1.6, step=2.4, mw=1.3, c=RAG, minlen=4.0,
                            skip=lambda a, b, n: float(np.dot(n, cdir)) < 0)
        out += windows(P, [3.0], 9.0, w=0.45, h=1.4, minlen=8, ground=g0,
                       skip=lambda a, b, n: float(np.dot(n, cdir)) < 0)
    for i, h in TOWERS.items():
        P = ccw(R(i))
        cx, cz = centroid(P)
        g0 = gf(cx, cz)
        lo = min(gf(x, z) for x, z in P) - 4.5
        top = g0 + h
        out.append(walls(P, lo, top, RAG))
        out.append(cap(offset(P, -0.6), top - 0.3, LEAD))
        out += parapet(P, top - 0.3, th=0.6, h=0.5, c=RAG, cop=PORT, mh=1.1, mstep=2.2)
        out += windows(P, [4.0, 8.5], 3.2, w=0.7, h=1.7, minlen=2.5, margin=0.6, ground=g0)
        foot(P, lo, g0 - 2.0, RAG, top - 0.5)
    for i in TOWER_PARTS:
        t = T(i)
        P = ccw(R(i))
        cx, cz = centroid(P)
        g0 = gf(cx, cz)
        h = float(t["height"]); mh = float(t.get("min_height", 0))
        lo = g0 + mh if mh else min(gf(x, z) for x, z in P) - 4.5
        top = g0 + h
        out.append(walls(P, lo, top, RAG))
        out.append(cap(offset(P, -0.5), top - 0.3, LEAD))
        out += parapet(P, top - 0.3, th=0.5, h=0.5, c=RAG, cop=PORT, mh=1.1, mstep=2.2)
        if not mh:
            out += windows(P, [4.0, 8.5], 3.4, w=0.7, h=1.7, minlen=2.5, margin=0.6, ground=g0)
            foot(P, lo, g0 - 2.0, RAG, top - 0.5)
    # the Bell Tower's white timber belfry
    cx, cz = centroid(R(369135027))
    y = gf(cx, cz) + 15.0
    out.append(box(2.0, 2.2, 2.0, (0.93, 0.92, 0.88)).T(cx, y, cz))
    out.append(lathe([(1.25, 0), (1.0, 0.7), (0.4, 1.6), (0.08, 2.2), (0.0, 2.3)], LEAD, 8).T(cx, y + 2.2, cz))
    return out


# ── Outer curtain, bastions, moat, causeway, wharf ──────────────────────────
OUTER = ccw(simplify(R(509001534), 0.7))
DITCH = R(370870752)


def outer_curtain():
    """The outer curtain: its outer face on OSM way 509001534, 3 m thick, from the moat up to 4.2 m above the
    outer ward, a parapet with merlons; Legge's Mount and Brass Mount; the casemates inside it."""
    out = []
    Po = OUTER
    Pi = offset(Po, -3.0)
    n = len(Po)
    top = [max(gf(*Pi[i]) + 4.2, -0.2) for i in range(n)]
    for i in range(n):
        j = (i + 1) % n
        a, b, ai, bi = Po[i], Po[j], Pi[i], Pi[j]
        L = math.dist(a, b)
        if L < 0.05:
            continue
        ya, yb = top[i], top[j]
        V = [(a[0], MOAT - 1.5, a[1]), (b[0], MOAT - 1.5, b[1]), (b[0], yb, b[1]), (a[0], ya, a[1]),
             (ai[0], gf(*ai) - 1.5, ai[1]), (bi[0], gf(*bi) - 1.5, bi[1]), (bi[0], yb, bi[1]), (ai[0], ya, ai[1])]
        F = [(0, 1, 2), (0, 2, 3), (5, 4, 7), (5, 7, 6), (3, 2, 6), (3, 6, 7)]
        mid = ((a[0] + bi[0]) / 2, (ya + yb) / 2 - 3, (a[1] + bi[1]) / 2)
        out.append(orient_out(Mesh(V, F, RAG), mid))
        # the parapet and its merlons along the outer face
        t = (np.array(b) - np.array(a)) / L
        nn = np.array([t[1], -t[0]])
        f = Face(np.array(a), t, nn)
        out.append(f.slab(0, L, ya, ya + 1.0, -0.6, 0.0, RAG, ya, yb + 1.0 - 1.0 + (0)))
        out[-1] = f.slab(0, L, ya, ya + 1.0, -0.6, 0.0, RAG, y0b=yb, y1b=yb + 1.0)
        k = int(L // 2.4)
        for m in range(k):
            u = (m + 0.5) * L / k
            yy = lerp(ya, yb, u / L) + 1.0
            with side(b, a):
                v = L / 2 - u
                A.bx("rubble", v - 0.6, v + 0.6, yy - 0.3, yy + 1.0, -0.6, 0.0, RAG, "xXzZ")
                for q in (0.08, -0.68):
                    A.up("stone", [(v - 0.65, yy + 0.98, q), (v + 0.65, yy + 0.98, q), (v + 0.65, yy + 1.2, -0.3), (v - 0.65, yy + 1.2, -0.3)], PORT)
                if m % 4 == 2 and yy - MOAT > 5 and not (-75 < a[0] + t[0] * u < -40 and a[1] > 60):                 # arrow loops with their dressed surrounds
                    A.rect("stone", v - 0.32, v + 0.32, yy - 4.4, yy - 2.0, PORT, 0.05)
                    A.rect("glass", v - 0.08, v + 0.08, yy - 4.2, yy - 2.2, DARK, 0.08)
                    A.rect("glass", v - 0.24, v + 0.24, yy - 3.2, yy - 3.0, DARK, 0.081)
        if L > 2:
            with side(b, a):
                for q in (0,):
                    A.add("stone", [(-L / 2, yb - 0.1, 0.16), (L / 2, ya - 0.1, 0.16), (L / 2, ya + 0.12, 0.16), (-L / 2, yb + 0.12, 0.16)], PORT, (0, 0, 1))
        # a batter at the foot of the wall, in the moat
        out.append(f.slab(0, L, MOAT - 1.0, MOAT + 1.6, 0.0, 0.8, RAG_D))
    # bastions
    for i, h in ((193463786, 10.0), (925643342, 10.0)):
        P = ccw(R(i))
        cx, cz = centroid(P)
        top = gf(cx, cz) + 4.6
        out.append(walls(P, MOAT - 1.5, top, RAG))
        out.append(cap(P, top, GRASS_D))
        out += parapet(P, top, th=0.7, h=1.0, c=RAG, cop=PORT, mh=1.0, mstep=2.6)
    return out


def casemates():
    """Houses in the casemates along the inside of the outer curtain (slate roofs)."""
    out = []
    for i in [936720731, 936720739, 936720740, 936720741, 936720733, 936720734, 936720735, 936720736, 936720738,
              933937192, 933937193, 933937194, 193601887]:
        t = T(i)
        P = ccw(R(i))
        h = float(t.get("height", 6))
        mh = float(t.get("min_height", 0))
        cx, cz = centroid(P)
        g0 = gf(cx, cz)
        if mh:
            continue
        e = g0 + h - 1.8
        out.append(walls(P, g0 - 2.0, e, RAG))
        if is_rect(P):
            out.append(rect_roof(P, e, 2.2, "gabled", SLATE))
            out += gable_ends(P, e, 2.2, RAG)
            out.append(cap(P, e, RAG))
        else:
            out.append(skeleton_roof(P, e, 2.2, SLATE, maxlen=2.5))
        cdir = np.array([cx, cz])
        out += windows(P, [1.0, 3.6], 4.0, w=0.9, h=1.4, minlen=6, ground=g0, arch=False,
                       skip=lambda a, b, n, cdir=cdir: float(np.dot(n, cdir)) > 0)
    # North Bastion
    P = ccw(R(936720737))
    cx, cz = centroid(P)
    top = gf(cx, cz) + 8.0
    out.append(walls(P, MOAT - 1.5, top, RAG)); out.append(cap(P, top - 0.3, LEAD))
    out += parapet(P, top - 0.3, th=0.6, h=0.6, c=RAG, cop=PORT)
    return out


# The top of the counterscarp (the moat's outer edge, «The Ditch» outer side every ≤ 15 m): the ground 28 m
# outside it (tools/terrain.py, Terrain Tiles, minus 9.6 m), smoothed; the wharf level along the river side and
# the entrance level by the Middle Tower.
COUNTERSCARP = json.loads("[[-154.3, 24.0, -3.3], [-154.1, 18.5, -3.3], [-152.2, 12.6, -3.3], [-148.3, -0.5, -3.6], [-144.5, -13.6, -3.0], [-140.6, -26.7, -2.2], [-136.8, -39.8, -1.3], [-132.9, -53.0, -0.5], [-129.1, -66.1, 0.0], [-125.2, -79.2, 0.7], [-121.4, -92.3, 1.2], [-117.5, -105.4, 1.6], [-114.6, -111.2, 1.9], [-111.0, -114.7, 2.1], [-105.4, -116.7, 2.0], [-91.6, -119.5, 1.9], [-77.8, -122.4, 1.8], [-64.1, -125.2, 1.6], [-50.3, -128.1, 1.4], [-36.5, -130.9, 1.2], [-22.7, -133.8, 1.0], [-9.0, -136.6, 0.9], [4.8, -139.5, 0.9], [18.6, -142.3, 1.0], [21.1, -142.5, 1.0], [25.3, -141.7, 1.0], [37.8, -137.4, 1.0], [50.2, -133.1, 0.9], [62.7, -128.8, 0.8], [75.2, -124.6, 0.9], [87.6, -120.3, 0.9], [100.1, -116.0, 0.9], [103.0, -114.5, 0.8], [104.8, -112.9, 0.6], [106.2, -110.3, 0.2], [107.2, -107.7, -0.2], [107.2, -104.7, -0.7], [106.9, -92.5, -1.1], [106.6, -80.2, -1.7], [106.3, -68.0, -2.1], [108.3, -64.2, -2.3], [113.8, -61.1, -2.2], [120.5, -57.6, -2.1], [125.6, -55.7, -2.0], [124.9, -42.2, -1.8], [124.3, -28.6, -1.8], [123.6, -15.1, -2.1], [122.9, -1.5, -2.2], [122.2, 12.0, -2.3], [121.6, 25.5, -2.4], [120.9, 39.1, -2.6], [120.2, 52.6, -2.7], [119.6, 66.2, -2.8], [118.9, 79.7, -2.9], [117.7, 94.1, -3.0], [117.0, 97.7, -3.2], [116.2, 102.0, -3.5], [113.9, 107.6, -4.6], [100.2, 107.3, -4.6], [86.6, 106.9, -4.6], [72.9, 106.6, -4.6], [59.2, 106.3, -4.6], [57.9, 106.2, -4.6], [57.5, 106.2, -4.6], [56.0, 106.0, -4.6], [53.5, 105.9, -4.6], [43.0, 105.8, -4.6], [32.4, 105.8, -4.6], [28.9, 105.6, -4.6], [17.0, 102.2, -4.6], [5.2, 98.8, -4.6], [-6.6, 95.3, -4.6], [-18.5, 91.9, -4.6], [-27.8, 89.0, -4.6], [-37.1, 86.1, -4.6], [-38.8, 91.7, -4.6], [-48.8, 88.8, -4.6], [-58.8, 85.8, -4.6], [-67.5, 83.3, -4.6], [-76.2, 80.8, -4.6], [-74.0, 73.4, -4.6], [-85.5, 69.9, -4.6], [-96.9, 66.4, -4.6], [-108.3, 62.9, -4.6], [-119.8, 59.4, -4.6], [-118.7, 57.8, -4.6], [-125.0, 56.0, -4.6], [-129.3, 56.6, -4.6], [-136.5, 56.1, -4.6], [-147.2, 53.7, -3.3], [-154.6, 51.9, -3.3], [-162.1, 50.1, -3.3], [-163.9, 44.9, -3.3], [-164.5, 39.5, -3.3], [-163.9, 34.0, -3.3], [-161.9, 30.4, -3.3]]")


def moat_and_counterscarp():
    out = []
    pts, tris = triangulate(DITCH)
    out.append(flip_up(Mesh(np.stack([pts[:, 0], np.full(len(pts), MOAT), pts[:, 1]], 1), tris[:, ::-1], GRASS_D)))
    run = [(p[0], p[1]) for p in COUNTERSCARP]
    sm = [p[2] for p in COUNTERSCARP]
    for k in range(len(run) - 1):
        a, b = run[k], run[k + 1]
        L = math.dist(a, b)
        if L < 0.05:
            continue
        t = (np.array(b) - np.array(a)) / L
        nrm = np.array([-t[1], t[0]])
        q = (np.array(a) + np.array(b)) / 2 + nrm * 1.0
        if pip(q[0], q[1], DITCH):
            nrm = -nrm                              # nrm points away from the moat
        f = Face(np.array(a), t, -nrm)              # the face looks into the moat
        out.append(f.slab(0, L, MOAT - 1.2, sm[k], 0.0, -1.0, RAG_D, y0b=MOAT - 1.2, y1b=sm[k + 1]))
        out.append(f.slab(0, L, sm[k], sm[k] + 0.25, 0.15, -4.0, PAVE, y0b=sm[k + 1], y1b=sm[k + 1] + 0.25))
        if sm[k] > WHARF_Y + 0.5 and not (a[0] < -140 and a[1] > 0):
            # a low parapet along the top of the counterscarp
            out.append(f.slab(0, L, sm[k] + 0.25, sm[k] + 1.1, 0.0, -0.35, RAG, y0b=sm[k + 1] + 0.25, y1b=sm[k + 1] + 1.1))
    return out


def causeway():
    """The stone causeway from the Middle Tower to the Byward Tower over the moat (OSM way 933458086 is its
    south side)."""
    out = []
    S = R(933458086)
    a = np.array([-159.0, 23.5]); b = np.array([-133.5, 34.5])
    t = (b - a) / np.linalg.norm(b - a); L = float(np.linalg.norm(b - a))
    nrm = np.array([t[1], -t[0]])
    for side in (-1, 1):
        f = Face(a + nrm * side * 3.6, t, nrm * side)
        out.append(f.slab(0, L, MOAT - 1.0, ENTRY + 1.1, -0.5, 0.0, RAG))
        out.append(f.slab(0, L, ENTRY + 1.1, ENTRY + 1.3, -0.6, 0.1, PORT))
        for u in (L * 0.33, L * 0.66):
            out.append(f.poly(arch_pts(u, MOAT, 3.6, 2.6, 5), DARK, 0.04))
    f = Face(a, t, nrm)
    out.append(f.slab(0, L, ENTRY - 0.6, ENTRY, -3.2, 3.2, PAVE))
    return out


def wharf():
    """Tower Wharf: from the moat's retaining wall to the river wall (OSM way 256565162)."""
    river = R(256565162)
    edge = R(237302811)
    river = [p for p in river if p[0] < 70] + [(100.0, 141.0)]
    P = list(river) + [(106.0, 124.0), (114.0, 108.0), (59.0, 106.0)] + [p for p in edge if p[0] > -137][0:] + [(-139.0, 66.0), (-131.0, 81.0)]
    P = [p for k, p in enumerate(P) if k == 0 or math.dist(p, P[k - 1]) > 0.3]
    out = [extrude(ccw(P), WHARF_Y - 2.0, WHARF_Y, WHARF, top_c=WHARF)]
    # the river wall
    for k in range(len(river) - 1):
        a, b = np.array(river[k], float), np.array(river[k + 1], float)
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L
        nrm = np.array([t[1], -t[0]])
        q = (a + b) / 2 + nrm
        if pip(q[0], q[1], P):
            nrm = -nrm
        f = Face(a, t, nrm)
        out.append(f.slab(0, L, -9.5, WHARF_Y + 0.05, 0.0, 0.9, RAG_D))
        out.append(f.slab(0, L, WHARF_Y, WHARF_Y + 0.9, -0.5, 0.2, PORT))       # the coping / parapet
    return out, P


def trees():
    """The mapped trees (OpenStreetMap nodes): planes along the wharf and in the moat, limes and others in
    the wards. Each one a trunk, a few boughs and irregular clumps of foliage."""
    out = []
    inside_outer = OUTER
    for k, (x, z) in enumerate(D["trees"]):
        in_moat = bool(pip(x, z, DITCH))
        in_ward = bool(pip(x, z, inside_outer))
        in_wharf = bool(pip(x, z, WHARF_P))
        if not (in_moat or in_ward or in_wharf):
            continue
        rr = np.random.default_rng(100 + k)
        if in_ward:
            y = gf(x, z); h = rr.uniform(11, 15)
        elif in_moat:
            y = MOAT; h = rr.uniform(14, 19)
        else:
            y = WHARF_Y; h = rr.uniform(15, 20)
        out += tree(x, y, z, h, rr)
    return out


def tree(x, y, z, h, rr):
    A.leafy(x, z, y, h, h * 0.36, tuple(np.clip(np.array(LEAF) * rr.uniform(0.92, 1.12), 0, 1)), int(rr.integers(1e5)), n=11, trunk=0.03 * h)
    return []


# ── Inside the walls: floor, lawns, buildings ────────────────────────────────
LAWNS = [160628294, 160628311, 160628315, 369135777]


def floor():
    """The ground of the inner and outer wards: a 3 m grid on the level function g, inside the outer curtain."""
    Pi = offset(OUTER, -1.2)
    c = 3.0
    xs = np.arange(-140, 110, c); zs = np.arange(-125, 100, c)
    X, Z = np.meshgrid(xs, zs)
    ins = pip(X + c / 2, Z + c / 2, Pi)
    V, F = [], []
    idx = {}

    def vid(i, j):
        k = (i, j)
        if k not in idx:
            x, z = xs[0] + i * c, zs[0] + j * c
            idx[k] = len(V); V.append((x, gf(x, z), z))
        return idx[k]
    for j in range(len(zs)):
        for i in range(len(xs)):
            if not ins[j, i]:
                continue
            a, b, cc, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            F += [(a, d, cc), (a, cc, b)]
    m = flip_up(Mesh(V, F, PAVE))
    m.paint(lambda v: np.clip(np.outer(0.93 + 0.12 * fbm(v, 0.05, 5, 2), PAVE), 0, 1))
    out = [m]
    for i in LAWNS:
        out.append(draped(ccw(R(i)), lambda x, z: g(x, z) + 0.12, GRASS, 5.0))
    return out


INNER_BUILDINGS = (list(range(932849968, 932849978)) + list(range(932882373, 932882380)) + [932882384, 629768767, 932882383]
                   + [932897913, 932897914, 932897915, 932897916, 932897917, 932897918, 932897919, 932897920]
                   + [933043558, 369135031, 933043555, 933043556, 933043554, 933043551, 933043553, 933043557, 933043561,
                      933043562, 933043559, 933043560, 933043563, 933043547, 933043546, 933043564, 933043565, 933043566,
                      933043567, 933043545, 933043548, 933043549, 933043550, 369143429, 933300396, 933300397, 933300398,
                      933300399])
MERLONED = set(range(932849968, 932849978)) | {932882373, 932882374, 932882375, 932882376, 932882384, 629768767}


def inner_buildings():
    out = []
    for i in INNER_BUILDINGS:
        t = T(i)
        if t.get("building:part") == "roof":
            # a roof sitting on another part (Waterloo Block): the roof only
            P = ccw(R(i))
            cx, cz = centroid(P)
            g0 = gf(cx, cz)
            mh = float(t.get("min_height", 0)); rh = float(t.get("roof:height", 3))
            out.append(rect_roof(P, g0 + mh, rh, "gabled", SLATE, over=0.0))
            out += gable_ends(P, g0 + mh, rh, PALE)
            continue
        merl = i in MERLONED and t.get("roof:shape", "flat") == "flat"
        h = float(t.get("height", 10))
        win = None
        if not t.get("min_height") and h >= 6:
            rows = [r for r in (1.2, 4.6, 8.0, 11.4, 14.8) if r + 1.8 < h - float(t.get("roof:height", 0)) - 0.6]
            win = (rows, 3.4)
        out += osm_part(i, merl=merl, win=win)
    # the clock on the Waterloo Block's central tower, ruins of the Wardrobe Tower and the innermost ward wall
    for i, h in ((369135035, 4.0), (369136189, 5.0)):
        P = ccw(R(i))
        cx, cz = centroid(P)
        out.append(extrude(P, gf(cx, cz) - 1.5, gf(cx, cz) + h, RAG_D, top_c=RAG))
    for i, h in ((1002587185, 2.0), (1002587184, 3.5)):          # Coldharbour Gate, the Roman city wall
        S = R(i)
        for k in range(len(S) - 1):
            a, b = np.array(S[k], float), np.array(S[k + 1], float)
            L = float(np.linalg.norm(b - a))
            if L < 0.3:
                continue
            t = (b - a) / L
            f = Face(a, t, np.array([t[1], -t[0]]))
            y = gf(*((a + b) / 2))
            out.append(f.slab(0, L, y - 1.0, y + h, -0.9, 0.9, RAG_D))
    return out


def gates_and_river_front():
    """Byward and Middle Towers (west entrance), St Thomas's Tower with Traitors' Gate, the Cradle, Well and
    Develin Towers, and the small buildings on Water Lane — OSM building:parts."""
    out = []
    # Byward Tower (base on the entrance level)
    for i in (933458085, 933458084, 933458082, 933458083, 933458081):
        t = T(i)
        merl = i == 933458085
        out += osm_part(i, merl=merl, ground=ENTRY, base=MOAT - 1.5 if i == 933458085 else None,
                        win=([2.0, 6.5], 3.0) if i == 933458085 else None)
    # Middle Tower
    for i in (933458087, 933458088, 933458089):
        out += osm_part(i, merl=True, ground=ENTRY, col=PALE, base=MOAT - 1.5 if i == 933458087 else None,
                        win=([2.0, 5.5], 3.0) if i == 933458087 else None)
    # the gate passages (dark arches on both fronts)
    for (cx, cz, ang) in ((-165.5, 23.5, 23.3), (-126.0, 40.5, 23.3)):
        t = np.array([math.cos(math.radians(ang + 90)), math.sin(math.radians(ang + 90))])
        nrm = np.array([t[1], -t[0]])
        for s in (-1, 1):
            f = Face(np.array([cx, cz]) + nrm * s * 6.3, t, nrm * s)
            out.append(f.poly(arch_pts(0, ENTRY, 3.4, 5.0, 5), DARK, 0.05))
    # St Thomas's Tower: the stone body, the timber-framed upper storey, the corner turret, the bridge
    out += osm_part(933458078, merl=True, ground=WHARF_Y + 0.4, base=MOAT - 1.5, win=([5.0], 3.6))
    out += osm_part(933458079, ground=WHARF_Y + 0.4, col=RENDER, rcol=TILE)
    out += osm_part(933458080, merl=True, ground=WHARF_Y + 0.4)
    out += osm_part(370870746, ground=-4.0, col=RAG)
    # Traitors' Gate: the water-gate arch on the river front, with its grille
    P = R(933458078)
    zs = max(p[1] for p in P)
    a = np.array([-62.5, 84.0]); b = np.array([-49.0, 87.6])
    t = (b - a) / np.linalg.norm(b - a)
    L = float(np.linalg.norm(b - a))
    f = Face(a, t, np.array([t[1], -t[0]]))
    seg = [(u, MOAT + 0.3 + 3.6 + 1.6 * math.sin(math.pi * u / L)) for u in np.linspace(L, 0, 9)]
    out.append(f.poly([(0, MOAT + 0.3), (L, MOAT + 0.3)] + seg, DARK, 1.0))
    for u in np.linspace(0.8, L - 0.8, 12):
        out.append(f.slab(u - 0.07, u + 0.07, MOAT + 0.3, MOAT + 3.9 + 1.5 * math.sin(math.pi * u / L), 1.05, 1.2, WOOD))
    for yb in (MOAT + 1.6, MOAT + 3.2):
        out.append(f.slab(0.6, L - 0.6, yb, yb + 0.14, 1.05, 1.2, WOOD))
    # the towers on the river front of the outer curtain
    for i in (933937187, 933937188, 933937196, 933937197, 933937195):
        out += osm_part(i, merl=i != 933937195, ground=-4.2, base=MOAT - 1.5)
    out += osm_part(370865636, merl=True, ground=-4.2, base=MOAT - 1.5)
    for i in (370870749, 933942623, 933942624):
        out += osm_part(i, merl=False, rcol=SLATE)
    return out


# ── Assembly ─────────────────────────────────────────────────────────────────
WHARF_P = None


def build():
    global WHARF_P
    wh, WHARF_P = wharf()
    white_tower()
    ms = moat_and_counterscarp()
    for ms_ in (inner_curtain(), outer_curtain() + casemates(), gates_and_river_front() + causeway(), inner_buildings(), ms + wh, trees()):
        emit(ms_)
    emit(floor(), "suelo")


def main():
    build()
    A.save("Q62378", plain=("gilt", "water", "slate"), vary=0.12, freq=0.12, join={"hierro": "lead", "tela": "lead", "wood": "plaster", "teja": "slate"})


if __name__ == "__main__":
    main()
