"""
Parthenon (Q10288) — with the whole Acropolis of Athens on its rock, as it stands today, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monuments: the Parthenon by Iktinos and Kallikrates with Pheidias (447–432 BC); the Propylaia by Mnesikles
(437–432 BC); the Temple of Athena Nike by Kallikrates (c. 427–424 BC); the Erechtheion (421–406 BC); the walls
of Themistokles and Kimon (after 479 / 465 BC); the Beulé Gate (3rd century AD); the Monument of Agrippa
(178 BC / 27 BC). Public domain.

What is modelled:
- The Parthenon as it is today: the three-step crepis on the 31 × 70 m stylobate (69.5 × 30.9 m, en.wikipedia),
  the 8 × 17 fluted Doric columns with entasis and capitals, the four broken columns in the middle of the south
  side, the roofless interior, the entablature (architrave, frieze with triglyphs, cornice) missing over the
  middle of the south side and its frieze and cornice missing over the middle of the north side; of the west pediment
  the two ends of the raking cornice and the broken wall of the tympanum with the casts of two figures, of the east
  one its two corners; the metopes and the west frieze that remain in place, the six columns of each inner porch (three of the east
  porch broken) with their architraves, the west cross wall of the cella with its great door, the stepped ruins of
  the cella walls and the raised cella floor.
- The Erechtheion: the east porch (6 Ionic columns), the roofless main block with its dark Eleusinian frieze,
  the west front on the lower ground with its engaged half-columns and windows, the north porch (6 Ionic
  columns, 3.2 m lower) and the Porch of the Caryatids (6 maidens on a podium, flat roof); the sacred olive tree of
  the Pandroseion.
- The Propylaia: the west portico without its entablature, its middle columns broken, the east one whole up to the
  frieze, the Ionic columns of the central passage (half of them broken), the gate wall with its five doors, the beams and
  coffers put back over the north aisle, the wooden walkway, the Pinakotheke
  (north wing) with its porch, the south wing; the Roman staircase down to the Beulé Gate and its two towers;
  the Monument of Agrippa; the Temple of Athena Nike (4 + 4 Ionic columns, no roof) on its bastion.
- The rock: the plateau (a height field cut to the outline of the Acropolis), the circuit of the walls of
  Kimon and Themistokles with their parapet, going down to the foot of the walls, and below them the rock face
  and slopes going down to about 58 m under the plateau, with scrub on the lower slopes.
- The bare rock of the plateau with the visitors' paths, the blocks and drums laid out over it, grass and a few trees;
  the foundations of the Old Temple of Athena, the round Temple of Rome and Augustus, the Arrephorion, the base of the
  Athena Promachos, the Old Acropolis Museum as a plain low block, the Greek flag on the belvedere; visitors.
- Not modelled: the scaffolding and cranes of the restoration, the Odeon of Herodes Atticus and the Theatre of
  Dionysos (separate monuments on the south slope), the slopes' paths, the interiors.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap — building relation 5723216 (outline way 910010406, 286 building:parts: crepis, every
  column, architrave and frieze pieces, cella walls, pediments — as mapped of the present ruin), way 910010334
  (Erechtheion), relations 12352555 (Propylaia), 12352554 (Athena Nike), 12352551 (Old Temple of Athena), 12352553
  (walls of the Acropolis), 4423249 (outline of the Acropolis), ways 910010374 (Beulé Gate), 426887028 (Monument of
  Agrippa) and others listed below. Heading 77.09° = the axis through the 58 column centres of the Parthenon
  (least squares), the east front (entrance) facing +Z.
- Heights: Parthenon crepis 1.8 m (OSM steps), columns 10.43 m with lower diameter 1.905 m (shaft to 11.37 m,
  echinus and abacus to 12.23 m), entablature 3.29 m (architrave 1.35, frieze 1.35, cornice 0.6, so 13.72 m
  over the stylobate, en.wikipedia), pediment apex ~19.2 m (slope ~13°). OSM gives relative heights that are
  ~8 % low for the columns, so they were remapped to these figures; the heights of the broken columns and of the
  cella ruins follow OSM, scaled the same way. Propylaia: west columns 8.81 m, east 8.53 m (Ø 1.56 m), Ionic
  columns ~10.3 m; Erechtheion: east columns 6.58 m, north porch columns 7.63 m, caryatids 2.31 m on a 1.77 m
  podium; Athena Nike: stylobate 8.27 × 5.64 m, columns 4.07 m; Beulé Gate ~9 m and Monument of Agrippa ~10 m
  over their bases (estimates, ±15 %).
- Ground: EU-DEM 25 m and SRTM 30 m (via OpenTopoData) give the plateau at ≈147–148 m (smoothed; the summit is
  156 m) and the foot of the walls at ≈115–125 m. y = 0 is the plateau at the Parthenon (ground_at [20, 60], the
  open rock north-east of it, the DEM's highest point there); the rock falls 4.5 m to the east portico of the
  Propylaia and 1.8 m more to its west hall (−6.3), the stairs go down to the Beulé Gate (−17); the north porch of
  the Erechtheion and the Pandroseion lie 3.2 m lower than its east porch. The walls stand 10 m (north) to 15 m
  (south) over their foot, the rock goes down to −58. Levels of the plateau: estimates, ±2 m.
Pentelic marble, warm off-white weathered to honey; grey Hymettian marble for the Monument of Agrippa; dark
Eleusinian limestone for the frieze of the Erechtheion; the walls in poros and limestone ashlar.

Axes (docs/MODEL_SPEC.md): +Y up, the east front of the Parthenon faces +Z (heading 77.09°), +X points to
347.09° (the north side). Origin on the ground at the centre of the Parthenon.

    python model_sources/Q10288_parthenon.py   -> models/Q10288/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, triangulate, ring_area, offset, fbm, sstep  # noqa: E402
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, deck, grow, limb, op, rect, save, up  # noqa: E402

QID = "Q10288"
HEADING = 77.09

# ── Colours of the rock ─────────────────────────────────────────────────
ROCK = (0.655, 0.615, 0.55)            # Acropolis limestone
ROCK_R = (0.62, 0.50, 0.41)            # reddish schist / iron stains
PLATEAU = (0.68, 0.65, 0.59)
SCRUB = (0.35, 0.41, 0.25)

# ── Levels (y, metres) ──────────────────────────────────────────────────
Y_PE = -4.5        # east portico of the Propylaia
Y_PW = -6.3        # west hall of the Propylaia, Nike bastion
Y_B = -17.0        # Beulé Gate
Y_BOT = -58.0      # the rock goes down to here
PX = 51.65         # axis of the Propylaia (x)

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes ───────────────────
DATA = json.loads(r"""{"acropolis":[[-56.73,125.25],[-61.44,125.24],[-61.45,129.24],[-56.73,129.24],[-56.73,141.91],[-54.9,142.37],[7.87,128.65],[8.84,133.12],[13.69,132.06],[12.73,127.59],[15.14,127.06],[14.33,123.29],[18.06,120.29],[20.39,113.2],[24.8,104.21],[26.02,100.55],[36.11,91.36],[43.79,88.05],[46.33,74.78],[51.51,64.63],[60.88,57.32],[62.41,55.9],[63.93,54.38],[64.55,53.44],[65.04,52.43],[65.87,50.76],[79.18,45.16],[83.19,25.03],[82.71,5.95],[94.29,-1.72],[95.36,-19.48],[95.41,-20.24],[95.46,-21.18],[96.62,-40.34],[101.9,-69.17],[94.09,-72.45],[91.44,-82.17],[90.14,-99.31],[90.29,-99.84],[89.51,-105.23],[93.25,-106.54],[92.08,-110.87],[88.7,-109.95],[87.03,-113.84],[85.11,-133.83],[79.71,-133.89],[79.76,-137.93],[78.44,-137.95],[79.43,-153.16],[67.31,-153.52],[67.35,-155.17],[65.91,-155.2],[65.84,-156.68],[67.37,-156.66],[67.4,-157.9],[65.77,-157.93],[65.67,-160.02],[67.44,-159.99],[67.46,-161.26],[65.61,-161.29],[65.5,-163.58],[67.5,-163.54],[67.6,-169.08],[65.23,-169.11],[64.98,-174.11],[56.16,-174.32],[56.04,-169.01],[52.44,-169.1],[48.89,-169.18],[49.02,-174.48],[41.75,-174.65],[41.61,-168.6],[41.05,-151.13],[31.41,-154.33],[29.46,-147.99],[25.54,-135.87],[24.11,-135.94],[23.58,-132.67],[-3.75,-88.9],[-3.43,-88.69],[-13.08,-73.24],[-13.42,-73.46],[-21.5,-60.32],[-30.23,-45.77],[-33.02,-40.26],[-34.7,-36.87],[-35.37,-36.85],[-39.92,-27.29],[-42.62,-18.71],[-41.94,-18.09],[-43.34,-6.76],[-46.37,-7.14],[-47.52,5.61],[-44.92,5.94],[-46.53,19.0],[-49.08,18.57],[-50.55,28.24],[-46.85,28.84],[-48.32,40.57],[-52.9,39.92],[-53.29,42.67],[-48.67,43.33],[-49.19,47.54],[-49.88,54.69],[-52.78,54.41],[-53.1,57.53],[-50.17,57.82],[-51.04,66.99],[-53.86,66.74],[-54.07,69.11],[-51.28,69.36],[-51.87,75.6],[-52.03,77.2],[-54.91,76.55],[-55.34,78.49],[-52.22,79.2],[-52.96,86.66],[-55.42,86.38],[-55.64,88.34],[-53.13,88.63],[-53.75,95.49],[-56.99,95.15],[-57.28,98.08],[-54.02,98.41],[-54.3,101.58],[-54.61,104.72],[-58.45,104.34],[-58.82,107.99],[-54.99,108.39],[-56.02,117.09],[-56.73,123.36]],"walls":[[[-56.73,125.25],[-61.44,125.24],[-61.45,129.24],[-56.73,129.24],[-56.73,141.91],[-54.9,142.37],[7.87,128.65],[8.84,133.12],[13.69,132.06],[12.73,127.59],[15.14,127.06],[14.33,123.29],[18.06,120.29],[20.39,113.2],[24.8,104.21],[26.02,100.55],[36.11,91.36],[43.79,88.05],[46.33,74.78],[51.51,64.63],[60.88,57.32],[62.41,55.9],[63.93,54.38],[64.55,53.44],[65.04,52.43],[65.87,50.76],[79.18,45.16],[83.19,25.03],[82.71,5.95],[94.29,-1.72],[95.36,-19.48],[95.41,-20.24],[95.46,-21.18],[96.62,-40.34],[101.9,-69.17],[94.09,-72.45],[91.44,-82.17],[90.14,-99.31],[90.29,-99.84],[89.51,-105.23],[93.25,-106.54],[92.08,-110.87],[88.7,-109.95],[87.03,-113.84],[85.11,-133.83],[79.71,-133.89],[79.71,-133.31],[84.59,-133.27],[86.46,-113.69],[88.33,-109.36],[89.7,-99.88],[89.56,-99.36],[90.87,-82.07],[93.6,-72.03],[101.26,-68.82],[98.27,-52.54],[96.05,-40.41],[95.95,-38.91],[94.88,-20.96],[94.84,-20.17],[94.78,-19.38],[94.32,-11.67],[93.93,-10.81],[93.69,-10.26],[93.6,-9.59],[93.17,-3.14],[92.77,-2.63],[90.65,-1.14],[88.17,0.42],[85.03,2.38],[81.45,4.84],[81.58,6.97],[81.41,7.09],[81.22,7.47],[81.19,7.89],[81.34,8.28],[81.65,8.59],[81.67,8.59],[81.68,8.79],[81.46,8.98],[81.26,9.35],[81.24,9.77],[81.39,10.17],[81.68,10.47],[81.78,10.5],[81.79,10.71],[81.6,10.88],[81.4,11.25],[81.39,11.67],[81.54,12.06],[81.83,12.36],[81.85,12.43],[81.57,14.22],[81.27,16.77],[81.3,17.8],[81.42,20.29],[81.59,20.92],[82.05,22.63],[82.23,23.29],[82.17,23.37],[81.84,23.64],[81.66,24.01],[81.63,24.44],[81.77,24.83],[82.08,25.13],[82.21,25.18],[81.95,25.24],[81.63,25.51],[81.44,25.89],[81.41,26.31],[81.56,26.71],[81.84,26.99],[81.6,27.06],[81.26,27.32],[81.07,27.69],[81.06,28.12],[81.2,28.52],[81.5,28.81],[81.56,28.83],[81.2,28.94],[80.88,29.2],[80.69,29.58],[80.66,30.0],[80.81,30.39],[81.1,30.69],[81.23,30.77],[80.86,30.87],[80.54,31.13],[80.35,31.51],[80.32,31.93],[80.47,32.32],[80.76,32.63],[80.83,32.71],[80.73,33.2],[78.44,44.36],[78.02,44.69],[72.13,47.04],[66.16,48.95],[64.75,49.78],[63.18,51.29],[62.29,52.6],[61.76,53.76],[61.2,55.28],[60.89,55.82],[59.91,56.65],[56.88,59.19],[50.84,64.11],[49.91,65.12],[49.2,66.34],[48.12,68.21],[45.31,74.34],[45.06,75.48],[42.7,87.48],[37.88,89.84],[35.79,90.86],[25.53,100.22],[24.27,103.99],[19.86,112.98],[17.56,119.94],[15.54,121.58],[13.7,123.07],[14.45,126.62],[12.04,127.15],[13.0,131.62],[9.28,132.44],[8.32,127.96],[-3.97,130.65],[-54.89,141.78],[-56.15,141.45],[-56.16,123.4],[-55.45,117.15],[-54.37,108.15],[-53.72,101.63],[-52.39,86.72],[-51.3,75.66],[-48.63,47.6],[-46.27,28.88],[-45.96,19.04],[-43.42,-1.45],[-42.75,-6.85],[-41.33,-18.33],[-41.96,-18.89],[-39.38,-27.08],[-35.01,-36.28],[-34.34,-36.29],[-32.5,-40.0],[-29.73,-45.49],[-21.0,-60.01],[-13.24,-72.66],[-12.9,-72.44],[-2.63,-88.88],[-2.96,-89.08],[6.72,-104.6],[24.12,-132.47],[24.6,-135.33],[25.96,-135.27],[30.0,-147.81],[31.79,-153.59],[35.37,-152.39],[40.74,-150.67],[40.32,-149.34],[40.04,-135.87],[40.01,-132.4],[40.97,-132.42],[41.05,-151.13],[31.41,-154.33],[29.46,-147.99],[25.54,-135.87],[24.11,-135.94],[23.58,-132.67],[-3.75,-88.9],[-3.43,-88.69],[-13.08,-73.24],[-13.42,-73.46],[-21.5,-60.32],[-30.23,-45.77],[-33.02,-40.26],[-34.7,-36.87],[-35.37,-36.85],[-39.92,-27.29],[-42.62,-18.71],[-41.94,-18.09],[-43.34,-6.76],[-46.37,-7.14],[-47.52,5.61],[-44.92,5.94],[-46.53,19.0],[-49.08,18.57],[-50.55,28.24],[-46.85,28.84],[-48.32,40.57],[-52.9,39.92],[-53.29,42.67],[-48.67,43.33],[-49.19,47.54],[-49.88,54.69],[-52.78,54.41],[-53.1,57.53],[-50.17,57.82],[-51.04,66.99],[-53.86,66.74],[-54.07,69.11],[-51.28,69.36],[-51.87,75.6],[-52.03,77.2],[-54.91,76.55],[-55.34,78.49],[-52.22,79.2],[-52.96,86.66],[-55.42,86.38],[-55.64,88.34],[-53.13,88.63],[-53.75,95.49],[-56.99,95.15],[-57.28,98.08],[-54.02,98.41],[-54.3,101.58],[-54.61,104.72],[-58.45,104.34],[-58.82,107.99],[-54.99,108.39],[-56.02,117.09],[-56.73,123.36]],[[78.44,-137.95],[79.43,-153.16],[67.31,-153.52],[67.35,-155.17],[65.91,-155.2],[65.84,-156.68],[67.37,-156.66],[67.4,-157.9],[65.77,-157.93],[65.67,-160.02],[67.44,-159.99],[67.46,-161.26],[65.61,-161.29],[65.5,-163.58],[67.5,-163.54],[67.6,-169.08],[65.23,-169.11],[65.28,-168.05],[64.25,-168.07],[64.49,-163.35],[65.01,-152.79],[65.02,-152.57],[78.35,-152.18],[77.42,-137.96]]],"nike":[[38.16,-142.58],[32.79,-144.3],[35.37,-152.39],[40.74,-150.67],[40.32,-149.34]],"nike_cella":[[38.15,-145.12],[34.28,-146.36],[35.41,-149.9],[39.28,-148.66]],"propylaia":[[41.54,-126.74],[41.58,-131.02],[42.18,-131.02],[43.04,-131.01],[42.93,-115.78],[49.15,-115.74],[49.17,-118.3],[48.77,-118.3],[48.77,-119.39],[49.18,-119.39],[49.18,-119.81],[49.87,-119.81],[49.87,-119.38],[51.05,-119.38],[51.94,-119.37],[52.82,-119.36],[60.91,-119.31],[61.02,-130.9],[61.88,-130.89],[62.49,-130.89],[62.46,-126.53],[64.03,-126.51],[64.07,-132.27],[64.14,-138.09],[77.42,-137.96],[78.44,-137.95],[79.76,-137.93],[79.71,-133.89],[79.71,-133.31],[79.61,-125.53],[61.84,-125.7],[61.78,-118.64],[62.19,-118.64],[62.15,-113.44],[62.98,-113.44],[62.97,-111.16],[63.18,-111.16],[63.14,-106.51],[52.73,-106.58],[51.84,-106.58],[51.24,-106.58],[51.24,-107.21],[50.95,-107.22],[41.99,-107.28],[41.39,-107.28],[41.45,-116.26],[42.07,-116.26],[42.15,-125.9],[33.01,-126.0],[33.1,-135.91],[40.04,-135.87],[40.01,-132.4],[39.96,-126.76]],"old_temple":[[58.14,-30.11],[44.67,-31.08],[42.15,3.16],[55.61,4.13]],"old_temple_in":[[[43.76,0.43],[43.66,1.85],[54.32,2.62],[54.43,1.2]],[[43.86,-0.98],[45.75,-0.84],[46.52,-11.34],[44.63,-11.48]],[[53.41,-10.85],[55.3,-10.71],[54.54,-0.2],[52.64,-0.34]],[[52.34,-10.92],[51.56,-0.42],[46.83,-0.76],[47.61,-11.27]],[[51.4,-12.41],[55.41,-12.12],[55.88,-18.43],[51.87,-18.72]],[[45.2,-19.2],[44.74,-12.89],[49.83,-12.52],[50.3,-18.84]],[[56.52,-27.24],[56.64,-28.8],[45.96,-29.57],[45.31,-20.61],[55.97,-19.83],[56.42,-25.82],[46.75,-26.53],[46.85,-27.93]]],"erechtheion":[[70.25,15.21],[70.28,15.58],[70.88,15.68],[71.47,11.82],[72.16,11.92],[73.31,4.49],[72.98,3.65],[72.79,3.63],[73.25,0.67],[77.67,1.35],[77.93,1.78],[80.04,2.1],[82.01,-10.7],[72.59,-12.14],[72.01,-8.45],[68.04,-9.05],[68.0,-8.77],[61.17,-9.81],[60.91,-9.85],[60.95,-10.09],[58.05,-10.54],[57.1,-4.3],[56.71,-4.36],[56.68,-4.19],[56.67,-3.79],[56.95,-3.58],[58.09,-3.45],[58.27,-3.59],[60.58,-3.24],[58.04,13.35]],"p_columns":[[-14.58,-33.99,0.79,1.8,11.4],[-14.58,-30.19,0.79,1.8,11.4],[-14.58,-25.89,0.79,1.8,11.4],[-14.57,-21.58,0.79,1.8,11.4],[-14.57,-12.98,0.79,1.8,11.4],[-14.56,-17.28,0.79,1.8,11.4],[-14.56,-8.66,0.79,1.8,11.4],[-14.56,-4.37,0.79,1.8,11.4],[-14.56,0.04,0.79,1.8,10.5],[-14.56,8.73,0.79,1.8,4.5],[-14.56,17.35,0.79,1.8,11.4],[-14.55,4.43,0.79,1.8,5.5],[-14.55,13.04,0.79,1.8,9.5],[-14.55,21.66,0.79,1.8,11.4],[-14.55,25.96,0.79,1.8,11.4],[-14.54,30.27,0.79,1.8,11.4],[-14.54,34.06,0.79,1.8,11.4],[-10.79,-34.0,0.79,1.8,11.4],[-10.76,34.05,0.79,1.8,11.4],[-9.95,-28.82,0.7,2.5,11.8],[-9.93,28.86,0.7,2.5,11.8],[-6.5,-34.01,0.79,1.8,11.4],[-6.46,34.05,0.79,1.8,11.4],[-6.21,-28.83,0.7,2.5,11.8],[-6.18,28.85,0.7,2.5,11.8],[-2.2,-34.01,0.79,1.8,11.4],[-2.16,34.03,0.79,1.8,11.4],[-1.98,-28.84,0.7,2.5,11.8],[-1.96,28.84,0.7,2.5,11.8],[1.95,-28.85,0.7,2.5,11.8],[1.98,28.82,0.7,2.5,10.0],[2.18,-34.03,0.79,1.8,11.4],[2.2,34.02,0.79,1.8,11.4],[6.17,-28.86,0.7,2.5,11.8],[6.2,28.81,0.7,2.5,8.0],[6.46,-34.04,0.79,1.8,11.4],[6.49,34.01,0.79,1.8,11.4],[9.93,-28.87,0.7,2.5,11.8],[9.95,28.8,0.7,2.5,6.0],[10.75,-34.05,0.79,1.8,11.4],[10.79,34.0,0.79,1.8,11.4],[14.54,-25.96,0.79,1.8,11.4],[14.55,-34.05,0.79,1.8,11.4],[14.55,-30.26,0.79,1.8,11.4],[14.55,-17.34,0.79,1.8,11.4],[14.56,-21.64,0.79,1.8,11.4],[14.56,-13.04,0.79,1.8,11.4],[14.56,-8.74,0.79,1.8,11.4],[14.56,-4.43,0.79,1.8,11.4],[14.56,-0.03,0.79,1.8,11.4],[14.56,4.37,0.79,1.8,11.4],[14.57,8.67,0.79,1.8,11.4],[14.57,12.97,0.79,1.8,11.4],[14.57,17.28,0.79,1.8,11.4],[14.57,21.59,0.79,1.8,11.4],[14.57,25.89,0.79,1.8,11.4],[14.58,30.2,0.79,1.8,11.4],[14.58,33.99,0.79,1.8,11.4]],"w144928413":[[2.66,59.23],[1.29,58.39],[-0.3,58.15],[-1.87,58.54],[-3.16,59.5],[-4.0,60.88],[-4.24,62.48],[-3.86,64.05],[-2.91,65.35],[-1.53,66.18],[0.07,66.43],[1.63,66.04],[2.93,65.08],[3.76,63.7],[4.0,62.09],[3.62,60.53]],"w144928412":[[36.75,65.18],[36.62,57.33],[28.11,45.83],[20.86,49.25],[15.41,63.43],[15.52,70.98],[32.68,76.23]],"w144928418":[[94.27,-49.54],[93.8,-39.01],[85.75,-39.35],[83.7,-39.44],[84.15,-49.97]],"w426887028":[[67.44,-147.97],[67.1,-144.31],[66.91,-142.22],[61.82,-142.68],[62.36,-148.42]],"w910010374":[[41.61,-168.6],[41.75,-174.65],[49.02,-174.48],[48.89,-169.18],[52.44,-169.1],[56.04,-169.01],[56.16,-174.32],[64.98,-174.11],[65.23,-169.11],[65.28,-168.05],[64.25,-168.07],[52.42,-168.35]],"w910010375":[[-24.29,67.53],[-24.33,73.35],[-23.82,73.35],[-23.83,74.15],[-23.2,74.15],[-23.32,93.29],[-24.45,93.29],[-24.49,99.85],[-25.05,99.85],[-25.2,121.79],[-33.61,121.76],[-33.62,123.93],[-34.94,123.92],[-34.98,129.39],[-47.8,129.33],[-47.77,125.35],[-43.94,125.36],[-43.93,123.88],[-50.83,123.85],[-50.75,109.68],[-44.81,109.71],[-44.74,99.07],[-43.82,99.07],[-43.67,74.9],[-44.6,74.89],[-44.55,67.44],[-37.97,67.47],[-37.95,64.87],[-30.86,64.89],[-30.88,67.5]],"w910010357":[[68.39,-110.7],[69.38,-110.82],[69.48,-119.92],[69.09,-119.92],[69.14,-124.86],[79.26,-124.76],[79.2,-119.83],[79.53,-119.82],[79.44,-111.95],[80.43,-112.05],[81.08,-106.15],[86.9,-106.8],[87.71,-99.33],[69.85,-97.33]],"w910010294":[[12.83,-98.6],[13.31,-98.31],[9.02,-91.36],[31.94,-77.13],[35.88,-84.47],[19.37,-94.72],[18.31,-95.37],[12.5,-98.99]],"Athena Promachos statue place":[52.65,-73.82],"Holy olive tree":[66.63,-12.71],"Pandroseion":[67.19,-16.99]}""")


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def inside(x, z, P):
    ins = False
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def seg_dist(p, a, b):
    p, a, b = np.asarray(p, float), np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(np.dot(p - a, d) / max(np.dot(d, d), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * d)))


def ring_dist(p, P):
    return min(seg_dist(p, P[i - 1], P[i]) for i in range(len(P)))


def densify(P, step):
    out = []
    for i in range(len(P)):
        a, b = np.array(P[i], float), np.array(P[(i + 1) % len(P)], float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [tuple(a + (b - a) * k / n) for k in range(n)]
    return out


def simplify(P, tol):
    """Douglas–Peucker on a closed ring."""
    P = [tuple(p) for p in P]

    def dp(pts):
        if len(pts) < 3:
            return pts
        a, b = pts[0], pts[-1]
        d = [seg_dist(p, a, b) for p in pts[1:-1]]
        k = int(np.argmax(d)) + 1
        if d[k - 1] > tol:
            return dp(pts[:k + 1])[:-1] + dp(pts[k:])
        return [a, b]
    far = max(range(len(P)), key=lambda i: math.dist(P[0], P[i]))
    return dp(P[:far + 1])[:-1] + dp(P[far:] + [P[0]])[:-1]


def tint(c, k=0.02):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


# ── Columns ─────────────────────────────────────────────────────────────
def fluted_shaft(h, rb, rt, c, flutes=20, depth=0.045, rings=5, entasis=0.018):
    """A fluted shaft with entasis, standing on y = 0, no caps (a broken top gets its own cap)."""
    n = flutes * 2
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    k = np.where(np.arange(n) % 2 == 0, 1.0, 1.0 - depth)
    V, F = [], []
    for i in range(rings + 1):
        t = i / rings
        r = rb + (rt - rb) * t + entasis * rb * math.sin(math.pi * t)
        V += [(r * k[j] * math.cos(a[j]), h * t, r * k[j] * math.sin(a[j])) for j in range(n)]
    for i in range(rings):
        for j in range(n):
            jj = (j + 1) % n
            p, q = i * n + j, i * n + jj
            F += [(p, p + n, q + n), (p, q + n, q)]
    return Mesh(V, F, c)


# ── The rock: the plateau ───────────────────────────────────────────────
def top(x, z):
    """Level of the plateau (y) at model x, z: flat around the Parthenon, falling to the Propylaia, the stairs
    down to the Beulé Gate, the lower ground west and north of the Erechtheion."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    y = -4.5 * sstep(-45, -105, z) - 1.8 * sstep(-112, -116, z)
    fore = sstep(41.0, 43.0, x) * sstep(68.0, 66.0, x)
    y = y - fore * 10.7 * np.clip((-133.0 - z) / 35.0, 0, 1)
    low = (sstep(59.5, 61.5, x) * sstep(-40, -37, z) * sstep(-8.5, -10.5, z)
           + sstep(70.0, 72.0, x) * sstep(-10.5, -8.5, z) * sstep(4.5, 2.5, z))
    y = y - 3.2 * np.clip(low, 0, 1)
    return y


def clip_rect(P, x0, x1, z0, z1):
    """Sutherland–Hodgman: a (possibly concave) ring cut to an axis-aligned rectangle."""
    def cut(P, k, v, keep_ge):
        out = []
        n = len(P)
        for i in range(n):
            a, b = P[i - 1], P[i]
            ina = (a[k] >= v) if keep_ge else (a[k] <= v)
            inb = (b[k] >= v) if keep_ge else (b[k] <= v)
            if inb:
                if not ina:
                    t = (v - a[k]) / (b[k] - a[k])
                    out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
                out.append(b)
            elif ina:
                t = (v - a[k]) / (b[k] - a[k])
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        return out
    for k, v, ge in ((0, x0, True), (0, x1, False), (1, z0, True), (1, z1, False)):
        P = cut(P, k, v, ge)
        if len(P) < 3:
            return []
    return P


def plateau(P, cell=3.0):
    """The top of the rock: a height field over the outline P, cut cell by cell to it."""
    P = [tuple(p) for p in P]
    A = np.array(P)
    x0, z0 = A.min(0) - 0.1
    x1, z1 = A.max(0) + 0.1
    V, F = [], []
    nx, nz = int(math.ceil((x1 - x0) / cell)), int(math.ceil((z1 - z0) / cell))
    for i in range(nx):
        for j in range(nz):
            cx0, cz0 = x0 + i * cell, z0 + j * cell
            cx1, cz1 = cx0 + cell, cz0 + cell
            corners = [(cx0, cz0), (cx1, cz0), (cx1, cz1), (cx0, cz1)]
            crosses = np.any((A[:, 0] > cx0) & (A[:, 0] < cx1) & (A[:, 1] > cz0) & (A[:, 1] < cz1))
            ins = [inside(px, pz, P) for px, pz in corners]
            if all(ins) and not crosses and not any(ring_dist(c_, P) < 1e-6 for c_ in corners[:1]):
                # make sure no edge of P passes through the cell
                edge_hit = False
                for k in range(len(P)):
                    (ax, az), (bx, bz) = P[k - 1], P[k]
                    if max(ax, bx) < cx0 or min(ax, bx) > cx1 or max(az, bz) < cz0 or min(az, bz) > cz1:
                        continue
                    edge_hit = True
                    break
                if not edge_hit:
                    o = len(V); V += corners
                    F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
                    continue
            if not any(ins) and not crosses:
                hit = False
                for k in range(len(P)):
                    (ax, az), (bx, bz) = P[k - 1], P[k]
                    if max(ax, bx) < cx0 or min(ax, bx) > cx1 or max(az, bz) < cz0 or min(az, bz) > cz1:
                        continue
                    hit = True
                    break
                if not hit:
                    continue
            Q = clip_rect(P, cx0, cx1, cz0, cz1)
            if len(Q) < 3 or abs(ring_area(Q)) < 1e-3:
                continue
            pts, tris = triangulate(Q)
            o = len(V); V += [tuple(p) for p in pts]
            F += [tuple(t[::-1] + o) for t in tris]
    V = np.array(V, float)
    y = top(V[:, 0], V[:, 1])
    m = Mesh(np.stack([V[:, 0], y, V[:, 1]], 1), F, PLATEAU)
    return m


# ── The walls and the rock face ─────────────────────────────────────────
def wall_height(x):
    """How far the walls stand over their foot: ~15 m on the south (Kimon), ~10 m on the north (Themistokles)."""
    return 10.0 + 5.0 * sstep(30.0, -30.0, x)


def rock_face():
    """Below the walls (and around the western forecourt) the rock goes down, flaring out, to Y_BOT."""
    P = densify(simplify(DATA["acropolis"], 0.6), 3.4)
    if ring_area(P) < 0:
        P = P[::-1]
    A = np.array(P)
    n = len(A)
    nrm = np.zeros((n, 2))
    for i in range(n):
        e = A[(i + 1) % n] - A[i - 1]
        nrm[i] = (e[1], -e[0])
    for _ in range(6):                                          # smooth the directions, so rings do not cross
        nrm = (np.roll(nrm, 1, 0) + 2 * nrm + np.roll(nrm, -1, 0)) / 4
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    if ring_area(P) > 0 and np.mean([inside(*(A[i] + nrm[i] * 2), P) for i in range(n)]) > 0.5:
        nrm = -nrm                                              # make them point out of the rock
    wl = [np.array(w) for w in DATA["walls"]]
    walled = np.array([min(ring_dist(A[i], w) for w in wl) < 3.0 for i in range(n)])
    walled = np.convolve(np.r_[walled[-2:], walled, walled[:2]].astype(float), np.ones(5) / 5, "same")[2:-2] > 0.5
    y_top = top(A[:, 0], A[:, 1])
    y0 = np.where(walled, y_top - wall_height(A[:, 0]), y_top)
    spread = 1.0 + 1.4 * sstep(-140, -175, A[:, 1]) + 0.5 * sstep(100, 140, A[:, 1])
    fr = [0.0, 0.05, 0.10, 0.17, 0.25, 0.34, 0.45, 0.60, 0.80, 1.0]
    off = [0.0, 0.7, 1.2, 2.2, 3.2, 5.0, 7.2, 10.0, 15.0, 21.0]
    rings, dp = [], None
    for k, (f, o) in enumerate(zip(fr, off)):
        jit = (fbm(np.c_[A[:, 0], np.full(n, k * 7.0), A[:, 1]], 0.16, 51, 3) - 0.5) * 5.0 * (k > 0) * min(1.0, 0.35 + 0.14 * k)
        d = np.where(walled, -0.8, 0.0) + (o * spread + jit) * (k > 0)
        d = d if dp is None else np.maximum(d, dp + 0.2)        # never an overhang
        dp = d
        Q = A + nrm * d[:, None]
        for _ in range(2 * k):                                  # the folds of the outline soften on the way down
            Q = (np.roll(Q, 1, 0) + 2 * Q + np.roll(Q, -1, 0)) / 4
        y = y0 + (Y_BOT - y0) * f
        if 0 < k < len(fr) - 1:
            y = y + (fbm(np.c_[Q[:, 0], np.full(n, 3.0), Q[:, 1]], 0.2, 52, 2) - 0.5) * 2.6
        rings.append(np.c_[Q[:, 0], y, Q[:, 1]])
    V = np.vstack(rings)
    F = []
    for k in range(len(rings) - 1):
        for i in range(n):
            j = (i + 1) % n
            a, b, c_, d = k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i
            F += [(a, c_, b), (a, d, c_)]
    m = Mesh(V, F, ROCK)
    # make the faces point outwards (towards the normal of the ring)
    nm = np.cross(V[m.f[:, 1]] - V[m.f[:, 0]], V[m.f[:, 2]] - V[m.f[:, 0]])
    ctr = V[m.f].mean(1)
    if np.mean(np.einsum("ij,ij->i", nm[:, [0, 2]], ctr[:, [0, 2]] - A.mean(0))) < 0:
        m.f = m.f[:, ::-1]
    p = m.v
    red = sstep(0.55, 0.75, fbm(p, (0.05, 0.15, 0.05), 53, 3)) * 0.7
    c = np.array(ROCK) * (0.86 + 0.24 * fbm(p, (0.2, 0.5, 0.2), 54, 2))[:, None]
    c = c * (1 - red[:, None]) + np.array(ROCK_R) * red[:, None]
    depth = np.clip((y0.min() - p[:, 1]) / 10.0, 0, 1)
    veg = sstep(0.45, 0.6, fbm(p, 0.07, 55, 3)) * sstep(-20, -32, p[:, 1]) * 0.85
    m.c = c * (1 - veg[:, None]) + np.array(SCRUB) * veg[:, None]
    del depth
    return m


X_OUT, Z_OUT = 15.35, 35.35                                     # outer faces of the entablature of the peristyle


def hmap(h):
    """OSM relative heights of the Parthenon -> the published ones."""
    if h <= 1.8:
        return h
    if h <= 11.4:
        return 1.8 + (h - 1.8) * 10.43 / 9.6
    return 12.23 + (h - 11.4) * (15.55 - 12.23) / (15.34 - 11.4)


# ── Drawing with archkit ─────────────────────────────────────────────────────
C3 = lambda *c: np.array(c, float)                              # noqa: E731
MB, HN, NEW = C3(0.88, 0.85, 0.78), C3(0.83, 0.75, 0.63), C3(0.93, 0.92, 0.89)          # weathered marble, its honey patina, new marble
PO, WL = C3(0.70, 0.66, 0.59), C3(0.68, 0.645, 0.58)
SHADE = C3(0.16, 0.14, 0.12)
R = np.random.default_rng(438)
Y_S, Y_A, Y_F, Y_K, Y_T = 1.8, 12.23, 13.58, 14.93, 15.55       # stylobate; architrave, frieze, cornice, top of the cornice


def tone(k=0.05):
    """The colour of a block: marble between pale and honey, now and then a new one."""
    x = R.random()
    c = MB * (1 - 0.6 * x) + HN * 0.6 * x if x < 0.93 else NEW
    return np.clip(c * (1 + R.normal(0, k)), 0, 1)


def patina(m):
    """Colours a column: its drums differ, the foot and some streaks are honey-coloured, a few drums are new marble."""
    y = m.v[:, 1]
    q = np.floor((y - y.min()) / 1.15).astype(int)
    c = np.array([tone(0.03) for _ in range(q.max() + 1)])[q]
    s = 0.90 + 0.16 * fbm(m.v, (0.9, 0.12, 0.9), int(R.integers(999)), 2)
    m.c = np.clip(c * s[:, None], 0, 1)
    return m


def shaft(h, rb, rt, flutes=20, rings=4, depth=0.042):
    return fluted_shaft(h, rb, rt, (1, 1, 1), flutes, depth, rings, 0.015)


def doric_(x, z, y0, h, rb, rt, top_=None, abacus=1.0, flutes=20):
    cap_h = 0.0825 * h
    if top_ is not None and top_ < h - 0.3:
        ms = [shaft(top_, rb, rb + (rt - rb) * top_ / (h - cap_h), flutes, max(2, int(top_ / 2.4))),
              cyl(rb * 0.95, rb * 0.95, 0.02, (1, 1, 1), flutes, caps=True).T(0, top_ - 0.02, 0)]
    else:
        ab = abacus
        ms = [shaft(h - cap_h, rb, rt, flutes),
              lathe([(rt * 1.0, h - cap_h - 0.01), (rt * 1.06, h - cap_h + 0.06), (ab * 0.93, h - cap_h + 0.42 * cap_h), (ab * 0.98, h - 0.42 * cap_h)], (1, 1, 1), 18),
              box(ab * 2.04, 0.42 * cap_h, ab * 2.04, (1, 1, 1)).T(0, h - 0.42 * cap_h, 0)]
    A.mesh("marmol", patina(merge(ms).R(0, R.uniform(0, 0.3), 0)).T(x, y0, z))


def ionic_(x, z, y0, h, rb, rt, face="z", top_=None, flutes=16):
    """An Ionic column with its moulded base, its fluted shaft and a capital with true scrolls; top_ = broken at that height."""
    b, k = 0.055 * h, max(0.062 * h, 0.3)
    base = lathe([(rb * 1.42, 0), (rb * 1.46, b * 0.25), (rb * 1.36, b * 0.45), (rb * 1.16, b * 0.6), (rb * 1.27, b * 0.8), (rb * 1.05, b)], (1, 1, 1), 14)
    if top_ is not None:
        ms = [base, shaft(top_ - b, rb, rb * 0.95, flutes, 2, 0.07).T(0, b, 0), cyl(rb * 0.9, rb * 0.9, 0.02, (1, 1, 1), flutes, caps=True).T(0, top_ - 0.02, 0)]
        A.mesh("marmol", patina(merge(ms)).T(x, y0, z))
        return
    ms = [base, shaft(h - b - k, rb, rt, flutes, 3, 0.07).T(0, b, 0),
          lathe([(rt, h - k), (rt * 1.22, h - k * 0.7), (rt * 1.22, h - k * 0.5)], (1, 1, 1), 14)]
    vr = k * 0.44
    vx = rt * 1.25
    ms += [B(-vx, vx, h - k * 0.62, h - k * 0.2, -rt, rt, (1, 1, 1)), B(-rt * 1.3, rt * 1.3, h - k * 0.2, h, -rt * 1.3, rt * 1.3, (1, 1, 1))]
    for s in (-1, 1):
        ms.append(cyl(vr, vr, rt * 2.16, (1, 1, 1), 10, caps=True).R(math.pi / 2, 0, 0).T(s * vx, h - k * 0.62, -rt * 1.08))
        for f in (-1, 1):
            ms.append(cyl(vr * 0.45, vr * 0.3, rt * 0.14, (1, 1, 1), 7, caps=True).R(math.pi / 2, 0, 0).T(s * vx, h - k * 0.62, f * rt * 1.12 - rt * 0.07))
    m = patina(merge(ms))
    if face == "x":
        m.R(0, math.pi / 2, 0)
    A.mesh("marmol", m.T(x, y0, z))


def blocks(mat, x0, x1, y0, y1, z0, z1, along="x", size=2.0, faces="xXzZY", k=0.05):
    """A long course as separate blocks of slightly different colour."""
    a, b = (x0, x1) if along == "x" else (z0, z1)
    n = max(1, int(round((b - a) / size)))
    e = [a] + [a + (b - a) * (i + R.uniform(-0.12, 0.12)) / n for i in range(1, n)] + [b]
    for p, q in zip(e, e[1:]):
        if along == "x":
            bx(mat, p, q, y0, y1, z0, z1, tone(k), faces)
        else:
            bx(mat, x0, x1, y0, y1, p, q, tone(k), faces)


# ── The Parthenon ────────────────────────────────────────────────────────────
def triglyph(u, y0, y1, hw=0.42):
    for q in (-0.62, 0.0, 0.62):
        bx("marmol", u + (q - 0.24) * hw, u + (q + 0.24) * hw, y0 + 0.02, y1 - 0.14, -0.05, 0.05, MB * 0.95, "xXZ")
    bx("marmol", u - hw, u + hw, y1 - 0.14, y1, -0.05, 0.07, MB * 0.97, "xXZy")
    rect("marmol", u - hw, u + hw, y0, y1 - 0.14, MB * 0.62, -0.03)


def order(us, segs, tri, met=0.0, th=1.69, seed=0, ya=Y_A, yf=Y_F, yk=Y_K, yt=Y_T, hw=0.42, proj=0.6):
    """The Doric entablature over a row of columns at us, seen from outside. segs = [(u0, u1, what)], what = "a" architrave,
    "f" with the frieze, "c" with the cornice too; tri = axes of the triglyphs; met = share of the metopes that keep their figures."""
    for u0, u1, what in segs:
        cut = [u0] + [u for u in us if u0 + 0.5 < u < u1 - 0.5] + [u1]
        for a, b in zip(cut, cut[1:]):                          # a block from axis to axis
            c = tone(0.03)
            bx("marmol", a, b, ya, yf - 0.16, -th, 0, c, "xXzZyY")
            bx("marmol", a, b, yf - 0.16, yf, -th, 0.09, c * 1.03, "xXzZyY")
        T = [t for t in tri if u0 - 0.01 <= t <= u1 + 0.01]
        for t in T:                                             # regula and guttae
            bx("marmol", t - hw, t + hw, yf - 0.26, yf - 0.16, 0, 0.08, MB * 0.93, "xXZy")
            if what != "a":
                for g in range(6):
                    q = t - hw + (g + 0.5) * hw / 3
                    rect("marmol", q - 0.045, q + 0.045, yf - 0.33, yf - 0.26, MB * 0.86, 0.06)
        if what == "a":
            continue
        for a, b in zip(cut, cut[1:]):
            bx("marmol", a, b, yf, yk, -th, -0.10, tone(0.03), "xXzZY")
        for t in T:
            triglyph(t, yf, yk, hw)
        for t0, t1 in zip(T, T[1:]):
            if t1 - t0 < 3.2 and R.random() < met:              # what is left of the carved metopes
                a, b = t0 + hw + 0.06, t1 - hw - 0.06
                A.relief("marmol", a, b, yf + 0.06, yk - 0.18, -0.09, MB * 0.97, A.crowd(a, b, yf + 0.06, yk - 0.2, int(R.integers(9999)), 0.55), d=0.2, cell=0.19)
        if what == "c":
            n = max(1, int(round((u1 - u0) / 2.1)))
            for i in range(n):
                a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
                c = tone(0.03)
                bx("marmol", a, b, yk + 0.12, yt, -th + 0.3, proj, c, "xXzZyY")
                bx("marmol", a, b, yk, yk + 0.12, -th + 0.3, 0.1, c * 0.95, "xXzZ")
            for t in sorted(T + [(p + q) / 2 for p, q in zip(T, T[1:])]):      # mutules
                bx("marmol", t - hw, t + hw, yk + 0.04, yk + 0.12, 0.1, proj - 0.06, MB * 0.85, "xXZy")


def rake(s, u0, u1, half=15.95, rise=3.65, y=Y_T, w0=-1.6, w1=0.6):
    """A stretch of raking cornice, between the distances u0 and u1 from the axis, on the side s."""
    f = lambda u: y + rise * (1 - u / half)                     # noqa: E731
    P = [(s * u0, f(u0) - 0.55), (s * u1, f(u1) - 0.55), (s * u1, f(u1)), (s * u0, f(u0))]
    A.slab("marmol", P if s > 0 else P[::-1], w0, w1, tone(0.03))


def tympanum(prof, w0=-1.7, w1=-0.75):
    """What stands of the wall of a pediment: prof = [(u, height)] steps from left to right."""
    for (u0, h), (u1, h2) in zip(prof, prof[1:]):
        if h > 0.05 and u1 - u0 > 0.02:
            n = max(1, int((u1 - u0) / 1.6))
            for i in range(n):
                a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
                ha, hb = h + (h2 - h) * i / n, h + (h2 - h) * (i + 1) / n
                A.slab("marmol", [(a, Y_T), (b, Y_T), (b, Y_T + hb), (a, Y_T + ha)], w0, w1, tone(0.04))


def parthenon():
    # crepis and what shows of its foundation
    bx("sillares", -17.1, 17.1, -3.0, 0.3, -36.6, 36.6, PO)
    for h, (x, z), (y0, y1) in zip(range(3), ((16.8, 36.3), (16.15, 35.65), (15.5, 35.0)), ((0.3, 0.8), (0.8, 1.3), (1.3, 1.8))):
        for s in (-1, 1):
            blocks("marmol", -x, x, y0, y1, *sorted((s * z, s * (z - 1.2))), "x", 2.1, "xXzZY", 0.035)
            blocks("marmol", *sorted((s * x, s * (x - 1.2))), y0, y1, -z + 1.2, z - 1.2, "z", 2.1, "xXzZY", 0.035)
    A.tiled("losas", -14.3, 14.3, -33.8, 33.8, 1.8, MB * 0.95)
    for s in (-1, 1):                                           # the small steps in the middle of the fronts
        bx("marmol", -2.1, 2.1, 0.0, 1.1, *sorted((s * 35.6, s * 36.6)), MB)
        bx("marmol", -2.1, 2.1, 1.1, 1.55, *sorted((s * 34.95, s * 35.6)), MB)
    bx("sillares", -11.2, 11.2, 1.8, 2.11, -30.1, 30.1, MB)
    bx("losas", -10.8, 10.8, 2.11, 2.5, -29.7, 29.7, MB * 0.97)
    for x, z, r, mh, h in DATA["p_columns"]:
        if r > 0.8:
            doric_(x, z, Y_S, 10.43, 0.955, 0.74, None if h >= 11.39 else hmap(h) - 1.8)
        else:
            doric_(x, z, 2.5, 9.1, 0.85, 0.66, None if h >= 11.79 else (h - 2.5) * 9.1 / 9.3, 0.85)
    zn = sorted(c[1] for c in DATA["p_columns"] if c[0] > 14)
    zs = sorted(c[1] for c in DATA["p_columns"] if c[0] < -14)
    xe = sorted(c[0] for c in DATA["p_columns"] if c[1] > 33.5 and c[2] > 0.8)

    def axes_of(P, end):
        return sorted(P[1:-1] + [(a + b) / 2 for a, b in zip(P, P[1:])] + [-end + 0.42, end - 0.42])
    with at(90, X_OUT, 0):                                      # north: u = −z
        u = sorted(-z for z in zn)
        order(u, [(-Z_OUT, -9.1, "c"), (-9.1, -4.6, "f"), (-4.6, 9.0, "a"), (9.0, 12.9, "f"), (12.9, Z_OUT, "c")], axes_of(u, Z_OUT), 0.25)
    with at(-90, -X_OUT, 0):                                    # south: u = z
        order(zs, [(-Z_OUT, -9.6, "c"), (-9.6, -5.4, "f"), (16.3, 20.4, "f"), (20.4, Z_OUT, "c")], axes_of(zs, Z_OUT), 0.9)
    tr = axes_of(xe, X_OUT)
    with at(0, 0, Z_OUT):                                       # east: the two corners of the pediment and little more
        order(xe, [(-X_OUT, -7.2, "c"), (-7.2, 7.2, "f"), (7.2, X_OUT, "c")], tr, 0.7)
        for s in (-1, 1):
            bx("marmol", *sorted((s * X_OUT, s * (X_OUT + 0.6))), Y_K + 0.12, Y_T, -1.4, 0.6, MB)
            for a, b in ((8.2, 10.3), (10.3, 12.6), (12.6, 14.4), (14.4, 15.95)):
                rake(s, a, b)
        tympanum([(-15.6, 0.0), (-8.0, 1.6)]); tympanum([(8.0, 1.6), (15.6, 0.0)])
        A.figure("marmol", -9.6, Y_T, -0.2, 1.7, NEW * 0.96, lean=52, seg=5, la=((0.2, 0.6, 0.1), (0.3, 0.45, 0.2)))     # «Dionysos», a cast
        for s, us in ((-1, (12.4, 13.2)), (1, (11.6, 12.4, 13.3))):       # the heads of the horses of the Sun and the Moon
            for u in us:
                limb("marmol", (s * u, Y_T, -0.3), (s * (u + 0.3), Y_T + 0.55, 0.1), 0.26, 0.2, NEW * 0.95, 6)
                limb("marmol", (s * (u + 0.3), Y_T + 0.55, 0.1), (s * (u + 0.75), Y_T + 0.35, 0.45), 0.2, 0.11, NEW * 0.95, 6)
    with at(180, 0, -Z_OUT):                                    # west: u = −x, the left of the picture is the north corner
        order(xe, [(-X_OUT, X_OUT, "c")], tr, 0.95)
        for s in (-1, 1):
            bx("marmol", *sorted((s * X_OUT, s * (X_OUT + 0.6))), Y_K + 0.12, Y_T, -1.4, 0.6, MB)
        for a, b in ((8.4, 10.2), (11.6, 13.6), (13.6, 15.95)):
            rake(-1, a, b)
        for a, b in ((11.2, 13.3), (13.3, 15.95)):
            rake(1, a, b)
        tympanum([(-15.4, 0.0), (-11.0, 1.05)]); tympanum([(-10.6, 1.0), (-8.0, 1.3)]); tympanum([(-7.9, 1.3), (-2.8, 2.9)])
        tympanum([(-2.8, 2.25), (0.6, 2.2)]); tympanum([(0.6, 1.8), (3.0, 1.85)]); tympanum([(3.0, 2.2), (4.6, 2.2)]); tympanum([(4.6, 1.5), (8.8, 1.45)]); tympanum([(8.8, 1.15), (15.4, 0.0)])
        A.person("marmol", -9.7, Y_T + 0.1, -0.2, 1.9, NEW * 0.95, pose="sit")       # Kekrops and his daughter, casts
        A.person("marmol", -8.9, Y_T + 0.05, -0.1, 1.7, NEW * 0.93, pose="sit")
    # the inner porches: architrave, and in the west the Ionic frieze with the riders
    for s, xa, xb in ((-1, -10.9, 10.9), (1, -10.9, -1.0)):
        za, zb = sorted((s * 27.95, s * 29.75))
        blocks("marmol", xa, xb, 11.6, 12.85, za, zb, "x", 4.2, "xXzZyY")
        if s < 0:
            blocks("marmol", xa, xb, 12.85, 13.9, za, zb, "x", 2.4, "xXzZY")
            with at(180, 0, za):
                for u in np.arange(-10.8, 10.7, 3.6):
                    A.relief("marmol", u, u + 3.55, 12.9, 13.85, 0.0, MB * 0.95, A.crowd(u, u + 3.55, 12.9, 13.8, int(R.integers(999)), 0.8), d=0.1, cell=0.2)
            blocks("marmol", xa - 0.2, xb + 0.2, 13.9, 14.15, za - 0.2, zb + 0.2, "x", 2.4, "xXzZyY")
    for z in (-26.0,):                                          # beams from the porch to the cross wall
        for x in (-10.2, -6.6, 6.6, 10.2):
            bx("marmol", x - 0.45, x + 0.45, 12.85, 13.6, -27.95, -24.4, tone())
    top_w = hmap(14.95)
    for xa, xb in ((-10.7, -2.5), (2.5, 10.7)):                 # the west cross wall with its great door
        bx("sillares", xa, xb, 2.5, 12.4, -24.4, -21.8, MB, "xXzZ")
    bx("sillares", -10.7, 10.7, 12.4, top_w, -24.4, -21.8, HN * 1.04, "xXzZyY")
    south = [(2.5, 3.6, -2.5), (3.6, 4.65, -5.6), (4.65, 5.7, -6.8), (5.7, 6.75, -8.1), (6.75, 7.8, -12.8), (7.8, 8.85, -14.0), (8.85, 9.9, -19.4), (9.9, 10.95, -19.8), (10.95, 12.0, -20.2), (12.0, 13.05, -20.9)]
    north = [(2.5, 3.6, 25.9), (3.6, 4.65, -12.7), (4.65, 5.7, -13.3), (5.7, 6.75, -13.8), (6.75, 7.8, -14.4), (7.8, 8.85, -14.9), (8.85, 9.9, -15.9), (9.9, 10.95, -18.3), (10.95, 12.0, -18.9), (12.0, 13.05, -19.5)]
    for (x0, x1), rows in (((-10.7, -9.6), south), ((9.6, 10.7), north)):
        for h0, h1, zend in rows:
            for k in (0, 1):                                    # two courses each, their ends broken
                y0, y1 = hmap(h0) + (hmap(h1) - hmap(h0)) * k / 2, hmap(h0) + (hmap(h1) - hmap(h0)) * (k + 1) / 2
                bx("sillares", x0, x1, y0, y1, -21.8, zend - R.uniform(0, 1.4) * k, tone(0.03))
    blocks("sillares", -10.7, -9.6, 2.5, 3.69, 16.0, 26.0, "z", 1.6)
    for z in np.arange(-17, 24, 4.4):                           # the bases of the inner colonnade, drums on the floor
        for x in (-5.2, 5.2):
            if R.random() < 0.5:
                A.prism("marmol", 0.62, 0.62, 2.5, 2.5 + R.uniform(0.1, 0.8), tone(), 12, x, z)
    # the old foundations and terrace blocks in front of the west side
    for x in np.arange(-17, 19, 1.7):
        for k in range(3):
            w = R.uniform(1.2, 1.65)
            y = float(top(x, -39.0))
            bx("sillares", x, x + w, y - 0.3, y + 1.15 - 0.36 * k + R.uniform(-0.1, 0.1), -37.9 - k * 0.85, -37.0 - k * 0.85, PO * R.uniform(0.85, 1.1), "xXzZY")


# ── The Erechtheion (local: x from the east front westwards, z from the south wall northwards) ────────────
E_O = (58.04, 13.35)
E_U = (60.58 - 58.04, -3.24 - 13.35)
Y_E = 0.0
Y_W = Y_E - 3.2
DK = C3(0.40, 0.41, 0.43)                                       # the dark Eleusinian stone


def ring_wall(mat, x0, x1, z0, z1, t, y0, y1, c, inner=True):
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    Q = [(x0 + t, z0 + t), (x1 - t, z0 + t), (x1 - t, z1 - t), (x0 + t, z1 - t)]
    for (a, b, L) in A.sides(P):
        with A.side(a, b):
            rect(mat, -L / 2, L / 2, y0, y1, c)
    if inner:
        for (a, b, L) in A.sides(Q):
            with A.side(b, a):
                rect(mat, -L / 2, L / 2, y0, y1, c * 0.96)
    A.loop(mat, P, y1, Q, y1, c, "up")


def ionic_top(x0, x1, z0, z1, y, dentil=False, solid=True, t=0.9, c=MB):
    """The Ionic entablature round a plan: three fasciae, the dark frieze with a few of its figures, the cornice."""
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    A.mould("marmol", P, [(0, y), (0, y + 0.24), (0.05, y + 0.25), (0.05, y + 0.5), (0.1, y + 0.51), (0.1, y + 0.74), (0.18, y + 0.82), (0.0, y + 0.82)], c)
    A.mould("sillares", P, [(0.0, y + 0.82), (0.0, y + 1.44)], DK)
    A.mould("marmol", P, [(0.0, y + 1.44), (0.1, y + 1.5), (0.32, y + 1.56), (0.32, y + 1.78), (0.4, y + 1.9), (0.0, y + 1.9)], c)
    for a, b, L in A.sides(P):
        with A.side(a, b):
            for u in np.arange(-L / 2 + 0.6, L / 2 - 0.4, 1.4):
                if R.random() < 0.3:
                    A.person("marmol", u, y + 0.84, 0.06, 0.58, NEW * 0.95, robe=True)
    Q = [(x0 + t, z0 + t), (x1 - t, z0 + t), (x1 - t, z1 - t), (x0 + t, z1 - t)]
    for a, b, L in A.sides(Q):
        with A.side(b, a):
            rect("marmol", -L / 2, L / 2, y, y + 1.9, c * 0.92)
    A.loop("marmol", P, y + 1.9, Q, y + 1.9, c, "up")
    A.loop("marmol", P, y, Q, y, c * 0.8, "down")


def maiden(x, z, y0, ang, knee):
    """A Karyatid, 2.31 m: the folds of the peplos, one knee forward, plaits, the capital on her head."""
    n = 22
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    prof = [(0.12, 0.30, 0.10), (0.35, 0.285, 0.12), (0.80, 0.27, 0.12), (1.10, 0.265, 0.08), (1.22, 0.30, 0.05), (1.30, 0.255, 0.03), (1.52, 0.29, 0.03), (1.66, 0.30, 0.02), (1.76, 0.18, 0.0), (1.82, 0.095, 0.0)]
    V, F = [], []
    for y, r, f in prof:
        k = 1 + f * np.cos(11 * t)
        kn = knee * 0.10 * math.exp(-((y - 0.75) / 0.35) ** 2)
        V += [(r * q * math.cos(a), y, 0.8 * r * q * math.sin(a) + kn * max(0, math.sin(a)) * (1 + 0.8 * math.cos(a) * knee)) for a, q in zip(t, k)]
    for i in range(len(prof) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            F += [(a, a + n, b + n), (a, b + n, b)]
    m = Mesh(V, F, (1, 1, 1))
    ms = [m, box(0.66, 0.12, 0.62, (1, 1, 1)), sphere(0.13, (1, 1, 1), 9, 6).S(0.9, 1.15, 1).T(0, 1.95, 0.02), sphere(0.15, (1, 1, 1), 8, 5).S(1, 1.1, 0.7).T(0, 1.93, -0.07),
          lathe([(0.12, 2.04), (0.16, 2.09), (0.25, 2.17), (0.26, 2.2)], (1, 1, 1), 12), box(0.62, 0.12, 0.62, (1, 1, 1)).T(0, 2.19, 0)]
    for s in (-1, 1):
        ms.append(tube([(s * 0.27, 1.66, 0), (s * 0.33, 1.42, 0.02), (s * 0.31, 1.25, 0.05)], 0.06, (1, 1, 1), 5))
    m = merge(ms)
    m.c = np.tile(MB * R.uniform(0.96, 1.04), (len(m.v), 1)) * (0.86 + 0.2 * np.clip(fbm(m.v, 3.0, 5, 2), 0, 1))[:, None]
    A.mesh("marmol", m.R(0, math.radians(ang), 0).T(x, y0, z))


def erechtheion():
    U = np.array(E_U) / np.linalg.norm(E_U)
    with at(math.degrees(math.atan2(-U[1], U[0])), *E_O):
        yb = Y_E + 0.5
        for k in range(3):
            bx("marmol", -0.6 + 0.3 * k, 3.0, Y_E - (2.0 if k == 0 else 0.1), Y_E + 0.17 * (k + 1), -0.6 + 0.3 * k, 12.95 - 0.3 * k, tone(0.02), "xzZY")
        for k in range(6):
            ionic_(0.6, 0.75 + 2.17 * k, yb, 6.58, 0.345, 0.29, "x")
        ya = yb + 6.58
        ionic_top(0.1, 3.4, 0.1, 12.25, ya, t=0.8)
        # the main block: its walls of fine blocks, the frieze and cornice that crown them, a course missing here and there
        x0, x1, z0, z1, t = 2.9, 23.3, 0.3, 12.05, 0.65
        ring_wall("sillares", x0, x1, z0, z1, t, Y_W - 2.0, ya, MB)
        A.mould("marmol", [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], [(0, ya - 0.7), (0.08, ya - 0.62), (0.08, ya - 0.1), (0.14, ya), (0, ya)], MB * 1.02, skip=())
        for a, b, zz in ((3.4, 17.0, z0), (3.4, 11.5, z1 - t)):
            blocks("sillares", a, b, ya, ya + 0.82, zz, zz + t, "x", 2.0)
            bx("sillares", a, b - 1.5, ya + 0.82, ya + 1.44, zz + 0.05, zz + t - 0.05, DK)
            blocks("marmol", a, b - 2.6, ya + 1.44, ya + 1.85, zz - 0.28, zz + t + 0.1, "x", 1.6, "xXzZyY")
        blocks("sillares", x1 - t, x1, ya, ya + 0.82, z0, z1, "z", 2.2)
        with at(-90, x0, (z0 + z1) / 2):                        # the east door and its two windows
            rect("glass", -0.95, 0.95, yb, yb + 4.8, SHADE, 0.03)
            band("marmol", op(0, 1.9, yb, yb + 4.8, 0), 0.3, MB * 1.03, 0.07)
            for u in (-4.0, 4.0):
                rect("glass", u - 0.55, u + 0.55, yb + 2.3, yb + 4.4, SHADE, 0.03)
                band("marmol", op(u, 1.1, yb + 2.3, yb + 4.4, 0), 0.2, MB * 1.03, 0.06)
        with at(90, x1, (z0 + z1) / 2):                         # the west front: half-columns on a high wall, windows between
            y1 = Y_W + 4.8
            bx("marmol", -5.9, 5.9, y1 - 0.25, y1, 0, 0.42, MB, "xXZYy")
            for k, u in enumerate((-3.6, -1.2, 1.2, 3.6)):
                m = merge([shaft(ya - y1 - 0.75, 0.33, 0.29, 12, 2, 0.06).T(0, 0.35, 0), lathe([(0.47, 0), (0.47, 0.12), (0.4, 0.2), (0.42, 0.3), (0.34, 0.36)], (1, 1, 1), 12),
                           B(-0.42, 0.42, ya - y1 - 0.4, ya - y1 - 0.12, -0.3, 0.3, (1, 1, 1)), B(-0.4, 0.4, ya - y1 - 0.12, ya - y1, -0.38, 0.38, (1, 1, 1))])
                A.mesh("marmol", patina(m).T(u, y1, 0.08))
                if k < 3:
                    o = op(u + 1.2, 1.05, y1 + 1.9, y1 + 4.2, 0)
                    rect("glass", o[0] - 0.52, o[0] + 0.52, o[2], o[3], C3(0.33, 0.36, 0.39) if k != 1 else SHADE, 0.03)
                    band("marmol", o, 0.18, MB * 1.03, 0.07)
            rect("glass", 1.9, 3.1, Y_W, Y_W + 2.4, SHADE, 0.03)
            band("marmol", op(2.5, 1.2, Y_W, Y_W + 2.4, 0), 0.22, MB, 0.06)
        # the north porch, on the lower ground, with the beams of its open ceiling
        yn = Y_W + 0.3
        for k in range(3):
            bx("marmol", 14.05 + 0.3 * k, 27.8 - 0.3 * k, Y_W - (2.0 if k == 0 else 0.1), Y_W + 0.1 * (k + 1), 12.05, 20.6 - 0.3 * k, tone(0.02), "xXZY")
        for u in (15.5, 19.1, 22.7, 26.3):
            ionic_(u, 19.25, yn, 7.63, 0.41, 0.35, "z")
        for u in (15.5, 26.3):
            ionic_(u, 15.75, yn, 7.63, 0.41, 0.35, "z")
        yt = yn + 7.63
        ionic_top(14.85, 27.0, 12.05, 19.75, yt, t=0.85)
        for u in np.arange(16.4, 26, 1.5):
            bx("marmol", u - 0.22, u + 0.22, yt + 1.2, yt + 1.75, 12.6, 19.0, tone())
        for u in np.arange(15.9, 26, 1.5)[1:4]:
            bx("marmol", u - 0.55, u + 0.55, yt + 1.75, yt + 1.95, 13.0, 18.8, tone())
        with at(0, 20.9, 12.05):                                 # the great north door
            rect("glass", -1.2, 1.2, yn, yn + 5.4, SHADE, 0.03)
            band("marmol", op(0, 2.4, yn, yn + 5.4, 0), 0.42, NEW, 0.1)
            bx("marmol", -1.9, 1.9, yn + 5.85, yn + 6.15, 0, 0.4, NEW, "xXZYy")
        # the porch of the maidens
        yc = Y_E + 1.77
        bx("sillares", 16.9, 22.7, Y_E - 1.0, Y_E + 1.55, -3.7, 0.3, MB, "xXz")
        A.mould("marmol", [(16.9, -3.7), (22.7, -3.7), (22.7, 0.3), (16.9, 0.3)], [(0, Y_E + 1.5), (0.14, Y_E + 1.58), (0.14, Y_E + 1.77), (0, Y_E + 1.77)], MB, top=MB, skip=())
        A.mould("marmol", [(16.9, -3.7), (22.7, -3.7), (22.7, 0.3), (16.9, 0.3)], [(0.45, Y_E - 1.0), (0.45, Y_E + 0.15), (0.2, Y_E + 0.15), (0.2, Y_E + 0.38), (0, Y_E + 0.38)], MB)
        for k in range(4):
            maiden(17.45 + 1.6 * k, -3.15, yc, 180, 1 if k < 2 else -1)
        maiden(17.45, -1.55, yc, 180, 1); maiden(22.25, -1.55, yc, 180, -1)
        P = [(16.85, -3.65), (22.75, -3.65), (22.75, 0.3), (16.85, 0.3)]
        A.mould("marmol", P, [(0, yc + 2.31), (0, yc + 2.5), (0.04, yc + 2.51), (0.04, yc + 2.7), (0.08, yc + 2.71), (0.08, yc + 2.9), (0.0, yc + 2.92)], MB)
        A.mould("marmol", P, [(0.0, yc + 2.92), (0.0, yc + 3.08), (0.26, yc + 3.1), (0.28, yc + 3.4), (0.0, yc + 3.42)], MB, top=MB * 0.95)
        for a, b, L in list(A.sides(P)):
            with A.side(a, b):
                for u in np.arange(-L / 2 + 0.06, L / 2 - 0.1, 0.27):
                    bx("marmol", u, u + 0.15, yc + 2.93, yc + 3.07, 0, 0.12, MB, "xXZy")
        A.loop("marmol", P, yc + 2.31, grow(P, -0.7), yc + 2.31, MB * 0.8, "down")


# ── The Propylaia ────────────────────────────────────────────────────────────
PROP_X = [PX - 9.9, PX - 6.35, PX - 2.85, PX + 2.85, PX + 6.35, PX + 9.9]


def propylaia():
    yw, ye = Y_PW + 0.3, Y_PE + 0.3
    for k, (dz, dy) in enumerate(((1.6, -0.9), (1.15, -0.6), (0.7, -0.3), (0.0, 0.0))):
        for xa, xb in ((40.6 + 0.3 * (3 - k), PX - 2.0), (PX + 2.0, 62.7 - 0.3 * (3 - k))):
            blocks("marmol", xa, xb, Y_PW - 3.0, yw + dy, -131.9 - dz, -129.4, "x", 2.4, "xXzY", 0.03)
    bx("losas", 41.0, 62.3, Y_PW - 3.0, Y_PW + 0.05, -129.4, -114.2, PO, "Y")
    bx("losas", 41.0, 62.3, Y_PW - 3.0, ye, -112.8, -106.4, MB, "xXZY")
    for k in range(5):
        y1 = Y_PW + (k + 1) * (Y_PE + 0.3 - Y_PW) / 5
        for xa, xb in ((41.9, PX - 2.1), (PX + 2.1, 61.4)):
            bx("marmol", xa, xb, Y_PW - 1.0, y1, -116.0 + k * 0.36, -114.2, tone(0.02), "xXzY")
    # the west front lost its entablature: six Doric columns, only the outer ones still with their capitals
    for x, t in zip(PROP_X, (None, 7.9, 6.6, 7.4, None, 8.0)):
        doric_(x, -130.7, yw, 8.81, 0.78, 0.62, t, 0.84)
    ya = yw + 8.81
    for xa, xb, h in ((41.0, 41.9, 0.0), (61.4, 62.3, 1.0)):    # the side walls of the hall, broken towards the west
        for k, (z0, y1) in enumerate(((-131.0, ya - 2.6), (-128.0, ya - 1.2), (-124.0, ya), (-119.5, ya + 1.2))):
            bx("sillares", xa, xb, Y_PW - 1.0, y1 + h * 0.8, z0, (-128.0, -124.0, -119.5, -114.2)[k], MB * (0.98 + 0.02 * k), "xXzZY")
        bx("sillares", xa, xb, Y_PE - 1.0, Y_PE + 9.6, -112.8, -107.8, MB, "xXzZY")
    # the Ionic columns of the passage: the inner pairs carry their beams again
    for z, tops in ((-127.0, (6.2, 7.4)), (-123.2, (8.6, None)), (-119.4, (None, None))):
        for x, t in zip((PX - 2.65, PX + 2.65), tops):
            ionic_(x, z, Y_PW, ya + 1.2 - Y_PW, 0.52, 0.45, "z", t)
    yb = ya + 1.2
    for x in (PX - 2.65, PX + 2.65):
        bx("marmol", x - 0.5, x + 0.5, yb, yb + 0.85, -123.9 if x > PX else -120.0, -114.2, NEW)
    for z in (-122.0, -119.4, -116.8):
        for xa, xb in ((41.9, PX - 2.65), (PX + 2.65, 61.4)) if z > -121 else ((PX + 2.65, 61.4),):
            bx("marmol", xa, xb, yb + 0.1, yb + 0.85, z - 0.4, z + 0.4, tone())
    for xa, xb in ((PX + 2.9, 61.2),):                          # the coffered slabs put back over the north aisle
        for z in (-120.7, -118.1):
            bx("marmol", xa, xb, yb + 0.85, yb + 1.1, z - 1.2, z + 1.2, NEW * 0.97)
    # the wall with the five doors
    z0, z1 = -114.2, -112.8
    ytop = ya + 2.4
    doors = [(42.9, 44.4, ye, ye + 3.6), (45.7, 48.6, ye, ye + 5.8), (PX - 2.1, PX + 2.1, Y_PW, Y_PW + 8.4), (54.7, 57.6, ye, ye + 5.8), (58.9, 60.4, ye, ye + 3.6)]
    xs = [41.9] + [v for d in doors for v in d[:2]] + [61.4]
    for i in range(0, len(xs), 2):
        bx("sillares", xs[i], xs[i + 1], Y_PW - 1.0, ytop, z0, z1, MB, "xXzZY")
    for xa, xb, y0, y1 in doors:
        bx("sillares", xa, xb, y1, ytop, z0, z1, MB * 1.02, "zZyY")
        if y0 > Y_PW:
            bx("sillares", xa, xb, Y_PW - 1.0, y0, z0, z1, MB, "zZY")
        for ang, z in ((0, z1), (180, z0)):
            with at(ang, (xa + xb) / 2, z):
                band("marmol", op(0, xb - xa, y0, y1, 0), 0.32, NEW * 0.95, 0.07)
    # the east portico, whole up to the frieze, with some of its cornice
    for x in PROP_X:
        doric_(x, -107.25, ye, 8.53, 0.78, 0.62, None, 0.84)
    y = ye + 8.53
    T = sorted([x - PX for x in PROP_X] + [(a + b) / 2 - PX for a, b in zip(PROP_X, PROP_X[1:])] + [-1.45, 1.45, -10.3, 10.3])
    T = [t for t in T if abs(t) > 0.01 and abs(abs(t) - 9.9) > 0.01]
    with at(0, PX, -106.5):
        order([x - PX for x in PROP_X], [(-10.65, -6.0, "c"), (-6.0, 3.0, "f"), (3.0, 10.65, "c")], T, 0.0, 1.5, 0, y, y + 1.2, y + 2.35, y + 2.85, 0.33, 0.5)
    for x in (43.6, 46.8, 49.0, 54.3, 56.5, 59.7):
        bx("marmol", x - 0.35, x + 0.35, y + 1.2, y + 1.85, -112.8, -108.0, tone())
    for x in (45.2, 57.9):
        bx("marmol", x - 1.5, x + 1.5, y + 1.85, y + 2.05, -112.6, -108.1, NEW * 0.97)
    # the Pinakotheke: the north wing, its room and its porch with three columns
    yp = Y_PW + 0.6
    bx("sillares", 64.9, 79.7, Y_PW - 20.0, yp, -138.0, -125.7, MB, "xXzZY")
    ring_wall("sillares", 69.15, 79.65, -137.95, -125.65, 0.75, yp, yp + 7.0, MB)
    A.mould("marmol", [(69.15, -137.95), (79.65, -137.95), (79.65, -125.65), (69.15, -125.65)], [(0, yp + 7.0), (0.25, yp + 7.1), (0.25, yp + 7.45), (-0.75, yp + 7.45)], MB)
    with at(-90, 69.15, -131.8):
        for u in (-2.6, 2.6):
            rect("glass", u - 0.6, u + 0.6, yp + 2.0, yp + 4.2, SHADE, 0.03); band("marmol", op(u, 1.2, yp + 2.0, yp + 4.2, 0), 0.2, MB, 0.06)
        rect("glass", -0.75, 0.75, yp, yp + 4.4, SHADE, 0.03); band("marmol", op(0, 1.5, yp, yp + 4.4, 0), 0.25, MB, 0.06)
    for z in (-134.5, -131.8, -129.1):
        doric_(65.6, z, yp, 5.85, 0.52, 0.42, None, 0.56, 16)
    for za, zb in ((-137.95, -137.2), (-126.4, -125.65)):
        bx("sillares", 65.0, 69.2, yp, yp + 5.85, za, zb, MB, "xzZ")
    with at(-90, 65.0, -131.8):
        order([-2.7, 0, 2.7], [(-6.15, 6.15, "c")], [-5.8, -4.05, -2.7, -1.35, 0, 1.35, 2.7, 4.05, 5.8], 0, 1.2, 0, yp + 5.85, yp + 6.5, yp + 7.05, yp + 7.45, 0.24, 0.3)
    bx("marmol", 66.2, 69.2, yp + 5.85, yp + 7.0, -137.95, -137.2, MB); bx("marmol", 66.2, 69.2, yp + 5.85, yp + 7.0, -126.4, -125.65, MB)
    # the south wing
    bx("sillares", 33.0, 39.6, Y_PW - 3.0, yp, -136.0, -126.1, MB, "xXzZY")
    bx("sillares", 33.2, 33.9, yp, yp + 7.0, -135.2, -126.8, MB)
    bx("sillares", 33.9, 38.0, yp, yp + 7.0, -127.5, -126.8, MB)
    for z in (-134.4, -131.8, -129.2):
        doric_(38.4, z, yp, 5.85, 0.52, 0.42, None, 0.56, 16)
    with at(90, 39.0, -131.0):
        order([-1.8, 0.8, 3.4], [(-4.2, 4.2, "c")], [-3.9, -2.8, -1.8, -0.5, 0.8, 2.1, 3.4], 0, 1.1, 0, yp + 5.85, yp + 6.5, yp + 7.05, yp + 7.45, 0.24, 0.3)
    # the wooden walkway through the middle door
    for z in np.arange(-131.5, -106.5, 0.5):
        yy = Y_PW + 0.12 + (Y_PE - Y_PW) * float(np.clip((z + 118) / 10, 0, 1))
        bx("madera", PX - 1.7, PX + 1.7, yy - 0.05, yy + 0.05, z, z + 0.44, C3(0.52, 0.46, 0.39) * R.uniform(0.9, 1.1), "xXzY")
    for x in (PX - 1.7, PX + 1.7):
        limb("hierro", (x, Y_PW + 1.1, -131.5), (x, Y_PW + 1.1, -118), 0.025, 0.025, C3(0.6, 0.6, 0.6), 4)
        limb("hierro", (x, Y_PW + 1.1, -118), (x, Y_PE + 1.1, -107), 0.025, 0.025, C3(0.6, 0.6, 0.6), 4)


def approach():
    """The way up: the Roman stairs, the Beulé Gate, the monument of Agrippa, the bastion walls."""
    z = -160.0
    while z < -133.4:
        z1 = min(z + 0.9, -133.0)
        y = float(top(PX, z1)) + 0.25
        for xa, xb in ((44.6, 49.8), (49.8, 54.2), (54.2, 59.6)):
            if R.random() < 0.94:
                bx("losas", xa, xb, y - 1.5, y - R.uniform(0, 0.04), z, z1 + 0.05, C3(0.80, 0.76, 0.68) * R.uniform(0.92, 1.06), "xXzY")
        z = z1
    for xa, xb, zb, xr in ((66.4, 67.3, -139.0, 68.5), (42.1, 43.0, -137.0, 41.5)):
        for z in np.arange(-168.0, zb, 3.0):
            z1 = min(z + 3.0, zb)
            bx("sillares", xa, xb, Y_B - 6.0, float(top(xr, z1)) + 0.9, z, z1, WL * R.uniform(0.95, 1.06), "xXzZY")
    y0 = Y_B
    for xa, xb in ((41.7, 49.0), (56.1, 65.1)):                 # the two towers of the gate
        P = [(xa, -174.6), (xb, -174.6), (xb, -168.3), (xa, -168.3)]
        A.mould("sillares", P, [(0.15, y0 - 4.0), (0.15, y0 + 0.8), (0, y0 + 0.9), (0, y0 + 8.6)], WL * 1.02)
        A.mould("marmol", P, [(0, y0 + 8.6), (0.2, y0 + 8.75), (0.2, y0 + 9.1), (0, y0 + 9.2)], MB, top=PO)
        with at(180, (xa + xb) / 2, -174.6):
            rect("glass", -0.12, 0.12, y0 + 3.5, y0 + 5.2, SHADE, 0.03)
    o = op(0, 2.6, y0 - 0.3, y0 + 4.6, 0)
    for ang, z in ((180, -169.1), (0, -168.3)):                 # the gate itself, built with pieces of an older monument
        with at(ang, 52.6, z):
            A.wall("sillares", -3.7, 3.6, y0 - 4.0, y0 + 5.6, MB, 0.0, [o])
            band("marmol", o, 0.35, MB * 1.04, 0.08)
            for t in np.linspace(-3.3, 3.2, 8):
                bx("marmol", t - 0.3, t + 0.3, y0 + 5.8, y0 + 6.7, 0, 0.07, MB * 0.95, "xXZ")
            rect("marmol", -3.7, 3.6, y0 + 5.6, y0 + 6.7, HN * 1.05, 0.0)
            bx("marmol", -3.8, 3.7, y0 + 6.7, y0 + 7.05, -0.4, 0.35, MB, "xXZYy")
            rect("sillares", -3.7, 3.6, y0 + 7.05, y0 + 8.0, MB, 0.0)
    A.tiled("marmol", 48.9, 56.2, -169.1, -168.3, y0 + 8.0, MB)
    for x in (51.3, 53.9):
        bx("sillares", x - 0.02, x + 0.02, y0 - 0.3, y0 + 4.6, -169.1, -168.3, MB * 0.9, "xX")
    cx, cz = np.array(DATA["w426887028"]).mean(0)               # the tall pedestal of Agrippa, in bluish marble
    y = float(top(cx, cz)); g = C3(0.60, 0.61, 0.62)
    P = [(cx - 1.95, cz - 1.55), (cx + 1.95, cz - 1.55), (cx + 1.95, cz + 1.55), (cx - 1.95, cz + 1.55)]
    A.mould("sillares", P, [(1.3, y - 5.0), (1.3, y + 0.2), (0.95, y + 0.2), (0.95, y + 0.7), (0.6, y + 0.7), (0.6, y + 1.2), (0.15, y + 1.35)], WL)
    q = y + 1.35
    while q < y + 9.2:
        t = min(q + 0.65, y + 9.2)
        A.mould("sillares", P, [(0, q), (0, t)], g * R.uniform(0.92, 1.1)); q = t
    A.mould("marmol", P, [(0, y + 9.2), (0.25, y + 9.4), (0.3, y + 9.9), (0.1, y + 10.1)], g * 1.12, top=g)


N_O = (36.765, -147.485)
N_U = (-2.58, 8.09)


def nike():
    U = np.array(N_U) / np.linalg.norm(N_U)
    W = np.array([-U[1], U[0]])
    with at(math.degrees(math.atan2(-U[1], U[0])), *N_O):
        y0 = Y_PW
        for k in range(4):
            d = 0.25 * (3 - k)
            bx("marmol", -4.245 - d, 4.245 + d, y0 - (1.0 if k == 0 else 0) + 0.18 * k, y0 + 0.19 * (k + 1), -2.82 - d, 2.82 + d, tone(0.02), "xXzZY")
        ys = y0 + 0.76
        for s in (-1, 1):
            for w in (-2.2, -0.73, 0.73, 2.2):
                ionic_(s * 3.75, w, ys, 4.07, 0.27, 0.23, "x")
        cel = [((p[0] - N_O[0]) * U[0] + (p[1] - N_O[1]) * U[1], (p[0] - N_O[0]) * W[0] + (p[1] - N_O[1]) * W[1]) for p in DATA["nike_cella"]]
        x0, x1 = min(p[0] for p in cel) - 0.3, max(p[0] for p in cel) + 0.3
        z0, z1 = min(p[1] for p in cel) - 0.3, max(p[1] for p in cel) + 0.3
        ring_wall("sillares", x0, x1, z0, z1, 0.45, ys, ys + 4.07, MB)
        ya = ys + 4.07
        P = [(-4.0, -2.5), (4.0, -2.5), (4.0, 2.5), (-4.0, 2.5)]
        A.mould("marmol", P, [(0, ya), (0, ya + 0.14), (0.04, ya + 0.15), (0.04, ya + 0.3), (0.08, ya + 0.31), (0.08, ya + 0.45), (0, ya + 0.47), (0, ya + 0.95), (0.25, ya + 1.0), (0.3, ya + 1.2), (0, ya + 1.2)], MB)
        for a, b, L in A.sides(P):                              # the carved frieze
            with A.side(a, b):
                A.relief("marmol", -L / 2, L / 2, ya + 0.48, ya + 0.93, 0.0, MB * 0.93, A.crowd(-L / 2, L / 2, ya + 0.48, ya + 0.93, int(R.integers(999)), 0.3), d=0.08, cell=0.13)
        Q = grow(P, -0.55)
        A.loop("marmol", P, ya, Q, ya, MB * 0.8, "down"); A.loop("marmol", P, ya + 1.2, Q, ya + 1.2, MB, "up"); A.loop("marmol", Q, ya, Q, ya + 1.2, MB * 0.9, "in")
        with at(90, x1, 0):
            rect("glass", -1.3, 1.3, ys, ys + 3.6, SHADE, 0.03)
            for u in (-0.6, 0.6):
                bx("marmol", u - 0.16, u + 0.16, ys, ys + 3.8, 0, 0.15, MB, "xXZ")


# ── Remains, paths, people ───────────────────────────────────────────────────
PATHS = [([(51.6, -106.0), (47.0, -88.0), (38.0, -62.0), (29.0, -45.5)], 6.5), ([(29.0, -45.5), (24.8, -30.0), (24.2, 0.0), (25.0, 30.0), (22.5, 44.0), (12.0, 49.0), (-4.0, 47.5)], 4.6),
         ([(30.0, -46.5), (42.0, -43.0), (54.0, -45.0), (66.0, -47.0)], 4.6), ([(22.5, 44.0), (30.0, 62.0), (24.0, 92.0), (4.0, 116.0), (-8.0, 128.0)], 3.6)]


def path_dist(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float)
    d = np.full(np.broadcast(x, z).shape, 1e9)
    for P, w in PATHS:
        for (ax, az), (bx_, bz) in zip(P, P[1:]):
            ex, ez = bx_ - ax, bz - az
            t = np.clip(((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez), 0, 1)
            d = np.minimum(d, np.hypot(x - ax - t * ex, z - az - t * ez) - w / 2)
    return d


def rough(x, z):
    """How far the bare rock may rise and fall: nothing under the buildings and the paths."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    away = lambda x0, x1, z0, z1, f=5.0: np.clip(np.maximum(np.maximum(x0 - x, x - x1), np.maximum(z0 - z, z - z1)) / f, 0, 1)    # noqa: E731
    k = away(-18, 18, -41, 38) * away(50, 86, -36, 18) * np.clip(path_dist(x, z) / 3.0, 0, 1) * np.clip((z + 104) / 8, 0, 1) * away(41, 60, -33, 6) * away(-36, -22, 64, 104)
    p = np.stack([x.ravel(), 0 * x.ravel(), z.ravel()], 1)
    n = 0.62 * (fbm(p, 0.11, 91, 3).reshape(x.shape) - 0.5) + 0.35 * (fbm(p, 0.33, 92, 2).reshape(x.shape) - 0.5)
    return k * n * 2.0


def paths():
    for P, w in PATHS:
        pts = [np.array(P[0], float)]
        for a, b in zip(P, P[1:]):
            n = max(1, int(math.dist(a, b) / 2.5))
            pts += [np.array(a) + (np.array(b) - np.array(a)) * i / n for i in range(1, n + 1)]
        pts = np.array(pts)
        for _ in range(4):
            pts[1:-1] = (pts[:-2] + 2 * pts[1:-1] + pts[2:]) / 4
        d = np.gradient(pts, axis=0); d /= np.hypot(*d.T)[:, None]
        nr = np.stack([-d[:, 1], d[:, 0]], 1)
        L_, R_ = pts - nr * w / 2, pts + nr * w / 2
        g = lambda q, h=0.09: (q[0], float(top(*q)) + h, q[1])  # noqa: E731
        for i in range(len(pts) - 1):
            c = C3(0.77, 0.74, 0.69) * R.uniform(0.96, 1.04)
            up("losas", [g(L_[i]), g(L_[i + 1]), g(pts[i + 1]), g(pts[i])], c); up("losas", [g(pts[i]), g(pts[i + 1]), g(R_[i + 1]), g(R_[i])], c * R.uniform(0.97, 1.03))
            for E, s in ((L_, -1), (R_, 1)):
                a, b = E[i], E[i + 1]
                n = nr[i] * s
                add("losas", [g(a, -0.4), g(b, -0.4), g(b), g(a)], c * 0.9, (n[0], 0, n[1]))


def courses(P, h, c, below=1.5, mat="sillares", top_c=None):
    X = np.array(P)
    y = float(np.min(top(X[:, 0], X[:, 1])))
    A.mould(mat, P, [(0, y - below), (0, y + h)], c, top=c if top_c is None else top_c)


def remains():
    P = [tuple(p) for p in DATA["old_temple"]]
    courses(P, 0.18, PO * 0.95, top_c=C3(0.40, 0.48, 0.27))
    for a, b, L in A.sides(P):                                  # the terrace wall of the old temple, block by block
        with A.side(a, b):
            for u in np.arange(-L / 2, L / 2 - 0.6, 1.25):
                y = float(np.min(top(*[np.array([p[k] for p in P]) for k in (0, 1)])))
                bx("sillares", u, u + 1.18, y - 0.6, y + R.uniform(0.35, 0.85), -0.7, 0.05, PO * R.uniform(0.85, 1.1), "xXzZY")
    for r in DATA["old_temple_in"]:
        y = float(top(*np.mean(r, 0)))
        for a, b, L in A.sides([tuple(p) for p in r]):          # the low walls of its rooms
            with A.side(a, b):
                n = max(1, int(L / 1.3))
                for i in range(n):
                    if L > 2 and R.random() < 0.9:
                        bx("sillares", -L / 2 + i * L / n, -L / 2 + (i + 0.95) * L / n, y, y + R.uniform(0.4, 0.8), -0.75, 0, PO * R.uniform(0.87, 1.1), "xXzZY")
    cx, cz = np.array(DATA["w144928413"]).mean(0)               # the round temple of Rome and Augustus
    y = float(top(cx, cz))
    A.prism("marmol", 4.3, 4.3, y - 1.0, y + 0.35, MB, 20, cx, cz); A.prism("marmol", 3.8, 3.8, y + 0.35, y + 0.7, MB * 1.03, 20, cx, cz)
    for k in range(3):
        A.prism("marmol", 0.4, 0.38, y + 0.7, y + 0.7 + R.uniform(0.4, 1.0), tone(), 12, cx + 3.2 * math.cos(k * 1.1), cz + 3.2 * math.sin(k * 1.1))
    courses(DATA["w144928418"], 0.6, PO, top_c=PO * 0.9)
    for k in ("w910010357", "w910010294"):
        P = [tuple(p) for p in DATA[k]]
        X = np.array(P); y = float(np.min(top(X[:, 0], X[:, 1])))
        for a, b, L in A.sides(P):
            with A.side(a, b):
                for u in np.arange(-L / 2, L / 2 - 0.4, 1.3):
                    bx("sillares", u, min(u + 1.24, L / 2), y - 1.2, y + R.uniform(0.6, 1.25), -0.75, 0, PO * R.uniform(0.87, 1.1), "xXzZY")
    px, pz = DATA["Athena Promachos statue place"]
    y = float(top(px, pz))
    bx("sillares", px - 2.8, px + 2.8, y - 1.0, y + 0.5, pz - 2.8, pz + 2.8, PO); bx("sillares", px - 2.0, px + 2.0, y + 0.5, y + 0.95, pz - 2.0, pz + 2.0, PO * 1.07)
    P = [tuple(p) for p in DATA["w910010375"]]                  # the old museum, low and sunk in the rock
    X = np.array(P); y = float(np.min(top(X[:, 0], X[:, 1])))
    A.mould("sillares", P, [(0, y - 1.5), (0, y + 2.5), (0.25, y + 2.6), (0.25, y + 2.85), (0, y + 2.85)], C3(0.70, 0.66, 0.58), top=C3(0.62, 0.60, 0.55))
    for a, b, L in A.sides(P):
        if L > 5:
            with A.side(a, b):
                for u in np.arange(-L / 2 + 1.5, L / 2 - 1, 2.6):
                    rect("glass", u - 0.8, u + 0.8, y + 0.9, y + 2.2, C3(0.24, 0.27, 0.29), 0.03)


def scatter(P):
    """The hundreds of blocks and drums laid out over the rock, and the grass that grows between them."""
    q = np.random.default_rng(1687)
    X = np.array(P)
    n = 0
    fields = [(-34, -19.5, -60, 36), (19, 22, -28, 28), (43, 49, 8, 40), (-26, -4, 41, 60), (12, 48, -98, -48), (62, 88, -96, -52), (-40, 8, -110, -50), (30, 60, 25, 60)]
    for _ in range(9000):
        if n >= 760:
            break
        f = fields[int(q.integers(len(fields)))]
        x, z = q.uniform(f[0], f[1]), q.uniform(f[2], f[3])
        if fbm(np.array([[x, 0, z]]), 0.09, 95, 2)[0] < 0.47 or float(path_dist(x, z)) < 0.9 or not inside(x, z, P) or ring_dist((x, z), P) < 4 or z < -104:
            continue
        if any(inside(x, z, DATA[k]) for k in ("old_temple", "w910010294", "w910010357", "w910010375", "w144928413", "w144928418")):
            continue
        y = float(top(x, z)); n += 1
        c = np.clip((MB if q.random() < 0.6 else C3(0.66, 0.62, 0.55)) * q.uniform(0.85, 1.08), 0, 1)
        a = q.uniform(0, 20) + (90 if q.random() < 0.5 else 0)
        if q.random() < 0.12:
            r = q.uniform(0.45, 0.85)
            A.prism("marmol", r, r, y - 0.15, y + q.uniform(0.4, 0.8), c, 10, x, z)
        else:
            w, h, d = q.uniform(0.35, 1.0), q.uniform(0.3, 0.75), q.uniform(0.3, 0.6)
            with at(a, x, z, y):
                bx("marmol", -w, w, -0.25, h, -d, d, c, "xXzZY")


def flag():
    P = np.array(DATA["acropolis"])
    x, z = P[int(np.argmax(P[:, 1]))] + np.array([0.0, -6.0])
    y = float(top(x, z))
    A.prism("sillares", 4.2, 4.2, y - 1.0, y + 0.9, WL, 16, x, z); A.prism("sillares", 1.0, 1.0, y + 0.9, y + 1.5, MB, 8, x, z)
    y += 1.5
    limb("hierro", (x, y, z), (x, y + 12, z), 0.08, 0.05, C3(0.8, 0.8, 0.8), 6)
    bl, wh = C3(0.07, 0.30, 0.62), C3(0.92, 0.92, 0.92)
    n, fw, fh = 8, 4.8, 3.2
    w = lambda t: 0.28 * math.sin(t * 7) * t                    # noqa: E731
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        for k in range(9):
            y1, y0_ = y + 11.8 - k * fh / 9, y + 11.8 - (k + 1) * fh / 9
            canton = k < 5 and t1 <= 0.38
            c = (wh if k == 2 or abs((t0 + t1) / 2 - 0.19) < 0.07 else bl) if canton else (bl if k % 2 == 0 else wh)
            V = [(x + w(t0), y0_, z - 0.08 - fw * t0), (x + w(t1), y0_, z - 0.08 - fw * t1), (x + w(t1), y1, z - 0.08 - fw * t1), (x + w(t0), y1, z - 0.08 - fw * t0)]
            for s in (1, -1):
                add("tela", V, c, (s, 0, 0))


def trees():
    ox, oz = DATA["Holy olive tree"]
    A.leafy(ox, oz, float(top(ox, oz)), 5.2, 2.7, C3(0.42, 0.47, 0.34), 7, 16)
    for k, (x, z, h) in enumerate(((-19.5, 62.0, 10.5), (-20.0, 107.0, 6.0), (34.0, 98.0, 3.2), (-32.0, 30.0, 3.0))):       # the dark pine by the museum, small ones
        A.leafy(x, z, float(top(x, z)), h, h * 0.33, C3(0.17, 0.25, 0.14), 30 + k, 14 if h > 8 else 7)


def visitors():
    q = np.random.default_rng(6)
    cl = [C3(0.30, 0.34, 0.45), C3(0.62, 0.28, 0.24), C3(0.82, 0.80, 0.75), C3(0.25, 0.25, 0.28), C3(0.45, 0.55, 0.45), C3(0.78, 0.66, 0.36)]
    S = [(P, w, 3 if i == 0 else 2) for i, (P, w) in enumerate(PATHS[:3])] + [([(PX, -160), (PX, -134)], 11, 3)]
    n = 0
    while n < 90:
        P, w, _ = S[int(q.integers(len(S)))]
        i = int(q.integers(len(P) - 1)); t = q.random()
        x, z = np.array(P[i]) + (np.array(P[i + 1]) - np.array(P[i])) * t + q.normal(0, w * 0.22, 2)
        y = float(top(x, z)) + (0.27 if z < -133 else 0.08)
        c = cl[int(q.integers(6))]; h = q.uniform(0.92, 1.06)
        with at(q.uniform(0, 360), x, z, y):
            limb("tela", (0, 0, 0), (0, 0.85 * h, 0), 0.12, 0.15, cl[int(q.integers(6))] * 0.7, 4)
            limb("tela", (0, 0.85 * h, 0), (0, 1.45 * h, 0), 0.18, 0.17, c, 4)
            A.ball("tela", 0, 1.62 * h, 0, 0.12, C3(0.68, 0.52, 0.42), 4)
        n += 1


# ── The rock and its walls ───────────────────────────────────────────────────
_top0 = top


def top(x, z):                                                  # noqa: F811
    """The level of the plateau with the roughness of the bare rock."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    return _top0(x, z) + rough(np.broadcast_to(x, np.broadcast(x, z).shape), np.broadcast_to(z, np.broadcast(x, z).shape))


def ground():
    m = plateau(DATA["acropolis"], 2.6)
    p = m.v
    c = C3(0.615, 0.585, 0.54) * (0.72 + 0.50 * fbm(p, 0.35, 32, 3))[:, None]
    pk = sstep(0.52, 0.70, fbm(p, 0.05, 31, 3)) * 0.5           # the reddish veins of the limestone
    c = c * (1 - pk[:, None]) + C3(0.66, 0.56, 0.50) * pk[:, None]
    gr = sstep(0.54, 0.66, fbm(p, 0.09, 95, 2)) * sstep(0.42, 0.62, fbm(p, 0.4, 96, 2)) * np.clip((path_dist(p[:, 0], p[:, 2])) / 2.0, 0, 1) * (p[:, 2] > -104) * 0.8
    gr = gr * ~((np.abs(p[:, 0]) < 20) & (np.abs(p[:, 2]) < 40))
    m.c = np.clip(c * (1 - gr[:, None]) + C3(0.47, 0.50, 0.34) * gr[:, None], 0, 1)
    A.mesh("plaster", m)                                        # bare rock without the grass that the app adds to "roca"
    r = rock_face()
    A.mesh("roca", r)
    q = np.random.default_rng(58)                               # bushes in the cracks and at the foot of the walls
    V = r.v
    ok = np.flatnonzero((V[:, 1] < -14) & (V[:, 1] > -42))
    for k in q.choice(ok, 60, replace=False):
        x, y, z = V[k]
        s = q.uniform(0.7, 1.9)
        A.clump(x, y + 0.3 * s, z, s, C3(0.30, 0.37, 0.21) * q.uniform(0.85, 1.15), int(k)) if CLUMP else None


CLUMP = True


def circuit():
    """The walls of Themistokles and Kimon in courses that change from stretch to stretch, their buttresses, the column drums of the
    unfinished temple built into the north side."""
    q = np.random.default_rng(479)
    for P in DATA["walls"]:
        P = [tuple(p) for p in P]
        P = P if ring_area(P) > 0 else P[::-1]
        for a, b, L in A.sides(P):
            n = max(1, int(round(L / 9)))
            for i in range(n):
                p0, p1 = (tuple(np.add(a, np.subtract(b, a) * k / n)) for k in (i, i + 1))
                l = L / n
                t0, t1 = float(_top0(*p0)) + 1.2, float(_top0(*p1)) + 1.2
                f0, f1 = float(_top0(*p0) - wall_height(p0[0])) - 8.0, float(_top0(*p1) - wall_height(p1[0])) - 8.0
                c = WL * q.uniform(0.90, 1.07)
                with A.side(p0, p1):
                    h = q.uniform(0.35, 0.6)                    # older big blocks below, small stones above
                    m0, m1 = f0 + (t0 - f0) * h, f1 + (t1 - f1) * h
                    add("sillares", [(-l / 2, f0, 0), (l / 2, f1, 0), (l / 2, m1, 0), (-l / 2, m0, 0)], c * 0.96, (0, 0, 1))
                    add("mamposteria", [(-l / 2, m0, 0), (l / 2, m1, 0), (l / 2, t1, 0), (-l / 2, t0, 0)], c * 1.03, (0, 0, 1))
        pts, tris = triangulate(P)
        X = np.asarray(pts, float)
        A.mesh("mamposteria", Mesh(np.stack([X[:, 0], _top0(X[:, 0], X[:, 1]) + 1.2, X[:, 1]], 1), np.asarray(tris)[:, ::-1], WL * 1.05))
    P = [tuple(p) for p in DATA["acropolis"]]
    for a, b, L in A.sides(P):
        m = (np.array(a) + np.array(b)) / 2
        n = np.array((-(b[1] - a[1]), b[0] - a[0])) / max(L, 1e-6)
        with A.side(a, b):
            o = A.put([(0, 0, 1.0)])[0]
            nx = o[0] - m[0]
            if m[0] < -20 and nx < -0.8 and L > 7:              # the buttresses of the south wall
                for u in np.arange(-L / 2 + 5, L / 2 - 3, 24.0):
                    t = float(_top0(*m))
                    A.slab("mamposteria", [(u - 1.3, t - 24), (u + 1.3, t - 24), (u + 1.1, t - 1.8), (u - 1.1, t - 1.8)], 0, 1.0, WL * q.uniform(0.92, 1.05))
                    add("mamposteria", [(u - 1.1, t - 1.8, 1.0), (u + 1.1, t - 1.8, 1.0), (u + 1.1, t - 0.4, 0), (u - 1.1, t - 0.4, 0)], WL * 1.08, (0, 1, 1))
            if m[0] > 60 and nx > 0.6 and -80 < m[1] < 30 and L > 3:       # drums and entablature blocks in the north wall
                t = float(min(_top0(*a), _top0(*b)))
                for u in np.arange(-L / 2 + 1.1, L / 2 - 0.9, 2.1):
                    if m[1] > -30:
                        A.disc("marmol", u, t - 0.9, 0.85, MB * q.uniform(0.85, 1.0), 0.06, 12)
                    else:
                        rect("marmol", u - 1.0, u + 1.0, t - 0.7, t + 0.1, MB * q.uniform(0.85, 1.0), 0.05)
                        rect("marmol", u - 0.4, u + 0.4, t - 1.6, t - 0.75, MB * q.uniform(0.8, 0.95), 0.05)


def footprint():
    return simplify(offset(simplify(DATA["acropolis"], 1.0), 12.0), 2.5)


def main():
    ground()
    circuit()
    parthenon()
    erechtheion()
    propylaia()
    approach()
    nike()
    paths()
    remains()
    scatter(DATA["acropolis"])
    trees()
    flag()
    visitors()
    save(QID, [[round(x, 1), round(z, 1)] for x, z in footprint()], vary=0.10, freq=0.08, plain=("glass", "tela"), join={"glass": "hierro", "madera": "hierro", "tela": "hierro"})


if __name__ == "__main__":
    main()
