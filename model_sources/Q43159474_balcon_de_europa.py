"""
Balcón de Europa (Q43159474), Nerja (Málaga) — the promenade on the rocky headland, its cliff, the square up to the
church and the Iglesia de El Salvador (Q97633556) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The place: the headland where the Torre de los Guardas stood (guns were mounted there against the corsairs), turned
into a promenade in the 19th century and named «Balcón de Europa» after King Alfonso XII's visit in 1885; the church
of El Salvador, 17th century (first phase finished in 1697), enlarged in the 18th; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap: the paved square «Paseo Balcón de Europa» (way 28036007), the edge of the promenade over the cliff
  (retaining wall, way 279353219), the lower walkway round the foot of the cliff (way 28036207 and 1587333909) and its
  outer wall (way 421961787), the church (way 28036061) and its bell tower (node 7921539149), the two rows of palms
  (nodes 6266526052–77), the Norfolk pine «Árbol Cerote» (node 14123162976), the two cannons (nodes 6266629673/75),
  the statue of Alfonso XII (node 1640510032), the two big rocks in the sea (ways 443445214 and 443445217).
- PNOA orthophoto (IGN): the round rose of the compass at the tip, the vegetated slope on the east side, the glazed
  pavilion hanging on the west face of the tip, the roofs of the church (nave, north aisle, octagonal camarín at the
  head, octagonal belfry at the south-east corner), the plane trees of the square.
- IGN MDT05: the promenade at 21.0 m above the sea (y = 0), the square rising to 22–23 m by the church, the lower
  walkway at about 6 m, the beaches of La Caletilla (west) and Calahonda (east), the sea at 0 (y = −21).
- Heights of the church on near-frontal photos (Wikimedia Commons, scaled by the door, ±10 %): nave eaves about
  10 m, gable 13 m, bell tower: square shaft to 15 m, octagonal belfry to 18.8 m, roof of glazed tiles to 21 m,
  cross to 22.3 m. The cliff on photos from La Caletilla: masonry facing in its upper half, natural rock below.

Axes (docs/MODEL_SPEC.md): +Y up, +Z along the promenade towards the tip (the sea, 149.5°), +X to the north-east;
origin in the middle of the promenade between the rows of palms; y = 0 is its paving (21.0 m above the sea).

    python model_sources/Q43159474_balcon_de_europa.py   -> models/Q43159474/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, extrude, offset, crumple, fbm, noise3, write_glb  # noqa: E402

rng = np.random.default_rng(1885)

# ── Colours ──────────────────────────────────────────────────────────────────
WHITE = (0.94, 0.93, 0.89)
WHITE_D = (0.86, 0.85, 0.81)
TILE = (0.69, 0.40, 0.29)
TILE_D = (0.58, 0.33, 0.24)
GREEN_TILE = (0.20, 0.45, 0.36)
PAVE = (0.79, 0.72, 0.66)          # terracotta and grey slabs, pale from the air
PAVE_L = (0.86, 0.83, 0.78)
MARBLE = (0.86, 0.85, 0.82)
STONE = (0.76, 0.68, 0.54)         # the yellowish masonry of the cliff
ROCK = (0.70, 0.61, 0.47)
ROCK_D = (0.52, 0.46, 0.37)
WET = (0.36, 0.33, 0.28)
SCRUB = (0.33, 0.40, 0.21)
SCRUB_D = (0.24, 0.32, 0.17)
WALK = (0.80, 0.76, 0.68)
IRON = (0.09, 0.09, 0.10)
BRONZE = (0.29, 0.24, 0.17)
GUN = (0.24, 0.20, 0.17)
GLASS = (0.20, 0.30, 0.33)
DOOR = (0.36, 0.24, 0.15)
DARK = (0.10, 0.09, 0.08)
AZULEJO = (0.35, 0.50, 0.68)

# ── Data in model metres (x, z) ──────────────────────────────────────────────
# OSM way 28036007, «Paseo Balcón de Europa» (the square and the promenade)
PLAZA = [(13.9, -81.4), (1.8, -82.4), (-2.9, -83.4), (-8.7, -84.9), (-34.7, -92.1), (-41.8, -93.9), (-47.2, -94.8),
         (-49.3, -91.0), (-51.5, -86.5), (-53.0, -83.4), (-55.0, -79.3), (-56.0, -77.0), (-57.1, -75.0), (-58.2, -73.0),
         (-45.6, -68.9), (-33.5, -64.9), (-31.0, -64.2), (-28.7, -63.6), (-28.1, -63.4), (-26.8, -68.3), (-14.0, -63.5),
         (-18.7, -12.4), (-18.8, -9.7), (-19.4, -2.0), (-22.9, -1.9), (-21.9, 4.4), (-20.8, 9.1), (-19.2, 12.1),
         (-17.5, 14.3), (-13.8, 16.7), (-4.8, 27.5), (-3.8, 33.3), (-4.0, 35.8), (-3.8, 38.8), (-2.0, 41.4), (2.5, 44.0),
         (7.5, 44.5), (10.8, 43.7), (14.5, 41.5), (17.0, 38.6), (19.0, 31.5), (17.5, -42.8), (17.5, -51.6),
         (13.2, -52.1), (14.9, -78.6)]
# OSM way 279353219: the edge of the promenade over the cliff (retaining wall), with its railing
EDGE = [(-19.4, -2.0), (-22.9, -1.9), (-21.9, 4.4), (-20.8, 9.1), (-19.2, 12.1), (-17.5, 14.3), (-13.8, 16.7),
        (-4.8, 27.5), (-3.8, 33.3), (-4.0, 35.8), (-3.8, 38.8), (-2.0, 41.4), (2.5, 44.0), (7.5, 44.5), (10.8, 43.7),
        (14.5, 41.5), (17.0, 38.6), (19.0, 31.5), (17.5, -42.8)]
# the top of the headland (the promenade, closed on the land side for the rock)
HEAD = EDGE + [(17.5, -50.0), (-15.2, -50.0), (-18.7, -12.4)]
# OSM way 421961787: the outer wall of the lower walkway round the foot of the cliff
WALL = [(-26.1, -0.1), (-22.8, 21.0), (-18.9, 35.9), (-15.6, 40.2), (-4.8, 47.5), (6.9, 52.2), (13.2, 51.4),
        (17.5, 47.5), (23.3, 40.9), (33.3, 14.5), (33.2, -9.1), (31.0, -26.5)]
# the ground the rock skirt covers: inside the outer wall, closed on the land side (the hotel on the west is left out)
WPOLY = WALL + [(30.0, -40.0), (24.0, -50.0), (-15.2, -50.0), (-18.7, -12.4), (-19.6, -3.4), (-24.6, -3.6)]
# OSM ways 28036207 + 1587333909: the lower walkway (about 6 m above the sea)
PATH = [(28.0, -29.1), (29.2, -10.0), (28.6, 4.3), (27.6, 15.5), (21.0, 33.2), (18.5, 39.2), (14.6, 43.2), (12.0, 45.3),
        (9.0, 47.2), (5.2, 47.6), (-0.2, 45.5), (-12.2, 39.7), (-15.8, 36.6), (-17.9, 33.2), (-22.0, 18.8),
        (-28.1, 16.7), (-31.8, 17.9)]
# OSM way 28036061: the church of El Salvador
CHURCH = [(-93.0, -120.4), (-96.9, -112.9), (-96.3, -112.5), (-97.8, -109.4), (-97.5, -109.1), (-98.4, -107.5),
          (-90.4, -97.7), (-89.0, -96.2), (-85.3, -93.0), (-80.4, -90.7), (-78.1, -89.9), (-60.2, -80.1), (-60.3, -79.2),
          (-56.0, -77.0), (-55.0, -79.3), (-53.0, -83.4), (-51.5, -86.5), (-49.3, -91.0), (-47.2, -94.8), (-68.8, -106.5),
          (-70.8, -108.8), (-71.5, -108.5)]
# OSM ways 443445214 and 443445217: the two big rocks off the tip (natural=stone)
ROCK_E = [(9.3, 66.5), (5.9, 65.2), (6.4, 54.8), (16.8, 52.1), (18.9, 54.8), (16.2, 57.0), (15.8, 65.9)]
ROCK_W = [(-33.0, 72.6), (-32.8, 56.2), (-25.5, 52.7), (-19.7, 61.6), (-18.1, 69.9), (-11.0, 68.4), (-12.8, 73.7),
          (-27.3, 80.4)]
PALMS = [(6.2, -66.2), (5.6, -72.5), (6.6, -58.1), (6.9, -52.9), (7.1, -48.8), (6.9, -44.9), (6.6, -41.8), (6.9, -37.3),
         (6.7, -32.7), (6.8, -26.3), (6.9, -21.5), (6.7, -16.0), (6.5, -10.9), (6.9, -1.1), (6.8, 4.1), (6.4, 10.9),
         (-6.6, -52.3), (-7.1, -44.1), (-6.6, -38.3), (-6.9, -27.4), (-7.6, -22.7), (-8.6, -16.3), (-8.1, -11.2),
         (-8.2, -7.0), (-7.9, -3.2), (-9.0, 3.2), (-8.3, 9.2)]
CANNONS = [(15.5, 23.7, 0.0), (-6.8, 24.1, math.pi)]          # x, z, direction of the muzzle (radians from +x)
STATUE = (17.7, 31.5)
ROSE = (6.1, 35.0)                 # centre of the compass rose at the tip (PNOA)
ARAUCARIA = (-31.1, -83.6)
PLANES = [(-44.0, -80.0), (-36.0, -74.0), (-18.0, -69.0), (-8.0, -74.0), (-50.0, -86.0)]
PAVILION = (-4.4, 33.0, 5.6)       # the glazed pavilion on the west face of the tip: back wall x, centre z, radius

# IGN MDT05 (5 m, CC BY 4.0) resampled to model axes: metres above the sea
DEM = json.loads(r"""{"x0":-160.0,"z0":-135.0,"step":5.0,"h":[[24.2,24.2,24.2,24.1,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.2,24.2,24.5,24.8,24.3,24.1,24.0,24.0,24.0,23.8,22.9,22.2,22.2,22.3,22.5,22.2,22.6,23.6,24.8,25.4,25.9,26.0,25.9,25.7,25.0,25.0,25.0,24.9,24.8,25.0,24.9,24.8,24.6,24.4,24.2],[25.0,25.1,25.0,24.5,24.1,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,24.0,23.9,23.2,23.8,24.2,24.0,24.0,24.0,24.0,24.0,23.7,23.1,22.6,22.2,22.0,22.0,22.0,22.2,23.2,24.5,25.4,25.9,25.8,25.3,25.1,24.9,24.7,24.8,24.7,24.2,24.4,24.2,23.9,24.0,24.0,24.0],[25.8,26.2,25.9,25.0,24.2,24.0,24.0,24.0,24.0,24.0,24.0,24.0,23.9,24.0,24.0,24.0,23.3,23.0,23.3,23.5,23.8,24.0,23.9,23.8,23.8,23.9,23.6,22.9,22.3,22.0,22.0,22.0,22.3,23.3,24.9,25.8,25.9,25.4,25.0,24.7,24.2,24.2,24.2,24.1,24.0,24.0,23.9,23.6,24.0,24.0,23.9],[26.4,26.8,26.4,25.3,24.2,23.8,23.9,24.0,24.0,23.9,23.9,23.7,23.5,23.6,23.7,23.4,23.0,23.0,23.0,23.1,23.3,23.4,23.3,23.2,23.3,23.6,23.4,22.9,22.5,22.0,22.0,22.2,22.8,23.7,25.2,26.1,25.9,25.4,25.0,24.2,24.0,24.0,24.0,24.0,24.0,24.0,23.8,23.3,23.2,23.4,23.2],[26.7,27.0,26.4,25.1,23.7,23.2,23.4,23.6,23.6,23.4,23.2,23.2,23.0,23.2,23.0,23.0,23.0,23.0,23.0,23.0,23.0,23.1,23.0,23.0,23.0,23.1,23.1,22.9,22.2,22.0,22.0,22.3,23.1,24.0,25.9,26.5,26.2,25.5,24.5,24.1,24.0,24.0,24.0,24.0,24.0,24.0,23.6,23.0,23.0,23.0,23.0],[26.0,26.1,25.5,24.3,23.3,23.0,23.0,23.2,23.0,23.0,23.0,23.0,23.0,23.0,23.0,22.9,22.9,22.8,23.0,23.0,23.0,23.0,23.0,23.0,23.0,23.0,23.0,22.9,22.6,22.1,22.0,22.2,22.5,23.7,25.4,26.6,26.4,25.7,24.6,24.0,24.0,24.0,24.0,24.0,24.0,23.8,23.2,23.0,23.0,23.0,23.0],[24.2,24.5,24.1,23.5,23.1,23.0,23.0,22.9,22.7,22.4,22.4,22.7,23.0,23.0,23.0,22.6,22.3,22.3,22.5,22.8,23.0,23.0,23.0,23.0,23.0,23.0,23.0,23.0,22.9,22.4,22.3,22.4,22.6,22.8,24.3,25.9,26.1,25.4,24.5,24.0,24.0,24.0,24.0,24.0,23.9,23.5,23.0,23.0,23.0,23.0,22.9],[23.2,23.3,23.2,23.0,23.0,23.0,23.0,22.6,21.8,21.4,21.5,21.9,22.5,22.7,22.5,22.1,22.0,22.0,22.1,22.4,22.8,23.0,23.0,23.0,23.0,23.0,23.0,23.0,22.9,22.8,22.8,23.0,22.9,22.9,23.6,24.5,25.1,24.9,24.2,24.0,24.0,24.0,24.0,24.0,23.3,22.4,23.0,23.0,23.0,23.0,23.0],[21.9,22.3,22.2,22.8,23.0,23.0,22.8,21.7,20.6,20.7,21.3,21.7,22.2,22.1,22.1,22.0,22.0,22.0,22.0,22.1,22.6,23.0,23.0,22.7,22.7,23.0,23.0,23.0,23.0,23.0,23.0,23.0,23.0,23.0,23.2,24.0,24.0,23.8,23.8,23.8,23.6,23.3,23.4,22.7,21.1,21.3,22.8,23.0,23.0,23.0,23.0],[17.9,19.1,18.8,20.8,21.9,22.7,21.9,20.7,20.2,20.7,21.6,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.2,22.5,22.6,22.2,22.2,22.5,22.8,22.7,22.8,23.0,23.0,23.0,23.0,23.0,23.1,23.3,23.2,23.0,22.9,22.7,22.3,21.7,21.5,20.8,19.3,21.4,22.2,22.8,23.0,23.0,23.0],[12.4,12.7,13.8,16.1,18.9,20.2,20.2,19.9,19.8,20.4,21.5,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.1,22.1,22.0,22.0,22.1,22.2,22.2,22.3,22.6,22.9,23.0,23.0,23.0,23.0,23.0,22.9,22.4,21.3,20.6,19.7,18.9,18.6,18.3,19.8,21.4,22.4,23.0,23.0,23.0,22.9],[8.4,8.8,9.7,11.6,14.0,15.3,16.5,17.1,18.2,19.2,21.1,22.0,22.0,22.0,22.0,22.1,22.1,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.1,22.3,22.7,22.9,22.8,23.0,22.9,22.7,21.6,19.4,18.0,16.6,15.6,15.4,15.9,18.5,21.2,22.7,22.9,22.6,22.7,22.6],[6.6,7.0,7.4,8.6,9.6,10.7,11.9,13.4,14.9,17.1,20.1,21.3,21.6,22.0,22.4,23.2,23.2,22.6,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.2,22.3,22.2,22.3,22.2,21.5,20.1,17.7,15.5,14.1,13.1,13.0,14.0,16.5,19.5,21.4,22.4,22.1,21.9,21.6],[5.6,6.0,6.5,6.9,7.6,8.3,9.4,10.6,11.8,14.5,17.9,20.2,21.3,21.9,23.0,24.4,24.7,23.7,22.7,22.1,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,21.6,20.5,18.5,15.7,13.7,12.3,11.5,11.6,12.3,13.8,15.7,18.5,20.3,20.5,21.4,21.0],[4.4,4.7,5.1,5.8,6.8,7.5,8.5,9.2,10.0,12.6,15.9,19.4,21.1,21.9,22.9,24.6,25.0,24.3,23.1,22.0,21.7,21.9,21.7,21.9,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,22.0,21.8,20.8,18.6,15.8,13.5,11.9,10.8,10.2,10.7,11.2,11.7,12.7,14.5,15.2,15.9,17.7,19.9],[3.3,3.4,3.9,5.1,6.2,7.1,7.8,8.3,9.3,11.6,15.0,18.5,20.9,21.6,22.2,23.4,23.5,23.5,22.5,21.5,21.0,21.2,21.2,21.3,21.7,22.0,21.8,22.0,22.0,22.0,22.0,22.0,22.0,22.0,21.6,19.8,16.6,13.8,11.9,10.6,9.4,9.0,9.7,10.2,10.2,10.7,11.2,10.7,10.6,12.4,17.8],[3.0,3.0,3.3,3.9,4.9,5.9,6.6,7.0,8.5,11.4,14.2,17.0,19.9,21.1,21.3,21.7,22.1,22.1,21.6,21.0,20.3,20.4,20.8,21.0,21.2,21.3,21.3,21.9,22.0,22.0,22.0,22.0,22.0,22.0,21.6,19.4,15.4,12.2,10.2,8.8,7.8,7.7,8.7,9.4,9.4,9.5,10.3,10.4,9.4,10.3,15.1],[2.8,2.9,2.8,3.1,3.6,4.2,4.9,5.8,7.8,10.8,13.2,15.2,18.5,20.7,21.0,21.1,21.2,21.1,20.6,20.2,20.0,20.1,20.2,20.5,20.8,20.7,20.6,21.2,21.9,22.0,22.0,22.0,22.0,22.0,21.4,19.0,14.9,11.4,9.1,7.4,6.5,6.4,7.6,8.6,8.8,8.6,10.1,11.3,11.6,10.1,10.2],[2.4,2.3,2.4,2.6,2.9,3.3,4.0,5.5,7.0,10.2,13.0,14.8,17.6,20.2,21.0,21.0,20.7,20.3,19.9,20.0,20.0,19.9,19.6,19.7,20.1,20.1,20.1,20.7,21.3,21.9,22.0,22.0,22.0,22.0,21.6,18.4,13.7,10.2,8.1,6.7,5.8,5.4,5.7,7.3,7.6,6.8,7.5,10.2,10.8,8.8,7.3],[2.0,2.0,2.0,2.2,2.4,2.8,3.6,4.6,6.0,9.9,12.9,14.5,16.8,19.7,21.0,20.8,20.0,19.2,19.3,19.7,19.7,19.5,19.1,19.2,19.9,19.8,20.0,20.4,21.1,21.7,22.0,22.0,22.0,22.0,21.1,17.4,12.4,8.9,7.1,6.2,5.3,4.8,4.9,5.4,5.3,4.9,5.1,6.5,7.0,6.2,5.4],[2.0,1.8,2.0,1.9,2.0,2.2,2.5,3.6,5.5,9.1,12.4,14.3,16.1,19.3,20.8,20.3,19.2,18.2,18.5,18.9,19.1,18.9,19.0,19.1,19.3,19.3,19.6,20.2,20.9,21.6,22.0,22.0,22.0,21.8,20.3,16.4,11.3,8.0,6.6,5.7,4.8,4.1,3.6,3.4,3.4,3.1,3.4,3.3,4.0,4.2,4.4],[1.4,1.4,1.5,1.4,1.5,1.6,1.6,2.5,4.5,8.5,12.1,14.1,15.9,18.8,19.9,19.2,18.3,18.0,18.1,18.2,18.4,18.2,18.5,18.8,18.7,19.0,19.3,20.0,20.7,21.4,21.8,21.9,21.6,21.8,19.8,15.1,10.3,7.7,6.1,5.1,4.1,3.4,2.9,2.7,2.5,2.3,2.6,2.4,2.7,3.1,3.3],[1.0,1.0,1.1,1.0,1.1,1.1,1.2,1.9,4.3,8.2,11.8,14.0,15.8,18.1,18.8,18.4,17.8,17.7,17.4,17.2,17.2,17.4,17.3,17.7,18.1,19.0,19.2,20.0,20.8,21.1,21.4,21.2,21.1,21.1,19.7,15.6,10.8,7.6,5.5,3.9,3.1,2.9,2.2,2.1,2.0,2.0,1.9,1.8,1.8,2.2,2.2],[0.7,1.0,1.0,1.0,1.0,1.0,1.1,1.7,4.1,8.0,11.4,13.3,15.4,17.0,17.3,17.3,16.9,16.6,16.1,15.2,14.7,14.6,14.5,15.5,17.1,18.8,19.4,20.1,20.8,21.0,21.0,21.0,21.0,21.0,20.3,17.2,11.8,7.8,5.5,3.8,2.9,2.4,2.0,1.8,1.7,1.4,1.2,1.1,1.1,1.4,2.1],[0.3,0.5,0.8,1.0,1.0,1.0,1.0,1.4,3.6,7.5,10.7,12.2,14.0,15.1,15.5,15.7,15.8,15.7,14.2,11.9,10.4,10.5,10.9,12.0,14.6,16.6,18.1,19.6,20.5,21.0,21.0,21.0,21.0,21.0,20.8,18.6,12.6,8.0,5.9,3.9,2.2,2.0,1.8,1.3,1.0,1.0,1.0,0.8,0.8,0.6,1.1],[0.0,0.1,0.3,0.5,0.6,0.5,0.8,1.3,2.8,6.1,9.4,11.3,12.3,13.2,14.0,14.4,14.0,13.3,11.1,7.8,6.4,6.8,7.4,8.3,10.0,11.1,12.9,16.0,19.4,20.6,21.0,21.0,21.0,21.0,20.9,18.5,13.0,8.0,5.7,3.4,1.7,1.3,1.1,0.9,0.9,0.6,0.4,0.2,0.1,0.0,0.2],[0.0,0.0,0.0,0.1,0.0,0.1,0.3,0.7,1.7,4.2,8.0,9.7,9.9,10.5,11.9,11.3,9.9,8.7,6.9,4.0,3.7,4.0,4.6,5.3,5.6,6.0,7.5,13.0,18.3,20.6,21.0,21.0,21.0,21.0,20.8,18.4,12.9,7.8,5.3,2.9,1.0,0.6,0.4,0.2,0.1,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3,1.0,2.5,5.3,6.5,6.1,6.5,7.4,6.7,5.0,4.3,3.4,2.4,2.1,2.2,2.8,3.1,3.5,4.1,7.4,13.6,19.2,20.8,21.0,21.0,21.0,21.0,20.4,18.0,12.7,7.4,5.5,2.7,0.6,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.2,0.5,1.0,1.8,2.5,2.4,2.9,3.1,2.9,1.9,1.4,1.5,1.3,1.2,1.2,1.6,2.0,2.5,3.7,7.9,15.9,19.9,21.0,21.0,21.0,21.0,21.0,20.5,18.3,12.9,7.7,4.8,2.3,0.5,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.1,0.3,0.4,0.7,0.9,0.8,0.6,0.3,0.3,0.6,0.6,0.6,0.9,1.1,1.2,1.7,2.8,7.5,14.8,18.9,20.8,21.0,21.0,21.0,21.0,20.9,19.3,13.5,7.4,4.0,1.7,0.4,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.1,0.1,0.0,0.0,0.0,0.1,0.1,0.1,0.3,0.7,1.0,1.1,1.7,5.7,11.0,15.7,18.0,19.5,21.0,21.0,21.0,20.8,19.2,13.2,6.9,2.9,0.7,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.2,0.4,0.8,1.4,3.9,8.0,11.0,12.5,15.4,20.1,20.9,21.0,20.8,17.8,11.0,5.3,2.2,0.4,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.2,0.8,2.5,5.4,7.9,8.5,11.8,17.7,20.8,21.0,20.5,14.1,7.3,3.3,1.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.5,1.8,3.7,5.7,6.3,8.3,15.3,20.2,20.8,17.5,10.4,4.9,2.0,0.3,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3,0.7,1.2,2.6,4.4,5.0,7.3,13.2,19.1,19.8,15.0,7.4,2.9,0.9,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.2,1.5,1.4,1.7,3.1,4.0,5.5,9.3,13.7,15.0,10.6,5.2,1.6,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.5,1.4,1.7,1.3,2.0,2.9,3.1,3.4,3.6,6.5,7.3,5.8,3.0,0.9,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.2,0.8,1.8,2.6,3.2,2.7,2.0,1.6,0.8,1.8,3.7,3.9,2.2,0.7,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.4,2.0,4.8,4.8,2.4,0.8,0.4,0.1,0.7,2.7,3.8,2.1,0.3,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3,2.5,5.6,5.5,2.6,0.5,0.0,0.0,0.2,1.5,2.4,1.3,0.2,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,1.9,4.8,5.1,3.4,0.9,0.0,0.0,0.0,0.5,0.3,0.2,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.4,3.6,3.9,2.4,0.8,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,1.1,2.2,2.0,0.8,0.3,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.2,0.8,0.6,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]]}""")
DEM_H = np.array(DEM["h"], float)
H0 = 21.0                          # the promenade at the origin, m above the sea
LOW = -15.0                        # the outline of the rock skirt: about 7 m beyond the outer wall of the walkway, closed along the hotel (left out)
KEEP = [(-19.6, -3.4), (-24.6, -3.8), (-32.5, -1.0), (-30.0, 21.0), (-25.5, 38.0), (-20.0, 46.0), (-8.0, 54.5),
        (7.0, 59.0), (16.0, 57.5), (22.5, 52.0), (29.5, 43.5), (39.5, 16.0), (40.0, -9.0), (38.0, -27.0), (34.0, -40.0),
        (26.0, -50.5), (-15.2, -50.5), (-18.7, -12.4)]
# the lower walkway (6 m above the sea)
SEA = -H0


def dem(x, z):
    """The real ground (y, relative to the promenade) at model points, bilinear on the MDT05 grid."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    fi = (x - DEM["x0"]) / DEM["step"]
    fj = (z - DEM["z0"]) / DEM["step"]
    ni, nj = DEM_H.shape[1], DEM_H.shape[0]
    i0 = np.clip(np.floor(fi).astype(int), 0, ni - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, nj - 2)
    u, v = np.clip(fi - i0, 0, 1), np.clip(fj - j0, 0, 1)
    h = (DEM_H[j0, i0] * (1 - u) * (1 - v) + DEM_H[j0, i0 + 1] * u * (1 - v) + DEM_H[j0 + 1, i0] * (1 - u) * v
         + DEM_H[j0 + 1, i0 + 1] * u * v)
    return h - H0


def pave_h(x, z):
    """The level of the paving of the square: the real ground, never below the promenade."""
    return np.clip(dem(x, z), 0.0, 3.0)


# ── Plan helpers ─────────────────────────────────────────────────────────────
def inside(X, Z, P):
    """Even-odd test for arrays of points against the ring P."""
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    ins = np.zeros(X.shape, bool)
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        c = ((zi > Z) != (zj > Z)) & (X < (xj - xi) * (Z - zi) / ((zj - zi) or 1e-12) + xi)
        ins ^= c
    return ins


def line_dist(X, Z, P, closed=False):
    """Distance from the points to the polyline P (or ring)."""
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    pts = np.stack([X.ravel(), Z.ravel()], 1)
    d = np.full(len(pts), np.inf)
    segs = list(zip(P, P[1:])) + ([(P[-1], P[0])] if closed else [])
    for a, b in segs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
    return d.reshape(X.shape)


def nearest_on(P, x, z):
    best, bp = 1e18, (x, z)
    for a, b in zip(P, P[1:] + P[:1]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        t = min(1.0, max(0.0, float(((np.array([x, z]) - a) @ ab) / max(float(ab @ ab), 1e-9))))
        q = a + t * ab
        d = (q[0] - x) ** 2 + (q[1] - z) ** 2
        if d < best:
            best, bp = d, (float(q[0]), float(q[1]))
    return bp


def densify(P, step, closed=False):
    out = []
    segs = list(zip(P, P[1:])) + ([(P[-1], P[0])] if closed else [])
    for a, b in segs:
        n = max(1, int(math.ceil(math.dist(a, b) / step)))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    if not closed:
        out.append(tuple(P[-1]))
    return out


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


def heightfield(X, Z, T, keep_cell, colours):
    """A mesh from heights T[j, i] on the grid of points X, Z, only the cells marked in keep_cell[j, i]."""
    nx = X.shape[1]
    V = np.stack([X.ravel(), T.ravel(), Z.ravel()], 1)
    F = []
    for j, i in zip(*np.nonzero(keep_cell)):
        a, b, c, e = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
        F += [(a, c, b), (b, c, e)]
    m = flip_up(Mesh(V, F, (0.5, 0.5, 0.5)))
    m.c = np.asarray(colours, float).reshape(-1, 3)
    used = np.unique(m.f)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    return Mesh(m.v[used], remap[m.f], m.c[used])


def drape(P, step, hfn, cfn, skirt=2.5):
    """A surface over the ring P following hfn(x, z), its edge snapped onto the ring, with a skirt below it."""
    xs_ = [p[0] for p in P]; zs_ = [p[1] for p in P]
    xs = np.arange(min(xs_) - step, max(xs_) + step * 1.01, step)
    zs = np.arange(min(zs_) - step, max(zs_) + step * 1.01, step)
    X, Z = np.meshgrid(xs, zs)
    ins = inside(X, Z, P)
    keep = ins[:-1, :-1] | ins[1:, :-1] | ins[:-1, 1:] | ins[1:, 1:]
    used = np.zeros_like(ins)
    used[:-1, :-1] |= keep; used[1:, :-1] |= keep; used[:-1, 1:] |= keep; used[1:, 1:] |= keep
    Xs, Zs = X.copy(), Z.copy()
    for j, i in zip(*np.nonzero(used & ~ins)):
        Xs[j, i], Zs[j, i] = nearest_on(P, X[j, i], Z[j, i])
    nx = len(xs)
    V = np.stack([Xs.ravel(), hfn(Xs, Zs).ravel(), Zs.ravel()], 1)
    F = []
    for j, i in zip(*np.nonzero(keep)):
        a, b, c, e = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
        F += [(a, c, b), (b, c, e)]
    m = flip_up(Mesh(V, F, (0.5, 0.5, 0.5)))
    m.c = np.asarray(cfn(V), float).reshape(-1, 3)
    out = [m]
    D = densify(P, step, closed=True)
    D = D + D[:1]
    for (x0, z0), (x1, z1) in zip(D, D[1:]):
        y0, y1 = float(hfn(np.array(x0), np.array(z0))), float(hfn(np.array(x1), np.array(z1)))
        out.append(Mesh([(x0, y0 - skirt, z0), (x1, y1 - skirt, z1), (x1, y1, z1), (x0, y0, z0)],
                        [(0, 1, 2), (0, 2, 3)], STONE))
    return merge(out)


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def seg_box(a, b, y0, y1, w, c):
    """A wall piece of width w from a to b (plan points), between heights y0 and y1."""
    L = math.dist(a, b)
    m = box(L, y1 - y0, w, c)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    m.R(0, -ang, 0)
    return m.T((a[0] + b[0]) / 2, y0, (a[1] + b[1]) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def jitter(c, k=0.04):
    return tuple(np.clip(np.asarray(c) * (1 + rng.normal(0, k)), 0, 1))


# ── The rock of the headland ─────────────────────────────────────────────────
def rock():
    """The headland: under the promenade, the cliff falling to the lower walkway (masonry above, rock below; a
    vegetated slope on the east), the walkway itself and its outer wall, then rock down into the sea or onto the
    beaches (MDT05), its outer rim tucked under the real ground or the water."""
    step = 1.0
    xs = np.arange(-46.0, 46.01, step)
    zs = np.arange(-51.0, 66.01, step)
    X, Z = np.meshgrid(xs, zs)
    # the cells that touch the outline of the skirt; their outer corners are snapped onto it (a smooth rim)
    insK = inside(X, Z, KEEP)
    kc = insK[:-1, :-1] | insK[1:, :-1] | insK[:-1, 1:] | insK[1:, 1:]
    used = np.zeros_like(insK)
    used[:-1, :-1] |= kc; used[1:, :-1] |= kc; used[:-1, 1:] |= kc; used[1:, 1:] |= kc
    rim = used & ~insK
    for j, i in zip(*np.nonzero(rim)):
        X[j, i], Z[j, i] = nearest_on(KEEP, X[j, i], Z[j, i])
    real = dem(X, Z)
    insH = inside(X, Z, HEAD)
    dH = line_dist(X, Z, HEAD, closed=True)
    dH = np.where(insH, -dH, dH)
    dP = line_dist(X, Z, PATH)
    insW = inside(X, Z, WPOLY)
    dW = line_dist(X, Z, WALL)
    P3 = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)
    nz = (fbm(P3, 0.22, 31, 3).reshape(X.shape) - 0.5)
    nz2 = (fbm(P3, 0.6, 37, 2).reshape(X.shape) - 0.5)

    a = np.maximum(dH, 0.0)
    b = np.maximum(dP - 1.6, 0.0)
    f = np.clip(a / (a + b + 1e-6) * 1.2, 0, 1)
    slope = LOW * f ** 0.6 + nz * 2.0 * np.sin(math.pi * f)          # the cliff from the promenade to the walkway
    T = np.where(dH <= 0, pave_h(X, Z) - 0.35, slope)
    T = np.where((dH > 0) & (dP <= 1.6), LOW + 0.02, T)               # the walkway
    # beyond the outer wall: the foot of the wall, then rock down to the beach or into the sea
    out = ~insW
    drop = LOW - 1.0 - np.minimum(dW, 12.0) * 2.2 + nz * 2.5 + nz2 * 1.2
    T = np.where(out, np.maximum(drop, real - 0.25), T)
    # towards the town on the north-east the slope blends into the real ground
    w = np.clip((-28.0 - Z) / 14.0, 0, 1) * (dH > 0)
    T = T * (1 - w) + np.maximum(real, T) * w

    # under the water the rock goes on down; the rim tucks under the beaches and the sea
    T = np.where(out & (T < SEA + 0.3), np.minimum(T, SEA - 1.5 - np.minimum(dW - 3.0, 4.0).clip(0)), T)
    T = np.where(rim & (dH > 1.0), np.minimum(T, np.maximum(real - 2.5, SEA - 4.0)), T)

    under = (dH[:-1, :-1] < -1.5) & (dH[1:, :-1] < -1.5) & (dH[:-1, 1:] < -1.5) & (dH[1:, 1:] < -1.5)
    kc &= ~under

    # colours: masonry high on the steep faces, rock, scrub on the gentle east slope, the walkway, wet rock low down
    gz, gx = np.gradient(T, zs, xs)
    sl = np.hypot(gx, gz)
    g = fbm(np.stack([X.ravel(), T.ravel(), Z.ravel()], 1), 0.35, 5, 2).reshape(X.shape)
    col = np.empty(X.shape + (3,))
    col[...] = ROCK
    col[g > 0.56] = ROCK_D
    col[(T > -9.0) & (sl > 1.3)] = STONE
    green = (dH > 0.5) & ~out & (dP > 1.6) & (T > LOW - 1.0) & (((X > 17.0) & (sl < 2.2)) | ((Z < 22.0) & (sl < 1.8)))
    col[green] = np.where((g[green] > 0.5)[:, None], np.array(SCRUB_D), np.array(SCRUB))
    col[(dH > 0) & (dP <= 1.6) & ~out] = WALK
    col[T < SEA + 1.2] = WET
    beach = out & (sl < 0.35) & (T > SEA + 0.3)
    col[beach] = (0.72, 0.68, 0.60)
    col *= (0.94 + 0.12 * fbm(np.stack([X.ravel(), T.ravel() * 2, Z.ravel()], 1), 1.3, 9, 2).reshape(X.shape))[..., None]
    return heightfield(X, Z, T, kc, np.clip(col, 0, 1).reshape(-1, 3))


def sea_rock(P, top, seed):
    """A rock in the sea from its outline: a crumpled mound up to `top`, its foot under the water."""
    step = 0.8
    xs_ = [p[0] for p in P]; zs_ = [p[1] for p in P]
    xs = np.arange(min(xs_) - 3, max(xs_) + 3.01, step)
    zs = np.arange(min(zs_) - 3, max(zs_) + 3.01, step)
    X, Z = np.meshgrid(xs, zs)
    ins = inside(X, Z, P)
    d = line_dist(X, Z, P, closed=True)
    d = np.where(ins, d, -d)
    P3 = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)
    nz = fbm(P3, 0.25, seed, 3).reshape(X.shape) - 0.5
    hgt = (top - SEA) * np.clip(d / 4.0 + 0.35, 0, 1) ** 0.45 * (0.85 + 0.5 * nz)
    T = SEA - 4.0 + (hgt + 4.0) * (d > -2.5)
    T = np.where(d > -2.5, np.maximum(SEA - 4.0, SEA + hgt), SEA - 4.0)
    keep_v = d > -2.6
    kc = keep_v[:-1, :-1] & keep_v[1:, :-1] & keep_v[:-1, 1:] & keep_v[1:, 1:]
    g = fbm(np.stack([X.ravel(), T.ravel(), Z.ravel()], 1), 0.4, seed + 1, 2).reshape(X.shape)
    col = np.empty(X.shape + (3,))
    col[...] = ROCK
    col[g > 0.55] = ROCK_D
    col[T < SEA + 1.0] = WET
    return heightfield(X, Z, T, kc, col.reshape(-1, 3))


# ── The promenade: paving, edge, railing, walkway wall ───────────────────────
def plaza():
    def cfn(V):
        k = 0.95 + 0.1 * fbm(V * np.array([1, 0, 1]), 0.4, 3, 2)
        c = np.outer(k, PAVE)
        return np.clip(c, 0, 1)
    out = [drape(PLAZA, 1.5, lambda x, z: pave_h(x, z) + 0.02, cfn)]
    # pale bands of the paving along the promenade (PNOA, photos)
    for x0 in (-13.0, -2.6, 2.6, 13.0):
        out.append(B(x0 - 0.3, x0 + 0.3, 0.0, 0.05, -40.0, 18.0, PAVE_L))
    for z0 in np.arange(-40.0, 18.0, 6.0):
        out.append(B(-16.0, 15.5, 0.0, 0.05, z0 - 0.25, z0 + 0.25, PAVE_L))
    # the compass rose at the tip: a marble disc, a sixteen-pointed star, its rings and the fan of lines
    cx, cz = ROSE
    out.append(cyl(8.0, 8.0, 0.06, MARBLE, 40).T(cx, 0.0, cz))
    for k in range(16):
        a0 = k * 2 * math.pi / 16
        r = 7.2 if k % 2 == 0 else 4.6
        c = (0.95, 0.95, 0.93) if k % 2 == 0 else (0.55, 0.55, 0.55)
        V = [(cx + 1.2 * math.cos(a0 - 0.2), 0.075, cz + 1.2 * math.sin(a0 - 0.2)),
             (cx + r * math.cos(a0), 0.075, cz + r * math.sin(a0)),
             (cx + 1.2 * math.cos(a0 + 0.2), 0.075, cz + 1.2 * math.sin(a0 + 0.2))]
        out.append(Mesh(V, [(0, 2, 1)], c))
    for r in (2.0, 8.0):
        ring = [(cx + r * math.cos(t), cz + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 41)[:-1]]
        out.append(extrude(offset(ring, 0.18), 0.0, 0.08, PAVE_L, holes=[offset(ring, -0.18)]))
    arc = [(cx + 12.5 * math.cos(t), cz + 12.5 * math.sin(t)) for t in np.linspace(math.radians(-150), math.radians(-30), 15)]
    out.append(tube([(p[0], 0.04, p[1]) for p in arc], 0.15, PAVE_L, 4))
    for t in np.linspace(math.radians(-150), math.radians(-30), 9):
        out.append(tube([(cx + 8.2 * math.cos(t), 0.04, cz + 8.2 * math.sin(t)),
                         (cx + 12.5 * math.cos(t), 0.04, cz + 12.5 * math.sin(t))], 0.12, PAVE_L, 4))
    return out


def edge():
    """The masonry facing of the cliff top, the stone parapet and the iron railing along the edge of the promenade."""
    out = []
    D = densify(EDGE, 2.0)
    out_n = []
    for i, (x, z) in enumerate(D):                          # outward normals (away from the promenade)
        a = D[max(i - 1, 0)]; b = D[min(i + 1, len(D) - 1)]
        tx, tz = b[0] - a[0], b[1] - a[1]
        L = math.hypot(tx, tz) or 1
        n = (tz / L, -tx / L)
        if inside(np.array(x + n[0] * 1.5), np.array(z + n[1] * 1.5), HEAD):
            n = (-n[0], -n[1])
        out_n.append(n)
    # the battered masonry facing: tall where the walkway runs close under it (the tip, the west), short over the
    # vegetated east slope; courses of slightly different tone
    dps = line_dist(np.array([p[0] for p in D]), np.array([p[1] for p in D]), PATH)
    bottoms = -3.0 - 7.0 * np.clip((9.0 - dps) / 4.0, 0, 1)
    K = 8
    V, F, C = [], [], []
    tones = [jitter(STONE, 0.05) for _ in range(K)]
    for i, (x, z) in enumerate(D):
        n = out_n[i]
        for k in range(K + 1):
            y = 0.25 + (bottoms[i] - 0.25) * k / K
            o = 0.15 + 0.12 * (0.25 - y)
            V.append((x + n[0] * o, y, z + n[1] * o))
            C.append(tones[min(k, K - 1)])
    for i in range(len(D) - 1):
        for k in range(K):
            a, b = i * (K + 1) + k, (i + 1) * (K + 1) + k
            F += [(a, b, b + 1), (a, b + 1, a + 1)]
    m = Mesh(V, F, (0.5, 0.5, 0.5)); m.c = np.array(C)
    out.append(m)
    for i in range(len(D) - 1):                                  # parapet and coping
        (x0, z0), (x1, z1) = D[i], D[i + 1]
        n0, n1 = out_n[i], out_n[i + 1]
        p0 = (x0 + n0[0] * 0.0, z0 + n0[1] * 0.0); p1 = (x1 + n1[0] * 0.0, z1 + n1[1] * 0.0)
        out.append(seg_box(p0, p1, -0.6, 0.35, 0.6, jitter((0.84, 0.80, 0.72), 0.02)))
    # the iron railing on it: posts, bars and rails (photos)
    R = densify(EDGE, 0.5)
    for i, (x, z) in enumerate(R):
        if i % 4 == 0:
            out.append(B(x - 0.04, x + 0.04, 0.35, 1.2, z - 0.04, z + 0.04, IRON))
        else:
            out.append(B(x - 0.015, x + 0.015, 0.35, 1.15, z - 0.015, z + 0.015, IRON))
    for y in (0.45, 1.12):
        out.append(tube([(x, y, z) for x, z in R], 0.025, IRON, 4))
    out.append(tube([(x, 1.2, z) for x, z in R], 0.035, IRON, 4))
    return out


def walkway_wall():
    """The outer wall of the lower walkway, with its white globe lamps (photos from La Caletilla)."""
    out = []
    D = densify(WALL, 2.5)
    for (x0, z0), (x1, z1) in zip(D, D[1:]):
        out.append(seg_box((x0, z0), (x1, z1), LOW - 5.0, LOW + 0.9, 0.55, jitter(STONE, 0.04)))
    P = densify(PATH[:12], 12.0)
    for k, (x, z) in enumerate(P):
        if k == 0:
            continue
        xn, zn = nearest_on(WALL[::-1] + WALL, x, z)
        dx, dz = xn - x, zn - z
        L = math.hypot(dx, dz) or 1
        px, pz = x + dx / L * min(1.2, L - 0.4), z + dz / L * min(1.2, L - 0.4)
        out.append(cyl(0.06, 0.05, 3.6, (0.85, 0.85, 0.83), 6, caps=False).T(px, LOW, pz))
        out.append(sphere(0.22, (0.97, 0.97, 0.94), 8, 5).T(px, LOW + 3.75, pz))
    return out


def pavilion():
    """The glazed round pavilion hanging on the west face of the tip, one floor below the promenade, and its stair."""
    xb, zc, r = PAVILION
    out = []
    ang = np.linspace(math.pi / 2, 3 * math.pi / 2, 19)              # the half facing −x
    half = [(xb + r * math.cos(t), zc + r * math.sin(t)) for t in ang]
    slab = [(xb + (r + 0.8) * math.cos(t), zc + (r + 0.8) * math.sin(t)) for t in ang]
    out.append(extrude(slab + [(xb + 2.0, zc + r + 0.8), (xb + 2.0, zc - r - 0.8)], -5.6, -4.7, WHITE_D, bottom=True))
    out.append(extrude(half + [(xb + 2.0, zc + r), (xb + 2.0, zc - r)], -4.7, -1.4, GLASS))
    for t in ang[::2]:                                               # mullions
        out.append(B(xb + r * math.cos(t) - 0.06, xb + r * math.cos(t) + 0.06, -4.7, -1.4,
                     zc + r * math.sin(t) - 0.06, zc + r * math.sin(t) + 0.06, WHITE))
    out.append(extrude(slab + [(xb + 2.0, zc + r + 0.8), (xb + 2.0, zc - r - 0.8)], -1.4, -0.9, WHITE, bottom=True))
    # the railing of its roof terrace
    pts = [(xb + (r + 0.6) * math.cos(t), -0.9, zc + (r + 0.6) * math.sin(t)) for t in ang]
    out.append(tube([(p[0], 0.15, p[2]) for p in pts], 0.03, IRON, 4))
    for p in pts[::2]:
        out.append(B(p[0] - 0.03, p[0] + 0.03, -0.9, 0.15, p[2] - 0.03, p[2] + 0.03, IRON))
    # the stair down the cliff face from the promenade (north of it), with its railing
    n = 14
    a, b = (-12.6, 15.0), (-8.6, 26.5)
    for k in range(n):
        t0, t1 = k / n, (k + 1) / n
        x0, z0 = a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0
        x1, z1 = a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1
        y = -0.3 - 4.4 * t1
        out.append(seg_box((x0, z0), (x1, z1), y - 0.4, y, 1.4, WHITE_D))
    out.append(tube([(a[0] - 0.7, 0.7, a[1]), (b[0] - 0.7, -3.8, b[1])], 0.03, IRON, 4))
    return out


# ── Things on the promenade ──────────────────────────────────────────────────
def palm(x, z, y, h, seed):
    """A Canary Island date palm: a straight trunk with its leaf scars, a swollen top and a round crown of fronds."""
    rr = np.random.default_rng(seed)
    out = []
    lean = (rr.normal(0, 0.25), rr.normal(0, 0.25))
    prof = [(0.48, 0.0), (0.42, 0.6), (0.38, h * 0.5), (0.40, h * 0.85), (0.55, h * 0.95), (0.35, h)]
    tr = lathe(prof, (0.47, 0.38, 0.28), 8)
    tr.v[:, 0] += lean[0] * tr.v[:, 1] / h
    tr.v[:, 2] += lean[1] * tr.v[:, 1] / h
    out.append(tr.T(x, y, z))
    top = np.array([x + lean[0], y + h * 0.97, z + lean[1]])
    nf = 22
    for k in range(nf):
        az = k * 2 * math.pi / nf + rr.normal(0, 0.12)
        el = math.radians(rr.uniform(-10, 55)) if k % 3 else math.radians(rr.uniform(55, 75))
        L = rr.uniform(3.8, 4.8)
        d = np.array([math.cos(az), 0, math.sin(az)])
        side = np.array([-math.sin(az), 0, math.cos(az)])
        V, F, C = [], [], []
        segs = 6
        for i in range(segs + 1):
            t = i / segs
            p = top + d * (L * t * math.cos(el)) + np.array([0, L * t * math.sin(el) - 1.6 * t * t, 0])
            w = 0.55 * math.sin(math.pi * min(t * 1.15, 1.0)) ** 0.6 + 0.04
            fold = np.array([0, -0.12 * w, 0])
            V += [p - side * w + fold, p, p + side * w + fold]
            k0 = 0.75 + 0.35 * t
            C += [np.array((0.22, 0.37, 0.15)) * k0, np.array((0.30, 0.44, 0.18)) * k0, np.array((0.22, 0.37, 0.15)) * k0]
            if i:
                o = (i - 1) * 3
                F += [(o, o + 3, o + 1), (o + 1, o + 3, o + 4), (o + 1, o + 4, o + 2), (o + 2, o + 4, o + 5)]
        out.append(Mesh(V, F, np.clip(np.array(C), 0, 1)))
    out.append(sphere(0.6, (0.55, 0.42, 0.20), 8, 4).S(1, 0.6, 1).T(*top))       # dates
    return out


def blob(cx, cy, cz, r, flat, col, seed, seg=8, rings=5):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.3, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.68 + 0.42 * t + 0.14 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def araucaria(x, z, y, h, seed):
    """The Norfolk Island pine «Árbol Cerote»: a straight trunk with whorls of level branches, a narrow cone."""
    rr = np.random.default_rng(seed)
    BK = (0.36, 0.28, 0.22); FOL = (0.13, 0.27, 0.15)
    out = [cyl(0.55, 0.12, h, BK, 8, caps=False).T(x, y, z)]
    yb = y + 4.0
    k = 0
    while yb < y + h - 1.0:
        t = (yb - y) / h
        L = 0.6 + 5.2 * (1 - t) ** 0.9
        for j in range(5):
            a = j * 2 * math.pi / 5 + k * 0.6 + rr.normal(0, 0.15)
            tip = (x + L * math.cos(a), yb - 0.15 * L + 0.3, z + L * math.sin(a))
            out.append(tube([(x, yb, z), tip], 0.07 + 0.05 * (1 - t), BK, 4))
            mid = (x + 0.6 * L * math.cos(a), yb, z + 0.6 * L * math.sin(a))
            out.append(blob(*mid, max(0.5, L * 0.45), 0.32, FOL, seed + k * 7 + j, seg=7, rings=4)
                       .S(1, 1, 1))
        yb += 1.15 + 0.1 * rr.random()
        k += 1
    out.append(blob(x, y + h - 0.6, z, 0.7, 1.6, FOL, seed + 999, seg=7, rings=4))
    return out


def plane_tree(x, z, y, h, crown, seed):
    """A London plane of the square: a pale trunk forking into a broad, rounded crown."""
    rr = np.random.default_rng(seed)
    BK = (0.62, 0.58, 0.48); FOL = (0.30, 0.42, 0.20)
    out = [cyl(0.32, 0.25, h * 0.4, BK, 7, caps=False).T(x, y, z)]
    for j in range(3):
        a = j * 2.1 + rr.normal(0, 0.3)
        top = (x + crown * 0.25 * math.cos(a), y + h * 0.7, z + crown * 0.25 * math.sin(a))
        out.append(tube([(x, y + h * 0.38, z), top], 0.16, BK, 5))
    for k in range(11):
        u = rr.normal(size=3); u /= np.linalg.norm(u)
        u[1] = abs(u[1]) * 0.7
        p = (x + u[0] * crown * 0.38, y + h * 0.68 + u[1] * h * 0.25, z + u[2] * crown * 0.38)
        out.append(blob(*p, crown * (0.22 + 0.06 * rr.random()), 0.75, FOL, seed + k, seg=8, rings=5))
    return out


def lamp(x, z, y):
    """A black cast-iron street lamp with its lantern."""
    out = [cyl(0.16, 0.12, 0.5, IRON, 8).T(x, y, z),
           cyl(0.07, 0.05, 3.2, IRON, 6, caps=False).T(x, y + 0.5, z),
           cyl(0.12, 0.22, 0.45, (0.85, 0.80, 0.62), 6).T(x, y + 3.7, z),
           cyl(0.26, 0.02, 0.3, IRON, 6).T(x, y + 4.15, z)]
    return out


def cannon(x, z, ang, y=0.0):
    """An old iron gun on its carriage, its muzzle over the railing, and the iron sunburst round it (photos)."""
    out = []
    d = np.array([math.cos(ang), 0, math.sin(ang)])
    s = np.array([-math.sin(ang), 0, math.cos(ang)])
    base = np.array([x, y, z])
    out.append(B(-0.5, 0.5, 0.0, 0.55, -1.0, 1.0, (0.28, 0.20, 0.14)).R(0, -ang + math.pi / 2, 0).T(x, y, z))
    for sx in (-1, 1):
        for sz in (-0.7, 0.7):
            p = base + s * (sx * 0.5) + d * sz
            out.append(cyl(0.28, 0.28, 0.1, IRON, 10).R(0, 0, math.pi / 2).R(0, -ang, 0).T(p[0], y + 0.28, p[2]))
    prof = [(0.0, -1.3), (0.34, -1.25), (0.36, -0.9), (0.30, 0.0), (0.24, 1.3), (0.27, 1.45), (0.18, 1.5)]
    g = lathe(prof, GUN, 12)
    g.R(math.pi / 2, 0, 0)                     # along +z
    g.R(0, math.pi / 2 - ang, 0)
    out.append(g.T(x, y + 0.85, z))
    c = base + d * 2.0
    for k in range(13):                        # the sunburst
        t = math.pi * k / 12
        e = s * math.cos(t) + np.array([0, math.sin(t), 0])
        p0 = c + np.array([0, 0.85, 0]) + e * 0.5
        p1 = c + np.array([0, 0.85, 0]) + e * (1.1 if k % 2 else 0.85)
        out.append(tube([p0, p1], 0.03, IRON, 4))
    out.append(tube([c + np.array([0, 0.85, 0]) + (s * math.cos(t) + np.array([0, math.sin(t), 0])) * 0.5
                     for t in np.linspace(0, math.pi, 9)], 0.04, IRON, 4))
    return out


def statue(x, z, ang, y=0.0):
    """The bronze King Alfonso XII leaning on the railing, looking out to sea (about life size)."""
    c = BRONZE
    out = []
    for sx in (-0.13, 0.13):
        out.append(cyl(0.09, 0.07, 0.9, c, 7).T(sx, 0.0, 0.0))
    out.append(lathe([(0.16, 0.85), (0.2, 1.0), (0.21, 1.3), (0.24, 1.5), (0.12, 1.58), (0.0, 1.6)], c, 9))
    out.append(sphere(0.12, c, 8, 5).T(0, 1.71, 0))
    out.append(cyl(0.14, 0.12, 0.08, c, 8).T(0, 1.8, 0))
    for sx in (-1, 1):
        out.append(tube([(sx * 0.22, 1.47, 0.0), (sx * 0.3, 1.2, 0.25), (sx * 0.25, 1.15, 0.5)], 0.05, c, 5))
    m = merge(out).R(0, math.pi / 2 - ang, 0).T(x, y, z)
    return [m]


def promenade_things():
    out = []
    for i, (x, z) in enumerate(PALMS):
        out += palm(x, z, float(pave_h(x, z)), 9.0 + 2.5 * ((i * 7919) % 11) / 10.0, 300 + i)
    for x, z, a in CANNONS:
        out += cannon(x, z, a)
    out += statue(STATUE[0], STATUE[1], 0.35)
    # the sculpture to the discoverers of the Cave of Nerja (OSM node 1057438399)
    out.append(B(5.2, 6.6, 0.0, 1.0, -5.8, -4.4, (0.80, 0.77, 0.70)))
    out.append(lathe([(0.45, 0), (0.35, 0.8), (0.2, 1.5), (0.0, 1.7)], BRONZE, 8).T(5.9, 1.0, -5.1))
    # street lamps along the promenade and in the square
    for z in np.arange(-36.0, 24.0, 12.0):
        out += lamp(15.6, z, 0.0)
        out += lamp(-16.5 if z < -2 else -15.0 + (z + 2) * 0.3, z + 6.0, 0.0)
    for x, z in ((-20.0, -84.0), (-40.0, -88.0), (0.0, -78.0), (-52.0, -76.0), (-10.0, -60.0), (10.0, -60.0)):
        out += lamp(x, z, float(pave_h(x, z)))
    # benches along the palms
    for z in np.arange(-30.0, 12.0, 10.0):
        for x in (-10.5, 9.0):
            out.append(B(x - 0.25, x + 0.25, 0.0, 0.45, z - 1.0, z + 1.0, (0.55, 0.40, 0.25)))
    # trees of the square
    out += araucaria(ARAUCARIA[0], ARAUCARIA[1], float(pave_h(*ARAUCARIA)), 26.0, 77)
    for i, (x, z) in enumerate(PLANES):
        out += plane_tree(x, z, float(pave_h(x, z)), 12.0 + (i % 3), 9.0 + (i % 2) * 2, 500 + i * 13)
    return out


# ── The church of El Salvador ────────────────────────────────────────────────
# Built in its own frame (u along the axis towards the façade, v across towards the south, the bell tower side),
# from the OSM outline: the façade (u = 0) faces the square at 63.7° from +z in the model (east in the world).
C_MID = (-51.6, -85.9)
C_N = (0.896433, 0.443180)
YC = 1.0                           # the floor of the church above the promenade (MDT05)
CF = -3.0                          # foundations


def to_model(m):
    u, v = m.v[:, 0].copy(), m.v[:, 2].copy()
    m.v[:, 0] = C_MID[0] + u * C_N[0] - v * C_N[1]
    m.v[:, 2] = C_MID[1] + u * C_N[1] + v * C_N[0]
    return m


def church_local_outline():
    out = []
    for x, z in CHURCH:
        rx, rz = x - C_MID[0], z - C_MID[1]
        out.append((rx * C_N[0] + rz * C_N[1], -rx * C_N[1] + rz * C_N[0]))
    return out


def gable_roof(u0, u1, v0, v1, ye, yr, c, hip_back=False):
    """A gable roof along u over the rectangle, eaves at ye, ridge at yr (a hip at the u0 end if hip_back)."""
    vm = (v0 + v1) / 2
    ub = u0 + (vm - v0) if hip_back else u0
    V = [(u0, ye, v0), (u1, ye, v0), (u1, ye, v1), (u0, ye, v1), (ub, yr, vm), (u1, yr, vm)]
    F = [(0, 4, 5), (0, 5, 1), (3, 2, 5), (3, 5, 4), (0, 3, 4)]
    m = Mesh(V, F, c)
    return flip_out_y(m)


def lean_roof(u0, u1, v_lo, v_hi, y_lo, y_hi, c):
    V = [(u0, y_lo, v_lo), (u1, y_lo, v_lo), (u1, y_hi, v_hi), (u0, y_hi, v_hi)]
    return flip_out_y(Mesh(V, [(0, 1, 2), (0, 2, 3)], c))


def flip_out_y(m):
    """Every face looks up or outwards (roofs)."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    ctr = m.v.mean(0)
    mid = (a + b + c) / 3
    bad = (n[:, 1] < -1e-9) | ((np.abs(n[:, 1]) <= 1e-9) & (((mid - ctr) * n).sum(1) < 0))
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def octagon(r, rot=math.pi / 8):
    return [(r * math.cos(rot + k * math.pi / 4), r * math.sin(rot + k * math.pi / 4)) for k in range(8)]


def church():
    P = []
    Y = YC
    # the lower body over the whole outline (chapels, sacristy), its flat parts read as tiled roofs from the air
    outline = church_local_outline()
    P.append(extrude(outline, CF, Y + 6.8, WHITE, top_c=TILE_D))
    P.append(extrude(offset(outline, 0.2), Y + 6.8, Y + 7.0, WHITE_D, top=False))
    # nave (gable to the square), north aisle (lean-to), south chapels (lean-to)
    NV0, NV1, NU0 = -4.0, 4.4, -40.0
    P.append(B(NU0, 0.0, CF, Y + 10.0, NV0, NV1, WHITE))
    P.append(gable_roof(NU0, 0.25, NV0 - 0.4, NV1 + 0.4, Y + 10.0, Y + 13.0, TILE))
    P.append(B(-0.1, 0.2, Y + 10.0, Y + 10.3, NV0 - 0.4, NV1 + 0.4, WHITE_D))
    tri = Mesh([(0.0, Y + 10.0, NV0), (0.0, Y + 10.0, NV1), (0.0, Y + 13.0, (NV0 + NV1) / 2)], [(0, 1, 2)], WHITE)
    P.append(flip_out_y(tri))
    for s in (0, 1):                                                   # gable mouldings
        a = (0.15, Y + 10.0, NV0 - 0.45) if s == 0 else (0.15, Y + 10.0, NV1 + 0.45)
        P.append(tube([a, (0.15, Y + 13.2, (NV0 + NV1) / 2)], 0.13, WHITE_D, 5))
    P.append(B(-0.1, 0.25, Y + 13.1, Y + 13.9, (NV0 + NV1) / 2 - 0.15, (NV0 + NV1) / 2 + 0.15, WHITE_D))   # finial
    P.append(lean_roof(NU0, -0.3, -10.6, NV0, Y + 6.9, Y + 9.2, TILE))
    P.append(B(-0.3, 0.0, CF, Y + 7.0, -10.2, NV0, WHITE))
    P.append(lean_roof(-33.0, -5.6, 8.9, NV1, Y + 7.6, Y + 9.6, TILE))
    P.append(B(-33.0, -5.6, CF, Y + 7.6, NV1, 8.6, WHITE))
    # the head (presbytery and camarín): a hipped block with the octagonal drum and its tiled roof
    P.append(B(-52.0, NU0, CF, Y + 9.0, -9.0, 3.0, WHITE))
    P.append(gable_roof(-52.3, NU0 + 0.3, -9.3, 3.3, Y + 9.0, Y + 11.5, TILE, hip_back=True))
    oc = (-46.0, -3.0)
    drum = [(oc[0] + p[0], oc[1] + p[1]) for p in octagon(3.4)]
    P.append(extrude(drum, Y + 9.0, Y + 13.0, WHITE))
    P.append(extrude(offset(drum, 0.2), Y + 13.0, Y + 13.25, WHITE_D, top=False))
    roof = lathe([(3.75, 0.0), (2.6, 1.2), (0.9, 2.4), (0.0, 2.7)], TILE, 8).R(0, math.pi / 8, 0)
    P.append(roof.T(oc[0], Y + 13.25, oc[1]))
    P.append(cyl(0.45, 0.45, 0.9, WHITE, 8).T(oc[0], Y + 15.6, oc[1]))
    P.append(cyl(0.6, 0.0, 0.7, TILE, 8).T(oc[0], Y + 16.5, oc[1]))

    # the façade: pilasters, door with its arch, azulejo panel, round window, cornice
    for v in (NV0 + 0.2, NV1 - 0.2, -1.6, 2.0):
        P.append(B(0.0, 0.25, Y, Y + 9.9, v - 0.3, v + 0.3, WHITE_D))
    P.append(B(0.0, 0.3, Y + 9.6, Y + 10.0, NV0, NV1, WHITE_D))
    P.append(B(0.0, 0.3, Y + 6.4, Y + 6.7, NV0, NV1, WHITE_D))
    P.append(B(0.25, 0.3, Y, Y + 3.0, -0.75, 1.15, DOOR))
    P.append(cyl(0.95, 0.95, 0.05, DOOR, 14).R(0, 0, math.pi / 2).T(0.32, Y + 3.0, 0.2))
    P.append(B(0.25, 0.4, Y + 4.4, Y + 5.9, -0.6, 1.0, AZULEJO))
    P.append(cyl(0.75, 0.75, 0.08, DARK, 14).R(0, 0, math.pi / 2).T(0.3, Y + 8.0, 0.2))
    P.append(cyl(0.95, 0.95, 0.05, WHITE_D, 14).R(0, 0, math.pi / 2).T(0.27, Y + 8.0, 0.2))
    for v in (-2.9, 3.2):                                              # lamps on the façade
        P.append(B(0.3, 0.6, Y + 3.4, Y + 3.9, v - 0.12, v + 0.12, IRON))
    # steps in front
    P.append(B(0.0, 1.6, CF, Y, -3.0, 3.4, (0.80, 0.76, 0.70)))
    # side windows and doors
    for u in (-8.0, -16.0):
        P.append(B(u - 0.6, u + 0.6, Y + 3.0, Y + 5.0, -10.45, -10.35, DARK))
        P.append(B(u - 0.5, u + 0.5, Y + 7.4, Y + 9.0, 8.62, 8.7, DARK))
    P.append(B(-18.0, -16.5, Y, Y + 3.2, 8.6, 8.7, DOOR))
    P.append(B(-15.0, -13.6, Y, Y + 2.8, -10.3, -10.2, DOOR))

    # the bell tower: square shaft with cornices, clock, belfry with arched openings, octagonal stage, tiled roof
    T0, T1, V0, V1 = -5.6, 0.2, 4.4, 10.0
    tu, tv = (T0 + T1) / 2, (V0 + V1) / 2
    w = (T1 - T0) / 2
    P.append(B(T0, T1, CF, Y + 15.2, V0, V1, WHITE))
    for y in (Y + 9.0, Y + 12.4, Y + 15.0):
        P.append(B(T0 - 0.2, T1 + 0.2, y, y + 0.3, V0 - 0.2, V1 + 0.2, WHITE_D))
    for su in (T0, T1):                                               # corner pilasters
        for sv in (V0, V1):
            P.append(B(su - 0.15, su + 0.15, Y, Y + 15.0, sv - 0.15, sv + 0.15, WHITE_D))
    P.append(cyl(0.55, 0.55, 0.06, (0.95, 0.95, 0.92), 12).R(0, 0, math.pi / 2).T(T1 + 0.02, Y + 7.3, tv))
    P.append(cyl(0.6, 0.6, 0.05, DARK, 12).R(0, 0, math.pi / 2).T(T1 + 0.0, Y + 7.3, tv))
    for face in range(4):                                             # arched windows of the upper shaft
        ang = face * math.pi / 2
        du, dv = math.cos(ang), math.sin(ang)
        cu, cv = tu + du * (w + 0.02), tv + dv * (w + 0.02)
        m = B(-0.04, 0.04, Y + 10.2, Y + 11.9, -0.45, 0.45, DARK).R(0, -ang, 0).T(cu, 0, cv)
        P.append(m)
        P.append(cyl(0.45, 0.45, 0.08, DARK, 10).R(0, 0, math.pi / 2).R(0, -ang, 0).T(cu, Y + 11.9, cv))
    oct_ = [(tu + p[0], tv + p[1]) for p in octagon(2.45)]
    P.append(extrude(oct_, Y + 15.2, Y + 18.6, WHITE))
    P.append(extrude(offset(oct_, 0.2), Y + 18.6, Y + 18.85, WHITE_D, top=False))
    for k in range(8):                                                # belfry openings
        a = k * math.pi / 4
        r = 2.45 * math.cos(math.pi / 8) + 0.02
        cu, cv = tu + r * math.cos(a), tv + r * math.sin(a)
        P.append(B(-0.04, 0.04, Y + 15.9, Y + 17.6, -0.4, 0.4, DARK).R(0, -a, 0).T(cu, 0, cv))
        P.append(cyl(0.4, 0.4, 0.08, DARK, 10).R(0, 0, math.pi / 2).R(0, -a, 0).T(cu, Y + 17.6, cv))
    for su in (T0 + 0.35, T1 - 0.35):                                 # corner pinnacles
        for sv in (V0 + 0.35, V1 - 0.35):
            P.append(cyl(0.3, 0.0, 1.2, WHITE, 6).T(su, Y + 15.3, sv))
    rf = lathe([(2.75, 0.0), (2.0, 0.9), (1.0, 1.7), (0.0, 2.2)], GREEN_TILE, 8).R(0, math.pi / 8, 0)
    P.append(rf.T(tu, Y + 18.85, tv))
    P.append(sphere(0.18, (0.75, 0.62, 0.30), 8, 5).T(tu, Y + 21.15, tv))
    P.append(B(tu - 0.04, tu + 0.04, Y + 21.2, Y + 22.3, tv - 0.04, tv + 0.04, IRON))
    P.append(B(tu - 0.04, tu + 0.04, Y + 21.85, Y + 21.93, tv - 0.3, tv + 0.3, IRON))
    return to_model(merge(P))


# ── Assemble ─────────────────────────────────────────────────────────────────
def build():
    parts = {
        "rock": [rock(), sea_rock(ROCK_W, SEA + 6.5, 41), sea_rock(ROCK_E, SEA + 5.5, 43)],
        "promenade": plaza() + edge() + walkway_wall() + pavilion(),
        "trees_and_monuments": promenade_things(),
        "church": [church()],
    }
    return [(k, merge(v)) for k, v in parts.items()]


def main():
    out_dir = ROOT / "models" / "Q43159474"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = build()
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.9)
    allv = np.vstack([m.v for _, m in named])
    print(f"model.glb: {tris} triangles, {size / 2**20:.2f} MB; x {allv[:, 0].min():.1f}..{allv[:, 0].max():.1f}, "
          f"y {allv[:, 1].min():.1f}..{allv[:, 1].max():.1f}, z {allv[:, 2].min():.1f}..{allv[:, 2].max():.1f}")
    for k, m in named:
        print(f"  {k}: {len(m.f)} triangles")


if __name__ == "__main__":
    main()
