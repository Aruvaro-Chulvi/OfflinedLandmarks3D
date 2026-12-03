"""
Les Invalides — Hôtel des Invalides and the Dôme des Invalides (Q188977), Paris — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Libéral Bruant (died 1697), the hôtel 1671–1676; Jules Hardouin-Mansart (died 1708), the soldiers'
church with Bruant and the Dôme des Invalides 1677–1706. Public domain.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 1463538 (Hôtel des Invalides, wikidata Q188977: the outline of all the ranges and
  its 15 courtyards), way 64955027 (Saint-Louis des Invalides) with its parts (nave 244945091, aisles 246135651/56,
  rotundas 244945092/93, turrets 664180357/60, choir dome 664180362), way 112452790 (Église du Dôme) and its parts
  (base 227662017, drum 1462443411–12, dome 227662013, lantern 227662012/05/23–28, spire 227662030, corner
  cupolas 227662006–11 and roofs 1462542854–58, south portico 1462384174–95 with its columns), the moat
  (ways 103214067/69, walls 103214075/88, 541889762, 103214094), the garden lawns (103214064–104), the clipped
  yews (tree nodes, with their heights), the 18 cannons (nodes 7196983398–415) and the gate lodges
  (103202696/709). © OpenStreetMap contributors, ODbL.
- Heading 4.3°: the long axis of the relation is 94.1°, the north façade and the cannons on both sides of the
  axis come level at 4.3° (the axis of the Dôme, the church and the gate falls on one line). Origin: the
  centroid of the relation moved 1.2 m east onto that axis (the south end of the Cour d'honneur, the middle of
  the whole complex); the Dôme stands 102 m south of it, the north façade 124 m north.
- Heights: the Dôme from its OSM parts (base 28 m, drum 34.2–46.3, attic to 48.1 and 55.2, dome to 72,
  lantern to 85.6, spire to 100, the cross to 107 m: Wikipedia «107 m»); the south front measured on the
  near-frontal photo «South Façade of Dôme des Invalides.jpg» (lower order to 13.1, entablature 14.9, upper
  order to 28, pediment to 35). The ranges measured on «Hôtel des Invalides, façade nord, Paris (6170573816).jpg»
  and «Cour d'honneur des Invalides, Paris April 2011 002.jpg» scaled by the OSM widths (±10 %): cornice 17 m,
  slate roofs to about 25–26 m (brisis 6.5 m and a low terrasson), corner pavilions to 28 m, the arched
  frontispiece of the north front to 25 m. The nave of Saint-Louis 25.8 m to its eaves and 35.6 m (OSM).
- The moat: 4 m deep (estimated), grass floor, retaining walls with a parapet on the garden side; the cannons
  stand on the garden edge pointing out over it.

Axes (docs/MODEL_SPEC.md): +Y up, the north façade faces +Z, +X to the west (heading − 90°), origin on the
ground on the axis of the complex; y = 0 is the ground of the courtyards, the garden and the esplanade.

    python model_sources/Q188977_les_invalides.py   -> models/Q188977/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, triangulate, extrude, offset, ring_area, write_glb, METAL  # noqa: E402

rng = np.random.default_rng(1676)

# ── OpenStreetMap data in model metres (heading 4.3°, origin 48.8559469, 2.3126438) ─────────────────────────
OUTLINE = [(40.1, -59.6), (35.6, -59.7), (32.2, -59.8), (32.2, -59.7), (32.2, -55.6), (32.4, -12.6), (22.0, -12.7), (22.0, -4.8), (16.3, -4.7), (16.3, -6.0), (14.6, -6.0), (14.6, -4.7), (12.6, -4.6), (12.7, 0.8), (7.6, 0.8), (0.2, 0.9), (-7.4, 0.9), (-12.4, 0.9), (-12.4, -4.4), (-21.9, -4.6), (-22.0, -12.5), (-31.9, -12.7), (-32.0, -59.9), (-36.1, -60.0), (-40.1, -60.0), (-40.4, -116.0), (-40.0, -116.0), (-40.0, -125.3), (-134.9, -125.2), (-135.0, -77.5), (-134.9, 0.6), (-126.4, 0.5), (-126.4, 0.2), (-100.5, 0.1), (-100.4, 8.2), (-100.5, 8.2), (-100.5, 9.0), (-99.7, 9.1), (-99.7, 8.9), (-96.6, 8.9), (-96.4, 53.0), (-97.3, 53.0), (-97.4, 53.9), (-97.1, 53.8), (-97.1, 66.2), (-97.3, 66.1), (-97.3, 67.0), (-96.4, 67.1), (-96.4, 110.9), (-100.4, 110.8), (-100.4, 124.3), (-100.5, 129.0), (-83.3, 129.1), (-83.3, 128.6), (-83.3, 124.4), (-16.8, 124.3), (-15.1, 124.6), (-14.1, 124.9), (-12.8, 125.8), (-11.8, 126.8), (-11.0, 128.1), (-10.1, 128.1), (-10.0, 129.3), (-9.6, 129.4), (-9.6, 130.2), (-0.2, 130.2), (9.3, 130.1), (9.4, 129.4), (9.7, 129.4), (9.8, 128.1), (10.9, 128.1), (11.8, 126.8), (12.9, 125.7), (14.4, 124.9), (15.7, 124.5), (16.5, 124.5), (29.4, 124.4), (83.6, 124.6), (83.8, 128.0), (83.8, 128.9), (100.9, 129.1), (100.9, 124.9), (101.1, 111.1), (97.0, 111.1), (97.1, 67.0), (97.8, 67.0), (97.9, 65.9), (97.7, 65.9), (97.6, 53.7), (97.7, 53.7), (97.7, 52.9), (96.8, 52.9), (96.7, 8.6), (100.8, 8.6), (100.7, -0.5), (126.7, -0.6), (138.7, -5.3), (138.8, -11.1), (138.6, -11.2), (138.3, -57.2), (138.8, -57.2), (138.8, -68.5), (138.3, -68.6), (138.1, -114.2), (138.6, -114.3), (138.7, -125.9), (128.8, -126.0), (126.3, -125.9), (126.2, -125.6), (40.2, -125.4)]
COURTS = [[(83.8, 53.4), (65.8, 53.5), (45.3, 53.5), (45.4, 8.3), (83.7, 8.2)], [(84.0, 111.4), (45.2, 111.5), (45.2, 66.5), (83.9, 66.4)], [(32.1, 106.7), (27.3, 106.7), (27.1, 111.5), (8.3, 111.5), (7.3, 111.4), (7.3, 110.6), (-6.9, 110.5), (-7.8, 110.5), (-7.9, 111.4), (-27.7, 111.3), (-27.7, 106.6), (-32.5, 106.4), (-32.3, 67.4), (-31.3, 67.3), (-31.2, 52.5), (-32.4, 52.5), (-32.3, 13.3), (-27.2, 13.2), (-27.2, 8.3), (-7.6, 8.3), (-7.6, 9.0), (0.0, 9.0), (7.7, 9.0), (7.6, 8.3), (27.4, 8.3), (27.5, 13.1), (32.3, 13.1), (32.1, 52.2), (31.3, 52.2), (31.3, 67.3), (32.2, 67.3)], [(-45.7, 111.3), (-63.3, 111.2), (-65.9, 111.2), (-83.5, 111.2), (-83.5, 66.5), (-66.0, 66.3), (-45.6, 66.5)], [(-45.6, 53.4), (-63.4, 53.3), (-83.6, 53.4), (-83.6, 8.7), (-63.7, 8.5), (-45.6, 8.6)], [(127.1, -71.4), (98.6, -71.2), (98.7, -114.5), (127.0, -114.3)], [(87.5, -71.2), (50.2, -71.0), (50.3, -114.4), (87.6, -114.5)], [(98.9, -9.4), (98.6, -59.3), (127.3, -59.4), (127.6, -9.1), (100.8, -9.1), (100.8, -9.3)], [(88.0, -9.4), (83.8, -9.4), (83.8, -4.8), (45.5, -4.8), (45.4, -43.0), (49.9, -42.9), (49.9, -59.3), (87.6, -59.3)], [(-53.4, -42.8), (-45.3, -42.8), (-45.4, -4.6), (-63.5, -4.5), (-65.8, -4.5), (-83.3, -4.5), (-83.4, -8.6), (-82.5, -8.6), (-82.5, -42.8)], [(-91.8, -9.1), (-100.5, -9.1), (-125.9, -8.9), (-125.9, -42.8), (-114.2, -42.9), (-114.1, -35.1), (-102.2, -35.2), (-102.2, -42.9), (-92.0, -42.9)], [(-96.1, -89.0), (-94.4, -90.2), (-94.3, -116.3), (-125.9, -116.2), (-126.0, -89.0)], [(-94.7, -52.0), (-125.7, -51.9), (-125.7, -63.4), (-122.7, -63.5), (-122.8, -68.4), (-125.8, -68.4), (-125.8, -79.6), (-96.2, -79.7), (-94.5, -77.7), (-94.7, -55.1)], [(-53.3, -55.4), (-72.1, -55.2), (-72.2, -62.8), (-78.2, -62.8), (-78.2, -55.1), (-85.5, -55.1), (-85.4, -78.0), (-83.8, -79.7), (-53.2, -79.8), (-53.2, -72.5), (-61.4, -72.4), (-61.5, -66.7), (-53.2, -66.6), (-53.3, -60.2)], [(-53.2, -89.0), (-83.8, -89.0), (-85.3, -90.1), (-85.1, -115.9), (-53.2, -115.9)]]
MOAT = [[(-99.9, 145.3), (-104.3, 145.3), (-104.5, 143.4), (-107.6, 142.7), (-110.3, 140.9), (-112.7, 138.7), (-114.6, 135.5), (-115.4, 132.6), (-115.7, 129.4), (-117.5, 129.2), (-117.6, 123.7), (-126.5, 123.7), (-126.8, 138.2), (-123.9, 138.3), (-121.7, 142.5), (-119.3, 145.3), (-116.7, 147.6), (-113.6, 149.7), (-113.6, 154.6), (-108.7, 154.5), (-109.0, 230.7), (-109.1, 245.2), (-50.7, 254.8), (-50.7, 262.6), (-7.1, 262.8), (-7.0, 261.1), (-6.0, 260.6), (-4.9, 259.6), (-4.0, 258.0), (-3.8, 256.2), (-2.7, 256.1), (-2.6, 252.9), (-4.5, 252.9), (-7.2, 252.9), (-7.2, 253.0), (-7.2, 253.7), (-8.2, 253.7), (-8.2, 253.5), (-11.2, 253.6), (-11.2, 253.7), (-12.0, 253.8), (-12.1, 252.5), (-41.2, 252.5), (-41.4, 247.1), (-99.7, 237.4)], [(100.2, 237.3), (100.3, 145.6), (104.6, 145.5), (104.7, 143.4), (107.2, 142.9), (109.8, 141.9), (112.3, 140.1), (114.4, 137.5), (115.8, 134.9), (116.3, 132.0), (116.3, 129.3), (118.3, 129.3), (118.3, 123.8), (120.5, 123.9), (127.2, 123.9), (127.0, 129.0), (127.0, 138.5), (123.8, 138.7), (123.3, 140.7), (121.8, 143.0), (119.5, 145.8), (117.1, 148.0), (113.8, 150.0), (113.8, 155.0), (109.4, 155.0), (109.5, 221.2), (109.4, 244.8), (49.9, 254.8), (49.9, 262.8), (7.5, 262.7), (6.3, 262.7), (6.3, 261.1), (5.0, 260.3), (3.8, 259.2), (3.1, 257.5), (2.9, 256.1), (1.9, 256.2), (1.9, 252.9), (3.4, 252.8), (6.6, 252.8), (6.7, 253.7), (7.6, 253.7), (7.6, 253.5), (10.6, 253.5), (10.6, 253.7), (11.5, 253.7), (11.5, 252.4), (40.3, 252.3), (40.4, 247.0)]]
WALL_IN = [[(-117.6, 123.7), (-117.5, 129.2), (-115.7, 129.4), (-115.4, 132.6), (-114.6, 135.5), (-112.7, 138.7), (-110.3, 140.9), (-107.6, 142.7), (-104.5, 143.4), (-104.3, 145.3), (-99.9, 145.3), (-99.7, 237.4), (-41.4, 247.1), (-41.2, 252.5), (-12.1, 252.5)], [(120.5, 123.9), (118.3, 123.8), (118.3, 129.3), (116.3, 129.3), (116.3, 132.0), (115.8, 134.9), (114.4, 137.5), (112.3, 140.1), (109.8, 141.9), (107.2, 142.9), (104.7, 143.4), (104.6, 145.5), (100.3, 145.6), (100.2, 237.3), (40.4, 247.0), (40.3, 252.3), (11.5, 252.4)]]
WALL_OUT = [[(-126.5, 123.7), (-126.8, 138.2), (-123.9, 138.3), (-121.7, 142.5), (-119.3, 145.3), (-116.7, 147.6), (-113.6, 149.7), (-113.6, 154.6), (-108.7, 154.5), (-109.0, 230.7), (-109.1, 245.2), (-50.7, 254.8), (-50.7, 262.6), (-7.1, 262.8), (-7.0, 261.1), (-6.0, 260.6), (-4.9, 259.6), (-4.0, 258.0), (-3.8, 256.2), (-2.7, 256.1), (-2.6, 252.9)], [(1.9, 252.9), (1.9, 256.2), (2.9, 256.1), (3.1, 257.5), (3.8, 259.2), (5.0, 260.3), (6.3, 261.1), (6.3, 262.7), (7.5, 262.7), (49.9, 262.8), (49.9, 254.8), (109.4, 244.8), (109.5, 221.2), (109.4, 155.0), (113.8, 155.0), (113.8, 150.0), (117.1, 148.0), (119.5, 145.8), (121.8, 143.0), (123.3, 140.7), (123.8, 138.7), (127.0, 138.5), (127.0, 129.0)]]
LAWNS = [[(-53.5, 140.3), (-52.8, 138.9), (-24.6, 138.8), (-23.9, 141.5), (-22.4, 144.8), (-20.9, 147.5), (-18.8, 150.2), (-16.6, 152.4), (-14.5, 154.0), (-12.3, 155.3), (-10.2, 156.3), (-8.3, 157.0), (-8.6, 219.2), (-8.9, 219.3)], [(64.5, 138.7), (88.8, 138.7), (88.9, 148.3), (20.9, 222.2), (20.4, 222.7), (19.9, 223.0), (19.5, 223.1), (19.2, 223.1), (18.8, 223.1), (18.4, 222.9), (18.1, 222.6), (18.1, 222.4), (18.2, 222.1)], [(8.0, 157.2), (11.3, 155.7), (13.6, 154.4), (16.0, 152.7), (18.0, 150.9), (19.9, 148.7), (21.4, 146.5), (22.8, 143.9), (23.9, 141.4), (24.6, 139.1), (52.8, 139.0), (53.7, 140.1), (8.1, 219.4), (7.8, 219.3)], [(-89.5, 159.5), (-88.4, 158.4), (-24.8, 228.1), (-27.9, 231.8), (-30.4, 235.5), (-89.9, 225.9)], [(89.2, 226.0), (29.5, 235.7), (26.9, 231.8), (23.8, 228.2), (87.4, 159.1), (88.7, 159.6)], [(-89.3, 147.8), (-89.2, 138.4), (-65.8, 138.3), (-18.1, 223.0), (-19.9, 224.2)]]
DOME_BASE = [(-21.3, -127.1), (-25.0, -127.1), (-25.0, -111.8), (-26.6, -111.8), (-26.6, -110.0), (-27.6, -110.0), (-27.6, -105.5), (-26.9, -105.5), (-27.0, -98.4), (-27.6, -98.4), (-27.6, -93.9), (-26.6, -93.9), (-26.6, -92.1), (-25.0, -92.1), (-25.0, -76.9), (-13.2, -76.8), (-11.9, -76.8), (-12.3, -74.4), (-11.5, -71.4), (-9.8, -69.0), (-8.8, -68.2), (-5.9, -66.6), (-5.2, -66.3), (-3.3, -65.6), (-0.7, -65.3), (1.2, -65.3), (3.9, -65.7), (6.1, -66.5), (6.7, -66.8), (8.8, -68.0), (9.8, -68.7), (10.9, -69.7), (11.8, -71.8), (12.2, -74.2), (11.9, -76.9), (13.4, -76.9), (25.2, -76.9), (25.2, -92.1), (26.8, -92.1), (26.8, -93.9), (27.6, -93.9), (27.6, -98.4), (26.9, -98.4), (27.0, -105.7), (27.7, -105.7), (27.7, -110.2), (26.8, -110.2), (26.8, -111.8), (25.3, -111.8), (25.3, -127.1), (21.4, -127.1), (13.3, -127.1), (13.3, -129.2), (13.3, -130.0), (11.2, -130.0), (9.0, -130.0), (2.7, -130.0), (-2.6, -130.0), (-8.8, -130.0), (-11.4, -130.0), (-13.5, -130.0), (-13.5, -129.3), (-13.5, -127.1)]
PORTICO = [(21.4, -127.1), (21.4, -129.3), (13.3, -129.2), (13.3, -130.0), (13.3, -132.2), (11.2, -132.2), (9.0, -132.2), (7.4, -132.2), (7.4, -134.0), (-7.3, -134.0), (-7.3, -132.2), (-8.8, -132.2), (-11.5, -132.2), (-13.5, -132.2), (-13.5, -130.0), (-13.5, -129.3), (-21.3, -129.3), (-21.3, -127.1), (-13.5, -127.1), (13.3, -127.1)]
LODGES = [[(-7.2, 253.7), (-8.2, 253.7), (-8.2, 253.5), (-11.2, 253.6), (-11.2, 253.7), (-12.0, 253.8), (-12.1, 252.5), (-12.2, 249.7), (-12.2, 248.9), (-11.2, 248.9), (-11.2, 249.1), (-8.2, 249.0), (-8.2, 248.9), (-7.3, 248.9), (-7.3, 249.7), (-7.4, 249.7), (-7.3, 252.9), (-7.2, 252.9), (-7.2, 253.0)], [(6.6, 248.9), (7.6, 248.9), (7.6, 249.1), (10.6, 249.1), (10.6, 248.9), (11.4, 248.9), (11.5, 252.4), (11.5, 253.7), (10.6, 253.7), (10.6, 253.5), (7.6, 253.5), (7.6, 253.7), (6.7, 253.7), (6.6, 252.8), (6.8, 252.8), (6.8, 249.7), (6.6, 249.7)]]
YEWS = [(-110.3, 225.0, 15.0), (-110.1, 161.7, 15.0), (-109.9, 208.7, 15.0), (-109.7, 186.6, 6.0), (-109.6, 191.2, 5.0), (-109.6, 195.8, 6.0), (-109.5, 226.5, 10.0), (-88.2, 169.5, 2.0), (-88.1, 160.9, 5.0), (-88.1, 194.5, 5.0), (-88.1, 199.2, 2.0), (-88.1, 209.5, 2.0), (-88.1, 214.6, 5.0), (-88.1, 219.3, 2.0), (-88.0, 174.8, 5.0), (-88.0, 189.3, 2.0), (-88.0, 204.5, 5.0), (-88.0, 224.3, 5.0), (-87.9, 184.3, 5.0), (-87.8, 179.5, 2.0), (-87.7, 165.4, 5.0), (-87.2, 147.5, 5.0), (-87.0, 140.4, 5.0), (-85.3, 164.0, 5.0), (-84.0, 151.2, 2.0), (-83.0, 166.8, 2.0), (-82.4, 140.2, 2.0), (-81.8, 225.7, 2.0), (-80.1, 155.6, 5.0), (-79.1, 170.9, 5.0), (-76.8, 159.0, 2.0), (-76.7, 226.4, 5.0), (-76.5, 140.6, 5.0), (-75.5, 175.3, 2.0), (-73.0, 163.4, 5.0), (-71.6, 179.1, 5.0), (-71.0, 140.4, 2.0), (-70.8, 227.4, 2.0), (-69.5, 167.2, 2.0), (-68.0, 183.3, 2.0), (-66.0, 140.5, 5.0), (-65.5, 171.8, 5.0), (-64.9, 228.5, 5.0), (-64.1, 187.4, 2.0), (-63.3, 145.2, 2.0), (-62.3, 175.1, 2.0), (-60.6, 150.1, 5.0), (-60.4, 191.1, 2.0), (-59.0, 229.5, 2.0), (-58.5, 179.4, 5.0), (-57.6, 155.4, 2.0), (-56.4, 195.7, 5.0), (-55.2, 159.8, 5.0), (-54.9, 183.4, 2.0), (-53.3, 230.3, 5.0), (-52.8, 199.3, 2.0), (-52.1, 165.6, 2.0), (-51.6, 140.1, 5.0), (-51.0, 187.6, 5.0), (-49.5, 169.8, 5.0), (-49.4, 144.3, 2.0), (-49.0, 203.6, 5.0), (-47.9, 231.0, 2.0), (-47.5, 140.4, 2.0), (-47.3, 192.1, 2.0), (-47.0, 148.7, 5.0), (-46.7, 174.9, 2.0), (-45.4, 207.7, 2.0), (-45.0, 152.6, 2.0), (-44.1, 179.9, 5.0), (-44.0, 195.3, 5.0), (-42.8, 140.3, 5.0), (-42.6, 157.2, 5.0), (-41.9, 231.9, 5.0), (-41.6, 211.9, 5.0), (-41.2, 184.6, 2.0), (-40.1, 199.3, 2.0), (-39.9, 161.2, 2.0), (-38.4, 189.7, 5.0), (-38.3, 140.2, 2.0), (-37.9, 165.2, 5.0), (-37.8, 215.5, 2.0), (-36.4, 203.2, 5.0), (-36.3, 233.0, 2.0), (-35.9, 195.1, 2.0), (-35.4, 169.6, 2.0), (-34.3, 140.2, 5.0), (-34.2, 219.8, 5.0), (-33.4, 173.3, 5.0), (-33.2, 199.5, 5.0), (-33.0, 207.3, 2.0), (-31.1, 177.2, 2.0), (-30.6, 233.6, 5.0), (-30.3, 223.7, 2.0), (-30.0, 204.4, 2.0), (-29.6, 140.2, 2.0), (-29.1, 211.5, 5.0), (-28.8, 181.8, 5.0), (-27.3, 209.3, 5.0), (-26.6, 185.3, 2.0), (-26.4, 227.9, 5.0), (-25.4, 139.9, 5.0), (-25.4, 215.4, 2.0), (-24.3, 189.5, 5.0), (-24.2, 214.4, 2.0), (-24.0, 144.3, 2.0), (-22.0, 147.8, 5.0), (-21.8, 194.2, 2.0), (-21.5, 219.8, 5.0), (-19.7, 150.8, 2.0), (-19.2, 198.6, 5.0), (-17.0, 202.8, 2.0), (-16.6, 153.9, 5.0), (-14.8, 206.8, 5.0), (-13.4, 155.7, 2.0), (-12.5, 210.7, 2.0), (-9.8, 186.6, 2.0), (-9.8, 204.2, 5.0), (-9.8, 209.4, 2.0), (-9.7, 174.9, 2.0), (-9.6, 158.0, 5.0), (-9.6, 163.7, 2.0), (-9.6, 181.2, 5.0), (-9.6, 192.4, 5.0), (-9.6, 215.3, 5.0), (-9.5, 197.9, 2.0), (-9.3, 169.2, 5.0), (8.9, 198.4, 2.0), (8.9, 204.0, 5.0), (8.9, 215.3, 5.0), (9.0, 192.4, 5.0), (9.1, 169.7, 5.0), (9.1, 175.3, 2.0), (9.1, 181.1, 5.0), (9.1, 186.6, 2.0), (9.1, 209.7, 2.0), (9.2, 163.8, 2.0), (9.3, 158.2, 5.0), (11.3, 211.1, 2.0), (13.9, 206.8, 5.0), (16.0, 202.9, 2.0), (16.4, 154.1, 5.0), (18.6, 198.5, 5.0), (19.4, 151.5, 2.0), (21.0, 194.4, 2.0), (21.3, 220.2, 5.0), (22.1, 147.9, 5.0), (23.3, 190.2, 5.0), (24.1, 214.7, 2.0), (24.3, 144.6, 2.0), (24.9, 216.1, 2.0), (25.7, 186.0, 2.0), (25.8, 140.5, 5.0), (26.7, 228.3, 5.0), (27.1, 209.7, 5.0), (28.1, 181.8, 5.0), (29.0, 212.2, 5.0), (29.9, 204.0, 2.0), (30.0, 223.7, 2.0), (30.2, 140.0, 2.0), (30.5, 234.2, 5.0), (32.3, 207.9, 2.0), (33.0, 173.5, 5.0), (33.0, 199.8, 5.0), (33.9, 219.8, 5.0), (34.7, 140.2, 5.0), (35.2, 169.4, 2.0), (35.4, 194.6, 2.0), (35.8, 233.2, 2.0), (36.4, 204.1, 5.0), (37.5, 216.1, 2.0), (37.6, 165.2, 5.0), (38.5, 189.7, 5.0), (39.2, 140.2, 2.0), (39.6, 199.9, 2.0), (39.9, 161.2, 2.0), (41.1, 184.4, 2.0), (41.4, 212.0, 5.0), (41.7, 232.2, 5.0), (42.5, 156.8, 5.0), (43.4, 196.0, 5.0), (43.6, 140.3, 5.0), (44.0, 179.8, 5.0), (44.6, 152.8, 2.0), (45.4, 207.7, 2.0), (46.7, 174.9, 2.0), (47.0, 192.0, 2.0), (47.2, 148.5, 5.0), (47.5, 231.3, 2.0), (47.6, 140.3, 2.0), (48.7, 204.1, 5.0), (49.4, 169.9, 5.0), (49.5, 144.8, 2.0), (50.8, 188.0, 5.0), (51.9, 140.4, 5.0), (52.1, 164.6, 2.0), (52.5, 199.8, 2.0), (52.9, 230.3, 5.0), (54.5, 183.7, 2.0), (54.8, 159.7, 5.0), (56.3, 195.8, 5.0), (57.4, 154.8, 2.0), (58.3, 180.0, 5.0), (58.6, 229.1, 2.0), (60.0, 191.7, 2.0), (60.2, 150.1, 5.0), (61.7, 175.6, 2.0), (63.0, 145.2, 2.0), (63.7, 187.7, 5.0), (64.5, 228.3, 5.0), (65.5, 172.0, 5.0), (66.0, 140.6, 5.0), (67.4, 183.8, 2.0), (70.3, 227.4, 2.0), (71.1, 179.4, 5.0), (71.2, 140.5, 2.0), (72.8, 164.1, 5.0), (74.8, 175.6, 2.0), (76.1, 226.3, 5.0), (76.5, 160.0, 2.0), (77.2, 140.3, 5.0), (78.3, 172.0, 5.0), (80.3, 155.9, 5.0), (81.7, 225.5, 2.0), (82.1, 167.7, 2.0), (82.3, 140.4, 2.0), (83.9, 152.1, 2.0), (85.4, 164.3, 5.0), (87.4, 147.9, 5.0), (87.5, 140.3, 5.0), (88.0, 166.0, 5.0), (88.1, 160.8, 5.0), (88.1, 170.6, 2.0), (88.1, 175.8, 5.0), (88.1, 190.1, 2.0), (88.1, 215.0, 5.0), (88.2, 180.1, 2.0), (88.2, 200.1, 2.0), (88.2, 209.5, 2.0), (88.2, 219.6, 2.0), (88.3, 185.1, 5.0), (88.3, 204.9, 5.0), (88.4, 194.7, 5.0), (88.5, 224.4, 5.0), (110.0, 178.1, 20.0), (110.2, 163.3, 3.0), (110.2, 173.0, 5.0), (110.4, 188.2, 10.0), (111.4, 217.2, 15.0)]
CANNONS = [(-97.2, 235.1), (-90.9, 236.2), (-82.8, 237.6), (-74.4, 239.1), (-66.0, 240.6), (-57.8, 242.0), (-49.4, 243.5), (-33.1, 250.1), (-24.8, 250.0), (24.8, 249.8), (32.9, 249.7), (49.0, 243.7), (57.5, 242.2), (65.7, 240.8), (73.9, 239.4), (82.8, 237.9), (91.1, 236.4), (97.5, 235.3)]

# ── Colours and levels ───────────────────────────────────────────────────────────────────────────────────────
STONE = np.array((0.80, 0.755, 0.655))     # Paris limestone
STONE_L = (0.86, 0.83, 0.74)
STONE_D = (0.66, 0.62, 0.54)
SLATE = (0.27, 0.29, 0.33)
SLATE_D = (0.22, 0.235, 0.27)
LEAD = (0.42, 0.43, 0.45)
GOLD = (0.88, 0.70, 0.30)
GOLD_D = (0.62, 0.48, 0.20)
WIN = (0.15, 0.16, 0.18)
BRICK = (0.55, 0.40, 0.33)
PAVE = (0.66, 0.635, 0.58)                 # cobbles of the Cour d'honneur
GRAVEL = (0.80, 0.76, 0.65)
GRASS = (0.37, 0.50, 0.24)
GRASS_D = (0.31, 0.43, 0.21)
YEW = (0.12, 0.25, 0.12)
BRONZE = (0.30, 0.30, 0.24)
IRON = (0.10, 0.10, 0.11)
FOUND = -4.5        # foundations: below the moat floor (ground_low)
H = 17.0            # cornice of the ranges
BRISIS = 6.5        # steep lower slope of the slate roofs
BR_IN = BRISIS / math.tan(math.radians(68))
TERR = math.tan(math.radians(22))
MOAT_Y = -4.0
OUT_FOUND = -9.5    # foot of the outer walls of the moat
DX, DZ = 0.1, -102.0    # centre of the Dôme


def stone(k=1.0):
    return tuple(np.clip(STONE * k * (1 + rng.normal(0, 0.012)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ccw(P):
    P = [tuple(p) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def inside(x, z, P):
    ins = False
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def orient_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nn = np.cross(b - a, c - a)
    flip = nn[:, 1] < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def orient_out(m, cx, cz):
    """Faces pointing away from a vertical axis at (cx, cz)."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nn = np.cross(b - a, c - a)
    mid = (a + b + c) / 3
    flip = (nn[:, 0] * (mid[:, 0] - cx) + nn[:, 2] * (mid[:, 2] - cz)) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def quads(faces, c):
    V, F = [], []
    for q in faces:
        o = len(V); V += list(q)
        F += [(o, o + 1, o + 2)] + ([(o, o + 2, o + 3)] if len(q) == 4 else [])
    return Mesh(V, F, c)


def prism_xy(poly, z0, z1, c):
    """A prism from an outline in the (x, y) plane, between z0 and z1."""
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    ring = [tuple(p) for p in pts]
    side = []
    for i in range(n):
        (xa, ya), (xb, yb) = ring[i], ring[(i + 1) % n]
        side.append(Mesh([(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)], [(0, 1, 2), (0, 2, 3)], c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris, c)
    return merge(side + [cap0, cap1])


def seg_wall(a, b, y0, y1, th, c):
    """A straight wall th thick from point a to point b (x, z)."""
    (xa, za), (xb, zb) = a, b
    L = math.hypot(xb - xa, zb - za)
    if L < 0.05:
        return None
    m = box(L + th * 0.5, y1 - y0, th, c)
    ang = math.atan2(zb - za, xb - xa)
    m.R(0, -ang, 0)
    return m.T((xa + xb) / 2, y0, (za + zb) / 2)


def poly_wall(pts, y0, y1, th, c):
    return [seg_wall(pts[i], pts[i + 1], y0, y1, th, c) for i in range(len(pts) - 1)]


# ── Faces of a rectangular range: (u along the wall, y up, out of the wall) -> model x, y, z ───────────────────
class Face:
    def __init__(self, rect, side):
        x0, x1, z0, z1 = rect
        self.side = side
        if side == "+z":
            self.u0, self.u1, self.w = x0, x1, z1
        elif side == "-z":
            self.u0, self.u1, self.w = x0, x1, z0
        elif side == "+x":
            self.u0, self.u1, self.w = z0, z1, x1
        else:
            self.u0, self.u1, self.w = z0, z1, x0
        self.sg = 1.0 if side[0] == "+" else -1.0
        self.nrm = np.array({"+z": (0, 0, 1), "-z": (0, 0, -1), "+x": (1, 0, 0), "-x": (-1, 0, 0)}[side], float)

    def P(self, u, y, o):
        if self.side[1] == "z":
            return (u, y, self.w + self.sg * o)
        return (self.w + self.sg * o, y, u)

    def xz(self, u, o):
        p = self.P(u, 0, o)
        return p[0], p[2]

    def poly(self, pts, c, o=0.06):
        """A flat convex polygon [(u, y)] on the face, o metres in front of it, facing out."""
        V = [self.P(u, y, o) for u, y in pts]
        F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
        m = Mesh(V, F, c)
        a, b, cc = m.v[m.f[0, 0]], m.v[m.f[0, 1]], m.v[m.f[0, 2]]
        if np.dot(np.cross(b - a, cc - a), self.nrm) < 0:
            m.f = m.f[:, ::-1]
        return m

    def slab(self, u0, u1, y0, y1, o0, o1, c):
        a = self.P(u0, y0, o0); b = self.P(u1, y1, o1)
        return B(min(a[0], b[0]), max(a[0], b[0]), y0, y1, min(a[2], b[2]), max(a[2], b[2]), c)


def arch_pts(u, y0, y1, half, seg=6):
    ys = y1 - half
    return [(u - half, y0), (u + half, y0), (u + half, ys)] + \
        [(u + half * math.cos(t), ys + half * math.sin(t)) for t in np.linspace(0, math.pi, seg + 1)[1:-1]] + [(u - half, ys)]


def rect_pts(u, y0, y1, half):
    return [(u - half, y0), (u + half, y0), (u + half, y1), (u - half, y1)]


# ── The ranges: rectangles (x0, x1, z0, z1). A range that joins another one runs to the middle of it and ends
# there in a gable hidden under the other roof; free ends are hipped. ────────────────────────────────────────
RANGES = {
    # north block
    "north": (-83.5, 83.8, 111.4, 124.4),
    "east1": (-96.5, -83.6, 1.95, 117.9), "west1": (83.9, 96.8, 1.95, 117.9),
    "east2": (-45.6, -32.4, 1.95, 117.9), "west2": (32.2, 45.3, 1.95, 117.9),
    "mid_e": (-90.05, -39.0, 53.4, 66.4), "mid_w": (38.75, 90.35, 53.4, 66.4),
    "south": (-100.5, 100.8, -4.5, 8.4),
    # south-east block (x < 0)
    "se_out": (-135.0, -126.0, -125.2, 0.5), "se_n": (-130.5, -87.6, -8.9, 0.5),
    "se_b": (-91.8, -83.4, -47.4, 1.95), "se_a": (-94.5, -85.3, -120.6, -47.4),
    "se_ew1a": (-130.5, -89.9, -51.9, -42.8), "se_ew1b": (-89.9, -46.7, -55.1, -42.8),
    "se_c": (-53.2, -40.2, -120.6, -48.95), "se_d": (-45.3, -32.0, -60.0, 1.95),
    "se_ew2": (-130.5, -46.7, -89.0, -79.75), "se_s": (-130.5, -40.2, -125.2, -116.0),
    # south-west block (x > 0)
    "sw_out": (127.6, 138.8, -125.9, -0.6), "sw_n": (93.3, 133.2, -9.3, -0.6),
    "sw_b": (88.0, 98.6, -120.2, 1.95), "sw_s": (40.2, 133.2, -125.9, -114.5),
    "sw_ew": (40.2, 133.2, -71.0, -59.4), "sw_f": (40.2, 50.2, -120.2, -65.2),
    "sw_e": (32.2, 45.4, -59.7, 1.95),
}
PAVILIONS = {"pav_ne": (-100.5, -83.3, 110.9, 129.0), "pav_nw": (83.7, 100.9, 111.1, 129.0)}
FRONTIS = (-16.8, 16.5, 124.3, 130.2)                 # the arched centre of the north front
NAVE = (-7.4, 7.8, -65.3, 0.9)
AISLES = [(7.1, 13.7, -61.4, 0.8), (-13.5, -6.6, -62.4, 0.9)]
COUR = None   # the Cour d'honneur polygon (set below)


def in_rect(x, z, r, e=0.02):
    return r[0] + e < x < r[1] - e and r[2] + e < z < r[3] - e


def covered(x, z, me=None):
    """Is the point inside another range, a pavilion, the church or the Dôme?"""
    for k, r in list(RANGES.items()) + list(PAVILIONS.items()):
        if k != me and in_rect(x, z, r):
            return True
    if in_rect(x, z, FRONTIS) and me != "frontis":
        return True
    if in_rect(x, z, (-16.8, 16.7, -69.5, 0.9)) or inside(x, z, DOME_BASE):
        return True
    return False


def mansard(r, y0, gables, brisis=BRISIS, br_in=BR_IN, terr=TERR, c1=SLATE, c2=SLATE_D):
    """A slate roof over a rectangle: a steep brisis, then a low terrasson to a ridge (or flat top).
    gables: set of sides ('+x', '-x', '+z', '-z') that end in a vertical gable instead of a slope."""
    x0, x1, z0, z1 = r
    ins = {s: (0.0 if s in gables else br_in) for s in ("-x", "+x", "-z", "+z")}
    l1 = (x0 + ins["-x"], x1 - ins["+x"], z0 + ins["-z"], z1 - ins["+z"])
    y1 = y0 + brisis
    # terrasson: inset the sloped sides by s until the narrow way closes
    hx = (l1[1] - l1[0]) / 2; hz = (l1[3] - l1[2]) / 2
    cand = []
    if "-x" not in gables and "+x" not in gables:
        cand.append(hx)
    if "-z" not in gables and "+z" not in gables:
        cand.append(hz)
    s = min(cand) if cand else 0.0
    s = max(0.0, s)
    l2 = [l1[0] + (0 if "-x" in gables else s), l1[1] - (0 if "+x" in gables else s),
          l1[2] + (0 if "-z" in gables else s), l1[3] - (0 if "+z" in gables else s)]
    if l2[0] > l2[1]:
        l2[0] = l2[1] = (l2[0] + l2[1]) / 2
    if l2[2] > l2[3]:
        l2[2] = l2[3] = (l2[2] + l2[3]) / 2
    y2 = y1 + s * terr

    def corners(l, y):
        return [(l[0], y, l[2]), (l[1], y, l[2]), (l[1], y, l[3]), (l[0], y, l[3])]
    A, Bc, C = corners((x0, x1, z0, z1), y0), corners(l1, y1), corners(l2, y2)
    f1, f2 = [], []
    for i in range(4):
        j = (i + 1) % 4
        f1.append((A[i], A[j], Bc[j], Bc[i]))
        f2.append((Bc[i], Bc[j], C[j], C[i]))
    top = [tuple(C)] if (l2[1] - l2[0]) > 0.01 and (l2[3] - l2[2]) > 0.01 else []
    m1 = quads(f1, c1); m2 = quads(f2 + top, c2)
    out = merge([m1, m2])
    return orient_up(out), y2, l2


def gables_of(name, r):
    """The ends of a range that run into another range (tested against the ranges and pavilions only)."""
    g = set()
    x0, x1, z0, z1 = r
    mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
    others = [rr for k, rr in list(RANGES.items()) + list(PAVILIONS.items()) if k != name]
    ends = (("-x", (x0 - 0.3, mz)), ("+x", (x1 + 0.3, mz))) if (x1 - x0) >= (z1 - z0) else         (("-z", (mx, z0 - 0.3)), ("+z", (mx, z1 + 0.3)))
    for side, (px, pz) in ends:                          # only the short ends of a range can be gables
        if any(in_rect(px, pz, rr) for rr in others):
            g.add(side)
    return g


# ── Windows, arcades and dormers ─────────────────────────────────────────────────────────────────────────────
def bays(u0, u1, step, margin=1.8):
    L = u1 - u0 - 2 * margin
    n = max(0, int(L // step) + 1)
    if n <= 0:
        return []
    s0 = u0 + margin + (L - (n - 1) * step) / 2
    return [s0 + k * step for k in range(n)]


def face_kind(f, u):
    x, z = f.xz(u, 1.0)
    if COUR is not None and inside(x, z, COUR):
        return "cour"
    return "out"


def facade(name, r, f, dormers=True, step=3.6):
    out = []
    for u in bays(f.u0, f.u1, step):
        x, z = f.xz(u, 0.8)
        if covered(x, z, name):
            continue
        kind = face_kind(f, u)
        if kind == "cour":
            continue
        out.append(f.poly(arch_pts(u, 1.2, 4.7, 0.8), WIN))
        for y0, y1 in ((6.0, 8.7), (9.9, 12.3), (13.3, 15.3)):
            out.append(f.poly(rect_pts(u, y0, y1, 0.72), WIN))
        if dormers and int(round((u - f.u0) / step)) % 2 == 0:
            out += dormer(f, u)
    return out


def cour_facade(name, f, step=4.15):
    """The Cour d'honneur: two storeys of round-arched arcades, a balustrade between them, dormers above."""
    out = []
    for u in bays(f.u0, f.u1, step, margin=1.5):
        x, z = f.xz(u, 0.8)
        if covered(x, z, name) or face_kind(f, u) != "cour":
            continue
        out.append(f.poly(arch_pts(u, 0.0, 6.6, 1.45, 7), WIN, 0.05))
        out.append(f.poly(arch_pts(u, 8.0, 14.0, 1.35, 7), WIN, 0.05))
        out.append(f.slab(u - 1.4, u + 1.4, 7.9, 8.8, 0.0, 0.35, STONE_L))       # balustrade
        out += dormer(f, u, trophy=True)
    # the string course and the cornice of the gallery storey
    return out


def dormer(f, u, trophy=False):
    o = -(0.5 / math.tan(math.radians(68)))        # front of the dormer: on the brisis 0.5 m above the eave
    y0, y1 = H + 0.4, H + 3.1
    c = STONE_L if trophy else LEAD
    out = [f.slab(u - 0.85, u + 0.85, y0, y1, o - 2.4, o, c),
           f.poly(arch_pts(u, y0 + 0.4, y1 - 0.3, 0.5, 4), WIN, o + 0.05)]
    # its little roof (a gable along the dormer) or the stone trophy
    if trophy:
        p = f.P(u, y1 + 0.6, o - 0.6)
        out.append(sphere(0.75, STONE_L, 8, 5).S(1.0, 1.1, 1.0).T(p[0], p[1] - 0.3, p[2]))
    else:
        a, b = f.P(u - 0.95, y1, o + 0.05), f.P(u + 0.95, y1, o + 0.05)
        t = f.P(u, y1 + 0.8, o + 0.05)
        a2, b2, t2 = f.P(u - 0.95, y1, o - 2.4), f.P(u + 0.95, y1, o - 2.4), f.P(u, y1 + 0.8, o - 2.4)
        out.append(orient_up(quads([(a, t, t2, a2), (t, b, b2, t2)], SLATE)))
        out.append(quads([(a, b, t)], STONE_L))
    return out


def chimneys(name, r, ytop, l2, step=17.0):
    x0, x1, z0, z1 = r
    out = []
    along_x = (x1 - x0) >= (z1 - z0)
    if along_x:
        zc = (l2[2] + l2[3]) / 2
        for x in bays(x0, x1, step, margin=5.0):
            if covered(x, zc, name):
                continue
            out.append(B(x - 0.55, x + 0.55, ytop - 1.0, ytop + 2.2, zc - 1.4, zc + 1.4, BRICK))
            out.append(B(x - 0.65, x + 0.65, ytop + 2.2, ytop + 2.45, zc - 1.5, zc + 1.5, STONE_D))
    else:
        xc = (l2[0] + l2[1]) / 2
        for z in bays(z0, z1, step, margin=5.0):
            if covered(xc, z, name):
                continue
            out.append(B(xc - 1.4, xc + 1.4, ytop - 1.0, ytop + 2.2, z - 0.55, z + 0.55, BRICK))
            out.append(B(xc - 1.5, xc + 1.5, ytop + 2.2, ytop + 2.45, z - 0.65, z + 0.65, STONE_D))
    return out


def build_range(name, r, roof_kw=None, hgt=H):
    x0, x1, z0, z1 = r
    out = [B(x0, x1, FOUND, hgt, z0, z1, stone()),
           B(x0 - 0.15, x1 + 0.15, 0.0, 1.0, z0 - 0.15, z1 + 0.15, stone(0.93)),           # plinth
           B(x0 - 0.12, x1 + 0.12, 5.2, 5.5, z0 - 0.12, z1 + 0.12, stone(1.05)),           # string course
           B(x0 - 0.4, x1 + 0.4, hgt - 0.75, hgt, z0 - 0.4, z1 + 0.4, STONE_L)]           # cornice
    g = gables_of(name, r)
    roof, ytop, l2 = mansard((x0 - 0.4, x1 + 0.4, z0 - 0.4, z1 + 0.4) if not g else
                             (x0 - (0 if "-x" in g else 0.4), x1 + (0 if "+x" in g else 0.4),
                              z0 - (0 if "-z" in g else 0.4), z1 + (0 if "+z" in g else 0.4)), hgt, g, **(roof_kw or {}))
    out.append(roof)
    for side in ("+z", "-z", "+x", "-x"):
        if side in g:
            continue
        f = Face(r, side)
        out += facade(name, r, f)
        out += cour_facade(name, f)
    out += chimneys(name, r, ytop, l2)
    return out


# ── The north front ──────────────────────────────────────────────────────────────────────────────────────────
def north_front():
    out = []
    # corner pavilions: higher roofs with a flat top and a railing, a trophy over the middle bay
    for name, r in PAVILIONS.items():
        x0, x1, z0, z1 = r
        out += [B(x0, x1, FOUND, H + 0.6, z0, z1, stone(1.02)),
                B(x0 - 0.15, x1 + 0.15, 0.0, 1.0, z0 - 0.15, z1 + 0.15, stone(0.93)),
                B(x0 - 0.12, x1 + 0.12, 5.2, 5.5, z0 - 0.12, z1 + 0.12, stone(1.05)),
                B(x0 - 0.45, x1 + 0.45, H - 0.15, H + 0.6, z0 - 0.45, z1 + 0.45, STONE_L)]
        roof, ytop, l2 = mansard((x0 - 0.45, x1 + 0.45, z0 - 0.45, z1 + 0.45), H + 0.6, set(), brisis=8.0,
                                 br_in=8.0 / math.tan(math.radians(72)), terr=math.tan(math.radians(8)))
        out.append(roof)
        out += [B(l2[0], l2[1], ytop, ytop + 0.12, l2[2], l2[3], LEAD)]
        for a, b in (((l2[0], l2[2]), (l2[1], l2[2])), ((l2[1], l2[2]), (l2[1], l2[3])),
                     ((l2[1], l2[3]), (l2[0], l2[3])), ((l2[0], l2[3]), (l2[0], l2[2]))):
            out.append(seg_wall(a, b, ytop, ytop + 0.9, 0.08, IRON))
        for side in ("+z", "-z", "+x", "-x"):
            f = Face(r, side)
            out += facade(name, r, f, dormers=True, step=3.5)
        xc = (x0 + x1) / 2
        out.append(B(xc - 3.0, xc + 3.0, H + 0.6, H + 3.4, z1 - 0.2, z1 + 0.5, STONE_L))     # trophy pediment
        out.append(sphere(1.4, STONE_L, 10, 6).S(1.3, 1.0, 0.5).T(xc, H + 4.0, z1 + 0.1))
        out += chimneys(name, (x0 + 3, x1 - 3, z0 + 3, z1 - 3), ytop, l2, step=7.0)
    # the arched frontispiece in the middle (OSM outline: the convex quadrants and the projecting centre)
    fr = [p for p in OUTLINE if p[1] > 124.35 and -17.0 < p[0] < 16.7]
    fr = [(-16.8, 123.9)] + fr + [(16.5, 123.9)]
    out.append(extrude(ccw(fr), FOUND, H, stone(1.03)))
    out.append(extrude(ccw(offset(ccw(fr), 0.4)), H - 0.75, H, STONE_L))
    ZF = 130.2
    pts = [(-9.6, H), (9.6, H)] + [(9.9 * math.cos(t), H - 2.4 + 9.9 * math.sin(t))
                                   for t in np.linspace(math.asin(2.4 / 9.9), math.pi - math.asin(2.4 / 9.9), 15)[1:-1]]
    out.append(prism_xy(pts, ZF - 6.0, ZF - 0.2, stone(1.05)))
    out.append(tube([(9.9 * math.cos(t), H - 2.4 + 9.9 * math.sin(t), ZF - 0.1)
                     for t in np.linspace(math.asin(2.4 / 9.9), math.pi - math.asin(2.4 / 9.9), 15)], 0.35, STONE_L, 6))
    rel = [(7.6 * math.cos(t), H - 2.4 + 7.6 * math.sin(t)) for t in np.linspace(math.asin(3.2 / 7.6), math.pi - math.asin(3.2 / 7.6), 11)]
    out.append(Mesh([(0, H + 0.8, ZF - 0.12)] + [(x, max(y, H + 0.8), ZF - 0.12) for x, y in rel],
                    [(0, i + 1, i) for i in range(1, len(rel))], STONE_D))         # the relief of Louis XIV
    out.append(sphere(1.6, STONE_D, 10, 6).S(1.4, 1.0, 0.5).T(0, H + 2.6, ZF - 0.05))
    for s in (-1, 1):
        out.append(sphere(1.1, STONE_L, 8, 5).S(1.0, 1.3, 0.8).T(s * 9.0, H + 1.3, ZF - 0.5))   # trophies
        for k in range(2):                                                                     # paired pilasters
            x = s * (7.6 + 1.5 * k)
            out.append(B(x - 0.45, x + 0.45, 1.0, H - 0.8, ZF - 0.05, ZF + 0.3, STONE_L))
    out.append(Face(FRONTIS, "+z").poly(arch_pts(0.0, 0.0, 7.2, 2.2, 8), WIN, 0.25 + (ZF - FRONTIS[3])))
    for u in (-4.2, 4.2):
        out.append(Mesh([(u - 1.0, 10.0, ZF + 0.07), (u + 1.0, 10.0, ZF + 0.07), (u + 1.0, 14.0, ZF + 0.07), (u - 1.0, 14.0, ZF + 0.07)],
                        [(0, 1, 2), (0, 2, 3)], WIN))
    for u in (-2.0, 0.0, 2.0):
        out.append(Mesh([(u - 0.6, 10.0, ZF + 0.07), (u + 0.6, 10.0, ZF + 0.07), (u + 0.6, 14.5, ZF + 0.07), (u - 0.6, 14.5, ZF + 0.07)],
                        [(0, 1, 2), (0, 2, 3)], WIN))
    return out


def court_centres():
    """Frontispieces in the middle of the north and south sides of the Cour d'honneur (the clock pavilion)."""
    out = []
    # south side: the pavilion of the clock, with its pediment, before the church
    zf = 8.4
    out += [B(-8.0, 8.0, FOUND, H + 1.0, zf - 0.5, zf + 0.9, stone(1.04)),
            B(-8.4, 8.4, H + 0.2, H + 1.0, zf - 0.5, zf + 1.3, STONE_L),
            prism_xy([(-8.4, H + 1.0), (8.4, H + 1.0), (0.0, H + 4.6)], zf - 0.5, zf + 1.2, STONE_L),
            cyl(1.0, 1.0, 0.15, (0.92, 0.9, 0.85), 16).R(math.pi / 2, 0, 0).T(0, H + 2.3, zf + 1.4)]
    for k in (-1, 0, 1):
        out.append(Mesh([(k * 4.2 - 1.2, 0.0, zf + 0.95), (k * 4.2 + 1.2, 0.0, zf + 0.95), (k * 4.2 + 1.2, 6.2, zf + 0.95), (k * 4.2 - 1.2, 6.2, zf + 0.95)],
                        [(0, 1, 2), (0, 2, 3)], WIN))
        out.append(Mesh([(k * 4.2 - 1.1, 8.2, zf + 0.95), (k * 4.2 + 1.1, 8.2, zf + 0.95), (k * 4.2 + 1.1, 13.6, zf + 0.95), (k * 4.2 - 1.1, 13.6, zf + 0.95)],
                        [(0, 1, 2), (0, 2, 3)], WIN))
    # north side: the passage from the main entrance
    zf = 111.4
    out += [B(-7.5, 7.5, FOUND, H + 0.6, zf - 0.9, zf + 0.5, stone(1.04)),
            prism_xy([(-7.9, H + 0.6), (7.9, H + 0.6), (0.0, H + 3.8)], zf - 1.3, zf + 0.5, STONE_L)]
    out.append(Mesh([(-1.6, 0.0, zf - 0.95), (1.6, 0.0, zf - 0.95), (1.6, 6.4, zf - 0.95), (-1.6, 6.4, zf - 0.95)],
                    [(0, 2, 1), (0, 3, 2)], WIN))
    return out


# ── Saint-Louis des Invalides, the soldiers' church ─────────────────────────────────────────────────────────
def church():
    out = []
    x0, x1, z0, z1 = NAVE
    out.append(B(x0, x1, FOUND, 25.8, z0, z1, stone(1.0)))
    out.append(B(x0 - 0.35, x1 + 0.35, 25.1, 25.8, z0 - 0.35, z1 + 0.35, STONE_L))
    # a hipped slate roof to 35.6 m
    xc = (x0 + x1) / 2; hw = (x1 - x0) / 2 + 0.35
    Y = 35.6; E = 25.8
    za, zb = z0 - 0.35 + hw, z1 + 0.35 - hw
    c00, c10, c11, c01 = (x0 - 0.35, E, z0 - 0.35), (x1 + 0.35, E, z0 - 0.35), (x1 + 0.35, E, z1 + 0.35), (x0 - 0.35, E, z1 + 0.35)
    A, Bp = (xc, Y, za), (xc, Y, zb)
    out.append(orient_up(quads([(c10, c11, Bp, A), (c01, c00, A, Bp), (c00, c10, A), (c11, c01, Bp)], SLATE)))
    fe, fw = Face(NAVE, "-x"), Face(NAVE, "+x")
    for f in (fe, fw):
        for u in bays(z0 + 6.0, z1 - 9.0, 6.1, margin=1.0):
            out.append(f.poly(arch_pts(u, 18.0, 23.6, 1.3, 6), WIN))
            out.append(f.slab(u - 3.0, u - 2.4, 16.5, 25.2, 0.0, 0.5, STONE_L))       # buttress strips
    for ax0, ax1, az0, az1 in AISLES:
        out.append(B(ax0, ax1, FOUND, 13.0, az0, az1, stone(0.98)))
        out.append(B(ax0 - 0.3, ax1 + 0.3, 12.4, 13.0, az0 - 0.3, az1 + 0.3, STONE_L))
        outer = ax1 if ax1 > x1 else ax0
        inner = x1 if ax1 > x1 else x0
        xo = outer + (0.3 if outer > 0 else -0.3)
        out.append(orient_up(quads([[(xo, 13.0, az0 - 0.3), (xo, 13.0, az1 + 0.3), (inner, 16.8, az1 + 0.3), (inner, 16.8, az0 - 0.3)]], SLATE)))
        f = Face((ax0, ax1, az0, az1), "+x" if ax1 > x1 else "-x")
        for u in bays(az0 + 8.0, az1 - 9.0, 6.1, margin=1.0):
            if covered(*f.xz(u, 0.8)):
                continue
            out.append(f.poly(arch_pts(u, 3.0, 10.5, 1.2, 6), WIN))
    # the two domed rotundas at the far end and the two turrets on the roof
    for x, z in ((-12.1, -64.9), (12.1, -64.7)):
        out.append(cyl(4.6, 4.6, 10.5, stone(1.0), 20).T(x, FOUND, z))
        out.append(lathe([(4.9, 0.0)] + [(4.9 * math.cos(t), 4.6 * math.sin(t)) for t in np.linspace(0.2, math.pi / 2, 6)], LEAD, 20).T(x, 7.5, z))
    for x, z in ((-6.6, -64.7), (7.3, -64.9)):
        out.append(cyl(1.6, 1.6, 6.0, SLATE, 8).T(x, 29.0, z))
        out.append(cyl(1.9, 0.0, 3.0, SLATE_D, 8).T(x, 35.0, z))
    return out


# ── The Dôme des Invalides ───────────────────────────────────────────────────────────────────────────────────
def dome_church():
    out, gold = [], []
    P = ccw(DOME_BASE)
    out.append(extrude(P, FOUND, 28.0, stone(1.03), top_c=LEAD))
    out.append(extrude(ccw(offset(P, 0.45)), 26.9, 28.0, STONE_L))
    out.append(extrude(ccw(offset(P, 0.3)), 28.0, 29.3, STONE_L, holes=[ccw(offset(P, -0.25))]))     # balustrade
    out.append(extrude(ccw(offset(P, 0.25)), 13.2, 14.9, STONE_L))                                     # lower entablature
    # the four corner chapels: low hipped lead roofs and the small cupolas
    for x0, x1, z0, z1 in ((8.3, 24.3, -92.2, -77.7), (-24.6, -8.6, -92.2, -77.7), (8.6, 24.6, -126.2, -111.8), (-24.6, -8.6, -126.2, -111.8)):
        Y = 29.9
        hw = (z1 - z0) / 2
        c00, c10, c11, c01 = (x0, 28.0, z0), (x1, 28.0, z0), (x1, 28.0, z1), (x0, 28.0, z1)
        A, Bp = (x0 + hw, Y, (z0 + z1) / 2), (x1 - hw, Y, (z0 + z1) / 2)
        out.append(orient_up(quads([(c00, c10, Bp, A), (c11, c01, A, Bp), (c01, c00, A), (c10, c11, Bp)], LEAD)))
    for x, z in ((-22.36, -92.59), (22.62, -110.65), (-9.34, -125.44), (22.55, -92.31), (9.75, -125.53), (-22.44, -110.93)):
        out.append(cyl(2.2, 2.2, 2.2, stone(1.05), 12).T(x, 27.0, z))
        out.append(lathe([(2.35, 0)] + [(2.35 * math.cos(t), 1.6 * math.sin(t)) for t in np.linspace(0.3, math.pi / 2, 4)], LEAD, 12).T(x, 29.2, z))
        gold.append(cyl(0.12, 0.0, 1.1, GOLD, 5).T(x, 30.8, z))
    # pediments of the east and west fronts
    for s in (-1, 1):
        xf = s * 27.6
        tri = prism_xy([(-8.0, 0.0), (8.0, 0.0), (0.0, 4.6)], -1.8, 1.8, STONE_L)
        tri.R(0, math.pi / 2, 0).T(xf - s * 1.5, 28.0, -102.0)
        out.append(tri)
    # the south front: steps, stylobate, two orders of columns, the upper frontispiece and its pediment
    for k in range(7):
        out.append(B(-15.5, 15.5, FOUND, 2.3 - k * 0.33, -134.0 - k * 0.55, -133.4 - k * 0.0 + 0.1, STONE_L))
    out.append(extrude(ccw(PORTICO), FOUND, 2.3, STONE_L))
    cols_lo = [(20.2, -128.19), (14.52, -128.1), (-20.11, -128.12), (-14.56, -128.19)]
    cols_hi = [(12.15, -131.16), (8.01, -131.16), (6.38, -133.09), (3.78, -133.05), (-3.62, -133.07), (-6.23, -133.09),
               (-12.41, -131.11), (-7.72, -131.14)]
    for x, z in cols_lo + cols_hi:
        out.append(cyl(0.8, 0.8, 0.5, STONE_L, 12).T(x, 2.3, z))
        out.append(cyl(0.72, 0.64, 10.3, STONE_L, 12, caps=False).T(x, 2.8, z))
        out.append(B(x - 0.85, x + 0.85, 12.6, 13.2, z - 0.85, z + 0.85, STONE_L))
    out.append(extrude(ccw(PORTICO), 13.1, 14.9, stone(1.06)))
    for x, z in cols_hi:
        out.append(cyl(0.62, 0.55, 12.0, STONE_L, 12, caps=False).T(x, 15.5, z))
        out.append(B(x - 0.8, x + 0.8, 27.4, 28.2, z - 0.8, z + 0.8, STONE_L))
    out.append(B(-13.5, 13.5, 14.9, 15.6, -134.0, -127.1, STONE_L))
    out.append(B(-13.5, 13.5, 28.2, 31.0, -134.0, -127.1, stone(1.06)))                # upper entablature
    out.append(prism_xy([(-9.6, 0.0), (9.6, 0.0), (0.0, 4.4)], -134.3, -128.0, STONE_L).T(0, 31.0, 0))
    out.append(B(-1.9, 1.9, 2.3, 9.8, -130.15, -129.95, WIN))                            # the door
    out.append(Mesh([(-2.2, 17.0, -130.06), (2.2, 17.0, -130.06), (2.2, 24.5, -130.06), (-2.2, 24.5, -130.06)], [(0, 2, 1), (0, 3, 2)], WIN))
    # tall windows of the side bays
    for s in (-1, 1):
        for y0, y1 in ((4.0, 10.5), (17.5, 24.0)):
            x = s * 19.0
            out.append(Mesh([(x - 1.4, y0, -127.2), (x + 1.4, y0, -127.2), (x + 1.4, y1, -127.2), (x - 1.4, y1, -127.2)], [(0, 2, 1), (0, 3, 2)], WIN))
        for z in (-120.0, -84.0):
            out.append(Face((-25.0, 25.2, -127.1, -76.9), "+x" if s > 0 else "-x").poly(rect_pts(z, 17.5, 24.0, 1.4), WIN, 0.05 + 0.0))
            out.append(Face((-25.0, 25.2, -127.1, -76.9), "+x" if s > 0 else "-x").poly(rect_pts(z, 4.0, 10.5, 1.4), WIN, 0.05))
    # the cone of slate round the foot of the drum, and the drum
    out.append(lathe([(20.6, 28.0), (15.6, 34.2), (0.0, 34.2)], SLATE, 32).T(DX, 0, DZ))
    out.append(lathe([(13.3, 34.0), (13.3, 46.3)], stone(1.02), 48).T(DX, 0, DZ))
    for k in range(12):
        a = 2 * math.pi * k / 12
        n = np.array([math.cos(a), math.sin(a)]); t = np.array([-n[1], n[0]])
        c = np.array([DX, DZ]) + n * 13.35
        # a window (dark arch) facing out
        pts = arch_pts(0.0, 36.5, 43.5, 1.25, 6)
        V = [(c[0] + t[0] * u + n[0] * 0.05, y, c[1] + t[1] * u + n[1] * 0.05) for u, y in pts]
        m = Mesh(V, [(0, i, i + 1) for i in range(1, len(V) - 1)], WIN)
        out.append(orient_out(m, DX, DZ))
        # the pier between two windows with its paired columns
        a2 = a + math.pi / 12
        n2 = np.array([math.cos(a2), math.sin(a2)]); t2 = np.array([-n2[1], n2[0]])
        for sgn in (-1, 1):
            p = np.array([DX, DZ]) + n2 * 14.6 + t2 * sgn * 0.85
            out.append(cyl(0.55, 0.5, 10.4, STONE_L, 10, caps=False).T(p[0], 34.6, p[1]))
            out.append(B(p[0] - 0.7, p[0] + 0.7, 34.2, 34.7, p[1] - 0.7, p[1] + 0.7, STONE_L))
        q = np.array([DX, DZ]) + n2 * 13.8
        pier = box(2.6, 12.0, 1.4, stone(1.0)).R(0, -a2 + math.pi / 2, 0).T(q[0], 34.2, q[1])
        out.append(pier)
        # obelisk-like vase over each pier on the balustrade
        p = np.array([DX, DZ]) + n2 * 15.6
        out.append(lathe([(0.0, 0.0), (0.55, 0.0), (0.4, 0.6), (0.6, 1.2), (0.3, 1.8), (0.0, 2.3)], STONE_L, 8).T(p[0], 48.1, p[1]))
    out.append(lathe([(15.6, 45.0), (15.9, 45.7), (16.5, 46.3), (16.5, 46.9), (15.4, 46.9)], STONE_L, 48).T(DX, 0, DZ))   # entablature
    out.append(lathe([(16.0, 46.9), (16.0, 48.1)], stone(1.05), 48).T(DX, 0, DZ))                                        # balustrade
    # the attic with its small arched windows and the consoles, then the gilded dome
    out.append(lathe([(14.2, 46.9), (14.2, 55.3)], stone(1.03), 48).T(DX, 0, DZ))
    out.append(lathe([(14.7, 53.9), (14.9, 54.6), (14.3, 55.3)], STONE_L, 48).T(DX, 0, DZ))
    for k in range(12):
        a = 2 * math.pi * (k + 0.5) / 12 + math.pi / 12 - math.pi / 12
        n = np.array([math.cos(a), math.sin(a)]); t = np.array([-n[1], n[0]])
        c = np.array([DX, DZ]) + n * 14.25
        pts = arch_pts(0.0, 49.5, 53.3, 0.9, 5)
        V = [(c[0] + t[0] * u + n[0] * 0.04, y, c[1] + t[1] * u + n[1] * 0.04) for u, y in pts]
        out.append(orient_out(Mesh(V, [(0, i, i + 1) for i in range(1, len(V) - 1)], WIN), DX, DZ))
        a2 = a + math.pi / 12
        p = np.array([DX, DZ]) + np.array([math.cos(a2), math.sin(a2)]) * 14.6
        out.append(box(1.0, 6.0, 1.0, STONE_L).R(0, -a2, 0).T(p[0], 48.6, p[1]))                                        # consoles
    # the dome: a gilded shell (lead between the gilded ribs and trophies)
    R0, Y0, HD = 14.3, 55.3, 16.8
    ts = np.linspace(0.0, math.acos(3.7 / R0), 13)
    prof = [(R0 * math.cos(t), HD * math.sin(t)) for t in ts]
    shell = lathe(prof + [(0.0, prof[-1][1])], GOLD, 48).T(DX, Y0, DZ)

    def dome_paint(v):
        a = np.arctan2(v[:, 2] - DZ, v[:, 0] - DX)
        h = np.clip((v[:, 1] - Y0) / HD, 0, 1)
        rib = np.abs(((a / (2 * math.pi) * 24) % 1.0) - 0.5) > 0.38                      # ribs gold
        band = (h > 0.15) & (h < 0.72) & ~rib
        k = np.where(band, 0.62, 1.0)[:, None]
        base = np.array(GOLD) * (0.93 + 0.1 * h[:, None])
        lead = np.array((0.47, 0.44, 0.38))
        return np.clip(base * k + lead * (1 - k), 0, 1)
    shell.paint(dome_paint)
    gold.append(shell)
    for k in range(24):
        a = 2 * math.pi * (k + 0.5) / 24
        pts = [(DX + (r + 0.12) * math.cos(a), Y0 + y + 0.05, DZ + (r + 0.12) * math.sin(a)) for r, y in prof[:-1]]
        gold.append(tube(pts, 0.22, GOLD, 4))
    for k in range(12):                                                                    # gilded trophies
        a = 2 * math.pi * (k + 0.25) / 12
        r, y = R0 * math.cos(0.75), HD * math.sin(0.75)
        gold.append(sphere(1.1, GOLD, 6, 4).S(0.8, 1.4, 0.8).T(DX + (r + 0.4) * math.cos(a), Y0 + y, DZ + (r + 0.4) * math.sin(a)))
    yl = Y0 + prof[-1][1]
    # the lantern
    gold.append(lathe([(4.6, yl - 0.3), (4.6, yl + 0.8), (3.9, yl + 0.8)], GOLD_D, 24).T(DX, 0, DZ))
    gold.append(lathe([(3.7, yl + 0.8), (3.7, 77.0)], GOLD, 16).T(DX, 0, DZ))
    for k in range(8):
        a = 2 * math.pi * (k + 0.5) / 8
        n = np.array([math.cos(a), math.sin(a)]); t = np.array([-n[1], n[0]])
        c = np.array([DX, DZ]) + n * 3.72
        pts = arch_pts(0.0, yl + 1.5, 76.0, 0.75, 4)
        V = [(c[0] + t[0] * u, y, c[1] + t[1] * u) for u, y in pts]
        out.append(orient_out(Mesh(V, [(0, i, i + 1) for i in range(1, len(V) - 1)], WIN), DX, DZ))
        p = np.array([DX, DZ]) + np.array([math.cos(a + math.pi / 8), math.sin(a + math.pi / 8)]) * 4.2
        gold.append(cyl(0.28, 0.25, 77.0 - yl - 0.8, GOLD, 6, caps=False).T(p[0], yl + 0.8, p[1]))
    gold.append(lathe([(4.5, 77.0), (4.6, 77.6), (3.0, 77.6)], GOLD_D, 24).T(DX, 0, DZ))
    gold.append(lathe([(2.8, 77.6), (2.8, 81.6), (3.2, 81.6), (2.2, 83.4), (1.0, 85.0), (0.75, 85.6)], GOLD, 16).T(DX, 0, DZ))
    for x, z in ((0.25, -98.27), (3.92, -101.98), (0.07, -105.74), (-3.61, -101.99)):
        gold.append(cyl(0.5, 0.08, 7.4, GOLD, 4).T(x, 78.2, z))                         # the four little obelisks
        gold.append(sphere(0.25, GOLD, 6, 4).T(x, 85.7, z))
    gold.append(cyl(0.75, 0.1, 15.0, GOLD, 8).T(DX, 85.0, DZ))                           # the spire
    gold.append(sphere(0.6, GOLD, 10, 6).T(DX, 100.3, DZ))
    gold.append(B(DX - 0.16, DX + 0.16, 100.8, 107.0, DZ - 0.16, DZ + 0.16, GOLD))       # the cross
    gold.append(B(DX - 1.25, DX + 1.25, 104.3, 104.7, DZ - 0.16, DZ + 0.16, GOLD))
    # the lead dome over the choir between the soldiers' church and the Dôme
    out.append(lathe([(10.3, 0.0), (10.3, 1.6)] + [(10.3 * math.cos(t), 1.6 + 6.4 * math.sin(t)) for t in np.linspace(0.15, math.pi / 2, 6)], LEAD, 28).T(0.0, 28.0, -74.0))
    return out, gold


# ── Grounds: the paving of the precinct, the courtyards, the garden, the moat, the cannons and the gate ──────
def grounds():
    out = []
    # the precinct: the outline of the ranges, the courts between the church and the Dôme, the forecourt of the Dôme
    i0 = OUTLINE.index((-40.0, -125.3))
    prec = OUTLINE[i0:] + [(22.0, -125.4), (22.0, -138.8), (-22.0, -138.8), (-22.0, -125.3)]
    out.append(extrude(ccw(prec), FOUND, 0.0, stone(0.95), top_c=PAVE, bottom=True))
    for i, c in enumerate(COURTS):
        c = ccw(c)
        if i == 2:
            out.append(extrude(c, -0.2, 0.03, PAVE))
            # the Petit Caporal's cannons along the arcades (dark bronze bars) are left out; the axis path
            out.append(B(-3.0, 3.0, 0.0, 0.05, 9.0, 110.5, (0.74, 0.71, 0.64)))
        elif i in (3, 4, 9, 10):
            out.append(extrude(c, -0.2, 0.03, GRAVEL))
        else:
            out.append(extrude(c, -0.2, 0.03, GRAVEL))
            inner = ccw(offset(c, -3.2))
            if abs(ring_area(inner)) > 50:
                out.append(extrude(inner, -0.1, 0.09, GRASS))
                xs = [p[0] for p in inner]; zs = [p[1] for p in inner]
                xc, zc = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
                out.append(B(xc - 1.2, xc + 1.2, 0.0, 0.11, min(zs), max(zs), GRAVEL))
                out.append(B(min(xs), max(xs), 0.0, 0.11, zc - 1.2, zc + 1.2, GRAVEL))
    # the garden between the north front and the esplanade, inside the moat
    gw = WALL_IN[0] + WALL_IN[1][::-1]
    garden = [(gw[0][0], 122.0)] + gw + [(gw[-1][0], 122.0)]
    out.append(extrude(ccw(garden), FOUND, 0.0, stone(0.9), top_c=GRAVEL, bottom=True))
    for L in LAWNS:
        out.append(extrude(ccw(L), -0.1, 0.1, GRASS))
    # the moat: grass floor 4 m down, retaining walls with a parapet on the garden side
    for M in MOAT:
        out.append(extrude(ccw(M), -5.0, MOAT_Y, stone(0.9), top_c=GRASS_D, bottom=True))
    for W in WALL_IN:
        out += poly_wall(W, MOAT_Y - 0.6, 0.85, 0.7, stone(0.98))
        out += poly_wall(W, 0.85, 1.05, 0.9, STONE_L)
    # (the outer walls go deep: the esplanade in the game's SRTM relief lies several metres lower than the garden)
    for W in WALL_OUT:
        out += poly_wall(W, OUT_FOUND, 0.35, 0.7, stone(0.98))
    for xa, xb, z in ((-126.5, -117.6, 123.7), (118.3, 125.6, 124.2)):          # the moat ends by the façade
        out.append(B(xa, xb, OUT_FOUND, 0.3, z - 0.4, z + 0.4, stone(0.98)))
    # the causeway across the moat on the axis
    e = max(p[0] for p in MOAT[0] if p[1] > 250); w = min(p[0] for p in MOAT[1] if p[1] > 250)
    out.append(B(e, w, OUT_FOUND, 0.0, 252.0, 263.2, GRAVEL))
    out.append(B(e - 0.4, e, OUT_FOUND, 0.6, 252.4, 263.2, stone(0.98)))
    out.append(B(w, w + 0.4, OUT_FOUND, 0.6, 252.4, 263.2, stone(0.98)))
    # the gate: two stone lodges with trophies and the iron gate between them
    for L in LODGES:
        xs = [p[0] for p in L]; zs = [p[1] for p in L]
        x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
        xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
        out += [B(x0, x1, -1.0, 6.0, z0, z1, stone(1.03)),
                B(x0 - 0.3, x1 + 0.3, 5.6, 6.3, z0 - 0.3, z1 + 0.3, STONE_L),
                cyl(3.3, 1.0, 1.4, STONE_L, 4).R(0, math.pi / 4, 0).T(xc, 6.3, zc),
                sphere(1.0, STONE_L, 8, 5).S(1.0, 1.4, 1.0).T(xc, 8.4, zc)]
    gx0 = max(p[0] for p in LODGES[0]); gx1 = min(p[0] for p in LODGES[1]); gz = 251.6
    for x in np.linspace(gx0 + 0.1, gx1 - 0.1, 40):
        out.append(B(x - 0.03, x + 0.03, 0.0, 3.6, gz - 0.03, gz + 0.03, IRON))
    for y in (0.4, 3.2):
        out.append(B(gx0, gx1, y, y + 0.08, gz - 0.05, gz + 0.05, IRON))
    # the clipped yews of the garden (OSM nodes, height from OSM)
    for x, z, h in YEWS:
        if h > 6.0 or not inside(x, z, garden):
            continue
        R = 0.3 * h + 0.3                                 # pointed, clipped like a mitre
        prof = [(0.7 * R, 0.0), (R, 0.2 * h), (0.78 * R, 0.5 * h), (0.38 * R, 0.8 * h), (0.0, h)]
        out.append(lathe(prof, tuple(np.clip(np.array(YEW) * (0.9 + 0.2 * rng.random()), 0, 1)), 6).T(x, 0.0, z))
    # the cannons of the batterie triomphale, on the edge of the garden, pointing out over the moat
    segs = [(WALL_IN[k][i], WALL_IN[k][i + 1]) for k in range(2) for i in range(len(WALL_IN[k]) - 1)]
    for x, z in CANNONS:
        best = None
        for a, b in segs:
            ax, az = a; bx, bz = b
            L2 = (bx - ax) ** 2 + (bz - az) ** 2
            if L2 < 1:
                continue
            t = max(0, min(1, ((x - ax) * (bx - ax) + (z - az) * (bz - az)) / L2))
            d = math.hypot(ax + t * (bx - ax) - x, az + t * (bz - az) - z)
            if best is None or d < best[0]:
                best = (d, (bx - ax, bz - az))
        tx, tz = best[1]; L = math.hypot(tx, tz)
        nx, nz = tz / L, -tx / L
        if nz < 0:
            nx, nz = -nx, -nz
        yaw = math.atan2(nx, nz)
        can = [B(-0.55, 0.55, 0.0, 0.75, -1.3, 0.9, (0.24, 0.22, 0.20)),
               cyl(0.3, 0.19, 3.3, BRONZE, 8).R(math.pi / 2, 0, 0).T(0.0, 1.0, -1.0),
               sphere(0.3, BRONZE, 8, 4).T(0.0, 1.0, -1.05)]
        for s in (-1, 1):
            can.append(cyl(0.55, 0.55, 0.12, (0.20, 0.18, 0.16), 10).R(0, 0, math.pi / 2).T(s * 0.62, 0.55, 0.0))
        for m in can:
            m.R(0, yaw, 0).T(x, 0.0, z)
        out += can
    return out


# ── Build ────────────────────────────────────────────────────────────────────────────────────────────────────
def build():
    global COUR
    COUR = ccw(COURTS[2])
    stone_parts = []
    for name, r in RANGES.items():
        stone_parts += build_range(name, r)
    stone_parts += north_front()
    stone_parts += court_centres()
    stone_parts += church()
    dome, gold = dome_church()
    stone_parts += dome
    stone_parts += grounds()
    return merge(stone_parts), merge(gold)


def main():
    out = ROOT / "models" / "Q188977"
    out.mkdir(parents=True, exist_ok=True)
    m, g = build()
    tris, size = write_glb(out / "model.glb", [("les_invalides", m), ("dome_gilding", g, {"material": "gold"})],
                           roughness=0.9, materials={"gold": METAL})
    allv = np.vstack([m.v, g.v])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
