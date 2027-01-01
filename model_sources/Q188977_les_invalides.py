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
- Checked again on photographs of Wikimedia Commons (level telephoto of the Dôme, aerial view from the Eiffel Tower): the
  ranges have plain steep slate roofs (no mansard), those round the Dôme (south-east and south-west) are only two
  storeys high (about 8.5 m, estimated), the drum has 12 windows and 12 pairs of columns, eight of them on buttresses
  with scrolls above and four plain on the axes, and the dome 12 gilded ribs with lead panels and trophies between.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from meshkit import merge, box, cyl, lathe, extrude, offset, ring_area  # noqa: E402
from archkit import *  # noqa: E402,F403

rng = np.random.default_rng(1676)
ST, SL, SC, IR, GL, AU = "stone", "slate", "plaster", "hierro", "glass", "gilt"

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


SHADE, DEEP, PANE = (0.70, 0.66, 0.565), (0.45, 0.42, 0.36), (0.17, 0.185, 0.21)
WALL = tuple(STONE)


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


def bays(u0, u1, step, margin=1.8):
    L = u1 - u0 - 2 * margin
    n = max(0, int(L // step) + 1)
    if n <= 0:
        return []
    s0 = u0 + margin + (L - (n - 1) * step) / 2
    return [s0 + k * step for k in range(n)]


LOW = {"se_out", "se_n", "se_b", "se_a", "se_ew1a", "se_ew1b", "se_c", "se_ew2", "se_s", "sw_out", "sw_n", "sw_b", "sw_s", "sw_ew", "sw_f"}
H_LOW = 8.6


# ── The ranges ───────────────────────────────────────────────────────────────
def segments(a, b, L, me):
    """Stretches of a wall by what is in front of it: another building, the Cour d'honneur or the open."""
    n = max(2, int(L / 0.5))
    ex, ez = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    ox, oz = -ez, ex
    out = []
    for i in range(n):
        t = (i + 0.5) * L / n
        x, z = a[0] + ex * t + ox * 0.8, a[1] + ez * t + oz * 0.8
        k = "in" if covered(x, z, me) else "cour" if inside(x, z, COUR) else "out"
        if out and out[-1][0] == k:
            out[-1][2] = (i + 1) * L / n - L / 2
        else:
            out.append([k, i * L / n - L / 2, (i + 1) * L / n - L / 2])
    return out


def slope_at(y, h, half, rise):
    """How far behind the eaves the roof is at height y."""
    return (y - h) / rise * half


def dormer(u, h, half, rise, kind):
    y0, y1 = h + 0.7, h + (3.5 if kind == "trophy" else 2.5)
    w = -slope_at(y0, h, half, rise)
    if kind == "trophy":                                                       # stone lucarnes with an oval light in a suit of armour
        bx(ST, u - 0.85, u + 0.85, y0 - 0.3, y1 - 0.6, w - 2.2, w + 0.1, STONE_L, "xXZ")
        slab(ST, [(u - 1.0, y1 - 0.6), (u + 1.0, y1 - 0.6), (u + 0.55, y1 + 0.1), (u - 0.55, y1 + 0.1)], w - 2.4, w + 0.25, STONE_L, back=False)
        mesh(GL, Mesh_oval(u, y0 + 1.15, 0.42, 0.62, w + 0.13, PANE)); strip(ST, oval(u, y0 + 1.15, 0.45, 0.66), oval(u, y0 + 1.15, 0.72, 0.95), SHADE, w + 0.2)
        ball(SC, u, y1 + 0.35, w - 0.1, 0.42, STONE_L, 5, (1, 1.1, 0.8))
        for s in (-1, 1):
            ball(SC, u + s * 0.95, y0 + 0.75, w + 0.05, 0.42, STONE_L, 5, (0.8, 1.6, 0.6))
        return
    bx(SC, u - 0.72, u + 0.72, y0 - 0.2, y1 - 0.35, w - 1.7, w + 0.05, (0.72, 0.71, 0.68), "xXZ")
    rect(GL, u - 0.48, u + 0.48, y0 + 0.1, y1 - 0.55, PANE, w + 0.07); rect(SC, u - 0.03, u + 0.03, y0 + 0.1, y1 - 0.55, (0.80, 0.79, 0.76), w + 0.09)
    a, b, c = (u - 0.9, y1 - 0.4), (u + 0.9, y1 - 0.4), (u, y1 + 0.15)
    for p, q in ((a, c), (c, b)):
        up(SL, [(p[0], p[1], w + 0.2), (q[0], q[1], w + 0.2), (q[0], q[1], w - 2.3), (p[0], p[1], w - 2.3)], SLATE_D)
    flat(SC, [a, b, c], (0.66, 0.65, 0.62), w + 0.12)


def oval(u, y, a, b, n=10):
    return [(u + a * math.cos(2 * math.pi * k / n), y + b * math.sin(2 * math.pi * k / n)) for k in range(n + 1)]


def Mesh_oval(u, y, a, b, w, c):
    from meshkit import Mesh
    P = oval(u, y, a, b)[:-1]
    return Mesh([(p[0], p[1], w) for p in P], [(0, i, i + 1) for i in range(1, len(P) - 1)], c)


def arcade(u0, u1):
    """The Cour d'honneur: two storeys of open galleries with round arches."""
    n = max(1, int(round((u1 - u0) / 4.15))); g = (u1 - u0) / n
    us = [u0 + (i + 0.5) * g for i in range(n)]
    lo = [op(u, 2.85, 0.0, 6.3, 1.42) for u in us]; hi = [op(u, 2.7, 8.0, 14.0, 1.35) for u in us]
    wall(ST, u0, u1, FOUND, H, WALL, 0, lo + hi, n=4)
    for o in lo + hi:
        recess(ST, o, 2.6, SHADE, DEEP, n=4); band(ST, o, 0.24, STONE_L, 0.07, n=4)
        u, w, a, b, r = o
        rect(GL, u - 0.65, u + 0.65, a + (0.1 if a < 1 else 0.6), b - 1.5, PANE, -2.55)
        for s in (-1, 1):
            bx(ST, *sorted((u + s * w / 2, u + s * (w / 2 + 0.42))), b - r - 0.3, b - r, 0, 0.14, STONE_L, "ZyY")
    for u in us:
        balustrade(ST, u - 1.35, u + 1.35, 8.0, 1.0, STONE_L, -0.12, 0.62)
    for i in range(n + 1):
        bx(ST, u0 + i * g - 0.28, u0 + i * g + 0.28, 0, H - 1.0, 0, 0.12, WALL, "xXZ")
    cornice(ST, u0, u1, 6.95, 0.6, 0.35, STONE_L)
    for u in np.arange(u0 + 0.6, u1, 1.0):
        bx(ST, u - 0.16, u + 0.16, H - 1.35, H - 0.85, 0, 0.35, STONE_L, "xXZy")
    return us


def front_wall(u0, u1, h, arched=False, step=3.6):
    """A plain range: rows of windows, arched on the ground floor of the north front."""
    us = [u for u in bays(u0, u1, step, 1.5)]
    if not us:
        rect(ST, u0, u1, FOUND, h, WALL); return us
    if h < 10:
        grid(ST, u0, u1, FOUND, h, [(1.3, 4.1), (5.3, 7.5)], [(u, 1.25) for u in us], WALL, 0.28, glass=PANE, share=0.12, seed=len(us))
        rect(ST, u0, u1, 4.6, 4.85, STONE_L, 0.07)
        return us
    ro = [(5.95, 8.75), (9.9, 12.4), (13.4, 15.3)]
    if arched:
        al = [op(u, 1.9, 0.9, 4.75, 0.95) for u in us]
        wall(ST, u0, u1, FOUND, 5.25, WALL, 0, al, n=3)
        for o in al:
            recess(ST, o, 0.45, SHADE, PANE, pmat=GL, n=3); band(ST, o, 0.35, STONE_L, 0.1, n=3)
        grid(ST, u0, u1, 5.25, h, ro, [(u, 1.4) for u in us], WALL, 0.32, glass=PANE, share=0.15, seed=3)
        for u in us:
            for a, b in ro:
                band(ST, op(u, 1.4, a, b, 0), 0.2, STONE_L, 0.07, foot=True)
    else:
        grid(ST, u0, u1, FOUND, h, [(1.2, 4.5)] + ro, [(u, 1.35) for u in us], WALL, 0.3, glass=PANE, share=0.15, seed=len(us))
    rect(ST, u0, u1, 0.0, 0.8, SHADE, 0.12)
    cornice(ST, u0, u1, 5.05, 0.35, 0.16, STONE_L)
    return us


def block(name, r, h=None, rise=None, flat_top=0.0):
    x0, x1, z0, z1 = r
    low = name in LOW
    h = h or (H_LOW if low else H)
    long_x = (x1 - x0) >= (z1 - z0)
    half = min(x1 - x0, z1 - z0) / 2 + 0.45
    rise = rise or min(9.2, 1.32 * half) * (0.72 if low else 1.0)
    g = gables_of(name, r)
    for a, b, L in sides([(x0, z0), (x1, z0), (x1, z1), (x0, z1)]):
        n = (-(b[1] - a[1]) / L, (b[0] - a[0]) / L)
        s = ("+x" if n[0] > 0.5 else "-x" if n[0] < -0.5 else "+z" if n[1] > 0 else "-z")
        if s in g:
            continue
        with side(a, b):
            for k, u0, u1 in segments(a, b, L, name):
                if k == "in" or u1 - u0 < 1.0:
                    rect(ST, u0, u1, FOUND, h, WALL); continue
                us = arcade(u0, u1) if k == "cour" else front_wall(u0, u1, h, name in ("north", "pav_ne", "pav_nw") and s == "+z")
                along = (s[1] == "z") == long_x
                if along or name.startswith("pav"):
                    for i, u in enumerate(us):
                        if k == "cour" or (name in ("north",) and s == "+z"):
                            if i % 2 == 0 and not (name in ("south", "north") and abs(a[0] + (b[0] - a[0]) / L * (u + L / 2)) < 11):
                                dormer(u, h, half, rise, "trophy")
                        elif i % (2 if not low else 3) == 1:
                            dormer(u, h, half, rise, "plain")
            cornice(ST, -L / 2 - 0.45, L / 2 + 0.45, h - 0.75, 0.75, 0.45, STONE_L)
    e = 0.45
    E = {s: (0.0 if s in g else e) for s in ("-x", "+x", "-z", "+z")}
    X0, X1, Z0, Z1 = x0 - E["-x"], x1 + E["+x"], z0 - E["-z"], z1 + E["+z"]
    if long_x:
        P, ins = [(X0, Z1), (X1, Z1), (X1, Z0), (X0, Z0)], (0.0 if "-x" in g else half * 0.8, 0.0 if "+x" in g else half * 0.8)
    else:
        P, ins = [(X0, Z0), (X0, Z1), (X1, Z1), (X1, Z0)], (0.0 if "-z" in g else half * 0.8, 0.0 if "+z" in g else half * 0.8)
    hip(SL, P, h, rise, SLATE, ins)
    # lead ridge and chimneys
    c = (z0 + z1) / 2 if long_x else (x0 + x1) / 2
    lo, hi = (x0, x1) if long_x else (z0, z1)
    for i, t in enumerate(bays(lo, hi, 15.0 if not low else 11.0, 6.0)):
        o = 1.9 * (-1) ** i
        x, z = (t, c + o) if long_x else (c + o, t)
        if covered(x, z, name) or math.hypot(x, z - 124) < 14 or abs(x) < 10 and abs(z) < 12:
            continue
        a, b = (0.55, 1.3) if long_x else (1.3, 0.55)
        yb = h + rise * (1 - 1.9 / half) - 1.2
        bx(ST, x - a, x + a, yb, h + rise + 1.7, z - b, z + b, BRICK, "xXzZ"); bx(ST, x - a - 0.12, x + a + 0.12, h + rise + 1.7, h + rise + 2.0, z - b - 0.12, z + b + 0.12, STONE_D, "xXzZYy")


def ranges():
    for name, r in RANGES.items():
        block(name, r)
    for name, r in PAVILIONS.items():
        x0, x1, z0, z1 = r
        block(name, r, H + 0.6, 10.8)
        with at(0, (x0 + x1) / 2, z1):                                         # the middle lucarne with a trophy
            bx(ST, -2.6, 2.6, H + 0.6, H + 4.2, -3.6, 0.1, WALL, "xXZ"); o = op(0, 1.5, H + 1.2, H + 3.7, 0.75)
            flat(GL, shape(o), PANE, 0.13); band(ST, o, 0.3, STONE_L, 0.25)
            pediment(ST, 3.1, H + 4.2, H + 6.0, STONE_L, 0.5, 0.5, 6); up(SL, [(-3.1, H + 4.2, 0.1), (0, H + 6, 0.1), (0, H + 6, -5), (-3.1, H + 4.2, -5)], SLATE); up(SL, [(3.1, H + 4.2, 0.1), (0, H + 6, 0.1), (0, H + 6, -5), (3.1, H + 4.2, -5)], SLATE)
            for s in (-1, 1):
                figure(SC, s * 3.4, H + 0.7, -0.3, 2.4, STONE_L, helmet=True, robe=True, held="spear" if s > 0 else None)
    # the frontispieces in the middle of the long east and west fronts
    for s, x in ((-1, -96.5), (1, 96.8)):
        with at(90 * s, x, 60.0):
            us = [-4.6, 0, 4.6]
            grid(ST, -7.2, 7.2, FOUND, H, [(1.2, 4.5), (5.95, 8.75), (9.9, 12.4), (13.4, 15.3)], [(u, 1.5) for u in us], STONE_L, 0.3, 0.6, glass=PANE, share=0.1)
            for q in (-1, 1):
                rect(ST, *sorted((q * 7.2, q * 7.2)), 0, 0, WALL)
                add(ST, [(q * 7.2, FOUND, 0), (q * 7.2, FOUND, 0.6), (q * 7.2, H, 0.6), (q * 7.2, H, 0)], WALL, (q, 0, 0))
                for u in (2.3, 6.8):
                    pilaster(ST, q * u, 5.4, H - 0.6, 0.8, 0.16, STONE_L, 0.6)
            cornice(ST, -7.7, 7.7, H - 0.75, 0.75, 0.5, STONE_L, 0.6, True)
            with at(0, 0, 0.6):
                pediment(ST, 7.7, H, H + 4.0, STONE_L, 0.5, 0.7, 10)
                shield_(0, H + 1.6, 0.15)
            for q in (-1, 1):
                up(SL, [(q * 7.7, H, 0.6), (0, H + 4.0, 0.6), (0, H + 4.0, -3.4), (q * 7.7, H, -0.2)], SLATE)


def shield_(u, y, w, k=1.0):
    """The arms of France among flags and trophies."""
    ball(SC, u, y, w, 0.85 * k, STONE_L, 7, (0.85, 1.1, 0.35)); ball(SC, u, y + 1.05 * k, w, 0.4 * k, STONE_L, 6, (1.2, 0.7, 0.6))
    for s in (-1, 1):
        for a in (20, 48, 72):
            t = math.radians(a)
            limb(SC, (u + s * 0.6 * k, y - 0.4 * k, w), (u + s * 0.6 * k + s * 2.0 * k * math.sin(t), y - 0.4 * k + 1.7 * k * math.cos(t), w), 0.12 * k, 0.2 * k, SHADE, 4)


# ── The north front ──────────────────────────────────────────────────────────
def frontispiece():
    fr = [p for p in OUTLINE if p[1] > 124.35 and -17.0 < p[0] < 16.7]
    fr = [(-16.8, 124.3)] + fr + [(16.5, 124.3)]
    for a, b, L in sides(fr):
        if (a[1] + b[1]) / 2 < 124.5 or max(abs(a[0]), abs(b[0])) < 10.5:
            continue
        flat_ = abs(a[1] - b[1]) < 0.3 and L > 12
        with side(a, b):
            if not flat_:
                rect(ST, -L / 2, L / 2, FOUND, H, WALL); cornice(ST, -L / 2, L / 2, H - 0.75, 0.75, 0.45, STONE_L); cornice(ST, -L / 2, L / 2, 5.05, 0.35, 0.16, STONE_L)
                if L > 2.2:
                    for y0, y1 in ((6.0, 8.8), (10.2, 13.0)):
                        rect(GL, -0.6, 0.6, y0, y1, PANE, 0.03); band(ST, op(0, 1.2, y0, y1, 0), 0.2, STONE_L, 0.09, foot=True)
                continue
    deck(ST, fr, H, SHADE)
    zf = max(p[1] for p in fr)
    CY, R1, R0 = 16.4, 10.4, 8.1
    with at(0, 0, zf + 0.05):
        door = op(0, 4.2, 0.0, 7.4, 2.1)
        wins = [op(u, w, 9.4, 14.6, 0) for u, w in ((-5.0, 1.7), (0, 2.2), (5.0, 1.7))]
        wall(ST, -10.4, 10.4, FOUND, CY, STONE_L, 0, [door] + wins, n=6)
        recess(ST, door, 1.3, SHADE, (0.30, 0.18, 0.10), n=6); band(ST, door, 0.5, STONE_L, 0.25, n=6); ball(SC, 0, 7.9, 0.3, 0.75, STONE_L, 7, (1, 1.2, 0.6))
        for o in wins:
            recess(ST, o, 0.5, SHADE, PANE, pmat=GL); band(ST, o, 0.3, STONE_L, 0.14, foot=True)
            pediment_(o[0], o[1] + 1.0, 14.95)
            for q in (0.25, 0.5, 0.75):
                rect(SC, o[0] - o[1] / 2, o[0] + o[1] / 2, 9.4 + 5.2 * q, 9.46 + 5.2 * q, (0.75, 0.74, 0.70), -0.46)
        for s in (-1, 1):
            for u in (2.55, 7.4, 9.6):
                pilaster(ST, s * u, 8.4, CY - 0.6, 0.95, 0.28, STONE_L)
            disc(GL, s * 5.4, 6.0, 0.85, PANE, 0.04, 14); ring(ST, s * 5.4, 6.0, 0.85, 1.2, STONE_L, 0.12, 14)
            bx(ST, *sorted((s * 3.6, s * 7.0)), 0, 2.0, 0, 1.5, STONE_L, "xXZY")
            figure(SC, s * 5.2, 2.0, 0.8, 4.0, STONE_L, robe=True, helmet=True, held="spear", shield=s > 0, seg=6)       # Mars and Minerva (Guillaume I Coustou)
            add(ST, [(s * 10.4, FOUND, 0), (s * 10.4, FOUND, -5.8), (s * 10.4, CY, -5.8), (s * 10.4, CY, 0)], WALL, (s, 0, 0))
        cornice(ST, -10.6, 10.6, 7.8 + 0.0, 0.5, 0.2, STONE_L); cornice(ST, -10.7, 10.7, CY - 0.65, 0.9, 0.6, STONE_L, 0, True)
        # the great arch with Louis XIV on horseback between Prudence and Justice
        A = np.linspace(0, math.pi, 25)
        P = lambda r: [(r * math.cos(t), CY + r * math.sin(t)) for t in A]                       # noqa: E731
        flat(ST, P(R0), SHADE, -0.75)
        for r0, r1, w, c in ((R0, R0 + 0.5, 0.0, STONE_L), (R0 + 0.5, R1 - 0.55, -0.12, WALL), (R1 - 0.55, R1, 0.35, STONE_L)):
            strip(ST, P(r0), P(r1), c, w)
        for (a, b), (c, d) in zip(zip(P(R0), P(R0)[1:]), zip(P(R1), P(R1)[1:])):
            add(ST, [(*a, 0), (*b, 0), (*b, -0.75), (*a, -0.75)], SHADE, (-(a[0] + b[0]), -(a[1] + b[1] - 2 * CY), 0))
            up(SL, [(*c, 0.35), (*d, 0.35), (*d, -1.6), (*c, -1.6)], LEAD)
        for t in np.linspace(0.12, math.pi - 0.12, 19):                        # trophies carved round the arch
            r = (R0 + R1) / 2
            ball(SC, r * math.cos(t), CY + r * math.sin(t), 0.0, 0.62, STONE_L, 5, (1, 1, 0.35))
        bx(ST, -4.6, 4.6, CY + 0.25, CY + 1.6, -0.75, 0.1, STONE_L, "xXZY"); horse(SC, 0, CY + 1.6, -0.3, 2.9, STONE_L, 0, 0.8, 6)
        figure(SC, -0.4, CY + 3.2, -0.25, 3.7, STONE_L, held="sword", ll=((0.2, 0.36, 0.1), (0.14, 0.14, 0.12)), rl=((0.1, 0.36, 0.16), (0.02, 0.14, 0.16)), seg=6, flat_z=0.7)
        for s in (-1, 1):
            figure(SC, s * 4.9, CY + 0.3, -0.35, 3.6, STONE_L, robe=True, lean=-14 * s, seg=6, flat_z=0.7)
        # its roof behind
        a = P(R1 - 0.4)
        for c, d in zip(a, a[1:]):
            up(SL, [(*c, -1.6), (*d, -1.6), (*d, -13.0), (*c, -13.0)], SLATE)
        limb(IR, (0, CY + R1, -0.6), (0, CY + R1 + 6.5, -0.6), 0.09, 0.05, (0.75, 0.75, 0.72), 5)
        for i, c in enumerate(((0.10, 0.17, 0.42), (0.92, 0.92, 0.90), (0.72, 0.10, 0.12))):
            for q in (0.0, 0.02):
                add(SC, [(0.05 + i, CY + R1 + 4.5, -0.6 + q), (1.05 + i, CY + R1 + 4.5, -0.6 + q), (1.05 + i, CY + R1 + 6.4, -0.6 + q), (0.05 + i, CY + R1 + 6.4, -0.6 + q)], c, (0, 0, 1 if q else -1))


def pediment_(u, w, y, h=0.7):
    slab(ST, [(u - w / 2, y), (u + w / 2, y), (u, y + h)], 0, 0.35, STONE_L, back=False)


def court_centres():
    """The clock pavilion before the church, with Napoleon in its upper arch, and the passage on the north side."""
    for s, z in ((1, 8.4), (-1, 111.4)):
        with at(0 if s > 0 else 180, 0, z):
            lo = [op(u, 3.0, 0, 6.5, 1.5) for u in (-4.5, 0, 4.5)]; hi = [op(u, 2.9, 8.0, 14.3, 1.45) for u in (-4.5, 0, 4.5)]
            with at(0, 0, 0.95):
                wall(ST, -8.0, 8.0, FOUND, H + 0.8, STONE_L, 0, lo + hi, n=5)
                for o in lo + hi:
                    recess(ST, o, 3.0, SHADE, DEEP, n=5); band(ST, o, 0.3, STONE_L, 0.1, n=5)
                for u in (-4.5, 0, 4.5):
                    balustrade(ST, u - 1.45, u + 1.45, 8.0, 1.0, STONE_L, -0.12, 0.6)
                for u in (-7.3, -2.25, 2.25, 7.3):
                    pilaster(ST, u, 7.6, H - 0.2, 0.85, 0.2, STONE_L); bx(ST, u - 0.45, u + 0.45, 0, 7.0, 0, 0.2, WALL, "xXZ")
                cornice(ST, -8.2, 8.2, 6.95, 0.6, 0.4, STONE_L, 0, True); cornice(ST, -8.4, 8.4, H - 0.1, 0.9, 0.6, STONE_L, 0, True)
                pediment(ST, 8.4, H + 0.8, H + 4.9, STONE_L, 0.6, 0.7, 14)
                if s > 0:
                    disc(SC, 0, H + 2.4, 0.95, (0.93, 0.92, 0.87), 0.14, 18); ring(ST, 0, H + 2.4, 0.95, 1.2, STONE_L, 0.22, 18)
                    bar(IR, (0, H + 2.4), (0.0, H + 3.1), 0.1, IRON, 0.17); bar(IR, (0, H + 2.4), (0.4, H + 2.2), 0.1, IRON, 0.17)
                    figure(IR, 0, 8.6, -1.2, 4.0, (0.20, 0.23, 0.20), robe=False, seg=6); ball(IR, 0, 12.55, -1.2, 0.55, (0.20, 0.23, 0.20), 6, (1.3, 0.5, 0.7))
                    for q in (-1, 1):
                        figure(SC, q * 3.4, H + 1.0, 0.2, 1.9, STONE_L, robe=True, lean=-40 * q, seg=4, flat_z=0.5)
                else:
                    shield_(0, H + 2.3, 0.2)
                for q in (-1, 1):
                    add(ST, [(q * 8.0, FOUND, 0), (q * 8.0, FOUND, -0.95), (q * 8.0, H, -0.95), (q * 8.0, H, 0)], WALL, (q, 0, 0))
                    up(SL, [(q * 8.4, H + 0.8, 0.3), (0, H + 4.9, 0.3), (0, H + 4.9, -5.2), (q * 8.4, H + 0.8, -1.6)], SLATE)


# ── Saint-Louis des Invalides, the soldiers' church ──────────────────────────
def church():
    x0, x1, z0, z1 = NAVE
    for a, b, L in sides([(x0, z0), (x1, z0), (x1, z1), (x0, z1)]):
        with side(a, b):
            if L < 30:
                rect(ST, -L / 2, L / 2, FOUND, 25.8, WALL)
            else:
                us = [(i - 4) * 6.4 for i in range(9)]
                al = [op(u, 3.2, 17.8, 23.6, 1.6) for u in us]
                wall(ST, -L / 2, L / 2, FOUND, 25.8, WALL, 0, al)
                for o in al:
                    recess(ST, o, 0.7, SHADE, PANE, pmat=GL); band(ST, o, 0.3, STONE_L, 0.12)
                    rect(SC, o[0] - 0.05, o[0] + 0.05, 17.8, 23.5, SHADE, -0.65)
                    for y in (19.2, 20.6, 22.0):
                        rect(SC, o[0] - 1.6, o[0] + 1.6, y, y + 0.08, SHADE, -0.66)
                for i in range(10):
                    u = (i - 4.5) * 6.4
                    bx(ST, u - 0.55, u + 0.55, 16.0, 24.7, 0, 0.6, STONE_L, "xXZY")
            cornice(ST, -L / 2 - 0.5, L / 2 + 0.5, 24.8, 1.0, 0.5, STONE_L)
    hip(SL, [(x0 - 0.5, z0 - 0.5), (x0 - 0.5, z1 + 0.5), (x1 + 0.5, z1 + 0.5), (x1 + 0.5, z0 - 0.5)], 25.8, 9.8, SLATE, (6.0, 6.0))
    for ax0, ax1, az0, az1 in AISLES:
        s = 1 if ax1 > x1 else -1
        xo, xi = (ax1, x1) if s > 0 else (ax0, x0)
        a, b = ((xo, az1), (xo, az0)) if s > 0 else ((xo, az0), (xo, az1))
        L = az1 - az0
        with side(a, b):
            us = [(i - 4) * 6.4 for i in range(9)]
            al = [op(u, 2.6, 3.0, 10.6, 1.3) for u in us]
            wall(ST, -L / 2, L / 2, FOUND, 13.0, WALL, 0, al)
            for o in al:
                recess(ST, o, 0.6, SHADE, PANE, pmat=GL); band(ST, o, 0.3, STONE_L, 0.12)
            for i in range(10):
                bx(ST, (i - 4.5) * 6.4 - 0.5, (i - 4.5) * 6.4 + 0.5, FOUND, 11.8, 0, 0.55, STONE_L, "xXZY")
            cornice(ST, -L / 2, L / 2, 12.2, 0.8, 0.45, STONE_L)
        for z, n in ((az0, -1), (az1, 1)):
            add(ST, [(xo, FOUND, z), (xi, FOUND, z), (xi, 16.8, z), (xo, 13.0, z)], WALL, (0, 0, n))
        up(SL, [(xo + 0.45 * s, 12.9, az0), (xo + 0.45 * s, 12.9, az1), (xi, 17.0, az1), (xi, 17.0, az0)], SLATE)
    for x, z in ((-12.1, -64.9), (12.1, -64.7)):                               # the two rotundas at the far end
        lat(ST, [(4.6, FOUND), (4.6, 7.0), (5.0, 7.3), (5.0, 7.8)], WALL, 20, x, z)
        lat(SC, [(5.0, 7.8)] + [(4.8 * math.cos(t), 7.9 + 4.2 * math.sin(t)) for t in np.linspace(0.1, math.pi / 2, 6)], LEAD, 20, x, z)
    for x, z in ((-6.6, -64.7), (7.3, -64.9)):
        prism(SL, 1.6, 1.6, 28.0, 35.0, SLATE, 8, x, z); prism(SL, 1.9, 0.0, 35.0, 38.2, SLATE_D, 8, x, z)


# ── The Dôme des Invalides ───────────────────────────────────────────────────
def tall_window(o, d=0.5, fr=0.35):
    recess(ST, o, d, SHADE, PANE, pmat=GL); band(ST, o, fr, STONE_L, 0.14, foot=True)
    u, w, a, b, r = o
    for q in (-w / 6, w / 6):
        rect(SC, u + q - 0.04, u + q + 0.04, a, b - 0.4 * r, (0.36, 0.38, 0.38), -d + 0.04)
    for y in np.arange(a + 0.9, b - r, 0.9):
        rect(SC, u - w / 2, u + w / 2, y, y + 0.06, (0.36, 0.38, 0.38), -d + 0.035)


def dome_church():
    P = [tuple(p) for p in DOME_BASE]
    for a, b, L in sides(P):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        with side(a, b):
            al = []
            if L > 12:
                al = [op(0, 2.5, 3.6, 10.4, 0), op(0, 2.5, 17.2, 24.2, 0)]
            elif L > 4.4 and abs(m[0]) > 20:
                al = [op(0, 1.9, 3.6, 9.6, 0.95), op(0, 1.9, 17.2, 23.4, 0.95)]
            wall(ST, -L / 2, L / 2, FOUND, 28.0, WALL, 0, al)
            for o in al:
                tall_window(o)
                if L > 12:
                    pediment_(0, 3.9, o[3] + 0.6, 0.9)
            if L > 4.4:
                for s in (-1, 1):
                    pilaster(ST, s * (L / 2 - 0.65), 2.3, 13.2, 1.1, 0.22, STONE_L, order="tuscan"); pilaster(ST, s * (L / 2 - 0.65), 15.6, 27.0, 1.05, 0.2, STONE_L, order="corinthian")
                balustrade(ST, -L / 2, L / 2, 28.4, 1.2, STONE_L, 0.1, 0.75, 0.3)
    mould(ST, P, [(0.35, FOUND), (0.35, 2.0), (0.15, 2.3), (0, 2.3)], [SHADE, STONE_L, STONE_L])
    mould(ST, P, [(0.0, 13.0), (0.2, 13.1), (0.2, 14.0), (0.75, 14.5), (0.75, 14.9), (0.1, 15.1)], [WALL, WALL, SHADE, STONE_L, STONE_L])
    mould(ST, P, [(0.0, 26.6), (0.15, 26.7), (0.15, 27.4), (0.8, 27.9), (0.8, 28.35), (0.0, 28.4)], [WALL, WALL, SHADE, STONE_L, STONE_L])
    deck(SC, P, 28.4, LEAD)
    for q in np.arange(0, 1, 1):
        pass
    for x0, x1, z0, z1 in ((8.3, 24.3, -92.2, -77.7), (-24.6, -8.6, -92.2, -77.7), (8.6, 24.6, -126.2, -111.8), (-24.6, -8.6, -126.2, -111.8)):
        hip(SC, [(x0, z1), (x1, z1), (x1, z0), (x0, z0)], 28.4, 2.2, LEAD)
    for x, z in ((-22.36, -92.59), (22.62, -110.65), (-9.34, -125.44), (22.55, -92.31), (9.75, -125.53), (-22.44, -110.93)):
        lat(ST, [(2.0, 28.4), (2.0, 30.0), (2.3, 30.2), (2.3, 30.5)], WALL, 14, x, z)
        lat(SC, [(2.2, 30.5), (1.9, 31.3), (1.2, 31.9), (0.3, 32.2), (0.12, 33.2), (0, 33.3)], LEAD, 14, x, z)
    for s in (-1, 1):                                                          # pediments of the east and west fronts
        with at(90 * s, s * 27.6, -102.0):
            pediment(ST, 8.0, 28.4, 32.6, STONE_L, 0.7, 0.8, 12); shield_(0, 30.0, 0.2)
            for q in (-1, 1):
                up(SC, [(q * 8, 28.4, 0.6), (0, 32.6, 0.6), (0, 32.6, -10), (q * 8, 28.4, -10)], LEAD)
    south_front()
    drum(); cupola()
    # the lead dome over the choir between the soldiers' church and the Dôme
    lat(ST, [(10.3, 20.0), (10.3, 29.4), (10.7, 29.6), (10.7, 30.0), (10.3, 30.1)], WALL, 32, 0.0, -74.0)
    lat(SC, [(10.2 * math.cos(t), 30.0 + 6.2 * math.sin(t)) for t in np.linspace(0.05, math.pi / 2, 7)], (0.50, 0.52, 0.54), 32, 0.0, -74.0)
    lat(SC, [(0.9, 36.0), (0.8, 37.4), (0.2, 38.2), (0, 39.4)], LEAD, 8, 0, -74.0)


def south_front():
    bx(ST, -15.5, 15.5, FOUND, 2.3, -134.2, -127.0, STONE_L, "xXzY")
    for k in range(7):
        bx(ST, -15.5, 15.5, FOUND, 2.3 - (k + 1) * 0.33, -134.2 - (k + 1) * 0.55, -134.2 - k * 0.55, STONE_L, "xXzY")
    mesh(ST, extrude(ccw(PORTICO), FOUND, 2.3, STONE_L))
    lo = [(20.2, -128.19), (14.52, -128.1), (-20.11, -128.12), (-14.56, -128.19)]
    hi = [(12.15, -131.16), (8.01, -131.16), (6.38, -133.09), (3.78, -133.05), (-3.62, -133.07), (-6.23, -133.09), (-12.41, -131.11), (-7.72, -131.14)]
    for x, z in lo + hi:
        column(ST, x, z, 2.3, 13.1, 0.72, STONE_L, "tuscan", 14)
    for x, z in hi + [(s * a[0], a[1]) for s in (1,) for a in lo]:
        column(ST, x, z, 15.6, 28.2 if (x, z) in hi else 26.8, 0.62, STONE_L, "corinthian", 12, cmat=SC)
    pt = [tuple(p) for p in PORTICO]
    mould(ST, pt, [(0.0, 13.1), (0.1, 13.2), (0.1, 14.0), (0.65, 14.5), (0.65, 14.9), (0.0, 15.0)], [WALL, WALL, SHADE, STONE_L, STONE_L], top=STONE_L)
    mesh(ST, extrude(ccw(PORTICO), 13.05, 13.1, SHADE, bottom=True))
    F = [(-13.4, -127.0), (-13.4, -132.2), (-7.6, -132.2), (-7.6, -134.0), (7.6, -134.0), (7.6, -132.2), (13.4, -132.2), (13.4, -127.0)]
    mould(ST, F, [(0.0, 28.2), (0.1, 28.3), (0.1, 29.4), (0.75, 30.1), (0.75, 30.7), (0.0, 30.8)], [WALL, WALL, SHADE, STONE_L, STONE_L], top=LEAD)
    mesh(ST, extrude(ccw(F), 28.1, 28.2, SHADE, bottom=True)); bx(ST, -13.4, 13.4, 15.0, 15.6, -133.9, -127.0, STONE_L, "xXzY")
    with at(180, 0, -133.6):
        pediment(ST, 9.0, 30.8, 35.2, STONE_L, 0.7, 0.8, 14); shield_(0, 32.5, 0.25, 1.15)
        for q in (-1, 1):
            up(SC, [(q * 9.0, 30.8, 0.4), (0, 35.2, 0.4), (0, 35.2, -6.6), (q * 9.0, 30.8, -6.6)], LEAD)
            figure(SC, q * 10.8, 30.8, -0.5, 3.0, STONE_L, robe=True, seg=6); balustrade(ST, *sorted((q * 9.4, q * 13.3)), 30.8, 1.1, STONE_L, -1.5, 0.6)
    with at(180, 0, -127.1):                                                   # the windows of the side bays
        for q in (-1, 1):
            for y0, y1 in ((4.2, 10.4), (17.6, 24.0)):
                o = op(q * 17.35, 2.4, y0, y1, 0); flat(GL, shape(o), PANE, 0.04); band(ST, o, 0.4, STONE_L, 0.2, foot=True); pediment_(q * 17.35, 3.7, y1 + 0.55, 0.9)
                rect(SC, q * 17.35 - 0.05, q * 17.35 + 0.05, y0, y1, (0.36, 0.38, 0.38), 0.07); rect(SC, q * 17.35 - 1.2, q * 17.35 + 1.2, y0 + 3.8, y0 + 3.9, (0.36, 0.38, 0.38), 0.07)
    with at(180, 0, -129.95):
        door = op(0, 3.8, 2.3, 10.2, 1.9)
        rect(ST, -13.3, 13.3, 2.3, 28.0, WALL, 0.2)
        flat(SC, shape(door), (0.34, 0.24, 0.15), 0.3); band(ST, door, 0.5, STONE_L, 0.5, n=5); flat(AU, shape(op(0, 3.0, 7.2, 9.7, 1.5)), GOLD_D, 0.33)
        w = op(0, 3.4, 17.0, 25.0, 1.7); flat(GL, shape(w), PANE, 0.28); band(ST, w, 0.45, STONE_L, 0.45, foot=True, n=5)
        for q in (-1, 1):                                                      # niches: Saint Louis and Charlemagne below, Virtues above
            for y0, y1, f in ((4.0, 10.2, 4.6), (17.0, 23.0, 3.6)):
                o = op(q * 7.2, 2.4, y0, y1, 1.2); flat(ST, shape(o), DEEP, 0.28); band(ST, o, 0.35, STONE_L, 0.42, foot=True); figure(SC, q * 7.2, y0, 0.7, f, STONE_L, robe=True, helmet=y0 < 10, held="sword" if y0 < 10 else None, seg=6)


def drum():
    lat(SL, [(21.0, 28.4), (16.4, 33.4), (16.2, 33.4)], LEAD, 48, DX, DZ)
    lat(ST, [(16.2, 32.0), (16.2, 34.2), (15.8, 34.4)], WALL, 48, DX, DZ)
    R = 13.3
    h = R * math.tan(math.pi / 12)
    with at(0, DX, DZ):
        for k in range(12):
            with at(30 * k + 15):
                with at(0, 0, R):
                    o = op(0, 2.7, 35.6, 43.0, 0.45)
                    wall(ST, -h, h, 33.4, 46.0, WALL, 0, [o]); tall_window(o, 0.6, 0.4)
                    shield_(0, 44.0, 0.15, 0.6)
                # attic
                with at(0, 0, 13.9):
                    g = 13.9 * math.tan(math.pi / 12)
                    o = op(0, 1.9, 49.0, 53.3, 0.95); wall(ST, -g, g, 46.4, 55.3, WALL, 0, [o]); tall_window(o, 0.5, 0.35)
                    balustrade(ST, -2.6, 2.6, 46.9, 1.3, STONE_L, 1.9, 0.55, 0.3)
            plain = k % 3 == 0
            with at(30 * k):
                d = 14.6 if plain else 15.6
                bx(ST, -1.75, 1.75, 34.2, 45.0, 12.6, d - 0.55, WALL, "xXZ")
                for u in (-0.95, 0.95):
                    column(ST, u, d, 34.3, 44.8, 0.55, STONE_L, "corinthian", 12, cmat=SC)
                bx(ST, -1.95, 1.95, 32.6, 34.3, 12.6, d + 0.85, WALL, "xXZY")
                bx(ST, -1.85, 1.85, 44.8, 45.5, 12.6, d + 0.6, WALL, "xXZy")
                for q0, y0, y1 in ((0.95, 45.5, 45.9), (1.35, 45.9, 46.4)):
                    bx(ST, -1.85 - q0 + 0.6, 1.85 + q0 - 0.6, y0, y1, 12.6, d + q0, STONE_L, "xXZyY")
                bx(ST, -1.9, 1.9, 46.4, 48.3, 12.6, d + 0.5, STONE_L, "xXZY")
                if plain:
                    bx(ST, -0.8, 0.8, 48.3, 54.4, 13.4, 14.6, STONE_L, "xXZ")
                else:                                                          # the scrolled buttresses of the attic
                    pr = [(13.6, 48.3), (16.0, 48.3), (16.1, 49.3), (15.5, 50.1), (15.0, 51.2), (15.0, 52.8), (15.2, 53.8), (13.6, 53.9)]
                    with at(90, 0, 0):
                        slab(ST, [(-p[0], p[1]) for p in pr], -0.6, 0.6, STONE_L)
                    limb(ST, (-0.75, 49.1, 15.5), (0.75, 49.1, 15.5), 0.75, 0.75, SHADE, 8)
                bx(ST, -1.2, 1.2, 53.9, 55.9, 13.4, 15.3, STONE_L, "xXZY")
                lat(SC, [(0.55, 55.9), (0.35, 56.2), (0.3, 56.6), (0.6, 57.2), (0.5, 57.9), (0.25, 58.2), (0.42, 58.6), (0, 59.4)], (0.52, 0.50, 0.46), 7, 0, 14.6)
        lat(ST, [(13.6, 44.9), (14.0, 45.2), (14.0, 45.6), (14.9, 45.9), (14.9, 46.4), (13.6, 46.5)], STONE_L, 60)
        lat(ST, [(14.2, 54.0), (14.6, 54.3), (15.0, 54.7), (15.0, 55.2), (14.5, 55.3), (14.5, 55.9), (14.2, 55.9)], STONE_L, 60)


def cupola():
    R0, Y0, HD = 14.3, 55.7, 16.6
    te = math.acos(3.9 / R0)
    r = lambda t: R0 * math.cos(t)                                              # noqa: E731
    y = lambda t: Y0 + HD * math.sin(t)                                         # noqa: E731
    T = np.linspace(0, te, 13)
    lead = (0.47, 0.45, 0.43)
    with at(0, DX, DZ):
        lat(SC, [(r(t), y(t)) for t in T], lead, 72)
        lat(AU, [(R0 + 0.12, Y0), (R0 + 0.12, Y0 + 1.3), (R0 - 0.1, Y0 + 1.6)], GOLD, 72)
        for k in range(12):
            with at(30 * k):                                                   # the broad gilded ribs, with their studded spine
                for half, d, c in ((0.115, 0.14, GOLD), (0.035, 0.36, GOLD_D)):
                    for t0, t1 in zip(T, T[1:]):
                        q = []
                        for t, s in ((t0, -1), (t0, 1), (t1, 1), (t1, -1)):
                            f = half * (1.0 if half < 0.1 else 1.0 + 0.35 * math.sin(t)); rr = r(t) + d
                            q.append((s * rr * math.sin(f), y(t) + d * 0.6, rr * math.cos(f)))
                        add(AU, q, c, (0, math.sin((t0 + t1) / 2), math.cos((t0 + t1) / 2)))
            with at(30 * k + 15):                                              # helmets, trophies and garlands between them
                for t, a, b, c in ((0.36, 0.40, 0.62, GOLD), (0.50, 0.62, 0.55, GOLD_D), (0.64, 0.42, 0.62, GOLD), (0.82, 0.68, 0.5, GOLD), (0.95, 0.45, 0.45, GOLD_D), (1.06, 0.36, 0.5, GOLD)):
                    ball(AU, 0, y(t), r(t), 1.75, c, 8, (a, b, 0.24))
                q = lambda t, u: (u, y(t), r(t) + 0.22)                         # noqa: E731
                for s in (-1, 1):                                              # crossed flags, wings and ribbons
                    for (t0, u0), (t1, u1), a, b in (((0.40, 0.2), (0.62, 1.5), 0.1, 0.3), ((0.44, 0.1), (0.55, 1.75), 0.1, 0.25), ((0.46, 0.4), (0.33, 1.25), 0.24, 0.06),
                                                     ((0.76, 0.2), (0.95, 1.2), 0.1, 0.28), ((0.78, 0.2), (0.86, 1.5), 0.1, 0.22), ((0.80, 0.4), (0.68, 1.15), 0.22, 0.06)):
                        limb(AU, q(t0, s * u0), q(t1, s * u1), a, b, GOLD if a < 0.2 else GOLD_D, 4)
                rect(GL, -0.28, 0.28, y(0.80) - 0.5, y(0.80) + 0.35, (0.10, 0.10, 0.11), r(0.80) + 0.75)
        yl = y(te)
        # the lantern
        lat(AU, [(4.1, yl - 0.4), (4.5, yl), (3.9, yl + 0.4), (3.7, yl + 2.0)], GOLD_D, 32)
        for k in range(16):
            with at(22.5 * k):
                bx(AU, -0.2, 0.2, yl + 1.2, yl + 2.3, 3.5, 4.6, GOLD, "xXZy")
        lat(AU, [(3.7, yl + 2.2), (4.9, yl + 2.4), (4.9, yl + 2.8), (3.2, yl + 2.85)], GOLD, 32)
        for k in range(32):
            a = 2 * math.pi * k / 32
            bx(AU, 4.75 * math.sin(a) - 0.05, 4.75 * math.sin(a) + 0.05, yl + 2.8, yl + 3.8, 4.75 * math.cos(a) - 0.05, 4.75 * math.cos(a) + 0.05, GOLD_D, "xXzZ")
        lat(AU, [(4.85, yl + 3.8), (4.85, yl + 3.95), (4.65, yl + 3.95), (4.65, yl + 3.8)], GOLD, 32)
        y0, y1 = yl + 2.85, 83.4
        for k in range(4):
            with at(90 * k):
                with at(0, 0, 2.3):
                    o = op(0, 1.9, y0 + 1.0, y1 - 1.6, 0.95); wall(AU, -2.3, 2.3, y0, y1, GOLD, 0, [o]); recess(AU, o, 0.7, GOLD_D, (0.13, 0.13, 0.14), pmat=GL); band(AU, o, 0.25, GOLD, 0.15)
            with at(90 * k + 45):
                for u in (-0.75, 0.75):
                    column(AU, u, 3.45, y0, y1 - 0.1, 0.3, GOLD, "corinthian", 8)
                bx(AU, -1.3, 1.3, y1 - 0.1, y1 + 0.8, 2.0, 4.0, GOLD, "xXZyY")
                figure(AU, 0, y1 + 0.8, 3.4, 3.0, GOLD, robe=True, seg=5)
        lat(AU, [(3.0, y1), (3.5, y1 + 0.3), (3.5, y1 + 0.8), (2.6, y1 + 1.0), (2.2, y1 + 2.6), (1.5, y1 + 3.6), (1.7, y1 + 4.0), (1.3, y1 + 4.4)], GOLD, 24)
        for k in range(8):
            with at(45 * k):
                limb(AU, (0, y1 + 1.0, 2.7), (0, y1 + 4.0, 1.5), 0.25, 0.18, GOLD_D, 4)
        prism(AU, 1.05, 0.14, y1 + 4.3, 101.0, GOLD, 8, caps="")
        for f in (0.2, 0.4, 0.6, 0.8):
            q = 1.05 - 0.91 * f; yy = y1 + 4.3 + f * (101.0 - y1 - 4.3)
            prism(AU, q + 0.12, q + 0.1, yy, yy + 0.25, GOLD_D, 8, caps="tb")
        ball(AU, 0, 101.6, 0, 0.7, GOLD, 10)
        bx(AU, -0.13, 0.13, 102.2, 107.0, -0.13, 0.13, GOLD); bx(AU, -1.35, 1.35, 104.7, 104.98, -0.12, 0.12, GOLD)
        for u, v in ((-1.35, 104.84), (1.35, 104.84), (0, 107.0)):
            ball(AU, u, v, 0, 0.26, GOLD, 5)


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
    mesh("suelo", merge(out))



def gate():
    """The two lodges with the arms of the king and the iron gate between them; the captured cannons of the great court."""
    for L in LODGES:
        xs = [p[0] for p in L]; zs = [p[1] for p in L]
        x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
        q = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
        for a, b, l in sides(q):
            with side(a, b):
                for i in range(8):                                             # rusticated courses
                    bx(ST, -l / 2 - 0.12, l / 2 + 0.12, -1.0 if i == 0 else 0.7 * i, 0.7 * i + 0.6, -0.1, 0.12, WALL, "ZYy")
                rect(ST, -l / 2, l / 2, 0, 5.8, SHADE, 0.0)
                rect(ST, -l / 2 + 1.0, l / 2 - 1.0, 1.4, 4.8, STONE_L, 0.15); shield_(0, 2.7, 0.3, 0.75)
        mould(ST, q, [(0, 5.5), (0.5, 5.8), (0.5, 6.2), (0.1, 6.3), (-1.0, 7.0), (-1.9, 7.3)], [SHADE, STONE_L, STONE_L, STONE_L, STONE_L], top=STONE_L)
        xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
        lat(SC, [(1.1, 7.2), (0.7, 7.6), (0.5, 8.0), (1.0, 8.9), (0.8, 9.6), (0.3, 10.0), (0, 10.9)], STONE_L, 10, xc, zc)
    gx0 = max(p[0] for p in LODGES[0]); gx1 = min(p[0] for p in LODGES[1]); gz = 251.6
    if gx0 > gx1:
        gx0, gx1 = gx1, gx0
    n = int((gx1 - gx0) / 0.32)
    for i in range(n):
        x = gx0 + (i + 0.5) * (gx1 - gx0) / n
        h = 3.5 + 1.6 * max(0, 1 - (x / 3.0) ** 2)
        bx(IR, x - 0.03, x + 0.03, 0.0, h, gz - 0.03, gz + 0.03, IRON, "xXzZ")
    for y in (0.35, 1.5, 3.2):
        bx(IR, gx0, gx1, y, y + 0.09, gz - 0.05, gz + 0.05, IRON)
    for x in (-3.0, 3.0):
        bx(IR, x - 0.22, x + 0.22, 0, 4.6, gz - 0.22, gz + 0.22, IRON); ball(AU, x, 4.9, gz, 0.3, GOLD, 6)
    ball(AU, 0, 5.5, gz, 0.5, GOLD, 6, (1, 1.3, 0.3))
    for s in (-1, 1):                                                          # bronze guns along the galleries of the court
        for z in np.arange(22, 104, 11.0):
            with at(-90 * s, s * 28.0, z):
                limb(IR, (0, 0.75, -1.5), (0, 1.0, 1.5), 0.26, 0.17, (0.24, 0.33, 0.28), 8); bx(IR, -0.3, 0.3, 0, 0.6, -1.0, -0.4, STONE_D, "xXzZY"); bx(IR, -0.3, 0.3, 0, 0.7, 0.4, 1.0, STONE_D, "xXzZY")
    for x, z in ((-20, 262), (20, 262), (-14, 232), (14, 232), (-14, 200), (14, 200), (-14, 168), (14, 168)):
        if z > 255:
            continue
        lat(IR, [(0.35, 0), (0.3, 0.7), (0.12, 1.0), (0.08, 4.6), (0.2, 4.8)], IRON, 6, x, z)
        lat(GL, [(0.17, 4.8), (0.32, 5.5)], (0.80, 0.80, 0.74), 6, x, z); lat(IR, [(0.36, 5.5), (0.1, 5.8), (0, 6.2)], IRON, 6, x, z)


def main():
    global COUR
    COUR = ccw(COURTS[2])
    ranges(); frontispiece(); court_centres(); church(); dome_church(); grounds(); gate()
    save("Q188977", vary=0.09, freq=0.05, plain=("gilt", "water", "slate"))


if __name__ == "__main__":
    main()
