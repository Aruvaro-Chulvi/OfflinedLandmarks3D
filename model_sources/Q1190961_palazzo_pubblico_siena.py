"""
Palazzo Pubblico (Q1190961), Siena, with the Torre del Mangia, the Cappella di Piazza and the Piazza del Campo —
built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monuments: Palazzo Pubblico 1297–1310 (wings raised by Carlo Fontana in 1680), Torre del Mangia 1338–1348
(crown designed by Lippo Memmi), Cappella di Piazza 1352–1376 (top by Antonio Federighi, 1461–1468), the paving
of the Campo 1333–1349, the Fonte Gaia (Jacopo della Quercia 1419; copy by Tito Sarrocchi 1868); all public domain.

What is modelled:
- The Palazzo Pubblico on its OpenStreetMap outline: the concave front with the stone ground floor (Sienese arches),
  the brick upper floors with two rows of three-light windows, the raised central body with its top floor, the
  bronze disc of the IHS, the corbelled arches, Guelph merlons and the two bell gables, the lower wings (the west
  one a floor higher), the rear wings round the Cortile del Podestà going down the slope to the Piazza del Mercato.
- The Torre del Mangia: the slender brick shaft with its clock, the white travertine crown on tall machicolations
  with its gallery and merlons, the belfry with its arches and its own corbelled, crenellated top, the iron cage of
  the bell and the vane.
- The Cappella di Piazza at the foot of the tower: marble corner piers, round arches, entablature, low roof.
- The Piazza del Campo: the shell of brick (one surface sloping to the Gavinone, the drain in front of the palazzo)
  cut into nine sectors by eight travertine strips and edged by a travertine band, its bollards, the stone ring
  street round it, the Fonte Gaia at the top with its fence.
- The ring of palazzi round the Campo (OpenStreetMap outlines, clipped about 40 m from the square), divided into
  separate houses with their arcades, windows, shutters and tiled roofs, standing on the slope of the Campo; Palazzo
  Sansedoni with its merlons and its tower stump; the awnings and tables of the cafés, people on the paving.
- Corrected on photographs: the front has bays of 3 + 4 + 3 windows and a bell gable at each corner of the central
  body; the Loggia dei Nove opens to the valley at the back.
Not modelled: the rest of the city, the streets that enter the Campo (the terrain shows them), the interiors.

Measurements (see meta.json for the sources):
- Plans: OpenStreetMap (© OpenStreetMap contributors, ODbL), embedded below as metres east/north of the centroid of
  relation 3757203 (43.3179862, 11.3322832).
- Heights: OSM building:parts (central body 30 m with merlons to 33.5 m, wings 25 m), the tower 88 m to the top of
  the belfry (Wikipedia; 102 m with the lightning rod). On the frontal Commons photos «Palazzo Pubblico (Siena)
  facade.jpg» and «Torre del Mangia-Palazzo Pubblico-Piazza del Campo (Siena).jpg», scaled by the 33.5 m of the
  central body and by the 9.9 m width of the tower (±5 %): stone ground floor to 8 m, windows 8.3–12 m and
  16.2–19.9 m, east wing merlons to 22.5 m, west wing to 25.6 m, IHS disc Ø 4 m centred at 26.2 m, bell gables to
  37.4 m; the tower shaft to 63.5 m, machicolations to 69.5 m, gallery merlons 75.6 m, belfry 75.6–88 m, the clock
  (Ø 4.2 m) at 29.5 m.
- The Campo falls about 4.5 m (15 ft, English Wikipedia) from its upper rim to the Gavinone: the surface here is a
  cone round the Gavinone, 5.5 cm per metre, gentler towards the palazzo. y = 0 is the ring street in front of the
  middle of the palazzo (meta.json "ground_at"). The rear of the palazzo and the outer sides of the ring of palazzi
  go down to the terrain of tools/terrain.py (models/Q1190961/terrain.json).

Axes (docs/MODEL_SPEC.md): +Y up, the front of the palazzo faces +Z (heading 318.3°, square to the chord of the OSM
façade from the west corner to the tower), +X points to 228.3° (south-west, along the front towards the west
wing). Origin on the ground at the centroid of the OSM outline of the palazzo (relation 3757203).

    python model_sources/Q1190961_palazzo_pubblico_siena.py   -> models/Q1190961/model.glb
"""
from __future__ import annotations

import math
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import offset  # noqa: E402
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, deck, flat, grow, lat, limb, op, rect, save, up  # noqa: E402
from townkit import area, axes, ccw, chimney, clip, convex_pieces, corbel_band, in_poly, on_ring, roofed, simplify, split_houses, tile_colour  # noqa: E402
from review_ground import load_terrain  # noqa: E402

QID = "Q1190961"
HEADING = 318.3
C3 = lambda *c: np.array(c, float)                              # noqa: E731

# ── Colours ──────────────────────────────────────────────────────────────────
BRICK, TILE = C3(0.66, 0.435, 0.33), C3(0.61, 0.485, 0.385)
STONE_, TRAV, MARB = C3(0.68, 0.66, 0.61), C3(0.84, 0.81, 0.74), C3(0.88, 0.86, 0.81)     # grey stone, travertine, marble
CAMPO_, PAVE_ = C3(0.72, 0.52, 0.42), C3(0.55, 0.53, 0.50)       # the bricks of the shell; the slabs of the ring street
GLASS_, WOOD, IRON = C3(0.17, 0.16, 0.16), C3(0.30, 0.22, 0.16), C3(0.15, 0.15, 0.16)
BLUE_, GOLD = C3(0.14, 0.22, 0.42), C3(0.80, 0.64, 0.28)

# ── OpenStreetMap data (© OpenStreetMap contributors, ODbL): metres east/north of the palazzo centroid ──
PALAZZO_EN = [(-17.43,-20.34),(3.44,-1.31),(6.37,1.89),(15.00,-4.86),(14.06,-5.61),(38.20,-33.86),(37.17,-34.89),(37.98,-35.98),(39.03,-37.20),(40.21,-36.03),(41.84,-37.77),(43.27,-36.60),(42.62,-35.78),(52.81,-26.39),(52.02,-25.71),(52.12,-22.89),(52.13,-20.64),(53.65,-19.09),(28.56,11.22),(-6.99,39.59),(-22.64,20.34),(-37.09,7.69),(-50.83,0.50),(-33.38,-29.79),(-30.02,-27.80)]    # relation 3757203 outer, way 275933880
COURT_EN = [(-6.36,18.91),(3.95,10.60),(9.01,17.12),(-1.25,25.39)]    # Cortile del Podestà, inner way 45457889
CENTRAL_EN = [(-21.24,22.16),(-21.84,21.62),(-35.98,8.71),(-37.09,7.69),(-32.23,0.65),(-26.80,-6.78),(-9.23,10.31),(-15.37,16.38),(-20.86,21.80)]    # central body, building:part way 252463694 (height 30, merlons to 33.5)
WING_W_EN = [(-50.84,0.50),(-45.99,-7.31),(-32.23,0.65),(-36.37,6.67),(-37.09,7.69)]    # west wing, building:part way 252476130 (height 25)
WING_E_EN = [(-15.37,16.38),(-7.50,26.85),(-13.56,31.68),(-13.78,31.86),(-14.39,31.08),(-21.24,22.16),(-20.86,21.80),(-20.75,21.69)]    # east wing, building:part way 252476138 (height 25)
TOWER_EN = [(-7.07,40.21),(-5.64,39.07),(-4.94,38.53),(-3.98,37.77),(-3.28,37.20),(-2.45,36.55),(-1.68,35.95),(-0.69,35.15),(-1.40,34.21),(-2.24,33.08),(-3.07,31.98),(-3.97,30.78),(-4.93,29.50),(-5.83,28.30),(-6.65,27.22),(-7.76,28.07),(-8.24,28.44),(-9.02,29.05),(-10.16,29.93),(-11.10,30.66),(-11.88,31.26),(-13.14,32.25),(-12.00,33.75),(-10.86,35.24),(-10.16,36.17),(-9.58,36.92),(-8.87,37.86),(-8.19,38.75)]    # Torre del Mangia, way 265416598 (height 88)
BELFRY_EN = [(-7.09,30.36),(-7.81,30.90),(-8.36,31.34),(-9.05,31.87),(-9.61,32.28),(-10.08,32.65),(-9.56,33.33),(-8.88,34.21),(-8.05,35.29),(-7.28,36.29),(-6.69,37.06),(-6.07,36.58),(-5.57,36.20),(-4.88,35.67),(-4.41,35.30),(-3.70,34.77),(-4.16,34.16),(-4.97,33.11),(-5.79,32.04),(-6.57,31.02)]    # belfry, building:part way 252463686
CHAPEL_EN = [(-12.60,32.23),(-18.13,36.49),(-16.89,38.09),(-16.68,37.93),(-13.38,42.20),(-13.49,42.29),(-12.31,43.83),(-6.92,39.67),(-6.99,39.59),(-7.84,38.47),(-8.51,37.59),(-9.22,36.68),(-9.81,35.90),(-10.52,34.97),(-11.65,33.48),(-12.44,32.44),(-12.53,32.33)]    # Cappella di Piazza, way 252463679 (height 12)
FONTE_EN = [(-77.96,81.24),(-70.34,87.31),(-67.52,83.76),(-75.14,77.69)]    # Fonte Gaia, way 231064592
FONTE_FENCE_EN = [(-70.09,90.10),(-65.48,84.12),(-76.52,75.26),(-81.03,81.40)]    # fence of the Fonte Gaia, way 252499820 (0.9 m)
CAMPO_EN = [(-122.12,50.19),(-112.83,38.09),(-109.93,33.31),(-102.63,21.28),(-100.82,18.30),(-95.37,8.46),(-92.01,0.24),(-90.99,-2.23),(-90.69,-3.33),(-89.41,-8.02),(-88.46,-11.47),(-87.59,-14.62),(-82.55,-12.50),(-77.06,-14.04),(-53.68,-3.57),(-50.84,0.50),(-37.09,7.69),(-21.84,21.62),(-21.24,22.16),(-14.39,31.08),(-13.78,31.86),(-12.53,32.33),(-17.75,36.38),(-14.55,40.42),(-13.86,41.31),(-12.11,43.53),(-6.99,39.59),(-4.35,41.41),(-3.73,42.39),(-2.58,42.49),(4.78,50.64),(5.69,49.90),(14.02,60.38),(18.59,66.49),(23.84,69.83),(25.89,85.70),(22.22,87.09),(22.04,86.51),(20.90,86.92),(16.87,87.60),(3.17,93.81),(-8.96,102.02),(-9.84,102.68),(-10.23,101.99),(-15.41,105.63),(-15.20,106.30),(-25.13,111.39),(-31.75,114.89),(-34.36,115.57),(-40.29,115.84),(-46.34,115.73),(-52.23,114.84),(-63.83,111.50),(-72.37,104.66),(-72.92,105.19),(-73.89,104.60),(-75.42,103.27),(-74.99,102.66),(-91.29,88.37),(-92.78,87.09),(-94.09,85.96),(-94.28,86.22),(-103.17,78.03),(-110.17,69.50),(-109.44,68.91),(-113.31,62.59),(-114.29,63.22),(-119.69,54.77)]    # Il Campo, relation 5965021 outer way 8678780 (building line round the square)
TRACK_EN = [(-58.13,5.30),(-51.18,9.57),(-47.55,12.00),(-44.29,14.42),(-39.63,18.31),(-35.04,22.63),(-12.07,46.97),(9.99,67.75),(12.26,70.28),(14.16,72.81),(15.64,76.73),(16.51,79.76),(9.67,83.86),(3.86,87.25),(-11.37,96.77),(-17.87,100.68),(-24.90,104.67),(-28.76,106.52),(-31.91,107.72),(-35.26,108.55),(-41.13,108.58),(-45.12,108.25),(-48.36,107.55),(-53.03,106.32),(-59.25,104.03),(-65.22,101.32),(-69.66,98.40),(-88.18,82.52),(-93.00,77.77),(-97.45,73.01),(-101.46,67.88),(-103.13,65.22),(-104.52,62.75),(-105.58,60.47),(-106.26,58.19),(-106.53,56.33),(-106.66,52.65),(-105.84,47.28),(-104.20,41.89),(-102.24,37.83),(-100.06,33.69),(-82.58,1.83),(-78.08,-6.13)]    # the ring lane round the shell: ways 306149952, 981959990, 28466589, 992782218, 1226927859, 981959991
GAVINONE_EN = (-36.45,31.83)    # the drain where the nine sectors meet, node 11233684885
RING = [    # (osm id, name, height tag, outline, courtyards); clipped to about 40 m round the Campo
    ('way/418895854', 'Palazzo Arditi', '35', [(-106.41,99.83),(-100.45,92.96),(-94.28,86.22),(-103.17,78.03),(-110.17,69.50),(-109.44,68.91),(-113.31,62.59),(-114.29,63.22),(-119.69,54.77),(-134.82,58.98),(-132.42,66.38),(-129.85,73.06),(-121.28,86.26)], []),
    ('way/418938128', 'Ex Chiesa di San Paolo', '29', [(-76.66,112.97),(-78.20,112.05),(-78.81,111.69),(-79.92,111.02),(-97.04,95.78),(-98.83,94.34),(-100.45,92.96),(-94.28,86.22),(-94.09,85.96),(-92.78,87.09),(-91.29,88.37),(-74.99,102.66),(-75.42,103.27),(-73.89,104.60),(-72.92,105.19)], []),
    ('way/742479614', 'Palazzo Chigi Zondadari', '30', [(0.28,131.66),(-1.28,125.70),(-4.93,111.68),(-6.86,112.17),(-8.43,112.57),(-9.84,102.68),(-8.96,102.02),(3.17,93.81),(16.87,87.60),(27.59,124.09),(0.33,132.13)], []),
    ('way/742479615', 'Palazzo Sansedoni', '30', [(-4.71,132.51),(-5.82,126.19),(-8.43,112.57),(-9.84,102.68),(-10.23,101.99),(-15.41,105.63),(-15.20,106.30),(-25.13,111.39),(-31.75,114.89),(-34.36,115.57),(-40.29,115.84),(-46.34,115.73),(-52.23,114.84),(-63.83,111.50),(-68.49,120.08),(-71.62,123.40),(-74.82,121.54),(-77.34,126.74),(-72.09,127.91),(-49.55,132.75),(-41.23,134.35),(-37.71,134.35),(-36.05,134.37),(-34.74,134.35),(-16.49,134.28)], []),
    ('way/1183399153', '', '31', [(-18.30,120.28),(-19.64,113.57),(-13.19,112.28),(-11.86,118.99),(-17.49,120.11)], []),
    ('way/1183399154', '', '39', [(-46.51,116.55),(-48.20,122.63),(-41.44,123.43),(-40.19,117.36)], []),
    ('way/1293035759', 'Palazzo Giovannini', None, [(-136.38,49.30),(-131.65,23.87),(-109.93,33.31),(-112.83,38.09),(-122.12,50.19)], []),
    ('way/1293035760', '', None, [(-131.65,23.87),(-128.15,7.50),(-126.58,8.08),(-118.16,11.11),(-115.91,11.94),(-117.09,14.46),(-111.01,17.33),(-102.63,21.28),(-109.93,33.31)], []),
    ('way/1293035765', '', None, [(-100.24,-24.09),(-96.71,-22.90),(-97.15,-20.62),(-92.75,-19.41),(-94.16,-13.34),(-88.46,-11.47),(-89.41,-8.02),(-90.69,-3.33),(-95.23,-5.43),(-109.78,-12.18),(-107.36,-18.32),(-102.36,-17.47)], []),
    ('way/1293035766', '', None, [(-112.12,-8.34),(-97.02,-1.89),(-92.01,0.24),(-95.37,8.46),(-100.82,18.30),(-102.63,21.28),(-111.01,17.33),(-106.69,7.65),(-107.73,7.08),(-105.65,2.64),(-109.57,2.16),(-108.86,-0.72),(-113.44,-2.33)], []),
    ('way/1293035767', '', None, [(-87.59,-14.62),(-88.46,-11.47),(-94.16,-13.34),(-92.75,-19.41),(-97.15,-20.62),(-96.71,-22.90),(-94.85,-28.58),(-78.39,-24.29),(-82.55,-12.50)], []),
    ('way/1293452154', '', None, [(-97.02,-1.89),(-95.95,-4.54),(-95.23,-5.43),(-90.69,-3.33),(-90.99,-2.23),(-92.01,0.24)], []),
    ('way/1296816076', '', None, [(-77.06,-14.04),(-71.09,-24.48),(-70.75,-27.23),(-72.59,-27.83),(-72.40,-29.04),(-56.92,-30.35),(-57.89,-25.46),(-60.61,-19.97),(-55.67,-17.56),(-48.44,-14.03),(-49.77,-11.38),(-53.68,-3.57)], []),
    ('way/1306637791', 'Palazzo Stafi', None, [(-80.76,116.51),(-78.20,112.05),(-76.66,112.97),(-72.92,105.19),(-72.37,104.66),(-63.83,111.50),(-68.49,120.08),(-71.62,123.40),(-74.82,121.54),(-74.12,119.90)], []),
    ('relation/349911', 'Palazzo Piccolomini', None, [(68.68,104.65),(36.61,119.78),(21.88,87.81),(21.31,88.06),(20.90,86.92),(22.04,86.51),(22.22,87.09),(25.89,85.70),(23.84,69.83),(33.40,66.96),(45.43,63.77),(49.06,63.13),(48.98,62.71),(54.92,61.73),(63.04,61.12)], [[(44.33,100.59),(41.31,93.31),(36.72,95.61),(32.06,85.46),(51.45,76.51),(56.22,85.93),(51.36,88.24),(55.04,95.52)]]),
    ('relation/350071', '', None, [(61.89,52.21),(62.48,56.82),(61.87,57.01),(47.19,58.23),(37.13,60.03),(18.59,66.49),(14.02,60.38),(5.69,49.90),(4.78,50.64),(-2.58,42.49),(-3.73,42.39),(-4.35,41.41),(-2.58,39.96),(-1.93,40.70),(-1.04,39.99),(1.15,38.31),(3.35,36.61),(4.25,35.92),(3.89,35.44),(5.77,34.02),(9.08,31.50),(10.28,30.59),(10.61,31.09),(13.30,30.23),(15.98,29.38),(18.34,28.23),(20.70,27.07),(23.07,25.93),(25.50,24.38),(27.55,22.88),(30.57,19.94),(31.55,19.11),(34.84,22.50),(41.44,29.75),(38.75,30.99),(39.24,33.14),(33.65,35.18),(35.13,38.45),(32.27,39.85),(28.74,40.98),(29.89,43.61),(28.01,44.56),(29.97,48.59),(31.54,48.00),(30.02,44.74),(39.84,39.84),(39.83,39.03),(43.28,37.23),(42.71,35.34),(45.46,34.17)], []),
]

# ── From OpenStreetMap to model axes ────────────────────────────────────────
_h = math.radians(HEADING)
_xa = math.radians(HEADING - 90)
SX, CX, SH, CH = math.sin(_xa), math.cos(_xa), math.sin(_h), math.cos(_h)


def tf(e, n):
    return (e * SX + n * CX, e * SH + n * CH)


def TF(pts):
    return [tf(*p) for p in pts]


def to_en(x, z):
    return (x * SX + z * SH, x * CX + z * CH)


# ── Ground: the terrain, and the designed surface of the Campo ─────────────
_T, _AT = load_terrain(ROOT / "models" / QID)
GX, GZ = tf(*GAVINONE_EN)
SLOPE = 0.055


def _campo_raw(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float)
    dx, dz = x - GX, z - GZ
    r = np.hypot(dx, dz)
    c = np.where(r > 1e-6, -dz / np.maximum(r, 1e-6), 0.0)          # cosine of the angle towards the palazzo (−z)
    return SLOPE * r * (0.675 - 0.325 * c)


def _front_mid():
    a, b = np.array(tf(-37.09, 7.69)), np.array(tf(-21.24, 22.16))
    m = (a + b) / 2
    return float(m[0]), float(m[1]) + 6.0


GROUND_AT = _front_mid()
_C0 = float(_campo_raw(*GROUND_AT))
_e0, _n0 = to_en(*GROUND_AT)
G0 = float(_AT(_e0, _n0))


def LV(x, z):
    """Level of the Campo (model y) at model x/z."""
    return _campo_raw(x, z) - _C0


def TG(x, z):
    """Terrain (model y) at model x/z."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    e, n = to_en(x, z)
    return _AT(e, n) - G0


# ── Pieces ───────────────────────────────────────────────────────────────────
Y_STONE = 7.8
W1, W2 = (8.2, 12.3), (16.7, 20.9)                              # sill and apex of the two rows of three-light windows
BALZ = C3(0.16, 0.15, 0.15)


def sienese(u, y0, ap, w, br, lights=3, w0=0.0, mould=True):
    """A Sienese window: a pointed relieving arch, a pale tympanum with the shield of the city, slender columns between lights."""
    o = op(u, w, y0, ap)
    if mould:
        band("ladrillo", o, 0.26, br * 1.14, w0 + 0.07, n=4)
    ys = ap - 0.8 * w
    flat("marmol", A.shape(o, 0, 4), TRAV * 0.93, w0 + 0.03)
    s = w / lights
    for i in range(lights):
        flat("glass", A.shape(op(u - w / 2 + (i + 0.5) * s, s * 0.76, y0, ys + 0.42, s * 0.55), 0, 2), GLASS_, w0 + 0.06)
    for i in range(1, lights):
        x = u - w / 2 + i * s
        bx("marmol", x - 0.07, x + 0.07, y0, ys - 0.1, w0 + 0.05, w0 + 0.2, MARB, "xXZ")
        bx("marmol", x - 0.13, x + 0.13, ys - 0.1, ys + 0.1, w0 + 0.05, w0 + 0.24, MARB, "xXZYy")
    if w > 1.9:                                                 # the balzana: white over black
        flat("glass", [(u - 0.2, ap - 0.95), (u, ap - 1.25), (u + 0.2, ap - 0.95)], BALZ, w0 + 0.08)
    bx("marmol", u - w / 2 - 0.2, u + w / 2 + 0.2, y0 - 0.16, y0, w0, w0 + 0.16, TRAV, "xXZYy")


def sienese_door(u, st, door, y0=0.0):
    """The arches of the ground floor: a pointed arch in relief over a segmental doorway."""
    o = op(u, 2.35, y0 - 0.4, 5.9)
    band("sillares", o, 0.42, st * 1.13, 0.10, n=5)
    ys = 5.9 - 0.8 * 2.35
    flat("sillares", A.shape(op(u, 2.35, ys - 0.3, 5.9), 0, 5), st * 0.92, 0.03)
    d = op(u, 2.05, y0 - 0.4 if door else y0 + 1.1, 3.75, 0.4)
    flat("glass", A.shape(d, 0, 3), WOOD * 0.9 if door else GLASS_, 0.05)
    band("sillares", d, 0.32, st * 1.17, 0.13, n=3)
    flat("glass", [(u - 0.22, 5.1), (u, 4.75), (u + 0.22, 5.1)], BALZ, 0.06)
    flat("marmol", [(u - 0.22, 5.1), (u + 0.22, 5.1), (u + 0.22, 5.4), (u - 0.22, 5.4)], MARB, 0.06)
    if not door:
        for k in np.linspace(-0.75, 0.75, 6):
            rect("hierro", u + k - 0.03, u + k + 0.03, y0 + 1.1, 3.6, IRON, 0.09)


def arch_row(L, y0, y1, c, step=1.05, w=0.0, d=0.22):
    """A course of little blind arches on corbels, standing out by d."""
    n = max(1, int(round(L / step)))
    s = L / n
    r = s / 2 - 0.1
    for i in range(n):
        k = -L / 2 + (i + 0.5) * s
        Q = [(k + r * math.cos(t), y0 + 0.35 + r * math.sin(t)) for t in np.linspace(0, math.pi, 5)]
        Q = [(k + s / 2, y0 + 0.35)] + Q + [(k - s / 2, y0 + 0.35)]
        T = [(k + s / 2, y1), (k + r, y1)] + [(q[0], y1) for q in Q[2:-2]] + [(k - r, y1), (k - s / 2, y1)]
        A.strip("ladrillo", Q, T, c * 1.06, w + d)
        bx("ladrillo", k - s / 2 - 0.1, k - s / 2 + 0.1, y0, y0 + 0.4, w, w + d, c * 1.02, "xXZy")
        rect("ladrillo", k - r, k + r, y0 + 0.1, y0 + 0.35 + r, c * 0.72, w + 0.01)
    bx("ladrillo", -L / 2, L / 2, y1, y1 + 0.16, w, w + d + 0.06, c * 1.1, "xXZYy")


def putlogs(L, y0, y1, r, du=2.6, dy=2.2, keep=0.7, avoid=()):
    for y in np.arange(y0, y1, dy):
        for u in np.arange(-L / 2 + du / 2, L / 2, du):
            q = u + r.uniform(-0.25, 0.25)
            if r.random() < keep and not any(a < y < b for a, b in avoid):
                rect("glass", q - 0.09, q + 0.09, y, y + 0.18, BRICK * 0.42, 0.02)


def bell_gable(s0, s1, y, c):
    """The little open bell gables on the corners of the central body."""
    m = (s0 + s1) / 2
    o = op(m, (s1 - s0) * 0.44, y + 0.4, y + 3.0, (s1 - s0) * 0.22)
    A.wall("ladrillo", s0, s1, y, y + 3.6, c, 0.5, [o], 4)
    with at(180, 0, -0.6):
        A.wall("ladrillo", -s1, -s0, y, y + 3.6, c * 0.95, 0.0, [op(-m, o[1], o[2], o[3], o[4])], 4)
    A.recess("ladrillo", o, 1.1, c * 0.8, None, 0.5, pane=False, n=4)
    for x, f in ((s0, -1), (s1, 1)):
        add("ladrillo", [(x, y, -0.6), (x, y, 0.5), (x, y + 3.6, 0.5), (x, y + 3.6, -0.6)], c, (f, 0, 0))
    lat("bronce", [(0.42, y + 1.3), (0.33, y + 1.6), (0.22, y + 2.1), (0, y + 2.25)], (0.36, 0.30, 0.20), 7, m, -0.05)
    bx("ladrillo", s0 - 0.2, s1 + 0.2, y + 3.6, y + 4.0, -0.8, 0.7, c * 1.06)
    A.merlons("ladrillo", s0 - 0.2, s1 + 0.2, y + 4.0, 1.15, 0.75, 0.6, 0.5, c, 0.7)
    A.merlons("ladrillo", s0 - 0.2, s1 + 0.2, y + 4.0, 1.15, 0.75, 0.6, 0.5, c, -0.3)
    limb("hierro", (m, y + 4.0, 0), (m, y + 6.6, 0), 0.04, 0.03, IRON, 4)


# ── The Palazzo Pubblico ─────────────────────────────────────────────────────
Y_W, Y_C, Y_E = 23.0, 30.0, 20.6                                 # where the corbelled arches of the crowns start


def seen(P, others):
    """The sides of a block that do not touch another block."""
    for a, b, L in A.sides(P):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        yield a, b, L, not any(on_ring(m, [o], 0.6) or in_poly(m[0], m[1], o) for o in others)


def low_of(P):
    P = np.asarray(P)
    return min(float(np.min(TG(P[:, 0], P[:, 1]))), 0.0) - 4.0


def palazzo():
    r = np.random.default_rng(1297)
    W, C, E = (simplify(TF(q)) for q in (WING_W_EN, CENTRAL_EN, WING_E_EN))
    TW = ccw(TF(TOWER4))
    court = ccw(TF(COURT_EN))
    R1a = ccw(TF([(-26.80, -6.78), (-32.23, .65), (-45.99, -7.31), (-33.38, -29.79), (-30.02, -27.8), (-17.43, -20.34)]))
    R1b = ccw(TF([(-9.23, 10.31), (-26.8, -6.78), (-17.43, -20.34), (3.44, -1.31)]))
    R2 = ccw(TF([(-15.37, 16.38), (-9.23, 10.31), (3.44, -1.31), (6.37, 1.89), (15, -4.86), (28.56, 11.22), (-0.69, 35.15), (-6.65, 27.22), (-7.5, 26.85)]))
    R3 = ccw(TF([(15, -4.86), (38.2, -33.86), (40.21, -36.03), (43.27, -36.6), (52.81, -26.39), (53.65, -19.09), (28.56, 11.22)]))
    ALL = {"W": W, "C": C, "E": E, "T": TW, "a": R1a, "b": R1b, "2": R2, "3": R3}
    br = BRICK
    # the three blocks of the front above the wings, and what shows of them behind
    for k, P, top in (("W", W, Y_W), ("C", C, Y_C), ("E", E, Y_E)):
        for a, b, L, free in seen(P, [q for j, q in ALL.items() if j != k]):
            with A.side(a, b):
                if free and L > 7:
                    continue                                    # the front, below
                rect("ladrillo", -L / 2, L / 2, low_of([a, b]) if free else 14.0, top + 0.5, br * r.uniform(0.96, 1.03))
                if k == "C" and L > 5:                          # the flanks of the central body over the wings and roofs
                    for u in (-L / 4, L / 4):
                        flat("glass", A.shape(op(u, 1.0, 24.8, 27.2, 0.5), 0, 3), GLASS_, 0.04)
                        band("ladrillo", op(u, 1.0, 24.8, 27.2, 0.5), 0.25, br * 1.12, 0.05, n=3)
                    putlogs(L, 24.0, 29, r)
                elif free and L > 3:
                    sienese(0, *W1, 2.0, br)
                    sienese(0, *W2, 2.0, br)
    corbel_band(C, 31.6, 0.55, br * 1.02, "ladrillo", step=1.0, h=1.6, merl=1.35, wd=1.1, gap=0.95, floor=31.4)
    corbel_band(W, 23.9, 0.4, br * 1.02, "ladrillo", step=1.0, h=0.9, merl=1.25, wd=1.1, gap=0.95, floor=23.7)
    corbel_band(E, 20.9, 0.4, br * 1.02, "ladrillo", step=1.0, h=0.9, merl=1.25, wd=1.1, gap=0.95, floor=20.7)
    # the front on the Campo, from the tower to the west corner
    pts = TF([(-13.78, 31.86), (-21.24, 22.16), (-37.09, 7.69), (-50.84, 0.50)])
    for (a, b), bays_, top, name in zip(zip(pts, pts[1:]), (3, 4, 3), (Y_E, Y_C, Y_W), "ECW"):
        L = math.dist(a, b)
        with A.side(a, b):
            y = -4.0
            while y < Y_STONE - 0.01:                           # the grey stone, in broad courses
                t = min(y + r.uniform(0.9, 1.5) if y >= 0 else 0.0, Y_STONE)
                rect("sillares", -L / 2, L / 2, y, t, STONE_ * r.uniform(0.94, 1.05), 0.0)
                y = t
            for y0, y1, k in ((Y_STONE, 14.2, 0.98), (14.2, 16.2, 1.04), (16.2, top + 0.6, 1.0)):
                rect("ladrillo", -L / 2, L / 2, y0, min(y1, top + 0.6), br * k, 0.0)
            s = L / bays_
            us = [-L / 2 + (i + 0.5) * s for i in range(bays_)]
            for i, u in enumerate(us):
                sienese_door(u, STONE_, (name, i) in (("E", 1), ("E", 2), ("C", 0), ("C", 3), ("W", 1)))
                sienese(u, *W1, 2.3, br)
                sienese(u, *W2, 2.25, br)
            for q in range(bays_ + 1):                          # iron rings and torch holders between the doors
                u = min(max(-L / 2 + q * s, -L / 2 + 0.4), L / 2 - 0.4)
                bx("hierro", u - 0.05, u + 0.05, 2.6, 3.1, 0, 0.3, IRON, "xXZYy")
            for y, h, d in ((Y_STONE, 0.24, 0.2), (13.8, 0.2, 0.16)) + (((23.4, 0.22, 0.16),) if name == "C" else ()):
                bx("marmol", -L / 2, L / 2, y, y + h, 0, d, TRAV * 0.95, "ZYy")
            for y in (10.6, 19.2):                              # the slim string at the springing of the windows
                ed = [-L / 2] + [u + q * 1.45 for u in us for q in (-1, 1)] + [L / 2]
                for u0, u1 in zip(ed[::2], ed[1::2]):
                    bx("marmol", u0, u1, y, y + 0.1, 0, 0.09, TRAV * 0.85, "ZY")
            if name != "C":                                     # the first crown of the wings, below the storey added in 1680
                arch_row(L, 14.5, 15.6, br)
            putlogs(L, 12.9, top - 0.6, r, 2.1, 1.75, 0.75, [(16.2, 21.4)])
            if name == "C":
                for u, y, k in ((0, 13.0, 1.5), (-s, 13.1, 0.9), (s, 13.1, 0.9)):        # the Medici arms and their two neighbours
                    flat("sillares", [(u - 0.45 * k, y + 1.0 * k), (u - 0.5 * k, y - 0.2 * k), (u, y - 1.0 * k), (u + 0.5 * k, y - 0.2 * k), (u + 0.45 * k, y + 1.0 * k)], STONE_ * 0.62, 0.2)
                    A.prism("sillares", 0.3 * k, 0.12 * k, y + 1.0 * k, y + 1.5 * k, STONE_ * 0.6, 6, u, 0.15)
                    for q in ((-0.22, 0.4), (0.22, 0.4), (-0.24, -0.1), (0.24, -0.1), (0, -0.5)):
                        A.ball("sillares", u + q[0] * k, y + q[1] * k, 0.22, 0.13 * k, STONE_ * 0.8, 5)
                y, u = 26.5, -L / 2 + 0.48 * L                  # the disc of Saint Bernardino
                A.disc("marmol", u, y, 1.95, TRAV, 0.14, 28)
                A.ring("sillares", u, y, 1.95, 2.2, STONE_ * 0.85, 0.2, 28)
                A.disc("gilt", u, y, 1.0, GOLD, 0.17, 16)
                for q in range(16):
                    t = q * math.pi / 8
                    flat("gilt", [(u + 1.0 * math.cos(t - 0.15), y + 1.0 * math.sin(t - 0.15)), (u + 1.0 * math.cos(t + 0.15), y + 1.0 * math.sin(t + 0.15)), (u + (1.65 if q % 2 else 1.4) * math.cos(t), y + (1.65 if q % 2 else 1.4) * math.sin(t))], GOLD, 0.17)
                A.disc("glass", u, y, 0.86, BLUE_, 0.19, 16)
                for p in ((-0.5, -0.4, -0.38, 0.4), (-0.2, -0.4, -0.08, 0.55), (0.12, -0.4, 0.24, 0.1), (-0.2, 0.0, 0.24, 0.1), (0.36, -0.4, 0.56, 0.35), (-0.34, 0.35, 0.05, 0.44)):
                    rect("gilt", u + p[0], u + p[2], y + p[1], y + p[3], GOLD, 0.21)
                for f in (0.18, 0.79):                          # two-light windows of the top floor
                    sienese(-L / 2 + f * L, 24.6, 27.2, 1.35, br, 2)
                corbel_y = 31.6 + 0.75
                bell_gable(-L / 2 - 0.5, -L / 2 + 3.2, corbel_y, br)
                bell_gable(L / 2 - 3.2, L / 2 + 0.5, corbel_y, br)
    # behind: the house by the west wing, the block of the loggia, the courtyard and the long wing of the prisons
    rb = C3(0.66, 0.52, 0.41)

    def rear(P, key, top, hole=None, rows=((10.0, 13.6, "gothic"), (3.0, 7.0, "tall"), (-2.5, 0.2, "small"), (15.6, 17.2, "small")), crown=True):
        for a, b, L, free in seen(P, [q for j, q in ALL.items() if j != key]):
            with A.side(a, b):
                rect("ladrillo", -L / 2, L / 2, low_of([a, b]) if free else 8.0, top, rb * r.uniform(0.95, 1.04))
                if not free or L < 4:
                    continue
                g = float(max(TG(*a), TG(*b)))
                n = max(1, int(L / 4.6))
                for i in range(n):
                    u = -L / 2 + (i + 0.5) * L / n
                    for y0, y1, kind in rows:
                        if y0 < g + 1.2 or y1 > top - 1.2:
                            continue
                        if kind == "gothic":
                            sienese(u, y0, y1, 2.0, rb)
                        else:
                            w = 1.45 if kind == "tall" else 1.0
                            o = op(u, w, y0, y1, w / 2 if kind == "tall" else 0)
                            band("ladrillo", o, 0.24, rb * 1.12, 0.05, n=4)
                            flat("glass", A.shape(o, 0, 4), GLASS_, 0.04)
                for y in (9.4, 14.6):
                    if g + 2 < y < top - 1:
                        bx("ladrillo", -L / 2, L / 2, y, y + 0.16, 0, 0.12, rb * 1.12, "ZY")
                putlogs(L, max(g + 2, -4), top - 1, r, 2.8, 2.6, 0.6)
                if crown:
                    arch_row(L, top - 1.3, top - 0.3, rb, 1.2)
        if hole:
            for a, b, L in A.sides(hole):                       # the walls of the courtyard, seen from inside
                with A.side(b, a):
                    rect("ladrillo", -L / 2, L / 2, -0.5, top, rb * 1.03)
                    n = max(1, int(round(L / 3.4)))
                    for i in range(n):
                        u = -L / 2 + (i + 0.5) * L / n
                        o = op(u, 2.3, 0.0, 5.0, 1.15)
                        flat("glass", A.shape(o, 0, 4), GLASS_ * 1.3, 0.04); band("sillares", o, 0.35, STONE_, 0.06, n=4)
                        sienese(u, 8.4, 11.8, 1.8, rb)
                        if top > 16:
                            flat("glass", A.shape(op(u, 1.1, 13.4, 15.2, 0), 0, 3), GLASS_, 0.04)
            deck("losas", hole, 0.05, C3(0.60, 0.50, 0.43))

    def cover(P, top, hole=(), pitch=0.36, ov=0.5):
        for Q in convex_pieces(P, hole):
            if area(Q) > 2:
                u, v, hu, hv, c = axes(Q)
                roofed(ccw(Q), top, hv * pitch, u, None, tile_colour(r), rb, "ladrillo", lambda a, b, o: top - 0.4, ov=ov)
    rear(R1a, "a", 20.0)
    cover(R1a, 20.0)
    rear(R2, "2", 17.0, court)
    cover(R2, 17.0, [court])
    rear(R3, "3", 17.6, crown=False, rows=((-6, -4.2, "small"), (-1.5, 0.6, "small"), (3.2, 5.4, "small"), (8.0, 10.6, "tall"), (13.0, 15.0, "small")))
    corbel_band(R3, 18.0, 0.4, rb, "ladrillo", step=1.3, h=1.1, merl=1.2, wd=1.2, gap=1.2)
    cover(grow(R3, -0.4), 17.9, ov=0.0)
    rear(R1b, "b", 17.6)
    # the Loggia dei Nove: open towards the Piazza del Mercato between brick piers, a tiled roof on beams
    q0, q1 = tf(-17.43, -20.34), tf(3.44, -1.31)
    a, b = q1, q0
    m = np.mean(R1b, 0)
    with A.side(a, b):
        p = A.put([(0, 0, 1.0)])[0]
    if in_poly(p[0], p[2], R1b):
        a, b = b, a
    L = math.dist(a, b)
    deck("losas", R1b, 17.6, C3(0.58, 0.46, 0.38))
    dep = 9.0
    with A.side(a, b):
        bx("ladrillo", -L / 2, L / 2, 17.6, 18.6, -0.5, 0, rb)
        for i in range(6):
            u = -L / 2 + 0.6 + i * (L - 1.2) / 5
            k = 0.6 if i in (0, 5) else 0.42
            bx("ladrillo", u - k, u + k, 18.6, 23.3, -0.9, 0.0, rb * 1.04, "xXzZ")
            bx("sillares", u - k - 0.12, u + k + 0.12, 23.3, 23.6, -1.0, 0.1, STONE_)
        rect("ladrillo", -L / 2, L / 2, 17.6, 25.6, rb * 0.8, -dep)
        for x, f in ((-L / 2, -1), (L / 2, 1)):
            for s in (f, -f):
                add("ladrillo", [(x, 17.6, -dep), (x, 17.6, -0.9), (x, 23.6, -0.9), (x, 25.6, -dep)], rb * (1 if s == f else 0.7), (s, 0, 0))
        up("teja", [(-L / 2 - 0.5, 23.55, 0.9), (L / 2 + 0.5, 23.55, 0.9), (L / 2 + 0.5, 26.0, -dep), (-L / 2 - 0.5, 26.0, -dep)], tile_colour(r))
        add("madera", [(-L / 2 - 0.5, 23.35, 0.9), (L / 2 + 0.5, 23.35, 0.9), (L / 2 + 0.5, 25.8, -dep), (-L / 2 - 0.5, 25.8, -dep)], WOOD, (0, -1, 0))
        bx("teja", -L / 2 - 0.5, L / 2 + 0.5, 23.33, 23.57, 0.8, 0.9, TILE * 0.75, "Z")
        for u in np.linspace(-L / 2 + 0.4, L / 2 - 0.4, 18):
            add("madera", [(u - 0.09, 23.1, 0.8), (u + 0.09, 23.1, 0.8), (u + 0.09, 25.5, -dep), (u - 0.09, 25.5, -dep)], WOOD * 1.3, (0, -1, 0))
    # what is left between the loggia and the central body
    back = [p for p in R1b]
    e = np.subtract(b, a) / L
    nin = np.array((-e[1], e[0])); nin = nin if np.dot(nin, m - np.array(a)) > 0 else -nin
    K = clip(back, nin, float(np.dot(nin, a)) + dep)
    if len(K) > 2 and area(K) > 5:
        cover(K, 22.6, ov=0.2)
        for p, q, l in A.sides(K):
            with A.side(p, q):
                rect("ladrillo", -l / 2, l / 2, 17.0, 22.7, rb)


# ── Torre del Mangia ─────────────────────────────────────────────────────────
TOWER4 = [(-13.14, 32.25), (-7.07, 40.21), (-0.69, 35.15), (-6.65, 27.22)]
T_SHAFT, T_ARCH, T_GAL, T_BEL, T_TOP = 62.6, 68.6, 71.6, 81.6, 86.4


def tower():
    r = np.random.default_rng(1338)
    P = ccw(TF(TOWER4))
    cx, cz = np.mean(P, 0)
    base = low_of(P)
    front = tf(-13.14, 32.25), tf(-7.07, 40.21)
    white = C3(0.80, 0.78, 0.72)
    foot = grow(P, 0.35)                                        # the thicker foot, with its string and its row of arches
    for a, b, L in A.sides(foot):
        with A.side(a, b):
            rect("sillares", -L / 2, L / 2, base, 1.2, STONE_ * 0.95)
            rect("ladrillo", -L / 2, L / 2, 1.2, 15.6, BRICK * 0.98)
            arch_row(L, 14.5, 15.6, BRICK)
            putlogs(L, 3, 13.5, r, 2.0, 1.9, 0.8)
    A.loop("ladrillo", foot, 15.76, P, 16.4, BRICK * 1.05, "up")
    for i, (a, b, L) in enumerate(A.sides(P)):
        with A.side(a, b):
            y = 15.6
            while y < T_SHAFT - 0.01:
                t = min(y + r.uniform(3.5, 7.5), T_SHAFT)
                rect("ladrillo", -L / 2, L / 2, y, t, BRICK * r.uniform(0.94, 1.05))
                y = t
            putlogs(L, 17.2, T_SHAFT - 2.5, r, 1.75, 1.95, 0.88)
            for y in (22.0, 34.5, 44.5, 53.0):
                rect("glass", -0.2, 0.2, y, y + 1.5, GLASS_, 0.03)
            for u in (0.0,):
                o = op(u, 1.0, T_SHAFT - 3.4, T_SHAFT - 0.5, 0.5)
                flat("glass", A.shape(o, 0, 4), GLASS_, 0.03); band("ladrillo", o, 0.22, BRICK * 1.12, 0.05, n=4)
            for u in np.linspace(-L / 2 + 0.6, L / 2 - 0.6, 6):  # white stones let into the last courses
                flat("marmol", [(u - 0.16, T_SHAFT - 1.4), (u, T_SHAFT - 1.7), (u + 0.16, T_SHAFT - 1.4), (u + 0.1, T_SHAFT - 0.5), (u - 0.1, T_SHAFT - 0.5)], white, 0.03)
            # the crown: long tapering corbels, pointed arches between them, a carved gallery and few broad merlons
            out, n = 1.35, 5
            bx("marmol", -L / 2 - 0.1, L / 2 + 0.1, T_SHAFT, T_SHAFT + 0.25, 0, 0.12, white * 1.03, "xXZYy")
            rect("marmol", -L / 2, L / 2, T_SHAFT, T_ARCH + 0.4, white * 0.72)
            s = (L + 2 * out) / n
            z = lambda y: 0.05 + (out - 0.05) * ((y - T_SHAFT) / (T_ARCH - 1.3 - T_SHAFT)) ** 1.0      # noqa: E731
            ya = T_ARCH - 1.3
            for k in range(n + 1):
                u0 = (-L / 2 - out + k * s) * 1.0
                ub = max(-L / 2 + 0.16, min(L / 2 - 0.16, u0 * L / (L + 2 * out)))
                h0, h1 = 0.17, 0.3
                f = [(ub - h0, T_SHAFT + 0.25, 0.08), (ub + h0, T_SHAFT + 0.25, 0.08), (u0 + h1, ya, out), (u0 - h1, ya, out)]
                if k == 0:
                    f[0] = (-L / 2 - 0.08, T_SHAFT + 0.25, 0.08); f[3] = (u0, ya, out)
                if k == n:
                    f[1] = (L / 2 + 0.08, T_SHAFT + 0.25, 0.08); f[2] = (u0, ya, out)
                add("marmol", f, white * r.uniform(0.96, 1.04), (0, -0.3, 1))
                if k < n:
                    add("marmol", [f[1], f[2], (f[2][0], ya, 0), (f[1][0], T_SHAFT + 0.25, 0)], white * 0.86, (1, 0, 0))
                if k:
                    add("marmol", [f[0], f[3], (f[3][0], ya, 0), (f[0][0], T_SHAFT + 0.25, 0)], white * 0.86, (-1, 0, 0))
            for k in range(n):
                u = -L / 2 - out + (k + 0.5) * s
                g = s - (0.3 if k in (0, n - 1) else 0.6)
                u += -0.15 if k == 0 else (0.15 if k == n - 1 else 0)
                C = A.curve(g, T_ARCH, g * 0.62, u, 4)
                A.strip("marmol", C, [(c[0], T_ARCH + 0.35) for c in C], white, out)
                A.strip("marmol", A.curve(g, T_ARCH, g * 0.62, u, 4), A.curve(g + 0.3, T_ARCH + 0.15, (g + 0.3) * 0.62, u, 4), white * 1.06, out + 0.06)
                for (p, q) in zip(C, C[1:]):
                    add("marmol", [(p[0], p[1], out), (q[0], q[1], out), (q[0], q[1], 0), (p[0], p[1], 0)], white * 0.7, (0, -1, 0))
                low = min(c[1] for c in C)
                for e0, e1 in ((u + g / 2, u + g / 2 + (0.0 if k == n - 1 else 0.3)), (u - g / 2 - (0.0 if k == 0 else 0.3), u - g / 2)):
                    if e1 - e0 > 0.01:
                        rect("marmol", e0, e1, ya, T_ARCH + 0.35, white, out)
            W_ = L / 2 + out
            bx("marmol", -W_ - 0.1, W_ + 0.1, T_ARCH + 0.35, T_ARCH + 0.6, out - 0.2, out + 0.14, white * 1.05, "xXZYy")
            rect("marmol", -W_, W_, T_ARCH + 0.6, T_GAL, white * 0.97, out)
            for q, u in enumerate(np.linspace(-W_ + 1.0, W_ - 1.0, 7)):          # shields and carved blocks
                if q % 2:
                    flat("marmol", [(u - 0.35, T_ARCH + 2.2), (u - 0.35, T_ARCH + 1.5), (u, T_ARCH + 1.0), (u + 0.35, T_ARCH + 1.5), (u + 0.35, T_ARCH + 2.2)], C3(0.62, 0.42, 0.36) if q % 4 == 1 else BALZ * 2, out + 0.05)
                else:
                    rect("marmol", u - 0.4, u + 0.4, T_ARCH + 1.2, T_ARCH + 2.0, white * 0.8, out + 0.03)
            bx("marmol", -W_ - 0.12, W_ + 0.12, T_GAL, T_GAL + 0.22, out - 0.55, out + 0.14, white * 1.05)
            with at(180, 0, out - 0.55):
                rect("marmol", -W_, W_, T_GAL - 1.4, T_GAL, white * 0.8)
            for u0, u1 in ((-W_, -W_ + 1.3), (-0.62, 0.62), (W_ - 1.3, W_)):
                bx("marmol", u0, u1, T_GAL + 0.22, T_GAL + 1.55, out - 0.5, out, white, "xXzZY")
            with at(0, -W_, out, T_ARCH - 0.4):                  # the she-wolves that spout at the corners
                limb("marmol", (0.2, 0, -0.2), (-1.0, 0.25, 1.0), 0.2, 0.12, BALZ * 1.6, 5)
                A.ball("marmol", -1.1, 0.35, 1.1, 0.2, BALZ * 1.6, 5)
    deck("losas", grow(P, 0.85), T_GAL - 1.4, STONE_ * 0.85)
    with A.side(*front):                                        # the clock
        A.disc("marmol", 0, 29.6, 2.05, C3(0.90, 0.89, 0.85), 0.1, 28)
        A.ring("sillares", 0, 29.6, 2.05, 2.3, STONE_ * 0.8, 0.16, 28)
        A.ring("hierro", 0, 29.6, 1.2, 1.25, IRON, 0.12, 20)
        for k in range(12):
            t = k * math.pi / 6
            d = np.array((math.cos(t), math.sin(t))); p = np.array((-d[1], d[0])) * 0.06
            flat("hierro", [tuple(d * 1.4 + (0, 29.6) - p), tuple(d * 1.8 + (0, 29.6) - p), tuple(d * 1.8 + (0, 29.6) + p), tuple(d * 1.4 + (0, 29.6) + p)], IRON, 0.13)
        for t, l in ((math.radians(92), 1.3), (math.radians(-88), 0.9)):
            d = np.array((math.cos(t), math.sin(t))); p = np.array((-d[1], d[0])) * 0.09
            flat("hierro", [tuple((0, 29.6) - p), tuple(d * l + (0, 29.6)), tuple((0, 29.6) + p)], IRON, 0.16)
    # the bell chamber: an arch on each side between battered piers, its own corbels and merlons
    B_ = ccw([(cx + (p[0] - cx) * 0.66, cz + (p[1] - cz) * 0.66) for p in P])
    B0 = grow(B_, 0.35)
    y0 = T_GAL - 1.4
    A.mould("marmol", B0, [(0, y0), (0, y0 + 2.6), (-0.35, y0 + 3.3)], white * 0.95)
    for a, b, L in A.sides(B_):
        with A.side(a, b):
            o = op(0, L * 0.42, y0 + 3.6, T_BEL - 0.6, L * 0.21)
            A.wall("marmol", -L / 2, L / 2, y0 + 3.2, T_BEL + 0.8, white, 0.0, [o], 6)
            A.recess("marmol", o, 1.0, white * 0.78, None, 0.0, pane=False, n=6)
            band("marmol", o, 0.35, white * 1.06, 0.07, n=6)
            with at(180, 0, -1.0):
                A.wall("marmol", -L / 2 + 1, L / 2 - 1, y0 + 3.2, T_BEL + 0.8, white * 0.6, 0.0, [op(0, o[1], *o[2:])], 6)
    corbel_band(B_, T_BEL + 2.2, 0.5, white, "marmol", step=1.05, h=1.6, merl=1.5, wd=1.15, gap=1.35, floor=True)
    lat("bronce", [(0.95, y0 + 5.6), (0.8, y0 + 6.0), (0.62, y0 + 7.0), (0.5, y0 + 7.6), (0, y0 + 7.9)], (0.36, 0.30, 0.20), 10, cx, cz)
    # the iron frame of the great bell («il Campanone») on the roof
    yb = T_BEL + 1.9
    u = np.subtract(front[1], front[0]); u = u / np.hypot(*u); v = np.array((-u[1], u[0]))
    for d in (u, v):
        T = [(cx + d[0] * 2.0 * math.cos(t), yb + 5.6 * math.sin(t) ** 0.8, cz + d[1] * 2.0 * math.cos(t)) for t in np.linspace(0, math.pi, 9)]
        for p, q in zip(T, T[1:]):
            limb("hierro", p, q, 0.09, 0.09, IRON, 4)
    lat("bronce", [(1.0, yb + 1.3), (0.88, yb + 1.7), (0.66, yb + 2.7), (0.5, yb + 3.1), (0, yb + 3.4)], (0.36, 0.30, 0.20), 12, cx, cz)
    limb("hierro", (cx, yb + 5.5, cz), (cx, 100.5, cz), 0.07, 0.04, IRON, 5)
    for k, (d0, d1, y, h) in enumerate(((0.0, 1.5, 93.0, 0.9), (-0.7, 0.7, 96.4, 0.1))):
        p, q = (cx + u[0] * d0, cz + u[1] * d0), (cx + u[0] * d1, cz + u[1] * d1)
        for s in (1, -1):
            add("hierro", [(p[0], y, p[1]), (q[0], y, q[1]), (q[0], y + h, q[1]), (p[0], y + h, p[1])], IRON, (v[0] * s, 0, v[1] * s))


# ── Cappella di Piazza ───────────────────────────────────────────────────────
def chapel():
    """The marble loggia at the foot of the tower: four piers with two rows of saints in niches, round arches, the classical top."""
    a, b, c, d = TF([(-18.13, 36.49), (-12.31, 43.83), (-6.92, 39.67), (-12.60, 32.23)])
    if a[0] > b[0]:
        a, b = b, a
    W_, D_ = math.dist(a, b), math.dist(TF([(-12.31, 43.83)])[0], c)
    m = MARB
    with A.side(a, b):
        hw = W_ / 2
        bx("marmol", -hw - 0.35, hw + 0.35, -4, 0.35, -D_, 0.35, STONE_, "xXZY")
        bx("marmol", -hw - 0.1, hw + 0.1, 0.35, 0.6, -D_, 0.1, m * 0.95, "xXZY")
        pr, y1 = 1.5, 5.9
        for q in (-1, 1):
            for zc in (-pr / 2, -D_ + pr / 2):
                u0, u1 = sorted((q * hw, q * (hw - pr)))
                uc = (u0 + u1) / 2
                bx("marmol", u0 - 0.1, u1 + 0.1, 0.6, 1.5, zc - pr / 2 - 0.1, zc + pr / 2 + 0.1, m * 0.97, "xXzZY")
                bx("marmol", u0, u1, 1.5, y1, zc - pr / 2, zc + pr / 2, m, "xXzZ")
                bx("marmol", u0 - 0.16, u1 + 0.16, 5.3, y1, zc - pr / 2 - 0.16, zc + pr / 2 + 0.16, m * 1.03, "xXzZYy")
                for ang in ((0, 90 * q) if zc > -D_ / 2 else (90 * q,)):
                    with at(ang, uc, zc):
                        for yy in (1.6, 3.55):
                            o = op(0, 0.78, yy, yy + 1.7)
                            flat("marmol", A.shape(o, 0, 3), m * 0.62, pr / 2 + 0.02)
                            band("marmol", o, 0.13, m * 1.04, pr / 2 + 0.08, n=3)
                            A.figure("marmol", 0, yy + 0.02, pr / 2 + 0.12, 1.3, m * 0.93, robe=True, seg=4, flat_z=0.6)
        ye = 10.2
        o = op(0, W_ - 2 * pr, 0.6, 9.4, (W_ - 2 * pr) / 2)
        r_ = op(0, D_ - 2 * pr, 0.6, 9.0, (D_ - 2 * pr) / 2)
        for ang, w, L, oo in ((0, 0.0, W_, o), (90, hw, D_, r_), (-90, hw, D_, r_)):
            with at(ang, 0, 0 if ang == 0 else -D_ / 2):
                for s, f in ((1, w), (-1, w - 1.1)):
                    if s > 0:
                        A.wall("marmol", -L / 2, L / 2, y1, ye, m, f, [op(0, oo[1], y1, oo[3], oo[4])], 7)
                    else:
                        with at(180, 0, f):
                            A.wall("marmol", -L / 2, L / 2, y1, ye, m * 0.75, 0, [op(0, oo[1], y1, oo[3], oo[4])], 7)
                A.recess("marmol", op(0, oo[1], y1, oo[3], oo[4]), 1.1, m * 0.8, None, w, pane=False, n=7)
                band("marmol", op(0, oo[1], y1, oo[3], oo[4]), 0.42, m * 1.05, w + 0.09, n=7)
                for q in (-1, 1):                               # carved spandrels and the pilasters over the piers
                    A.disc("marmol", q * (oo[1] / 2 - 0.35), 9.3, 0.42, m * 0.8, w + 0.04, 10)
                    bx("marmol", *sorted((q * L / 2, q * (L / 2 - pr))), y1, ye, w, w + 0.16, m * 1.02, "xXZY")
                    with at(0, q * (L / 2 - pr / 2), w + 0.16):
                        flat("marmol", A.shape(op(0, 0.6, 7.0, 9.4, 0.3), 0, 3), m * 0.7, 0.02)
                A.relief("marmol", -L / 2 + 0.2, L / 2 - 0.2, ye + 0.5, ye + 1.35, w + 0.02, m * 0.95, A.crowd(-L / 2 + 0.2, L / 2 - 0.2, ye + 0.52, ye + 1.3, 107 + ang, 0.5), d=0.12, cell=0.17)
        ring_ = [(-hw, 0.0), (hw, 0.0), (hw, -D_), (-hw, -D_)]
        A.mould("marmol", ring_, [(0, ye), (0.22, ye + 0.05), (0.22, ye + 0.3), (0.05, ye + 0.45), (0.0, ye + 1.4), (0.3, ye + 1.5), (0.55, ye + 1.8), (0.55, ye + 2.0), (0.1, ye + 2.0)], m, skip=())
        A.fan("lead", [(x, z) for x, z in grow(ring_, 0.5)] + [tuple(grow(ring_, 0.5)[0])], ye + 2.0, (0, ye + 3.5, -D_ / 2), C3(0.40, 0.41, 0.43))
        add("marmol", [(-hw, ye - 0.3, 0), (hw, ye - 0.3, 0), (hw, ye - 0.3, -D_), (-hw, ye - 0.3, -D_)], BLUE_ * 1.6, (0, -1, 0))
        # inside: the fresco and the altar; marble rails between the piers
        flat("marmol", A.shape(op(0, W_ - 2.4, 2.4, 9.6, 2.6), 0, 5), C3(0.60, 0.48, 0.36), -D_ + 1.35)
        for k, (u, y, h, col) in enumerate(((0, 4.6, 2.6, (0.35, 0.40, 0.58)), (-1.3, 3.2, 1.9, (0.62, 0.32, 0.26)), (1.3, 3.2, 1.9, (0.42, 0.46, 0.34)), (-0.6, 2.9, 1.5, (0.70, 0.58, 0.38)), (0.6, 2.9, 1.5, (0.55, 0.36, 0.40)))):
            flat("marmol", [(u - 0.3 * h / 2, y), (u + 0.3 * h / 2, y), (u + 0.2 * h / 2, y + h * 0.75), (u, y + h), (u - 0.2 * h / 2, y + h * 0.75)], C3(*col), -D_ + 1.37 + 0.015 * k)
        bx("marmol", -1.6, 1.6, 0.6, 1.8, -D_ + 1.35, -D_ + 2.3, m * 0.9)
        for ang, w, L in ((90, hw, D_), (-90, hw, D_)):
            with at(ang, 0, -D_ / 2):
                bx("marmol", -L / 2 + pr, L / 2 - pr, 0.6, 1.75, w - 0.7, w - 0.4, m * 0.92)
        for q in (-1, 1):
            bx("marmol", *sorted((q * (hw - pr), q * 1.0)), 0.6, 1.75, -0.8, -0.5, m * 0.92)


# ── Piazza del Campo ─────────────────────────────────────────────────────────
def resample(R_, step):
    out = []
    for a, b in zip(R_, R_[1:] + R_[:1]):
        a, b = np.array(a), np.array(b)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [tuple(a + (b - a) * k / n) for k in range(n)]
    return out


def ray_hit(o, d, R_, tmin):
    best = None
    for a, b in zip(R_, R_[1:] + R_[:1]):
        a, b = np.array(a), np.array(b)
        e = b - a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12:
            continue
        w = a - o
        t = (w[0] * e[1] - w[1] * e[0]) / den
        u = (w[0] * d[1] - w[1] * d[0]) / den
        if 0 <= u <= 1 and t > tmin and (best is None or t < best):
            best = t
    return best


def patch(mat, rows, lift, cols):
    """A strip of ground: rows of points (x, z) laid on the slope of the Campo."""
    for (r0, r1, c) in zip(rows, rows[1:], cols):
        for k in range(len(r0) - 1):
            Q = [r0[k], r1[k], r1[k + 1], r0[k + 1]]
            Q = [q for i, q in enumerate(Q) if math.dist(q, Q[i - 1]) > 1e-6]
            if len(Q) > 2:
                up(mat, [(q[0], float(LV(*q)) + lift, q[1]) for q in Q], c if np.ndim(c) < 2 else c[k])


def campo():
    r = np.random.default_rng(1333)
    shell = ccw(offset(ccw(TF(TRACK_EN)), -3.0))
    shell = simplify(shell, tol=0.05, min_edge=0.3)
    S_ = resample(shell, 3.0)
    g = np.array((GX, GZ))
    NT = 8
    t = [k / NT for k in range(NT + 1)]
    n = len(S_)
    ang0 = [math.atan2(*(np.array(tf(*q)) - g)[::-1]) for q in ((-58.13, 5.30), (14.16, 72.81))]
    top = math.pi / 2

    def unwrap(a):
        while a < top - math.pi:
            a += 2 * math.pi
        while a > top + math.pi:
            a -= 2 * math.pi
        return a
    a0, a1 = sorted(map(unwrap, ang0))
    tones = r.uniform(0.95, 1.05, 11)
    for i in range(n):
        p, q = np.array(S_[i]), np.array(S_[(i + 1) % n])
        am = unwrap(math.atan2(*((p + q) / 2 - g)[::-1]))
        k = int(np.clip((am - a0) / (a1 - a0) * 9, -1, 9)) + 1
        rows = [[tuple(g + (e - g) * f) for f in t] for e in (p, q)]
        patch("ladrillo", rows, 0.03, [[CAMPO_ * tones[k] * r.uniform(0.98, 1.02) for _ in t]])
        q0, q1 = g + (p - g) * 0.982, g + (q - g) * 0.982                          # the travertine band round the shell
        patch("losas", [[tuple(q0), tuple(p)], [tuple(q1), tuple(q)]], 0.07, [TRAV * 0.92])
    A.prism("losas", 1.5, 1.4, float(LV(GX, GZ)) - 0.1, float(LV(GX, GZ)) + 0.12, TRAV * 0.95, 14, GX, GZ)
    A.prism("hierro", 0.8, 0.8, float(LV(GX, GZ)) - 0.1, float(LV(GX, GZ)) + 0.14, C3(0.25, 0.24, 0.22), 10, GX, GZ)
    for k in range(1, 9):                                       # the eight strips that make the nine sectors
        a = a0 + (a1 - a0) * k / 9
        d = np.array((math.cos(a), math.sin(a))); nr = np.array((-d[1], d[0]))
        h = ray_hit(g, d, shell, 0.5)
        rows = []
        for s in np.linspace(1.4, h, 12):
            w = 0.35 + 0.3 * s / h
            rows.append([tuple(g + d * s - nr * w), tuple(g + d * s + nr * w)])
        patch("losas", rows, 0.075, [TRAV * r.uniform(0.84, 0.92) for _ in rows])
    outer = TF(CAMPO_EN)                                        # the ring street of grey stone, up to the fronts
    rows = []
    for p in S_ + S_[:1]:
        p = np.array(p); h0 = float(np.linalg.norm(p - g)); d = (p - g) / h0
        h = ray_hit(g, d, outer, h0 + 0.2)
        h = min(h if h is not None else h0 + 14.0, h0 + 26.0) + 2.5
        rows.append([tuple(g + d * (h0 + (h - h0) * f)) for f in (0, 1 / 3, 2 / 3, 1)])
    patch("losas", rows, 0.02, [[PAVE_ * r.uniform(0.95, 1.05) for _ in range(3)] for _ in rows])
    for p in resample(shell, 4.6):                              # the little columns
        q = g + (np.array(p) - g) * 1.004
        y = float(LV(*q))
        lat("losas", [(0.22, y - 0.1), (0.19, y + 0.8), (0.24, y + 0.85), (0.2, y + 1.0), (0, y + 1.15)], TRAV * r.uniform(0.9, 1.0), 6, q[0], q[1])
    return shell


def fonte_gaia():
    """The Fonte Gaia: the long basin between three marble walls with the Virgin, the Virtues and Genesis in their niches."""
    P = TF(FONTE_EN)
    fr = [P[3], P[2]]
    mid = np.mean(P, 0)
    a, b = fr
    with A.side(a, b):
        p = A.put([(0, 0, 1.0)])[0]
    if math.dist((p[0], p[2]), mid) < math.dist(np.mean(fr, 0), mid):
        a, b = b, a
    W_, D_ = math.dist(a, b), math.dist(P[2], P[1])
    y = float(LV(*mid))
    m = MARB
    with A.side(a, b):
        h = W_ / 2
        bx("losas", -h - 1.2, h + 1.2, y - 1.5, y + 0.12, -D_ - 1.2, 1.2, STONE_ * 0.95, "xXzZY")
        up("water", [(-h, y + 0.42, 0), (h, y + 0.42, 0), (h, y + 0.42, -D_), (-h, y + 0.42, -D_)], C3(0.30, 0.52, 0.50))
        bx("marmol", -h - 0.5, h + 0.5, y + 0.12, y + 0.72, 0, 0.5, m)

        def wall_(L, n, top, sit):
            """One inner side of the basin, seen from the water; u along it, w towards the water."""
            bx("marmol", -L / 2, L / 2, y + 0.4, y + 1.05, 0, 0.35, m * 0.95, "xXZY")
            rect("marmol", -L / 2, L / 2, y + 1.05, top, m * 0.9)
            bx("marmol", -L / 2, L / 2, top, top + 0.28, -0.6, 0.28, m * 1.02)
            s = L / n
            for i in range(n + 1):
                u = min(max(-L / 2 + i * s, -L / 2 + 0.16), L / 2 - 0.16)
                bx("marmol", u - 0.16, u + 0.16, y + 1.05, top, 0, 0.18, m * 1.02, "xXZ")
                rect("marmol", u - 0.09, u + 0.09, y + 1.3, top - 0.25, m * 0.75, 0.2)
            for i in range(n):
                u = -L / 2 + (i + 0.5) * s
                o = op(u, min(s - 0.45, 1.2), y + 1.15, top - 0.1, min(s - 0.45, 1.2) / 2)
                flat("marmol", A.shape(o, 0, 4), m * 0.62, 0.02); band("marmol", o, 0.1, m * 1.03, 0.1, n=4)
                if sit:
                    A.person("marmol", u, y + 1.55, 0.1, 1.25, m * 0.95, pose="sit")
                else:
                    A.figure("marmol", u, y + 1.2, 0.1, 1.0, m * 0.9, robe=True, seg=4, flat_z=0.6)
                if i % 2 == 0 and sit:                          # wolves and spouts
                    limb("marmol", (u, y + 1.0, 0.3), (u, y + 0.95, 0.75), 0.13, 0.09, m * 0.85, 5)
                    limb("water", (u, y + 0.9, 0.8), (u, y + 0.42, 1.0), 0.03, 0.04, C3(0.75, 0.85, 0.88), 3)
        with at(0, 0, -D_):
            wall_(W_, 7, y + 2.75, True)
            with at(180, 0, -0.6):
                rect("marmol", -h - 0.6, h + 0.6, y, y + 2.75, m * 0.9)
        for q in (-1, 1):
            with at(-90 * q, q * h, -D_ / 2):
                wall_(D_, 3, y + 2.3, False)
                with at(180, 0, -0.6):
                    rect("marmol", -D_ / 2 - 0.6, D_ / 2 + 0.5, y, y + 2.3, m * 0.9)
            bx("marmol", q * (h + 0.3) - 0.32, q * (h + 0.3) + 0.32, y + 0.1, y + 2.58, -0.1, 0.55, m)
            A.person("marmol", q * (h + 0.3), y + 2.58, 0.2, 1.5, m * 0.95)
            up("marmol", [(q * h, y + 2.58, 0), (q * (h + 0.6), y + 2.58, 0), (q * (h + 0.6), y + 2.58, -D_), (q * h, y + 2.58, -D_)], m)
    F = ccw(TF(FONTE_FENCE_EN))                                  # the iron railing
    for a, b, L in A.sides(F):
        n = max(2, int(L / 0.42))
        for i in range(n + 1):
            p = np.array(a) + np.subtract(b, a) * i / n
            yy = float(LV(*p))
            big = i % 6 == 0
            limb("hierro", (p[0], yy, p[1]), (p[0], yy + (1.35 if big else 1.15), p[1]), 0.05 if big else 0.02, 0.05 if big else 0.02, IRON, 4 if big else 3)
        for h in (0.25, 1.0):
            limb("hierro", (a[0], float(LV(*a)) + h, a[1]), (b[0], float(LV(*b)) + h, b[1]), 0.03, 0.03, IRON, 4)


# ── The ring of palazzi round the Campo ─────────────────────────────────────
WALLS = [C3(0.68, 0.47, 0.35), C3(0.80, 0.66, 0.48), C3(0.80, 0.63, 0.52), C3(0.77, 0.70, 0.57), C3(0.70, 0.52, 0.39)]
SHUT = [C3(0.34, 0.27, 0.20), C3(0.30, 0.34, 0.28), C3(0.42, 0.38, 0.33), C3(0.36, 0.24, 0.18)]
AWN = C3(0.52, 0.20, 0.16)


def sash(u, y, w, h, kind, c, mat, sh):
    """A window of a palazzo: moulded frame, glass or half-open shutters, sometimes a pediment."""
    if kind == "arch":
        o = op(u, w, y, y + h, w * 0.35)
        band(mat, o, 0.22, c * 1.14, 0.06, n=3)
        flat("glass", A.shape(o, 0, 3), GLASS_, 0.05)
        return
    rect("marmol", u - w / 2 - 0.16, u + w / 2 + 0.16, y - 0.12, y + h + 0.2, c * 0.5 + TRAV * 0.45, 0.05)
    rect("glass", u - w / 2, u + w / 2, y, y + h, GLASS_ if kind != "shut" else sh, 0.09)
    if kind == "open":
        for q in (-1, 1):
            rect("glass", *sorted((u + q * (w / 2 + 0.05), u + q * (w + 0.02))), y, y + h, sh, 0.12)
    if kind == "ped":
        bx("marmol", u - w / 2 - 0.3, u + w / 2 + 0.3, y + h + 0.2, y + h + 0.4, 0, 0.3, TRAV * 0.95, "xXZYy")


def palazzi():
    outer = TF(CAMPO_EN)
    for oid, name, hgt, P_en, holes_en in RING:
        P = simplify(TF(P_en), tol=0.2, dev=0.4)
        holes = [simplify(TF(h), tol=0.2) for h in holes_en if len(h) >= 3]
        holes = [h for h in holes if area(h) > 6]
        if len(P) < 3 or area(P) < 6:
            continue
        r = np.random.default_rng(zlib.crc32(oid.encode()) % 100000)
        near = min(P, key=lambda p: min(math.dist(p, q) for q in resample(ccw(outer), 2.0)))
        gf = float(LV(*near))
        Pa = np.asarray(P)
        bot = min(gf, float(TG(Pa[:, 0], Pa[:, 1]).min())) - 4.0
        stump = {"way/1183399154": 36.5, "way/1183399153": 29.5}.get(oid)
        sans = name == "Palazzo Sansedoni"
        if stump:                                               # the tower stumps of Palazzo Sansedoni
            y1 = gf + stump
            for a, b, L in A.sides(P):
                with A.side(a, b):
                    rect("ladrillo", -L / 2, L / 2, gf + 15, y1, BRICK * r.uniform(0.95, 1.03))
                    putlogs(L, gf + 25, y1 - 1.5, r, 1.8, 1.9, 0.8)
                    if L > 3 and stump > 32:
                        for y in (gf + 28.5, gf + 32.5):
                            sienese(0, y, y + 2.3, 1.25, BRICK, 2)
            A.mould("ladrillo", P, [(0, y1 - 0.6), (0.35, y1 - 0.3), (0.35, y1), (0, y1)], BRICK * 1.05)
            roofed(P, y1, 0.9, axes(P)[0], None, tile_colour(r), BRICK, "ladrillo", lambda a, b, o: y1 - 0.2, ov=0.4)
            continue
        h = float(hgt) - 4.0 if hgt else (r.uniform(17.0, 20.0) if area(P) > 250 else r.uniform(14.5, 18.0))
        h = 21.5 if sans else min(h, 25.0)
        eave = gf + h
        j = int(r.choice(5, p=(0.35, 0.2, 0.15, 0.15, 0.15)))
        c, mat = (BRICK * 1.02, "ladrillo") if sans else (WALLS[j] * r.uniform(0.95, 1.05), "ladrillo" if j in (0, 4) else "marmol")
        if name == "Palazzo Chigi Zondadari":
            c, mat = C3(0.82, 0.73, 0.56), "marmol"
        if name == "Palazzo Piccolomini":
            c, mat = C3(0.70, 0.66, 0.57), "sillares"
        kind = ["open", "shut", "arch", "ped"][int(r.integers(4))] if name != "Palazzo Chigi Zondadari" else "ped"
        sh = SHUT[int(r.integers(4))]
        floors, y = [], gf + (5.4 if not sans else 5.2)
        st = 4.1 if sans else r.uniform(3.7, 4.5)
        while y + 2.2 < eave - 0.6:
            floors.append(y); y += st
        for a, b, L in A.sides(P):
            m = np.array(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            face = on_ring(m, [outer], 3.0)
            with A.side(a, b):
                rect(mat, -L / 2, L / 2, bot, eave, c * r.uniform(0.98, 1.02))
                if L < 2.6:
                    continue
                if face:
                    rect("sillares" if not sans else "ladrillo", -L / 2, L / 2, gf - 0.6, gf + 4.4, (STONE_ if j != 4 else c) * 0.96 if not sans else c * 0.92, 0.04)
                    bx("marmol", -L / 2, L / 2, gf + 4.4, gf + 4.62, 0, 0.16, TRAV * 0.9, "ZYy")
                    n = max(1, int(round(L / (3.1 if sans else 3.5))))
                    s = L / n
                    for i in range(n):
                        u = -L / 2 + (i + 0.5) * s
                        for q, y in enumerate(floors):
                            if sans:
                                sienese(u, y, y + 2.9, 1.7, BRICK, 3)
                            else:
                                last = q == len(floors) - 1 and q > 1
                                sash(u, y, 1.1, 1.3 if last else 2.1, kind if not last or kind != "ped" else "plain", c, mat, sh)
                        if i % 2 == 0 or s > 3.4:                # shops, bars and doorways
                            w = min(2.5, s - 0.6)
                            o = op(u, w, gf - 0.3, gf + 3.3, w * 0.3 if r.random() < 0.6 else 0)
                            flat("glass", A.shape(o, 0, 3), GLASS_ * 0.9, 0.08)
                            band("sillares", o, 0.24, STONE_ * 1.12, 0.1, n=3)
                    if sans or kind == "ped" or r.random() < 0.4:     # string courses
                        for y in floors[1:]:
                            bx("marmol" if not sans else "ladrillo", -L / 2, L / 2, y - 0.42, y - 0.26, 0, 0.12, TRAV * 0.85 if not sans else c * 1.12, "ZYy")
                    if len(floors) > 1 and not sans and L > 9 and r.random() < 0.6:       # a balcony on the first floor
                        u = -L / 2 + (n // 2 + 0.5) * s
                        y = floors[0] - 0.15
                        bx("marmol", u - 1.7, u + 1.7, y - 0.2, y, 0, 1.0, TRAV * 0.9)
                        for q in np.linspace(-1.65, 1.65, 9):
                            rect("hierro", u + q - 0.025, u + q + 0.025, y, y + 1.0, IRON, 0.96)
                        bx("hierro", u - 1.68, u + 1.68, y + 0.97, y + 1.04, 0.92, 1.0, IRON)
                    if L > 6 and r.random() < (0.85 if m[1] > 40 else 0.35):              # awnings of the cafés, their tables
                        w = L * r.uniform(0.55, 0.8)
                        u0 = r.uniform(-L / 2 + 0.3, L / 2 - 0.3 - w)
                        up("tela", [(u0, gf + 3.3, 4.2), (u0 + w, gf + 3.3, 4.2), (u0 + w, gf + 4.2, 0.1), (u0, gf + 4.2, 0.1)], AWN)
                        add("tela", [(u0, gf + 3.27, 4.2), (u0 + w, gf + 3.27, 4.2), (u0 + w, gf + 4.17, 0.1), (u0, gf + 4.17, 0.1)], AWN * 0.6, (0, -1, 0))
                        for f in (1, -1):
                            add("tela", [(u0, gf + 3.0, 4.2), (u0 + w, gf + 3.0, 4.2), (u0 + w, gf + 3.3, 4.2), (u0, gf + 3.3, 4.2)], AWN * 0.9, (0, 0, f))
                        k = max(2, int(w / 4))
                        for i in range(k + 1):
                            x = u0 + 0.1 + i * (w - 0.2) / k
                            limb("hierro", (x, gf - 0.3, 4.1), (x, gf + 3.3, 4.1), 0.03, 0.03, IRON, 3)
                            if i < k:
                                p = A.put([(x + w / k / 2, 0, 2.6)])[0]
                                y = float(LV(p[0], p[2])) + 0.02
                                A.prism("tela", 0.5, 0.5, y + 0.7, y + 0.76, C3(0.85, 0.82, 0.76), 7, x + w / k / 2, 2.6)
                                for q in (-0.8, 0.8):
                                    bx("madera", x + w / k / 2 + q - 0.2, x + w / k / 2 + q + 0.2, y, y + 0.48, 2.4, 2.8, WOOD * 1.3, "xXzZY")
                else:
                    g = max(float(TG(*m)), bot + 4)
                    n = max(1, int(L / 4.2))
                    for i in range(n):
                        for y in floors:
                            if y > g + 1.5 and r.random() < 0.75:
                                sash(-L / 2 + (i + 0.5) * L / n, y, 1.0, 1.6, "arch" if kind == "arch" else "shut", c, mat, sh)
        for hh in holes:
            for a, b, L in A.sides(hh):
                with A.side(b, a):
                    rect(mat, -L / 2, L / 2, bot, eave, c * 0.95)
                    n = max(1, int(L / 4))
                    for i in range(n):
                        for y in floors:
                            sash(-L / 2 + (i + 0.5) * L / n, y, 1.0, 1.7, "shut", c, mat, sh)
            deck("losas", hh, float(TG(*np.mean(hh, 0))) + 0.05, PAVE_)
        tc = tile_colour(r)
        if sans:                                                # merlons of brick along the curve
            for a, b, L in A.sides(P):
                if on_ring(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), [outer], 3.0):
                    with A.side(a, b):
                        arch_row(L, eave - 1.0, eave - 0.1, BRICK, 0.95)
                        bx("ladrillo", -L / 2, L / 2, eave, eave + 0.7, -0.5, 0.28, BRICK, "xXzZY")
                        A.merlons("ladrillo", -L / 2, L / 2, eave + 0.7, 1.15, 0.95, 0.8, 0.5, BRICK, 0.28)
        else:
            A.mould(mat, P, [(0, eave - 0.55), (0.22, eave - 0.35), (0.22, eave - 0.2), (0.4, eave - 0.05), (0.0, eave - 0.05)], c * 0.6 + TRAV * 0.4)
        pieces = []
        for Q in convex_pieces(P, holes):
            if area(Q) > 1.5:
                pieces += split_houses(ccw(Q), r) if area(Q) > 90 else [ccw(Q)]
        low = eave
        for Q in pieces:
            eave = low + (r.uniform(0, 0.9) if area(Q) > 40 else 0.0)
            u, v, hu, hv, cc = axes(Q)
            H = roofed(ccw(Q), eave, min(hv, 7) * 0.32, u, None, tc * r.uniform(0.96, 1.04), c, mat, lambda a, b, o: low - 0.4, ov=0.0 if sans else 0.55)
            if area(Q) > 35:
                for _ in range(int(r.integers(0, 3))):
                    p = cc + u * r.uniform(-0.7, 0.7) * hu + v * r.uniform(-0.5, 0.5) * hv
                    chimney(p[0], p[1], H(p), r)


def people(shell):
    """A few dozen visitors, most of them sitting on the bricks, and the pigeons left out."""
    r = np.random.default_rng(2)
    cl = [C3(0.30, 0.34, 0.45), C3(0.62, 0.28, 0.24), C3(0.80, 0.78, 0.72), C3(0.28, 0.28, 0.30), C3(0.50, 0.56, 0.42), C3(0.72, 0.62, 0.36)]
    g = np.array((GX, GZ))
    k = 0
    while k < 46:
        p = np.array(shell[int(r.integers(len(shell)))])
        q = g + (p - g) * math.sqrt(r.random()) * 0.94 + r.normal(0, 1.5, 2)
        if not in_poly(q[0], q[1], shell):
            continue
        for _ in range(int(r.integers(1, 4))):
            z = q + r.normal(0, 0.8, 2)
            y = float(LV(*z)) + 0.04
            c = cl[int(r.integers(6))]
            t = r.uniform(0, 360)
            with at(t, z[0], z[1], y):
                if r.random() < 0.6:
                    limb("tela", (0, 0.12, 0), (0, 0.72, -0.06), 0.18, 0.15, c, 5)
                    for s in (-1, 1):
                        limb("tela", (s * 0.08, 0.14, 0), (s * 0.12, 0.12, 0.75), 0.09, 0.06, cl[3] * 1.2, 4)
                    A.ball("tela", 0, 0.88, 0, 0.12, C3(0.68, 0.52, 0.42), 5)
                else:
                    limb("tela", (0, 0, 0), (0, 0.85, 0), 0.12, 0.15, cl[(k + 3) % 6] * 0.8, 5)
                    limb("tela", (0, 0.85, 0), (0, 1.45, 0), 0.17, 0.17, c, 5)
                    A.ball("tela", 0, 1.62, 0, 0.12, C3(0.68, 0.52, 0.42), 5)
        k += 1


def main():
    palazzo()
    tower()
    chapel()
    shell = campo()
    fonte_gaia()
    palazzi()
    people(shell)
    save(QID, None, vary=0.10, freq=0.06, plain=("gilt", "water", "glass", "tela"), join={"glass": "hierro", "madera": "hierro", "bronce": "hierro", "tela": "hierro", "gilt": "hierro", "lead": "hierro"})


if __name__ == "__main__":
    main()
