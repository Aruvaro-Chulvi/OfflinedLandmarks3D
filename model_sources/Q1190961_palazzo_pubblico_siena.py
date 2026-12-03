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
- The ring of palazzi round the Campo (OpenStreetMap outlines, clipped about 40 m from the square) as simple blocks
  with brick, stone or ochre walls, rows of windows and low tiled roofs, their fronts standing on the slope of the
  Campo; Palazzo Sansedoni with its merlons and its tower stumps.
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
from meshkit import (Mesh, merge, box, cyl, lathe, tube, triangulate, walls, cap, extrude, offset, normals,  # noqa: E402
                     ring_area, _orient, write_glb)
from review_ground import load_terrain  # noqa: E402

QID = "Q1190961"
HEADING = 318.3
rng = np.random.default_rng(1297)

# ── Colours ──────────────────────────────────────────────────────────────────
BRICK = (0.64, 0.38, 0.27)            # Sienese brick
BRICK_D = (0.52, 0.30, 0.22)
STONE = (0.72, 0.70, 0.65)            # the grey stone of the ground floor
TRAV = (0.90, 0.88, 0.82)             # travertine and white stone
MARBLE = (0.93, 0.92, 0.88)
DARK = (0.13, 0.11, 0.10)
GLASS = (0.20, 0.20, 0.21)
TILE = np.array((0.64, 0.42, 0.32))
CAMPO_BRICK = (0.70, 0.45, 0.34)      # the herringbone brick of the shell
PAVE = (0.58, 0.56, 0.53)             # the stone of the ring street
WATER = (0.30, 0.42, 0.44)
BLUE = (0.14, 0.22, 0.42)
GOLD = (0.80, 0.64, 0.28)
IRON = (0.12, 0.12, 0.12)
WALLS_C = [(0.66, 0.42, 0.30), (0.80, 0.62, 0.44), (0.82, 0.60, 0.50), (0.76, 0.68, 0.55), (0.72, 0.52, 0.38)]
WALLS_P = [0.35, 0.22, 0.15, 0.13, 0.15]
FOUND = 4.0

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


def L(x, z):
    """Level of the Campo (model y) at model x/z."""
    return _campo_raw(x, z) - _C0


def TG(x, z):
    """Terrain (model y) at model x/z."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    e, n = to_en(x, z)
    return _AT(e, n) - G0


# ── Helpers ──────────────────────────────────────────────────────────────────
def shade(c, k=0.04, r=None):
    r = rng if r is None else r
    return tuple(np.clip(np.asarray(c, float) * (1 + r.normal(0, k)), 0, 1))


def area(P):
    return abs(ring_area(P))


def centroid(P):
    P = np.asarray(P, float)
    return float(P[:, 0].mean()), float(P[:, 1].mean())


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def simplify(P, tol=0.12, min_edge=0.45, dev=0.0):
    P = _orient(P, True)
    while len(P) > 3:
        best, bi = None, None
        for i in range(len(P)):
            a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]
            tri = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2
            off = 2 * tri / max(math.dist(a, c), 1e-6)
            score = 0.0 if (tri < tol or math.dist(a, b) < min_edge) else (off if off < dev else None)
            if score is not None and (best is None or score < best):
                best, bi = score, i
        if bi is None:
            break
        P = P[:bi] + P[bi + 1:]
    return P


def in_poly(x, z, P):
    ins = False
    for i in range(len(P)):
        (xa, za), (xb, zb) = P[i], P[i - 1]
        if (za > z) != (zb > z) and x < (xb - xa) * (z - za) / ((zb - za) or 1e-12) + xa:
            ins = not ins
    return ins


def seg_dist(p, a, b):
    a = np.asarray(a); b = np.asarray(b); p = np.asarray(p)
    d = b - a
    t = np.clip(np.dot(p - a, d) / max(np.dot(d, d), 1e-12), 0, 1)
    return float(np.linalg.norm(a + t * d - p))


def ring_dist(p, R):
    return min(seg_dist(p, R[i], R[(i + 1) % len(R)]) for i in range(len(R)))


# ── A façade line: s along it, d out of it, y up ────────────────────────────
class Edge:
    def __init__(self, a, b, away=None, toward=None):
        self.a = np.array(a, float); b = np.array(b, float)
        v = b - self.a
        self.L = float(np.linalg.norm(v))
        self.u = v / self.L
        self.n = np.array([self.u[1], -self.u[0]])
        mid = self.a + v / 2
        if away is not None and np.dot(self.n, np.array(away) - mid) > 0:
            self.n = -self.n
        if toward is not None and np.dot(self.n, np.array(toward) - mid) < 0:
            self.n = -self.n

    def xz(self, s, d):
        p = self.a + self.u * s + self.n * d
        return float(p[0]), float(p[1])

    def P(self, s, d, y):
        x, z = self.xz(s, d)
        return (x, y, z)

    def box(self, s0, s1, y0, y1, d0, d1, c):
        if s1 < s0: s0, s1 = s1, s0
        if d1 < d0: d0, d1 = d1, d0
        m = box(s1 - s0, y1 - y0, d1 - d0, c).R(0, math.atan2(-self.u[1], self.u[0]), 0)
        x, z = self.xz((s0 + s1) / 2, (d0 + d1) / 2)
        return m.T(x, y0, z)

    def poly(self, pts, d, c):
        P2, T = triangulate(pts)
        V = [self.P(s, d, y) for s, y in P2]
        m = Mesh(V, T, c)
        if len(T):
            a, b, cc = (np.array(V[i]) for i in T[0])
            nr = np.cross(b - a, cc - a)
            if nr[0] * self.n[0] + nr[2] * self.n[1] < 0:
                m.f = m.f[:, ::-1]
        return m

    def quad(self, sc, w, y0, y1, d, c):
        return self.poly([(sc - w / 2, y0), (sc + w / 2, y0), (sc + w / 2, y1), (sc - w / 2, y1)], d, c)

    def arch(self, sc, w, y0, y1, d, c, seg=6):
        """An opening with a round head (y1 = crown)."""
        r = w / 2; ys = y1 - r
        pts = [(sc - r, y0), (sc + r, y0)] + [(sc + r * math.cos(t), ys + r * math.sin(t)) for t in np.linspace(0, math.pi, seg + 1)]
        return self.poly(pts, d, c)

    def pointed(self, sc, w, y0, y1, d, c, seg=4, k=0.8):
        """An opening with a pointed (Gothic) head, y1 = apex; arcs of radius k·w."""
        r = w / 2; R = k * w
        a_max = math.acos((R - r) / R)
        hh = R * math.sin(a_max)
        ys = y1 - hh
        right = [(sc + r - R + R * math.cos(t), ys + R * math.sin(t)) for t in np.linspace(0, a_max, seg + 1)]
        left = [(2 * sc - x, y) for x, y in right[::-1]][1:]
        pts = [(sc - r, y0), (sc + r, y0)] + right + left[:-1] + [(sc - r, ys)]
        return self.poly(pts, d, c)

    def prism(self, pts, d0, d1, c):
        P2, T = triangulate(pts)
        out = [self.poly(pts, d1, c)]
        back = self.poly(pts, d0, c); back.f = back.f[:, ::-1]; out.append(back)
        n = len(P2)
        V, F = [], []
        for i in range(n):
            (s0, y0), (s1, y1) = P2[i], P2[(i + 1) % n]
            o = len(V)
            V += [self.P(s0, d0, y0), self.P(s1, d0, y1), self.P(s1, d1, y1), self.P(s0, d1, y0)]
            F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        out.append(Mesh(V, F, c))
        return merge(out)


def ring_edges(ring, minL=0.3):
    R = _orient(ring, True)
    return [Edge(R[i], R[(i + 1) % len(R)]) for i in range(len(R)) if math.dist(R[i], R[(i + 1) % len(R)]) > minL]


def merlons(e, s0, s1, y0, h, d0, d1, w, gap, c):
    parts = []
    n = max(1, int((s1 - s0 + gap) / (w + gap)))
    tot = n * w + (n - 1) * gap
    s = s0 + (s1 - s0 - tot) / 2
    for i in range(n):
        parts.append(e.box(s, s + w, y0, y0 + h, d0, d1, c))
        s += w + gap
    return parts


def crown(ring, y0, c, arch_h=1.0, out=0.45, par=1.5, mh=1.7, mw=1.0, gap=0.85, step=1.25):
    """The Sienese top: a band of small corbelled arches standing out, a parapet and Guelph (square) merlons."""
    parts = []
    for e in ring_edges(ring, 0.8):
        L = e.L
        n = max(1, int(L / step))
        st = L / n
        parts.append(e.box(-out, L + out, y0 + arch_h * 0.55, y0 + arch_h, -0.3, out, c))
        for i in range(n + 1):
            parts.append(e.box(i * st - 0.16, i * st + 0.16, y0, y0 + arch_h * 0.6, -0.2, out * 0.8, shade(c, 0.02)))
        parts.append(e.box(-out, L + out, y0 + arch_h, y0 + arch_h + par, out - 0.5, out, c))
        parts += merlons(e, -out, L + out, y0 + arch_h + par, mh, out - 0.5, out, mw, gap, c)
    return parts


# ── Roofs (from the San Gimignano model) ─────────────────────────────────────
def axes(P):
    A = np.asarray(P, float)
    best = None
    for i in range(len(A)):
        e = A[(i + 1) % len(A)] - A[i]
        if np.hypot(*e) < 1e-6:
            continue
        ang = math.atan2(e[1], e[0])
        u = np.array([math.cos(ang), math.sin(ang)]); v = np.array([-u[1], u[0]])
        pu, pv = A @ u, A @ v
        ar = (pu.max() - pu.min()) * (pv.max() - pv.min())
        if best is None or ar < best[0]:
            best = (ar, ang, pu, pv, u, v)
    _, ang, pu, pv, u, v = best
    if pu.max() - pu.min() < pv.max() - pv.min():
        ang += math.pi / 2
        u, v, pu, pv = v, -u, pv, -pu
    cu, cv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
    c = u * cu + v * cv
    return ang, (pu.max() - pu.min()) / 2, (pv.max() - pv.min()) / 2, (float(c[0]), float(c[1]))


def convex_pieces(P, holes=()):
    pts, tris = triangulate(P, holes)
    polys = [list(t) for t in tris]

    def convex(ix):
        n = len(ix)
        for i in range(n):
            a, b, c = pts[ix[i - 1]], pts[ix[i]], pts[ix[(i + 1) % n]]
            if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) < -1e-9:
                return False
        return True

    merged = True
    while merged:
        merged = False
        edge = {}
        for pi, poly in enumerate(polys):
            for i in range(len(poly)):
                edge[(poly[i], poly[(i + 1) % len(poly)])] = pi
        for (a, b), pi in list(edge.items()):
            pj = edge.get((b, a))
            if pj is None or pj == pi:
                continue
            p1, p2 = polys[pi], polys[pj]
            i1 = p1.index(b); i2 = p2.index(a)
            new = [p1[(i1 + k) % len(p1)] for k in range(len(p1) - 1)] + [p2[(i2 + k) % len(p2)] for k in range(len(p2) - 1)]
            if len(set(new)) == len(new) and convex(new):
                polys = [p for k, p in enumerate(polys) if k not in (pi, pj)] + [new]
                merged = True
                break
    return [[tuple(pts[i]) for i in poly] for poly in polys]


def hip_roof(Q, eave, c, pitch=20.0, max_d=7.0):
    Q = _orient(Q, True)
    ang, hu, hv, (cx, cz) = axes(Q)
    u = np.array([math.cos(ang), math.sin(ang)])
    half = max(0.0, hu - hv)
    rise = min(hv, max_d) * math.tan(math.radians(pitch))
    cc = np.array((cx, cz))

    def ridge(p):
        t = float(np.clip(np.dot(np.asarray(p) - cc, u), -half, half))
        return cc + u * t

    V, F = [], []
    for i in range(len(Q)):
        a, b = np.asarray(Q[i]), np.asarray(Q[(i + 1) % len(Q)])
        ra, rb = ridge(a), ridge(b)
        o = len(V)
        V += [(a[0], eave, a[1]), (b[0], eave, b[1]), (rb[0], eave + rise, rb[1]), (ra[0], eave + rise, ra[1])]
        tri = [(o, o + 1, o + 2), (o, o + 2, o + 3)] if np.linalg.norm(ra - rb) > 1e-6 else [(o, o + 1, o + 2)]
        for f in tri:
            p0, p1, p2 = (np.array(V[k]) for k in f)
            n = np.cross(p1 - p0, p2 - p0)
            F.append(f if n[1] >= 0 else (f[0], f[2], f[1]))
    return Mesh(V, F, c)


def tile_colour(r):
    c = TILE * (1 + r.normal(0, 0.06))
    if r.random() < 0.3:
        c = c * 0.75 + np.array((0.55, 0.47, 0.41)) * 0.25
    return tuple(np.clip(c, 0, 1))


def roofs(P, holes, eave, c, pitch=18.0, max_d=4.5):
    return [hip_roof(Q, eave, c, pitch=pitch, max_d=max_d) for Q in convex_pieces(P, holes) if area(Q) > 0.3]


def edge_windows(e, g, top, step, w, h, storey, first, c=DARK, skip=0.0, seed=0, d=0.04):
    r = np.random.default_rng(seed)
    out = []
    if e.L < 3.0:
        return out
    n = max(1, int(e.L / step))
    for k in range(n):
        sc = (k + 0.5) * e.L / n
        y = g + first
        while y + h < top - 0.8:
            if r.random() >= skip:
                out.append(e.quad(sc, w, y, y + h, d, c))
            y += storey
    return out


# ── The Palazzo Pubblico ─────────────────────────────────────────────────────
Y_STONE, W1, W2 = 8.0, (8.3, 12.0), (16.2, 19.9)
Y_E, Y_W, Y_C = 20.8, 23.9, 29.0             # where the corbelled arches start: east wing, west wing, central body
CAMPO_PT = tf(-50.0, 60.0)                   # a point in the Campo


def base_of(P):
    P = np.asarray(P, float)
    g = TG(P[:, 0], P[:, 1])
    return float(min(g.min(), 0.0)) - FOUND


def window_row_trifora(e, sc, y0, y1):
    out = [e.pointed(sc, 2.7, y0 - 0.25, y1 + 0.35, 0.03, TRAV),            # the white stone arch
           e.pointed(sc, 2.25, y0, y1, 0.06, GLASS)]
    for k in (-1, 1):
        out.append(e.quad(sc + k * 0.37, 0.14, y0, y1 - 1.0, 0.09, TRAV))    # the two little columns
    out.append(e.box(sc - 1.45, sc + 1.45, y0 - 0.3, y0, 0.0, 0.22, TRAV))
    return out


def front_bays(e, n, y_top_floor, ground=True, door_at=()):
    """Ground floor arches in stone and the two rows of three-light windows on a stretch of the front."""
    out = []
    st = e.L / n
    for i in range(n):
        sc = (i + 0.5) * st
        if ground:
            out.append(e.pointed(sc, min(3.1, st - 0.5), 0.2, 6.9, 0.16, (0.82, 0.80, 0.75)))
            door = i in door_at
            out.append(e.pointed(sc, 2.2 if door else 1.9, 0.0 if door else 1.6, 5.6, 0.20, (0.28, 0.20, 0.14) if door else DARK))
            out.append(e.quad(sc, 2.5, 5.75, 6.15, 0.22, (0.85, 0.83, 0.78)))       # the lintel inside the arch
        for y0, y1 in (W1, W2):
            out += window_row_trifora(e, sc, y0, y1)
    return out


def palazzo():
    parts = []
    camp = CAMPO_PT
    W = [tf(*p) for p in WING_W_EN]
    C = [tf(*p) for p in CENTRAL_EN]
    E = [tf(*p) for p in WING_E_EN]
    REAR = [tf(*p) for p in PALAZZO_EN[:19]] + TF([(-0.69, 35.15), (-6.65, 27.22), (-7.50, 26.85), (-15.37, 16.38),
                                                   (-9.23, 10.31), (-26.80, -6.78), (-32.23, 0.65), (-45.99, -7.31),
                                                   (-33.38, -29.79), (-30.02, -27.80)])
    REAR = simplify(REAR, tol=0.3)
    COURT = TF(COURT_EN)
    W, C, E = simplify(W), simplify(C), simplify(E)

    # the blocks: walls of brick from below the ground, the ground floor of stone on the front
    parts.append(extrude(W, base_of(W), Y_W, BRICK, top_c=BRICK_D))
    parts.append(extrude(C, base_of(C), Y_C, BRICK, top_c=BRICK_D))
    parts.append(extrude(E, base_of(E), Y_E, BRICK, top_c=BRICK_D))
    yr = 21.0
    parts.append(extrude(REAR, base_of(REAR), yr, BRICK, holes=[COURT], top=False))
    parts.append(cap(COURT, 0.05, (0.62, 0.52, 0.44)))
    parts += crown(REAR, yr - 1.0, shade(BRICK, 0.02), out=0.35, par=0.9, mh=1.3)
    parts += crown(COURT, yr - 1.0, shade(BRICK, 0.02), out=0.35, par=0.9, mh=1.3)
    parts += roofs(offset(REAR, -0.5), [offset(COURT, 0.5)], yr - 0.6, tile_colour(rng), pitch=16, max_d=4.0)

    # the rear faces: rows of windows down the slope, the Loggia dei Nove towards the Piazza del Mercato
    for e in ring_edges(REAR, 3.0):
        mid = e.xz(e.L / 2, 0)
        if ring_dist(mid, C + W + E) < 1.0 or in_poly(*e.xz(e.L / 2, 1.0), C) or in_poly(*e.xz(e.L / 2, 1.0), W) or in_poly(*e.xz(e.L / 2, 1.0), E):
            continue
        g = float(TG(*mid))
        g = min(g, 0.0)
        parts += edge_windows(e, g, yr - 1.0, 4.2, 1.3, 2.4, 4.6, 3.0, seed=int(e.L * 100))
    for e in ring_edges(COURT, 3.0):
        e.n = -e.n
        parts += edge_windows(e, 0.0, yr - 1.0, 4.0, 1.6, 2.6, 6.0, 3.0, seed=int(e.L * 77), d=0.06)

    # the front: west wing, central body, east wing (the concave façade on the Campo)
    fw = Edge(tf(-50.84, 0.50), tf(-37.09, 7.69), toward=camp)
    fc = Edge(tf(-37.09, 7.69), tf(-21.24, 22.16), toward=camp)
    fe = Edge(tf(-21.24, 22.16), tf(-13.78, 31.86), toward=camp)
    for e, n, top in ((fw, 4, Y_W), (fc, 6, Y_C), (fe, 3, Y_E)):
        parts.append(e.box(-0.05, e.L + 0.05, -FOUND, Y_STONE, -0.3, 0.12, STONE))           # the stone ground floor
        for y in np.arange(0.9, Y_STONE, 0.85):
            parts.append(e.quad(e.L / 2, e.L, y, y + 0.05, 0.13, (0.62, 0.60, 0.56)))
        for y, hgt in ((Y_STONE, 0.3), (13.6, 0.22), (20.0, 0.22)):
            if y < top:
                parts.append(e.box(-0.05, e.L + 0.05, y, y + hgt, -0.2, 0.2, TRAV))
        parts += front_bays(e, n, top, door_at=(1, 4) if e is fc else ((2,) if e is fw else ()))
    # the west wing's top floor (Carlo Fontana, 1680) and the central body's top floor with the IHS disc
    for i in range(4):
        parts.append(fw.arch((i + 0.5) * fw.L / 4, 1.0, 21.3, 23.2, 0.05, DARK))
    for f in (0.2, 0.4, 0.85):
        sc = f * fc.L
        parts.append(fc.arch(sc, 2.0, 23.6, 26.8, 0.03, TRAV))
        parts.append(fc.arch(sc - 0.5, 0.8, 23.8, 26.3, 0.06, DARK))
        parts.append(fc.arch(sc + 0.5, 0.8, 23.8, 26.3, 0.06, DARK))
    sd = 0.65 * fc.L
    x, z = fc.xz(sd, 0.1)
    rot = math.atan2(-fc.u[1], fc.u[0])
    disc = cyl(2.0, 2.0, 0.18, GOLD, 24).R(math.pi / 2, 0, 0)
    inner = cyl(1.45, 1.45, 0.24, BLUE, 20).R(math.pi / 2, 0, 0)
    ihs = B(-0.75, 0.75, -0.35, 0.35, -0.16, 0.16, GOLD)
    for m in (disc, inner, ihs):
        m.R(0, rot, 0)
        parts.append(m.T(x, 26.2, z))
    for k in range(16):                         # the flaming rays
        a = k * math.pi / 8
        p = [(sd + 2.0 * math.cos(a - 0.12), 26.2 + 2.0 * math.sin(a - 0.12)), (sd + 2.0 * math.cos(a + 0.12), 26.2 + 2.0 * math.sin(a + 0.12)),
             (sd + 2.6 * math.cos(a), 26.2 + 2.6 * math.sin(a))]
        parts.append(fc.poly(p, 0.12, GOLD))
    # crowns: corbelled arches, parapet, Guelph merlons
    parts += crown(C, Y_C, shade(BRICK, 0.02), arch_h=1.0, out=0.5, par=1.7, mh=1.8)
    parts += crown(W, Y_W, shade(BRICK, 0.02), arch_h=0.9, out=0.45, par=0.6, mh=1.6)
    parts += crown(E, Y_E, shade(BRICK, 0.02), arch_h=0.9, out=0.45, par=0.6, mh=1.6)
    # the two bell gables on the central body
    ytop = Y_C + 1.0 + 1.7
    for s0, s1 in ((fc.L - 3.6, fc.L + 0.5), (0.27 * fc.L, 0.27 * fc.L + 3.4)):
        g = fc.box(s0, s1, ytop, ytop + 4.1, -1.2, 0.5, shade(BRICK, 0.02))
        parts.append(g)
        parts.append(fc.arch((s0 + s1) / 2, 1.3, ytop + 0.5, ytop + 3.1, 0.52, DARK))
        parts += merlons(fc, s0, s1, ytop + 4.1, 1.1, -1.2, 0.5, 0.8, 0.7, shade(BRICK, 0.02))
    return parts, (fw, fc, fe)


# ── Torre del Mangia ─────────────────────────────────────────────────────────
T_SHAFT, T_MACH, T_GAL, T_MER = 63.5, 69.5, 74.3, 75.6
T_BEL, T_BCR, T_TOP = 83.0, 85.0, 88.0


def tower():
    parts = []
    corners = TF([(-13.14, 32.25), (-7.07, 40.21), (-0.69, 35.15), (-6.65, 27.22)])
    sh = simplify(corners)
    parts.append(extrude(sh, base_of(sh), T_SHAFT, BRICK, top=False))
    cx, cz = centroid(sh)
    front = Edge(corners[0], corners[1], toward=CAMPO_PT)
    # putlog holes and slit windows, the clock on the front
    for e in ring_edges(sh):
        for y in np.arange(24.0, T_SHAFT - 2, 7.5):
            parts.append(e.quad(e.L / 2, 0.45, y, y + 1.5, 0.04, DARK))
        for y in np.arange(4.0, T_SHAFT, 2.2):
            for s in np.arange(1.0, e.L - 0.5, 1.6):
                parts.append(e.quad(s, 0.16, y, y + 0.16, 0.03, BRICK_D))
    rot = math.atan2(-front.u[1], front.u[0])
    x, z = front.xz(front.L / 2, 0.08)
    for m in (cyl(2.1, 2.1, 0.15, (0.95, 0.94, 0.90), 24).R(math.pi / 2, 0, 0),
              tube([(2.15 * math.cos(t), 2.15 * math.sin(t), 0) for t in np.linspace(0, 2 * math.pi, 25)], 0.1, TRAV, 5),
              B(-0.05, 0.05, 0, 1.6, -0.12, 0.12, IRON).R(0, 0, 0.5), B(-0.05, 0.05, 0, 1.1, -0.14, 0.14, IRON).R(0, 0, -2.0)):
        m.R(0, rot, 0)
        parts.append(m.T(x, 29.5, z))
    # the travertine crown: tall corbels flaring out, small arches, the gallery wall and its merlons
    OUT = 1.3
    for e in ring_edges(sh):
        L = e.L
        n = 5 if L > 9 else 4
        st = (L + 2 * OUT) / n
        for i in range(n + 1):
            s = -OUT + i * st
            for k in range(4):                 # each corbel steps out in four courses
                y0 = T_SHAFT + k * (T_MACH - T_SHAFT - 0.8) / 4
                parts.append(e.box(s - 0.32, s + 0.32, y0, y0 + (T_MACH - T_SHAFT - 0.8) / 4 + 0.02, -0.3, OUT * (k + 1) / 4, TRAV))
        for i in range(n):
            sc = -OUT + (i + 0.5) * st
            ra = (st - 0.64) / 2
            parts.append(e.quad(sc, st - 0.64, T_SHAFT, T_MACH - 0.8 - ra * 0.3, 0.02, (0.46, 0.43, 0.39)))
            pts = [(sc - ra, T_MACH - 0.8 - 0.5), (sc + ra, T_MACH - 0.8 - 0.5)] + \
                  [(sc + ra * math.cos(t), T_MACH - 0.8 - 0.5 + ra * 0.8 * math.sin(t)) for t in np.linspace(0, math.pi, 7)][1:-1]
            parts.append(e.poly(pts, OUT - 0.3, DARK))
        parts.append(e.box(-OUT, L + OUT, T_MACH - 0.8, T_MACH, -0.3, OUT, TRAV))
        parts.append(e.box(-OUT, L + OUT, T_MACH, T_GAL, OUT - 0.55, OUT, TRAV))
        for i in range(3 if L > 9 else 2):
            parts.append(e.quad(L * (i + 1) / (4 if L > 9 else 3), 0.9, T_MACH + 1.6, T_MACH + 3.3, OUT + 0.02, (0.55, 0.50, 0.42)))
        parts.append(e.box(-OUT - 0.1, L + OUT + 0.1, T_GAL - 0.3, T_GAL, OUT - 0.6, OUT + 0.12, shade(TRAV, 0.02)))
        parts += merlons(e, -OUT, L + OUT, T_GAL, T_MER - T_GAL, OUT - 0.55, OUT, 1.0, 0.95, TRAV)
        # gargoyles at the corners
        x, z = e.xz(-OUT, OUT)
        parts.append(B(-0.25, 0.25, T_MACH - 1.5, T_MACH - 1.0, -0.25, 0.25, (0.45, 0.43, 0.40)).T(x + (x - cx) * 0.08, 0, z + (z - cz) * 0.08))
    parts.append(cap(offset(sh, OUT - 0.5), T_MER - 1.6, (0.62, 0.60, 0.56)))           # floor of the gallery
    # the belfry: a narrower square block with tall arches and its own corbelled, crenellated top
    bel = [(cx + (p[0] - cx) * 0.62, cz + (p[1] - cz) * 0.62) for p in sh]
    parts.append(extrude(bel, T_MER - 1.6, T_BEL, TRAV, top=False))
    for e in ring_edges(bel):
        parts.append(e.arch(e.L / 2, e.L * 0.42, T_MER - 0.3, T_BEL - 1.0, 0.03, DARK))
        for i in range(4):
            s = (i + 0.5) * e.L / 4
            for k in range(3):
                y0 = T_BEL + k * 0.6
                parts.append(e.box(s - 0.25, s + 0.25, y0, y0 + 0.62, -0.2, 0.6 * (k + 1) / 3, TRAV))
        parts.append(e.box(-0.6, e.L + 0.6, T_BEL + 1.8, T_BCR + 0.5, -0.2, 0.6, TRAV))
        parts += merlons(e, -0.6, e.L + 0.6, T_BCR + 0.5, T_TOP - T_BCR - 0.5, 0.15, 0.6, 0.9, 0.9, TRAV)
    parts.append(cap(offset(bel, 0.3), T_BCR - 0.2, (0.60, 0.58, 0.54)))
    # the iron cage with the bell (Sunto), the vane and the lightning rod
    for a in (0.0, math.pi / 2):
        pts = [(cx + 2.2 * math.cos(t) * math.cos(a + rot), T_BCR + 0.5 + 6.2 * math.sin(t), cz - 2.2 * math.cos(t) * math.sin(a + rot))
               for t in np.linspace(0, math.pi, 13)]
        parts.append(tube(pts, 0.08, IRON, 5))
    parts.append(lathe([(1.0, 0), (1.05, 0.5), (0.75, 1.1), (0.45, 1.5), (0.0, 1.6)], (0.30, 0.26, 0.18), 10).T(cx, T_BCR + 1.6, cz))
    parts.append(cyl(0.05, 0.03, 102.0 - T_BCR - 6.7, IRON, 5).T(cx, T_BCR + 6.7, cz))
    vane = B(0.0, 1.3, 0, 0.8, -0.03, 0.03, IRON).R(0, rot, 0)
    parts.append(vane.T(cx, T_BCR + 8.3, cz))
    return parts


# ── Cappella di Piazza ───────────────────────────────────────────────────────
def chapel():
    parts = []
    a, b, c, d = TF([(-18.13, 36.49), (-12.31, 43.83), (-6.92, 39.67), (-12.60, 32.23)])
    F = Edge(a, b, toward=CAMPO_PT)               # the front, towards the Campo
    W_, D_ = F.L, math.dist(b, c)
    g = 0.2
    pier, YA, YE, YT = 1.45, 8.0, 9.6, 11.0
    parts.append(F.box(-0.3, W_ + 0.3, -FOUND, g + 0.5, -D_, 0.6, (0.80, 0.78, 0.74)))      # the platform and a step
    for s0 in (0.0, W_ - pier):
        for d0 in (-pier, -D_):
            parts.append(F.box(s0, s0 + pier, g + 0.5, YA, d0, d0 + pier, MARBLE))
    for s0 in (0.0, W_ - pier):                    # the niches with the saints on the front piers
        for y in (2.4, 5.2):
            parts.append(F.arch(s0 + pier / 2, 0.75, y, y + 2.2, 0.03, (0.55, 0.52, 0.48)))
    # front arch and side arches with their spandrels
    sp = W_ - 2 * pier
    r = sp / 2
    ys = YA - r * 0.55
    pts = [(pier, YE), (pier, ys)] + [(W_ / 2 + r * math.cos(t), ys + r * 0.55 * math.sin(t)) for t in np.linspace(math.pi, 0, 11)][1:-1] + [(W_ - pier, ys), (W_ - pier, YE)]
    parts.append(F.prism(pts, -pier, 0.0, MARBLE))
    for s_side, sgn in ((0.0, -1), (W_, 1)):
        Es = Edge(F.xz(s_side, 0.0), F.xz(s_side, -D_))
        Es.n = F.u * sgn
        sp2 = D_ - 2 * pier
        r2 = sp2 / 2
        ys2 = YA - r2
        p2 = [(pier, YE), (pier, ys2)] + [(D_ / 2 + r2 * math.cos(t), ys2 + r2 * math.sin(t)) for t in np.linspace(math.pi, 0, 9)][1:-1] + [(D_ - pier, ys2), (D_ - pier, YE)]
        parts.append(Es.prism(p2, -pier, 0.0, MARBLE))
        parts.append(Es.box(pier, D_ - pier, g + 0.5, g + 1.6, -0.6, -0.1, (0.86, 0.84, 0.80)))    # the marble enclosure
    parts.append(F.box(-0.2, W_ + 0.2, YA, YE, -D_ - 0.1, 0.25, shade(MARBLE, 0.02)))
    parts.append(F.box(-0.4, W_ + 0.4, YE, YE + 0.45, -D_ - 0.2, 0.45, MARBLE))
    parts.append(F.box(0.0, W_, YE + 0.45, YT, -D_, 0.1, shade(MARBLE, 0.02)))
    for i in range(7):                             # the fanciful top of Federighi
        s = (i + 0.5) * W_ / 7
        parts.append(F.quad(s, 0.55, YE + 0.7, YT - 0.2, 0.12, (0.72, 0.70, 0.64)))
    parts.append(F.box(0.1, W_ - 0.1, g + 0.5, YA - 1.0, -D_, -D_ + 0.3, (0.36, 0.30, 0.26)))  # the altar wall (Sodoma's fresco)
    for s in (0.0, W_):
        x, z = F.xz(s, 0.3)
        parts.append(lathe([(0.25, 0), (0.25, 0.6), (0.1, 1.0), (0.0, 1.05)], MARBLE, 8).T(x, YT, z))
    # low hipped roof covered in lead
    q = [F.xz(-0.3, 0.5), F.xz(W_ + 0.3, 0.5), F.xz(W_ + 0.3, -D_), F.xz(-0.3, -D_)]
    parts.append(hip_roof(q, YT, (0.52, 0.53, 0.54), pitch=18, max_d=4.0))
    return parts


# ── Piazza del Campo ─────────────────────────────────────────────────────────
def resample(R, step):
    R = list(R)
    out = []
    for i in range(len(R)):
        a, b = np.array(R[i]), np.array(R[(i + 1) % len(R)])
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        for k in range(n):
            out.append(tuple(a + (b - a) * k / n))
    return out


def ray_hit(o, d, R, tmin):
    best = None
    for i in range(len(R)):
        a, b = np.array(R[i]), np.array(R[(i + 1) % len(R)])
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


def campo():
    parts = []
    shell = _orient(offset(TF(TRACK_EN), -3.0), True)
    shell = simplify(shell, tol=0.05, min_edge=0.3)
    S = resample(shell, 2.0)
    G = np.array((GX, GZ))
    NT = 14
    # the brick shell: a fan of rings from the Gavinone to the edge
    V, F_, C_ = [list(G) + [0]], [], []
    V = [(GX, float(L(GX, GZ)) + 0.03, GZ)]
    C_.append(CAMPO_BRICK)
    r = np.random.default_rng(1333)
    idx = {}
    for i, p in enumerate(S):
        for k in range(1, NT + 1):
            t = k / NT
            q = G + (np.array(p) - G) * t
            idx[(i, k)] = len(V)
            V.append((q[0], float(L(*q)) + 0.03, q[1]))
            C_.append(shade(CAMPO_BRICK, 0.035, r))
    n = len(S)
    for i in range(n):
        j = (i + 1) % n
        F_.append((0, idx[(j, 1)], idx[(i, 1)]))
        for k in range(1, NT):
            a, b, c, d = idx[(i, k)], idx[(j, k)], idx[(j, k + 1)], idx[(i, k + 1)]
            F_ += [(a, b, c), (a, c, d)]
    m = Mesh(V, F_, np.array(C_))
    if normals(m)[:, 1].mean() < 0:
        m.f = m.f[:, ::-1]
    parts.append(m)
    # the Gavinone: the drain framed in stone
    parts.append(cyl(1.0, 1.0, 0.12, TRAV, 12).T(GX, float(L(GX, GZ)) - 0.02, GZ))
    parts.append(cyl(0.55, 0.55, 0.14, (0.25, 0.24, 0.22), 10).T(GX, float(L(GX, GZ)) - 0.02, GZ))
    # the travertine band round the shell
    for i in range(n):
        p0, p1 = np.array(S[i]), np.array(S[(i + 1) % n])
        q0, q1 = G + (p0 - G) * 0.985, G + (p1 - G) * 0.985
        quad = [p0, p1, q1, q0]
        VV = [(q[0], float(L(*q)) + 0.07, q[1]) for q in quad]
        mm = Mesh(VV, [(0, 1, 2), (0, 2, 3)], TRAV)
        if normals(mm)[:, 1].mean() < 0:
            mm.f = mm.f[:, ::-1]
        parts.append(mm)
    # the eight travertine strips that make the nine sectors
    A = tf(-58.13, 5.30); Bp = tf(14.16, 72.81)                 # the ends of the straight edge along the palazzo
    angA = math.atan2(A[1] - GZ, A[0] - GX); angB = math.atan2(Bp[1] - GZ, Bp[0] - GX)
    up = math.atan2(1.0, 0.0)                                   # +z, away from the palazzo
    def unwrap(a):
        while a < up - math.pi: a += 2 * math.pi
        while a > up + math.pi: a -= 2 * math.pi
        return a
    a0, a1 = sorted((unwrap(angA), unwrap(angB)))
    for k in range(1, 9):
        a = a0 + (a1 - a0) * k / 9
        dvec = np.array((math.cos(a), math.sin(a)))
        t = ray_hit(G, dvec, shell, 0.5)
        if t is None:
            continue
        nrm = np.array((-dvec[1], dvec[0]))
        V2, F2 = [], []
        segs = 16
        for s in range(segs + 1):
            q = G + dvec * (1.4 + (t - 1.4) * s / segs)
            w = 0.35 + 0.25 * s / segs
            for side in (-1, 1):
                pnt = q + nrm * w * side
                V2.append((pnt[0], float(L(*pnt)) + 0.08, pnt[1]))
        for s in range(segs):
            o = 2 * s
            F2 += [(o, o + 1, o + 3), (o, o + 3, o + 2)]
        mm = Mesh(V2, F2, TRAV)
        if normals(mm)[:, 1].mean() < 0:
            mm.f = mm.f[:, ::-1]
        parts.append(mm)
    # the stone ring street, from the edge of the shell to the fronts of the buildings
    outer = TF(CAMPO_EN)
    V3, F3, C3 = [], [], []
    rr = np.random.default_rng(1347)
    rows = []
    for i, p in enumerate(S):
        p = np.array(p)
        dvec = (p - G) / np.linalg.norm(p - G)
        t0 = float(np.linalg.norm(p - G))
        t = ray_hit(G, dvec, outer, t0 + 0.2)
        t = min(t if t is not None else t0 + 14.0, t0 + 26.0) + 2.5
        row = []
        for k in range(4):
            q = G + dvec * (t0 + (t - t0) * k / 3)
            row.append(len(V3))
            V3.append((q[0], float(L(*q)) + 0.02, q[1]))
            C3.append(shade(PAVE, 0.03, rr))
        rows.append(row)
    for i in range(n):
        j = (i + 1) % n
        for k in range(3):
            a, b, c, d = rows[i][k], rows[j][k], rows[j][k + 1], rows[i][k + 1]
            F3 += [(a, b, c), (a, c, d)]
    m3 = Mesh(V3, F3, np.array(C3))
    if normals(m3)[:, 1].mean() < 0:
        m3.f = m3.f[:, ::-1]
    parts.append(m3)
    # the bollards (colonnine) of travertine round the shell
    for p in resample(shell, 4.6):
        q = G + (np.array(p) - G) * 1.004
        gy = float(L(*q))
        parts.append(cyl(0.2, 0.17, 1.15, TRAV, 6).T(q[0], gy - 0.3, q[1]))
        parts.append(cyl(0.24, 0.0, 0.25, TRAV, 6).T(q[0], gy + 0.85, q[1]))
    return parts, shell


def fonte_gaia():
    parts = []
    P = TF(FONTE_EN)
    cx, cz = centroid(P)
    g = float(L(cx, cz))
    lo = min(float(L(*p)) for p in P) - 0.4
    front = Edge(P[3], P[2], toward=tf(-60.0, 40.0))         # the open side, towards the palazzo (low rim)
    W_, D_ = front.L, math.dist(P[2], P[1])
    parts.append(front.box(-0.5, W_ + 0.5, lo - 1.0, g - 0.05, -D_ - 0.6, 0.5, (0.80, 0.78, 0.74)))
    parts.append(front.box(0.0, W_, g - 0.05, g + 0.25, -D_, 0.0, WATER))
    parts.append(front.box(-0.5, W_ + 0.5, g - 0.05, g + 0.55, 0.0, 0.5, MARBLE))           # the front rim
    parts.append(front.box(-0.5, W_ + 0.5, g - 0.05, g + 2.7, -D_ - 0.6, -D_, MARBLE))     # the back with the reliefs
    for i in range(7):
        s = (i + 0.5) * W_ / 7
        parts.append(front.arch(s, 1.0, g + 0.9, g + 2.4, -D_ + 0.02, (0.70, 0.68, 0.62)))
        parts.append(front.box(s - 0.25, s + 0.25, g + 0.9, g + 2.0, -D_ + 0.02, -D_ + 0.4, (0.86, 0.84, 0.80)))
    for s0, s1 in ((-0.5, 0.0), (W_, W_ + 0.5)):                                              # the sides step down
        for k in range(3):
            d0 = -D_ + k * D_ / 3; d1 = -D_ + (k + 1) * D_ / 3
            parts.append(front.box(s0, s1, g - 0.05, g + 2.3 - k * 0.45, d0, d1, MARBLE))
    for s in (-0.25, W_ + 0.25):                                                             # the two figures on the front corners
        x, z = front.xz(s, 0.25)
        parts.append(cyl(0.3, 0.3, 1.2, MARBLE, 8).T(x, g + 0.55, z))
        parts.append(sphere(0.32, MARBLE, 8, 5).S(1.3, 1, 0.8).T(x, g + 2.0, z))
    # the iron fence round it
    fr = TF(FONTE_FENCE_EN)
    for i in range(len(fr)):
        a, b = fr[i], fr[(i + 1) % len(fr)]
        e = Edge(a, b)
        n = max(1, int(e.L / 2.0))
        for k in range(n + 1):
            x, z = e.xz(k * e.L / n, 0)
            gy = float(L(x, z))
            parts.append(cyl(0.05, 0.05, 1.0, IRON, 4).T(x, gy - 0.1, z))
        ga, gb = float(L(*a)), float(L(*b))
        parts.append(tube([(a[0], ga + 0.9, a[1]), (b[0], gb + 0.9, b[1])], 0.04, IRON, 4))
        parts.append(tube([(a[0], ga + 0.3, a[1]), (b[0], gb + 0.3, b[1])], 0.03, IRON, 4))
    return parts


# ── The ring of palazzi round the Campo ─────────────────────────────────────
SANSEDONI_TOWERS = {"way/1183399154": 39.0, "way/1183399153": 31.0}


def ring_houses():
    parts = []
    outer = TF(CAMPO_EN)
    for oid, name, hgt, P_en, holes_en in RING:
        P = simplify(TF(P_en), tol=0.2, dev=0.4)
        holes = [simplify(TF(h), tol=0.2) for h in holes_en if len(h) >= 3]
        holes = [h for h in holes if area(h) > 6]
        if len(P) < 3 or area(P) < 6:
            continue
        r = np.random.default_rng(zlib.crc32(oid.encode()) % 100000)
        # the front on the Campo: the vertex nearest the square's outline gives the level of its foot
        dists = [ring_dist(p, outer) for p in P]
        k = int(np.argmin(dists))
        gf = float(L(*P[k]))
        Pa = np.asarray(P)
        tg = TG(Pa[:, 0], Pa[:, 1])
        bottom = min(gf, float(tg.min())) - FOUND
        if oid in SANSEDONI_TOWERS:
            top = gf + SANSEDONI_TOWERS[oid] - 3.0
            col = shade(BRICK, 0.03, r)
            parts.append(extrude(P, bottom, top, col, top_c=BRICK_D))
            for e in ring_edges(P, 2.0):
                parts += edge_windows(e, gf, top, 3.0, 0.9, 1.6, 4.2, 22.0, seed=7)
            parts += crown(P, top, col, arch_h=0.7, out=0.3, par=0.5, mh=1.4, mw=0.8, gap=0.7)
            continue
        if hgt:
            h = float(hgt) - 2.5
        else:
            a = area(P)
            h = r.uniform(17.0, 20.0) if a > 250 else r.uniform(14.0, 18.0)
        eave = gf + h
        wall_c = WALLS_C[r.choice(len(WALLS_C), p=WALLS_P)]
        if name == "Palazzo Sansedoni":
            wall_c = BRICK
        wall_c = shade(wall_c, 0.04, r)
        parts.append(walls(P, bottom, eave, wall_c))
        for hh in holes:
            parts.append(walls(hh, bottom, eave, wall_c, hole=True))
            parts.append(cap(hh, float(TG(*centroid(hh))) + 0.05, (0.58, 0.54, 0.50)))
        # windows on the sides that face the Campo, plain rows elsewhere
        for e in ring_edges(P, 3.0):
            mid = e.xz(e.L / 2, 0)
            facing = ring_dist(mid, outer) < 3.5
            if not facing and in_poly(*e.xz(e.L / 2, 1.0), P):
                e.n = -e.n
            if facing:
                parts.append(e.box(-0.05, e.L + 0.05, gf - 0.5, gf + 0.3, -0.2, 0.06, (0.5, 0.47, 0.44)))
                parts += edge_windows(e, gf, eave, r.uniform(3.4, 4.0), 1.0, 1.8, r.uniform(3.4, 3.8), 4.6,
                                      seed=int(e.L * 31) + 3, d=0.05)
                for s in np.arange(1.6, e.L - 1.0, 4.8):                  # shops and doors under the arches
                    parts.append(e.quad(s, 2.4, gf, gf + 3.2, 0.05, (0.18, 0.15, 0.13)))
            else:
                g = max(float(TG(*mid)), bottom + FOUND)
                parts += edge_windows(e, max(g, gf), eave, 4.2, 0.9, 1.6, 3.6, 3.8, skip=0.2, seed=int(e.L * 17) + 5)
        if name == "Palazzo Sansedoni":
            parts.append(cap(P, eave - 0.1, BRICK_D, holes=holes))
            parts += crown(P, eave - 0.9, shade(BRICK, 0.02, r), arch_h=0.7, out=0.35, par=0.6, mh=1.4, mw=0.9, gap=0.8)
            parts += roofs(offset(P, -0.8), holes, eave - 0.3, tile_colour(r), pitch=15, max_d=3.5)
        else:
            parts.append(walls(offset(P, 0.35), eave - 0.45, eave, shade(wall_c, 0.03, r)))   # eaves cornice
            parts += roofs(P, holes, eave, tile_colour(r), pitch=r.uniform(15, 20), max_d=4.5)
    return parts


def build():
    out = {}
    pal, fronts = palazzo()
    out["palazzo"] = merge(pal)
    out["torre"] = merge(tower())
    out["cappella"] = merge(chapel())
    cp, shell = campo()
    out["campo"] = merge(cp)
    out["fonte_gaia"] = merge(fonte_gaia())
    out["palazzi"] = merge(ring_houses())
    return out


def main():
    out = ROOT / "models" / QID
    out.mkdir(parents=True, exist_ok=True)
    parts = build()
    m = merge(list(parts.values()))
    tris, size = write_glb(out / "model.glb", [(k, v) for k, v in parts.items()], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, "
          f"y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}")
    print(f"ground_at [{GROUND_AT[0]:.1f}, {GROUND_AT[1]:.1f}] (terrain {G0:.1f} m); Campo rim up to {float(L(*tf(-40, 110))):.1f} m")
    for k, v in parts.items():
        print(f"  {k}: {v.tris:,}")


if __name__ == "__main__":
    main()
