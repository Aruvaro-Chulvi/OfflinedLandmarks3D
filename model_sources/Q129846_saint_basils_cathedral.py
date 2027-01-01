"""
Saint Basil's Cathedral, Moscow (Q129846) — the Cathedral of the Intercession on the Moat, with the stretch of
the Kremlin wall across Red Square (Spasskaya, Tsarskaya and Nabatnaya towers), built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Barma and Postnik Yakovlev (1555–1561, for Ivan IV), the chapel of St Basil added 1588, the bell
tower 1680s, the covered stairs and porches of the 17th century. The Spasskaya Tower by Pietro Antonio Solari
(1491, died 1493), its tiered top with the tent by Bazhen Ogurtsov and Christopher Galloway (1624–25); the Nabatnaya
(1495) and Tsarskaya (1680) towers; the ruby star of 1937 is a plain geometric shape. Public domain.

What is modelled:
- The cathedral: nine churches on one base. The central church of the Intercession (octagon, three tiers of keel
  kokoshniks, octagonal drum, the tent (shatyor) with its white lozenges and ribs, the lantern, the small gilded
  onion and the cross); the four large octagonal axial churches (west: Entry into Jerusalem, the tallest; north,
  east, south) and the four small churches on the diagonals, each with its drum, cornices, kokoshniks and its
  own onion dome painted with its own pattern (spirals, chevrons, faceted «pineapple» knobs, scales, stripes);
  the chapel of St Basil (1588) with its green-and-gold dome; the bell tower (octagon, open belfry, green tiled
  tent with coloured ribs and dormers, onion, cross); the podklet and galleries in red brick with white stone
  bands and arched windows, the metal gallery roof, the apses on the east, the two covered stairs on the west
  façade with their tent-roofed porches.
- The Kremlin wall along Red Square from the Spasskaya to the Nabatnaya tower, 12 m high with swallowtail
  merlons; the Spasskaya tower (body, the forward gate «strelnitsa» with the gate arch, the white-stone tiers, the
  clock on four faces, the open octagon, the green tent and the ruby star, 71 m); the little Tsarskaya tower on
  the wall; the Nabatnaya tower.
- Round it: the granite terrace with its railing, lawns and trees, the monument to Minin and Pozharsky (1818, very
  simplified), Lobnoye Mesto, the paving of this end of Red Square, its lamp posts and the spruces under the wall.
- Not modelled: the Kremlin interior, Lenin's Mausoleum, GUM and the terrain.

Measurements (see meta.json for the sources):
- Plan and heights of the cathedral: OpenStreetMap relation 3030568 (wikidata Q129846) and its ~510 building:part
  pieces (a detailed 3D mapping of the cathedral: every drum, cornice, dome slice, cross and kokoshnik with
  min_height/height). The pieces were grouped by tower and turned into lathes and prisms: central church
  octagon 12.5–29.7 m, kokoshnik tiers 29.7–35.2, drum to 39.4, cornice 40.7, tent 40.7–52.6, lantern to 56.2,
  onion 56.5–59.5, cross to 66.7 m (OSM height 67; ru.wikipedia: 47.5 m to the top of the tent from the floor of
  the church, 65 m from the ground); west church onion 29–39.5 m (Ø 9.2 m), cross to 46 m; the other axial
  churches onion 27–36.5 (Ø 9.6 m), cross to 43 m; diagonal churches onion 21–26 (Ø 6.2 m), cross to 31.5 m;
  chapel of St Basil dome 14.8–19.3, cross 25.5 m; bell tower belfry 13.6–20.5, tent to 30.2, cross 34.9 m;
  galleries to 11.0, cornice 11.8, roof 12.3 m. Widths of drums and octagons from the same pieces (±0.3 m).
- The colours and patterns of the individual domes follow photographs (Wikimedia Commons) in a stylised way;
  the domes: west red and green pyramids, north blue and white ribs, south red and white
  zigzags, east a green and white turban; gold pyramids on the two small western ones.
- Kremlin: OpenStreetMap relations 1360656 (Spasskaya, height 71), 1360663 (Tsarskaya, 16), 1360661 (Nabatnaya,
  38) and the wall pieces 2470039 and 2470034 (height 12, 4 m thick). The tiers of the Spasskaya tower are
  estimated from photographs scaled to the 71 m total (±10 %): body 0–26 m, white-stone parapet to 27.5, clock
  tier 27–41.5 with the four dials (Ø 6.12 m, en.wikipedia «Kremlin Clock»), octagon 41.5–48.5, open octagon
  48.5–52.5, tent 52.5–66.8, star 67–71 (span 3.75 m). Tsarskaya and Nabatnaya tiers estimated the same way.
- Ground: Red Square is nearly level here; the terrain data (SRTM/ASTER, ±5 m in a city) cannot tell the small
  slope, so y = 0 is the square, the walls go down to y = −5 everywhere and the ground is kept as it is.

Axes (docs/MODEL_SPEC.md): +Y up, +Z points to 338° — up Red Square towards the Historical Museum, the side from
which the cathedral is usually seen; the Kremlin wall runs along Z, about 100 m away on +X (to 248°). Origin on
the ground at the centroid of the cathedral's outline (OSM relation 3030568).

    python model_sources/Q129846_saint_basils_cathedral.py   -> models/Q129846/model.glb (--footprint prints it)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import ottokit as O  # noqa: E402
import townkit as K  # noqa: E402
from archkit import add, at, bx, limb, op, save  # noqa: E402
from meshkit import Mesh, offset  # noqa: E402
from ottoground import ccw  # noqa: E402

QID = "Q129846"
GALLERY = [(14.6, 3.4), (19.0, 3.1), (21.6, -0.2), (21.3, -4.3), (18.2, -7.0), (13.6, -6.6), (13.0, -12.8), (5.0, -12.0), (4.7, -16.4), (1.9, -18.9), (-1.9, -18.6), (-4.3, -15.7), (-3.9, -11.2), (-11.9, -10.5), (-11.2, -3.3), (-14.9, -3.0), (-17.2, -0.4), (-16.9, 3.1), (-14.1, 5.3), (-10.4, 4.9), (-9.7, 12.2), (-1.9, 11.5), (-1.5, 15.3), (1.1, 17.6), (4.6, 17.3), (6.9, 14.7), (6.6, 10.7), (15.2, 9.9)]   # way/227681487
GALLERY_ROOF = [(-4.6, -15.8), (-4.3, -11.5), (-12.3, -10.8), (-11.6, -3.7), (-15.1, -3.4), (-17.5, -0.6), (-17.2, 3.2), (-14.2, 5.7), (-10.7, 5.3), (-10.0, 12.6), (-2.2, 11.9), (-1.9, 15.5), (1.0, 18.0), (4.8, 17.7), (7.3, 14.8), (7.0, 11.0), (15.6, 10.2), (15.0, 3.8), (19.2, 3.4), (22.0, -0.1), (21.7, -4.5), (18.3, -7.3), (13.9, -7.0), (13.4, -13.2), (12.8, -13.3), (5.3, -12.4), (5.0, -16.6), (2.0, -19.2), (-2.0, -18.9)]   # relation/3062911
ROOF_NE = [(-1.5, 10.8), (-1.0, 15.9), (-14.2, 17.1), (-14.7, 12.0)]   # relation/3030586
BELL_BASE = [(-18.5, -8.9), (-20.2, -9.2), (-20.1, -9.4), (-25.4, -10.0), (-25.4, -9.8), (-26.9, -10.0), (-26.7, -11.6), (-26.4, -11.6), (-25.8, -16.9), (-26.0, -16.9), (-25.9, -18.0), (-17.5, -17.0)]   # relation/3030576
BELL_ROOF = [(-18.3, -8.7), (-27.1, -9.8), (-26.1, -18.3), (-17.2, -17.2)]   # relation/3062904
APSE_A = [(-17.3, 5.4), (-20.2, 5.8), (-20.9, 6.6), (-21.6, 8.3), (-21.6, 9.8), (-21.3, 11.4), (-20.4, 12.6), (-19.4, 13.2), (-19.7, 13.9), (-19.9, 14.6), (-20.0, 15.7), (-19.7, 16.8), (-19.1, 17.6), (-18.3, 18.2), (-14.0, 17.7), (-14.4, 12.9), (-16.5, 13.1)]   # relation/3030591
APSE_B = [(-12.3, -2.9), (-14.8, -2.6), (-15.4, -1.9), (-16.7, -1.9), (-18.3, -2.4), (-19.3, -3.2), (-19.8, -4.5), (-19.6, -5.8), (-18.7, -7.0), (-17.5, -7.7), (-15.9, -7.9), (-12.8, -8.1)]   # relation/3030583
BASIL_BODY = [(-16.5, 2.9), (-17.3, 5.4), (-16.5, 13.1), (-14.4, 12.9), (-14.5, 12.3), (-10.6, 11.9), (-11.1, 4.6), (-13.9, 4.9)]   # relation/3030595
APSE_C = [(-6.3, 16.2), (-5.8, 21.5), (-13.6, 22.2), (-14.1, 16.9)]   # relation/3030584
APSE_D = [(-17.5, -16.4), (-18.4, -9.1), (-15.8, -8.8), (-14.9, -16.1)]   # relation/3030574
APSE_E = [(-13.5, -16.2), (-13.2, -12.7), (-7.5, -13.3), (-7.8, -16.1)]   # relation/3030575
DIAG_SE = [(-10.8, -3.0), (-12.3, -2.9), (-13.2, -12.7), (-7.5, -13.3), (-7.8, -16.1), (-5.8, -16.4), (-3.9, -15.6), (-3.5, -10.9), (-11.5, -10.1)]   # relation/3030605
DIAG_NE = [(-0.7, 15.7), (-14.1, 16.9), (-14.5, 12.3), (-10.6, 11.9), (-11.1, 4.6), (-10.1, 4.5), (-9.4, 11.8), (-1.5, 11.1), (-1.1, 15.2)]   # relation/3030571
DIAG_SW = [(5.0, -16.6), (7.0, -17.1), (11.8, -17.7), (12.7, -12.4), (4.7, -11.6), (4.3, -16.3)]   # relation/3030592
DIAG_NW = [(9.6, 15.3), (15.1, 14.8), (14.8, 9.5), (6.2, 10.3), (6.5, 14.6)]   # relation/3030593
AX_E = [(-10.8, -3.0), (-14.8, -2.6), (-16.8, -0.3), (-16.5, 2.9), (-13.9, 4.9), (-10.1, 4.5)]   # relation/3030599
AX_S = [(-3.5, -10.9), (4.7, -11.6), (4.3, -16.3), (1.8, -18.5), (-1.7, -18.2), (-3.9, -15.6)]   # relation/3030589
AX_N = [(-1.5, 11.1), (-1.1, 15.2), (-0.7, 15.7), (1.3, 17.2), (4.5, 17.0), (6.5, 14.6), (6.2, 10.3)]   # relation/3030596
AX_W = [(14.2, 3.1), (18.8, 2.8), (21.3, -0.3), (21.0, -4.1), (18.1, -6.6), (13.3, -6.2)]   # relation/3030590
STAIR_S = [(17.4, -12.8), (12.7, -12.4), (13.3, -6.2), (18.1, -6.6)]   # relation/3030594
STAIR_N = [(14.2, 3.1), (18.8, 2.8), (19.6, 4.2), (20.1, 9.1), (14.8, 9.5)]   # relation/3030597
STAIRTOP_S = [(11.8, -17.7), (16.8, -18.2), (17.4, -12.8), (12.7, -12.4)]   # relation/3030585
STAIRTOP_N = [(20.1, 9.1), (20.6, 14.3), (15.1, 14.8), (14.8, 9.5)]   # relation/3030587
STAIRMID_N = [(21.1, 18.2), (15.4, 18.8), (15.1, 14.8), (20.6, 14.3)]   # relation/3030598
STAIRFOOT_S = [(16.4, -21.2), (16.8, -18.2), (11.8, -17.7), (11.5, -20.6)]   # relation/3030602
PORCH_S = [(15.9, -26.2), (11.0, -25.6), (11.5, -20.6), (16.4, -21.2)]   # relation/3030569
PORCH_N = [(21.1, 18.2), (15.4, 18.8), (16.0, 24.6), (21.7, 24.0)]   # relation/3030570
OUTLINE = [(11.6, -20.1), (11.8, -17.7), (7.0, -17.1), (5.0, -16.6), (2.0, -19.2), (-2.0, -18.9), (-4.6, -15.8), (-5.8, -16.4), (-7.8, -16.1), (-13.5, -16.2), (-14.9, -16.1), (-17.3, -16.4), (-17.2, -17.2), (-26.1, -18.3), (-27.1, -9.8), (-19.2, -8.8), (-18.7, -7.0), (-19.6, -5.8), (-19.8, -4.5), (-19.3, -3.2), (-18.3, -2.4), (-16.7, -1.9), (-16.4, -1.9), (-17.5, -0.6), (-17.2, 3.2), (-16.8, 3.6), (-17.3, 5.4), (-20.2, 5.8), (-20.9, 6.6), (-21.6, 8.3), (-21.6, 9.8), (-21.3, 11.4), (-20.4, 12.6), (-19.4, 13.2), (-19.7, 13.9), (-19.9, 14.6), (-20.0, 15.7), (-19.7, 16.8), (-19.1, 17.6), (-18.3, 18.2), (-14.0, 17.7), (-13.6, 22.2), (-5.8, 21.5), (-6.3, 16.4), (-1.4, 15.9), (1.0, 18.0), (4.8, 17.7), (7.3, 14.8), (9.6, 15.3), (15.1, 14.8), (15.4, 18.3), (14.7, 18.3), (14.9, 20.2), (15.3, 20.2), (15.6, 23.2), (15.2, 23.3), (15.4, 25.2), (17.4, 25.0), (17.4, 24.8), (20.3, 24.5), (20.3, 24.8), (22.4, 24.6), (22.2, 22.6), (21.9, 22.7), (21.6, 19.6), (21.9, 19.6), (21.7, 17.7), (21.0, 17.7), (19.6, 4.2), (19.2, 3.4), (22.0, -0.1), (21.7, -4.5), (18.3, -7.3), (18.0, -7.3), (16.5, -20.6), (17.1, -20.7), (16.9, -22.5), (16.6, -22.5), (16.3, -24.8), (16.7, -24.8), (16.5, -26.8), (14.4, -26.6), (14.4, -26.3), (12.4, -26.1), (12.4, -26.2), (10.3, -26.0), (10.5, -24.1), (10.8, -24.1), (11.1, -22.0), (10.8, -21.9), (11.0, -20.1)]   # relation/3030568
R1360656 = [(102.3, 31.8), (102.2, 31.5), (103.8, 30.7), (104.7, 32.4), (104.3, 32.6), (105.3, 34.6), (104.9, 34.8), (109.2, 43.7), (109.6, 43.5), (110.5, 45.3), (110.8, 45.1), (111.7, 46.9), (110.0, 47.7), (109.8, 47.3), (98.1, 52.9), (98.3, 53.3), (96.6, 54.1), (95.8, 52.3), (96.2, 52.2), (95.7, 51.0), (94.5, 51.6), (94.3, 51.2), (88.7, 53.8), (88.9, 54.2), (87.2, 55.0), (86.4, 53.3), (86.7, 53.1), (83.6, 46.6), (83.2, 46.7), (82.4, 45.0), (84.1, 44.2), (84.3, 44.6), (89.7, 42.0), (89.5, 41.6), (90.9, 41.0), (90.1, 39.3), (89.7, 39.4), (88.9, 37.7), (90.6, 36.9), (90.8, 37.2)]
R1360663 = [(98.2, 7.6), (102.2, 7.7), (102.1, 12.5), (98.1, 12.4)]
R1360661 = [(105.0, -35.7), (105.7, -45.5), (95.9, -46.3), (95.2, -36.5)]
R2470039 = [(98.1, 12.4), (98.3, 33.7), (102.0, 31.9), (101.9, 25.4), (102.1, 12.5)]
R2470034 = [(98.2, 7.6), (102.2, 7.7), (102.2, -36.4), (98.2, -36.7)]

C0 = (1.8, -0.2)                   # central church
AX = math.atan2(-1.6, 14.7)        # cathedral axis (centre -> west church), in the (x, z) plane
WEST, EAST, NORTH, SOUTH = (16.5, -1.8), (-12.6, 1.0), (2.6, 13.2), (0.4, -14.2)
DIAG = {"NE": (-6.1, 7.9), "SE": (-7.6, -6.9), "NW": (10.9, 6.4), "SW": (9.5, -8.4)}
BASIL = (-13.9, 8.7)
BELL = (-22.1, -13.5)


C3 = O.C3
BRICK, BRICK_D, BRICK_L = C3(0.625, 0.265, 0.18), C3(0.43, 0.16, 0.115), C3(0.68, 0.30, 0.20)
WHITE, CREAM, STONE = C3(0.87, 0.85, 0.79), C3(0.80, 0.75, 0.65), C3(0.66, 0.63, 0.56)
GREEN, GREEN_D, GREEN_L = C3(0.145, 0.36, 0.235), C3(0.085, 0.235, 0.165), C3(0.36, 0.49, 0.34)
ROOF, DARK, GOLD = C3(0.235, 0.42, 0.335), C3(0.085, 0.085, 0.09), O.GOLD
RED, BLUE, PALE, YELLOW, TEAL = C3(0.56, 0.125, 0.115), C3(0.105, 0.30, 0.60), C3(0.86, 0.87, 0.85), C3(0.76, 0.585, 0.17), C3(0.10, 0.30, 0.33)
KB, KB_D, TENT, RUBY = C3(0.55, 0.225, 0.155), C3(0.44, 0.175, 0.125), C3(0.105, 0.285, 0.20), C3(0.62, 0.03, 0.06)
SETT, GRASS = C3(0.34, 0.335, 0.33), C3(0.235, 0.36, 0.135)
AXW = 90 - math.degrees(AX)               # the way the west front looks, as an angle of at()
FACE = [AXW + 45 * k for k in range(8)]
RC8 = 1 / math.cos(math.pi / 8)
BASE = -5.0


# ── Pieces ───────────────────────────────────────────────────────────────────
def octo(c, r, y0, y1, col, mat="ladrillo", caps="", rot=0.0, r1=None, n=8):
    """A prism of n faces about c, one of them looking west (r = centre to corner for eight faces)."""
    with at(AXW + rot, c[0], c[1]):
        A.prism(mat, r / RC8, (r if r1 is None else r1) / RC8, y0, y1, col, n, caps=caps)


def face(c, a, r):
    return at(a, c[0] + r * math.sin(math.radians(a)), c[1] + r * math.cos(math.radians(a)))


def slit(y0, y1, w, k=0.14):
    """A narrow arched window in its white frame."""
    o = op(0, w, y0, y1, w / 2)
    A.flat("plaster", A.shape(o, k, 2, k), WHITE, 0.07); A.flat("glass", A.shape(o, 0, 2), DARK, 0.11)


def keel(w, h, n=5):
    """Half the outline of a kokoshnik, from its foot to the point, then back: round shoulders and a small keel."""
    R = [(w / 2, 0), (w / 2, h * 0.36)]
    for i in range(1, n):
        t = i / n * math.pi / 2
        R.append((w / 2 * math.cos(t) ** 1.0, h * 0.36 + h * 0.5 * math.sin(t)))
    return R + [(0, h)] + [(-a, b) for a, b in R[::-1]]


def kokoshnik(w, h, y, d=0.0, t=1.0, inner=None, cap=None, n=4, ring2=True, point=True):
    """A gable of the Russian churches: a brick field, a white moulded arch and its green metal back, t deep."""
    P = keel(w, h, n) if point else [(w / 2, 0)] + [(w / 2 * math.cos(a), h * math.sin(a)) for a in np.linspace(0, math.pi, 2 * n + 1)][1:-1] + [(-w / 2, 0)]
    P = [(a, y + b) for a, b in P]
    k = lambda f, g: [(a * f, y + (b - y) * g) for a, b in P]                                            # noqa: E731
    A.flat("ladrillo", k(0.84, 0.86), BRICK if inner is None else inner, d); A.strip("plaster", k(0.84, 0.86), P, WHITE, d + 0.1)
    if ring2:
        A.strip("plaster", k(0.48, 0.52), k(0.62, 0.66), WHITE, d + 0.06); A.flat("plaster", k(0.3, 0.34), GREEN_L if inner is None else CREAM, d + 0.05)
    for (a, b), (c, e) in zip(P, P[1:]):
        add("lead", [(a, b, d + 0.13), (c, e, d + 0.13), (c * 0.96, e - 0.05, d - t), (a * 0.96, b - 0.05, d - t)], ROOF if cap is None else cap, (b - e if False else (a + c) / 2, 0.3 + abs(a - c), 0))


def koks(c, r, n, y, w, h, rot, t=1.0, **k):
    for i in range(n):
        with face(c, AXW + rot + 360 / n * i, r):
            kokoshnik(w, h, y, 0, t, **k)


def cross(x, y, z, h):
    """An Orthodox cross with its slanted foot bar, gilded, standing on a ball."""
    t = max(0.06, h * 0.03)
    with at(AXW, x, z, y):
        A.ball("gilt", 0, 0, 0, 0.1 * h, GOLD, 8)
        for a, b, p, q in ((-t, t, 0, h), (-0.25 * h, 0.25 * h, 0.66 * h, 0.66 * h + 2 * t), (-0.13 * h, 0.13 * h, 0.82 * h, 0.82 * h + 2 * t)):
            bx("gilt", a, b, p, q, -t, t, GOLD, "xXzZYy" if b > t else "xXzZY")
        for s in (0, 180):
            with at(s):
                k = 1 if s == 0 else -1
                A.bar("gilt", (-0.16 * h * k, 0.40 * h), (0.16 * h * k, 0.30 * h), 2 * t, GOLD, t)


def lace(c, r, y, h=0.55, n=8, m=6):
    """The gilded valance cut in points under a dome."""
    for i in range(n):
        R = r / RC8 if n == 8 else r
        g = 2 * R * math.tan(math.pi / n)
        with face(c, AXW + 360 / n * i, R):
            A.rect("gilt", -g / 2, g / 2, y, y + 0.16, GOLD, 0.0)
            for j in range(m):
                u = -g / 2 + g * (j + 0.5) / m
                add("gilt", [(u - g / m / 2, y, 0), (u, y - h, 0), (u + g / m / 2, y, 0)], GOLD * 0.95, (0, 0, 1))


# ── The painted domes ────────────────────────────────────────────────────────
def onion(R, h, neck, bulge):
    """Radius of the onion at s in [0, 1], from the neck to the tip."""
    def r(s):
        s = np.asarray(s, float)
        lo = neck + (R - neck) * np.sin(np.clip(s / bulge, 0, 1) * np.pi / 2)
        u = np.clip((s - bulge) / (1 - bulge), 0, 1)
        return np.where(s <= bulge, lo, R * (0.055 + 0.945 * np.clip(1 - (3 * u * u - 2 * u ** 3), 0, 1) ** 0.92))
    return r


def patch(c, y, h, T, S, Rr, col, mat="hierro"):
    """A strip of dome from a grid of angles (degrees, as in at()), heights S and radii."""
    a = np.radians(T)
    V = np.stack([c[0] + Rr * np.sin(a), y + S * h, c[1] + Rr * np.cos(a)], -1).reshape(-1, 3)
    ni, nj = T.shape
    F = []
    for i in range(ni - 1):
        for j in range(nj - 1):
            p = i * nj + j
            F += [(p, p + 1, p + nj + 1), (p, p + nj + 1, p + nj)]
    F = np.array(F)
    A.mesh(mat, Mesh(V, F, col))


def gores(c, y, R, h, neck, bulge, cols, n, twist=0.0, depth=0.05, rows=20, m=4, wide=None):
    """Swelling ribs, each one a piece of its own, straight or twisted like a turban."""
    f = onion(R, h, neck, bulge)
    S = np.concatenate([np.linspace(0, bulge, 6)[:-1], np.linspace(bulge, 1, rows - 5)])
    wide = wide or [1] * len(cols)
    per = 360 / n
    for i in range(n):
        a0 = 0.0
        for col, w in zip(cols, wide):
            g = per * w / sum(wide)
            q = np.linspace(0, 1, m + 1)
            T = AXW + per * i + a0 + g * q[None, :] + twist * S[:, None]
            Rr = f(S)[:, None] * (1 + depth * np.sin(np.pi * q)[None, :] * np.sin(np.pi * np.clip(S * 1.15 + 0.1, 0, 1))[:, None])
            patch(c, y, h, T, np.repeat(S[:, None], m + 1, 1), Rr, col)
            a0 += g


def zigzag(c, y, R, h, neck, bulge, cols, n, k, amp=0.5, depth=0.03, rows=2):
    """Zigzag bands round the dome, one standing a little proud of the next."""
    f = onion(R, h, neck, bulge)
    q = 2
    J = np.arange(2 * n * q + 1)
    T = AXW + 360 * J / (2 * n * q)
    z = np.abs(np.mod(J / (2 * q), 1.0) - 0.5) * 2
    for b in range(int(math.ceil(k + amp)) + 1):
        B = np.linspace(b, b + 1, 2 * rows + 1)
        S = np.clip((B[:, None] - z[None, :] * amp) / k, 0, 1)
        if S.max() <= 0 or S.min() >= 1:
            continue
        p = (1 + (depth if b % 2 == 0 else 0) * np.sin(np.pi * (B - b)) ** 0.5)[:, None]
        patch(c, y, h, np.repeat(T[None, :], len(B), 0), S, f(S) * p, cols[b % len(cols)])


def pyramids(c, y, R, h, neck, bulge, n, k, colour, base, size=1.0, up=0.11, skin=16):
    """A dome studded with four-sided pyramids set like the scales of a pine cone; colour(i, j) -> the four faces."""
    f = onion(R, h, neck, bulge)
    S = np.linspace(0, 1, skin)
    T = AXW + np.linspace(0, 360, 2 * n + 1)
    patch(c, y, h, np.repeat(T[None, :], skin, 0), np.repeat(S[:, None], 2 * n + 1, 1), np.repeat(f(S)[:, None], 2 * n + 1, 1) * (0.985 if size < 1 else 0.96), base)
    ds = 1 / k
    P = lambda a, s, e=0.0: (c[0] + (float(f(s)) + e) * math.sin(math.radians(a)), y + s * h, c[1] + (float(f(s)) + e) * math.cos(math.radians(a)))  # noqa: E731
    for j in range(1, int(k * 0.86)):
        s = j * ds
        r = float(f(s))
        for i in range(n):
            a, g = AXW + 360 / n * (i + 0.5 * (j % 2)), 180 / n * size
            d = ds * size
            top, bot, le, ri = P(a, min(s + d, 1)), P(a, max(s - d, 0)), P(a - g, s), P(a + g, s)
            tip = np.array(P(a, s - 0.1 * d, up * r ** 0.8 * 2.2 / 2))
            cs = colour(i, j)
            N = np.array((math.sin(math.radians(a)), 0, math.cos(math.radians(a))))
            for (p, q), col in zip(((bot, ri), (ri, top), (top, le), (le, bot)), cs):
                add("hierro", [p, q, tuple(tip)], col, tuple(N))


def finial(c, y, top, r, col=None):
    """The gilded cone on the tip of a dome, its ball and the cross."""
    A.lat("gilt" if col is None else "hierro", [(r, 0), (r * 0.62, 0.7), (r * 0.3, 1.6), (r * 0.24, 2.2)], GOLD if col is None else col, 8, c[0], c[1], y - 0.35)
    cross(c[0], y + 2.1 + 0.0, c[1], top - y - 2.1)


# ── The nine churches ────────────────────────────────────────────────────────
def stripes(c, r, ys, h=0.22, out=0.12, n=8, col=None):
    for y in ys:
        octo(c, r + out, y, y + h, WHITE if col is None else col, "plaster", "tb" if out > 0.1 else "", n=n)


def pillar_church(c, dome, y_top=18.0, y_drum=26.4, tall=False):
    """North and south: an eight-sided pillar with long white gables, a crown of round ones and a slender drum."""
    r, d = 4.15, 3.35
    octo(c, r, 11.0, y_top, BRICK); ap = r / RC8; g = 2 * ap * math.tan(math.pi / 8)
    octo(c, r + 0.2, 11.9, 12.5, WHITE, "plaster", "t")
    for a in FACE:
        with face(c, a, ap):
            for s in (-1, 1):                                   # the tall triangle of every face
                A.bar("plaster", (s * g * 0.40, 12.6), (s * 0.05, y_top - 0.95), 0.2, WHITE, 0.12); A.bar("plaster", (s * g * 0.24, 12.6), (s * 0.03, y_top - 2.6), 0.13, WHITE, 0.1)
                A.rect("plaster", *sorted((s * g * 0.42, s * g * 0.5)), 12.5, y_top, WHITE, 0.1)
            slit(13.1, 14.9, 0.42, 0.1)
    stripes(c, r, (y_top - 0.75, y_top - 0.3)); octo(c, r + 0.12, y_top, y_top + 0.5, BRICK_L, r1=r + 0.5); octo(c, r + 0.55, y_top + 0.5, y_top + 0.85, WHITE, "plaster", "tb")
    octo(c, r + 0.6, y_top + 0.85, y_top + 1.15, ROOF, "lead", r1=d)
    koks(c, (r - 0.2) / RC8, 8, y_top + 1.0, 2.9, 2.5, 0, 1.2, point=False); koks(c, (d + 0.25) / RC8, 8, y_top + 2.3, 2.3, 2.3, 22.5, 0.8, ring2=False)
    octo(c, d, y_top + 1.0, y_drum, BRICK); ap = d / RC8; g = 2 * ap * math.tan(math.pi / 8)
    for a in FACE:
        with face(c, a, ap):
            slit(y_top + 4.2, y_drum - 1.5, 0.4); A.rect("plaster", -g / 2, -g / 2 + 0.22, y_top + 3, y_drum, WHITE, 0.08); A.rect("plaster", g / 2 - 0.22, g / 2, y_top + 3, y_drum, WHITE, 0.08)
            for i in range(3):
                u = -g / 2 + g * (i + 0.5) / 3
                add("plaster", [(u - g / 6, y_drum - 1.0, 0.1), (u + g / 6, y_drum - 1.0, 0.1), (u, y_drum - 0.55, 0.1)], WHITE, (0, 0, 1))
    stripes(c, d, (y_top + 3.9, y_drum - 1.2), 0.18); octo(c, d + 0.1, y_drum - 0.5, y_drum + 0.25, BRICK_L, r1=d + 0.5); octo(c, d + 0.55, y_drum + 0.25, y_drum + 0.6, GREEN_D, "lead", "tb")
    lace(c, d + 0.6, y_drum + 0.25, 0.45)
    dome(c, y_drum + 0.6)


def tower_church(c, dome, y_top, y_drum):
    """West and east: a broad octagon with panelled faces and a flaring cornice, round gables and a round drum."""
    r, d = 4.2, 3.1
    octo(c, r, 11.0, y_top, BRICK); ap = r / RC8; g = 2 * ap * math.tan(math.pi / 8)
    octo(c, r + 0.2, 11.9, 12.5, WHITE, "plaster", "t")
    for a in FACE:
        with face(c, a, ap):
            for s in (-1, 1):
                A.rect("plaster", *sorted((s * g * 0.41, s * g * 0.5)), 12.5, y_top - 1.9, WHITE, 0.12)
                A.band("plaster", op(s * g * 0.2, 0.62, 13.3, y_top - 2.5, 0.31), 0.13, WHITE, 0.1, n=2)
            slit(13.6, 15.4, 0.3, 0.1)
            for i in range(4):                                  # the corbel table
                u = -g / 2 + g * (i + 0.5) / 4
                A.flat("ladrillo", [(u - 0.3, y_top - 1.2), (u - 0.12, y_top - 1.65), (u + 0.12, y_top - 1.65), (u + 0.3, y_top - 1.2)], BRICK_D, 0.16)
    stripes(c, r, (y_top - 1.95, y_top - 1.1)); octo(c, r + 0.1, y_top - 0.9, y_top, BRICK_L, r1=r + 0.55); octo(c, r + 0.6, y_top, y_top + 0.35, WHITE, "plaster", "tb")
    octo(c, r + 0.65, y_top + 0.35, y_top + 0.75, ROOF, "lead", r1=d + 0.9)
    koks(c, (d + 0.95) / RC8, 8, y_top + 0.55, 2.75, 2.35, 0, 1.5, point=False)
    for a in FACE:                                              # the white wheels between the gables
        with face(c, a + 22.5, d + 0.18):
            A.ring("plaster", 0, y_top + 2.9, 0.42, 0.72, WHITE, 0.1, 10); A.disc("ladrillo", 0, y_top + 2.9, 0.42, BRICK_D, 0.08, 10)
    octo(c, d * RC8, y_top + 0.5, y_drum, BRICK, n=16)
    for i in range(16):
        with face(c, AXW + 22.5 * i, d):
            if i % 2 == 0:
                slit(y_top + 4.1, y_drum - 1.3, 0.34)
            else:
                A.band("plaster", op(0, 0.6, y_top + 3.9, y_drum - 1.2, 0.3), 0.1, WHITE, 0.07, n=2)
    for y in (y_top + 3.6, y_drum - 0.9):
        octo(c, (d + 0.13) * RC8, y, y + 0.2, WHITE, "plaster", "tb", n=16)
    octo(c, (d + 0.03) * RC8, y_drum - 0.55, y_drum + 0.2, BRICK_L, n=16, r1=(d + 0.38) * RC8); octo(c, (d + 0.42) * RC8, y_drum + 0.2, y_drum + 0.55, GREEN_D, "lead", "tb", n=16)
    lace(c, d + 0.44, y_drum + 0.22, 0.4, 16, 3)
    dome(c, y_drum + 0.55)


def small_church(c, dome):
    """The four between them: three tiers of wide gables under green metal, and a round drum."""
    d = 2.3
    for i, (r, y, w, h) in enumerate(((3.25, 11.0, 2.75, 2.5), (2.95, 12.9, 2.5, 2.2), (2.6, 14.6, 2.2, 1.9))):
        octo(c, (r - 0.1) * RC8, y - 0.2, y + h * 0.75, BRICK, caps=""); koks(c, r, 8, y, w, h, 22.5 * (i % 2), 0.9, point=False, ring2=i == 0)
        octo(c, (r + 0.05) * RC8, y + h * 0.72, y + h + 0.1, ROOF, "lead", r1=(r - 0.45) * RC8)
    octo(c, d * RC8, 11.0, 20.6, BRICK, n=16)
    for i in range(16):
        with face(c, AXW + 22.5 * i, d):
            if i % 2 == 0:
                slit(17.3, 19.5, 0.3, 0.11)
            else:
                A.rect("plaster", -0.1, 0.1, 17.0, 20.1, WHITE, 0.07)
    for y in (16.7, 19.9):
        octo(c, (d + 0.12) * RC8, y, y + 0.22, WHITE, "plaster", "tb", n=16)
    octo(c, (d + 0.05) * RC8, 20.2, 20.7, BRICK_L, n=16, r1=(d + 0.3) * RC8); octo(c, (d + 0.34) * RC8, 20.7, 21.0, GREEN_D, "lead", "tb", n=16); lace(c, d + 0.36, 20.72, 0.32, 16, 2)
    dome(c, 21.0)


def d_west(c, y):
    """Entry into Jerusalem: red and green pyramids."""
    pyramids(c, y, 4.35, 10.0, 3.2, 0.28, 16, 15, lambda i, j: ([RED, RED * 1.1, RED * 1.1, RED] if (i + j // 2) % 2 else [GREEN, GREEN * 1.15, GREEN * 1.15, GREEN]), GREEN_D, 1.0); finial(c, y + 10.0, 46.0, 0.42)


def d_east(c, y):
    """Holy Trinity: a green and white turban."""
    gores(c, y, 4.7, 10.0, 3.35, 0.27, [GREEN, PALE * 0.95], 9, 62, 0.075); finial(c, y + 10.0, 43.0, 0.42)


def d_north(c, y):
    """Ss Cyprian and Justina: blue and white ribs."""
    gores(c, y, 4.6, 9.4, 3.5, 0.28, [BLUE, PALE], 11, 0, 0.085); finial(c, y + 9.4, 43.0, 0.42)


def d_south(c, y):
    """St Nicholas Velikoretsky: red and white zigzags."""
    zigzag(c, y, 4.75, 9.6, 3.5, 0.28, [RED, PALE], 13, 15, 0.9); finial(c, y + 9.6, 43.0, 0.42)


def d_gold(c, y):
    """Gregory of Armenia and Varlaam of Khutyn: gold pyramids on green."""
    pyramids(c, y, 3.1, 5.6, 2.35, 0.34, 14, 10, lambda i, j: [GREEN * 1.1, YELLOW, YELLOW * 1.12, GREEN], GREEN, 0.98, 0.14); finial(c, y + 5.6, 31.5, 0.3)


def d_three(c, y):
    """The Three Patriarchs: dark green waves edged in red."""
    gores(c, y, 3.05, 5.6, 2.35, 0.34, [TEAL, RED, GREEN_L], 10, -48, 0.07, 15, 3, [3, 1, 2]); finial(c, y + 5.6, 31.5, 0.3)


def d_svir(c, y):
    """Alexander Svirsky: a small turban in green and white."""
    gores(c, y, 3.0, 5.6, 2.35, 0.34, [GREEN, PALE * C3(0.95, 0.97, 0.86)], 9, 58, 0.08, 15, 3); finial(c, y + 5.6, 31.5, 0.3)


def central_church():
    """The Intercession: an octagon in three steps, tiers of gables, the star, the drum and the brick tent."""
    c = C0
    octo(c, 7.7, 11.0, 16.5, BRICK); octo(c, 7.5, 16.5, 22.0, BRICK); octo(c, 6.9, 22.0, 28.8, BRICK)
    octo(c, 7.9, 16.3, 16.75, WHITE, "plaster", "tb"); octo(c, 7.62, 21.5, 22.0, WHITE, "plaster", "b"); octo(c, 7.7, 22.0, 22.5, ROOF, "lead", r1=6.9)
    for a in FACE:
        ap = 7.5 / RC8; g = 2 * ap * math.tan(math.pi / 8)
        with face(c, a, ap):
            for q in (-1, 0, 1):
                A.band("plaster", op(q * g * 0.31, g * 0.2, 17.2, 20.6, g * 0.1), 0.16, WHITE, 0.1, n=3)
            for s in (-1, 1):
                A.rect("plaster", *sorted((s * g * 0.46, s * g * 0.5)), 16.7, 21.6, WHITE, 0.12)
            slit(17.8, 19.9, 0.5)
        ap = 6.9 / RC8; g = 2 * ap * math.tan(math.pi / 8)
        with face(c, a, ap):
            slit(23.3, 25.6, 0.62, 0.2)
            for s in (-1, 1):
                A.rect("plaster", *sorted((s * g * 0.45, s * g * 0.5)), 22.3, 28.0, WHITE, 0.12); A.ring("plaster", s * g * 0.27, 25.2, 0.38, 0.62, WHITE, 0.1, 10); A.disc("ladrillo", s * g * 0.27, 25.2, 0.38, BRICK_D, 0.08, 10)
                A.bar("plaster", (s * g * 0.42, 26.1), (0, 27.9), 0.2, WHITE, 0.12)
    octo(c, 7.05, 27.9, 28.2, WHITE, "plaster", "tb"); octo(c, 7.0, 28.2, 28.9, BRICK_L, r1=7.35); octo(c, 7.45, 28.9, 29.3, WHITE, "plaster", "tb"); octo(c, 7.5, 29.3, 29.8, ROOF, "lead", r1=6.3)
    for r, n, y, w, h, rot in ((6.35, 16, 29.5, 2.15, 2.0, 0), (5.85, 8, 30.7, 2.7, 2.3, 0), (5.45, 8, 32.1, 2.5, 2.2, 22.5), (5.0, 8, 33.4, 2.2, 2.0, 0)):
        koks(c, r - 0.25, n, y, w, h, rot, 1.0, ring2=n == 8)
        octo(c, r * RC8 * 0.95, y - 0.3, y + h * 0.7, BRICK); octo(c, r * RC8 * 0.96, y + h * 0.7, y + h, ROOF, "lead", r1=(r - 0.5) * RC8 * 0.95)
    octo(c, 4.85, 29.7, 39.2, BRICK); ap = 4.85 / RC8; g = 2 * ap * math.tan(math.pi / 8)
    for a in FACE:
        with face(c, a, ap):
            slit(35.6, 37.9, 0.55, 0.17)
            for s in (-1, 1):
                A.rect("plaster", *sorted((s * g * 0.43, s * g * 0.5)), 34.5, 38.6, WHITE, 0.1); A.ring("plaster", s * g * 0.29, 36.8, 0.18, 0.34, WHITE, 0.08, 8)
    octo(c, 5.05, 38.5, 38.8, WHITE, "plaster", "tb"); octo(c, 4.95, 38.8, 39.5, BRICK_L, r1=5.45); octo(c, 5.6, 39.5, 39.95, WHITE, "plaster", "tb"); octo(c, 5.65, 39.95, 40.4, ROOF, "lead", r1=4.9)
    koks(c, 4.35, 8, 40.1, 2.3, 2.1, 0, 0.8, ring2=False); koks(c, 4.3, 8, 40.1, 1.5, 1.5, 22.5, 0.8, ring2=False)
    tent(c, 40.3, 52.6, 4.55, 1.15, BRICK_L, WHITE, lat=9)
    octo(c, 1.5, 52.5, 52.9, WHITE, "plaster", "tb"); octo(c, 1.05, 52.9, 55.9, BRICK)
    for a in FACE:
        with face(c, a, 1.05 / RC8):
            if int(round((a - AXW) / 45)) % 2 == 0:
                slit(53.5, 55.2, 0.26, 0.08)
            A.rect("plaster", -0.43, -0.34, 52.9, 55.7, WHITE, 0.05)
    octo(c, 1.1, 55.5, 55.9, BRICK_L, r1=1.4); octo(c, 1.5, 55.9, 56.25, WHITE, "plaster", "tb"); lace(c, 1.52, 55.95, 0.3, 8, 3)
    f = onion(1.95, 3.9, 1.1, 0.4)
    A.lat("gilt", [(float(f(s)), 3.9 * s) for s in np.linspace(0, 1, 15)], GOLD, 20, c[0], c[1], 56.25); A.limb("gilt", (c[0], 60.0, c[1]), (c[0], 61.3, c[1]), 0.14, 0.08, GOLD, 6); cross(c[0], 61.2, c[1], 5.5)


def tent(c, y0, y1, r0, r1, col, rib, lat=0, dormers=(), rot=0.0, mat="ladrillo", dots=0, n=8):
    """A tent roof of eight faces: ribs, a lattice of white studs or its dormers, one over the other."""
    h = y1 - y0
    a0, a1 = r0 / RC8, r1 / RC8
    sl = math.degrees(math.atan2(a0 - a1, h))
    Ls = math.hypot(h, a0 - a1)
    for i in range(n):
        ang = math.radians(AXW + rot + 360 / n * i)
        g0, g1 = a0 * math.tan(math.pi / n), a1 * math.tan(math.pi / n)
        N, U = np.array((math.sin(ang), 0, math.cos(ang))), np.array((math.cos(ang), 0, -math.sin(ang)))
        nn = N * math.cos(math.radians(sl)) + np.array((0, math.sin(math.radians(sl)), 0))
        P = lambda u, t, w=0.0: np.array((c[0], y0 + h * t, c[1])) + N * (a0 + (a1 - a0) * t) + U * u + nn * w      # noqa: E731, B023
        G = lambda t: g0 + (g1 - g0) * t                                                                   # noqa: E731, B023
        add(mat, [P(-g0, 0), P(g0, 0), P(g1, 1), P(-g1, 1)], col, tuple(nn))
        k = 0.15 * r0 / 4.5 + 0.05
        for s in (-1, 1):
            add("plaster", [P(s * g0, 0, 0.1), P(s * (g0 - 2 * k), 0, 0.1), P(s * max(g1 - 1.3 * k, 0.02), 1, 0.1), P(s * g1, 1, 0.1)], rib, tuple(nn))
        if dots:                                                # the white studs of the ribs
            for j in range(dots):
                t = (j + 0.5) / dots
                u, e = G(t) - k, k * 0.62
                for s in (-1, 1):
                    add("plaster", [P(s * u - e, t, 0.14), P(s * u, t - e / h, 0.14), P(s * u + e, t, 0.14), P(s * u, t + e / h, 0.14)], WHITE, tuple(nn))
        if lat:                                                 # crossed lines of brick and studs at the knots
            for j in range(lat):
                t0, t1 = j / lat * 0.97, (j + 1) / lat * 0.97
                for s in (-1, 1):
                    u0, u1 = s * (G(t0) - 2 * k) * 0.97, 0.0
                    if j % 2:
                        u0, u1 = 0.0, s * (G(t1) - 2 * k) * 0.97
                    e = 0.07
                    add("plaster", [P(u0, t0 + e / h, 0.05), P(u0, t0 - e / h, 0.05), P(u1, t1 - e / h, 0.05), P(u1, t1 + e / h, 0.05)], WHITE, tuple(nn))
                for u in ((0.0,) if j % 2 == 0 else (-0.55 * (G(t0) - 2 * k), 0.55 * (G(t0) - 2 * k))):
                    e = 0.2
                    add("plaster", [P(u - e, (t0 + t1) / 2, 0.08), P(u, (t0 + t1) / 2 - e / h, 0.08), P(u + e, (t0 + t1) / 2, 0.08), P(u, (t0 + t1) / 2 + e / h, 0.08)], C3(0.80, 0.66, 0.30) if j % 2 else WHITE, tuple(nn))
        for t, w, dh, m in dormers:
            d = a0 + (a1 - a0) * t
            with face(c, AXW + rot + 360 / n * i, d + 0.06):
                for q in range(m):
                    u = (q - (m - 1) / 2) * w * 1.5
                    with at(0, u):
                        y = y0 + h * t
                        A.flat("plaster", [(-w / 2, y), (w / 2, y), (w / 2, y + dh * 0.62), (0, y + dh), (-w / 2, y + dh * 0.62)], WHITE, 0.12); A.flat("glass", A.shape(op(0, w * 0.5, y + 0.06, y + dh * 0.62, w * 0.25), 0, 2), DARK, 0.15)
                        b = dh * (a0 - a1) / h + 0.12
                        for s in (-1, 1):
                            add("plaster", [(s * w / 2, y, 0.12), (s * w / 2, y + dh * 0.62, 0.12), (s * w / 2, y + dh * 0.62, 0.12 - b * 0.8), (s * w / 2, y, 0)], BRICK_L, (s, 0, 0)); add("lead", [(s * w * 0.58, y + dh * 0.58, 0.18), (0, y + dh * 1.04, 0.18), (0, y + dh * 1.04, -b), (s * w * 0.58, y + dh * 0.58, 0.12 - b * 0.8)], GREEN, (s, 1, 0))


def basil_chapel():
    c = BASIL
    octo(c, 2.3, 8.0, 14.2, BRICK)
    for a in FACE:
        with face(c, a, 2.3 / RC8):
            slit(11.0, 12.9, 0.36, 0.12); A.rect("plaster", -0.95, -0.78, 8.6, 13.8, WHITE, 0.07); A.rect("plaster", 0.78, 0.95, 8.6, 13.8, WHITE, 0.07)
    koks(c, 2.2, 8, 8.8, 1.7, 1.5, 0, 0.5, ring2=False, point=False)
    stripes(c, 2.3, (10.5, 13.5), 0.2, 0.11); octo(c, 2.35, 13.9, 14.5, BRICK_L, r1=2.6); octo(c, 2.68, 14.5, 14.85, GREEN_D, "lead", "tb"); lace(c, 2.7, 14.52, 0.3, 8, 4)
    gores(c, 14.85, 2.8, 4.9, 2.25, 0.3, [GREEN, C3(0.72, 0.72, 0.48)], 12, 0, 0.09, 13, 2, [2, 1]); finial(c, 19.75, 25.5, 0.24)


def bell_tower():
    """The bell tower of the 1680s: open arches, little gables and the green tent striped in colours."""
    c, rot = BELL, (90 - math.degrees(math.atan2(-1.1, -8.8))) - AXW
    octo(c, 3.9, 10.0, 13.5, BRICK, rot=rot); octo(c, 4.1, 13.0, 13.5, WHITE, "plaster", "tb", rot=rot); octo(c, 3.9, 13.4, 13.6, STONE, "piedra", "t", rot=rot)
    ap = 3.8 / RC8; g = 2 * ap * math.tan(math.pi / 8)
    for k in range(8):
        with face(c, AXW + rot + 45 * k, ap):
            o = op(0, g * 0.66, 13.6, 17.9, g * 0.33)
            A.wall("ladrillo", -g / 2, g / 2, 13.4, 20.4, BRICK, 0, [o], 3); A.recess("plaster", o, 0.5, WHITE * 0.95, DARK, 0, pane=False, n=3); A.band("plaster", o, 0.2, WHITE, 0.1, n=3)
            for y in (14.7, 15.9, 17.0):                        # jug pillars ringed in white
                for s in (-1, 1):
                    A.rect("plaster", *sorted((s * g * 0.34, s * g * 0.5)), y, y + 0.4, WHITE, 0.08)
            A.rect("plaster", -g / 2, g / 2, 18.9, 19.2, WHITE, 0.1)
            for s in (-1, 1):
                A.disc("plaster", s * g * 0.25, 19.75, 0.3, WHITE, 0.08, 8)
            with at(180, 0, -0.5):
                A.wall("ladrillo", -g * 0.42, g * 0.42, 13.4, 19.0, BRICK_D, 0, [o], 3)
            bx("hierro", -g * 0.33, g * 0.33, 13.6, 14.5, -0.3, -0.24, C3(0.25, 0.27, 0.26), "zZY")
        x, z = c[0] + 1.5 * math.sin(math.radians(45 * k)), c[1] + 1.5 * math.cos(math.radians(45 * k))
        if k % 2 == 0:
            A.lat("bronce", [(0.6, 0), (0.45, 0.35), (0.34, 0.8), (0.0, 1.05)], C3(0.28, 0.25, 0.17), 8, x, z, 16.2); A.limb("madera", (x, 17.2, z), (x, 18.6, z), 0.05, 0.05, DARK, 3)
    octo(c, 3.8, 18.4, 18.5, BRICK_D, caps="b", rot=rot); octo(c, 3.9, 20.3, 20.9, WHITE, "plaster", "b", rot=rot, r1=4.25); octo(c, 4.3, 20.9, 21.2, ROOF, "lead", "", rot=rot, r1=3.6)
    for k in range(8):
        with face(c, AXW + rot + 45 * k, 3.62):
            kokoshnik(1.9, 1.35, 20.95, 0, 0.6, ring2=False, point=False)
    tent(c, 21.2, 30.3, 3.55, 0.62, TENT, C3(0.72, 0.55, 0.24), dormers=((0.10, 0.62, 1.25, 2), (0.30, 0.62, 1.2, 1), (0.50, 0.5, 1.0, 1), (0.68, 0.36, 0.75, 1)), rot=rot, mat="slate", dots=16)
    octo(c, 0.95, 30.2, 30.5, WHITE, "plaster", "tb", rot=rot); octo(c, 0.55, 30.5, 31.2, BRICK, rot=rot)
    f = onion(0.95, 1.7, 0.6, 0.38)
    A.lat("hierro", [(float(f(s)), 1.7 * s) for s in np.linspace(0, 1, 9)], GREEN, 12, c[0], c[1], 31.2); cross(c[0], 32.9, c[1], 2.2)


# ── The galleries, stairs and porches ────────────────────────────────────────
def frieze(L, y, h, w=0.1, step=0.95):
    """White panels painted with flowers."""
    A.rect("plaster", -L / 2, L / 2, y, y + h, WHITE, w)
    n = max(1, int(L / step))
    for i in range(n):
        u = -L / 2 + L * (i + 0.5) / n
        s = L / n * 0.36
        A.rect("ladrillo", u - s, u + s, y + h * 0.2, y + h * 0.8, BRICK_L, w + 0.03); add("plaster", [(u - s * 0.6, y + h / 2, w + 0.06), (u, y + h * 0.26, w + 0.06), (u + s * 0.6, y + h / 2, w + 0.06), (u, y + h * 0.74, w + 0.06)], CREAM, (0, 0, 1))


def gallery_wall(L, low=True, top=11.0, step=3.1):
    """Two storeys: the podklet in brick with its arches, and the painted gallery with paired round windows."""
    n = max(1, int(round(L / step)))
    g = L / n
    lo, hi = [], []
    if L > 1.7:
        for i in range(n):
            u = -L / 2 + g * (i + 0.5)
            if low:
                w = min(1.9, g * 0.62)
                o = op(u, w, 0.2 if w > 1.5 else 1.6, 4.0, w / 2)
                lo.append(o); A.recess("ladrillo", o, 0.9, BRICK_D, C3(0.16, 0.085, 0.07), 0, n=3); A.band("ladrillo", o, 0.22, BRICK_L, 0.08, n=3)
            m = 2 if g > 2.2 else 1
            for j in range(m):
                v = u + (j - (m - 1) / 2) * g * 0.45
                o = op(v, min(0.95, g * 0.33), 7.5, 9.3, min(0.95, g * 0.33) / 2)
                hi.append(o); A.recess("plaster", o, 0.35, WHITE, DARK, 0, pmat="glass", n=3); A.band("plaster", o, 0.15, WHITE, 0.09, n=3)
    A.wall("ladrillo", -L / 2, L / 2, BASE, 5.3, BRICK, 0, lo, 3); A.wall("ladrillo", -L / 2, L / 2, 5.3, top, BRICK, 0, hi, 3)
    A.rect("sillares", -L / 2 - 0.05, -L / 2 + 0.3, BASE, 1.0, STONE, 0.12); A.rect("sillares", L / 2 - 0.3, L / 2 + 0.05, BASE, 1.0, STONE, 0.12)
    A.cornice("plaster", -L / 2 - 0.1, L / 2 + 0.1, 5.1, 0.4, 0.2, WHITE); frieze(L, 5.55, 1.5); A.rect("plaster", -L / 2, L / 2, 7.1, 7.35, WHITE, 0.16)
    frieze(L, 9.75, 0.8, 0.1, 0.7); A.cornice("plaster", -L / 2 - 0.25, L / 2 + 0.25, top - 0.45, 0.45, 0.35, WHITE)


def lean_roof(ring, y, c0, rise, over=0.45, pitch=0.35):
    for Q, n, d in K.hipped(ccw(ring), (), over):
        t = d + rise / pitch
        for S, hz in ((K.clip(Q, -n, -t), False), (K.clip(Q, n, t), True)):
            if len(S) > 2 and abs(K.area(S)) > 1e-2:
                add("lead", [(p[0], y + (rise if hz else pitch * max(0, float(np.dot(n, p)) - d)), p[1]) for p in S], c0, (0, 1, 0))
    R = offset(ccw(ring), over)
    for a, b, L in A.sides(R):
        with A.side(a, b):
            A.rect("gilt", -L / 2, L / 2, y - 0.02, y + 0.1, GOLD * 0.9, 0.02); add("lead", [(-L / 2, y - 0.02, 0), (L / 2, y - 0.02, 0), (L / 2, y - 0.25, -over), (-L / 2, y - 0.25, -over)], GREEN_D, (0, -1, 0.1))


BLOCKS = []


def open_side(a, b, me):
    """Whether a wall looks out (and is not against another block of the church)."""
    L = math.dist(a, b)
    with A.side(a, b):
        q = A.put([(f * L, 0, 0.45) for f in (-0.35, 0, 0.35)])
    return sum(any(K.in_poly(p[0], p[2], R) for R in BLOCKS if R is not me) for p in q) < 2


def plain_side(a, b, L, P, top):
    """Where a lower part of the church leans against this wall, only what shows over it."""
    with A.side(a, b):
        q = A.put([(f * L, 0, 0.45) for f in (-0.35, 0, 0.35)])
        y = max([h for R, h in HEIGHTS if R is not P and sum(K.in_poly(p[0], p[2], R) for p in q) > 1] or [0])
        if y < top - 0.3:
            A.rect("ladrillo", -L / 2, L / 2, y - 0.4, top, BRICK, 0); A.cornice("plaster", -L / 2, L / 2, top - 0.4, 0.4, 0.25, WHITE); A.rect("plaster", -L / 2, L / 2, top - 1.1, top - 0.85, WHITE, 0.08)


HEIGHTS = []


def lower_block(P, top, windows, rise=1.0, c=None, roof=ROOF):
    """An apse or a low body of the east side."""
    for a, b, L in A.sides(P):
        if not open_side(a, b, P):
            plain_side(a, b, L, P, top)
            continue
        with A.side(a, b):
            A.rect("ladrillo", -L / 2, L / 2, BASE, top, BRICK if c is None else c, 0); A.rect("sillares", -L / 2, L / 2, BASE, 0.7, STONE, 0.1)
            A.cornice("plaster", -L / 2 - 0.15, L / 2 + 0.15, top - 0.4, 0.4, 0.25, WHITE); A.rect("plaster", -L / 2, L / 2, top - 1.1, top - 0.85, WHITE, 0.08)
            if L > 1.1:
                n = max(1, int(round(L / 2.6)))
                for y0, y1 in windows:
                    for i in range(n):
                        with at(0, -L / 2 + L * (i + 0.5) / n):
                            slit(y0, y1, 0.5, 0.18)
                            add("plaster", [(-0.55, y1 + 0.25, 0.1), (0.55, y1 + 0.25, 0.1), (0, y1 + 0.75, 0.1)], WHITE, (0, 0, 1))
            for s in (-1, 1):
                A.rect("plaster", *sorted((s * L / 2, s * (L / 2 - min(0.28, L / 4)))), 0.7, top - 1.1, WHITE, 0.07)
    lean_roof(P, top, roof, rise)


def porch(P, top, tip, legs=True):
    """A porch on fat jug pillars with its tent of green tiles."""
    P = ccw(P)
    cx, cz = np.mean(P, 0)
    for a, b, L in A.sides(P):
        with A.side(a, b):
            if legs:
                o = op(0, L - 2.5, -0.2, 4.1, (L - 2.5) / 2)
                A.wall("plaster", -L / 2, L / 2, -0.5, top, CREAM, 0, [o], 4); A.recess("ladrillo", o, 0.7, BRICK, DARK, 0, pane=False, n=4); A.band("plaster", o, 0.25, WHITE, 0.14, n=4); A.band("ladrillo", op(0, L - 2.0, 0, 4.35, L / 2 - 1.0), 0.16, BRICK, 0.1, n=4)
                with at(180, 0, -0.7):
                    A.wall("plaster", -L / 2 + 0.7, L / 2 - 0.7, -0.5, top, WHITE * 0.9, 0, [o], 4)
                for s in (-1, 1):                               # the jug pillars of the corners
                    for y, h, d in ((0, 0.9, 0.22), (1.5, 0.5, 0.3), (2.4, 0.4, 0.22), (3.2, 0.35, 0.16)):
                        A.rect("plaster", *sorted((s * (L / 2 + d * 0.4), s * (L / 2 - 1.1))), y, y + h, WHITE, d)
                    A.rect("ladrillo", *sorted((s * (L / 2 - 0.2), s * (L / 2 - 0.9))), 2.05, 2.35, BRICK, 0.1)
            else:
                A.rect("ladrillo", -L / 2, L / 2, BASE, top, BRICK, 0)
            frieze(L, top - 1.35, 0.85, 0.12, 0.9); A.cornice("plaster", -L / 2 - 0.3, L / 2 + 0.3, top - 0.45, 0.45, 0.4, WHITE)
            A.rect("gilt", -L / 2 - 0.45, L / 2 + 0.45, top - 0.04, top + 0.12, GOLD * 0.9, 0.47)
    if legs:
        A.deck("piedra", P, 0.12, STONE); add("plaster", [(p[0], top - 1.5, p[1]) for p in P], WHITE * 0.8, (0, -1, 0))
    R = offset(P, 0.5)
    for i, (a, b, L) in enumerate(A.sides(R)):                  # the four faces of the tent
        m = ((a[0] + b[0]) / 2 - cx, 0.6 * 3, (a[1] + b[1]) / 2 - cz)
        q = lambda p, t, e=0.0: (p[0] + (cx - p[0]) * t + m[0] * e, top + 0.12 + (tip - top) * t + e, p[1] + (cz - p[1]) * t + m[2] * e)   # noqa: E731, B023
        add("slate", [q(a, 0), q(b, 0), q(b, 0.97)], GREEN * 1.05, m)
        add("slate", [q(a, 0), q(b, 0.97), q(a, 0.97)], GREEN * 1.05, m)
        for j in range(12):                                     # white studs down the edges
            t, e = (j + 0.5) / 12, 0.085
            x, y, z = q(a, t)
            A.ball("plaster", x, y, z, e, WHITE, 4)
    A.ball("gilt", cx, tip + 0.1, cz, 0.2, GOLD, 6); cross(cx, tip + 0.5, cz, 1.5)


def lower_building():
    global BLOCKS
    G = ccw(GALLERY)
    PO = [ccw(P) for P in (PORCH_S, PORCH_N, STAIRTOP_S, STAIRTOP_N)]
    ST = [ccw(P) for P in (STAIR_S, STAIR_N, STAIRMID_N, STAIRFOOT_S)]
    EA = [ccw(P) for P in (APSE_A, APSE_B, APSE_C, APSE_D, APSE_E, BASIL_BODY, BELL_BASE, ROOF_NE)]
    DI = [ccw(P) for P in (DIAG_NE, DIAG_SE, DIAG_SW, DIAG_NW)]
    BLOCKS = [G] + PO + ST + EA + DI
    HEIGHTS[:] = zip(BLOCKS, [11.0] + [6.6, 6.6, 8.6, 8.6] + [10.4, 10.4, 6.6, 6.6] + [5.6, 5.6, 7.6, 6.6, 4.5, 8.6, 9.0, 10.0] + [10.4, 10.4, 11.0, 11.0])
    OUT = offset(ccw(OUTLINE), -0.35)                                          # what is left between the parts, low down under its own roof
    A.deck("lead", OUT, 4.3, ROOF * 0.8)
    for a, b, L in A.sides(OUT):
        if L > 0.3 and open_side(a, b, None):
            with A.side(a, b):
                A.rect("ladrillo", -L / 2, L / 2, BASE, 4.3, BRICK, -0.12)
    for P in [G] + DI[2:]:
        for a, b, L in A.sides(P):
            if L > 0.25 and open_side(a, b, P):
                with A.side(a, b):
                    gallery_wall(L)
            elif L > 0.25:
                plain_side(a, b, L, P, 11.0)
        A.deck("lead", P, 11.0, ROOF * 0.9)
    lean_roof(GALLERY_ROOF, 11.05, ROOF, 1.1, 1.0, 0.4)
    for P in (DIAG_SW, DIAG_NW):
        lean_roof(P, 11.0, ROOF, 1.0, 0.4, 0.4)
    for P, h, w, rise in ((APSE_A, 5.6, ((1.7, 3.3),), 1.5), (APSE_B, 5.6, ((1.7, 3.3),), 1.5), (APSE_C, 7.6, ((1.5, 2.8), (4.4, 6.0)), 1.4), (APSE_D, 6.6, ((1.5, 2.8), (3.8, 5.2)), 1.1), (APSE_E, 4.5, ((1.6, 3.0),), 0.8),
                          (BASIL_BODY, 8.6, ((1.7, 3.3), (5.2, 6.9)), 1.3), (ROOF_NE, 10.0, ((1.7, 3.3), (6.4, 8.2)), 1.5), (BELL_BASE, 9.0, ((1.5, 3.2), (5.2, 7.0)), 1.4), (DIAG_NE, 10.4, ((1.7, 3.3), (6.4, 8.2)), 1.2), (DIAG_SE, 10.4, ((1.7, 3.3), (6.4, 8.2)), 1.2)):
        lower_block(BLOCKS[[len(x) == len(P) and abs(K.area(x)) - abs(K.area(P)) < 1e-6 and set(map(tuple, np.round(x, 3))) == set(map(tuple, np.round(P, 3))) for x in BLOCKS].index(True)], h, w, rise)
    for P in ST[:2]:                                            # the covered stairs, up to the gallery
        for a, b, L in A.sides(P):
            if open_side(a, b, P):
                with A.side(a, b):
                    gallery_wall(L, top=10.4, step=2.9)
        lean_roof(P, 10.4, GREEN, 0.9, 0.5, 0.35)
    for P, h in zip(ST[2:], (6.6, 6.6)):
        for a, b, L in A.sides(P):
            if open_side(a, b, P):
                with A.side(a, b):
                    o = op(0, min(2.6, L - 1.2), 0.2, 3.6, min(2.6, L - 1.2) / 2)
                    A.wall("ladrillo", -L / 2, L / 2, BASE, h, BRICK, 0, [o], 3); A.recess("ladrillo", o, 1.0, BRICK_D, C3(0.15, 0.08, 0.07), 0, n=3); A.band("plaster", o, 0.2, WHITE, 0.1, n=3); frieze(L, 4.2, 1.1); A.cornice("plaster", -L / 2, L / 2, h - 0.45, 0.45, 0.35, WHITE)
        lean_roof(P, h, GREEN, 0.9, 0.4, 0.4)
    porch(PORCH_S, 6.6, 12.0); porch(PORCH_N, 6.6, 12.0); porch(STAIRTOP_S, 8.6, 13.6, False); porch(STAIRTOP_N, 8.6, 13.6, False)


def cathedral():
    lower_building(); central_church(); basil_chapel(); bell_tower()
    tower_church(WEST, d_west, 19.0, 28.4); tower_church(EAST, d_east, 18.0, 26.4)
    pillar_church(NORTH, d_north); pillar_church(SOUTH, d_south)
    small_church(DIAG["NW"], d_gold); small_church(DIAG["SW"], d_gold); small_church(DIAG["NE"], d_three); small_church(DIAG["SE"], d_svir)


# ── The Kremlin: the wall and three of its towers ────────────────────────────
def swallow(L, y, step=2.7, w=1.55, h=2.3, t=0.65, white=True):
    """Swallow-tailed merlons along the outer face of a wall."""
    n = max(1, int(round(L / step)))
    for i in range(n):
        with at(0, -L / 2 + L * (i + 0.5) / n):
            P = [(-w / 2, y), (w / 2, y), (w / 2, y + h), (0, y + h * 0.74), (-w / 2, y + h)]
            for s in (0, 180):
                with at(s, 0, -t if s else 0):
                    A.flat("ladrillo", [P[0], P[1], P[2], P[3]], KB, 0); A.flat("ladrillo", [P[0], P[3], P[4]], KB, 0)
            for s in (-1, 1):
                add("ladrillo", [(s * w / 2, y, 0), (s * w / 2, y + h, 0), (s * w / 2, y + h, -t), (s * w / 2, y, -t)], KB, (s, 0, 0)); add("plaster" if white else "ladrillo", [(0, y + h * 0.74, 0.03), (s * (w / 2 + 0.03), y + h + 0.02, 0.03), (s * (w / 2 + 0.03), y + h + 0.02, -t - 0.03), (0, y + h * 0.74, -t - 0.03)], STONE, (-s * 0.5, 1, 0))


def kremlin_wall(a, b, outer):
    """A stretch of the wall, 9.6 m to the walk; outer: the side of Red Square."""
    for s, e in ((a, b), (b, a)):
        L = math.dist(a, b)
        red = (s, e) == (a, b)
        with A.side(s, e):
            with at(0, 0, 1.95):
                A.rect("ladrillo", -L / 2, L / 2, BASE, 9.6, KB, 0); A.rect("sillares", -L / 2, L / 2, BASE, 0.55, STONE * 0.9, 0.12)
                if red:
                    bx("ladrillo", -L / 2, L / 2, 8.9, 9.25, 0, 0.16, KB * 1.06, "ZYy"); swallow(L, 9.6)
                else:
                    bx("ladrillo", -L / 2, L / 2, 9.6, 10.7, -0.5, 0, KB, "zZY")
                    for i in range(int(L / 4.5)):               # blind arches inside
                        u = -L / 2 + L * (i + 0.5) / int(L / 4.5)
                        A.flat("ladrillo", A.shape(op(u, 3.3, 0.6, 7.6, 1.65), 0, 4), KB_D, 0.05)
    L = math.dist(a, b)
    with A.side(a, b):
        bx("losas", -L / 2, L / 2, 9.0, 9.6, -1.95, 1.95, STONE * 0.8, "Y")


def dial(r):
    A.disc("hierro", 0, 0, r, C3(0.035, 0.04, 0.045), 0.1, 32); A.ring("gilt", 0, 0, r * 0.93, r * 1.04, GOLD, 0.16, 32); A.ring("gilt", 0, 0, r * 0.62, r * 0.66, GOLD, 0.14, 24)
    for k in range(12):
        t = k * math.pi / 6
        A.bar("gilt", (r * 0.70 * math.sin(t), r * 0.70 * math.cos(t)), (r * 0.89 * math.sin(t), r * 0.89 * math.cos(t)), 0.24 if k % 3 == 0 else 0.15, GOLD, 0.15)
    A.bar("gilt", (-0.25, -0.36), (r * 0.42, r * 0.55), 0.24, GOLD, 0.2); A.bar("gilt", (0.3, -0.5), (-r * 0.4, r * 0.76), 0.16, GOLD, 0.24); A.disc("gilt", 0, 0, 0.3, GOLD, 0.26, 10)


def pinnacle(x, z, y, h, s=0.55, vane=True):
    """A white stone pinnacle with its gilt vane."""
    bx("plaster", x - s, x + s, y, y + h * 0.34, z - s, z + s, WHITE, "xXzZY"); bx("plaster", x - s * 1.2, x + s * 1.2, y + h * 0.3, y + h * 0.36, z - s * 1.2, z + s * 1.2, WHITE, "xXzZYy")
    A.prism("plaster", s * 0.85, 0.05, y + h * 0.36, y + h * 0.9, CREAM, 4, x, z, caps="")
    if vane:
        A.limb("gilt", (x, y + h * 0.88, z), (x, y + h, z), 0.07, 0.05, GOLD, 3)


def four(cu, cv, hu, hv, f):
    """Runs f(half width) on each of the four faces of a block."""
    for a, d, h in ((90, hu, hv), (-90, hu, hv), (0, hv, hu), (180, hv, hu)):
        with at(a, cu + d * math.sin(math.radians(a)), cv + d * math.cos(math.radians(a))):
            f(h, a)


def spasskaya():
    """Local axes: u from the Kremlin (0) out towards Red Square (25.5), v across."""
    cu, cv = 8.0, -0.3

    def body(h, a):
        al = []
        if a != 90:
            for s in (-0.5, 0.5):
                o = op(s * h, 1.0, 15.3, 17.8, 0.5)
                al.append(o); A.recess("plaster", o, 0.5, WHITE * 0.9, DARK, 0, pmat="glass", n=2); A.band("plaster", o, 0.2, WHITE, 0.08, n=2)
        A.wall("ladrillo", -h, h, BASE, 26.0, KB, 0, al, 2); A.rect("sillares", -h - 0.1, h + 0.1, BASE, 1.1, STONE, 0.18); A.rect("plaster", -h, h, 12.1, 12.5, WHITE, 0.1)
        for s in (-1, 1):
            A.rect("ladrillo", *sorted((s * h, s * (h - 1.1))), 1.1, 24.6, KB * 1.07, 0.14)
        # the white stone lace: a blind arcade, its little figures, and the parapet with pinnacles
        n = int(h / 1.05)
        A.rect("ladrillo", -h, h, 24.3, 26.6, KB_D, 0.05); A.cornice("plaster", -h - 0.3, h + 0.3, 24.1, 0.35, 0.3, WHITE)
        for i in range(n):
            u = -h + 2 * h * (i + 0.5) / n
            A.band("plaster", op(u, h / n * 1.15, 24.5, 26.2, h / n * 0.72), 0.2, WHITE, 0.16, n=2); A.ball("plaster", u, 25.1, 0.2, 0.26, CREAM, 5, (0.8, 1.9, 0.7)); A.rect("plaster", u - h / n - 0.09, u - h / n + 0.09, 24.45, 26.4, WHITE, 0.2)
        A.cornice("plaster", -h - 0.5, h + 0.5, 26.5, 0.5, 0.5, WHITE)
        for i in range(n + 1):
            u = -h + 2 * h * i / n
            if 0 < i < n:
                with at(0, 0, 0):
                    pinnacle(u, 0.15, 27.0, 2.6 if i % 2 else 3.6, 0.2 if i % 2 else 0.3, False)
        bx("plaster", -h, h, 27.0, 27.9, -0.1, 0.25, WHITE, "zZY")
    four(cu, cv, 8.0, 8.7, body)
    A.deck("losas", [(0, -9), (16, -9), (16, 8.4), (0, 8.4)], 26.9, STONE)
    for su in (-1, 1):
        for sv in (-1, 1):
            pinnacle(cu + su * 7.2, cv + sv * 7.9, 27.0, 9.0, 0.85)

    def clock(h, a):
        A.wall("ladrillo", -h, h, 26.0, 41.5, KB, 0, [], 2); A.cornice("plaster", -h - 0.2, h + 0.2, 31.3, 0.45, 0.25, WHITE); A.rect("plaster", -h, h, 32.1, 32.4, WHITE, 0.1)
        for s in (-1, 1):
            A.rect("plaster", *sorted((s * h, s * (h - 0.8))), 26.9, 40.4, WHITE, 0.16)
            for q in (0.28, 0.62):
                o = op(s * h * q, 1.0, 28.0, 30.4, 0.5)
                A.flat("glass", A.shape(o, 0, 2), DARK, 0.06); A.band("plaster", o, 0.24, WHITE, 0.12, n=2)
            A.limb("plaster", (s * (h - 0.4), 32.4, 0.35), (s * (h - 0.4), 40.3, 0.35), 0.26, 0.26, WHITE, 6)
        with at(0, 0, 0.12, 36.3):
            A.rect("plaster", -3.5, 3.5, -3.55, 3.6, CREAM, 0.0); dial(3.06)
        A.cornice("plaster", -h - 0.35, h + 0.35, 40.3, 0.9, 0.5, WHITE)
        for i in range(5):
            if i not in (0, 4):
                pinnacle(-h + 2 * h * i / 4, 0.0, 41.2, 2.6, 0.26, False)
        P = [(2.2 * math.cos(t), 41.2 + 1.5 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
        A.flat("plaster", P, CREAM, 0.1); A.strip("plaster", P, [(p * 1.15, 41.2 + (q - 41.2) * 1.18) for p, q in P], WHITE, 0.2)
    four(cu, cv, 5.75, 5.75, clock)
    A.deck("lead", [(cu - 6, cv - 6), (cu + 6, cv - 6), (cu + 6, cv + 6), (cu - 6, cv + 6)], 41.25, LEADC)
    for su in (-1, 1):
        for sv in (-1, 1):
            pinnacle(cu + su * 5.2, cv + sv * 5.2, 41.2, 6.4, 0.6)
    for k in range(8):                                          # the bell tier, the open lantern and the tent
        with at(45 * k, cu, cv):
            with at(0, 0, 4.9):
                g = 2 * 4.9 * math.tan(math.pi / 8)
                o = op(0, 1.8, 42.4, 46.6, 0.9)
                A.wall("ladrillo", -g / 2, g / 2, 41.2, 48.5, KB, 0, [o], 3); A.recess("plaster", o, 0.7, WHITE * 0.9, C3(0.05, 0.05, 0.05), 0, pmat="glass", n=3); A.band("plaster", o, 0.3, WHITE, 0.14, n=3)
                for s in (-1, 1):
                    A.rect("plaster", *sorted((s * g / 2, s * (g / 2 - 0.42))), 41.2, 48.0, WHITE, 0.14)
                A.cornice("plaster", -g / 2 - 0.2, g / 2 + 0.2, 47.9, 0.8, 0.5, WHITE); kokoshnik(2.6, 1.7, 48.6, 0.1, 0.6, inner=KB, cap=TENT, ring2=False)
            with at(0, 0, 3.9):
                g = 2 * 3.9 * math.tan(math.pi / 8)
                o = op(0, g * 0.6, 48.9, 51.9, g * 0.3)
                A.wall("ladrillo", -g / 2, g / 2, 48.5, 52.6, KB, 0, [o], 2); A.recess("plaster", o, 0.45, WHITE, C3(0.06, 0.06, 0.06), 0, pmat="glass", n=2); A.band("plaster", o, 0.2, WHITE, 0.1, n=2); A.cornice("plaster", -g / 2 - 0.2, g / 2 + 0.2, 52.3, 0.6, 0.4, WHITE)
        with at(45 * k + 22.5, cu, cv):
            pinnacle(0, 5.35, 48.6, 3.4, 0.24, False)
    with at(0, cu, cv):
        global AXW
        keep, AXW = AXW, 0.0
        tent_local((0, 0), 52.9, 66.9, 4.1, 0.34, TENT, C3(0.62, 0.60, 0.42), ((0.05, 0.8, 1.7, 1), (0.30, 0.6, 1.3, 1)), 22)
        AXW = keep
    A.ball("gilt", cu, 67.0, cv, 0.42, GOLD, 8)
    for a in (0, 90):                                           # the ruby star
        for s in (0, 180):
            with at(a + s, cu, cv, 69.1):
                for k in range(10):
                    R = lambda j: (1.875 if j % 2 == 0 else 0.78)                                        # noqa: E731
                    p, q = ((R(j) * math.sin(j * math.pi / 5), R(j) * math.cos(j * math.pi / 5), 0) for j in (k, k + 1))
                    add("hierro", [p, q, (0, 0, 0.32)], RUBY * (1.15 if k % 2 else 0.9), (0, 0, 1)); A.bar("gilt", p[:2], q[:2], 0.12, GOLD, 0.05)

    # the strelnitsa, with the gate to Red Square
    def front(h, a):
        if a == -90:
            return
        al = []
        if a == 90:
            o = op(0, 4.0, BASE, 7.2, 2.0)
            al = [o]; A.recess("plaster", o, 2.2, WHITE * 0.92, C3(0.20, 0.13, 0.08), 0, pmat="madera", n=5); A.band("plaster", o, 0.55, WHITE, 0.2, n=5)
            A.rect("hierro", -0.06, 0.06, 0, 7.1, DARK, -2.14); A.bx("plaster", -1.7, 1.7, 8.6, 12.0, 0, 0.3, WHITE, "xXZYy"); A.rect("gilt", -1.25, 1.25, 9.0, 11.6, GOLD * 0.85, 0.34); A.rect("piedra", -1.05, 1.05, 9.15, 11.45, C3(0.34, 0.16, 0.12), 0.38); A.ball("piedra", 0, 10.4, 0.36, 0.5, C3(0.62, 0.45, 0.32), 6, (0.8, 1.6, 0.2))
            A.pediment("plaster", 2.0, 12.0, 12.9, WHITE, 0.0, 0.5, 4)
            for s in (-1, 1):
                A.rect("plaster", *sorted((s * 2.9, s * 3.7)), 0, 8.2, WHITE, 0.24); A.flat("glass", A.shape(op(s * 3.6, 0.8, 9.3, 11.2, 0.4), 0, 2), DARK, 0.06); A.band("plaster", op(s * 3.6, 0.8, 9.3, 11.2, 0.4), 0.18, WHITE, 0.1, n=2)
        A.wall("ladrillo", -h, h, BASE, 14.5, KB, 0, al, 5); A.rect("sillares", -h - 0.1, -2.6 if a == 90 else h + 0.1, BASE, 1.1, STONE, 0.16)
        if a == 90:
            A.rect("sillares", 2.6, h + 0.1, BASE, 1.1, STONE, 0.16)
        bx("ladrillo", -h - 0.2, h + 0.2, 13.5, 14.5, 0, 0.35, KB, "xXZYy"); A.rect("plaster", -h, h, 13.1, 13.35, WHITE, 0.1); swallow(2 * h, 14.5, 2.2, 1.25, 2.0, 0.5)
    four(20.75, -1.55, 4.75, 5.25, front)
    A.deck("losas", [(16, -6.8), (25.5, -6.8), (25.5, 3.7), (16, 3.7)], 14.45, STONE * 0.85)


LEADC = O.LEAD


def tent_local(c, y0, y1, r0, r1, col, rib, dormers, dots):
    """A tent in the axes of the moment: tent() writes in world axes, so its points go through the current frame."""
    tent(c, y0, y1, r0, r1, col, rib, dormers=dormers, mat="slate", dots=dots)


def jug(x, z, y, h, r):
    """A fat turned pillar ringed in white, as in the old Russian porches."""
    A.lat("ladrillo", [(r * 0.8, 0), (r, h * 0.2), (r * 1.25, h * 0.42), (r * 1.1, h * 0.6), (r * 0.7, h * 0.78), (r * 0.9, h)], KB_L, 10, x, z, y)
    for t, k in ((0.0, 1.0), (0.3, 1.28), (0.55, 1.3), (0.9, 1.05)):
        A.prism("plaster", r * k * 1.05, r * k * 1.05, y + h * t, y + h * t + 0.16, WHITE, 10, x, z, caps="tb")


KB_L = KB * 1.1


def tsarskaya():
    c = (100.2, 10.05)
    with at(90, *c):
        four(0, 0, 2.4, 2.0, lambda h, a: (A.rect("ladrillo", -h, h, BASE, 11.2, KB, 0.02), A.cornice("plaster", -h - 0.2, h + 0.2, 10.8, 0.4, 0.25, WHITE), [A.rect("plaster", -h, h, y, y + 0.25, WHITE, 0.08) for y in (8.3, 9.4)]))
        bx("losas", -2.4, 2.4, 11, 11.2, -2, 2, STONE, "Y")
        for s in (-1, 1):
            for q in (-1, 1):
                jug(s * 1.85, q * 1.5, 11.2, 3.0, 0.42); pinnacle(s * 2.1, q * 1.75, 15.0, 1.9, 0.26)
        for a, d, h in ((90, 2.35, 1.95), (-90, 2.35, 1.95), (0, 1.95, 2.35), (180, 1.95, 2.35)):
            with at(a):
                with at(0, 0, d):
                    for s in (-1, 1):                           # two arches with a hanging weight
                        o = op(s * h * 0.42, h * 0.72, 13.6, 14.55, h * 0.36)
                        A.strip("ladrillo", [(s * h * 0.42 + h * 0.36 * math.cos(t), 14.0 + h * 0.3 * math.sin(t)) for t in np.linspace(0, math.pi, 7)], [(s * h * 0.42 + h * 0.5 * math.cos(t) * 0.99, 14.95) for t in np.linspace(0, math.pi, 7)], KB, 0.0)
                    A.rect("ladrillo", -h, h, 14.6, 15.0, KB, 0.01); A.cornice("plaster", -h - 0.15, h + 0.15, 14.85, 0.3, 0.25, WHITE); kokoshnik(1.7, 1.0, 15.1, 0, 0.6, inner=KB, cap=TENT, ring2=False)
        bx("lead", -2.5, 2.5, 15.0, 15.12, -2.1, 2.1, TENT, "Yy")
    tent(c, 15.1, 20.4, 2.2, 0.12, TENT, C3(0.6, 0.58, 0.42), dormers=((0.16, 0.34, 0.7, 1),), mat="slate", dots=9)
    A.ball("gilt", c[0], 20.5, c[1], 0.16, GOLD, 6); A.limb("gilt", (c[0], 20.5, c[1]), (c[0], 21.7, c[1]), 0.05, 0.04, GOLD, 4)


def nabatnaya():
    N = ccw(R1360661)
    c = np.mean(N, 0)
    a0 = math.degrees(math.atan2(0.8, 9.8))
    with at(-a0, *c):
        def base(h, a):
            A.rect("ladrillo", -h, h, BASE, 17.2, KB, 0); A.rect("sillares", -h - 0.1, h + 0.1, BASE, 1.0, STONE, 0.15); bx("ladrillo", -h - 0.35, h + 0.35, 17.2, 18.6, 0, 0.4, KB, "xXZYy"); A.rect("plaster", -h - 0.4, h + 0.4, 17.0, 17.25, WHITE, 0.42)
            for i in range(7):
                u = -h + 2 * h * (i + 0.5) / 7
                A.flat("ladrillo", A.shape(op(u, 0.7, 17.5, 18.3, 0.35), 0, 2), KB_D, 0.43)
            for s in (-0.45, 0.45):
                for y in (6.0, 12.0):
                    A.flat("glass", A.shape(op(s * h, 0.55, y, y + 1.5, 0.27), 0, 2), DARK, 0.06)
            with at(0, 0, 0.4):
                swallow(2 * h + 0.7, 18.6, 2.2, 1.2, 1.9, 0.5)
        four(0, 0, 4.95, 4.95, base); bx("losas", -5, 5, 18, 18.6, -5, 5, STONE * 0.85, "Y")

        def mid(h, a):
            al = [op(s * h * 0.5, 0.9, 19.6, 21.3, 0.45) for s in (-1, 0, 1)]
            A.wall("ladrillo", -h, h, 18.6, 22.6, KB, 0, al, 2)
            for o in al:
                A.recess("plaster", o, 0.4, WHITE, DARK, 0, pmat="glass", n=2); A.band("plaster", o, 0.18, WHITE, 0.08, n=2)
            for y in (18.9, 21.7):
                A.rect("plaster", -h, h, y, y + 0.28, WHITE, 0.1)
            A.cornice("plaster", -h - 0.3, h + 0.3, 22.2, 0.5, 0.4, WHITE)
        four(0, 0, 3.9, 3.9, mid)

        def skirt(h, a):                                        # the broken green tent with its dormers
            e = lambda t: 4.25 + (2.35 - 4.25) * t                                                       # noqa: E731
            with at(0, 0, -h):
                add("slate", [(-e(0), 22.6, e(0)), (e(0), 22.6, e(0)), (e(1), 28.6, e(1)), (-e(1), 28.6, e(1))], TENT, (0, 0.4, 1))
                for s in (-1, 1):
                    for j in range(11):
                        t = (j + 0.5) / 11
                        A.ball("plaster", s * e(t), 22.6 + 6 * t, e(t), 0.12, C3(0.72, 0.68, 0.45), 4)
                for u, t in ((-1.5, 0.06), (1.5, 0.06), (0, 0.42)):
                    y, d = 22.6 + 6 * t, e(t)
                    with at(0, u, d):
                        A.flat("plaster", [(-0.5, y), (0.5, y), (0.5, y + 1.0), (0, y + 1.6), (-0.5, y + 1.0)], WHITE, 0.12); A.flat("glass", A.shape(op(0, 0.5, y + 0.1, y + 1.0, 0.25), 0, 2), DARK, 0.15)
                        for s in (-1, 1):
                            add("ladrillo", [(s * 0.5, y, 0.12), (s * 0.5, y + 1, 0.12), (s * 0.5, y + 1, -0.35), (s * 0.5, y, 0)], KB, (s, 0, 0)); add("lead", [(s * 0.6, y + 0.92, 0.2), (0, y + 1.66, 0.2), (0, y + 1.66, -0.6), (s * 0.6, y + 0.92, -0.35)], TENT, (s, 1, 0))
        four(0, 0, 4.0, 4.0, skirt)

        def belfry(h, a):
            o = op(0, 1.9, 29.4, 32.0, 0.95)
            A.wall("ladrillo", -h, h, 28.4, 33.8, KB, 0, [o], 3); A.recess("plaster", o, 0.6, WHITE, C3(0.05, 0.05, 0.05), 0, pmat="glass", n=3); A.band("plaster", o, 0.25, WHITE, 0.1, n=3); A.rect("plaster", -h, h, 28.7, 29.0, WHITE, 0.1); A.rect("plaster", -h, h, 32.7, 32.95, WHITE, 0.1); A.cornice("plaster", -h - 0.3, h + 0.3, 33.4, 0.5, 0.4, WHITE)
            add("slate", [(-h - 0.45, 33.85, 0.45), (h + 0.45, 33.85, 0.45), (0.06, 37.9, -h), (-0.06, 37.9, -h)], TENT, (0, 0.5, 1))
            for j in range(8):
                t = (j + 0.5) / 8
                A.ball("plaster", (h + 0.45) * (1 - t), 33.85 + 4.05 * t, 0.45 - (h + 0.45) * t, 0.1, C3(0.72, 0.68, 0.45), 4)
        four(0, 0, 2.25, 2.25, belfry)
        A.limb("gilt", (0, 37.8, 0), (0, 39.4, 0), 0.07, 0.05, GOLD, 4); bx("gilt", 0, 0.9, 38.8, 39.35, -0.03, 0.03, GOLD, "XzZYy")


def spruce(x, z, h, seed):
    """One of the blue spruces along the wall."""
    q = np.random.default_rng(seed)
    c = C3(0.145, 0.23, 0.20) * q.uniform(0.85, 1.12)
    for i in range(4):
        y0, y1, r = h * (0.08 + 0.21 * i), h * (0.42 + 0.195 * i), h * (0.19 - 0.04 * i)
        n = 8
        t = [2 * math.pi * (j + 0.5 * (i % 2)) / n for j in range(n)]
        P = [(x + r * (1.0 if j % 2 else 0.78) * math.cos(a), y0 + (0 if j % 2 else 0.05 * h), z + r * (1.0 if j % 2 else 0.78) * math.sin(a)) for j, a in enumerate(t)]
        for a, b in zip(P, P[1:] + P[:1]):
            add("jardin", [a, b, (x, y1, z)], c * (0.9 + 0.07 * i), ((a[0] + b[0]) / 2 - x, 0.3 * r, (a[2] + b[2]) / 2 - z))


def kremlin():
    with at(-158 + 0.0, 107.7, 38.8):
        pass
    ang = math.radians(158)
    with at(-158, 107.7, 38.8):
        spasskaya()
    kremlin_wall((100.2, -36.6), (100.2, 7.7), 1); kremlin_wall((100.2, 12.4), (100.2, 32.2), 1); tsarskaya(); nabatnaya()


# ── Red Square around the church ─────────────────────────────────────────────
def minin(x, z):
    """Minin and Pozharsky (Ivan Martos, 1818), simplified: two bronze figures on a granite block."""
    G, B = C3(0.50, 0.30, 0.26), C3(0.20, 0.27, 0.23)
    with at(0, x, z):
        bx("piedra", -3.2, 3.2, 0, 0.5, -2.3, 2.3, G * 1.1, "xXzZY"); bx("piedra", -2.5, 2.5, 0.5, 3.6, -1.6, 1.6, G, "xXzZ"); bx("piedra", -2.75, 2.75, 3.6, 4.0, -1.85, 1.85, G * 1.08, "xXzZYy"); bx("bronce", -1.9, 1.9, 1.3, 2.9, 1.6, 1.68, B, "xXZYy")
        A.limb("bronce", (-0.9, 4.0, 0), (-0.6, 5.6, 0), 0.5, 0.42, B, 6); A.limb("bronce", (-0.6, 5.5, 0), (-0.5, 7.0, 0), 0.55, 0.42, B, 7); A.ball("bronce", -0.5, 7.5, 0, 0.36, B, 7); A.limb("bronce", (-0.3, 6.8, 0.1), (-1.0, 8.7, 0.3), 0.2, 0.13, B, 5); A.limb("bronce", (-0.3, 6.7, 0.2), (0.7, 5.9, 0.6), 0.2, 0.15, B, 5)
        bx("bronce", 0.3, 1.9, 4.0, 5.0, -0.8, 0.6, B * 0.9, "xXzZY"); A.limb("bronce", (1.1, 5.0, -0.1), (1.0, 6.3, -0.1), 0.55, 0.42, B, 7); A.ball("bronce", 1.0, 6.8, 0, 0.34, B, 7); A.limb("bronce", (1.0, 5.1, 0.2), (1.1, 4.2, 1.1), 0.3, 0.2, B, 5)
        with at(0, 2.0, 0.7):
            A.disc("bronce", 0, 4.9, 0.75, B * 1.2, 0.1, 10)


def lantern(x, z):
    """A cast-iron lamp post of Red Square with its three globes."""
    c = C3(0.27, 0.29, 0.28)
    A.lat("hierro", [(0.42, 0), (0.4, 0.8), (0.2, 1.2), (0.13, 6.6), (0.2, 6.8), (0.08, 7.0), (0.07, 8.0)], c, 6, x, z)
    for i in range(3):
        a = 2 * math.pi * i / 3
        X, Z = x + 1.0 * math.cos(a), z + 1.0 * math.sin(a)
        A.limb("hierro", (x, 6.7, z), (X, 7.0, Z), 0.06, 0.05, c, 3); A.ball("plaster", X, 7.4, Z, 0.32, C3(0.85, 0.84, 0.78), 6)
    A.ball("plaster", x, 8.3, z, 0.34, C3(0.85, 0.84, 0.78), 6)


def lobnoye(x, z):
    """Lobnoye Mesto: the round stone platform of the proclamations, with its steps and iron gate."""
    R, n = 6.5, 24
    c = C3(0.74, 0.72, 0.67)
    A.prism("sillares", R + 0.5, R + 0.5, BASE, 0.3, c * 0.9, n, x, z); A.prism("sillares", R, R, 0.3, 1.9, c, n, x, z, caps="t")
    for k in range(n):
        if k in (7, 8):                                         # the way in, towards the Kremlin
            continue
        with O.facet(x, z, 360 / n * k, R):
            g = R * math.tan(math.pi / n) * 1.01
            bx("sillares", -g, g, 1.9, 2.8, -0.45, 0, c, "zZ"); bx("sillares", -g, g, 2.8, 2.98, -0.55, 0.1, c * 1.06, "zZYy"); A.rect("sillares", -g * 0.72, g * 0.72, 0.7, 2.4, c * 1.08, 0.07)
    A.prism("sillares", 2.3, 2.3, 1.9, 2.3, c * 0.95, 16, x, z); A.prism("sillares", 1.5, 1.5, 2.3, 2.75, c, 16, x, z)
    with O.facet(x, z, 360 / n * 7.5, R):
        for i in range(6):
            bx("sillares", -1.5, 1.5, 0, 1.9 - 0.31 * i, 0.36 * i, 0.36 * (i + 1), c * (0.97 + 0.01 * i), "xXZY")
        for s in (-1, 1):
            bx("sillares", s * 1.75 - 0.25, s * 1.75 + 0.25, 0, 3.0, -0.3, 1.3, c, "xXzZY")


def square():
    K8 = C3(0.47, 0.465, 0.45)
    for x in np.arange(34.0, 92, 11.6):                         # the lighter lines in the setts
        A.deck("empedrado", ccw([(x, -31.0), (x + 0.55, -31.0), (x + 0.55, 54.5), (x, 54.5)]), 0.11, K8)
    lobnoye(1.8, 90.3)
    A.deck("empedrado", ccw(FOOT), 0.0, SETT)
    T = ccw(TERRACE)
    A.deck("losas", T, 0.12, C3(0.50, 0.48, 0.45))
    for P in LAWNS:
        A.deck("cesped", ccw(P), 0.24, GRASS)
    for a, b, L in A.sides(T):                                  # the granite edge of the terrace and its iron railing
        with A.side(a, b):
            bx("sillares", -L / 2, L / 2, BASE, 0.55, -0.45, 0.0, C3(0.52, 0.50, 0.46), "zZY")
            n = max(1, int(round(L / 3.2)))
            for i in range(n + 1):
                u = -L / 2 + L * i / n
                bx("sillares", u - 0.22, u + 0.22, 0.55, 1.75, -0.44, 0.0, C3(0.55, 0.53, 0.49), "xXzZY")
            for s in (0, 180):
                with at(s, 0, -0.22):
                    A.rect("hierro", -L / 2, L / 2, 1.5, 1.56, DARK, 0); A.rect("hierro", -L / 2, L / 2, 0.68, 0.74, DARK, 0)
                    for i in range(int(L / 0.5)):
                        u = -L / 2 + L * (i + 0.5) / int(L / 0.5)
                        A.rect("hierro", u - 0.025, u + 0.025, 0.68, 1.56, DARK, 0)
    minin(14.1, 42.7)
    for i, (x, z, h, r) in enumerate(TREES):
        O.plane_tree(x, z, 0.1, h, r, 40 + i, C3(0.215, 0.325, 0.13), n=7, boughs=True)
    for i, z in enumerate(np.arange(-31, 31, 5.2)):             # the strip of lawn and the spruces under the wall
        if abs(z - 10) > 3:
            spruce(93.2 + 0.4 * (i % 2), float(z), 7.5 + 1.2 * (i * 7 % 3) / 2, i)
    A.deck("cesped", ccw([(90.6, -33), (98.0, -33), (98.0, 31.0), (90.6, 31.0)]), 0.12, GRASS)
    for x, z in ((40, 46), (44, 8), (44, -24), (72, 46), (78, 8), (78, -22)):
        lantern(x, z)
    q = np.random.default_rng(1561)
    k = 0
    while k < 46:
        x, z = q.uniform(16, 88), q.uniform(-34, 52)
        if K.in_poly(x, z, FOOT) and not K.in_poly(x, z, T):
            O.visitor(x, 0.0, z, q); k += 1
    for _ in range(12):
        x, z = q.uniform(20.5, 24.5), q.uniform(-24, 24)
        O.visitor(x, 0.12, z, q)


LAWNS = [[(13.8, 29.4), (-17.2, 27.1), (-18.6, 29.6), (-9.6, 40.1), (-0.4, 48.0), (5.7, 50.9), (8.5, 50.6), (9.8, 49.3), (9.7, 47.4), (7.6, 42.9), (7.0, 41.2), (7.4, 39.8), (13.8, 36.5), (16.9, 33.7), (16.9, 31.2)],
         [(5.9, -25.5), (-6.3, -26.0), (-15.8, -24.8), (-14.2, -17.5), (-7.3, -17.4), (-4.9, -17.2), (-4.2, -19.0), (-3.4, -19.6), (6.6, -20.5)], [(-26.7, -9.3), (-21.4, -8.7), (-21.2, -4.0), (-20.9, -2.9), (-19.8, -2.4), (-19.3, 1.9), (-24.2, 2.1)],
         [(11.9, 15.8), (12.0, 23.0), (-5.0, 21.8), (-5.5, 16.8), (-1.4, 16.6), (0.8, 18.4), (5.0, 18.2), (7.3, 15.4)]]
TERRACE = [(28.0, 29.0), (29.6, -30.6), (-25.3, -38.1), (-27.2, -37.8), (-29.6, -35.4), (-30.9, -31.3), (-32.3, -21.8), (-33.9, -9.6), (-33.8, -4.6), (-31.6, 8.7), (-27.8, 17.6), (-22.3, 27.0), (-16.7, 34.2), (-10.5, 41.3), (0.3, 50.4), (14.1, 55.7), (24.5, 53.7), (27.5, 53.0)]
TREES = [(-12.5, 33.5, 15, 5.5), (-3.5, 38.5, 17, 6.0), (4.0, 33.0, 15, 5.2), (2.5, 44.5, 14, 5.0), (-9, 29.5, 13, 4.6), (11, 32.2, 9, 3.4), (-10, -21.5, 9, 3.4), (0, -23, 8, 3.0), (-23.5, -2.5, 8, 2.8), (5, 20.6, 6, 2.2)]
FOOT = [(114.5, 49.5), (98.0, 55.5), (86.0, 57.0), (28.0, 57.0), (17.0, 80.0), (14.0, 97.0), (-8.0, 101.0), (-9.0, 80.0), (4.0, 58.0), (-1.0, 53.0), (-12.5, 43.0), (-24.5, 28.0), (-34.0, 9.0), (-36.0, -5.0), (-36.0, -10.0), (-33.0, -32.0), (-31.0, -37.0), (-27.5, -40.0), (30.0, -33.0), (80.0, -36.0), (94.5, -48.0), (107.5, -47.5), (108.0, 30.0)]


def main():
    square(); cathedral(); kremlin()
    save(QID, FOOT, vary=0.08, freq=0.06, seed=7, foot=0.0, join={"madera": "ladrillo", "bronce": "piedra", "tela": "piedra", "losas": "sillares"})


if __name__ == "__main__":
    main()
