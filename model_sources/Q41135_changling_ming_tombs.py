"""
Changling — the tomb of the Yongle Emperor, Ming Tombs, Beijing (filed under the Ming Tombs, Q41135), built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the first and largest of the Thirteen Ming Tombs, the tomb of the Yongle Emperor (Zhu Di,
died 1424) and of Empress Xu; begun 1409, the underground palace finished 1413, the Hall of Eminent Favour
finished 1416. Public domain. The Wikidata item Q41135 covers the whole site of the Ming Tombs (articles in 9
languages); Changling's own item (Q11088234) has only a Chinese article, so the model is filed under Q41135 but
stands at Changling, ~5.5 km north-east of the point Wikidata gives for the whole site.

What is modelled (from the front, the south-south-west, to the back):
- A paved forecourt and the front gate of the tomb (the Gate of the Tomb, lingmen): a red brick gate with three
  arched passages and a single hip-and-gable roof of yellow glazed tiles, in the red front wall.
- The first courtyard, with the small stele pavilion (Jiajing period) on its east side.
- The Gate of Eminent Favour (Ling'en Gate): a hall of five bays on a single white marble base, single
  hip-and-gable yellow roof, in the cross wall.
- The second courtyard and the Hall of Eminent Favour (Ling'en Hall, ~66.6 × 29.3 m, nine by five bays, held up
  by 60 single-trunk nanmu columns): red walls and lattice doors, a double-eaved hip roof of yellow glazed tiles,
  on a three-tier white marble terrace with balustrades and a projecting moon terrace, flights of steps; the two
  sacrificial silk furnaces in front of it.
- The inner gate (a red brick gate with three arches), the third courtyard, the two-pillar Lingxing gate and the
  stone altar with its five offerings.
- The Soul Tower (Minglou): a square red tower with arched openings and a double-eaved hip-and-gable roof of
  yellow tiles on its square brick platform (fangcheng) with the arched entrance passage and crenellations.
- The Baocheng ("treasure city"): the round brick wall, ~320 × 290 m, with its parapet and crenellations, filled
  with the earth mound of the tomb (baoding), covered in pines and cypresses.
- The red courtyard walls with yellow tiled coping, the central stone walk, lawns and old trees in the courtyards.
- Painted beams and brackets, ridge beasts, the arched passages cut through the gates, visitors
  (roofs, painted brackets, red bodies, marble terraces and balustrades, walls, lions and trees: tools/chinakit.py, shared by
  the models of China).
- Not modelled: interiors (the 60 nanmu columns stand inside the walls of the hall), the statue and
  exhibits, the underground palace, the Sacred Way and its stone figures, the Great Red Gate and the great stele
  pavilion (several km to the south), the modern service buildings, the hills (left to the terrain; meta.json
  "surround" adds the forest).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap (© OpenStreetMap contributors, ODbL): the tomb area (way 42652958: the Baocheng and the
  courtyard walls), the buildings 1019345017 (Lingxing gate), 1019345021 (Soul Tower), 1019345023 (front gate),
  1019345024 (stele pavilion), 1019345025 (inner gate), 1019345026 (Ling'en Gate), 1019345027 (Ling'en Hall,
  its eaves) and the walks round the hall terrace (way 1019345015) and on the axis (1019345014, 1019345016), in
  the axes of heading 186.6° (the line through the gates and the Soul Tower; zh.wikipedia: the tomb faces
  "south, 9° to the west").
- Heights: the Ling'en Hall body 66.56 × 29.31 m (the usual figures); its eaves, skirt and ridge measured on a
  near-frontal Commons photo scaled by the OSM eave width (lower eaves 8.6 m, upper 15 m, ridge 25 m above the
  terrace, ±1 m); the terrace 3.1 m in three tiers. The Soul Tower platform (10.5 m) and the tower measured on a
  Commons photo scaled by people (±1.5 m). Estimates: walls 5 m (outer) and 4.5 m (cross walls), gates 11–14 m,
  the stele pavilion 11 m, the Baocheng wall top 10.5 m above the ground at the foot of the Soul Tower, the mound 5.5 m higher in
  its middle, the trees 9–17 m. The ground rises ~4.5 m from the front gate to the Soul Tower and ~8 m more to
  the back of the Baocheng (SRTM, tools/terrain.py).
Colours: yellow glazed tiles, vermilion walls and columns, blue-green painted bands, white marble, grey brick and
stone, dark green pines and cypresses.

Axes (docs/MODEL_SPEC.md): +Y up, the front (the south-south-west, heading 186.6°) faces +Z; +X points to 96.6°
(east). Origin on the axis in the middle of the Baocheng; y = 0 is the ground of the forecourt in front of the
front gate (meta.json "ground_at").

    python model_sources/Q41135_changling_ming_tombs.py   -> models/Q41135/model.glb (+ triangles and footprint in meta.json)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import chinakit as C  # noqa: E402

import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from meshkit import Mesh, noise3, offset, ring_area  # noqa: E402

QID = "Q41135"
L0 = 0.0                             # forecourt in front of the front gate (y = 0, meta.json "ground_at")
L1 = 0.6                             # first courtyard
L2 = 1.8                             # second courtyard (the Ling'en Hall)
L3 = 3.8                             # third courtyard
LT = 4.6                             # foot of the Soul Tower platform
WT = 15.1                            # walkway on top of the Baocheng wall and of the platform
Z_FRONT, Z_X1, Z_X2 = 470.0, 408.0, 253.5     # front wall, cross wall at the Ling'en Gate, cross wall at the inner gate
W_WEST = [(-73.31, 477.16), (-72.67, 390.53), (-77.85, 139.01)]
W_EAST = [(65.7, 466.34), (65.8, 454.07), (70.63, 185.49), (72.94, 134.73), (73.92, 112.98)]
BAO = [(-77.85, 139.01), (-86.84, 136.28), (-104.01, 128.74), (-120.05, 118.37), (-134.42, 105.34), (-147.87, 89.22),
       (-154.28, 79.93), (-159.95, 70.17), (-164.84, 60.01), (-169.21, 48.67), (-172.62, 37.01), (-175.05, 25.1),
       (-176.46, 13.03), (-176.01, -10.75), (-172.78, -34.33), (-170.07, -46.19), (-162.54, -69.31), (-157.75, -80.5),
       (-153.57, -87.99), (-148.66, -95.03), (-143.05, -101.52), (-136.82, -107.41), (-124.49, -116.15), (-110.79, -122.52),
       (-84.87, -129.4), (-65.97, -133.04), (-46.89, -135.68), (-14.42, -137.87), (1.85, -137.89), (18.79, -136.13),
       (35.58, -133.31), (64.0, -126.04), (77.87, -121.25), (104.74, -109.49), (111.49, -103.87), (117.65, -97.61),
       (123.17, -90.78), (131.34, -77.2), (136.99, -62.39), (143.39, -34.6), (146.91, -6.3), (147.58, 8.78),
       (147.42, 23.88), (142.98, 41.38), (139.72, 49.82), (130.73, 66.53), (124.93, 74.64), (118.45, 82.18),
       (110.68, 89.84), (102.28, 96.8), (93.31, 103.0), (83.83, 108.4), (73.92, 112.98),
       (58.0, 121.5), (38.0, 128.0), (16.5, 133.0), (-16.5, 134.0), (-40.0, 137.0), (-60.0, 139.0)]
PLAT = (-15.5, 15.5, 130.5, 161.5)   # the platform (fangcheng) of the Soul Tower
TOWER_Z = 144.6                      # centre of the Soul Tower (OSM way 1019345021)
HALL_Z = 300.8                       # centre of the Ling'en Hall (OSM way 1019345027)
TERR = [(-42.6, 276.6), (44.0, 276.6), (44.0, 328.0), (29.25, 328.0), (29.25, 343.6), (-31.0, 343.6), (-31.0, 328.0),
        (-42.6, 328.0)]              # the lowest tier of the hall terrace (OSM way 1019345015)
COURTS = [(Z_X1, Z_FRONT, L1), (Z_X2, Z_X1, L2), (110.0, Z_X2, L3)]
def interp_x(line, z):
    zs = [p[1] for p in line]; xs = [p[0] for p in line]
    order = np.argsort(zs)
    return float(np.interp(z, np.asarray(zs)[order], np.asarray(xs)[order]))


def ground_out(z):
    """The ground outside the Baocheng: from the foot of the Soul Tower up the slope to the back."""
    return LT + 8.0 * float(np.clip((115.0 - z) / 250.0, 0, 1))


def _ray_radius(P, c, th):
    """Distance from c to the outline P along the direction th (0 = +z)."""
    d = np.array([math.sin(th), math.cos(th)])
    best = 1e9
    for i in range(len(P)):
        a = np.asarray(P[i - 1], float) - c; b = np.asarray(P[i], float) - c
        e = b - a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-9:
            continue
        t = (a[0] * e[1] - a[1] * e[0]) / den
        s = (a[0] * d[1] - a[1] * d[0]) / den
        if t > 0 and -1e-9 <= s <= 1 + 1e-9:
            best = min(best, t)
    return best




R = np.random.default_rng(1424)
BR, GRASS, EARTH = np.array((0.56, 0.54, 0.51)), np.array((0.33, 0.37, 0.20)), np.array((0.25, 0.29, 0.16))
PAVE, PAVE_L = np.array((0.58, 0.57, 0.54)), np.array((0.74, 0.72, 0.67))
BRK = "ladrillo"


def plan(z0, z1):
    return [(interp_x(W_WEST, z1), z1), (interp_x(W_EAST, z1), z1), (interp_x(W_EAST, z0), z0), (interp_x(W_WEST, z0), z0)]


def stairs(x, z, y0, y1, w, back=False, run=None, ramp=0.0):
    with at(180 if back else 0, x, z):
        C.stairs(0, 0, y0, y1, w, run=run, ramp=ramp, rail=y1 - y0 > 1.3)


def floors():
    """The three courts, each higher than the last, their paved ways and squares."""
    for z0, z1, lv in COURTS:
        A.deck("jardin", plan(z0, z1), lv, GRASS)
        a, b = plan(z0, z1)[:2]
        A.add("sillares", [(a[0], lv - 4, z1), (b[0], lv - 4, z1), (b[0], lv, z1), (a[0], lv, z1)], C.STONE, (0, 0, 1))
    A.mould("sillares", C.rect(-46, 46, Z_FRONT - 1, 506), [(0.0, -3.0), (0.0, L0)], C.STONE); A.deck("losas", C.rect(-46, 46, Z_FRONT - 1, 506), L0, PAVE)
    A.mould("sillares", C.rect(-46, 46, 506, 520), [(0.0, -3.5), (0.0, -0.6)], C.STONE); A.deck("losas", C.rect(-46, 46, 506, 520), -0.6, PAVE)
    stairs(0, 506, -0.6, 0.0, 90.0, run=1.4)
    for x0, x1, z0, z1, lv, h, c in ((-48, 48, 262.0, 372.0, L2, 0.12, PAVE), (-22, 22, 162.0, 205.0, L3, 0.12, PAVE), (-24, 24, 418.5, 428.0, L1, 0.12, PAVE), (-24, 24, 384.0, 397.5, L2, 0.12, PAVE),
                                     (-18, 18, 257.0, 262.0, L2, 0.12, PAVE), (-18, 18, 240.0, 250.0, L3, 0.12, PAVE), (-20, 20, 452.0, 463.0, L1, 0.12, PAVE),
                                     (-3, 3, 474.0, 505.5, L0, 0.12, PAVE_L), (-3, 3, 428.0, 452.0, L1, 0.12, PAVE_L), (-3, 3, 352.0, 372.0, L2, 0.24, PAVE_L), (-3, 3, 372.0, 384.0, L2, 0.12, PAVE_L), (-3, 3, 205.0, 240.0, L3, 0.12, PAVE_L)):
        A.deck("losas", C.rect(x0, x1, z0, z1), lv + h, c)


def red_wall(p, q, top, bot, lo, th=1.6):
    """A red wall with yellow tiles on its plinth of dressed stone; lo = the lower of the two grounds beside it."""
    C.pwall(p, q, top, th, y0=bot)
    L = math.dist(p, q)
    with A.side(p, q):
        for s in (0, 180):
            with at(s):
                bx("sillares", -L / 2, L / 2, bot, lo + 0.9, th / 2, th / 2 + 0.15, C.STONE, "ZY")


def court_walls():
    for z0, z1, lv in COURTS:
        for W, s in ((W_WEST, 1), (W_EAST, -1)):
            za = z0 if W is W_EAST else max(z0, 139.0)
            red_wall((interp_x(W, z1), z1), (interp_x(W, za), za), lv + 5.0, lv - 4.5, lv)
    for z, half, top, lo, th in ((Z_FRONT, 13.2, L1 + 5.0, L0, 1.6), (Z_X1, 17.0, L2 + 4.5, L1, 1.3), (Z_X2, 14.2, L3 + 4.5, L2, 1.3)):
        red_wall((interp_x(W_WEST, z), z), (-half, z), top, lo - 4.5, lo, th); red_wall((half, z), (interp_x(W_EAST, z), z), top, lo - 4.5, lo, th)


def gates_and_halls():
    for z, L, W, base, lo, Hb, Hr in ((Z_FRONT, 26.0, 8.4, L1, L0, 7.6, 4.8), (Z_X2, 27.8, 6.4, L3, L2, 6.8, 4.4)):
        A.mould("sillares", C.rect(-L / 2 - 0.6, L / 2 + 0.6, z - W / 2 - 0.6, z + W / 2 + 0.6), [(0.0, lo - 3), (0.0, base)], C.STONE, top=C.STONE)
        stairs(0, z + W / 2 + 0.6, lo, base, 18.0, run=(base - lo) * 2.4)
        with at(0, 0, z):
            C.brick_gate(L, W, base, Hb, Hr, C.YELLOW, 3)
    gb = L2 + 1.5                                              # the Gate of Eminent Favour, five bays on a marble base
    C.sumeru(C.rect(-17.5, 17.5, Z_X1 - 9.3, Z_X1 + 9.3), L1, gb, top=PAVE_L)
    for s, z in ((1, Z_X1 + 9.1), (-1, Z_X1 - 9.1)):
        for a, b in ((-17.3, -6.9), (6.9, 17.3)):
            C.balustrade(*(((a, z), (b, z)) if s > 0 else ((b, z), (a, z))), gb, step=2.1, rich=True)
    for x in (-17.3, 17.3):
        C.balustrade(*(((x, Z_X1 + 9.1), (x, Z_X1 - 9.1)) if x > 0 else ((x, Z_X1 - 9.1), (x, Z_X1 + 9.1))), gb, step=2.3, rich=True)
    stairs(0, Z_X1 + 9.3, L1 + 0.12, gb, 12.6, run=5.0, ramp=3.0); stairs(0, Z_X1 - 9.3, L2 + 0.12, gb, 12.6, True, 4.0, 3.0)
    C.hall(0, Z_X1, 0, 37.2, 20.3, gb, gb + 6.4, gb + 13.2, "xieshan", plat=False, chiwen=True, detail=2, porch=3.0, bays=5, beasts=7, plaque=True)
    pb = L1 + 0.8                                              # the stele pavilion of the first court
    C.hall(39.6, 449.0, 0, 13.1, 11.9, pb, pb + 5.6, pb + 10.2, "xieshan", Lb=8.6, Db=8.0, plat=(10.4, 9.8), doors=False, detail=2, gy=L1, chiwen=True, bays=3)
    for s in (0, 180):
        with at(s, 39.6, 449.0):
            P = C.tunnel_hole(0, pb, 2.6, 3.8)
            A.flat(C.PAINT, P, C.DARK, 4.06); A.strip(C.MAR, P, C.tunnel_hole(0, pb, 3.4, 4.3), C.MARBLE, 4.1)
    for s in (-1, 1):                                          # the two silk furnaces, faced with glazed tiles
        C.hall(s * 38.0, 357.0, 0, 4.6, 3.8, L2 + 0.8, L2 + 3.4, L2 + 5.2, "xieshan", Lb=3.4, Db=2.7, plat=(4.2, 3.5), body_c=C.GREEN_T, doors=False, detail=1, gy=None)
        with at(0, s * 38.0, 357.0):
            A.flat(C.PAINT, C.tunnel_hole(0, L2 + 0.9, 0.9, 1.4), C.DARK, 1.42)


def lingen_hall():
    """The Hall of Eminent Favour, 66.6 × 29.3 m, one of the largest timber halls of China, on its three marble terraces."""
    T = [L2 + 0.12 + 1.02 * k for k in range(4)]
    rings = [TERR, offset(TERR, -2.4), offset(TERR, -4.8)]
    for k, P in enumerate(rings):
        C.sumeru(P, T[k], T[k + 1], top=PAVE_L)
        for a, b, L in A.sides(P):
            front, back = a[1] == b[1] and b[0] > a[0], a[1] == b[1] and b[0] < a[0]
            if (front and a[1] > 335) or back:                  # opened by the flights on the axis
                s = 1 if front else -1
                for p, q in ((a, (-6.9 * s, a[1])), ((6.9 * s, a[1]), b)):
                    C.balustrade(p, q, T[k + 1], step=2.5, rich=True, spout=True)
            elif front:                                         # the two side flights
                m = 36.8 if a[0] > 0 else -36.8
                C.balustrade(a, (m - 2.9, a[1]), T[k + 1], step=2.5, rich=True, spout=True); C.balustrade((m + 2.9, a[1]), b, T[k + 1], step=2.5, rich=True, spout=True)
            else:
                C.balustrade(a, b, T[k + 1], step=2.5, rich=True, spout=True)
        d = 2.4 * k
        stairs(0, 343.6 - d, T[k], T[k + 1], 12.6, run=2.3, ramp=3.4); stairs(0, 276.6 + d, T[k], T[k + 1], 12.6, True, 2.3, 3.4)
        for m in (-36.8, 36.8):
            stairs(m, 328.0 - d, T[k], T[k + 1], 4.6, run=2.3)
    hf = T[3] + 0.35
    A.mould(C.MAR, C.rect(-35.3, 35.3, HALL_Z - 16.3, HALL_Z + 16.3), [(0.0, T[3]), (0.0, hf)], C.MARBLE_D, top=C.STONE)
    C.hall(0, HALL_Z, 0, 77.9, 39.6, hf, hf + 8.0, hf + 25.0, "wudian", Lb=66.56, Db=29.31, plat=False, double=(hf + 12.0, 60.5, 23.0, hf + 14.6, 71.5, 34.0), chiwen=True, detail=2, porch=3.4, bays=9, beasts=9, plaque=True)


def lingxing_and_altar():
    z = 227.5
    with at(0, 0, z, L3):
        for s in (-1, 1):
            A.prism(C.MAR, 0.5, 0.46, -1, 7.6, C.MARBLE, 8, s * 2.9); A.prism(C.MAR, 0.62, 0.2, 7.6, 8.6, C.MARBLE * 1.04, 8, s * 2.9); C.sumeru(C.rect(s * 2.9 - 0.9, s * 2.9 + 0.9, -1.1, 1.1), 0, 1.1, top=C.MARBLE)
        for a, b, c, t in ((4.5, 5.1, C.MARBLE, 0.3), (5.1, 5.9, C.RED, 0.2), (5.9, 6.3, C.TEAL, 0.3)):
            bx(C.MAR if t == 0.3 and c is C.MARBLE else C.PAINT, -2.5, 2.5, a, b, -t, t, c, "zZyY")
        C.roof(5.6, 2.4, 6.5, 7.9, "wudian", C.YELLOW, 1, dragons=True, up=0.3)
        for s in (-1, 1):
            bx(C.PAINT, *sorted((s * 0.05, s * 2.4)), 0.12, 4.4, -0.08, 0.08, C.RED, "zZ")
    with at(0, 0, 190.0, L3 + 0.1):                            # the stone altar with its five offerings
        C.sumeru(C.rect(-4.6, 4.6, -1.6, 1.6), 0, 1.45, top=C.MARBLE)
        A.lat(C.MAR, [(0.35, 0), (0.75, 0.35), (0.8, 0.85), (0.5, 1.1), (0.55, 1.25), (0.35, 1.7), (0.0, 1.9)], C.MARBLE, 10, 0, 0, 1.45)
        for s in (-1, 1):
            A.lat(C.MAR, [(0.35, 0), (0.25, 0.3), (0.12, 0.5), (0.12, 1.2), (0.3, 1.35), (0.0, 1.5)], C.MARBLE, 8, s * 1.75, 0, 1.45); A.lat(C.MAR, [(0.3, 0), (0.5, 0.45), (0.28, 0.85), (0.4, 1.1), (0.0, 1.05)], C.MARBLE, 8, s * 3.3, 0, 1.45)


def battlement(p, q, y, step=3.0):
    """A brick parapet with merlons and their sloping caps, on the edge p → q."""
    L = math.dist(p, q)
    n = max(1, int(round(L / step)))
    with A.side(p, q):
        bx(BRK, -L / 2, L / 2, y, y + 0.75, -0.5, 0.0, BR, "zZY")
        for i in range(n):
            u = -L / 2 + L * (i + 0.5) / n
            w = L / n * 0.31
            bx(BRK, u - w, u + w, y + 0.75, y + 1.45, -0.5, 0.0, BR * 1.04, "xXzZ")
            for s, c in ((-1, 0.95), (1, 1.1)):
                A.add(BRK, [(u - w, y + 1.45, -0.25 + 0.3 * s), (u + w, y + 1.45, -0.25 + 0.3 * s), (u + w, y + 1.68, -0.25), (u - w, y + 1.68, -0.25)], BR * c, (0, 1, s))


def soul_tower():
    """Minglou: the tower with the stele of the emperor, on its great brick platform with the arched passage."""
    x0, x1, z0, z1 = PLAT
    H_ = C.tunnel_hole(0, LT, 4.4, 6.2, 9)
    for a, b, L in A.sides(C.rect(x0, x1, z0, z1)):
        with A.side(a, b):
            front = a[1] == z1 and b[1] == z1
            C.pierced(BRK, -L / 2, L / 2, LT, WT, BR, 0.0, [H_] if front else [])
            A.rect("sillares", -L / 2, L / 2, LT - 3, LT, C.STONE, 0.0)
            for a_, b_ in ((-L / 2 - 0.2, -2.7), (2.7, L / 2 + 0.2)) if front else ((-L / 2, L / 2),):
                bx("sillares", a_, b_, LT - 1, LT + 1.3, 0.0, 0.2, C.STONE * 1.1, "ZY")
            A.cornice(BRK, -L / 2 - 0.2, L / 2 + 0.2, WT - 0.5, 0.5, 0.25, BR * 1.15, 0.0)
            if front:
                C.tunnel(0, 0, LT, 4.4, 6.2, 12.0, c=BR, seg=9, jamb=C.STONE * 1.15)
                A.rect("losas", -2.2, 2.2, LT - 0.5, LT, C.STONE, 0.0); A.add("losas", [(-2.2, LT, 0), (2.2, LT, 0), (2.2, LT, -12), (-2.2, LT, -12)], C.STONE, (0, 1, 0)); A.flat(C.PAINT, H_, C.DARK, -11.9)
        if not (a[1] == z0 and b[1] == z0):
            battlement(a, b, WT)
    A.deck("losas", C.rect(x0, x1, z0, z1), WT, PAVE)
    A.mould("sillares", C.rect(-20, 20, z1 - 4, 166.0), [(0.0, L3 - 1), (0.0, LT)], C.STONE); A.deck("losas", C.rect(-20, 20, z1 - 4, 166.0), LT - 0.01, PAVE); stairs(0, 166.0, L3 + 0.12, LT, 12.0, run=2.0)
    tb = WT + 0.6
    with at(0, 0, TOWER_Z):
        C.sumeru(C.rect(-9.3, 9.3, -9.3, 9.3), WT, tb)
        for s in range(4):
            with at(90 * s):
                P = C.tunnel_hole(0, tb, 4.0, 5.2, 9)
                C.pierced(C.WALL, -7.8, 7.8, tb, tb + 6.0, C.WALL_RED, 7.8, [P]); C.tunnel(0, 7.8, tb, 4.0, 5.2, 3.0, seg=9); A.flat(C.PAINT, P, C.DARK, 5.0)
        C.body(15.6, 15.6, tb + 5.4, tb + 7.3, None, False, 2, 2.9, bays=5)
        C.skirt(21.5, 21.5, tb + 7.0, 13.6, 13.6, tb + 9.6, C.YELLOW, 2, (17.0, 17.0, tb + 7.3), beasts=5)
        yu = C.under(19.0, 19.0, tb + 11.0, tb + 17.0, "xieshan", 16.3, 16.3)
        C.body(13.6, 13.6, tb + 9.3, yu, None, False, 2, 2.7, bays=5)
        C.roof(19.0, 19.0, tb + 11.0, tb + 17.0, "xieshan", C.YELLOW, 2, dragons=True, soffit=(16.3, 16.3, yu), beasts=5); C.plaque_(tb + 10.15, 8.6, 1.5)


def baocheng():
    """The «treasure city»: the brick wall round the mound, its walkway and battlements, and the wooded mound itself."""
    ring = [tuple(p) for p in BAO]
    P = ring if ring_area(ring) < 0 else ring[::-1]
    inner = offset(ring, -4.5)
    Q = A.grow(P, 0.9)
    for i in range(len(P)):
        a, b, fa, fb = P[i], P[(i + 1) % len(P)], Q[i], Q[(i + 1) % len(P)]
        n = (-(b[1] - a[1]), b[0] - a[0])
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ga, gb = ground_out(fa[1]), ground_out(fb[1])
        f = lambda p, q, g, y: (p[0] + (q[0] - p[0]) * (y - g + 6) / (WT - g + 6), y, p[1] + (q[1] - p[1]) * (y - g + 6) / (WT - g + 6))        # noqa: E731
        A.add("sillares", [f(fa, a, ga, ga - 6), f(fb, b, gb, gb - 6), f(fb, b, gb, gb + 1.2), f(fa, a, ga, ga + 1.2)], C.STONE, (n[0], 0, n[1]))
        A.add(BRK, [f(fa, a, ga, ga + 1.2), f(fb, b, gb, gb + 1.2), (b[0], WT, b[1]), (a[0], WT, a[1])], BR, (n[0], 0, n[1]))
        if not (PLAT[0] - 1 < mid[0] < PLAT[1] + 1 and mid[1] > PLAT[2] - 6):
            battlement(a, b, WT, 3.4)
    A.deck("losas", ring, WT, PAVE, holes=[inner])
    I = inner if ring_area(inner) < 0 else inner[::-1]
    for a, b in zip(I, I[1:] + I[:1]):
        A.add(BRK, [(a[0], WT - 1, a[1]), (b[0], WT - 1, b[1]), (b[0], WT + 0.45, b[1]), (a[0], WT + 0.45, a[1])], BR * 0.95, ((b[1] - a[1]), 0, -(b[0] - a[0]))); A.add(BRK, [(a[0], WT + 0.45, a[1]), (b[0], WT + 0.45, b[1]), (b[0], WT, b[1]), (a[0], WT, a[1])], BR, (-(b[1] - a[1]), 0.1, b[0] - a[0]))
    c0 = np.mean(np.asarray(ring), 0)
    cx, cz = float(c0[0]), float(c0[1])
    ths = np.linspace(0, 2 * math.pi, 256, endpoint=False)
    Rs = np.array([_ray_radius(inner, c0, t) for t in ths]) + 0.5
    Rf = lambda t: float(np.interp(t % (2 * math.pi), np.r_[ths, 2 * math.pi], np.r_[Rs, Rs[0]]))                    # noqa: E731
    my = lambda t, th: WT - 0.9 + 5.5 * (1 - t ** 2) ** 1.2 + 2.4 * math.sin(3 * th + 1.0) * t * (1 - t)            # noqa: E731
    V, F, rings = [], [], []
    K_ = int(np.ceil(Rs.mean() / 7.0))
    for k in range(K_ + 1):
        t, n = k / K_, 1 if k == 0 else max(6, int(round(2 * math.pi * k / K_ * Rs.mean() / 7.0)))
        rings.append(list(range(len(V), len(V) + n)))
        V += [(cx + t * Rf(a) * math.sin(a), my(t, a), cz + t * Rf(a) * math.cos(a)) for a in 2 * math.pi * np.arange(n) / n]
    for a, b in zip(rings, rings[1:]):
        i = j = 0
        while i < len(a) or j < len(b):
            if j >= len(b) or (i < len(a) and len(a) > 1 and (i + 1) / len(a) < (j + 1) / len(b)):
                F.append((a[i % len(a)], b[j % len(b)], a[(i + 1) % len(a)])); i += 1
            elif j < len(b):
                F.append((a[i % len(a)], b[j % len(b)], b[(j + 1) % len(b)])); j += 1
            if len(a) == 1 and j >= len(b):
                break
    V, F = np.array(V), np.array(F)
    nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    F = F[np.linalg.norm(nn, axis=1) > 1e-5]; nn = nn[np.linalg.norm(nn, axis=1) > 1e-5]
    F[nn[:, 1] < 0] = F[nn[:, 1] < 0][:, ::-1]
    A.mesh("jardin", Mesh(V, F, np.clip(np.outer(0.7 + 0.6 * noise3(V, 0.06, 2), EARTH), 0, 1)))

    def mound_at(x, z):
        th = math.atan2(x - cx, z - cz)
        t = math.hypot(x - cx, z - cz) / Rf(th)
        return t, my(min(t, 1.0), th)
    return mound_at


def trees(mound_at):
    k = 0
    for x in np.arange(-185, 160, 10.5):
        for z in np.arange(-150, 145, 10.5):
            a, b = x + R.uniform(-3.8, 3.8), z + R.uniform(-3.8, 3.8)
            t, y = mound_at(a, b)
            if t < 0.96:
                (C.pine if R.random() < 0.45 else C.cypress)(a, b, y, R.uniform(9, 15.5), k); k += 1
    keep = [(-9, 9, 110, 520), (-24, 24, 455, 486), (28, 52, 436, 462), (-26, 26, 392, 425), (-52, 52, 258, 376), (-21, 21, 240, 262), (-14, 14, 160, 240), (-24, 24, 128, 170), (-46, 46, 470, 520)]
    for z0, z1, lv in COURTS:
        for x in np.arange(-80, 80, 10.0):
            for z in np.arange(z0 + 4, z1 - 4, 10.0):
                a, b = x + R.uniform(-3, 3), z + R.uniform(-3, 3)
                if b < 118 or not interp_x(W_WEST, b) + 5 < a < interp_x(W_EAST, b) - 5 or any(p <= a <= q and c <= b <= d for p, q, c, d in keep) or b < 150 and abs(a) < 40 or R.random() < 0.15:
                    continue
                (C.cypress if R.random() < 0.65 else C.pine)(a, b, lv, R.uniform(9, 15), k); k += 1
    q = np.random.default_rng(9)
    for _ in range(36):
        x, z, y = (q.uniform(-20, 20), q.uniform(352, 380), L2 + 0.12) if q.random() < 0.6 else (q.uniform(-30, 30), q.uniform(480, 503), 0.0)
        O.visitor(float(x), y, float(z), q)


def main():
    floors(); court_walls(); gates_and_halls(); lingen_hall(); lingxing_and_altar(); soul_tower()
    trees(baocheng())
    A.save(QID, join={"tela": "madera"})


if __name__ == "__main__":
    main()
