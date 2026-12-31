"""
Castillo de la Mota (Q2969574), Medina del Campo (Valladolid) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: brick castle of the «Escuela de Valladolid» on the low hill (la Mota) at the edge of the town.
Rebuilt from about 1440 (Juan II / the Infantes de Aragón, the keep raised under Enrique IV c. 1460); the
artillery barrier (barrera) with its moat built for the Catholic Monarchs from 1476 to 1483 (date on the arms over
the gate; works attributed to Fernando de Carreño and the alarifes Abdalla and Alí de Lerma). Reddish brick, stone
only in small details (gun ports, the arms). Heavily restored in the 20th century (1904 onwards, 1939–1942: the
palace ranges round the patio are a reconstruction). Public domain.

What is modelled:
- The wide dry moat all round: flat floor, a low battered counterscarp wall and the grass glacis that rises from it
  to the path round the castle (the ring of the path), and a strip of that path.
- The barrera: battered talus rising from the moat floor, the brick wall above it with white stone gun ports
  («cruz y orbe»), a rounded band, parapet and merlons; four round corner towers, the round turrets on the fronts;
  the gate on the north-west front between two round towers, with the stone panel of the arms of the Catholic
  Monarchs over the arch; the round brick drum at the edge of the moat and the two bridges (the steel beam bridge
  from the path to the drum, the brick causeway from the drum to the gate); the liza (gravel ground inside it).
- The inner castle: tall plain brick curtains with putlog holes, a band, parapet and merlons; its towers as they
  are in OpenStreetMap and the photographs (square ones at the west, south, middle of the south-east and the big
  stepped one at the east corner; the two round corbelled turrets on the north-west front); the palace ranges under
  tile roofs round the patio, with two storeys of arcades.
- The Torre del Homenaje at the north corner: 13 m square, 38 m above the liza, with the machicolation gallery on
  stone corbels, eight round garitones on long pointed corbels (two at every corner, forming the re-entrant angles),
  merlons and the small «torre caballero» in the middle of its platform.
- Not modelled: interiors, the chapel, the patio portal, flags, the remains of the town walls, the trees.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 5415725 (the inner castle and its patio), way 49998885 (the barrera with its towers),
  ways 418064992 + 902241763 (the counterscarp of the moat), 418066998 (the path round the glacis), 902241765 /
  902241766 / 902241768 / 1369655162 (bridges, drum and causeway) — © OpenStreetMap contributors, ODbL. The keep
  square is placed from the OSM outline and the PNOA orthophoto (© IGN, CC BY 4.0).
- Heights: the keep 38 m and 13 m wide (Wikipedia); the rest measured on Wikimedia Commons photographs scaled by
  the OSM widths of the towers (±10 %): barrera merlons about 5 m above the path round the moat and 16.5 m above
  the moat floor, inner curtains about 19 m above the liza, the east tower 25 m. Ground: IGN MDT05 (terrain.json,
  tools/terrain.py): the path round the moat 737–738 m, the moat floor about 726.3 m.

Axes (docs/MODEL_SPEC.md): +Y up, the north-west front with the gate faces +Z (heading 310°, square to the
north-west front of the barrera, which runs at 40°); +X points to the south-west (220°). Origin at the centroid of
OSM relation 5415725 (the inner castle). y = 0 is the path round the moat in front of the gate (ground_at).

    python model_sources/Q2969574_castillo_de_la_mota.py   -> models/Q2969574/model.glb  (needs terrain.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, walls, offset, ring_area, fbm, write_glb  # noqa: E402
from review_ground import load_terrain  # noqa: E402

QID = "Q2969574"
HEADING = 310.0
GROUND_AT = (0.0, 64.0)
import archkit as ak  # noqa: E402

rng = np.random.default_rng(1483)

BRICK = (0.87, 0.72, 0.63)       # the red brick
BRICK_L = (0.89, 0.78, 0.70)     # brick with wide lime joints (curtains, keep)
BRICK_D = (0.80, 0.66, 0.57)     # weathered brick of the talus
LIME = (0.88, 0.80, 0.70)
STONE = (0.90, 0.88, 0.82)       # the white stone of the gun ports and the arms
TALUS = (0.80, 0.71, 0.64)
SCARP = (0.78, 0.75, 0.69)       # counterscarp (rendered)
GRASS = (0.60, 0.61, 0.42)
FLOOR_C = (0.64, 0.57, 0.47)     # gravel of the moat floor
GRAVEL = (0.78, 0.70, 0.58)
PATH = (0.80, 0.74, 0.64)
TILE = (0.74, 0.50, 0.40)
PAVING = (0.74, 0.64, 0.54)
DARK = (0.17, 0.13, 0.11)
CAP = (0.68, 0.59, 0.51)          # the weathered brick tops of the merlons
TAPIAL = (0.82, 0.78, 0.70)       # the lime concrete of the oldest walls
WOODEN = (0.44, 0.31, 0.23)
GLASS = (0.26, 0.30, 0.34)
CREAM = (0.92, 0.86, 0.70)
DOOR = (0.25, 0.17, 0.11)
STEEL = (0.30, 0.28, 0.27)
WOOD = (0.50, 0.42, 0.33)

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 310°) ───────────
BARRERA_RAW = [(-7.32, 33.486), (-5.94, 33.507), (-5.935, 34.791), (-5.732, 35.483), (-5.368, 36.072), (-4.816, 36.592), (-3.923, 36.999), (-3.11, 37.07), (-2.079, 36.795), (-1.287, 36.185), (-0.765, 35.321), (-0.605, 34.543), (-0.704, 33.665), (-1.192, 32.721), (-1.648, 32.264), (-2.044, 32.017), (-2.532, 31.815), (-2.384, 27.707), (18.907, 27.94), (18.867, 29.447), (19.101, 29.589), (19.363, 29.762), (19.758, 29.922), (20.139, 29.962), (20.47, 29.925), (20.837, 29.792), (21.188, 29.519), (21.231, 27.998), (43.673, 27.91), (43.552, 28.164), (43.226, 29.606), (43.445, 31.059), (44.176, 32.345), (45.548, 33.41), (47.243, 33.789), (48.93, 33.432), (50.308, 32.396), (51.121, 30.895), (51.256, 29.362), (50.826, 27.9), (49.868, 26.706), (48.53, 25.941), (46.999, 25.741), (45.573, 26.097), (45.064, 26.371), (37.667, 3.302), (38.252, 2.789), (38.485, 2.048), (38.466, 1.3), (38.157, 0.62), (37.764, 0.066), (37.165, -0.217), (36.537, -0.378), (36.014, -0.31), (28.724, -23.633), (28.938, -23.671), (29.736, -24.067), (30.473, -24.762), (30.891, -25.68), (30.929, -26.706), (30.58, -27.657), (29.89, -28.41), (28.871, -28.865), (27.751, -28.853), (26.751, -28.385), (26.027, -27.537), (25.549, -26.448), (25.502, -25.623), (25.469, -25.421), (-34.099, -33.519), (-33.975, -34.563), (-34.135, -35.411), (-34.75, -36.455), (-35.704, -37.194), (-36.86, -37.501), (-38.04, -37.352), (-39.07, -36.782), (-39.763, -35.95), (-40.123, -34.927), (-40.111, -33.824), (-39.711, -32.795), (-38.971, -31.964), (-37.785, -31.398), (-36.469, -31.367), (-35.58, -11.613), (-42.641, -4.685), (-43.737, -5.249), (-45.069, -5.333), (-46.146, -4.975), (-47.033, -4.252), (-47.608, -3.279), (-47.807, -2.151), (-47.601, -1.025), (-47.012, -0.046), (-45.968, 0.749), (-44.668, 1.055), (-45.844, 29.975), (-47.274, 31.088), (-48.373, 30.504), (-49.646, 30.317), (-50.886, 30.549), (-51.982, 31.196), (-52.795, 32.162), (-53.254, 33.344), (-53.294, 34.557), (-52.945, 35.715), (-52.242, 36.709), (-51.277, 37.427), (-50.117, 37.807), (-48.908, 37.797), (-47.769, 37.409), (-46.81, 36.669), (-46.126, 35.67), (-45.799, 34.435), (-45.891, 33.202), (-46.056, 32.522), (-44.316, 31.313), (-16.245, 31.282), (-16.558, 31.894), (-16.711, 32.731), (-16.596, 33.541), (-16.244, 34.272), (-15.629, 34.902), (-14.868, 35.29), (-14.04, 35.413), (-13.209, 35.262), (-12.481, 34.869), (-11.931, 34.298), (-11.477, 33.405), (-10.208, 33.431), (-8.288, 33.785)]
# the inner castle (relation 5415725, outer way 339231661), with the corner under the keep simplified
INNER_RAW = [(30.007, 18.517), (31.44, 23.525), (39.633, 23.026), (37.115, 11.144), (30.301, 12.769), (25.064, -6.448), (23.037, -11.733), (29.44, -15.937), (26.538, -20.38), (20.053, -16.117), (17.297, -17.657), (1.789, -20.865), (2.392, -26.764), (-2.218, -27.437), (-3.26, -20.766), (-20.973, -22.386), (-21.284, -28.009), (-26.301, -28.372), (-26.701, -22.819), (-29.842, -23.055), (-29.887, -19.48), (-25.534, -19.355), (-25.556, 4.601), (-25.0, 21.0), (-17.0, 21.6), (-14.509, 20.634), (-14.533, 17.685), (-4.876, 16.961), (-4.34, 19.0), (-2.715, 19.536), (-1.574, 19.168), (-0.874, 17.947), (11.968, 18.185), (12.32, 19.364), (13.714, 19.799), (14.83, 19.747), (15.901, 18.259)]
PATIO_RAW = [(-11.281, -10.783), (-11.996, 3.276), (7.757, 4.32), (8.463, -9.732)]
SCARP_A = [(-13.204, 46.206), (-16.789, 46.824), (-20.842, 44.429), (-34.797, 45.888), (-50.635, 46.952), (-58.106, 46.584), (-62.131, 44.897), (-63.302, 43.26), (-63.99, 41.697), (-64.375, 40.46), (-64.694, 39.079), (-64.275, 37.625), (-64.166, 36.148), (-64.261, 29.918), (-62.785, 14.642), (-58.73, -2.832), (-54.026, -28.828), (-61.133, -36.848), (-54.0, -39.111), (-49.989, -41.571), (-30.172, -46.41), (-0.394, -45.046), (18.677, -43.191), (25.856, -42.479), (30.223, -41.439), (34.201, -39.221), (37.934, -34.167), (42.144, -29.927), (45.88, -23.489), (51.234, 1.0), (53.282, 8.658)]
SCARP_B = [(54.547, 13.742), (58.976, 26.934), (59.354, 30.874), (58.622, 35.134), (54.746, 41.901), (50.994, 44.842), (46.291, 46.114), (30.42, 47.38), (1.256, 50.48), (-5.569, 48.86), (-7.822, 47.781)]
KERB_RAW = [(-19.115, 62.038), (-15.354, 63.773), (-11.823, 64.128), (-7.312, 64.13), (-4.528, 63.181), (-2.44, 61.833), (14.485, 61.788), (26.532, 61.908), (32.926, 61.684), (39.414, 61.589), (44.829, 60.44), (49.308, 59.367), (55.034, 57.051), (58.615, 54.701), (62.553, 51.309), (67.91, 44.631), (71.253, 37.591), (73.305, 30.88), (73.257, 23.738), (71.164, 16.751), (68.944, 10.012), (67.022, 4.835), (62.869, -5.281), (59.876, -12.648), (57.564, -18.513), (53.74, -27.857), (51.025, -32.838), (46.407, -38.929), (40.508, -45.026), (35.505, -48.327), (22.601, -52.181), (8.844, -53.976), (-35.41, -55.037), (-57.187, -52.101), (-62.899, -49.458), (-68.329, -46.288), (-72.791, -42.621), (-74.993, -38.317), (-74.646, -24.374), (-74.463, -8.503), (-75.3, 14.085), (-78.473, 33.438), (-77.759, 38.919), (-75.771, 44.52), (-72.721, 49.624), (-67.565, 53.211), (-58.058, 58.355), (-44.929, 59.281), (-33.002, 60.122), (-22.239, 60.577)]
BRIDGE1 = ((-18.927, 59.238), (-12.487, 50.102))        # steel beam bridge: path -> drum
CAUSEWAY = ((-9.6, 45.0), (-8.3, 33.6))                 # brick causeway: drum -> gate
DRUM = (-10.7, 47.9, 2.8)

# ── Terrain (IGN MDT05 via tools/terrain.py) ───────────────────────────────────
_T, _AT = load_terrain(ROOT / "models" / QID)
_H = math.radians(HEADING)


def _dtm(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float)
    e = z * math.sin(_H) + x * math.sin(_H - math.pi / 2)
    n = z * math.cos(_H) + x * math.cos(_H - math.pi / 2)
    return _AT(e, n)


Y0 = float(_dtm(*GROUND_AT))


def G(x, z):
    """Ground (bare earth) at a model point, metres above y = 0."""
    return _dtm(x, z) - Y0


# ── Levels (m above y = 0, the path in front of the gate) ──────────────────────
FLOOR = 726.3 - Y0            # the moat floor
SC_TOP = FLOOR + 4.2          # top of the counterscarp wall (the glacis rises from it)
LIZA = 737.4 - Y0
DECK = LIZA - 0.1
B_TAL = FLOOR + 7.0           # top of the talus of the barrera
B_WALK = LIZA + 3.2
B_PAR = B_WALK + 1.4
T_TOP = LIZA + 7.4            # barrera towers: their platform
I_WALK = LIZA + 15.2          # inner castle (IGN surface model: 15 m above y = 0)
I_PAR = I_WALK + 0.7
EAVES, RIDGE = LIZA + 13.6, LIZA + 15.8
PATIO = LIZA + 0.4
K_TOP = LIZA + 34.6           # keep: its platform, on the machicolation gallery
K_PAR = K_TOP + 0.9


# ── Small helpers (as in Q11845 Castillo de Coca) ──────────────────────────────
def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def fit_circle(P):
    P = np.asarray(P, float)
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(c[0]), float(c[1]), float(math.sqrt(c[2] + c[0] ** 2 + c[1] ** 2))


def line_x(a, b, c, d):
    a, b, c, d = (np.asarray(p, float) for p in (a, b, c, d))
    r, s = b - a, d - c
    cr = lambda u, v: u[0] * v[1] - u[1] * v[0]  # noqa: E731
    t = cr(c - a, s) / cr(r, s)
    return tuple(a + r * t)


def circle(cx, cz, r, n=16, a0=0.0):
    return [(cx + r * math.cos(a0 + 2 * math.pi * k / n), cz + r * math.sin(a0 + 2 * math.pi * k / n)) for k in range(n)]


def inside(x, z, P):
    ins = False
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


# ── The kit of the castle: walls, crowns, turrets ───────────────────────────
BR = "ladrillo"


def merlon(u, wd, y, h, th, w=0.0, cap=0.45, slit=False, c=BRICK):
    """A brick merlon with its weathered, flat-topped pyramid of bricks."""
    a, b = u - wd / 2, u + wd / 2
    ak.bx(BR, a, b, y, y + h, w - th, w, c, "xXzZ")
    y1, y2, o, i = y + h, y + h + cap, 0.06, 0.24
    q = [(a - o, w + o), (b + o, w + o), (b + o, w - th - o), (a - o, w - th - o)]
    p = [(a + i, w - i), (b - i, w - i), (b - i, w - th + i), (a + i, w - th + i)]
    for k, n in enumerate(((0, .7, 1), (1, .7, 0), (0, .7, -1), (-1, .7, 0))):
        j = (k + 1) % 4
        ak.add(BR, [(q[k][0], y1, q[k][1]), (q[j][0], y1, q[j][1]), (p[j][0], y2, p[j][1]), (p[k][0], y2, p[k][1])], CAP, n)
    ak.up(BR, [(x, y2, z) for x, z in p], CAP)
    if slit:
        ak.rect(BR, u - 0.06, u + 0.06, y - 0.05, y + 0.65, DARK, w + 0.03)


def bocel(u0, u1, y, h=0.45, d=0.22, c=BRICK_L):
    """The rounded band of bricks under every parapet."""
    ak.add(BR, [(u0, y, 0), (u1, y, 0), (u1 + d * .6, y + h * .35, d), (u0 - d * .6, y + h * .35, d)], c, (0, -1, 1))
    ak.rect(BR, u0 - d * .6, u1 + d * .6, y + h * .35, y + h * .7, c, d)
    ak.add(BR, [(u0 - d * .6, y + h * .7, d), (u1 + d * .6, y + h * .7, d), (u1, y + h, 0), (u0, y + h, 0)], c, (0, 1, 1))


def crown(h, walk, par, mh, wd=2.2, gap=0.8, th=0.75, ends=0.0, slits=True, cap=0.45, c=BRICK):
    """Band, parapet and merlons on top of a wall of half length h."""
    bocel(-h, h, walk - 0.35)
    if par > walk + 0.15:
        ak.rect(BR, -h, h, walk + 0.1, par, c, 0.02)
    with ak.at(180, 0, -th):
        ak.rect(BR, -h + th * .9, h - th * .9, walk - 0.05, par, BRICK_D)
    ak.up(BR, [(-h, par, 0.02), (h, par, 0.02), (h, par, -th), (-h, par, -th)], CAP)
    L = 2 * h - 2 * ends
    if L < 0.9:
        return
    n = max(1, int(round((L + gap) / (wd + gap)))); g = (L + gap) / n
    if n == 1:
        merlon(0, min(L * .7, wd), par, mh, th, 0.02, cap, slits, c); return
    for i in range(n):
        merlon(-h + ends + (g - gap) / 2 + i * g, g - gap, par, mh, th, 0.02, cap, slits, c)


def port(u, y):
    """«Cruz y orbe»: a white stone block with a slit and a round hole for the gun."""
    ak.bx("stone", u - 0.45, u + 0.45, y - 0.5, y + 0.5, 0, 0.05, STONE, "xXZY")
    ak.rect("stone", u - 0.05, u + 0.05, y - 0.05, y + 0.42, DARK, 0.08)
    ak.disc("stone", u, y - 0.2, 0.17, DARK, 0.08, 8)


def putlogs(h, y0, y1, dx=2.3, dy=1.9, skip=None, seed=1):
    """The rows of putlog holes over the plain brick, never quite in line."""
    r = np.random.default_rng(seed)
    k = max(1, int(2 * h / dx))
    row = 0
    y = y0 + 0.9
    while y < y1 - 0.5:
        for j in range(k):
            u = -h + (j + 0.5 + (0.22 if row % 2 else -0.12)) * 2 * h / k + r.uniform(-.15, .15)
            v = y + r.uniform(-.12, .12)
            if abs(u) < h - 0.25 and not (skip and skip(u, v)):
                ak.rect(BR, u - 0.13, u + 0.13, v - 0.13, v + 0.13, DARK, 0.025)
        y += dy; row += 1


def ringwall(P, y0, y1, c, mat=BR):
    for a, b, L in ak.sides(ccw(P)):
        with ak.side(a, b):
            ak.rect(mat, -L / 2, L / 2, y0, y1, c)


def talus(P, d, y0, y1, c=TALUS, mat="mamposteria"):
    """The battered foot: from the ring P at y1 out to d metres at y0."""
    P = ccw(P); Q = ccw(offset(P, d))
    for i in range(len(P)):
        a, b, e, f = P[i], P[(i + 1) % len(P)], Q[(i + 1) % len(P)], Q[i]
        if math.dist(a, b) < 0.02:
            continue
        ym = (y0 + y1) / 2
        n = (b[1] - a[1], 0.4, -(b[0] - a[0]))
        ma, mb = ((a[0] + f[0]) / 2, (a[1] + f[1]) / 2), ((b[0] + e[0]) / 2, (b[1] + e[1]) / 2)
        ctr = ((a[0] + b[0]) / 2 - (e[0] + f[0]) / 2, (a[1] + b[1]) / 2 - (e[1] + f[1]) / 2)
        n = (-ctr[0], 0.3, -ctr[1])
        ak.add(BR, [(ma[0], ym, ma[1]), (mb[0], ym, mb[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], tuple(np.array(c) * 1.05), n)
        ak.add(mat, [(f[0], y0, f[1]), (e[0], y0, e[1]), (mb[0], ym, mb[1]), (ma[0], ym, ma[1])], c, n)


def drum(cx, cz, r, y0, walk, par, mh, seg=16, nm=8, foot=None, c=BRICK_L, ports=(), skip=lambda a: False):
    """A round tower: drum, rounded band, parapet and big merlons."""
    if foot is not None:
        talus(circle(cx, cz, r, seg, math.pi / seg), 1.4, foot, y0)
    for i in range(seg):
        a = 360 / seg * i
        t = math.radians(a)
        if skip(t):
            continue
        q = r * math.tan(math.pi / seg)
        with ak.at(a, cx, cz), ak.at(0, 0, r):
            ak.rect(BR, -q, q, y0 - (0.3 if foot is not None else 0), walk - 0.3, c)
            bocel(-q, q, walk - 0.35)
            ak.rect(BR, -q, q, walk + 0.08, par, c, 0.02)
            ak.up(BR, [(-q, par, 0.02), (q, par, 0.02), (q * .8, par, -0.7), (-q * .8, par, -0.7)], CAP)
    ak.prism(BR, r - 0.7, r - 0.7, walk - 0.2, walk, PAVING, seg, cx, cz)
    for i in range(seg):                                       # the inner face of the parapet
        with ak.at(360 / seg * i + 180, cx, cz), ak.at(0, 0, -(r - 0.7)):
            q = (r - 0.7) * math.tan(math.pi / seg)
            ak.rect(BR, -q, q, walk, par, BRICK_D)
    wd = 2 * math.pi * r / nm - 0.75
    for i in range(nm):
        a = 360 / nm * (i + 0.5)
        with ak.at(a, cx, cz), ak.at(0, 0, r - 0.03):
            merlon(0, wd * .96, par, mh, 0.7, 0.0, 0.42, True, c)
    for a, y in ports:
        with ak.at(a, cx, cz), ak.at(0, 0, r):
            port(0, y)


def garita(cx, cz, r, yb, ytop, seg=10, cone=3.4, stone_ring=True, nm=5, c=BRICK_L, mh=1.0):
    """A round turret hanging on a pointed corbel of brick rings, with its collar of white stone."""
    pr = [(0.05, yb - cone), (r * .34, yb - cone * .74), (r * .62, yb - cone * .45), (r * .66, yb - cone * .43), (r * .68, yb - cone * .34),
          (r * .82, yb - cone * .30), (r * .94, yb - cone * .12), (r, yb)]
    for i, (p, q) in enumerate(zip(pr[:-1], pr[1:])):
        ak.lat("stone" if stone_ring and i == 3 else BR, [p, q], STONE if stone_ring and i in (2, 3) else (BRICK if i % 2 else c), seg, cx, cz)
    ak.lat(BR, [(r, yb), (r, ytop - 0.5), (r + .14, ytop - 0.38), (r + .14, ytop - 0.2), (r, ytop - 0.1), (r, ytop + 0.35)], c, seg, cx, cz)
    ak.prism(BR, r * .97, r * .97, ytop + 0.2, ytop + 0.34, CAP, seg, cx, cz)
    for i in range(nm):
        with ak.at(360 / nm * (i + .5), cx, cz), ak.at(0, 0, r * .97):
            merlon(0, 2 * math.pi * r / nm - 0.55, ytop + 0.3, mh, 0.42, 0.0, 0.3, True, c)


def ray_ring(P, c, n):
    """Resample a (star-shaped) ring by n rays from c: the farthest crossing of each ray."""
    P = np.asarray(P, float); c = np.asarray(c, float)
    out = []
    for k in range(n):
        th = 2 * math.pi * k / n
        d = np.array([math.cos(th), math.sin(th)])
        best = None
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            e = b - a
            den = d[0] * (-e[1]) + d[1] * e[0]
            if abs(den) < 1e-12:
                continue
            w = a - c
            t = (w[0] * (-e[1]) + w[1] * e[0]) / den
            s = (d[0] * w[1] - d[1] * w[0]) / den
            if t > 0 and -1e-9 <= s <= 1 + 1e-9 and (best is None or t > best):
                best = t
        out.append(tuple(c + d * best))
    return out


def strip(A, B, ya, yb, c):
    """Quads between two matched rings A (heights ya) and B (heights yb), facing up."""
    V, F = [], []
    n = len(A)
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(A[i][0], ya[i], A[i][1]), (A[j][0], ya[j], A[j][1]), (B[j][0], yb[j], B[j][1]), (B[i][0], yb[i], B[i][1])]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    return flip_up(Mesh(V, F, c))


# ── Plan ─────────────────────────────────────────────────────────────────────
OUT = ccw(BARRERA_RAW)


def _sel(fn):
    return [p for p in BARRERA_RAW if fn(*p)]


CORNERS = {
    "n": fit_circle(_sel(lambda x, z: x < -45.7 and z > 30.2)),
    "e": fit_circle(_sel(lambda x, z: x < -33.9 and z < -31.3)),
    "s": fit_circle(_sel(lambda x, z: x > 25.4 and z < -23.6)),
    "w": fit_circle(_sel(lambda x, z: x > 43.1 and z > 25.7)),
}
GATE_T = [fit_circle(_sel(lambda x, z: -16.8 < x < -11.4 and z > 31.6)),
          fit_circle(_sel(lambda x, z: -6.0 < x < -0.5 and z > 31.6))]
TURRETS = [fit_circle(_sel(lambda x, z: 18.8 < x < 21.3 and z > 28.0)),
           fit_circle(_sel(lambda x, z: x > 35.9 and -0.5 < z < 3.4)),
           fit_circle(_sel(lambda x, z: x < -42.6 and -5.4 < z < 1.1))]

_NWR = ((-2.384, 27.707), (43.673, 27.91))
_SW = ((45.064, 26.371), (28.724, -23.633))
_SE = ((25.469, -25.421), (-34.099, -33.519))
_NE1 = ((-36.469, -31.367), (-35.58, -11.613))
_NE2 = ((-44.668, 1.055), (-45.844, 29.975))
_NWL = ((-44.316, 31.313), (-16.245, 31.282))
CORE = ccw([line_x(*_NWR, *_SW), line_x(*_SW, *_SE), line_x(*_SE, *_NE1), (-35.58, -11.613),
            line_x((-35.58, -11.613), (-42.641, -4.685), *_NE2), line_x(*_NE2, *_NWL), (-16.245, 31.282), (-2.384, 27.707)])
LZ = ccw(offset(CORE, -4.0))                    # inner face of the barrera: the edge of the liza

INNER = ccw(INNER_RAW)
PATIO_R = ccw(PATIO_RAW)
KEEP = ccw([(-30.6, 8.6), (-17.5, 8.6), (-17.5, 22.0), (-30.6, 22.0)])
ROOF_R = ccw([(-22.5, 15.0), (26.5, 15.2), (19.5, -14.5), (-22.5, -17.0)])
TOWERS = [  # (outline, top) — the inner castle towers, outlines from OSM
    ([(30.007, 18.517), (31.44, 23.525), (39.633, 23.026), (37.115, 11.144), (30.301, 12.769)], LIZA + 17.8),
    ([(23.037, -11.733), (29.44, -15.937), (26.538, -20.38), (20.053, -16.117)], LIZA + 17.6),
    ([(1.789, -20.865), (2.392, -26.764), (-2.218, -27.437), (-3.26, -20.766)], LIZA + 18.0),
    ([(-20.973, -22.386), (-21.284, -28.009), (-26.301, -28.372), (-26.701, -22.819)], LIZA + 18.8),
    ([(-25.4, -22.8), (-29.842, -23.055), (-29.887, -19.48), (-25.534, -19.355)], LIZA + 18.4),
]
ROUND_T = [(-2.6, 17.5, 1.6), (14.0, 18.1, 1.6)]   # the round corbelled turrets on the north-west front

SCARP_R = ccw(SCARP_A + SCARP_B)
KERB = ccw(KERB_RAW)
CTR = (-3.0, 4.0)


# ── The moat ─────────────────────────────────────────────────────────────────
def moat():
    out = []
    n = 160
    top = ray_ring(SCARP_R, CTR, n)
    foot = ray_ring(ccw(offset(SCARP_R, -1.0)), CTR, n)
    kerb = ray_ring(KERB, CTR, n)
    apron = ray_ring(ccw(offset(KERB, 4.0)), CTR, n)
    yk = [float(G(x, z)) for x, z in kerb]
    ya = [float(G(x, z)) - 0.05 for x, z in apron]
    # the counterscarp: battered, rendered, from the floor to SC_TOP, facing the castle
    cs = strip(foot, top, [FLOOR - 0.5] * n, [SC_TOP] * n, SCARP)
    mm = cs.v[cs.f].mean(1)
    nn = np.cross(cs.v[cs.f[:, 1]] - cs.v[cs.f[:, 0]], cs.v[cs.f[:, 2]] - cs.v[cs.f[:, 0]])
    bad = (mm[:, 0] - CTR[0]) * nn[:, 0] + (mm[:, 2] - CTR[1]) * nn[:, 2] > 0
    cs.f[bad] = cs.f[bad][:, ::-1]
    ak.mesh("mamposteria", cs)
    # the grass glacis up to the path, and the path
    gl = strip(top, kerb, [SC_TOP] * n, yk, GRASS)
    k = 0.88 + 0.22 * fbm(gl.v, 0.08, 5, 3)
    gl.c = np.clip(gl.c * k[:, None], 0, 1)
    ak.mesh("cesped", gl)
    ak.mesh("suelo", strip(kerb, apron, yk, ya, PATH))
    # the floor, running under the talus of the barrera
    fl = cap(ccw(offset(SCARP_R, -0.9)), FLOOR, FLOOR_C, holes=[ccw(offset(CORE, -1.0))])
    k = 0.9 + 0.16 * fbm(fl.v, 0.1, 9, 3)
    fl.c = np.clip(fl.c * k[:, None], 0, 1)
    ak.mesh("suelo", fl)
    return None


# ── The barrera ──────────────────────────────────────────────────────────────
ROUNDS = list(CORNERS.values()) + TURRETS + GATE_T


def in_round(x, z, k=0.0):
    return any(math.dist((x, z), (cx, cz)) < r + k for cx, cz, r in ROUNDS)


def barrera():
    P = ccw(CORE)
    P = [p for i, p in enumerate(P) if math.dist(p, P[i - 1]) > 0.05]
    talus(P, 1.8, FLOOR - 0.8, B_TAL)
    for k, (a, b, L) in enumerate(ak.sides(P)):
        h = L / 2
        a_, b_ = np.array(a), np.array(b); t = (b_ - a_) / L
        free = [u for u in np.arange(-h, h + .01, 0.25) if not in_round(*(a_ + t * (u + h)), 0.05)]
        with ak.side(a, b):
            ak.rect(BR, -h, h, B_TAL, B_WALK - 0.3, BRICK)
            # what stands between the towers gets the crown
            runs, st = [], None
            for u in np.arange(-h, h + .26, 0.25):
                ok = any(abs(u - f) < 0.13 for f in free)
                if ok and st is None:
                    st = u
                if not ok and st is not None:
                    runs.append((st, u - .25)); st = None
            for u0, u1 in runs:
                if u1 - u0 < 1:
                    continue
                with ak.at(0, (u0 + u1) / 2, 0):
                    crown((u1 - u0) / 2, B_WALK, B_PAR, 1.25, 2.3, 0.8, 0.8)
            n = int(L // 6.5)
            for j in range(n):
                u = (j + 0.5) * L / n - h
                if not in_round(*(a_ + t * (u + h)), 0.8):
                    port(u, B_WALK - 1.7)
                    if j % 2 == 0:
                        ak.bx("stone", u + 1.1, u + 1.9, B_TAL + 0.6, B_TAL + 1.5, 0, 0.05, STONE, "xXZY"); ak.rect("stone", u + 1.45, u + 1.55, B_TAL + 0.75, B_TAL + 1.35, DARK, 0.08)
    ak.deck("suelo", P, B_WALK, GRAVEL, holes=[LZ])
    ak.deck("suelo", LZ, LIZA, GRAVEL, holes=[ccw(offset(INNER, -0.6))])
    for a, b, L in ak.sides(LZ):                               # the low inner wall with its niches, seen from the liza
        C_ = np.array(CORE); D_ = np.roll(C_, -1, 0) - C_      # (only where the offset ring does not fold over itself)
        def free(f):
            m_ = np.array(a) * (1 - f) + np.array(b) * f
            s_ = np.clip(((m_ - C_) * D_).sum(1) / np.maximum((D_ * D_).sum(1), 1e-9), 0, 1)
            return np.linalg.norm(C_ + D_ * s_[:, None] - m_, axis=1).min() > 3.93
        fs = [f for f in np.linspace(0, 1, 61) if free(f)]
        if len(fs) < 2:
            continue
        a, b = np.array(a) * (1 - fs[0]) + np.array(b) * fs[0], np.array(a) * (1 - fs[-1]) + np.array(b) * fs[-1]
        L = float(np.linalg.norm(b - a))
        with ak.side(b, a):
            n = max(1, int(L / 5.0))
            ops = [ak.op((j + .5) * L / n - L / 2, 0.9, LIZA + 0.9, LIZA + 2.2, 0.35) for j in range(n)] if L > 5 else []
            ak.wall(BR, -L / 2, L / 2, LIZA - 0.5, B_WALK, BRICK_D, 0.0, ops)
            for o in ops:
                ak.recess(BR, o, 0.5, BRICK_D, DARK); ak.band(BR, o, 0.25, BRICK, 0.05)


def barrera_towers():
    for cx, cz, r in CORNERS.values():
        a = math.degrees(math.atan2(cx - CTR[0], cz - CTR[1]))
        drum(cx, cz, r, B_TAL + .5, T_TOP, T_TOP + 1.2, 1.4, foot=FLOOR - .8, ports=[(a + d, B_WALK - 1.7) for d in (-50, 0, 50)] + [(a, T_TOP - 1.6)])
    for cx, cz, r in TURRETS:
        drum(cx, cz, r, B_TAL + .5, B_WALK + .1, B_PAR + .1, 1.25, seg=12, nm=max(4, int(2 * math.pi * r / 2.4)), foot=FLOOR - .8)
    for cx, cz, r in GATE_T:
        drum(cx, cz, r, B_TAL + .5, LIZA + 7.6, LIZA + 8.9, 1.45, seg=16, nm=7, foot=FLOOR - .8, ports=[(d, B_WALK - 1.9) for d in (-35, 35)])


def gate_and_bridges():
    x0, x1, z1 = -11.7, -5.8, 33.7
    xm, h, top = (x0 + x1) / 2, (x1 - x0) / 2, LIZA + 7.1
    with ak.at(0, xm, z1):                                     # the gate between its two towers
        o = ak.op(0, 2.7, DECK, DECK + 2.7, 1.35)
        ak.wall(BR, -h, h, FLOOR, top - .3, BRICK_L, 0.0, [o], n=6)
        ak.recess(BR, o, 0.6, BRICK, DOOR, pmat="madera", n=6)
        for r_, d in ((0.35, 0.1), (0.75, 0.2)):
            ak.band(BR, ak.op(0, 2.7 + 2 * r_ - .4, DECK, DECK + 2.5 + r_, 1.15 + r_), 0.22, BRICK if d > .15 else BRICK_L, d, n=6)
        for i in range(4):
            for j in range(5):
                ak.rect("hierro", -0.9 + i * .6 - .05, -0.9 + i * .6 + .05, DECK + .3 + j * .45, DECK + .4 + j * .45, (0.3, .28, .27), -0.56)
        ak.bx("marmol", -1.9, 1.9, DECK + 4.4, DECK + 6.1, 0, 0.12, STONE, "xXZYy")                    # the arms of the Catholic Monarchs, 1483
        ak.bx("marmol", -2.0, 2.0, DECK + 6.1, DECK + 6.25, 0, 0.25, STONE, "xXZYy")
        ak.flat("marmol", [(-.55, DECK + 4.8), (0, DECK + 4.55), (.55, DECK + 4.8), (.55, DECK + 5.8), (-.55, DECK + 5.8)], (0.78, .75, .69), 0.2)
        for q in (-1.25, 1.25):
            ak.disc("marmol", q, DECK + 5.25, 0.42, (0.80, .77, .71), 0.18, 10)
        crown(h, top, top + 1.1, 1.2, 1.7, .8, .7)
        ak.up("suelo", [(-h, top, 0), (h, top, 0), (h, top, -4.7), (-h, top, -4.7)], PAVING)
        for i, c in enumerate(((0.80, 0.18, .16), (0.86, .20, .16), (.58, .16, .34))):                 # three flags over the gate
            u = -1.9 + 1.9 * i
            ak.prism("hierro", .04, .04, top, top + 5.2, (.75, .75, .74), 5, u, -2.0)
            ak.add("tela", [(u, top + 3.2, -2.0), (u + .55, top + 2.9, -1.8), (u + .5, top + 4.9, -1.8), (u, top + 5.1, -2.0)], c, (0, 0, 1))
            ak.add("tela", [(u, top + 3.2, -2.03), (u + .55, top + 2.9, -1.83), (u + .5, top + 4.9, -1.83), (u, top + 5.1, -2.03)], c, (0, 0, -1))
            if i == 1:
                ak.add("tela", [(u, top + 3.75, -1.96), (u + .55, top + 3.45, -1.76), (u + .52, top + 4.35, -1.76), (u, top + 4.6, -1.96)], (.90, .72, .22), (0, 0, 1))
    with ak.at(180, xm, z1 - 4.7):
        o = ak.op(0, 2.6, LIZA, LIZA + 3.0, 1.3)
        ak.wall(BR, -h, h, LIZA, top, BRICK_L, 0.0, [o]); ak.recess(BR, o, 1.0, BRICK, DARK)
    # the drum at the edge of the moat
    cx, cz, r = DRUM
    ak.prism(BR, r, r, FLOOR - .8, DECK, BRICK, 18, cx, cz); ak.prism("suelo", r, r, DECK, DECK + .02, PAVING, 18, cx, cz)
    ak.lat(BR, [(r, DECK - 1.2), (r + .18, DECK - 1.0), (r, DECK - .8)], BRICK_L, 18, cx, cz)
    a, b = np.array(CAUSEWAY[0]), np.array(CAUSEWAY[1])
    a1, b1 = np.array(BRIDGE1[0]), np.array(BRIDGE1[1])
    gaps = [math.atan2(*(b - np.array([cx, cz]))), math.atan2(*(a1 - np.array([cx, cz])))]
    for i in range(18):
        t = 2 * math.pi * i / 18
        if any(abs((t - g + math.pi) % (2 * math.pi) - math.pi) < .5 for g in gaps):
            continue
        with ak.at(math.degrees(t), cx, cz), ak.at(0, 0, r):
            q = r * math.tan(math.pi / 18)
            ak.bx(BR, -q, q, DECK, DECK + 1.0, -.4, 0, BRICK_L, "zZY"); ak.bx("stone", -q, q, DECK + 1.0, DECK + 1.12, -.46, .06, STONE, "zZYy")
    # the brick causeway from the drum to the gate, on its arch
    t = (b - a) / np.linalg.norm(b - a); n = np.array([-t[1], t[0]]); hw = 1.5; L = math.dist(a, b)
    for s in (1, -1):
        p, q = (a + n * hw * s, b + n * hw * s)
        nx = n * s
        if (q - p)[0] * nx[1] - (q - p)[1] * nx[0] < 0:
            p, q = q, p
        with ak.side(tuple(p), tuple(q)):
            o = ak.op(0, 4.6, FLOOR, FLOOR + 6.4, 2.3)
            ak.wall(BR, -L / 2, L / 2, FLOOR - .8, DECK + 1.0, BRICK, 0.0, [o], n=6); ak.recess(BR, o, 1.5, BRICK_D, DARK, pane=False, n=6)
            ak.band(BR, o, .4, BRICK_L, .06, n=6)
            ak.bx("stone", -L / 2, L / 2, DECK + 1.0, DECK + 1.12, -.46, .06, STONE, "zZYy")
            with ak.at(180, 0, -.4):
                ak.rect(BR, -L / 2, L / 2, DECK, DECK + 1.0, BRICK)
    ak.up("suelo", [(p[0], DECK, p[1]) for p in (a + n * hw, a - n * hw, b - n * hw, b + n * hw)], PAVING)
    # the steel beam bridge from the path down to the drum
    a, b = a1, b1
    ya = float(G(*a)) + 0.1
    t = (b - a) / np.linalg.norm(b - a); n = np.array([t[1], -t[0]]); b2 = b + t * 0.8; hw = 1.25
    ak.up("madera", [(p[0], y, p[1]) for p, y in zip((a + n * hw, a - n * hw, b2 - n * hw, b2 + n * hw), (ya, ya, DECK + .05, DECK + .05))], WOOD)
    for s in (1, -1):
        p0, p1 = a + n * s * (hw - .1), b2 + n * s * (hw - .1)
        for yy, h_, th in ((-.42, .36, .12), (1.02, .06, .03), (.68, .05, .025), (.34, .05, .025)):
            for w in (th, -th):
                k = n * w
                ak.add("steel", [(p0[0] + k[0], ya + yy, p0[1] + k[1]), (p1[0] + k[0], DECK + yy, p1[1] + k[1]), (p1[0] + k[0], DECK + yy + h_, p1[1] + k[1]), (p0[0] + k[0], ya + yy + h_, p0[1] + k[1])], (.72, .73, .74), (k[0], 0, k[1]))
        for k in range(8):
            p = p0 + (p1 - p0) * k / 7
            y = ya + (DECK - ya) * k / 7
            ak.prism("steel", .035, .035, y - .1, y + 1.06, (.72, .73, .74), 4, *p)


# ── The inner castle ─────────────────────────────────────────────────────────
def on_keep(x, z):
    return -31.2 < x < -16.9 and 8.0 < z < 22.6


def in_tower(x, z):
    return any(inside(x, z, ccw(offset(ccw(T), 0.35))) for T, _ in TOWERS)


def grille(o, frame=BRICK, mat=BR):
    """A square barred window under a brick lintel."""
    ak.recess(mat, o, 0.45, BRICK_D, GLASS, pmat="glass"); ak.band(mat, o, 0.28, frame, 0.05, foot=True)
    u, w, y0, y1 = o[:4]
    for k in range(1, 4):
        ak.rect("hierro", u - w / 2 + k * w / 4 - .03, u - w / 2 + k * w / 4 + .03, y0, y1, DARK, -.1)
    ak.rect("hierro", u - w / 2, u + w / 2, (y0 + y1) / 2 - .03, (y0 + y1) / 2 + .03, DARK, -.09)


def inner_castle():
    P = INNER
    for k, (a, b, L) in enumerate(ak.sides(P)):
        h = L / 2
        a_, b_ = np.array(a), np.array(b); t = (b_ - a_) / L
        at_ = lambda u: a_ + t * (u + h)                       # noqa: E731,B023
        m = at_(0)
        if in_tower(*m) or on_keep(*m) and on_keep(*a_) and on_keep(*b_):
            continue
        nw = b_[0] > a_[0] and abs(t[1]) < .3 and m[1] > 12     # the front over the gate
        old = m[0] < -20 or m[1] < -10                         # the oldest walls: lime concrete below, brick above
        ops = []
        if L > 7:
            for j in range(int(L // 8)):
                u = (j + .5) * L / int(L // 8) - h
                if not in_tower(*at_(u)) and not on_keep(*at_(u)):
                    ops.append(ak.op(u, 1.2, LIZA + 9.2, LIZA + 10.7, 0) if nw or j % 2 else ak.op(u, 0.22, LIZA + 6.0, LIZA + 7.5, 0))
        with ak.side(a, b):
            if old:
                ym = LIZA + 7.0
                ak.wall("mamposteria", -h, h, LIZA - 1.5, ym, TAPIAL, 0.02, [])
                ops = [o for o in ops if o[2] > ym]
            ak.wall(BR, -h, h, LIZA + 7.0 if old else LIZA - 1.5, I_WALK - .3, BRICK_L, 0.0, ops)
            for o in ops:
                grille(o) if o[1] > 1 else ak.recess(BR, o, .4, BRICK_D, DARK)
            putlogs(h, LIZA + (7.0 if old else .5), I_WALK - .6, 2.4, 2.0, lambda u, y: on_keep(*at_(u)) or in_tower(*at_(u)) or any(abs(u - o[0]) < o[1] / 2 + .4 and o[2] - .5 < y < o[3] + .5 for o in ops), k)
            # the crown, but for what the keep and the towers cover
            us = np.arange(-h, h + .01, .25)
            ok = [not (on_keep(*at_(u)) or in_tower(*at_(u))) for u in us]
            st = None
            for u, q in list(zip(us, ok)) + [(h + .25, False)]:
                if q and st is None:
                    st = u
                if not q and st is not None:
                    if u - st > 1:
                        with ak.at(0, (st + u - .25) / 2, 0):
                            crown((u - .25 - st) / 2, I_WALK, I_PAR, 1.15, 1.7, .75, .7, c=BRICK_L)
                    st = None
    E = ROOF_R
    ak.deck("suelo", P, I_WALK, PAVING, holes=[E])
    for a, b, L in ak.sides(E):
        with ak.side(b, a):
            ak.rect(BR, -L / 2, L / 2, EAVES, I_WALK, BRICK)
    Cc = list(ccw(PATIO_R))
    k0 = min(range(4), key=lambda k: math.dist(Cc[k], E[0]))
    Cc = Cc[k0:] + Cc[:k0]
    Rm = [((e[0] + c[0]) / 2, (e[1] + c[1]) / 2) for e, c in zip(E, Cc)]
    for i in range(4):
        j = (i + 1) % 4
        for A, B_, ya, yb in ((E, Rm, EAVES, RIDGE), (Rm, Cc, RIDGE, EAVES - 1.1)):
            ak.up("teja", [(A[i][0], ya, A[i][1]), (A[j][0], ya, A[j][1]), (B_[j][0], yb, B_[j][1]), (B_[i][0], yb, B_[i][1])], TILE)
    patio()


def patio():
    """The courtyard of the palace: pointed brick arches below, a gallery with wooden rails above, windows over it."""
    ak.deck("empedrado", PATIO_R, PATIO, (0.74, 0.70, 0.64))
    y1, y2, y3 = PATIO + 5.2, PATIO + 9.3, EAVES - 1.1
    for a, b, L in ak.sides(ccw(PATIO_R)):
        with ak.side(b, a):
            h = L / 2
            n = max(3, int(round(L / 3.6))); g = L / n
            lo = [ak.op(-h + (i + .5) * g, g - .9, PATIO + .2, PATIO + 4.3, None) for i in range(n)]
            ak.wall(BR, -h, h, PATIO, y1, BRICK_L, 0.0, lo, n=4)
            for i, o in enumerate(lo):
                ak.recess(BR, o, .6, BRICK, CREAM, pane=False, n=4); ak.band(BR, o, .32, BRICK, .05, n=4)
            ak.rect("plaster", -h, h, PATIO, y2, CREAM, -2.4)
            ak.add("madera", [(-h, y1 - .1, 0), (h, y1 - .1, 0), (h, y1 - .1, -2.4), (-h, y1 - .1, -2.4)], WOODEN, (0, -1, 0))
            ak.up("suelo", [(-h, y1, 0), (h, y1, 0), (h, y1, -2.4), (-h, y1, -2.4)], PAVING)
            for i in range(n + 1):
                u = -h + i * g
                ak.bx(BR, u - .4, u + .4, PATIO, y2, -.6, .08, BRICK_L, "xXzZ")
            for i in range(n):
                u = -h + (i + .5) * g
                with ak.at(0, 0, 0):
                    ak.balustrade("madera", u - g / 2 + .4, u + g / 2 - .4, y1, 1.0, WOODEN, -.12, .3, .06)
                ak.rect("madera", u - .6, u + .6, y1, y1 + 2.4, WOODEN, -2.34); ak.rect("glass", u - .45, u + .45, y1 + .8, y1 + 2.25, GLASS, -2.3)
                ak.flat("glass", ak.shape(ak.op(u, .9, PATIO + 1.2, PATIO + 3.0, .45)), GLASS, -2.33)
            ak.bx("madera", -h, h, y2 - .35, y2, -.45, .12, WOODEN, "ZYy")
            ops = [ak.op(-h + (i + .5) * g, 1.1, y2 + .9, y2 + 2.2, 0) for i in range(n)] if y3 - y2 > 2.4 else []
            ak.add("teja", [(-h, y2 - .02, .5), (h, y2 - .02, .5), (h, y2 + .5, -.4), (-h, y2 + .5, -.4)], TILE, (0, 1, .2))
            ak.wall(BR, -h, h, y2, y3, BRICK_L, -.4, ops)
            for o in ops:
                ak.recess(BR, o, .3, BRICK, GLASS, -.4, pmat="glass")
            ak.bx("madera", -h, h, y3 - .2, y3 + .02, -.4, .35, WOODEN, "ZYy")


def inner_towers():
    for k, (T, top) in enumerate(TOWERS):
        R = ccw(offset(ccw(T), 0.12))
        for a, b, L in ak.sides(R):
            h = L / 2
            with ak.side(a, b):
                old = k in (2, 3, 4)
                ym = LIZA + 7.0
                if old:
                    ak.rect("mamposteria", -h, h, LIZA - 1.5, ym, TAPIAL, 0.02)
                ops = [ak.op(0.3, .22, top - 5.2, top - 3.7, 0)] if L > 4 else []
                ak.wall(BR, -h, h, ym if old else LIZA - 1.5, top - .3, BRICK_L, 0.0, ops)
                for o in ops:
                    ak.recess(BR, o, .4, BRICK_D, DARK)
                putlogs(h, ym if old else LIZA + .5, top - .6, 2.1, 1.9, lambda u, y: any(abs(u - o[0]) < .5 and o[2] - .3 < y < o[3] + .3 for o in ops), 40 + k)
                crown(h, top, top + .8, 1.2, 1.7, .7, .7, c=BRICK_L)
        ak.deck("suelo", R, top, PAVING)
    garita(35.6, 23.5, 1.7, LIZA + 13.4, TOWERS[0][1] + .8, seg=12, cone=2.6, stone_ring=False, mh=1.2)
    for cx, cz, r in ROUND_T:                                  # the two round turrets on the north-west front
        garita(cx, cz, r, LIZA + 8.6, I_WALK + 1.4, seg=12, cone=2.4, stone_ring=False, mh=1.15)


# ── The keep ─────────────────────────────────────────────────────────────────
def keep():
    yc = K_TOP - 1.5                                           # foot of the stone corbels
    for i, (a, b, L) in enumerate(ak.sides(KEEP)):
        h = L / 2
        with ak.side(a, b):
            w = ak.op(0.0, 1.15, LIZA + 24.2, LIZA + 25.8, 0)
            slit = ak.op(-h * .1, .3, LIZA + 7.8, LIZA + 9.2, 0)
            half = i in (1, 3)                                 # on two faces half of the wall stands out a little
            ak.wall(BR, -h, h, LIZA - 1.5, yc + .2, BRICK_L, 0.0, [w, slit])
            if half:
                ak.bx(BR, 1.2, h, LIZA + 13.0, yc - .4, 0.0, .38, BRICK_L, "xXZYy")
            grille(w); ak.recess(BR, slit, .5, BRICK_D, DARK)
            ak.bx("stone", -1.0, 1.0, w[3], w[3] + .3, 0, .06, STONE, "xXZYy")
            for j in range(9):                                 # the fan of bricks over the window
                t = math.pi * (j + .5) / 9
                ak.bar("stone", (.35 * math.cos(t), w[3] + .35 + .1 * math.sin(t)), (1.05 * math.cos(t), w[3] + .35 + .95 * math.sin(t)), .16, BRICK_L if j % 2 else STONE, .05)
            putlogs(h, LIZA + .5, yc - .8, 1.9, 1.75, lambda u, y: abs(u) < 1.4 and w[2] - .5 < y < w[3] + 1.6 or half and 1.0 < u < h and y > LIZA + 12.8, 60 + i)
            if half:
                with ak.at(0, (1.2 + h) / 2, .38):
                    putlogs((h - 1.2) / 2, LIZA + 13.4, yc - 1.0, 1.9, 1.75, None, 70 + i)
            # machicolation: long white stone corbels, open between, the parapet on them
            g0 = h - 3.1
            n = 9
            for j in range(n + 1):
                u = -g0 + 2 * g0 * j / n
                for y, d in ((yc, .3), (yc + .5, .62), (yc + 1.0, .95)):
                    ak.bx("stone", u - .2, u + .2, y, y + .5, 0, d, STONE, "xXZy")
            ak.rect(BR, -h, h, yc + .2, K_TOP, DARK, -.02)
            ak.bx(BR, -h, h, K_TOP - .02, K_PAR, .95 - .55, .95, BRICK_L, "zZYy")
            with ak.at(0, 0, .95):
                gap, wd = .7, 1.2
                m = 5
                for j in range(m):
                    merlon(-g0 + .1 + (j + .5) * (2 * g0 - .2) / m, (2 * g0 - .2) / m - gap, K_PAR, 1.05, .55, 0, .3, True, BRICK_L)
            for q in (-1, 1):                                  # a pair of round turrets at every corner
                garita(q * (h - 1.55), 0.95, 1.55, K_TOP - .7, K_TOP + 1.9, cone=4.4, mh=1.15)
            ak.up("suelo", [(-h, K_TOP, .5), (h, K_TOP, .5), (h, K_TOP, -.1), (-h, K_TOP, -.1)], PAVING)
    ak.deck("suelo", KEEP, K_TOP, PAVING)
    # what is left of the turret that stood on the platform: a tall broken corner of wall
    with ak.at(0, -26.6, 15.3):
        ak.slab(BR, [(-1.6, K_TOP), (1.8, K_TOP), (1.6, K_TOP + 1.8), (.6, K_TOP + 2.9), (-.2, K_TOP + 4.4), (-1.6, K_TOP + 5.2)], -.45, .45, BRICK_L)
        with ak.at(90, -1.15, -1.8):
            ak.slab(BR, [(-1.8, K_TOP), (1.8, K_TOP), (1.8, K_TOP + 2.2), (.4, K_TOP + 3.4), (-1.6, K_TOP + 5.2)], -.45, .45, BRICK_L)
    ak.prism("hierro", .06, .05, K_TOP, K_TOP + 7.0, (.7, .7, .7), 5, -19.0, 18.0)


def main():
    moat()
    barrera()
    barrera_towers()
    gate_and_bridges()
    inner_castle()
    inner_towers()
    keep()
    ak.save(QID, None, vary=0.12, freq=0.10)


if __name__ == "__main__":
    main()
