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
rng = np.random.default_rng(1483)

BRICK = (0.79, 0.52, 0.42)       # the red brick
BRICK_L = (0.84, 0.64, 0.55)     # brick with wide lime joints (curtains, keep)
BRICK_D = (0.62, 0.48, 0.42)     # weathered brick of the talus
LIME = (0.88, 0.80, 0.70)
STONE = (0.90, 0.88, 0.82)       # the white stone of the gun ports and the arms
TALUS = (0.58, 0.49, 0.44)
SCARP = (0.74, 0.71, 0.64)       # counterscarp (rendered)
GRASS = (0.52, 0.56, 0.32)
FLOOR_C = (0.64, 0.57, 0.47)     # gravel of the moat floor
GRAVEL = (0.78, 0.70, 0.58)
PATH = (0.80, 0.74, 0.64)
TILE = (0.70, 0.40, 0.30)
PAVING = (0.74, 0.64, 0.54)
DARK = (0.09, 0.07, 0.06)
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
B_WALK = LIZA + 2.7
B_PAR = B_WALK + 1.0
T_TOP = B_PAR + 0.7           # barrera towers: top of the drum
I_WALK = LIZA + 17.0          # inner castle
I_PAR = I_WALK + 1.0
EAVES, RIDGE = LIZA + 15.2, LIZA + 17.3
PATIO = LIZA + 0.4
K_TOP = LIZA + 32.5           # keep: top of the walls (machicolation gallery)
K_PAR = K_TOP + 1.3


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


class Face:
    """Local frame on a wall: u along it, y up, w outwards."""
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

    def slab(self, u0, u1, y0, y1, w0, w1, c):
        P = [self.P(u, y, w) for w in (w0, w1) for y in (y0, y1) for u in (u0, u1)]
        quads = [(4, 5, 7, 6), (1, 0, 2, 3), (0, 4, 6, 2), (5, 1, 3, 7), (6, 7, 3, 2), (0, 1, 5, 4)]
        V, F = [], []
        for q in quads:
            o = len(V); V += [P[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        m = Mesh(V, F, c)
        ctr = np.mean(np.array(P), 0)
        for k in range(0, len(F), 2):
            a, b, cc = (np.array(V[i]) for i in F[k])
            if np.dot(np.cross(b - a, cc - a), (a + b + cc) / 3 - ctr) < 0:
                m.f[k] = m.f[k][::-1]; m.f[k + 1] = m.f[k + 1][::-1]
        return m

    def pyramid(self, u0, u1, y, w0, w1, h, c):
        P = [self.P(u0, y, w0), self.P(u1, y, w0), self.P(u1, y, w1), self.P(u0, y, w1)]
        top = self.P((u0 + u1) / 2, y + h, (w0 + w1) / 2)
        return flip_up(Mesh(P + [top], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], c))


def edges(P):
    P = ccw(P)
    for i in range(len(P)):
        a, b = np.array(P[i], float), np.array(P[(i + 1) % len(P)], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-3:
            continue
        t = (b - a) / L
        yield a, b, L, t, np.array([t[1], -t[0]])


def arch_pts(u, y0, ys, half, seg=6):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)[1:-1]]
    return pts


def bands(y0, y1, period, lw, base=BRICK, light=BRICK_L, phase=0.0):
    cuts = []
    k = math.floor((y0 - phase) / period)
    while True:
        a = phase + k * period
        if a >= y1:
            break
        if a + lw > y0:
            cuts.append((max(a, y0), min(a + lw, y1), light))
        k += 1
    out, y = [], y0
    for a, b, c in cuts:
        if a > y + 1e-6:
            out.append((y, a, base))
        out.append((a, b, c)); y = b
    if y < y1 - 1e-6:
        out.append((y, y1, base))
    return out


def striped_walls(ring, y0, y1, period, lw, base=BRICK, light=BRICK_L, hole=False, phase=0.0):
    return merge([walls(ring, a, b, c, hole=hole) for a, b, c in bands(y0, y1, period, lw, base, light, phase)])


def parapet_ring(P, y0, y1, th, c=BRICK):
    I = offset(P, -th)
    return merge([walls(P, y0, y1, c), walls(I, y0, y1, c, hole=True), cap(P, y1, LIME, holes=[I])])


def taper(Pin, Pout, y0, y1, c, y_out=None):
    """Sloping faces from ring Pin at y0 to ring Pout at y1 (same vertex count); y_out: per-vertex y1."""
    Pin, Pout = ccw(Pin), ccw(Pout)
    V, F = [], []
    n = len(Pin)
    yo = [y1] * n if y_out is None else y_out
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(Pin[i][0], y0, Pin[i][1]), (Pin[j][0], y0, Pin[j][1]), (Pout[j][0], yo[j], Pout[j][1]), (Pout[i][0], yo[i], Pout[i][1])]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    return Mesh(V, F, c)


def torus_band(P, y0, h, d, c=BRICK_L):
    """The rounded brick band (bocel): ring d out from P, h tall, chamfered above and below."""
    O = offset(P, d)
    return merge([taper(P, O, y0, y0 + 0.3 * h, c), walls(O, y0 + 0.3 * h, y0 + 0.7 * h, c),
                  flip_up(taper(O, P, y0 + 0.7 * h, y0 + h, c))])


def merlons_poly(P, y, depth=0.6, h=1.2, step=2.4, mw=1.2, c=BRICK, minlen=0.0):
    out = []
    for a, b, L, t, n in edges(P):
        if L < minlen:
            continue
        f = Face(a, t, n)
        k = int(L / step)
        if k == 0:
            if L < mw + 0.2:
                continue
            k = 1
        for j in range(k):
            u = (j + 0.5) * L / k
            out.append(f.slab(u - mw / 2, u + mw / 2, y, y + h, -depth, 0.0, c))
            out.append(f.pyramid(u - mw / 2, u + mw / 2, y + h, -depth, 0.0, 0.35, LIME))
    return out


def merlons_circle(cx, cz, r, y, step=2.1, mw=1.0, depth=0.55, h=1.2, c=BRICK):
    n = max(4, int(round(2 * math.pi * r / step)))
    out = []
    for k in range(n):
        th = 2 * math.pi * (k + 0.5) / n
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
        out.append(f.slab(-mw / 2, mw / 2, y, y + h, -depth, 0.0, c))
        out.append(f.pyramid(-mw / 2, mw / 2, y + h, -depth, 0.0, 0.32, LIME))
    return out


def gunport(f, u, y):
    """«Cruz y orbe»: a white stone block with a vertical slit and a round hole."""
    return [f.poly([(u - 0.45, y - 0.5), (u + 0.45, y - 0.5), (u + 0.45, y + 0.5), (u - 0.45, y + 0.5)], STONE, 0.05),
            f.poly([(u - 0.05, y - 0.05), (u + 0.05, y - 0.05), (u + 0.05, y + 0.42), (u - 0.05, y + 0.42)], DARK, 0.08),
            f.poly([(u + 0.17 * math.cos(a), y - 0.2 + 0.17 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]], DARK, 0.08)]


def putlogs(P, y0, y1, dx=2.1, dy=1.9, skip=None):
    """The rows of small square putlog holes all over the plain brick walls."""
    out = []
    for a, b, L, t, n in edges(P):
        f = Face(a, t, n)
        k = int(L / dx)
        for j in range(k):
            u = (j + 0.5) * L / k
            row = 0
            y = y0 + 0.8
            while y < y1 - 0.6:
                uu = u + (0.5 * dx if row % 2 else 0.0) * (1 if u + 0.5 * dx < L - 0.4 else 0)
                p = a + t * uu
                if not (skip and skip(p[0], p[1], y)):
                    out.append(f.poly([(uu - 0.14, y - 0.14), (uu + 0.14, y - 0.14), (uu + 0.14, y + 0.14), (uu - 0.14, y + 0.14)], DARK, 0.04))
                y += dy; row += 1
    return out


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
    ([(30.007, 18.517), (31.44, 23.525), (39.633, 23.026), (37.115, 11.144), (30.301, 12.769)], LIZA + 22.0),
    ([(23.037, -11.733), (29.44, -15.937), (26.538, -20.38), (20.053, -16.117)], LIZA + 20.5),
    ([(1.789, -20.865), (2.392, -26.764), (-2.218, -27.437), (-3.26, -20.766)], LIZA + 21.0),
    ([(-20.973, -22.386), (-21.284, -28.009), (-26.301, -28.372), (-26.701, -22.819)], LIZA + 25.0),
    ([(-25.4, -22.8), (-29.842, -23.055), (-29.887, -19.48), (-25.534, -19.355)], LIZA + 23.5),
]
ROUND_T = [(-2.9, 17.6, 2.0), (14.0, 18.0, 2.0)]   # the round corbelled turrets on the north-west front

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
    out.append(cs)
    # the grass glacis up to the path, and the path
    gl = strip(top, kerb, [SC_TOP] * n, yk, GRASS)
    k = 0.88 + 0.22 * fbm(gl.v, 0.08, 5, 3)
    gl.c = np.clip(gl.c * k[:, None], 0, 1)
    out.append(gl)
    out.append(strip(kerb, apron, yk, ya, PATH))
    # the floor, running under the talus of the barrera
    fl = cap(ccw(offset(SCARP_R, -0.9)), FLOOR, FLOOR_C, holes=[ccw(offset(CORE, -1.0))])
    k = 0.9 + 0.16 * fbm(fl.v, 0.1, 9, 3)
    fl.c = np.clip(fl.c * k[:, None], 0, 1)
    out.append(fl)
    return out


# ── The barrera ──────────────────────────────────────────────────────────────
def barrera():
    out = []
    P = OUT
    foot = ccw(offset(P, 1.8))
    out.append(taper(P, foot, B_TAL, FLOOR - 0.8, TALUS))
    out.append(walls(P, B_TAL - 0.3, B_TAL, BRICK_D))
    out.append(striped_walls(P, B_TAL, B_WALK - 0.6, 1.6, 0.25))
    out.append(torus_band(P, B_WALK - 0.6, 0.6, 0.3))
    BO = ccw(offset(P, 0.3))
    out.append(parapet_ring(BO, B_WALK, B_PAR, 0.6))
    out += merlons_poly(BO, B_PAR, depth=0.6, h=1.3, step=2.7, mw=1.4, minlen=3.0)
    out.append(cap(P, B_WALK, GRAVEL, holes=[LZ]))
    out.append(walls(LZ, LIZA - 0.5, B_WALK, BRICK, hole=True))
    out.append(cap(LZ, LIZA, GRAVEL))
    gp = []
    for a, b, L, t, n in edges(P):
        if L < 7:
            continue
        f = Face(a, t, n)
        k = int(L // 7.0)
        for j in range(k):
            u = (j + 0.5) * L / k
            gp += gunport(f, u, B_WALK - 2.0)
            if j % 2 == 0:
                gp += gunport(f, u + 1.5, B_TAL - 2.5)
    out.append(merge(gp))
    return out


def round_tower(cx, cz, r, top, seg=18, merl_h=1.3):
    out = []
    R = circle(cx, cz, r, seg)
    Rf = circle(cx, cz, r + 1.4, seg)
    out.append(taper(R, Rf, B_TAL + 0.5, FLOOR - 0.8, TALUS))
    out.append(striped_walls(R, B_TAL + 0.5, top - 1.2, 1.5, 0.25, phase=0.3))
    out.append(torus_band(R, top - 1.2, 0.6, 0.3))
    out.append(walls(R, top - 0.6, top, BRICK))
    RO = circle(cx, cz, r + 0.3, seg)
    out.append(parapet_ring(RO, top, top + 0.9, 0.55))
    out.append(cap(R, top, GRAVEL))
    out += merlons_circle(cx, cz, r + 0.3, top + 0.9, step=2.2, mw=1.1, h=merl_h)
    ang = math.atan2(cz - CTR[1], cx - CTR[0])
    for k in (-1, 0, 1):
        th = ang + 0.75 * k
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
        out += gunport(f, 0.0, top - 3.2)
        out += gunport(f, 0.0, B_TAL - 1.5) if k == 0 else []
    return out


def barrera_towers():
    out = []
    for cx, cz, r in CORNERS.values():
        out += round_tower(cx, cz, r, T_TOP + 0.5)
    for cx, cz, r in TURRETS:
        out += round_tower(cx, cz, r, B_WALK + 0.3, seg=12)
    for cx, cz, r in GATE_T:
        out += round_tower(cx, cz, r, LIZA + 6.6, seg=18, merl_h=1.5)
    return out


def gate_and_bridges():
    out = []
    x0, x1, z0, z1 = -11.7, -5.8, 29.0, 33.7
    top = LIZA + 6.0
    GB = ccw([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])
    out.append(striped_walls(GB, B_WALK - 0.6, top, 1.5, 0.25))
    out.append(torus_band(GB, top - 1.0, 0.5, 0.25))
    out.append(parapet_ring(ccw(offset(GB, 0.25)), top, top + 0.8, 0.5))
    out.append(cap(GB, top, GRAVEL))
    out += merlons_poly(ccw(offset(GB, 0.25)), top + 0.8, depth=0.5, h=1.3, step=2.2, mw=1.1)
    f = Face(np.array((x0, z1)), np.array((1.0, 0.0)), np.array((0.0, 1.0)))
    L = x1 - x0
    out.append(f.poly(arch_pts(L / 2, DECK - 0.05, DECK + 2.9, 1.75, 10), BRICK_L, 0.06))
    out.append(f.poly(arch_pts(L / 2, DECK, DECK + 2.6, 1.35, 10), DOOR, 0.09))
    # the stone panel with the arms of the Catholic Monarchs (1483)
    out.append(f.poly([(L / 2 - 1.8, DECK + 4.75), (L / 2 + 1.8, DECK + 4.75), (L / 2 + 1.8, DECK + 6.0), (L / 2 - 1.8, DECK + 6.0)], STONE, 0.07))
    for du in (-1.15, 0.0, 1.15):
        out.append(f.poly([(L / 2 + du - 0.4, DECK + 5.05), (L / 2 + du + 0.4, DECK + 5.05), (L / 2 + du + 0.4, DECK + 5.75),
                           (L / 2 + du - 0.4, DECK + 5.75)], (0.80, 0.76, 0.68), 0.1))
    # the drum at the edge of the moat
    cx, cz, r = DRUM
    out.append(cyl(r, r, DECK - FLOOR + 0.8, BRICK, 20, caps=False).T(cx, FLOOR - 0.8, cz))
    out.append(cap(circle(cx, cz, r, 20), DECK, PAVING))
    out.append(parapet_ring(circle(cx, cz, r, 20), DECK, DECK + 1.0, 0.45))
    out.append(torus_band(circle(cx, cz, r, 20), DECK - 1.2, 0.4, 0.15))
    # the brick causeway from the drum to the gate
    a, b = np.array(CAUSEWAY[0]), np.array(CAUSEWAY[1])
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([t[1], -t[0]])
    hw = 1.5
    C = ccw([tuple(a + n * hw), tuple(b + n * hw), tuple(b - n * hw), tuple(a - n * hw)])
    out.append(walls(C, FLOOR - 0.8, DECK, BRICK))
    out.append(cap(C, DECK, PAVING))
    for s in (1, -1):
        pa, pb = a + n * s * hw, b + n * s * hw
        q = ccw([tuple(pa), tuple(pb), tuple(pb - n * s * 0.4), tuple(pa - n * s * 0.4)])
        out.append(walls(q, DECK, DECK + 1.0, BRICK))
        out.append(cap(q, DECK + 1.0, LIME))
    # the steel beam bridge from the path down to the drum
    a, b = np.array(BRIDGE1[0]), np.array(BRIDGE1[1])
    ya = float(G(*a)) + 0.1
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([t[1], -t[0]])
    b2 = b + t * 0.8
    hw = 1.25
    V = [(*(a + n * hw),), (*(a - n * hw),), (*(b2 - n * hw),), (*(b2 + n * hw),)]
    yy = [ya, ya, DECK + 0.05, DECK + 0.05]
    deck = Mesh([(p[0], y, p[1]) for p, y in zip(V, yy)], [(0, 1, 2), (0, 2, 3)], WOOD)
    out.append(flip_up(deck))
    for s in (1, -1):
        p0, p1 = a + n * s * (hw - 0.3), b2 + n * s * (hw - 0.3)
        out.append(tube([(p0[0], ya - 0.4, p0[1]), (p1[0], DECK - 0.35, p1[1])], 0.25, STEEL, 6))
        q0, q1 = a + n * s * hw, b2 + n * s * hw
        out.append(tube([(q0[0], ya + 1.05, q0[1]), (q1[0], DECK + 1.05, q1[1])], 0.04, STEEL, 5))
        for k in range(6):
            w = k / 5
            p = q0 + (q1 - q0) * w
            y = ya + (DECK - ya) * w
            out.append(tube([(p[0], y, p[1]), (p[0], y + 1.05, p[1])], 0.035, STEEL, 4))
    return out


# ── The inner castle ─────────────────────────────────────────────────────────
def on_keep(x, z, y=0.0):
    return -31.2 < x < -16.9 and 8.0 < z < 22.6


def inner_castle():
    out = []
    P = INNER
    out.append(striped_walls(P, LIZA - 2.0, I_WALK - 1.0, 2.0, 0.3, base=BRICK_L, light=BRICK))
    out.append(torus_band(P, I_WALK - 1.0, 0.7, 0.3))
    out.append(walls(P, I_WALK - 0.3, I_WALK, BRICK_L))
    PO = ccw(offset(P, 0.3))
    out.append(parapet_ring(PO, I_WALK, I_PAR, 0.6, BRICK_L))
    out += merlons_poly(PO, I_PAR, depth=0.6, h=1.3, step=2.6, mw=1.4, minlen=2.5, c=BRICK_L)
    out += putlogs(P, LIZA, I_WALK - 1.0, skip=lambda x, z, y: on_keep(x, z) or any(
        inside(x, z, ccw(offset(T, 0.6))) for T, _ in TOWERS))
    # the walk round the roofs, the palace ranges and the patio
    E = ROOF_R
    out.append(cap(P, I_WALK, PAVING, holes=[E]))
    out.append(walls(E, EAVES, I_WALK, BRICK, hole=True))
    Cc = list(PATIO_R)
    k0 = min(range(4), key=lambda k: math.dist(Cc[k], E[0]))
    Cc = Cc[k0:] + Cc[:k0]
    Rm = [((e[0] + c[0]) / 2, (e[1] + c[1]) / 2) for e, c in zip(E, Cc)]
    out.append(flip_up(merge([taper(E, Rm, EAVES, RIDGE, TILE), taper(Rm, Cc, RIDGE, EAVES, TILE)])))
    out.append(walls(PATIO_R, PATIO, EAVES, BRICK, hole=True))
    out.append(cap(PATIO_R, PATIO, PAVING))
    for a, b, L, t, n in edges(PATIO_R):
        f = Face(a, -t, -n)
        k = max(3, int(L / 3.2))
        for j in range(k):
            u = -(j + 0.5) * L / k
            hw = L / k * 0.33
            out.append(f.poly(arch_pts(u, PATIO, PATIO + 3.6, hw, 5), DARK, 0.05))
            out.append(f.poly(arch_pts(u, PATIO + 6.2, PATIO + 8.4, hw * 0.8, 5), DARK, 0.05))
    # a few windows and slits on the outer faces
    for a, b, L, t, n in edges(P):
        if L < 8:
            continue
        f = Face(a, t, n)
        for j in range(int(L / 9.0)):
            u = (j + 0.5) * L / int(L / 9.0)
            p = a + t * u
            if on_keep(p[0], p[1]):
                continue
            out.append(f.poly([(u - 0.12, LIZA + 6.0), (u + 0.12, LIZA + 6.0), (u + 0.12, LIZA + 7.6), (u - 0.12, LIZA + 7.6)], DARK, 0.05))
            if j % 2:
                out.append(f.poly([(u - 0.4, LIZA + 10.5), (u + 0.4, LIZA + 10.5), (u + 0.4, LIZA + 11.7), (u - 0.4, LIZA + 11.7)], DARK, 0.05))
    return out


def inner_towers():
    out = []
    for T, top in TOWERS:
        R = ccw(offset(ccw(T), 0.15))
        out.append(striped_walls(R, LIZA - 2.0, top - 1.0, 2.0, 0.3, base=BRICK_L, light=BRICK))
        out.append(torus_band(R, top - 1.0, 0.6, 0.25))
        out.append(walls(R, top - 0.4, top, BRICK_L))
        RO = ccw(offset(R, 0.25))
        out.append(parapet_ring(RO, top, top + 0.9, 0.55, BRICK_L))
        out.append(cap(R, top, PAVING))
        out += merlons_poly(RO, top + 0.9, depth=0.55, h=1.3, step=2.4, mw=1.3, c=BRICK_L)
        out += putlogs(R, I_WALK - 1.0, top - 1.2, dx=1.9)
        for a, b, L, t, n in edges(R):
            if L > 4.0:
                f = Face(a, t, n)
                out.append(f.poly([(L / 2 - 0.1, top - 5.0), (L / 2 + 0.1, top - 5.0), (L / 2 + 0.1, top - 3.6), (L / 2 - 0.1, top - 3.6)], DARK, 0.05))
    for cx, cz, r in ROUND_T:
        yb, yt = I_WALK - 7.0, I_PAR + 2.2
        cone = lathe([(0.0, yb - 2.6 * r), (0.5 * r, yb - 1.3 * r), (r, yb)], BRICK, 12)
        cone.T(cx, 0, cz)
        out.append(cone)
        R = circle(cx, cz, r, 14)
        out.append(striped_walls(R, yb, yt - 0.8, 1.6, 0.25, base=BRICK_L, light=BRICK))
        out.append(torus_band(R, yt - 0.8, 0.5, 0.2))
        out.append(walls(R, yt - 0.3, yt, BRICK_L))
        out.append(cap(R, yt, PAVING))
        out += merlons_circle(cx, cz, r, yt, step=2.0, mw=0.9, depth=0.45, h=1.1, c=BRICK_L)
    return out


# ── The keep ─────────────────────────────────────────────────────────────────
def garita(cx, cz, yb, yt, r):
    """A round garitón on a long pointed corbel, with a band and merlons."""
    out = [lathe([(0.0, yb - 3.6 * r), (0.35 * r, yb - 2.6 * r), (0.75 * r, yb - 1.2 * r), (r, yb)], BRICK_L, 12).T(cx, 0, cz)]
    out.append(lathe([(0.0, yb - 3.6 * r - 0.5), (0.12, yb - 3.6 * r + 0.1), (0.3 * r, yb - 2.8 * r)], STONE, 8).T(cx, 0, cz))
    R = circle(cx, cz, r, 12)
    out.append(striped_walls(R, yb, yt - 0.6, 1.3, 0.25, base=BRICK_L, light=BRICK))
    out.append(torus_band(R, yt - 0.6, 0.4, 0.15))
    out.append(walls(R, yt - 0.2, yt, BRICK_L))
    out.append(cap(R, yt, PAVING))
    out += merlons_circle(cx, cz, r, yt, step=1.7, mw=0.75, depth=0.4, h=1.0, c=BRICK_L)
    return out


def keep():
    out = []
    K = KEEP
    out.append(striped_walls(K, LIZA - 2.0, K_TOP - 1.0, 2.0, 0.3, base=BRICK_L, light=BRICK))
    out += putlogs(K, LIZA + 1.0, K_TOP - 2.5, dx=1.7, dy=1.7)
    # the machicolation gallery on white stone corbels, parapet and merlons
    KO = ccw(offset(K, 0.7))
    out.append(taper(K, KO, K_TOP - 1.0, K_TOP, BRICK_L))
    for a, b, L, t, n in edges(K):
        f = Face(a, t, n)
        k = int(L / 0.9)
        for j in range(1, k):
            u = j * L / k
            if u < 3.0 or u > L - 3.0:
                continue
            out.append(f.slab(u - 0.18, u + 0.18, K_TOP - 2.2, K_TOP, 0.0, 0.68, STONE))
    out.append(walls(KO, K_TOP, K_PAR, BRICK_L))
    out.append(walls(ccw(offset(KO, -0.6)), K_TOP, K_PAR, BRICK_L, hole=True))
    out.append(cap(KO, K_PAR, LIME, holes=[ccw(offset(KO, -0.6))]))
    out.append(cap(K, K_TOP, PAVING))
    out += merlons_poly(KO, K_PAR, depth=0.6, h=1.2, step=2.0, mw=1.0, c=BRICK_L)
    # eight garitones: one on each face near every corner (re-entrant angles at the corners)
    r = 1.25
    for a, b, L, t, n in edges(K):
        for u in (1.6, L - 1.6):
            p = a + t * u + n * (r - 0.2)
            out += garita(p[0], p[1], K_TOP - 4.5, K_PAR + 1.6, r)
        f = Face(a, t, n)
        out.append(f.poly([(L / 2 - 0.5, LIZA + 22.0), (L / 2 + 0.5, LIZA + 22.0), (L / 2 + 0.5, LIZA + 23.4), (L / 2 - 0.5, LIZA + 23.4)], DARK, 0.05))
        out.append(f.poly([(L / 2 - 0.9, LIZA + 23.4), (L / 2 + 0.9, LIZA + 23.4), (L / 2 + 0.9, LIZA + 24.4), (L / 2 - 0.9, LIZA + 24.4)], STONE, 0.04))
        out.append(f.poly([(L * 0.3 - 0.1, LIZA + 12.0), (L * 0.3 + 0.1, LIZA + 12.0), (L * 0.3 + 0.1, LIZA + 13.4), (L * 0.3 - 0.1, LIZA + 13.4)], DARK, 0.05))
    # the «torre caballero» in the middle of the platform, with round-arched openings
    cx, cz = (-30.6 - 17.5) / 2, (8.6 + 22.0) / 2
    C = ccw([(cx - 2.6, cz - 2.6), (cx + 2.6, cz - 2.6), (cx + 2.6, cz + 2.6), (cx - 2.6, cz + 2.6)])
    ct = K_PAR + 3.0
    out.append(walls(C, K_TOP, ct, BRICK_L))
    out.append(parapet_ring(ccw(offset(C, 0.2)), ct, ct + 0.7, 0.4, BRICK_L))
    out.append(cap(C, ct, PAVING))
    out += merlons_poly(ccw(offset(C, 0.2)), ct + 0.7, depth=0.4, h=0.9, step=1.8, mw=0.8, c=BRICK_L)
    for a, b, L, t, n in edges(C):
        f = Face(a, t, n)
        for u in (L * 0.3, L * 0.7):
            out.append(f.poly(arch_pts(u, K_PAR + 0.2, K_PAR + 1.6, 0.45, 5), DARK, 0.05))
    return out


def build():
    return [("moat", merge(moat())),
            ("barrera", merge(barrera())),
            ("barrera_towers", merge(barrera_towers())),
            ("gate_bridges", merge(gate_and_bridges())),
            ("inner_castle", merge(inner_castle())),
            ("inner_towers", merge(inner_towers())),
            ("keep", merge(keep()))]


def main():
    parts = build()
    out_dir = ROOT / "models" / QID
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in parts:
        if name != "moat":
            k = 0.95 + 0.07 * fbm(m.v, 0.12, 11, 2)
            m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.92)
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB, y0 = {Y0:.2f} m, floor {FLOOR:.2f}, liza {LIZA:.2f}")
    for name, m in named:
        print(f"  {name}: {m.tris} tris, x {m.v[:, 0].min():.1f}..{m.v[:, 0].max():.1f}, "
              f"y {m.v[:, 1].min():.1f}..{m.v[:, 1].max():.1f}, z {m.v[:, 2].min():.1f}..{m.v[:, 2].max():.1f}")


if __name__ == "__main__":
    main()
