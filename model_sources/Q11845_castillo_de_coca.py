"""
Castillo de Coca (Q11845), Coca (Segovia) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Gothic-Mudéjar brick castle raised for the Fonseca family (royal licence 1453 to Alonso de Fonseca y
Ulloa; built mostly by his nephew Alonso de Fonseca y Avellaneda from 1473, practically finished in 1493). Brick
with lime courses and light stone for the arrow slits. Restored 1956–1958 for the forestry school (Escuela de
Capacitación Forestal) that still uses it. Public domain.

What is modelled:
- The wide, deep dry moat all round: its grassy floor follows the real ground (IGN MDT05), the battered brick
  counterscarp with a low coping wall on top and a strip of the ground outside it, at the level of the ground around.
- The outer enclosure (barrera): a battered brick talus rising from the moat floor, the brick wall above it with
  light lime courses, a projecting band, parapet and pinnacle merlons; the four big round corner towers, banded,
  each crowned by a ring of garitones (round turrets hanging on pointed corbels); the semicircular turrets along
  the fronts (the two by the east gate among them); the gate on the east front and the brick bridge over the moat
  to the street; the liza (the gravel ground between both enclosures).
- The inner castle: battered base, tall brick curtains with lime courses, a diamond (saw-tooth) frieze under the
  parapet, merlons, garitones along the fronts; the three octagonal corner towers wrapped in garitones; the round
  turret in the middle of the south front; the square keep (Torre del Homenaje) at the north-east corner with its
  four round corner turrets, a diamond frieze and garitones; the palace ranges round the patio de armas under tile
  roofs; the patio with two storeys of arcades (dark openings).
- Not modelled: interiors, the galleries in detail, coats of arms, the pine woods and the town round it.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 1732024 (outer way 47659165 = the outer enclosure with its towers; inner way
  128200861 = the patio), way 861174133 (Torre del Homenaje) and the counterscarp of the moat, ways 101816369 and
  1343439973 "Foso Castillo de Coca" (© OpenStreetMap contributors, ODbL). A small cross wall that the outer way
  takes in at the south-east is left out. The inner castle (not in OSM) is placed from the PNOA orthophoto
  (© IGN, CC BY 4.0) fitted to the OSM towers: corner towers at about (-23, -19.4), (-19.4, 17.5), (22.5, 17.5).
- Heights: no published figures; measured on Wikimedia Commons photographs of the south front from the park,
  scaled by the 77 m of the outer enclosure (±10 %): outer merlons 9 m above the park, inner merlons 19.5 m above it,
  inner towers 21 m; the keep about 26–29 m (least certain). Ground: IGN MDT05 (terrain.json, tools/terrain.py):
  moat floor 766–775 m, park on the south 778 m, the street on the east 782 m. y = 0 is the moat floor in front of
  the south front (767.0 m); the liza is taken at +13 m.

Axes (docs/MODEL_SPEC.md): +Y up, the south front (towards the park, the classic view) faces +Z (heading 181.5°,
perpendicular to the south wall of the outer enclosure, which runs at 91.5°); +X points east (91.5°), to the
entrance bridge. Origin at the centroid of OSM relation 1732024 (the outer enclosure).

    python model_sources/Q11845_castillo_de_coca.py   -> models/Q11845/model.glb  (needs models/Q11845/terrain.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, cyl, cap, walls, offset, ring_area, triangulate, fbm, sstep, write_glb  # noqa: E402
from review_ground import load_terrain  # noqa: E402

QID = "Q11845"
HEADING = 181.5
GROUND_AT = (0.0, 46.0)

BRICK = (0.80, 0.63, 0.50)       # sandy pink brick with its lime joints
BRICK_D = (0.66, 0.49, 0.38)     # the same in the shade of arcades and passages
DARK_B = (0.27, 0.19, 0.15)
LIME = (0.87, 0.77, 0.64)        # the wide light courses
LIME_D = (0.82, 0.70, 0.56)
PLASTER = (0.86, 0.75, 0.61)     # the smooth shafts of the garitones
FLUTE = (0.72, 0.53, 0.41)       # fluted brick of parapets and merlons
CAP, CAP_D = (0.56, 0.50, 0.41), (0.47, 0.42, 0.35)       # weathered stepped tops
STONE, STONE_D = (0.92, 0.89, 0.82), (0.74, 0.70, 0.62)
TALUS, TALUS_W, TALUS_G = (0.62, 0.52, 0.43), (0.76, 0.60, 0.47), (0.52, 0.48, 0.42)
GRASS, GRASS_D = (0.49, 0.53, 0.30), (0.36, 0.44, 0.22)
GRAVEL = (0.74, 0.70, 0.63)
COPING = (0.84, 0.81, 0.74)
FLOOR_W = (0.80, 0.76, 0.68)
PAVING, FLAT_C = (0.67, 0.63, 0.57), (0.52, 0.49, 0.42)
TILE, TILE_D = (0.63, 0.43, 0.34), (0.50, 0.30, 0.22)
PATIO_C = (0.80, 0.57, 0.45)
RUBBLE, ASHLAR = (0.60, 0.53, 0.43), (0.78, 0.69, 0.53)
DARK, DOOR = (0.10, 0.08, 0.07), (0.26, 0.18, 0.12)
IRON, CYPRESS = (0.16, 0.16, 0.17), (0.13, 0.24, 0.12)
FLAG_R, FLAG_Y = (0.72, 0.10, 0.12), (0.95, 0.74, 0.12)

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 181.5°) ─────────
OUT_RAW = [[-29.804, -29.082], [-30.126, -27.918], [-19.473, -28.908], [-18.535, -28.988], [-18.399, -29.881], [-17.773, -30.642], [-16.803, -30.767], [-15.755, -30.45], [-15.413, -29.548], [-5.99, -30.772], [-5.908, -31.474], [-5.395, -32.377], [-4.112, -33.032], [-2.848, -32.832], [-2.068, -32.186], [-1.657, -31.241], [10.747, -32.955], [11.213, -33.745], [11.649, -34.1], [12.2, -34.17], [13.07, -33.949], [13.631, -33.341], [23.022, -34.809], [22.813, -36.404], [23.145, -38.434], [24.21, -40.395], [25.875, -41.85], [27.759, -42.61], [30.443, -42.647], [32.528, -41.824], [34.595, -39.756], [35.47, -37.435], [35.284, -34.619], [34.027, -32.32], [33.332, -31.624], [31.573, -30.556], [29.529, -30.103], [31.314, -13.196], [32.014, -13.381], [32.736, -13.367], [33.429, -13.163], [34.043, -12.779], [34.518, -12.258], [34.854, -11.633], [35.006, -10.938], [34.966, -10.237], [34.765, -9.587], [34.394, -9.011], [33.977, -8.6], [33.49, -8.298], [33.615, -6.08], [33.869, -4.398], [34.4, -4.278], [34.901, -4.058], [35.595, -3.487], [36.068, -2.722], [36.259, -1.849], [36.157, -0.958], [35.742, -0.114], [35.055, 0.537], [34.192, 0.916], [34.918, 11.64], [36.8, 12.712], [37.095, 15.338], [27.924, 17.511], [28.137, 18.927], [31.909, 19.117], [33.132, 20.652], [34.874, 20.551], [35.731, 24.772], [31.383, 31.407], [32.332, 32.06], [33.197, 33.082], [33.825, 34.632], [33.854, 36.375], [33.235, 38.024], [31.937, 39.425], [30.187, 40.193], [27.895, 40.12], [26.143, 39.199], [24.884, 37.554], [24.476, 36.099], [24.585, 34.485], [25.517, 32.605], [15.845, 32.592], [15.486, 33.945], [14.356, 34.064], [13.464, 33.643], [12.655, 32.531], [3.229, 32.333], [3.026, 34.172], [1.968, 35.421], [0.269, 35.588], [-0.781, 34.905], [-1.499, 33.09], [-2.627, 32.32], [-13.136, 32.395], [-13.41, 33.48], [-14.872, 34.007], [-16.23, 33.421], [-16.913, 32.327], [-27.156, 32.318], [-26.834, 33.398], [-26.922, 35.489], [-27.733, 37.188], [-29.085, 38.434], [-30.979, 39.128], [-32.818, 39.054], [-34.593, 38.245], [-35.756, 37.076], [-36.551, 35.219], [-36.566, 33.375], [-35.954, 31.748], [-34.757, 30.384], [-33.043, 29.517], [-32.217, 29.351], [-30.874, 29.393], [-32.17, 18.973], [-33.669, 17.468], [-32.666, 15.087], [-33.582, 6.356], [-34.961, 6.237], [-35.889, 5.717], [-36.201, 4.725], [-35.943, 3.652], [-35.326, 3.191], [-34.125, 2.604], [-34.099, 1.06], [-35.414, -10.093], [-36.699, -11.737], [-35.888, -13.458], [-36.426, -17.999], [-37.098, -18.026], [-37.641, -24.644], [-38.542, -25.087], [-39.466, -25.785], [-40.753, -27.54], [-41.292, -29.515], [-41.31, -30.214], [-40.805, -32.383], [-39.69, -34.023], [-37.371, -35.483], [-35.096, -35.765], [-32.967, -35.187], [-31.109, -33.747], [-30.118, -32.085], [-29.727, -29.973]]
KEEP_RAW = [[11.179, -25.767], [10.831, -26.247], [10.36, -26.59], [9.81, -26.798], [9.147, -26.814], [8.514, -26.63], [7.978, -26.25], [7.59, -25.706], [7.412, -25.146], [7.41, -24.557], [7.568, -23.995], [7.891, -23.492], [8.397, -23.095], [9.007, -22.866], [9.653, -22.839], [9.97, -19.07], [10.295, -15.634], [9.664, -15.384], [9.147, -14.938], [8.81, -14.351], [8.685, -13.681], [8.779, -12.995], [9.105, -12.392], [9.603, -11.928], [10.231, -11.655], [10.921, -11.596], [11.521, -11.745], [12.05, -12.058], [12.457, -12.525], [12.711, -13.087], [18.001, -13.525], [20.743, -13.886], [20.849, -13.355], [21.097, -12.873], [21.46, -12.46], [21.92, -12.172], [22.495, -11.999], [23.099, -12.003], [23.673, -12.185], [24.176, -12.531], [24.518, -12.94], [24.74, -13.435], [24.827, -13.959], [24.77, -14.502], [24.511, -15.118], [24.062, -15.617], [23.475, -15.935], [22.576, -25.277], [23.096, -25.579], [23.487, -26.045], [23.698, -26.606], [23.715, -27.251], [23.515, -27.845], [23.124, -28.346], [22.613, -28.666], [22.03, -28.806], [21.428, -28.746], [20.922, -28.522], [20.503, -28.167], [20.213, -27.703], [20.076, -27.178]]
COURT_RAW = [[-10.104, 8.197], [-10.167, -6.088], [4.676, -6.588], [5.622, 6.774]]
FOSO_RAW = [[46.232, -8.643], [46.112, -10.973], [49.933, -14.983], [49.137, -24.872], [53.512, -27.92], [54.979, -30.214], [55.997, -32.984], [55.868, -35.336], [55.585, -39.406], [54.67, -43.593], [53.162, -47.042], [51.216, -50.235], [47.365, -55.066], [41.882, -58.778], [35.835, -61.597], [28.578, -61.94], [21.838, -61.13], [17.875, -59.327], [14.015, -57.126], [11.756, -55.312], [9.525, -52.709], [-0.616, -51.077], [-3.3, -52.673], [-6.847, -53.258], [-9.347, -51.637], [-10.83, -49.321], [-18.997, -47.885], [-27.704, -53.012], [-32.766, -54.079], [-38.99, -54.072], [-48.603, -49.854], [-53.533, -44.959], [-56.491, -41.648], [-58.538, -37.462], [-54.627, -31.332], [-52.881, -28.078], [-52.406, -25.302], [-49.108, -22.4], [-46.349, -8.952], [-47.942, -6.055], [-50.206, -3.44], [-55.934, -0.802], [-54.363, 3.734], [-56.496, 4.635], [-57.435, 5.948], [-57.932, 8.083], [-57.278, 9.999], [-55.771, 10.859], [-54.015, 10.935], [-52.343, 27.056], [-56.308, 32.626], [-57.49, 35.879], [-57.631, 39.782], [-56.533, 48.374], [-54.565, 52.755], [-48.75, 58.58], [-45.228, 58.821], [-42.071, 61.171], [-38.696, 62.249], [-34.759, 62.98], [-29.513, 63.098], [-27.549, 62.491], [-25.727, 61.599], [-22.231, 59.596], [-3.147, 61.13], [-2.684, 62.795], [-2.036, 64.156], [-0.233, 65.442], [1.982, 65.117], [3.575, 63.487], [4.285, 61.746], [17.91, 61.189], [25.561, 63.744], [36.625, 62.088], [41.285, 60.988], [45.185, 59.02], [49.269, 55.113], [52.035, 51.83], [53.143, 49.924], [55.603, 42.949], [56.029, 38.727], [53.748, 19.212], [52.735, 11.617], [52.754, 8.151], [53.177, 6.051], [52.633, 0.355], [47.27, -2.627], [46.907, -5.283]]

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


# ── Levels (m above the moat floor in front of the south front) ───────────────
LIZA = 14.2                   # the gravel between both enclosures
O_TAL = 11.5                  # top of the talus of the outer enclosure
O_A = 16.0                    # foot of its corbel arcade (every crown is measured from the foot of its arcade)
O_WALK = 15.4
OT_A = 17.6                   # outer corner towers
GATE_A = 18.3
I_A = 27.9                    # inner curtains
I_WALK = 28.3
IT_A = 29.2                   # inner corner towers
K_A = 35.8                    # keep
RIDGE, EAVE, FLAT = 28.9, 25.8, 25.0
PATIO = 14.3
DECK = 14.3                   # bridge and gate
CREST = 10.4                  # the counterscarp is never lower than this (on the west it stands free above the valley)

ARC, PARA, BODY = 0.85, 1.7, 3.0        # above the foot of the arcade: its top, the low parapet, the body of the merlons
OUTW = 0.35                             # how far the arcade hangs out of the wall


# ── Small helpers ────────────────────────────────────────────────────────────
def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def fit_circle(P):
    P = np.asarray(P, float)
    c = np.linalg.lstsq(np.c_[2 * P, np.ones(len(P))], (P ** 2).sum(1), rcond=None)[0]
    return float(c[0]), float(c[1]), float(math.sqrt(c[2] + c[0] ** 2 + c[1] ** 2))


def line_x(a, b, c, d):
    a, b, c, d = (np.asarray(p, float) for p in (a, b, c, d))
    r, s = b - a, d - c
    cr = lambda u, v: u[0] * v[1] - u[1] * v[0]  # noqa: E731
    return tuple(a + r * cr(c - a, s) / cr(r, s))


def circle(cx, cz, r, n=16, a0=0.0):
    return [(cx + r * math.cos(a0 + 2 * math.pi * k / n), cz + r * math.sin(a0 + 2 * math.pi * k / n)) for k in range(n)]


def inside(x, z, P):
    ins = False
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


class Bag:
    """Triangles by material: every face is given with the side it looks to."""
    def __init__(self):
        self.d = {}

    def add(self, mat, P, col, n):
        """A flat convex polygon P [(x, y, z)…] facing n; col: one colour or one per point."""
        V, F, C = self.d.setdefault(mat, ([], [], []))
        P = np.asarray(P, float)
        k = np.cross(P[1] - P[0], P[2] - P[0])
        if len(P) > 3 and np.linalg.norm(k) < 1e-9:
            k = np.cross(P[2] - P[0], P[3] - P[0])
        if np.dot(k, n) < 0:
            P = P[::-1]
            if np.ndim(col) == 2:
                col = col[::-1]
        o = len(V)
        V += [tuple(p) for p in P]
        C += [tuple(c) for c in col] if np.ndim(col) == 2 else [tuple(col)] * len(P)
        F += [(o, o + i, o + i + 1) for i in range(1, len(P) - 1)]

    def mesh(self, mat, m):
        V, F, C = self.d.setdefault(mat, ([], [], []))
        o = len(V)
        V += [tuple(p) for p in m.v]; C += [tuple(c) for c in m.c]; F += [tuple(int(i) + o for i in f) for f in m.f]


BR, FL, ST = "ladrillo", "ladrillo_acanalado", "stone"      # brick, fluted brick, everything else
B = Bag()
UP = (0, 1, 0)


class Face:
    """Local frame on a wall: u along it, y up, w outwards."""
    def __init__(self, a, b):
        self.a, b = np.asarray(a, float), np.asarray(b, float)
        self.L = float(np.linalg.norm(b - self.a))
        self.t = (b - self.a) / self.L
        self.n = np.array([self.t[1], -self.t[0]])

    def P(self, u, y, w=0.0):
        p = self.a + self.t * u + self.n * w
        return (p[0], y, p[1])

    @property
    def N(self):
        return (self.n[0], 0.0, self.n[1])

    def quad(self, mat, u0, u1, y0, y1, c, w=0.0):
        B.add(mat, [self.P(u0, y0, w), self.P(u1, y0, w), self.P(u1, y1, w), self.P(u0, y1, w)], c, self.N)

    def poly(self, mat, pts, c, w=0.0):
        B.add(mat, [self.P(u, y, w) for u, y in pts], c, self.N)

    def box(self, mat, u0, u1, y0, y1, w0, w1, c, faces="fbsst"):
        """f front, b back, s both sides, t top, d underside."""
        T = (self.t[0], 0, self.t[1]); mT = (-self.t[0], 0, -self.t[1]); mN = tuple(-k for k in self.N)
        P = self.P
        if "f" in faces:
            B.add(mat, [P(u0, y0, w1), P(u1, y0, w1), P(u1, y1, w1), P(u0, y1, w1)], c, self.N)
        if "b" in faces:
            B.add(mat, [P(u0, y0, w0), P(u1, y0, w0), P(u1, y1, w0), P(u0, y1, w0)], c, mN)
        if "s" in faces:
            B.add(mat, [P(u0, y0, w0), P(u0, y0, w1), P(u0, y1, w1), P(u0, y1, w0)], c, mT)
            B.add(mat, [P(u1, y0, w0), P(u1, y0, w1), P(u1, y1, w1), P(u1, y1, w0)], c, T)
        if "t" in faces:
            B.add(mat, [P(u0, y1, w0), P(u1, y1, w0), P(u1, y1, w1), P(u0, y1, w1)], c, UP)
        if "d" in faces:
            B.add(mat, [P(u0, y0, w0), P(u1, y0, w0), P(u1, y0, w1), P(u0, y0, w1)], c, (0, -1, 0))


def faces(ring):
    P = ccw(ring)
    return [Face(P[i], P[(i + 1) % len(P)]) for i in range(len(P)) if math.dist(P[i], P[(i + 1) % len(P)]) > 1e-3]


def slit(f, u, y, w=0.0, s=1.0):
    """Cross-and-orb arrow slit in its white stone frame."""
    f.quad(ST, u - 0.3 * s, u + 0.3 * s, y - 0.5 * s, y + 0.5 * s, STONE, w + 0.04)
    f.quad(ST, u - 0.05 * s, u + 0.05 * s, y - 0.1 * s, y + 0.36 * s, DARK, w + 0.07)
    f.quad(ST, u - 0.17 * s, u + 0.17 * s, y + 0.1 * s, y + 0.2 * s, DARK, w + 0.09)
    f.poly(ST, [(u - 0.12 * s, y - 0.25 * s), (u, y - 0.36 * s), (u + 0.12 * s, y - 0.25 * s), (u, y - 0.1 * s)], DARK, w + 0.07)


def window(f, u, y, wd=0.9, h=1.3, w=0.0, frame=STONE):
    f.quad(ST, u - wd / 2 - 0.18, u + wd / 2 + 0.18, y - 0.2, y + h + 0.2, frame, w + 0.04)
    f.quad(ST, u - wd / 2, u + wd / 2, y, y + h, DARK, w + 0.08)


def brick(f, y0, y1, bands=(), u0=0.0, u1=None, c=BRICK, light=LIME):
    """A brick wall with its wide light courses: bands = [(ya, yb)]."""
    u1 = f.L if u1 is None else u1
    y = y0
    for a, b in sorted(bands):
        a, b = max(a, y0), min(b, y1)
        if b <= a:
            continue
        if a > y:
            f.quad(BR, u0, u1, y, a, c)
        f.quad(BR, u0, u1, a, b, light); y = b
    if y < y1:
        f.quad(BR, u0, u1, y, y1, c)


# ── The crown of every wall and tower: arcade on corbels, fluted parapet, merlons with stepped tops ─────────
def arcade(f, A, u0=0.0, u1=None, arches=True):
    """f runs along the outer face of the arcade; the wall is OUTW behind it."""
    u1 = f.L if u1 is None else u1
    ym, yt = A + 0.4, A + ARC
    f.quad(BR, u0, u1, ym, yt, BRICK_D)
    B.add(BR, [f.P(u0, ym, 0), f.P(u1, ym, 0), f.P(u1, ym, -OUTW), f.P(u0, ym, -OUTW)], DARK_B, (0, -1, 0))
    if not arches:
        return
    k = max(1, int(round((u1 - u0) / 0.82)))
    p = (u1 - u0) / k
    for j in range(k):
        u = u0 + (j + 0.5) * p
        h = min(0.23, p * 0.3)
        f.poly(BR, [(u - h, ym), (u + h, ym), (u + h * 0.8, ym + 0.2), (u, ym + 0.3), (u - h * 0.8, ym + 0.2)], DARK_B, 0.03)
        v = u0 + j * p
        if j == 0:
            continue
        a, b = v - 0.13, v + 0.13
        B.add(BR, [f.P(a, A, -OUTW), f.P(b, A, -OUTW), f.P(b, ym, 0.02), f.P(a, ym, 0.02)], BRICK, (f.n[0], -0.5, f.n[1]))
        for uu, s in ((a, -1), (b, 1)):
            B.add(BR, [f.P(uu, A, -OUTW), f.P(uu, ym, 0.02), f.P(uu, ym, -OUTW)], BRICK_D, (s * f.t[0], 0, s * f.t[1]))


def stepped(f, u0, u1, y, w0, w1, h=0.95):
    """The weathered stepped top of a merlon."""
    u, hw, wm, hd = (u0 + u1) / 2, (u1 - u0) / 2, (w0 + w1) / 2, (w1 - w0) / 2
    for k, (s, e) in enumerate(((1.06, 0.34), (0.72, 0.33), (0.4, 0.33))):
        y1 = y + e * h
        f.box(BR, u - hw * s, u + hw * s, y, y1, wm - hd * max(s, 0.55), wm + hd * max(s, 0.55), CAP if k else CAP_D)
        y = y1


def merlon(f, u, wd, A, depth=0.9, sl=False, cap_h=0.95):
    u0, u1 = u - wd / 2, u + wd / 2
    f.box(FL, u0, u1, A + PARA, A + BODY, -depth, 0.0, FLUTE, "fbs")
    stepped(f, u0, u1, A + BODY, -depth, 0.0, cap_h)
    if sl:
        slit(f, u, A + 1.85)


def crown(f, A, walk, u0=0.0, u1=None, pitch=3.0, wd=2.1, depth=0.9, merlons=True, sl=2, arches=True):
    """Arcade, parapet and merlons along a stretch of wall (f on the outer face of the arcade)."""
    u1 = f.L if u1 is None else u1
    if u1 - u0 < 0.3:
        return
    arcade(f, A, u0, u1, arches)
    f.quad(FL, u0, u1, A + ARC, A + PARA, FLUTE)
    B.add(BR, [f.P(u0, walk, -depth), f.P(u1, walk, -depth), f.P(u1, A + PARA, -depth), f.P(u0, A + PARA, -depth)], BRICK_D,
          tuple(-k for k in f.N))
    B.add(BR, [f.P(u0, A + PARA, 0), f.P(u1, A + PARA, 0), f.P(u1, A + PARA, -depth), f.P(u0, A + PARA, -depth)], CAP, UP)
    if not merlons:
        return
    k = max(1, int(round((u1 - u0) / pitch)))
    p = (u1 - u0) / k
    for j in range(k):
        merlon(f, u0 + (j + 0.5) * p, min(wd, p * 0.74), A, depth, sl and j % sl == 0)


def ring_top(ring, y, c, mat=BR):
    B.mesh(mat, cap(ring, y, c))


def garita(cx, cz, r, A, out=None, shaft=4.7, cone=1.9, seg=8, host=None, a0=None, down=None, c=PLASTER, sl=True, bands=()):
    """A garitón: a half-round or half-octagonal turret on a pointed corbel (or down to the ground: down = y), with
    its own arcade, fluted body and stepped top. out: outward direction; host: outline of the tower it grows from."""
    a0 = math.pi / seg if a0 is None else a0
    R = ccw(circle(cx, cz, r, seg, a0))
    y0 = A - shaft if down is None else down
    apex = None
    if down is None:
        o = np.asarray(out if out is not None else (0, 0), float)
        apex = np.array([cx, cz]) - o * 0.55 * r
    for f in faces(R):
        m = f.a + f.t * f.L / 2 + f.n * 0.05
        if host is None or not inside(m[0], m[1], host):
            brick(f, y0, A, bands, c=c)
            if apex is not None:
                B.add(BR, [f.P(0, y0), f.P(f.L, y0), (apex[0], y0 - cone, apex[1])], LIME_D, (f.n[0], -0.6, f.n[1]))
    O = ccw(offset(R, OUTW * 0.6))
    for k, f in enumerate(faces(O)):
        arcade(f, A, arches=f.L > 0.7)
        f.quad(FL, 0, f.L, A + ARC, A + BODY, FLUTE)
        if sl and out is not None and np.dot(f.n, out) > 0.9:
            slit(f, f.L / 2, A + 1.85, s=min(1.0, f.L / 0.8))
    y = A + BODY
    for s, h in ((r * 1.24, 0.34), (r * 0.9, 0.38), (r * 0.55, 0.4)):
        S = ccw(circle(cx, cz, s, seg, a0))
        B.mesh(BR, walls(S, y, y + h, CAP_D if s > r else CAP)); y += h
        ring_top(S, y, CAP)


def refine(m, d):
    """Splits long edges (the same way on both sides) so no triangle is longer than d: big floors are lit well."""
    v, f, c = [tuple(p) for p in m.v], [tuple(t) for t in m.f], [tuple(p) for p in m.c]
    for _ in range(12):
        mid, out, cut = {}, [], False

        def half(a, b):
            nonlocal cut
            if math.dist(v[a], v[b]) <= d:
                return None
            cut = True
            k = (min(v[a], v[b]), max(v[a], v[b]))
            if k not in mid:
                mid[k] = len(v)
                v.append(tuple((p + q) / 2 for p, q in zip(v[a], v[b]))); c.append(tuple((p + q) / 2 for p, q in zip(c[a], c[b])))
            return mid[k]
        for t in f:
            L = [math.dist(v[t[k]], v[t[(k + 1) % 3]]) for k in range(3)]
            k = int(np.argmax(L)); a, b, e = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            h = half(a, b)
            out += [t] if h is None else [(a, h, e), (h, b, e)]
        f = out
        if not cut:
            break
    return Mesh(v, f, c)


# ── Plan ─────────────────────────────────────────────────────────────────────
def _sel(fn):
    return [p for p in OUT_RAW if fn(*p)]


CORNERS = {"nw": fit_circle(_sel(lambda x, z: x < -29.0 and z < -24.6)), "ne": fit_circle(_sel(lambda x, z: x > 22.7 and z < -30.4)),
           "se": fit_circle(_sel(lambda x, z: x > 24.0 and z > 31.3)), "sw": fit_circle(_sel(lambda x, z: x < -26.7 and z > 29.3))}
# straight lines of the outer faces -> the core quadrilateral of the outer enclosure (N, E, S, W lines)
_N, _E, _S, _W = ((-30.126, -27.918), (23.022, -34.809)), ((29.529, -30.103), (34.918, 11.64)), ((25.517, 32.605), (-27.156, 32.318)), \
    ((-30.874, 29.393), (-37.641, -24.644))
CORE = ccw([line_x(*_N, *_W), line_x(*_N, *_E), (36.3, 22.4), (30.0, 32.63), line_x(*_S, *_W)])      # cut at the south-east (OSM)
LZ = ccw(offset(CORE, -2.6))
# turrets of the outer fronts: hanging garitones and the round ones that go down to the moat (OSM)
HANG = [(-17.0, -29.3, 1.45), (12.2, -33.4, 1.4), (14.3, 32.7, 1.45), (-15.0, 32.6, 1.5), (-32.4, 17.0, 1.4), (-36.1, -11.8, 1.4),
        (31.2, -20.6, 1.4), (34.6, 9.4, 1.4)]
ROUND = [(-3.9, -31.0, 2.2), (0.9, 33.2, 2.4), (-34.6, 4.4, 2.0)]
GATE = [(33.2, -11.0, 2.5), (34.4, -1.9, 2.5)]
IN_C = {"nw": (-22.6, -19.6), "se": (22.3, 17.8), "sw": (-19.4, 17.6)}
# inner castle (PNOA orthophoto): the north range ends before the keep and leaves a small yard
IN = ccw([(-21.6, -18.9), (4.2, -18.9), (4.2, -13.4), (18.9, -13.4), (19.4, 18.3), (-20.8, 17.9)])
COURT = COURT_RAW                                           # sw, nw, ne, se
KEEP_T = [fit_circle([p for p in KEEP_RAW if math.dist(p, c) < 2.6]) for c in ((9.1, -24.8), (22.0, -26.9), (23.0, -14.0), (10.7, -13.6))]
KEEP = ccw([(x, z) for x, z, r in KEEP_T])
FOSO = ccw(FOSO_RAW)

# the floor of the moat: the relief there is smoothed by the walls, so a gentle surface is fitted to its clear part
_fx, _fz = np.meshgrid(np.arange(-60, 61, 2.0), np.arange(-66, 67, 2.0))
_in = ccw(offset(FOSO, -8.0)); _co = ccw(offset(CORE, 4.0))
_sel_p = np.array([inside(x, z, _in) and not inside(x, z, _co) for x, z in zip(_fx.ravel(), _fz.ravel())])
_px, _pz = _fx.ravel()[_sel_p], _fz.ravel()[_sel_p]
_A = lambda x, z: np.stack([np.ones_like(x), x, z, x * z, x * x, z * z], -1)  # noqa: E731
_py = G(_px, _pz)
_ok = np.ones(len(_px), bool)
for _ in range(6):                                          # leaves out the points on the walls
    _q = np.linalg.lstsq(_A(_px[_ok], _pz[_ok]), _py[_ok], rcond=None)[0]
    _ok = _py - _A(_px, _pz) @ _q < 0.8


def M(x, z):
    """Floor of the moat."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    return _A(x, z) @ _q


# ── The moat ─────────────────────────────────────────────────────────────────
def patchy(p, seed=5):
    """Weathered brick of the taluses: grey, ochre and pink patches."""
    p = np.atleast_2d(np.asarray(p, float))
    a, b = fbm(p, 0.11, seed, 3), fbm(p, (0.05, 0.3, 0.05), seed + 9, 3)
    k, j = sstep(0.4, 0.66, a)[:, None], sstep(0.45, 0.7, b)[:, None]
    c = np.array(TALUS) * (1 - k) + np.array(TALUS_W) * k
    return c * (1 - 0.6 * j) + np.array(TALUS_G) * 0.6 * j


def slope(top, foot, n, rows=3, seed=5):
    """A battered wall between two polylines of points (same length), facing n(i): cells with their own tone."""
    for i in range(len(top) - 1):
        for r in range(rows):
            q = [np.array(top[i + k]) * (1 - s) + np.array(foot[i + k]) * s for k, s in
                 ((0, r / rows), (1, r / rows), (1, (r + 1) / rows), (0, (r + 1) / rows))]
            B.add(BR, q, patchy(q, seed), n(i))


def street():
    return max(float(G(51.0, -6.9)), DECK)


def moat():
    n = len(FOSO)
    niche = [(-6.0, -51.0, 5.5), (0.3, 63.5, 5.2), (-56.5, 7.5, 5.0)]            # the small round recesses: hardly battered
    f_in = ccw(offset(FOSO, -1.0))
    dirs = [np.array(q) - np.array(p) for p, q in zip(FOSO, f_in)]
    dirs = [d / max(np.linalg.norm(d), 1e-6) for d in dirs]
    run = [0.7 if any(math.dist(p, c[:2]) < c[2] for c in niche) else 3.8 for p in FOSO]
    run = [min(r, 2.0) if FOSO[i][0] > 45 and -13 < FOSO[i][1] < 2 else r for i, r in enumerate(run)]
    far = [np.array(p) - d * 4.5 for p, d in zip(FOSO, dirs)]
    gy = np.array([float(G(*p)) for p in far])
    y = np.maximum(gy, [11.5 if p[0] < -45 else CREST for p in FOSO])
    y = np.array([0.25 * y[i - 1] + 0.5 * y[i] + 0.25 * y[(i + 1) % n] for i in range(n)])
    for i, p in enumerate(FOSO):
        if p[0] > 44 and -11.5 < p[1] < -2:                 # where the bridge lands
            y[i] = street()
    foot = [np.array(p) + d * r for p, d, r in zip(FOSO, dirs, run)]
    top3 = [(p[0], yy, p[1]) for p, yy in zip(FOSO, y)]
    foot3 = [(p[0], float(M(*p)) - 0.5, p[1]) for p in foot]
    out = [np.array(p) - d * 2.2 for p, d in zip(FOSO, dirs)]
    cop = [np.array(p) - d * 0.6 for p, d in zip(FOSO, dirs)]
    # outside: level with the path where the ground is up there, a wall down to the valley where it is not
    yo = np.where(y - gy > 1.6, y, gy)
    for i in range(n):
        j = (i + 1) % n
        L = math.dist(FOSO[i], FOSO[j])
        m = (np.array(FOSO[i]) + np.array(FOSO[j])) / 2
        d = (dirs[i] + dirs[j]) / 2
        k = max(1, int(round(L / 3.5)))
        lerp = lambda a, b: [tuple(np.array(a) * (1 - s / k) + np.array(b) * (s / k)) for s in range(k + 1)]  # noqa: E731
        slope(lerp(top3[i], top3[j]), lerp(foot3[i], foot3[j]), lambda _: (d[0], 0.3, d[1]), seed=31)
        q = lambda a, h, idx, yy: (a[idx][0], yy[idx] + h, a[idx][1])  # noqa: E731
        bridge = m[0] > 44 and -9.4 < m[1] < -4.2
        if not bridge:
            B.add(ST, [q(FOSO, .85, i, y), q(FOSO, .85, j, y), q(cop, .85, j, y), q(cop, .85, i, y)], COPING, UP)
            B.add(ST, [q(FOSO, 0, i, y), q(FOSO, 0, j, y), q(FOSO, .85, j, y), q(FOSO, .85, i, y)], COPING, (d[0], 0, d[1]))
            B.add(ST, [q(cop, -.1, i, y), q(cop, -.1, j, y), q(cop, .85, j, y), q(cop, .85, i, y)], COPING, (-d[0], 0, -d[1]))
            B.add(ST, [q(cop, 0, i, y), q(cop, 0, j, y), q(out, 0, j, yo), q(out, 0, i, yo)], GRAVEL, UP)
        else:
            B.add(ST, [q(FOSO, 0, i, y), q(FOSO, 0, j, y), q(out, 0, j, yo), q(out, 0, i, yo)], GRAVEL, UP)
        low = [min(gy[i], yo[i]) - 1.5, min(gy[j], yo[j]) - 1.5]
        a, b = (out[i][0], low[0], out[i][1]), (out[j][0], low[1], out[j][1])
        P = [a, b, q(out, 0, j, yo), q(out, 0, i, yo)]
        B.add(BR, P, patchy(P, 41), (-d[0], 0, -d[1]))
    # the floor: grass, from the foot of the counterscarp to under the taluses
    step = 3.0
    ring = [tuple(np.array(p) + d * max(r - 1.7, 0.1)) for p, d, r in zip(FOSO, dirs, run)]
    hole = ccw(offset(CORE, 3.0))
    xs = np.arange(-60, 60.1, step); zs = np.arange(-66, 66.1, step)
    X, Z = np.meshgrid(xs, zs); Y = M(X, Z)
    V, F, vid = [], [], {}

    def vix(i, j):
        if (i, j) not in vid:
            vid[(i, j)] = len(V); V.append((X[j, i], Y[j, i], Z[j, i]))
        return vid[(i, j)]
    for j in range(len(zs) - 1):
        for i in range(len(xs) - 1):
            cs = [(X[b, a], Z[b, a]) for b in (j, j + 1) for a in (i, i + 1)]
            if not any(inside(x, z, ring) for x, z in cs) or all(inside(x, z, hole) for x, z in cs):
                continue
            # corners that fall outside the foot of the wall are pulled in: nothing shows behind it
            F += [(vix(i, j), vix(i, j + 1), vix(i + 1, j)), (vix(i + 1, j), vix(i, j + 1), vix(i + 1, j + 1))]
    R = np.array(ring)
    for k, p in enumerate(V):
        if not inside(p[0], p[2], ring):
            a, b = R, np.roll(R, -1, 0); t = b - a
            s = np.clip(((np.array([p[0], p[2]]) - a) * t).sum(1) / np.maximum((t * t).sum(1), 1e-9), 0, 1)
            c = a + t * s[:, None]; c = c[np.argmin(((c - [p[0], p[2]]) ** 2).sum(1))]
            V[k] = (c[0], float(M(*c)), c[1])
    fl = Mesh(V, F, GRASS)
    a, b = fbm(fl.v, 0.05, 7, 3), fbm(fl.v, 0.16, 19, 2)
    k = sstep(0.42, 0.62, a)[:, None]
    fl.c = (np.array(GRASS) * k + np.array(GRASS_D) * (1 - k)) * (0.88 + 0.24 * b)[:, None]
    B.mesh(ST, fl)


# ── The outer enclosure ──────────────────────────────────────────────────────
def spans_of(f, block):
    """The stretches of a wall that no tower or turret (x, z, r) interrupts."""
    out, u0 = [], None
    for u in np.arange(0, f.L + 0.01, 0.2):
        free = not any(math.dist(f.a + f.t * u, t[:2]) < t[2] for t in block)
        if free and u0 is None:
            u0 = max(u - 0.2, 0)
        if u0 is not None and (not free or u > f.L - 0.2):
            out.append((u0, min(u, f.L))); u0 = None
    return [q for q in out if q[1] - q[0] > 0.6]


def outer_walls():
    foot = ccw(offset(CORE, 4.6))
    towers = [(c[0], c[1], c[2] - 1.2) for c in CORNERS.values()]
    CP = ccw(CORE)
    for i in range(len(CP)):
        j = (i + 1) % len(CP)
        f, a2, b2 = Face(CP[i], CP[j]), np.array(foot[i]), np.array(foot[j])
        # from tower to tower
        k = max(1, int(round(f.L / 3.4)))
        s = np.linspace(0, 1, k + 1)
        T = [f.P(f.L * q, O_TAL) for q in s]
        Fo = [a2 * (1 - q) + b2 * q for q in s]
        slope(T, [(p[0], float(M(*p)) - 0.7, p[1]) for p in Fo], lambda _: (f.n[0], 0.5, f.n[1]), rows=4)
        brick(f, O_TAL, O_A + 0.4, [(12.5, 12.9)]) if f.n[0] < 0.9 else None
        if f.n[0] > 0.9:                                    # the gate and its two towers interrupt the east wall
            g0, g1 = sorted(float((np.array((33.9, z)) - f.a) @ f.t) for z in (-10.6, -2.2))
            f.quad(BR, g0, g1, O_TAL, DECK, BRICK)
            for a, b in ((0, g0), (g1, f.L)):
                brick(f, O_TAL, O_A + 0.4, [(12.5, 12.9)], a, b)
        fo = Face(f.a + f.n * OUTW, f.a + f.t * f.L + f.n * OUTW)
        for a, b in spans_of(f, towers + [(x, z, rr * 0.95) for x, z, rr in ROUND + GATE] + [(33.9, -6.4, 3.4)] + [(x, z, rr * 0.85) for x, z, rr in HANG]):
            crown(fo, O_A, O_WALK, a, b)
            m = max(1, int((b - a) / 5.2))
            for j in range(m if b - a > 3 else 0):
                slit(f, a + (j + 0.5) * (b - a) / m, 14.4, s=0.85)
                if j % 3 == 1:                              # low gun ports
                    f.quad(ST, a + (j + 0.98) * (b - a) / m - 0.5, a + (j + 0.98) * (b - a) / m + 0.5, 13.2, 13.7, STONE, 0.04)
                    f.quad(ST, a + (j + 0.98) * (b - a) / m - 0.32, a + (j + 0.98) * (b - a) / m + 0.32, 13.3, 13.6, DARK, 0.08)
    walk = cap(CORE, O_WALK, GRAVEL, holes=[LZ])
    B.mesh(ST, refine(walk, 9.0))
    B.mesh(BR, walls(LZ, LIZA - 0.1, O_WALK, BRICK_D, hole=True))
    B.mesh(ST, refine(cap(LZ, LIZA, GRAVEL, holes=[ccw(offset(IN, -1.2))]), 9.0))


def oct_tower(cx, cz, ap, A, walk, foot=None, low=None, bands=(), gr=1.4, floor=FLOOR_W, skip=lambda n: False, shaft=4.7):
    """An octagonal tower wrapped in garitones, one on each face; foot: radius of its round flared base in the moat."""
    R8 = ap / math.cos(math.pi / 8)
    O8 = ccw(circle(cx, cz, R8, 8))
    y0 = low
    if foot:
        y0 = 10.4
        # the shaft opens from the octagon to a circle at the bottom, in two slopes
        def ring(t):
            P = []
            for k in range(16):
                th = 2 * math.pi * k / 16
                r8 = ap / math.cos((th % (math.pi / 4)) - math.pi / 8)
                P.append((cx + (r8 * (1 - t) + foot * t) * math.cos(th), cz + (r8 * (1 - t) + foot * t) * math.sin(th)))
            return P
        r0, r1, r2 = ring(0.0), ring(0.32), ring(1.0)
        yb = [float(M(*p)) - 0.6 for p in r2]
        for k in range(16):
            j = (k + 1) % 16; th = 2 * math.pi * (k + 0.5) / 16; nn = (math.cos(th), 0.3, math.sin(th))
            ym = lambda i: y0 - 0.45 * (y0 - yb[i])  # noqa: E731
            q = [(r0[k][0], y0, r0[k][1]), (r0[j][0], y0, r0[j][1]), (r1[j][0], ym(j), r1[j][1]), (r1[k][0], ym(k), r1[k][1])]
            B.add(BR, q, np.array([BRICK, BRICK, TALUS_W, TALUS_W], float), nn)
            q = [q[3], q[2], (r2[j][0], yb[j], r2[j][1]), (r2[k][0], yb[k], r2[k][1])]
            B.add(BR, q, patchy(q, 77), nn)
    for f in faces(O8):
        brick(f, y0, A + 0.4, bands)
    P8 = ccw(offset(O8, OUTW))
    for f in faces(P8):
        crown(f, A, A + 0.3, merlons=False)
        u = f.a + f.t * f.L / 2 + f.n * (0.35 - OUTW)
        host = O8
        if skip(f.n):
            merlon(f, f.L / 2, 1.9, A)
            continue
        garita(u[0], u[1], gr, A + 0.02, out=f.n, host=host, a0=math.atan2(f.n[1], f.n[0]) + math.pi / 8, shaft=shaft)
    ring_top(ccw(offset(O8, -0.5)), A + 0.3, floor, ST)


def outer_towers():
    ctr = np.zeros(2)
    for cx, cz, r in CORNERS.values():
        o = np.array([cx, cz]) - ctr; o /= np.linalg.norm(o)
        # the faces towards the ward carry plain merlons
        oct_tower(cx, cz, r - 0.9, OT_A, OT_A + .3, foot=r + 1.7, bands=[(10.9, 11.3)], skip=lambda n: float(n @ o) < -0.55)
    for x, z, r in HANG:
        o = np.array(min((f for f in faces(CORE)), key=lambda f: abs(float((np.array([x, z]) - f.a) @ f.n))).n)
        garita(x, z, r, O_A + 0.55, out=o, host=CORE, shaft=2.9, cone=1.9, a0=math.atan2(o[1], o[0]) + math.pi / 8)
    for x, z, r in ROUND:
        o = np.array(min((f for f in faces(CORE)), key=lambda f: abs(float((np.array([x, z]) - f.a) @ f.n))).n)
        P = ccw(circle(x, z, r + 0.28, 14))
        for f in faces(P):
            y = float(M(x, z)) - 0.5
            brick(f, y, 12.6, [(9.4, 9.7), (12.0, 12.6)], light=TALUS_W)
        ring_top(P, 12.6, CAP)
        big_turret(x, z, r, O_A + 0.9, 12.6, o, bands=[(12.6, 15.0)])
        slit(front_face(x, z, r + 0.28, o), 0.5, 10.8, s=0.9)


def front_face(x, z, r, o):
    """A 1 m wide frame touching a round turret on its outer side."""
    o = np.asarray(o, float); t = np.array([-o[1], o[0]]); c = np.array([x, z]) + o * r
    return Face(c - t * 0.5, c + t * 0.5)


def big_turret(x, z, r, A, y0, o, bands=(), seg=14, c=BRICK, k=5):
    """A round turret with its arcade, fluted parapet and merlons round the top."""
    R = ccw(circle(x, z, r, seg))
    for f in faces(R):
        brick(f, y0, A + 0.4, bands, c=c)
    O = ccw(circle(x, z, r + OUTW, seg))
    for f in faces(O):
        crown(f, A, A + 0.3, merlons=False, depth=0.6)
    ring_top(ccw(circle(x, z, r - 0.15, seg)), A + 0.3, FLOOR_W, ST)
    a0 = math.atan2(o[1], o[0])
    for j in range(k):
        th = a0 + 2 * math.pi * j / k
        n = np.array([math.cos(th), math.sin(th)]); t = np.array([-n[1], n[0]])
        cc = np.array([x, z]) + n * (r + OUTW - 0.02)
        w = min(1.9, 2 * math.pi * (r + OUTW) / k * 0.68)
        merlon(Face(cc - t * w / 2, cc + t * w / 2), w / 2, w, A, 0.75, sl=j == 0)


def arch(u, y0, ys, h, seg=8):
    """Points of an arched opening from (u-h, y0) over the top to (u+h, y0)."""
    return [(u - h, y0)] + [(u + h * math.cos(a), ys + h * math.sin(a)) for a in np.linspace(math.pi, 0, seg + 1)] + [(u + h, y0)]


def pierced(mat, f, u0, u1, y0, y1, ops, th, c, soffit, back=True):
    """A wall with arched openings that go through it: ops = [(u, foot, springing, half width)]; the foot of every opening
    must reach y0. y1 may be a function of u (the slope of a deck)."""
    top = y1 if callable(y1) else (lambda u: y1)
    line = [(u0, y0)]
    for u, yf, ys, h in ops:
        A = arch(u, y0, ys, h)
        line += A
        for a, b in zip(A[:-1], A[1:]):
            mid = (np.array(a) + b) / 2 - np.array([u, ys - 0.5])
            nn = -(f.t[0] * mid[0]), -mid[1], -(f.t[1] * mid[0])
            B.add(mat, [f.P(*a, 0), f.P(*b, 0), f.P(*b, -th), f.P(*a, -th)], soffit, nn)
    line += [(u1, y0), (u1, top(u1)), (u0, top(u0))]
    pts, tri = triangulate(line)
    for w, s in ((0.0, 1), (-th, -1)) if back else ((0.0, 1),):
        for t in tri:
            B.add(mat, [f.P(*pts[i], w) for i in t], c, tuple(s * k for k in f.N))




def east_gate():
    for x, z, r in GATE:
        O8 = ccw(circle(x, z, r / math.cos(math.pi / 8), 8, math.pi / 8 + 0.03))
        for f in faces(O8):
            brick(f, float(M(x, z)) - 0.6, GATE_A + 0.4, [(12.4, GATE_A + 0.4)])
        for f in faces(ccw(offset(O8, OUTW))):
            crown(f, GATE_A, GATE_A + 0.3, pitch=9, depth=0.75, sl=0)
        ring_top(ccw(offset(O8, -0.3)), GATE_A + 0.3, FLOOR_W, ST)
        ff = front_face(x, z, r, (1.0, 0.03))
        ff.poly(ST, [(0.1, 17.3), (0.9, 17.3), (0.9, 16.6), (0.5, 16.1), (0.1, 16.6)], STONE, 0.05)       # coat of arms
        slit(ff, 0.5, 14.6)
    # the gate itself: an arch through the wall, with merlons on top
    f = Face((33.1, -8.9), (33.6, -4.0))
    if f.n[0] < 0:
        f = Face((33.6, -4.0), (33.1, -8.9))
    pierced(BR, f, 0, f.L, DECK - 0.1, 18.0, [(f.L / 2, DECK, DECK + 1.95, 1.45)], 2.2, LIME, BRICK_D)
    crown(Face(f.P(0, 0, OUTW)[::2], f.P(f.L, 0, OUTW)[::2]), 17.6, 17.6, pitch=2.2, wd=1.5, sl=1)
    B.add(BR, [f.P(0, 18.0), f.P(f.L, 18.0), f.P(f.L, 18.0, -2.2), f.P(0, 18.0, -2.2)], GRAVEL, UP)
    # the bridge: two brick arches over the moat
    x0, x1, z0, z1 = 33.4, 47.3, -8.55, -4.95
    y1 = street()
    dk = lambda x: DECK + (y1 - DECK) * np.clip((x - x0) / (x1 - x0), 0, 1)  # noqa: E731
    yb = float(M(40.0, -6.8)) - 0.6
    ops = [(37.7, yb, 11.0, 2.15), (43.0, yb, 11.0, 2.15)]
    s = Face((x0, z1), (x1, z1)); s = s if s.n[1] > 0 else Face((x1, z1), (x0, z1))
    loc = [((o[0] - x0) if s.t[0] > 0 else (x1 - o[0]), *o[1:]) for o in sorted(ops, reverse=bool(s.t[0] < 0))]
    ux = (lambda u: x0 + u) if s.t[0] > 0 else (lambda u: x1 - u)
    pierced(BR, s, 0, s.L, yb, lambda u: float(dk(ux(u))) + 0.55, loc, z1 - z0, BRICK, BRICK_D)
    B.add(ST, [(x0 - 2.4, DECK, z0), (x0 - 2.4, DECK, z1), (x1, y1, z1), (x1, y1, z0)], GRAVEL, UP)
    for z, d in ((z1, -1), (z0, 1)):
        B.add(ST, [(x0, DECK + .55, z), (x1, y1 + .55, z), (x1, y1 + .55, z + d * .4), (x0, DECK + .55, z + d * .4)], COPING, UP)
        B.add(BR, [(x0, DECK, z + d * .4), (x1, y1, z + d * .4), (x1, y1 + .55, z + d * .4), (x0, DECK + .55, z + d * .4)], BRICK_D, (0, 0, d))
        for h in (1.05, 1.5):                              # iron railing
            B.add(ST, [(x0, DECK + h, z + d * .2), (x1, y1 + h, z + d * .2), (x1, y1 + h + .06, z + d * .2), (x0, DECK + h + .06, z + d * .2)], IRON, (0, 0, -d))
    # the cypress by the bridge
    y = float(M(40.0, -14.2))
    for r0, r1, a, b in ((0.5, 1.7, -0.3, 2.2), (1.7, 1.35, 2.2, 5.6), (1.35, 0.0, 5.6, 10.5)):
        m = cyl(r0, r1, b - a, CYPRESS, 9, caps=False).T(40.0, y + a, -14.2)
        m.c = m.c * (0.75 + 0.5 * fbm(m.v, 0.7, 3, 2))[:, None]
        B.mesh(ST, m)


def town_wall():
    """The stump of the town wall that reaches the castle at the south-east: rubble core, dressed stone turret."""
    T = ccw([(35.7, 17.0), (52.6, 9.4), (53.2, 16.5), (47.0, 20.6), (41.0, 25.0), (37.6, 26.2), (35.6, 24.0)])
    hy = lambda x: float(np.interp(x, [35, 39, 43, 47, 53], [21.0, 20.6, 18.6, 16.0, 14.6]))  # noqa: E731
    P = []
    for i in range(len(T)):                                 # denser outline for a broken top
        a, b = np.array(T[i]), np.array(T[(i + 1) % len(T)]); k = max(1, int(math.dist(a, b) / 1.7))
        P += [tuple(a + (b - a) * j / k) for j in range(k)]
    pr = np.array([(p[0], 0, p[1]) for p in P])
    y = np.array([hy(p[0]) for p in P]) + (fbm(pr, 0.35, 3, 2) - 0.5) * 2.4
    ft = ccw(offset(P, 1.6)) if len(offset(P, 1.6)) == len(P) else P
    n = len(P)
    m = np.mean(P, 0)
    for i in range(n):
        j = (i + 1) % n
        f = Face(P[i], P[j])
        base = [max(float(M(*ft[k])), -1.0) - 0.6 for k in (i, j)]
        ym = [min(12.6, y[k] - 0.8) for k in (i, j)]
        up = [(P[i][0], y[i], P[i][1]), (P[j][0], y[j], P[j][1]), (P[j][0], ym[1], P[j][1]), (P[i][0], ym[0], P[i][1])]
        c = np.array(RUBBLE) * (0.8 + 0.45 * fbm(np.array(up), 0.5, 9, 2))[:, None]
        B.add(ST, up, c, f.N)
        lo = [up[3], up[2], (ft[j][0], base[1], ft[j][1]), (ft[i][0], base[0], ft[i][1])]
        B.add(BR, lo, patchy(lo, 91) * 0.92, f.N)
    pts, tri = triangulate(P)
    top = refine(Mesh([(p[0], 0.0, p[1]) for p in pts], tri[:, ::-1], RUBBLE), 2.0)
    edge = {(round(p[0], 4), round(p[1], 4)): yy for p, yy in zip(P, y)}
    N1, N2 = fbm(top.v, 0.35, 3, 2), fbm(top.v, 0.2, 12, 2)
    top.v[:, 1] = [edge.get((round(p[0], 4), round(p[2], 4)), hy(p[0]) + (a - 0.5) * 2.4 + 0.35) for p, a in zip(top.v, N1)]
    k = sstep(0.56, 0.7, N2)[:, None] * 0.8
    top.c = np.array(RUBBLE) * (1 - k) + np.array(GRASS) * k
    B.mesh(ST, top)
    B.mesh(ST, cyl(1.95, 1.9, 9.0, ASHLAR, 12, caps=False).T(36.4, 12.6, 25.6))
    B.mesh(BR, cyl(2.3, 1.95, 12.6 + 0.6 - float(M(36.4, 25.6)), TALUS, 12, caps=False).T(36.4, float(M(36.4, 25.6)) - 0.6, 25.6))
    B.mesh(ST, cap(circle(36.4, 25.6, 1.9, 12), 21.6, RUBBLE))


# ── The inner castle ─────────────────────────────────────────────────────────
I_BANDS = [(18.6, 19.2), (22.0, 22.7), (25.0, 25.8)]


def inner_castle():
    host_t = {k: (v[0], v[1], 3.4) for k, v in IN_C.items()}
    for i, f in enumerate(faces(IN)):
        # the footing: grey brick, a little battered
        a, b = f.P(-0.4, LIZA - 0.1, 0.45), f.P(f.L + 0.4, LIZA - 0.1, 0.45)
        B.add(BR, [a, b, f.P(f.L, 15.9), f.P(0, 15.9)], TALUS, (f.n[0], 0.3, f.n[1]))
        brick(f, 15.9, I_A + 0.4, I_BANDS)
        fo = Face(f.a + f.n * OUTW, f.a + f.t * f.L + f.n * OUTW)
        c = f.a + f.t * f.L * (0.5 if f.n[1] < 0.9 else 0.52)
        yard = f.L < 6 or (f.n[1] < -0.9 and f.a[1] > -15)
        turret = [] if yard else [(c[0], c[1], 1.3)]
        sp = spans_of(f, list(host_t.values()) + turret)
        for a, b in sp:
            crown(fo, I_A, I_WALK, a, b, merlons=not yard, arches=not yard)
        if yard:
            continue
        k = int(f.L / 7.5)
        for j in range(k):
            u = sp[0][0] + (j + 0.5) * (sp[-1][1] - sp[0][0]) / k
            slit(f, u, 17.2)
            if j % 2 == 0:
                slit(f, u + 2.2, 24.0, s=0.8)
        window(f, f.L * (0.62 if f.n[1] > 0 else 0.36), 19.9)
        if f.n[1] > 0.9:                                    # the round turret of the south front goes down to the ground
            q = c + f.n * 0.9
            big_turret(q[0], q[1], 1.95, I_A + 1.0, LIZA - 0.1, f.n, bands=I_BANDS + [(15.9, 16.4)])
        else:
            q = c + f.n * 0.35
            garita(q[0], q[1], 1.55, I_A + 0.45, out=f.n, host=IN, shaft=7.4 if f.n[0] > 0.9 else 5.8, cone=2.2, seg=10, c=BRICK, bands=I_BANDS)
    # gate of the yard, in the short wall next to the keep
    f = [f for f in faces(IN) if f.n[1] < -0.9 and f.a[1] > -15][0]
    f.poly(ST, arch(f.L - 2.8, LIZA, LIZA + 2.9, 1.5)[0:], STONE, 0.5)
    f.poly(ST, arch(f.L - 2.8, LIZA, LIZA + 2.9, 1.15)[0:], DOOR, 0.54)
    # the wall walk, the tile roofs of the palace and its flat edge round the courtyard
    O = [(-19.3, -16.8), (2.9, -16.8), (2.9, -11.6), (16.2, -11.6), (16.4, 13.2), (-19.3, 13.2)]
    I = [(-10.17, -9.0), (8.0, -9.4), (8.7, 6.495), (-10.1, 8.2)]
    B.mesh(ST, refine(cap(IN, I_WALK, PAVING, holes=[O]), 9.0))
    B.mesh(BR, walls(O, I_WALK, RIDGE, BRICK))
    o3 = lambda k: (O[k][0], RIDGE, O[k][1]); i3 = lambda k: (I[k][0], EAVE, I[k][1])  # noqa: E731
    v = (2.9, EAVE, -9.29)
    for q in ([o3(0), o3(1), v, i3(0)], [o3(2), o3(3), i3(1), v], [o3(3), o3(4), i3(2), i3(1)], [o3(4), o3(5), i3(3), i3(2)], [o3(5), o3(0), i3(0), i3(3)]):
        q = np.array(q)
        for t in ((0, 1, 2), (0, 2, 3)):
            m = refine(Mesh(q[list(t)], [(0, 1, 2)], TILE), 7.0)
            m.c = m.c * (0.86 + 0.3 * fbm(m.v, 0.2, 23, 2))[:, None]
            if np.cross(q[t[1]] - q[t[0]], q[t[2]] - q[t[0]])[1] < 0:
                m.f = m.f[:, ::-1]
            B.mesh(ST, m)
    B.add(BR, [o3(1), o3(2), v], BRICK, (-1, 0, 0))
    B.mesh(ST, cap([I[0], I[1], I[2], COURT[3], COURT[2], COURT[1]], FLAT, FLAT_C))
    for k in (0, 1, 2):
        a, b = I[k], I[k + 1] if k < 2 else COURT[3]
        nn = ((0, 0, 1), (-1, 0, 0), (0, 0, -1))[k]
        B.add(ST, [(a[0], FLAT, a[1]), (b[0], FLAT, b[1]), (b[0], EAVE, b[1]), (a[0], EAVE, a[1])], TILE_D, nn)
    # the courtyard: brick walls with windows; on its west side the double gallery
    sw, nw, ne, se = [np.array(p) for p in COURT]
    B.mesh(ST, cap(COURT, PATIO, PAVING))
    for a, b, top, kind in ((sw, nw, EAVE, "gallery"), (nw, ne, FLAT + 0.7, "w"), (ne, se, FLAT + 0.7, "w"), (se, sw, EAVE, "w")):
        f = Face(a, b)
        if f.n @ (np.mean(COURT, 0) - a) < 0:
            f = Face(b, a)
        if kind == "w":
            f.quad(BR, 0, f.L, PATIO, top, PATIO_C)
            k = 5
            for j in range(k):
                for y in (15.3, 18.6, 21.9):
                    window(f, (j + 0.5) * f.L / k, y, 0.9, 1.2, frame=(0.78, 0.68, 0.58))
            if top < EAVE:                                  # the low parapet between the court and the flat roof
                f.box(BR, -0.45, f.L + 0.45, FLAT, top, -0.45, 0.0, BRICK, "b")
                f.quad(ST, -0.45, f.L + 0.45, top - 0.02, top + 0.02, COPING, 0.02)
                B.add(ST, [f.P(-.45, top + .02, .02), f.P(f.L + .45, top + .02, .02), f.P(f.L + .45, top + .02, -.45), f.P(-.45, top + .02, -.45)], COPING, UP)
        else:
            k = 5; p = f.L / k
            pierced(BR, f, 0, f.L, PATIO, 18.3, [((j + 0.5) * p, PATIO, PATIO + 2.2, p * 0.38) for j in range(k)], 0.5, PATIO_C, BRICK_D, back=False)
            pierced(ST, f, 0, f.L, 18.3, 22.0, [((j + 0.5) * p, 18.3, 20.4, p * 0.43) for j in range(k)], 0.4, STONE, STONE, back=False)
            f.quad(ST, 0, f.L, 18.35, 19.2, STONE_D, -0.2)
            for y0, y1 in ((PATIO, 18.3), (18.3, 22.0)):
                f.quad(BR, 0, f.L, y0, y1, (0.42, 0.29, 0.23), -2.6)
            for y in (PATIO, 18.3):
                for u, nn in ((0, f.t), (f.L, -f.t)):
                    B.add(BR, [f.P(u, y, -.4), f.P(u, y, -2.6), f.P(u, y + 4, -2.6), f.P(u, y + 4, -.4)], PATIO_C, (nn[0], 0, nn[1]))
            B.add(ST, [f.P(0, PATIO, 0), f.P(f.L, PATIO, 0), f.P(f.L, PATIO, -2.6), f.P(0, PATIO, -2.6)], PAVING, UP)
            B.add(ST, [f.P(0, 18.3, -.4), f.P(f.L, 18.3, -.4), f.P(f.L, 18.3, -2.6), f.P(0, 18.3, -2.6)], PAVING, UP)
            B.add(ST, [f.P(0, 22.0, .25), f.P(f.L, 22.0, .25), f.P(f.L, 22.7, -1.0), f.P(0, 22.7, -1.0)], TILE, UP)
            f.quad(BR, 0, f.L, 22.7, EAVE + 0.25, PATIO_C, -1.0)
            for u, nn in ((0, f.t), (f.L, -f.t)):           # its ends, over the lean-to roof
                B.add(BR, [f.P(u, 21.9, 0), f.P(u, 21.9, -1.0), f.P(u, EAVE + .3, -1.0), f.P(u, EAVE, 0)], PATIO_C, (nn[0], 0, nn[1]))
            for j in range(k):
                window(f, (j + 0.5) * p, 23.3, 0.9, 1.3, w=-1.0, frame=(0.78, 0.68, 0.58))


def inner_towers():
    for k, (cx, cz) in IN_C.items():
        o = np.array([cx, cz]); o = o / np.linalg.norm(o)
        oct_tower(cx, cz, 3.75, IT_A, IT_A + .3, low=LIZA - 0.1, bands=I_BANDS + [(14.1, 15.9)], gr=1.32, skip=lambda n: float(n @ o) < -0.55)
        R = 3.75 / math.cos(math.pi / 8)
        a, b = ccw(circle(cx, cz, R + 0.7, 8)), ccw(circle(cx, cz, R + 0.02, 8))
        for i in range(8):
            j = (i + 1) % 8; th = math.pi / 4 * (i + .5)
            B.add(BR, [(a[i][0], LIZA - .1, a[i][1]), (a[j][0], LIZA - .1, a[j][1]), (b[j][0], 16.2, b[j][1]), (b[i][0], 16.2, b[i][1])],
                  TALUS, (math.cos(th), .3, math.sin(th)))


K_BANDS = [(K_A - 7.4, K_A - 6.4), (K_A - 10.7, K_A - 9.7), (K_A - 14.0, K_A - 13.2), (K_A - 17.3, K_A - 16.6)]


def keep():
    for f in faces(KEEP):
        brick(f, LIZA - 0.1, K_A + 0.4, K_BANDS)
        fo = Face(f.a + f.n * OUTW, f.a + f.t * f.L + f.n * OUTW)
        crown(fo, K_A, K_A + 0.4, 1.9, f.L - 1.9, merlons=False)
        for s in (0.36, 0.64):
            q = f.a + f.t * f.L * s + f.n * 0.35
            garita(q[0], q[1], 0.95, K_A + 0.02, out=f.n, host=KEEP, shaft=4.7, cone=2.0, c=BRICK, sl=False, a0=math.atan2(f.n[1], f.n[0]) + math.pi / 8)
        for u in (0.22, 0.5, 0.78):
            merlon(fo, f.L * u, 1.25, K_A, 0.8)
        window(f, f.L * 0.235, K_A - 2.9, 0.75, 1.2)
        window(f, f.L * 0.765, K_A - 2.9, 0.75, 1.2)
        window(f, f.L * 0.7, K_A - 8.6, 0.8, 1.2)
        slit(f, f.L * 0.35, 21.0)
    ctr = np.mean(KEEP, 0)
    for x, z, r in KEEP_T:
        o = np.array([x, z]) - ctr; o /= np.linalg.norm(o)
        big_turret(x, z, r, K_A + 0.03, LIZA - 0.1, o, bands=K_BANDS, k=5)
    ring_top(ccw(offset(KEEP, -0.1)), K_A + 0.35, PAVING, ST)
    # the flag
    x, z = 21.0, -16.0
    B.mesh(ST, cyl(0.06, 0.05, 6.5, (0.8, 0.8, 0.8), 6).T(x, K_A + 0.35, z))
    for a, b, c in ((0.0, 0.4, FLAG_R), (0.4, 1.2, FLAG_Y), (1.2, 1.6, FLAG_R)):
        B.add(ST, [(x, K_A + 5.1 + a, z), (x + 2.4, K_A + 4.95 + a, z + .3), (x + 2.4, K_A + 4.95 + b, z + .3), (x, K_A + 5.1 + b, z)], c, (0, 0, 1))


def build():
    global B
    parts = []
    for name, fn in (("keep", [keep]), ("inner_castle", [inner_castle, inner_towers]), ("outer_enclosure", [outer_walls, outer_towers, east_gate]),
                     ("moat", [town_wall, moat])):
        B = Bag()
        for g in fn:
            g()
        for mat, (V, F, C) in B.d.items():
            m = Mesh(V, F, np.array(C))
            if name != "moat":
                m.c = m.c * (0.94 + 0.12 * fbm(m.v, 0.12, 11, 2))[:, None]
            if mat != ST:                                   # Offlined shows warm colours more vivid than they are here
                L = m.c @ np.array([0.299, 0.587, 0.114])
                m.c = (L[:, None] + (m.c - L[:, None]) * 0.55) * 1.08
            m.c = np.clip(m.c, 0, 1)
            parts.append((f"{name}_{mat}", m, {"material": mat}))
    return parts


def main():
    parts = build()
    out_dir = ROOT / "models" / QID
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.92, materials={BR: {"roughness": 0.92}, FL: {"roughness": 0.92}})
    meta = out_dir / "meta.json"
    mj = json.loads(meta.read_text(encoding="utf-8"))
    mj["triangles"] = int(tris)
    meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB, y0 = {Y0:.2f} m")
    for name, m, _ in parts:
        print(f"  {name}: {m.tris} tris, y {m.v[:, 1].min():.1f}..{m.v[:, 1].max():.1f}")


if __name__ == "__main__":
    main()
