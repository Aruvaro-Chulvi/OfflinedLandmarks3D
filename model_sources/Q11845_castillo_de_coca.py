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
from meshkit import Mesh, merge, box, cyl, lathe, cap, walls, offset, ring_area, fbm, write_glb  # noqa: E402
from review_ground import load_terrain  # noqa: E402

QID = "Q11845"
HEADING = 181.5
GROUND_AT = (0.0, 46.0)
rng = np.random.default_rng(1473)

BRICK = (0.80, 0.55, 0.42)       # the warm pink-orange brick
BRICK_D = (0.70, 0.47, 0.36)     # older, weathered brick (talus, counterscarp)
LIME = (0.89, 0.81, 0.69)        # lime courses and light bands
BRICK_L = (0.86, 0.66, 0.53)     # the light flutes of the garitones
STONE = (0.92, 0.89, 0.82)       # limestone frames of the arrow slits
TALUS = (0.66, 0.51, 0.40)
GRASS = (0.50, 0.50, 0.31)       # dry grass of the moat floor
GRAVEL = (0.76, 0.68, 0.56)      # liza, walks
APRON = (0.62, 0.58, 0.45)
TILE = (0.66, 0.37, 0.27)
PAVING = (0.72, 0.62, 0.52)
DARK = (0.10, 0.08, 0.07)
DOOR = (0.26, 0.18, 0.12)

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
LIZA = 13.0
OW_TAL = 8.5                  # top of the talus of the outer enclosure
OW_WALK = 17.4                # outer wall walk
OW_PAR = OW_WALK + 1.0
IN_TAL = 15.0
IN_WALK = 27.9
IN_PAR = IN_WALK + 1.0
EAVES, RIDGE = 26.2, 28.2
PATIO = 14.0
K_TOP = 35.4                  # keep: top of the walls (parapet)
K_TUR = 37.6                  # keep: corner turrets


# ── Small helpers ────────────────────────────────────────────────────────────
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


def bands(y0, y1, period, lw, base=BRICK, light=LIME, phase=0.0):
    """Horizontal courses: [(ya, yb, colour)] from y0 to y1, a light course of lw every period."""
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


def striped_walls(ring, y0, y1, period, lw, base=BRICK, light=LIME, hole=False, phase=0.0):
    return merge([walls(ring, a, b, c, hole=hole) for a, b, c in bands(y0, y1, period, lw, base, light, phase)])


def ribbed(ring, y0, y1, c1=BRICK, c2=LIME):
    """Walls round a small ring with alternate faces in two colours (the fluted brick of the garitones)."""
    m = walls(ring, y0, y1, c1)
    for k in range(len(ring)):
        if k % 2:
            m.c[4 * k:4 * k + 4] = c2
    return m


def zigzag(ring, ya, yb, step=1.1, c1=BRICK, c2=LIME, w=0.06):
    """A saw-tooth (diamond) frieze: a row of triangles of two colours along the outer face of a ring."""
    V, F, C = [], [], []
    for a, b, L, t, n in edges(ring):
        k = max(1, int(round(L / step)))
        for j in range(k):
            u0, u1 = j * L / k, (j + 1) * L / k
            um = (u0 + u1) / 2
            p = lambda u, y: (a[0] + t[0] * u + n[0] * w, y, a[1] + t[1] * u + n[1] * w)  # noqa: E731
            for tri, col in (((p(u0, ya), p(um, yb), p(u1, ya)), c2), ((p(u0, ya), p(u0, yb), p(um, yb)), c1),
                             ((p(um, yb), p(u1, yb), p(u1, ya)), c1)):
                o = len(V); V += list(tri); F.append((o, o + 1, o + 2)); C += [col] * 3
    m = Mesh(V, F, np.array(C))
    # wind outwards
    v = m.v; f = m.f
    nn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    ctr = np.mean(np.array(ring), 0)
    mid = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3
    out = (mid[:, 0] - ctr[0]) * nn[:, 0] + (mid[:, 2] - ctr[1]) * nn[:, 2] < 0
    m.f[out] = m.f[out][:, ::-1]
    return m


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


def band(P, y0, h, d, c=LIME):
    """A projecting band: ring d out from P, tapering in below (corbels), h tall."""
    O = offset(P, d)
    return merge([walls(O, y0 + 0.45 * h, y0 + h, c), cap(O, y0 + h, c, holes=[P]), taper(P, O, y0, y0 + 0.45 * h, BRICK_D)])


def merlons_poly(P, y, depth=0.6, h=1.2, step=2.3, mw=1.1, c=BRICK, caps=True, skip=None, minlen=0.0):
    out = []
    for a, b, L, t, n in edges(P):
        if L < minlen or (skip and skip(a, b, n)):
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
            if caps:
                out.append(f.pyramid(u - mw / 2, u + mw / 2, y + h, -depth, 0.0, 0.45, LIME))
    return out


def merlons_circle(cx, cz, r, y, step=2.0, mw=0.9, depth=0.55, h=1.1, c=BRICK):
    n = max(4, int(round(2 * math.pi * r / step)))
    out = []
    for k in range(n):
        th = 2 * math.pi * (k + 0.5) / n
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
        out.append(f.slab(-mw / 2, mw / 2, y, y + h, -depth, 0.0, c))
        out.append(f.pyramid(-mw / 2, mw / 2, y + h, -depth, 0.0, 0.4, LIME))
    return out


def garita(cx, cz, yb, yt, r=1.0, seg=8):
    """A garitón: fluted round turret on a pointed corbel (point at yb − 2.4 r), cornice and four small merlons."""
    out = [lathe([(0.0, yb - 2.4 * r), (0.55 * r, yb - 1.2 * r), (r, yb)], LIME, seg)]
    ring = circle(cx, cz, r, seg, math.pi / seg)
    out[0].T(cx, 0, cz)
    out.append(ribbed(ring, yb, yt - 0.45, BRICK, BRICK_L))
    out.append(cyl(r + 0.15, r + 0.15, 0.45, LIME, seg).T(cx, yt - 0.45, cz))
    for k in range(4):
        th = math.pi / 4 + k * math.pi / 2
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * (r + 0.15), np.array([-nn[1], nn[0]]), nn)
        out.append(f.slab(-0.28, 0.28, yt, yt + 0.75, -0.45, 0.0, BRICK))
        out.append(f.pyramid(-0.28, 0.28, yt + 0.75, -0.45, 0.0, 0.3, LIME))
    return out


def slit(f, u, y, frame=STONE):
    """A cross-shaped arrow slit in a light stone frame."""
    return [f.poly([(u - 0.35, y - 0.6), (u + 0.35, y - 0.6), (u + 0.35, y + 0.6), (u - 0.35, y + 0.6)], frame, 0.05),
            f.poly([(u - 0.06, y - 0.45), (u + 0.06, y - 0.45), (u + 0.06, y + 0.45), (u - 0.06, y + 0.45)], DARK, 0.08),
            f.poly([(u - 0.22, y + 0.08), (u + 0.22, y + 0.08), (u + 0.22, y + 0.2), (u - 0.22, y + 0.2)], DARK, 0.08)]


# ── Plan ─────────────────────────────────────────────────────────────────────
# the outer way without the short cross wall it takes in at the south-east
_cut = [p for p in OUT_RAW if not (27.0 < p[0] < 37.2 and 12.0 < p[1] < 21.0)]
OUT = ccw(_cut)


def _sel(fn):
    return [p for p in OUT_RAW if fn(*p)]


CORNERS = {
    "nw": fit_circle(_sel(lambda x, z: x < -29.0 and z < -24.6)),
    "ne": fit_circle(_sel(lambda x, z: x > 22.7 and z < -30.4)),
    "se": fit_circle(_sel(lambda x, z: x > 24.0 and z > 31.3)),
    "sw": fit_circle(_sel(lambda x, z: x < -26.7 and z > 29.3)),
}
# semicircular turrets along the fronts (fitted by eye to the OSM bumps): (x, z, r)
TURRETS = [(-17.0, -29.7, 1.6), (-3.9, -31.0, 2.2), (12.2, -33.0, 1.4), (32.6, -10.8, 2.4), (34.2, -1.8, 2.3),
           (14.3, 32.7, 1.5), (0.9, 33.2, 2.4), (-15.0, 32.7, 1.8), (-32.6, 17.0, 1.4), (-34.6, 4.4, 1.9),
           (-35.6, -11.8, 1.3)]
# straight lines of the outer faces -> the core quadrilateral of the outer enclosure
CORE = ccw([line_x((-30.126, -27.918), (23.022, -34.809), (-30.874, 29.393), (-37.641, -24.644)),
            line_x((-30.126, -27.918), (23.022, -34.809), (29.529, -30.103), (34.918, 11.64)),
            line_x((25.517, 32.605), (-27.156, 32.318), (29.529, -30.103), (34.918, 11.64)),
            line_x((25.517, 32.605), (-27.156, 32.318), (-30.874, 29.393), (-37.641, -24.644))])
LZ = ccw(offset(CORE, -2.6))                 # inner face of the outer wall: the edge of the liza

IN_C = {"nw": (-23.0, -19.4), "ne": (22.9, -19.2), "se": (22.5, 17.5), "sw": (-19.4, 17.5)}
IN = ccw([IN_C["nw"], IN_C["ne"], IN_C["se"], IN_C["sw"]])
COURT = ccw(COURT_RAW)
KEEP_T = [fit_circle([p for p in KEEP_RAW if math.dist(p, c) < 2.6]) for c in
          ((9.1, -24.8), (22.0, -26.9), (23.0, -14.0), (10.7, -13.6))]
KEEP = ccw([(x, z) for x, z, r in KEEP_T])
FOSO = ccw(FOSO_RAW)

OCC = []                      # outlines where no slits go (towers in front)


# ── The moat ─────────────────────────────────────────────────────────────────
def smooth(a, k=2):
    a = np.asarray(a, float)
    return np.array([np.mean(np.take(a, range(i - k, i + k + 1), mode="wrap")) for i in range(len(a))])


def moat():
    out = []
    # counterscarp: battered brick from the floor (1.3 m in) up to the ground outside (sampled 5 m out)
    top_ring = FOSO
    bot_ring = ccw(offset(FOSO, -1.3))
    far = ccw(offset(FOSO, 5.0))
    floor_b = np.array([G(x, z) for x, z in ccw(offset(FOSO, -4.0))])
    ytop = smooth([G(x, z) for x, z in far], 1)
    ytop = np.maximum(ytop, smooth(floor_b, 1) + 1.2)
    ybot = floor_b - 1.0
    V, F = [], []
    n = len(top_ring)
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(bot_ring[i][0], ybot[i], bot_ring[i][1]), (bot_ring[j][0], ybot[j], bot_ring[j][1]),
              (top_ring[j][0], ytop[j], top_ring[j][1]), (top_ring[i][0], ytop[i], top_ring[i][1])]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    cs = Mesh(V, F, BRICK_D)
    # face it towards the castle (inwards)
    m = cs.v[cs.f].mean(1)
    nn = np.cross(cs.v[cs.f[:, 1]] - cs.v[cs.f[:, 0]], cs.v[cs.f[:, 2]] - cs.v[cs.f[:, 0]])
    bad = m[:, 0] * nn[:, 0] + m[:, 2] * nn[:, 2] > 0
    cs.f[bad] = cs.f[bad][:, ::-1]
    out.append(cs)
    # coping wall on top (not across the bridge) and the strip of ground outside
    cop_o = ccw(offset(FOSO, 0.0)); cop_i = ccw(offset(FOSO, -0.6))
    apron = ccw(offset(FOSO, 3.0))
    Vc, Fc, Va, Fa = [], [], [], []
    for i in range(n):
        j = (i + 1) % n
        mid = ((top_ring[i][0] + top_ring[j][0]) / 2, (top_ring[i][1] + top_ring[j][1]) / 2)
        bridge = mid[0] > 44 and -9.5 < mid[1] < -4.5
        if not bridge:
            yc0, yc1 = ytop[i], ytop[j]
            q = [(cop_i[i], yc0), (cop_i[j], yc1), (cop_o[j], yc1), (cop_o[i], yc0)]
            o = len(Vc)
            # top of the coping
            Vc += [(p[0], y + 0.9, p[1]) for p, y in q]; Fc += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
            # inner face of the coping
            o = len(Vc)
            Vc += [(cop_i[i][0], yc0 - 0.2, cop_i[i][1]), (cop_i[j][0], yc1 - 0.2, cop_i[j][1]),
                   (cop_i[j][0], yc1 + 0.9, cop_i[j][1]), (cop_i[i][0], yc0 + 0.9, cop_i[i][1])]
            Fc += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
            o = len(Vc)
            Vc += [(cop_o[i][0], yc0 - 0.2, cop_o[i][1]), (cop_o[j][0], yc1 - 0.2, cop_o[j][1]),
                   (cop_o[j][0], yc1 + 0.9, cop_o[j][1]), (cop_o[i][0], yc0 + 0.9, cop_o[i][1])]
            Fc += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        o = len(Va)
        Va += [(top_ring[i][0], ytop[i], top_ring[i][1]), (top_ring[j][0], ytop[j], top_ring[j][1]),
               (apron[j][0], ytop[j] - 0.05, apron[j][1]), (apron[i][0], ytop[i] - 0.05, apron[i][1])]
        Fa += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    cop = Mesh(Vc, Fc, LIME)
    mm = cop.v[cop.f].mean(1)
    nn = np.cross(cop.v[cop.f[:, 1]] - cop.v[cop.f[:, 0]], cop.v[cop.f[:, 2]] - cop.v[cop.f[:, 0]])
    vert = np.abs(nn[:, 1]) < 0.5 * np.linalg.norm(nn, axis=1)
    # vertical faces: inner one faces the castle, outer one faces out — decide by which ring they sit on
    d_in = np.array([min(math.dist((p[0], p[2]), q) for q in cop_i[::3]) for p in mm])
    d_out = np.array([min(math.dist((p[0], p[2]), q) for q in cop_o[::3]) for p in mm])
    want_in = d_in < d_out
    radial = mm[:, 0] * nn[:, 0] + mm[:, 2] * nn[:, 2]
    bad = vert & ((want_in & (radial > 0)) | (~want_in & (radial < 0)))
    cop.f[bad] = cop.f[bad][:, ::-1]
    out.append(flip_up_only(cop, ~vert))
    out.append(flip_up(Mesh(Va, Fa, APRON)))
    # the floor: a height field on the real ground, from under the counterscarp to under the outer talus
    step = 2.5
    xs = np.arange(-66.0, 66.01, step)
    X, Z = np.meshgrid(xs, xs)
    Y = G(X, Z)
    nx = len(xs)
    hole = ccw(offset(CORE, -4.0))
    V, F = [], []
    vid = {}

    def vix(i, j):
        if (i, j) not in vid:
            vid[(i, j)] = len(V); V.append((X[j, i], Y[j, i], Z[j, i]))
        return vid[(i, j)]
    for j in range(nx - 1):
        for i in range(nx - 1):
            cx, cz = X[j, i] + step / 2, Z[j, i] + step / 2
            corners = [(X[j, i], Z[j, i]), (X[j, i + 1], Z[j, i + 1]), (X[j + 1, i], Z[j + 1, i]), (X[j + 1, i + 1], Z[j + 1, i + 1])]
            if not any(inside(x, z, FOSO) for x, z in corners):
                continue
            if inside(cx, cz, hole):
                continue
            a, b, c, d = vix(i, j), vix(i + 1, j), vix(i, j + 1), vix(i + 1, j + 1)
            F += [(a, c, b), (b, c, d)]
    fl = flip_up(Mesh(V, F, GRASS))
    k = 0.9 + 0.18 * fbm(fl.v, 0.06, 7, 3)
    fl.c = np.clip(fl.c * k[:, None], 0, 1)
    out.append(fl)
    return out


def flip_up_only(m, sel):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = (np.cross(b - a, c - a)[:, 1] < 0) & sel
    m.f[down] = m.f[down][:, ::-1]
    return m


# ── The outer enclosure ──────────────────────────────────────────────────────
def outer_enclosure():
    out = []
    P = OUT
    foot = ccw(offset(P, 1.4))
    yfoot = [float(G(x, z)) - 1.2 for x, z in foot]
    # talus: from the foot (on the moat floor) up to OW_TAL, then the wall
    out.append(taper(P, foot, OW_TAL, 0, TALUS, y_out=yfoot))
    out.append(striped_walls(P, OW_TAL, OW_WALK - 0.9, 2.4, 0.3, phase=OW_TAL))
    out.append(walls(P, OW_TAL - 0.4, OW_TAL, LIME))
    out.append(cap(P, OW_WALK, GRAVEL, holes=[LZ]))
    out.append(walls(LZ, LIZA - 0.5, OW_WALK, BRICK, hole=True))
    out.append(band(P, OW_WALK - 0.9, 0.9, 0.35))
    BO = ccw(offset(P, 0.35))
    out.append(parapet_ring(BO, OW_WALK, OW_PAR, 0.55))
    out += merlons_poly(BO, OW_PAR, depth=0.55, h=1.3, step=2.6, mw=1.2, minlen=3.0)
    # the liza
    out.append(cap(LZ, LIZA, GRAVEL))
    # arrow slits with their light frames on the straight fronts
    sl = []
    for a, b, L, t, n in edges(P):
        if L < 6:
            continue
        f = Face(a, t, n)
        k = int(L // 6.5)
        for j in range(k):
            u = (j + 0.5) * L / k
            sl += slit(f, u, OW_TAL + 4.2)
    out.append(merge(sl))
    return out


def corner_tower(name):
    cx, cz, r = CORNERS[name]
    out = []
    seg = 16
    R = circle(cx, cz, r, seg)
    Rf = circle(cx, cz, r + 1.8, seg)
    yf = [float(G(x, z)) - 1.2 for x, z in Rf]
    out.append(taper(R, Rf, OW_TAL + 1.5, 0, TALUS, y_out=yf))
    top = OW_WALK + 1.6
    out.append(striped_walls(R, OW_TAL + 1.5, top - 1.0, 1.7, 0.35, phase=0.3))
    out.append(zigzag(R, top - 2.4, top - 1.6, step=1.2))
    out.append(band(R, top - 1.0, 1.0, 0.4))
    RO = circle(cx, cz, r + 0.4, seg)
    out.append(parapet_ring(RO, top, top + 1.0, 0.55))
    out.append(cap(circle(cx, cz, r, seg), top, GRAVEL))
    # the crown of garitones round the top
    ng = 6 if r > 4.5 else 5
    ang0 = math.atan2(cz, cx)
    for k in range(ng):
        th = ang0 + (k - (ng - 1) / 2) * (2 * math.pi * 0.62 / ng)      # on the outer side of the tower
        gx, gz = cx + (r + 0.25) * math.cos(th), cz + (r + 0.25) * math.sin(th)
        out += garita(gx, gz, top - 5.0, top + 2.4, 1.0)
    out += merlons_circle(cx, cz, r + 0.4, top + 1.0, step=2.4)
    for k in range(3):
        th = ang0 + (k - 1) * 0.7
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
        out += slit(f, 0.0, OW_TAL + 4.0 + 0.0 * k)
    return out


def turrets():
    out = []
    for x, z, r in TURRETS:
        seg = 10
        R = circle(x, z, r, seg)
        Rf = circle(x, z, r + 0.9, seg)
        yf = [float(G(px, pz)) - 1.2 for px, pz in Rf]
        out.append(taper(R, Rf, OW_TAL, 0, TALUS, y_out=yf))
        top = OW_WALK + 0.8
        out.append(striped_walls(R, OW_TAL, top, 1.7, 0.3, phase=0.3))
        out.append(cap(circle(x, z, r, seg), top, GRAVEL))
        out.append(band(R, top - 0.6, 0.6, 0.25))
        out += merlons_circle(x, z, r + 0.25, top, step=1.8, mw=0.8, depth=0.45, h=1.4)
    return out


def east_gate_and_bridge():
    out = []
    # the gate between the two turrets on the east front: an arch over the deck
    a, b = np.array((33.49, -8.298)), np.array((33.869, -4.398))
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([t[1], -t[0]])
    if n[0] < 0:
        n = -n; a, b = b, a; t = -t
    L = float(np.linalg.norm(b - a))
    f = Face(a, t, n)
    deck0 = LIZA + 0.4
    out.append(f.poly(arch_pts(L / 2, deck0, deck0 + 2.6, 1.4, 8), DOOR, 0.06))
    out.append(f.poly(arch_pts(L / 2, deck0 - 0.05, deck0 + 2.75, 1.7, 8), STONE, 0.04))
    # the bridge: deck from the gate to the street, two brick arches on piers
    x0, x1 = 34.2, 48.5
    z0, z1 = -8.65, -5.15
    y1 = float(G(51.0, -6.9))
    y1 = max(y1, deck0 + 0.3)
    nseg = 6
    V, F = [], []
    for s in range(nseg + 1):
        x = x0 + (x1 - x0) * s / nseg
        y = deck0 + (y1 - deck0) * s / nseg
        V += [(x, y, z0), (x, y, z1)]
    for s in range(nseg):
        o = 2 * s
        F += [(o, o + 1, o + 3), (o, o + 3, o + 2)]
    out.append(flip_up(Mesh(V, F, GRAVEL)))
    # the body under the deck (sides), arches as dark openings
    for zz, sgn in ((z0, -1), (z1, 1)):
        Vs, Fs = [], []
        for s in range(nseg + 1):
            x = x0 + (x1 - x0) * s / nseg
            y = deck0 + (y1 - deck0) * s / nseg
            Vs += [(x, float(G(x, zz)) - 1.0, zz), (x, y + 1.0, zz)]
        for s in range(nseg):
            o = 2 * s
            Fs += [(o, o + 2, o + 1), (o + 1, o + 2, o + 3)] if sgn > 0 else [(o, o + 1, o + 2), (o + 1, o + 3, o + 2)]
        out.append(Mesh(Vs, Fs, BRICK_D))
        # parapet top
        Vp, Fp = [], []
        for s in range(nseg + 1):
            x = x0 + (x1 - x0) * s / nseg
            y = deck0 + (y1 - deck0) * s / nseg
            Vp += [(x, y + 1.0, zz), (x, y + 1.0, zz - sgn * 0.45)]
        for s in range(nseg):
            o = 2 * s
            Fp += [(o, o + 1, o + 3), (o, o + 3, o + 2)]
        out.append(flip_up(Mesh(Vp, Fp, LIME)))
        Vq, Fq = [], []
        for s in range(nseg + 1):
            x = x0 + (x1 - x0) * s / nseg
            y = deck0 + (y1 - deck0) * s / nseg
            Vq += [(x, y, zz - sgn * 0.45), (x, y + 1.0, zz - sgn * 0.45)]
        for s in range(nseg):
            o = 2 * s
            Fq += [(o, o + 1, o + 2), (o + 1, o + 3, o + 2)] if sgn > 0 else [(o, o + 2, o + 1), (o + 1, o + 2, o + 3)]
        out.append(Mesh(Vq, Fq, BRICK))
        # two arches
        for xc in (38.6, 43.6):
            yb = float(G(xc, zz)) + 0.2
            ys = deck0 + (y1 - deck0) * (xc - x0) / (x1 - x0) - 2.0
            hw = 1.9
            pts = arch_pts(0.0, yb, ys, hw, 8)
            V2 = [(xc + u, y, zz + sgn * 0.05) for u, y in pts]
            F2 = [(0, i, i + 1) for i in range(1, len(V2) - 1)]
            m = Mesh(V2, F2, DARK)
            nn = np.cross(np.array(V2[1]) - np.array(V2[0]), np.array(V2[2]) - np.array(V2[0]))
            if nn[2] * sgn < 0:
                m.f = m.f[:, ::-1]
            out.append(m)
    return out


# ── The inner castle ─────────────────────────────────────────────────────────
def inner_castle():
    out = []
    P = IN
    foot = ccw(offset(P, 1.1))
    out.append(taper(P, foot, IN_TAL, LIZA - 0.3, TALUS))
    out.append(walls(P, IN_TAL - 0.3, IN_TAL, LIME))
    out.append(striped_walls(P, IN_TAL, IN_WALK - 2.2, 2.2, 0.3, phase=IN_TAL))
    out.append(zigzag(P, IN_WALK - 2.2, IN_WALK - 1.0, step=1.2))
    out.append(walls(P, IN_WALK - 2.2, IN_WALK - 1.0, BRICK))
    out.append(band(P, IN_WALK - 1.0, 1.0, 0.45))
    PO = ccw(offset(P, 0.45))
    out.append(parapet_ring(PO, IN_WALK, IN_PAR, 0.6))
    out += merlons_poly(PO, IN_PAR, depth=0.6, h=1.3, step=2.3, mw=1.2,
                        skip=lambda a, b, n: False)
    # the walk round the roofs, the palace ranges and the patio
    E = ccw(offset(P, -3.4))
    out.append(cap(P, IN_WALK, PAVING, holes=[E]))
    out.append(walls(E, EAVES, IN_WALK, BRICK, hole=True))
    C = COURT
    # pair each corner of E with the nearest corner of the patio
    Cc = list(C)
    k0 = min(range(4), key=lambda k: math.dist(Cc[k], E[0]))
    Cc = Cc[k0:] + Cc[:k0]
    Rm = [((e[0] + c[0]) / 2, (e[1] + c[1]) / 2) for e, c in zip(E, Cc)]
    roof = merge([taper(E, Rm, EAVES, RIDGE, TILE), taper(Rm, Cc, RIDGE, EAVES, TILE)])
    out.append(flip_up(roof))
    # the patio: walls down to the floor, two storeys of arcades
    out.append(walls(C, PATIO, EAVES, BRICK, hole=True))
    out.append(cap(C, PATIO, PAVING))
    for a, b, L, t, n in edges(C):
        f = Face(a, -t, -n)
        k = max(3, int(L / 2.9))
        for j in range(k):
            u = -(j + 0.5) * L / k
            hw = L / k * 0.34
            out.append(f.poly(arch_pts(u, PATIO, PATIO + 3.4, hw, 5), DARK, 0.05))
            out.append(f.poly(arch_pts(u, PATIO + 5.6, PATIO + 8.0, hw * 0.85, 5), DARK, 0.05))
    # garitones along the fronts and a few slits
    for a, b, L, t, n in edges(P):
        f = Face(a, t, n)
        k = max(1, int(L / 8.5))
        for j in range(k):
            u = (j + 0.5) * L / k
            if L > 30 and abs(u - L / 2) < 3 and n[1] > 0.9:
                continue                                 # the round turret in the middle of the south front
            p = a + t * u + n * 1.05
            if inside(p[0], p[1], KEEP) or math.dist(p, IN_C["ne"]) < 8:
                continue
            out += garita(p[0], p[1], IN_WALK - 5.5, IN_PAR + 1.2, 0.95)
        for j in range(max(1, int(L / 6.0))):
            u = (j + 0.75) * L / max(1, int(L / 6.0))
            if u > L - 2:
                continue
            p = a + t * u
            if inside(p[0], p[1], KEEP):
                continue
            out += slit(f, u, IN_TAL + 4.5)
            if j % 2 == 0:
                out += slit(f, u - 2.0, IN_TAL + 8.8)
    return out


def inner_tower(name):
    cx, cz = IN_C[name]
    r = 4.4
    out = []
    R = circle(cx, cz, r, 8, math.pi / 8)
    Rf = circle(cx, cz, r + 1.2, 8, math.pi / 8)
    out.append(taper(R, Rf, IN_TAL, LIZA - 0.3, TALUS))
    top = IN_PAR + 1.5
    out.append(striped_walls(R, IN_TAL, top - 1.0, 1.9, 0.35, phase=0.2))
    out.append(zigzag(R, top - 3.2, top - 2.2, step=1.15))
    out.append(band(R, top - 1.0, 1.0, 0.45))
    RO = circle(cx, cz, r + 0.45, 8, math.pi / 8)
    out.append(parapet_ring(RO, top, top + 0.9, 0.55))
    out.append(cap(R, top, PAVING))
    out += merlons_poly(RO, top + 0.9, depth=0.5, h=1.1, step=2.2, mw=1.0)
    # wrapped in garitones (one on each outer face, a pair on the corner)
    ang_out = math.atan2(cz, cx)
    for k in range(8):
        th = math.pi / 8 + k * math.pi / 4 + math.pi / 8
        if math.cos(th - ang_out) < -0.35:
            continue                                   # not on the side towards the patio
        gx, gz = cx + (r * math.cos(math.pi / 8) + 0.55) * math.cos(th), cz + (r * math.cos(math.pi / 8) + 0.55) * math.sin(th)
        out += garita(gx, gz, top - 6.0, top + 2.0, 1.0)
    return out


def middle_turret():
    """The round turret in the middle of the south front of the inner castle."""
    a, b = np.array(IN_C["sw"]), np.array(IN_C["se"])
    c = (a + b) / 2
    r = 2.6
    out = []
    R = circle(c[0], c[1] + 1.0, r, 14)
    out.append(striped_walls(R, LIZA - 0.3, IN_PAR + 1.6, 1.7, 0.35, phase=0.2))
    out.append(band(R, IN_PAR + 1.6, 0.8, 0.3))
    out.append(cap(circle(c[0], c[1] + 1.0, r + 0.3, 14), IN_PAR + 2.4, PAVING))
    out += merlons_circle(c[0], c[1] + 1.0, r + 0.3, IN_PAR + 2.4, step=1.9, mw=0.85)
    f = Face(np.array([c[0], c[1] + 1.0 + r]), np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    out += slit(f, 0.0, IN_TAL + 6.0)
    out.append(f.poly([(-0.45, IN_WALK - 4.0), (0.45, IN_WALK - 4.0), (0.45, IN_WALK - 2.6), (-0.45, IN_WALK - 2.6)], DARK, 0.06))
    return out


def keep():
    out = []
    K = KEEP
    out.append(taper(K, ccw(offset(K, 1.0)), IN_TAL, LIZA - 0.3, TALUS))
    out.append(striped_walls(K, IN_TAL, K_TOP - 3.4, 1.9, 0.32, phase=0.1))
    out.append(zigzag(K, K_TOP - 3.4, K_TOP - 2.0, step=1.25))
    out.append(walls(K, K_TOP - 3.4, K_TOP - 2.0, BRICK))
    out.append(walls(K, K_TOP - 2.0, K_TOP - 1.0, BRICK))
    out.append(band(K, K_TOP - 1.0, 1.0, 0.5))
    KO = ccw(offset(K, 0.5))
    out.append(parapet_ring(KO, K_TOP, K_TOP + 1.0, 0.6))
    out.append(cap(K, K_TOP, PAVING))
    out += merlons_poly(KO, K_TOP + 1.0, depth=0.55, h=1.2, step=2.3, mw=1.1)
    # the four round corner turrets, banded, rising above the walls
    for x, z, r in KEEP_T:
        R = circle(x, z, r, 12)
        out.append(striped_walls(R, LIZA - 0.3, K_TUR - 0.8, 1.9, 0.32, phase=0.1))
        out.append(band(R, K_TUR - 0.8, 0.8, 0.3))
        out.append(cap(circle(x, z, r + 0.3, 12), K_TUR, PAVING))
        out += merlons_circle(x, z, r + 0.3, K_TUR, step=1.7, mw=0.8, depth=0.45)
    # a garitón in the middle of each face, slits and windows
    for a, b, L, t, n in edges(K):
        f = Face(a, t, n)
        p = a + t * (L / 2) + n * 1.0
        out += garita(p[0], p[1], K_TOP - 6.5, K_TOP + 2.0, 1.0)
        out += slit(f, L * 0.28, IN_TAL + 5.0)
        out += slit(f, L * 0.72, IN_TAL + 10.0)
        out.append(f.poly([(L * 0.3 - 0.5, K_TOP - 7.0), (L * 0.3 + 0.5, K_TOP - 7.0), (L * 0.3 + 0.5, K_TOP - 5.6),
                           (L * 0.3 - 0.5, K_TOP - 5.6)], DARK, 0.05))
    return out


def build():
    parts = [("moat", merge(moat())),
             ("outer_enclosure", merge(outer_enclosure() + turrets())),
             ("outer_towers", merge(sum((corner_tower(k) for k in CORNERS), []))),
             ("east_gate_bridge", merge(east_gate_and_bridge())),
             ("inner_castle", merge(inner_castle() + middle_turret())),
             ("inner_towers", merge(sum((inner_tower(k) for k in ("nw", "se", "sw")), []))),
             ("keep", merge(keep()))]
    return parts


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
    print(f"{tris} triangles, {size / 1e6:.2f} MB, y0 = {Y0:.2f} m")
    for name, m in named:
        print(f"  {name}: {m.tris} tris, y {m.v[:, 1].min():.1f}..{m.v[:, 1].max():.1f}")


if __name__ == "__main__":
    main()
