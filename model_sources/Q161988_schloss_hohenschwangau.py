"""
Schloss Hohenschwangau (Q161988), Schwangau, Bavaria — the castle on its wooded hill, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: rebuilt 1833–1837 for Crown Prince Maximilian (later King Maximilian II) on the walls of the
medieval castle of Schwanstein, after designs by the architectural painter Domenico Quaglio (died 1837),
continued by Joseph Daniel Ohlmüller (died 1839) with Georg Friedrich Ziebland (died 1873), who also built the
Fürstenbau (1853/54) and the Kavaliersbau (1851–1855). Public domain.

What is modelled:
- The main building (Hauptbau): four storeys in yellow-ochre render with white trim, crenellated parapets with
  terracotta caps on a white corbel frieze, the slate hipped roof of the central block with its little lantern
  and the white swan on top; the three round corner towers (the tall north-west tower next to the gate, the
  two towers of the garden front with the flag) and the octagonal east tower with its corbelled crenellated
  top; the two bays and the stepped gables of the garden front, rows of neo-Gothic windows.
- The gatehouse on the north-west with its passage and the two slender turrets with slate spires; the low
  terrace building against the courtyard front.
- The Fürstenbau (former upper stables: two storeys, crenellated eaves, tiled gabled roof, the polygonal
  south-west corner tower) and the Kavaliersbau (two storeys, crenellated eaves, tiled gabled roof with
  stepped gables, the round stair tower where it meets the Fürstenbau).
- The courtyard with the Marienbrunnen; the crenellated curtain walls; the castle garden: the
  Schwanenbrunnen in its rings of box hedges, the Lion fountain (Löwenbrunnen) on its terrace with the lime
  trees, the Gänsemännchenbrunnen; the walled drive up to the inner gatehouse with the outer gate (Außentor),
  and the start of the road below it.
- The hilltop: the castle plateau and a skirt of wooded slope falling about 25 m on every side, with trees.
- Not modelled: the interiors, the orangery (Christkönigskapelle) below the hill, the village, the lakes.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap building relation 21792860 (outline way 177870937 and its building:part ways
  1571641110–1571641118), ways 1549667347 (gatehouse), 1549449059 (terrace building), 90473644 (Fürstenbau),
  1549452846 (Kavaliersbau), the castle walls 120935727, 1549446569–1549446571, 1549449995, 1549457254,
  1549457255, the hedges 858244296/98/99 around the Schwanenbrunnen (node 1882870368), the Löwenbrunnen
  858244300, the fountain nodes 4971152147 (Marienbrunnen) and 8000829659 (Gänsemännchenbrunnen), the gates
  6135887250 (Außentor) and 14092699628 (Innentor), the drive 1549446566/67 and road 1328161248, and the
  tree nodes (© OpenStreetMap contributors, ODbL). The main building is ~28.6 × 26.1 m, long axis at 128.2°.
- Heights: de.wikipedia (four storeys, three round towers with polygonal tops; Fürstenbau and Kavaliersbau two
  storeys with crenellations). OSM gives 14–18 m for the parts, which is less than the photos show; heights
  were measured on Commons photos scaled by the OSM tower widths (±10 %): merlons of the main building 20.2 m,
  towers 23.7–24.7 m to the merlons, the tall north-west tower 27.7 m, slate roof to 23.5 m, lantern and swan
  to ~27 m; gatehouse 11 m with turrets to 17.6 m; Fürstenbau and Kavaliersbau ~11 m to the merlons.

Axes (docs/MODEL_SPEC.md): +Y up, the garden front of the main building (towards the Alpsee and the Lion
fountain) faces +Z (heading 218.2°), +X points to 128.2° (the Schwanenbrunnen garden, the village below).
Origin on the ground (y = 0 = the courtyard and the garden terraces) at the centroid of OSM way 177870937.

    python model_sources/Q161988_schloss_hohenschwangau.py   -> models/Q161988/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, cap, walls, grid, triangulate, ring_area, offset,  # noqa: E402
                     extrude, crumple, noise3, fbm, sstep, write_glb)

rng = np.random.default_rng(1833)
HEADING = 218.2

# ── Colours ──────────────────────────────────────────────────────────────────
OCHRE = (0.93, 0.77, 0.45)          # the yellow render
OCHRE_D = (0.80, 0.66, 0.40)        # plinths, retaining walls
TRIM = (0.95, 0.93, 0.86)           # white frames, string courses, corbel friezes
CAPC = (0.80, 0.44, 0.31)           # terracotta caps of the merlons
SLATE = (0.30, 0.32, 0.37)
SLATE_L = (0.37, 0.39, 0.44)
TILE = (0.70, 0.35, 0.25)           # red tiled roofs of the Fürstenbau and Kavaliersbau
GLASS = (0.10, 0.11, 0.13)
DARK = (0.07, 0.07, 0.08)
DOOR = (0.33, 0.22, 0.13)
STONE = (0.72, 0.70, 0.65)          # fountains
STONE_L = (0.84, 0.82, 0.77)
BRONZE = (0.16, 0.15, 0.13)
WHITE = (0.94, 0.94, 0.92)
PAVE = (0.60, 0.58, 0.54)           # cobbles of the courtyard
GRAVEL = (0.80, 0.76, 0.67)
LAWN = (0.40, 0.52, 0.26)
HEDGE = (0.19, 0.36, 0.15)
WATER = (0.28, 0.42, 0.46)
FLAG = (0.25, 0.50, 0.80)

FOUND = -4.0       # foundations of the buildings on the plateau
FOUND_OUT = -9.0   # foundations of what stands on the edge of the hill

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes ───────────────────
D = json.loads(r"""{"177870937":[[-0.09,11.66],[1.83,9.94],[2.95,10.41],[3.48,12.19],[5.5,13.45],[8.1,12.81],[9.41,10.67],[8.51,8.95],[6.75,7.79],[8.38,2.66],[11.26,-6.4],[13.76,-6.33],[15.58,-8.73],[14.73,-11.52],[12.91,-12.67],[10.79,-12.21],[9.51,-11.02],[6.17,-11.22],[-2.58,-9.54],[-6.09,-7.76],[-7.34,-8.47],[-8.84,-9.1],[-11.01,-7.55],[-11.88,-6.23],[-12.24,-5.06],[-12.49,-4.12],[-12.74,-3.19],[-12.97,-1.59],[-12.91,-1.06],[-12.43,-0.51],[-11.54,-0.34],[-10.91,0.59],[-9.84,7.15],[-11.68,7.45],[-12.97,9.41],[-12.03,11.88],[-10.37,13.08],[-7.97,12.26],[-6.98,11.03],[-7.1,9.48],[-3.62,9.18],[-2.84,10.81],[-1.39,11.66],[-0.09,11.66]],"1571641110":[[-7.95,8.49],[-8.64,-0.76],[-8.14,-2.21],[-7.64,-3.66],[-6.02,-5.91],[-4.68,-6.82],[-2.69,-8.14],[-1.02,-8.89],[10.11,-8.93],[4.49,8.26],[-7.95,8.49]],"1571641111":[[-8.14,-2.21],[-12.49,-4.12],[-11.88,-6.23],[-11.01,-7.55],[-8.84,-9.1],[-7.34,-8.47],[-6.09,-7.76],[-4.68,-6.82],[-6.02,-5.91],[-7.64,-3.66],[-8.14,-2.21]],"1571641112":[[-9.84,7.15],[-7.95,8.49],[-7.1,9.48],[-6.98,11.03],[-7.97,12.26],[-10.37,13.08],[-12.03,11.88],[-12.97,9.41],[-11.68,7.45],[-9.84,7.15]],"1571641113":[[2.95,10.41],[3.48,12.19],[5.5,13.45],[8.1,12.81],[9.41,10.67],[8.51,8.95],[6.75,7.79],[4.49,8.26],[2.95,10.41]],"1571641114":[[10.11,-8.93],[11.26,-6.4],[13.76,-6.33],[15.58,-8.73],[14.73,-11.52],[12.91,-12.67],[10.79,-12.21],[9.51,-11.02],[10.11,-8.93]],"1571641115":[[4.49,8.26],[10.11,-8.93],[11.26,-6.4],[6.75,7.79],[4.49,8.26]],"1571641116":[[10.11,-8.93],[-1.02,-8.89],[-2.96,-8.02],[-4.68,-6.82],[-6.09,-7.76],[-2.58,-9.54],[6.17,-11.22],[9.51,-11.02],[10.11,-8.93]],"1571641117":[[-12.97,-1.59],[-12.91,-1.06],[-12.43,-0.51],[-11.54,-0.34],[-10.91,0.59],[-9.84,7.15],[-7.95,8.49],[-8.64,-0.76],[-8.14,-2.21],[-12.49,-4.12],[-12.74,-3.19],[-12.97,-1.59]],"1571641118":[[4.49,8.26],[2.95,10.41],[1.83,9.94],[-0.09,11.66],[-1.39,11.66],[-2.84,10.81],[-3.62,9.18],[-7.1,9.48],[-7.95,8.49],[4.49,8.26]],"90473644":[[35.49,-37.33],[28.32,-33.93],[32.44,-21.95],[33.52,-21.59],[34.53,-20.38],[34.6,-18.65],[33.42,-17.46],[31.84,-16.87],[30.21,-17.55],[29.63,-19.05],[27.74,-18.34],[24.75,-17.29],[19.3,-35.93],[17.46,-42.51],[29.54,-48.24],[30.75,-45.69],[31.85,-46.19],[33.48,-46.95],[34.54,-46.14],[35.26,-44.63],[35.36,-43.63],[34.38,-42.49],[33.13,-42.26],[35.49,-37.33]],"1549452846":[[34.54,-46.14],[53.81,-55.42],[58.65,-45.32],[36.72,-34.77],[35.49,-37.33],[33.13,-42.26],[34.38,-42.49],[35.36,-43.63],[35.26,-44.63],[34.54,-46.14]],"1549667347":[[-12.97,-1.59],[-15.12,-2.67],[-17.08,-3.66],[-19.21,-4.73],[-21.23,-5.66],[-17.19,-13.65],[-15.33,-12.64],[-13.06,-11.5],[-8.84,-9.1],[-11.01,-7.55],[-11.88,-6.23],[-12.24,-5.06],[-12.49,-4.12],[-12.74,-3.19],[-12.97,-1.59]],"1549449059":[[-13.06,-11.5],[-8.61,-20.97],[-5.76,-22.56],[-4.39,-16.95],[-3.18,-11.98],[-2.58,-9.54],[-6.09,-7.76],[-7.34,-8.47],[-8.84,-9.1],[-13.06,-11.5]],"120935727":[[31.84,-16.87],[31.87,-16.02],[31.4,4.57],[-4.09,23.15],[-4.37,36.42],[-2.73,37.78],[-2.01,39.44],[-3.25,41.74],[-4.67,42.06],[-6.17,42.06],[-8.26,43.59],[-10.11,44.72],[-14.25,45.99],[-18.27,45.85],[-22.43,44.42],[-25.38,42.11],[-27.78,41.8],[-29.55,40.02],[-29.47,37.68],[-28.34,35.91],[-23.93,19.44],[-21.01,8.27],[-17.08,-3.66]],"1549446569":[[-23.93,19.44],[-27.86,17.11],[-28.69,18.97],[-29.41,20.54]],"1549446570":[[-28.69,18.97],[-30.07,18.29],[-31.74,17.55]],"1549446571":[[-12.97,9.41],[-15.38,8.71],[-21.01,8.27]],"1549449995":[[-17.19,-13.65],[-14.0,-20.72],[-17.48,-23.41],[-12.48,-29.37],[-10.74,-28.19],[-7.47,-25.58],[-5.76,-22.56]],"1549457254":[[-32.35,19.0],[-31.74,17.55],[-21.23,-5.66]],"1549457255":[[-10.74,-28.19],[17.46,-42.51]],"858244296":[[21.69,-0.67],[22.43,-1.45],[23.39,-1.94],[24.46,-2.08],[25.51,-1.83],[26.59,-1.06],[27.16,-0.15],[27.39,0.9],[27.24,1.97],[26.45,3.24],[25.55,3.85],[24.51,4.11],[23.44,4.01],[22.47,3.54],[21.98,3.1],[21.41,2.2],[21.18,1.14],[21.34,0.07],[21.69,-0.67]],"858244298":[[22.25,0.43],[22.57,-0.22],[23.1,-0.74],[23.78,-1.03],[24.52,-1.08],[25.41,-0.77],[25.96,-0.28],[26.3,0.37],[26.4,1.09],[26.3,1.7],[25.94,2.35],[25.39,2.84],[24.71,3.11],[23.96,3.13],[23.36,2.95],[22.76,2.52],[22.34,1.91],[22.17,1.2],[22.25,0.43]],"858244299":[[21.24,-1.4],[22.26,-2.31],[23.52,-2.81],[24.88,-2.85],[26.17,-2.41],[27.25,-1.55],[27.95,-0.39],[28.2,0.94],[27.99,2.28],[27.05,3.79],[25.93,4.57],[24.62,4.92],[23.26,4.8],[22.04,4.22],[21.31,3.56],[20.62,2.39],[20.39,1.06],[20.62,-0.28],[21.24,-1.4]],"858244300":[[-18.51,34.3],[-18.3,33.42],[-17.8,32.67],[-17.08,32.13],[-16.22,31.87],[-15.31,31.93],[-14.49,32.28],[-13.83,32.9],[-13.42,33.71],[-13.32,34.6],[-13.53,35.48],[-14.03,36.24],[-14.76,36.77],[-15.62,37.04],[-16.52,36.98],[-17.36,36.62],[-18.01,36.0],[-18.41,35.2],[-18.51,34.3]],"1328161248":[[-30.07,18.29],[-31.24,20.76],[-37.91,38.07],[-40.49,39.77]]}""")


def R(i):
    return [tuple(p) for p in D[str(i)]]


# ── Plan helpers ─────────────────────────────────────────────────────────────
def ccw(P):
    P = [tuple(p) for p in P]
    if len(P) > 1 and math.dist(P[0], P[-1]) < 1e-6:
        P = P[:-1]
    return P if ring_area(P) > 0 else P[::-1]


def inside(x, z, P):
    ins = False
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def centroid(P):
    P = np.asarray(ccw(P), float)
    x, z = P[:, 0], P[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    cr = x * z1 - x1 * z
    a = cr.sum() / 2
    return float(((x + x1) * cr).sum() / (6 * a)), float(((z + z1) * cr).sum() / (6 * a))


def circle_fit(P):
    """Least-squares circle through points (Kåsa)."""
    P = np.asarray(P, float)
    A = np.c_[2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))]
    b = (P ** 2).sum(1)
    cx, cz, c = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(cx), float(cz), float(math.sqrt(c + cx * cx + cz * cz))


def ngon(cx, cz, r, n=20, a0=0.0):
    return [(cx + r * math.cos(a0 + a), cz + r * math.sin(a0 + a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def to_local(P, th):
    c, s = math.cos(th), math.sin(th)
    return [(x * c + z * s, -x * s + z * c) for x, z in P]


def from_local(P, th):
    c, s = math.cos(th), math.sin(th)
    return [(u * c - v * s, u * s + v * c) for u, v in P]


def long_axis(P):
    P = ccw(P)
    best = None
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i], P[(i + 1) % len(P)]
        if math.dist((x0, z0), (x1, z1)) < 0.5:
            continue
        th = math.atan2(z1 - z0, x1 - x0)
        L = to_local(P, th)
        us, vs = [p[0] for p in L], [p[1] for p in L]
        a = (max(us) - min(us)) * (max(vs) - min(vs))
        if best is None or a < best[0] - 1e-6:
            best = (a, th, max(us) - min(us), max(vs) - min(vs))
    _, th, lu, lv = best
    return th if lu >= lv else th + math.pi / 2


def clip(P, axis, val, keep_less):
    out = []
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        ia = (a[axis] <= val) if keep_less else (a[axis] >= val)
        ib = (b[axis] <= val) if keep_less else (b[axis] >= val)
        if ia:
            out.append(a)
        if ia != ib:
            t = (val - a[axis]) / (b[axis] - a[axis])
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


# ── Prisms and roofs ─────────────────────────────────────────────────────────
OCC = []          # (polygon, y0, y1): what hides a window


def prism_var(P, y0, ytop, c, c_top, skip=None, top=True):
    P = ccw(P)
    ms = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        if math.dist(a, b) < 1e-4 or (skip and skip(a, b)):
            continue
        V = [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], ytop(*b), b[1]), (a[0], ytop(*a), a[1])]
        ms.append(Mesh(V, [(0, 2, 1), (0, 3, 2)], c))
    if top:
        pts, tris = triangulate(P)
        v = np.stack([pts[:, 0], [ytop(x, z) for x, z in pts], pts[:, 1]], 1)
        ms.append(Mesh(v, tris[:, ::-1], c_top))
    return merge(ms)


def hip_roof(P, eave, rh, c):
    th = long_axis(P)
    L = to_local(P, th)
    us, vs = [p[0] for p in L], [p[1] for p in L]
    u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
    vc, w = (v0 + v1) / 2, (v1 - v0) / 2
    h = min(w, (u1 - u0) / 2)
    Q = from_local([(u0, v0), (u1, v0), (u1, v1), (u0, v1), (u0 + h, vc), (u1 - h, vc)], th)
    V = [(x, eave, z) for x, z in Q[:4]] + [(x, eave + rh, z) for x, z in Q[4:]]
    F = [(0, 1, 5), (0, 5, 4), (1, 2, 5), (2, 3, 4), (2, 4, 5), (3, 0, 4)]
    return flip_up(Mesh(V, F, c))


def gabled(P, y0, eave, rh, wall, roof, th=None):
    """Walls to the eave with gable ends, and a gabled roof along th (default: the long axis)."""
    P = ccw(P)
    th = long_axis(P) if th is None else th
    L = to_local(P, th)
    vs = [p[1] for p in L]
    vc, w = (min(vs) + max(vs)) / 2, (max(vs) - min(vs)) / 2
    c, s = math.cos(th), math.sin(th)

    def yt(x, z):
        v = -x * s + z * c
        return eave + rh * max(0.0, 1 - abs(v - vc) / w)

    def on_ridge(a, b):
        return abs(-a[0] * s + a[1] * c - vc) < 1e-6 and abs(-b[0] * s + b[1] * c - vc) < 1e-6
    out = []
    for keep in (True, False):
        H = clip(L, 1, vc, keep)
        if len(H) >= 3 and abs(ring_area(H)) > 1e-3:
            out.append(prism_var(from_local(H, th), y0, yt, wall, roof, skip=on_ridge))
    OCC.append((P, y0, eave + rh * 0.6))
    return out


def band(P, y, h, d, c=TRIM):
    """A string course or cornice around a plan, d metres out."""
    O = offset(P, d)
    return merge([walls(O, y, y + h, c), cap(O, y + h, c, holes=[P]), cap(O, y, c, holes=[P], up=False)])


# ── Oriented pieces on a wall: local (u along the wall, y up, w outwards) ────────────────────────────────
class Face:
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


def arch_pts(u, y0, ys, half, seg=6, pointed=False):
    pts = [(u - half, y0), (u + half, y0)]
    if pointed:                                     # a Gothic pointed arch
        for a in np.linspace(0, math.pi / 3, seg // 2 + 1)[1:]:
            pts.append((u - half + 2 * half * math.cos(a), ys + 2 * half * math.sin(a)))
        for a in np.linspace(2 * math.pi / 3, math.pi, seg // 2 + 1)[:-1]:
            pts.append((u + half + 2 * half * math.cos(a), ys + 2 * half * math.sin(a)))
        pts = pts[:2] + pts[2:2 + seg // 2] + pts[2 + seg // 2:]
        return pts
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)[1:-1]]
    return pts


def window(f, u, y0, w, h, pointed=False):
    """A neo-Gothic window: white frame, dark glass, a drip moulding over it and a sill."""
    if pointed:
        out = [f.poly(arch_pts(u, y0 - 0.12, y0 + h - w * 0.85, w / 2 + 0.15, 6, True), TRIM, 0.04),
               f.poly(arch_pts(u, y0, y0 + h - w * 0.85, w / 2, 6, True), GLASS, 0.08)]
    else:
        out = [f.poly([(u - w / 2 - 0.15, y0 - 0.12), (u + w / 2 + 0.15, y0 - 0.12),
                       (u + w / 2 + 0.15, y0 + h + 0.12), (u - w / 2 - 0.15, y0 + h + 0.12)], TRIM, 0.04),
               f.poly([(u - w / 2, y0), (u + w / 2, y0), (u + w / 2, y0 + h), (u - w / 2, y0 + h)], GLASS, 0.08),
               f.slab(u - w / 2 - 0.3, u + w / 2 + 0.3, y0 + h + 0.12, y0 + h + 0.3, 0.0, 0.16, TRIM)]
    out.append(f.slab(u - w / 2 - 0.2, u + w / 2 + 0.2, y0 - 0.28, y0 - 0.12, 0.0, 0.2, TRIM))
    return out


def hidden(x, z, y):
    return any(y0 - 0.1 < y < y1 and inside(x, z, P) for P, y0, y1 in OCC)


def wall_windows(P, rows, spacing, margin=1.0, min_len=2.6, only=None):
    """Rows of windows on every straight wall of P not hidden behind another part. rows: [(sill y, w, h, pointed)]"""
    P = ccw(P)
    out = []
    for i in range(len(P)):
        a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)])
        L = float(np.linalg.norm(b - a))
        if L < min_len:
            continue
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        if only is not None and not only(a, b, n):
            continue
        f = Face(a, t, n)
        k = max(1, int((L - 2 * margin) // spacing))
        for y0, w, h, pt in rows:
            if w + 0.5 > L - 0.4:
                continue
            for j in range(k):
                u = L / 2 + (j - (k - 1) / 2) * spacing
                p = a + t * u + n * 1.0
                if hidden(p[0], p[1], y0 + h / 2):
                    continue
                out += window(f, u, y0, w, h, pt)
    return out


def ring_windows(cx, cz, r, rows, n, a0=0.0):
    out = []
    for y0, w, h in rows:
        for k in range(n):
            th = a0 + 2 * math.pi * k / n
            nn = np.array([math.cos(th), math.sin(th)])
            p = np.array([cx, cz]) + nn * (r + 1.0)
            if hidden(p[0], p[1], y0 + h / 2):
                continue
            f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
            out += window(f, 0.0, y0, w, h)
    return out


# ── Battlements: yellow merlons with terracotta caps over a white corbel frieze ─────────────────────────────
def merlon(f, u, y, h, w0, w1, wid=0.8):
    return [f.slab(u - wid / 2, u + wid / 2, y, y + h, w0, w1, OCHRE),
            f.slab(u - wid / 2 - 0.05, u + wid / 2 + 0.05, y + h, y + h + 0.16, w0 - 0.06, w1 + 0.06, CAPC)]


def merlons_line(a, b, y, h=0.85, th=0.45, step=1.6, out_w=0.0, frieze=True, end=True):
    """Merlons along the line a→b (their outer face at out_w from the line, on its right-hand side)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    if L < 0.8:
        return []
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    f = Face(a, t, n)
    out = []
    if frieze:                                  # the white corbel frieze and the low wall the merlons stand on
        out.append(f.slab(0, L, y - 0.75, y - 0.25, out_w - th, out_w + 0.14, TRIM))
        out.append(f.slab(0, L, y - 0.25, y, out_w - th, out_w + 0.08, OCHRE))
    k = max(1, int(round(L / step)))
    for j in range(k):
        u = (j + 0.5) * L / k
        out += merlon(f, u, y, h, out_w - th, out_w, min(0.85, L / k * 0.55))
    return out


def merlons_poly(P, y, h=0.85, th=0.45, step=1.6, grow=0.0):
    P = ccw(P)
    if grow:
        P = offset(P, grow)
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        out += merlons_line(a, b, y, h, th, step)
    return out


def merlons_ring(cx, cz, r, y, h=0.9, n=None):
    n = n or max(6, int(2 * math.pi * r / 1.5))
    out = []
    for k in range(n):
        th = 2 * math.pi * (k + 0.5) / n
        nn = np.array([math.cos(th), math.sin(th)])
        f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
        out += merlon(f, 0.0, y, h, -0.45, 0.0, 0.85)
    return out


def spire(cx, cz, r, y, h, c=SLATE, seg=14):
    return [cyl(r + 0.2, r * 0.85, h * 0.1, c, seg).T(cx, y, cz),
            cyl(r * 0.85, 0.0, h * 0.9, c, seg, caps=False).T(cx, y + h * 0.1, cz),
            cyl(0.05, 0.02, 1.0, DARK, 5).T(cx, y + h - 0.1, cz)]


def flagpole(x, y, z, h=5.0):
    return [cyl(0.07, 0.05, h, WHITE, 6).T(x, y, z),
            box(0.04, 1.4, 2.2, FLAG).T(x, y + h - 1.6, z + 1.12),
            box(0.045, 0.7, 2.2, WHITE).T(x, y + h - 1.25, z + 1.12)]


def round_tower(cx, cz, r, y0, top, rows, nwin=4, seg=24, flag=False):
    """A round tower: shaft, string courses, a corbelled crenellated top (machicolation band) and windows."""
    OCC.append((ngon(cx, cz, r, 12), y0, top + 2))
    out = [cyl(r, r, top - y0, OCHRE, seg, caps=False).T(cx, y0, cz),
           cyl(r + 0.12, r + 0.12, 0.3, TRIM, seg).T(cx, 0.0, cz)]
    for y in (4.5, 9.0, 13.5):
        out.append(cyl(r + 0.08, r + 0.08, 0.22, TRIM, seg, caps=False).T(cx, y, cz))
    # corbel band
    out.append(cyl(r, r + 0.4, 0.7, TRIM, seg, caps=False).T(cx, top - 0.7, cz))
    out.append(cyl(r + 0.4, r + 0.4, 1.0, OCHRE, seg, caps=False).T(cx, top, cz))
    out.append(cap(ngon(cx, cz, r + 0.4, seg), top + 0.95, SLATE_L))
    out += merlons_ring(cx, cz, r + 0.4, top + 1.0, 0.95)
    out += ring_windows(cx, cz, r, rows, nwin, a0=0.4)
    if flag:
        out += flagpole(cx, top + 1.0, cz)
    return out


# ── The main building ────────────────────────────────────────────────────────
WALL_TOP = 18.4        # eaves of the wings, behind the parapet
PARAPET = 19.1         # the merlons of the main building stand on this
MAIN_ROWS = [(1.2, 1.05, 2.3, False), (5.8, 1.1, 2.5, False), (10.1, 1.1, 2.5, False), (14.3, 1.05, 2.3, False)]

T_NW = circle_fit([(-11.01, -7.55), (-11.88, -6.23), (-12.24, -5.06), (-12.49, -4.12), (-8.84, -9.1),
                   (-12.74, -3.19)])


def main_building():
    out = []
    core = R(1571641110)
    # the central block: walls and the slate hipped roof with its lantern and the swan
    out.append(prism_var(core, FOUND, lambda x, z: WALL_TOP - 0.2, OCHRE, SLATE, top=False))
    out.append(hip_roof(ccw(core), WALL_TOP - 0.2, 5.3, SLATE))
    OCC.append((ccw(core), FOUND, WALL_TOP))
    cx, cz = centroid(core)
    out.append(box(1.8, 1.9, 1.8, SLATE_L).T(cx, WALL_TOP + 4.0, cz))
    out.append(cyl(1.35, 0.0, 1.1, SLATE, 4).R(0, math.pi / 4 + math.radians(0), 0).T(cx, WALL_TOP + 5.9, cz))
    out += swan(cx, WALL_TOP + 6.9, cz, 0.9)
    # the four wings round it, to the parapet
    wings = [R(i) for i in (1571641115, 1571641116, 1571641117, 1571641118)]
    for P in wings:
        out.append(prism_var(P, FOUND, lambda x, z: WALL_TOP, OCHRE, SLATE_L))
        OCC.append((ccw(P), FOUND, WALL_TOP))
    nw = R(1571641111)                                     # the north-west part with the tall tower
    out.append(prism_var(nw, FOUND, lambda x, z: WALL_TOP, OCHRE, SLATE_L))
    OCC.append((ccw(nw), FOUND, WALL_TOP))
    # parapets with merlons and the frieze along the outside of the whole building
    for P in wings + [nw]:
        P = ccw(P)
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            t = np.subtract(b, a); L = float(np.linalg.norm(t))
            if L < 0.5:
                continue
            n = np.array([t[1], -t[0]]) / L
            q = np.array(m) + n * 0.6
            if any(inside(q[0], q[1], ccw(Q)) for Q in wings + [nw, core]):
                continue                                    # an inside wall, against another part
            out += merlons_line(a, b, PARAPET, 0.9, 0.45, 1.55, out_w=0.12)
            out.append(Face(a, t / L, n).slab(0, L, WALL_TOP, PARAPET - 0.7, -0.4, 0.0, OCHRE))
    # string courses
    for P in wings + [nw]:
        for y in (4.9, 9.2, 13.4):
            out.append(band(ccw(P), y, 0.22, 0.1))
        out.append(band(ccw(P), 0.0, 0.35, 0.15, OCHRE_D))
    # windows
    for P in wings + [nw]:
        out += wall_windows(P, MAIN_ROWS, 2.9, margin=0.8)
    # the round towers of the garden front (flag on the eastern one) and the tall north-west tower
    for wid, top, flag in ((1571641112, 22.6, False), (1571641113, 22.6, True)):
        P = R(wid)
        cx, cz, r = circle_fit(P)
        out += round_tower(cx, cz, r, FOUND, top,
                           [(1.4, 0.8, 1.8), (6.0, 0.85, 2.1), (10.3, 0.85, 2.1), (14.5, 0.85, 2.1), (19.0, 0.8, 1.9)],
                           nwin=4, flag=flag)
    cx, cz, r = T_NW
    r = min(r, 3.5)
    out += round_tower(cx, cz, r, FOUND, 25.6,
                       [(1.4, 0.8, 1.8), (6.0, 0.85, 2.1), (10.3, 0.85, 2.1), (14.5, 0.85, 2.1), (19.0, 0.85, 2.1),
                        (22.8, 0.8, 1.9)], nwin=4, flag=True)
    # the octagonal east tower: corbelled crenellated top on its OSM octagon
    oc = ccw(R(1571641114))
    OCC.append((oc, FOUND, 24.0))
    out.append(prism_var(oc, FOUND, lambda x, z: 21.4, OCHRE, SLATE_L, top=False))
    big = offset(oc, 0.4)
    out.append(prism_var(big, 21.4, lambda x, z: 22.6, OCHRE, SLATE_L))
    for i in range(len(oc)):                                # corbels under the top
        a, b = np.array(big[i]), np.array(big[(i + 1) % len(big)])
        L = float(np.linalg.norm(b - a)); t = (b - a) / L; n = np.array([t[1], -t[0]])
        f = Face(a, t, n)
        for j in range(2):
            u = (j + 0.5) * L / 2
            out.append(f.slab(u - 0.25, u + 0.25, 20.6, 21.4, -0.45, -0.02, TRIM))
        out += merlon(f, L / 2, 22.6, 0.95, -0.45, 0.0, min(0.9, L * 0.45))
    out.append(band(oc, 0.0, 0.35, 0.15, OCHRE_D))
    out += wall_windows(oc, [(r_, 0.7, 1.9, False) for r_ in (1.4, 6.0, 10.3, 14.5)] + [(18.6, 0.7, 1.7, True)],
                        3.0, margin=0.3, min_len=2.0)
    # the two bays of the garden front: a stepped gable over each, crenellated
    out += stepped_gable((-3.4, 11.9), (-0.3, 11.9), PARAPET, 3.0)
    out += stepped_gable((1.9, 11.9), (5.2, 11.9), PARAPET, 3.0)
    # the oriel balcony between the bays (second floor)
    f = Face((-0.1, 11.7), (1.0, 0.0), (0.0, 1.0))
    out.append(f.slab(-0.2, 2.0, 5.3, 5.55, 0.0, 1.0, TRIM))
    out.append(f.slab(-0.2, 2.0, 5.55, 6.4, 0.85, 1.0, TRIM))
    # door of the courtyard front
    f = Face((2.0, -11.0), (-1.0, 0.0), (0.0, -1.0))
    out.append(f.poly(arch_pts(0.0, 0.0, 2.4, 0.9, 6, True), DOOR, 0.06))
    out.append(f.poly(arch_pts(0.0, -0.05, 2.4, 1.15, 6, True), TRIM, 0.03))
    return out


def stepped_gable(a, b, y0, h):
    """A crenellated stepped gable wall standing on the parapet line a→b (3 steps)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a)); t = (b - a) / L; n = np.array([t[1], -t[0]])
    f = Face(a, t, n)
    out = []
    steps = 3
    for k in range(steps):
        inset = L * k / (2 * steps + 1)
        yb = y0 + h * k / steps
        yt = y0 + h * (k + 1) / steps
        out.append(f.slab(inset, L - inset, yb, yt, -0.5, 0.05, OCHRE))
        out.append(f.slab(inset - 0.04, L - inset + 0.04, yt, yt + 0.16, -0.56, 0.11, CAPC))
    w = L / (2 * steps + 1)
    out.append(f.slab(L / 2 - w / 2, L / 2 + w / 2, y0 + h, y0 + h + 0.9, -0.5, 0.05, OCHRE))
    out.append(f.slab(L / 2 - w / 2 - 0.05, L / 2 + w / 2 + 0.05, y0 + h + 0.9, y0 + h + 1.06, -0.56, 0.11, CAPC))
    out += window(f, L / 2, y0 + 0.5, 0.7, 1.4, True)
    return out


def swan(x, y, z, s):
    """The white swan on the lantern: a body, a curved neck and a head."""
    out = [lathe([(0.0, -0.45), (0.3, -0.35), (0.42, 0.0), (0.3, 0.32), (0.0, 0.42)], WHITE, 8).S(s, 0.7 * s, s * 1.3)
           .T(x, y + 0.3 * s, z)]
    pts = [(x, y + 0.45 * s, z + 0.35 * s), (x, y + 1.0 * s, z + 0.45 * s), (x, y + 1.35 * s, z + 0.3 * s),
           (x, y + 1.45 * s, z + 0.05 * s)]
    from meshkit import tube
    out.append(tube(pts, 0.1 * s, WHITE, 6))
    out.append(box(0.18 * s, 0.18 * s, 0.4 * s, WHITE).T(x, y + 1.4 * s, z + 0.05 * s))
    for sx in (-1, 1):                                          # raised wings
        out.append(box(0.08 * s, 0.6 * s, 0.7 * s, WHITE).R(0.0, 0.0, sx * 0.5).T(x + sx * 0.38 * s, y + 0.5 * s, z - 0.1 * s))
    return out


# ── The gatehouse and the terrace building ───────────────────────────────────
def gatehouse():
    out = []
    P = ccw(R(1549667347))
    out.append(prism_var(P, FOUND, lambda x, z: 9.4, OCHRE, SLATE_L))
    OCC.append((P, FOUND, 10.0))
    out += merlons_poly(P, 10.0, 0.8, 0.4, 1.5)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        L = math.dist(a, b)
        if L < 0.6:
            continue
        t = np.subtract(b, a) / L; n = np.array([t[1], -t[0]])
        out.append(Face(a, t, n).slab(0, L, 9.4, 9.95, -0.4, 0.0, OCHRE))
    out.append(band(P, 4.6, 0.22, 0.1))
    out += wall_windows(P, [(5.6, 0.95, 2.1, False)], 2.6, margin=0.5)
    # the gate passage: an arch on the drive side and on the courtyard side
    for a, b, u in (((-17.08, -3.66), (-21.23, -5.66), 2.36), ((-17.19, -13.65), (-13.06, -11.5), 2.2)):
        a, b = np.array(a), np.array(b)
        L = float(np.linalg.norm(b - a)); t = (b - a) / L; n = np.array([t[1], -t[0]])
        if inside(*(a + t * u + n * 1.0), P):
            n = -n
        f = Face(a, t, n)
        lv = lane_y(*(a + t * u))
        out.append(f.poly(arch_pts(u, lv, lv + 2.6, 1.6, 8), DARK, 0.06))
        out.append(f.poly(arch_pts(u, lv - 0.05, lv + 2.6, 1.95, 8), TRIM, 0.03))
        out.append(f.slab(u - 1.0, u + 1.0, lv + 5.0, lv + 6.6, 0.0, 0.12, (0.78, 0.62, 0.30)))   # coat of arms
    # the two slender turrets with slate spires at the corners of the courtyard front
    for (x, z) in ((-17.0, -13.3), (-13.2, -11.3)):
        out.append(cyl(0.2, 1.15, 1.6, TRIM, 12, caps=False).T(x, 7.0, z))
        out.append(cyl(1.15, 1.15, 13.0 - 8.6, OCHRE, 12).T(x, 8.6, z))
        out.append(cyl(1.25, 1.25, 0.25, TRIM, 12).T(x, 12.4, z))
        out += ring_windows(x, z, 1.15, [(10.2, 0.45, 1.3)], 3, a0=-0.6)
        out += spire(x, z, 1.15, 13.0, 4.6)
    # the low terrace building against the courtyard front (OSM: 2 m)
    T = ccw(R(1549449059))
    out.append(prism_var(T, FOUND, lambda x, z: 2.0, OCHRE_D, PAVE))
    OCC.append((T, FOUND, 2.0))
    for i in range(len(T)):
        a, b = T[i], T[(i + 1) % len(T)]
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if inside(mid[0] + 0.0, mid[1] + 0.0, ccw(R(177870937))):
            continue
        L = math.dist(a, b)
        if L < 0.6:
            continue
        t = np.subtract(b, a) / L; n = np.array([t[1], -t[0]])
        out.append(Face(a, t, n).slab(0, L, 2.0, 2.9, -0.3, 0.0, TRIM))
    out += wall_windows(T, [(0.4, 1.1, 1.3, False)], 2.4)
    return out


# ── Fürstenbau and Kavaliersbau ──────────────────────────────────────────────
FB_S = [(19.3, -35.93), (28.32, -33.93), (32.44, -21.95), (24.75, -17.29)]
FB_N = [(17.46, -42.51), (29.54, -48.24), (35.49, -37.33), (28.32, -33.93), (19.3, -35.93)]
FB_TOWER = circle_fit([(32.44, -21.95), (33.52, -21.59), (34.53, -20.38), (34.6, -18.65), (33.42, -17.46),
                       (31.84, -16.87), (30.21, -17.55), (29.63, -19.05)])
ST_TOWER = circle_fit([(33.13, -42.26), (34.38, -42.49), (35.36, -43.63), (35.26, -44.63), (34.54, -46.14)])
KB = [(34.54, -46.14), (53.81, -55.42), (58.65, -45.32), (36.72, -34.77)]
KB_Y = -2.0        # ground of the Kavaliersbau, a little down the slope


def crenellated_block(P, y0, eave, rh, roof_th=None, wall_rows=(), merlon_y=None, step_gables=True, ground=0.0):
    out = []
    P = ccw(P)
    my = eave + 0.6 if merlon_y is None else merlon_y
    out += gabled(P, y0, eave, rh, OCHRE, TILE, th=roof_th)
    # the parapet with merlons along the eaves (long sides) and stepped gables at the ends
    th = long_axis(P) if roof_th is None else roof_th
    tdir = np.array([math.cos(th), math.sin(th)])
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        L = math.dist(a, b)
        if L < 0.8:
            continue
        t = np.subtract(b, a) / L
        n = np.array([t[1], -t[0]])
        f = Face(a, t, n)
        if abs(float(np.dot(t, tdir))) > 0.7:                       # an eave side
            out.append(f.slab(0, L, eave, my, -0.4, 0.0, OCHRE))
            out += merlons_line(a, b, my, 0.85, 0.4, 1.5, out_w=0.1)
        elif step_gables:                                          # a gable end: stepped battlements
            for k in range(4):
                inset = L * k / 9
                yb = eave + rh * k / 4
                yt = eave + rh * (k + 1) / 4 + 0.6
                out.append(f.slab(inset, L - inset, yb, yt, -0.45, 0.05, OCHRE))
                out.append(f.slab(inset - 0.04, L - inset + 0.04, yt, yt + 0.16, -0.5, 0.1, CAPC))
    out.append(band(P, ground + 0.0, 0.3, 0.12, OCHRE_D))
    out.append(band(P, ground + 4.3, 0.2, 0.08))
    out += wall_windows(P, list(wall_rows), 3.0, margin=1.0)
    return out


def side_buildings():
    out = []
    rows = [(1.0, 1.1, 2.1, False), (5.4, 1.1, 2.3, False)]
    out += crenellated_block(FB_S, FOUND_OUT, 9.2, 4.8, wall_rows=rows)
    out += crenellated_block(FB_N, FOUND_OUT, 9.2, 5.4, roof_th=math.atan2(-48.24 + 42.51, 29.54 - 17.46) + math.pi / 2,
                             wall_rows=rows)
    # dormers on the Fürstenbau roof
    for (x, z) in ((25.6, -26.0), (23.6, -32.0), (26.8, -22.0)):
        out.append(box(1.1, 1.4, 1.6, OCHRE).T(x, 10.4, z))
    # the polygonal south-west tower of the Fürstenbau, crenellated
    cx, cz, r = FB_TOWER
    out += round_tower(cx, cz, r, FOUND_OUT, 13.2, [(1.2, 0.7, 1.7), (5.6, 0.75, 1.9), (9.6, 0.75, 1.9)], nwin=3, seg=8)
    # Kavaliersbau, a little lower, with its stepped gable and the round stair tower at the junction
    kb_rows = [(KB_Y + 1.0, 1.1, 2.1, False), (KB_Y + 5.4, 1.1, 2.3, False)]
    out += crenellated_block(KB, FOUND_OUT, KB_Y + 9.2, 5.6, wall_rows=kb_rows, ground=KB_Y)
    for (x, z) in ((44.0, -50.3), (49.0, -52.6), (41.5, -41.3), (46.5, -43.7), (51.5, -46.1)):
        out.append(box(1.1, 1.4, 1.2, OCHRE).T(x, KB_Y + 9.8, z))
    cx, cz, r = ST_TOWER
    r = max(r, 2.0)
    out += round_tower(cx, cz, r, FOUND_OUT, 13.6, [(2.0, 0.6, 1.5), (6.5, 0.6, 1.5), (10.4, 0.6, 1.5)], nwin=3, seg=16)
    return out


# ── Ground: plateau, drive, walls ────────────────────────────────────────────
W = R(120935727)          # the outer curtain wall, from the Fürstenbau tower round the garden to the gatehouse
PLATEAU = ccw(W + [(-17.19, -13.65), (-14.0, -20.72), (-17.48, -23.41), (-12.48, -29.37), (-10.74, -28.19),
                   (17.46, -42.51), (19.3, -35.93), (24.75, -17.29), (27.74, -18.34), (29.63, -19.05), (30.21, -17.55)])
LANE = ccw([(-31.74, 17.55), (-21.23, -5.66), (-17.08, -3.66), (-21.01, 8.27), (-23.93, 19.44), (-28.69, 18.97)])
ROAD = [(-30.1, 18.3), (-40.5, 39.8)]
GATE_OUT = (-30.07, 18.29)


def lane_y(x, z):
    """The drive rises from the outer gate (−3 m) to the gatehouse passage (0)."""
    t = np.clip((z - 18.3) / (-4.7 - 18.3), 0, 1)
    return float(-3.0 + 3.0 * t)


def road_y(x, z):
    t = np.clip(math.dist((x, z), ROAD[0]) / math.dist(*ROAD), 0, 1)
    return float(-3.0 - 5.0 * t)


def road_poly():
    a, b = np.array(ROAD[0]), np.array(ROAD[1])
    t = (b - a) / np.linalg.norm(b - a); n = np.array([t[1], -t[0]]) * 2.3
    a = a - t * 1.0
    return ccw([tuple(a + n), tuple(b + n), tuple(b - n), tuple(a - n)])


def wall_seg(a, b, y0, y1, th, c, merl=True, side=1):
    """A wall along a→b, th thick, crenellated."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    if L < 0.05:
        return []
    t = (b - a) / L
    n = np.array([t[1], -t[0]]) * side
    f = Face(a, t, n)
    out = [f.slab(-0.05, L + 0.05, y0, y1, -th / 2, th / 2, c)]
    if merl:
        k = max(1, int(round(L / 1.8)))
        for j in range(k):
            u = (j + 0.5) * L / k
            out += merlon(f, u, y1, 0.65, -th / 2, th / 2, min(0.9, L / k * 0.55))
    else:
        out.append(f.slab(-0.1, L + 0.1, y1, y1 + 0.16, -th / 2 - 0.06, th / 2 + 0.06, CAPC))
    return out


def grounds():
    out = []
    # the plateau: gravel and paving, standing on its retaining walls
    out.append(walls(PLATEAU, -7.0, 0.0, OCHRE_D))
    out.append(cap(PLATEAU, 0.0, GRAVEL))
    # cobbled courtyard between the main building, the Fürstenbau and the north wall
    court = ccw([(-12.48, -29.37), (-10.74, -28.19), (17.46, -42.51), (19.3, -35.93), (24.75, -17.29), (16.0, -13.5),
                 (6.0, -11.3), (-2.6, -9.6), (-6.1, -7.8), (-8.84, -9.1), (-13.06, -11.5), (-17.19, -13.65),
                 (-14.0, -20.72), (-17.48, -23.41)])
    out.append(cap(court, 0.03, PAVE))
    # lawns of the garden (south-east), of the garden front and of the Lion terrace
    for P in ([(14.0, -9.0), (30.6, -15.5), (30.9, 3.6), (18.0, 9.6), (11.0, 7.0), (12.2, -5.2)],
              [(-8.0, 14.6), (9.5, 14.8), (14.0, 11.0), (-3.0, 21.0)],
              [(-21.0, 25.0), (-6.0, 25.5), (-4.6, 36.0), (-6.5, 41.0), (-14.0, 44.6), (-24.0, 41.0), (-27.0, 37.0)]):
        out.append(cap(ccw(P), 0.06, LAWN))
    # gravel ring round the Schwanenbrunnen and round the Lion fountain
    out.append(cap(ngon(24.29, 1.02, 4.6, 24), 0.08, GRAVEL))
    out.append(cap(ngon(-15.9, 34.45, 5.2, 24), 0.08, GRAVEL))
    # the drive, sloping, inside its walls; the road beyond the outer gate
    out.append(prism_var(LANE, -9.0, lambda x, z: lane_y(x, z), OCHRE_D, PAVE))
    out.append(prism_var(road_poly(), -12.0, lambda x, z: road_y(x, z), (0.45, 0.42, 0.37), (0.40, 0.40, 0.40)))
    # the outer curtain wall: its outer face falls to the slope, a parapet with merlons over the garden
    pts = W
    for a, b in zip(pts[:-1], pts[1:]):
        if a[0] < -15 and b[0] < -15 and min(a[1], b[1]) < 20:      # the stretch along the drive
            out += wall_seg(a, b, -7.0, 1.3, 0.7, OCHRE, side=1)
        else:
            out += wall_seg(a, b, -7.0, 1.2, 0.7, OCHRE, side=1)
    # walls of the drive, of the courtyard (north and west, with the inner gate) and by the Lion terrace
    for wid, y_top in ((1549457254, None), (1549446569, None), (1549446570, None)):
        P = R(wid)
        for a, b in zip(P[:-1], P[1:]):
            yt = lane_y(*a) + 1.3 if y_top is None else y_top
            out += wall_seg(a, b, -8.0, yt, 0.6, OCHRE)
    for wid in (1549449995, 1549457255):
        P = R(wid)
        for a, b in zip(P[:-1], P[1:]):
            out += wall_seg(a, b, -8.0, 1.3, 0.6, OCHRE)
    P = R(1549446571)
    for a, b in zip(P[:-1], P[1:]):
        out += wall_seg(a, b, -3.0, 1.3, 0.5, OCHRE)
    # the inner gate (Innentor) in the west courtyard wall: an arch with a crenellated top
    out += gate_block((-10.74, -28.19), (-5.76, -22.56), 0.0, 5.6, 2.8, 3.4, 0.8)
    # the outer gate (Außentor) across the drive: a crenellated block with its arch and the coat of arms
    out += gate_block((-28.2, 19.2), (-32.0, 17.4), -3.0, 7.0, 3.2, 3.8, 1.6)
    return out


def gate_block(a, b, y0, h, arch_w, arch_h, th):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a)); t = (b - a) / L; n = np.array([t[1], -t[0]])
    c = (a + b) / 2
    a2, b2 = c - t * max(L / 2, arch_w / 2 + 1.6), c + t * max(L / 2, arch_w / 2 + 1.6)
    L2 = float(np.linalg.norm(b2 - a2))
    f = Face(a2, t, n)
    out = [f.slab(0, L2, y0 - 6.0, y0 + h, -th / 2, th / 2, OCHRE)]
    for side in (1, -1):
        g = Face(a2 if side > 0 else b2, t * side, n * side)
        u = L2 / 2
        out.append(g.poly(arch_pts(u, y0, y0 + arch_h - arch_w / 2, arch_w / 2, 8), DARK, th / 2 + 0.03))
        out.append(g.poly(arch_pts(u, y0 - 0.05, y0 + arch_h - arch_w / 2, arch_w / 2 + 0.35, 8), TRIM, th / 2 + 0.015))
        out.append(g.slab(u - 0.8, u + 0.8, y0 + arch_h + 0.6, y0 + arch_h + 2.0, th / 2, th / 2 + 0.12,
                          (0.78, 0.62, 0.30)))
    k = max(2, int(round(L2 / 1.6)))
    for j in range(k):
        u = (j + 0.5) * L2 / k
        out += merlon(f, u, y0 + h, 0.8, -th / 2, th / 2, min(0.9, L2 / k * 0.55))
    return out


# ── Fountains ────────────────────────────────────────────────────────────────
def basin(cx, cz, y, r, rim=0.45, c=STONE):
    return [extrude(ngon(cx, cz, r, 24), y - 0.1, y + rim, c, holes=[ngon(cx, cz, r - 0.28, 24)]),
            cap(ngon(cx, cz, r - 0.28, 24), y + rim - 0.12, WATER)]


def hedge_ring(ring, y, h=0.7, w=0.5):
    return extrude(ccw(ring), y - 0.05, y + h, HEDGE, holes=[offset(ccw(ring), -w)])


def fountains():
    out = []
    # Schwanenbrunnen: a round basin with the bronze swan, inside three rings of box hedges (OSM)
    sx, sz = 24.29, 1.02
    for wid, h in ((858244299, 0.75), (858244296, 0.6), (858244298, 0.5)):
        ring = R(wid)
        cx, cz, r = circle_fit(ring)
        out.append(hedge_ring(ngon(cx, cz, r + 0.25, 28), 0.06, h, 0.55))
    out += basin(sx, sz, 0.08, 1.45, 0.4)
    out.append(lathe([(0.0, 0.0), (0.45, 0.0), (0.35, 0.5), (0.0, 0.6)], BRONZE, 8).T(sx, 0.3, sz))
    from meshkit import tube
    out.append(lathe([(0.0, -0.3), (0.32, -0.2), (0.42, 0.05), (0.28, 0.3), (0.0, 0.35)], BRONZE, 8).S(1, 0.8, 1.4).T(sx, 1.1, sz))
    out.append(tube([(sx, 1.3, sz + 0.35), (sx, 1.9, sz + 0.5), (sx, 2.5, sz + 0.25), (sx, 2.6, sz - 0.05)], 0.09, BRONZE, 6))
    for k in (-1, 1):
        out.append(box(0.07, 0.8, 0.6, BRONZE).R(0, 0, k * 0.6).T(sx + k * 0.4, 1.2, sz - 0.15))
    # Löwenbrunnen: a round basin, a square pedestal with four lions carrying the upper bowl
    lx, lz, lr = circle_fit(R(858244300))
    out += basin(lx, lz, 0.08, lr, 0.5)
    out.append(B(lx - 1.0, lx + 1.0, 0.0, 1.3, lz - 1.0, lz + 1.0, STONE_L))
    for a in range(4):
        th = a * math.pi / 2 + math.pi / 4
        x, z = lx + 0.95 * math.cos(th), lz + 0.95 * math.sin(th)
        out.append(box(0.5, 0.9, 0.9, STONE_L).R(0, -th, 0).T(x, 1.3, z))
        out.append(box(0.45, 0.45, 0.45, STONE_L).T(x * 1.0 + 0.0, 2.2, z))
    out.append(cyl(0.35, 0.35, 1.1, STONE_L, 10).T(lx, 1.3, lz))
    out.append(lathe([(0.3, 0.0), (1.7, 0.15), (1.75, 0.4), (0.0, 0.4)], STONE_L, 20).T(lx, 2.4, lz))
    out.append(cap(ngon(lx, lz, 1.55, 20), 2.78, WATER))
    # Marienbrunnen in the courtyard: a gabled stone niche over an octagonal trough
    mx, mz = 6.77, -34.65
    th = math.atan2(-42.51 + 28.19, 17.46 + 10.74)                       # along the north courtyard wall
    t = np.array([math.cos(th), math.sin(th)])
    n = np.array([t[1], -t[0]])
    if n[1] < 0:
        n = -n
    f = Face(np.array([mx, mz]) - t * 1.4 - n * 0.6, t, n)
    out.append(f.slab(0, 2.8, 0.0, 3.6, -0.8, 0.0, (0.78, 0.75, 0.68)))
    gab = [(0.0, 3.6), (2.8, 3.6), (1.4, 5.0)]
    out.append(f.poly(gab, (0.78, 0.75, 0.68), 0.0))
    out.append(f.poly(gab, (0.78, 0.75, 0.68), -0.8))
    for side in (0, 1):
        x0 = 0.0 if side == 0 else 2.8
        sgn = 1 if side == 0 else -1
        V = [f.P(x0, 3.6, 0.05), f.P(1.4, 5.0, 0.05), f.P(1.4, 5.0, -0.85), f.P(x0, 3.6, -0.85)]
        out.append(Mesh(V, [(0, 1, 2), (0, 2, 3)], (0.70, 0.30, 0.22)))
        out[-1].f = out[-1].f if sgn > 0 else out[-1].f[:, ::-1]
    out.append(f.slab(1.0, 1.8, 5.0, 5.6, -0.6, -0.2, (0.78, 0.75, 0.68)))
    out.append(f.poly(arch_pts(1.4, 1.2, 2.5, 0.9, 6, True), (0.35, 0.45, 0.65), 0.04))
    oc = ngon(mx + n[0] * 0.4, mz + n[1] * 0.4, 1.1, 8, math.pi / 8)
    out.append(extrude(oc, 0.0, 0.8, STONE, holes=[ngon(mx + n[0] * 0.4, mz + n[1] * 0.4, 0.85, 8, math.pi / 8)]))
    out.append(cap(ngon(mx + n[0] * 0.4, mz + n[1] * 0.4, 0.85, 8, math.pi / 8), 0.65, WATER))
    # Gänsemännchenbrunnen in the front garden: small basin and a column with the figure
    gx, gz = -10.36, 17.86
    out += basin(gx, gz, 0.08, 1.2, 0.45)
    out.append(cyl(0.22, 0.18, 1.6, STONE_L, 8).T(gx, 0.1, gz))
    out.append(cyl(0.16, 0.12, 0.7, BRONZE, 6).T(gx, 1.7, gz))
    return out


# ── Trees ────────────────────────────────────────────────────────────────────
def sphere(r, c, seg=7, rings=4):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def blob(cx, cy, cz, r, flat, col, seed, seg=7, rings=4):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.3, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.68 + 0.42 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def broadleaf(x, z, y, h, crown, seed, n=9):
    """A lime or beech: a trunk, a few boughs and a rounded crown of clumps."""
    rr = np.random.default_rng(seed)
    BK = (0.33, 0.29, 0.24)
    FOL = tuple(np.clip(np.array((0.24, 0.38, 0.17)) * (0.9 + 0.2 * rr.random()), 0, 1))
    out = [cyl(0.3, 0.18, h * 0.5, BK, 6, caps=False).T(x, y - 0.5, z)]
    cy = y + h * 0.58
    for k in range(n):
        u = rr.normal(size=3); u /= np.linalg.norm(u)
        u[1] = u[1] * 0.75
        f = 0.45 + 0.35 * rr.random()
        p = (x + u[0] * crown / 2 * f, cy + u[1] * h * 0.32 * f, z + u[2] * crown / 2 * f)
        out.append(blob(*p, crown * (0.27 + 0.08 * rr.random()), 0.85, FOL, seed + k))
    out.append(blob(x, cy + h * 0.18, z, crown * 0.32, 0.8, FOL, seed + 99))
    return out


def spruce(x, z, y, h, crown, seed):
    """A spruce or fir: a slim trunk and stacked, slightly irregular cones."""
    rr = np.random.default_rng(seed)
    FOL = tuple(np.clip(np.array((0.13, 0.25, 0.14)) * (0.85 + 0.3 * rr.random()), 0, 1))
    out = [cyl(0.25, 0.12, h * 0.3, (0.30, 0.24, 0.19), 5, caps=False).T(x, y - 0.5, z)]
    tiers = 3
    for k in range(tiers):
        y0 = y + h * (0.18 + 0.26 * k)
        r = crown / 2 * (1.0 - 0.27 * k)
        hh = h * (0.45 - 0.05 * k)
        out.append(cyl(r, 0.0, hh, FOL, 7, caps=True).T(x + rr.normal(0, 0.1), y0, z + rr.normal(0, 0.1)))
    return out


def yew(x, z, y, h, seed):
    """A clipped yew or conifer in the courtyard and garden (small)."""
    return [lathe([(0.0, 0.0), (0.55, 0.15), (0.65, h * 0.45), (0.4, h * 0.85), (0.0, h)], HEDGE, 7).T(x, y, z)]


OSM_TREES = [((8.98, -13.0), "n"), ((21.24, -11.56), "s"), ((-18.82, 26.51), "b"), ((1.81, -33.5), "B"),
             ((13.84, -15.14), "s"), ((20.6, -11.78), "s"), ((21.49, -11.44), "s"), ((8.59, -22.55), "n"),
             ((10.92, -13.6), "s"), ((23.22, -12.14), "s"), ((20.4, -12.15), "s"), ((-9.09, 38.69), "b"),
             ((-23.06, 35.59), "b"), ((17.71, -33.97), "n"), ((-18.06, 42.08), "b"), ((21.6, -10.78), "s"),
             ((-23.1, 32.07), "b"), ((14.63, -15.55), "s"), ((-11.54, 41.31), "b"), ((-21.64, 39.37), "b"),
             ((13.78, -15.61), "s"), ((11.91, -14.25), "s")]


def trees():
    out = []
    for i, ((x, z), k) in enumerate(OSM_TREES):
        if k == "b":
            out += broadleaf(x, z, 0.0, 11.0, 7.0, 300 + i)
        elif k == "B":
            out += broadleaf(x, z, 0.0, 13.0, 9.0, 300 + i)
        elif k == "n":
            out += spruce(x, z, 0.0, 12.0, 5.0, 300 + i)
        else:
            out += yew(x, z, 0.0, 2.6, 300 + i)
    # the wooded slopes of the hill: trees on the skirt
    pts = []
    tries = 0
    rr = np.random.default_rng(77)
    while len(pts) < 60 and tries < 5000:
        tries += 1
        x, z = rr.uniform(-75, 95), rr.uniform(-95, 85)
        d = core_dist(np.array([x]), np.array([z]))[0]
        if not (6.0 < d < SKIRT - 3):
            continue
        if any(math.dist((x, z), p) < 7.0 for p in pts):
            continue
        pts.append((x, z))
    for i, (x, z) in enumerate(pts):
        y = float(skirt_h(np.array([x]), np.array([z]))[0])
        if rr.random() < 0.55:
            out += spruce(x, z, y, rr.uniform(13, 19), rr.uniform(4.5, 6.5), 700 + i)
        else:
            out += broadleaf(x, z, y, rr.uniform(11, 16), rr.uniform(7, 10), 700 + i, n=7)
    return out


# ── The hill: a skirt of wooded slope round the castle ───────────────────────
# The precinct stands on the crest of the hill (≈844 m, Wikidata P2044; the terrain of terrain.json agrees). Right
# outside the curtain walls the ground is ~3.5 m lower (the outer face of the walls), then the skirt follows the
# terrain of terrain.json (Terrain Tiles / EU-DEM) out to SKIRT m, where it meets it.
SKIRT = 30.0          # how far the slope reaches from the walls (m)
GROUND_AT = (-2.0, 17.0)


def _terrain():
    import base64
    t = json.loads((ROOT / "models" / "Q161988" / "terrain.json").read_text("utf-8"))
    n = t["n"]
    q = np.frombuffer(base64.b64decode(t["h"]), "<i2").reshape(n, n).astype(np.float64)
    h = np.where(q == -32768, np.nan, t["off"] + q / 10)
    c, s = math.cos(math.radians(HEADING)), math.sin(math.radians(HEADING))

    def at(x, z):
        e, nn = -x * c + z * s, x * s + z * c
        fi = (np.asarray(e) - t["x0"]) / t["c"]
        fj = (t["y0"] - np.asarray(nn)) / t["c"]
        i0 = np.clip(np.floor(fi).astype(int), 0, n - 2); j0 = np.clip(np.floor(fj).astype(int), 0, n - 2)
        tx = np.clip(fi - i0, 0, 1); tz = np.clip(fj - j0, 0, 1)
        return (h[j0, i0] * (1 - tx) * (1 - tz) + h[j0, i0 + 1] * tx * (1 - tz)
                + h[j0 + 1, i0] * (1 - tx) * tz + h[j0 + 1, i0 + 1] * tx * tz)
    return at


TERRAIN = _terrain()
E0 = float(TERRAIN(np.array(GROUND_AT[0]), np.array(GROUND_AT[1])))


def dem_rel(X, Z):
    return TERRAIN(X, Z) - E0


def _poly_dist(X, Z, P):
    P = np.asarray(ccw(P), float)
    ins = np.zeros(X.shape, bool)
    dmin = np.full(X.shape, np.inf)
    n = len(P)
    for i in range(n):
        (x0, z0), (x1, z1) = P[i], P[(i + 1) % n]
        cond = ((z0 > Z) != (z1 > Z)) & (X < (x1 - x0) * (Z - z0) / ((z1 - z0) + 1e-12) + x0)
        ins ^= cond
        dx, dz = x1 - x0, z1 - z0
        t = np.clip(((X - x0) * dx + (Z - z0) * dz) / (dx * dx + dz * dz + 1e-12), 0, 1)
        dmin = np.minimum(dmin, np.hypot(X - (x0 + t * dx), Z - (z0 + t * dz)))
    return np.where(ins, 0.0, dmin)


CORES = None


def cores():
    global CORES
    if CORES is None:
        CORES = [(PLATEAU, lambda X, Z: np.zeros_like(X)),
                 (ccw(FB_S + []), lambda X, Z: np.zeros_like(X)),
                 (ccw(FB_N), lambda X, Z: np.zeros_like(X)),
                 (ccw(KB), lambda X, Z: np.full_like(X, KB_Y)),
                 (ngon(*FB_TOWER[:2], FB_TOWER[2], 8), lambda X, Z: np.zeros_like(X)),
                 (LANE, lambda X, Z: -3.0 + 3.0 * np.clip((Z - 18.3) / (-23.0), 0, 1)),
                 (road_poly(), lambda X, Z: -3.0 - 5.0 * np.clip(np.hypot(X - ROAD[0][0], Z - ROAD[0][1]) / math.dist(*ROAD), 0, 1))]
    return CORES


def core_dist(X, Z):
    return np.min([_poly_dist(X, Z, P) for P, _ in cores()], axis=0)


def skirt_h(X, Z):
    """The slope: ~3.5 m below the walls just outside them, then back to the terrain of the area by SKIRT m."""
    best = np.full(X.shape, -np.inf)
    for P, lv in cores():
        d = _poly_dist(X, Z, P)
        best = np.maximum(best, lv(X, Z) - 0.4 - 3.4 * sstep(0.0, 2.0, d))
    d = core_dist(X, Z)
    dem = dem_rel(X, Z) - 0.3
    near = np.minimum(best, dem - 3.4 * (1 - sstep(2.0, 14.0, d)))
    w = sstep(6.0, SKIRT - 2.0, d)
    p = np.stack([X, np.zeros_like(X), Z], -1).reshape(-1, 3)
    nz = (fbm(p, 0.07, 5, 3).reshape(X.shape) - 0.5) * 1.6
    h = near * (1 - w) + dem * w
    return h + nz * sstep(3.0, 8.0, d) * (1 - sstep(SKIRT - 8.0, SKIRT, d))


def hill():
    step = 3.0
    xs = np.arange(-78.0, 100.0 + step, step)
    zs = np.arange(-100.0, 88.0 + step, step)
    X, Z = np.meshgrid(xs, zs)
    Hh = skirt_h(X, Z)
    d = core_dist(X, Z)
    nx, nz = len(xs), len(zs)
    V = np.stack([X.ravel(), Hh.ravel(), Z.ravel()], 1)
    F = []
    dv = d.ravel()
    for j in range(nz - 1):
        for i in range(nx - 1):
            a = j * nx + i
            q = [a, a + 1, a + nx, a + nx + 1]
            ds = dv[q]
            if ds.min() > SKIRT - 1.0:
                continue
            if ds.max() <= 0.0:
                continue                                   # under the plateau
            F += [(a, a + nx, a + 1), (a + 1, a + nx, a + nx + 1)]
    m = Mesh(V, F, (0.3, 0.3, 0.2))
    # colour: forest floor with moss and rock where it is steep
    p = m.v
    g = fbm(p, 0.08, 9, 3)
    k = sstep(0.0, 6.0, dv)
    forest = np.array((0.27, 0.32, 0.17))
    moss = np.array((0.36, 0.42, 0.22))
    rock = np.array((0.52, 0.50, 0.45))
    C = forest[None] * (1 - g[:, None]) + moss[None] * g[:, None]
    steep = (sstep(0.0, 3.0, dv) * (1 - sstep(4.0, 9.0, dv)))[:, None] * 0.6
    C = C * (1 - steep) + rock[None] * steep
    m.c = np.clip(C * (0.9 + 0.2 * k[:, None] * 0), 0, 1)
    # drop unused vertices
    used = np.unique(m.f)
    remap = -np.ones(len(m.v), int); remap[used] = np.arange(len(used))
    return Mesh(m.v[used], remap[m.f], m.c[used])


def footprint():
    pts = []
    for P in (PLATEAU, LANE, ccw(FB_S), ccw(FB_N), ccw(KB), road_poly()):
        pts += list(P)
    pts = np.array(pts)
    # convex hull, grown by 3 m
    P = sorted(map(tuple, pts))
    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and (lower[-1][0] - lower[-2][0]) * (p[1] - lower[-2][1]) - (lower[-1][1] - lower[-2][1]) * (p[0] - lower[-2][0]) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and (upper[-1][0] - upper[-2][0]) * (p[1] - upper[-2][1]) - (upper[-1][1] - upper[-2][1]) * (p[0] - upper[-2][0]) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return offset(hull, 3.0)


def build():
    mb = main_building()
    gh = gatehouse()
    sb = side_buildings()
    gr = grounds()
    fo = fountains()
    tr = trees()
    hl = hill()
    return [("main_building", merge(mb)), ("gatehouse", merge(gh)), ("fuerstenbau_kavaliersbau", merge(sb)),
            ("walls_and_courtyard", merge(gr)), ("fountains_and_gardens", merge(fo)), ("trees", merge(tr)),
            ("hill", hl)]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q161988"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in parts:
        if name not in ("hill", "trees"):
            k = 0.95 + 0.05 * fbm(m.v, 0.07, 7, 2)
            m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.88)
    allv = np.vstack([m.v for _, m in parts])
    lo, hi = allv.min(0), allv.max(0)
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [[round(x, 1), round(z, 1)] for x, z in footprint()]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB, x {lo[0]:.1f}..{hi[0]:.1f}, y {lo[1]:.1f}..{hi[1]:.1f}, "
          f"z {lo[2]:.1f}..{hi[2]:.1f}")
    for name, m in parts:
        print(f"  {name}: {m.tris}")


if __name__ == "__main__":
    main()
