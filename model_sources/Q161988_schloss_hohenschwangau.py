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
  top; the painted coats of arms and the frames of the windows; the two bays and the stepped gables of the garden front, rows of neo-Gothic windows.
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
from meshkit import Mesh, merge, walls, triangulate, ring_area, offset, fbm, sstep  # noqa: E402
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, deck, grow, limb, op, rect, save, up  # noqa: E402

HEADING = 218.2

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


FB_S = [(19.3, -35.93), (28.32, -33.93), (32.44, -21.95), (24.75, -17.29)]
FB_N = [(17.46, -42.51), (29.54, -48.24), (35.49, -37.33), (28.32, -33.93), (19.3, -35.93)]
FB_TOWER = circle_fit([(32.44, -21.95), (33.52, -21.59), (34.53, -20.38), (34.6, -18.65), (33.42, -17.46),
                       (31.84, -16.87), (30.21, -17.55), (29.63, -19.05)])
ST_TOWER = circle_fit([(33.13, -42.26), (34.38, -42.49), (35.36, -43.63), (35.26, -44.63), (34.54, -46.14)])
KB = [(34.54, -46.14), (53.81, -55.42), (58.65, -45.32), (36.72, -34.77)]
KB_Y = -2.0        # ground of the Kavaliersbau, a little down the slope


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


OSM_TREES = [((8.98, -13.0), "n"), ((21.24, -11.56), "s"), ((-18.82, 26.51), "b"), ((1.81, -33.5), "B"),
             ((13.84, -15.14), "s"), ((20.6, -11.78), "s"), ((21.49, -11.44), "s"), ((8.59, -22.55), "n"),
             ((10.92, -13.6), "s"), ((23.22, -12.14), "s"), ((20.4, -12.15), "s"), ((-9.09, 38.69), "b"),
             ((-23.06, 35.59), "b"), ((17.71, -33.97), "n"), ((-18.06, 42.08), "b"), ((21.6, -10.78), "s"),
             ((-23.1, 32.07), "b"), ((14.63, -15.55), "s"), ((-11.54, 41.31), "b"), ((-21.64, 39.37), "b"),
             ((13.78, -15.61), "s"), ((11.91, -14.25), "s")]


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
    forest = np.array((0.33, 0.37, 0.21))
    moss = np.array((0.40, 0.46, 0.25))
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


# ── Drawing with archkit ─────────────────────────────────────────────────────
QID = "Q161988"
C3 = lambda *c: np.array(c, float)                              # noqa: E731
RN = np.random.default_rng(1836)
YE, YD = C3(0.93, 0.80, 0.55), C3(0.80, 0.69, 0.50)             # the pale ochre render, its weathered foot
CP, TC, RED = C3(0.42, 0.27, 0.21), C3(0.56, 0.38, 0.27), C3(0.62, 0.20, 0.16)          # tiled caps, terracotta frames, the red paint of the Fürstenbau
DKS, STN = C3(0.33, 0.30, 0.28), C3(0.70, 0.66, 0.59)           # dark string courses and gutters, stone
GLA, WOOD_ = C3(0.17, 0.21, 0.26), C3(0.36, 0.24, 0.16)
TIL, SLT = C3(0.60, 0.31, 0.22), C3(0.36, 0.39, 0.45)
WT = 18.6                                                       # foot of the merlons of the main building


def rend(k=0.02):
    return np.clip(YE * (1 + RN.normal(0, k)), 0, 1)


def wall(L, y0, y1, c=None):
    """A rendered wall in one bay after another, darker and damper towards the ground."""
    c = rend() if c is None else c
    ys = [y0] + [y for y in (0.0, 1.2) if y0 < y < y1] + [y1]
    for a, b in zip(ys, ys[1:]):
        rect("plaster", -L / 2, L / 2, a, b, c * (0.86 if b <= 0.01 else 0.94 if b <= 1.21 else 1.0))


def merlons(L, y, niche=False, wd=0.95, h=0.95, th=0.42, step=1.65, w=0.1, corbels=True, c=None):
    """The battlements: each merlon on its bracket, with a little tiled saddle."""
    c = YE if c is None else c
    n = max(1, int(round(L / step)))
    if L < 0.9:
        return
    rect("plaster", -L / 2, L / 2, y - 0.02, y + 0.42, c, w); up("plaster", [(-L / 2, y + 0.42, w), (L / 2, y + 0.42, w), (L / 2, y + 0.42, w - th), (-L / 2, y + 0.42, w - th)], CP)
    rect_back(-L / 2, L / 2, y - 0.4, y + 0.42, w - th, c)
    wd = min(wd, L / n * 0.6)
    for i in range(n):
        u = (i + 0.5) * L / n - L / 2
        bx("plaster", u - wd / 2, u + wd / 2, y + 0.42, y + 0.42 + h, w - th, w + 0.04, c, "xXzZ")
        t = y + 0.42 + h
        for s in (1, -1):
            f = w - th / 2 + s * (th / 2 + 0.14)
            add("teja", [(u - wd / 2 - 0.09, t, f), (u + wd / 2 + 0.09, t, f), (u + wd / 2 + 0.09, t + 0.24, w - th / 2), (u - wd / 2 - 0.09, t + 0.24, w - th / 2)], CP * RN.uniform(0.85, 1.2), (0, 1, s))
        if niche:
            A.flat("plaster", [(u - 0.2, y + 0.3), (u + 0.2, y + 0.3), (u + 0.2, y + 0.75), (u, y + 1.0), (u - 0.2, y + 0.75)], RED, w + 0.055)
        if corbels:
            bx("plaster", u - wd / 2, u + wd / 2, y - 0.3, y, 0, w + 0.03, c * 0.97, "xXZy"); bx("plaster", u - wd / 3.2, u + wd / 3.2, y - 0.62, y - 0.3, 0, w * 0.6 + 0.02, c * 0.94, "xXZy")


def rect_back(u0, u1, y0, y1, w, c):
    add("plaster", [(u0, y0, w), (u1, y0, w), (u1, y1, w), (u0, y1, w)], np.asarray(c) * 0.9, (0, 0, -1))


def awning(u, w, y, h, d=0.7):
    n = 6
    for i in range(n):
        a, b = u - w / 2 + w * i / n, u - w / 2 + w * (i + 1) / n
        add("tela", [(a, y - h, d), (b, y - h, d), (b, y, 0.1), (a, y, 0.1)], C3(0.30, 0.45, 0.66) if i % 2 else C3(0.88, 0.88, 0.86), (0, 0.6, 1))


def win(u, y, w, h, style="castle", awn=False, rise=0.0):
    """A window: castle = terracotta frame and a hood with drops; arc = a red segmental hood; step = a stepped hood; small = attic light."""
    o = op(u, w, y, y + h, rise)
    P = A.shape(o, 0.0)
    A.flat("glass", P, GLA * RN.uniform(0.8, 1.2), 0.015)
    fr = {"castle": TC, "arc": YE * 1.03, "step": YE * 1.02, "small": YE * 1.04}[style]
    band("plaster", o, 0.16, fr, 0.09)
    k = 2 if w < 1.6 else 3
    for i in range(1, k):
        q = u - w / 2 + w * i / k
        bx("plaster", q - 0.035, q + 0.035, y, y + h - rise * 0.3, 0, 0.06, C3(0.80, 0.77, 0.70) if style != "arc" else TC, "xXZ")
    if h > 1.3:
        bx("plaster", u - w / 2, u + w / 2, y + h * 0.62, y + h * 0.62 + 0.07, 0, 0.055, C3(0.80, 0.77, 0.70) if style != "arc" else TC, "yYZ")
    bx("plaster", u - w / 2 - 0.22, u + w / 2 + 0.22, y - 0.2, y - 0.04, 0, 0.2, DKS if style != "castle" else TC * 0.9, "xXZYy")
    t = y + h
    if style == "castle":
        bx("plaster", u - w / 2 - 0.32, u + w / 2 + 0.32, t + 0.16, t + 0.32, 0, 0.18, TC * 0.85, "xXZYy")
        for s in (-1, 1):
            bx("plaster", *sorted((u + s * (w / 2 + 0.16), u + s * (w / 2 + 0.32))), t - 0.35, t + 0.16, 0, 0.14, TC * 0.9, "xXZy")
    elif style == "arc":
        for a, b in zip(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7)[1:]):
            f = lambda q: t + 0.42 - 0.32 * q * q               # noqa: E731
            r = w / 2 + 0.42
            add("plaster", [(u + a * r, f(a), 0.13), (u + b * r, f(b), 0.13), (u + b * r, f(b) + 0.13, 0.13), (u + a * r, f(a) + 0.13, 0.13)], RED, (0, 0, 1))
        for s in (-1, 1):
            bx("plaster", *sorted((u + s * (w / 2 + 0.3), u + s * (w / 2 + 0.44))), t - 0.4, t + 0.12, 0, 0.13, RED, "xXZ")
    elif style == "step":
        r = w / 2 + 0.35
        for a, b, c, d in ((-r - 0.3, -r + 0.13, t - 0.55, t - 0.42), (-r, -r + 0.13, t - 0.42, t + 0.12), (-r, -w / 4, t + 0.12, t + 0.25), (-w / 4 - 0.13, -w / 4, t + 0.25, t + 0.6), (-w / 4 - 0.13, w / 4 + 0.13, t + 0.6, t + 0.73),
                           (w / 4, w / 4 + 0.13, t + 0.25, t + 0.6), (w / 4, r, t + 0.12, t + 0.25), (r - 0.13, r, t - 0.42, t + 0.12), (r - 0.13, r + 0.3, t - 0.55, t - 0.42)):
            rect("plaster", u + a, u + b, c, d, TC * 0.8, 0.1)
    elif style == "small":
        bx("plaster", u - w / 2 - 0.3, u + w / 2 + 0.3, t + 0.18, t + 0.32, 0, 0.12, YE * 0.9, "xXZYy"); bx("plaster", u - w / 5, u + w / 5, t + 0.32, t + 0.52, 0, 0.12, YE * 0.92, "xXZY")
    if awn:
        awning(u, w * 1.02, t, h * 0.5)


def cordon(L, y, c=DKS, h=0.22, d=0.14):
    bx("plaster", -L / 2 - 0.03, L / 2 + 0.03, y, y + h, 0, d, c, "ZYy")


BAL = C3(0.42, 0.39, 0.36)


def balcony(u, w, y, d=1.0, c=None, h=1.0):
    c = BAL if c is None else c
    bx("plaster", u - w / 2, u + w / 2, y - 0.22, y, 0, d, c, "xXZYy")
    n = max(2, int(w / 1.1))
    for i in range(n + 1):
        q = u - w / 2 + 0.12 + (w - 0.24) * i / n
        bx("plaster", q - 0.12, q + 0.12, y - 1.0, y - 0.22, 0, d * 0.35, c * 0.95, "xXZy"); bx("plaster", q - 0.12, q + 0.12, y - 0.6, y - 0.22, 0, d * 0.75, c * 0.95, "xXZy")
    parapet_([(u - w / 2, 0.0), (u - w / 2, d), (u + w / 2, d), (u + w / 2, 0.0)], y, h, c)


def parapet_(P, y, h, c):
    """A stone parapet pierced by quatrefoils along the polyline P [(u, w)]."""
    for (a0, b0), (a1, b1) in zip(P, P[1:]):
        L = math.hypot(a1 - a0, b1 - b0)
        n = (b1 - b0) / L, -(a1 - a0) / L
        n = (-n[0], -n[1])
        k = max(1, int(round(L / 0.8)))
        f = lambda t, yy, e=0.0: (a0 + (a1 - a0) * t / L + n[0] * e, yy, b0 + (b1 - b0) * t / L + n[1] * e)                 # noqa: E731
        for s in (1, -1):
            e = 0.09 * s
            for ya, yb, q in ((y, y + 0.16, 1.0), (y + h - 0.16, y + h, 1.05)):
                add("plaster", [f(0, ya, e), f(L, ya, e), f(L, yb, e), f(0, yb, e)], c * q, (n[0] * s, 0, n[1] * s))
            for i in range(k + 1):
                m = L * i / k
                add("plaster", [f(max(0, m - 0.07), y, e), f(min(L, m + 0.07), y, e), f(min(L, m + 0.07), y + h, e), f(max(0, m - 0.07), y + h, e)], c, (n[0] * s, 0, n[1] * s))
            for i in range(k):                                  # the cusps, as a saltire of thin bars
                m, r = L * (i + 0.5) / k, L / k / 2
                for g in (-1, 1):
                    add("plaster", [f(m - r, y + (0.12 if g > 0 else h - 0.2), e * 0.7), f(m - r + 0.12, y + (0.12 if g > 0 else h - 0.12), e * 0.7), f(m + r, y + (h - 0.12 if g > 0 else 0.12), e * 0.7), f(m + r - 0.12, y + (h - 0.2 if g > 0 else 0.2), e * 0.7)], c * 0.95, (n[0] * s, 0, n[1] * s))
        up("plaster", [f(0, y + h, 0.12), f(L, y + h, 0.12), f(L, y + h, -0.12), f(0, y + h, -0.12)], c * 1.1)


def edges(P):
    P = ccw(P)[::-1]
    return [(a, b, math.dist(a, b)) for a, b in zip(P, P[1:] + P[:1]) if math.dist(a, b) > 0.05]


def place(L, step=2.9, margin=1.3):
    k = max(1, int((L - 2 * margin) // step) + 1) if L > 2.4 else 0
    return [(j - (k - 1) / 2) * min(step, (L - 2 * margin) / max(k - 1, 1) if k > 1 else step) for j in range(k)]


def free(a, b, L, u, polys, y=5.0, out=0.9):
    """Is the wall point u (from its middle) in the open air?"""
    t = (np.array(b) - a) / L; m = (np.array(a) + b) / 2 + t * u + np.array([-t[1], t[0]]) * out
    return not any(inside(m[0], m[1], Q) and y < top_ for Q, top_ in polys)


OCT = lambda x, z, r, a=0.0: [(x + r / math.cos(math.pi / 8) * math.cos(a + math.pi / 8 + k * math.pi / 4), z + r / math.cos(math.pi / 8) * math.sin(a + math.pi / 8 + k * math.pi / 4)) for k in range(8)]                 # noqa: E731


def tower(x, z, r, y0, yb, yt, a, rows, flag=False, polys=(), awn=True, arms=None):
    """A tower: round foot up to the cordon yb, then an octagon with its corbelled battlements (top of the wall yt)."""
    with at(0, x, z):
        A.lat("plaster", [(r + 0.95, y0), (r + 0.62, 0.0), (r + 0.4, yb - 0.1)], YE * 0.95, 20)
        A.lat("plaster", [(r + 0.4, yb - 0.1), (r + 0.62, yb), (r + 0.62, yb + 0.16), (r + 0.1, yb + 0.6)], DKS * 1.1, 20)
    P = OCT(x, z, r, a)
    for i, (p, q, L) in enumerate(edges(P)):
        with A.side(p, q):
            wall(L, yb, yt - 1.2, rend(0.012))
            for y, w, h, st in rows:
                if (i % 2 == 0 or st == "castle") and free(p, q, L, 0, polys, y):
                    win(0, y, w, h, st, awn and st == "castle" and RN.random() < 0.4)
    B_ = OCT(x, z, r + 0.42, a)
    for p, q, L in edges(B_):
        with A.side(p, q):
            rect("plaster", -L / 2, L / 2, yt - 0.35, yt + 0.02, YE)
            n = 3
            for k in range(n):                                  # little arches on brackets
                u, s = (k + 0.5) * L / n - L / 2, L / n / 2
                bx("plaster", u - s - 0.09, u - s + 0.09, yt - 1.15, yt - 0.35, -0.42, 0.0, YE * 0.96, "xXZy")
                A.flat("plaster", [(u - s, yt - 0.35), (u - s, yt - 0.75), (u - s * 0.55, yt - 0.47), (u, yt - 0.4), (u, yt - 0.35)], YE * 0.98, -0.01); A.flat("plaster", [(u + s, yt - 0.35), (u + s, yt - 0.75), (u + s * 0.55, yt - 0.47), (u, yt - 0.4), (u, yt - 0.35)], YE * 0.98, -0.01)
            rect("plaster", -L / 2, L / 2, yt - 1.2, yt - 0.35, YE * 0.72, -0.4)
            merlons(L, yt, w=0.0, step=L, wd=min(1.25, L * 0.55), h=0.85, corbels=False)
    deck("lead", B_, yt + 0.1, SLT)
    if flag:
        limb("hierro", (x, yt, z), (x, yt + 6.0, z), 0.07, 0.05, C3(0.85, 0.85, 0.85), 6)
        for s in (1, -1):
            for k in range(4):
                add("tela", [(x + 0.1 * math.sin(k), yt + 4.6, z + 0.08 + 0.55 * k), (x + 0.1 * math.sin(k + 1), yt + 4.6, z + 0.08 + 0.55 * (k + 1)), (x + 0.1 * math.sin(k + 1), yt + 5.8, z + 0.08 + 0.55 * (k + 1)), (x + 0.1 * math.sin(k), yt + 5.8, z + 0.08 + 0.55 * k)],
                    C3(0.35, 0.60, 0.82) if k % 2 else C3(0.92, 0.92, 0.92), (s, 0, 0))


ROWS = [(6.3, 1.15, 2.1, "castle"), (10.6, 1.15, 2.0, "castle"), (15.2, 0.75, 0.9, "small")]
WINGS = (1571641115, 1571641116, 1571641117, 1571641118, 1571641111)
T_SW, T_SE = (-10.0, 10.0, 2.75), (6.0, 10.35, 2.95)
T_NE, T_NW2 = (12.55, -9.35, 2.95), (-9.9, -6.0, 2.7)


def main_building():
    polys = [(ccw(R(i)), WT) for i in WINGS] + [(ccw(R(1571641110)), WT)]
    tw = [(OCT(x, z, r + 0.6), 25.0) for x, z, r in (T_SW, T_SE, T_NE, T_NW2)]
    gh = [(ccw(R(1549667347)), 11.0), (ccw(R(1549449059)), 2.4)]
    for i in WINGS:
        P = ccw(R(i))
        deck("lead", P, WT - 0.2, SLT * 1.05)
        for a, b, L in edges(P):
            if not free(a, b, L, 0, polys, 5, 0.5) or not free(a, b, L, 0, tw, 5, -0.3):
                continue
            with A.side(a, b):
                wall(L, FOUND, WT)
                if free(a, b, L, 0, gh, 5):
                    cordon(L, 5.2)
                merlons(L, WT)
                us = place(L, 2.75, 1.25)
                centre = i == 1571641115 and L > 10
                for u in us:
                    for y, w, h, st in ROWS + [(2.0, 0.95, 1.35, "small")]:
                        if centre and abs(u) < 1.5 and y < 13:
                            continue
                        if free(a, b, L, u, tw + gh, y):
                            win(u, y, w, h, st, st == "castle" and RN.random() < 0.45)
                if centre:                                      # the garden front to the valley: pointed doors, balcony, broad window
                    for u in (-0.95, 0.95):
                        win(u, 1.2, 1.25, 3.0, "castle", rise=0.9)
                    for u in (-2.0, 0.0, 2.0):
                        A.prism("plaster", 0.26, 0.24, 0.0, 4.75, STN * 0.85, 8, u, 1.35)
                    bx("plaster", -2.4, 2.4, 4.75, 5.15, 0, 1.7, BAL * 1.1, "xXZYy"); parapet_([(-2.4, 0.0), (-2.4, 1.65), (2.4, 1.65), (2.4, 0.0)], 5.15, 1.05, BAL)
                    for u, w in ((-1.55, 1.15), (0.0, 1.5), (1.55, 1.15)):
                        win(u, 5.7, w, 2.6 if u == 0 else 2.1, "castle", True)
                    win(0.0, 10.5, 3.3, 2.1, "castle", True, rise=0.55)
                elif i == 1571641117 and L > 5:                 # the balcony over the forecourt
                    balcony(0.2, 2.4, 10.4, 1.0)
                elif i == 1571641116 and L > 7:
                    balcony(0.0, 2.6, 10.4, 1.0); win(-2.9, 0.4, 1.4, 2.6, "castle", rise=0.6)
    # the hipped roof behind the parapet with its chimneys
    core = ccw(R(1571641110))
    V = hip_roof(core, WT - 0.2, 2.6, (1, 1, 1))
    V.c = np.tile(SLT, (len(V.v), 1)); A.mesh("pizarra", V)
    cx, cz = centroid(core)
    for dx, dz in ((-4.5, 1.5), (2.5, -3.5), (3.5, 3.0), (-2.5, -4.0)):
        x, z = cx + dx, cz + dz
        bx("plaster", x - 0.4, x + 0.4, WT, WT + 3.4, z - 0.6, z + 0.6, YE * 0.93); bx("teja", x - 0.5, x + 0.5, WT + 3.4, WT + 3.55, z - 0.7, z + 0.7, CP)
        for q in (-0.3, 0.3):
            A.prism("teja", 0.14, 0.12, WT + 3.55, WT + 4.1, CP, 6, x, z + q)
    rows = [(6.3, 0.95, 1.9, "castle"), (10.6, 0.95, 1.9, "castle"), (15.0, 0.75, 1.3, "castle"), (18.9, 0.6, 0.9, "small")]
    base = [(1.8, 0.8, 1.2, "small")]
    pl = polys + gh
    tower(*T_SW, FOUND, 5.2, 23.1, 0.0, rows, polys=pl)
    tower(*T_SE, FOUND, 5.2, 24.0, 0.2, rows, flag=True, polys=pl)
    tower(*T_NE, FOUND, 5.2, 23.4, 0.1, rows, polys=pl)
    tower(*T_NW2, FOUND, 5.2, 20.4, 0.35, rows[:3], polys=pl)


def turret(x, z, y0, y1, r, h, rows=(1,)):
    """A corbelled turret with its slate spire."""
    with at(0, x, z):
        A.lat("plaster", [(0.15, y0 - 2.6), (r * 0.45, y0 - 1.9), (r * 0.5, y0 - 1.6), (r * 0.75, y0 - 1.0), (r * 0.8, y0 - 0.7), (r, y0)], YE * 0.97, 10)
    P = OCT(x, z, r)
    for k, (a, b, L) in enumerate(edges(P)):
        with A.side(a, b):
            wall(L, y0, y1)
            cordon(L, y0 + (y1 - y0) * 0.42, YE * 0.85, 0.16, 0.1); cordon(L, y1 - 0.2, YE * 0.9, 0.2, 0.16)
            if k % 2 == 0:
                win(0, y1 - 1.6, 0.36, 1.0, "small")
    Q = [tuple(p) for p in OCT(x, z, r + 0.28)]
    A.fan("pizarra", Q + Q[:1], y1, (x, y1 + h, z), SLT)
    deck_down(Q, y1)
    limb("hierro", (x, y1 + h - 0.2, z), (x, y1 + h + 1.3, z), 0.035, 0.02, DKS, 4); A.ball("gilt", x, y1 + h + 0.5, z, 0.12, C3(0.85, 0.68, 0.3), 5)


def deck_down(Q, y):
    x, z = np.mean(Q, 0)
    for a, b in zip(Q, Q[1:] + Q[:1]):
        add("plaster", [(a[0], y, a[1]), (b[0], y, b[1]), (x, y, z)], YE * 0.8, (0, -1, 0))


def knight(u, y, c):
    A.figure("piedra", u, y, 0.22, 2.0, c, helmet=True, held="spear", shield=True, seg=5)


def arch_gate(u, y, w, h, rise, c=STN):
    o = op(u, w, y, y + h, rise)
    A.flat("madera", A.shape(o, 0.0), C3(0.12, 0.10, 0.09), 0.02)
    band("sillares", o, 0.42, c, 0.12)


def arms(u, y, s):
    rect("plaster", u - s * 0.8, u + s * 0.8, y, y + s * 1.9, C3(0.78, 0.70, 0.55), 0.06)
    for q in range(3):
        for k in range(4):
            rect("plaster", u - s * 0.42 + q * s * 0.28, u - s * 0.42 + (q + 1) * s * 0.28, y + 0.2 * s + k * 0.24 * s, y + 0.2 * s + (k + 1) * 0.24 * s, C3(0.25, 0.45, 0.70) if (q + k) % 2 else C3(0.9, 0.9, 0.88), 0.11)
    for a in (-0.62, -0.3, 0.0, 0.3, 0.62):
        A.ball("plaster", u + a * s, y + (1.55 - 0.5 * a * a) * s, 0.12, 0.2 * s, [RED, C3(0.75, 0.6, 0.3), C3(0.3, 0.45, 0.65)][int(abs(a) * 10) % 3], 5)


def gatehouse():
    main_ = [(ccw(R(177870937)), 25.0)]
    P = ccw(R(1549667347))
    deck("lead", P, 11.0, SLT * 1.1)
    for a, b, L in edges(P):
        if not free(a, b, L, 0, main_, 5, 0.5):
            continue
        with A.side(a, b):
            wall(L, FOUND, 11.2)
            cordon(L, 11.0, DKS, 0.25, 0.22)
            for u in place(L, 2.6, 1.2):
                if free(a, b, L, u, main_, 5):
                    win(u, 8.2, 1.0, 1.7, "castle", rise=0.12); win(u, 4.9, 1.05, 2.0, "castle", rise=0.12)
            parapet_([(-L / 2, 0.1), (L / 2, 0.1)], 11.25, 1.05, BAL)
    for a, b, d in (((-17.08, -3.66), (-21.23, -5.66), 0), ((-17.19, -13.65), (-13.06, -11.5), 0)):
        L = math.dist(a, b)
        t = (np.array(b) - a) / L; m = (np.array(a) + b) / 2 + np.array([-t[1], t[0]]) * 0.6
        if inside(m[0], m[1], P):
            a, b = b, a
        with A.side(a, b):
            lv = lane_y(*((np.array(a) + b) / 2))
            arch_gate(0, lv, 3.0, 3.7, 1.0); arms(0.0, lv + 4.1, 1.05)
            for s in (-1, 1):
                bx("sillares", *sorted((s * 1.35, s * 1.95)), lv + 3.6, lv + 3.9, 0, 0.5, STN); knight(s * 1.65, lv + 3.9, C3(0.60, 0.56, 0.50))
    turret(-21.05, -5.8, 9.8, 14.2, 1.15, 3.6)
    turret(-17.1, -13.4, 9.8, 14.2, 1.15, 3.6)
    T = ccw(R(1549449059))
    deck("losas", T, 2.0, C3(0.62, 0.59, 0.54))
    for a, b, L in edges(T):
        if free(a, b, L, 0, main_, 1, 0.5):
            with A.side(a, b):
                wall(L, FOUND, 2.05)
                parapet_([(-L / 2, -0.1), (L / 2, -0.1)], 2.05, 0.95, STN)
                for u in place(L, 2.6, 1.2):
                    win(u, 0.45, 1.0, 1.1, "small")


def dormer(x, z, y, th, s=1.0, w=1.5):
    """A shingled dormer looking to the direction (cos th, sin th)."""
    with at(90 - math.degrees(th), x, z, y):
        h = 1.15 * s
        bx("madera", -w * 0.36, w * 0.36, -0.7, h, -1.6 * s, 0.0, WOOD_ * 1.5, "xXZ")
        rect("glass", -w * 0.24, w * 0.24, 0.2, h - 0.15, GLA, 0.02)
        for q in (-1, 1):
            add("pizarra", [(q * w * 0.62, h - 0.3, 0.35), (0, h + 0.75 * s, 0.1), (0, h + 0.75 * s, -2.6 * s), (q * w * 0.62, h - 0.3, -1.9 * s)], C3(0.40, 0.34, 0.29) * RN.uniform(0.85, 1.15), (q, 1, 0))
        A.flat("pizarra", [(-w * 0.62, h - 0.3), (w * 0.62, h - 0.3), (0, h + 0.75 * s)], C3(0.40, 0.34, 0.29), 0.2)


def tiled_roof(P, th, eave, rh, inset=0.7):
    """The gabled tiled roof of the block P along th, behind its battlements."""
    L = to_local(ccw(P), th)
    us, vs = [p[0] for p in L], [p[1] for p in L]
    u0, u1, v0, v1 = min(us) + inset, max(us) - inset, min(vs) + inset, max(vs) - inset
    vc = (v0 + v1) / 2
    for s, v in ((-1, v0), (1, v1)):
        n = max(1, int((u1 - u0) / 2.0))
        for i in range(n):
            a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
            Q = from_local([(a, v), (b, v), (b, vc), (a, vc)], th)
            up("teja", [(Q[0][0], eave, Q[0][1]), (Q[1][0], eave, Q[1][1]), (Q[2][0], eave + rh, Q[2][1]), (Q[3][0], eave + rh, Q[3][1])], TIL * RN.uniform(0.9, 1.08))
    for u, s in ((u0 + 0.02, -1), (u1 - 0.02, 1)):               # the gable walls behind the battlements
        p, q, m = from_local([(u, v0), (u, v1), (u, vc)], th)
        add("plaster", [(p[0], eave, p[1]), (q[0], eave, q[1]), (m[0], eave + rh, m[1])], YE * 0.95, (s * math.cos(th), 0, s * math.sin(th)))
    return u0, u1, v0, v1, vc


def block(P, th, y0, g, eave, rh, polys, style, rows, niche, gables=(), dorm=2, skip=lambda *a: False):
    """A two-storey wing: walls with their windows, battlements, tiled roof with dormers, stepped gables at the ends."""
    P = ccw(P)
    td = np.array([math.cos(th), math.sin(th)])
    u0, u1, v0, v1, vc = tiled_roof(P, th, eave + 0.25, rh)
    deck("lead", P, eave + 0.05, SLT)
    for a, b, L in edges(P):
        if L < 0.8 or not free(a, b, L, 0, polys, 5, 0.6):
            continue
        t = (np.array(b) - a) / L
        with A.side(a, b):
            wall(L, y0, eave)
            cordon(L, g + 4.35)
            eaves = abs(float(np.dot(t, td))) > 0.7
            if eaves or not gables:
                merlons(L, eave, niche)
            else:                                               # the stepped gable
                n = 5
                for k in range(n):
                    h0, h1, r = eave + (rh + 0.9) * k / n, eave + (rh + 0.9) * (k + 1) / n, L / 2 * (1 - k / n)
                    bx("plaster", -r, r, h0, h1, -0.5, 0.02, YE, "xXzZ")
                    for q in (-1, 1):
                        a_, b_ = sorted((q * r, q * L / 2 * (1 - (k + 1) / n)))
                        bx("teja", a_ - 0.08, b_ + 0.08, h1, h1 + 0.16, -0.6, 0.12, CP, "xXzZYy")
                for u, y in ((-1.4, eave + 0.7), (1.4, eave + 0.7), (0, eave + 2.9)):
                    win(u, y, 0.75, 1.3, "small")
                A.prism("plaster", 0.2, 0.05, eave + rh + 0.9, eave + rh + 2.4, STN, 6, 0, -0.25)
            for u in place(L, 3.0, 1.5):
                if not free(a, b, L, u, polys, 3) or skip(a, b, u, L):
                    continue
                for y, w, h in rows:
                    win(u, g + y, w, h, style, rise=0.18 if style == "arc" else 0.0)
    for s, v in ((-1, v0), (1, v1)):
        for row, fr in ((0, 0.27), (1, 0.62)):
            n = max(1, int((u1 - u0) / (4.2 if row == 0 else 5.5)))
            for i in range(n if row < dorm else 0):
                u = u0 + (u1 - u0) * (i + (0.5 if row == 0 else 0.75 if n > 1 else 0.5)) / n
                if u > u1 - 1:
                    continue
                x, z = from_local([(u, v + (vc - v) * fr)], th)[0]
                dormer(x, z, eave + 0.25 + rh * fr, th + s * math.pi / 2, 0.95 if row == 0 else 0.55, 1.7 if row == 0 else 1.0)
    for f in (0.3, 0.72):                                       # chimneys with their own little roof
        x, z = from_local([(u0 + (u1 - u0) * f, vc)], th)[0]
        y = eave + rh + 1.7
        with at(-math.degrees(th), x, z):
            bx("plaster", -0.75, 0.75, eave + rh - 0.8, y, -0.4, 0.4, YE * 0.96)
            for s in (-1, 1):
                add("teja", [(-0.95, y, s * 0.6), (0.95, y, s * 0.6), (0.95, y + 0.4, 0), (-0.95, y + 0.4, 0)], CP * 1.2, (0, 1, s))
                for q in (-0.35, 0.35):
                    rect("glass", q - 0.16, q + 0.16, y - 0.5, y - 0.12, GLA * 0.5, 0.42) if s > 0 else None


def side_buildings():
    fs, fn, kb = ccw(FB_S), ccw(FB_N), ccw(KB)
    tx, tz, tr = FB_TOWER
    pol = [(fs, 9.0), (fn, 9.0), (kb, 7.0), (OCT(tx, tz, tr + 0.4), 16.0)]
    oth = lambda P: [q for q in pol if q[0] is not P]           # noqa: E731
    a_, b_ = np.array((19.3, -35.93)), np.array((24.75, -17.29))
    front = lambda a, b: min(math.dist(a, a_) + math.dist(b, b_), math.dist(a, b_) + math.dist(b, a_)) < 0.5                       # noqa: E731
    block(fs, long_axis(fs), FOUND_OUT, 0.0, 9.0, 4.2, oth(fs), "arc", [(1.4, 1.1, 1.9), (5.5, 1.1, 1.9)], True, dorm=2, skip=lambda a, b, u, L: front(a, b) and (abs(u) < 3.2))
    th = math.atan2(-48.24 + 42.51, 29.54 - 17.46) + math.pi / 2
    block(fn, th, FOUND_OUT, 0.0, 9.0, 4.6, oth(fn), "arc", [(1.4, 1.1, 1.9), (5.5, 1.1, 1.9)], True, dorm=2)
    for a, b, L in edges(fs):                                   # the courtyard front: the painted loggia and the door
        if front(a, b):
            with A.side(a, b):
                u0 = 1.0
                rect("plaster", u0 - 2.7, u0 + 2.7, 4.8, 8.4, YE * 0.8, 0.03)
                bx("plaster", u0 - 2.9, u0 + 2.9, 4.45, 4.75, 0, 1.25, STN * 0.95, "xXZYy"); parapet_([(u0 - 2.85, 0.0), (u0 - 2.85, 1.2), (u0 + 2.85, 1.2), (u0 + 2.85, 0.0)], 4.75, 0.95, STN * 1.05)
                for k, q in enumerate(np.linspace(-2.7, 2.7, 4)):
                    bx("sillares", u0 + q - 0.17, u0 + q + 0.17, 4.75, 7.9, 0.95, 1.29, STN * 0.9, "xXzZ")
                    for d in (0, 1):
                        bx("sillares", u0 + q - 0.17, u0 + q + 0.17, 3.5 + 0.5 * d, 4.45, 0, 0.45 + 0.5 * d, STN * 0.9, "xXZy")
                    if k < 3:                                   # the frescoes: a figure on a pale ground
                        m = u0 + q + 0.9
                        rect("plaster", m - 0.7, m + 0.7, 5.0, 7.6, C3(0.86, 0.80, 0.66), 0.05)
                        if k != 1:
                            limb("plaster", (m, 5.2, 0.1), (m, 6.1, 0.1), 0.14, 0.18, C3(0.25, 0.42, 0.70), 5); limb("plaster", (m, 6.1, 0.1), (m, 6.8, 0.1), 0.2, 0.16, C3(0.75, 0.45, 0.25), 5); A.ball("plaster", m, 7.0, 0.1, 0.14, C3(0.8, 0.62, 0.5), 5)
                        else:
                            win(m, 5.0, 1.0, 1.7, "arc")
                add("pizarra", [(u0 - 3.1, 8.0, 1.6), (u0 + 3.1, 8.0, 1.6), (u0 + 3.1, 8.75, 0.02), (u0 - 3.1, 8.75, 0.02)], SLT * 0.9, (0, 1, 0.4)); bx("plaster", u0 - 2.95, u0 + 2.95, 7.7, 8.02, 0.9, 1.35, YE, "xXzZy")
                for u in (u0 - 1.8, u0, u0 + 1.8):
                    win(u, 1.4, 1.0, 1.9, "arc", rise=0.18)
                v = -4.6                                        # the entrance: steps and a shingled canopy
                win(v, 0.9, 1.9, 2.4, "arc", rise=0.2)
                for k in range(4):
                    bx("losas", v - 2.0 + 0.3 * k, v + 2.0 - 0.3 * k, 0.0, 0.2 * (k + 1), 0, 2.0 - 0.35 * k, STN * 0.95, "xXZY")
                add("pizarra", [(v - 1.9, 3.7, 2.0), (v + 1.9, 3.7, 2.0), (v + 1.7, 4.6, 0.02), (v - 1.7, 4.6, 0.02)], C3(0.40, 0.34, 0.29), (0, 1, 0.5))
                for s in (-1, 1):
                    limb("madera", (v + s * 1.6, 3.75, 1.85), (v + s * 1.6, 2.7, 0.05), 0.08, 0.08, WOOD_, 4)
    block(kb, long_axis(kb), FOUND_OUT, KB_Y, KB_Y + 9.6, 5.2, oth(kb), "step", [(0.9, 1.2, 1.9), (5.4, 1.5, 2.2)], True, gables=(1,), dorm=2)
    # the corner turrets of its far gable
    for p in ((53.4, -55.0), (58.3, -45.4)):
        turret(p[0], p[1], KB_Y + 8.6, KB_Y + 12.0, 0.95, 3.4)
    tower(tx, tz, tr, FOUND_OUT, 4.4, 15.6, 0.2, [(5.6, 0.7, 1.7, "castle"), (9.6, 0.7, 1.7, "castle"), (12.6, 0.5, 0.9, "small")], polys=[q for q in pol if q[0] is fs], awn=False)
    sx, sz, sr = ST_TOWER
    tower(sx, sz, max(sr, 2.0), FOUND_OUT, 4.4, 14.4, 0.2, [(9.8, 0.55, 1.3, "castle"), (12.0, 0.45, 0.7, "small")], polys=[q for q in pol if q[0] is not fs], awn=False)


# ── Curtain walls, gates, paving ─────────────────────────────────────────────
def curtain(a, b, y0, y1, th=0.7, ya=None):
    """A crenellated wall from a to b seen from both sides."""
    L = math.dist(a, b)
    if L < 0.05:
        return
    ya = y1 if ya is None else ya
    c = rend(0.02)
    for (p, q, h0, h1), s in (((a, b, ya, y1), 1), ((b, a, y1, ya), -1)):
        with A.side(p, q):
            add("plaster", [(-L / 2 - 0.05, y0, th / 2), (L / 2 + 0.05, y0, th / 2), (L / 2 + 0.05, h1, th / 2), (-L / 2 - 0.05, h0, th / 2)], c * (1.0 if s > 0 else 0.97), (0, 0, 1))
    n = max(1, int(round(L / 1.75)))
    with A.side(a, b):
        up("plaster", [(-L / 2, ya, th / 2), (L / 2, y1, th / 2), (L / 2, y1, -th / 2), (-L / 2, ya, -th / 2)], c)
        for i in range(n):
            u = (i + 0.5) * L / n - L / 2
            y, w = ya + (y1 - ya) * (i + 0.5) / n, min(1.0, L / n * 0.6)
            bx("plaster", u - w / 2, u + w / 2, y - 0.3, y + 0.62, -th / 2, th / 2, c, "xXzZ")
            for s in (1, -1):
                add("teja", [(u - w / 2 - 0.1, y + 0.6, s * (th / 2 + 0.13)), (u + w / 2 + 0.1, y + 0.6, s * (th / 2 + 0.13)), (u + w / 2 + 0.1, y + 0.9, 0), (u - w / 2 - 0.1, y + 0.9, 0)], CP * RN.uniform(0.9, 1.45), (0, 1, s))


def gate_wall(a, b, y0, h, w, ap, th):
    """A crenellated gate block with a real passage through it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = max(math.dist(a, b), w + 2.6)
    t = (b - a) / math.dist(a, b); m = (a + b) / 2
    p, q = m - t * L / 2, m + t * L / 2
    o = op(0, w, y0, y0 + ap, w * 0.42)
    for u, v in ((p, q), (q, p)):
        with A.side(tuple(u), tuple(v)):
            A.wall("plaster", -L / 2, L / 2, y0, y0 + h, YE, th / 2, [o]); rect("plaster", -L / 2, L / 2, y0 - 6, y0, YE * 0.85, th / 2)
            band("sillares", o, 0.35, STN, th / 2 + 0.1)
            with at(0, 0, th / 2):
                arms(0, y0 + ap + 0.5, 0.8); merlons(L, y0 + h, w=0.12, th=th / 2)
    with A.side(tuple(p), tuple(q)):
        A.recess("plaster", o, th, YE * 0.8, YE * 0.8, th / 2, pane=False)
        for s in (-1, 1):
            rect_side(s * L / 2, y0 - 6, y0 + h + 0.4, th)


def rect_side(u, y0, y1, th):
    add("plaster", [(u, y0, -th / 2), (u, y0, th / 2), (u, y1, th / 2), (u, y1, -th / 2)], YE * 0.95, (1 if u > 0 else -1, 0, 0))


def patch(P, y, c, mat="losas", holes=()):
    deck(mat, ccw(P), y, c, [ccw(h) for h in holes])


def grounds():
    GV = C3(0.74, 0.70, 0.62)
    A.mesh("plaster", walls(PLATEAU, -7.0, 0.0, YE * 0.86))
    patch(PLATEAU, 0.0, GV)
    court = [(-12.48, -29.37), (-10.74, -28.19), (17.46, -42.51), (19.3, -35.93), (24.75, -17.29), (16.0, -13.5), (6.0, -11.3), (-2.6, -9.6), (-6.1, -7.8), (-8.84, -9.1), (-13.06, -11.5), (-17.19, -13.65), (-14.0, -20.72), (-17.48, -23.41)]
    patch(court, 0.05, C3(0.55, 0.53, 0.50), "empedrado")
    for P in ([(14.0, -9.0), (30.6, -15.5), (30.9, 3.6), (18.0, 9.6), (11.0, 7.0), (12.2, -5.2)], [(-8.0, 14.6), (9.5, 14.8), (14.0, 11.0), (-3.0, 21.0)], [(-21.0, 25.0), (-6.0, 25.5), (-4.6, 36.0), (-6.5, 41.0), (-14.0, 44.6), (-24.0, 41.0), (-27.0, 37.0)]):
        patch(P, 0.07, C3(0.40, 0.52, 0.27), "cesped")
    patch(ngon(24.29, 1.02, 4.7, 24), 0.11, GV); patch(ngon(-15.9, 34.45, 5.6, 24), 0.11, GV)
    for P, f, y0 in ((LANE, lane_y, -9.0), (road_poly(), road_y, -12.0)):
        m = prism_var(P, y0, f, tuple(C3(0.52, 0.50, 0.46)), tuple(C3(0.52, 0.50, 0.46)))
        A.mesh("empedrado", m)
    for a, b in zip(W[:-1], W[1:]):
        curtain(a, b, -7.0, 1.15, 0.7)
    for i in (1549457254, 1549446569, 1549446570):
        P = R(i)
        for a, b in zip(P[:-1], P[1:]):
            curtain(a, b, -9.0, lane_y(*b) + 1.2, 0.6, lane_y(*a) + 1.2)
    for i in (1549449995, 1549457255):
        P = R(i)
        for a, b in zip(P[:-1], P[1:]):
            if i == 1549449995 and math.dist(a, (-10.74, -28.19)) + math.dist(b, (-7.47, -25.58)) < 0.3:
                continue
            curtain(a, b, -8.0, 1.3, 0.6)
    # the tall arch from the south-west tower to the outer wall
    gate_wall((-12.9, 9.6), (-20.8, 8.3), 0.0, 6.8, 3.6, 5.4, 1.0)
    gate_wall((-10.74, -28.19), (-5.76, -22.56), 0.0, 5.6, 2.8, 3.6, 0.9)
    gate_wall((-28.2, 19.2), (-32.0, 17.4), -3.0, 7.0, 3.2, 4.0, 1.7)


def ring_pool(x, z, r, y, h, c):
    n = 24
    P, Q = ngon(x, z, r, n), ngon(x, z, r - 0.32, n)
    A.mould("sillares", P, [(0.1, y - 0.2), (0.1, y + 0.12), (0, y + 0.14), (0, y + h - 0.1), (0.08, y + h)], c)
    A.loop("sillares", grow(P, 0.08), y + h, grow(Q, 0.0), y + h, c * 1.05, "up"); A.loop("sillares", Q, y, Q, y + h, c * 0.9, "in")
    deck("water", Q, y + h - 0.14, C3(0.22, 0.34, 0.33))


def lion(x, z, y, ang, c):
    with at(ang, x, z, y):
        L = lambda a, b, r0, r1, n=6: limb("piedra", a, b, r0, r1, c, n)                   # noqa: E731
        L((0, 0.62, -0.75), (0, 0.72, 0.05), 0.22, 0.26); L((0, 0.72, 0.0), (0, 0.82, 0.5), 0.29, 0.3); L((0, 0.85, 0.42), (0, 1.12, 0.72), 0.34, 0.27, 8); L((0, 1.12, 0.72), (0, 1.06, 1.02), 0.17, 0.1)
        for s in (-1, 1):
            L((s * 0.17, 0.7, 0.45), (s * 0.18, 0.0, 0.55), 0.12, 0.08); L((s * 0.17, 0.62, -0.7), (s * 0.18, 0.3, -0.62), 0.14, 0.08); L((s * 0.18, 0.3, -0.62), (s * 0.18, 0.0, -0.8), 0.08, 0.08)
        L((0, 0.7, -0.85), (0.1, 0.25, -1.1), 0.05, 0.04, 4)


def fountains():
    HG = C3(0.22, 0.36, 0.17)
    for i, h in ((858244299, 0.75), (858244296, 0.6), (858244298, 0.5)):
        cx, cz, r = circle_fit(R(i))
        P, Q = ngon(cx, cz, r + 0.25, 24), ngon(cx, cz, r - 0.3, 24)
        A.loop("jardin", P, 0.05, P, 0.05 + h, HG, "out"); A.loop("jardin", P, 0.05 + h, Q, 0.05 + h, HG * 1.25, "up"); A.loop("jardin", Q, 0.05, Q, 0.05 + h, HG * 0.8, "in")
    sx, sz = 24.29, 1.02
    ring_pool(sx, sz, 1.6, 0.1, 0.45, STN)
    BR = C3(0.20, 0.24, 0.20)
    A.prism("piedra", 0.55, 0.3, 0.2, 0.9, STN * 0.8, 7, sx, sz)
    limb("bronce", (sx, 1.2, sz - 0.5), (sx, 1.25, sz + 0.3), 0.2, 0.3, BR, 7)
    for a, b, r0, r1 in (((0, 1.3, 0.4), (0, 1.75, 0.65), 0.15, 0.08), ((0, 1.75, 0.65), (0, 2.2, 0.5), 0.08, 0.07), ((0, 2.2, 0.5), (0, 2.25, 0.8), 0.09, 0.04)):
        limb("bronce", (sx + a[0], a[1], sz + a[2]), (sx + b[0], b[1], sz + b[2]), r0, r1, BR, 6)
    for s in (-1, 1):
        for f in (-1, 1):
            add("bronce", [(sx + s * 0.2, 1.25, sz + 0.2), (sx + s * 0.75, 1.95, sz - 0.1), (sx + s * 0.6, 1.6, sz - 0.65), (sx + s * 0.15, 1.2, sz - 0.4)], BR, (f, 0.3, 0))
    lx, lz, lr = circle_fit(R(858244300))
    c = C3(0.76, 0.76, 0.71)
    ring_pool(lx, lz, lr, 0.1, 0.5, STN)
    bx("sillares", lx - 1.3, lx + 1.3, 0.1, 1.15, lz - 1.3, lz + 1.3, c)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        lion(lx + 0.75 * math.cos(a), lz + 0.75 * math.sin(a), 1.15, 90 - math.degrees(a), c)
    with at(0, lx, lz):
        A.lat("piedra", [(0.3, 1.15), (0.24, 1.9), (0.45, 2.3), (1.55, 2.65), (1.9, 2.95), (1.95, 3.1), (1.75, 3.1)], c, 24)
    deck("water", ngon(lx, lz, 1.76, 20), 3.02, C3(0.24, 0.36, 0.35))
    limb("water", (lx, 3.0, lz), (lx, 5.2, lz), 0.05, 0.02, C3(0.85, 0.9, 0.92), 5)
    # the Marienbrunnen by the courtyard wall
    th = math.atan2(-42.51 + 28.19, 17.46 + 10.74)
    ang = math.degrees(math.atan2(-math.sin(th), math.cos(th)))
    with at(ang, 6.77, -34.65):
        g = C3(0.72, 0.67, 0.58)
        bx("sillares", -1.4, 1.4, 0, 3.7, -1.3, -0.5, g, "xXzZ")
        A.flat("sillares", [(-1.4, 3.7), (1.4, 3.7), (0, 5.2)], g, -0.5); add("sillares", [(-1.4, 3.7, -1.3), (1.4, 3.7, -1.3), (0, 5.2, -1.3)], g, (0, 0, -1))
        for s in (-1, 1):
            add("teja", [(s * 1.6, 3.5, -0.3), (0, 5.4, -0.3), (0, 5.4, -1.5), (s * 1.6, 3.5, -1.5)], TIL, (s, 1, 0))
        o = op(0, 1.7, 1.2, 3.7, 1.0)
        A.flat("plaster", A.shape(o, 0.0), C3(0.33, 0.42, 0.62), -0.47); band("sillares", o, 0.18, g * 1.08, -0.42)
        A.person("piedra", 0, 1.4, -0.35, 1.75, C3(0.85, 0.80, 0.70))
        Q = [(1.1 * math.cos(a), 0.7 + 1.1 * math.sin(a)) for a in np.arange(8) * math.pi / 4 + math.pi / 8]
        A.mould("sillares", Q, [(0.1, 0.0), (0, 0.15), (0, 0.8), (0.1, 0.9)], STN); deck("water", Q, 0.86, C3(0.22, 0.34, 0.33))
    gx, gz = -10.36, 17.86
    ring_pool(gx, gz, 1.2, 0.08, 0.45, STN)
    A.prism("piedra", 0.2, 0.16, 0.1, 1.7, STN, 8, gx, gz); A.person("bronce", gx, 1.7, gz, 0.95, BR, robe=False)


def trees_():
    LF, SP = C3(0.27, 0.40, 0.18), C3(0.14, 0.25, 0.15)
    for i, ((x, z), k) in enumerate(OSM_TREES):
        if k in "bB":
            A.leafy(x, z, 0.0, 12.0 if k == "b" else 14.0, 3.4 if k == "b" else 4.4, LF * RN.uniform(0.9, 1.1), 300 + i, 14)
        elif k == "n":
            A.fir(x, z, 0.0, 9.0, 2.4, SP, 300 + i, tiers=9, n=7)
        else:
            A.clump(x, 0.9, z, 1.3, C3(0.20, 0.32, 0.17), 300 + i, 6)
    rr = np.random.default_rng(77)
    pts, n = [], 0
    while len(pts) < 78 and n < 9000:
        n += 1
        x, z = rr.uniform(-75, 95), rr.uniform(-95, 85)
        d = core_dist(np.array([x]), np.array([z]))[0]
        if 7.0 < d < SKIRT - 2 and all(math.dist((x, z), p) > 6.0 for p in pts):
            pts.append((x, z))
    for i, (x, z) in enumerate(pts):
        y = float(skirt_h(np.array([x]), np.array([z]))[0])
        if rr.random() < 0.35:
            A.fir(x, z, y, rr.uniform(12, 18), rr.uniform(2.3, 3.2), SP * rr.uniform(0.85, 1.2), 700 + i, tiers=9, n=6)
        else:
            A.leafy(x, z, y, rr.uniform(8, 13), rr.uniform(3.0, 4.6), LF * rr.uniform(0.8, 1.15), 700 + i, 11)
    n = k = 0
    while k < 330 and n < 9000:                                 # the undergrowth right up to the walls
        n += 1
        x, z = rr.uniform(-72, 92), rr.uniform(-92, 82)
        d = core_dist(np.array([x]), np.array([z]))[0]
        if 1.6 < d < SKIRT - 4:
            s = rr.uniform(0.9, 2.0)
            A.clump(x, float(skirt_h(np.array([x]), np.array([z]))[0]) + 0.4 * s, z, s, C3(0.31, 0.41, 0.20) * rr.uniform(0.75, 1.15), 2000 + k, 5); k += 1


def main():
    A.mesh("roca", hill())
    main_building()
    gatehouse()
    side_buildings()
    grounds()
    fountains()
    trees_()
    q = np.random.default_rng(5)
    cl = [C3(0.25, 0.30, 0.42), C3(0.62, 0.28, 0.24), C3(0.82, 0.80, 0.75), C3(0.3, 0.3, 0.32), C3(0.40, 0.50, 0.42)]
    for x, z in ((4, -22), (5, -21.3), (12, -28), (-3, -18), (-2.2, -18.4), (16, -22), (0, -26), (9, -25), (20, -6), (-14, 28), (-12.5, 27.6), (2, 17), (-20, 31), (15.5, 3), (22, -30), (21, -28.8)):
        h = q.uniform(0.92, 1.06)
        with at(0, x, z, 0.08):
            limb("tela", (0, 0, 0), (0, 0.85 * h, 0), 0.12, 0.15, cl[int(q.integers(5))] * 0.7, 5); limb("tela", (0, 0.85 * h, 0), (0, 1.45 * h, 0), 0.18, 0.17, cl[int(q.integers(5))], 5)
            A.ball("tela", 0, 1.62 * h, 0, 0.12, C3(0.72, 0.56, 0.46), 5)
    save(QID, [[round(x, 1), round(z, 1)] for x, z in footprint()], vary=0.09, freq=0.09, plain=("glass", "tela", "water"), join={"glass": "hierro", "tela": "hierro", "bronce": "hierro", "piedra": "sillares"})


if __name__ == "__main__":
    main()
