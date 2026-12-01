"""
Catedral del Salvador de Ávila (Q1402296), Ávila — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the chevet by master Fruchel (Giral Fruchel, documented 1172–1192), the nave, towers, cloister and
flying buttresses of the 13th–14th centuries, the Puerta de los Apóstoles moved from the west front to the north
side by Juan Guas (died 1496) in the 15th century, the west portal remade in the 18th century; no single author.
Public domain.

What is modelled: the fortress-cathedral up to the city wall — the cimorro (the apse built as a great
semicircular tower of the wall: the lower body with its machicolation on corbels and battlements, the upper drum
set back with its own battlements), the high choir and apse rising behind it with the flying buttresses on their
piers, the transept, the nave with its brick upper body, clerestory windows and two rows of flying buttresses
over the aisles, the low aisles and side chapels, the north tower (corner buttresses with balls, paired arched
openings, bell storey, diamond frieze, battlements and corner pinnacles), the unfinished south tower, the west
front with its portal, frieze of niches and great pointed window under a crenellated screen, the Puerta de los
Apóstoles in its recess on the north side, the octagonal chapel on the north-east, the sacristy block, and the
cloister (four galleries round an open garth with its floor, the granite cresting). Grey granite of Ávila
(«piedra berroqueña»); the red-and-white «piedra sangrante» of the chevet is inside and not shown.

Measurements (see meta.json for the sources):
- OpenStreetMap way 50694497 (outline of the cathedral, 49 building:parts with heights) and way 242626759 (the
  cloister, 8 m). The nave runs at 90.6° (its OSM parts and the cloister agree), so the west front faces 270.6°.
  Heights from the OSM parts: nave 30 m to the ridge, transept 30 m, north tower 41 m to the battlements, west
  screen 31 m, south tower 29 m, aisles and chapels 13–15 m, choir and apse 27 m, sacristy 13–15 m, octagonal
  chapel 19–25 m; flying buttresses and their piers as mapped (three on each side of the nave at 6.9, 17.0 and
  27.4 m from the crossing, four on each side of the choir, four round the apse).
- The cimorro: its plan is the OSM outline (the same one the model of the walls, Q3050235, uses). Levels from
  photos (machicolation ≈ 11.4 m, lower battlements ≈ 15 m, upper drum ≈ 20 m above the ground outside it,
  ±15 %) and the IGN MDT05 ground: 1128.5 m outside the cimorro, 1131 m on the Plaza de la Catedral (y = 0).
- Photos (Wikimedia Commons) for the west front, the tower and the cimorro.

Axes (docs/MODEL_SPEC.md): +Y up, the west front faces +Z (heading 270.6°), +X to the south (cloister side);
origin on the ground at the centroid of the OSM outline of the cathedral; y = 0 is the Plaza de la Catedral.

    python model_sources/Q1402296_catedral_de_avila.py   -> models/Q1402296/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, triangulate, ring_area, cap, walls, offset, fbm, write_glb  # noqa: E402

QID = "Q1402296"
OUT = ROOT / "models" / QID / "model.glb"
rng = np.random.default_rng(1172)

GRANITE = (0.70, 0.675, 0.625)          # grey granite of Ávila
GRANITE_L = (0.76, 0.735, 0.68)
GRANITE_D = (0.58, 0.56, 0.52)
CREAM = (0.86, 0.82, 0.72)              # the limestone of the west portal and the Apóstoles portal
BRICK = (0.66, 0.45, 0.35)
TILE = (0.67, 0.40, 0.29)               # roof tiles
LEAD = (0.52, 0.53, 0.54)
GLASS = (0.12, 0.12, 0.14)
DARK = (0.07, 0.065, 0.06)
GRASS = (0.38, 0.50, 0.27)
GRAVEL = (0.74, 0.70, 0.62)
LEAF = (0.22, 0.34, 0.17)
TRUNK = (0.36, 0.30, 0.24)
IRON = (0.12, 0.12, 0.12)

FOUND = -6.0
G_OUT = -2.5                            # the ground outside the cimorro (MDT05 1128.5 m) in model y

# ── Plans: OpenStreetMap ways 50694497 and 242626759 in model metres (© OpenStreetMap contributors, ODbL) ─────
OUTLINE = [(20.8, -25.1), (20.8, -13.6), (34.8, -13.5), (34.8, 6.4), (21.6, 6.3), (21.6, 15.6), (16.1, 15.6),
           (16.0, 50.5), (13.7, 50.5), (13.7, 48.9), (7.2, 48.9), (7.2, 50.6), (4.9, 50.6), (4.9, 47.4), (0.7, 47.3),
           (-3.4, 47.2), (-3.4, 49.2), (-5.7, 49.3), (-5.6, 47.0), (-12.1, 46.8), (-12.1, 48.7), (-14.2, 48.7),
           (-14.2, 46.7), (-22.1, 46.6), (-22.2, 16.7), (-21.1, 16.7), (-21.1, 15.2), (-20.2, 15.2), (-16.6, 15.2),
           (-16.5, 6.8), (-20.3, 6.8), (-22.1, 6.7), (-22.2, -1.5), (-24.6, -1.5), (-24.6, -3.6), (-22.8, -3.6),
           (-22.7, -11.4), (-24.6, -11.5), (-24.6, -12.5), (-32.5, -12.6), (-32.7, -28.9), (-17.9, -29.0),
           (-17.8, -32.2), (-17.0, -35.5), (-15.4, -38.5), (-13.3, -41.2), (-10.6, -43.8), (-7.0, -46.0),
           (-4.4, -47.0), (-1.9, -47.6), (1.0, -48.0), (3.8, -47.9), (6.7, -47.5), (9.0, -46.7), (11.2, -45.6),
           (13.1, -44.4), (14.6, -42.9), (16.0, -41.4), (17.4, -39.6), (18.5, -37.6), (19.6, -35.1), (20.7, -30.0)]
APSE_ARC = OUTLINE[41:] + [OUTLINE[0]]                      # the cimorro, north end -> south end
CLOISTER_OUT = [(16.0, 49.4), (16.1, 6.4), (57.2, 6.6), (57.1, 20.2), (57.0, 46.7), (26.7, 46.3), (26.7, 50.4),
                (18.0, 50.3), (18.0, 49.4)]
GARTH = [(21.7, 11.6), (52.1, 11.7), (52.0, 40.8), (21.7, 40.4)]
OCTAGON = [(-30.83, -18.2), (-30.88, -23.44), (-27.02, -27.14), (-22.14, -27.07), (-18.54, -23.48), (-18.48, -18.3),
           (-21.97, -14.46), (-26.91, -14.55)]
DRUM_PIERS = [((5.33, -42.0), (5.0, -34.4)), ((12.4, -36.1), (5.6, -31.0)), ((-10.2, -36.8), (-3.9, -31.6)),
              ((-3.05, -41.9), (-1.5, -34.2))]

NX0, NX1 = -5.5, 6.6                    # the nave and choir (central vessel)
NXC = (NX0 + NX1) / 2
APSE_C, APSE_R = (NXC, -28.0), (NX1 - NX0) / 2


# ── Helpers ──────────────────────────────────────────────────────────────────
def tint(c, k=0.025):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def ccw(P):
    P = [tuple(p) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def prism(P, y0, y1, c, top_c=None):
    return merge([walls(P, y0, y1, c), cap(P, y1, c if top_c is None else top_c)])


def sphere(r, c, seg=8, rings=5):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def oriented_box(cx, cz, ang, w, d, y0, y1, c):
    """A box w (along the direction ang, radians in x/z) × d, standing from y0 to y1."""
    return box(w, y1 - y0, d, c).R(0, -ang, 0).T(cx, y0, cz)


def fix_up(m, centre):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    flip = np.einsum("ij,ij->i", n, (a + b + c) / 3 - np.array(centre)) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def gable(x0, x1, z0, z1, E, R, c, along="z", over=0.4):
    """A gabled roof (ridge along z or x) with its two gable walls."""
    if along == "z":
        xm = (x0 + x1) / 2
        V = [(x0 - over, E, z0), (xm, R, z0), (xm, R, z1), (x0 - over, E, z1),
             (x1 + over, E, z0), (xm, R, z0), (xm, R, z1), (x1 + over, E, z1)]
        g = [(x0, E, z0), (x1, E, z0), (xm, R, z0), (x0, E, z1), (x1, E, z1), (xm, R, z1)]
    else:
        zm = (z0 + z1) / 2
        V = [(x0, E, z0 - over), (x0, R, zm), (x1, R, zm), (x1, E, z0 - over),
             (x0, E, z1 + over), (x0, R, zm), (x1, R, zm), (x1, E, z1 + over)]
        g = [(x0, E, z0), (x0, E, z1), (x0, R, zm), (x1, E, z0), (x1, E, z1), (x1, R, zm)]
    roof = fix_up(Mesh(V, [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)], c),
                  ((x0 + x1) / 2, E - 5, (z0 + z1) / 2))
    ends = Mesh(g, [(0, 1, 2), (3, 5, 4)], tint(GRANITE))
    return [roof, ends]


def hip(x0, x1, z0, z1, E, R, c):
    L, W = x1 - x0, z1 - z0
    if L >= W:
        a, b = (x0 + W / 2, (z0 + z1) / 2), (x1 - W / 2, (z0 + z1) / 2)
    else:
        a, b = ((x0 + x1) / 2, z0 + L / 2), ((x0 + x1) / 2, z1 - L / 2)
    c00, c10, c11, c01 = (x0, E, z0), (x1, E, z0), (x1, E, z1), (x0, E, z1)
    A, Bp = (a[0], R, a[1]), (b[0], R, b[1])
    if L >= W:
        faces = [(c00, c10, Bp, A), (c11, c01, A, Bp), (c01, c00, A), (c10, c11, Bp)]
    else:
        faces = [(c10, c11, Bp, A), (c01, c00, A, Bp), (c00, c10, A), (c11, c01, Bp)]
    V, F = [], []
    for fc in faces:
        o = len(V); V += list(fc)
        F += [(o, o + 1, o + 2)] + ([(o, o + 2, o + 3)] if len(fc) == 4 else [])
    return fix_up(Mesh(V, F, c), ((x0 + x1) / 2, E - 5, (z0 + z1) / 2))


def skillion(x0, x1, z0, z1, ylo, yhi, high_side, c):
    """A lean-to roof over a rectangle, high on the side '+x', '-x', '+z' or '-z', with its side walls."""
    def y(x, z):
        t = {"+x": (x - x0) / (x1 - x0), "-x": (x1 - x) / (x1 - x0),
             "+z": (z - z0) / (z1 - z0), "-z": (z1 - z) / (z1 - z0)}[high_side]
        return ylo + (yhi - ylo) * t
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    V = [(x, y(x, z), z) for x, z in P]
    roof = fix_up(Mesh(V, [(0, 1, 2), (0, 2, 3)], c), ((x0 + x1) / 2, ylo - 5, (z0 + z1) / 2))
    sides = []
    for i in range(4):
        (xa, za), (xb, zb) = P[i], P[(i + 1) % 4]
        sides.append(Mesh([(xa, ylo - 0.01, za), (xb, ylo - 0.01, zb), (xb, y(xb, zb), zb), (xa, y(xa, za), za)],
                          [(0, 2, 1), (0, 3, 2)], tint(GRANITE)))
    return [roof] + [fix_up(s, ((x0 + x1) / 2, ylo, (z0 + z1) / 2)) for s in sides]


def lancet(u, y0, w, h, seg=5):
    """A pointed arch window outline in a wall's (u, y) plane."""
    r = w * 0.85
    ys = y0 + h - math.sqrt(max(r * r - (r - w / 2) ** 2, 0.01))
    pts = [(u - w / 2, y0), (u + w / 2, y0)]
    cxr, cxl = u + w / 2 - r, u - w / 2 + r
    a_top = math.acos((r - w / 2) / r)
    pts += [(cxr + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(0, a_top, seg)]
    pts += [(cxl - r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(a_top, 0, seg)][1:]
    return pts


def round_arch(u, y0, w, h, seg=6):
    ys = y0 + h - w / 2
    return [(u - w / 2, y0), (u + w / 2, y0)] + [(u + w / 2 * math.cos(a), ys + w / 2 * math.sin(a))
                                                  for a in np.linspace(0, math.pi, seg + 1)]


class Face:
    """A wall plane: start a (x, z), along t, outward normal n."""

    def __init__(self, a, t, n):
        self.a, self.t, self.n = np.asarray(a, float), np.asarray(t, float), np.asarray(n, float)

    def P(self, u, y, w):
        p = self.a + self.t * u + self.n * w
        return (p[0], y, p[1])

    def poly(self, pts, c, w=0.06):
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
        return fix_up(Mesh(V, F, c), np.mean(np.array(P), 0))


def face_xz(x0, z0, x1, z1, outward):
    a, b = np.array([x0, z0], float), np.array([x1, z1], float)
    L = float(np.linalg.norm(b - a))
    return Face(a, (b - a) / L, np.asarray(outward, float)), L


def merlons_along(P, y0, h, depth, c, pitch=1.75, w=0.95, closed=False, cap_h=0.35):
    """Merlons with pyramidal caps along a polyline (x, z)."""
    out = []
    P = [np.array(p, float) for p in P]
    n = len(P) if closed else len(P) - 1
    for i in range(n):
        a, b = P[i], P[(i + 1) % len(P)]
        L = float(np.linalg.norm(b - a))
        if L < 0.5:
            continue
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        k = max(1, int(L / pitch))
        for j in range(k):
            p = a + (b - a) * (j + 0.5) / k
            out.append(oriented_box(p[0], p[1], ang, w, depth, y0, y0 + h, c))
            if cap_h:
                out.append(cyl(0.7 * w, 0.0, cap_h, c, 4).R(0, -ang + math.pi / 4, 0).T(p[0], y0 + h, p[1]))
    return out


def band_along(P, y0, y1, w_out, c, closed=False, w_in=0.0):
    """A projecting band (string course, machicolation, parapet) along a polyline, w_out metres outwards
    (to the right of the direction of travel)."""
    P = np.array(P, float)
    if closed:
        P = np.vstack([P, P[:1]])
    out = []
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        L = float(np.linalg.norm(b - a))
        if L < 1e-3:
            continue
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        f = Face(a, t, n)
        out.append(f.slab(-0.02, L + 0.02, y0, y1, -w_in, w_out, c))
    return out


def offset_open(P, d, ctr):
    """Offset an open polyline by d away from (or, d < 0, towards) the point ctr."""
    P = np.array(P, float)
    out = []
    for i in range(len(P)):
        a = P[max(i - 1, 0)]; b = P[min(i + 1, len(P) - 1)]
        t = (b - a) / (np.linalg.norm(b - a) or 1)
        n = np.array([t[1], -t[0]])
        if np.dot(n, P[i] - np.array(ctr)) < 0:
            n = -n
        out.append(P[i] + n * d)
    return out


def vprofile(a, b, prof, depth, c):
    """A slab standing in the vertical plane through a→b: prof = [(s 0..1, y)], depth across."""
    a, b = np.array(a, float), np.array(b, float)
    t = b - a
    n = np.array([t[1], -t[0]]) / (np.linalg.norm(t) or 1) * depth / 2
    pts2 = [(s, y) for s, y in prof]
    tri_pts, tris = triangulate(pts2)
    out = []
    for sgn in (1, -1):
        V = [(a[0] + t[0] * s + n[0] * sgn, y, a[1] + t[1] * s + n[1] * sgn) for s, y in tri_pts]
        out.append(Mesh(V, tris if sgn > 0 else tris[:, ::-1], c))
    V, F = [], []
    m = len(tri_pts)
    ring = [tuple(p) for p in tri_pts]
    for i in range(m):
        s0, y0 = ring[i]; s1, y1 = ring[(i + 1) % m]
        o = len(V)
        V += [(a[0] + t[0] * s0 + n[0], y0, a[1] + t[1] * s0 + n[1]), (a[0] + t[0] * s1 + n[0], y1, a[1] + t[1] * s1 + n[1]),
              (a[0] + t[0] * s1 - n[0], y1, a[1] + t[1] * s1 - n[1]), (a[0] + t[0] * s0 - n[0], y0, a[1] + t[1] * s0 - n[1])]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    out.append(Mesh(V, F, c))
    mm = merge(out)
    ctr = (a[0] + t[0] * 0.5, float(np.mean([p[1] for p in prof])), a[1] + t[1] * 0.5)
    return fix_up(mm, ctr)


def flyer(p_out, p_in, y_out, y_in, c, depth=0.9):
    """A flying buttress: from the top of its pier (p_out, y_out) to the wall (p_in, y_in), arched underneath."""
    prof = []
    N = 8
    for k in range(N + 1):
        s = k / N
        prof.append((s, y_out + (y_in - y_out) * s + 0.9))
    for k in range(N, -1, -1):
        s = k / N
        top = y_out + (y_in - y_out) * s
        prof.append((s, top - 0.2 - 2.6 * (1 - math.sin(math.pi / 2 * s)) * (1 - s) - 1.2 * s * s))
    return vprofile(p_out, p_in, prof, depth, c)


def pier(x, z, w, d, y0, y1, c, pin=1.8):
    return [B(x - w / 2, x + w / 2, y0, y1, z - d / 2, z + d / 2, c),
            cyl(min(w, d) * 0.45, 0.0, pin, c, 4).R(0, math.pi / 4, 0).T(x, y1, z)]


def weather(m, seed=5, amp=0.08):
    k = fbm(m.v, (0.35, 0.12, 0.35), seed, 3) - 0.5
    m.c = np.clip(m.c * (1 + amp * 2 * k[:, None]) * (1 - 0.06 * np.clip(-m.v[:, 1:2] / 4, 0, 1)), 0, 1)
    return m


# ── The cimorro and the chevet ──────────────────────────────────────────────
T1 = G_OUT + 14.5                       # lower terrace of the cimorro (parapet to +15.5)
T2 = G_OUT + 19.5                       # upper drum terrace (parapet to +20.5)
CHEVET = [(-17.9, -13.6), (-17.9, -29.0)] + APSE_ARC + [(20.8, -25.1), (20.8, -13.6)]
DRUM_C = (1.4, -29.5)


def chevet():
    out = []
    arc = np.array(APSE_ARC, float)
    ctr = DRUM_C
    # lower body to the lower terrace, slightly outside the outline so that it covers the cimorro of the walls
    body = ccw(offset(CHEVET, 0.12))
    out.append(prism(body, FOUND, T1, tint(GRANITE), top_c=GRANITE_D))
    # machicolation on corbels at 11.4 m above the ground outside, string course under the parapet
    out += band_along(offset_open(arc, 0.12, ctr), G_OUT + 11.4, G_OUT + 12.6, 0.85, tint(GRANITE, 0.01))
    corb = offset_open(arc, 0.5, ctr)
    for i in range(len(corb) - 1):
        a, b = np.array(corb[i]), np.array(corb[i + 1])
        L = float(np.linalg.norm(b - a)); ang = math.atan2(b[1] - a[1], b[0] - a[0])
        for j in range(max(1, int(L / 1.7))):
            p = a + (b - a) * (j + 0.5) / max(1, int(L / 1.7))
            out.append(oriented_box(p[0], p[1], ang, 0.55, 0.8, G_OUT + 10.3, G_OUT + 11.4, GRANITE_D))
    # half-columns of Fruchel's apse between the windows, up to the corbels
    for k in range(1, len(arc) - 1, 3):
        p = np.array(offset_open(arc, 0.35, ctr)[k])
        out.append(cyl(0.38, 0.38, G_OUT + 10.3 - FOUND, GRANITE_L, 8).T(p[0], FOUND, p[1]))
    # lower parapet with merlons on the arc
    par = offset_open(arc, 0.12 + 0.85 - 0.4, ctr)
    out += band_along(par, T1, T1 + 1.0, 0.4, tint(GRANITE), w_in=0.4)
    out += merlons_along(par, T1 + 0.9, 1.15, 0.8, tint(GRANITE))
    # the upper drum, 3.2 m inside the arc, with its corbelled band and battlements
    up = offset_open(arc, -3.2, ctr)
    drum = ccw([tuple(p) for p in up] + [(16.0, -16.0), (-14.0, -16.0)])
    out.append(prism(drum, T1 - 0.3, T2, tint(GRANITE), top_c=GRANITE_D))
    out += band_along(offset_open(up, 0.0, ctr), T2 - 1.2, T2 - 0.2, 0.55, tint(GRANITE, 0.01))
    par2 = offset_open(up, 0.0, ctr)
    out += band_along(par2, T2, T2 + 1.0, 0.3, tint(GRANITE), w_in=0.45)
    out += merlons_along(par2, T2 + 0.9, 1.15, 0.8, tint(GRANITE))
    # windows of the apse chapels (tall round-headed slits) on the lower body
    for k in range(2, len(arc) - 2, 4):
        a, b = arc[k], arc[k + 1]
        f, L = face_xz(a[0], a[1], b[0], b[1], np.array([b[1] - a[1], -(b[0] - a[0])]) / np.linalg.norm(b - a))
        if np.dot(f.n, a - np.array(ctr)) < 0:
            f.n = -f.n
        out.append(f.poly(round_arch(L / 2, G_OUT + 4.5, 0.9, 3.0), GLASS, 0.2))
    return out


def choir():
    """The high choir and apse inside the drum, with their flying buttresses."""
    out = []
    E, R = 25.0, 28.6
    zc = APSE_C[1]
    semi = [(NXC + APSE_R * math.cos(a), zc - APSE_R * math.sin(a)) for a in np.linspace(0, math.pi, 13)]
    plan = ccw([(NX1, -13.6)] + semi + [(NX0, -13.6)])
    out.append(walls(plan, T1, 22.5, tint(GRANITE)))
    out.append(walls(plan, 22.5, E, tint(BRICK)))
    out.append(cap(plan, E, TILE))
    out += gable(NX0, NX1, zc, -13.6, E, R, tint(TILE), "z")[:1]
    V = [(x, E, z) for x, z in semi] + [(NXC, R, zc)]
    F = [(i, i + 1, len(semi)) for i in range(len(semi) - 1)]
    out.append(fix_up(Mesh(V, F, tint(TILE)), (NXC, E - 5, zc)))
    # clerestory windows
    for k in range(1, 12, 2):
        a = math.pi * k / 12
        p = np.array([NXC + APSE_R * math.cos(a), zc - APSE_R * math.sin(a)])
        n = (p - np.array(APSE_C)) / APSE_R
        f = Face(p, np.array([-n[1], n[0]]), n)
        out.append(f.poly(lancet(0, 17.8, 1.3, 4.0), GLASS, 0.08))
    for x, sgn in ((NX1, 1), (NX0, -1)):
        f, L = face_xz(x, -13.6, x, zc, (sgn, 0))
        for u in (3.6, 10.6):
            out.append(f.poly(lancet(u, 17.5, 2.0, 4.6), GLASS, 0.08))
    # piers on the sides of the choir and round the apse, with their flyers (OSM 26–27 m)
    for z in (-16.9, -20.6, -24.2, -28.0):
        out += pier(15.75, z, 3.0, 0.9, T1, 23.5, tint(GRANITE)) + pier(-12.55, z, 3.0, 0.9, T1, 23.5, tint(GRANITE))
        out.append(flyer((14.3, z), (NX1, z), 21.2, 22.6, tint(GRANITE), 0.8))
        out.append(flyer((-11.1, z), (NX0, z), 21.2, 22.6, tint(GRANITE), 0.8))
    for (po, _) in DRUM_PIERS:
        d = np.array(po) - np.array(APSE_C)
        pi = np.array(APSE_C) + d / np.linalg.norm(d) * APSE_R
        out += pier(po[0], po[1], 1.4, 1.4, T2, 24.0, tint(GRANITE))
        out.append(flyer(po, pi, 21.8, 22.8, tint(GRANITE)))
    # roof of the ambulatory and chapels between the drum and the choir: lean-to tiles
    out.append(cap(ccw([(-14.0, -16.0), (16.0, -16.0)] + [tuple(p) for p in offset_open(np.array(APSE_ARC), -3.6, DRUM_C)][::-1]),
                   T2 + 0.05, tint(TILE)))
    return out


# ── Nave, aisles, transept ──────────────────────────────────────────────────
NAVE_Z0, NAVE_Z1 = -13.6, 35.4
FLYERS_Z = (6.9, 17.0, 27.4)


def nave():
    out = []
    E, R = 27.0, 30.0
    out.append(walls(rect(NX0, NX1, NAVE_Z0, NAVE_Z1), FOUND, 24.0, tint(GRANITE)))
    out.append(walls(rect(NX0, NX1, NAVE_Z0, NAVE_Z1), 24.0, E, tint(BRICK)))
    out += gable(NX0, NX1, NAVE_Z0, NAVE_Z1, E, R, tint(TILE), "z")
    # clerestory: two lancets a bay between the flyers
    for x, sgn in ((NX1, 1), (NX0, -1)):
        f, L = face_xz(x, -1.5, x, NAVE_Z1, (sgn, 0))
        bounds = [-1.5] + list(FLYERS_Z) + [33.2]
        for z0, z1 in zip(bounds[:-1], bounds[1:]):
            for fr in (0.33, 0.67):
                u = (z0 + (z1 - z0) * fr) + 1.5
                out.append(f.poly(lancet(u, 17.0, 1.6, 5.6), GLASS, 0.08))
        out.append(f.slab(-0.1, L + 0.1, 23.8, 24.2, -0.05, 0.25, GRANITE_L))
    # flying buttresses over the aisles, on their piers (OSM: piers 24 m, flyers 24–28 m)
    for z in FLYERS_Z:
        out += pier(13.6, z, 4.8, 2.1, FOUND, 24.0, tint(GRANITE)) + pier(-13.4, z, 4.8, 2.1, FOUND, 24.0, tint(GRANITE))
        for p_out, x_in in (((11.4, z), NX1), ((-11.2, z), NX0)):
            out.append(flyer(p_out, (x_in, z), 21.5, 23.8, tint(GRANITE)))
    return out


def aisles():
    out = []
    # south aisle (x 6.6–16.1), lean-to roof against the nave
    out.append(walls(rect(NX1, 16.1, -1.5, 35.4), FOUND, 12.5, tint(GRANITE)))
    out += skillion(NX1, 16.1, -1.5, 35.4, 12.5, 16.0, "-x", tint(TILE))
    # north aisle and the chapels (x −22.2 to −5.5), with the recess of the Puerta de los Apóstoles
    for z0, z1 in ((-1.5, 6.75), (15.25, 46.6)):
        out.append(walls(rect(-22.2, NX0, z0, z1), FOUND, 12.5, tint(GRANITE)))
        out += skillion(-22.2, NX0, z0, z1, 12.5, 16.0, "+x", tint(TILE))
    out.append(walls(rect(-16.55, NX0, 6.75, 15.25), FOUND, 13.0, tint(GRANITE)))
    out += gable(-16.55, NX0, 6.75, 15.25, 13.0, 15.5, tint(TILE), "x")
    # buttress bumps of the outline on the north and south sides
    for z in (-1.5, 6.9, 17.0, 27.4):
        out.append(B(16.0, 17.6, FOUND, 11.5, z - 0.9, z + 0.9, tint(GRANITE)))
    for z in (17.0, 27.4, 38.0):
        out.append(B(-23.6, -22.1, FOUND, 11.5, z - 0.9, z + 0.9, tint(GRANITE)))
    # parapets on the aisle walls
    out += band_along([(-22.2, -1.5), (-22.2, 46.6)], 12.3, 13.2, 0.35, GRANITE_L, w_in=0.3)
    # chapel windows
    for x, sgn, zs in ((-22.2, -1, (21.0, 30.0, 40.5)), (16.1, 1, (1.5, 11.5, 22.0, 31.5))):
        f, L = face_xz(x, -1.5, x, 46.6, (sgn, 0))
        for z in zs:
            out.append(f.poly(lancet(z + 1.5, 4.5, 1.5, 4.8), GLASS, 0.1))
    return out


def transept():
    out = []
    E, R = 27.0, 30.0
    x0, x1, z0, z1 = -22.7, 24.0, -13.6, -1.5
    out.append(walls(rect(x0, x1, z0, z1), FOUND, 24.0, tint(GRANITE)))
    out.append(walls(rect(x0, x1, z0, z1), 24.0, E, tint(BRICK)))
    out += gable(x0, x1, z0, z1, E, R, tint(TILE), "x")
    # the north and south ends: a great lancet each; buttresses at the corners
    for x, sgn in ((x0, -1), (x1, 1)):
        f, L = face_xz(x, z0, x, z1, (sgn, 0))
        out.append(f.poly(lancet(L / 2, 13.0, 3.6, 9.0), GLASS, 0.08))
        out.append(f.poly([(L / 2 - 2.0, 6.0), (L / 2 + 2.0, 6.0), (L / 2 + 2.0, 11.0), (L / 2 - 2.0, 11.0)], GRANITE_L, 0.06))
    for z in (-12.0, -2.6):
        out.append(B(-24.6, x0, FOUND, 22.0, z - 1.0, z + 1.0, tint(GRANITE)))
    # sacristy block south of the transept (OSM 13–15 m)
    out.append(walls(rect(16.1, 34.8, -6.5, 6.4), FOUND, 13.0, tint(GRANITE)))
    out += gable(16.1, 34.8, -6.5, 6.4, 13.0, 15.0, tint(TILE), "x")
    out.append(walls(rect(20.8, 34.8, -13.5, -6.5), FOUND, 12.0, tint(GRANITE)))
    out += skillion(20.8, 34.8, -13.5, -6.5, 12.0, 13.0, "+z", tint(TILE))
    # the north-east chapel with its octagonal drum and pyramid (OSM 19 / 25 m)
    out.append(walls(rect(-32.7, -16.4, -28.9, -12.6), FOUND, 17.0, tint(GRANITE)))
    out.append(cap(rect(-32.7, -16.4, -28.9, -12.6), 17.0, tint(TILE)))
    out += band_along(ccw(rect(-32.7, -16.4, -28.9, -12.6)), 16.4, 17.3, 0.4, GRANITE_L, closed=True)
    octo = ccw(OCTAGON)
    out.append(walls(octo, 17.0, 23.0, tint(GRANITE)))
    oc = np.mean(np.array(OCTAGON), 0)
    V = [(x, 23.0, z) for x, z in octo] + [(oc[0], 26.5, oc[1])]
    out.append(fix_up(Mesh(V, [(i, (i + 1) % 8, 8) for i in range(8)], tint(LEAD)), (oc[0], 20, oc[1])))
    out.append(sphere(0.35, GRANITE_L).T(oc[0], 26.8, oc[1]))
    for i in range(0, 8, 2):
        a, b = np.array(octo[i]), np.array(octo[(i + 1) % 8])
        f, L = face_xz(a[0], a[1], b[0], b[1], (0, 0))
        nn = np.array([f.t[1], -f.t[0]])
        f.n = nn if np.dot(nn, a - oc) > 0 else -nn
        out.append(f.poly(round_arch(L / 2, 19.0, 1.2, 2.6), GLASS, 0.06))
    return out


# ── West front and towers ────────────────────────────────────────────────────
def north_tower():
    out = []
    x0, x1, z0, z1 = -16.9, -3.4, 33.2, 47.0
    TOP = 38.6
    out.append(prism(rect(x0, x1, z0, z1), FOUND, TOP, tint(GRANITE), top_c=GRANITE_D))
    out.append(B(x0 + 2.5, x1 - 2.5, TOP, 40.0, z0 + 2.5, z1 - 2.5, tint(TILE)))
    # diamond frieze: a darker band, the battlements, the corner turrets with balls and pinnacles
    out.append(B(x0 - 0.15, x1 + 0.15, 34.4, 38.0, z0 - 0.15, z1 + 0.15, tint((0.64, 0.61, 0.56))))
    out += band_along(ccw(rect(x0, x1, z0, z1)), TOP - 0.3, TOP + 0.9, 0.3, GRANITE_L, closed=True, w_in=0.5)
    out += merlons_along(ccw(rect(x0 + 0.2, x1 - 0.2, z0 + 0.2, z1 - 0.2)), TOP + 0.9, 1.4, 0.8, tint(GRANITE), pitch=1.9, closed=True)
    for x, z in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
        out.append(B(x - 1.3, x + 1.3, FOUND, TOP + 1.2, z - 1.3, z + 1.3, tint(GRANITE)))
        out.append(cyl(1.0, 0.0, 4.4, tint(GRANITE_L), 8).T(x, TOP + 1.2, z))
        # the granite balls along the edges of the corner buttresses
        for y in np.arange(2.0, TOP, 2.2):
            for dx, dz in ((1.35, 0), (-1.35, 0), (0, 1.35), (0, -1.35)):
                if (x + dx - (x0 + x1) / 2) * dx > 0 or (z + dz - (z0 + z1) / 2) * dz > 0:
                    out.append(sphere(0.22, GRANITE_L, 6, 4).T(x + dx, y, z + dz))
    # openings: paired round-arched windows (lower stage), bell storey with two openings and gables, clock
    for f, L in (face_xz(x0, z1, x1, z1, (0, 1)), face_xz(x1, z0, x0, z0, (0, -1)),
                 face_xz(x0, z0, x0, z1, (-1, 0)), face_xz(x1, z1, x1, z0, (1, 0))):
        for u in (L / 2 - 2.0, L / 2 + 2.0):
            out.append(f.poly(round_arch(u, 19.0, 1.9, 4.3), DARK, 0.08))
            out.append(f.poly(round_arch(u, 26.8, 1.9, 4.6), DARK, 0.08))
            out.append(f.poly([(u - 1.6, 31.6), (u + 1.6, 31.6), (u, 33.8)], GRANITE_L, 0.1))
        out.append(f.slab(1.3, L - 1.3, 18.4, 18.8, -0.05, 0.3, GRANITE_L))
        out.append(f.slab(1.3, L - 1.3, 26.2, 26.6, -0.05, 0.3, GRANITE_L))
    f, L = face_xz(x0, z1, x1, z1, (0, 1))
    out.append(f.poly([(L / 2 + 0.85 * math.cos(a), 24.0 + 0.85 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)],
                      (0.85, 0.84, 0.80), 0.1))
    return out


def west_front():
    out = []
    zf = 47.3
    x0, x1 = -3.4, 4.9
    out.append(prism(rect(x0, x1, 35.4, zf), FOUND, 29.4, tint(GRANITE), top_c=GRANITE_D))
    out.append(B(x0, x1, 29.4, 30.2, zf - 1.2, zf, tint(BRICK)))
    out += merlons_along([(x0 + 0.3, zf - 0.6), (x1 - 0.3, zf - 0.6)], 30.2, 0.9, 1.0, tint(BRICK), pitch=1.3, cap_h=0.0)
    f, L = face_xz(x0, zf, x1, zf, (0, 1))
    u = L / 2
    # the portal: pointed arch in light stone with archivolts, the door, the frieze of niches, the great window
    out.append(f.slab(u - 3.8, u + 3.8, 0.0, 13.0, -0.05, 0.5, tint(CREAM, 0.01)))
    for k, (w, h) in enumerate(((6.8, 11.6), (5.6, 10.6), (4.4, 9.6))):
        out.append(f.poly(lancet(u, 1.2, w, h), tint(CREAM, 0.03) if k % 2 else tint((0.80, 0.76, 0.66), 0.02), 0.52 + 0.03 * k))
    out.append(f.poly(round_arch(u, 0.0, 2.4, 4.6), (0.28, 0.20, 0.13), 0.62))
    out.append(f.slab(u - 3.9, u + 3.9, 13.0, 17.2, -0.05, 0.35, tint(CREAM, 0.01)))
    for k in range(7):
        out.append(f.poly([(u - 3.3 + k * 1.1, 13.6), (u - 2.7 + k * 1.1, 13.6), (u - 2.7 + k * 1.1, 16.4), (u - 3.3 + k * 1.1, 16.4)],
                          (0.62, 0.58, 0.50), 0.4))
    out.append(f.poly(lancet(u, 17.6, 6.2, 8.0), GRANITE_L, 0.08))
    out.append(f.poly(lancet(u, 18.0, 5.4, 7.2), GLASS, 0.12))
    out.append(f.poly([(u + 2.1 * math.cos(a), 22.7 + 2.1 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 18, endpoint=False)],
                      GRANITE_L, 0.15))
    out.append(f.poly([(u + 1.6 * math.cos(a), 22.7 + 1.6 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 18, endpoint=False)],
                      GLASS, 0.17))
    # small square openings in the brick band under the battlements
    for k in range(6):
        out.append(f.poly([(0.9 + k * 1.3, 28.0), (1.5 + k * 1.3, 28.0), (1.5 + k * 1.3, 28.6), (0.9 + k * 1.3, 28.6)], DARK, 0.05))
    # the buttresses of the front (outline bumps)
    for bx0, bx1, bz in ((-5.7, -3.4, 49.3), (4.9, 7.2, 50.6), (13.7, 16.0, 50.5)):
        out.append(B(bx0, bx1, FOUND, 30.5 if bx0 > -6 else 33.0, 45.0, bz, tint(GRANITE)))
        out.append(B(bx0 - 0.1, bx1 + 0.1, 12.0, 12.5, 45.0, bz + 0.15, GRANITE_L))
    # the lamp-post lions of the plaza are not modelled; the low wall north of the tower carries a balustrade
    out.append(B(-22.1, -16.9, 12.8, 13.7, 46.0, 46.6, GRANITE_L))
    return out


def south_tower():
    out = []
    x0, x1, z0, z1 = 4.9, 16.0, 35.4, 48.9
    out.append(prism(rect(x0, x1, z0, z1), FOUND, 26.6, tint(GRANITE), top_c=GRANITE_D))
    out.append(walls(rect(x0, x1, z0, z1), 26.6, 28.2, tint(BRICK)))
    out.append(hip(x0 - 0.3, x1 + 0.3, z0 - 0.3, z1 + 0.3, 28.2, 29.6, tint(TILE)))
    for x, z in ((x1, z0), (x1, z1)):
        out.append(B(x - 1.1, x + 1.1, FOUND, 27.6, z - 1.1, z + 1.1, tint(GRANITE)))
    for f, L in (face_xz(x0, z1, x1, z1, (0, 1)), face_xz(x1, z1, x1, z0, (1, 0))):
        for u in (L / 2 - 2.0, L / 2 + 2.0):
            out.append(f.poly(round_arch(u, 19.6, 1.9, 4.6), DARK, 0.08))
        out.append(f.slab(1.0, L - 1.0, 19.0, 19.4, -0.05, 0.3, GRANITE_L))
        out += [f.poly([(1.2 + k * 1.4, 27.0), (1.8 + k * 1.4, 27.0), (1.8 + k * 1.4, 27.7), (1.2 + k * 1.4, 27.7)], DARK, 0.05)
                for k in range(int((L - 2.0) / 1.4))]
    return out


def apostles_portal():
    """The Puerta de los Apóstoles in its recess on the north side (face x = −16.55, between z 6.75 and 15.25)."""
    out = []
    f, L = face_xz(-16.55, 15.25, -16.55, 6.75, (-1, 0))
    u = L / 2
    out.append(f.slab(u - 3.4, u + 3.4, 0.0, 11.2, -0.05, 0.6, tint(CREAM, 0.01)))
    for k, (w, h) in enumerate(((6.0, 9.8), (5.0, 9.0), (4.0, 8.2))):
        out.append(f.poly(lancet(u, 1.0, w, h), tint(CREAM, 0.03) if k % 2 else tint((0.80, 0.76, 0.66), 0.02), 0.62 + 0.03 * k))
    out.append(f.poly(lancet(u, 0.0, 2.6, 5.4), (0.28, 0.20, 0.13), 0.72))
    # the apostles on their brackets in the jambs
    for k in range(4):
        for s in (-1, 1):
            p = f.P(u + s * (2.1 + 0.45 * k), 2.2, 0.9 - 0.12 * k)
            out.append(lathe([(0, 0), (0.24, 0), (0.26, 1.2), (0.18, 1.6), (0.12, 1.75), (0, 1.8)], (0.78, 0.74, 0.65), 6).T(p[0], 2.2, p[2]))
    # gable of the porch and the wall above it
    out.append(f.poly([(u - 4.2, 11.2), (u + 4.2, 11.2), (u, 14.0)], tint(GRANITE_L), 0.3))
    return out


# ── The cloister ─────────────────────────────────────────────────────────────
G_CL = -0.7                             # the garth (MDT05 ≈ 1130.3 m)


def cloister():
    out = []
    E = 7.6
    ring = ccw(CLOISTER_OUT)
    out.append(walls(ring, FOUND, E, tint(GRANITE)))
    out.append(walls(GARTH, FOUND, 6.0, tint(GRANITE), hole=True))
    # lean-to roofs of the galleries, falling to the garth
    gx0, gx1, gz0, gz1 = 21.7, 52.05, 11.65, 40.6
    ox0, ox1, oz0, oz1 = 16.1, 57.1, 6.5, 46.5
    roofs = [((ox0, E, oz0), (ox1, E, oz0), (gx1, 6.0, gz0), (gx0, 6.0, gz0)),
             ((ox1, E, oz0), (ox1, E, oz1), (gx1, 6.0, gz1), (gx1, 6.0, gz0)),
             ((ox1, E, oz1), (ox0, E, oz1), (gx0, 6.0, gz1), (gx1, 6.0, gz1)),
             ((ox0, E, oz1), (ox0, E, oz0), (gx0, 6.0, gz0), (gx0, 6.0, gz1))]
    V, F = [], []
    for q in roofs:
        o = len(V); V += list(q); F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    out.append(fix_up(Mesh(V, F, tint(TILE)), ((gx0 + gx1) / 2, 0, (gz0 + gz1) / 2)))
    out.append(cap(ring, E - 0.02, GRANITE_D, holes=[rect(ox0 + 0.6, ox1 - 0.6, oz0 + 0.6, oz1 - 0.6)]))
    # the garth: lawn, gravel paths in a cross, a few trees
    out.append(merge([cap(GARTH, G_CL, GRASS), walls(GARTH, FOUND, G_CL, GRANITE_D, hole=True)]))
    xm, zm = (gx0 + gx1) / 2, (gz0 + gz1) / 2
    out.append(B(gx0, gx1, G_CL, G_CL + 0.04, zm - 1.0, zm + 1.0, GRAVEL))
    out.append(B(xm - 1.0, xm + 1.0, G_CL, G_CL + 0.04, gz0, gz1, GRAVEL))
    out.append(B(gx0, gx1, G_CL, G_CL + 0.03, gz0, gz0 + 1.6, GRAVEL))
    out.append(B(gx0, gx1, G_CL, G_CL + 0.03, gz1 - 1.6, gz1, GRAVEL))
    out.append(B(gx0, gx0 + 1.6, G_CL, G_CL + 0.03, gz0, gz1, GRAVEL))
    out.append(B(gx1 - 1.6, gx1, G_CL, G_CL + 0.03, gz0, gz1, GRAVEL))
    for (x, z, h, r) in ((xm - 7, zm - 6, 9.0, 3.4), (xm + 6, zm + 5, 10.5, 3.8), (xm + 7, zm - 7, 7.5, 3.0),
                         (xm - 6, zm + 7, 8.0, 3.2)):
        out.append(cyl(0.25, 0.18, h * 0.5, TRUNK, 6).T(x, G_CL, z))
        crown = sphere(r, tint(LEAF, 0.06), 9, 6)
        crown.v[:, 1] *= 0.8
        crown.warp(lambda v: v + (fbm(v, 0.5, 3, 2)[:, None] - 0.5) * 0.9)
        out.append(crown.T(x, G_CL + h - r * 0.7, z))
    # the galleries open to the garth: pointed traceried windows between buttresses, the Renaissance cresting
    for f, L in (face_xz(gx0, gz0, gx1, gz0, (0, 1)), face_xz(gx1, gz0, gx1, gz1, (-1, 0)),
                 face_xz(gx1, gz1, gx0, gz1, (0, -1)), face_xz(gx0, gz1, gx0, gz0, (1, 0))):
        n = 6
        s = L / n
        for k in range(n + 1):
            uu = min(max(k * s, 0.5), L - 0.5)
            out.append(f.slab(uu - 0.5, uu + 0.5, G_CL, 5.4, -0.05, 0.9, tint(GRANITE)))
            out.append(cyl(0.3, 0.0, 1.6, GRANITE_L, 4).R(0, math.pi / 4, 0).T(*f.P(uu, 6.0, 0.45)))
        for k in range(n):
            uu = s * (k + 0.5)
            out.append(f.poly(lancet(uu, G_CL + 0.9, s - 1.6, 4.6), DARK, 0.06))
            out.append(f.poly([(uu - 0.12, G_CL + 0.9), (uu + 0.12, G_CL + 0.9), (uu + 0.12, 4.0), (uu - 0.12, 4.0)], GRANITE_L, 0.08))
            out.append(f.poly([(uu + 0.7 * math.cos(a), 4.25 + 0.7 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)],
                              GRANITE_L, 0.08))
        out.append(f.slab(-0.3, L + 0.3, 5.6, 6.0, -0.05, 0.5, GRANITE_L))
        for k in range(int(L / 0.9)):
            uu = 0.45 + k * (L - 0.9) / int(L / 0.9)
            out.append(f.slab(uu - 0.2, uu + 0.2, 6.0, 6.55, 0.0, 0.3, GRANITE_L))
    return out


# ── Assembly ─────────────────────────────────────────────────────────────────
def main():
    groups = [("cimorro", chevet()), ("choir", choir()), ("nave", nave() + aisles()), ("transept", transept()),
              ("west_front", west_front() + north_tower() + south_tower() + apostles_portal()), ("cloister", cloister())]
    groups = [(n, weather(merge(ms), seed=i + 3)) for i, (n, ms) in enumerate(groups)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tris, size = write_glb(str(OUT), groups)
    allv = np.vstack([m.v for _, m in groups])
    print(f"{OUT}: {tris} triangles, {size / 1e6:.2f} MB")
    print("extent x %.1f..%.1f  y %.1f..%.1f  z %.1f..%.1f" % (allv[:, 0].min(), allv[:, 0].max(), allv[:, 1].min(),
                                                             allv[:, 1].max(), allv[:, 2].min(), allv[:, 2].max()))


if __name__ == "__main__":
    main()
