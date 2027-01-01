"""
Christ the Redeemer / Cristo Redentor (Q79961), summit of Corcovado, Rio de Janeiro — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Art Deco statue of Christ designed by the engineer Heitor da Silva Costa (1873–1947) with the
painter Carlos Oswald (1882–1971), sculpted by Paul Landowski (1875–1961), the face by Gheorghe Leonida
(1892–1942), the reinforced-concrete structure computed with Albert Caquot (1881–1976); clad in a mosaic of
pale soapstone tiles. Built 1922–1931, inaugurated 12 October 1931. The chapel of Nossa Senhora Aparecida inside
the pedestal was consecrated in 2006; the escalators, walkways and lifts of the visit were installed in 2003.
The statue is still under copyright in Brazil (Landowski died in 1961): rights "protected".

Measurements (see meta.json for the sources):
- Wikipedia (pt, en): the statue 30 m tall without the pedestal, 38 m with it (pedestal 8 m), arms 28 m from
  fingertip to fingertip; reinforced concrete clad in soapstone; faces east, over Guanabara Bay, with its back
  to the Tijuca Forest; summit of Corcovado ~709–710 m.
- Widely published figures (Santuário Cristo Redentor, press): head 3.75 m, each hand 3.2 m long.
- The pedestal is clad in black granite with thin pale joints, narrows upwards and ends in a pale edge (photographs on Commons,
  «Christ on Corcovado mountain», «Cristo Redentor - Rio de Janeiro, Brasil»); the previous version had it pale.
- OpenStreetMap: way 105667349 (the chapel = the pedestal: an octagon, a 7.87 m square with cut corners whose
  sides face 80.9° / 170.9° / 260.9° / 350.9°, so heading = 80.9°, the statue facing east as all sources say);
  relation 16147269 (the viewpoint: the paved platform around the statue, outer way 141708228, with its long
  terrace in front of the statue along the ridge, 50 m to its rounded end); steps 1021319650/52/53, escalators
  1021319646 and 1021319648, footways 1021319647/49/51, 1027035331, 274557377, 274556230 (the restaurant
  terrace); buildings from the data.rio survey with their base elevations and heights: lift tower 274554624
  (ele 667.8 m, 24.3 m tall; the lift node 9468600313 is inside it), its link building 1021319645 (679.4 m,
  11.5 m), the shop 274554625 (686.2 m, 5.3 m), the restaurant 274554621 (688.2 m, 2.9 m).
- Levels: y = 0 is the platform around the pedestal, taken as ≈701 m (estimate ±3 m: Corcovado peak 710 m in
  OSM, the data.rio building bases 668–688 m, and the escalators at ~30° over their OSM length). The walkway
  behind the platform −2.5 m, the walkway to the lift −12 m (689 m), the restaurant terrace −13 m, the foot of
  the lift tower −33.2 m (667.8 m), its top −8.9 m.
- The statue: outline, hems and some fifty folds traced point by point on two photographs of Wikimedia Commons («Cristo Redentor»
  from the air, front; the back from the foot of the escalators), scaled by the 30 m of height and the 28 m of span. Depths (front to
  back) are estimated from side views (±15 %).

The body is a loft of 188 points per ring carrying the relief of the clothes: pleated tunic, mantle wrapped from the left shoulder
with its slanting hem, sash across the chest, double panel over the left shoulder, hanging end under the right arm; the wide sleeves
cut on the slant and open; hands with the fingers together; the bowed head with its parted hair, long face, moustache and beard.
The summit: terrace on ashlar walls with stone balustrades, stairs, north gallery, two pairs of escalators, the green lift tower with
its glass canopy, the shop and restaurant terraces, and the daily crowd.

Axes (docs/MODEL_SPEC.md): +Y up, the statue faces +Z (heading 80.9°, east), +X is its left (north). Origin at
the centre of the pedestal on the platform.

    python model_sources/Q79961_cristo_redentor.py   -> models/Q79961/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402

import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from meshkit import Mesh, cap, fbm, merge, offset, sstep  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q79961"
SOAP = np.array((0.80, 0.81, 0.77))        # soapstone tiles, pale grey-white with a green hint
ROCK = np.array((0.47, 0.45, 0.42))        # the granite-gneiss of Corcovado
YS = 8.0                                   # top of the pedestal = feet of the statue
PLAT = [(10.0, -5.3), (3.6, -11.2), (1.9, -12.1), (-0.1, -12.5), (-2.1, -12.2), (-4.0, -11.2), (-9.9, -5.4),
        (-10.5, -0.7), (-12.0, -0.9), (-13.0, -1.0), (-13.1, 0.3), (-12.4, 2.2), (-10.5, 5.0), (-6.5, 9.0),
        (-4.4, 10.9), (-2.9, 12.9), (-2.4, 14.3), (-2.2, 15.7), (-2.3, 24.0), (-3.3, 24.4), (-4.1, 25.0),
        (-4.7, 26.4), (-4.8, 33.7), (-4.4, 34.6), (-3.8, 35.4), (-2.2, 36.2), (-2.3, 48.5), (-1.9, 49.5),
        (-1.1, 50.3), (0.0, 50.6), (1.2, 50.3), (2.1, 49.4), (2.4, 48.2), (2.4, 35.4), (4.7, 32.4), (4.9, 26.8),
        (4.6, 26.0), (4.2, 25.3), (3.3, 24.6), (2.2, 24.3), (2.2, 15.1), (4.1, 15.1), (6.1, 13.0), (11.0, 7.8),
        (12.2, 0.9), (12.4, -1.7), (11.1, -1.8), (10.0, -2.0)]
T1_PATH = [(-12.2, -4.2), (-11.4, -5.8), (-7.0, -10.2), (-3.3, -13.6), (-0.6, -14.3), (0.9, -14.2), (4.9, -11.3),
           (7.6, -13.4), (9.3, -16.4)]
Y_T1 = -2.5
N_WALK = [(6.1, 13.0), (8.1, 14.4), (13.1, 8.2)]                       # footway 1021319647
L2_PATH = [(5.8, -33.1), (5.3, -38.6), (5.3, -43.8), (8.1, -44.8), (10.5, -45.6)]   # footway 1021319649
L2B_PATH = [(5.3, -43.8), (1.8, -41.6), (1.2, -33.4), (-3.7, -32.6)]                # footway 1027035331
Y_L2 = -12.0
TOWER_RING = [(11.7, -47.6), (11.7, -55.3), (8.1, -55.4), (8.1, -57.5), (1.5, -57.5), (1.5, -45.5), (8.1, -45.5),
              (8.1, -47.6)]                                                      # way 274554624
LINK_RING = [(4.0, -41.7), (3.9, -45.2), (0.1, -42.6), (0.2, -39.1)]             # way 1021319645
SHOP_RING = [(5.1, -26.4), (3.6, -32.7), (0.9, -32.3), (-0.4, -27.4)]            # way 274554625
REST_RING = [(-9.1, -29.2), (-11.8, -33.2), (-17.7, -29.0), (-14.9, -25.1)]      # way 274554621
REST_TERR = [(-11.5, -43.8), (-13.2, -44.9), (-19.5, -47.3), (-26.1, -48.7), (-28.4, -46.9), (-28.7, -42.2),
             (-27.5, -36.8), (-24.7, -33.6), (-21.1, -26.1), (-18.8, -28.2), (-20.6, -33.6), (-12.6, -37.1),
             (-9.8, -30.6), (-5.4, -33.7), (-7.9, -39.3)]                        # footway loop 274556230
Y_REST = -13.0
def jit(c, s=0.015, rng=np.random.default_rng(1931)):
    return tuple(np.clip(np.asarray(c) * (1 + rng.normal(0, s)), 0, 1))


def _fix(m, centre):
    """Flip triangles whose normals point towards centre."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    bad = np.einsum("ij,ij->i", n, (a + b + c) / 3 - np.asarray(centre, float)) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def sweep(pts, radii, c, seg=12, sy=1.0):
    """A tube of varying radius along a polyline, capped, faces outwards; sy squashes the section vertically."""
    P = np.asarray(pts, float)
    n = len(P)
    T = np.array([P[min(i + 1, n - 1)] - P[max(i - 1, 0)] for i in range(n)])
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    up = np.array([0.0, 1.0, 0.0])
    v = []
    for i in range(n):
        a = np.cross(T[i], up) if abs(T[i][1]) < 0.95 else np.cross(T[i], [1.0, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(a, T[i])
        for k in range(seg):
            th = 2 * math.pi * k / seg
            v.append(P[i] + radii[i] * (math.cos(th) * a + sy * math.sin(th) * b))
    f = []
    for i in range(n - 1):
        for k in range(seg):
            j = (k + 1) % seg
            p, q = i * seg + k, i * seg + j
            f += [(p, q, q + seg), (p, q + seg, p + seg)]
    V = np.array(v)
    for i in (0, n - 1):
        o = len(V); V = np.vstack([V, P[i]])
        for k in range(seg):
            j = (k + 1) % seg
            f.append((o, i * seg + k, i * seg + j))
    m = Mesh(V, f, c)
    a_, b_, c_ = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nrm = np.cross(b_ - a_, c_ - a_)
    cen = (a_ + b_ + c_) / 3
    near = np.array([P[np.argmin(np.linalg.norm(P - q, axis=1))] for q in cen])
    bad = np.einsum("ij,ij->i", nrm, cen - near) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def pbox(p0, p1, w, h, c, down=0.0):
    """A beam from p0 to p1 (the middle of its top edge), w wide (horizontal, across), from h above the line
    down to `down` below it; its ends are vertical (stair flights, escalators, sloping parapets)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    s = np.array([-d[2], 0.0, d[0]]); s /= (np.linalg.norm(s) or 1)
    s *= w / 2
    up = np.array([0.0, 1.0, 0.0])
    P = [p0 - s - up * down, p1 - s - up * down, p1 + s - up * down, p0 + s - up * down,
         p0 - s + up * h, p1 - s + up * h, p1 + s + up * h, p0 + s + up * h]
    quads = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    v, f = [], []
    for q in quads:
        o = len(v); v += [P[k] for k in q]; f += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    m = Mesh(v, f, c)
    return _fix(m, np.mean(P, 0))


def strip(path, w):
    """Outline of a band w wide along a polyline (a walkway)."""
    P = np.asarray(path, float)
    n = len(P)
    L, R = [], []
    for i in range(n):
        a, b = P[max(i - 1, 0)], P[min(i + 1, n - 1)]
        d = b - a; d /= np.linalg.norm(d)
        nn = np.array([-d[1], d[0]])
        if 0 < i < n - 1:                                          # mitre
            d0 = P[i] - P[i - 1]; d0 /= np.linalg.norm(d0)
            n0 = np.array([-d0[1], d0[0]])
            k = 1 / max(float(np.dot(nn, n0)), 0.5)
        else:
            k = 1.0
        L.append(P[i] + nn * w / 2 * k); R.append(P[i] - nn * w / 2 * k)
    return [tuple(p) for p in L] + [tuple(p) for p in R[::-1]]


def path_len(path):
    P = np.asarray(path, float)
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])


def resample(ring, step):
    P = np.asarray(ring, float)
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        k = max(1, int(np.linalg.norm(b - a) / step))
        out += [a + (b - a) * s / k for s in range(k)]
    return np.array(out)


def hull(pts):
    pts = sorted(set(map(tuple, np.round(np.asarray(pts, float), 3))))

    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cr(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def rock(top_ring, y_top, levels):
    """The bare rock of the summit under the platform: rings growing outwards as they go down, roughened."""
    base = resample(top_ring, 2.0)
    n = len(base)
    cen = base.mean(0)
    rings = [np.column_stack([base[:, 0], np.full(n, y_top), base[:, 1]])]
    for y, d in levels:
        R = base - cen
        L = np.linalg.norm(R, axis=1, keepdims=True)
        P = base + R / L * d
        rings.append(np.column_stack([P[:, 0], np.full(n, y), P[:, 1]]))
    V = np.vstack(rings)
    # roughen everything below the top ring
    nz = np.stack([fbm(V, 0.12, 31 + k, 3) - 0.5 for k in range(3)], 1) * 3.0
    w = np.clip((y_top - V[:, 1]) / 6.0, 0, 1)
    nz[:, 1] *= 0.5
    V = V + nz * w[:, None]
    f = []
    for i in range(len(rings) - 1):
        for j in range(n):
            k = (j + 1) % n
            a, b = i * n + j, i * n + k
            f += [(a, a + n, b + n), (a, b + n, b)]
    m = Mesh(V, f, ROCK)
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nrm = np.cross(b - a, c - a)
    d = (a + b + c) / 3 - np.array([cen[0], 0, cen[1]])
    d[:, 1] = 0
    if (np.einsum("ij,ij->i", nrm, d) < 0).mean() > 0.5:
        m.f = m.f[:, ::-1]
    s = fbm(m.v, (0.25, 0.05, 0.25), 5, 3)
    g = fbm(m.v, 0.08, 9, 2)
    col = ROCK * (0.78 + 0.35 * s[:, None])
    moss = sstep(0.6, 0.75, g)[:, None] * 0.55
    m.c = np.clip(col * (1 - moss) + np.array((0.30, 0.37, 0.24)) * moss, 0, 1)
    topcap = cap([tuple(p) for p in base], y_top, (0.40, 0.41, 0.35))
    return merge([m, topcap])


def flight(path, y0, y1, w, c, rail=True):
    """A flight of steps along a polyline from level y0 to y1, with a sloping parapet on each side."""
    P = np.asarray(path, float)
    L = path_len(P)
    tot = L[-1]
    nst = max(2, int(round(abs(y1 - y0) / 0.17)))
    out = []
    for k in range(nst):
        s0, s1 = tot * k / nst, tot * (k + 1) / nst
        p0 = np.array([np.interp(s0, L, P[:, 0]), np.interp(s0, L, P[:, 1])])
        p1 = np.array([np.interp(s1, L, P[:, 0]), np.interp(s1, L, P[:, 1])])
        yk = y0 + (y1 - y0) * (k + 1) / nst if y1 > y0 else y0 + (y1 - y0) * k / nst
        out.append(pbox((p0[0], yk, p0[1]), (p1[0], yk, p1[1]), w, 0.0, jit(c, 0.02), down=0.45))
    if rail:
        ys = y0 + (y1 - y0) * L / tot
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]
            d = (b - a) / np.linalg.norm(b - a)
            nn = np.array([-d[1], d[0]])
            for s in (-1, 1):
                q0, q1 = a + nn * s * (w / 2 + 0.12), b + nn * s * (w / 2 + 0.12)
                out.append(pbox((q0[0], ys[i] + 1.0, q0[1]), (q1[0], ys[i + 1] + 1.0, q1[1]), 0.24, 0.0, WALL,
                                down=1.6))
    return out




STONE, ASH, GRAN, PAVING = "stone", "sillares", "marmol", "losas"
BLACK, BLACK_L = np.array((0.20, 0.17, 0.155)), np.array((0.36, 0.33, 0.31))
WALL = np.array((0.66, 0.645, 0.59))
PAVE = np.array((0.72, 0.70, 0.66))
OPEN = np.array((0.28, 0.27, 0.25))
LIFT = np.array((0.36, 0.46, 0.34))
R = np.random.default_rng(1931)


def put(mat, ms, c=None):
    for m in (ms if isinstance(ms, list) else [ms]):
        if c is not None:
            m.c = np.ones_like(m.c) * np.asarray(c)
        A.mesh(mat, m)


# ── The drapery, traced on photographs: pixels → metres on the front (+Z) and on the back (−Z) of the statue ────────────
def PF(pts):
    """Front photograph («Christ the Redeemer … from the air»)."""
    P = np.asarray(pts, float)
    y = (1060 - P[:, 1]) / 32.8
    return np.stack([(P[:, 0] - np.interp(y, (0, 20), (570, 550))) / 35.1, y], 1)


def PB(pts):
    """Back photograph, from the foot of the escalators: seen from behind, so x runs the other way."""
    P = np.asarray(pts, float)
    y = (1210 - P[:, 1]) / 42.5
    return np.stack([-(P[:, 0] - 766) / np.interp(y, (0, 25), (60, 51)), y], 1)


def dist(x, y, P):
    """Distance from points to a polyline, and the fraction of its length at the nearest point."""
    d, t, L = np.full(x.shape, 1e9), np.zeros(x.shape), np.linalg.norm(np.diff(P, axis=0), axis=1)
    s0 = np.concatenate([[0], np.cumsum(L)])
    for i, (a, b) in enumerate(zip(P[:-1], P[1:])):
        e = b - a
        k = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / (L[i] ** 2), 0, 1)
        q = np.hypot(x - a[0] - k * e[0], y - a[1] - k * e[1])
        m = q < d
        d[m] = q[m]; t[m] = (s0[i] + k[m] * L[i]) / s0[-1]
    return d, t


def inside(x, y, P):
    r = np.zeros(x.shape, bool)
    for a, b in zip(P, np.roll(P, -1, 0)):
        m = (a[1] > y) != (b[1] > y)
        r ^= m & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
    return r


def layer(x, y, P, h, soft=0.1):
    """A sheet of cloth h thick inside the outline P, its edge rolled over `soft` metres."""
    d, _ = dist(x, y, np.vstack([P, P[:1]]))
    s = np.where(inside(x, y, P), d, -d)
    return h * np.clip(s / soft, 0, 1) ** 0.6


def fold(x, y, P, w, h):
    """A fold along a polyline: sharp on one side, soft on the other, dying at its ends."""
    d, t = dist(x, y, P)
    return h * np.exp(-(d / (1.12 * w)) ** 2) * np.clip(np.minimum(t, 1 - t) * 7 + 0.15, 0, 1)


HEM_F = PF([(400, 752), (466, 752), (500, 778), (540, 803), (590, 826), (612, 832), (640, 846), (672, 856), (720, 856)])
HEM_B = PB([(560, 985), (600, 940), (630, 870), (660, 835), (740, 750), (810, 670), (870, 590), (900, 520), (930, 430), (990, 300)])
PANEL_1 = PF([(606, 200), (606, 772), (640, 774), (690, 764), (690, 200)])
PANEL_2 = PF([(611, 760), (611, 830), (640, 812), (652, 800), (664, 778), (667, 850), (700, 858), (700, 750)])
STRIP_F = PF([(415, 400), (415, 606), (450, 622), (452, 642), (478, 655), (487, 645), (486, 520), (481, 425)])
SASH = PF([(318, 252), (360, 238), (430, 232), (470, 262), (510, 320), (545, 348), (606, 336), (606, 388), (575, 412), (540, 426), (485, 428), (425, 412), (385, 380), (350, 320)])
ROBE = PF([(478, 212), (502, 225), (520, 300), (545, 345), (606, 335), (606, 212)])
MANTLE_B = PB([(560, 985), (600, 940), (630, 870), (660, 835), (740, 750), (810, 670), (870, 590), (905, 500), (935, 400), (968, 320), (1004, 178), (960, 150), (860, 110), (790, 150), (720, 210), (640, 290), (612, 325), (560, 345)])
FOLDS_F = [(PF(p), w, h) for p, w, h in (
    # the lower mantle, falling from the left hip to the right foot
    ([(487, 440), (498, 520), (530, 610), (575, 690), (604, 735)], 0.30, 0.30), ([(520, 432), (535, 510), (565, 590), (604, 650)], 0.30, 0.22),
    ([(470, 600), (485, 680), (530, 755), (600, 808)], 0.28, 0.20), ([(545, 440), (570, 500), (604, 560)], 0.26, 0.14),
    # the sash across the chest
    ([(330, 254), (372, 320), (430, 380), (500, 408), (560, 405), (604, 380)], 0.26, 0.26), ([(385, 238), (430, 310), (490, 370), (545, 388), (604, 362)], 0.26, 0.24),
    ([(440, 234), (478, 300), (520, 345), (560, 362)], 0.24, 0.20), ([(425, 410), (485, 428), (540, 424)], 0.2, 0.16),
    # the belt
    ([(558, 436), (580, 450), (604, 458)], 0.10, 0.12), ([(560, 450), (582, 464), (604, 472)], 0.10, 0.12), ([(566, 464), (584, 477), (604, 485)], 0.10, 0.10),
    # the panel over the left shoulder
    ([(622, 215), (622, 480), (620, 768)], 0.17, 0.12), ([(655, 225), (662, 480), (664, 765)], 0.22, 0.14),
    ([(615, 826), (640, 806), (668, 784)], 0.16, 0.16), ([(440, 420), (446, 520), (444, 606)], 0.18, 0.16), ([(470, 430), (474, 540), (472, 648)], 0.16, 0.16),
    # the right sleeve (left in the photograph)
    ([(300, 268), (330, 320), (400, 372)], 0.26, 0.20), ([(240, 285), (275, 335), (345, 392)], 0.26, 0.22), ([(262, 318), (300, 345), (372, 388)], 0.18, 0.15), ([(355, 246), (400, 320), (425, 395)], 0.24, 0.18),
    # the left sleeve
    ([(700, 240), (692, 300), (676, 345)], 0.26, 0.24), ([(760, 262), (728, 320), (680, 375)], 0.28, 0.26), ([(830, 268), (775, 330), (690, 400)], 0.26, 0.22),
    ([(868, 280), (830, 335), (765, 385)], 0.22, 0.16), ([(740, 252), (700, 330), (678, 362)], 0.18, 0.16))]
FOLDS_B = [(PB(p), w, h) for p, w, h in (
    ([(606, 900), (690, 745), (780, 625), (850, 490), (890, 350), (915, 180)], 0.30, 0.28), ([(612, 700), (690, 590), (760, 440), (800, 270)], 0.30, 0.22),
    ([(612, 600), (660, 480), (730, 350), (790, 200)], 0.28, 0.22), ([(615, 500), (650, 410), (720, 310)], 0.26, 0.22), ([(618, 400), (665, 345), (730, 290)], 0.24, 0.22),
    ([(622, 325), (690, 250), (775, 180)], 0.28, 0.34), ([(620, 780), (720, 650), (800, 520), (850, 380)], 0.24, 0.16), ([(925, 420), (965, 310), (1000, 185)], 0.24, 0.26),
    ([(580, 140), (620, 215), (650, 270)], 0.24, 0.20), ([(520, 165), (565, 230), (620, 300)], 0.24, 0.20), ([(435, 190), (460, 240), (490, 272)], 0.22, 0.16), ([(310, 220), (340, 262), (385, 290)], 0.22, 0.14),
    ([(640, 125), (665, 170), (690, 195)], 0.2, 0.14), ([(1115, 240), (1060, 320), (980, 365)], 0.26, 0.22), ([(1195, 290), (1150, 335), (1095, 370)], 0.22, 0.16), ([(1060, 215), (1010, 290), (970, 340)], 0.22, 0.18))]


def drape(x, y, front, arc):
    """Relief of the clothes (m): x, y on the statue, front = 1 on the front half … 0 on the back, arc = metres along the girth."""
    w = (np.abs(((arc / 0.575) % 1) - 0.5) * 2)
    pleat = 0.30 * (1 - np.clip((w - 0.12) / 0.88, 0, 1) ** 2.2) - 0.10 + 0.05 * np.sin(np.floor(arc / 0.575) * 2.4)
    out = np.zeros(x.shape)
    for s, hem, lay, folds in ((1, HEM_F, ((SASH, 0.26, 0.16), (PANEL_1, 0.30, 0.10), (PANEL_2, 0.18, 0.10), (STRIP_F, 0.30, 0.10), (ROBE, -0.12, 0.1)), FOLDS_F), (0, HEM_B, ((MANTLE_B, 0.20, 0.10),), FOLDS_B)):
        o = np.argsort(hem[:, 0])
        if s:
            h = np.interp(x, hem[o, 0], hem[o, 1]); m = np.clip((y - h) / 0.10, 0, 1)
        else:
            up = np.clip((y - 18.2) / 2.6, 0, 1); up = up * up * (3 - 2 * up)
            m = np.maximum(np.clip(layer(x, y, MANTLE_B, 1.0, 0.1), 0, 1), up)
        d = pleat * (1 - m) + (0.24 if s else 0.1) * m
        for P, t, soft in lay:
            d = d + layer(x, y, P, t, soft)
        g = np.zeros(x.shape)
        for P, wd, hh in folds:
            g = np.maximum(g, fold(x, y, P, wd, hh * 1.25))
        out = out + (d + g * np.maximum(m, y > 19)) * (front if s else 1 - front)
    return out


def tone(d, V):
    """Pale soapstone: darker in the hollows, with a faint patchwork of the mosaic."""
    k = np.clip(0.80 + 0.42 * d, 0.70, 1.08) * (0.97 + 0.06 * fbm(V, 0.5, 5, 2))
    return np.clip(np.outer(k, SOAP * (1.03, 1.02, 0.99)), 0, 1)


def shell(G, C, wrap=True, flip=False, relief=None):
    """Skin over a grid of points G[i, j]; each cell is cut along the folds of the relief."""
    n, m = G.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing="ij")
    a, b = (i * m + j).ravel(), (i * m + (j + 1) % m).ravel()
    F = np.stack([np.stack([a, a + m, b + m], 1), np.stack([a, b + m, b], 1)], 1)
    if relief is not None:
        q = relief.ravel()
        k = np.abs(q[a] - q[b + m]) > np.abs(q[b] - q[a + m])
        F[k] = np.stack([np.stack([a, a + m, b], 1), np.stack([b, a + m, b + m], 1)], 1)[k]
    F = F.reshape(-1, 3)
    return Mesh(G.reshape(-1, 3), F[:, ::-1] if flip else F, C.reshape(-1, 3))


BODY = [(0.0, 2.92, 2.15), (3, 2.86, 2.05), (6, 2.83, 2.0), (9, 2.86, 1.95), (12, 2.95, 1.95), (16, 3.05, 1.95), (19, 3.12, 1.95), (21, 3.25, 1.92), (23, 3.15, 1.78),
        (24.2, 2.85, 1.5), (25.0, 2.3, 1.18), (25.5, 1.75, 0.92), (25.9, 1.1, 0.66), (26.05, 0.5, 0.35)]


def body():
    T = np.array(BODY)
    N = 188
    y = np.concatenate([np.arange(0.0, 24.0, 0.165), np.linspace(24.0, 26.05, 18)])
    a, b = np.interp(y, T[:, 0], T[:, 1]), np.interp(y, T[:, 0], T[:, 2])
    f = np.linspace(0, 2 * math.pi, 1441)
    E = lambda u, p=2.7: np.sign(u) * np.abs(u) ** (2 / p)    # noqa: E731
    ux, uz = E(np.cos(f)), E(np.sin(f))
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(ux * 2.9), np.diff(uz * 2.0)))])
    q = np.linspace(0, s[-1], N, endpoint=False)
    X = np.interp(q, s, ux)[None, :] * a[:, None]; Z = np.interp(q, s, uz)[None, :] * b[:, None]
    Y = np.repeat(y[:, None], N, 1)
    tx, tz = np.roll(X, -2, 1) - np.roll(X, 2, 1), np.roll(Z, -2, 1) - np.roll(Z, 2, 1)
    L = np.hypot(tx, tz) + 1e-9
    nx, nz = tz / L, -tx / L
    fr = np.clip(0.5 + Z / (0.5 * b[:, None]), 0, 1)
    d = drape(X, Y, fr, np.repeat(q[None, :], len(y), 0) * (s[-1] and 29 * 0.575 / s[-1]))
    d = d * np.clip((26.0 - Y) / 1.2, 0, 1)
    d = d + 0.22 * np.clip(1 - Y / 0.5, 0, 1) * 0.5            # the hem spreads a little on the plinth
    G = np.stack([X + nx * d, Y, Z + nz * d], 2)
    put(STONE, shell(G, tone(d.ravel(), G.reshape(-1, 3)).reshape(G.shape), relief=d))


TOP = [(1.4, 25.75), (2.5, 25.45), (4.0, 25.0), (6.0, 24.6), (7.6, 24.35), (10.9, 23.98)]
BOT = [(2.4, 19.1), (3.3, 19.55), (4.4, 19.8), (6.5, 20.05), (8.45, 20.25)]


def sleeve(s):
    """A wide hanging sleeve: an oval opening cut on the slant, folds running to the shoulder."""
    n, h = 56, 36
    u = np.linspace(0, 1, n)
    xt, xb = 1.4 + 9.5 * u, 2.4 + 6.05 * u
    yt, yb = np.interp(xt, *zip(*TOP)), np.interp(xb, *zip(*BOT))
    v = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, h + 1))
    v = np.concatenate([v, v[-2:0:-1]])
    sg = np.where(np.arange(len(v)) <= h, 1.0, -1.0)
    half = (1.45 - 0.55 * u)[:, None] * np.sqrt(np.clip(1 - np.abs(2 * v - 1) ** 3.2, 0, 1))[None, :] * (1 - 0.28 * v)[None, :]
    X = xt[:, None] * (1 - v) + xb[:, None] * v + (0.55 * np.sin(math.pi * v))[None, :] * u[:, None] ** 3
    Y = yt[:, None] * (1 - v) + yb[:, None] * v
    e = np.sqrt(np.clip(1 - np.abs(2 * v - 1) ** 4, 0, 1))[None, :]
    d = drape(s * X, Y, np.repeat((sg > 0)[None, :] * 1.0, n, 0), np.zeros(X.shape)) * e
    G = np.stack([s * X, Y, 0.15 + sg * (half + d)], 2)
    put(STONE, shell(G, tone(d.ravel(), G.reshape(-1, 3)).reshape(G.shape), flip=s < 0, relief=d))
    r = G[-1]
    c = r.mean(0)
    I = [r, c + (r - c) * (0.94, 0.94, 0.80), c + (r - c) * (0.90, 0.90, 0.72) - (s * 1.6, 0, 0)]
    K = [np.tile(SOAP * k, (len(r), 1)) for k in (1.0, 0.94, 0.42)]
    put(STONE, shell(np.array(I), np.array(K), flip=s < 0))
    A.add(STONE, [tuple(p) for p in I[2]], SOAP * 0.30, (s, 0, 0))


def hand(s):
    """Wrist and open hand, the palm to the front, the fingers together and the thumb lying along them."""
    t = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    S_ = [(9.3, 23.28, 0.44, 0.38), (10.7, 23.38, 0.40, 0.34), (11.1, 23.42, 0.42, 0.33), (11.5, 23.46, 0.60, 0.34), (11.95, 23.48, 0.69, 0.32), (12.5, 23.46, 0.66, 0.27), (12.75, 23.44, 0.60, 0.20)]
    G = np.array([[(s * x, y + hy * math.sin(a), 0.15 + hz * math.cos(a) - (0.10 * (math.cos(a) > 0.6) if 11.6 < x < 12.4 else 0)) for a in t] for x, y, hy, hz in S_])
    put(STONE, shell(G, np.tile(SOAP, (G.shape[0], G.shape[1], 1)), flip=s > 0))
    for (y0, y1, x1, r) in ((23.90, 23.84, 13.62, 0.165), (23.58, 23.56, 13.98, 0.172), (23.26, 23.30, 13.86, 0.165), (22.98, 23.06, 13.45, 0.145)):
        put(STONE, sweep([(s * 12.45, y0, 0.15), (s * (12.45 + x1) / 2, (y0 + y1) / 2, 0.22), (s * (x1 - 0.25), y1, 0.20), (s * x1, y1, 0.17)], [r, r, r * 0.82, r * 0.35], SOAP, 7))
    put(STONE, sweep([(s * 11.2, 23.72, 0.28), (s * 11.75, 24.10, 0.40), (s * 12.3, 24.22, 0.42), (s * 12.85, 24.20, 0.38), (s * 13.05, 24.18, 0.34)], [0.26, 0.24, 0.20, 0.17, 0.07], SOAP, 8))


def head():
    """The head, bowed: the long face by Leonida, the hair parted in the middle and falling to the shoulders."""
    M = []
    v = np.concatenate([[-0.02, 0.0], np.linspace(0.05, 3.7, 62)])
    t = np.radians(np.linspace(-100, 100, 64))
    w = np.interp(v, (-0.02, 0, 0.15, 0.5, 1.0, 1.6, 2.2, 2.8, 3.3, 3.7), (0.15, 0.42, 0.62, 0.84, 0.98, 1.06, 1.10, 1.07, 0.86, 0.3))
    dz = np.interp(v, (-0.02, 0, 0.15, 0.5, 1.0, 1.6, 2.2, 2.8, 3.3, 3.7), (0.35, 1.12, 1.24, 1.24, 1.22, 1.22, 1.27, 1.24, 1.02, 0.5))
    X = w[:, None] * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.9; Z = dz[:, None] * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.85
    V = np.repeat(v[:, None], len(t), 1)
    x, f = np.abs(X), np.clip(np.cos(t) * 2.2, 0, 1)
    g = lambda cx, cy, sx, sy: np.exp(-((x - cx) / sx) ** 2 - ((V - cy) / sy) ** 2)    # noqa: E731
    line = lambda P, wd: np.exp(-(dist(x, V, np.array(P, float))[0] / wd) ** 2)         # noqa: E731
    nose = np.clip((2.32 - V) / 1.0, 0, 1) * (V > 1.24) * np.exp(-(x / (0.13 + 0.05 * np.clip((1.6 - V) / 0.35, 0, 1))) ** 4)
    d = (0.14 * line([(0.14, 2.24), (0.40, 2.42), (0.84, 2.24)], 0.10) - 0.24 * g(0.44, 2.07, 0.30, 0.17) + 0.17 * g(0.46, 2.03, 0.22, 0.10) + 0.07 * line([(0.22, 2.06), (0.46, 2.17), (0.72, 2.04)], 0.035)
         + 0.10 * np.exp(-(x / 0.12) ** 2) * (V > 1.3) * (V < 2.5) + 0.34 * nose + 0.12 * g(0.17, 1.33, 0.09, 0.09) * (V > 1.22) + 0.07 * g(0.70, 1.62, 0.26, 0.24) - 0.09 * g(0.66, 1.02, 0.22, 0.30)
         + 0.11 * line([(0.03, 1.16), (0.25, 1.09), (0.42, 0.84)], 0.075) - 0.13 * line([(0, 0.97), (0.24, 0.93)], 0.04) + 0.10 * g(0, 0.86, 0.19, 0.06) - 0.06 * g(0, 0.72, 0.25, 0.06)
         + 0.17 * g(0.13, 0.24, 0.20, 0.26) + 0.05 * g(0.45, 0.35, 0.3, 0.3))
    Z = Z + d * f
    col = np.clip((0.90 + 1.0 * np.clip(d, -0.2, 0.12)) - 0.16 * g(0.46, 2.02, 0.2, 0.07), 0.5, 1.05)
    M.append(shell(np.stack([X, V, Z], 2), col[..., None] * SOAP, wrap=False, flip=True))
    G = np.array([[(r * math.cos(a), y, z + r * 0.95 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 20, endpoint=False)] for y, r, z in ((-1.4, 1.0, 0.05), (-0.8, 0.82, 0.05), (-0.1, 0.74, 0.1), (0.7, 0.74, 0.1))])
    M.append(shell(G, np.tile(SOAP * 0.9, (4, 20, 1))))
    v = np.linspace(-0.85, 3.86, 54)                          # the hair: a shell open over the face
    hw = np.interp(v, (-0.85, -0.3, 0.4, 1.2, 2.2, 2.8, 3.2, 3.5, 3.72, 3.86), (1.40, 1.44, 1.36, 1.34, 1.38, 1.33, 1.16, 0.90, 0.58, 0.05))
    df = np.interp(v, (-0.85, 2.4, 2.8, 3.2, 3.5, 3.72, 3.86), (1.25, 1.34, 1.36, 1.24, 0.98, 0.62, 0.05))
    t0 = np.radians(np.interp(v, (-0.85, 0, 1.0, 2.0, 2.5, 2.85, 3.08, 3.22, 3.3), (44, 50, 55, 53, 46, 33, 16, 4, 0)))
    k = np.linspace(0, 1, 90)
    T = t0[:, None] + (2 * math.pi - 2 * t0[:, None]) * k
    V = np.repeat(v[:, None], 90, 1)
    a = np.minimum(T, 2 * math.pi - T)
    strand = 0.055 * np.sin(20 * a + 2.0 * np.sin(1.9 * V) + 0.8 * np.sin(5.1 * V)) + 0.05 * np.sin(5.5 * V + 2 * a) * np.clip((1.6 - V) / 1.6, 0, 1)
    strand = strand * np.clip((3.8 - V) / 0.5, 0, 1) + 0.07 * np.exp(-((a - t0[:, None]) / 0.16) ** 2) * (V < 3.3) - 0.12 * np.exp(-(a / 0.05) ** 2) * (V > 3.25) * (V < 3.75)
    r = np.where(np.cos(T) > 0, df[:, None], np.interp(v, (-0.85, 0, 2.5, 3.2, 3.5, 3.72, 3.86), (1.05, 1.2, 1.42, 1.2, 0.95, 0.6, 0.05))[:, None])
    X, Z = (hw[:, None] + strand) * np.sin(T), (r + strand) * np.cos(T)
    c = (0.90 + 1.5 * strand)[..., None] * SOAP
    X, Z, V, c = (np.concatenate([p[:, :1] * q + o, p, p[:, -1:] * q + o], 1) for p, q, o in ((X, 0.80, 0), (Z, 0.72, -0.25), (V, 1, 0), (c, 0.55, 0)))
    M.append(shell(np.stack([X, V, Z], 2), np.clip(c, 0, 1), wrap=False))
    for m in M:
        y, z = m.v[:, 1] + 0.4, m.v[:, 2] + 0.1
        a = math.radians(11)
        lo = np.clip((m.v[:, 1] + 0.9) / 0.9, 0, 1)            # the locks and the neck stay on the shoulders
        m.v[:, 1], m.v[:, 2] = 25.72 + y * np.cos(a * lo) - z * np.sin(a * lo), z * np.cos(a * lo) + y * np.sin(a * lo) + 0.05
        put(STONE, m)


def statue():
    body(); head()
    for s in (-1, 1):
        sleeve(s); hand(s)
        for i, (x, r) in enumerate(((0.62, 0.27), (0.98, 0.22), (1.27, 0.20), (1.54, 0.18), (1.78, 0.16))):
            A.ball(STONE, s * x, 0.20, 2.42 - 0.05 * i, r, SOAP * 0.97, 7, (1, 0.85, 1.7))
    q = [(0.0, -0.42), (0.2, -0.2), (0.33, 0.05), (0.3, 0.25), (0.15, 0.32), (0, 0.2), (-0.15, 0.32), (-0.3, 0.25), (-0.33, 0.05), (-0.2, -0.2)]
    zf = 2.02                                                  # the Sacred Heart
    put(STONE, Mesh([(x - 0.05, 22.6 + y, zf - 0.25) for x, y in q] + [(x * 0.55 - 0.05, 22.6 + y * 0.55, zf) for x, y in q] + [(-0.05, 22.58, zf + 0.06)],
                    [f for i in range(10) for j in [(i + 1) % 10] for f in ((i, j, 10 + j), (i, 10 + j, 10 + i), (10 + i, 10 + j, 20))], SOAP))


# ── Pedestal and summit ─────────────────────────────────────────────────────
def pedestal():
    """The chapel in the base: an octagon of black granite that narrows upwards, its joints, its door at the back."""
    def o(h, c=1.35):
        return [(h, -h + c), (h, h - c), (h - c, h), (-h + c, h), (-h, h - c), (-h, -h + c), (-h + c, -h), (h - c, -h)]
    A.mould(GRAN, o(4.0), [(0.62, -0.3), (0.62, 0.95), (0.46, 1.1), (0.38, 1.1), (0.0, 7.0), (-0.10, 7.02), (-0.10, 7.75)], BLACK)
    A.mould(STONE, o(4.0), [(-0.10, 7.75), (-0.06, 7.76), (-0.06, 7.95), (-0.4, 8.02)], (0.80, 0.80, 0.77), top=(0.80, 0.80, 0.77))
    for a, b, L in A.sides(o(4.0)):
        with A.side(a, b):
            for y in np.arange(1.95, 7, 0.85):                # thin joints that lean with the wall
                d = 0.38 * (7 - y) / 5.9 + 0.02
                e = L / 2 + 0.38 * (7 - y) / 5.9 * 0.41
                A.rect(GRAN, -e, e, y, y + 0.05, BLACK_L, d)
            for i in range(1, int(L / 1.25) + 1):
                u = -L / 2 + L * i / (int(L / 1.25) + 1)
                A.add(GRAN, [(u - 0.02, 1.15, 0.40), (u + 0.02, 1.15, 0.40), (u + 0.02, 6.95, 0.025), (u - 0.02, 6.95, 0.025)], BLACK_L, (0, 0, 1))
    with at(180):
        bx(GRAN, -1.75, -1.05, 0, 3.7, 3.9, 4.85, BLACK * 1.15, "xXZY"); bx(GRAN, 1.05, 1.75, 0, 3.7, 3.9, 4.85, BLACK * 1.15, "xXZY"); bx(GRAN, -2.0, 2.0, 3.7, 4.3, 3.9, 5.0, BLACK * 1.25, "xXZyY")
        A.rect("tela", -1.05, 1.05, 0.05, 3.7, (0.30, 0.15, 0.07), 4.55); A.rect("gilt", -0.35, 0.35, 1.6, 2.5, (0.85, 0.66, 0.32), 4.6); bx("madera", -0.75, 0.75, 0.05, 1.0, 4.5, 4.7, (0.42, 0.24, 0.12), "xXZY")


def rail(P, y, closed=False, gaps=(), y1=None):
    """Stone balustrade with turned balusters along a polyline (sloping from y to y1)."""
    P = [np.array(p, float) for p in P]
    Q = list(zip(P, P[1:] + P[:1] if closed else P[1:]))
    tot = sum(np.linalg.norm(b - a) for a, b in Q); s = 0
    for a, b in Q:
        L = np.linalg.norm(b - a)
        ya, yb = (y, y) if y1 is None else (y + (y1 - y) * s / tot, y + (y1 - y) * (s + L) / tot)
        s += L
        if L < 0.2 or any(np.hypot(*((a + b) / 2 - g)) < r for g, r in gaps):
            continue
        for lo, hi, w in ((0.0, 0.2, 0.34), (0.86, 1.06, 0.36)):
            put(STONE, pbox((a[0], ya + hi, a[1]), (b[0], yb + hi, b[1]), w, 0, WALL * (1.05 if hi > 1 else 0.95), down=hi - lo))
        n = max(1, int(L / 0.42))
        for i in range(n):
            k = (i + 0.5) / n
            p = a + (b - a) * k
            yy = ya + (yb - ya) * k
            post = i % 8 == 0 and n > 3
            A.prism(STONE, 0.19 if post else 0.085, 0.19 if post else 0.06, yy + 0.18, yy + 0.88, WALL * (1.02 if post else 0.97), 4 if post else 5, p[0], p[1], "")


def ashlar(ring, y0, y1, top=PAVE, c=WALL):
    A.mould(ASH, ring, [(0.25, y0), (0.0, y1 - 0.35), (0.14, y1 - 0.3), (0.14, y1)], c)
    A.deck(PAVING, ring, y1, top)


def summit():
    ashlar(PLAT, -9.0, 0.0)
    rail(PLAT, 0.0, True, [((11.6, -1.8), 1.2), ((-12.5, -0.95), 1.0), ((8.55, 10.4), 3.0), ((10.6, -3.6), 1.4)])
    t1 = strip(T1_PATH, 3.0)
    ashlar(t1, -12.0, Y_T1); rail(t1[len(T1_PATH):], Y_T1)
    L = [(4.9, -11.3), (8.6, -8.1), (11.2, -5.8), (11.15, -3.2)]
    for path, y0, y1, w in ((L, Y_T1, -0.1, 2.2), ([(-11.4, -5.8), (-11.9, -2.0)], Y_T1, -0.1, 2.0), ([(-4.8, -14.8), (-10.1, -17.4)], Y_T1, -4.4, 2.2), ([(-10.7, -19.0), (-10.0, -25.8)], -4.4, Y_REST, 2.2)):
        put(ASH, flight(path, y0, y1, w, tuple(PAVE), rail=False))
        e = strip(path, w + 0.3)
        for side in (e[:len(path)], e[len(path):][::-1]):
            rail(side, y0, y1=y1)
            for a, b, ya, yb in zip(side, side[1:], np.linspace(y0, y1, len(side)), np.linspace(y0, y1, len(side))[1:]):
                put(ASH, pbox((a[0], ya, a[1]), (b[0], yb, b[1]), 0.3, 0, WALL, down=3.0))
    ashlar(strip([(11.15, -3.4), (11.1, -1.2)], 2.4), -9, 0.0); ashlar(strip([(-9.6, -17.0), (-10.7, -19.0)], 2.6), -16, -4.4)
    # the north gallery: a concrete walkway on brackets with a green steel rail, up to the heads of the escalators
    g = strip(N_WALK, 2.6)
    A.mould("concrete", g, [(-0.6, -1.4), (0.0, -0.7), (0.0, 0.0)], CONC); A.deck(PAVING, g, 0.0, PAVE)
    for p, q in ((N_WALK[0], 0), (N_WALK[1], 1), ((10.6, 11.3), 1), (N_WALK[2], 1)):
        bx("concrete", p[0] - 0.45, p[0] + 0.45, -12, -0.7, p[1] - 0.45, p[1] + 0.45, CONC * 0.9, "xXzZ")
    fence(g[len(N_WALK):], 0.0)
    escalator((16.3, -8.6), -9.6, (13.3, 7.4), 0.0, True); escalator((5.8, -33.1), Y_L2, (9.3, -16.7), Y_T1, False)
    ashlar([(14.6, -8.0), (18.2, -8.6), (17.8, -11.2), (14.2, -10.6)], -18, -9.6); ashlar(strip([(9.3, -16.4), (9.9, -18.0)], 3.4), -13, Y_T1)
    for path in (L2_PATH, L2B_PATH):
        g = strip(path, 2.8)
        A.mould("concrete", g, [(-0.5, Y_L2 - 1.0), (0.0, Y_L2 - 0.45), (0.0, Y_L2)], CONC); A.deck(PAVING, g, Y_L2, PAVE)
        for e in (g[:len(path)], g[len(path):]):
            fence(e, Y_L2)
        for p in path[1:-1]:
            bx("concrete", p[0] - 0.4, p[0] + 0.4, Y_L2 - 12, Y_L2 - 0.5, p[1] - 0.4, p[1] + 0.4, CONC * 0.9, "xXzZ")
    ashlar([(4.6, -32.0), (7.2, -31.6), (7.6, -34.6), (4.4, -34.6)], -16, Y_L2)
    lift(); terraces()
    top = hull(PLAT + t1 + strip(N_WALK, 2.6))
    m = rock(offset(top, 0.4), -5.0, [(-10.0, 1.5), (-14.0, 4.0), (-20.0, 7.0), (-27.0, 10.0), (-36.0, 14.0)])
    A.mesh("roca", m)
    return top


CONC = np.array((0.56, 0.55, 0.51))
STEEL_G = np.array((0.28, 0.38, 0.30))


def fence(P, y):
    """Green steel rail with panes of glass."""
    for a, b in zip(P, P[1:]):
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        if L < 0.3:
            continue
        put("hierro", pbox((a[0], y + 1.12, a[1]), (b[0], y + 1.12, b[1]), 0.09, 0, STEEL_G, down=0.08)); put("glass", pbox((a[0], y + 0.98, a[1]), (b[0], y + 0.98, b[1]), 0.03, 0, (0.45, 0.56, 0.50), down=0.85))
        for k in np.linspace(0, 1, max(2, int(L / 1.6) + 1)):
            p = a + (b - a) * k
            A.prism("hierro", 0.05, 0.05, y, y + 1.12, STEEL_G, 4, p[0], p[1], "")


def escalator(p0, y0, p1, y1, roof):
    """Two escalators side by side on a steel truss, with moving steps, balustrades and visitors."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; n = np.array([-d[1], d[0]])
    def P(s, u, h):
        q = p0 + d * s + n * u
        return (q[0], y0 + (y1 - y0) * s / L + h, q[1])
    for u in (-1.5, 1.5):
        for h in (-0.15, -1.25):
            A.limb("hierro", P(0, u, h), P(L, u, h), 0.11, 0.11, STEEL_G * 0.8, 4)
        k = int(L / 1.6)
        for i in range(k):
            a, b = (-1.25, -0.15) if i % 2 else (-0.15, -1.25)
            A.limb("hierro", P(L * i / k, u, a), P(L * (i + 1) / k, u, b), 0.06, 0.06, STEEL_G * 0.8, 3)
    put("hierro", pbox(P(0, 0, -0.1), P(L, 0, -0.1), 3.0, 0, (0.30, 0.31, 0.31), down=0.25))
    m = int(abs(y1 - y0) / 0.21)
    for u in (-0.72, 0.72):
        for i in range(m):
            a, b = P(L * i / m, u, 0), P(L * (i + 1) / m, u, 0)
            put("hierro", pbox((a[0], b[1], a[2]), (b[0], b[1], b[2]), 1.0, 0, (0.40, 0.41, 0.42) if i % 2 else (0.34, 0.35, 0.36), down=0.24))
        for i in range(2, m - 2, 3):
            if R.random() < 0.55:
                q = P(L * (i + 0.5) / m, u + R.uniform(-0.2, 0.2), 0)
                O.visitor(q[0], P(L * (i + 1) / m, u, 0)[1], q[2], R)
    for u in (-1.36, -0.08, 0.08, 1.36):
        put("hierro", pbox(P(0, u, 0.95), P(L, u, 0.95), 0.1, 0, (0.12, 0.12, 0.12), down=0.1)); put("hierro", pbox(P(0, u, 0.85), P(L, u, 0.85), 0.05, 0, (0.55, 0.58, 0.57), down=0.95))
    if roof:                                                   # the arched canopy over the head of the upper flight
        for i in range(6):
            s0, s1 = L * (0.55 + 0.45 * i / 6), L * (0.55 + 0.45 * (i + 1) / 6)
            arc = [(1.6 * math.cos(a), 1.5 + 1.25 * math.sin(a)) for a in np.linspace(0, math.pi, 7)]
            for (u0, h0), (u1, h1) in zip(arc, arc[1:]):
                A.add("glass", [P(s0, u0, h0), P(s1, u0, h0), P(s1, u1, h1), P(s0, u1, h1)], (0.42, 0.50, 0.46), (0, 1, 0))
                A.limb("hierro", P(s0, u0, h0 + 0.03), P(s0, u1, h1 + 0.03), 0.06, 0.06, STEEL_G, 3)


def lift():
    """The panoramic lift tower, clad in green panels, its glass canopy and the bridge to the escalators."""
    yb, yt = -33.2, -8.9
    A.mould("plaster", TOWER_RING, [(0.0, yb), (0.0, yt - 0.3), (0.12, yt - 0.25), (0.12, yt)], LIFT); A.deck("plaster", TOWER_RING, yt - 0.5, LIFT * 0.8)
    for a, b, L in A.sides(TOWER_RING):
        with A.side(a, b):
            for y in np.arange(yb + 1.5, yt - 1, 1.5):
                A.rect("plaster", -L / 2, L / 2, y, y + 0.06, LIFT * 0.72, 0.02)
            n = max(1, int(L / 1.6))
            for i in range(1, n):
                u = -L / 2 + L * i / n
                A.rect("plaster", u - 0.03, u + 0.03, yb, yt - 0.4, LIFT * 0.72, 0.02)
            if L > 5:
                for u in (-L * 0.22, L * 0.22):
                    for y in (-14.6, -19.4, -24.2):
                        A.rect("glass", u - 0.7, u + 0.7, y, y + 3.0, (0.16, 0.20, 0.19), 0.05)
    bx("plaster", 3.6, 6.6, yt - 0.5, yt + 0.5, -52.5, -49.0, LIFT * 1.1, "xXzZY")
    for x in (1.2, 4.6, 8.0):                                  # the pane roof over the landing
        for z in (-45.2, -39.6):
            A.limb("hierro", (x, Y_L2, z), (x, -8.3, z), 0.09, 0.09, (0.80, 0.81, 0.80), 5)
        A.limb("hierro", (x, -8.3, -46.2), (x, -7.9, -38.6), 0.10, 0.08, (0.80, 0.81, 0.80), 4)
    A.add("glass", [(0.6, -8.2, -46.2), (8.6, -8.2, -46.2), (8.6, -7.8, -38.6), (0.6, -7.8, -38.6)], (0.62, 0.72, 0.70), (0, 1, 0)); A.add("glass", [(0.6, -8.24, -46.2), (8.6, -8.24, -46.2), (8.6, -7.84, -38.6), (0.6, -7.84, -38.6)], (0.45, 0.55, 0.53), (0, -1, 0))


def house(ring, y0, y1, c, roof):
    """A low building of the visit: plastered walls, a band of windows, a flat roof with its eaves."""
    A.mould("plaster", ring, [(0.0, y0), (0.0, y1)], c); A.mould("concrete", ring, [(0.0, y1), (0.5, y1 + 0.02), (0.5, y1 + 0.25)], CONC * 1.2, top=roof)
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            n = max(1, int(L / 1.9))
            for i in range(n):
                u = -L / 2 + L * (i + 0.5) / n
                A.rect("glass", u - 0.62, u + 0.62, y1 - 2.2, y1 - 0.6, (0.14, 0.18, 0.19), 0.03)
                bx("madera", u - 0.72, u + 0.72, y1 - 2.32, y1 - 2.2, 0, 0.12, (0.38, 0.27, 0.18), "xXZY")


def terraces():
    house(LINK_RING, -21.6, -12.3, np.array((0.60, 0.62, 0.55)), (0.50, 0.50, 0.47)); house(SHOP_RING, -20.0, -9.5, np.array((0.74, 0.71, 0.62)), (0.55, 0.53, 0.49))
    ashlar(REST_TERR, -24.0, Y_REST); rail(REST_TERR, Y_REST, True, [((-9.0, -31.5), 2.6)])
    house(REST_RING, Y_REST, Y_REST + 2.9, np.array((0.76, 0.73, 0.64)), (0.52, 0.50, 0.46))
    for x, z in ((-16, -38.5), (-19.6, -38.2), (-23.2, -38.4), (-18, -41.8), (-21.8, -42.0), (-25.4, -41.6), (-14.6, -42.2), (-22.6, -45.4), (-22.2, -34.4)):
        A.prism("hierro", 0.05, 0.05, Y_REST, Y_REST + 2.5, (0.5, 0.5, 0.5), 5, x, z)
        A.fan("tela", [(x + 1.45 * math.cos(t), z + 1.45 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)], Y_REST + 2.2, (x, Y_REST + 2.85, z), (0.16, 0.42, 0.28))
        A.prism("madera", 0.5, 0.5, Y_REST + 0.68, Y_REST + 0.75, (0.5, 0.38, 0.25), 8, x, z)
        for t in np.arange(3) * 2.1 + x:
            O.visitor(x + 1.0 * math.cos(t), Y_REST, z + 1.0 * math.sin(t), R)


def people():
    """The crowd of every day on the terrace."""
    P = np.array(PLAT)
    n = 0
    while n < 150:
        x, z = R.uniform(-12, 12), R.uniform(-11, 50)
        if R.random() < 0.35:
            x, z = R.uniform(-4, 4), R.uniform(12, 49)
        q = np.array([[x]]), np.array([[z]])
        if not inside(*q, P)[0, 0] or dist(*q, np.vstack([P, P[:1]]))[0][0, 0] < 0.55 or max(abs(x), abs(z), (abs(x) + abs(z)) / 1.5) < 5.2:
            continue
        O.visitor(float(x), 0.0, float(z), R); n += 1


def main():
    with at(0, 0, 0, YS):
        statue()
    pedestal(); top = summit(); people()
    T = terrain_height(QID)
    for i, p in enumerate(resample(offset(top, 2.6), 3.4)):    # bushes at the foot of the walls
        if R.random() < 0.75 and not any(np.hypot(p[0] - a, p[1] - b) < r for a, b, r in ((15, 0, 8), (16, -9, 5), (9, -16, 6), (-8, -18, 5), (0, 0, 0))):
            y = max(float(T(p[0], p[1])), -7.5)
            A.clump(p[0], y + 0.5, p[1], R.uniform(1.5, 2.6), (0.20, 0.30, 0.12) if i % 3 else (0.30, 0.38, 0.15), i, 7)
    pts = list(top) + TOWER_RING + REST_TERR + SHOP_RING + LINK_RING + [(18.2, -8.6), (17.8, -11.2), (14.2, -10.6)]
    fp = [[round(float(x), 1), round(float(z), 1)] for x, z in offset(hull(pts), 2.0)]
    A.save(QID, fp, join={"gilt": "tela"}, vary=0.05)


if __name__ == "__main__":
    main()
