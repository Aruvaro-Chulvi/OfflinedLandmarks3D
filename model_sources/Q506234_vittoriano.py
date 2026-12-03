"""
Altare della Patria / Vittoriano (Q506234), Piazza Venezia, Rome — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Monumento nazionale a Vittorio Emanuele II, designed by Giuseppe Sacconi (died 1905), built
1885–1911 and finished in 1935 (Gaetano Koch, Manfredo Manfredi and Pio Piacentini after Sacconi), in white
Botticino marble on the north slope of the Capitoline Hill, facing Piazza Venezia and the axis of Via del Corso.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 1849830 (the monument, wikidata Q506234) and its building:part relations and ways: the
  outline, the terraces (6, 8, 14, 16, 18, 20 and 25 m in OSM), the entrance stairs, the podium and the back wall
  of the portico, the 16 portico columns, the columns and the stepped tops of the propylaea, the base of the
  equestrian statue, the two fountains, the four group pedestals, the Victory columns and the flagpoles.
  Turned to heading 342.4° (the axis through the two propylaea, the statue and the stairs), the monument is
  symmetric about x = 0 within about 1 m.
- Wikipedia (en, it): 135 m wide, 130 m deep, 70 m high (81 m with the quadrigae); entrance stair 41 m wide and
  34 m long; terrace of the Altar 66 m wide; portico 72 m long on 16 Corinthian columns 15 m high; equestrian
  bronze 12 m high and 10 m long, 24.8 m with its marble base; the four allegorical groups 6 m.
- Heights checked on the frontal Commons photo «2016 - Vittoriano (Rome) 01.jpg» with a perspective fitted to
  the OSM widths (camera about 145 m in front of the origin): Altar terrace 6 m, top of the Altar wall 20 m,
  statue base 33 m and rider 44 m, portico and propylaea floor 35.5 m, columns to 51 m, portico attic 61.5 m,
  propylaea cornice 64 m and top of their steps 70 m.
- The portico columns stand on an arc of radius 118.2 m whose centre is 85.9 m in front of the origin (least
  squares through the 16 OSM columns, 2.06° apart).
Sculpture is stylised: volumes and silhouettes, as seen from the air or across the square.

Axes (docs/MODEL_SPEC.md): +Y up, the main façade faces +Z (towards Piazza Venezia), origin on the axis at the
centroid of the OSM outline; y = 0 is the level of Piazza Venezia in front of the entrance gate.

    python model_sources/Q506234_vittoriano.py   -> models/Q506234/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import GLASS, METAL, Mesh, merge, box, cyl, lathe, tube, cap, walls, extrude, offset, write_glb  # noqa: E402

rng = np.random.default_rng(1911)

MARBLE = np.array((0.935, 0.92, 0.875))    # Botticino marble
MARBLE_D = np.array((0.82, 0.80, 0.75))    # joints, recesses
PAVE = np.array((0.86, 0.83, 0.76))        # terrace paving
SHADE = np.array((0.40, 0.38, 0.35))       # the deep shade under the portico
MOSAIC = np.array((0.66, 0.53, 0.27))      # gold mosaics of the portico ceiling and lunettes
BRONZE = np.array((0.24, 0.29, 0.25))      # green-brown patina
GILT = np.array((0.74, 0.60, 0.30))
IRON = (0.10, 0.10, 0.11)
WATER = np.array((0.34, 0.55, 0.60))
LAWN = np.array((0.36, 0.48, 0.21))
WIN = np.array((0.24, 0.24, 0.26))
FLAG = ((0.0, 0.57, 0.27), (0.96, 0.96, 0.95), (0.81, 0.17, 0.21))
FOUND = -4.0

Y_ALTAR = 6.0       # terrace of the Altar of the Fatherland
Y_WING = 9.0        # the wings above the fountains
Y_STAT = 20.0       # terrace of the equestrian statue (top of the Altar wall)
Y_TOP = 26.0        # the great upper terrace in front of the portico
Y_FLOOR = 35.5      # floor of the portico and of the propylaea
Y_CAPT = 51.0       # top of the capitals
Y_ENT = 55.0        # top of the entablature
Y_ATT = 61.5        # top of the portico attic
Y_PATT = 64.0       # top of the propylaea attic
Y_PTOP = 70.0       # top of the stepped crowns of the propylaea

# ── OSM outlines in model x/z (heading 342.4, origin 41.894633 N 12.4830447 E) ─────────────────────────────
OUTLINE = [(-62.7, -74.0), (-51.2, -73.4), (-44.5, -73.0), (-39.3, -72.8), (-35.9, -72.6), (-36.3, -68.0), (-37.6, -53.7), (-37.8, -52.0), (-15.0, -51.9), (-4.3, -51.0), (-2.1, -50.8), (2.2, -50.4), (2.9, -51.2), (42.8, -48.9), (43.5, -55.1), (46.8, -54.1), (48.7, -53.6), (49.2, -60.3), (69.7, -55.9), (69.8, -50.5), (69.9, -46.6), (69.7, -15.9), (64.2, -15.9), (64.1, -9.2), (64.0, 8.1), (56.8, 8.0), (56.7, 12.0), (55.9, 12.1), (55.8, 32.1), (55.8, 49.2), (53.6, 49.2), (44.7, 49.1), (36.1, 49.1), (33.0, 49.0), (31.2, 51.4), (28.1, 53.9), (23.6, 56.4), (21.0, 57.2), (18.4, 57.6), (18.4, 82.6), (22.2, 82.6), (22.2, 87.9), (18.4, 87.9), (18.4, 85.9), (-20.2, 85.2), (-20.1, 87.1), (-23.6, 87.2), (-23.6, 82.9), (-20.3, 82.8), (-19.7, 57.2), (-22.8, 56.6), (-25.3, 55.7), (-29.4, 53.0), (-33.1, 49.5), (-34.2, 48.4), (-38.2, 48.4), (-45.6, 48.4), (-54.1, 48.3), (-57.1, 48.3), (-57.0, 29.6), (-57.0, 20.1), (-57.0, 13.7), (-57.1, 4.5), (-63.1, 4.4), (-63.1, -8.8), (-63.3, -20.9), (-66.4, -20.8), (-75.8, -21.0), (-75.8, -44.2), (-73.2, -44.2), (-73.0, -71.8), (-70.3, -71.8), (-63.0, -71.6), (-62.9, -73.4)]
BASE25 = [(-62.7, -74.0), (-51.2, -73.4), (-44.5, -73.0), (-39.3, -72.8), (-35.9, -72.6), (-36.3, -68.0), (-37.6, -53.7), (-37.8, -52.0), (-15.0, -51.9), (-4.3, -51.0), (-2.1, -50.8), (2.2, -50.4), (2.9, -51.2), (42.8, -48.9), (43.5, -55.1), (46.8, -54.1), (48.7, -53.6), (49.2, -60.3), (69.7, -55.9), (69.8, -50.5), (69.9, -46.6), (69.7, -15.9), (64.2, -15.9), (64.1, -9.2), (64.0, 8.1), (56.8, 8.0), (56.7, 12.0), (55.9, 12.1), (33.8, 11.9), (33.8, 6.8), (16.9, 6.6), (-16.7, 5.8), (-35.9, 5.3), (-36.0, 13.4), (-57.0, 13.7), (-57.1, 4.5), (-63.1, 4.4), (-63.1, -8.8), (-63.3, -20.9), (-66.4, -20.8), (-75.8, -21.0), (-75.8, -44.2), (-73.2, -44.2), (-73.0, -71.8), (-70.3, -71.8), (-63.0, -71.6), (-62.9, -73.4)]
TERR6 = [(-19.7, 57.2), (18.4, 57.6), (21.0, 57.2), (23.6, 56.4), (28.1, 53.9), (31.2, 51.4), (33.0, 49.0), (36.1, 49.1), (36.6, 32.2), (36.6, 21.6), (33.7, 21.6), (33.6, 23.5), (16.5, 23.4), (16.5, 25.7), (13.9, 25.7), (11.3, 28.4), (8.2, 29.8), (5.0, 31.0), (-0.7, 31.9), (-7.3, 30.5), (-10.0, 29.5), (-14.9, 25.7), (-17.2, 25.7), (-17.0, 22.3), (-36.3, 22.1), (-36.3, 20.1), (-38.0, 20.1), (-37.8, 29.6), (-38.2, 48.4), (-34.2, 48.4), (-33.1, 49.5), (-29.4, 53.0), (-25.3, 55.7), (-22.8, 56.6)]
TERR20 = [(16.5, 23.4), (16.5, 25.7), (13.9, 25.7), (11.3, 28.4), (8.2, 29.8), (5.0, 31.0), (-0.7, 31.9), (-7.3, 30.5), (-10.0, 29.5), (-14.9, 25.7), (-17.2, 25.7), (-17.0, 22.3), (-16.7, 5.8), (16.9, 6.6)]
WING_L = [(-38.2, 48.4), (-45.6, 48.4), (-54.1, 48.3), (-57.1, 48.3), (-57.0, 29.6), (-37.8, 29.6)]
WING_R = [(55.9, 32.1), (55.8, 49.2), (53.6, 49.2), (44.7, 49.1), (36.1, 49.1), (36.6, 32.2)]
T16_L = [(-36.0, 13.4), (-57.0, 13.7), (-57.0, 20.1), (-38.0, 20.1), (-36.3, 20.1)]
T16_R = [(56.0, 12.1), (55.9, 21.6), (36.6, 21.6), (33.7, 21.6), (33.8, 11.9)]
ST14_L = [(-37.8, 29.6), (-57.0, 29.6), (-57.0, 20.1), (-38.0, 20.1)]
ST14_R = [(55.9, 21.6), (55.9, 32.1), (36.6, 32.2), (36.6, 21.6)]
ST18_L = [(-16.7, 5.8), (-17.0, 22.3), (-36.3, 22.1), (-36.3, 20.1), (-36.0, 13.4), (-35.9, 5.3)]
ST18_R = [(16.5, 23.4), (33.6, 23.5), (33.7, 21.6), (33.8, 11.9), (33.8, 6.8), (16.9, 6.6)]
PORT_POD = [(-34.4, -24.9), (-28.6, -26.3), (-20.5, -27.7), (-12.4, -28.6), (-3.8, -29.1), (0.0, -29.1), (3.7, -29.0), (12.4, -28.3), (20.2, -27.2), (27.8, -25.4), (34.8, -23.1), (34.6, -33.4), (34.4, -41.5), (28.0, -41.0), (27.5, -40.1), (16.4, -41.4), (7.7, -41.8), (4.9, -42.0), (2.4, -42.1), (-0.3, -42.2), (-5.7, -42.7), (-13.7, -41.8), (-21.7, -41.0), (-26.0, -40.8), (-25.8, -42.3), (-34.4, -42.8)]
LAWN_L = [(-23.8, 79.8), (-22.2, 78.3), (-22.3, 59.6), (-25.0, 59.0), (-27.7, 57.5), (-31.0, 55.3), (-34.4, 51.7), (-35.2, 53.5), (-36.7, 56.4), (-38.5, 58.1), (-40.8, 59.6), (-43.4, 60.3), (-45.6, 60.6), (-48.6, 60.2), (-51.7, 59.2), (-53.0, 59.6), (-51.2, 63.2), (-49.4, 66.6), (-46.7, 69.8), (-43.3, 72.8), (-39.4, 75.3), (-35.0, 77.4), (-30.3, 79.0), (-26.4, 79.9)]
LAWN_R = [(52.1, 60.7), (49.4, 65.9), (46.2, 70.5), (41.8, 74.6), (37.5, 77.0), (32.6, 78.8), (27.5, 80.1), (24.7, 80.0), (21.1, 78.2), (21.7, 59.9), (26.5, 58.6), (30.5, 56.3), (32.9, 53.2), (34.1, 53.5), (35.0, 56.0), (36.6, 57.9), (39.4, 60.1), (41.8, 60.9), (44.2, 61.2), (46.3, 61.2), (49.5, 60.7)]

# the portico arc and the propylaea (symmetric about x = 0; OSM centres at x = −45.0 / +45.9, z = −32)
ARC_ZC, ARC_R, ARC_STEP = 85.9, 118.2, math.radians(2.06)
PX0, PX1, PZ0, PZ1 = 34.6, 56.4, -42.9, -20.5     # main block of a propylaeum (x for the right one, +X)
PCX, PCZ = 45.5, -31.9                            # centre of its stepped crown and of the quadriga
PORCH_Z = -12.3                                   # front of the porch
COL_R = 0.8


def jit(c, k=0.012):
    return tuple(np.clip(np.asarray(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(abs(x1 - x0), y1 - y0, abs(z1 - z0), c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def both_x(ms):
    ms = [m for m in ms if m is not None]
    return ms + [mirror_x(m) for m in ms]


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ell(rx, ry, rz, c, seg=10, rings=6):
    return sphere(1.0, c, seg, rings).S(rx, ry, rz)


def limb(p0, p1, r0, r1, c, seg=7):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    m = cyl(r0, r1, L, c, seg)
    y = np.array([0.0, 1.0, 0.0]); t = d / L
    v = np.cross(y, t); s = np.linalg.norm(v); cth = float(np.dot(y, t))
    if s > 1e-9:
        k = v / s; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Rm = np.eye(3) + math.sin(math.atan2(s, cth)) * K + (1 - cth) * K @ K
        m.v = m.v @ Rm.T
    elif cth < 0:
        m.v[:, 1] *= -1; m.f = m.f[:, ::-1]
    return m.T(*p0)


def prism(ring, y0, y1, c, top_c=None):
    """A prism; those that go down to the foundations get a floor too (the lowest surface Offlined fits to)."""
    return extrude(ring, y0, y1, c, top_c=top_c, bottom=y0 <= FOUND)


def seg_box(a, b, y0, y1, w, c, out=0.0):
    """A wall piece of width w along the plan segment a -> b, moved `out` metres to the right of a -> b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a; L = float(np.linalg.norm(d))
    if L < 0.05:
        return None
    u = d / L; n = np.array([u[1], -u[0]])
    m = (a + b) / 2 + n * out
    ang = math.atan2(u[0], u[1])
    return box(w, y1 - y0, L, c).R(0, ang, 0).T(m[0], y0, m[1])


def fquad(x0, x1, y0, y1, z, c, side=1):
    """A flat rectangle facing +Z (side = 1) or −Z (side = −1) at depth z."""
    f = [(0, 1, 2), (0, 2, 3)] if side > 0 else [(0, 2, 1), (0, 3, 2)]
    return Mesh([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], f, c)


def xquad(z0, z1, y0, y1, x, c, side=1):
    """A flat rectangle facing +X (side = 1) or −X at x."""
    f = [(0, 2, 1), (0, 3, 2)] if side > 0 else [(0, 1, 2), (0, 2, 3)]
    return Mesh([(x, y0, z0), (x, y0, z1), (x, y1, z1), (x, y1, z0)], f, c)


def arc_pt(r, a):
    return (r * math.sin(a), ARC_ZC - r * math.cos(a))


def arc_x(r, x):
    """z of the arc of radius r at abscissa x."""
    return ARC_ZC - math.sqrt(r * r - x * x)


# ── Balustrades ──────────────────────────────────────────────────────────────
def balustrade(pts, y, h=1.15, pitch=0.85, w=0.42, c=None, closed=False):
    """Plinth, balusters and handrail along a polyline (the pierced parapets of all the terraces)."""
    c = MARBLE if c is None else c
    P = [np.asarray(p, float) for p in pts] + ([np.asarray(pts[0], float)] if closed else [])
    out = []
    for a, b in zip(P[:-1], P[1:]):
        L = float(np.linalg.norm(b - a))
        if L < 0.3:
            continue
        out.append(seg_box(a, b, y, y + 0.22, w + 0.06, jit(c)))
        out.append(seg_box(a, b, y + h - 0.2, y + h, w + 0.12, jit(c)))
        n = max(1, int(L / pitch))
        for k in range(n):
            p = a + (b - a) * (k + 0.5) / n
            out.append(B(p[0] - 0.12, p[0] + 0.12, y + 0.22, y + h - 0.2, p[1] - 0.12, p[1] + 0.12, MARBLE_D))
    return out


# ── The Corinthian order ─────────────────────────────────────────────────────
def fluted(r0, r1, y0, y1, c, flutes=16, depth=0.06):
    per = 3
    n = flutes * per
    V, F = [], []
    for i in range(3):
        t = i / 2
        y = y0 + (y1 - y0) * t
        r = r0 + (r1 - r0) * t + 0.02 * r0 * math.sin(math.pi * t)
        for k in range(n):
            a = 2 * math.pi * k / n
            rr = r * (1 - depth * (k % per != 0))
            V.append((rr * math.cos(a), y, rr * math.sin(a)))
    for i in range(2):
        for k in range(n):
            j = (k + 1) % n
            p, q = i * n + k, i * n + j
            F += [(p, p + n, q + n), (p, q + n, q)]
    return Mesh(V, F, c)


def corinthian(x, z, y0, y1, r=COL_R, c=MARBLE):
    """Attic base, fluted shaft, bell capital with two rows of acanthus tufts and a concave abacus."""
    out = [B(x - 1.35 * r, x + 1.35 * r, y0, y0 + 0.3 * r, z - 1.35 * r, z + 1.35 * r, jit(c)),
           lathe([(1.3 * r, 0), (1.32 * r, 0.18 * r), (1.12 * r, 0.42 * r), (1.16 * r, 0.55 * r), (1.02 * r, 0.7 * r)],
                 jit(c), 14).T(x, y0 + 0.3 * r, z)]
    hc = 2.4 * r                                    # capital height
    ys0, ys1 = y0 + 1.0 * r, y1 - hc
    out.append(fluted(r, r * 0.86, ys0, ys1, jit(c)).T(x, 0, z))
    out.append(lathe([(0.88 * r, 0), (0.9 * r, 0.12 * r), (0.95 * r, 1.0 * r), (1.12 * r, 1.75 * r), (1.3 * r, 2.0 * r)],
                     jit(c), 12).T(x, ys1, z))
    for row, (yy, rr, s) in enumerate(((0.55, 0.98, 0.34), (1.2, 1.08, 0.38))):
        for k in range(8):
            a = 2 * math.pi * (k + 0.5 * row) / 8
            out.append(ell(s * r, 0.5 * r, s * r * 0.8, jit(c, 0.02), 6, 3)
                       .T(x + rr * r * math.cos(a), ys1 + yy * r, z + rr * r * math.sin(a)))
    out.append(B(x - 1.42 * r, x + 1.42 * r, y1 - 0.4 * r, y1, z - 1.42 * r, z + 1.42 * r, jit(c)))
    return out


# ── Figures (stylised sculpture) ─────────────────────────────────────────────
def robed(h, c, arm="down", wings=False):
    """A standing robed figure facing +Z, feet at y = 0."""
    s = h / 3.3
    cd = tuple(np.asarray(c) * 0.92)
    out = [lathe([(0.55, 0.0), (0.58, 0.15), (0.48, 0.9), (0.4, 1.5), (0.38, 1.95), (0.45, 2.25), (0.42, 2.5),
                  (0.28, 2.68), (0.0, 2.72)], c, 10).S(s, s, s * 0.72)]
    out.append(limb((0, 2.62 * s, 0), (0, 2.85 * s, 0.02 * s), 0.1 * s, 0.09 * s, c, 6))
    out.append(ell(0.19, 0.24, 0.21, c, 8, 5).T(0, 3.03, 0.03).S(s))
    if arm == "up":
        out.append(limb((0.38 * s, 2.45 * s, 0), (0.6 * s, 3.3 * s, 0.2 * s), 0.1 * s, 0.08 * s, c, 6))
        out.append(ell(0.22, 0.22, 0.22, cd, 8, 5).T(0.62, 3.45, 0.22).S(s))
    else:
        out.append(limb((0.38 * s, 2.45 * s, 0), (0.45 * s, 1.8 * s, 0.3 * s), 0.1 * s, 0.08 * s, c, 6))
    out.append(limb((-0.38 * s, 2.45 * s, 0), (-0.45 * s, 1.85 * s, 0.3 * s), 0.1 * s, 0.08 * s, c, 6))
    if wings:
        for sx in (-1, 1):
            out.append(box(0.1 * s, 1.9 * s, 0.75 * s, cd).R(0, 0, sx * 0.45).T(sx * 0.42 * s, 1.95 * s, -0.35 * s))
            out.append(box(0.08 * s, 1.3 * s, 0.6 * s, cd).R(0, 0, sx * 0.9).T(sx * 0.55 * s, 2.0 * s, -0.42 * s))
    return merge(out)


def winged_victory(h, c):
    """A winged Victory with the wings raised behind her and a wreath held up."""
    return robed(h, c, arm="up", wings=True)


def group_allegory(h, c, seed):
    """A marble or bronze allegorical group: a central standing figure, a seated one and a crouching one."""
    r = np.random.default_rng(seed)
    out = [robed(h, c, arm="up" if seed % 2 else "down", wings=bool(seed % 3 == 0))]
    out.append(robed(h * 0.62, c).R(0, r.uniform(-0.6, 0.6), 0).S(1.15, 1, 1.1).T(-0.32 * h, 0, 0.12 * h))
    out.append(ell(0.2 * h, 0.14 * h, 0.17 * h, c, 9, 5).T(0.3 * h, 0.13 * h, 0.12 * h))      # crouching figure
    out.append(ell(0.08 * h, 0.08 * h, 0.08 * h, c, 7, 4).T(0.3 * h, 0.3 * h, 0.2 * h))
    out.append(ell(0.36 * h, 0.12 * h, 0.3 * h, c, 10, 4).T(0, 0.06 * h, 0))                    # rocky base
    return merge(out)


def horse(c, raise_leg=0):
    """A horse facing +Z standing on y = 0 (ears about 3.75 m, body 2.8 m long)."""
    out = [ell(0.47, 0.6, 1.4, c, 12, 7).T(0, 2.05, 0),
           ell(0.48, 0.62, 0.62, c, 9, 5).T(0, 2.12, 1.05),
           ell(0.5, 0.6, 0.6, c, 9, 5).T(0, 2.1, -1.08),
           tube([(0, 2.3, 1.25), (0, 2.85, 1.62), (0, 3.35, 1.85)], 0.3, c, 7),
           tube([(0, 3.55, 1.85), (0, 3.25, 2.28), (0, 2.95, 2.55)], 0.19, c, 7),
           ell(0.2, 0.24, 0.24, c, 7, 4).T(0, 3.5, 1.85),
           ell(0.16, 0.16, 0.18, c, 7, 4).T(0, 2.95, 2.55),
           tube([(0, 2.62, 1.12), (0, 3.15, 1.5), (0, 3.68, 1.72)], 0.11, c, 5),
           tube([(0, 2.3, -1.6), (0, 1.75, -1.95), (0, 1.0, -1.95)], 0.12, c, 6)]
    for sx in (-1, 1):
        out.append(cyl(0.06, 0.0, 0.28, c, 5).T(sx * 0.1, 3.7, 1.82))
        for zl, front in ((1.05, True), (-1.1, False)):
            xl = sx * 0.24
            if front and raise_leg == sx:
                pts = [(xl, 1.75, zl), (xl, 1.1, zl + 0.55), (xl, 0.8, zl + 0.25)]
            elif front:
                pts = [(xl, 1.75, zl), (xl, 0.95, zl + 0.05), (xl, 0.15, zl)]
            else:
                pts = [(xl, 1.8, zl), (xl, 1.0, zl - 0.25), (xl, 0.15, zl - 0.05)]
            out.append(tube(pts, 0.14, c, 6))
            out.append(cyl(0.13, 0.15, 0.16, c, 6).T(*pts[-1]).T(0, -0.15, 0))
    return merge(out)


def quadriga(c, cv):
    """Four horses abreast, the chariot and a winged Victory standing in it; facing +Z, base at y = 0 (11 m)."""
    out = []
    for i, x in enumerate((-2.6, -0.87, 0.87, 2.6)):
        out.append(horse(c, raise_leg=(-1 if i == 0 else 1 if i == 3 else 0)).S(1.45).R(0, (x / 2.6) * 0.1, 0).T(x, 0, 2.0))
    cz = -2.2
    out.append(cyl(1.3, 1.3, 1.5, c, 14).S(1, 1, 0.6).T(0, 0.6, cz))
    for s in (-1, 1):
        out.append(cyl(1.0, 1.0, 0.16, c, 14).R(0, 0, math.pi / 2).T(s * 1.45, 1.0, cz - 0.2))
    out.append(tube([(0, 1.2, cz + 0.8), (0, 2.0, 0.6), (0, 2.6, 2.4)], 0.09, c, 5))
    v = robed(7.2, cv, arm="up")
    out.append(v.T(0, 1.4, cz))
    for s in (-1, 1):                                     # the great wings, raised and spread behind her
        out.append(ell(0.12, 1.9, 0.75, cv, 8, 5).R(-0.35, 0, -s * 0.5).T(s * 1.5, 8.7, cz - 0.7))
        out.append(ell(0.1, 1.2, 0.55, cv, 7, 4).R(-0.3, 0, -s * 0.9).T(s * 1.15, 7.3, cz - 0.6))
    return merge(out)


def equestrian(c):
    """Victor Emmanuel II on horseback, facing +Z (12 m high, 10 m long)."""
    k = 2.75
    out = [horse(c, raise_leg=1).S(k)]
    # the rider: legs along the flanks, the body, the head under the plumed helmet
    y0 = 2.6 * k
    out.append(ell(0.42 * k, 0.55 * k, 0.32 * k, c, 9, 5).T(0, y0 + 0.75 * k, -0.15 * k))
    out.append(ell(0.36 * k, 0.32 * k, 0.3 * k, c, 9, 5).T(0, y0 + 0.2 * k, -0.15 * k))
    for sx in (-1, 1):
        out.append(tube([(sx * 0.42 * k, y0 + 0.2 * k, -0.1 * k), (sx * 0.5 * k, y0 - 0.35 * k, 0.15 * k),
                         (sx * 0.5 * k, y0 - 0.85 * k, 0.05 * k)], 0.12 * k, c, 6))
        out.append(tube([(sx * 0.35 * k, y0 + 1.1 * k, -0.15 * k), (sx * 0.45 * k, y0 + 0.65 * k, 0.15 * k),
                         (sx * 0.2 * k, y0 + 0.5 * k, 0.55 * k)], 0.09 * k, c, 6))
    out.append(ell(0.17 * k, 0.21 * k, 0.19 * k, c, 8, 5).T(0, y0 + 1.48 * k, -0.12 * k))
    out.append(cyl(0.2 * k, 0.16 * k, 0.22 * k, c, 8).T(0, y0 + 1.58 * k, -0.14 * k))
    out.append(ell(0.12 * k, 0.28 * k, 0.12 * k, c, 7, 4).T(0, y0 + 1.95 * k, -0.2 * k))          # the plume
    out.append(B(-0.45 * k, 0.45 * k, y0 + 0.6 * k, y0 + 1.15 * k, -0.6 * k, -0.35 * k, c))       # the cloak
    return merge(out)


# ── The lower parts: gate, stairs, Altar terrace, wings, fountains ──────────
def steps(x0, x1, za, zb, ya, yb, n, c, cheek=None):
    """n steps from (za, ya) up to (zb, yb), across x0..x1; each a block down to FOUND."""
    out = []
    for k in range(n):
        y = ya + (yb - ya) * (k + 1) / n
        z0 = za + (zb - za) * k / n
        z1 = zb
        out.append(B(x0, x1, FOUND if k == 0 else y - (yb - ya) / n - 0.05, y, min(z0, z1), max(z0, z1),
                     jit(PAVE if k % 2 else MARBLE, 0.006)))
    return out


def steps_x(xa, xb, z0, z1, ya, yb, n, c=None):
    """n steps along x from (xa, ya) up to (xb, yb)."""
    out = []
    for k in range(n):
        y = ya + (yb - ya) * (k + 1) / n
        x0 = xa + (xb - xa) * k / n
        out.append(B(min(x0, xb), max(x0, xb), y - (yb - ya) / n - 0.05, y, z0, z1, jit(PAVE if k % 2 else MARBLE, 0.006)))
    return out


def window(x, y0, y1, zf, side=1, w=1.6, pediment=True):
    out = [fquad(x - w / 2, x + w / 2, y0, y1, zf + 0.05 * side, WIN, side),
           B(x - w / 2 - 0.25, x + w / 2 + 0.25, y0 - 0.3, y0, *sorted((zf, zf + 0.25 * side)), jit(MARBLE)),
           B(x - w / 2 - 0.2, x + w / 2 + 0.2, y1, y1 + 0.35, *sorted((zf, zf + 0.2 * side)), jit(MARBLE))]
    if pediment:
        out.append(B(x - w / 2 - 0.35, x + w / 2 + 0.35, y1 + 0.35, y1 + 0.6, *sorted((zf, zf + 0.35 * side)), jit(MARBLE)))
    return out


def window_x(z, y0, y1, xf, side=1, w=1.6):
    xf = xf - 0.3 * side                         # sunk into the wall, so nothing hangs outside the outline
    return [xquad(z - w / 2, z + w / 2, y0, y1, xf + 0.05 * side, WIN, side),
            B(*sorted((xf, xf + 0.25 * side)), y0 - 0.3, y0, z - w / 2 - 0.25, z + w / 2 + 0.25, jit(MARBLE)),
            B(*sorted((xf, xf + 0.25 * side)), y1, y1 + 0.5, z - w / 2 - 0.3, z + w / 2 + 0.3, jit(MARBLE))]


def lower():
    stone, bronze, gilt, water, green = [], [], [], [], []
    # piazza level: the gate platform and the lawns in front of the curved walls
    stone.append(B(-23.6, 22.2, FOUND, 1.0, 81.0, 88.0, jit(PAVE)))
    for ring in (LAWN_L, LAWN_R):
        green.append(prism(ring, FOUND, 0.35, jit(LAWN, 0.03)))
        green.append(walls(offset(ring, 0.25), 0.0, 0.5, jit(MARBLE)))
    # the entrance gate: a bronze railing 40 m long between the two pedestals
    for k in range(int(38.0 / 0.32) + 1):
        x = -19.4 + 0.32 * k
        stone.append(B(x - 0.03, x + 0.03, 1.0, 3.4, 85.42, 85.48, IRON))
    for y in (1.35, 3.0):
        stone.append(B(-19.6, 19.6, y, y + 0.1, 85.35, 85.55, IRON))
    for x in (-6.5, 6.5):
        stone.append(B(x - 0.15, x + 0.15, 1.0, 3.9, 85.3, 85.6, IRON))
    # the pedestals of Il Pensiero and L'Azione and their gilded bronze groups (5 m)
    for s in (-1, 1):
        cx, cz = s * 22.0, 85.2
        stone.append(B(cx - 2.2, cx + 2.2, FOUND, 1.0, cz - 2.6, cz + 2.6, jit(MARBLE)))
        stone.append(B(cx - 1.9, cx + 1.9, 1.0, 6.8, cz - 2.3, cz + 2.3, jit(MARBLE)))
        stone.append(B(cx - 2.15, cx + 2.15, 6.8, 7.5, cz - 2.55, cz + 2.55, jit(MARBLE)))
        g = group_allegory(5.0, jit(BRONZE * 1.1 + GILT * 0.25, 0.02), 3 if s < 0 else 4)
        gilt.append(g.T(cx, 7.5, cz))
    # the entrance stairs, 38 m wide, from the platform (1 m) up to the Altar terrace (6 m)
    stone += steps(-19.4, 18.8, 81.0, 57.4, 1.0, Y_ALTAR, 30, PAVE)
    for s, x0 in ((-1, -21.2), (1, 18.8)):              # the cheek walls with their pedestals
        x1 = x0 + 2.0
        stone.append(B(x0, x1, FOUND, 2.2, 79.0, 82.6, jit(MARBLE)))
        for k in range(6):
            za, zb = 81.0 - k * 4.0, 81.0 - (k + 1) * 4.0
            ya = 1.0 + (Y_ALTAR - 1.0) * (k + 1) / 6 + 1.0
            stone.append(B(x0, x1, FOUND, ya, zb, za, jit(MARBLE)))
        stone.append(B(x0 - 0.3, x1 + 0.3, Y_ALTAR, Y_ALTAR + 3.2, 56.6, 59.6, jit(MARBLE)))
        stone.append(ell(1.1, 1.0, 1.7, jit(MARBLE), 9, 5).T((x0 + x1) / 2, Y_ALTAR + 4.0, 58.2))     # winged lion
        for sx in (-1, 1):
            stone.append(box(0.15, 1.2, 1.2, jit(MARBLE)).R(0, 0, sx * 0.6).T((x0 + x1) / 2 + sx * 0.6, Y_ALTAR + 4.3, 57.8))
    # the flagpoles at the top of the stairs (OSM: 27 m), bronze bases with Victories, flags flying outwards
    for s in (-1, 1):
        px, pz = s * 17.0, 55.6
        bronze.append(lathe([(1.4, 0), (1.4, 0.6), (1.0, 0.9), (0.9, 2.6), (1.1, 2.9), (0.6, 3.6), (0.35, 4.6), (0.2, 4.8)],
                            jit(BRONZE), 12).T(px, Y_ALTAR, pz))
        bronze.append(winged_victory(2.2, jit(BRONZE)).T(px, Y_ALTAR + 1.4, pz + 1.0))
        bronze.append(cyl(0.2, 0.11, 21.5, jit(BRONZE), 8).T(px, Y_ALTAR + 4.8, pz))
        gilt.append(sphere(0.3, GILT, 8, 5).T(px, Y_ALTAR + 26.5, pz))
        for i, col in enumerate(FLAG):
            xa, xb = px + s * (0.15 + 2.0 * i), px + s * (0.15 + 2.0 * (i + 1))
            fl = Mesh([(xa, 23.0, pz), (xb, 23.0 - 0.3 * (i + 1), pz + 0.25 * i), (xb, 27.0 - 0.2 * (i + 1), pz + 0.25 * i),
                       (xa, 27.0, pz)], [(0, 1, 2), (0, 2, 3)], col)
            stone.append(fl)
    # the Altar terrace (6 m) with its curved parapets towards the square
    stone.append(prism(TERR6, FOUND, Y_ALTAR, jit(MARBLE), top_c=PAVE))
    front = [p for p in TERR6 if p[1] > 48.5]
    left = [p for p in front if p[0] < -19.0]
    right = [p for p in front if p[0] > 18.0]
    stone += balustrade(sorted(left, key=lambda p: p[0]), Y_ALTAR)
    stone += balustrade(sorted(right, key=lambda p: p[0]), Y_ALTAR)
    # rusticated bands on the curved walls
    for k in range(1, 5):
        y = k * 1.2
        for pts in (left, right):
            pts = sorted(pts, key=lambda p: p[0])
            for a, b in zip(pts[:-1], pts[1:]):
                n = np.array([b[1] - a[1], -(b[0] - a[0])]); n /= np.linalg.norm(n)
                if n[1] < 0:
                    n = -n
                m = seg_box(a, b, y, y + 0.08, 0.12, MARBLE_D, out=0.0)
                if m is not None:
                    m.T(n[0] * 0.04, 0, n[1] * 0.04)
                    stone.append(m)
    # the wings above the fountains (9 m), their front walls, the pedestals and the four allegorical groups
    for ring, s in ((WING_L, -1), (WING_R, 1)):
        stone.append(prism(ring, FOUND, Y_WING, jit(MARBLE), top_c=PAVE))
        zf = 48.9
        xo = 56.9 if s < 0 else 55.6                 # outer side of the wing (OSM: −57.1 / +55.9)
        for k in range(1, 7):
            stone.append(B(s * 36.3, s * xo, k * 1.25, k * 1.25 + 0.08, zf - 0.1, zf + 0.06, MARBLE_D))
        stone.append(B(s * 35.9, s * xo, Y_WING - 0.8, Y_WING, zf - 0.4, zf + 0.4, jit(MARBLE)))       # cornice
        stone += balustrade([(s * 39.5, zf - 0.3), (s * 52.0, zf - 0.3)], Y_WING)
        stone += balustrade([(s * (xo - 0.3), zf - 0.3), (s * (xo - 0.3), 30.0)], Y_WING)
        for gx, seed in ((37.6, 5 + (s > 0) * 2), (xo - 2.6, 6 + (s > 0) * 2)):
            cx, cz = s * gx, 46.6
            stone.append(B(cx - 2.3, cx + 2.3, Y_WING, 12.6, cz - 2.5, cz + 2.5, jit(MARBLE)))
            stone.append(B(cx - 2.55, cx + 2.55, 12.6, 13.2, cz - 2.75, cz + 2.75, jit(MARBLE)))
            stone.append(group_allegory(6.0, jit(MARBLE), seed).T(cx, 13.2, cz))
        # the fountain: a half-round basin at the foot of the wing, the sea god's group against the wall
        cx = s * 45.8
        rim_out = [(cx + 8.4 * math.cos(a), 48.9 + 8.4 * math.sin(a)) for a in np.linspace(0, math.pi, 19)]
        rim_in = [(cx + 7.7 * math.cos(a), 48.9 + 7.7 * math.sin(a)) for a in np.linspace(math.pi, 0, 19)]
        stone.append(prism(rim_out + rim_in, FOUND, 0.9, jit(MARBLE)))
        water.append(cap(rim_in[::-1], 0.6, WATER))
        stone.append(prism([(cx + 7.7 * math.cos(a), 48.9 + 7.7 * math.sin(a)) for a in np.linspace(math.pi, 0, 19)][::-1],
                           FOUND, 0.0, jit(MARBLE_D)))
        stone.append(ell(4.6, 1.6, 2.8, jit(MARBLE_D, 0.02), 12, 6).T(cx, 0.6, 49.2))                  # the rocks
        stone.append(group_allegory(5.5, jit(MARBLE), 11 if s < 0 else 12).T(cx, 1.6, 50.3))
        stone.append(B(cx - 6.5, cx + 6.5, 1.0, 8.0, 48.6, 48.95, jit(MARBLE_D)))                      # the backdrop
    return stone, bronze, gilt, water, green


# ── The Altar of the Fatherland, the statue terrace, the side terraces ──────
def altar():
    stone, bronze, gilt = [], [], []
    # the terrace of the statue (20 m): its curved front is the Altar wall with the frieze of Angelo Zanelli
    stone.append(prism(TERR20, FOUND, Y_STAT, jit(MARBLE), top_c=PAVE))
    fr = [p for p in TERR20 if p[1] > 22.0]
    fr = sorted(fr, key=lambda p: p[0])
    for a, b in zip(fr[:-1], fr[1:]):
        a, b = np.asarray(a), np.asarray(b)
        n = np.array([b[1] - a[1], -(b[0] - a[0])]); n /= np.linalg.norm(n)
        if n[1] < 0:
            n = -n
        L = float(np.linalg.norm(b - a))
        # the relief frieze: two bands of figures (light and shade), a cornice above, the plinth below
        m = seg_box(a, b, Y_ALTAR, Y_ALTAR + 1.2, 0.5, jit(MARBLE), out=0.0)
        stone.append(m.T(n[0] * 0.25, 0, n[1] * 0.25))
        nf = max(2, int(L / 1.4))
        for k in range(nf):
            p = a + (b - a) * (k + 0.5) / nf + n * 0.15
            hh = 2.6 + 0.5 * rng.random()
            stone.append(ell(0.38, hh / 2, 0.28, jit(MARBLE * 0.96, 0.02), 6, 4).T(p[0], Y_ALTAR + 1.2 + hh / 2, p[1]))
        m = seg_box(a, b, Y_ALTAR + 5.4, Y_ALTAR + 6.2, 0.7, jit(MARBLE), out=0.0)
        stone.append(m.T(n[0] * 0.3, 0, n[1] * 0.3))
        m = seg_box(a, b, Y_STAT - 1.0, Y_STAT, 0.9, jit(MARBLE), out=0.0)
        stone.append(m.T(n[0] * 0.4, 0, n[1] * 0.4))
    stone += balustrade(fr, Y_STAT)
    # the aedicule of the goddess Roma in the middle, gilded ground, and the Tomb of the Unknown Soldier
    zc = 31.9
    stone.append(B(-4.0, 4.0, Y_ALTAR, Y_ALTAR + 10.2, zc - 0.5, zc + 0.9, jit(MARBLE)))
    gilt.append(fquad(-2.2, 2.2, Y_ALTAR + 1.6, Y_ALTAR + 8.0, zc + 0.92, GILT))
    stone.append(robed(5.2, jit(MARBLE)).T(0, Y_ALTAR + 1.8, zc + 1.2))
    for s in (-1, 1):
        stone.append(B(s * 2.4 - 0.45, s * 2.4 + 0.45, Y_ALTAR + 1.0, Y_ALTAR + 8.6, zc + 0.9, zc + 1.6, jit(MARBLE)))
    stone.append(Mesh([(-4.3, Y_ALTAR + 10.2, zc + 1.0), (4.3, Y_ALTAR + 10.2, zc + 1.0), (0, Y_ALTAR + 12.0, zc + 1.0)],
                      [(0, 1, 2)], jit(MARBLE)))
    stone.append(B(-4.3, 4.3, Y_ALTAR + 10.0, Y_ALTAR + 10.4, zc - 0.5, zc + 1.3, jit(MARBLE)))
    stone.append(B(-2.8, 2.8, Y_ALTAR, Y_ALTAR + 1.1, zc + 1.0, zc + 3.4, jit(MARBLE)))              # the tomb
    stone.append(B(-3.2, 3.2, Y_ALTAR, Y_ALTAR + 0.25, zc + 0.8, zc + 3.8, jit(MARBLE_D)))
    for s in (-1, 1):                                                                              # the two braziers
        bronze.append(lathe([(0.35, 0), (0.25, 0.3), (0.2, 1.3), (0.7, 1.6), (0.75, 1.75), (0, 1.75)], jit(BRONZE), 10)
                      .T(s * 4.6, Y_ALTAR, zc + 2.6))
    # the equestrian statue on its base (OSM: 20–25, 25–31, 31–34 m; bronze to 44 m)
    sx, sz = 0.0, 15.3
    stone.append(B(sx - 4.4, sx + 4.4, FOUND, 25.0, sz - 7.3, sz + 7.3, jit(MARBLE)))
    stone.append(B(sx - 4.7, sx + 4.7, Y_STAT, Y_STAT + 0.6, sz - 7.6, sz + 7.6, jit(MARBLE)))
    drum = [(sx + 3.3 * math.cos(a), sz + 3.6 + 3.3 * math.sin(a)) for a in np.linspace(0, math.pi, 10)] + \
           [(sx + 3.3 * math.cos(a), sz - 3.6 + 3.3 * math.sin(a)) for a in np.linspace(math.pi, 2 * math.pi, 10)]
    stone.append(prism(drum, 25.0, 31.0, jit(MARBLE)))
    stone.append(prism(offset(drum, 0.4), 30.8, 32.0, jit(MARBLE)))
    stone.append(prism(offset(drum, 0.2), 32.0, 33.2, jit(MARBLE)))
    stone.append(prism(offset(drum, -0.3), 33.2, 33.7, jit(MARBLE)))
    for k in range(14):                                       # the fourteen cities round the drum
        a = 2 * math.pi * (k + 0.5) / 14
        px, pz = 3.6 * math.cos(a), 3.6 * math.sin(a) * 2.1
        f = robed(3.4, jit(MARBLE)).R(0, math.atan2(px, pz / 2.1), 0)
        stone.append(f.T(sx + px, 25.8, sz + pz * 0.98))
    bronze.append(equestrian(jit(BRONZE)).T(sx, 33.7, sz - 0.3))
    # the side terraces: steps from the wings (9 m) up to 16 m, the 16 m landings, the flights to the statue (20 m)
    for ring, s in ((ST14_L, -1), (ST14_R, 1)):
        zs = [p[1] for p in ring]
        stone.append(prism(ring, FOUND, Y_WING, jit(MARBLE)))
        stone += steps_x_z(min(p[0] for p in ring), max(p[0] for p in ring), max(zs), min(zs), Y_WING, 16.0, 18)
    for ring in (T16_L, T16_R):
        stone.append(prism(ring, FOUND, 16.0, jit(MARBLE), top_c=PAVE))
    for ring, s in ((ST18_L, -1), (ST18_R, 1)):
        xs = [p[0] for p in ring]; zs = [p[1] for p in ring]
        stone.append(prism(ring, FOUND, 16.0, jit(MARBLE)))
        xo, xi = (min(xs), max(xs)) if s < 0 else (max(xs), min(xs))
        stone += steps_x(xo, xi, min(zs) + 0.3, max(zs) - 0.3, 16.0, Y_STAT, 14)
    # outer side walls of the wings and terraces with their windows
    for s in (-1, 1):
        xf = s * 57.0
        for z in (17.0, 25.0, 39.0):
            stone += window_x(z, 10.5 if z > 30 else 17.5, 13.0 if z > 30 else 20.0, xf, s)
    return stone, bronze, gilt


def steps_x_z(x0, x1, za, zb, ya, yb, n):
    """Like steps(), but every step a thin block (the flights stand on their own fill)."""
    out = []
    for k in range(n):
        y = ya + (yb - ya) * (k + 1) / n
        z0 = za + (zb - za) * k / n
        out.append(B(x0, x1, ya - 0.05, y, *sorted((z0, zb)), jit(PAVE if k % 2 else MARBLE, 0.006)))
    return out


# ── The upper body: the great terrace, the portico and the propylaea ────────
def upper():
    stone, shade, gilt, bronze = [], [], [], []
    stone.append(prism(BASE25, FOUND, Y_TOP, jit(MARBLE), top_c=PAVE))
    # the front of the upper terrace: cornice, windows of the side blocks, balustrade
    fr = [(-57.0, 13.7), (-36.0, 13.4), (-35.9, 5.3), (-16.7, 5.8), (16.9, 6.6), (33.8, 6.8), (33.8, 11.9), (55.9, 12.1)]
    stone += balustrade(fr, Y_TOP)
    for a, b in zip(fr[:-1], fr[1:]):
        n = np.array([b[1] - a[1], -(b[0] - a[0])]); n /= (np.linalg.norm(n) or 1)
        m = seg_box(a, b, Y_TOP - 1.4, Y_TOP, 1.0, jit(MARBLE), out=0.0)
        if m is not None:
            stone.append(m.T(-n[0] * 0.3, 0, -n[1] * 0.3))
    for s in (-1, 1):
        for x in (40.0, 46.5, 53.0):
            stone += window(s * x, 17.5, 21.5, 13.0 + 0.6, 1)
        # the side blocks in front of the outer wings (OSM: front at z 4.4 west / 8.0 east, step out at x 63.1 / 64.1)
        zf, xs, zs, xo = (4.4, 63.1, -20.9, 75.8) if s < 0 else (8.0, 64.1, -15.9, 69.8)
        for x in (58.5, 61.5):
            stone += window(s * x, 11.0, 15.0, zf, 1, pediment=False)
            stone += window(s * x, 17.0, 21.0, zf, 1)
        stone.append(B(s * 57.0, s * xs, Y_TOP - 1.4, Y_TOP, zf - 0.9, zf + 0.1, jit(MARBLE)))
        stone += balustrade([(s * 57.0, zf - 0.4), (s * (xs - 0.4), zf - 0.4), (s * (xs - 0.4), zs + 0.4),
                             (s * (xo - 0.4), zs + 0.4), (s * (xo - 0.4), -44.0)], Y_TOP)
        for z in (-25.0, -31.0, -37.0) + ((-50.0,) if s > 0 else ()):
            for y0 in (5.0, 11.5, 18.0):
                stone += window_x(z, y0, y0 + 3.2, s * xo, s)
        for z in (zs + 6.0, zf - 4.0):
            stone += window_x(z, 17.0, 20.5, s * xs, s)
    # the stairs from the statue terrace (20 m) up to the great terrace (26 m), behind the statue
    stone += steps_x_z(-16.0, 16.0, 11.5, 5.8, Y_STAT, Y_TOP, 16)
    # the podium of the portico and its floor (26 → 35.5 m)
    stone.append(prism(PORT_POD, Y_TOP - 1.0, Y_FLOOR, jit(MARBLE), top_c=PAVE))
    pf = sorted([p for p in PORT_POD if p[1] > -29.5], key=lambda p: p[0])
    for a, b in zip(pf[:-1], pf[1:]):
        for y, w in ((Y_TOP + 0.6, 0.5), (Y_FLOOR - 1.2, 0.6)):
            m = seg_box(a, b, y, y + (0.6 if y < 30 else 1.2), w, jit(MARBLE), out=0.0)
            if m is not None:
                stone.append(m)
    stone += balustrade(pf, Y_FLOOR)
    for a, b in zip(pf[:-1], pf[1:]):
        a, b = np.asarray(a), np.asarray(b)
        n = np.array([b[1] - a[1], -(b[0] - a[0])]); n /= np.linalg.norm(n)
        if n[1] < 0:
            n = -n
        L = float(np.linalg.norm(b - a))
        for k in range(max(1, int(L / 4.5))):
            t0, t1 = (k + 0.15) / max(1, int(L / 4.5)), (k + 0.85) / max(1, int(L / 4.5))
            q0, q1 = a + (b - a) * t0 + n * 0.04, a + (b - a) * t1 + n * 0.04
            stone.append(Mesh([(q0[0], 28.0, q0[1]), (q1[0], 28.0, q1[1]), (q1[0], 33.2, q1[1]), (q0[0], 33.2, q0[1])],
                              [(0, 2, 1), (0, 3, 2)], jit(MARBLE_D)))
    # the 16 Corinthian columns on the arc (35.5 → 51 m)
    angs = [ARC_STEP * (k + 0.5) for k in range(8)]
    angs = [-a for a in angs[::-1]] + angs
    cols = [arc_pt(ARC_R, a) for a in angs]
    for x, z in cols:
        stone += corinthian(x, z, Y_FLOOR, Y_CAPT)
    # the back wall of the portico, with its gilded lunettes, the coffered ceiling in deep shade
    xb = 34.5
    back = [arc_pt(ARC_R + 5.0, a) for a in np.linspace(-math.asin(xb / (ARC_R + 5.0)), math.asin(xb / (ARC_R + 5.0)), 17)]
    ring = back + [(xb, -42.4), (-xb, -42.4)]
    shade.append(prism(ring, Y_FLOOR, Y_CAPT, jit(SHADE)))
    for a in angs:
        if abs(a) > math.asin((xb - 1.0) / (ARC_R + 5.0)):
            continue
        p = np.array(arc_pt(ARC_R + 4.95, a))
        n = np.array([-math.sin(a), math.cos(a)])
        t = np.array([math.cos(a), math.sin(a)])
        q0, q1 = p - t * 1.4 + n * 0.0, p + t * 1.4
        gilt.append(Mesh([(q0[0], 46.5, q0[1]), (q1[0], 46.5, q1[1]), (q1[0], 50.5, q1[1]), (q0[0], 50.5, q0[1])],
                         [(0, 2, 1), (0, 3, 2)], MOSAIC))
        q0, q1 = p - t * 1.1, p + t * 1.1
        stone.append(Mesh([(q0[0], 37.0, q0[1]), (q1[0], 37.0, q1[1]), (q1[0], 44.5, q1[1]), (q0[0], 44.5, q0[1])],
                          [(0, 2, 1), (0, 3, 2)], jit(SHADE * 1.25)))
    # entablature, the frieze, the cornice, the attic with the statues of the regions, the crest
    def arc_ring(rf, back_z=-42.4, n=33):
        a1 = math.asin(xb / rf)
        f = [arc_pt(rf, a) for a in np.linspace(-a1, a1, n)]
        return f + [(xb, back_z), (-xb, back_z)]
    stone.append(prism(arc_ring(ARC_R - 0.75), Y_CAPT, 52.3, jit(MARBLE)))
    shade.append(cap(arc_ring(ARC_R + 5.0)[:-2][::-1] + [arc_pt(ARC_R - 0.75, a) for a in
                     np.linspace(-math.asin(xb / (ARC_R - 0.75)), math.asin(xb / (ARC_R - 0.75)), 17)],
                     Y_CAPT - 0.02, MOSAIC * 0.8, up=False))
    stone.append(prism(arc_ring(ARC_R - 0.65), 52.3, 53.8, jit(MARBLE * 0.98)))
    stone.append(prism(arc_ring(ARC_R - 1.6), 53.8, Y_ENT, jit(MARBLE)))
    stone.append(prism(arc_ring(ARC_R + 0.9), Y_ENT, Y_ATT - 0.7, jit(MARBLE), top_c=PAVE))
    stone.append(prism(arc_ring(ARC_R + 0.4), Y_ATT - 0.7, Y_ATT, jit(MARBLE), top_c=PAVE))
    for k in range(len(angs) - 1):                                  # attic panels between the statues
        a = (angs[k] + angs[k + 1]) / 2
        p = np.array(arc_pt(ARC_R + 0.85, a)); t = np.array([math.cos(a), math.sin(a)])
        q0, q1 = p - t * 1.3, p + t * 1.3
        stone.append(Mesh([(q0[0], 56.3, q0[1]), (q1[0], 56.3, q1[1]), (q1[0], 59.8, q1[1]), (q0[0], 59.8, q0[1])],
                          [(0, 2, 1), (0, 3, 2)], jit(MARBLE_D)))
    for a in angs:                                                  # the 16 statues of the regions (5 m)
        x, z = arc_pt(ARC_R - 0.2, a)
        stone.append(B(x - 0.8, x + 0.8, Y_ENT, Y_ENT + 0.7, z - 0.8, z + 0.8, jit(MARBLE)))
        stone.append(robed(4.6, jit(MARBLE)).R(0, -a, 0).T(x, Y_ENT + 0.7, z))
    for a in np.linspace(-math.asin(33.5 / ARC_R), math.asin(33.5 / ARC_R), 30):   # the crest of palmettes
        x, z = arc_pt(ARC_R + 0.6, a)
        stone.append(cyl(0.35, 0.0, 0.9, jit(MARBLE), 5).T(x, Y_ATT, z))
    # the back of the portico (towards the Capitol): windows of the museum in the attic and below
    for x in np.linspace(-30.0, 30.0, 13):
        stone += window(x, 54.0, 57.5, -42.4, -1, w=1.4, pediment=False)
        stone += window(x, 40.0, 45.0, -42.4, -1, w=1.6)
        stone += window(x, 29.0, 33.0, -42.4, -1, w=1.6, pediment=False)
    # the propylaea
    for s in (-1, 1):
        st, sh, gi, br = propylaeum()
        if s < 0:
            st, sh, gi, br = [mirror_x(m) for m in st], [mirror_x(m) for m in sh], [mirror_x(m) for m in gi], [mirror_x(m) for m in br]
        stone += st; shade += sh; gilt += gi; bronze += br
    # the quadrigae: Unity of the Fatherland (left, −X) and Freedom of the Citizens (right, +X), facing outwards
    for s in (-1, 1):
        q = quadriga(jit(BRONZE), jit(BRONZE * 1.05)).R(0, s * math.radians(65), 0)
        bronze.append(q.T(s * PCX, Y_PTOP + 0.4, PCZ))
    return stone, shade, gilt, bronze


def propylaeum():
    """The right propylaeum (+X): podium, porch with pediment, columned hall, attic, stepped crown."""
    stone, shade, gilt, bronze = [], [], [], []
    stone.append(B(PX0, PX1, Y_TOP - 1.0, Y_FLOOR, PZ0, PZ1, jit(MARBLE)))
    stone.append(B(36.8, 54.6, Y_TOP - 1.0, Y_FLOOR, PZ1 - 0.1, PORCH_Z, jit(MARBLE)))
    stone.append(B(PX0, PX1, Y_FLOOR - 1.0, Y_FLOOR, PZ0 - 0.2, PZ1, jit(MARBLE), ).T(0, 0, 0))
    # the stairs up from the great terrace (26 m) to the porch (35.5 m), between two cheek walls
    stone += steps_x_z(39.4, 52.0, 2.6, PORCH_Z, Y_TOP, Y_FLOOR, 40)
    for x0, x1 in ((36.8, 39.4), (52.0, 54.6)):
        stone.append(B(x0, x1, Y_TOP - 1.0, 30.0, -12.3, -3.4, jit(MARBLE)))
        stone.append(B(x0 - 0.1, x1 + 0.1, 29.6, 30.2, -12.4, -3.3, jit(MARBLE)))
        stone.append(B(x0, x1, 30.0, Y_FLOOR + 1.0, -12.3, -7.0, jit(MARBLE)))
    # the Victory columns on the cheek walls (OSM: pedestal 30–35 m, column 35–45 m), gilded Victories
    for x in (38.1, 53.2):
        z = -4.5
        stone.append(B(x - 0.9, x + 0.9, 30.2, 34.0, z - 0.9, z + 0.9, jit(MARBLE)))
        stone.append(B(x - 1.05, x + 1.05, 34.0, 34.5, z - 1.05, z + 1.05, jit(MARBLE)))
        stone.append(cyl(0.45, 0.38, 9.0, jit(MARBLE), 10).T(x, 34.5, z))
        stone.append(B(x - 0.6, x + 0.6, 43.5, 44.0, z - 0.6, z + 0.6, jit(MARBLE)))
        gilt.append(winged_victory(2.8, GILT).R(0, -0.6 if x < 45 else 0.6, 0).T(x, 44.0, z))
    # the columns: porch (2 × 2), the outer side (4) and the back (3), corner piers and the wall to the portico
    for x, z in ((42.3, -13.6), (49.1, -13.6), (42.3, -18.9), (49.1, -18.9),
                 (54.6, -22.6), (54.6, -26.9), (54.6, -31.2), (54.6, -35.6), (40.8, -40.9), (45.3, -40.9), (49.8, -40.9)):
        stone += corinthian(x, z, Y_FLOOR, Y_CAPT)
    for x0, x1, z0, z1 in ((36.8, 38.6, -20.7, -12.3), (52.6, 54.6, -20.7, -12.3), (52.4, 56.2, -42.9, -38.6),
                           (52.4, 56.2, -21.6, -19.9)):
        stone.append(B(x0, x1, Y_FLOOR, Y_CAPT, z0, z1, jit(MARBLE)))
        stone.append(B(x0 - 0.15, x1 + 0.15, Y_CAPT - 1.0, Y_CAPT, z0 - 0.15, z1 + 0.15, jit(MARBLE)))
    stone.append(B(PX0, 38.4, Y_FLOOR, Y_CAPT, PZ0, PZ1, jit(MARBLE)))                 # the wall to the portico
    shade.append(xquad(PZ0 + 1.5, PZ1 - 1.5, Y_FLOOR + 1.0, Y_CAPT - 1.5, 38.45, SHADE * 1.25, 1))
    # the entablature over the hall and the porch, its frieze with the inscription
    stone.append(B(PX0, 56.0, Y_CAPT, 52.3, PZ0 + 0.3, PORCH_Z + 0.2, jit(MARBLE)))
    stone.append(B(PX0, 55.9, 52.3, 53.8, PZ0 + 0.35, PORCH_Z + 0.15, jit(MARBLE * 0.98)))
    stone.append(B(PX0, 56.6, 53.8, Y_ENT, PZ0 - 0.3, PORCH_Z + 0.8, jit(MARBLE)))
    shade.append(fquad(39.5, 51.5, 52.6, 53.5, PORCH_Z + 0.17, SHADE * 1.2))          # the inscription
    shade.append(cap([(38.6, PZ0 + 1.0), (52.4, PZ0 + 1.0), (52.4, PORCH_Z - 0.3), (38.6, PORCH_Z - 0.3)],
                     Y_CAPT - 0.02, MOSAIC * 0.75, up=False))
    # the pediment of the porch and its gabled roof, the group in the tympanum
    xa, xb2, apex = 36.6, 54.8, Y_ENT + 4.0
    xm = (xa + xb2) / 2
    tri_f = Mesh([(xa, Y_ENT, PORCH_Z + 0.6), (xb2, Y_ENT, PORCH_Z + 0.6), (xm, apex, PORCH_Z + 0.6)], [(0, 1, 2)], jit(MARBLE))
    stone.append(tri_f)
    for z0, z1 in ((PORCH_Z + 0.6, PZ1 - 0.5),):
        for sx, xe in ((-1, xa), (1, xb2)):
            q = Mesh([(xe, Y_ENT, z0), (xm, apex, z0), (xm, apex, z1), (xe, Y_ENT, z1)],
                     [(0, 1, 2), (0, 2, 3)] if sx < 0 else [(0, 2, 1), (0, 3, 2)], jit(MARBLE * 0.97))
            stone.append(q)
    for k in range(5):
        u = (k - 2) / 2.6
        hh = 2.6 * (1 - abs(u) * 0.8)
        stone.append(ell(0.6, hh / 2, 0.35, jit(MARBLE * 0.95, 0.02), 7, 4).T(xm + u * 6.0, Y_ENT + hh / 2 + 0.1, PORCH_Z + 0.7))
    for sx, xe in ((-1, xa), (1, xb2)):                      # raking cornices
        stone.append(tube([(xe - sx * 0.2, Y_ENT + 0.1, PORCH_Z + 0.75), (xm, apex + 0.25, PORCH_Z + 0.75)], 0.28, jit(MARBLE), 5))
    stone.append(sphere(0.6, jit(MARBLE), 8, 5).T(xm, apex + 0.6, PORCH_Z + 0.6))
    # the attic block (55 → 64 m): a frieze with roundels and garlands, the great cornice
    stone.append(B(PX0, 56.0, Y_ENT, Y_PATT - 1.4, PZ0 + 0.1, PZ1, jit(MARBLE)))
    stone.append(B(PX0 - 0.2, 56.3, Y_ENT + 0.0, Y_ENT + 0.6, PZ0 - 0.1, PZ1 + 0.2, jit(MARBLE)))
    stone.append(B(PX0 - 0.6, 56.8, Y_PATT - 1.4, Y_PATT, PZ0 - 0.5, PZ1 + 0.5, jit(MARBLE)))
    for zf, sd in ((PZ1, 1), (PZ0 + 0.1, -1)):
        for x in np.linspace(37.5, 53.4, 5):
            stone.append(cyl(0.9, 0.9, 0.25, jit(MARBLE_D), 12).R(math.pi / 2, 0, 0).T(x, 59.8, zf + (0.25 if sd > 0 else 0)))
        stone.append(fquad(PX0, 56.0, 61.3, 61.6, zf + 0.03 * sd, MARBLE_D, sd))
    for x in (56.0,):
        for z in np.linspace(-40.5, -22.9, 5):
            stone.append(cyl(0.9, 0.9, 0.25, jit(MARBLE_D), 12).R(0, 0, -math.pi / 2).T(x + 0.25, 59.8, z))
    # the stepped crown (OSM: four tiers 19.4, 15.3, 12.0 and 8.7 m square) and the plinth of the quadriga
    for k, (w, y0, y1) in enumerate(((19.4, Y_PATT, 65.5), (15.3, 65.5, 67.0), (12.0, 67.0, 68.5), (8.7, 68.5, Y_PTOP))):
        stone.append(B(PCX - w / 2, PCX + w / 2, y0, y1, PCZ - w / 2, PCZ + w / 2, jit(MARBLE, 0.008)))
    stone.append(B(PCX - 3.6, PCX + 3.6, Y_PTOP, Y_PTOP + 0.4, PCZ - 4.0, PCZ + 4.0, jit(MARBLE_D)))
    return stone, shade, gilt, bronze


def main():
    out = ROOT / "models" / "Q506234"
    out.mkdir(parents=True, exist_ok=True)
    st1, br1, gi1, water, green = lower()
    st2, br2, gi2 = altar()
    st3, sh3, gi3, br3 = upper()
    marble = merge(st1 + st2 + st3)
    shade = merge(sh3)
    bronze = merge(br1 + br2 + br3)
    gilt = merge(gi1 + gi2 + gi3)
    parts = [("vittoriano", marble), ("portico_shade", shade), ("bronzes", bronze, {"material": "bronze"}),
             ("gilding", gilt, {"material": "gilt"}), ("fountains_water", merge(water), {"material": "glass"}),
             ("lawns", merge(green))]
    tris, size = write_glb(out / "model.glb", parts, roughness=0.85,
                           materials={"bronze": {"metallic": 0.5, "roughness": 0.5}, "gilt": METAL, "glass": GLASS})
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, "
          f"y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}")


if __name__ == "__main__":
    main()
