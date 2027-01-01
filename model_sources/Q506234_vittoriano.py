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
- The terraces of the Altar and of the wings (7.6 and 9.7 m), the parapets, the Altar frieze (13.4-17.9 m), the plinth
  of the quadrigae (69 m) and the flagpoles (31 m) were measured again on the same photo.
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
import archkit as A  # noqa: E402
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

Y_ALTAR = 7.6       # terrace of the Altar of the Fatherland
Y_WING = 9.7        # the wings above the fountains
Y_STAT = 20.0       # terrace of the equestrian statue (top of the Altar wall)
Y_TOP = 26.0        # the great upper terrace in front of the portico
Y_FLOOR = 35.5      # floor of the portico and of the propylaea
Y_CAPT = 51.0       # top of the capitals
Y_ENT = 55.0        # top of the entablature
Y_ATT = 61.5        # top of the portico attic
Y_PATT = 64.0       # top of the propylaea attic
Y_PTOP = 69.0       # top of the stepped crowns of the propylaea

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


# ── The bronze horses ────────────────────────────────────────────────────────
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
# ── Building with archkit ────────────────────────────────────────────────────
W, LT, MD, SOOT = MARBLE, np.minimum(MARBLE * 1.05, 1), MARBLE * 0.93, MARBLE * 0.62
DARK = (0.13, 0.13, 0.14)
RED, OCHRE = np.array((0.50, 0.37, 0.31)), np.array((0.64, 0.56, 0.44))
IRONC = (0.13, 0.13, 0.13)


def mirrored(fn):
    """Draw fn() and its reflection in the axis of the monument."""
    n0 = {k: len(v[0]) for k, v in A.D.items()}
    fn()
    for k, (V, F, C) in A.D.items():
        for i in range(n0.get(k, 0), len(V)):
            V.append(np.asarray(V[i]) * (-1, 1, 1)); F.append(np.asarray(F[i])[:, ::-1]); C.append(C[i])


def run(prof, cs, u0, u1, w=0.0):
    """Mouldings along a straight wall [(projection, y)]."""
    for i, ((wa, ya), (wb, yb)) in enumerate(zip(prof, prof[1:])):
        c = cs[i % len(cs)] if isinstance(cs, list) else cs
        A.add("stone", [(u0, ya, w + wa), (u1, ya, w + wa), (u1, yb, w + wb), (u0, yb, w + wb)], c, (0, -(wb - wa), yb - ya + 1e-4))


def parapet(L, y, h=1.5, w=0.0, step=2.7):
    """The pierced parapets: square dies, rails and panels with rings."""
    n = max(1, int(round(L / step))); g = L / n
    A.bx("stone", -L / 2, L / 2, y, y + 0.25, w - 0.42, w + 0.04, W, "zZY"); A.bx("stone", -L / 2, L / 2, y + h - 0.2, y + h, w - 0.46, w + 0.08, LT, "zZYy")
    for i in range(n + 1):
        u = -L / 2 + i * g; e = 0.3 if 0 < i < n else 0.45
        A.bx("stone", max(u - e, -L / 2 - 0.02), min(u + e, L / 2 + 0.02), y, y + h + 0.12, w - 0.5, w + 0.1, LT, "xXzZY")
    A.rect("stone", -L / 2, L / 2, y + 0.25, y + h - 0.2, SOOT * 1.15, w - 0.12)
    with A.at(180, 0, w - 0.3):
        A.rect("stone", -L / 2, L / 2, y + 0.25, y + h - 0.2, MD, 0)
    m = max(1, int((g - 0.6) / 0.8)); q = (g - 0.6) / m
    for i in range(n):
        for k in range(m):
            A.ring("stone", -L / 2 + i * g + 0.3 + (k + 0.5) * q, y + h / 2 + 0.02, 0.17, min(0.5 * q, h / 2 - 0.2), W, w - 0.05, 6)


def flight(u0, u1, w0, w1, ya, yb, n, base=None, ends="xX"):
    """n steps rising from (w0, ya) to (w1, yb), w1 < w0; base = how far down its sides go."""
    d, h = (w1 - w0) / n, (yb - ya) / n
    for k in range(n):
        y, w = ya + (k + 1) * h, w0 + k * d
        A.rect("stone", u0, u1, y - h, y, MD * 0.93, w)
        A.add("suelo", [(u0, y, w), (u1, y, w), (u1, y, w + d), (u0, y, w + d)], LT, (0, 1, 0))
        if base is not None:
            for u, e, nx in ((u0, "x", -1), (u1, "X", 1)):
                if e in ends:
                    A.add("stone", [(u, base, w), (u, y, w), (u, y, w + d), (u, base, w + d)], MD, (nx, 0, 0))


def solid(ring, y0, y1, c=None, lid=PAVE):
    A.mesh("stone", walls(ring, y0, y1, tuple(W if c is None else c)))
    if lid is not None:
        A.deck("suelo", ring, y1, tuple(lid))


def grooves(L, y0, y1, step=1.25, w=0.0):
    for y in np.arange(y0, y1, step):
        A.rect("stone", -L / 2, L / 2, y, y + 0.09, SOOT, w + 0.015)


def sash(o, d=0.45, ped=0, c=None):
    """A window in its frame; ped: 0 plain, 1 gable, 2 segment."""
    u, wd, a, b, _ = o
    A.recess("stone", o, d, MD * 0.85, DARK, 0.0, pmat="glass")
    A.band("stone", o, 0.26, LT, 0.12)
    A.bx("stone", u - wd / 2 - 0.45, u + wd / 2 + 0.45, a - 0.34, a, 0, 0.32, LT, "xXZYy")
    A.bx("stone", u - wd / 2 - 0.42, u + wd / 2 + 0.42, b + 0.26, b + 0.55, 0, 0.36, LT, "xXZYy")
    for y in (a + (b - a) * 0.35, a + (b - a) * 0.68):
        A.rect("hierro", u - wd / 2, u + wd / 2, y - 0.04, y + 0.04, (0.30, 0.27, 0.23), -d + 0.04)
    A.rect("hierro", u - 0.04, u + 0.04, a, b, (0.30, 0.27, 0.23), -d + 0.04)
    if ped:
        e = wd / 2 + 0.55
        P = [(u - e, b + 0.55), (u + e, b + 0.55), (u, b + 0.55 + 0.42 * e)] if ped == 1 else [(u + e * math.cos(t), b + 0.55 + 0.45 * e * math.sin(t)) for t in np.linspace(0, math.pi, 8)]
        A.slab("stone", P, 0, 0.4, LT)


def group(mat, x, y, z, h, c, seed, wings=0.0, ang=0.0):
    """An allegorical group: the leading figure on a rock, one kneeling, one seated, drapery between them."""
    c = np.asarray(c, float)
    with A.at(ang, x, z, y):
        A.boulder(mat, 0, 0.03 * h, 0, 0.3 * h, c * 0.93, seed, 8, (1.05, 0.4, 0.85))
        A.figure(mat, 0, 0.1 * h, 0, 0.92 * h, c, 0, 6, la=((0.24, 0.8, 0.05), (0.27, 1.04, 0.08)), ra=((-0.22, 0.62, 0.08), (-0.2, 0.46, 0.18)), ll=((0.12, 0.33, 0.12), (0.14, 0.1, 0.1)), rl=((-0.09, 0.28, 0.0), (-0.12, 0.03, -0.06)), robe=seed % 2 == 0, wings=wings, seg=6)
        A.figure(mat, -0.3 * h, 0.02 * h, 0.08 * h, 0.66 * h, c * 0.97, -25, -16, ra=((-0.22, 0.6, 0.1), (-0.3, 0.44, 0.2)), la=((0.2, 0.82, 0.08), (0.3, 0.98, 0.05)), ll=((0.1, 0.36, 0.2), (0.12, 0.08, 0.16)), rl=((-0.14, 0.2, 0.1), (-0.3, 0.06, -0.05)), seg=5)
        A.figure(mat, 0.32 * h, 0.0, 0.1 * h, 0.56 * h, c * 0.97, 25, 14, robe=True, la=((0.22, 0.6, 0.1), (0.24, 0.42, 0.2)), ra=((-0.2, 0.8, 0.08), (-0.3, 0.96, 0.05)), seg=5)
        A.skin(mat, [(-0.16 * h, 0.76 * h, -0.08 * h), (-0.28 * h, 0.56 * h, -0.1 * h), (-0.2 * h, 0.3 * h, -0.08 * h), (0.1 * h, 0.2 * h, -0.08 * h)], [0.03 * h, 0.09 * h, 0.12 * h, 0.1 * h], c * 0.9, 7, k=0.5, pleat=0.2)


def lion(x, y, z, L, c, ang=0):
    """A winged lion lying on its plinth."""
    with A.at(ang, x, z, y):
        A.skin("marmol", [(0, 0.24 * L, -0.42 * L), (0, 0.27 * L, -0.2 * L), (0, 0.29 * L, 0.1 * L), (0, 0.42 * L, 0.28 * L)], [0.13 * L, 0.16 * L, 0.17 * L, 0.15 * L], c, 9)
        A.ball("marmol", 0, 0.52 * L, 0.3 * L, 0.17 * L, np.asarray(c) * 0.94, 9, (1, 1.1, 0.8)); A.ball("marmol", 0, 0.52 * L, 0.42 * L, 0.09 * L, c, 7)
        for q in (-1, 1):
            A.limb("marmol", (q * 0.12 * L, 0.2 * L, 0.2 * L), (q * 0.13 * L, 0.05 * L, 0.55 * L), 0.07 * L, 0.05 * L, c, 6)
            A.limb("marmol", (q * 0.15 * L, 0.2 * L, -0.32 * L), (q * 0.18 * L, 0.05 * L, -0.12 * L), 0.12 * L, 0.05 * L, c, 6)
            for k in range(3):
                P = [(q * 0.12 * L, 0.36 * L, 0.12 * L), (q * (0.2 + 0.03 * k) * L, (0.78 - 0.14 * k) * L, (-0.12 - 0.12 * k) * L), (q * (0.18 + 0.03 * k) * L, (0.52 - 0.1 * k) * L, (-0.3 - 0.06 * k) * L)]
                A.add("marmol", P, np.asarray(c) * (1 - 0.06 * k), (q, 0, 0)); A.add("marmol", P, np.asarray(c) * 0.85, (-q, 0, 0))


def pedestal(x, z, a, b, y0, y1, c=None):
    """A square pier with base, sunk panel and cap (half sizes a, b)."""
    with A.at(0, x, z):
        A.bx("stone", -a - 0.3, a + 0.3, y0, y0 + 0.8, -b - 0.3, b + 0.3, W, "xXzZY"); A.bx("stone", -a, a, y0 + 0.8, y1 - 0.7, -b, b, W, "xXzZ")
        A.bx("stone", -a - 0.15, a + 0.15, y1 - 0.7, y1 - 0.4, -b - 0.15, b + 0.15, MD, "xXzZYy"); A.bx("stone", -a - 0.4, a + 0.4, y1 - 0.4, y1, -b - 0.4, b + 0.4, LT, "xXzZYy")
        for ang, p, q in ((0, a, b), (90, b, a), (180, a, b), (270, b, a)):
            with A.at(ang):
                if y1 - y0 > 2.6:
                    A.band("stone", A.op(0, 2 * p - 1.0, y0 + 1.3, y1 - 1.2, 0), 0.18, SOOT * 1.15, q + 0.02, True)


# ── The square, the gate and the great stairs ────────────────────────────────
def lower():
    solid([(-23.6, 88.0), (22.2, 88.0), (22.2, 81.0), (-23.6, 81.0)], FOUND, 1.0)
    for ring in (LAWN_L, LAWN_R):
        A.mesh("stone", walls(offset(ring, 0.3), FOUND, 0.5, tuple(W))); A.deck("stone", offset(ring, 0.3), 0.5, tuple(LT), [ring])
        A.deck("jardin", ring, 0.42, tuple(LAWN))
        P = offset(ring, -1.6)
        for i, (a, b, L) in enumerate(A.sides(P)):                       # low hedges and flower beds along the kerb
            with A.side(a, b):
                A.bx("jardin", -L / 2, L / 2, 0.42, 1.1, -0.8, 0.0, (0.20, 0.33, 0.14), "xXzZY")
    # the entrance gate: a bronze railing 40 m long between the two pedestals
    with A.at(0, -0.3, 85.45):
        for k in range(121):
            u = -19.2 + 0.32 * k; p = k % 15 == 0; t = 0.12 if p else 0.035
            A.bx("hierro", u - t, u + t, 1.0, 4.1 if p else 3.4, -t, t, IRONC, "xXzZ")
        for y in (1.3, 1.9, 3.0):
            A.bx("hierro", -19.2, 19.2, y, y + 0.1, -0.06, 0.06, IRONC, "zZYy")
    for s in (-1, 1):                                                     # Thought and Action
        pedestal(s * 22.0, 85.2, 1.9, 2.3, FOUND + 4.0, 8.2)
        A.bx("stone", s * 22 - 2.4, s * 22 + 2.4, FOUND, 0.4, 82.6, 87.8, MD)
        group("bronce", s * 22.0, 8.2, 85.2, 5.6, BRONZE * 1.3 + 0.03, 3 if s < 0 else 4, 0.75 if s < 0 else 0.55, 0)
    flight(-19.4, 18.8, 81.0, 57.4, 1.0, Y_ALTAR, 36)
    for s, x0 in ((-1, -21.4), (1, 18.8)):                              # the cheek walls and the winged lions
        x1 = x0 + 2.0
        for k in range(6):
            zb, za = 81.0 - (k + 1) * 4.0, 81.0 - k * 4.0
            y = 1.0 + (Y_ALTAR - 1.0) * (k + 1) / 6 + 0.9
            A.bx("stone", x0, x1, FOUND, y - 0.22, zb, za, W, "xXZ"); A.bx("stone", x0 - 0.12, x1 + 0.12, y - 0.22, y, zb, za + 0.12, LT, "xXZYy")
        pedestal((x0 + x1) / 2, 81.6, 1.15, 1.6, 0.0, 4.2); lion((x0 + x1) / 2, 4.2, 81.4, 3.4, LT)
    for s in (-1, 1):                                                     # the flagpoles: stone pier, bronze ship's prow with Victories, mast
        x, z = s * 16.6, 55.4
        pedestal(x, z, 1.4, 1.4, Y_ALTAR, 10.4)
        with A.at(0, x, z, 10.4):
            A.lat("bronce", [(1.35, 0), (1.35, 0.4), (0.95, 0.7), (0.8, 1.9), (1.05, 2.2), (0.55, 2.7), (0.4, 3.6), (0.24, 4.0), (0.12, 20.4), (0, 20.4)], BRONZE, 10)
            for a in (0, 90, 180, 270):
                with A.at(a):
                    A.figure("bronce", 0, 0.6, 0.95, 2.1, BRONZE * 1.1, 0, robe=True, wings=0.8, seg=4)
            A.figure("gilt", 0, 20.4, 0, 1.0, GILT, 0, robe=True, wings=1.0, seg=4)
        U = np.linspace(0, 1, 7)
        for i, (p, q) in enumerate(zip(U, U[1:])):                        # the tricolour in the wind
            g = lambda t, v: (x + s * (0.15 + 5.4 * t), 28.8 - 1.7 * t * t - 3.6 * v - 0.5 * t * v, z + 0.5 * math.sin(5.5 * t) * t ** 0.5 + 0.3 * v * t)        # noqa: E731
            for k in (-1, 1):
                A.add("tela", [g(p, 0), g(q, 0), g(q, 1), g(p, 1)], np.array(FLAG[i // 2 if s < 0 else i // 2]) * (1.0 if i % 2 else 0.92), (0, 0, k))
    # the terrace of the Altar (7.6 m) with its curved walls towards the square
    solid(TERR6, FOUND, Y_ALTAR)
    E_ = [(a, b, L) for a, b, L in A.sides(TERR6) if min(a[1], b[1]) > 48.0 and not (abs(a[0]) < 19.8 and abs(b[0]) < 19.8)]
    for a, b, L in E_:
        with A.side(a, b):
            grooves(L, 1.25, 5.0)
            run([(0.0, 0.0), (0.28, 0.0), (0.28, 0.9), (0.12, 1.1), (0.0, 1.1)], [W, W, LT, LT], -L / 2, L / 2)
            run([(0.0, 5.3), (0.14, 5.4), (0.14, 6.6), (0.34, 6.9), (0.5, 7.3), (0.5, 7.6), (0.0, 7.6)], [SOOT, MD, SOOT, LT, LT, LT], -L / 2, L / 2)
            m = max(1, int(L / 1.6))
            for i in range(m):                                          # festoons on the frieze
                u = -L / 2 + (i + 0.5) * L / m
                A.disc("stone", u, 6.1, 0.27, LT, 0.24, 7)
                A.strip("stone", [(u - 0.75, 6.4), (u - 0.45, 6.0), (u - 0.2, 5.95)], [(u - 0.75, 6.2), (u - 0.45, 5.75), (u - 0.2, 5.75)], LT, 0.22)
            if L > 1.2:
                parapet(L, Y_ALTAR, 1.35, 0.1)


def wing(s):
    """A side wing: the fountain of a sea, the piers with the marble groups, the flights up to the great façade."""
    ring, z0 = (WING_L, 48.4) if s < 0 else (WING_R, 49.2)
    xi, xo = 36.6, 57.0 if s < 0 else 55.85
    solid(ring, FOUND, Y_WING)
    cx = s * (xi + xo) / 2; Lw = xo - xi
    with A.at(0, cx, z0):
        grooves(Lw, 2.2, 6.6)
        run([(0, 0), (0.45, 0.0), (0.45, 1.5), (0.2, 1.9), (0, 1.9)], [W, W, LT, LT], -Lw / 2, Lw / 2)
        run([(0, 7.0), (0.15, 7.1), (0.15, 8.3), (0.4, 8.6), (0.62, 9.1), (0.62, 9.7), (0, 9.7)], [SOOT, MD, SOOT, LT, LT, LT], -Lw / 2, Lw / 2)
        for i in range(12):
            u = (i + 0.5) / 12 * Lw - Lw / 2
            A.disc("stone", u, 7.8, 0.3, LT, 0.27, 7); A.strip("stone", [(u - 0.8, 8.1), (u - 0.5, 7.6), (u - 0.25, 7.55)], [(u - 0.8, 7.85), (u - 0.5, 7.3), (u - 0.25, 7.3)], LT, 0.25)
        with A.at(0, 0, 0.35):
            parapet(Lw - 9.4, Y_WING, 1.7, 0.0)
        # the fountain: rock-cut backdrop, two basins, the reclining sea god
        A.bx("stone", -4.4, 4.4, 0.6, 4.6, 0, 2.0, W, "xXZY"); A.bx("stone", -4.7, 4.7, 4.4, 4.8, 0, 2.3, LT, "xXZYy"); A.bx("stone", -3.0, 3.0, 4.8, 5.5, 0, 1.9, W, "xXZY")
        T = np.linspace(0, math.pi, 21)
        for r0, r1, ya, yb, cc in ((8.4, 8.4, FOUND, 0.7, W), (8.6, 8.6, 0.7, 1.0, LT), (7.8, 7.8, 0.62, 1.0, MD)):
            for t0, t1 in zip(T, T[1:]):
                e = -1 if r0 == 7.8 else 1; m = (t0 + t1) / 2
                A.add("stone", [(r0 * math.cos(t0), ya, r0 * math.sin(t0)), (r0 * math.cos(t1), ya, r0 * math.sin(t1)), (r1 * math.cos(t1), yb, r1 * math.sin(t1)), (r1 * math.cos(t0), yb, r1 * math.sin(t0))], cc, (e * math.cos(m), 0, e * math.sin(m)))
        for t0, t1 in zip(T, T[1:]):
            A.up("stone", [(q * math.cos(t), 1.0, q * math.sin(t)) for q, t in ((7.8, t0), (8.6, t0), (8.6, t1), (7.8, t1))], LT)
            A.up("water", [(0, 0.66, 0), (7.8 * math.cos(t0), 0.66, 7.8 * math.sin(t0)), (7.8 * math.cos(t1), 0.66, 7.8 * math.sin(t1))], WATER)
            A.up("water", [(0, 2.62, 1.4), (3.6 * math.cos(t0), 2.62, 1.4 + 2.6 * math.sin(t0)), (3.6 * math.cos(t1), 2.62, 1.4 + 2.6 * math.sin(t1))], WATER * 1.15)
            p = lambda r, t, y: (r * math.cos(t), y, 1.4 + r * 0.722 * math.sin(t))         # noqa: E731
            nr = (math.cos((t0 + t1) / 2), 0, math.sin((t0 + t1) / 2))
            A.add("stone", [p(3.3, t0, 0.5), p(3.3, t1, 0.5), p(3.75, t1, 2.4), p(3.75, t0, 2.4)], MD, nr); A.add("stone", [p(3.9, t0, 2.4), p(3.9, t1, 2.4), p(3.9, t1, 2.75), p(3.9, t0, 2.75)], LT, nr)
            A.up("stone", [p(3.55, t0, 2.75), p(3.9, t0, 2.75), p(3.9, t1, 2.75), p(3.55, t1, 2.75)], LT)
            for k in range(2):
                a, b = t0 + (t1 - t0) * (k + 0.12) / 2, t0 + (t1 - t0) * (k + 0.78) / 2
                A.add("water", [p(4.05, a, 0.68), p(4.05, b, 0.68), p(3.93, b, 2.76), p(3.93, a, 2.76)], (0.80, 0.87, 0.88), nr)
        c = LT
        with A.at(0, 0, 1.2, 5.5):
            A.boulder("marmol", 0, 0.15, 0, 2.2, c * 0.92, 21, 9, (1.2, 0.35, 0.5))
            A.skin("marmol", [(-0.5, 0.95, 0.1), (0.2, 1.2, 0.1), (0.75, 1.75, 0.1), (1.05, 2.25, 0.1), (1.15, 2.5, 0.12)], [0.5, 0.45, 0.52, 0.4, 0.17], c, 9, k=0.8)
            A.ball("marmol", 1.2, 2.85, 0.18, 0.33, c, 8, (0.9, 1.15, 1)); A.ball("marmol", 1.2, 2.62, 0.36, 0.2, c * 0.95, 6)
            A.skin("marmol", [(-0.4, 0.95, 0.3), (-1.4, 1.35, 0.5), (-2.4, 0.6, 0.5), (-2.75, 0.5, 0.6)], [0.4, 0.3, 0.17, 0.12], c, 7); A.skin("marmol", [(-0.4, 0.85, 0.0), (-1.5, 0.8, 0.2), (-2.6, 0.35, 0.2)], [0.4, 0.28, 0.14], c, 7)
            A.skin("marmol", [(1.35, 2.2, 0.1), (2.0, 1.5, 0.2), (2.1, 0.7, 0.4)], [0.2, 0.17, 0.12], c, 6); A.skin("marmol", [(0.75, 2.2, 0.2), (0.1, 1.9, 0.5), (-0.6, 1.6, 0.6)], [0.2, 0.16, 0.1], c, 6)
            A.skin("marmol", [(0.3, 0.9, 0.35), (-0.7, 0.9, 0.55), (-1.2, 0.4, 0.55)], [0.42, 0.42, 0.3], c * 0.93, 8, pleat=0.25)
            A.lat("marmol", [(0.2, 0.1), (0.42, 0.35), (0.5, 0.8), (0.28, 1.2), (0.36, 1.35)], c, 9, 2.45, 0.4)
    for gx, k in ((xi + 1.9, 0), (xo - 2.4, 1)):                            # the piers with Strength, Concord, Sacrifice and Right
        z = z0 - 2.0
        pedestal(s * gx, z, 2.1, 2.4, Y_WING, 14.0)
        A.bx("stone", s * gx - 2.3, s * gx + 2.3, 0.0, Y_WING, z0, z0 + 0.66, W, "xXZY")
        group("marmol", s * gx, 14.0, z, 5.4, LT, 5 + k + (s > 0) * 2, 0.7 if k == (s > 0) else 0, s * 12)
    with A.at(90 * s, s * xo):                                            # the outer side wall with its parapet
        for za, zb, y in ((48.0, 29.6, Y_WING), (20.6, 13.7, 16.0)):
            with A.at(0, -s * (za + zb) / 2):
                parapet(za - zb, y, 1.5, 0.0); L = za - zb
                run([(0, y - 1.4), (0.35, y - 1.0), (0.45, y - 0.3), (0.45, y), (0, y)], [SOOT, LT, LT, LT], -L / 2, L / 2)
        with A.at(0, -s * 31):
            grooves(35.0, 1.25, 8.2, 1.25); run([(0, 0), (0.35, 0.0), (0.35, 1.5), (0.0, 1.9)], [W, W, LT], -17.4, 17.4)
        with A.at(0, -s * 39.0):
            A.bx('stone', -1.6, 1.6, 3.0, 6.6, 0, 0.12, LT, 'xXZYy'); A.rect('stone', -1.35, 1.35, 3.25, 6.35, MD, 0.14)
    # the flights: wing → landing (16 m) → terrace of the statue (20 m)
    x0, x1 = sorted((s * (xo - 1.0), s * (xi + 1.2)))
    st = ST14_L if s < 0 else ST14_R
    za, zb = max(p[1] for p in st), min(p[1] for p in st)
    A.mesh("stone", walls(st, FOUND, Y_WING, tuple(W)))
    flight(x0, x1, za, zb, Y_WING, 16.0, 36, Y_WING)
    for xa, xb in ((s * xo, s * (xo - 1.0)), (s * (xi + 1.2), s * (xi + 0.0))):
        xa, xb = sorted((xa, xb))
        for k in range(5):
            p, q = za + (zb - za) * k / 5, za + (zb - za) * (k + 1) / 5
            y = Y_WING + (16.0 - Y_WING) * (k + 1) / 5 + 0.9
            A.bx("stone", xa, xb, Y_WING - 0.1, y - 0.25, q, p, W, "xXZ"); A.bx("stone", xa - 0.1, xb + 0.1, y - 0.25, y, q, p + 0.12, LT, "xXZYy")
        pedestal((xa + xb) / 2, za - 0.2, 0.75, 0.75, Y_WING, 12.4); lion((xa + xb) / 2, 12.4, za - 0.2, 1.7, LT)
    solid(T16_L if s < 0 else T16_R, FOUND, 16.0)
    r = ST18_L if s < 0 else ST18_R
    A.mesh("stone", walls(r, FOUND, 16.0, tuple(W)))
    z1, z0_ = max(p[1] for p in r), min(p[1] for p in r)
    xa, xb = max(abs(p[0]) for p in r), min(abs(p[0]) for p in r)
    with A.at(90 * s):
        u0, u1 = sorted((-s * (z0_ + 0.1), -s * (z1 - 1.0)))
        flight(u0, u1, xa, xb, 16.0, Y_STAT, 22, 16.0)
        for k in range(5):                                               # its stepped parapet above the terrace of the Altar
            p, q = xa + (xb - xa) * k / 5, xa + (xb - xa) * (k + 1) / 5
            y = 16.0 + 4.0 * (k + 1) / 5 + 1.0
            a, b = sorted((-s * (z1 - 1.0), -s * z1))
            A.bx("stone", a, b, 15.9, y - 0.25, q, p, W, "xXzZ"); A.bx("stone", a - 0.1, b + 0.1, y - 0.25, y, q, p + 0.1, LT, "xXzZYy")
    with A.at(0, s * (xa + xb) / 2, z1):                                    # the wall under it
        L = xa - xb
        run([(0, Y_ALTAR), (0.4, Y_ALTAR), (0.4, 9.0), (0.15, 9.4), (0, 9.4)], [W, W, LT, LT], -L / 2, L / 2)
        run([(0, 14.6), (0.2, 14.8), (0.45, 15.3), (0.45, 15.9), (0, 15.9)], [SOOT, SOOT, LT, LT], -L / 2, L / 2)
        A.relief("stone", -L / 2 + 1.2, L / 2 - 1.2, 10.0, 14.2, 0.0, LT, A.crowd(-L / 2 + 1.3, L / 2 - 1.3, 10.1, 14.0, 40 + s, 0.25, 1), 0.35, 0.3)


# ── The Altar of the Fatherland and the king ─────────────────────────────────
def altar():
    solid(TERR20, FOUND, Y_STAT)
    F = [(a, b, L) for a, b, L in A.sides(TERR20) if a[1] > 22.0 and b[1] > 22.0]
    for i, (a, b, L) in enumerate(F):
        with A.side(a, b):
            run([(0, Y_ALTAR), (0.6, Y_ALTAR), (0.6, 8.9), (0.45, 9.1), (0.3, 9.4), (0.3, 12.2), (0.5, 12.4), (0.6, 12.9), (0, 13.1)], [W, W, LT, LT, W, SOOT, LT, LT], -L / 2 - 0.12, L / 2 + 0.12)
            if L > 1.5:
                A.relief("stone", -L / 2, L / 2, 13.2, 17.7, 0.0, LT, A.crowd(-L / 2 + 0.2, L / 2 - 0.2, 13.3, 17.5, 7 + i, 0.3, 1, 0.4), 0.42, 0.2)
                parapet(L, Y_STAT, 1.3, 0.1)
            run([(0, 17.7), (0.25, 17.8), (0.25, 18.4), (0.15, 18.4), (0.15, 19.0), (0.45, 19.2), (0.75, 19.5), (0.75, 20.0), (0, 20.0)], [SOOT, LT, MD, W, SOOT, SOOT, LT, LT], -L / 2 - 0.2, L / 2 + 0.2)
    with A.at(0, 0, 31.2):                                               # the aedicule of the goddess Roma
        A.bx("stone", -4.1, 4.1, Y_ALTAR, 13.0, 0, 1.3, W, "xXZY"); A.bx("stone", -4.4, 4.4, 12.6, 13.2, 0, 1.6, LT, "xXZYy"); A.bx("stone", -4.4, 4.4, Y_ALTAR, 9.0, 0, 1.6, W, "xXZY")
        o = A.op(0, 3.6, 13.2, 19.2, 0)
        A.wall("stone", -4.0, 4.0, 13.2, 20.4, W, 1.0, [o]); A.recess("stone", o, 0.8, MD, GILT * 1.1, 1.0, pmat="gilt")
        for q in (-1, 1):
            A.rect("stone", 0, 0, 0, 0, W) if False else None
            A.pilaster("stone", q * 2.75, 13.2, 19.4, 1.1, 0.3, LT, 1.0, "tuscan"); A.pilaster("stone", q * 3.7, 13.2, 19.4, 0.6, 0.15, W, 1.0, "tuscan")
            with A.at(90 * q, q * 4.0):
                A.rect("stone", *sorted((0, -q * 1.0)), 13.2, 20.4, MD)
        run([(1.0, 19.4), (1.4, 19.4), (1.4, 19.9), (1.3, 19.9), (1.3, 20.2), (1.8, 20.4), (1.8, 20.7), (0, 20.7)], [SOOT, LT, SOOT, W, SOOT, LT, LT], -4.3, 4.3)
        with A.at(0, 0, 1.2):
            A.pediment("stone", 4.4, 20.7, 22.6, LT, 0.6, 0.55, 8)
        A.add("stone", [(-4.4, 20.7, 1.2), (0, 22.6, 1.2), (0, 22.6, -1), (-4.4, 20.7, -1)], W, (-1, 2, 0)); A.add("stone", [(4.4, 20.7, 1.2), (0, 22.6, 1.2), (0, 22.6, -1), (4.4, 20.7, -1)], W, (1, 2, 0))
        A.bx("marmol", -1.2, 1.2, 13.2, 14.0, 0.3, 2.0, LT, "xXZY")
        A.figure("marmol", 0, 14.0, 0.9, 4.6, LT, 0, robe=True, helmet=True, seg=7, la=((0.24, 0.7, 0.08), (0.26, 0.86, 0.12)), ra=((-0.24, 0.66, 0.08), (-0.27, 0.84, 0.12))); A.limb("gilt", (-1.25, 14.0, 1.5), (-1.25, 19.0, 1.4), 0.06, 0.05, GILT, 5)
        # the Tomb of the Unknown Soldier on its steps, the wreath, the braziers and the two guards
        for k in range(9):
            a = 9.5 - 0.42 * k
            A.bx("suelo", -a, a, Y_ALTAR + 0.2 * k, Y_ALTAR + 0.2 * (k + 1), 0, 7.4 - 0.42 * k, LT if k % 2 else W, "xXZY")
        y = Y_ALTAR + 1.8
        A.bx("marmol", -2.6, 2.6, y, y + 1.3, 1.6, 3.2, LT, "xXZY"); A.bx("bronce", -1.9, 1.9, y + 0.25, y + 1.05, 3.2, 3.26, BRONZE * 1.4, "xXZY")
        A.ring("jardin", 0, y + 1.0, 0.55, 1.0, (0.15, 0.32, 0.13), 3.5, 14)
        for q in (-1, 1):
            A.lat("bronce", [(0.5, 0), (0.4, 0.2), (0.18, 0.4), (0.18, 1.3), (0.6, 1.6), (0.65, 1.8), (0, 1.75)], BRONZE, 9, q * 3.7, 2.8, y); A.ball("gilt", q * 3.7, y + 1.95, 2.8, 0.25, (0.98, 0.62, 0.18), 6, (0.8, 1.6, 0.8))
            A.bx("tela", q * 2.9 - 0.22, q * 2.9 + 0.22, y, y + 0.85, 3.7, 3.95, (0.10, 0.12, 0.2)); A.bx("tela", q * 2.9 - 0.27, q * 2.9 + 0.27, y + 0.85, y + 1.5, 3.66, 3.98, (0.12, 0.14, 0.24)); A.bx("tela", q * 2.9 - 0.12, q * 2.9 + 0.12, y + 1.5, y + 1.8, 3.7, 3.94, (0.86, 0.80, 0.74))
    # the pedestal of the king: base, oval drum with the fourteen cities, upper mouldings
    sz = 15.3
    B_ = [(-4.4, sz - 7.3), (4.4, sz - 7.3), (4.4, sz + 7.3), (-4.4, sz + 7.3)]
    A.mould("stone", B_, [(0.5, Y_STAT), (0.5, 20.9), (0.25, 21.2), (0.0, 21.2), (0.0, 25.1), (0.2, 25.3), (0.55, 25.6), (0.55, 26.2), (0, 26.2)], [W, LT, LT, W, SOOT, LT, LT, LT], tuple(LT))
    for a, b, L in A.sides(B_):
        with A.side(a, b):
            A.relief("stone", -L / 2 + 0.7, L / 2 - 0.7, 21.7, 24.7, 0.0, LT, A.crowd(-L / 2 + 0.9, L / 2 - 0.9, 21.8, 24.6, int(L * 9), 0.4), 0.25, 0.22)
    N = 11
    drum = [(3.2 * math.cos(a), sz + 3.6 + 3.2 * math.sin(a)) for a in np.linspace(0, math.pi, N)] + [(3.2 * math.cos(a), sz - 3.6 + 3.2 * math.sin(a)) for a in np.linspace(math.pi, 2 * math.pi, N)]
    A.mould("stone", drum, [(0.5, 26.2), (0.5, 26.9), (0.3, 27.1), (0.0, 27.2), (0.0, 31.2), (0.35, 31.4), (0.75, 31.8), (0.75, 32.4), (0.2, 32.4), (0.2, 33.2), (0.4, 33.3), (0.4, 33.7)], [W, LT, LT, MD, SOOT, SOOT, LT, LT, W, SOOT, LT], tuple(LT))
    P = np.array(drum + drum[:1]); D_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    for k in range(14):
        t = (k + 0.5) / 14 * D_[-1]; i = int(np.searchsorted(D_, t)) - 1; q = P[i] + (P[i + 1] - P[i]) * (t - D_[i]) / (D_[i + 1] - D_[i])
        c0 = np.array((0, sz + np.clip(q[1] - sz, -3.6, 3.6))); n = (q - c0) / np.linalg.norm(q - c0)
        A.figure("marmol", q[0] + 0.12 * n[0], 27.2, q[1] + 0.12 * n[1], 3.7, LT, math.degrees(math.atan2(*n)), robe=True, seg=5, la=((0.2, 0.64, 0.08), (0.05 if k % 2 else 0.24, 0.62 if k % 3 else 0.8, 0.16)))
    A.mesh("bronce", equestrian(tuple(BRONZE)).T(0, 33.7, sz - 0.3))


# ── The upper body ───────────────────────────────────────────────────────────
def base():
    """The great body under the portico: rusticated foot, pilastered storey, entablature and parapet."""
    for a, b, L in list(A.sides(BASE25)):
        mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        with A.side(a, b):
            inner = mz > 5.0 and abs(mx) < 34.5
            face = mz > 11.0 and L > 15
            al, extra = [], []
            if not inner and not face and L > 5:
                n = max(1, int(L // 5.4)); g = L / n
                for i in range(n):
                    u = -L / 2 + (i + 0.5) * g
                    al.append((A.op(u, 1.7, 15.6, 19.4, 0), 1 + i % 2)); al.append((A.op(u, 1.5, 21.6, 23.2, 0), 0))
                    if mz > -30:
                        al.append((A.op(u, 1.4, 5.0, 7.6, 0), 0))
                    extra += [u - g / 2] if i else []
            if face:
                o = A.op(0, 2.7, 16.0, 20.4, 0)
                al = [(A.op(q * 8.3, 1.7, 17.6, 20.6, 0), 1) for q in (-1, 1)]
                A.wall("stone", -L / 2, L / 2, FOUND, 26.0, W, 0, [o] + [x for x, _ in al] + [A.op(q * 1.25, 0.85, 22.0, 23.7, 0) for q in (-1, 0, 1)])
                A.recess("stone", o, 0.9, MD * 0.85, DARK, 0.0, pmat="bronce")
                A.band("stone", o, 0.35, LT, 0.15)
                for q in (-1, 0, 1):
                    w_ = A.op(q * 1.25, 0.85, 22.0, 23.7, 0); A.recess("stone", w_, 0.6, MD * 0.85, DARK, 0.0, pmat="glass"); A.band("stone", w_, 0.16, LT, 0.1, True)
                for q in (-1, 1):
                    A.column("marmol", q * 2.25, 0.75, 16.0, 21.0, 0.36, LT, "ionic", 10, cc=LT); A.bx("stone", q * 2.25 - 0.5, q * 2.25 + 0.5, 21.0, 21.6, 0, 1.25, LT, "xXZYy")
                    A.figure("marmol", q * 2.25, 21.6, 0.75, 2.5, LT, 0, robe=True, seg=5)
                    A.band("stone", A.op(q * 4.7, 1.9, 17.2, 23.2, 0), 0.18, LT, 0.1, True); A.tondo("stone", q * 4.7, 21.9, 0.8, 0.02, LT, A.caps_man(q * 4.7, 21.2, 1.4, 0, 0, 2), 0.2, 16, 0.2)
                    for u in (6.4, 10.2):
                        A.pilaster("stone", q * u, 16.0, 24.4, 1.0, 0.3, LT, 0.0, "corinthian", cc=LT)
                A.bx("stone", -2.75, 2.75, 20.95, 21.2, 0, 1.0, LT, "xXZYy")
            else:
                A.wall("stone", -L / 2, L / 2, FOUND, 26.0, W, 0, [x for x, _ in al])
                if L > 5 and not inner:
                    for u in [-L / 2 + 0.62] + extra + [L / 2 - 0.62]:
                        A.pilaster("stone", u, 13.6, 24.4, 0.95, 0.24, LT, 0.0, "tuscan")
                    grooves(L, 1.2, 12.0)
                if inner and L > 5:
                    n = int(L // 4.8); g = L / n
                    for i in range(n):
                        if abs(mx) > 20 or abs(-L / 2 + (i + 0.5) * g) > 16:
                            A.band("stone", A.op(-L / 2 + (i + 0.5) * g, g - 1.6, 21.6, 23.9, 0), 0.2, LT, 0.1, True)
            for o, p in al:
                sash(o, 0.45, p)
            if L > 1.2:
                if not (inner and abs(mx) < 10):
                    parapet(L, 26.6, 1.6, 0.05)
                else:                                                    # open where the stairs from the statue arrive
                    for q in (-1, 1):
                        with A.at(0, q * (16.0 + L / 2) / 2):
                            parapet(L / 2 - 16.0, 26.6, 1.6, 0.05) if L / 2 - 16.0 > 0.6 else None
    A.deck("suelo", BASE25, 26.0, tuple(PAVE))
    A.mould("stone", BASE25, [(0.0, 12.4), (0.2, 12.5), (0.45, 12.9), (0.45, 13.3), (0.1, 13.5), (0, 13.5)], [SOOT, LT, LT, LT, LT])
    prof = [(0.0, 24.4), (0.3, 24.4), (0.3, 24.9), (0.15, 24.95), (0.15, 25.6), (0.4, 25.75), (0.9, 26.0), (0.95, 26.6), (-0.5, 26.6)]
    skip = [i for i in range(len(BASE25)) if False]
    A.mould("stone", BASE25, prof, [SOOT, LT, LT, W, SOOT, SOOT, LT, LT], skip=skip)
    flight(-16.0, 16.0, 12.4, 5.4, Y_STAT, 26.6, 26, Y_STAT)
    for q in (-1, 1):
        for k in range(4):
            p, r_ = 12.4 - 1.6 * k, 12.4 - 1.6 * (k + 1); y = Y_STAT + 6.6 * (k + 1) / 4 + 0.9
            A.bx("stone", *sorted((q * 16.0, q * 17.0)), Y_STAT, y, r_, p, W); A.bx("stone", *sorted((q * 15.9, q * 17.1)), y - 0.25, y, r_, p + 0.1, LT, "xXZYy")
        A.limb("hierro", (q * 60.4, 26.0, 1.0), (q * 60.4, 43.0, 1.0), 0.14, 0.07, (0.5, 0.5, 0.48), 6)


def arc_run(prof, cs, n=30, mat="stone", xb=34.5):
    """Mouldings along the curve of the portico [(projection in front of the axis of the columns, y)]."""
    for i, ((da, ya), (db, yb)) in enumerate(zip(prof, prof[1:])):
        c = cs[i % len(cs)] if isinstance(cs, list) else cs
        ta, tb = math.asin(xb / (ARC_R - da)), math.asin(xb / (ARC_R - db))
        for k in range(n):
            q = [arc_pt(ARC_R - d, t * (2 * e / n - 1)) for d, t, e in ((da, ta, k), (da, ta, k + 1), (db, tb, k + 1), (db, tb, k))]
            a = ta * (2 * (k + 0.5) / n - 1)
            A.add(mat, [(q[0][0], ya, q[0][1]), (q[1][0], ya, q[1][1]), (q[2][0], yb, q[2][1]), (q[3][0], yb, q[3][1])], c, (-math.sin(a) * (yb - ya + 1e-4), da - db, math.cos(a) * (yb - ya + 1e-4)))


def portico():
    solid(PORT_POD, 25.0, Y_FLOOR)
    for a, b, L in A.sides(PORT_POD):
        if min(a[1], b[1]) < -29.5:
            continue
        with A.side(a, b):
            run([(0, 26.0), (0.5, 26.0), (0.5, 27.4), (0.25, 27.8), (0, 27.8)], [W, W, LT, LT], -L / 2 - 0.03, L / 2 + 0.03)
            run([(0, 33.6), (0.2, 33.7), (0.2, 34.2), (0.6, 34.6), (0.6, 35.5), (0, 35.5)], [SOOT, W, SOOT, LT, LT], -L / 2 - 0.03, L / 2 + 0.03)
            if L > 1.5:
                n = max(1, int(L / 4.2)); g = L / n
                for i in range(n):
                    A.band("stone", A.op(-L / 2 + (i + 0.5) * g, g - 1.3, 28.7, 32.8, 0), 0.22, LT, 0.1, True)
                    A.rect("stone", -L / 2 + i * g + 0.65, -L / 2 + (i + 1) * g - 0.65, 28.7, 32.8, MD, 0.02)
                parapet(L, Y_FLOOR, 1.1, 0.35)
    an = [ARC_STEP * (k + 0.5) for k in range(8)]; an = [-a for a in an[::-1]] + an
    for a in an:
        x, z = arc_pt(ARC_R, a)
        A.column("marmol", x, z, Y_FLOOR, Y_CAPT, 0.8, LT, "corinthian", 14, cc=LT, ang=-math.degrees(a), flutes=True)
    # inside: coloured marbles, doors, gilded lunettes, the coffered ceiling
    arc_run([(-5.0, Y_FLOOR), (-5.0, 37.2)], [MD], 32); arc_run([(-5.0, 37.2), (-5.0, 45.4)], [RED], 32); arc_run([(-5.0, 45.4), (-4.6, 45.6), (-4.6, 46.2), (-5.0, 46.2), (-5.0, Y_CAPT)], [LT, LT, LT, OCHRE], 32)
    for i, a in enumerate(an):
        x, z = arc_pt(ARC_R + 5.0, a)
        if abs(x) > 33.2:
            continue
        with A.at(-math.degrees(a), x, z):
            A.pilaster("marmol", 0, Y_FLOOR, Y_CAPT, 1.2, 0.3, LT, 0.0, "corinthian", cc=LT)
        if i < 15:
            m = (a + an[i + 1]) / 2; x, z = arc_pt(ARC_R + 5.0, m)
            with A.at(-math.degrees(m), x, z):
                if i % 3 == 1:
                    A.rect("stone", -0.95, 0.95, Y_FLOOR, 41.0, DARK, 0.08); A.band("marmol", A.op(0, 1.9, Y_FLOOR, 41.0, 0), 0.3, LT, 0.14)
                    A.slab("marmol", [(-1.5, 41.4), (1.5, 41.4), (0, 42.3)], 0.05, 0.4, LT)
                else:
                    A.band("marmol", A.op(0, 1.9, 38.0, 44.2, 0), 0.16, OCHRE, 0.08, True)
                A.flat("gilt", [(1.35 * math.cos(t), 47.0 + 2.3 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], MOSAIC * 0.8, 0.08)
                A.band("marmol", A.op(0, 2.7, 46.9, 49.3, 1.35), 0.2, LT, 0.12, True)
    arc_run([(-5.0, Y_CAPT), (0.8, Y_CAPT)], [MOSAIC * 0.62], 32)
    for a in np.linspace(-0.285, 0.285, 47):
        (x0, z0), (x1, z1) = arc_pt(ARC_R + 0.7, a), arc_pt(ARC_R + 4.9, a)
        A.limb("gilt", (x0, Y_CAPT, z0), (x1, Y_CAPT, z1), 0.13, 0.13, GILT, 4)
    # the entablature, the attic with the sixteen regions, the crest
    arc_run([(0.72, 51.0), (0.72, 51.6), (0.8, 51.6), (0.8, 52.2), (0.95, 52.4), (0.68, 52.4), (0.68, 53.6), (0.9, 53.75), (0.9, 54.05), (1.6, 54.15), (1.75, 54.7), (1.8, 55.0), (-1.0, 55.0)],
            [W, SOOT, W, LT, SOOT, MD, SOOT, SOOT, SOOT, LT, LT, LT], 34)
    ea = math.asin(34.2 / ARC_R)
    for a in np.linspace(-ea, ea, 74):
        x, z = arc_pt(ARC_R - 0.9, a)
        with A.at(-math.degrees(a), x, z):
            A.bx("stone", -0.2, 0.2, 53.75, 54.13, 0, 0.55, LT, "xXZy")
    for i in range(30):                                                  # the carved frieze: garlands and shields
        a = -ea + (i + 0.5) * 2 * ea / 30; x, z = arc_pt(ARC_R - 0.68, a)
        with A.at(-math.degrees(a), x, z):
            A.disc("stone", 0, 53.0, 0.42, LT, 0.12, 8); A.strip("stone", [(0.45, 53.3), (0.8, 52.95), (1.15, 52.95), (1.5, 53.3)], [(0.45, 53.05), (0.8, 52.65), (1.15, 52.65), (1.5, 53.05)], LT, 0.09)
    arc_run([(-0.7, 55.0), (-0.7, 55.7), (-0.9, 55.9), (-0.9, 59.8), (-0.6, 60.0), (-0.1, 60.4), (-0.1, 61.0), (-0.6, 61.0), (-0.6, Y_ATT), (-2.0, Y_ATT)], [W, LT, MD, SOOT, SOOT, LT, LT, W, LT], 34)
    for i, a in enumerate(an):
        x, z = arc_pt(ARC_R + 0.9, a)
        with A.at(-math.degrees(a), x, z):
            A.bx("stone", -0.85, 0.85, 55.0, 55.9, 0, 1.9, W, "xXZY"); A.bx("stone", -0.8, 0.8, 55.9, 60.0, 0, 0.35, LT, "xXZ")
            A.figure("marmol", 0, 55.9, 1.0, 4.1, LT, 0, robe=True, seg=5, la=((0.2, 0.64, 0.08), (0.24 if i % 2 else 0.04, 0.8 if i % 3 else 0.6, 0.14)), ra=((-0.2, 0.62, 0.06), (-0.22 if i % 2 else -0.06, 0.5, 0.15)))
        if i < 15:
            m = (a + an[i + 1]) / 2; x, z = arc_pt(ARC_R + 0.9, m)
            with A.at(-math.degrees(m), x, z):
                A.band("stone", A.op(0, 1.9, 56.6, 59.3, 0), 0.18, LT, 0.1, True); A.ring("stone", 0, 57.95, 0.4, 0.72, LT, 0.1, 10); A.disc("stone", 0, 57.95, 0.25, LT, 0.12, 6)
    for a in np.linspace(-ea, ea, 58):                                  # the crest of palmettes
        x, z = arc_pt(ARC_R + 0.75, a)
        with A.at(-math.degrees(a), x, z):
            A.slab("stone", [(-0.3, Y_ATT), (0.3, Y_ATT), (0.42, Y_ATT + 0.5), (0, Y_ATT + 1.05), (-0.42, Y_ATT + 0.5)], -0.1, 0.1, LT)
    R = [arc_pt(ARC_R + 0.6, a) for a in np.linspace(-math.asin(34.5 / (ARC_R + 0.6)), math.asin(34.5 / (ARC_R + 0.6)), 24)]
    A.deck("suelo", R + [(34.5, -42.86), (-34.5, -42.86)], Y_ATT - 0.05, tuple(PAVE * 0.95))
    A.bx("glass", -6.5, 6.5, Y_ATT, Y_ATT + 1.8, -41.5, -37.5, (0.25, 0.30, 0.32))                       # the panoramic lifts' lobby
    with A.at(180, 0, -42.86):                                           # the back, towards the Capitol
        al = [(A.op(x, w_, y0, y1, 0), p) for x in np.linspace(-30.6, 30.6, 13) for y0, y1, w_, p in ((29.0, 33.0, 1.6, 0), (39.0, 44.6, 1.8, 1), (54.0, 57.4, 1.5, 0))]
        A.wall("stone", -34.5, 34.5, 25.0, Y_ATT, W, 0, [o for o, _ in al])
        for o, p in al:
            sash(o, 0.4, p)
        for y, h_ in ((35.0, 0.9), (50.8, 1.0), (60.4, 1.1)):
            run([(0, y - 0.4), (0.25, y - 0.3), (0.6, y), (0.6, y + h_ - 0.4), (0, y + h_ - 0.4)], [SOOT, SOOT, LT, LT], -34.5, 34.5)
        for x in np.linspace(-33.15, 33.15, 14):
            A.pilaster("stone", x, 35.6, 50.4, 1.2, 0.22, LT, 0.0, "tuscan")


def propylaeum():
    """The right propylaeum: podium and stairs, porch with its pediment, columned hall, attic, stepped crown."""
    H = [(PX0, PZ0), (56.0, PZ0), (56.0, PZ1), (54.6, PZ1), (54.6, PORCH_Z), (36.8, PORCH_Z), (36.8, PZ1), (PX0, PZ1)]
    A.mesh("stone", walls(H, 25.0, Y_FLOOR, tuple(W))); A.deck("suelo", H, Y_FLOOR, tuple(PAVE))
    A.mould("stone", H, [(0.5, 26.0), (0.5, 27.4), (0.25, 27.8), (0, 27.8)], [W, LT, LT]); A.mould("stone", H, [(0, 34.0), (0.15, 34.1), (0.45, 34.6), (0.45, 35.5), (0, 35.5)], [SOOT, SOOT, LT, LT])
    for a, b, L in A.sides(H):
        with A.side(a, b):
            if L > 6:
                n = int(L // 4.4); g = L / n
                for i in range(n):
                    if not (a[1] == b[1] == PORCH_Z):
                        A.band("stone", A.op(-L / 2 + (i + 0.5) * g, g - 1.4, 28.8, 33.0, 0), 0.22, LT, 0.1, True)
    flight(39.4, 52.0, 2.6, PORCH_Z, 26.0, Y_FLOOR, 48)
    for x0, x1 in ((36.8, 39.4), (52.0, 54.6)):
        A.bx("stone", x0, x1, 26.0, 30.0, PORCH_Z, -3.4, W); A.bx("stone", x0 - 0.2, x1 + 0.2, 29.6, 30.2, PORCH_Z, -3.2, LT, "xXZYy"); A.bx("stone", x0, x1, 30.0, 35.4, PORCH_Z, -7.0, W); A.bx("stone", x0 - 0.2, x1 + 0.2, 35.0, 35.6, PORCH_Z, -6.8, LT, "xXZYy")
        x = (x0 + x1) / 2
        pedestal(x, -5.0, 0.85, 0.85, 30.2, 34.4); A.column("marmol", x, -5.0, 34.4, 44.2, 0.44, LT, "corinthian", 12, cc=LT)
        A.figure("gilt", x, 44.2, -5.0, 3.1, GILT, 0, robe=True, wings=1.0, la=((0.22, 0.8, 0.06), (0.26, 1.02, 0.1)), seg=5)
    for x, z in ((42.3, -13.6), (49.1, -13.6), (42.3, -18.9), (49.1, -18.9), (54.6, -22.6), (54.6, -26.9), (54.6, -31.2), (54.6, -35.6), (40.8, -40.9), (45.3, -40.9), (49.8, -40.9)):
        A.column("marmol", x, z, Y_FLOOR, Y_CAPT, 0.8, LT, "corinthian", 14, cc=LT, flutes=True)
    for x0, x1, z0, z1 in ((36.8, 38.6, -20.7, PORCH_Z), (52.6, 54.6, -20.7, PORCH_Z), (52.4, 56.0, PZ0, -38.6), (52.4, 56.0, -21.6, -19.9)):     # the corner piers
        A.bx("stone", x0, x1, Y_FLOOR, Y_CAPT, z0, z1, W, "xXzZ"); A.bx("stone", x0 - 0.14, x1 + 0.14, Y_FLOOR, Y_FLOOR + 1.0, z0 - 0.14, z1 + 0.14, LT)
        A.bx("stone", x0 - 0.12, x1 + 0.12, Y_CAPT - 1.7, Y_CAPT - 1.4, z0 - 0.12, z1 + 0.12, LT, "xXzZYy"); A.bx("stone", x0 - 0.22, x1 + 0.22, Y_CAPT - 0.4, Y_CAPT, z0 - 0.22, z1 + 0.22, LT, "xXzZYy")
    with A.at(90, 54.6, -16.5):
        A.band("stone", A.op(0, 5.6, 37.6, 48.6, 0), 0.25, LT, 0.1, True); A.relief("stone", -2.4, 2.4, 39.0, 42.5, 0.0, LT, A.crowd(-2.3, 2.3, 39.1, 42.4, 77, 0.2), 0.2, 0.25)
    A.bx("stone", PX0, 38.4, Y_FLOOR, Y_CAPT, PZ0, PZ1, W, "xXzZ")                # the wall to the portico
    with A.at(90, 38.4, (PZ0 + PZ1) / 2):
        A.rect("stone", -9.8, 9.8, 37.2, 45.4, RED, 0.03); A.rect("stone", -9.8, 9.8, 46.2, 50.8, OCHRE, 0.03); A.rect("stone", -1.4, 1.4, Y_FLOOR, 42.0, DARK, 0.07); A.band("marmol", A.op(0, 2.8, Y_FLOOR, 42.0, 0), 0.4, LT, 0.15)
        A.bx("marmol", -9.8, 9.8, 45.4, 46.2, 0, 0.35, LT, "ZYy")
        for u in (-9.0, -4.5, 4.5, 9.0):
            A.pilaster("marmol", u, Y_FLOOR, Y_CAPT, 1.2, 0.3, LT, 0.0, "corinthian", cc=LT)
    # the entablature round hall and porch
    A.mesh("gilt", cap(H, Y_CAPT, tuple(MOSAIC * 0.62), up=False))
    A.mould("stone", H, [(0, 51.0), (0, 51.6), (0.1, 51.6), (0.1, 52.2), (0.25, 52.4), (0.0, 52.4), (0.0, 53.6), (0.22, 53.75), (0.22, 54.05), (0.9, 54.15), (1.05, 54.7), (1.1, 55.0), (-1.5, 55.0)],
            [W, SOOT, W, LT, SOOT, MD, SOOT, SOOT, SOOT, LT, LT, LT])
    for a, b, L in A.sides(H):
        with A.side(a, b):
            n = max(1, int(L / 0.95))
            for i in range(n):
                u = -L / 2 + (i + 0.5) * L / n
                A.bx("stone", u - 0.2, u + 0.2, 53.75, 54.13, 0.2, 0.8, LT, "xXZy")
                if i % 2 == 0 and not (a[1] == b[1] == PORCH_Z):
                    A.disc("stone", u, 53.0, 0.36, LT, 0.08, 7)
    xm = 45.7
    with A.at(0, xm, PORCH_Z):
        A.pediment("stone", 10.0, 55.0, 59.4, LT, 1.1, 0.9, 9)
        A.relief("marmol", -7.4, 7.4, 55.1, 58.4, 0.0, LT, [c for g in (-5.4, -3.6, -1.9, 0, 1.9, 3.6, 5.4) for c in A.caps_man(g, 55.15, 3.0 * (1 - abs(g) / 8.6), -g * 0.03, 0, int(abs(g)) + 1, wing=0)] + A.caps_horse(-2.9, 55.15, 1.0, -1, -0.2) + A.caps_horse(2.9, 55.15, 1.0, 1, -0.2),
                 0.4, 0.2, lambda u, y: y < 58.35 - np.abs(u) * 0.44)
        for q in (-1, 1):
            A.add("stone", [(q * 10.6, 54.95, 1.1), (0, 59.5, 1.1), (0, 59.5, -8.2), (q * 10.6, 54.95, -8.2)], MD, (q, 2, 0))
        for u, y in ((0, 59.4), (-9.8, 55.2), (9.8, 55.2)):                    # acroteria
            A.slab("marmol", [(u - 0.6, y), (u + 0.6, y), (u + 0.85, y + 0.9), (u, y + 2.0), (u - 0.85, y + 0.9)], 0.3, 0.7, LT)
    # the attic with its shuttered bays, the great cornice, the stepped crown
    Q = [(PX0, PZ0 + 0.1), (56.0, PZ0 + 0.1), (56.0, PZ1), (PX0, PZ1)]
    for a, b, L in A.sides(Q):
        with A.side(a, b):
            n = 5; g = (L - 2.4) / n
            O_ = [A.op(-L / 2 + 1.2 + (i + 0.5) * g, g - 1.3, 57.2, 60.6, 0) for i in range(n)]
            A.wall("stone", -L / 2, L / 2, 55.0, 64.0, W, 0, O_)
            for i, o in enumerate(O_):
                A.recess("stone", o, 0.35, MD, MD * 0.9); A.band("stone", o, 0.2, LT, 0.1, True)
                if i % 2:
                    A.ring("stone", o[0], 58.9, 0.6, 1.0, LT, -0.25, 12); A.disc("stone", o[0], 58.9, 0.4, LT, -0.22, 8)
                else:
                    A.relief("stone", o[0] - o[1] / 2 + 0.1, o[0] + o[1] / 2 - 0.1, 57.3, 60.5, -0.34, LT, A.caps_man(o[0], 57.35, 3.0, 0, 0, i + 1), 0.3, 0.25)
            for i in range(n + 1):
                A.pilaster("stone", -L / 2 + 1.2 + i * g if 0 < i < n else (-L / 2 + 0.65 if i == 0 else L / 2 - 0.65), 56.2, 61.6, 0.9, 0.18, LT, 0.0, "tuscan")
            n = int(L / 1.15)
            for i in range(n):
                u = -L / 2 + (i + 0.5) * L / n
                A.bx("stone", u - 0.24, u + 0.24, 62.4, 62.85, 0.2, 1.05, LT, "xXZy")
    A.mould("stone", Q, [(0.35, 55.0), (0.35, 55.9), (0, 56.2)], [W, LT]); A.mould("stone", Q, [(0, 61.6), (0.2, 61.7), (0.2, 62.4), (0.25, 62.4), (0.25, 62.85), (1.15, 62.9), (1.3, 63.5), (1.35, Y_PATT)], [SOOT, W, SOOT, SOOT, SOOT, LT, LT], tuple(PAVE))
    for w, y0, y1 in ((19.4, Y_PATT, 65.3), (15.3, 65.3, 66.5), (12.0, 66.5, 67.7), (8.7, 67.7, Y_PTOP)):
        for k in range(2):
            e = w / 2 - 0.45 * k; h = (y1 - y0) / 2
            A.bx("stone", PCX - e, PCX + e, y0 + k * h, y0 + (k + 1) * h, PCZ - e, PCZ + e, W if k else MD)
    A.bx("stone", PCX - 4.0, PCX + 4.0, Y_PTOP, Y_PTOP + 0.4, PCZ - 4.2, PCZ + 5.4, LT)
    # the quadriga: Unity of the Fatherland on one side, Freedom of the Citizens on the other
    with A.at(14, PCX, PCZ, Y_PTOP + 0.4):
        A.mesh("bronce", quadriga(tuple(BRONZE), tuple(BRONZE)).S(0.96))
        A.figure("bronce", 0, 1.3, -2.1, 7.9, BRONZE * 1.08, 0, 0, robe=True, wings=0.85, seg=7, la=((0.24, 0.8, 0.06), (0.24, 1.03, 0.14)), ra=((-0.22, 0.64, 0.1), (-0.2, 0.52, 0.24)))


def people():
    clo = [(0.86, 0.86, 0.84), (0.75, 0.25, 0.2), (0.25, 0.4, 0.62), (0.88, 0.74, 0.35), (0.2, 0.22, 0.26), (0.45, 0.58, 0.45)]
    for k in range(60):
        if k < 28:
            j = int(rng.integers(1, 34)); x, z, y = rng.uniform(-17, 17), 81.0 - 23.6 * (j - 0.5) / 36, 1.0 + 6.6 * j / 36
        elif k < 44:
            x, z, y = rng.uniform(-15, 15), rng.uniform(43, 55), Y_ALTAR
        else:
            x, z, y = rng.uniform(-30, 30), rng.uniform(-8, 3), 26.0
        with A.at(rng.uniform(0, 180), x, z, y):
            A.bx("tela", -0.2, 0.2, 0, 0.82, -0.12, 0.12, (0.24, 0.27, 0.34), "xXzZ"); A.bx("tela", -0.24, 0.24, 0.82, 1.45, -0.14, 0.14, clo[k % 6], "xXzZY"); A.bx("tela", -0.1, 0.1, 1.45, 1.72, -0.1, 0.1, (0.72, 0.54, 0.42), "xXzZY")


if __name__ == "__main__":
    lower(); wing(-1); wing(1); altar(); base(); portico()
    mirrored(propylaeum)
    for s, t in ((-1, "PATRIAE UNITATI"), (1, "CIVIVM LIBERTATI")):
        with A.at(0, s * 45.7, PORCH_Z):
            A.letters(t, 53.5, 0.05, 0.125, (0.42, 0.38, 0.33), "stone")
    people()
    A.save("Q506234", None, vary=0.10, freq=0.12, join={"tela": "hierro", "glass": "hierro"})
