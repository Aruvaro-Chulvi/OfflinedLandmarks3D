"""
Fontana di Trevi (Q185382), Piazza di Trevi, Rome — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: designed by Nicola Salvi (1697–1751), begun 1732, completed by Giuseppe Pannini and inaugurated in
1762; Oceanus by Pietro Bracci, Abundance and Health by Filippo della Valle; the backdrop is the south façade of
the Palazzo Poli. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 13448560 (the fountain, Q185382): its back line is the façade, 47.1 m (x −23.45…23.64
  here), its curved front edge is the top of the steps of the little square (z 15.2). Its centroid is the
  origin; its long axis faces 160.5° (the fountain looks SSE, towards the Quirinal end of the square).
- OSM way 131235552 (the water of the basin, with the edge of the reef), way 474067619 (the rim of the basin),
  way 1003417119 (the retaining wall on the east side), steps 474068522 (10 steps down to the basin walk).
- OSM way 131235596 (Palazzo Poli): the block behind, 49.8 × 36 m, with its wings to the north.
- Wikipedia: 26.3 m high and 49.15 m wide. Heights measured on near-frontal Commons photos scaled by the OSM
  width (Fontaine Trevi - Rome.jpg, Panorama of Trevi fountain 2015.jpg): basement 3.3 m, giant Corinthian
  order to 14.8 m on the wings (columns to 15.6 m in the centre), main cornice 17.2 / 18.6 m, palace attic
  19.5 m, central attic 22.5 m, balustrade 24.0 m, top of the papal arms 29.3 m above the foot of the façade,
  which stands at the level of the basin walk, 1.6 m below the square (26.3 m above the walk to the attic
  statues' heads and the arms' base is how most sources quote it; our photos give the arms ~3 m more).
- Abundance (viewer's left, cornucopia) and Health (right, cup and snake) in the side niches; the agitated
  horse on the left, the placid one on the right; four allegories on the attic; Clement XII's arms with two
  Fames on top; the "ace of cups" vase on the east parapet.
Sculpture is stylised: volumes and silhouettes, as seen from the air or across the square.

Axes (docs/MODEL_SPEC.md): +Y up, the fountain faces +Z, origin on the ground at the centroid of the fountain
(OSM relation 13448560); y = 0 is the level of the square at the top of the steps.

    python model_sources/Q185382_fontana_di_trevi.py   -> models/Q185382/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import GLASS, Mesh, merge, box, cyl, lathe, tube, grid, cap, walls, extrude, offset, ring_area, write_glb, fbm, sstep, crumple  # noqa: E402

rng = np.random.default_rng(1762)

TRAV = np.array((0.86, 0.82, 0.74))       # travertine of the façade
TRAV_D = np.array((0.74, 0.70, 0.62))
TRAV_L = np.array((0.92, 0.89, 0.82))
MARBLE = np.array((0.93, 0.92, 0.88))     # the statues (Carrara marble)
ROCK = np.array((0.85, 0.81, 0.72))       # travertine reef
STUCCO = np.array((0.87, 0.74, 0.52))     # the other façades of the palace
TILE = np.array((0.66, 0.40, 0.29))
GLASSC = np.array((0.24, 0.26, 0.27))
DARK = np.array((0.36, 0.34, 0.31))
PAVE = np.array((0.68, 0.65, 0.60))
WATER = np.array((0.38, 0.72, 0.74))
FOAM = np.array((0.86, 0.93, 0.95))

FY = -1.8            # foot of the façade = level of the basin walk
WALK = -1.6          # basin walk
WY = -1.75           # water
ZF = -13.4           # façade wall plane
XC = 0.1             # centre of the façade
XL, XR = -23.45, 23.64


def H(h):
    return FY + h


def jit(c, s=0.02):
    return tuple(np.clip(np.asarray(c) * (1 + rng.normal(0, s)), 0, 1))


# ── OSM outlines in model x/z (heading 160.5, origin the centroid of relation 13448560) ─────────────────────
REL = [(23.643, -13.361), (16.766, -13.357), (-13.426, -13.385), (-14.017, -13.359), (-23.447, -13.352),
       (-22.637, -8.752), (-21.988, -7.379), (-21.755, -6.743), (-21.34, -5.406), (-20.379, 7.342), (-20.231, 8.242),
       (-19.685, 9.708), (-19.239, 10.314), (-18.869, 10.81), (-17.78, 11.785), (-16.501, 12.674), (-15.146, 13.472),
       (-13.528, 14.222), (-11.985, 14.662), (-10.363, 14.93), (-6.947, 15.126), (0.556, 15.191), (7.691, 15.255),
       (11.847, 15.077), (13.546, 14.678), (15.161, 14.071), (16.178, 13.559), (17.088, 12.904), (17.669, 12.06),
       (21.966, -3.904), (22.686, -6.583)]
POLI = [(-23.45, -13.35), (-23.45, -24.8), (-26.11, -24.8), (-26.112, -26.167), (-26.056, -36.245), (-26.034, -40.185),
        (-9.177, -40.06), (-9.193, -37.179), (-6.919, -37.163), (-6.995, -24.818), (0.473, -24.753), (0.585, -37.298),
        (0.604, -38.47), (6.498, -38.386), (6.873, -49.388), (17.654, -49.034), (20.736, -48.614), (17.872, -39.978),
        (26.614, -39.286), (26.069, -34.142), (24.122, -33.888), (23.638, -13.357)]
WATER_XZ = [(-15.595, -0.432), (-15.548, 2.318), (-14.387, 4.532), (-13.574, 5.468), (-11.56, 6.841), (-9.159, 7.444),
            (8.425, 7.355), (11.527, 6.651), (13.333, 5.428), (14.68, 3.714), (15.279, 1.923), (15.239, -0.825),
            (16.581, -0.762), (16.563, -5.706), (16.756, -5.979), (16.901, -6.363), (16.822, -6.91), (16.629, -7.285),
            (16.331, -7.661), (16.112, -8.163), (16.031, -8.804), (16.203, -9.462), (16.449, -10.082), (16.869, -10.77),
            (17.091, -11.398), (17.267, -12.019), (17.282, -12.509), (17.158, -12.93), (16.762, -13.353), (16.322, -13.179),
            (15.949, -12.922), (15.577, -12.641), (15.107, -12.384), (14.854, -12.167), (14.158, -10.175), (14.067, -9.571),
            (13.906, -9.215), (13.58, -8.742), (13.525, -8.29), (13.872, -7.554), (14.094, -6.663), (13.958, -5.709),
            (13.621, -4.756), (13.4, -4.705), (12.775, -4.679), (12.229, -4.754), (11.65, -4.959), (11.61, -4.349),
            (11.834, -3.763), (12.006, -3.054), (11.505, -2.583), (10.859, -2.376), (10.175, -2.383), (8.949, -1.756),
            (7.767, -1.326), (7.309, -1.053), (7.202, -1.397), (7.654, -2.026), (6.002, -1.586), (4.602, -1.41),
            (4.291, -1.85), (4.393, -2.262), (4.768, -2.801), (4.747, -3.386), (4.314, -3.881), (3.493, -4.395),
            (3.149, -4.989), (2.594, -4.019), (2.08, -3.611), (1.002, -3.027), (0.18, -2.67), (-0.68, -2.48),
            (-1.629, -2.733), (-2.533, -3.56), (-3.476, -4.601), (-4.134, -4.881), (-4.9, -4.858), (-5.327, -4.596),
            (-4.909, -4.06), (-5.075, -3.517), (-5.609, -3.153), (-6.413, -3.343), (-6.834, -3.398), (-7.218, -2.886),
            (-7.767, -2.503), (-8.352, -2.64), (-8.749, -3.086), (-9.148, -3.699), (-9.901, -4.107), (-10.543, -4.382),
            (-11.444, -4.3), (-12.323, -4.081), (-13.246, -3.984), (-13.948, -4.362), (-14.012, -4.903), (-13.705, -5.796),
            (-13.392, -6.58), (-13.155, -7.074), (-12.663, -7.395), (-12.16, -7.547), (-12.01, -7.823), (-11.614, -7.848),
            (-11.704, -8.115), (-11.683, -8.497), (-11.296, -8.819), (-10.9, -8.868), (-10.458, -8.699), (-10.547, -8.896),
            (-10.738, -9.176), (-10.785, -9.64), (-10.511, -9.943), (-10.004, -9.858), (-9.751, -10.099), (-9.541, -10.543),
            (-9.99, -10.667), (-10.433, -10.611), (-10.808, -10.72), (-11.37, -10.872), (-11.943, -10.745), (-12.195, -10.481),
            (-12.462, -10.375), (-12.811, -10.334), (-12.984, -10.713), (-12.958, -11.011), (-13.072, -11.286),
            (-13.16, -11.636), (-13.379, -11.937), (-13.516, -12.221), (-13.409, -13.02), (-13.431, -13.381),
            (-14.021, -13.355), (-14.406, -13.137), (-14.688, -12.837), (-14.912, -12.504), (-15.054, -12.153),
            (-15.379, -11.832), (-15.846, -11.656), (-16.373, -11.56), (-16.661, -11.367), (-16.839, -11.089),
            (-16.907, -10.724), (-16.838, -10.322), (-16.506, -9.769), (-16.497, -9.495), (-16.588, -9.162),
            (-17.098, -8.741), (-17.242, -8.309), (-17.054, -7.972), (-16.667, -7.846), (-16.158, -8.067), (-15.664, -8.045),
            (-15.324, -7.536), (-14.995, -6.901), (-15.046, -6.235), (-15.658, -5.427), (-16.198, -4.77), (-16.973, -4.396),
            (-16.958, -0.538)]
RIM = [(-18.078, -7.368), (-18.069, -4.36), (-16.973, -4.396), (-16.958, -0.538), (-15.595, -0.432), (-15.548, 2.318),
       (-14.387, 4.532), (-13.574, 5.468), (-11.56, 6.841), (-9.159, 7.444), (8.425, 7.355), (11.527, 6.651),
       (13.333, 5.428), (14.68, 3.714), (15.279, 1.923), (15.239, -0.825), (16.581, -0.762), (16.563, -5.706)]


# ── Small helpers ────────────────────────────────────────────────────────────
def bx(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ell(rx, ry, rz, c, seg=12, rings=7):
    return sphere(1.0, c, seg, rings).S(rx, ry, rz)


def limb(p0, p1, r0, r1, c, seg=8):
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


def mirror_x(m, about=0.0):
    n = m.copy(); n.v[:, 0] = 2 * about - n.v[:, 0]; n.f = n.f[:, ::-1]; return n


def fquad(x0, x1, y0, y1, z, c):
    """A flat rectangle facing +Z at depth z (windows, panels, inscriptions)."""
    return Mesh([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2), (0, 2, 3)], c)


def equad(p0, p1, y0, y1, c, eps=0.05):
    """A rectangle on the wall from p0 to p1 (x, z), pushed eps outwards (the wall faces right of p0->p1 in plan)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0; d /= np.linalg.norm(d)
    n = np.array([d[1], -d[0]]) * eps
    a, b = p0 + n, p1 + n
    return Mesh([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], [(0, 2, 1), (0, 3, 2)], c)


def hip(x0, x1, z0, z1, y, c, slope=0.47, eave=0.5):
    """A hipped tiled roof over a rectangle, its ridge along the longer side."""
    x0, x1, z0, z1 = x0 - eave, x1 + eave, z0 - eave, z1 + eave
    w, d = x1 - x0, z1 - z0
    h = slope * min(w, d) / 2
    if w >= d:
        r0, r1 = (x0 + d / 2, y + h, (z0 + z1) / 2), (x1 - d / 2, y + h, (z0 + z1) / 2)
        faces = [[(x0, y, z1), (x1, y, z1), r1, r0], [(x1, y, z0), (x0, y, z0), r0, r1],
                 [(x0, y, z0), (x0, y, z1), r0], [(x1, y, z1), (x1, y, z0), r1]]
    else:
        r0, r1 = ((x0 + x1) / 2, y + h, z0 + w / 2), ((x0 + x1) / 2, y + h, z1 - w / 2)
        faces = [[(x1, y, z1), (x1, y, z0), r0, r1], [(x0, y, z0), (x0, y, z1), r1, r0],
                 [(x0, y, z1), (x1, y, z1), r1], [(x1, y, z0), (x0, y, z0), r0]]
    out = []
    for f in faces:
        f = [tuple(map(float, p)) for p in f]
        if len(f) == 4:
            out.append(Mesh(f, [(0, 2, 1), (0, 3, 2)], jit(c, 0.03)))
        else:
            out.append(Mesh(f, [(0, 2, 1)], jit(c, 0.03)))
    m = merge(out)
    # face the outside
    cen = np.array([(x0 + x1) / 2, y, (z0 + z1) / 2])
    a, b, cc = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nr = np.cross(b - a, cc - a)
    flip = np.einsum("ij,ij->i", nr, (a + b + cc) / 3 - cen) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def in_poly(px, pz, P):
    P = np.asarray(P, float)
    x, z = P[:, 0], P[:, 1]
    xj, zj = np.roll(x, 1), np.roll(z, 1)
    ins = np.zeros(px.shape, bool)
    for a, b, c, d in zip(x, z, xj, zj):
        cond = ((b > pz) != (d > pz)) & (px < (c - a) * (pz - b) / ((d - b) if d != b else 1e-12) + a)
        ins ^= cond
    return ins


def dist_poly(px, pz, P):
    P = np.asarray(P, float)
    best = np.full(px.shape, np.inf)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        ab = b - a
        L2 = float(ab @ ab) or 1e-12
        t = np.clip(((px - a[0]) * ab[0] + (pz - a[1]) * ab[1]) / L2, 0, 1)
        dx, dz = px - (a[0] + t * ab[0]), pz - (a[1] + t * ab[1])
        best = np.minimum(best, np.hypot(dx, dz))
    return best


# ── Figures ──────────────────────────────────────────────────────────────────
def robed(h, c, attr=None):
    """A standing woman in a long robe, facing +Z, feet at y = 0; attr: 'cornucopia', 'cup', 'raised', 'wreath'."""
    s = h / 3.3
    cd = tuple(np.asarray(c) * 0.9)
    out = [lathe([(0.55, 0.0), (0.6, 0.15), (0.5, 0.9), (0.42, 1.5), (0.4, 1.95), (0.46, 2.25), (0.42, 2.5),
                  (0.3, 2.68), (0.0, 2.72)], c, 12).S(s, s, s * 0.72)]
    out.append(ell(0.36, 0.5, 0.3, cd).T(0.12, 1.3, 0.12).S(s))                 # bent knee in the drapery
    out.append(limb((0, 2.62 * s, 0), (0, 2.85 * s, 0.02 * s), 0.1 * s, 0.09 * s, c))
    out.append(ell(0.18, 0.23, 0.2, c).T(0, 3.03, 0.03).S(s))                  # head
    out.append(ell(0.2, 0.12, 0.2, cd).T(0, 3.18, -0.03).S(s))                 # hair
    # arms
    if attr == "cornucopia":
        out.append(limb((0.38 * s, 2.45 * s, 0), (0.45 * s, 1.85 * s, 0.25 * s), 0.1 * s, 0.08 * s, c))
        out.append(tube([(0.5 * s, 1.5 * s, 0.25 * s), (0.62 * s, 2.0 * s, 0.35 * s), (0.62 * s, 2.55 * s, 0.4 * s),
                         (0.5 * s, 2.95 * s, 0.4 * s)], 0.13 * s, cd, 8))
        out.append(ell(0.28, 0.2, 0.25, cd).T(0.48, 3.02, 0.4).S(s))           # fruit spilling out
        out.append(limb((-0.38 * s, 2.45 * s, 0), (-0.42 * s, 1.75 * s, 0.2 * s), 0.1 * s, 0.08 * s, c))
    elif attr == "cup":
        out.append(limb((-0.38 * s, 2.45 * s, 0), (-0.45 * s, 2.0 * s, 0.4 * s), 0.1 * s, 0.08 * s, c))
        out.append(lathe([(0, 0), (0.16, 0.05), (0.18, 0.2), (0, 0.2)], cd, 10).S(s).T(-0.45 * s, 2.0 * s, 0.55 * s))
        out.append(limb((0.38 * s, 2.45 * s, 0), (0.48 * s, 1.75 * s, 0.25 * s), 0.1 * s, 0.08 * s, c))
        out.append(tube([(0.5 * s, 1.7 * s, 0.3 * s), (0.2 * s, 2.0 * s, 0.5 * s), (-0.3 * s, 2.1 * s, 0.55 * s),
                         (-0.45 * s, 2.25 * s, 0.55 * s)], 0.05 * s, cd, 6))  # snake drinking from the cup
    elif attr == "raised":
        out.append(limb((0.38 * s, 2.45 * s, 0), (0.6 * s, 3.2 * s, 0.25 * s), 0.1 * s, 0.08 * s, c))
        out.append(limb((-0.38 * s, 2.45 * s, 0), (-0.45 * s, 1.85 * s, 0.25 * s), 0.1 * s, 0.08 * s, c))
        out.append(ell(0.2, 0.2, 0.2, cd).T(0.62, 3.35, 0.27).S(s))
    else:
        out.append(limb((0.38 * s, 2.45 * s, 0), (0.42 * s, 1.95 * s, 0.35 * s), 0.1 * s, 0.08 * s, c))
        out.append(limb((-0.38 * s, 2.45 * s, 0), (-0.42 * s, 1.95 * s, 0.35 * s), 0.1 * s, 0.08 * s, c))
        out.append(ell(0.45, 0.3, 0.2, cd).T(0, 1.85, 0.45).S(s))               # a basket / sheaf held in front
    return merge(out)


def oceanus(c):
    """Oceanus striding forward, 5.6 m, his mantle billowing behind, right arm (−X) stretched out."""
    cd = tuple(np.asarray(c) * 0.9)
    out = []
    # legs, the left one forward and lower (stepping down from the shell)
    out.append(limb((0.35, 2.6, 0.0), (0.4, 1.4, 0.55), 0.33, 0.24, c))
    out.append(limb((0.4, 1.4, 0.55), (0.4, 0.15, 0.6), 0.24, 0.16, c))
    out.append(limb((-0.35, 2.6, 0.0), (-0.45, 1.5, -0.35), 0.33, 0.24, c))
    out.append(limb((-0.45, 1.5, -0.35), (-0.5, 0.15, -0.2), 0.24, 0.16, c))
    out.append(ell(0.55, 0.45, 0.4, c).T(0, 2.75, 0))                         # hips
    out.append(lathe([(0.48, 0.0), (0.5, 0.35), (0.62, 0.9), (0.66, 1.2), (0.45, 1.45), (0.0, 1.5)], c, 12)
               .S(1, 1, 0.65).T(0, 2.9, 0))                                    # torso
    out.append(limb((0, 4.35, 0), (0, 4.6, 0.02), 0.17, 0.16, c))
    out.append(ell(0.26, 0.32, 0.28, c).T(0, 4.85, 0.04))                     # head
    out.append(ell(0.24, 0.32, 0.18, cd).T(0, 4.6, 0.18))                     # beard
    out.append(ell(0.3, 0.16, 0.3, cd).T(0, 5.08, -0.02))                     # hair
    out.append(limb((-0.6, 4.2, 0), (-1.25, 3.85, 0.45), 0.17, 0.13, c))      # right arm out over the horses
    out.append(limb((-1.25, 3.85, 0.45), (-1.75, 3.75, 0.95), 0.13, 0.1, c))
    out.append(limb((0.6, 4.2, 0), (0.75, 3.5, 0.15), 0.17, 0.13, c))         # left arm down at the side
    out.append(limb((0.75, 3.5, 0.15), (0.8, 2.9, 0.4), 0.13, 0.1, c))
    # the mantle: across the hips and billowing behind the shoulders
    out.append(lathe([(0.6, 0.0), (0.72, 0.4), (0.58, 0.85), (0.0, 0.9)], cd, 12).S(1, 1, 0.8).T(0.05, 2.05, 0))
    out.append(ell(0.8, 1.3, 0.28, cd).R(0, 0, 0.3).T(0.35, 3.5, -0.5))
    out.append(ell(0.45, 1.0, 0.3, cd).T(-0.7, 2.8, -0.45))
    return merge(out)


def shell_car(c):
    """The scallop-shell chariot, about 4.5 m across, hinge at the back."""
    cd = tuple(np.asarray(c) * 0.88)
    out = []
    for a in np.linspace(-1.1, 1.1, 9):
        rib = ell(0.32, 0.28, 1.25, c if abs(a) % 0.5 < 0.25 else cd, 8, 5)
        rib.T(0, 0, 1.15).R(-0.35, a, 0)
        out.append(rib)
    out.append(ell(1.7, 0.7, 1.3, cd, 14, 6).T(0, -0.25, 0.9))                 # body under the ribs
    return merge(out)


def hippocamp(c, rear=True):
    """A winged sea-horse leaping forward (+Z): horse forequarters, fish tail coiling behind."""
    cd = tuple(np.asarray(c) * 0.88)
    out = []
    lift = 0.55 if rear else 0.15                                               # the agitated one rears up
    out.append(ell(0.55, 0.62, 1.05, c).R(-lift * 0.6, 0, 0).T(0, 1.35, 0.1))  # chest and body
    out.append(limb((0, 1.6 + lift * 0.4, 0.75), (0, 2.45 + lift * 0.8, 1.25), 0.36, 0.24, c))   # neck
    out.append(ell(0.22, 0.25, 0.48, c).R(0.5, 0, 0).T(0, 2.6 + lift * 0.8, 1.55))              # head
    out.append(ell(0.08, 0.28, 0.5, cd).T(0, 2.45 + lift * 0.8, 1.05))                            # mane
    for s in (-1, 1):
        out.append(limb((s * 0.3, 1.2, 0.7), (s * 0.35, 1.25 + lift, 1.35), 0.15, 0.11, c))        # forelegs
        out.append(limb((s * 0.35, 1.25 + lift, 1.35), (s * 0.35, 0.75 + lift, 1.65), 0.11, 0.09, c))
        out.append(ell(0.08, 0.35, 0.6, cd).R(0.7, s * 0.35, s * 0.4).T(s * 0.62, 1.95, -0.1))     # wings
    out.append(tube([(0, 1.15, -0.7), (0, 0.85, -1.5), (0.35, 0.8, -2.2), (0.6, 1.25, -2.7), (0.45, 1.75, -2.85)],
                    0.38, c, 8))                                                                    # fish tail
    out.append(ell(0.1, 0.45, 0.35, cd).T(0.45, 1.95, -2.9))                                        # fin
    return merge(out)


def triton(c, conch=False):
    """A triton: man's torso on a scaly fish tail, half lying on the rock; the tail coils behind."""
    cd = tuple(np.asarray(c) * 0.9)
    out = [lathe([(0.38, 0.0), (0.42, 0.4), (0.5, 0.8), (0.36, 1.05), (0.0, 1.1)], c, 10).S(1, 1, 0.7).T(0, 0.7, 0)]
    out.append(ell(0.2, 0.25, 0.22, c).T(0, 2.0, 0.05))
    out.append(ell(0.22, 0.12, 0.22, cd).T(0, 2.18, 0.0))
    out.append(tube([(0, 0.75, 0), (0.1, 0.35, -0.6), (0.4, 0.3, -1.3), (0.6, 0.6, -1.8)], 0.3, c, 8))
    out.append(ell(0.08, 0.35, 0.3, cd).T(0.65, 0.85, -1.95))
    if conch:
        out.append(limb((0.4, 1.6, 0), (0.25, 1.85, 0.4), 0.1, 0.08, c))
        out.append(lathe([(0, 0), (0.12, 0.15), (0.06, 0.5), (0, 0.55)], cd, 8).R(1.2, 0, 0).T(0.05, 1.95, 0.35))
        out.append(limb((-0.4, 1.6, 0), (-0.45, 1.3, 0.4), 0.1, 0.08, c))
    else:
        out.append(limb((-0.4, 1.6, 0), (-0.3, 2.1, 0.7), 0.1, 0.08, c))   # reaching up to the bridle
        out.append(limb((0.4, 1.6, 0), (0.5, 1.2, 0.45), 0.1, 0.08, c))
    return merge(out)


def fame(c, side):
    """A winged Fame reclining by the arms, blowing a long trumpet outwards (side ±1 = towards ±X)."""
    cd = tuple(np.asarray(c) * 0.9)
    out = [robed(2.4, c, "raised").R(0, 0, side * 0.35)]
    out.append(ell(0.12, 1.0, 0.45, cd).R(0, 0, -side * 0.5).T(-side * 0.55, 2.4, -0.3))
    out.append(tube([(side * 0.3, 2.3, 0.2), (side * 0.85, 2.55, 0.3)], 0.06, cd, 6))
    return merge(out)


# ── The façade of the Palazzo Poli ───────────────────────────────────────────
def poli_block():
    """The whole block: travertine front, ochre stucco elsewhere, hipped tiled roofs."""
    out = []
    top = H(19.5)
    out.append(extrude(POLI, -5.0, top - 0.6, jit(STUCCO), top_c=TILE))
    out.append(walls(offset(POLI, 0.35), top - 0.6, top, jit(TRAV_D)))          # crowning cornice all round
    out.append(cap(offset(POLI, 0.35), top, TRAV_D, holes=[POLI]))
    roofs = [(-23.45, 23.64, -24.8, -13.4), (-26.1, -7.0, -40.1, -24.8), (0.5, 24.1, -38.4, -24.8),
             (6.7, 18.5, -49.0, -38.4), (17.9, 26.4, -39.6, -34.0)]
    for x0, x1, z0, z1 in roofs:
        out.append(hip(x0, x1, z0, z1, top, TILE))
    # windows on the stucco façades: four rows (ground floor, piano nobile, second floor, mezzanine)
    P = POLI if ring_area(POLI) > 0 else POLI[::-1]
    for i in range(len(P)):
        a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)])
        if abs(a[1] - ZF) < 0.2 and abs(b[1] - ZF) < 0.2:
            continue                                   # the travertine front is done separately
        L = float(np.linalg.norm(b - a))
        n = int(L // 3.8)
        if n < 1:
            continue
        d = (b - a) / L
        for k in range(n):
            t = (k + 0.5) * L / n
            p0, p1 = a + d * (t - 0.6), a + d * (t + 0.6)
            for y0, y1 in ((H(1.2), H(3.6)), (H(5.4), H(8.2)), (H(10.6), H(13.0)), (H(15.6), H(17.2))):
                out.append(equad(p0, p1, y0, y1, GLASSC))
                out.append(equad(a + d * (t - 0.75), a + d * (t + 0.75), y0 - 0.25, y0, TRAV, 0.07))
    return out


def wing_facade(side):
    """One side wing of the travertine front (side −1 = west/left, +1 = east/right), seen from the square."""
    out = []
    zf = ZF
    u0, u1 = 10.9, 23.6 if side > 0 else 23.55
    sgn = side

    def X(u):
        return XC + sgn * u

    def span(ua, ub):
        a, b = sorted((X(ua), X(ub)))
        return a, b
    a, b = span(u0, u1)
    out.append(bx(a, b, H(0) - 3.0, H(19.5), zf, zf + 0.3, jit(TRAV)))                    # the travertine skin
    out.append(bx(a, b, H(0) - 3.0, H(3.3), zf, zf + 0.6, jit(TRAV_D)))                   # rusticated basement
    out.append(bx(a, b, H(3.1), H(3.5), zf, zf + 0.75, TRAV))                             # its cornice
    # giant pilasters
    for u in (14.1, 18.2, 22.4):
        p0, p1 = span(u - 0.55, u + 0.55)
        out.append(bx(p0, p1, H(3.5), H(14.0), zf, zf + 0.75, jit(TRAV_L)))
        out.append(bx(p0 - 0.12, p1 + 0.12, H(14.0), H(14.8), zf, zf + 0.9, jit(TRAV_D)))   # capital
    # entablature, cornice, attic storey with its small windows and the crowning cornice
    out.append(bx(a, b, H(14.8), H(16.6), zf, zf + 0.8, jit(TRAV)))
    out.append(bx(a - (0.3 if side < 0 else 0), b + (0.3 if side > 0 else 0), H(16.6), H(17.2), zf, zf + 1.3, TRAV_D))
    out.append(bx(a, b, H(17.2), H(19.0), zf, zf + 0.5, jit(TRAV)))
    out.append(bx(a - (0.3 if side < 0 else 0), b + (0.3 if side > 0 else 0), H(19.0), H(19.5), zf, zf + 0.9, TRAV_D))
    for u in (12.1, 16.15, 20.2):
        w0, w1 = span(u - 0.55, u + 0.55)
        # basement window with grille
        out.append(fquad(w0, w1, H(0.6), H(2.3), zf + 0.62, DARK))
        # piano nobile: balcony, window, pediment
        out.append(bx(w0 - 0.35, w1 + 0.35, H(3.6), H(4.6), zf, zf + 1.0, jit(TRAV_L)))
        out.append(bx(w0 - 0.25, w1 + 0.25, H(5.1), H(8.0), zf, zf + 0.5, jit(TRAV_L)))
        out.append(fquad(w0, w1, H(5.3), H(7.8), zf + 0.52, GLASSC))
        ped = Mesh([(w0 - 0.5, H(8.0), zf + 0.6), (w1 + 0.5, H(8.0), zf + 0.6), ((w0 + w1) / 2, H(9.0), zf + 0.6),
                    (w0 - 0.5, H(8.0), zf + 0.3), (w1 + 0.5, H(8.0), zf + 0.3), ((w0 + w1) / 2, H(9.0), zf + 0.3)],
                   [(0, 1, 2), (3, 5, 4), (0, 2, 5), (0, 5, 3), (1, 4, 5), (1, 5, 2)], TRAV)
        out.append(ped)
        out.append(bx(a, b, H(10.0), H(10.35), zf, zf + 0.5, TRAV) if u == 12.1 else Mesh())   # string course
        # second floor: balcony, window with an arched head
        out.append(bx(w0 - 0.3, w1 + 0.3, H(10.5), H(11.3), zf, zf + 0.8, jit(TRAV_L)))
        out.append(bx(w0 - 0.25, w1 + 0.25, H(11.6), H(14.3), zf, zf + 0.45, jit(TRAV_L)))
        out.append(fquad(w0, w1, H(11.8), H(14.1), zf + 0.47, GLASSC))
        out.append(cyl(0.95, 0.95, 0.35, TRAV, 10).R(math.pi / 2, 0, 0).T((w0 + w1) / 2, H(14.4), zf + 0.1))
        # attic window
        out.append(fquad(w0 + 0.1, w1 - 0.1, H(17.6), H(18.6), zf + 0.52, GLASSC))
    return out


def centre_facade():
    """The triumphal arch: piers with the side niches, four columns, the great niche with its half-dome,
    the entablature, the attic with the inscription, the balustrade, four statues and the papal arms."""
    out, stat = [], []
    zf, zc = ZF, -11.0                    # wall plane, front of the projecting arch
    U = 10.9
    # the front of the arch, an outline in (u, h) extruded from the wall to zc
    arc = [(3.0 * math.cos(t), 10.5 + 3.0 * math.sin(t)) for t in np.linspace(0, math.pi, 13)]
    sil = [(-U, -3.0), (-3.0, -3.0)] + [(-3.0, 10.5)] + arc[::-1][1:-1] + [(3.0, 10.5), (3.0, -3.0), (U, -3.0),
                                                                             (U, 18.6), (-U, 18.6)]
    sil = [(XC + u, h) for u, h in sil]
    m = extrude(sil, -zc, -zf, jit(TRAV), top=False, bottom=True)         # y = depth for now
    m.R(-math.pi / 2, 0, 0)                                               # (x, depth, h) -> (x, h, -depth)
    m.v[:, 1] += FY
    out.append(m)
    # archivolt
    for k in range(12):
        t0, t1 = math.pi * k / 12, math.pi * (k + 1) / 12
        tm = (t0 + t1) / 2
        seg = box(0.95 * 2 * 3.5 * math.sin(math.pi / 24), 0.75, 0.25, TRAV_L if k % 2 else TRAV, bottom=False)
        seg.R(0, 0, tm + math.pi / 2).T(XC + 3.38 * math.cos(tm), H(10.5) + 3.38 * math.sin(tm), zc + 0.12)
        out.append(seg)
    out.append(bx(XC - 0.45, XC + 0.45, H(13.2), H(14.4), zc, zc + 0.4, TRAV_L))              # keystone
    # the exedra: half cylinder and coffered half-dome, 2.3 m deep
    apse = lathe([(3.0, H(-1.0)), (3.0, H(10.5))], jit(TRAV_D), 24)
    apse.v[:, 2] *= 0.77
    keep = apse.v[:, 2] <= 1e-6
    apse = _cut(apse, keep)
    out.append(apse.T(XC, 0, zc))
    dome = lathe([(3.0 * math.cos(t), H(10.5) + 3.0 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 6)], (0.66, 0.6, 0.5), 24)
    dome.v[:, 2] *= 0.77
    dome = _cut(dome, dome.v[:, 2] <= 1e-6)
    dome.paint(lambda v: np.where(((np.floor((v[:, 1] - H(10.5)) / 0.55) + np.floor(np.arctan2(v[:, 2], v[:, 0] - XC) / 0.26)) % 2)[:, None] > 0,
                                  np.array([0.6, 0.55, 0.46]), np.array([0.78, 0.73, 0.63])))
    out.append(dome.T(XC, 0, zc))
    out.append(bx(XC - 3.2, XC + 3.2, H(9.9), H(10.5), zc - 2.4, zc + 0.2, TRAV_L))           # impost cornice
    # small columns of the exedra
    for su in (-1, 1):
        for u, z in ((3.45, zc + 0.35), (2.55, zc - 1.6)):
            out.append(cyl(0.38, 0.33, 6.0, jit(TRAV_L), 10).T(XC + su * u, H(3.3), z))
            out.append(cyl(0.36, 0.5, 0.6, TRAV, 10).T(XC + su * u, H(9.3), z))
    # side niches with Abundance (left) and Health (right), relief panels above
    for su, attr in ((-1, "cornucopia"), (1, "cup")):
        u = 7.3
        out.append(fquad(XC + su * u - 1.25, XC + su * u + 1.25, H(4.0), H(9.3), zc + 0.01, (0.55, 0.52, 0.46)))
        out.append(bx(XC + su * u - 1.5, XC + su * u + 1.5, H(3.6), H(4.0), zc, zc + 0.6, TRAV_L))
        out.append(bx(XC + su * u - 1.5, XC + su * u + 1.5, H(9.3), H(9.7), zc, zc + 0.35, TRAV_L))
        stat.append(robed(3.4, jit(MARBLE), attr).T(XC + su * u, H(4.0), zc + 0.45))
        # relief panel (Agrippa / the virgin showing the spring): frame and a few figures in low relief
        out.append(bx(XC + su * u - 1.4, XC + su * u + 1.4, H(10.8), H(14.6), zc, zc + 0.2, TRAV_L))
        out.append(fquad(XC + su * u - 1.2, XC + su * u + 1.2, H(11.0), H(14.4), zc + 0.21, (0.72, 0.68, 0.6)))
        for k, du in enumerate((-0.65, 0.05, 0.7)):
            hh = 2.2 - 0.3 * k
            stat.append(bx(XC + su * u + du - 0.22, XC + su * u + du + 0.22, H(11.4), H(11.4) + hh, zc + 0.2, zc + 0.38, MARBLE))
            stat.append(ell(0.17, 0.2, 0.12, MARBLE, 8, 5).T(XC + su * u + du, H(11.6) + hh, zc + 0.3))
    # the four giant columns on pedestals, capitals, and the entablature breaking forward over them
    for u in (-10.0, -4.6, 4.6, 10.0):
        x = XC + u
        out.append(bx(x - 1.1, x + 1.1, H(-2.0), H(3.3), zc - 0.2, zc + 2.0, jit(TRAV)))
        out.append(bx(x - 1.2, x + 1.2, H(3.0), H(3.3), zc - 0.2, zc + 2.1, TRAV_L))
        out.append(cyl(0.95, 0.95, 0.5, TRAV_L, 16).T(x, H(3.3), zc + 0.95))
        out.append(cyl(0.8, 0.68, 10.7, jit(TRAV_L), 16).T(x, H(3.8), zc + 0.95))
        out.append(cyl(0.7, 1.05, 1.1, jit(TRAV_D), 12).T(x, H(14.5), zc + 0.95))
        out.append(bx(x - 1.15, x + 1.15, H(15.6), H(15.75), zc - 0.2, zc + 2.15, TRAV))
        out.append(bx(x - 1.15, x + 1.15, H(15.75), H(17.9), zc - 0.2, zc + 2.05, jit(TRAV)))
        out.append(bx(x - 1.4, x + 1.4, H(17.9), H(18.6), zc - 0.2, zc + 2.45, TRAV_D))
        # pedestal for the statue on the attic
        out.append(bx(x - 0.9, x + 0.9, H(18.6), H(19.4), zc - 0.2, zc + 1.6, jit(TRAV)))
    out.append(bx(XC - U - 0.3, XC + U + 0.3, H(15.6), H(17.9), zf, zc + 0.6, jit(TRAV)))        # entablature
    out.append(fquad(XC - 3.8, XC + 3.8, H(16.2), H(17.0), zc + 0.61, (0.5, 0.46, 0.4)))          # PERFECIT BENEDICTVS…
    out.append(bx(XC - U - 0.6, XC + U + 0.6, H(17.9), H(18.6), zf, zc + 1.0, TRAV_D))           # cornice
    # attic
    out.append(bx(XC - U, XC + U, H(18.6), H(22.0), zf, zc - 0.3, jit(TRAV)))
    out.append(bx(XC - U - 0.3, XC + U + 0.3, H(22.0), H(22.5), zf, zc + 0.1, TRAV_D))
    out.append(bx(XC - 3.7, XC + 3.7, H(19.2), H(21.6), zc - 0.3, zc - 0.15, TRAV_L))           # inscription table
    for row in range(4):
        out.append(fquad(XC - 3.2 + row * 0.3, XC + 3.2 - row * 0.3, H(20.95 - row * 0.5), H(21.2 - row * 0.5),
                         zc - 0.14, (0.42, 0.4, 0.36)))
    for su in (-1, 1):
        out.append(bx(XC + su * 7.3 - 1.6, XC + su * 7.3 + 1.6, H(19.4), H(21.4), zc - 0.3, zc - 0.18, TRAV_D))
    # balustrade over the side parts of the attic, end pedestals
    for su in (-1, 1):
        u0, u1 = 3.8, U
        a, b = sorted((XC + su * u0, XC + su * u1))
        out.append(bx(a, b, H(22.5), H(22.75), zf, zc - 0.4, TRAV))
        out.append(bx(a, b, H(23.65), H(23.95), zf, zc - 0.4, TRAV))
        for k in range(int((b - a) / 0.45)):
            out.append(cyl(0.12, 0.12, 0.9, TRAV_L, 6).T(a + 0.25 + k * 0.45, H(22.75), zc - 0.6))
        for u in (u0, u1 - 0.4):
            out.append(bx(XC + su * u - 0.45, XC + su * u + 0.45, H(22.5), H(24.1), zf, zc - 0.3, jit(TRAV)))
    # attic statues: Abundance of fruits, Fertility of the fields, Riches of autumn, Pleasures of the gardens
    for u, attr in ((-10.0, "basket"), (-4.6, "wreath"), (4.6, "cornucopia"), (10.0, "raised")):
        stat.append(robed(3.9, jit(MARBLE), attr if attr != "basket" else None).T(XC + u, H(19.4), zc + 0.7))
    # the papal arms of Clement XII held by two Fames
    ya = H(22.5)
    ar = [bx(XC - 2.6, XC + 2.6, ya, ya + 1.0, zf, zc - 0.5, jit(TRAV))]
    ar.append(ell(1.4, 1.7, 0.35, jit(TRAV_L), 14, 8).T(XC, ya + 2.8, zc - 0.6))                   # shield
    ar.append(ell(1.9, 2.1, 0.3, TRAV_D, 14, 8).T(XC, ya + 2.8, zc - 0.9))                        # cartouche
    ar.append(tube([(XC - 0.9, ya + 3.9, zc - 1.0), (XC + 0.9, ya + 5.3, zc - 1.0)], 0.12, TRAV_D, 6))   # keys
    ar.append(tube([(XC + 0.9, ya + 3.9, zc - 1.0), (XC - 0.9, ya + 5.3, zc - 1.0)], 0.12, TRAV_D, 6))
    ar.append(lathe([(0.55, 0.0), (0.6, 0.35), (0.55, 0.4), (0.5, 0.75), (0.45, 0.8), (0.38, 1.15), (0.3, 1.2),
                     (0.12, 1.45), (0.0, 1.5)], jit(TRAV_L), 12).T(XC, ya + 4.7, zc - 0.7))           # tiara
    ar.append(bx(XC - 0.06, XC + 0.06, ya + 6.15, ya + 6.8, zc - 0.76, zc - 0.64, TRAV_L))           # its cross
    ar.append(bx(XC - 0.22, XC + 0.22, ya + 6.45, ya + 6.57, zc - 0.76, zc - 0.64, TRAV_L))
    out += ar
    for su in (-1, 1):
        stat.append(fame(jit(MARBLE), su).S(1.35).T(XC + su * 2.4, ya + 0.8, zc - 0.5))
    return out, stat


def boulder(r, y, seed=None):
    """An angular block of the reef: a coarse ellipsoid crumpled by noise, flat-ish on top."""
    sd = int(rng.integers(0, 10000)) if seed is None else seed
    m = ell(r * rng.uniform(1.1, 1.5), r * rng.uniform(0.45, 0.7), r, ROCK, 7, 4)
    m.R(0, rng.uniform(0, 3), 0)
    crumple(m, 0.28 * r, 0.9 / r, sd)
    m.v[:, 1] = np.minimum(m.v[:, 1], m.v[:, 1].max() * rng.uniform(0.75, 0.95))
    m.T(0, y, 0)
    k = 0.86 + 0.22 * fbm(m.v, 0.8, sd, 2)
    m.c = np.clip(np.asarray(jit(ROCK, 0.04))[None, :] * k[:, None], 0, 1)
    return m


def _cut(m, keep):
    """Keep only the faces whose three vertices are all kept (to halve a lathe)."""
    fk = keep[m.f].all(1)
    return Mesh(m.v, m.f[fk], m.c)


# ── The reef, the basin, the cascades and the steps ──────────────────────────
def reef():
    x0, x1, z0, z1 = -22.8, 23.2, ZF, 1.0
    nx, nz = 150, 46

    def hf(X, Z):
        d_in = in_poly(X, Z, WATER_XZ)
        d = dist_poly(X, Z, WATER_XZ)
        rel = in_poly(X, Z, [(x, -14.0 if z < -13.0 else z) for x, z in REL])
        u = np.abs(X - XC)
        n1 = fbm(np.stack([X, np.zeros_like(X), Z], -1).reshape(-1, 3), 0.33, 11, 3).reshape(X.shape)
        n2 = fbm(np.stack([X, np.ones_like(X), Z], -1).reshape(-1, 3), 0.9, 23, 2).reshape(X.shape)
        back = sstep(ZF + 7.0, ZF + 0.5, Z)
        centre = sstep(14.5, 9.0, u)                                   # high under the arch, lower at the wings
        corner = sstep(19.0, 22.5, u) * sstep(ZF + 9.0, ZF + 2.0, Z)   # rock piles at both ends
        y = (WY + 0.35 + 1.3 * sstep(0, 2.0, d) + 1.2 * sstep(1.0, 5.0, d) * (0.4 + 0.6 * centre)
             + back * (0.5 + 1.1 * centre) + corner * 3.0 + 1.6 * (n1 - 0.5) + 0.6 * (n2 - 0.5))
        # a ledge of chunky blocks: terrace the heights a little
        y = y - 0.35 * np.sin(y * 2.4)
        y = np.where(d_in, WY - 0.5 - 0.8 * sstep(0, 2.5, d), y)
        side_walk = ((X < -16.9) & (Z > -7.4)) | ((X > 16.4) & (Z > -5.7)) | (Z > -0.3) & ~d_in
        y = np.where(side_walk & ~d_in, np.minimum(y, WALK - 0.25), y)
        y = np.where(rel, y, WALK - 0.4)
        return np.maximum(y, WY - 1.5)

    g = grid(x0, x1, z0, z1, nx, nz, hf, ROCK)
    k = 0.84 + 0.26 * fbm(g.v, 0.7, 5, 3)
    g.c = np.clip(np.asarray(ROCK)[None, :] * k[:, None], 0, 1)
    g.c[g.v[:, 1] < WY + 0.05] *= 0.85
    # drop the faces that stay below the water or the walk everywhere
    lowv = g.v[:, 1] < WY - 0.05
    g.f = g.f[~lowv[g.f].all(1)]
    out = [g]
    # boulders on top for a chunkier silhouette
    for _ in range(70):
        x = rng.uniform(-22, 22.5)
        z = rng.uniform(ZF + 0.5, -2.0)
        if in_poly(np.array([x]), np.array([z]), WATER_XZ)[0]:
            continue
        if abs(x - XC) > 16.5 and z > -6.0:
            continue
        y = hf(np.array([[x]]), np.array([[z]]))[0, 0]
        if y < WY + 0.3:
            continue
        r = rng.uniform(0.6, 1.5)
        b = boulder(r, y + 0.1).T(x, 0, z)
        out.append(b)
    # plants carved on the reef (the fig, the agave): darker lumps
    return out


def group():
    """Oceanus on his shell, the two hippocamps with their tritons, the three cascading basins."""
    stat, stone, water = [], [], []
    zc = -11.0
    # platform of rock in the niche and in front of it
    stone.append(boulder(2.8, H(2.0)).S(1.3, 1, 0.9).T(XC, 0, zc - 0.3))
    stat.append(shell_car(jit(MARBLE)).S(1.25).T(XC, H(3.0), zc - 0.4))
    stat.append(oceanus(jit(MARBLE)).S(1.05).T(XC, H(3.3), zc - 0.6))
    # agitated horse (left, rearing) and placid horse (right), led by tritons
    hl = hippocamp(jit(MARBLE), rear=True).R(0, -0.3, 0).S(1.5).T(XC - 5.2, H(2.5), -7.6)
    hr = hippocamp(jit(MARBLE), rear=False).R(0, 0.3, 0).S(1.5).T(XC + 5.2, H(2.5), -7.6)
    stat += [hl, hr]
    stat.append(triton(jit(MARBLE)).R(0, 0.3, 0).S(1.5).T(XC - 3.0, H(2.1), -6.4))
    stat.append(triton(jit(MARBLE), conch=True).R(0, -0.3, 0).S(1.5).T(XC + 3.1, H(2.1), -6.6))
    for x, z in ((XC - 5.2, -7.8), (XC + 5.2, -7.8), (XC - 3.0, -6.2), (XC + 3.0, -6.4)):
        stone.append(boulder(1.9, H(1.7)).T(x, 0, z))
    # the three basins below the chariot, stepping down to the pool
    for r, y, z in ((1.8, H(2.8), -8.6), (2.4, H(1.6), -6.9), (3.2, H(0.45), -5.0)):
        stone.append(cyl(r + 0.35, r + 0.45, 0.6, jit(TRAV), 18).T(XC, y - 0.6, z))
        stone.append(cyl(r + 0.2, r + 0.2, 0.9, jit(ROCK), 18).T(XC, y - 1.5, z))
        water.append(cyl(r, r, 0.02, WATER, 18).T(XC, y - 0.12, z))
        # the water falling over its front lip
        zf = z + r + 0.42
        water.append(fquad(XC - r * 0.7, XC + r * 0.7, y - 1.35, y - 0.05, zf, FOAM))
    # spouts at the sides of the reef
    for x, z in ((XC - 9.5, -5.3), (XC + 9.8, -4.6), (XC - 13.0, -7.0)):
        water.append(fquad(x - 0.6, x + 0.6, WY, H(1.4), z, FOAM))
    return stat, stone, water


def square():
    """The rim of the basin, the walk round it, the curved steps up to the square, the east parapet."""
    out, water = [], []
    water.append(cap(WATER_XZ, WY, WATER))
    # rim: a curb along the OSM wall line, outside the water
    P = np.array(RIM)
    nrm = []
    for i in range(len(P)):
        a, b = P[max(i - 1, 0)], P[min(i + 1, len(P) - 1)]
        d = b - a; d /= np.linalg.norm(d)
        nrm.append((-d[1], d[0]))
    nrm = np.array(nrm)
    cen = np.array([0.0, -3.0])
    if np.mean(np.einsum("ij,ij->i", nrm, P - cen)) < 0:
        nrm = -nrm
    outer = P + nrm * 0.7
    curb = [tuple(p) for p in P] + [tuple(p) for p in outer[::-1]]
    out.append(extrude(curb, WY - 1.0, WALK + 0.55, jit(TRAV), top_c=TRAV_L))
    # steps: ten steps of 0.16 m down from the square (y = 0) to the walk, 0.27 m treads
    RB = [p if p[1] > -13.0 else (p[0], -17.0) for p in REL]
    rings = [offset(RB, -0.27 * k) for k in range(11)]
    rim_hole = [tuple(p) for p in outer] + [(P[-1][0] + 0.7, -13.9), (P[0][0] - 0.7, -13.9)]
    out.append(walls(RB, -3.0, 0.0, PAVE))
    for k in range(10):
        y = -0.16 * k
        out.append(cap(rings[k], y, jit(TRAV_L if k % 2 else TRAV, 0.01), holes=[rings[k + 1]]))
        out.append(walls(rings[k + 1], y - 0.16, y, TRAV_D, hole=True))
    walk_ring = rings[10]
    out.append(cap(walk_ring, WALK, PAVE, holes=[rim_hole]))
    # east: parapet along the retaining wall, with rocks and the "ace of cups" vase
    E = [(17.669, 12.06), (21.966, -3.904), (22.686, -6.583), (23.4, -13.2)]
    for a, b in zip(E[:-1], E[1:]):
        a, b = np.array(a), np.array(b)
        d = b - a; L = float(np.linalg.norm(d)); ang = math.atan2(d[0], d[1])
        seg = box(0.6, 1.1, L, jit(TRAV)).R(0, ang, 0).T(*(((a + b) / 2)[[0]]), 0.0, ((a + b) / 2)[1])
        out.append(seg)
    for t in np.linspace(0, 1, 7):
        x, z = 22.0 + (22.7 - 22.0) * t, -3.9 + (-12.8 + 3.9) * t
        out.append(ell(1.4, 1.0, 1.2, jit(ROCK, 0.05), 9, 5).T(x - 0.8, 0.6 + 0.5 * math.sin(t * 7), z))
    out.append(lathe([(0.0, 0.0), (0.55, 0.05), (0.35, 0.4), (0.9, 1.1), (1.0, 1.6), (0.75, 1.8), (0.0, 1.8)],
                     jit(TRAV_L), 14).T(21.3, 1.0, -3.4))
    return out, water


def main():
    out = ROOT / "models" / "Q185382"
    out.mkdir(parents=True, exist_ok=True)
    stone = poli_block() + wing_facade(-1) + wing_facade(1)
    cf, stat = centre_facade()
    stone += cf
    st2, rocks2, water = group()
    stat += st2
    rocks = reef() + rocks2
    sq, w2 = square()
    water += w2
    palazzo = merge(stone + sq)
    statues = merge(stat)
    reefm = merge(rocks)
    waterm = merge(water)
    parts = [("palazzo_poli", palazzo), ("statues", statues), ("scogli", reefm), ("water", waterm, {"material": "glass"})]
    tris, size = write_glb(out / "model.glb", parts, roughness=0.88, materials={"glass": GLASS})
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")
    for n, m, *_ in parts:
        print(f"  {n}: {m.tris:,}")


if __name__ == "__main__":
    main()
