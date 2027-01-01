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
Bays, storeys and openings are measured on a frontal photograph (Commons, «Trevi Fountain, Rome, Italy 2 - May 2007.jpg»).
Sculpture is stylised: poses and volumes, as seen from the air or across the square.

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
import archkit as A  # noqa: E402
from meshkit import Mesh, merge, box, cyl, lathe, tube, grid, cap, walls, extrude, offset, ring_area, write_glb, fbm, sstep, crumple  # noqa: E402

rng = np.random.default_rng(1762)

TRAV = np.array((0.87, 0.83, 0.75))       # travertine of the façade
TRAV_D = np.array((0.74, 0.70, 0.62))
TRAV_L = np.array((0.92, 0.89, 0.82))
MARBLE = np.array((0.92, 0.89, 0.83))     # the statues (Carrara marble)
ROCK = np.array((0.85, 0.81, 0.72))       # travertine reef
STUCCO = np.array((0.87, 0.74, 0.52))     # the other façades of the palace
TILE = np.array((0.60, 0.44, 0.35))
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
POLI = [(-23.45, -14.35), (-23.45, -24.8), (-26.11, -24.8), (-26.112, -26.167), (-26.056, -36.245), (-26.034, -40.185),
        (-9.177, -40.06), (-9.193, -37.179), (-6.919, -37.163), (-6.995, -24.818), (0.473, -24.753), (0.585, -37.298),
        (0.604, -38.47), (6.498, -38.386), (6.873, -49.388), (17.654, -49.034), (20.736, -48.614), (17.872, -39.978),
        (26.614, -39.286), (26.069, -34.142), (24.122, -33.888), (23.638, -14.35)]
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
        if abs(a[1] + 14.35) < 0.2 and abs(b[1] + 14.35) < 0.2:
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


LT, MD, DK = TRAV_L, TRAV, TRAV_D
SOOT = np.array((0.52, 0.48, 0.42))
PANE, FRAME = (0.33, 0.40, 0.40), (0.74, 0.76, 0.70)


def front(z):
    """The façade as seen from the square: u from its axis, heights above the walk of the basin, w towards the square."""
    return A.at(0, XC, z, FY)


def run(prof, cs, u0, u1, ends=(0, 0), w=0.0):
    """Mouldings along the wall [(y, projection)], mitred at the ends that turn a corner."""
    for i, ((ya, wa), (yb, wb)) in enumerate(zip(prof, prof[1:])):
        c = cs[i % len(cs)] if isinstance(cs, list) else cs
        A.add("stone", [(u0 - ends[0] * wa, ya, w + wa), (u1 + ends[1] * wa, ya, w + wa), (u1 + ends[1] * wb, yb, w + wb), (u0 - ends[0] * wb, yb, w + wb)], c, (0, -(wb - wa), yb - ya + 1e-4))


def entabl(y0, y1, k):
    """Architrave, frieze and cornice between two heights; k = how far the cornice stands out."""
    h = y1 - y0
    return ([(y0, 0.0), (y0, 0.08), (y0 + 0.12 * h, 0.08), (y0 + 0.12 * h, 0.14), (y0 + 0.25 * h, 0.14), (y0 + 0.29 * h, 0.26), (y0 + 0.29 * h, 0.06), (y0 + 0.6 * h, 0.06), (y0 + 0.65 * h, 0.2),
             (y0 + 0.74 * h, 0.26), (y0 + 0.74 * h, 0.8 * k), (y0 + 0.88 * h, 0.84 * k), (y1, k), (y1, 0.0)], [SOOT, LT, SOOT, LT, MD, SOOT, LT, MD, LT, SOOT, LT, MD, DK])


def dentils(y0, y1, k, u0, u1, w=0.0, step=0.5):
    h, n = y1 - y0, max(1, int((u1 - u0) / step))
    for i in range(n):
        u = u0 + (i + 0.5) * (u1 - u0) / n
        A.bx("stone", u - 0.12, u + 0.12, y0 + 0.65 * h, y0 + 0.74 * h, w + 0.2, w + 0.7 * k, LT, "xXZ")


def sash(o, d, w0=0.0):
    """A window: its reveal, the panes and a frame with one mullion and two bars."""
    u, wd, a, b, _ = o
    A.recess("stone", o, d, DK, PANE, w0, pmat="glass")
    w = w0 - d + 0.03
    for x in (-wd / 2 + 0.05, 0, wd / 2 - 0.05):
        A.rect("plaster", u + x - 0.04, u + x + 0.04, a, b, FRAME, w)
    for y in (a + 0.05, a + (b - a) * 0.36, a + (b - a) * 0.68, b - 0.05):
        A.rect("plaster", u - wd / 2, u + wd / 2, y - 0.035, y + 0.035, FRAME, w)


def balcony(u, y0, y1, wd, w):
    A.bx("stone", u - wd / 2, u + wd / 2, y0 + 0.3, y0 + 0.55, w, w + 0.62, LT, "xXZYy")
    for q in (-1, 1):
        A.bx("stone", u + q * wd * 0.36 - 0.14, u + q * wd * 0.36 + 0.14, y0 - 0.25, y0 + 0.3, w, w + 0.42, MD, "xXZy")
        A.bx("stone", *sorted((u + q * wd / 2, u + q * (wd / 2 - 0.22))), y0 + 0.55, y1, w, w + 0.56, MD, "xXZY")
    A.bx("stone", u - wd / 2, u + wd / 2, y1 - 0.16, y1, w + 0.3, w + 0.6, LT, "xXzZYy")
    n = 7
    for i in range(n):
        x = u + ((i + 0.5) / n - 0.5) * (wd - 0.5)
        A.lat("stone", [(0.05, y0 + 0.55), (0.10, y0 + 0.75), (0.05, y1 - 0.16)], LT, 4, x, w + 0.45)
    A.rect("stone", u - wd / 2 + 0.2, u + wd / 2 - 0.2, y0 + 0.55, y1 - 0.16, SOOT, w + 0.05)


def wings():
    """The two side wings of the Palazzo Poli: basement, giant pilasters, three bays of windows, attic."""
    wd = 1.28
    for s in (-1, 1):
        with front(ZF + 0.3):
            a, b = sorted((s * 10.9, s * 23.5))
            U = [s * u for u in (12.2, 16.35, 20.4)]
            A.wall("stone", a, b, -3.0, 3.3, DK, 0.4, [A.op(u, 1.25, 0.2, 2.45, 0) for u in U])
            for u in U:
                A.recess("stone", A.op(u, 1.25, 0.2, 2.45, 0), 0.4, DK, (0.14, 0.15, 0.13), 0.4)
                for x in np.linspace(-0.5, 0.5, 5):
                    A.rect("stone", u + x - 0.03, u + x + 0.03, 0.2, 2.45, (0.3, 0.33, 0.28), 0.1)
            for y in (0.9, 1.7, 2.5):                                  # its rustication
                for p, q in zip([a] + [u + 0.75 for u in sorted(U)], [u - 0.75 for u in sorted(U)] + [b]):
                    A.rect("stone", p, q, y, y + 0.07, SOOT, 0.42)
            run([(2.9, 0.4), (3.0, 0.62), (3.3, 0.66), (3.3, 0.0)], [LT, LT, MD], a, b)
            low, up_, att = ([A.op(u, w_, y0, y1, 0) for u in U] for w_, y0, y1 in ((wd, 5.4, 8.2), (wd, 12.4, 14.6), (1.0, 17.75, 18.65)))
            A.wall("stone", a, b, 3.3, 15.0, MD, 0.0, low + up_)
            A.wall("stone", a, b, 15.0, 19.2, MD, 0.0, att)
            for i, u in enumerate(U):
                for o in (low[i], up_[i]):
                    sash(o, 0.35)
                    A.band("stone", A.op(*o), 0.24, LT, 0.10)
                    A.bx("stone", u - 1.02, u + 1.02, o[3] + 0.24, o[3] + 0.42, 0, 0.34, LT, "xXZYy")
                y = 8.62                                                # gabled heads below, segmental ones above
                A.slab("stone", [(u - 1.12, y), (u + 1.12, y), (u, y + 0.75)], 0, 0.36, LT)
                A.flat("stone", [(u - 0.75, y + 0.1), (u + 0.75, y + 0.1), (u, y + 0.52)], DK, 0.38)
                t = np.linspace(0, math.pi, 9)
                A.slab("stone", [(u + 1.1 * math.cos(q), 14.9 + 0.55 * math.sin(q)) for q in t], 0, 0.36, LT)
                balcony(u, 3.95, 5.4, 2.2, 0.0); balcony(u, 10.95, 12.4, 2.1, 0.0)
                sash(att[i], 0.25)
                A.band("stone", att[i], 0.16, LT, 0.1)
            P = sorted([s * u for u in (14.35, 18.4, 22.65)])
            for u in P:
                A.pilaster("stone", u, 3.3, 15.0, 1.3, 0.34, LT, 0.0, "corinthian", cc=LT)
            lo = 0 if s > 0 else 1
            pf, cs = entabl(15.0, 17.2, 0.9)
            run(pf, cs, a, b, (lo, 1 - lo)); dentils(15.0, 17.2, 0.9, a, b)
            for u in P:                                                 # the frieze steps forward over the pilasters
                A.bx("stone", u - 0.72, u + 0.72, 15.0, 15.62, 0, 0.42, LT, "xXZy"); A.bx("stone", u - 0.68, u + 0.68, 15.62, 16.35, 0, 0.38, MD, "xXZ")
                A.bx("stone", u - 0.7, u + 0.7, 17.2, 18.8, 0, 0.12, LT, "xXZ")
                A.relief("stone", u - 0.6, u + 0.6, 17.55, 18.65, 0.12, MD, [(u + 0.5 * math.cos(q), 18.35 - 0.4 * abs(math.sin(q)), u + 0.5 * math.cos(q + 0.5), 18.35 - 0.4 * abs(math.sin(q + 0.5)), 0.11, 0.11, 0) for q in np.linspace(math.pi, 2 * math.pi - 0.5, 6)], 0.12, 0.12)
            run([(18.7, 0.0), (18.8, 0.2), (18.9, 0.24), (18.9, 0.7), (19.2, 0.8), (19.2, -0.6)], [LT, LT, SOOT, LT, DK], a, b, (lo, 1 - lo))
            e = s * 23.5
        with A.at(90 * s, XC + s * 23.5, ZF, FY):                       # the ends turn the corner
            A.bx("stone", -1.0, 1.0, -3.0, 19.2, -0.1, 0.02, MD, "xXZ")


def centre():
    """The triumphal arch: four columns, the great niche with its half-dome, the side niches and panels, the attic, the arms."""
    zc = -11.0
    U, V = 10.9, (-10.0, -4.8, 4.8, 10.0)
    with front(zc):
        big = A.op(0, 6.6, -3.0, 9.9, 0)
        arch = A.op(0, 5.6, 10.9, 13.7, 2.8)
        N = [A.op(q * 7.35, 2.6, 4.2, 9.5, 0) for q in (-1, 1)]
        A.wall("stone", -U, -4.0, -3.0, 15.9, MD, 0, [N[0]]); A.wall("stone", 4.0, U, -3.0, 15.9, MD, 0, [N[1]])
        A.wall("stone", -4.0, 4.0, -3.0, 9.9, MD, 0, [big]); A.wall("stone", -4.0, 4.0, 9.9, 15.9, MD, 0, [arch], 8)
        for q in (-1, 1):                                            # the flanks of the block
            with A.at(90 * q, q * U):
                A.rect("stone", *sorted((0, q * 2.4)), -3.0, 22.6, MD)
        # basement
        for a, b in ((-U, -3.3), (3.3, U)):
            run([(-3.0, 0.5), (2.9, 0.5), (3.0, 0.7), (3.3, 0.74), (3.3, 0.0)], [DK, LT, LT, MD], a, b, (a < -5, b > 5))
        # the great niche
        n, kd = 20, 0.82
        T = np.linspace(math.pi, 2 * math.pi, n + 1)
        p = lambda r, t: (r * math.cos(t), r * math.sin(t) * kd - 0.35)      # noqa: E731
        for t0, t1 in zip(T, T[1:]):
            (a, c), (b, d) = p(2.8, t0), p(2.8, t1)
            nr = (-math.cos((t0 + t1) / 2), 0, -math.sin((t0 + t1) / 2))
            A.add("stone", [(a, 1.0, c), (b, 1.0, d), (b, 9.9, d), (a, 9.9, c)], DK * 0.93, nr)
            for y0, y1, g0, g1, cc in ((9.9, 10.3, 0.34, 0.34, LT), (10.3, 10.3, 0.34, 0.26, SOOT), (10.3, 10.6, 0.26, 0.26, MD), (10.6, 10.6, 0.26, 0.5, SOOT), (10.6, 10.9, 0.5, 0.56, LT), (10.9, 10.9, 0.56, 0.0, MD), (9.9, 9.9, 0.34, 0, SOOT)):
                (a, c), (b, d), (e, f_), (g, h) = p(2.8 - g0, t0), p(2.8 - g0, t1), p(2.8 - g1, t1), p(2.8 - g1, t0)
                A.add("stone", [(a, y0, c), (b, y0, d), (e, y1, f_), (g, y1, h)], cc, nr if y1 > y0 else (0, 1 if y0 > 10.7 else -1, 0))
        F = np.linspace(0, math.pi / 2, 9)
        D_ = lambda f, t, g=0.0: (((2.8 - g) * math.cos(f)) * math.cos(t), 10.9 + (2.8 - g) * math.sin(f), (2.8 - g) * math.cos(f) * math.sin(t) * kd - 0.35 * math.cos(f))        # noqa: E731
        for f0, f1 in zip(F, F[1:]):
            for t0, t1 in zip(T, T[1:]):
                q = D_((f0 + f1) / 2, (t0 + t1) / 2)
                nr = (-q[0], 10.9 - q[1], -q[2])
                A.add("stone", [D_(f0, t0), D_(f0, t1), D_(f1, t1), D_(f1, t0)], LT * 0.92, nr)
        for i in range(7):                                             # its lozenge coffers, gold and shadow
            for j in range(n // 2 + 1):
                fm = F[0] + (i + 0.9) * F[-1] / 8.6; tm = math.pi * (1 + (j + 0.5 * (i % 2)) / (n / 2))
                df, dt = 0.12, math.pi / n * 0.74
                if tm - dt < math.pi or tm + dt > 2 * math.pi:
                    continue
                q = D_(fm, tm)
                A.add("stone", [D_(fm - df, tm, 0.03), D_(fm, tm + dt, 0.03), D_(fm + df, tm, 0.03), D_(fm, tm - dt, 0.03)], (0.55, 0.45, 0.30), (-q[0], 10.9 - q[1], -q[2]))
        for q in (-1, 1):                                              # impost, small Ionic columns
            a, b = sorted((q * 2.3, q * 3.95))
            A.rect("stone", *sorted((q * 2.8, q * 3.3)), -3.0, 9.9, DK, -0.35)
            with A.at(-90 * q, q * 3.3):
                A.rect("stone", -0.4 if q > 0 else 0.0, 0.0 if q > 0 else 0.4, -3.0, 9.9, DK)
            run([(9.9, 0.42), (10.3, 0.42), (10.3, 0.34), (10.6, 0.34), (10.6, 0.6), (10.9, 0.68), (10.9, 0.0)], [LT, SOOT, MD, SOOT, LT, MD], a, b, (1 if q > 0 else 0, 1 if q < 0 else 0))
            with A.at(-90 * q, q * 2.3):
                u = sorted((0, -q * 0.6))
                A.rect("stone", u[0], u[1], 9.9, 10.9, MD, 0.02)
            A.bx("stone", a, b, 9.8, 9.9, -0.4, 0.42, SOOT, "y")
            for x, z in ((q * 2.72, 0.02), (q * 1.55, -1.85)):
                A.column("stone", x, z, 3.55, 9.9, 0.34, LT, "ionic", 10, cc=LT)
                A.bx("stone", x - 0.5, x + 0.5, 1.0, 3.55, z - 0.5, z + 0.5, MD, "xXZY")
        A.band("stone", arch, 0.35, LT, 0.16, n=8); A.band("stone", A.op(0, 6.3, 10.9, 14.05, 3.15), 0.42, MD, 0.08, n=8); A.band("stone", A.op(0, 7.14, 10.9, 14.47, 3.57), 0.2, LT, 0.22, n=8)
        for t in np.linspace(0.06, math.pi - 0.06, 23):                   # the garland round the arch
            A.ball("stone", 3.36 * math.cos(t), 10.9 + 3.36 * math.sin(t), 0.12, 0.2, LT, 5, (1, 1, 0.8))
        A.ball("stone", 0, 13.95, 0.25, 0.5, LT, 8, (1.3, 0.8, 0.7))
        # the side niches and the panels over them
        for q, o in zip((-1, 1), N):
            u = o[0]
            A.recess("stone", o, 1.2, DK, DK * 0.88)
            A.band("stone", o, 0.2, LT, 0.1)
            A.bx("stone", u - 1.5, u + 1.5, 3.8, 4.2, 0, 0.45, LT, "xXZYy")
            run([(9.9, 0.0), (9.9, 0.2), (10.3, 0.2), (10.3, 0.12), (10.6, 0.12), (10.6, 0.4), (10.9, 0.46), (10.9, 0.0)], [SOOT, LT, SOOT, MD, SOOT, LT, MD], u - 1.75, u + 1.75)
            A.bx("stone", u - 1.42, u + 1.42, 11.35, 14.85, 0, 0.14, LT, "xXZYy")
            c = sum((A.caps_man(u + g, 11.65 + e, h_, l_, z_, k_) for g, e, h_, l_, z_, k_ in ((-0.55, 0.0, 2.3, 0.12, 0, 1), (0.35, 0.1, 2.5, -0.1, 0, 3), (0.85, 0.0, 1.5, -0.35, -0.1, 7), (-0.95, 0.9, 1.9, 0.0, -0.4, 5))), [])
            c += [(u + 0.9, 13.3, u + 0.6, 14.4, 0.3, 0.35, -0.4), (u - 0.2, 13.9, u + 0.2, 14.4, 0.25, 0.3, -0.5)]
            A.relief("stone", u - 1.22, u + 1.22, 11.55, 14.65, 0.14, LT, c, 0.34, 0.1)
            with A.at(0, u, -0.35):
                A.figure("marmol", 0, 4.45, 0, 4.15, MARBLE, -8 * q, 3 * q, robe=True, seg=7, la=((0.21, 0.6, 0.06), (0.17, 0.52, 0.2)) if q < 0 else ((0.22, 0.62, 0.05), (0.24, 0.62, 0.18)),
                         ra=((-0.2, 0.62, 0.05), (-0.16, 0.66, 0.2)), ll=((0.09, 0.27, 0.1), (0.1, 0.03, 0.03)), held="spear" if q > 0 else None)
                if q < 0:                                              # Abundance: horn and overturned urn
                    A.limb("marmol", (-0.75, 7.0, 0.7), (0.5, 7.9, 0.55), 0.1, 0.32, MARBLE, 7); A.ball("marmol", 0.62, 7.98, 0.55, 0.36, LT, 6)
                    A.ball("marmol", 0.8, 4.75, 0.3, 0.42, MARBLE, 7)
                else:
                    A.ball("marmol", -0.7, 7.15, 0.8, 0.2, MARBLE, 6, (1.3, 0.6, 1.3))
                A.boulder("marmol", 0, 4.2, 0.0, 0.8, MARBLE, 3, 6, (1.3, 0.5, 0.9))
        # the order
        W = 0.95
        for x in V:
            for a, y0, y1, g, c in ((1.12, -3.0, 0.3, 0.12, DK), (1.02, 0.3, 2.9, 0.0, MD), (1.14, 2.9, 3.3, 0.12, LT)):
                A.bx("stone", x - a, x + a, y0, y1, 0, W + 1.05 + g, c, "xXZYy")
            A.column("stone", x, W, 3.3, 15.9, 0.76, LT, "corinthian", 18, cc=LT)
            A.pilaster("stone", x, 3.3, 15.9, 1.5, 0.12, MD, 0.0, "corinthian", cc=LT)
        pf, cs = entabl(15.9, 19.1, 1.15)
        e = [-U] + [v for x in V for v in (x - 0.95, x + 0.95)] + [U]
        for a, b in zip(e[::2], e[1::2]):
            if b - a > 0.05:
                run(pf, cs, a, b, w=0.35); dentils(15.9, 19.1, 1.15, a, b, 0.35)
        A.bx("stone", -U, U, 15.88, 15.9, -0.1, 0.4, SOOT, "y")
        for x in V:
            with A.at(0, x):
                run(pf, cs, -0.95, 0.95, (1, 1), W + 0.85); dentils(15.9, 19.1, 1.15, -0.95, 0.95, W + 0.85)
                for q in (-1, 1):
                    with A.at(90 * q, q * 0.95):
                        run(pf, cs, *sorted((-q * 0.2, -q * (W + 0.85))))
                A.bx("stone", -0.95, 0.95, 15.88, 15.9, 0, W + 0.85, SOOT, "y")
                A.bx("stone", -1.0, 1.0, 19.1, 19.55, -0.6, W + 0.8, LT, "xXZY")
        for t, u in (("PERFECIT", -7.4), ("BENEDICTVS XIV", 0.0), ("PON MAX", 7.4)):
            A.letters(t, 17.35, 0.44, 0.066 if u else 0.086, (0.62, 0.50, 0.30), "stone", u)
        # the attic
        A.rect("stone", -U, U, 19.1, 22.6, MD, -0.3)
        run([(19.1, 0.25), (19.45, 0.25), (19.55, 0.05), (19.55, 0.0)], [MD, LT, LT], -U, U, (1, 1), -0.3)
        A.bx("stone", -4.0, 4.0, 19.75, 22.3, -0.3, -0.08, LT, "xXZYy")
        A.rect("marmol", -3.8, 3.8, 19.9, 22.15, MARBLE, -0.06)
        for i, (t, px) in enumerate((("CLEMENS XII PONT MAX", 0.052), ("AQVAM VIRGINEM", 0.036), ("COPIA ET SALVBRITATE COMMENDATAM", 0.034), ("CVLTV MAGNIFICO ORNAVIT", 0.036), ("ANNO DOMINI MDCCXXXV PONTIF VI", 0.034))):
            A.letters(t, 21.82 - i * 0.42, -0.04, px, (0.40, 0.36, 0.32), "stone")
        for q in (-1, 1):
            A.bx("stone", q * 7.4 - 1.5, q * 7.4 + 1.5, 19.85, 22.2, -0.3, -0.18, LT, "xXZYy"); A.rect("stone", q * 7.4 - 1.25, q * 7.4 + 1.25, 20.1, 21.95, DK, -0.15)
        run([(22.4, 0.0), (22.5, 0.3), (22.6, 0.34), (22.6, 0.75), (22.95, 0.85), (22.95, -0.8)], [LT, LT, SOOT, LT, DK], -U, U, (1, 1), -0.3)
        A.up("stone", [(-U, 22.9, 0), (U, 22.9, 0), (U, 22.9, -2.4), (-U, 22.9, -2.4)], DK)
        with A.at(180, 0, -2.4):
            A.rect("stone", -U, U, 17.0, 22.9, DK)
        for q in (-1, 1):
            a, b = sorted((q * 4.6, q * 9.4))
            for x in (4.1, 10.1):
                A.bx("stone", q * x - 0.75, q * x + 0.75, 22.95, 24.35, -1.0, 0.0, MD, "xXzZY"); A.bx("stone", q * x - 0.85, q * x + 0.85, 24.35, 24.6, -1.1, 0.1, LT, "xXzZYy")
            A.balustrade("stone", a, b, 22.95, 1.4, LT, -0.45, 0.42)
        pose = (dict(la=((0.2, 0.68, 0.1), (0.13, 0.86, 0.14)), lean=4), dict(la=((0.2, 0.64, 0.08), (0.07, 0.62, 0.2)), lean=-5), dict(ra=((-0.24, 0.74, 0.05), (-0.22, 0.98, 0.08)), lean=5), dict(ra=((-0.2, 0.64, 0.08), (-0.05, 0.66, 0.2)), lean=-4))
        for x, o in zip(V, pose):
            A.figure("marmol", x, 19.55, W - 0.1, 4.0, MARBLE, 0, robe=True, seg=6, **o)
            A.limb("marmol", (x + 0.25, 21.3, W + 0.35), (x + 0.75, 22.0, W + 0.3), 0.12, 0.3, MARBLE, 6)
        # the arms of Clement XII between two Fames
        A.ball("marmol", 0, 26.3, -0.35, 1.55, LT, 14, (0.95, 1.2, 0.35))
        for t in np.linspace(0, 2 * math.pi, 15)[:-1]:
            A.ball("marmol", 1.75 * math.cos(t), 26.3 + 2.1 * math.sin(t), -0.3, 0.5, MARBLE * (0.94 + 0.06 * math.cos(3 * t)), 6, (1, 1, 0.7))
        A.limb("stone", (-0.9, 25.3, 0.28), (0.9, 27.2, 0.28), 0.12, 0.12, DK, 4)
        for q in (-1, 1):
            A.limb("marmol", (q * 1.0, 27.3, -0.4), (-q * 1.5, 29.3, -0.4), 0.12, 0.12, LT, 5); A.ball("marmol", -q * 1.5, 29.35, -0.4, 0.3, LT, 6, (1, 1, 0.4))
            A.figure("marmol", q * 2.95, 23.6, -0.2, 3.5, MARBLE, -18 * q, 10 * q, wings=0.95, seg=6, la=((0.24, 0.66, 0.1), (0.38, 0.74, 0.12)), ra=((-0.24, 0.66, 0.1), (-0.38, 0.74, 0.12)),
                     ll=((0.12, 0.34, 0.16), (0.06, 0.06, 0.04)), rl=((-0.12, 0.36, 0.16), (-0.02, 0.08, 0.04)))
            A.limb("marmol", (q * 3.2, 25.3, 0.1), (q * 1.6, 24.0, 0.2), 0.32, 0.3, MARBLE, 6)
            A.limb("marmol", (q * 4.2, 26.1, 0.1), (q * 5.2, 26.6, 0.2), 0.04, 0.16, LT, 5)
            for i in range(5):                                          # the festoon along the attic
                u0, u1 = q * (0.8 + i * 0.75), q * (0.8 + (i + 1) * 0.75)
                g = lambda x: 23.5 - 0.55 * math.sin(abs(x - q * 0.8) / 3.75 * math.pi)      # noqa: E731
                A.limb("marmol", (u0, g(u0), 0.15), (u1, g(u1), 0.15), 0.2, 0.2, MARBLE, 6)
        A.lat("marmol", [(0.62, 28.2), (0.7, 28.5), (0.62, 28.6), (0.66, 28.95), (0.56, 29.05), (0.55, 29.35), (0.4, 29.6), (0.14, 29.9), (0.0, 30.0)], LT, 10, 0, -0.35)
        A.bx("marmol", -0.05, 0.05, 29.95, 30.5, -0.4, -0.3, LT); A.bx("marmol", -0.2, 0.2, 30.2, 30.3, -0.4, -0.3, LT)


# ── The reef, the basin, the cascades and the steps ──────────────────────────
STAINED = np.array((0.62, 0.50, 0.36))
_G = np.random.default_rng(12)
CELLS = np.stack([_G.uniform(-23.5, 24.0, 420), _G.uniform(ZF - 1, 1.5, 420)], 1)
OFF, TILT = _G.normal(0.0, 0.42, 420), _G.normal(0, 0.16, (420, 2))


def base_height(X, Z):
    """The mass of the reef before it is broken into blocks."""
    d_in = in_poly(X, Z, WATER_XZ)
    d = dist_poly(X, Z, WATER_XZ)
    u = np.abs(X - XC)
    back = sstep(ZF + 7.5, ZF + 1.5, Z)
    centre = sstep(15.0, 8.0, u)
    corner = sstep(18.0, 22.0, u) * sstep(ZF + 10.0, ZF + 2.5, Z)
    y = WY + 0.55 + 1.1 * sstep(0, 1.2, d) + 0.7 * sstep(1.0, 4.5, d) + back * (0.4 + 1.3 * centre) + corner * 3.2
    return y, d_in, d


def reef():
    x0, x1, z0, z1 = -22.8, 23.2, ZF + 0.4, 1.0
    nx, nz = 176, 52
    rel = [(x, -15.0 if z < -13.0 else z) for x, z in REL]

    def hf(X, Z):
        y, d_in, d = base_height(X, Z)
        warp = 0.5 * (fbm(np.stack([X, 0 * X, Z], -1).reshape(-1, 3), 0.8, 3, 2).reshape(X.shape) - 0.5)
        D2 = (X[..., None] + warp[..., None] - CELLS[:, 0]) ** 2 + ((Z[..., None] - warp[..., None] - CELLS[:, 1]) * 1.35) ** 2
        o = np.argpartition(D2, 1, axis=-1)[..., :2]
        a, b = np.take_along_axis(D2, o, -1)[..., 0], np.take_along_axis(D2, o, -1)[..., 1]
        i = np.where(a < b, o[..., 0], o[..., 1])
        gap = np.abs(np.sqrt(a) - np.sqrt(b))
        y = y + OFF[i] + (X - CELLS[i, 0]) * TILT[i, 0] + (Z - CELLS[i, 1]) * TILT[i, 1] - 0.55 * np.exp(-(gap / 0.14) ** 2)
        y = np.where(d_in, np.where(d < 0.35, np.minimum(y - 1.2, WY - 0.2), WY - 1.3), np.maximum(y, WY + 0.12))
        walk = (((X < -16.9) & (Z > -7.4)) | ((X > 16.4) & (Z > -5.7)) | (Z > -0.3)) & ~d_in
        y = np.where(walk, WALK - 0.4, y)
        y = np.where(in_poly(X, Z, rel), y, WALK - 0.5)
        r = np.hypot(X - XC, (Z + 6.3) * 1.15)                             # room for the great basin and the shell steps
        return np.where((r < 4.9) & ~d_in, np.minimum(y, -1.3), y)

    g = grid(x0, x1, z0, z1, nx, nz, hf, ROCK)
    n = np.zeros_like(g.v)
    t = g.v[g.f]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    for q in range(3):
        np.add.at(n, g.f[:, q], fn)
    ny = np.abs(n[:, 1]) / (np.linalg.norm(n, axis=1) + 1e-9)
    wet = np.clip(1.15 - (g.v[:, 1] - WY) / 1.3, 0, 1) * np.clip(fbm(g.v, 0.35, 9, 2) * 2.2 - 0.5, 0, 1)
    c = ROCK * (0.70 + 0.32 * ny ** 1.5)[:, None] * (0.86 + 0.26 * fbm(g.v, 0.6, 5, 3))[:, None]
    g.c = np.clip(c * (1 - 0.75 * wet[:, None]) + STAINED * 0.75 * wet[:, None], 0, 1)
    low = g.v[:, 1] < WY - 0.3
    walk = g.v[:, 1] < WALK - 0.3
    g.f = g.f[~(low[g.f].all(1) | (walk[g.f].all(1) & (g.v[g.f][:, :, 2].mean(1) > -7.4)))]
    A.mesh("plaster", g)
    k = 0
    while k < 46:                                                          # loose slabs leaning on it
        x, z = _G.uniform(-22, 22.5), _G.uniform(ZF + 0.9, -3.0)
        X, Z = np.array([[x]]), np.array([[z]])
        if in_poly(X, Z, WATER_XZ)[0, 0] or (abs(x - XC) > 16 and z > -7) or math.hypot(x - XC, z + 6.5) < 5.6:
            continue
        y = hf(X, Z)[0, 0]; r = _G.uniform(0.7, 1.5)
        A.boulder("plaster", x, y - 0.05, z, r, ROCK * _G.uniform(0.86, 1.05), int(_G.integers(0, 9999)), 8, (1.35, 0.42, 0.95))
        k += 1
    for x, z, y, r, h in ((-20.8, -11.2, -0.2, 1.7, 2.6), (-18.6, -11.9, 0.0, 1.3, 1.8), (21.2, -11.4, 0.2, 1.7, 3.0), (18.9, -12.0, 0.0, 1.3, 2.0), (22.3, -8.6, 0.0, 1.3, 1.9), (13.2, -11.8, 0.6, 1.0, 1.4)):
        A.boulder("plaster", x, y, z, r, ROCK * 0.95, int(x * 10) + 500, 9, (1.0, h / r * 0.6, 0.9))   # the tall crags at the ends


def basin(r, y, z, y_low, squash, c, n=30):
    """One of the shells: a thick lip, the water in it and the sheet falling from its front all the way down to y_low."""
    a = np.linspace(0, 2 * math.pi, n + 1)
    p = lambda q, t, h: (XC + q * math.cos(t), h, z + q * math.sin(t) * squash)             # noqa: E731
    for i, (t0, t1) in enumerate(zip(a, a[1:])):
        tm = (t0 + t1) / 2
        nr = (math.cos(tm), 0, math.sin(tm))
        A.add("plaster", [p(r * 0.93, t0, y_low - 0.5), p(r * 0.93, t1, y_low - 0.5), p(r, t1, y - 0.25), p(r, t0, y - 0.25)], c * _G.uniform(0.8, 1.05), nr)
        A.add("plaster", [p(r, t0, y - 0.25), p(r, t1, y - 0.25), p(r + 0.18, t1, y - 0.12), p(r + 0.18, t0, y - 0.12)], c * 0.8, (0, -1, 0))
        A.add("plaster", [p(r + 0.18, t0, y - 0.12), p(r + 0.18, t1, y - 0.12), p(r + 0.18, t1, y), p(r + 0.18, t0, y)], ROCK, nr)
        A.add("water", [p(0, t0, y + 0.02), p(r + 0.2, t0, y + 0.02), p(r + 0.2, t1, y + 0.02)], WATER * 1.12, (0, 1, 0))
        if math.sin(tm) > -0.15:                                       # threads of falling water, with gaps
            A.add("water", [p(r + 0.36, t0, y_low), p(r + 0.36, t1, y_low), p(r + 0.19, t1, y + 0.01), p(r + 0.19, t0, y + 0.01)], (WATER * 0.35 + FOAM * 0.4 + c * 0.25) * _G.uniform(0.88, 1.05), nr)
            for q in range(3):
                f0, f1 = t0 + (t1 - t0) * (q + 0.1) / 3, t0 + (t1 - t0) * (q + _G.uniform(0.5, 0.95)) / 3
                A.add("water", [p(r + 0.42, f0, y_low), p(r + 0.42, f1, y_low), p(r + 0.21, f1, y + 0.02), p(r + 0.21, f0, y + 0.02)], FOAM * _G.uniform(0.9, 1.05), nr)
            w = _G.uniform(0.5, 1.1)
            A.add("water", [p(r + 0.3, t0, y_low + 0.03), p(r + 0.3, t1, y_low + 0.03), p(r + 0.5 + w, t1, y_low + 0.03), p(r + 0.5 + w * 0.8, t0, y_low + 0.03)], FOAM, (0, 1, 0))


def group():
    """Oceanus on his shell, the two sea horses with their tritons, the three basins."""
    zc = -11.0
    for r, y, z, yl, sq in ((3.9, 0.55, -6.4, WY, 0.86), (2.3, 1.15, -7.9, 0.55, 0.8), (1.35, 1.75, -8.9, 1.15, 0.8)):
        basin(r, y, z, yl, sq, STAINED if r > 3 else ROCK * 0.9)
    for x, z, y, r, k in ((0, -11.0, 1.0, 2.4, (1.5, 0.55, 0.9)), (-1.9, -9.9, 0.9, 1.4, (1.2, 0.6, 1)), (1.9, -9.9, 0.9, 1.4, (1.2, 0.6, 1)), (-6.3, -8.8, -0.3, 2.1, (1.5, 0.5, 1)), (-3.7, -8.2, -0.2, 1.4, (1.2, 0.6, 1)),
                          (5.2, -8.8, -0.3, 2.1, (1.4, 0.5, 1)), (8.0, -8.8, -0.2, 1.7, (1.3, 0.55, 1))):
        A.boulder("plaster", XC + x, y, z, r, ROCK, int(x * 7 + 99), 10, k)
    with front(zc):
        # the shell car: a fan of flutes behind him, its scrolled lip in front
        n = 18
        T = np.linspace(-0.25, math.pi + 0.25, n + 1)
        for i, (t0, t1) in enumerate(zip(T, T[1:])):
            r = 2.35 + 0.18 * (i % 2)
            A.add("marmol", [(0, 3.2, -0.2), (r * math.cos(t0), 3.4 + r * 0.95 * math.sin(t0), -1.0), (r * math.cos(t1), 3.4 + r * 0.95 * math.sin(t1), -1.0 + 0.12 * (i % 2))], MARBLE * (0.80 if i % 2 else 0.95), (0, 0.3, 1))
        for q in (-1, 1):
            for i in range(5):
                t = i * 0.55
                A.limb("marmol", (q * (1.0 + 0.5 * math.sin(t)), 2.4 + 0.32 * i, 0.9 - 0.18 * i), (q * (1.0 + 0.5 * math.sin(t + 0.55)), 2.4 + 0.32 * (i + 1), 0.9 - 0.18 * (i + 1)), 0.42, 0.36, MARBLE * 0.97, 7)
            A.ball("marmol", q * 1.15, 2.35, 0.95, 0.55, MARBLE, 7, (1, 0.9, 0.8))
        A.limb("marmol", (0, 3.6, 0.3), (0, 2.2, 1.3), 0.75, 0.55, MARBLE * 0.96, 9)
        # Oceanus
        A.figure("marmol", 0, 3.55, 0.05, 5.6, MARBLE, 4, 3, seg=8, la=((0.21, 0.63, -0.02), (0.15, 0.49, 0.08)), ra=((-0.2, 0.66, 0.06), (-0.2, 0.52, 0.19)), ll=((0.11, 0.3, 0.13), (0.19, 0.08, 0.10)), rl=((-0.07, 0.27, 0.03), (-0.05, 0.02, 0.0)))
        O = lambda u, v, w=0.0: (u * 5.6, 3.55 + v * 5.6, 0.05 + w * 5.6)                   # noqa: E731
        A.ball("marmol", *O(0.055, 0.86, 0.06), 0.34, MARBLE * 0.96, 7, (0.8, 1.2, 0.8)); A.ball("marmol", *O(0.05, 0.945, -0.01), 0.42, MARBLE * 0.93, 8, (1, 0.8, 1))
        for K, r0, r1 in (((O(-0.12, 0.79, -0.05), O(-0.27, 0.77, -0.08), O(-0.35, 0.66, -0.08), O(-0.31, 0.53, -0.06), O(-0.17, 0.46, 0.03)), 0.2, 0.36),
                          ((O(-0.17, 0.47, 0.03), O(-0.03, 0.47, 0.1), O(0.1, 0.44, 0.08), O(0.14, 0.33, 0.1), O(0.12, 0.2, 0.05)), 0.3, 0.2),
                          ((O(-0.1, 0.47, -0.02), O(-0.13, 0.25, -0.05), O(-0.16, 0.04, -0.04)), 0.3, 0.44), ((O(0.03, 0.45, -0.05), O(0.05, 0.25, -0.07), O(0.05, 0.03, -0.08)), 0.36, 0.6)):
            for i, (a, b) in enumerate(zip(K, K[1:])):                  # the cloak blown by the wind, the folds round the hips
                g = lambda t: r0 + (r1 - r0) * t / (len(K) - 1)      # noqa: E731
                A.limb("marmol", a, b, g(i), g(i + 1), MARBLE * (0.97 - 0.03 * (i % 2)), 7); A.ball("marmol", *b, g(i + 1) * 1.02, MARBLE * 0.95, 6)
        # the sea horses and the tritons
        for q, rear, ang in ((-1, 0.75, 212), (1, 0.25, -36)):
            x = -6.6 if q < 0 else 5.4
            with A.at(0, x, 2.6, 1.35 if q < 0 else 1.15):
                A.horse("marmol", 0, 0, 0, 2.15, MARBLE, ang, rear, seg=8)
                with A.at(ang):
                    up_ = 0.35 * rear * 2.15
                    for i in range(7):                                 # mane
                        A.limb("marmol", (0.75 + 0.1 * i, 2.1 + 0.17 * i + up_, -0.05), (0.5 + 0.09 * i, 1.95 + 0.17 * i + up_, 0.12 * (-1) ** i), 0.13, 0.06, MARBLE * 0.93, 4)
                    for e in (-1, 1):                                  # the webbed wings
                        for i in range(5):
                            a0, a1 = 1.5 + i * 0.32, 1.5 + (i + 1) * 0.32
                            P = [(0.35, 1.75 + up_, e * 0.35), (0.35 + 2.0 * math.cos(a0), 1.75 + up_ + 1.5 * math.sin(a0), e * 0.95), (0.35 + 1.75 * math.cos(a1), 1.75 + up_ + 1.35 * math.sin(a1), e * 0.95)]
                            for k in (-1, 1):
                                A.add("marmol", P, MARBLE * (0.9 if i % 2 else 1.0), (0, 0, k))
                    K = [(-0.8, 1.5, 0), (-1.8, 0.9, 0.2), (-2.6, 1.0, 0.1), (-3.0, 1.7, 0), (-2.7, 2.3, 0)]        # and the fish tail
                    for i, (a, b) in enumerate(zip(K, K[1:])):
                        A.limb("marmol", a, b, 0.5 - 0.1 * i, 0.4 - 0.1 * i, MARBLE, 8)
                    for k in (-1, 1):
                        A.slab("marmol", [(-2.7, 2.25), (-2.7 + k * 0.75, 2.8), (-2.7 + k * 0.2, 2.75)], -0.08, 0.08, MARBLE)
            x = -3.6 if q < 0 else 7.6
            hold = ((-0.28, 0.82, 0.05), (-0.46, 0.96, 0.05))
            A.figure("marmol", x, 0.55, 2.9, 3.1, MARBLE, 0, -10 if q < 0 else -6, seg=7, ra=hold, la=((0.24, 0.68, 0.02), (0.2, 0.52, 0.1)) if q < 0 else ((0.2, 0.72, 0.12), (0.06, 0.88, 0.16)))
            A.ball("marmol", x + (-0.5 if q < 0 else -0.25), 3.5, 2.95, 0.27, MARBLE * 0.93, 6)
            if q > 0:
                A.limb("marmol", (7.65, 3.3, 3.4), (8.5, 3.0, 3.6), 0.05, 0.28, MARBLE, 6)       # the conch
            K = [(x, 1.6, 2.9), (x + 0.4, 0.9, 2.7), (x + 1.3, 0.8, 2.5), (x + 1.7, 1.5, 2.4)]
            for i, (a, b) in enumerate(zip(K, K[1:])):
                A.limb("marmol", a, b, 0.42 - 0.08 * i, 0.34 - 0.08 * i, MARBLE, 7)
    for x, z, w in ((-9.6, -5.0, 1.0), (9.9, -4.3, 0.9), (-13.0, -6.6, 1.1), (6.2, -2.2, 0.7), (12.6, -5.2, 0.8)):          # rills among the rocks
        for i in range(7):
            u = x + (i / 6 - 0.5) * w
            A.add("water", [(u - 0.05, WY, z + 0.5), (u + 0.06, WY, z + 0.5), (u + 0.05, WY + 1.7, z), (u - 0.05, WY + 1.7, z)], FOAM, (0, 0.2, 1))
        A.up("water", [(x - w, WY + 0.03, z + 0.4), (x + w, WY + 0.03, z + 0.4), (x + 0.7 * w, WY + 0.03, z + 1.3), (x - 0.7 * w, WY + 0.03, z + 1.3)], FOAM)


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


def feed(m, mat, split=()):
    """Give a mesh to archkit; faces near the colours in split go to another material."""
    c0 = m.c[m.f[:, 0]]
    left = np.ones(len(m.f), bool)
    for c, to in split:
        hit = left & (np.abs(c0 - np.asarray(c)).max(1) < 0.09)
        if hit.any():
            A.mesh(to, Mesh(m.v, m.f[hit], m.c))
        left &= ~hit
    if left.any():
        A.mesh(mat, Mesh(m.v, m.f[left], m.c))


def people():
    clo = [(0.86, 0.86, 0.84), (0.75, 0.25, 0.2), (0.25, 0.4, 0.62), (0.88, 0.74, 0.35), (0.2, 0.22, 0.26), (0.45, 0.58, 0.45)]
    RB = [p if p[1] > -13.0 else (p[0], -17.0) for p in REL]
    ins, k = [offset(RB, -0.27 * i) for i in range(12)], 0
    wat = offset(RIM + [(16.5, -9.0), (-18.0, -9.0)], 0)
    while k < 95:
        x, z = _G.uniform(-21, 21), _G.uniform(-6, 15)
        X, Z = np.array([x]), np.array([z])
        lev = sum(int(in_poly(X, Z, r)[0]) for r in ins)
        if lev < 1 or (z < 9.5 and abs(x) < 18.6) or (abs(x) > 17 and z < -4) or in_poly(X, Z, WATER_XZ)[0]:
            continue
        y = -0.16 * min(lev, 10) + (0.16 if lev < 1 else 0)
        if dist_poly(X, Z, RIM)[0] < 1.3:
            continue
        with A.at(_G.uniform(0, 180), x, z, y):
            A.bx("tela", -0.2, 0.2, 0, 0.82, -0.12, 0.12, (0.24, 0.27, 0.34), "xXzZ")
            A.bx("tela", -0.24, 0.24, 0.82, 1.45, -0.14, 0.14, clo[k % 6], "xXzZY")
            A.bx("tela", -0.1, 0.1, 1.45, 1.72, -0.1, 0.1, (0.72, 0.54, 0.42), "xXzZY")
        k += 1


if __name__ == "__main__":
    feed(merge(poli_block()), "stone", ((STUCCO, "plaster"), (TILE, "teja"), (GLASSC, "glass")))
    wings(); centre()
    reef(); group()
    st, wa = square()
    feed(merge(st), "stone"); feed(merge(wa), "water")
    people()
    A.save("Q185382", None, vary=0.10, freq=0.25, join={"tela": "stone", "stone": "marmol"})
