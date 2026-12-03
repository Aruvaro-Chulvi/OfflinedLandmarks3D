"""
Wieskirche — Pilgrimage Church of the Scourged Saviour on the Wies (Q156675), Steingaden, Bavaria — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Dominikus Zimmermann (1685–1766), with his brother Johann Baptist Zimmermann (1680–1758) for the
frescoes and stucco, 1745–1754; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 49867155 (the church): long axis at 88.5°, so the curved west façade faces 268.5°. Oval nave
  with its ambulatory 27.5 m wide (flat sides between the «transept» pilasters) and about 33 m long, the
  semicircular narthex of the west façade (radius 7.9 m, its apex 21.9 m west of the centre of the oval), the
  long choir 14.6 m wide reaching 32.5 m east of the centre, the tower (way 680768258, 6.2 × 6.4 m) at its
  north-east end with a sacristy beside it.
- de.wikipedia: inner length 54 m, nave 29 × 25 m, vault 20.6 m (nave) and 16.3 m (choir); the east tower;
  the abbots' summer house (Prälatenhaus) east of the tower.
- Heights measured on near-side photos from the north (Wikimedia Commons «Wieskirche Ansicht.JPG»,
  «Wieskirche1.JPG», scaled by the OSM length, ±7 %): nave cornice 16.4 m, roof break 21.3 m, ridge 29 m; choir
  cornice 15 m, ridge 22 m; façade gable 24.5 m with its finial to 26 m; tower shaft to 22 m, belfry with the
  clocks to 29.8 m, onion dome to 35 m, lantern, small onion, ball and cross to 40.5 m.
- Prälatenhaus: OSM ways 238039730 and 470769256 together, a U open to the east; three rows of windows,
  eaves at 11.2 m, hipped roofs (photo «Steingaden - Wieskirche u Pfarramt v O, Mauer 01.JPG»).
- The square with the picnic tables south of the church and its five trees (OSM nodes 1327368385x–86x), the
  forecourt before the west front, the meadow around; the farm Wies 11 (OSM way 167805613: house and barn) and
  its barn (way 238039735) south-east of the church.
Pale pink-cream render with white architectural members (pilasters, cornices, window frames), gilt capitals on
the half-columns of the façade, red-brown tile roofs, a green copper onion dome.

Axes (docs/MODEL_SPEC.md): +Y up, the west façade faces +Z, +X to the south (heading − 90° = 178.5°),
origin on the ground in the centre of the oval nave.

    python model_sources/Q156675_wieskirche.py   -> models/Q156675/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, quad, extrude, crumple, noise3, write_glb  # noqa: E402

rng = np.random.default_rng(1754)

WALL = np.array((0.97, 0.89, 0.84))       # pale pink-cream render
WHITE = (0.96, 0.96, 0.94)
PLINTH = (0.88, 0.87, 0.84)
GOLD = (0.80, 0.62, 0.26)
GLASS = (0.20, 0.22, 0.25)
DOOR = (0.36, 0.26, 0.18)
ROOF = np.array((0.58, 0.31, 0.22))
COPPER = (0.33, 0.44, 0.41)
FARM_ROOF = np.array((0.66, 0.34, 0.23))
WOOD = (0.34, 0.27, 0.21)
PAVE = (0.74, 0.73, 0.70)
GRAVEL = (0.80, 0.77, 0.70)
GRASS = (0.38, 0.52, 0.24)
FOUND = -3.0


def wall_c(k=1.0):
    return tuple(np.clip(WALL * k * (1 + rng.normal(0, 0.01)), 0, 1))


def roof_c(k=1.0, base=ROOF):
    return tuple(np.clip(base * k * (1 + rng.normal(0, 0.03)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def disc_z(rx, ry, d, c, seg=16):
    """A flat elliptical disc facing +z, from z = 0 to z = d."""
    return cyl(1, 1, d, c, seg).R(math.pi / 2, 0, 0).S(rx, ry, 1)


def place(ms, px, pz, nx, nz, y=0.0):
    """Turn meshes built facing +z (centred on x = 0, z = 0) to face (nx, nz) and move them to (px, y, pz)."""
    ry = math.atan2(nx, nz)
    return [m.R(0, ry, 0).T(px, y, pz) for m in ms]


def fix_out(m, centre):
    """Wind every face so that its normal points away from centre (x, y, z)."""
    v = m.v[m.f]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    out = v.mean(1) - np.asarray(centre)
    flip = (n * out).sum(1) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def loft(rings, c, closed=True):
    """Faces between successive rings of equal length (lists of (x, y, z))."""
    n = len(rings[0])
    V = [p for r in rings for p in r]
    F = []
    for k in range(len(rings) - 1):
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            a, b, cc, d = k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i
            F += [(a, b, cc), (a, cc, d)]
    return Mesh(V, F, c)


def hip(x0, x1, z0, z1, y0, y1, c, gable_w=False):
    """A hipped roof over the rectangle at y0, ridge at y1 along the longer side (45°-ish, slope = rise / half width).
    gable_w: no hip on the +z end (it runs into another roof)."""
    w, d = x1 - x0, z1 - z0
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    if d >= w:
        h = w / 2
        za, zb = z0 + h, (z1 if gable_w else z1 - h)
        V = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (cx, y1, za), (cx, y1, zb)]
        F = [(0, 4, 1), (1, 4, 5), (1, 5, 2), (2, 5, 3), (3, 5, 4), (3, 4, 0)]
    else:
        h = d / 2
        xa, xb = x0 + h, x1 - h
        V = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (xa, y1, cz), (xb, y1, cz)]
        F = [(0, 4, 5), (0, 5, 1), (1, 5, 2), (2, 5, 4), (2, 4, 3), (3, 4, 0)]
    return fix_out(Mesh(V, F, c), (cx, y0 - 5, cz))


# ── Openings ─────────────────────────────────────────────────────────────────
def arch_window(w, y0, y1, frame=WHITE, glass=GLASS, d=0.14, fw=0.22):
    """A round-headed window facing +z: dark glass with a white frame around it."""
    r = w / 2
    out = [B(-r - fw, r + fw, y0 - fw, y1 - r, 0.0, d * 0.6, frame),
           disc_z(r + fw, r + fw, d * 0.6, frame, 16).T(0, y1 - r, 0),
           B(-r, r, y0, y1 - r, 0.0, d, glass),
           disc_z(r, r, d, glass, 16).T(0, y1 - r, 0)]
    return out


def oval_window(rx, ry, yc, frame=WHITE, glass=GLASS, d=0.14, fw=0.22):
    return [disc_z(rx + fw, ry + fw, d * 0.6, frame, 16).T(0, yc, 0), disc_z(rx, ry, d, glass, 16).T(0, yc, 0)]


def pilaster(w, y0, y1, d=0.35, c=WHITE):
    return [B(-w / 2, w / 2, y0, y1, -0.3, d, c)]


# ── The nave: a long oval (superellipse) with flat-ish sides ─────────────────
NB, NA, NN = 13.75, 16.5, 2.5          # half-width (x), half-length (z), exponent
NAVE_EAVE, NAVE_KINK, NAVE_RIDGE = 16.4, 21.3, 29.0


def nave_xy(t):
    c, s = math.cos(t), math.sin(t)
    return (NB * math.copysign(abs(c) ** (2 / NN), c), NA * math.copysign(abs(s) ** (2 / NN), s))


def nave_normal(x, z):
    gx = NN / NB * abs(x / NB) ** (NN - 1) * math.copysign(1, x)
    gz = NN / NA * abs(z / NA) ** (NN - 1) * math.copysign(1, z)
    L = math.hypot(gx, gz) or 1
    return gx / L, gz / L


def nave_ring(n, d=0.0):
    pts = []
    for t in np.linspace(0, 2 * math.pi, n, endpoint=False):
        x, z = nave_xy(t)
        nx, nz = nave_normal(x, z)
        pts.append((x + d * nx, z + d * nz))
    return pts


def nave_at(side, z):
    """Point on the nave wall at z on side +1 (south, +x) or −1, and its outward normal."""
    x = side * NB * max(0.0, 1 - abs(z / NA) ** NN) ** (1 / NN)
    return x, z, nave_normal(x, z)


def nave():
    parts = []
    ring = nave_ring(96)
    parts.append(extrude(ring, FOUND, NAVE_EAVE - 0.6, wall_c()))
    parts.append(extrude(nave_ring(96, 0.12), FOUND, 1.3, PLINTH))
    parts.append(extrude(nave_ring(96, 0.25), NAVE_EAVE - 0.6, NAVE_EAVE - 0.25, WHITE))
    parts.append(extrude(nave_ring(96, 0.5), NAVE_EAVE - 0.25, NAVE_EAVE, WHITE))
    # bays along both sides: pilasters between, tall round-headed windows and oval windows above
    PIL = (-12.2, -8.0, -4.6, 4.6, 8.0, 11.6)
    WIN = (-10.2, -6.3, -2.2, 0.0, 2.2, 6.3, 9.9)
    for s in (-1, 1):
        for z in PIL:
            x, z_, (nx, nz) = nave_at(s, z)
            parts += place(pilaster(1.5, 1.3, NAVE_EAVE - 0.6), x, z_, nx, nz)
            parts += place([B(-0.95, 0.95, NAVE_EAVE - 1.6, NAVE_EAVE - 0.6, -0.3, 0.5, WHITE)], x, z_, nx, nz)
        for z in WIN:
            x, z_, (nx, nz) = nave_at(s, z)
            if abs(z) < 1:                                  # the middle of the «transept»: big window, round one above
                ms = arch_window(1.9, 3.6, 11.0) + oval_window(0.9, 0.9, 13.3)
            elif abs(z) < 3:
                ms = arch_window(1.5, 4.2, 10.2) + oval_window(0.55, 0.8, 13.0)
            else:
                ms = arch_window(1.7, 3.8, 10.6) + oval_window(0.75, 0.95, 13.1)
            parts += place(ms, x, z_, nx, nz)
    # roof: the lower ring over the ambulatory, the break, the upper hipped roof with its short ridge
    n = 24
    eave, kink, top = [], [], []
    for t in np.linspace(0, 2 * math.pi, n, endpoint=False):
        x, z = nave_xy(t)
        nx, nz = nave_normal(x, z)
        eave.append((x + 0.85 * nx, NAVE_EAVE, z + 0.85 * nz))
        kink.append((x - 3.3 * nx, NAVE_KINK, z - 3.3 * nz))
        top.append((0.0, NAVE_RIDGE, 5.0 * math.sin(t)))
    rf = loft([eave, kink], roof_c())
    parts.append(fix_out(rf, (0, 0, 0)))
    ru = loft([kink, top], roof_c(0.95))
    parts.append(fix_out(ru, (0, 0, 0)))
    parts.append(tube([(0, NAVE_RIDGE + 0.05, -5.0), (0, NAVE_RIDGE + 0.05, 5.0)], 0.18, roof_c(0.8), 6))
    # dormers: lower roof on both sides and on the upper roof
    for s in (-1, 1):
        for z, y, xin in ((-6.0, 17.6, NB - 0.6), (6.0, 17.6, NB - 0.6), (0.0, 22.4, NB - 4.8)):
            x = s * xin
            parts.append(B(min(x, x - s * 1.4), max(x, x - s * 1.4), y - 0.6, y + 0.8, z - 0.55, z + 0.55, roof_c(0.9)))
            parts.append(quad(x, y + 0.1, z, 0.7, 0.6, "+x" if s > 0 else "-x", GLASS, eps=0.03))
    # lightning-conductor masts seen on the photos
    for z in (-4.0, 0.0, 4.0):
        parts.append(B(-0.04, 0.04, NAVE_RIDGE, NAVE_RIDGE + 2.6, z - 0.04, z + 0.04, (0.3, 0.3, 0.3)))
    return parts


# ── The west front: the semicircular narthex with paired half-columns ───────
NR, NZ0 = 7.9, 14.0                     # radius and centre (z) of the narthex


def narthex_pt(phi, d=0.0):
    """phi: angle from +z (the axis), positive towards +x."""
    r = NR + d
    return r * math.sin(phi), NZ0 + r * math.cos(phi), math.sin(phi), math.cos(phi)


def facade():
    parts = []
    ring = [(NR * math.sin(a), NZ0 + NR * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)]
    parts.append(extrude(ring, FOUND, NAVE_EAVE - 0.6, wall_c(1.01)))
    parts.append(extrude([(x * (NR + 0.15) / NR, NZ0 + (z - NZ0) * (NR + 0.15) / NR) for x, z in ring], FOUND, 1.4, PLINTH))
    ring2 = [(x * (NR + 0.3) / NR, NZ0 + (z - NZ0) * (NR + 0.3) / NR) for x, z in ring]
    parts.append(extrude(ring2, NAVE_EAVE - 1.5, NAVE_EAVE - 0.25, WHITE))
    ring3 = [(x * (NR + 0.7) / NR, NZ0 + (z - NZ0) * (NR + 0.7) / NR) for x, z in ring]
    parts.append(extrude(ring3, NAVE_EAVE - 0.25, NAVE_EAVE, WHITE))
    # paired half-columns with gilt capitals, in three bays
    for a in (16, 24, 60, 68):
        for s in (-1, 1):
            phi = math.radians(a * s)
            x, z, nx, nz = narthex_pt(phi, 0.05)
            parts.append(cyl(0.62, 0.62, 1.4, PLINTH, 12).T(x, 0, z))
            parts.append(cyl(0.45, 0.42, NAVE_EAVE - 3.1, WHITE, 12).T(x, 1.4, z))
            parts.append(lathe([(0.42, 0), (0.62, 0.55), (0.7, 0.75), (0.0, 0.75)], GOLD, 12).T(x, NAVE_EAVE - 1.7, z))
    # the portal, the windows of the three bays
    x, z, nx, nz = narthex_pt(0.0)
    door = [B(-1.25, 1.25, 0.0, 3.6, 0.0, 0.1, DOOR), disc_z(1.25, 1.25, 0.1, DOOR, 16).T(0, 3.6, 0),
            B(-1.6, 1.6, 0.0, 3.6, -0.1, 0.06, WHITE), disc_z(1.6, 1.6, 0.06, WHITE, 16).T(0, 3.6, -0.1),
            B(-2.0, 2.0, 5.3, 5.7, -0.1, 0.4, GOLD)]
    parts += place(door + arch_window(1.6, 6.6, 11.6) + oval_window(0.8, 0.6, 13.5), x, z, nx, nz)
    for s in (-1, 1):
        x, z, nx, nz = narthex_pt(math.radians(42 * s))
        parts += place(arch_window(1.6, 3.8, 10.6) + oval_window(0.6, 0.85, 13.2), x, z, nx, nz)
        x, z, nx, nz = narthex_pt(math.radians(82 * s))
        parts += place(arch_window(1.3, 4.2, 10.2) + oval_window(0.5, 0.7, 13.0), x, z, nx, nz)
    # roof of the narthex: a half cone rising into the nave roof
    lo, hi = [], []
    for a in np.linspace(-math.pi / 2 - 0.15, math.pi / 2 + 0.15, 17):
        lo.append((math.sin(a) * (NR + 0.8), NAVE_EAVE, NZ0 + math.cos(a) * (NR + 0.8)))
        hi.append((math.sin(a) * 1.5, NAVE_KINK - 0.5, NZ0 - 4.0 + math.cos(a) * 1.5))
    parts.append(fix_out(loft([lo, hi], roof_c(), closed=False), (0, 0, NZ0 - 2)))
    # the curved gable over the middle bay, in front of the roof, with its oval window, volutes and finials
    prof = [(-5.2, 0.0), (5.2, 0.0), (4.6, 0.9), (3.6, 1.6), (3.0, 2.6), (2.9, 4.2), (2.4, 5.6), (1.6, 6.8),
            (0.8, 7.4), (0.0, 7.6), (-0.8, 7.4), (-1.6, 6.8), (-2.4, 5.6), (-2.9, 4.2), (-3.0, 2.6), (-3.6, 1.6),
            (-4.6, 0.9)]
    zf = NZ0 + math.sqrt(NR ** 2 - 3.0 ** 2) + 0.2
    g = extrude(prof, 0.0, 1.6, wall_c(1.02)).R(-math.pi / 2, 0, 0).T(0, NAVE_EAVE, zf)
    parts.append(g)
    edge = [(x, y + 0.12) for x, y in prof[2:]] + [prof[2]]
    for (xa, ya), (xb, yb) in zip(edge[:-1], edge[1:-1]):
        parts.append(tube([(xa, NAVE_EAVE + ya, zf - 0.8), (xb, NAVE_EAVE + yb, zf - 0.8)], 0.18, WHITE, 6))
    parts += [m.T(0, 0, zf) for m in oval_window(0.75, 1.0, NAVE_EAVE + 3.6)]
    for s in (-1, 1):
        parts.append(cyl(0.35, 0.35, 3.6, WHITE, 10).T(s * 2.6, NAVE_EAVE, zf + 0.2))
        parts.append(lathe([(0.3, 0), (0.45, 0.3), (0.25, 0.7), (0.35, 0.9), (0.0, 1.3)], GOLD, 10)
                     .T(s * 4.3, NAVE_EAVE + 0.8, zf - 0.2))
    parts.append(lathe([(0.4, 0), (0.6, 0.4), (0.3, 0.9), (0.45, 1.2), (0.0, 1.9)], GOLD, 12).T(0, NAVE_EAVE + 7.6, zf - 0.6))
    # flat stone landing and steps before the portal
    for k in range(3):
        parts.append(B(-4.0 + k * 0.3, 4.0 - k * 0.3, FOUND, 0.15 + k * 0.15, NZ0 + NR - 0.5, NZ0 + NR + 2.2 - k * 0.5, PLINTH))
    return parts


# ── The choir, the sacristy and the tower ─────────────────────────────────────
CH_EAVE, CH_RIDGE = 15.0, 22.0
CHOIR = [(-7.35, -11.0), (7.3, -11.0), (7.3, -29.0), (4.5, -32.5), (-5.2, -32.5), (-7.35, -29.1)]
TX0, TX1, TZ0, TZ1 = -5.2, 1.0, -37.1, -30.6       # the tower
TOWER_TOP = 22.0


def choir():
    parts = []
    parts.append(extrude(CHOIR, FOUND, CH_EAVE - 0.5, wall_c()))
    parts.append(extrude([(x * 1.015, z) for x, z in CHOIR], FOUND, 1.2, PLINTH))
    parts.append(extrude([(x * 1.03 + (0.25 if x > 0 else -0.25), z) for x, z in CHOIR[1:5]] + [(-7.6, -29.1), (-7.6, -11.0)],
                         CH_EAVE - 0.5, CH_EAVE, WHITE))
    for s in (-1, 1):
        xw = 7.3 if s > 0 else -7.35
        nrm = "+x" if s > 0 else "-x"
        for z in (-14.0, -18.0, -22.0, -26.0):
            parts += place(arch_window(1.4, 4.4, 10.4) + oval_window(0.6, 0.6, 12.6) + oval_window(0.42, 0.42, 2.2),
                           xw, z, s, 0.0)
        for z in (-16.0, -20.0, -24.0, -28.2):
            parts.append(B(min(xw, xw + s * 0.3), max(xw, xw + s * 0.3), 1.2, CH_EAVE - 0.5, z - 0.6, z + 0.6, WHITE))
    # the roof, running into the nave roof on the west and hipped against the tower on the east
    V = [(-7.9, CH_EAVE, -6.0), (7.9, CH_EAVE, -6.0), (7.9, CH_EAVE, -33.0), (-7.9, CH_EAVE, -33.0),
         (0.0, CH_RIDGE, -6.0), (0.0, CH_RIDGE, -26.0)]
    F = [(1, 2, 5), (1, 5, 4), (3, 0, 4), (3, 4, 5), (2, 3, 5)]
    parts.append(fix_out(Mesh(V, F, roof_c()), (0, 0, -18)))
    for z in (-15.0, -22.0):
        for s in (-1, 1):
            x = s * 4.6
            parts.append(B(min(x, x - s * 1.2), max(x, x - s * 1.2), CH_EAVE + 2.3, CH_EAVE + 3.4, z - 0.45, z + 0.45, roof_c(0.9)))
    # sacristy south of the tower
    parts.append(B(TX1, 4.5, FOUND, 8.5, TZ0, TZ1 - 1.9, wall_c()))
    parts.append(hip(TX1 - 0.2, 4.8, TZ0 - 0.3, TZ1 - 1.6, 8.5, 10.6, roof_c()))
    return parts


def tower():
    parts = []
    cx, cz = (TX0 + TX1) / 2, (TZ0 + TZ1) / 2
    hx, hz = (TX1 - TX0) / 2, (TZ1 - TZ0) / 2
    parts.append(B(TX0, TX1, FOUND, TOWER_TOP, TZ0, TZ1, wall_c()))
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = cx + sx * hx, cz + sz * hz
            parts.append(B(x - 0.45 - 0.1 * (sx < 0), x + 0.45 + 0.1 * (sx > 0), 0.0, TOWER_TOP, z - 0.45 - 0.1 * (sz < 0), z + 0.45 + 0.1 * (sz > 0), WHITE))
    parts.append(B(TX0 - 0.35, TX1 + 0.35, TOWER_TOP - 0.6, TOWER_TOP + 0.25, TZ0 - 0.35, TZ1 + 0.35, WHITE))
    for y in (16.0, 19.5):                      # small windows of the shaft
        parts.append(quad(cx, y, TZ1, 0.6, 1.4, "+z", GLASS, eps=0.05))
        parts.append(quad(TX0, y, cz, 0.6, 1.4, "-x", GLASS, eps=0.05))
        parts.append(quad(TX1, y, cz, 0.6, 1.4, "+x", GLASS, eps=0.05))
        parts.append(quad(cx, y, TZ0, 0.6, 1.4, "-z", GLASS, eps=0.05))
    # belfry: a square with cut corners, arched louvres, clock faces, cornice
    r = 2.75
    ch = 0.9
    oct_ = [(r - ch, -r), (r, -r + ch), (r, r - ch), (r - ch, r), (-r + ch, r), (-r, r - ch), (-r, -r + ch), (-r + ch, -r)]
    y0, y1 = TOWER_TOP + 0.25, 29.4
    parts.append(extrude([(cx + x, cz + z) for x, z in oct_], y0, y1, wall_c(1.01)))
    for k, (nx, nz) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
        px, pz = cx + nx * r, cz + nz * r
        ms = arch_window(1.1, 23.6, 26.6, glass=(0.15, 0.15, 0.16)) + \
            [disc_z(0.85, 0.85, 0.12, WHITE, 18).T(0, 28.2, 0.02), disc_z(0.7, 0.7, 0.14, (0.25, 0.22, 0.2), 18).T(0, 28.2, 0.03),
             B(-0.05, 0.05, 27.8, 28.5, 0.15, 0.2, GOLD), B(-0.3, 0.05, 28.15, 28.25, 0.15, 0.2, GOLD)]
        parts += place(ms, px, pz, nx, nz)
    parts.append(extrude([(cx + x * 1.12, cz + z * 1.12) for x, z in oct_], y1, y1 + 0.45, WHITE))
    # the onion dome, lantern, small onion, ball and cross
    onion = lathe([(3.0, 0.0), (2.95, 0.3), (3.25, 1.2), (3.2, 2.0), (2.7, 3.0), (1.8, 3.9), (1.0, 4.5), (0.6, 5.0),
                   (0.55, 5.3), (0.0, 5.32)], COPPER, 20).T(cx, y1 + 0.45, cz)
    parts.append(onion)
    yl = y1 + 0.45 + 5.2
    parts.append(cyl(0.6, 0.6, 1.4, WHITE, 12).T(cx, yl, cz))
    parts.append(lathe([(0.8, 0), (0.95, 0.4), (0.7, 0.9), (0.3, 1.25), (0.12, 1.5), (0.0, 1.52)], COPPER, 14).T(cx, yl + 1.4, cz))
    parts.append(sphere(0.25, GOLD, 10, 6).T(cx, yl + 3.15, cz))
    parts.append(B(cx - 0.06, cx + 0.06, yl + 3.3, yl + 5.0, cz - 0.06, cz + 0.06, GOLD))
    parts.append(B(cx - 0.06, cx + 0.06, yl + 4.2, yl + 4.33, cz - 0.55, cz + 0.55, GOLD))
    return parts


# ── The Prälatenhaus (abbots' house), a U open to the east ────────────────────
PR_EAVE = 11.2
PRAL = [(-14.4, -38.0), (12.7, -38.0), (12.7, -54.9), (2.9, -54.9), (2.9, -47.4), (-4.7, -47.4), (-4.7, -54.9),
        (-14.4, -54.9)]


def inside(poly, x, z):
    c = False
    n = len(poly)
    for i in range(n):
        (x0, z0), (x1, z1) = poly[i], poly[(i + 1) % n]
        if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
            c = not c
    return c


def grid_windows(poly, rows, step=3.0, w=1.1, h=1.6, margin=1.6, skip=None):
    out = []
    n = len(poly)
    for i in range(n):
        (x0, z0), (x1, z1) = poly[i], poly[(i + 1) % n]
        L = math.hypot(x1 - x0, z1 - z0)
        if L < 3.2:
            continue
        ux, uz = (x1 - x0) / L, (z1 - z0) / L
        nx, nz = uz, -ux
        mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
        if inside(poly, mx + nx * 0.3, mz + nz * 0.3):
            nx, nz = -nx, -nz
        k = max(1, int((L - 2 * margin) / step) + 1)
        for j in range(k):
            t = (j + 0.5) * L / k
            px, pz = x0 + ux * t, z0 + uz * t
            if skip and skip(px, pz):
                continue
            for yc in rows:
                out += place([B(-w / 2 - 0.15, w / 2 + 0.15, yc - h / 2 - 0.15, yc + h / 2 + 0.15, 0.0, 0.05, WHITE),
                              B(-w / 2, w / 2, yc - h / 2, yc + h / 2, 0.0, 0.08, GLASS)], px, pz, nx, nz)
    return out


def pralatenhaus():
    parts = [extrude(PRAL, FOUND, PR_EAVE - 0.4, wall_c(1.02)),
             extrude([(x * 1.0, z) for x, z in PRAL], FOUND, 0.9, PLINTH)]
    # cornice: rectangles of the three bodies
    for x0, x1, z0, z1 in ((-14.4, 12.7, -47.4, -38.0), (-14.4, -4.7, -54.9, -38.0), (2.9, 12.7, -54.9, -38.0)):
        parts.append(B(x0 - 0.35, x1 + 0.35, PR_EAVE - 0.4, PR_EAVE, z0 - 0.35, z1 + 0.35, WHITE))
        for x in (x0, x1):
            for z in (z0, z1):
                parts.append(B(x - 0.4, x + 0.4, 0.9, PR_EAVE - 0.4, z - 0.4, z + 0.4, WHITE))
    parts += grid_windows(PRAL, (2.4, 5.6, 8.8),
                          skip=lambda px, pz: TX0 - 0.5 < px < 4.8 and pz > -38.5)   # where the tower and sacristy touch
    parts.append(hip(-14.9, 13.2, -47.9, -37.5, PR_EAVE, PR_EAVE + 5.0, roof_c()))
    parts.append(hip(-14.9, -4.2, -55.4, -37.5, PR_EAVE, PR_EAVE + 5.3, roof_c(0.97)))
    parts.append(hip(2.4, 13.2, -55.4, -37.5, PR_EAVE, PR_EAVE + 5.3, roof_c(0.97)))
    for x, z in ((-9.5, -44.0), (8.0, -44.0), (-1.0, -41.0)):
        parts.append(B(x - 0.45, x + 0.45, PR_EAVE + 2.5, PR_EAVE + 6.6, z - 0.45, z + 0.45, wall_c(0.98)))
        parts.append(B(x - 0.55, x + 0.55, PR_EAVE + 6.6, PR_EAVE + 6.8, z - 0.55, z + 0.55, roof_c(0.8)))
    # link between the tower and the house
    parts.append(B(TX0, TX1, FOUND, 9.0, -38.3, TZ0 + 0.1, wall_c()))
    # the yard inside the U, gravel
    parts.append(B(-4.7, 2.9, -0.4, 0.06, -54.9, -47.4, GRAVEL))
    return parts


# ── Farm buildings south-east (OSM ways 167805613, 238039735) ─────────────────
def farm_house(x0, x1, z0, z1, eave, ridge, house_from=None, c_wall=(0.93, 0.92, 0.88)):
    """A Bavarian farm: gabled roof with wide eaves along z, a white house at the −z end and a wooden barn."""
    parts = []
    zs = house_from if house_from is not None else z1
    if house_from is not None:
        parts.append(B(x0, x1, FOUND, eave, z0, zs, c_wall))
        parts.append(B(x0, x1, FOUND, eave, zs, z1, WOOD))
    else:
        parts.append(B(x0, x1, FOUND, eave, z0, z1, WOOD))
    cx = (x0 + x1) / 2
    o = 1.4
    # gable ends
    for z in (z0, z1):
        col = c_wall if (house_from is not None and z == z0) else WOOD
        V = [(x0, eave, z), (x1, eave, z), (cx, ridge - 0.2, z)]
        parts.append(fix_out(Mesh(V, [(0, 1, 2)], col), (cx, eave, (z0 + z1) / 2)))
    rc = roof_c(1.0, FARM_ROOF)
    for s in (-1, 1):
        xe = cx + s * ((x1 - x0) / 2 + o)
        ye = eave - o * (ridge - eave) / ((x1 - x0) / 2)
        V = [(xe, ye, z0 - o), (xe, ye, z1 + o), (cx, ridge, z1 + o), (cx, ridge, z0 - o)]
        m = Mesh(V, [(0, 1, 2), (0, 2, 3)], rc)
        parts.append(fix_out(m, (cx, eave - 5, (z0 + z1) / 2)))
        parts.append(Mesh([(xe, ye - 0.2, z0 - o), (xe, ye - 0.2, z1 + o), (xe, ye, z1 + o), (xe, ye, z0 - o)],
                          [(0, 1, 2), (0, 2, 3), (0, 2, 1), (0, 3, 2)], rc))
    if house_from is not None:
        for yc in (1.6, 4.4):
            for k in range(4):
                x = x0 + (k + 0.5) * (x1 - x0) / 4
                parts.append(quad(x, yc, z0, 0.9, 1.2, "-z", GLASS, eps=0.04))
            for k in range(3):
                z = z0 + (k + 0.5) * (zs - z0) / 3
                parts.append(quad(x0, yc, z, 0.9, 1.2, "-x", GLASS, eps=0.04))
                parts.append(quad(x1, yc, z, 0.9, 1.2, "+x", GLASS, eps=0.04))
        # wooden balcony along the gable
        parts.append(B(x0 + 1.0, x1 - 1.0, 3.2, 3.3, z0 - 1.1, z0, WOOD))
        parts.append(B(x0 + 1.0, x1 - 1.0, 3.3, 4.2, z0 - 1.15, z0 - 1.05, WOOD))
    # barn gate
    parts.append(quad(x0, 2.0, (zs + z1) / 2 if house_from is not None else (z0 + z1) / 2, 3.2, 4.0, "-x", (0.22, 0.17, 0.13), eps=0.04))
    return parts


# ── Ground: the meadow, the forecourt, the paths, the trees of the square ────
FOOTPRINT = [(-18.0, 31.0), (18.0, 31.0), (18.0, 3.0), (31.0, 3.0), (31.0, -31.0), (38.25, -31.0),
             (38.25, -28.1), (53.7, -28.1), (53.7, -14.5), (66.7, -14.5), (66.7, -28.6), (54.25, -28.6),
             (54.25, -57.7), (38.25, -57.7), (38.25, -31.1), (18.0, -31.1), (18.0, -58.0), (-18.0, -58.0)]
MEADOW = [(-18.0, 31.0), (18.0, 31.0), (18.0, 3.0), (31.0, 3.0), (31.0, -31.0), (18.0, -31.0), (18.0, -58.0),
          (-18.0, -58.0)]


def blob(cx, cy, cz, r, flat, col, seed, seg=9, rings=5):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.32, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def limb(p0, p1, r0, r1, col, seg=6, bend=0.0, n=3):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = []
    pts = [p0 + (p1 - p0) * t + np.array([0, bend * math.sin(math.pi * t), 0]) for t in np.linspace(0, 1, n + 1)]
    for k in range(n):
        r = r0 + (r1 - r0) * (k + 0.5) / n
        out.append(tube([pts[k], pts[k + 1]], r, col, seg))
    return out


def broadleaf(x, z, y, h, crown, seed):
    """A linden/maple of the square: a trunk forking into a few boughs and a rounded crown of clumps."""
    rr = np.random.default_rng(seed)
    BK = (0.36, 0.31, 0.26); FOL = (0.24, 0.36, 0.16)
    fork = (x, y + h * 0.35, z)
    out = limb((x, y - 0.5, z), fork, 0.32, 0.25, BK, 7)
    cy, rxz, ry = y + h * 0.64, crown / 2, h * 0.3
    for k in range(5):
        a = k * 2 * math.pi / 5 + rr.normal(0, 0.3)
        tip = (x + rxz * 0.5 * math.cos(a), cy + rr.normal(0, 0.6), z + rxz * 0.5 * math.sin(a))
        out += limb(fork, tip, 0.16, 0.08, BK, 5, n=2)
    for k in range(12):
        u = rr.normal(size=3); u /= np.linalg.norm(u)
        u[1] = abs(u[1]) * 0.8 - 0.15
        p = (x + u[0] * rxz * 0.62, cy + u[1] * ry * 0.75, z + u[2] * rxz * 0.62)
        out.append(blob(*p, crown * (0.26 + 0.06 * rr.random()), 0.8, FOL, seed + k))
    return out


TREES = [  # (x, z, height, crown) — OSM nodes 13273683857–61 (the square south of the church)
    (20.5, -5.3, 14, 10), (21.4, -12.5, 13, 9), (22.9, -18.7, 15, 10), (15.7, -20.8, 12, 8), (28.5, -28.2, 13, 9),
]


def ground():
    parts = [extrude(MEADOW, -0.6, 0.03, GRASS)]
    # the paved forecourt before the west front and the path to the road on the south-west
    fc = [(0.0 + 12.5 * math.sin(a), NZ0 + 1.0 + 12.5 * math.cos(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 25)]
    parts.append(extrude(fc, -0.6, 0.07, PAVE))
    path = [(6.0, 24.0), (10.0, 26.0), (18.0, 8.0), (18.0, 3.0), (14.5, 3.0)]
    parts.append(extrude(path, -0.6, 0.06, GRAVEL))
    # path along the south side of the church to the square and the Prälatenhaus
    sp = [(14.0, 14.0), (17.5, 14.0), (17.5, -36.0), (13.2, -36.0), (13.2, -31.0), (15.0, -31.0), (15.0, 8.0)]
    parts.append(extrude(sp, -0.6, 0.055, GRAVEL))
    # the square with the picnic tables (OSM way 1446682306)
    sq = [(18.0, -1.0), (13.8, -30.5), (30.0, -31.0), (23.9, -3.1)]
    parts.append(extrude(sq, -0.6, 0.05, (0.62, 0.62, 0.50)))
    for x, z in ((18.7, -15.7), (21.6, -16.9), (19.2, -20.0), (23.0, -21.5), (20.0, -24.5)):
        parts.append(B(x - 0.9, x + 0.9, 0.7, 0.78, z - 0.35, z + 0.35, WOOD))
        for s in (-1, 1):
            parts.append(B(x - 0.9, x + 0.9, 0.42, 0.47, z + s * 0.65 - 0.13, z + s * 0.65 + 0.13, WOOD))
        parts.append(B(x - 0.08, x + 0.08, 0.0, 0.7, z - 0.08, z + 0.08, WOOD))
    for i, (x, z, h, cr) in enumerate(TREES):
        parts += broadleaf(x, z, 0.0, h, cr, 900 + 17 * i)
    return parts


def main():
    out = ROOT / "models" / "Q156675"
    out.mkdir(parents=True, exist_ok=True)
    church = merge(nave() + facade() + choir() + tower())
    house = merge(pralatenhaus())
    farms = merge(farm_house(38.75, 53.74, -57.2, -28.6, 6.6, 10.3, house_from=-45.0)
                  + farm_house(54.2, 66.2, -28.1, -15.0, 5.0, 8.2))
    gr = merge(ground())
    m = merge([church, house, farms, gr])
    tris, size = write_glb(out / "model.glb", [("wieskirche", church), ("pralatenhaus", house), ("farm", farms),
                                               ("ground", gr)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
