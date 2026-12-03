"""
Hipódromo de la Zarzuela (Q1620086), Madrid — the grandstands with Torroja's cantilevered shells and the racecourse
round them, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: architects Carlos Arniches Moltó (died 1958) and Martín Domínguez Esteban (died 1970), engineer
Eduardo Torroja Miret (died 1961); works 1935–1936, finished and opened 1941; rehabilitated 2004–2016.
Bien de Interés Cultural (2009). Protected in Spain until the end of 2050 (80 years after 1970, the rule for authors who died before 1987) -> "protected".

What is modelled:
- The three grandstands (Tribuna Norte, Central and Sur) with their roofs: thin reinforced-concrete shells, each
  module a piece of a hyperboloid that vaults upwards between two transverse frames, so the front edge is a row
  of arches. In section every frame is a «V»: a long cantilever over the stands rising towards the track, a rear
  arm over the upper gallery held down by steel ties, and a single column under the low point. The shell is
  thick at the column and very thin at the edges.
- Under each roof: the stepped concrete terraces, the upper gallery at the top, and the base building at the
  back (bars, betting booths) with its arcade facing the paddock; the round stair towers at the ends of each
  grandstand; low white blocks in the gaps between the grandstands and at the south end (as far as the OSM
  building goes).
- The racecourse, laid on the real ground (it falls about 25 m across the grounds): the turf course (an oval of
  about 1,860 m with its two long chutes, the straight mile to the north on the home side and the chute to the
  south on the far side), the sand track and the inner sand track inside it, the dry grass between them, the
  infield with its training rings and paths (coloured from the orthophoto) and the small training oval at its
  north end; the white rails of the turf course (inside and outside, along the chutes too) and of the sand track.
- Behind the grandstands: the paddock and the pelouse in front of the stands (lawns, paths and paving coloured
  from the orthophoto), the galleries and the other buildings of the paddock, and the two groups of stables
  (north-west and south-west), each building from its OpenStreetMap outline with its courtyard, white walls and a
  hipped roof in the colour of its roof on the orthophoto; the yards round the stables, the roads and paths of
  the grounds, and the holm oaks where the orthophoto shows them.
- Not modelled: the fittings of the track (starting stalls, judges' box, distance posts, screens), the furniture,
  signs, the cars, the woods of the grounds outside the modelled area (the game keeps its own there).

Measurements (see meta.json for the sources):
- OpenStreetMap way 24542681 (building=yes): the whole row of grandstands, 231.7 × 29.3 m, long side facing
  87.7° (the track). Its centroid is the origin. Way 24531561 (the fence of the racecourse), relation 52312 (the
  turf course with its chutes) and the outlines of 60-odd buildings of the paddock and the stables
  (© OpenStreetMap contributors, ODbL), kept in model_sources/Q1620086_osm.json.
- PNOA orthophoto (IGN, 0.2 m/px, looked at only): the three shells measure 59 × 26.5 m (north, 12 modules),
  30 × 28 m (central, 6 modules) and 60 × 29.6 m (south, 12 modules); their front edges at z = 11.0, 7.6 and
  12.8 m (the central one is set back), the round stair towers at their ends.
- PNOA orthophoto at 0.6 m/px (kept, cropped, in model_sources/Q1620086_pnoa.jpg): the course, measured in its own
  axes (centre and direction below): straights 471 m between the centres of the bends, turf from 121.5 m off the
  axis to 153 m (160–180 m along the home straight, which widens towards the finish), sand track 96.5–121.5 m,
  dry grass 89.5–96.5 m, inner sand track 77–89.5 m, the training oval (92 × 101 m, 6.5 m wide); the colours of the
  infield, the paddock and the pelouse; the roof colours; the positions and crowns of the holm oaks (found on it
  automatically: dark, rough, green-grey crowns).
- IGN MDT05 (5 m, bare earth, models/Q1620086/terrain.json): every ground piece follows it (it is the ground the game
  uses there), every building goes down to the lowest ground under it.
- Frames every 5 m (CSIC, Informes de la Construcción); shell 6 cm at the edges and 65 cm at the columns, the
  cantilever up to 13 m (UPM/CSIC, Anales de Edificación 2018); the cantilever is usually given as 12.8 m.
  Heights measured on Wikimedia Commons photos («Hipódromo de la Zarzuela-1.JPG», from below,
  «Hipódromo de la Zarzuela-2.JPG», the profile of a shell from the end): underside at the column ≈ 11 m, front
  edge ≈ 13.6 m, rear edge ≈ 12.6 m, top of the terraces ≈ 7.5 m (±1 m). Stables and galleries: one storey
  (walls 3.8 m), their corner pavilions two (6.6 m).

Axes (docs/MODEL_SPEC.md): +Y up, the grandstands face the track: +Z points to 87.7° (east), +X to 357.7°
(north). Origin = centroid of OSM way 24542681; y = 0 = the pelouse in front of the central grandstand (ground_at
[0, 24]), the model is "ground": "keep". Latitude/longitude <-> model metres as Offlined places a model (spherical
Web Mercator metres at the origin's latitude), not the ellipsoid: over 1.3 km the difference is several metres.

    python model_sources/Q1620086_hipodromo_de_la_zarzuela.py               -> models/Q1620086/model.glb
    python model_sources/Q1620086_hipodromo_de_la_zarzuela.py --footprint   … and print the footprint for meta.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, triangulate, offset, walls, cap, ring_area, write_glb  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q1620086"
HERE = Path(__file__).resolve().parent

# OSM way 24542681 in model x/z (heading 87.7°, origin at its centroid 40.4665972, -3.7586329)
OUTLINE = [(-114.1, -6.3), (-111.2, 14.3), (-83.7, 11.2), (-83.5, 14.4), (-23.4, 10.0), (-23.5, 7.8), (1.1, 6.9), (0.8, 9.4),
           (31.9, 9.4), (31.7, 7.2), (56.6, 7.5), (56.4, 10.5), (116.7, 14.4), (117.5, -10.4), (59.8, -14.1), (59.1, -1.3),
           (56.2, 3.6), (32.0, 3.5), (32.0, -8.6), (30.3, -9.2), (30.2, -14.7), (-0.9, -14.9), (-0.7, -6.0), (-22.0, -6.0),
           (-26.2, -14.2), (-82.1, -10.8)]

# the three grandstands: (name, x of the south end, number of 5 m modules, z of the rear edge, z of the front edge)
STANDS = [("north", 56.9, 12, -15.5, 11.0),
          ("central", 0.2, 6, -20.4, 7.6),
          ("south", -85.0, 12, -16.8, 12.8)]
MOD = 5.0
CANT = 12.8                  # front cantilever, from the column to the front edge
Y_COL, Y_FRONT, Y_REAR = 11.0, 13.6, 12.6      # underside of the shell at the column, front and rear edges
T_EDGE, T_COL = 0.06, 0.65
Y_TERR = 7.5                 # top of the terraces / floor of the upper gallery
FOUND = -2.5

WHITE = (0.93, 0.92, 0.89)
SHELL_TOP = (0.90, 0.90, 0.88)
SHELL_UNDER = (0.80, 0.78, 0.73)
CONC = (0.74, 0.73, 0.70)
STEP = (0.80, 0.79, 0.76)
RISER = (0.62, 0.61, 0.58)
SEATS = (0.24, 0.42, 0.30)
DARK = (0.22, 0.21, 0.20)
GLASS = (0.20, 0.23, 0.26)
STEEL = (0.35, 0.36, 0.38)
RAIL = (0.96, 0.96, 0.95)
TURF = (0.27, 0.42, 0.20)
SAND = (0.81, 0.78, 0.71)
SAND2 = (0.77, 0.73, 0.65)
DRY = (0.63, 0.59, 0.46)
YARD = (0.79, 0.75, 0.66)
EARTH_ROAD = (0.83, 0.80, 0.72)
ASPHALT = (0.42, 0.42, 0.41)
PAVING = (0.63, 0.59, 0.53)
WALL = (0.90, 0.87, 0.80)
OAK = (0.25, 0.31, 0.19)
BARK = (0.30, 0.25, 0.20)

# ── Where things are: latitude/longitude <-> model metres (as Offlined places the model) ────────────────────────────
LAT0, LON0, HEADING = 40.4665972, -3.7586329, 87.7
R_EARTH = 6378137.0
_TH = math.pi - math.radians(HEADING)
_C, _S = math.cos(_TH), math.sin(_TH)
_KLON = R_EARTH * math.cos(math.radians(LAT0))


def ll_to_xz(lat, lon):
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    e = np.radians(lon - LON0) * _KLON; so = -np.radians(lat - LAT0) * R_EARTH
    return e * _C - so * _S, e * _S + so * _C


def xz_to_ll(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float)
    e = x * _C + z * _S; so = -x * _S + z * _C
    return LAT0 + np.degrees(-so / R_EARTH), LON0 + np.degrees(e / _KLON)


G = terrain_height(QID)          # (x, z) -> y of the real ground (IGN MDT05, terrain.json), 0 at ground_at


class Ortho:
    """The PNOA orthophoto kept in model_sources (colours, holm oaks)."""

    def __init__(self):
        self.box = json.loads((HERE / f"{QID}_pnoa.json").read_text(encoding="utf-8"))
        self.img = np.asarray(Image.open(HERE / f"{QID}_pnoa.jpg").convert("RGB"), float) / 255.0
        self.h, self.w = self.img.shape[:2]
        self.px = (self.box["E"] - self.box["W"]) * math.radians(1) * _KLON / self.w     # metres per pixel

    def ij(self, x, z):
        la, lo = xz_to_ll(x, z)
        i = (lo - self.box["W"]) / (self.box["E"] - self.box["W"]) * self.w
        j = (self.box["N"] - la) / (self.box["N"] - self.box["S"]) * self.h
        return i, j

    def colour(self, x, z, blur=1):
        """Mean colour round (x, z), a little lifted (the orthophoto is darker and hazier than the game's light)."""
        i, j = self.ij(x, z)
        i = np.clip(np.round(i).astype(int), blur, self.w - 1 - blur); j = np.clip(np.round(j).astype(int), blur, self.h - 1 - blur)
        acc = np.zeros(i.shape + (3,))
        for dj in range(-blur, blur + 1):
            for di in range(-blur, blur + 1):
                acc += self.img[j + dj, i + di]
        c = acc / (2 * blur + 1) ** 2
        return np.clip((c - 0.02) * 1.14, 0, 1)

    def xz_of(self, i, j):
        lo = self.box["W"] + (np.asarray(i, float) + 0.5) / self.w * (self.box["E"] - self.box["W"])
        la = self.box["N"] - (np.asarray(j, float) + 0.5) / self.h * (self.box["N"] - self.box["S"])
        return ll_to_xz(la, lo)


ORTHO = Ortho()


def prism_x(prof, x0, x1, cols):
    """Extrude a cross-section polygon prof = [(z, y), …] from x0 to x1. cols: one colour, or one colour per
    edge (edge i runs from prof[i] to prof[i + 1]); the end caps take cols[0]."""
    P = [(float(z), float(y)) for z, y in prof]
    n = len(P)
    cl = cols if isinstance(cols, list) else [cols] * n
    area = 0.5 * sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n))
    sgn = 1.0 if area > 0 else -1.0
    v, f, c = [], [], []
    for i in range(n):
        (z0, y0), (z1, y1) = P[i], P[(i + 1) % n]
        o = len(v)
        v += [(x0, y0, z0), (x0, y1, z1), (x1, y1, z1), (x1, y0, z0)]
        c += [cl[i]] * 4
        want = np.array([0.0, -(z1 - z0), (y1 - y0)]) * sgn          # outward normal of the edge
        q = np.array(v[o:o + 4])
        nn = np.cross(q[1] - q[0], q[2] - q[0])
        f += [(o, o + 1, o + 2), (o, o + 2, o + 3)] if nn @ want >= 0 else [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    pts, tris = triangulate(P)
    for xx, sx in ((x0, -1.0), (x1, 1.0)):
        o = len(v)
        v += [(xx, float(y), float(z)) for z, y in pts]
        c += [cl[0]] * len(pts)
        for tri in tris:
            q = np.array([v[o + t] for t in tri])
            nn = np.cross(q[1] - q[0], q[2] - q[0])
            f.append(tuple(o + t for t in (tri if nn[0] * sx >= 0 else tri[::-1])))
    return Mesh(np.array(v), np.array(f), np.array(c, float))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def plate_z(poly_xy, z, c, toward):
    """A flat shape drawn on a wall facing ±z (toward = +1 or -1): poly_xy = [(x, y), …]."""
    pts, tris = triangulate(poly_xy)
    v = np.stack([pts[:, 0], pts[:, 1], np.full(len(pts), z + 0.04 * toward)], 1)
    m = Mesh(v, tris, c)
    nn = np.cross(v[m.f[:, 1]] - v[m.f[:, 0]], v[m.f[:, 2]] - v[m.f[:, 0]])
    flip = nn[:, 2] * toward < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def arch_poly(xc, w, ys, n=10):
    """Outline of a round arch, width w, springing at ys, from the ground."""
    r = w / 2
    pts = [(xc - r, 0.0), (xc + r, 0.0)]
    for k in range(n + 1):
        a = math.pi * k / n
        pts.append((xc + r * math.cos(a), ys + r * math.sin(a)))
    return pts


# ── The shells ──────────────────────────────────────────────────────────────────────────────────────
def shell(x0, nmod, zr, zf):
    """The roof of one grandstand: nmod hyperboloid lobes between nmod + 1 frames."""
    zc = zf - CANT
    NU, NV_F, NV_R = 8, 10, 8
    zs = list(np.linspace(zr, zc, NV_R + 1)) + list(np.linspace(zc, zf, NV_F + 1))[1:]
    zs = np.array(zs)

    def under(z):
        if z >= zc:
            t = (z - zc) / (zf - zc)
            return Y_COL + (Y_FRONT - Y_COL) * t ** 1.6, t
        t = (zc - z) / (zc - zr)
        return Y_COL + (Y_REAR - Y_COL) * t ** 1.6, t

    def thick(t):
        return T_EDGE + (T_COL - T_EDGE) * (1 - t) ** 2.2

    def rise(t):
        return 0.55 + 0.75 * t

    ms = []
    for m in range(nmod):
        xa = x0 + m * MOD
        us = np.linspace(0, 1, NU + 1)
        top = np.zeros((len(zs), NU + 1, 3))
        bot = np.zeros((len(zs), NU + 1, 3))
        for i, z in enumerate(zs):
            yb, t = under(z)
            th = thick(t)
            for j, u in enumerate(us):
                lob = rise(t) * 4 * u * (1 - u)
                x = xa + u * MOD
                bot[i, j] = (x, yb + lob, z)
                top[i, j] = (x, yb + lob + th + 0.25 * (1 - t) * (1 - 4 * u * (1 - u)), z)
        for grid_, col, up in ((top, SHELL_TOP, True), (bot, SHELL_UNDER, False)):
            v, f = [], []
            for i in range(len(zs) - 1):
                for j in range(NU):
                    q = [grid_[i, j], grid_[i, j + 1], grid_[i + 1, j + 1], grid_[i + 1, j]]
                    o = len(v)
                    v += q
                    f += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
            sm = Mesh(np.array(v), np.array(f), col)
            nn = np.cross(sm.v[sm.f[:, 1]] - sm.v[sm.f[:, 0]], sm.v[sm.f[:, 2]] - sm.v[sm.f[:, 0]])
            flip = (nn[:, 1] < 0) if up else (nn[:, 1] > 0)
            sm.f[flip] = sm.f[flip][:, ::-1]
            ms.append(sm)
        # edges: front and rear arches, and the two sides of the end lobes
        for i in (0, len(zs) - 1):
            v, f = [], []
            for j in range(NU):
                q = [bot[i, j], bot[i, j + 1], top[i, j + 1], top[i, j]]
                o = len(v)
                v += q
                f += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
            ms.append(Mesh(np.array(v), np.array(f), WHITE))
        for j in ((0,) if m == 0 else ()) + ((NU,) if m == nmod - 1 else ()):
            v, f = [], []
            for i in range(len(zs) - 1):
                q = [bot[i, j], bot[i + 1, j], top[i + 1, j], top[i, j]]
                o = len(v)
                v += q
                f += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
            ms.append(Mesh(np.array(v), np.array(f), WHITE))
    # the frames: a column under the low point of every frame, a steel tie behind it
    for k in range(nmod + 1):
        x = x0 + k * MOD
        x = min(max(x, x0 + 0.3), x0 + nmod * MOD - 0.3)
        ms.append(cyl(0.22, 0.45, Y_COL - Y_TERR + 0.1, CONC, seg=8, sx=1.0).T(x, Y_TERR, zc))
        zt = zc - 6.5
        yt, _ = under(zt)
        ms.append(B(x - 0.06, x + 0.06, Y_TERR, yt + 0.05, zt - 0.06, zt + 0.06, STEEL))
    return merge(ms)


# ── The grandstand under it ─────────────────────────────────────────────────────────────────────────
def grandstand(x0, nmod, zr, zf):
    zc = zf - CANT
    x1 = x0 + nmod * MOD
    zb = zr + 2.5                                   # back wall (the arcade to the paddock)
    rows = 16
    rise = (Y_TERR - 1.0) / rows
    depth = (zf + 1.5 - (zc + 1.0)) / rows
    pc = [((zb, FOUND), WHITE), ((zf + 4.5, FOUND), WHITE), ((zf + 4.5, 1.2), WHITE), ((zf + 4.2, 1.2), WHITE),
          ((zf + 4.2, 0.9), STEP)]
    z, y = zf + 1.5, 0.9
    for k in range(rows):
        pc.append(((z, y), RISER))
        y += rise
        pc.append(((z, y), SEATS if k < 4 else STEP))
        z -= depth
    # the upper gallery: a low wall at the back of the terraces, then the floor to the back wall
    pc += [((z, y), STEP), ((zc + 0.3, Y_TERR), WHITE), ((zc + 0.3, Y_TERR + 1.1), WHITE), ((zc - 0.3, Y_TERR + 1.1), WHITE),
           ((zc - 0.3, Y_TERR), STEP), ((zb + 0.4, Y_TERR), WHITE), ((zb + 0.4, Y_TERR + 1.0), WHITE),
           ((zb, Y_TERR + 1.0), WHITE)]
    prof = [p for p, _ in pc]
    cols = [c for _, c in pc]
    m = [prism_x(prof, x0 + 0.2, x1 - 0.2, cols)]
    # the arcade on the back wall: one arch per module, dark openings
    for k in range(nmod):
        xc = x0 + (k + 0.5) * MOD
        gb = max(0.0, float(G(xc, zb - 0.5)))              # the paddock side is higher than the pelouse
        m.append(plate_z([(px, py + gb) for px, py in arch_poly(xc, 3.4, 3.3)], zb, DARK, -1))
    # glazed booths under the rear arm of the shell (upper gallery)
    m.append(B(x0 + 0.6, x1 - 0.6, Y_TERR, Y_TERR + 2.6, zb + 2.0, zb + 2.3, GLASS))
    # round stair towers at both ends
    for xe in (x0 - 2.2, x1 + 2.2):
        m.append(cyl(3.2, 3.2, 9.5 - FOUND, WHITE, seg=20).T(xe, FOUND, zc - 5.0))
    return merge(m)


def fillers():
    """The low white blocks of the OSM building between the grandstands and at the south end."""
    return merge([B(32.0, 56.6, FOUND, 4.0, 3.5, 7.5, WHITE),
                  B(-23.0, -0.2, FOUND, 4.0, -6.0, 8.0, WHITE),
                  B(-113.0, -88.0, FOUND, 3.5, -10.0, 12.5, WHITE)])


# ── Ground pieces laid on the real ground ───────────────────────────────────────────────────────────────────────
def _up(m):
    """Every face of a ground piece facing up; degenerate ones dropped."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    good = np.linalg.norm(n, axis=1) > 1e-6
    m.f = m.f[good]; n = n[good]
    flip = n[:, 1] < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def drape_grid(X, Z, col, dy, closed=False):
    """A grid of points (n rows × m columns, x/z) on the ground + dy; rows wrap round if closed.
    col: one colour, an (n, m, 3) array, or fn(x, z) -> (N, 3)."""
    n, m = X.shape
    Y = G(X, Z) + dy
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    if callable(col):
        C = col(X.reshape(-1), Z.reshape(-1))
    elif np.ndim(col) == 3:
        C = np.asarray(col, float).reshape(-1, 3)
    else:
        C = col
    idx = np.arange(n * m).reshape(n, m)
    rows = np.arange(n if closed else n - 1)
    i0, i1 = idx[rows], idx[(rows + 1) % n]
    q0, q1, q2, q3 = i0[:, :-1], i1[:, :-1], i1[:, 1:], i0[:, 1:]
    F = np.concatenate([np.stack([q0, q1, q2], -1).reshape(-1, 3), np.stack([q0, q2, q3], -1).reshape(-1, 3)])
    return _up(Mesh(V, F, C))


def drape_quad(Q, col, dy, cell):
    """A four-sided piece of ground (corners in order) as a regular grid of about cell metres."""
    Q = np.asarray(Q, float)
    n = max(1, int(math.ceil(max(np.linalg.norm(Q[1] - Q[0]), np.linalg.norm(Q[2] - Q[3])) / cell)))
    m = max(1, int(math.ceil(max(np.linalg.norm(Q[3] - Q[0]), np.linalg.norm(Q[2] - Q[1])) / cell)))
    s, t = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
    P = ((1 - s) * (1 - t))[..., None] * Q[0] + (s * (1 - t))[..., None] * Q[1] + (s * t)[..., None] * Q[2] + ((1 - s) * t)[..., None] * Q[3]
    return drape_grid(P[..., 0], P[..., 1], col, dy)


def drape_convex(P, col, dy, cell):
    """A convex piece of ground: rings from its edge to its centre, about cell metres apart."""
    P = np.asarray(P, float)
    pts = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / cell)))
        pts += [a + (b - a) * t for t in np.linspace(0, 1, k + 1)[:-1]]
    E = np.array(pts)
    c = P.mean(0)
    k = max(1, int(math.ceil(float(np.max(np.linalg.norm(E - c, axis=1))) / cell)))
    f = np.linspace(1, 0, k + 1)
    X = c[0] + (E[:, 0, None] - c[0]) * f[None, :]
    Z = c[1] + (E[:, 1, None] - c[1]) * f[None, :]
    return drape_grid(X, Z, col, dy, closed=True)


def ribbon(P, w, col, dy, step=6.0):
    """A strip w metres wide along a polyline P [(x, z), …] on the ground (roads, paths)."""
    P = np.asarray(P, float)
    pts = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        pts += [a + (b - a) * t for t in np.linspace(0, 1, k + 1)[1:]]
    Q = np.array(pts)
    if len(Q) < 2:
        return None
    t = np.gradient(Q, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1) * (w / 2)
    L, R = Q + nrm, Q - nrm
    return drape_grid(np.stack([L[:, 0], R[:, 0]], 1), np.stack([L[:, 1], R[:, 1]], 1), col, dy)


# ── The course ──────────────────────────────────────────────────────────────────────────────────────────────────
# Its own axes (u along the straights, to the north; v across, to the east), measured on the orthophoto
TC = (139.4, 215.7)
TA = math.radians(6.58)
HL = 235.5                     # half the distance between the centres of the two bends
KU = 1.0025                    # (the chute ends were read in OSM metres on the ellipsoid; to the model's metres)


def t2m(u, v):
    u = np.asarray(u, float); v = np.asarray(v, float)
    return TC[0] + u * math.cos(TA) - v * math.sin(TA), TC[1] + u * math.sin(TA) + v * math.cos(TA)


def m2t(x, z):
    dx = np.asarray(x, float) - TC[0]; dz = np.asarray(z, float) - TC[1]
    return dx * math.cos(TA) + dz * math.sin(TA), -dx * math.sin(TA) + dz * math.cos(TA)


def stadium_d(u, v, c=(0.0, 0.0), a=(1.0, 0.0), h=HL):
    """Distance from the spine of a stadium (the segment between the centres of its bends)."""
    du, dv = np.asarray(u, float) - c[0], np.asarray(v, float) - c[1]
    t = np.clip(du * a[0] + dv * a[1], -h, h)
    return np.hypot(du - t * a[0], dv - t * a[1])


def spine(c=(0.0, 0.0), a=(1.0, 0.0), n0=(0.0, -1.0), h=HL, step=8.0, dth=3.0):
    """Samples round a stadium: rows (cu, cv, nu, nv, part, p); the point at r is (cu, cv) + r (nu, nv).
    Part 0: the straight on the n0 side (p = position along a), 1: the bend at +h (p = angle from n0, degrees),
    2: the other straight (going back), 3: the bend at −h (p = angle from −n0)."""
    c, a, n0 = np.array(c, float), np.array(a, float), np.array(n0, float)
    ts = np.linspace(-h, h, max(2, int(round(2 * h / step)) + 1))
    k = int(round(180 / dth))
    rows = [(*(c + a * t), *n0, 0, t) for t in ts]
    for i in range(1, k):
        f = math.pi * i / k
        rows.append((*(c + a * h), *(n0 * math.cos(f) + a * math.sin(f)), 1, math.degrees(f)))
    rows += [(*(c + a * t), *(-n0), 2, t) for t in ts[::-1]]
    for i in range(1, k):
        f = math.pi * i / k
        rows.append((*(c - a * h), *(-n0 * math.cos(f) - a * math.sin(f)), 3, math.degrees(f)))
    return np.array(rows)


def lerp(a, b, t):
    t = np.clip(t, 0.0, 1.0)
    return a + (b - a) * t


def turf_out(S):
    """The outer edge of the turf round the oval: 160 m along the home straight, widening to 180 m before the
    finish and back to 157 m after it, 153 m round the bends and along the far side."""
    part, p = S[:, 4], S[:, 5]
    r = np.full(len(S), 153.0)
    home = part == 0
    w = np.where(p <= -70, 160.0, np.where(p < 184, 160 + 20 * (p + 70) / 254, np.where(p < 186, lerp(180, 157, (p - 184) / 2), 157)))
    r = np.where(home, w, r)
    r = np.where(part == 1, lerp(157, 153, p / 30), r)
    r = np.where(part == 3, lerp(153, 160, (p - 135) / 45), r)
    return r


def band(S, r0, r1, col, dy, maxw=8.0, closed=True):
    r0 = np.broadcast_to(np.asarray(r0, float), (len(S),)); r1 = np.broadcast_to(np.asarray(r1, float), (len(S),))
    k = max(1, int(math.ceil(float(np.max(r1 - r0)) / maxw)))
    f = np.linspace(0, 1, k + 1)
    R = r0[:, None] + (r1 - r0)[:, None] * f[None, :]
    X, Z = t2m(S[:, 0, None] + R * S[:, 2, None], S[:, 1, None] + R * S[:, 3, None])
    if isinstance(col, tuple) and col == TURF:
        # mowing stripes: every other sample a little lighter
        s = np.where((np.arange(len(S)) // 2) % 2 == 0, 1.05, 0.95)[:, None, None]
        col = np.clip(np.asarray(TURF)[None, None, :] * s * np.ones((1, k + 1, 1)), 0, 1)
    return drape_grid(X, Z, col, dy, closed)


# the chutes: inner and outer edge (u, v) along them, from the bend onwards
NORTH_IN = [(235.5, -121.5), (311.0, -132.5), (588.0, -139.0), (1124.0, -138.0)]
NORTH_OUT = [(235.5, -157.0), (291.0, -159.0), (588.0, -165.0), (620.0, -161.0), (1124.0, -154.0)]
SOUTH_IN = [(-235.5, 121.5), (-755.0, 128.0)]
SOUTH_OUT = [(-235.5, 153.0), (-305.0, 151.0), (-755.0, 154.0)]


def _edge(knots, us):
    k = np.array(knots, float)
    order = np.argsort(k[:, 0])
    return np.interp(us, k[order, 0] * KU, k[order, 1])


def chute(inner, outer, step=8.0):
    u0, u1 = inner[0][0] * KU, inner[-1][0] * KU
    us = np.linspace(u0, u1, int(abs(u1 - u0) / step) + 1)
    vi, vo = _edge(inner, us), _edge(outer, us)
    k = 5
    f = np.linspace(0, 1, k + 1)
    V = vi[:, None] + (vo - vi)[:, None] * f[None, :]
    X, Z = t2m(us[:, None] * np.ones((1, k + 1)), V)
    s = np.where((np.arange(len(us)) // 2) % 2 == 0, 1.05, 0.95)[:, None, None]
    col = np.clip(np.asarray(TURF)[None, None, :] * s * np.ones((1, k + 1, 1)), 0, 1)
    return drape_grid(X, Z, col, 0.07)


OVAL_C, OVAL_A, OVAL_H = (216.0, 5.0), (0.0, 1.0), 5.0     # the training oval at the north end of the infield
OVAL_R = (39.5, 46.0)


def _ray_line(C, n, A, B):
    """Distance along the ray C + r n (rows) to the line through A and B (inf if parallel or behind)."""
    d = np.asarray(B, float) - np.asarray(A, float)
    den = n[:, 0] * d[1] - n[:, 1] * d[0]
    r = ((A[0] - C[:, 0]) * d[1] - (A[1] - C[:, 1]) * d[0]) / np.where(np.abs(den) < 1e-9, np.nan, den)
    return np.where(np.isfinite(r) & (r > 0), r, np.inf)


def turf_out_trimmed(S):
    """turf_out, but the bends stop at the inner edge of the chute where a chute leaves them (no overlap)."""
    r = turf_out(S)
    part, p = S[:, 4], S[:, 5]
    for which, A, B, pmax in ((1, NORTH_IN[0], NORTH_IN[1], 40), (3, SOUTH_IN[0], SOUTH_IN[1], 45)):
        k = (part == which) & (p <= pmax)
        A = (A[0] * KU, A[1]); B = (B[0] * KU, B[1])
        rc = _ray_line(S[k, :2], S[k, 2:4], A, B)
        r[k] = np.maximum(121.5, np.minimum(r[k], rc))
    return r


def course():
    S = spine()
    Si = spine(step=4.0, dth=3.0)
    So = spine(OVAL_C, OVAL_A, (1.0, 0.0), OVAL_H, step=5.0, dth=6.0)
    infield = band(Si, 0.0, 77.0, lambda x, z: ORTHO.colour(x, z, blur=3), 0.03, maxw=4.0)
    rings = [band(S, 77.0, 89.5, SAND2, 0.06), band(S, 89.5, 96.5, DRY, 0.06), band(S, 96.5, 121.5, SAND, 0.06),
             band(S, 121.5, turf_out_trimmed(S), TURF, 0.06, maxw=7.0), band(So, OVAL_R[0], OVAL_R[1], SAND2, 0.15, maxw=7.0)]
    return merge([infield] + rings + [chute(NORTH_IN, NORTH_OUT), chute(SOUTH_IN, SOUTH_OUT)])


# ── The rails ───────────────────────────────────────────────────────────────────────────────────────────────────
def rail(P, closed, h=1.0, post=2):
    """A white rail along P [(x, z), …]: the rail (a band 0.15 m high with a narrow top) and a post every
    `post` points (two crossed boards)."""
    P = np.asarray(P, float)
    if closed:
        P = np.vstack([P, P[:1]])
    Y = G(P[:, 0], P[:, 1])
    v, f = [], []
    for k in range(len(P) - 1):
        (x0, z0), (x1, z1), y0, y1 = P[k], P[k + 1], Y[k], Y[k + 1]
        L = math.hypot(x1 - x0, z1 - z0)
        if L < 1e-6:
            continue
        nx, nz = -(z1 - z0) / L * 0.06, (x1 - x0) / L * 0.06
        o = len(v)
        v += [(x0, y0 + h - 0.15, z0), (x1, y1 + h - 0.15, z1), (x1, y1 + h, z1), (x0, y0 + h, z0),
              (x0 - nx, y0 + h, z0 - nz), (x1 - nx, y1 + h, z1 - nz), (x1 + nx, y1 + h, z1 + nz), (x0 + nx, y0 + h, z0 + nz)]
        f += [(o, o + 1, o + 2), (o, o + 2, o + 3), (o + 4, o + 6, o + 5), (o + 4, o + 7, o + 6)]
    for k in range(0, len(P) - (1 if closed else 0), post):
        (x, z), y = P[k], Y[k]
        for ax, az in ((0.06, 0.0), (0.0, 0.06)):
            o = len(v)
            v += [(x - ax, y - 0.4, z - az), (x + ax, y - 0.4, z + az), (x + ax, y + h, z + az), (x - ax, y + h, z - az)]
            f += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    return Mesh(np.array(v), np.array(f), RAIL)


def rails():
    S = spine(step=7.0, dth=3.0)

    def at(r, rows=slice(None)):
        Q = S[rows]
        rr = np.broadcast_to(np.asarray(r, float), (len(Q),)) if np.ndim(r) == 0 else r[rows]
        return np.stack(t2m(Q[:, 0] + rr * Q[:, 2], Q[:, 1] + rr * Q[:, 3]), 1)

    out = [rail(at(121.3), True), rail(at(93.0), True)]
    # the outer rail: home straight → north chute (outside) → its end → north chute (inside) → north bend → far
    # side → south chute (outside) → its end → south chute (inside) → south bend → back to the home straight
    ro = turf_out(S) + 0.3
    part, p = S[:, 4], S[:, 5]
    home = at(ro, part == 0)
    us_n = np.arange(186.0, 1124.0, 7.0) * KU
    n_out = np.stack(t2m(us_n, _edge(NORTH_OUT, us_n) - 0.3), 1)
    us_ni = np.arange(1124.0, 311.0, -7.0) * KU
    n_in = np.stack(t2m(us_ni, _edge(NORTH_IN, us_ni) + 0.3), 1)
    bend_n = at(ro, (part == 1) & (p >= 30))
    far = at(ro, part == 2)
    us_s = np.arange(-235.5, -755.0, -7.0) * KU
    s_out = np.stack(t2m(us_s, _edge(SOUTH_OUT, us_s) + 0.3), 1)
    us_si = np.arange(-755.0, -323.0, 7.0) * KU
    s_in = np.stack(t2m(us_si, _edge(SOUTH_IN, us_si) - 0.3), 1)
    bend_s = at(ro, (part == 3) & (p >= 35))
    home = home[np.where(S[part == 0][:, 5] <= 186)[0]]
    out.append(rail(np.vstack([home, n_out, n_in, bend_n, far, s_out, s_in, bend_s]), True))
    return merge(out)


# ── The racecourse from OpenStreetMap: the fence, the buildings, the roads ──────────────────────────────────────
OSM = json.loads((HERE / f"{QID}_osm.json").read_text(encoding="utf-8"))


def xz_list(ll):
    a = np.asarray(ll, float)
    x, z = ll_to_xz(a[:, 0], a[:, 1])
    return np.stack([x, z], 1)


FENCE = xz_list(OSM["fence"]["ll"])


def in_poly(x, z, P):
    x = np.asarray(x, float); z = np.asarray(z, float)
    inside = np.zeros(np.broadcast(x, z).shape, bool)
    P = np.asarray(P, float)
    for i in range(len(P)):
        (x1, z1), (x2, z2) = P[i], P[i - 1]
        if z1 == z2:
            continue
        m = ((z1 > z) != (z2 > z)) & (x < (x2 - x1) * (z - z1) / (z2 - z1) + x1)
        inside ^= m
    return inside


def on_course(x, z, margin=0.0):
    """On the turf, the sand tracks or the chutes (not the infield)."""
    u, v = m2t(x, z)
    d = stadium_d(u, v)
    ring = (d > 74.0 - margin) & (d < np.where((np.abs(u) <= HL) & (v < 0), 182.0, 156.0) + margin)
    north = (u > HL - 5) & (u < 1124 * KU + 4 + margin) & (v > -168 - margin) & (v < -118 + margin)
    south = (u < -HL + 5) & (u > -755 * KU - 4 - margin) & (v > 118 - margin) & (v < 157 + margin)
    return ring | north | south


def core_mask(x, z):
    """What this model covers: the course and its chutes, the paddock, the stables (inside the fence)."""
    u, v = m2t(x, z)
    d = stadium_d(u, v)
    track = (d < 172.0) | ((np.abs(u) <= HL + 30) & (v < 0) & (v > -195))
    north = (u > HL - 10) & (u < 1124 * KU + 14) & (v > -180) & (v < -105)
    south = (u < -HL + 10) & (u > -755 * KU - 14) & (v > 105) & (v < 170)
    west = (x > -625) & (x < 580) & (z > -345) & (z < 75)
    return (track | north | south | west) & in_poly(x, z, FENCE)


def _trace(mask):
    """Outer boundary of the largest blob of a boolean grid (Moore neighbour tracing) -> [(i, j), …]."""
    pad = np.pad(mask, 1)
    js, is_ = np.nonzero(pad)
    start = (int(is_[0]), int(js[0]))
    nb = [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)]
    b, prev, out = start, (start[0] - 1, start[1]), [start]
    for _ in range(4 * pad.size):
        k = nb.index((prev[0] - b[0], prev[1] - b[1]))
        for t in range(1, 9):
            kk = (k + t) % 8
            q = (b[0] + nb[kk][0], b[1] + nb[kk][1])
            if pad[q[1], q[0]]:
                pk = (kk - 1) % 8
                prev, b = (b[0] + nb[pk][0], b[1] + nb[pk][1]), q
                break
        if b == start:
            break
        out.append(b)
    return [(i - 1, j - 1) for i, j in out]


def _rdp(P, eps):
    P = np.asarray(P, float)
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    d = (np.abs(ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])) / L) if L > 1e-9 else np.linalg.norm(P - a, axis=1)
    k = int(np.argmax(d))
    if d[k] <= eps:
        return np.array([a, b])
    return np.vstack([_rdp(P[:k + 1], eps)[:-1], _rdp(P[k:], eps)])


def footprint(cell=3.0):
    xs = np.arange(-720.0, 1330.0, cell); zs = np.arange(-420.0, 480.0, cell)
    X, Z = np.meshgrid(xs, zs)
    m = core_mask(X, Z)
    for _ in range(3):                                         # close small gaps (dilate, then erode)
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    for _ in range(3):
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    ring = _trace(m)
    P = np.array([(xs[i], zs[j]) for i, j in ring])
    k = len(P) // 2
    P = np.vstack([_rdp(P[:k + 1], 4.0)[:-1], _rdp(np.vstack([P[k:], P[:1]]), 4.0)[:-1]])
    return P


FP = footprint()


def osm_buildings():
    out = []
    for b in OSM["buildings"]:
        if b["id"] == "way/24542681":                     # the grandstands themselves
            continue
        o = xz_list(b["outer"])
        c = o.mean(0)
        if not (core_mask(c[0], c[1]) and in_poly(c[0], c[1], FP)):
            continue
        out.append({"id": b["id"], "tags": b["tags"], "outer": o, "holes": [xz_list(h) for h in b["holes"]]})
    return out


BUILDINGS = osm_buildings()


def roof_colour(outer, holes):
    lo, hi = outer.min(0), outer.max(0)
    X, Z = np.meshgrid(np.arange(lo[0], hi[0], 1.0), np.arange(lo[1], hi[1], 1.0))
    X, Z = X.ravel(), Z.ravel()
    k = in_poly(X, Z, outer)
    for h in holes:
        k &= ~in_poly(X, Z, h)
    if k.sum() < 4:
        return (0.62, 0.38, 0.28)
    c = np.median(ORTHO.colour(X[k], Z[k], blur=0), axis=0)
    c = c.mean() + (c - c.mean()) * 1.9                            # the orthophoto greys the tiles
    return tuple(np.clip(c * 1.04, 0, 1))


def _strip(A, B, yA, yB, col):
    """Faces between two rings with the same number of points, facing up (a roof slope)."""
    n = len(A)
    v = [(a[0], yA, a[1]) for a in A] + [(b[0], yB, b[1]) for b in B]
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i)]
    return _up(Mesh(np.array(v), np.array(f), col))


def building(outer, holes, wall_h, roof_c, wall_c=WALL, flat=False):
    outer = [tuple(p) for p in outer]
    gs = G(np.array([p[0] for p in outer]), np.array([p[1] for p in outer]))
    c = np.mean(outer, axis=0)
    y0 = float(gs.min()) - 1.0
    ye = max(float(G(c[0], c[1])) + wall_h, float(gs.max()) + 0.7 * wall_h)
    ms = [walls(outer, y0, ye, wall_c)] + [walls([tuple(p) for p in h], y0, ye, wall_c, hole=True) for h in holes]
    A = abs(ring_area(outer)) - sum(abs(ring_area(h)) for h in holes)
    P = sum(float(np.sum(np.linalg.norm(np.roll(np.asarray(r), -1, 0) - np.asarray(r), axis=1))) for r in [outer] + list(holes))
    d = min(6.0, max(0.8, 0.85 * A / P))
    Oc = offset(outer, 0.0)                                       # counter-clockwise copies
    Hc = [offset([tuple(p) for p in h], 0.0) for h in holes]
    if flat:                                                      # the far-away version: a block up to half the roof
        return merge(ms + [cap(Oc, ye + 0.3 * d, roof_c, holes=Hc)]) if not holes else merge(
            [walls(outer, y0, ye + 0.3 * d, wall_c)] + [walls([tuple(p) for p in h], y0, ye + 0.3 * d, wall_c, hole=True) for h in holes]
            + [_roof_ring(Oc, Hc, ye + 0.3 * d, roof_c)])
    for _ in range(3):
        O2 = offset(Oc, -d)
        H2 = [offset(h, d) for h in Hc]
        ok = ring_area(O2) > 0.12 * ring_area(Oc) and all(ring_area(h) > 0 for h in H2)
        if ok:
            try:
                top = cap(O2, ye + 0.55 * d, roof_c, holes=H2)
                # with several courtyards close together the ear clipping can bridge across one: drop what falls
                # in a courtyard or outside the roof
                T3 = top.v[top.f]
                bad = np.zeros(len(T3), bool)
                for q in (T3.mean(1), (T3[:, 0] + T3[:, 1]) / 2, (T3[:, 1] + T3[:, 2]) / 2, (T3[:, 2] + T3[:, 0]) / 2):
                    bad |= ~in_poly(q[:, 0], q[:, 2], offset(O2, 0.05))
                    for h in H2:
                        bad |= in_poly(q[:, 0], q[:, 2], offset(h, -0.05))
                top.f = top.f[~bad]
            except Exception:                                     # noqa: BLE001
                ok = False
        if ok:
            ms += [_strip(Oc, O2, ye, ye + 0.55 * d, roof_c), top] + [_strip(h, h2, ye, ye + 0.55 * d, roof_c) for h, h2 in zip(Hc, H2)]
            return merge(ms)
        d *= 0.5
    ms.append(cap(Oc, ye, roof_c, holes=Hc))
    return merge(ms)


def _roof_ring(Oc, Hc, y, col):
    top = cap(Oc, y, col, holes=Hc)
    T3 = top.v[top.f]
    bad = np.zeros(len(T3), bool)
    for q in (T3.mean(1), (T3[:, 0] + T3[:, 1]) / 2, (T3[:, 1] + T3[:, 2]) / 2, (T3[:, 2] + T3[:, 0]) / 2):
        for h in Hc:
            bad |= in_poly(q[:, 0], q[:, 2], offset(h, -0.05))
    top.f = top.f[~bad]
    return top


def buildings(flat=False):
    ms = []
    for b in BUILDINGS:
        t = b["tags"]
        area = abs(ring_area(b["outer"]))
        if "building:levels" in t:
            h = 3.3 * float(t["building:levels"]) + 0.2
        elif area < 170 and b["outer"].mean(0)[0] > 200:            # the corner pavilions of the north-west stables
            h = 6.6
        else:
            h = 3.8 if b["id"] != "way/24698555" else 4.2
        ms.append(building(b["outer"], b["holes"], h, roof_colour(b["outer"], b["holes"]), flat=flat))
    return merge(ms)


def _hull(P):
    P = sorted(map(tuple, np.round(P, 3)))
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(P), half(P[::-1])
    return lo[:-1] + up[:-1]


def ground():
    """The paddock and the pelouse (orthophoto colours), the yards round the stables, the roads and paths."""
    ms = []
    zt = lambda x: TC[1] + (-160.5 + (x - TC[0]) * math.sin(TA)) / math.cos(TA)
    paddock = [(-178.0, -142.0), (152.0, -142.0), (152.0, float(zt(152.0))), (-178.0, float(zt(-178.0)))]
    ms.append(drape_quad(paddock, lambda x, z: ORTHO.colour(x, z, blur=2), 0.03, 4.0))
    for side in (lambda c: c[0] > 200, lambda c: c[0] < -300):
        pts = np.vstack([b["outer"] for b in BUILDINGS if side(b["outer"].mean(0))])
        if len(pts) >= 3:
            ms.append(drape_convex(offset(_hull(pts), 14.0), YARD, 0.035, 12.0))
    for w in OSM["ways"]:
        t = w["tags"]
        if t.get("bridge"):
            continue
        P = xz_list(w["ll"])
        keep = core_mask(P[:, 0], P[:, 1]) & ~on_course(P[:, 0], P[:, 1], 4.0) & in_poly(P[:, 0], P[:, 1], FP)
        u, v = m2t(P[:, 0], P[:, 1])
        keep &= stadium_d(u, v) > 74.0                              # the infield paths are on the orthophoto colours
        hw = t.get("highway")
        width = {"service": 4.5, "track": 4.0, "pedestrian": 4.0}.get(hw, 2.2)
        if t.get("service") == "parking_aisle":
            width = 3.2
        col = {"asphalt": ASPHALT, "paving_stones": PAVING}.get(t.get("surface"), EARTH_ROAD)
        run = []
        for p, k in zip(P, keep):
            if k:
                run.append(p)
            elif run:
                if len(run) >= 2:
                    ms.append(ribbon(run, width, col, 0.10))
                run = []
        if len(run) >= 2:
            ms.append(ribbon(run, width, col, 0.10))
    return merge(ms)


# ── The holm oaks (found on the orthophoto) ─────────────────────────────────────────────────────────────────────
def _boxmean(a, r):
    c = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge").cumsum(0).cumsum(1)
    s = c[2 * r + 1:, 2 * r + 1:] - c[:-2 * r - 1, 2 * r + 1:] - c[2 * r + 1:, :-2 * r - 1] + c[:-2 * r - 1, :-2 * r - 1]
    return s / (2 * r + 1) ** 2


def oak_spots():
    """Crowns on the orthophoto: dark, green to grey-green and rough (lawns and the turf are smooth); one tree per
    local maximum at least 4 m from the next, its crown radius from how much crown there is round it."""
    img, px = ORTHO.img, ORTHO.px
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lum = img.mean(2)
    sd = np.sqrt(np.maximum(_boxmean(lum ** 2, 3) - _boxmean(lum, 3) ** 2, 0))
    crown = (lum < 0.34) & (g >= b) & (g + 0.02 >= r * 0.95) & (sd > 0.03) & ~(((2 * g - r - b) > 0.18) & (sd < 0.05))
    sm = _boxmean(crown.astype(float), 2)
    mx = np.asarray(Image.fromarray((sm * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9)), float) / 255
    jj, ii = np.nonzero((np.abs(sm - mx) < 1e-6) & (sm > 0.45))
    order = np.argsort(-sm[jj, ii])
    cell = 4.0 / px
    taken, keep = {}, []
    for k in order:
        j, i = jj[k], ii[k]
        cj, ci = int(j // cell), int(i // cell)
        if any((pj - j) ** 2 + (pi - i) ** 2 < cell ** 2 for dj in (-1, 0, 1) for di in (-1, 0, 1)
               for pj, pi in taken.get((cj + dj, ci + di), ())):
            continue
        keep.append((i, j)); taken.setdefault((cj, ci), []).append((j, i))
    keep = np.array(keep, float)
    cr = _boxmean(crown.astype(float), int(4 / px))
    rad = np.clip(np.sqrt(cr[keep[:, 1].astype(int), keep[:, 0].astype(int)] * (8.6 ** 2) / np.pi), 1.5, 6.0)
    x, z = ORTHO.xz_of(keep[:, 0], keep[:, 1])
    ok = core_mask(x, z) & in_poly(x, z, FP) & ~on_course(x, z, 2.0)
    ok &= ~((x > -122) & (x < 127) & (z > -24) & (z < 40))           # the grandstands and the pelouse
    for bd in BUILDINGS:
        ok &= ~in_poly(x, z, offset([tuple(p) for p in bd["outer"]], 1.5))
    return x[ok], z[ok], rad[ok]


def oaks():
    x, z, rad = oak_spots()
    rng = np.random.default_rng(1620086)
    y0 = G(x, z)
    v, f, c = [], [], []
    for k in range(len(x)):
        r = float(rad[k]) * rng.uniform(0.9, 1.1)
        X, Z, Y = float(x[k]), float(z[k]), float(y0[k])
        yb = Y + 1.2 + 0.15 * r
        yt = Y + 2.0 + 1.25 * r
        ym = yb + 0.42 * (yt - yb)
        col = np.asarray(OAK) * rng.uniform(0.85, 1.12)
        o = len(v)
        a0 = rng.uniform(0, 2 * math.pi)
        v += [(X, yb, Z), (X, yt, Z)]
        c += [col * 0.55, col * 1.18]
        for i in range(5):
            a = a0 + 2 * math.pi * i / 5
            rr = r * rng.uniform(0.85, 1.1)
            v.append((X + rr * math.cos(a), ym + rng.uniform(-0.3, 0.3), Z + rr * math.sin(a)))
            c.append(col * rng.uniform(0.9, 1.05))
        for i in range(5):
            j = (i + 1) % 5
            f += [(o, o + 2 + i, o + 2 + j), (o + 1, o + 2 + j, o + 2 + i)]
        w = 0.14 + 0.03 * r
        for ax, az in ((w, 0.0), (0.0, w)):
            p = len(v)
            v += [(X - ax, Y - 0.4, Z - az), (X + ax, Y - 0.4, Z + az), (X + ax, yb + 0.4, Z + az), (X - ax, yb + 0.4, Z - az)]
            c += [BARK] * 4
            f += [(p, p + 1, p + 2), (p, p + 2, p + 3)]
    return Mesh(np.array(v), np.array(f), np.clip(np.array(c), 0, 1)), len(x)


# ── The far-away version (models/Q1620086/lod.glb) ─────────────────────────────────────────────────────────────
# The automatic one (tools/build_release.py) drops what is small next to the whole 2 km model — the stands, every
# building — and then merges vertices until the thin bands of the course are gone; this one keeps what reads from
# afar, in at most 8,000 triangles: the course and its chutes in wide bands, the paddock and the yards, the buildings,
# the stands as blocks and the holm oaks gathered into large crowns. Ground half a metre up (coarser than the terrain).
def chute_lod(inner, outer, col, step=25.0):
    u0, u1 = inner[0][0] * KU, inner[-1][0] * KU
    us = np.linspace(u0, u1, int(abs(u1 - u0) / step) + 1)
    X, Z = t2m(np.stack([us, us], 1), np.stack([_edge(inner, us), _edge(outer, us)], 1))
    return drape_grid(X, Z, col, 0.5)


def stands_lod():
    ms = []
    for _, x0, n, zr, zf in STANDS:
        x1 = x0 + n * MOD
        zc = zf - CANT
        ms.append(prism_x([(zr + 2.5, FOUND), (zf + 4.5, FOUND), (zf + 4.5, 1.2), (zc, Y_TERR), (zc - 0.3, Y_TERR + 1.0),
                           (zr + 2.5, Y_TERR + 1.0)], x0, x1, [WHITE, WHITE, STEP, WHITE, WHITE, WHITE]))
        ms.append(prism_x([(zr, Y_REAR), (zc, Y_COL), (zf, Y_FRONT), (zf, Y_FRONT + 0.4), (zc, Y_COL + 0.9), (zr, Y_REAR + 0.4)],
                          x0, x1, [SHELL_UNDER, SHELL_UNDER, WHITE, SHELL_TOP, SHELL_TOP, WHITE]))
    return merge(ms + [fillers()])


def oak_clumps(cell=40.0):
    x, z, rad = oak_spots()
    key = np.floor(np.stack([x, z], 1) / cell).astype(int)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    v, f, c = [], [], []
    for k in range(inv.max() + 1):
        sel = inv == k
        if sel.sum() < 3:
            continue
        X, Z = float(x[sel].mean()), float(z[sel].mean())
        r = min(cell * 0.6, float(np.sqrt(np.sum(rad[sel] ** 2))) * 0.8)
        Y = float(G(X, Z))
        o = len(v)
        v += [(X, Y + 1.5, Z), (X, Y + 2.0 + min(8.0, 0.5 * r), Z)]
        c += [np.asarray(OAK) * 0.6, np.asarray(OAK) * 1.15]
        for i in range(4):
            a = math.pi / 4 + math.pi / 2 * i
            v.append((X + r * math.cos(a), Y + 4.0, Z + r * math.sin(a))); c.append(np.asarray(OAK))
        for i in range(4):
            j = (i + 1) % 4
            f += [(o, o + 2 + i, o + 2 + j), (o + 1, o + 2 + j, o + 2 + i)]
    return Mesh(np.array(v), np.array(f), np.clip(np.array(c), 0, 1))


def lod():
    S = spine(step=14.0, dth=6.0)
    So = spine(OVAL_C, OVAL_A, (1.0, 0.0), OVAL_H, step=10.0, dth=15.0)
    far = lambda x, z: ORTHO.colour(x, z, blur=8)
    course_ = merge([band(S, 0.0, 77.0, far, 0.5, maxw=40.0), band(S, 77.0, 89.5, SAND2, 0.5, maxw=20.0),
                     band(S, 89.5, 96.5, DRY, 0.5, maxw=20.0), band(S, 96.5, 121.5, SAND, 0.5, maxw=30.0),
                     band(S, 121.5, turf_out_trimmed(S), TURF, 0.5, maxw=20.0), band(So, OVAL_R[0], OVAL_R[1], SAND2, 0.6, maxw=10.0),
                     chute_lod(NORTH_IN, NORTH_OUT, TURF), chute_lod(SOUTH_IN, SOUTH_OUT, TURF)])
    zt = lambda x: TC[1] + (-160.5 + (x - TC[0]) * math.sin(TA)) / math.cos(TA)
    grounds = [drape_quad([(-178.0, -142.0), (152.0, -142.0), (152.0, float(zt(152.0))), (-178.0, float(zt(-178.0)))], far, 0.45, 15.0)]
    for side in (lambda c: c[0] > 200, lambda c: c[0] < -300):
        pts = np.vstack([b["outer"] for b in BUILDINGS if side(b["outer"].mean(0))])
        grounds.append(drape_convex(offset(_hull(pts), 14.0), YARD, 0.45, 45.0))
    return [("course", course_), ("ground", merge(grounds)), ("buildings", buildings(flat=True)), ("stands", stands_lod()), ("trees", oak_clumps(48.0))]


def main():
    out = ROOT / "models" / QID
    out.mkdir(parents=True, exist_ok=True)
    shells = merge([shell(x0, n, zr, zf) for _, x0, n, zr, zf in STANDS])
    stands = merge([grandstand(x0, n, zr, zf) for _, x0, n, zr, zf in STANDS] + [fillers()])
    bld = buildings()
    rl = rails()
    gr = merge([course(), ground()])
    trees, ntrees = oaks()
    parts = [("shells", shells), ("grandstands", stands), ("buildings", bld), ("rails", rl), ("ground", gr), ("trees", trees)]
    tris, size = write_glb(out / "model.glb", parts, roughness=0.9)
    for name, m in parts:
        print(f"  {name}: {len(m.f):,} triangles")
    allv = np.vstack([m.v for _, m in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, {len(BUILDINGS)} buildings, {ntrees} holm oaks, "
          f"extent x {lo[0]:.1f}..{hi[0]:.1f}, y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}")
    lparts = lod()
    ltris, lsize = write_glb(out / "lod.glb", lparts, roughness=0.9)
    print(f"lod.glb: {ltris:,} triangles, {lsize / 2**10:.0f} KB (" + ", ".join(f"{n} {len(m.f):,}" for n, m in lparts) + ")")
    if "--footprint" in sys.argv:
        print(json.dumps([[round(float(x), 1), round(float(z), 1)] for x, z in FP]))


if __name__ == "__main__":
    main()
