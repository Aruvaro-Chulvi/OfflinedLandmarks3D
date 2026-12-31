"""
Presa del Pontón de la Oliva (Q5678588), Patones (Madrid) / Uceda (Guadalajara) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the first dam of the Canal de Isabel II, on the Lozoya, project of the engineers Juan Rafo and Juan de
Ribera; first stone 11 August 1851, works finished 1856, inaugurated 24 June 1858; public domain. Abandoned a few
years later because the water leaked away through the limestone of the gorge (replaced by El Villar, 1882).

Measurements (see meta.json for the sources):
- OpenStreetMap way 312065377 (waterway=dam, building=yes): the outline seen from above. Its downstream side runs
  straight at 67° (its long sides 66.4°–68°), so the downstream face looks 157° (SSE, down the Lozoya); upstream
  edge at z = −16.1, downstream toe at z = +16.0, from x = −43.5 (west, Patones side) to +48.4 (east). The tower
  of the old intake (way 1533207225, man_made=tower) stands on the upstream side at the west end; the Lozoya
  runs through the west abutment in a culvert (way 1533207209) whose mouth is at the upstream foot by the tower.
- Wikipedia (es): gravity dam of large ashlar blocks with lime mortar, 27 m high, trapezoidal section 39 m wide
  at the base and 6.72 m at the crest, crest 72.44 m long between the rock walls; the upstream face is stepped
  from the base upwards («la cara interna… aparece escalonada»).
- Photos (Commons): from the dry bed upstream («Pontón de la Oliva, Madrid, España, 2021 15.jpg») and from the west
  end («Pontón de la Oliva (4133880482).jpg»): an upright upper wall of ashlar about a third of the height, then a
  long slope of dark rubble masonry, a berm and three big steps at the foot; the octagonal tower against the cliff
  with a vaulted tunnel mouth at its foot. From downstream («Presa del Pontón de la Oliva - panoramio (1)/(2)/(3)
  .jpg», «El Pontón de la Oliva aliviando.jpg»): a plain, almost upright face of light limestone ashlar with
  darker horizontal bands, a round turret at the east end, and a coping on the crest.
- PNOA orthophoto: the crest (a light band about 6.7 m wide on the downstream side of the outline), the shadow of
  the upper upstream wall and the stepped slope (about 21 m wide seen from above).
- IGN MDT05 (terrain.json and a 2.5 m sampling): the river bed below the dam at 702 m (y = 0), the silted bed of
  the old reservoir at 705–706 m, the limestone walls of the gorge rising above the crest at x < −50 and x > +45.
  The MDT05 does not carry the dam (it is cut out and filled to ~714 m), so the crest is taken 27 m above the bed
  downstream: 729 m (±2 m).
NOTE: the brief described the steps on the downstream face; the photos, the orthophoto and Wikipedia put them on
the upstream face, which is how it is modelled.

The rock of the gorge (a «rock skirt», MODEL_SPEC §3.1) is drawn around the dam following the MDT05, with the
dam's own hump taken out (upstream and downstream of the dam the ground is taken from the terrain 22–24 m away).

Axes (docs/MODEL_SPEC.md): +Y up, the downstream face faces +Z (157°), the dam runs along X (+X to the
east-north-east, the left bank, Guadalajara), origin on the dam wall at 40.88341, −3.44195 (OSM way 312065377);
y = 0 is the river bed below the dam (702 m above sea level).

    python model_sources/Q5678588_presa_del_ponton_de_la_oliva.py   -> models/Q5678588/model.glb
"""
from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import damkit as K  # noqa: E402
from meshkit import Mesh, merge, box, cyl, lathe, triangulate, crumple, noise3, fbm, write_glb  # noqa: E402

OUT = ROOT / "models" / "Q5678588"
rng = np.random.default_rng(1851)

HEADING = 157.0
E0 = 702.0                    # the river bed below the dam (m a.s.l.) = y 0
YC = 27.0                     # the crest (729 m)
YF = -4.0                     # foundation
X0, X1 = -52.0, 52.0          # the ends, inside the rock of the gorge
ZD_TOP = 14.6                 # downstream edge of the crest
BATTER = 0.05                 # downstream face, 1:20
ZU_TOP = ZD_TOP - 6.72        # upstream edge of the 6.72 m crest
# the cross-section (z, y), from the downstream foot over the crest to the upstream foot
PROFILE = [(ZD_TOP + BATTER * (YC - YF), YF), (ZD_TOP, YC),                     # downstream face
           (ZU_TOP, YC),                                                         # crest
           ] + [q for i in range(7) for q in ((ZU_TOP - 0.32 * i, YC - 9.0 * (i + 1) / 7),
                                              (ZU_TOP - 0.32 * (i + 1), YC - 9.0 * (i + 1) / 7))] + [   # upper wall, in narrow steps
           (-9.5, 7.5),                                                          # slope of rubble masonry
           (-11.5, 7.5),                                                         # berm
           (-11.5, 6.2), (-13.0, 6.2), (-13.0, 4.9), (-14.5, 4.9), (-14.5, 3.6), (-16.1, 3.6),   # three steps
           (-16.1, YF)]
KIND = ["down", "crest"] + ["wall", "ledge"] * 7 + ["slope", "berm", "step", "tread", "step", "tread", "step", "tread", "found"]

TOWER = (-44.4, -6.0)         # the intake tower (OSM way 1533207225)
TUNNEL = (-37.5, -11.3)       # mouth of the culvert of the Lozoya (OSM way 1533207209)
TURRET = (44.0, 15.2)         # the round turret at the east end, downstream

ASHLAR = np.array((0.86, 0.82, 0.735))    # light limestone ashlar
UPW = np.array((0.50, 0.485, 0.45))       # upstream upper wall, weathered
RUBBLE = np.array((0.47, 0.46, 0.43))    # rubble masonry of the upstream slope
STEP = np.array((0.70, 0.68, 0.63))      # the big steps and the berm
CREST = np.array((0.74, 0.71, 0.64))
ROCK = np.array((0.74, 0.70, 0.61))      # limestone of the gorge
SOIL = np.array((0.60, 0.55, 0.43))
SCRUB = np.array((0.28, 0.32, 0.20))
LEAF = (0.24, 0.31, 0.16)
DARK = (0.10, 0.10, 0.09)


# ── Terrain (terrain.json, IGN MDT05) ────────────────────────────────────────
def load_terrain():
    t = json.loads((OUT / "terrain.json").read_text("utf-8"))
    n = t["n"]
    q = np.frombuffer(base64.b64decode(t["h"]), "<i2").reshape(n, n).astype(np.float64)
    h = np.where(q == -32768, np.nan, t["off"] + q / 10)
    th = math.pi - math.radians(HEADING)
    cs, sn = math.cos(th), math.sin(th)

    def T(x, z):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        east = x * cs + z * sn
        north = -(-x * sn + z * cs)
        fi = (east - t["x0"]) / t["c"]
        fj = (t["y0"] - north) / t["c"]
        i0 = np.clip(np.floor(fi).astype(int), 0, n - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, n - 2)
        a = np.clip(fi - i0, 0, 1)
        b = np.clip(fj - j0, 0, 1)
        return (h[j0, i0] * (1 - a) * (1 - b) + h[j0, i0 + 1] * a * (1 - b)
                + h[j0 + 1, i0] * (1 - a) * b + h[j0 + 1, i0 + 1] * a * b)
    return T


T = load_terrain()
ZD_REAL, ZU_REAL = 24.0, -22.0           # beyond the fill of the dam in the MDT


def ground(x, z):
    """The ground of the gorge without the dam, in model y (the abutments keep the MDT as it is)."""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    dn = T(x, np.maximum(z, ZD_REAL))
    up = T(x, np.minimum(z, ZU_REAL))
    w = np.clip((z - ZU_REAL) / (ZD_REAL - ZU_REAL), 0, 1)
    gap = dn * w + up * (1 - w)
    side = np.clip((np.abs(x) - 40.0) / 8.0, 0, 1)                  # the rock walls at the ends
    return np.maximum(gap, gap * (1 - side) + T(x, z) * side) - E0


# ── Mesh helpers ─────────────────────────────────────────────────────────────
def orient(m, out):
    """Flip the winding of all faces if their summed normal points against out."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    if float(np.dot(np.cross(b - a, c - a).sum(0), out)) < 0:
        m.f = m.f[:, ::-1]
    return m


def clean(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    m.f = m.f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-6]
    return m


def sheet(P, out, col=(0.5, 0.5, 0.5)):
    """A grid surface from points P (nu+1, nv+1, 3), facing out."""
    nu, nv = P.shape[0] - 1, P.shape[1] - 1
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    m = Mesh(P.reshape(-1, 3), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), col)
    return clean(orient(m, out))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def poly_x(poly, x, out, col):
    """A flat polygon given in (z, y), lying in the plane x, facing out (±1 along x)."""
    pts, tris = triangulate(poly)
    m = Mesh(np.stack([np.full(len(pts), x), pts[:, 1], pts[:, 0]], 1), tris, col)
    return orient(m, (out, 0, 0))


def xs_between(a, b, step):
    n = max(1, int(math.ceil((b - a) / step)))
    return np.linspace(a, b, n + 1)


def loft(p, q, x0, x1, step_x=2.0, step_s=1.5):
    """The strip of the section from p to q (z, y), swept along x; facing out of the dam."""
    (za, ya), (zb, yb) = p, q
    L = math.hypot(zb - za, yb - ya)
    xs = xs_between(x0, x1, step_x)
    ts = np.linspace(0, 1, max(1, int(math.ceil(L / step_s))) + 1)
    X = np.repeat(xs[:, None], len(ts), 1)
    Z = np.repeat((za + (zb - za) * ts)[None, :], len(xs), 0)
    Y = np.repeat((ya + (yb - ya) * ts)[None, :], len(xs), 0)
    out = (0, -(zb - za), yb - ya)                        # the section runs counter-clockwise in (z, y)
    return sheet(np.stack([X, Y, Z], -1), out)


# ── Colours ──────────────────────────────────────────────────────────────────
def ashlar(base, seed, course=0.9, bands=()):
    base = np.asarray(base, float)

    def fn(v):
        n1 = fbm(v, 0.07, seed, 3) - 0.5
        n2 = noise3(v, 0.6, seed + 5) - 0.5
        st = fbm(v, (0.3, 0.035, 0.3), seed + 9, 2) - 0.5                  # rain streaks
        row = np.where(np.floor(v[:, 1] / course + 1e-6).astype(int) % 2 == 0, 1.02, 0.97)
        blk = np.where(np.floor(v[:, 0] / 1.6 + 0.5 * np.floor(v[:, 1] / course)).astype(int) % 3 == 0, 0.97, 1.0)
        dim = 1 - 0.14 * np.clip((6 - v[:, 1]) / 10, 0, 1)                # damp and darker low down
        k = (1 + 0.16 * n1 + 0.08 * n2 - 0.2 * np.clip(st, 0, 1)) * row * blk * dim
        for y0, y1 in bands:                                               # darker horizontal bands
            k = k * (1 - 0.16 * ((v[:, 1] > y0) & (v[:, 1] < y1)))
        return np.clip(np.outer(k, base), 0, 1)
    return fn


def rubble(base, seed):
    base = np.asarray(base, float)

    def fn(v):
        n1 = noise3(v, 0.9, seed) - 0.5
        n2 = fbm(v, 0.08, seed + 3, 3) - 0.5
        k = 1 + 0.34 * n1 + 0.2 * n2
        lime = np.clip((noise3(v, 0.35, seed + 7) - 0.62) * 4, 0, 1)[:, None]   # pale patches of mortar
        c = np.outer(k, base)
        return np.clip(c * (1 - lime) + STEP * lime, 0, 1)
    return fn


def earth(base, seed, green=0.0):
    base = np.asarray(base, float)

    def fn(v):
        n1 = fbm(v, 0.1, seed, 3) - 0.5
        n2 = noise3(v, 0.8, seed + 3) - 0.5
        c = np.outer(1 + 0.25 * n1 + 0.15 * n2, base)
        if green:
            g = np.clip((fbm(v, 0.06, seed + 11, 2) - 0.55) * 4, 0, 1)[:, None] * green
            c = c * (1 - g) + SCRUB * g
        return np.clip(c, 0, 1)
    return fn


# ── The dam ──────────────────────────────────────────────────────────────────
def dam_body():
    face = K.weathered(ASHLAR, 11, YC, 0.9, 0.55, 0.3, 13, wet=2.5)

    def down(v):
        c = face(v)
        for y0, y1 in ((4.6, 6.6), (11.6, 13.3), (18.6, 20.0)):           # the dark bands under the string courses
            t = np.clip(np.minimum(v[:, 1] - y0, y1 - v[:, 1]) * 1.2, 0, 1) * (0.55 + 0.45 * noise3(v, 0.3, 9))
            c = c * (1 - 0.42 * t)[:, None]
        return c
    for k, (p, q) in enumerate(zip(PROFILE[:-1], PROFILE[1:])):
        kind = KIND[k]
        big = kind in ("down", "slope")
        m = loft(p, q, X0, X1, step_x=1.6 if big else 3.0, step_s=1.0 if big else 1.5)
        if kind == "down":
            K.put("arenisca", m.paint(down))
        elif kind == "crest":
            K.put("losas", m.paint(K.weathered(CREST * 0.93, 12, None, 0, 0, 0.5)))
        elif kind in ("wall", "ledge"):
            K.put("arenisca", m.paint(K.weathered(UPW * (1.12 if kind == "ledge" else 1), 13, YC, 0, 0.5, 0.25, 9)))
        elif kind == "slope":
            K.put("mamposter", m.paint(rubble(np.array((0.60, 0.585, 0.54)), 14)))
        else:
            K.put("sillares", m.paint(K.weathered(STEP * (1 if kind in ("berm", "tread") else 0.86), 15 + k, None, 0, 0.3, 0.5)))
    for x, s in ((X0, -1), (X1, 1)):                     # the ends, inside the rock
        K.put("mamposter", poly_x(PROFILE, x, s, ROCK).paint(earth(ROCK, 31)))


def crest_works():
    """Coping, parapet on the downstream side, string courses."""
    ms = []
    lite = tuple(np.clip(ASHLAR * 1.05, 0, 1))
    ms.append(B(X0, X1, YC - 0.9, YC - 0.45, ZD_TOP - 0.2, ZD_TOP + 0.3, lite))           # cornice
    for y in (6.6, 13.3, 20.0):                                                             # string courses
        z = ZD_TOP + BATTER * (YC - y)
        ms.append(B(X0, X1, y - 0.3, y, z - 0.2, z + 0.12, tuple(ASHLAR * 0.9)))
    return ms


def tower():
    """The octagonal tower of the old intake, against the west cliff, with its top platform."""
    x, z = TOWER
    ms = []
    shaft = cyl(2.35, 2.15, 30.0, tuple(UPW), seg=8).T(x, 0.0, z)
    ms.append(shaft.paint(ashlar(UPW * 1.08, 41, course=0.8, bands=((0.0, 12.0),))))
    ms.append(cyl(2.6, 2.6, 0.5, tuple(np.clip(ASHLAR * 1.04, 0, 1)), seg=8).T(x, 29.6, z))    # cornice
    ms.append(cyl(2.5, 2.5, 0.9, tuple(UPW * 1.05), seg=8, caps=True).T(x, 30.1, z))
    # the curved landing between the end of the crest and the tower
    ms.append(B(x + 1.0, X0 + 12.0, YC - 0.4, YC + 0.1, ZU_TOP - 6.0, ZU_TOP + 0.5, tuple(CREST)))
    ms.append(B(x + 1.0, X0 + 12.0, YC + 0.1, YC + 1.0, ZU_TOP - 6.0, ZU_TOP - 5.7, (0.18, 0.18, 0.18)))  # railing
    # the gate house on the crest at the west end (OSM way 1533207190)
    ms.append(B(-43.5, -40.8, YC, YC + 3.2, 7.5, 11.4, tuple(ASHLAR)).paint(ashlar(ASHLAR, 43)))
    ms.append(B(-43.8, -40.5, YC + 3.2, YC + 3.6, 7.2, 11.7, tuple(np.clip(ASHLAR * 1.05, 0, 1))))
    ms.append(B(-42.6, -41.7, YC, YC + 2.2, 11.38, 11.45, DARK))
    return ms


def tunnel_mouth():
    """The vaulted mouth of the culvert of the Lozoya at the upstream foot, by the tower."""
    x, z = TUNNEL
    r, spring, deep = 1.4, 3.0, 6.0
    ms = []
    zf = -16.1 - 0.2                                      # the face of the steps there
    a = np.linspace(0, math.pi, 11)
    P = np.array([[(x + r * math.cos(t), spring + r * math.sin(t), zz) for zz in (zf - 0.3, zf + deep)] for t in a])
    ms.append(sheet(P, (0, -1, 0), DARK))
    for xx, s in ((x - r, 1), (x + r, -1)):
        ms.append(sheet(np.array([[(xx, 1.5, zf - 0.3), (xx, 1.5, zf + deep)], [(xx, spring, zf - 0.3),
                                                                                  (xx, spring, zf + deep)]]), (s, 0, 0), DARK))
    ms.append(sheet(np.array([[(x - r, 1.5, zf + deep), (x - r, spring + r, zf + deep)],
                              [(x + r, 1.5, zf + deep), (x + r, spring + r, zf + deep)]]), (0, 0, -1), (0.05, 0.05, 0.05)))
    # the masonry frame: a block standing out of the steps with the arch in it
    ms.append(B(x - r - 1.6, x - r, YF, spring + r + 1.2, zf - 1.2, zf + 0.5, tuple(ASHLAR * 0.92)))
    ms.append(B(x + r, x + r + 1.6, YF, spring + r + 1.2, zf - 1.2, zf + 0.5, tuple(ASHLAR * 0.92)))
    ms.append(B(x - r, x + r, spring + r + 0.1, spring + r + 1.2, zf - 1.2, zf + 0.5, tuple(ASHLAR * 0.92)))
    return ms


def railing(pts, y, c=(0.20, 0.20, 0.20)):
    """An iron railing along points (x, z)."""
    for p, q in zip(pts[:-1], pts[1:]):
        with A.side(p, q):
            L = math.dist(p, q) / 2
            for h in (0.5, 1.0):
                A.bx("hierro", -L, L, y + h - 0.025, y + h + 0.025, -0.025, 0.025, c, "zZY")
            A.bx("hierro", -L - 0.03, -L + 0.03, y, y + 1.0, -0.03, 0.03, c, "xXzZ")


def turret():
    """The round turrets at both ends of the downstream face; the west one is a balcony with a railing (photographs)."""
    col = K.weathered(ASHLAR * 0.98, 51, YC + 1.5, 0.8, 0.5, 0.3, 11, wet=2.5)
    lite = np.clip(ASHLAR * 1.05, 0, 1)
    for x, z, r, h in ((-41.5, 13.6, 3.2, 1.1), (34.5, 15.0, 2.7, 3.0)):
        K.put("arenisca", lathe([(r + 0.25, YF), (r, 10.0), (r, YC + h)], (1, 1, 1), 18).T(x, 0, z).paint(col))
        A.lat("arenisca", [(r, YC + h - 1.5), (r + 0.3, YC + h - 1.3), (r + 0.3, YC + h - 1.0), (r, YC + h - 0.9)], lite, 18, x, z)
        A.lat("arenisca", [(r, YC + h), (r + 0.25, YC + h + 0.05), (r + 0.25, YC + h + 0.4), (0.0, YC + h + 0.45)], lite, 18, x, z)
        t = np.linspace(-2.4, 2.4, 13)
        railing([(x + (r + 0.05) * math.sin(a), z + (r + 0.05) * math.cos(a)) for a in t], YC + h + 0.42)
    # the platform behind the east turret, over the rock (orthophoto), with its parapet
    ring = [(31.0, 2.0), (47.0, 3.0), (48.0, 16.5), (31.0, 16.0)]
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            A.flat("mamposter", [(-L / 2, YC - 9), (L / 2, YC - 9), (L / 2, YC + 0.7), (-L / 2, YC + 0.7)], ASHLAR * 0.9, 0)
            A.bx("arenisca", -L / 2, L / 2, YC + 0.7, YC + 1.6, -0.45, 0.05, ASHLAR * 0.97)
    A.deck("losas", ring, YC + 0.7, CREST)


# ── Trees in the gorge below ─────────────────────────────────────────────────
def trees():
    """Willows and poplars of the river bed under the dam, holm oaks and scrub on the slopes (orthophoto)."""
    for i in range(44):
        x, z = rng.uniform(-40, 42), rng.uniform(22, 74)
        if (-24 < x < -8 and z < 36) or (-14 < x < 22 and 44 < z and rng.random() < 0.8):
            continue
        r = rng.uniform(1.6, 3.4)
        tall = z < 45
        A.leafy(x, z, float(ground(x, z)) - 0.2, r * (2.6 if tall else 1.9), r, np.array((0.33, 0.42, 0.20) if tall else (0.26, 0.33, 0.18)), 100 + i, 9, 0.25,
                bark=(0.33, 0.28, 0.23))


def footprint():
    """Seen from above: the dam and its tower with 2 m round it (the gorge around keeps its trees)."""
    zd = PROFILE[0][0] + 2
    return [[-48.0, round(zd, 1)], [-48.0, -10.0], [-44.0, -17.0], [-30.0, -18.1], [30.0, -18.1], [42.0, -10.0],
            [48.0, 2.0], [50.0, round(zd, 1)]]


def main():
    dam_body()
    K.put("arenisca", crest_works() + tower())
    K.put("sillares", tunnel_mouth())
    railing([(-37.5, 7.2), (-37.5, 2.5), (-43.0, 0.5)], YC + 0.1)
    turret()
    trees()
    A.save("Q5678588", footprint=footprint(), vary=0.05, freq=0.05)


if __name__ == "__main__":
    main()
