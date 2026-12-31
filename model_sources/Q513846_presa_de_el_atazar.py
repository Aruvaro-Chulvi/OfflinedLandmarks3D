"""
Presa de El Atazar (dam of the Embalse de El Atazar, Q513846), El Atazar / Patones (Madrid) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the double-curvature concrete arch dam of the Canal de Isabel II on the Lozoya, designed by
Consulpresa, built 1965/1968–1972 (contractor Entrecanales y Távora); a modern work, rights "protected".

Measurements (see meta.json for the sources):
- OpenStreetMap way 288349518 (waterway=dam, the crest line) and way 57907223 (waterway=dam, the outline): the
  arch fits a circle centred 159 m east and 20 m north of the origin, 217 m to the upstream edge of the crest
  (±2 m), spanning bearings 213°–322° from that centre; a straight gravity wing goes on to the south abutment and a
  massive block (the north abutment, "ten times the concrete of the dam") closes the north end. The downstream face
  at the crown looks 82.8° (from the origin to the centre of the arch).
- IGN MDT05 (2.5 m sampling): the crest at 873–874 m all along the arch, the reservoir at 866 m when it was flown,
  the river and the plunge pool below the crown at 754–756 m. The downstream face is in the MDT05: for every
  bearing the radius of its 860 m contour (R860 below) and how the face goes down from there (OFF: −10 m at 765 m,
  +3.5 m at the crest) — a face almost upright at the top and leaning out about 1:9 lower down, a little flared at
  the foot. The ground under the dam is taken from the MDT05 just downstream of it (GROUND below).
- Wikipedia (es/en) and iAgua: 134 m high above the foundation, crest 484 m long at 873 m, 45 m thick at the base
  and 7 m at the crest; one uncontrolled fixed-lip spillway (500 m³/s; normal level 870 m), two bottom outlets.
- Photos (Commons): «Presa de El Atazar - 01», «Presa del pantano de El Atazar», «Presa del Atazar - panoramio»,
  «Presa del Atazar5», «Pie de la Presa del Atazar - panoramio», «El Atazar dam view01» and «view06»: the face with its
  vertical joints and rust, the plinth climbing the sides, the gallery under the road with its brackets, the three bays
  of the spillway, the crest, the abutments, the works at the foot.
- PNOA orthophoto: the ends of the arch, the bays, the squares and buildings, the intakes, the chutes, the pool, the weir.

Axes (docs/MODEL_SPEC.md): +Y up, the downstream face at the crown faces +Z (82.8°), +X to the north (the left
bank), origin at 40.91229, −3.47295 (OSM way 288349518/57907223; the tour ring), which is in the plunge pool at
the foot of the crown, 36 m downstream of the toe of the face; y = 0 is the MDT05 there (754.5 m).

    python model_sources/Q513846_presa_de_el_atazar.py --sections   # and "terrain_dam", then tools/terrain.py Q513846
    python model_sources/Q513846_presa_de_el_atazar.py              -> models/Q513846/model.glb, then tools/seat.py Q513846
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
from meshkit import Mesh, merge, box, cyl, lathe, triangulate, tube, sstep, noise3, fbm, write_glb  # noqa: E402

OUT = ROOT / "models" / "Q513846"
rng = np.random.default_rng(1972)

HEADING = 82.8
E0 = 754.5                     # the plunge pool at the origin (m a.s.l.) = y 0
YC = 873.4 - E0                # the crest road
YLIP = 870.0 - E0              # the fixed lip of the spillway (normal level)
CE, CN = 159.0, 20.0           # centre of the arch, metres east / north of the origin
BG0, BG1 = 211.0, 306.6         # the arch with its gallery, bearings from the centre (south -> north; PNOA)
SPILL = (260.0, 272.0)         # the three bays of the spillway (photos, PNOA)
JOINT = (BG1 - BG0) / 28       # the vertical joints between blocks (~12 m); two brackets of the gallery per block
EDGE, DECK, SLAB = 0.8, 10.4, 0.9   # downstream edge of the deck from r860, its width, its thickness
GAL, BACK = 6.0, 4.4           # height of the open gallery under the road; its back wall from r860

# MDT05: radius of the 860 m contour of the downstream face, by bearing from the centre
R860_B = [200, 204, 208, 212, 216, 220, 224, 228, 232, 236, 240, 244, 248, 252, 256, 260, 264, 268, 272, 276,
          280, 284, 288, 292, 296, 300, 304, 308, 312, 316, 320, 324]
R860_R = [202, 202, 202.5, 208.5, 206.5, 205, 204.5, 205.5, 203, 205, 206, 205.5, 204, 207.5, 207, 206.5, 205,
          207, 208, 205.5, 202, 200, 199, 199.5, 200, 201, 202, 200.5, 197, 196.5, 197, 197]
# the face below / above its 860 m contour (m, + upstream), by elevation
OFF_Z = [600, 765, 780, 800, 820, 840, 850, 860, 870, 873.4]
OFF_R = [-36, -10, -7.5, -5.5, -3.5, -2, -1, 0, 2.5, 3.5]
# MDT05: the ground just downstream of the face (R 180–190 m), by bearing — the foot of the dam
GROUND_B = [196, 200, 204, 208, 212, 216, 220, 224, 228, 232, 236, 240, 244, 248, 252, 276, 280, 284, 288, 292, 296,
            300, 304, 308, 312, 316, 320, 324, 328]
GROUND_E = [862, 853, 848, 842, 831, 822, 813, 803, 794, 790, 776, 767, 763, 759, 756, 756, 764, 774, 782, 793, 802,
            815, 826, 831, 839, 847, 852, 860, 869]

CONC = np.array((0.66, 0.65, 0.61))     # concrete of the faces
CONC_UP = np.array((0.74, 0.70, 0.62))  # the side of the reservoir, warmer
ROAD = np.array((0.27, 0.27, 0.29))
WALK = np.array((0.64, 0.62, 0.57))
PAVE = np.array((0.62, 0.54, 0.49))     # the pinkish paving of the squares
GREY = (0.56, 0.58, 0.60)               # railing
LAMP = (0.74, 0.75, 0.76)

TH = math.pi - math.radians(HEADING)
CS, SN = math.cos(TH), math.sin(TH)


def en2m(e, n):
    """Metres east / north of the origin -> model x, z."""
    e, n = np.asarray(e, float), np.asarray(n, float)
    return e * CS + n * SN, e * SN - n * CS


def polar(b, r):
    """Bearing from the centre of the arch (deg) and radius -> model x, z."""
    t = np.radians(np.asarray(b, float))
    return en2m(CE + np.asarray(r, float) * np.sin(t), CN + np.asarray(r, float) * np.cos(t))


def r860(b):
    """Radius of the 860 m contour, smoothed over ±6° (the ±2 m of the MDT05 cells are not in the dam)."""
    b = np.asarray(b, float)
    ks = np.array([-6, -4, -2, 0, 2, 4, 6.0])
    ws = np.array([1, 2, 3, 3, 3, 2, 1.0])
    return sum(w * np.interp(b + k, R860_B, R860_R) for k, w in zip(ks, ws)) / ws.sum()


def rd(b, y):
    """Radius of the downstream face at bearing b and model height y."""
    return r860(b) + np.interp(np.asarray(y) + E0, OFF_Z, OFF_R)


def ru_top(b):
    return r860(b) + EDGE + DECK - 0.1


def ru(b, y):
    """Upstream face: 27 m further upstream at the bed than at the crest (the double curvature)."""
    t = np.clip((YC - np.asarray(y, float)) / 119.0, 0, 1.2)
    return ru_top(b) + 27.0 * t ** 1.5


def foot(b):
    """Model y of the ground at the foot of the dam."""
    return np.interp(b, GROUND_B, GROUND_E) - E0


# ── Terrain (terrain.json, IGN MDT05) ────────────────────────────────────────
def load_terrain():
    t = json.loads((OUT / "terrain.json").read_text("utf-8"))
    n = t["n"]
    q = np.frombuffer(base64.b64decode(t["h"]), "<i2").reshape(n, n).astype(np.float64)
    h = np.where(q == -32768, np.nan, t["off"] + q / 10)

    def T(e, nn):
        e, nn = np.broadcast_arrays(np.asarray(e, float), np.asarray(nn, float))
        fi = (e - t["x0"]) / t["c"]
        fj = (t["y0"] - nn) / t["c"]
        i0 = np.clip(np.floor(fi).astype(int), 0, n - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, n - 2)
        a = np.clip(fi - i0, 0, 1)
        b = np.clip(fj - j0, 0, 1)
        return (h[j0, i0] * (1 - a) * (1 - b) + h[j0, i0 + 1] * a * (1 - b)
                + h[j0 + 1, i0] * (1 - a) * b + h[j0 + 1, i0 + 1] * a * b)
    return T


T = load_terrain()


# ── Mesh helpers ─────────────────────────────────────────────────────────────
def orient(m, out):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    if float(np.dot(np.cross(b - a, c - a).sum(0), out)) < 0:
        m.f = m.f[:, ::-1]
    return m


def clean(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    m.f = m.f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-6]
    return m


def sheet(P, out, col=(0.5, 0.5, 0.5)):
    """A grid surface from points P (nu+1, nv+1, 3); out = a direction it faces, or a callable on the centroid."""
    nu, nv = P.shape[0] - 1, P.shape[1] - 1
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    m = Mesh(P.reshape(-1, 3), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), col)
    return clean(orient(m, out))


def bspan(b0, b1, step=1.0):
    n = max(1, int(math.ceil((b1 - b0) / step)))
    return np.linspace(b0, b1, n + 1)


def ppt(b, r, y):
    x, z = polar(b, r)
    return np.stack([x, np.broadcast_to(y, np.shape(x)), z], -1)


def toward_centre(b):
    """Unit vector (model) pointing downstream (to the centre) at bearing b."""
    x0, z0 = polar(b, 200.0)
    x1, z1 = polar(b, 190.0)
    v = np.array([x1 - x0, 0.0, z1 - z0])
    return v / np.linalg.norm(v)


def pbox(b0, b1, r0, r1, y0, y1, col, step=1.0):
    """A block between two bearings, two radii and two heights (curved along the arch)."""
    bs = bspan(b0, b1, step)
    bm = (b0 + b1) / 2
    dn = toward_centre(bm)
    ms = []
    for r, s in ((r0, 1), (r1, -1)):                       # r0: downstream side, r1: upstream side
        P = np.stack([ppt(bs, r, y0), ppt(bs, r, y1)], 1)
        ms.append(sheet(P, dn * s, col))
    for y, s in ((y0, -1), (y1, 1)):
        P = np.stack([ppt(bs, r0, y), ppt(bs, r1, y)], 1)
        ms.append(sheet(P, (0, s, 0), col))
    for b, s in ((b0, -1), (b1, 1)):
        P = np.array([[ppt(b, r0, y0), ppt(b, r0, y1)], [ppt(b, r1, y0), ppt(b, r1, y1)]])
        t = ppt(b + s * 0.5, (r0 + r1) / 2, (y0 + y1) / 2) - ppt(b, (r0 + r1) / 2, (y0 + y1) / 2)
        ms.append(sheet(P, t, col))
    return merge(ms)


# ── Colours ──────────────────────────────────────────────────────────────────
def bearing_of(v):
    e = v[:, 0] * CS + v[:, 2] * SN
    n = v[:, 0] * SN - v[:, 2] * CS
    return np.degrees(np.arctan2(e - CE, n - CN)) % 360


def concrete(base, seed, joints=True, wet_below=None):
    base = np.asarray(base, float)

    def fn(v):
        n1 = fbm(v, 0.03, seed, 3) - 0.5
        n2 = noise3(v, 0.4, seed + 5) - 0.5
        st = fbm(v * np.array([1, 0.04, 1]), 0.35, seed + 9, 2) - 0.5           # vertical streaks
        rust = np.clip((fbm(v * np.array([1, 0.05, 1]), 0.25, seed + 13, 2) - 0.62) * 3, 0, 1)
        k = 1 + 0.10 * n1 + 0.05 * n2 - 0.22 * np.clip(st, 0, 1)
        if joints:                                        # the vertical joints between the blocks, every 4°
            b = bearing_of(v)
            k = k * (1 - 0.13 * (np.abs(((b - 0.5) % 4.0) - 2.0) > 1.85))
        c = np.outer(k, base)
        c = c * (1 - 0.35 * rust[:, None]) + np.array((0.55, 0.36, 0.22)) * 0.35 * rust[:, None]
        if wet_below is not None:
            w = np.clip((wet_below - v[:, 1]) / 1.5, 0, 1)[:, None]
            c = c * (1 - 0.45 * w) + np.array((0.33, 0.33, 0.27)) * 0.45 * w
        return np.clip(c, 0, 1)
    return fn


# ── The path of the crest: its downstream edge, from the south (right) bank to the north one ─────────────────
# (PNOA orthophoto 2.5 cm–25 cm + OSM way 57907223 for the wings; the arch by its bearings)
SOUTH_WING = [(138.5, -191.6), (127, -186.4), (106, -179.5), (85, -172), (68, -165)]
NORTH_WING = [(7, 152), (17, 162), (31, 175), (41, 180), (57.5, 181.5)]


def y_plaza_s(e):
    """The square of the south bank rises towards the road (MDT05: 873.4 at the dam, 878 where it ends)."""
    return YC + 0.0006 * np.clip(np.asarray(e, float) - 50, 0, None) ** 2


def y_plaza_n(e):
    return YC + 0.0012 * np.clip(np.asarray(e, float), 0, None) ** 2


def b_en(b, r):
    t = np.radians(np.asarray(b, float))
    return np.stack([CE + r * np.sin(t), CN + r * np.cos(t)], -1)


def resample(P, step):
    P = np.asarray(P, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    q = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    return np.stack([np.interp(q, s, P[:, k]) for k in range(2)], 1)


class Path_:
    """Points along the downstream edge of the deck (east, north), the unit normal towards the reservoir, height."""

    def __init__(self, P, Y, nrm=None):
        self.P, self.Y = np.asarray(P, float), np.asarray(Y, float)
        if nrm is None:
            t = np.gradient(self.P, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        self.n = nrm
        self.s = np.r_[0, np.cumsum(np.hypot(*np.diff(self.P, axis=0).T))]

    def at(self, u, y):
        """Model points u metres towards the reservoir and y above the road."""
        q = self.P + self.n * np.broadcast_to(np.asarray(u, float), len(self.P))[:, None]
        x, z = en2m(q[:, 0], q[:, 1])
        return np.stack([x, self.Y + y, z], -1)


def arch_path(b0, b1, step=1.0):
    bs = bspan(b0, b1, step)
    t = np.radians(bs)
    p = Path_(b_en(bs, r860(bs) + EDGE), np.full(len(bs), YC), np.stack([np.sin(t), np.cos(t)], 1))
    p.b = bs
    return p


def wing(pts, y_of, start=None, end=None):
    pts = ([start] if start is not None else []) + list(pts) + ([end] if end is not None else [])
    P = resample(pts, 2.0)
    for _ in range(12):                                   # round the corners, the ends stay
        P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
    P = resample(P, 3.6)
    p = Path_(P, y_of(P[:, 0]))
    # the end that meets the arch takes its radial direction, so that the two sections close on each other
    for k, on in ((0, start), (-1, end)):
        if on is not None:
            v = P[k] - np.array([CE, CN])
            v = v / np.linalg.norm(v)
            for j, w in ((0, 1.0), (1, 0.6), (2, 0.25)):
                i = j if k == 0 else -1 - j
                n = p.n[i] * (1 - w) + v * w
                p.n[i] = n / np.linalg.norm(n)
    return p


def sweep(p, prof, col, y_abs=False):
    """A profile [(u, y), …] carried along a path; every segment is its own strip (crisp edges)."""
    ms = []
    for (u0, y0), (u1, y1) in zip(prof[:-1], prof[1:]):
        P = np.stack([p.at(u0, y0), p.at(u1, y1)], 1)
        k = len(P) // 2
        d = P[k, 1] - P[k, 0]
        t = P[min(k + 1, len(P) - 1), 0] - P[max(k - 1, 0), 0]
        ms.append(sheet(P, np.cross(d, t), col))          # the profile runs with the outside on its left
    return merge(ms)


def beam(p, u0, u1, y0, y1, col):
    """A closed box section along a path, with its two ends."""
    ms = []
    k = len(p.P) // 2
    up = np.array([0.0, 1.0, 0.0])
    a, b = p.at(u0, y0), p.at(u1, y0)
    across = (b - a)[k]
    for uA, yA, uB, yB, o in ((u0, y0, u0, y1, -across), (u1, y0, u1, y1, across), (u0, y1, u1, y1, up), (u0, y0, u1, y0, -up)):
        ms.append(sheet(np.stack([p.at(uA, yA), p.at(uB, yB)], 1), o, col))
    for i, j in ((0, 1), (-1, -2)):
        P = np.stack([np.stack([p.at(u0, y0)[i], p.at(u0, y1)[i]]), np.stack([p.at(u1, y0)[i], p.at(u1, y1)[i]])])
        ms.append(sheet(P, p.at(0, 0)[i] - p.at(0, 0)[j], col))
    return merge(ms)


def plate(b, half, pts, col):
    """A wall across the dam at bearing b, 2·half metres thick: its outline as (offset from r860, y) points."""
    r = float(r860(b))
    d = math.degrees(half / r)
    tp, tris = triangulate([(float(o), float(y)) for o, y in pts])
    ms = []
    along = ppt(b + 0.5, r, 0) - ppt(b - 0.5, r, 0)
    for s in (-1, 1):
        ms.append(orient(Mesh(ppt(np.full(len(tp), b + s * d), r + tp[:, 0], tp[:, 1]), tris, col), along * s))
    c = np.mean(np.asarray(pts, float), axis=0)
    n = len(pts)
    for i in range(n):
        (o0, y0), (o1, y1) = pts[i], pts[(i + 1) % n]
        P = np.stack([np.stack([ppt(b - d, r + o0, y0), ppt(b + d, r + o0, y0)]),
                      np.stack([ppt(b - d, r + o1, y1), ppt(b + d, r + o1, y1)])])
        # outwards: away from the inside of the outline (signed area)
        ar = sum(pts[k][0] * pts[(k + 1) % n][1] - pts[(k + 1) % n][0] * pts[k][1] for k in range(n))
        no, ny = (y1 - y0), -(o1 - o0)
        if ar < 0:
            no, ny = -no, -ny
        out = (ppt(b, r + 1, 0) - ppt(b, r, 0)) * no + np.array([0, ny, 0])
        ms.append(sheet(P, out, col))
    return merge(ms)


# ── Colours of the faces ─────────────────────────────────────────────────────
RUST = np.array((0.46, 0.33, 0.25))
STAIN = np.array((0.27, 0.27, 0.25))
LIME = np.array((0.80, 0.79, 0.76))
# (bearing, half width in degrees, top, bottom in m a.s.l., strength): the rust and moss that the photos show
RUSTS = [(274.8, 0.45, 862, 775, 0.75), (284.0, 0.6, 855, 790, 0.45), (295.6, 1.6, 838, 818, 0.8),
         (296.2, 0.3, 866, 830, 0.35), (299.2, 0.25, 866, 838, 0.5), (301.2, 0.6, 862, 836, 0.7),
         (286.5, 1.2, 812, 792, 0.35), (246.0, 0.5, 838, 800, 0.4), (240.2, 0.4, 845, 815, 0.3),
         (252.4, 0.35, 850, 805, 0.35)]


def paint_down(v):
    """The downstream face: pale grey concrete, its lifts, the dark runs down the joints, rust and lime."""
    b, y = bearing_of(v), v[:, 1]
    z = y + E0
    top = YC - GAL
    k = 1 + 0.12 * (fbm(v, 0.03, 11, 3) - 0.5) + 0.05 * (noise3(v, 0.5, 15) - 0.5)
    lift = np.floor((y + 0.6 * noise3(v, 0.02, 3)) / 2.5)                      # every lift of concrete, its own tone
    k = k * (1 + 0.035 * (np.modf(np.abs(np.sin(lift * 12.9898 + np.floor((b - BG0) / JOINT) * 78.233) * 43758.5))[0] - 0.5) * 2)
    c = np.outer(k, CONC)
    # thin pale and dark vertical runs all over it
    w = np.stack([b * 3.6, y * 0.012, np.zeros_like(b)], 1)
    run = fbm(w, 0.55, 31, 3) - 0.5
    c = c * (1 - 0.30 * np.clip(run * 2, 0, 1))[:, None]
    lime = np.clip((fbm(w, 0.8, 37, 2) - 0.60) * 4, 0, 1)[:, None] * 0.45
    c = c * (1 - lime) + LIME * lime
    # the joints: a black line and the run beside it, wider on some and fading downwards
    j = np.round((b - BG0) / JOINT)
    d = np.abs(b - BG0 - j * JOINT) * 3.6                                      # metres to the joint
    amp = 0.45 + 0.55 * np.abs(np.sin(j * 7.13 + 1.7))
    fade = np.clip(1 - (top - y) / (55 + 60 * amp), 0.12, 1)
    a = amp * fade * np.clip(1.25 - d / (0.35 + 0.9 * amp * noise3(w, 0.5, 41)), 0, 1)
    c = c * (1 - 0.72 * a[:, None]) + STAIN * 0.72 * a[:, None]
    for rb, rw, z1, z0, s in RUSTS:
        u = np.exp(-((b - rb + 0.35 * (noise3(v, 0.08, 51) - 0.5)) / rw) ** 2)
        q = s * u * np.clip((z1 - z) / 4, 0, 1) * np.clip((z - z0) / 12, 0, 1) * (0.25 + 1.0 * noise3(v * np.array([1, 0.35, 1]), 0.45, 53))
        q = np.clip(q, 0, 0.85)[:, None]
        c = c * (1 - q) + RUST * q
    moss = np.exp(-((b - 263.6) / 0.28) ** 2) * np.clip((782 - z) / 4, 0, 1) * np.clip((z - 757) / 10, 0, 1)
    c = c * (1 - 0.7 * moss[:, None]) + np.array((0.24, 0.22, 0.12)) * 0.7 * moss[:, None]
    wet = np.clip((3.5 - y) / 1.5, 0, 1)[:, None]
    c = c * (1 - 0.5 * wet) + np.array((0.30, 0.31, 0.26)) * 0.5 * wet
    return np.clip(c, 0, 1)


def paint_up(v):
    b, y = bearing_of(v), v[:, 1]
    c = np.outer(1 + 0.10 * (fbm(v, 0.03, 12, 3) - 0.5) + 0.05 * (noise3(v, 0.4, 16) - 0.5), CONC_UP)
    d = np.abs((b - BG0 + JOINT / 2) % JOINT - JOINT / 2) * 3.7
    c = c * (1 - 0.35 * np.clip(1.2 - d / 0.4, 0, 1))[:, None]
    wet = np.clip((YLIP - 3.0 - y) / 1.0, 0, 1)[:, None]                       # the band the reservoir rises and falls over
    c = c * (1 - 0.45 * wet) + np.array((0.50, 0.46, 0.39)) * 0.45 * wet
    return np.clip(c, 0, 1)


def paint_block(seed, base=None, runs=0.8):
    """The white, dark-streaked concrete of the abutment blocks and of the foot of the arch."""
    base = LIME * 0.94 if base is None else np.asarray(base, float)

    def fn(v):
        q = np.stack([v[:, 0], v[:, 1] * 0.03, v[:, 2]], 1)
        s = np.clip((fbm(q, 0.30, seed, 3) - 0.50) * 3.2, 0, 1)
        s2 = np.clip((fbm(q, 0.09, seed + 4, 2) - 0.52) * 4, 0, 1)
        a = runs * np.clip(s * 0.6 + s2 * 0.35, 0, 0.8)[:, None]
        c = np.outer(1 + 0.10 * (fbm(v, 0.06, seed + 8, 3) - 0.5), base)
        return np.clip(c * (1 - a) + STAIN * a, 0, 1)
    return fn


# ── The arch ─────────────────────────────────────────────────────────────────
def zoc_top(b):
    """Top of the inclined joint between the arch and its foot (photos: straight lines ~12 m over the ground that
    die in the pool)."""
    return np.interp(b, [BG0, 220, 232, 244, 256.5, 272.5, 280, BG1], [840, 824, 801, 775, 757, 757, 773, 841]) - E0


def cols(b0, b1):
    """Bearings of the columns of a face: fine enough for the runs, with three at every joint."""
    bs = set(np.round(bspan(b0, b1, 0.44), 4))
    for j in range(200):
        b = BG0 + j * JOINT
        for d in (-0.32, -0.09, 0.0, 0.09, 0.32):
            if b0 < b + d < b1:
                bs.add(round(b + d, 4))
    bs = np.array(sorted(bs))
    return bs[np.r_[True, np.diff(bs) > 0.03]]


def face_down():
    ms = []
    for b0, b1, top in ((BG0, SPILL[0], YC - GAL), (SPILL[0], SPILL[1], YLIP - 5.6), (SPILL[1], BG1, YC - GAL)):
        bs = cols(b0, b1)
        yb = foot(bs) - 8.0
        lv = np.r_[np.arange(math.floor(yb.min() / 2.5) * 2.5, top - 0.6, 2.5), top]
        Y = np.clip(np.maximum(lv[None, :], yb[:, None]), None, top)
        B = np.repeat(bs[:, None], len(lv), 1)
        x, z = polar(B, rd(B, Y))
        ms.append(sheet(np.stack([x, Y, z], -1), toward_centre((b0 + b1) / 2)).paint(paint_down))
    return ms


def face_up():
    ms = []
    for b0, b1, top in ((BG0, SPILL[0], YC - 3.2), (SPILL[0], SPILL[1], YLIP - 0.6), (SPILL[1], BG1, YC - 3.2)):
        bs = bspan(b0, b1, JOINT / 4)
        yb = foot(bs) - 8.0
        lv = np.unique(np.r_[np.arange(math.floor(yb.min()), YLIP - 14, 7.0), YLIP - 12, YLIP - 8, YLIP - 5, YLIP - 4, YLIP - 3, top])
        lv = lv[lv <= top]
        Y = np.clip(np.maximum(lv[None, :], yb[:, None]), None, top)
        B = np.repeat(bs[:, None], len(lv), 1)
        x, z = polar(B, ru(B, Y))
        ms.append(sheet(np.stack([x, Y, z], -1), -toward_centre((b0 + b1) / 2)).paint(paint_up))
    return ms


def inside():
    """A sheet inside the arch, out of sight: seen from above its narrow face strips leave no gap (tools/seat.py)."""
    bs = bspan(BG0, BG1, 1.0)
    y = foot(bs) + 3.0
    P = np.stack([ppt(bs, rd(bs, y) + 0.4 + (r860(bs) + 8 - rd(bs, y)) * f, y) for f in np.linspace(0, 1, 4)], 1)
    return [sheet(P, (0, 1, 0), tuple(CONC))]


def plinth():
    """The foot of the arch: the concrete that stands out under the inclined joint and widens down to the rock."""
    ms = []
    for b0, b1 in ((BG0, 256.5), (272.5, BG1)):
        bs = bspan(b0, b1, 0.875)
        yt = zoc_top(bs)
        rf = rd(bs, yt)
        out = 1.3 * np.clip((yt - foot(bs)) / 6, 0.15, 1)
        fr = np.linspace(0, 1, 7)
        yb = foot(bs) - 8.0
        Y = yt[:, None] + (yb - yt)[:, None] * fr[None, :]
        R = (rf - out)[:, None] - 0.42 * (yt[:, None] - Y)
        x, z = polar(np.repeat(bs[:, None], 7, 1), R)
        ms.append(sheet(np.stack([x, Y, z], -1), toward_centre((b0 + b1) / 2)).paint(paint_block(71)))
        # its ledge, with the dark gutter against the face
        for a, c, col in ((0.0, 0.45, STAIN * 0.7), (0.45, 1.0, CONC * 1.02)):
            P = np.stack([ppt(bs, rf + 0.3 - (out + 0.3) * a, yt), ppt(bs, rf + 0.3 - (out + 0.3) * c, yt)], 1)
            ms.append(sheet(P, (0, 1, 0), tuple(col)))
        # the hand rail that goes up along it
        for h in (0.55, 1.05):
            P = np.stack([ppt(bs, rf - out + 0.15, yt + h - 0.04), ppt(bs, rf - out + 0.15, yt + h + 0.04)], 1)
            ms.append(sheet(P, toward_centre((b0 + b1) / 2), GREY))
    return ms


def gallery():
    """The open gallery under the road: its back wall, floor, dark sill and the brackets that carry the deck."""
    ms = []
    y0, y1 = YC - GAL, YC - SLAB
    for b0, b1 in ((BG0, SPILL[0]), (SPILL[1], BG1)):
        bs = bspan(b0, b1, JOINT / 4)
        rs = r860(bs)
        f = rd(bs, y0)
        m = sheet(np.stack([ppt(bs, rs + BACK, y0), ppt(bs, rs + BACK, y1)], 1), toward_centre((b0 + b1) / 2))
        ms.append(m.paint(concrete(CONC * 0.72, 17, joints=False)))
        ms.append(sheet(np.stack([ppt(bs, f, y0), ppt(bs, rs + BACK, y0)], 1), (0, 1, 0), tuple(CONC * 0.7)))
        # sill: a dark kerb with its rail
        for r0, r1, a, b_, col in ((0.0, 0.30, 0.0, 0.45, STAIN),):
            ms.append(sheet(np.stack([ppt(bs, f + r0, y0 + a), ppt(bs, f + r0, y0 + b_)], 1), toward_centre((b0 + b1) / 2), tuple(col)))
            ms.append(sheet(np.stack([ppt(bs, f + r0, y0 + b_), ppt(bs, f + r1, y0 + b_)], 1), (0, 1, 0), tuple(col)))
            ms.append(sheet(np.stack([ppt(bs, f + r1, y0 + a), ppt(bs, f + r1, y0 + b_)], 1), -toward_centre((b0 + b1) / 2), tuple(col)))
        n = int(round((b1 - b0) / (JOINT / 2)))
        for i, b in enumerate(np.linspace(b0, b1, n + 1)):
            end = i in (0, n)
            if end:
                pts = [(BACK, y0), (float(rd(b, y0) - r860(b)), y0), (EDGE, y1), (BACK, y1)]
                ms.append(plate(b + (0.12 if i == 0 else -0.12), 0.4, pts, tuple(CONC * 0.97)))
                continue
            pts = [(BACK + 0.1, y0), (BACK - 1.35, y0), (BACK - 1.6, y1 - 1.9), (EDGE + 0.35, y1 - 0.45), (EDGE + 0.35, y1), (BACK + 0.1, y1)]
            ms.append(plate(b, 0.32, pts, tuple(CONC * (0.95 + 0.06 * math.sin(i * 5.1)))))
            ms.append(plate(b, 0.22, [(EDGE - 0.35, y1 - 0.4), (EDGE + 0.4, y1 - 0.4), (EDGE + 0.4, y1 + 0.1), (EDGE - 0.35, y1 + 0.1)],
                            tuple(LIME)))                  # the pale heads of the cross beams
    return ms


def spillway():
    """The three bays of the fixed-lip spillway: the lip throws the water clear of the face, under the road."""
    ms = []
    b0, b1 = SPILL
    y = YLIP
    bays = np.linspace(b0, b1, 4)
    prof = [(11.0, y - 0.6), (9.0, y - 0.1), (7.5, y), (5.5, y - 0.25), (3.0, y - 1.3), (0.6, y - 2.9), (-1.6, y - 4.7), (-2.2, y - 5.3)]
    for k in range(3):
        bs = np.linspace(bays[k] + 0.22, bays[k + 1] - 0.22, 9)
        w = np.linspace(-1, 1, 9)
        P = np.stack([ppt(bs, r860(bs) + o, yy + (0.35 * (1 - w ** 2) * np.clip((9 - o) / 9, 0, 1))) for o, yy in prof], 1)

        def fn(v, k=k):
            c = concrete(CONC * 0.98, 15 + k, joints=False)(v)
            s = np.clip((y - 1.0 - v[:, 1]) / 5, 0, 1) * np.clip(noise3(v * np.array([1, .2, 1]), 0.6, 90 + k) * 1.6 - 0.5, 0, 1)
            return np.clip(c * (1 - 0.35 * s[:, None]), 0, 1)
        ms.append(sheet(P, (0, 1, 0)).paint(fn))
    bs = bspan(b0, b1, 1.0)
    rs, dn = r860(bs), toward_centre((b0 + b1) / 2)
    f = rd(bs, y - 5.6)
    ms.append(sheet(np.stack([ppt(bs, rs - 2.2, y - 5.9), ppt(bs, rs - 2.2, y - 5.2)], 1), dn, tuple(STAIN)))     # nose
    ms.append(sheet(np.stack([ppt(bs, rs - 2.2, y - 5.9), ppt(bs, f, y - 5.9)], 1), (0, -1, 0), tuple(STAIN * 0.8)))
    ms.append(sheet(np.stack([ppt(bs, f, y - 5.9), ppt(bs, f, y - 5.5)], 1), dn, tuple(STAIN)))
    for k, b in enumerate(bays):
        end = k in (0, 3)
        # the wall between bays follows the lip and carries the deck
        pts = [(11.0, y - 0.8), (11.0, YC - SLAB), (EDGE + 0.2, YC - SLAB), (EDGE + 0.2, YC - 2.6), (-0.4, y - 2.6), (-2.4, y - 4.6), (-2.4, y - 5.9),
               (0.5, y - 5.9), (3.0, y - 2.2), (7.5, y - 0.8)]
        half = 0.85 if not end else 0.7
        off = {0: 0.2, 3: -0.2}.get(k, 0.0)
        ms.append(plate(b + off, half, pts, tuple(CONC)).paint(
            lambda v, k=k: np.clip(concrete(CONC, 60 + k, joints=False)(v) * (1 - 0.22 * np.clip((v[:, 1] - (YLIP + 0.3)) / 2, 0, 1))[:, None]
                                   + np.outer(np.clip((v[:, 1] - (YLIP + 0.3)) / 2, 0, 1) * 0.12, np.array((1.0, 0.45, 0.1))), 0, 1)))
    return ms


# ── The crest: road, pavements, parapet, railing, lamp posts ─────────────────
def crest():
    con, met, lines = [], [], []
    a0, a1 = b_en(BG0, r860(BG0) + EDGE), b_en(BG1, r860(BG1) + EDGE)
    arch = arch_path(BG0, BG1)
    s_w = wing(SOUTH_WING, y_plaza_s, end=tuple(a0))
    n_w = wing(NORTH_WING, y_plaza_n, start=tuple(a1))
    lite = tuple(np.clip(CONC * 1.06, 0, 1))
    n1 = lambda seed, base: (lambda v: np.clip(np.outer(1 + 0.14 * (fbm(v, 0.12, seed, 3) - 0.5), base), 0, 1))
    for p, kind in ((s_w, "s"), (arch, "a"), (n_w, "n")):
        W = DECK
        # downstream edge beam and kerb; walk; kerb stone; road; walk
        con.append(sweep(p, [(0.0, -SLAB), (0.0, 0.42), (0.40, 0.42), (0.40, 0.15)], lite).paint(concrete(CONC * 1.03, 18, joints=False)))
        con.append(sweep(p, [(0.40, 0.15), (2.0, 0.15), (2.0, 0.0)], tuple(WALK)).paint(n1(19, WALK)))
        con.append(sweep(p, [(2.0, 0.0), (5.1, 0.0), (8.3, 0.0)], tuple(ROAD)).paint(n1(20, ROAD)))
        if kind == "a":
            con.append(sweep(p, [(8.3, 0.0), (8.3, 0.15), (W - 0.45, 0.15)], tuple(WALK)).paint(n1(22, WALK)))
            # parapet towards the reservoir and the band under it, standing 30 cm out of the face
            con.append(sweep(p, [(W - 0.45, 0.15), (W - 0.45, 1.05), (W, 1.05), (W, 0.75), (W - 0.12, 0.75), (W - 0.12, -2.9), (W + 0.12, -3.2), (W - 0.6, -3.25)],
                             lite).paint(concrete(CONC_UP * 1.02, 23, joints=False)))
            con.append(sweep(p, [(BACK - EDGE, -SLAB), (0.0, -SLAB)], tuple(CONC * 0.7)))              # underside of the overhang
        for u in (2.35, 7.95):                            # the white lines
            lines.append(sweep(p, [(u - 0.09, 0.045), (u + 0.09, 0.045)], (0.86, 0.86, 0.84)))
        # the grey metal railing on the kerb
        for h, t in ((1.30, 0.09), (1.05, 0.05), (0.58, 0.05)):
            met.append(sweep(p, [(0.24, h - t), (0.16, h - t), (0.16, h), (0.24, h), (0.24, h - t)], GREY))
        L = p.s[-1]
        for q, w, hh in [(q, 0.10, 1.28) for q in np.arange(0.5, L, 2.4)] + [(q, 0.045, 1.02) for q in np.arange(0.9, L, 0.6)]:
            i = min(np.searchsorted(p.s, q, "right") - 1, len(p.s) - 2)
            f = (q - p.s[i]) / (p.s[i + 1] - p.s[i])
            c0, c1 = p.at(0.2, 0.42), None
            c = c0[i] * (1 - f) + c0[i + 1] * f
            t = c0[i + 1] - c0[i]
            t = t / np.linalg.norm(t) * w / 2
            top = np.array([0, hh - 0.42, 0.0])
            met.append(Mesh(np.array([c - t, c + t, c + t + top, c - t + top]), np.array([[0, 1, 2], [0, 2, 3]]), GREY))
        # lamp posts by the reservoir, the arm over the road
        if kind == "a":
            qs = [np.interp(b, p.b, p.s) for b in np.arange(BG0 + 5.0, BG1 - 1, 6.7)]
        else:
            qs = np.arange(12.0, L - 4, 23.0)
        for q in qs:
            c = [np.array([np.interp(q, p.s, p.at(u, 0)[:, k]) for k in range(3)]) for u in (W - 0.75, W - 1.0, W - 1.8, W - 3.0)]
            up = lambda h: np.array([0, h, 0.0])
            met.append(tube([c[0] + up(0), c[0] + up(4), c[0] + up(7.6), c[1] + up(8.5), c[2] + up(8.95), c[3] + up(9.05)], 0.085, LAMP, seg=5))
            a = c[3] - c[2]
            yaw = -math.atan2(a[2], a[0])
            m = c[3] + up(8.95)
            met.append(box(1.0, 0.18, 0.36, LAMP).R(0, yaw, 0).T(*(float(t) for t in m)))
    return con, met, lines, s_w, arch, n_w


# ── The abutment blocks ──────────────────────────────────────────────────────
def block_face(p, batter, seed, arch_end):
    """The leaning downstream wall of a gravity block under its road, down to the rock."""
    ms = []
    fr = np.linspace(0, 1, 9)
    E = p.P[:, None, :]
    H = np.full(len(p.P), 2.0)
    for _ in range(6):                                    # where the leaning wall meets the ground
        q = p.P - p.n * (batter * H)[:, None]
        g = T(q[:, 0], q[:, 1]) - E0
        H = np.clip(0.5 * H + 0.5 * (p.Y - g), 1.0, 60)
    H = np.convolve(np.pad(H, 2, "edge"), np.ones(5) / 5, "valid") + 5.0
    if arch_end is not None:                              # at the arch it must reach the foot of the arch
        i = 0 if arch_end == 0 else -1
        H[i] = max(H[i], YC - float(foot(BG1 if arch_end == 0 else BG0)) + 8)
    D = SLAB + (H - SLAB)[:, None] * fr[None, :]
    q = E - p.n[:, None, :] * (batter * (D - SLAB))[:, :, None]
    x, z = en2m(q[..., 0], q[..., 1])
    P = np.stack([x, p.Y[:, None] - D, z], -1)
    dn = p.at(-1, 0)[len(P) // 2] - p.at(0, 0)[len(P) // 2]
    base = paint_block(seed)

    def fn(v):
        c = base(v)
        # the vertical joints between its blocks
        e, n = v[:, 0] * CS + v[:, 2] * SN, v[:, 0] * SN - v[:, 2] * CS
        d = np.hypot(e[:, None] - p.P[None, :, 0], n[:, None] - p.P[None, :, 1])
        s = p.s[d.argmin(1)]
        k = (np.abs((s + 7.2) % 14.4 - 7.2) < 1.0) * 0.45
        return np.clip(c * (1 - k[:, None]) + STAIN * k[:, None], 0, 1)
    ms.append(sheet(P, dn).paint(fn))
    return ms, P


def cheek(b, P, s):
    """The side of a block seen from the arch: between the face of the arch and the leaning wall of the block."""
    y = P[:, 1]
    r0 = np.where(y > YC - GAL, r860(b) + BACK, rd(b, y)) + 1.0
    A = np.stack([ppt(np.full(len(y), b), r0, y), P], 1)
    along = ppt(b + 0.5, 200.0, 0) - ppt(b - 0.5, 200.0, 0)
    return sheet(A, along * s).paint(paint_block(66, CONC * 0.95, 0.6))


def clip_poly(poly, axis, lo, hi):
    out = [np.asarray(p, float) for p in poly]
    for lim, sgn in ((lo, 1), (hi, -1)):
        src, out = out, []
        for i, a in enumerate(src):
            b = src[(i + 1) % len(src)]
            da, db = (a[axis] - lim) * sgn, (b[axis] - lim) * sgn
            if da >= 0:
                out.append(a)
            if (da > 0 > db) or (da < 0 < db):
                out.append(a + (b - a) * da / (da - db))
        if not out:
            return []
    return out


PAVED = []                              # the paved tops: they keep the slabs of the "stone" material


def square(p, W0, rim, y_of, seed, base, up_from=0):
    """The paved top of a block behind its road (rim: the rest of its outline, east/north) and the walls round it."""
    inner = p.P + p.n * W0
    poly = [tuple(q) for q in inner] + [tuple(q) for q in rim]
    ms = []
    es = [q[0] for q in poly]
    for e0 in np.arange(math.floor(min(es) / 6) * 6, max(es), 6.0):
        c = clip_poly(poly, 0, e0, e0 + 6.0)
        c = [q for i, q in enumerate(c) if np.hypot(*(q - c[i - 1])) > 0.02]
        if len(c) < 3:
            continue
        tp, tris = triangulate([(float(a), float(b)) for a, b in c])
        if not len(tris):
            continue
        x, z = en2m(tp[:, 0], tp[:, 1])
        PAVED.append(orient(Mesh(np.stack([x, y_of(tp[:, 0]) + 0.15, z], 1), tris, tuple(base)), (0, 1, 0))
                  .paint(lambda v: np.clip(np.outer(1 + 0.16 * (fbm(v, 0.08, seed, 3) - 0.5) + 0.06 * (noise3(v, 0.7, seed + 2) - 0.5), base), 0, 1)))
    R = np.array([inner[-1]] + [tuple(q) for q in rim] + [inner[0]])
    c = np.mean(poly, axis=0)
    lite = tuple(np.clip(CONC_UP * 1.03, 0, 1))
    for (a, b) in zip(R[:-1], R[1:]):
        L = float(np.hypot(*(b - a)))
        if L < 0.5:
            continue
        t = np.linspace(0, 1, max(2, int(L / 3.5) + 1))[:, None]
        q = a + (b - a) * t
        n = np.array([(b - a)[1], -(b - a)[0]]) / L
        if n @ ((a + b) / 2 - c) < 0:
            n = -n
        g = T(q[:, 0] + n[0] * 2, q[:, 1] + n[1] * 2) - E0
        yt = y_of(q[:, 0]) + 0.15
        lake = g < YLIP - 2.5
        yb = np.minimum(np.where(lake, g - 22, g - 2.5), yt - 1.0)
        x, z = en2m(q[:, 0], q[:, 1])
        o = np.array(en2m(*n))
        out = np.array([o[0], 0, o[1]])
        ms.append(sheet(np.stack([np.stack([x, yb, z], -1), np.stack([x, (yb + yt) / 2, z], -1), np.stack([x, yt, z], -1)], 1), out)
                  .paint(paint_block(seed + 30, CONC_UP, 0.5)))
        if (yt - g).mean() > 1.2:                         # a parapet where it stands over the ground or the water
            xi, zi = en2m(q[:, 0] - n[0] * 0.4, q[:, 1] - n[1] * 0.4)
            A, B = np.stack([x, yt, z], -1), np.stack([xi, yt, zi], -1)
            h = np.array([0, 0.95, 0])
            ms += [sheet(np.stack([A, A + h], 1), out, lite), sheet(np.stack([B, B + h], 1), -out, lite),
                   sheet(np.stack([A + h, B + h], 1), (0, 1, 0), lite)]
    return ms


def house(e, n, w, d, h, ang, wall, roof, eave=0.4, glass=None, doors=3):
    """A small flat-roofed building: walls, roof slab with eaves, a band of windows. ang = its long side from east."""
    y = float(min(T(e + a, n + b) for a in (-w / 3, w / 3) for b in (-d / 3, d / 3))) - E0
    yp = max(y, 0)
    ms = [box(w, h + 1.5, d, wall).T(0, -1.5, 0), box(w + 2 * eave, 0.35, d + 2 * eave, roof).T(0, h, 0)]
    gl = []
    for s in (-1, 1):
        for i in range(doors):
            gl.append(box(w / doors * 0.55, h * 0.42, 0.12, (0.10, 0.12, 0.13)).T((i + 0.5) * w / doors - w / 2, h * 0.38, s * (d / 2 + 0.02)))
    x, z = en2m(e, n)
    yaw = math.radians(ang) + math.atan2(-SN, CS) * -1
    t = np.array(en2m(math.cos(math.radians(ang)), math.sin(math.radians(ang))))
    yaw = -math.atan2(t[1], t[0])
    for m in ms + gl:
        m.R(0, yaw, 0).T(float(x), yp, float(z))
    if glass is not None:
        glass += gl
        return ms
    return ms + gl


def abutments(s_w, n_w, glass):
    ms = []
    fs, Ps = block_face(s_w, 0.22, 61, -1)
    fn_, Pn = block_face(n_w, 0.30, 63, 0)
    ms += fs + fn_
    ms.append(cheek(BG0, Ps[-1], 1))
    ms.append(cheek(BG1, Pn[0], -1))
    # squares: the outline of the orthophoto, from the far end of the road round to the arch
    rn = [(57.7, 193.6), (33.5, 206.0), (11.1, 213.8), (-23.6, 213.0), (-19.5, 190.0), (-13.3, 167.4), (-19.0, 152.0)]
    rs = [(40.0, -172.0), (48.9, -182.6), (54.0, -201.8), (55.3, -215.0), (81.0, -225.5), (104.0, -227.5), (124.4, -221.0), (139.8, -206.5)]
    ms += square(n_w, 8.3, rn, y_plaza_n, 81, PAVE)
    # the south path runs towards the arch: its rim starts at the arch
    ms += square(s_w, 8.3, rs, y_plaza_s, 83, PAVE)
    ms += house(27.0, 200.5, 20.0, 8.0, 3.6, -20, (0.82, 0.81, 0.78), (0.70, 0.69, 0.66), 0.8, glass, 6)
    ms += house(4.6, 201.5, 11.0, 6.5, 3.4, 75, (0.80, 0.77, 0.72), (0.50, 0.33, 0.26), 0.5, glass, 3)
    ms += house(-8.0, 163.0, 4.5, 3.0, 2.7, 60, (0.78, 0.77, 0.73), (0.66, 0.65, 0.62), 0.25, glass, 1)
    ms += house(94.4, -217.0, 16.0, 7.0, 3.2, -8, (0.84, 0.83, 0.80), (0.60, 0.60, 0.58), 0.3, glass, 5)
    ms += house(53.0, -170.5, 5.0, 3.2, 2.7, -35, (0.80, 0.79, 0.75), (0.66, 0.65, 0.62), 0.25, glass, 1)
    # the concrete pillar that stands in the south square, on its round base
    x, z = en2m(100.0, -193.0)
    y = float(y_plaza_s(100.0)) + 0.15
    ms.append(cyl(5.0, 5.0, 0.35, tuple(WALK * 0.95), seg=24).T(float(x), y, float(z)))
    P = [(-1.5, 0), (1.5, 0), (1.0, 14.0), (-0.2, 14.8)]
    tp, tr = triangulate(P)
    for s in (-1, 1):
        ms.append(orient(Mesh(np.stack([tp[:, 0], tp[:, 1], np.full(len(tp), s * 0.55)], 1), tr, tuple(CONC * 0.8)), (0, 0, s))
                  .R(0, 0.6, 0).T(float(x), y + 0.3, float(z)))
    for i in range(4):
        (a, b), (c, d) = P[i], P[(i + 1) % 4]
        q = np.array([[[a, b, -0.55], [a, b, 0.55]], [[c, d, -0.55], [c, d, 0.55]]], float)
        ms.append(sheet(q, (d - b, -(c - a), 0), tuple(CONC * 0.74)).R(0, 0.6, 0).T(float(x), y + 0.3, float(z)))
    return ms


# ── Intakes on the reservoir side ────────────────────────────────────────────
RED = (0.45, 0.20, 0.14)


def intake(b, along, outw, met, hoists):
    """A valve platform standing out over the water on two side walls, and the rusty frames of its screens."""
    ms = []
    h = math.degrees(along / 2 / 218)
    r = float(r860(b)) + EDGE + DECK
    y1 = YC + 0.15
    con = concrete(CONC_UP * 1.02, 24, joints=False)
    ms.append(pbox(b - h, b + h, r - 0.1, r + outw, y1 - 5.2, y1, tuple(CONC_UP), 0.6).paint(con))
    for r0, r1, b0, b1 in ((r + outw - 0.35, r + outw, b - h, b + h), (r, r + outw, b - h, b - h + 0.1), (r, r + outw, b + h - 0.1, b + h)):
        ms.append(pbox(b0, b1, r0, r1, y1, y1 + 0.95, tuple(np.clip(CONC_UP * 1.05, 0, 1)), 0.6))
    yb = YLIP - 38
    o = float(r860(b))
    pts = [(float(ru(b, y)) - o - 0.5, y) for y in np.linspace(yb, y1 - 5.2, 6)]
    pts += [(r - o + outw * 0.95, y1 - 5.2), (r - o + outw * 0.95 + 4.0, YLIP - 22), (float(ru(b, yb)) - o + outw * 0.55, yb)]
    for s in (-1, 1):
        ms.append(plate(b + s * (h - 0.13), 0.45, pts, tuple(CONC_UP)).paint(con))
    # the frames: posts leaning like the face, and cross bars
    ys = np.arange(YLIP - 24, y1 - 5.0, 3.2)
    lean = lambda y: r + outw * 0.9 + 4.0 * np.clip((y1 - 5.2 - y) / 22, 0, 1)
    for k in np.linspace(-0.62, 0.62, 5):
        met.append(tube([ppt(b + k * h, lean(y), y) for y in (ys[0], YLIP - 12, y1 - 5.2)], 0.13, RED, seg=4))
    for y in ys:
        met.append(tube([ppt(b + k * h, lean(y) + 0.1, y) for k in (-0.66, 0.0, 0.66)], 0.10, RED, seg=4))
    if hoists:                                            # the two hoists, white cylinders leaning back, and their cabinets
        for k in (-0.35, 0.25):
            p0, p1 = ppt(b + k * h, r + outw * 0.62, y1), ppt(b + k * h, r + outw * 0.62 - 1.2, y1 + 5.4)
            met.append(tube([p0, p1], 0.36, (0.80, 0.82, 0.84), seg=10))
        for k in (-0.05, 0.6):
            x, y, z = ppt(b + k * h, r + outw * 0.4, y1)
            ms.append(box(1.3, 1.4, 1.1, (0.62, 0.70, 0.76)).T(float(x), float(y), float(z)))
    else:
        x, y, z = ppt(b, r + outw * 0.5, y1)
        ms.append(box(1.6, 1.8, 1.2, (0.66, 0.70, 0.72)).T(float(x), float(y), float(z)))
    return ms


# ── The foot: outlets, valve house, chutes, the walls of the pool and its weir ───────────────────────────────
def ribbon(pts, w, y_top, y_bot, col, seed, dy=None):
    """A wall w metres thick along a line (east, north), its top at y_top (number or one per point)."""
    P = np.asarray(pts, float)
    yt, yb = np.broadcast_to(y_top, len(P)).astype(float), np.broadcast_to(y_bot, len(P)).astype(float)
    p = Path_(P, yt)
    ms = []
    k = len(P) // 2
    A, B = p.at(-w / 2, 0), p.at(w / 2, 0)
    lo = lambda Q: np.stack([Q[:, 0], yb, Q[:, 2]], 1)
    across = (B - A)[k]
    ms.append(sheet(np.stack([A, B], 1), (0, 1, 0), tuple(np.clip(np.asarray(col) * 1.06, 0, 1))))
    ms.append(sheet(np.stack([lo(A), (A + lo(A)) / 2, A], 1), -across, col))
    ms.append(sheet(np.stack([lo(B), (B + lo(B)) / 2, B], 1), across, col))
    for i, j in ((0, 1), (-1, -2)):
        ms.append(sheet(np.array([[lo(A)[i], A[i]], [lo(B)[i], B[i]]]), A[i] - A[j], col))
    return merge(ms).paint(paint_block(seed, col, 0.6))


def works(met):
    ms = []
    gc = tuple(CONC * 0.92)
    # bottom outlets: a portal with its hood and two round valves, just over the pool
    b, y0 = 260.4, 0.5
    rf = float(rd(b, y0 + 5))
    hw = 1.45
    ms.append(pbox(b - hw, b + hw, rf - 5.5, rf + 2, y0 - 5, y0 + 1.6, gc).paint(paint_block(91, CONC * 0.9)))
    for s in (-1, 1):
        ms.append(pbox(b + s * hw - 0.17, b + s * hw + 0.17, rf - 5.0, rf + 2, y0 + 1.6, y0 + 10.5, gc).paint(paint_block(92, CONC * 0.9)))
    ms.append(pbox(b - hw - 0.35, b + hw + 0.35, rf - 5.6, rf + 2, y0 + 10.5, y0 + 11.7, tuple(CONC)))
    ms.append(pbox(b - hw, b + hw, rf - 3.2, rf + 2, y0 + 8.4, y0 + 10.5, tuple(CONC * 0.85)))
    ms.append(pbox(b - hw, b + hw, rf - 1.6, rf + 2, y0 + 1.6, y0 + 8.4, tuple(STAIN * 0.8)))
    d = toward_centre(b)
    for k in (-0.68, 0.68):
        c = ppt(b + k, rf - 1.6, y0 + 4.4)
        met.append(tube([c, c + d * 1.9], 1.75, (0.20, 0.20, 0.20), seg=16))
        met.append(tube([c + d * 1.9, c + d * 2.2], 1.95, (0.36, 0.35, 0.33), seg=16))
    # the valve house of the south side, on its platform, with the two penstocks that come out of the arch
    e, n = b_en(232.3, 181.0)
    yh = float(T(e, n)) - E0
    ms.append(pbox(230.2, 234.4, 175.5, 196.0, yh - 5.0, yh + 0.4, gc).paint(paint_block(93, CONC * 0.92)))
    ms.append(pbox(231.0, 233.8, 184.0, 191.5, yh + 0.4, yh + 5.2, (0.80, 0.79, 0.75)))
    ms.append(pbox(230.8, 234.0, 183.5, 192.0, yh + 5.2, yh + 5.6, (0.60, 0.59, 0.57)))
    for k in (231.6, 232.4, 233.2):
        ms.append(pbox(k - 0.24, k + 0.24, 183.85, 184.1, yh + 1.8, yh + 3.9, (0.13, 0.15, 0.16)))
    # the chutes: three curved walls that end high over the river, their floor, and the apron below
    line = resample([(57.0, -39.5), (61.0, -35.0), (66.5, -30.5), (73.0, -26.8), (80.0, -24.0)], 2.5)
    pa = Path_(line, np.zeros(len(line)))
    s = pa.s / pa.s[-1]
    top = 781.0 - E0 - 6.5 * s
    g = lambda q: T(q[:, 0], q[:, 1]) - E0 - 3.0
    for k, u in enumerate((3.6, 0.0, -3.6)):
        q = line + pa.n * u
        ms.append(ribbon(q, 0.8, top, np.minimum(g(q), top - 3), CONC * 0.95, 95 + k))
    for u in (1.8, -1.8):
        q = line + pa.n * u
        ms.append(ribbon(q, 2.8, top - 1.9, np.minimum(g(q), top - 4), CONC * 0.72, 98))
    a, bb = np.array([(80.5, -19.5), (92.0, -14.0)]), np.array([(83.5, -28.5), (97.5, -21.5)])
    t = np.linspace(0, 1, 5)[:, None]
    A, B = a[0] + (a[1] - a[0]) * t, bb[0] + (bb[1] - bb[0]) * t
    ya, yb = 767.5 - E0 - 14.0 * t[:, 0], 768.5 - E0 - 15.0 * t[:, 0]
    pA = np.stack([en2m(*A.T)[0], ya, en2m(*A.T)[1]], -1)
    pB = np.stack([en2m(*B.T)[0], yb, en2m(*B.T)[1]], -1)
    ms.append(sheet(np.stack([pA, pA * .67 + pB * .33, pA * .33 + pB * .67, pB], 1), (0, 1, 0)).paint(paint_block(101, CONC * 0.86, 1.0)))
    ms.append(ribbon(A, 0.8, ya + 1.6, ya - 7, CONC, 102))
    ms.append(ribbon(B, 0.8, yb + 1.6, yb - 7, CONC, 103))
    # the walls of the pool (orthophoto) and the weir that closes it
    sw = resample([(-13.0, -34.0), (3.4, -27.4), (26.4, -18.4), (52.0, -7.0), (64.8, -3.0), (77.6, -7.0), (93.0, -10.7), (109.7, -21.5)], 5)
    ms.append(ribbon(sw, 1.6, 761.0 - E0, 748.0 - E0, CONC * 0.95, 104))
    nw = resample([(-9.0, 40.0), (-3.0, 27.0), (3.3, 15.0), (8.0, 10.5), (13.5, 8.7), (24.0, 11.0), (45.0, 21.0), (70.0, 34.0)], 4)
    ms.append(ribbon(nw, 1.8, 759.0 - E0, 748.0 - E0, CONC * 0.98, 105))
    wr = np.array([(65.5, -2.0), (69.0, 9.0), (72.5, 20.0), (76.0, 33.0)])
    ms.append(ribbon(wr, 3.0, 757.1 - E0, 748.0 - E0, CONC * 0.80, 106))
    x, z = en2m(64.8, -3.0)
    ms.append(cyl(2.6, 2.6, 14.4, tuple(CONC * 0.98), seg=16).T(float(x), 748.0 - E0, float(z)))
    # the ribbed lining of the north bank, over the pool
    U, V = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 9), indexing="ij")
    c = np.array([(-13.0, 66.0), (17.0, 70.0), (16.0, 45.0), (-7.0, 44.0)])
    q = (c[0] * ((1 - U) * (1 - V))[..., None] + c[1] * (U * (1 - V))[..., None] + c[2] * (U * V)[..., None] + c[3] * ((1 - U) * V)[..., None])
    Y = T(q[..., 0], q[..., 1]) - E0
    Y = (Y + np.roll(Y, 1, 0) + np.roll(Y, -1, 0)) / 3 if False else Y
    x, z = en2m(q[..., 0], q[..., 1])
    edge = np.zeros(U.shape, bool)
    edge[0], edge[-1], edge[:, 0], edge[:, -1] = True, True, True, True
    ms.append(sheet(np.stack([x, Y + np.where(edge, -1.5, 0.7), z], -1), (0, 1, 0)).paint(paint_block(107, CONC * 0.92, 0.9)))
    for i in range(1, 12, 2):
        pt = np.stack([x[i], Y[i] + 0.95, z[i]], -1)[1:-1]
        ms.append(tube(list(pt), 0.4, tuple(CONC * 0.75), seg=4))
    return ms


def footprint():
    """Seen from above: the arch, its blocks and squares."""
    a0, a1 = b_en(BG0, r860(BG0) + EDGE), b_en(BG1, r860(BG1) + EDGE)
    del a0, a1
    pts = [tuple(b_en(b, ru_top(b) + 8)) for b in bspan(BG0, BG1, 4.0)]
    pts += [(-19, 152), (-13.3, 167.4), (-23.6, 213), (11.1, 213.8), (57.7, 193.6), (57.5, 181.5), (49, 170), (31, 160), (16, 146)]
    # downstream: the lined bank, the pool with its walls, the weir and the chutes (no trees or rocks in them)
    pts += [tuple(b_en(b, 178)) for b in (306, 298, 292)] + [(20, 70), (20, 40), (46, 24), (74, 37), (80, 34), (72, 2), (100, -8),
            (113, -21), (99, -26), (74, -34), (57, -47), (40, -60), (22, -80), (28, -98)]
    pts += [tuple(b_en(b, 180)) for b in (228, 220, 212)]
    pts += [(87, -167), (127, -184), (139.8, -206.5), (124.4, -221), (104, -227.5), (81, -225.5), (55.3, -215), (54, -201.8), (40, -172)]
    out = []
    for e, n in pts:
        x, z = en2m(e, n)
        out.append([round(float(x), 1), round(float(z), 1)])
    return out


def dam_sections(s_w, n_w):
    """Foot, crest and shore along the dam, for tools/terrain.py ("terrain_dam")."""
    out = []

    def add(*qs):
        out.append([[round(float(c), 1) for c in en2m(*q)] for q in qs])
    H = lambda p, i, bat: next(h for h in np.arange(1.0, 70, 0.5)
                               if float(T(*(p.P[i] - p.n[i] * bat * h))) - E0 >= p.Y[i] - h or h > 69)
    for i in range(0, len(s_w.P), 3):
        low = float(T(*(s_w.P[i] - s_w.n[i] * 12.0))) - E0 < s_w.Y[i] - 2      # the ramp starts about 10 m off the wing
        add(s_w.P[i] - s_w.n[i] * (12.0 if low else 2.7), s_w.P[i] + s_w.n[i] * 4.0, s_w.P[i] + s_w.n[i] * 4.0)
    for b in bspan(BG0, BG1, 2.0):
        yt, yf = float(zoc_top(b)), float(foot(b))
        mid = float(np.clip((float(rd(b, yf) - r860(b)) + 11.1) / 2, 2.0, 4.0))     # half way through the dam
        add(b_en(b, float(rd(b, yt)) - 1.3 - 0.42 * (yt - yf) - 3.0), b_en(b, float(r860(b)) + mid), b_en(b, float(r860(b)) + 30.0))   # the step stays inside the dam
    for i in range(0, len(n_w.P), 3):
        add(n_w.P[i] - n_w.n[i] * (0.30 * H(n_w, i, 0.30) + 2.5), n_w.P[i] + n_w.n[i] * 2.0, n_w.P[i] + n_w.n[i] * (16.0 if i < 6 else 2.0))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    con, met, lines, s_w, arch, n_w = crest()
    glass = []
    dam = face_down() + face_up() + inside() + plinth() + gallery() + spillway() + con + lines
    ab = abutments(s_w, n_w, glass)
    ink = intake(230.6, 10.5, 9.0, met, True) + intake(254.6, 12.5, 5.6, met, False)
    wk = works(met)
    con_ = {"material": "hormigon"}
    parts = [("presa", merge(dam), con_), ("estribos", merge(ab), con_), ("tomas", merge(ink), con_),
             ("pie_de_presa", merge(wk), con_), ("plazas", merge(PAVED)),
             ("metal", merge(met), {"material": "steel"}), ("ventanas", merge(glass), {"material": "glass"})]
    tris, size = write_glb(OUT / "model.glb", parts, roughness=0.9,
                           materials={"hormigon": {"roughness": 0.92}, "steel": {"metallic": 0.25, "roughness": 0.55}, "glass": {"metallic": 0.4, "roughness": 0.2}})
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, x {lo[0]:.1f}..{hi[0]:.1f}, y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}")
    print({p[0]: p[1].tris for p in parts})
    fp = footprint()
    mp = OUT / "meta.json"
    meta = json.loads(mp.read_text("utf-8"))
    meta["footprint"], meta["triangles"] = fp, int(tris)
    if "--sections" in sys.argv:                          # once, before tools/terrain.py: they are read off its relief
        meta["terrain_dam"], meta["terrain_lake"] = dam_sections(s_w, n_w), 866.2   # the reservoir in the MDT05
        meta["terrain_cell"] = 4.0
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", "utf-8", newline="\n")
    print("crest:", round(float(s_w.s[-1] + arch.s[-1] + n_w.s[-1])), "m")


if __name__ == "__main__":
    main()
