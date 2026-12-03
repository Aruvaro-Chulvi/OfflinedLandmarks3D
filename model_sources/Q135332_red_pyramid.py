"""
Red Pyramid, Dahshur (Q135332) — Sneferu's North Pyramid, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the third pyramid of king Sneferu (4th Dynasty, begun c. 2590 BC), the first successful
smooth-sided true pyramid. About 4,600 years old: public domain.

What is modelled:
- The pyramid: a true pyramid of 220 m base at the shallow slope of 43°22′ (≈ 104 m to the apex, 105 m in the
  usual figures), drawn as its stepped courses of reddish-grey weathered limestone, because the white Tura casing
  is almost all gone; worn corners, the blunt top.
- The remains of the white casing at the foot of the east face, where it was excavated, and the reconstructed
  pyramidion on its plinth in front of it.
- The entrance on the north face, ~28 m up, with the modern wooden platform and scaffolding that frame it, the
  stone stair with parapets that climbs the debris slope from the plain and the stepped path with its railings on
  the courses above.
- The debris and sand banked against the four faces (higher in the middle of the north face, cleared on the east
  side), the rubble scattered round the base and a low apron of gravelly desert around it.
- The foundations of the mortuary temple on the east side (enclosure, central passage, two halls with pillar
  stumps, the offering place against the face).
- Not modelled: the Bent Pyramid (~2 km south, its own model), the pyramid town, the ventilation pipe, the
  ticket and guard huts, the road and parking.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 39918835 (centroid = origin; its sides lie within 0.2° of the cardinal points; the
  traced outline is 213.5 × 206.3 m, a little inside the published 220 m base because it follows the foot of the
  debris and the worn corners). The entrance: OSM node 5784657553, 79.4 m north and 1.6 m east of the centroid,
  which is where the 43°22′ face reaches 28 m.
- Base 220 m, height 105 m (en.wikipedia), slope 43°22′ (tan 0.9447): the apex comes to 104 m; the top course
  here stops at 103.2 m.
- Debris heights (up to ~13 m in the middle of the north face, 5–9 m elsewhere, ~1 m where the east side was
  excavated), the stair (2.6 m wide between parapets 0.6 m wide and ~0.8 m high), the wooden platform at the
  entrance (~7 × 3 m) and the casing remains (a few courses, ~3–4 m high, ~60 m long) are estimated from
  Commons photographs (±30 %).
- Mortuary temple: its layout from the published plan (Commons "Red Pyramid Temple.png"), its size (~32 × 44 m)
  and wall heights (0.5–2 m) estimated (±40 %).

Axes (docs/MODEL_SPEC.md): +Y up, the north face (with the entrance) faces +Z (heading 0), +X points west, the
east face (temple) is at x = −110. Origin on the ground at the centre of the base.

    python model_sources/Q135332_red_pyramid.py   -> models/Q135332/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, tube, cap, fbm, write_glb  # noqa: E402

# ── Colours ──────────────────────────────────────────────────────────────────
LIME = (0.78, 0.60, 0.47)              # weathered reddish-grey core limestone
LEDGE = (0.79, 0.64, 0.50)             # tops of the courses, with sand on them
ROCK_D = (0.58, 0.46, 0.37)            # foundations below the base
CASING = (0.90, 0.86, 0.76)            # Tura limestone casing (remains)
DEBRIS = (0.77, 0.65, 0.51)            # sand and limestone chips banked on the faces
GRAVEL = (0.80, 0.69, 0.54)            # the desert gravel around
RUBBLE = (0.78, 0.66, 0.52)
STAIR = (0.86, 0.80, 0.68)             # modern limestone stair
WOOD = (0.46, 0.34, 0.23)
METAL = (0.36, 0.30, 0.26)             # brown-painted railings
DARK = (0.06, 0.05, 0.05)
TEMPLE = (0.82, 0.74, 0.61)            # limestone foundations of the temple
MUD = (0.56, 0.43, 0.33)               # mudbrick enclosure

HALF = 110.0                           # half of the 220 m base
TAN = math.tan(math.radians(43 + 22 / 60))
TOP = 103.2


# ── Stepped pyramid (after Q37200) ───────────────────────────────────────────
def courses(total, h_bottom, h_top, jitter, seed):
    r = np.random.default_rng(seed)
    ys, y = [0.0], 0.0
    while y < total - 1e-6:
        t = y / total
        hk = max(0.3, h_bottom + (h_top - h_bottom) * t + r.uniform(-jitter, jitter))
        y = min(total, y + hk)
        if total - y < 0.25:
            y = total
        ys.append(y)
    return ys


def stepped(seed, chamfer=1.6, rough=0.3, ch=(1.05, 0.6), jitter=0.12, found=5.0):
    """Stepped core: one ring per course (8 chamfered corners, each side split in three and worn back unevenly),
    its vertical face and the ledge on top."""
    r = np.random.default_rng(seed)
    ys = courses(TOP, ch[0], ch[1], jitter, seed)
    nc = len(ys) - 1
    rings = []
    for k in range(nc):
        yt = ys[k + 1]
        a = HALF - yt / TAN
        d = r.uniform(0, rough, 4)
        e, n_, w_, s_ = a - d[0], a - d[1], a - d[2], a - d[3]
        c = np.clip(chamfer * (0.5 + r.uniform(0, 1, 4)), 0.15, a * 0.45)
        P = [(e, -s_ + c[0]), (e, n_ - c[1]), (e - c[1], n_), (-w_ + c[2], n_), (-w_, n_ - c[2]), (-w_, -s_ + c[3]),
             (-w_ + c[3], -s_), (e - c[0], -s_)]
        Q = []
        for i in range(len(P)):
            pa, pb = np.array(P[i]), np.array(P[(i + 1) % len(P)])
            L = float(np.hypot(*(pb - pa)))
            Q.append(tuple(pa))
            ns = 3 if L < 36 else int(L / 12)
            ts = (np.arange(1, ns) + r.uniform(-0.3, 0.3, ns - 1)) / ns
            for t in ts:
                q = pa + (pb - pa) * t
                if L > 6:
                    nn = np.array([(pb - pa)[1], -(pb - pa)[0]]) / L
                    q = q - nn * r.uniform(0, rough * 2.5) * (r.random() < 0.65)
                Q.append(tuple(q))
        rings.append(np.array(Q))
    V, F, C = [], [], []
    for k in range(nc):
        yb = -found if k == 0 else ys[k]
        yt = ys[k + 1]
        R = rings[k]
        N = len(R)
        shade = 0.92 + 0.1 * r.random()
        for i in range(N):
            a, b = R[i], R[(i + 1) % N]
            if np.hypot(*(b - a)) < 1e-6:
                continue
            o = len(V)
            pts = [(a[0], yb, a[1]), (b[0], yb, b[1]), (b[0], yt, b[1]), (a[0], yt, a[1])]
            V += pts
            F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
            blk = shade * r.uniform(0.86, 1.12)                     # blocks of other tones
            for q in pts:
                C.append(np.array(ROCK_D) if q[1] < -0.3 else np.array(LIME) * blk)
        if k + 1 < nc:
            # ledge: from this ring in to the next one (rings differ in points: map them by angle round the
            # square, as a fan between the two rings)
            U = rings[k + 1]
            ledge = cap([tuple(q) for q in R], yt, LEDGE, holes=[[tuple(q) for q in U]])
            o = len(V)
            V += [tuple(q) for q in ledge.v]
            F += [tuple(t + o) for t in ledge.f]
            C += [np.array(LEDGE) * shade * r.uniform(0.95, 1.05)] * len(ledge.v)
    m = Mesh(np.array(V), np.array(F), np.array(C))
    tp = cap([tuple(q) for q in rings[-1]], ys[-1], LEDGE)
    return merge([m, tp])


# ── Faces in "square polar" coordinates ──────────────────────────────────────
# face f: outward n, along t; a point at "radius" r and u in [−1, 1] is n·r + t·u·r, so the four faces meet on
# the diagonals. Corners: 0 = NW (+x+z), 1 = SW (+x−z), 2 = SE (−x−z), 3 = NE (−x+z).
FACES = [((0, 1), (1, 0), 3, 0),      # north (+z): u −1 at NE, +1 at NW
         ((1, 0), (0, -1), 0, 1),     # west (+x)
         ((0, -1), (-1, 0), 1, 2),    # south (−z)
         ((-1, 0), (0, 1), 2, 3)]     # east (−x)
CORNER_H = [3.0, 2.5, 2.0, 2.5]       # debris at the corners (m)


def bumps(f, u):
    """Debris height along face f (u in −1..1), without the corner part."""
    g = lambda c, w, h: h * np.exp(-((u - c) / w) ** 2)          # noqa: E731
    if f == 0:      # north: the big bank in the middle the stair crosses, two lower ones
        return g(0.05, 0.38, 10.0) + g(-0.55, 0.18, 3.5) + g(0.6, 0.2, 4.0)
    if f == 1:      # west
        return g(-0.3, 0.3, 6.0) + g(0.35, 0.25, 4.5)
    if f == 2:      # south
        return g(0.0, 0.45, 6.5) + g(-0.6, 0.15, 2.5)
    # east: cleared round the temple and the casing (u ≈ −0.6 .. +0.3), banks at the ends
    return g(-0.85, 0.12, 3.5) + g(0.65, 0.2, 5.5) - 1.6 * np.exp(-((u + 0.15) / 0.45) ** 4)


def debris_h(f, u):
    _, _, ca, cb = FACES[f]
    base = CORNER_H[ca] + (CORNER_H[cb] - CORNER_H[ca]) * (u + 1) / 2
    return np.maximum(0.6, base + bumps(f, u) * (1 - u ** 2) ** 0.5)


def debris_reach(H):
    return 1.6 * H + 4.0                # how far out beyond the base line the bank runs


ROWS = np.array([0.0, 0.08, 0.2, 0.36, 0.55, 0.75, 1.0])


def debris_profile(H, t):
    """(r, y) on the bank at parameter t (0 = buried in the face at y = H, 1 = its foot on the plain)."""
    r0 = HALF - H / TAN - 1.2
    r1 = HALF + debris_reach(H)
    return r0 + t * (r1 - r0), H * (1 - t) ** 1.4 + 0.05


def to_xz(f, u, r):
    n, t, _, _ = FACES[f]
    return n[0] * r + t[0] * u * r, n[1] * r + t[1] * u * r


def from_xz(x, z):
    """(face, u, r) of a point."""
    r = max(abs(x), abs(z))
    if abs(z) >= abs(x):
        f = 0 if z > 0 else 2
    else:
        f = 1 if x > 0 else 3
    n, t, _, _ = FACES[f]
    u = (t[0] * x + t[1] * z) / r
    return f, u, r


def surface_y(x, z):
    """Height of the debris bank / apron at a point outside the pyramid (approximate, for placing things)."""
    f, u, r = from_xz(x, z)
    H = float(debris_h(f, u))
    r0, _ = debris_profile(H, 0)
    r1, _ = debris_profile(H, 1)
    if r >= r1:
        return 0.05
    t = np.clip((r - r0) / (r1 - r0), 0, 1)
    y_bank = H * (1 - t) ** 1.4 + 0.05
    y_face = (HALF - r) * TAN
    return max(y_bank, y_face)


def ground_rings():
    """The debris banks on the four faces and the gravel apron round them, as one height field."""
    nu = 44
    V, F, C = [], [], []
    seed_r = np.random.default_rng(5)
    for f in range(4):
        us = np.linspace(-1, 1, nu + 1)
        H = debris_h(f, us)
        rows = []
        for t in ROWS:
            r, y = debris_profile(H, t)
            rows.append((r, y, np.where(t < 1, DEBRIS, GRAVEL)))
        foot = rows[-1][0]
        jag = 1 + 0.06 * np.sin(us * 7 + f) + 0.04 * seed_r.uniform(-1, 1, nu + 1)
        jag[0] = jag[-1] = 1.0
        for dr, y in ((6, 0.12), (12, 0.06), (16, -0.4), (18.0, -5.0)):
            rows.append((foot + dr * jag, np.full(nu + 1, y), GRAVEL))
        o = len(V)
        for j, (r, y, c) in enumerate(rows):
            r = np.broadcast_to(r, us.shape)
            y = np.broadcast_to(y, us.shape).copy()
            if 0 < j < len(ROWS) + 2:
                pts = np.stack([*to_xz(f, us, r)], 1)
                y = y + (fbm(np.stack([pts[:, 0], np.zeros(len(us)), pts[:, 1]], 1), 0.12, 3, 2) - 0.5) * \
                    (1.2 if j < len(ROWS) - 1 else 0.3)
            x, z = to_xz(f, us, r)
            for i in range(nu + 1):
                V.append((x[i], y[i], z[i]))
                C.append(c)
        W = nu + 1
        for j in range(len(rows) - 1):
            for i in range(nu):
                a = o + j * W + i
                F += [(a, a + 1, a + W + 1), (a, a + W + 1, a + W)]
    m = Mesh(np.array(V), np.array(F), np.array(C, float))
    # wind every triangle facing up (or outwards on the steep skirt)
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nrm = np.cross(b - a, c - a)
    ctr = (a + b + c) / 3
    out = nrm[:, 1] + 0.01 * (nrm[:, 0] * ctr[:, 0] + nrm[:, 2] * ctr[:, 2]) / (np.hypot(ctr[:, 0], ctr[:, 2]) + 1)
    flip = out < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def rubble(n, seed):
    r = np.random.default_rng(seed)
    ms = []
    while len(ms) < n:
        f = int(r.integers(0, 4))
        u = r.uniform(-0.95, 0.95)
        H = float(debris_h(f, u))
        t = r.uniform(0.15, 1.6)
        r0, _ = debris_profile(H, 0)
        r1, _ = debris_profile(H, 1)
        rr = r0 + t * (r1 - r0)
        x, z = to_xz(f, u, rr)
        if f == 0 and abs(x + 1.6) < 3.5:               # keep the stair clear
            continue
        if f == 3 and -148 < x < -105 and -40 < z < 30:  # and the temple
            continue
        y = surface_y(x, z)
        s = r.uniform(0.6, 1.8) * (1.4 if t < 1 else 1.0)
        ms.append(box(s * r.uniform(0.9, 1.6), s * r.uniform(0.5, 0.8), s, RUBBLE)
                  .R(r.uniform(-0.3, 0.3), r.uniform(0, math.pi), r.uniform(-0.3, 0.3)).T(x, y - 0.25 * s, z))
    return merge(ms)


# ── North entrance: stair, railings, wooden platform and scaffold ────────────
XS = -1.6                              # centre line of the stair and the entrance (OSM node 5784657553)
YE = 28.0                              # sill of the entrance


def face_z(y):
    return HALF - y / TAN


def entrance():
    ms = []
    # stair: march from the foot of the bank towards the face
    z_foot = HALF + debris_reach(float(debris_h(0, XS / HALF))) + 2.0
    z_plat = face_z(YE - 0.4)
    steps, z = [], z_foot
    y_last = 0.0
    while z > z_plat + 0.3:
        s = max(surface_y(XS, z), surface_y(XS - 1.3, z), surface_y(XS + 1.3, z))
        top = max(y_last, s + 0.25)
        steps.append((z, top, s))
        y_last = top
        z -= 0.6
    railings_l, railings_r = [], []
    for (z, top, s) in steps:
        on_face = (HALF - z) * TAN > s - 0.3 - 1e-6 and z < HALF
        c = STAIR if not on_face else (0.80, 0.68, 0.53)
        ms.append(box(2.6, top - (s - 1.6), 0.62, c).T(XS, s - 1.6, z))
        if not on_face:                                  # parapets on the bank
            for sx in (-1, 1):
                ms.append(box(0.6, top + 0.8 - (s - 1.6), 0.62, STAIR).T(XS + sx * 1.6, s - 1.6, z))
        else:
            railings_l.append((XS - 1.2, top + 1.0, z))
            railings_r.append((XS + 1.2, top + 1.0, z))
    for rail in (railings_l, railings_r):
        if len(rail) > 1:
            pts = rail[::2] if (len(rail) - 1) % 2 == 0 else rail[::2] + [rail[-1]]
            ms.append(tube(pts, 0.05, METAL, seg=4))
            for p in rail[::4]:
                ms.append(box(0.08, 1.0, 0.08, METAL).T(p[0], p[1] - 1.0, p[2]))
    # the dark mouth of the descending passage, set into the face
    zf = face_z(YE + 1.0)
    ms.append(box(1.6, 1.9, 4.0, DARK).T(XS, YE - 0.1, zf - 1.6))
    ms.append(box(4.0, 0.5, 2.0, CASING).T(XS, YE + 2.0, zf - 0.6))            # lintel of fresher stone
    # wooden platform (~7 × 3 m) on posts, with a rail
    z0, z1 = face_z(YE), face_z(YE) + 3.2
    ms.append(box(7.0, 0.3, z1 - z0 + 1.0, WOOD).T(XS, YE - 0.3, (z0 + z1) / 2 - 0.5))
    for px in (-3.3, 0.0, 3.3):
        yb = (HALF - z1) * TAN - 1.0
        ms.append(box(0.22, YE - 0.3 - yb, 0.22, WOOD).T(XS + px, yb, z1 - 0.2))
    ms.append(tube([(XS - 3.5, YE + 1.0, z1 - 0.1), (XS - 1.6, YE + 1.0, z1 - 0.1)], 0.05, METAL, seg=4))
    ms.append(tube([(XS + 1.6, YE + 1.0, z1 - 0.1), (XS + 3.5, YE + 1.0, z1 - 0.1)], 0.05, METAL, seg=4))
    for sx in (-1, 1):
        ms.append(tube([(XS + sx * 3.5, YE + 1.0, z1 - 0.1), (XS + sx * 3.5, YE + 1.0, z0)], 0.05, METAL, seg=4))
    # scaffold above the entrance: posts at the front, rafters back to the face, cross beams, braces
    ytop = YE + 6.0
    zr = face_z(ytop)
    for px in (-3.3, -1.1, 1.1, 3.3):
        ms.append(box(0.2, ytop - YE, 0.2, WOOD).T(XS + px, YE, z1 - 0.2))
        ms.append(tube([(XS + px, ytop, z1 - 0.2), (XS + px, ytop, zr)], 0.11, WOOD, seg=4))
        ms.append(tube([(XS + px, YE + 0.2, z1 - 0.2), (XS + px, ytop - 0.2, (z1 + zr) / 2)], 0.07, WOOD, seg=4))
    for yy in (YE + 3.0, ytop):
        ms.append(box(7.2, 0.2, 0.2, WOOD).T(XS, yy, z1 - 0.2))
    for zz in (zr + 1.5, (zr + z1) / 2):
        ms.append(box(7.2, 0.2, 0.2, WOOD).T(XS, ytop + 0.1, zz))
    # the planks on top of the frame (a roof over the platform)
    ms.append(box(7.0, 0.12, z1 - zr - 0.5, (0.52, 0.40, 0.28)).T(XS, ytop + 0.3, (z1 + zr) / 2 + 0.2))
    return merge(ms)


# ── East side: casing remains, pyramidion, mortuary temple ───────────────────
def casing_east():
    """A few courses of the smooth white casing at the foot of the east face, with a ragged top."""
    r = np.random.default_rng(9)
    ms = []
    za = -52.0
    while za < 14.0:
        L = r.uniform(4.0, 9.0)
        zb = min(14.0, za + L)
        yt = r.uniform(1.6, 3.8)
        # section in (w out from the centre, y): the outer sloped face on the true plane, the top, the back
        sec = [(HALF + 0.15, -2.0), (HALF - yt / TAN + 0.15, yt), (HALF - yt / TAN - 1.4, yt), (HALF - 2.5, -2.0)]
        ms.append(prism_x(sec, za, zb, CASING))
        za = zb + r.uniform(0.0, 3.0) * (r.random() < 0.4)
    return merge(ms)


def prism_x(sec, za, zb, c):
    """A prism on the east face (x = −w), its section [(w, y)] swept along z from za to zb."""
    n = len(sec)
    V, F = [], []
    for z in (za, zb):
        V += [(-w, y, z) for (w, y) in sec]
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    for k in range(1, n - 1):
        F += [(0, k + 1, k), (n, n + k, n + k + 1)]
    m = Mesh(V, F, c)
    a, b, cc = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nrm = np.cross(b - a, cc - a)
    flip = np.einsum("ij,ij->i", nrm, (a + b + cc) / 3 - m.v.mean(0)) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def pyramidion():
    """The reconstructed capstone on a plinth of white blocks in front of the casing (position estimated)."""
    x, z = -119.0, -30.0
    plinth = box(2.0, 1.5, 2.0, CASING).T(x, -0.5, z)
    b = 0.95
    V = [(-b, 0, -b), (b, 0, -b), (b, 0, b), (-b, 0, b), (0, 1.35, 0)]
    F = [(0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0), (0, 1, 2), (0, 2, 3)]
    m = Mesh([V[i] for tri in F for i in tri], np.arange(18).reshape(6, 3), (0.88, 0.83, 0.74))
    a, bb, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nrm = np.cross(bb - a, c - a)
    flip = np.einsum("ij,ij->i", nrm, (a + bb + c) / 3 - np.array([0, 0.4, 0])) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return merge([plinth, m.T(x, 1.0, z), box(2.3, 0.3, 2.3, CASING).T(x, 0.7, z)])


def wall_run(pts, thick, lo, hi, c, seed, seg=4.0, found=1.5):
    """Ruined wall along a polyline: pieces of random height."""
    r = np.random.default_rng(seed)
    ms = []
    for i in range(len(pts) - 1):
        a, b = np.array(pts[i], float), np.array(pts[i + 1], float)
        L = float(np.hypot(*(b - a)))
        n = max(1, int(round(L / seg)))
        d = (b - a) / L
        ang = math.atan2(-d[1], d[0])
        for j in range(n):
            if r.random() < 0.12:
                continue                                 # a gap
            m = a + d * L * (j + 0.5) / n
            h = r.uniform(lo, hi)
            ms.append(box(L / n + 0.25, h + found, thick, c).R(0, ang, 0).T(m[0], -found, m[1]))
    return ms


def temple():
    """Foundations of the mortuary temple against the middle of the east face (layout after the published plan,
    size estimated): mudbrick enclosure, a limestone core with two halls either side of the central passage that
    leads to the false door / offering place at the foot of the pyramid."""
    ms = []
    xf = -HALF - 1.0                     # against the casing line
    xe = xf - 32.0
    zn, zs = 22.0, -22.0
    # floor of packed limestone chips
    ms.append(cap([(xf, zn), (xe, zn), (xe, zs), (xf, zs)], 0.08, (0.84, 0.77, 0.64)))
    ms += wall_run([(xf, zn), (xe, zn), (xe, 2.2)], 2.4, 0.6, 1.8, MUD, 1)
    ms += wall_run([(xe, -2.2), (xe, zs), (xf, zs)], 2.4, 0.6, 1.8, MUD, 2)
    # the two halls (north and south of the passage), with their inner walls
    for sgn, seed in ((1, 3), (-1, 5)):
        z_in, z_out = sgn * 3.5, sgn * 17.0
        ring = [(xf - 6, z_in), (xe + 5, z_in), (xe + 5, z_out), (xf - 6, z_out), (xf - 6, z_in)]
        ms += wall_run(ring, 1.4, 0.4, 1.4, TEMPLE, seed, seg=3.0)
        # pillar stumps, two rows
        r = np.random.default_rng(seed + 10)
        for i in range(4):
            for zz in (sgn * 8.0, sgn * 12.5):
                ms.append(box(1.1, r.uniform(0.3, 1.2) + 0.5, 1.1, TEMPLE).T(xf - 10 - i * 4.5, -0.5, zz))
    # central passage walls and the offering place (a slab and a stela base) against the pyramid
    ms += wall_run([(xe, 2.2), (xf - 2, 2.2)], 1.2, 0.5, 1.2, TEMPLE, 7)
    ms += wall_run([(xe, -2.2), (xf - 2, -2.2)], 1.2, 0.5, 1.2, TEMPLE, 8)
    ms.append(box(3.0, 0.6, 3.0, (0.74, 0.70, 0.64)).T(xf - 1.5, -0.2, 0.0))
    ms.append(box(0.9, 2.2, 2.2, CASING).T(xf - 0.2, -0.2, 0.0))
    return merge(ms)


# ── Build ────────────────────────────────────────────────────────────────────
def build():
    pyr = stepped(1)
    # colour: lower courses redder and patchier, the top a little lighter and greyer; a hint of the courses
    v = pyr.v
    hgt = np.clip(v[:, 1] / TOP, 0, 1)
    tone = np.stack([1.0 - 0.06 * hgt, 1.0 - 0.01 * hgt, 1.0 + 0.04 * hgt], 1)
    patch = 0.86 + 0.22 * fbm(v, 0.02, 19, 3)
    keep = v[:, 1] > -0.3
    pyr.c = np.where(keep[:, None], np.clip(pyr.c * tone * patch[:, None], 0, 1), pyr.c)
    gr = ground_rings()
    gr.c = np.clip(gr.c * (0.9 + 0.16 * fbm(gr.v, 0.05, 23, 3))[:, None], 0, 1)
    return [("pyramid", pyr), ("debris", gr), ("rubble", rubble(260, 31)), ("entrance", entrance()),
            ("casing", casing_east()), ("pyramidion", pyramidion()), ("temple", temple())]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q135332"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in parts:
        k = 0.95 + 0.07 * fbm(m.v, 0.08, 7, 2)
        m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.92)
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
