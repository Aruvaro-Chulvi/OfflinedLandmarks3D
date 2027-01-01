"""
Red Pyramid, Dahshur (Q135332) — Sneferu's North Pyramid, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the third pyramid of king Sneferu (4th Dynasty, begun c. 2590 BC), the first successful
smooth-sided true pyramid. About 4,600 years old: public domain.

What is modelled:
- The pyramid: 220 m of base at 43°22′, in courses of worn reddish blocks whose fronts go in and out, with patches of
  darker and lighter stone, rounded corners and the blunt top.
- The entrance on the north face, 28 m up, with its wooden platform and scaffolding and the stone stair that climbs the
  bank of sand; the remains of the white casing at the foot of the east face, the rebuilt pyramidion on its plinth, the
  foundations of the mortuary temple.
- The banks of sand and chips against the faces, about 480 loose blocks, the desert round it on the real relief,
  visitors and camels.
- Not modelled: the Bent Pyramid (its own model), the huts, the road and the car park.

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

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import egyptkit as E  # noqa: E402
import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, box, cap, fbm, merge, noise3, tube  # noqa: E402

QID = "Q135332"
CASING = (0.90, 0.86, 0.76)            # Tura limestone casing (remains)
WOOD = (0.46, 0.34, 0.23)
METAL = (0.36, 0.30, 0.26)             # brown-painted railings
DARK = (0.06, 0.05, 0.05)
STAIR = (0.86, 0.80, 0.68)             # modern limestone stair
TEMPLE = (0.82, 0.74, 0.61)            # limestone foundations of the temple
MUD = (0.56, 0.43, 0.33)               # mudbrick enclosure
RUBBLE = (0.78, 0.66, 0.52)
HALF = 110.0                           # half of the 220 m base
TAN = math.tan(math.radians(43 + 22 / 60))
TOP = 103.2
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




RED = (0.75, 0.57, 0.43)                # weathered reddish limestone of the core
RED_L = (0.83, 0.66, 0.51)
TERRAIN = terrain_height(QID)
SITE = [(166, 120), (172, -40), (150, -150), (40, -172), (-90, -168), (-172, -120), (-180, 30), (-160, 140), (-60, 172), (30, 196), (110, 170)]


def relief(x, z):
    """The plain, levelled at the base, and the banks of sand and chips against the faces."""
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    d = np.maximum(np.maximum(np.abs(x), np.abs(z)) - HALF, 0)
    t = np.clip(1 - (d - 14) / 40, 0, 1)
    t = t * t * (3 - 2 * t)
    h = TERRAIN(x, z) * (1 - t)
    b = np.zeros(x.shape)
    for i in np.ndindex(x.shape):
        r = max(abs(x[i]), abs(z[i]))
        if r < HALF + 34 and r > 60:
            f, u, r = from_xz(x[i], z[i])
            H = float(debris_h(f, u))
            a, e = HALF - H / TAN - 1.2, HALF + debris_reach(H)
            b[i] = H * (1 - min(max((r - a) / (e - a), 0), 1)) ** 1.4
    return h + b + 0.5 * (fbm(np.stack([x.ravel(), 0 * x.ravel(), z.ravel()], 1), 0.06, 3, 2).reshape(x.shape) - 0.5) * (b > 0.3) * 2


GROUND = E.Desert(relief, (-185.0, 190.0, -185.0, 205.0), 6.0)
Y = GROUND.y


def surface_y(x, z):
    r = max(abs(x), abs(z))
    return max(Y(x, z), (HALF - r) * TAN if r < HALF else -9)


def tint(f, u, y):
    k = float(noise3(np.array([[f * 40 + u * 8.0, y * 0.06, 2.0]]), 0.5, 4)[0])
    g = min(y / 100, 1)
    return np.array(RED) * (1 + 0.06 * g) * (1 - 0.24 * np.clip((k - 0.45) * 3, -0.3, 1)) * (1, 1 + 0.03 * g, 1 + 0.07 * g)


def pyramid():
    half = E.slopes(HALF, HALF, TAN)
    E.stepped("sillares", 0, 0, 0.0, half, E.courses(TOP, 1.25, 0.95, 0.15, 1), RED, seg=7.5, rough=0.7, corner=1.9, seed=1, tint=tint, found=5.0,
              push=lambda f, u, y: 2.4 if f == 0 and abs(u * half(y)[0] - XS) < 2.6 and YE - 1.5 < y < YE + 3.5 else 0.0)
    E.rocks("sillares", 14, lambda R: (R.normal(0, 0.9), TOP - 0.1, R.normal(0, 0.9)), 1.1, RED, 3)

    def place(R):
        while True:
            f, u = int(R.integers(4)), R.uniform(-0.95, 0.95)
            x, z = to_xz(f, u, HALF + R.exponential(9) - 3)
            if not (f == 0 and abs(x - XS) < 4) and not (f == 3 and -36 < z < 30):
                return x, surface_y(x, z), z
    E.rocks("sillares", 420, place, 1.3, RED_L, 31)
    E.rocks("sillares", 60, lambda R: (lambda x, z: (x, surface_y(x, z), z))(*to_xz(int(R.integers(4)), R.uniform(-0.9, 0.9), HALF + R.uniform(10, 45))), 0.9, CASING, 32)


def main():
    GROUND.sheet("suelo", SITE, (0.84, 0.70, 0.53), [[(92, 92), (-92, 92), (-92, -92), (92, -92)]], seed=5, var=0.12, freq=0.03)
    pyramid()
    for m, p in (("madera", entrance()), ("concrete", casing_east()), ("concrete", pyramidion()), ("mamposteria", temple())):
        A.mesh(m, p)
    R = np.random.default_rng(6)
    for _ in range(22):
        x, z = XS + R.normal(0, 9), R.uniform(140, 185)
        O.visitor(x, Y(x, z), z, R)
    for i in range(4):
        E.camel(40 + i * 4, 160 + R.uniform(-3, 3), Y(40 + i * 4, 160), R.uniform(0, 360), np.array((0.70, 0.52, 0.33)) * R.uniform(0.85, 1.15))
    A.save(QID, vary=0.14, freq=0.025)


if __name__ == "__main__":
    main()
