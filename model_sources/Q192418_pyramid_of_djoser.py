"""
Pyramid of Djoser (Q192418), Saqqara — the step pyramid with its funerary complex, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Third Dynasty of Egypt, c. 2670 BC, for king Djoser; architect Imhotep. Public domain.

What is modelled:
- The step pyramid: six steps of eroded limestone, 62.5 m high, on a rectangular base of 121 m (east–west) ×
  109 m (north–south). Every step has steep, battered faces with their courses, worn and rounded corners, and the
  sand and rubble that has slid onto the terraces; the dark mouth of the Saite tunnel low on the south face.
- The enclosure wall (OSM outline, ~270 × 537 m; 277 × 544 m published): a bank of rubble core along the whole
  circuit, with the panelled «palace façade» (bastions and recesses) restored near the entrance in the south-east:
  the gate bastion at its full 10.5 m, the wall stepping down on both sides to 3–5 m, and the low restored
  stretches of bastions along the east and south sides; low and ruined elsewhere.
- The entrance colonnade: a roofed corridor 55 m long with 20 pairs of engaged, fluted columns on spur walls,
  under its modern roof slab on slim pillars, and the transverse hall at its west end.
- The Great South Court (sand) with the two B-shaped markers and the altar at the foot of the pyramid.
- The Heb-Sed court with its rows of dummy chapels: the restored east row with their arched tops and low front
  walls, the west row lower and more ruined; Temple T at its south-west corner.
- The South Tomb: the long rubble superstructure along the south wall, its chapel, and the restored wall with the
  frieze of rearing cobras.
- The mortuary temple on the north side, the serdab against the north face (north-east), the Houses of the South
  and of the North, low ruins.
- Not modelled: the western massifs and the galleries, the dry moat around the enclosure, the North Court and its
  altar, the substructure, the neighbouring pyramids (Userkaf, Unas) and tombs, modern buildings and paths.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 33909574 (pyramid outline) and its building:parts 477120209–477120219 (six levels,
  62.5 m), ways 246010733 / 246010740 / 1014557187 / 1244089482 (enclosure walls, height 10 m), 1014557156 (roof of
  the entrance colonnade), 1244915120 / 1014557160 / 1244600838 (Heb-Sed court rows, Temple T), 1245222262 /
  1245222263 / 1245222264 (B-shaped markers, altar), 1245222260 / 1014557155 / 1244089475 / 1244089479 /
  1244089485 (South Tomb), 1244915112 (mortuary temple), 1245222267 (serdab), 1244915114 / 1245222266 (Houses of
  the South and the North), 1246073385 (ruin east of the pyramid).
- Pyramid: 62.5 m, base 121 × 109 m (en.wikipedia; OSM part heights 12.5 … 62.5); the heights and setbacks of
  the six steps measured on frontal photographs of the south face scaled by the 121 m base (±1.5 m): faces rise
  13.5, 13, 10.5, 9.5, 8.5 and 7.5 m; top platform ~23 × 11 m.
- The whole complex is turned 3.8° clockwise from true north (OSM outlines); the model axes follow it.
- Enclosure wall 10.5 m at the restored gate (en.wikipedia), the stepping and the other heights from photographs
  (±1 m); colonnade columns 6.6 m, chapels 6–9 m, cobra frieze wall ~5 m: estimated from photographs (±20 %).

Axes (docs/MODEL_SPEC.md): +Y up, the south face of the pyramid (towards the Great South Court) faces +Z
(heading 183.8°), +X points east (93.8°), so north is −Z. Origin on the ground at the centre of the pyramid.

    python model_sources/Q192418_pyramid_of_djoser.py   -> models/Q192418/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, extrude, grid, quad, fbm, write_glb  # noqa: E402

# ── Colours ──────────────────────────────────────────────────────────────────
LIME = (0.76, 0.64, 0.47)              # weathered core limestone of the pyramid
LIME_D = (0.66, 0.55, 0.40)
DEBRIS = (0.83, 0.73, 0.55)            # sand and rubble on the terraces
SAND = (0.87, 0.77, 0.58)              # desert sand of the courts
SAND_D = (0.81, 0.70, 0.51)
RUBBLE = (0.74, 0.63, 0.46)            # rubble core of the enclosure wall
RESTORED = (0.84, 0.68, 0.48)          # restored limestone facing (warm, orange-tan)
RESTORED_L = (0.86, 0.72, 0.53)
CONCRETE = (0.83, 0.75, 0.62)          # modern roof of the colonnade
DARK = (0.08, 0.07, 0.06)

THETA = math.radians(3.8)              # the complex grid is turned 3.8° clockwise from true north
OSM_O = (8.5, 1.1)                     # model origin in the local east/north frame of the OSM data below


def P(e, n):
    """Local metres east/north of (29.8712, 31.2165) -> model (x, z): x along the complex east, z to its south."""
    de, dn = e - OSM_O[0], n - OSM_O[1]
    c, s = math.cos(THETA), math.sin(THETA)
    u = de * c - dn * s
    v = de * s + dn * c
    return (u, -v)


def PR(pts):
    return [P(*p) for p in pts]


def yaw_box(w, h, d, c, x, y, z, ang=0.0):
    """box w (along its own x) × h × d standing on y, rotated by ang (radians, about +y) and placed."""
    return box(w, h, d, c).R(0, ang, 0).T(x, y, z)


def shade(m, k):
    m.c = np.clip(m.c * k, 0, 1)
    return m


# ── Step pyramid ─────────────────────────────────────────────────────────────
# (bottom of the face, top of the face, east-west half-size at the bottom of the face, at the top)
STEPS = [(0.0, 13.5, 60.5, 57.0), (13.5, 26.5, 55.25, 52.0), (26.5, 37.0, 44.1, 41.5),
         (37.0, 46.5, 33.9, 31.5), (46.5, 55.0, 24.1, 22.0), (55.0, 62.5, 13.4, 11.5)]
DZ = 6.0                               # north-south half-size = east-west half-size − 6 (121 × 109 m base)
N_EW, N_NS, N_C = 16, 13, 3            # points per east-west side, north-south side, rounded corner


def ring_params():
    """Fixed topology of every ring of the pyramid: (side id, t along the side or corner angle)."""
    out = []
    # going round so that the quads built bottom->top face outwards: +x side towards −z first
    for side in range(4):
        n = N_NS if side in (0, 2) else N_EW
        for i in range(n):
            out.append(("s", side, i / n))
        for i in range(N_C):
            out.append(("c", side, (i + 0.5) / N_C))
    return out


RP = ring_params()


def ring(hx, y, seed, amp=0.55, r=None):
    """Points of a ring of half-sizes hx × (hx − DZ) at height y, its corners rounded, eroded inwards by noise."""
    hz = hx - DZ
    r = min(hx * 0.3, 3.0 + 0.04 * hx) if r is None else r
    # corner centres: side 0 = +x (from +z to −z), side 1 = −z (from +x to −x), 2 = −x, 3 = +z
    cc = [(hx - r, -(hz - r)), (-(hx - r), -(hz - r)), (-(hx - r), hz - r), (hx - r, hz - r)]
    a0 = [0.0, -math.pi / 2, -math.pi, -3 * math.pi / 2]
    pts, nrm = [], []
    for kind, side, t in RP:
        if kind == "s":
            if side == 0:
                p = (hx, (hz - r) - t * 2 * (hz - r)); nn = (1, 0)
            elif side == 1:
                p = ((hx - r) - t * 2 * (hx - r), -hz); nn = (0, -1)
            elif side == 2:
                p = (-hx, -(hz - r) + t * 2 * (hz - r)); nn = (-1, 0)
            else:
                p = (-(hx - r) + t * 2 * (hx - r), hz); nn = (0, 1)
        else:
            a = a0[side] - t * math.pi / 2
            nn = (math.cos(a), math.sin(a))
            c = cc[side]
            p = (c[0] + r * nn[0], c[1] + r * nn[1])
        pts.append(p); nrm.append(nn)
    P_ = np.array(pts); N_ = np.array(nrm)
    q = np.stack([P_[:, 0], np.full(len(P_), y), P_[:, 1]], 1)
    d = amp * (fbm(q, (0.11, 0.3, 0.11), seed, 3) - 0.3) * 1.6
    d = d + amp * 0.8 * np.clip(fbm(q, (0.03, 0.12, 0.03), seed + 3, 2) - 0.45, 0, None) * 4   # broad hollows
    corner = np.array([k == "c" for k, _, _ in RP])
    d[corner] = d[corner] * 1.8 + amp * 0.6                 # the corners worn back most
    d = np.clip(d, -0.15, None)
    P_ = P_ - N_ * d[:, None]
    return P_


def band(ra, rb, ya, yb, col_fn):
    """Quads between two rings (each quad its own vertices): col_fn(points) -> colours."""
    n = len(ra)
    V, F = [], []
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(ra[i][0], ya, ra[i][1]), (ra[j][0], ya, ra[j][1]), (rb[j][0], yb, rb[j][1]), (rb[i][0], yb, rb[i][1])]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    V = np.array(V)
    return Mesh(V, F, col_fn(V))


def pyramid():
    rng = np.random.default_rng(2670)
    ms = []

    def face_half(k, y):
        yb, yt, hb, ht = STEPS[k]
        return hb + (ht - hb) * (y - yb) / (yt - yb)

    # profile: (y, half-size, kind of the band that ends here)
    prof = [(-4.0, 62.6, None), (0.0, 62.4, "debris"), (1.8, face_half(0, 1.8), "debris")]
    for k, (yb, yt, hb, ht) in enumerate(STEPS):
        if k > 0:
            prev_top = STEPS[k - 1][3]
            dh = rng.uniform(1.6, 2.6)
            prof.append((yb, prev_top - 0.6, "ledge"))
            prof.append((yb + dh, face_half(k, yb + dh), "debris"))
        y0 = prof[-1][0]
        n = max(2, int(round((yt - y0) / 1.25)))
        for i in range(1, n + 1):
            y = y0 + (yt - y0) * i / n
            prof.append((y, face_half(k, y), "face"))
    rings = [ring(h, y, 11, amp=(0.9 if kind == "face" else 0.35)) for y, h, kind in prof]

    def col_face(row):
        k = (0.84 if row % 2 else 0.96) + 0.1 * rng.random()
        def f(V):
            n = fbm(V, (0.06, 0.2, 0.06), 31, 3)
            c = np.array(LIME) * k * (0.9 + 0.22 * n)[:, None]
            dark = fbm(V, 0.04, 41, 2) > 0.62           # darker patches of fresher breaks
            c[dark] = c[dark] * 0.88
            return c
        return f

    def col_debris(V):
        n = fbm(V, 0.08, 51, 3)
        return np.array(DEBRIS) * (0.92 + 0.14 * n)[:, None]

    for i in range(1, len(prof)):
        ya, yb = prof[i - 1][0], prof[i][0]
        kind = prof[i][2]
        fn = col_face(i) if kind == "face" else col_debris
        if i == 1:
            fn = lambda V: np.tile(np.array(SAND_D), (len(V), 1))   # noqa: E731
        ms.append(band(rings[i - 1], rings[i], ya, yb, fn))
    top_y = prof[-1][0]
    ms.append(cap([tuple(p) for p in rings[-1]], top_y, DEBRIS))
    # rubble on the top platform
    for _ in range(14):
        s = rng.uniform(0.8, 2.2)
        ms.append(yaw_box(s * 1.4, s * 0.6, s, LIME_D, rng.uniform(-9, 9), top_y - 0.2, rng.uniform(-3.5, 3.5),
                          rng.uniform(0, 3)))
    # Saite tunnel on the south face (dark mouth), and fallen blocks along the foot
    ms.append(box(3.2, 3.2, 3.0, DARK).T(-6.0, 1.9, face_half(0, 3.5) - DZ - 1.2))
    for _ in range(60):
        side = rng.integers(4)
        s = rng.uniform(0.7, 1.8)
        t = rng.uniform(-1, 1)
        off = rng.uniform(1.0, 5.0)
        if side == 0:
            x, z = 62.0 + off, t * 52
        elif side == 1:
            x, z = t * 58, -(56.0 + off)
        elif side == 2:
            x, z = -(62.0 + off), t * 52
        else:
            x, z = t * 58, 56.0 + off
        ms.append(yaw_box(s * 1.5, s * 0.6, s, LIME_D if rng.random() < 0.5 else LIME, x, -0.3, z,
                          rng.uniform(0, 3)))
    return merge(ms)


# ── Enclosure wall ───────────────────────────────────────────────────────────
XE, XW = 126.6, -142.5                 # east and west wall lines (outer face), model x
ZS, ZN = 247.0, -289.5                 # south and north wall lines, model z
GATE_Z = 221.8                         # the entrance, on the east wall, in line with the colonnade


def side_frame(side):
    """(start point, direction along, outward normal) in (x, z), and the length, for each side going round."""
    if side == "E":
        return np.array([XE, ZS]), np.array([0.0, -1.0]), np.array([1.0, 0.0]), ZS - ZN
    if side == "N":
        return np.array([XE, ZN]), np.array([-1.0, 0.0]), np.array([0.0, -1.0]), XE - XW
    if side == "W":
        return np.array([XW, ZN]), np.array([0.0, 1.0]), np.array([-1.0, 0.0]), ZS - ZN
    return np.array([XW, ZS]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), XE - XW


def mound(side, hfn, seed):
    """Bank of rubble core along a side: a profile swept along it (inward distance d from the outer face line)."""
    o, t, nrm, L = side_frame(side)
    prof = [(-3.5, -3.0), (-2.5, 0.0), (0.6, 0.72), (2.6, 1.0), (5.2, 0.93), (8.4, 0.38), (11.0, 0.0), (12.0, -3.0)]
    ss = np.linspace(0.0, L, int(L / 5.0) + 1)
    V, F, C = [], [], []
    r = np.random.default_rng(seed)
    K = len(prof)
    for s in ss:
        h = hfn(s)
        for d, f in prof:
            y = f if f <= 0 else f * h
            dd = d + (r.uniform(-0.4, 0.4) if 0 < f < 1 else 0)
            p = o + t * s - nrm * dd
            V.append((p[0], y, p[1]))
    V = np.array(V)
    for i in range(len(ss) - 1):
        for k in range(K - 1):
            a, b = i * K + k, i * K + k + 1
            a2, b2 = a + K, b + K
            F += [(a, b, b2), (a, b2, a2)]
    F = np.array(F)
    # wind outwards (up): check one face
    m = Mesh(V, F, RUBBLE)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if np.cross(b - a, c - a)[:, 1].sum() < 0:
        m.f = m.f[:, ::-1]
    n = fbm(V, 0.07, seed + 5, 3)
    m.c = np.array(RUBBLE) * (0.88 + 0.22 * n)[:, None]
    sandy = fbm(V, 0.03, seed + 9, 2) > 0.5
    m.c[sandy] = m.c[sandy] * 0.5 + np.array(SAND) * 0.5
    return m


def facade(side, s0, s1, hfn, seed, period=7.0, skip=0.0, col=RESTORED):
    """Panelled «palace façade»: a slab with projecting bastions; hfn(s) the height at s (0 = gap)."""
    o, t, nrm, L = side_frame(side)
    r = np.random.default_rng(seed)
    ms = []
    n = max(1, int(round((s1 - s0) / period)))
    per = (s1 - s0) / n
    ang = math.atan2(-t[1], t[0])
    for j in range(n):
        s = s0 + per * (j + 0.5)
        h = hfn(s)
        if h <= 0.3 or r.random() < skip:
            continue
        k = 0.92 + 0.12 * r.random()
        c = tuple(np.clip(np.array(col) * k, 0, 1))
        p = o + t * s
        core = p - nrm * 1.4
        ms.append(yaw_box(per + 0.02, h + 3.0, 2.8, c, core[0], -3.0, core[1], ang))
        b = p + nrm * 0.5
        hb = h if r.random() < 0.85 else h * r.uniform(0.6, 0.9)
        ms.append(yaw_box(per * 0.58, hb + 3.0, 1.0, c, b[0], -3.0, b[1], ang))
        # the deep narrow niche in the middle of the recess between two bastions
        if h > 2.0:
            q = p - t * per * 0.5 + nrm * 0.03
            if abs(nrm[0]) > 0.5:
                ms.append(quad(q[0], h * 0.5, q[1], 0.7, h * 0.9, "+x" if nrm[0] > 0 else "-x",
                               tuple(np.array(c) * 0.62)))
            else:
                ms.append(quad(q[0], h * 0.5, q[1], 0.7, h * 0.9, "+z" if nrm[1] > 0 else "-z",
                               tuple(np.array(c) * 0.62)))
    return ms


def enclosure():
    r = np.random.default_rng(545)
    ms = []

    def noisy(base, amp, seed, freq=0.045):
        def f(s):
            return base + amp * (2 * float(fbm(np.array([[s * freq, 0.3, seed * 0.7]]), 1.0, seed, 3)[0]) - 1)
        return f

    ms.append(mound("E", noisy(4.6, 1.2, 1), 101))
    ms.append(mound("N", noisy(3.2, 1.0, 2), 102))
    ms.append(mound("W", noisy(3.4, 1.2, 3), 103))
    ms.append(mound("S", noisy(5.2, 1.4, 4), 104))

    # east side: the restored gate bastion at full height, stepping down on both sides
    def h_east(s):                      # s = ZS − z
        z = ZS - s
        dz = abs(z - GATE_Z)
        if dz <= 11.0:
            return 10.5
        steps = math.ceil((dz - 11.0) / 3.6)
        h = 10.5 - 1.25 * steps
        lo = 4.6 if z > GATE_Z else 4.2
        return max(lo, h)
    ms += facade("E", 0.0, ZS - 160.0, h_east, 201, period=7.0)
    # the gate bastion projects further, with the doorway
    ms.append(box(2.2, 13.5, 22.0, RESTORED).T(XE + 1.1, -3.0, GATE_Z))
    ms.append(quad(XE + 2.24, 1.6, GATE_Z, 1.3, 3.2, "+x", DARK))
    ms.append(quad(XE + 2.24, 5.2, GATE_Z, 4.2, 4.0, "+x", tuple(np.array(RESTORED) * 0.8)))
    # low stubs of the façade on the rest of the east side
    ms += facade("E", ZS - 160.0, ZS - ZN, lambda s: r.uniform(0.8, 2.6), 202, skip=0.6, col=RESTORED_L)
    # south side: restored bastions 2.5–5 m from the corner to x ≈ −90, stubs further west
    hs = noisy(3.8, 1.3, 7, 0.06)
    ms += facade("S", (XE - XW) - 2.0 - (XE + 90.0), (XE - XW) - 2.0, hs, 203, skip=0.12)
    ms += facade("S", 0.0, (XE - XW) - 2.0 - (XE + 90.0), lambda s: r.uniform(0.8, 2.4), 204, skip=0.65,
                 col=RESTORED_L)
    ms += facade("N", 0.0, XE - XW, lambda s: r.uniform(0.6, 2.0), 205, skip=0.75, col=RESTORED_L)
    ms += facade("W", 0.0, ZS - ZN, lambda s: r.uniform(0.6, 2.0), 206, skip=0.75, col=RESTORED_L)
    return merge(ms)


# ── Entrance colonnade ───────────────────────────────────────────────────────
def colonnade():
    ms = []
    x0, x1 = 68.0, XE - 2.0            # west end (transverse hall) to the back of the gate
    zc, W = GATE_Z, 9.6
    # outer walls
    for sgn in (-1, 1):
        ms.append(box(x1 - x0, 5.2 + 3.0, 1.6, RESTORED).T((x0 + x1) / 2, -3.0, zc + sgn * (W / 2 - 0.8)))
    # 20 pairs of spur walls with engaged fluted columns at their ends
    xs = np.linspace(x0 + 12.0, x1 - 3.0, 20)
    for x in xs:
        for sgn in (-1, 1):
            ms.append(box(1.1, 5.4, 2.4, RESTORED_L).T(x, 0.0, zc + sgn * (W / 2 - 2.8)))
            col = cyl(0.55, 0.5, 6.6, RESTORED_L, seg=10).T(x, 0.0, zc + sgn * 1.05)
            ms.append(col)
            ms.append(box(1.3, 0.35, 1.3, RESTORED_L).T(x, 6.6, zc + sgn * 1.05))
    # transverse hall at the west end: four pairs of columns joined by short walls
    for x in np.linspace(x0 + 1.5, x0 + 9.0, 4):
        for zz in (-2.6, 2.6):
            ms.append(cyl(0.55, 0.5, 5.8, RESTORED_L, seg=10).T(x, 0.0, zc + zz))
        ms.append(box(0.9, 4.0, 3.6, RESTORED_L).T(x, 0.0, zc))
    # modern roof slab on slim pillars over the corridor, and over the hall
    ms.append(box(x1 - x0 - 10.0, 0.6, W - 1.0, CONCRETE).T((x0 + 10.0 + x1) / 2, 6.95, zc))
    ms.append(box(10.0, 0.5, W - 3.0, CONCRETE).T(x0 + 5.0, 6.2, zc))
    for x in np.linspace(x0 + 10.5, x1 - 0.5, 9):
        for sgn in (-1, 1):
            ms.append(box(0.45, 1.8, 0.45, CONCRETE).T(x, 5.2, zc + sgn * (W / 2 - 0.8)))
    return merge(ms)


# ── Heb-Sed court ────────────────────────────────────────────────────────────
def arch_block(width, h_side, h_mid, depth, c, found=1.0, n=7):
    """A chapel: a block whose front and back show a segmental arch, width along z, depth along x (+x front)."""
    prof = [(-width / 2, -found)]
    for i in range(n + 1):
        t = -1 + 2 * i / n
        prof.append((t * width / 2, h_side + (h_mid - h_side) * (1 - t * t)))
    prof.append((width / 2, -found))
    m = extrude(prof[::-1], 0.0, depth, c)              # in (a, y, b): a = width, extruded along y, b = height
    m.v = m.v[:, [1, 2, 0]]                             # -> depth along x, height along y, width along z
    return m


def heb_sed():
    r = np.random.default_rng(1700)
    ms = []
    # inner edges of the two rows (OSM ways 1244915120, 1014557160)
    w0, w1 = P(87.3, -64.4), P(84.6, -167.8)            # west row, court side
    e0, e1 = P(107.5, -76.4), P(105.9, -167.0)          # east row, court side

    def along(a, b, n):
        return [(a[0] + (b[0] - a[0]) * (i + 0.5) / n, a[1] + (b[1] - a[1]) * (i + 0.5) / n) for i in range(n)]

    # east row: restored chapels with arched tops, facing west into the court
    for i, (x, z) in enumerate(along(e0, e1, 13)):
        wdt = abs(e1[1] - e0[1]) / 13
        if r.random() < 0.8:
            h = r.uniform(5.8, 8.8)
            m = arch_block(wdt - 1.0, h - 1.0, h, 7.5, RESTORED_L)
            m.v[:, 0] = -m.v[:, 0]                       # front towards −x (the court)
            m.f = m.f[:, ::-1]
            ms.append(m.T(x + 9.5, 0.0, z))
            ms.append(box(2.0, 1.6, wdt - 0.6, RESTORED).T(x + 1.0, 0.0, z))     # low front wall
        else:
            ms.append(box(7.0, r.uniform(1.5, 3.0), wdt - 0.8, RESTORED).T(x + 5.0, 0.0, z))
        ms.append(box(10.0, r.uniform(2.0, 4.0), wdt, RUBBLE).T(x + 14.0, -1.0, z))   # fill behind
    # west row: lower, more ruined, a few rebuilt
    for i, (x, z) in enumerate(along(w0, w1, 12)):
        wdt = abs(w1[1] - w0[1]) / 12
        if r.random() < 0.35:
            h = r.uniform(4.0, 6.0)
            ms.append(arch_block(wdt - 1.2, h - 0.8, h, 6.5, RESTORED_L).T(x - 7.5, 0.0, z))
        else:
            ms.append(box(6.5, r.uniform(1.2, 3.2), wdt - 1.0, RESTORED).T(x - 3.8, 0.0, z))
        ms.append(box(9.0, r.uniform(1.5, 3.0), wdt, RUBBLE).T(x - 11.0, -1.0, z))
    # Temple T (way 1244600838), low walls
    ms += ruin_walls(PR([(61.6, -136.7), (66.2, -136.9), (65.4, -153.9), (57.0, -153.5)]), 1.2, 0.0, 1.5, 3.5, 17,
                     c=RESTORED)
    return merge(ms)


# ── Ruins, markers ───────────────────────────────────────────────────────────
def ruin_walls(ring, thick, y0, y_lo, y_hi, seed, c=RUBBLE, seg=5.0, found=2.0):
    """Ruined walls along a ring: blocks of random height, set inside the outline."""
    r = np.random.default_rng(seed)
    Pt = np.array(ring, float)
    if np.allclose(Pt[0], Pt[-1]):
        Pt = Pt[:-1]
    ctr = Pt.mean(0)
    ms = []
    for i in range(len(Pt)):
        a, b = Pt[i], Pt[(i + 1) % len(Pt)]
        L = float(np.hypot(*(b - a)))
        if L < 0.5:
            continue
        d = (b - a) / L
        nrm = np.array([-d[1], d[0]])
        if np.dot(nrm, ctr - (a + b) / 2) < 0:
            nrm = -nrm
        n = max(1, int(round(L / seg)))
        ang = math.atan2(-d[1], d[0])
        for j in range(n):
            m = a + d * (L * (j + 0.5) / n) + nrm * thick / 2
            h = r.uniform(y_lo, y_hi)
            k = 0.9 + 0.15 * r.random()
            ms.append(yaw_box(L / n + 0.3, h + found, thick, tuple(np.array(c) * k), m[0], y0 - found, m[1], ang))
    return ms


def ruin_block(ring, y_lo, y_hi, seed, wall=RESTORED, fill=RUBBLE, fill_h=1.0):
    ms = ruin_walls(ring, 1.6, 0.0, y_lo, y_hi, seed, c=wall)
    ms.append(extrude(ring, -1.0, fill_h, fill))
    return ms


def cobra(c):
    body = tube([(0, 0, 0), (0.06, 0.45, 0), (0.1, 0.85, 0)], 0.13, c, seg=6)
    hood = lathe([(0.01, 0.0), (0.22, 0.12), (0.3, 0.42), (0.22, 0.7), (0.01, 0.8)], c, seg=8).S(0.4, 1.0, 1.0)
    head = lathe([(0.01, 0.0), (0.12, 0.05), (0.12, 0.18), (0.01, 0.24)], c, seg=6).R(0, 0, -math.pi / 2)
    return merge([body, hood.T(0.08, 0.35, 0), head.T(0.12, 1.05, 0)])


def south_tomb():
    r = np.random.default_rng(3)
    ms = []
    # superstructure along the south wall (rubble, eroded), from the OSM ruins 1244089475 … 1244089479
    x0, x1 = P(-60.3, -235.0)[0], P(21.3, -235.0)[0]
    zin = ZS - 2.5
    n = 14
    for i in range(n):
        xa = x0 + (x1 - x0) * i / n
        h = r.uniform(3.5, 6.5)
        ms.append(box((x1 - x0) / n + 0.4, h + 2.0, 12.0, RUBBLE).T(xa + (x1 - x0) / n / 2, -2.0, zin - 6.0 + r.uniform(-0.5, 0.5)))
    # the chapel block (way 1245222260)
    ring = PR([(-61.7, -222.5), (-17.2, -224.6), (-17.0, -209.5), (-60.5, -207.5)])
    ms += ruin_block(ring, 1.5, 3.6, 33)
    # the restored wall with the cobra frieze, on the east side of the chapel, the cobras looking east
    xa = max(p[0] for p in ring) + 0.6
    za, zb = min(p[1] for p in ring) + 1.0, ZS - 13.0
    ms.append(box(1.6, 5.0 + 1.0, zb - za, RESTORED).T(xa, -1.0, (za + zb) / 2))
    ms.append(box(1.9, 0.3, zb - za, RESTORED_L).T(xa, 5.0, (za + zb) / 2))
    nc = int((zb - za) / 0.95)
    for i in range(nc):
        z = za + (zb - za) * (i + 0.5) / nc
        ms.append(cobra(RESTORED).T(xa + 0.4, 5.3, z))
    return merge(ms)


def court_details():
    ms = []
    # B-shaped markers of the Great South Court (ways 1245222262, 1245222263)
    for pts in ([(19.2, -110.2), (18.7, -109.0), (17.8, -108.1), (16.5, -107.7), (15.2, -108.0), (14.2, -108.8),
                 (13.7, -110.0), (13.6, -112.9), (19.1, -113.1)],
                [(25.3, -110.4), (24.9, -109.1), (23.9, -108.3), (22.7, -107.9), (21.4, -108.2), (20.4, -109.0),
                 (19.9, -110.2), (19.8, -113.1), (25.2, -113.3)]):
        ring = PR(pts)
        ms.append(extrude(ring, -0.6, 1.1, RESTORED_L))
    # the altar at the foot of the south face (way 1245222264)
    ms.append(extrude(PR([(23.6, -63.8), (21.3, -63.8), (21.6, -56.6), (28.3, -56.9), (28.1, -64.0), (25.9, -63.9),
                          (25.8, -68.4), (23.4, -68.4)]), -0.6, 1.0, RESTORED))
    return ms


def north_side():
    ms = []
    # mortuary temple (way 1244915112): low walls and rubble
    mt = PR([(-10.6, 56.1), (-10.0, 64.9), (-9.4, 64.9), (-7.6, 90.9), (11.2, 89.7), (9.1, 72.6), (12.0, 74.1),
             (14.5, 89.5), (37.0, 88.0), (35.1, 59.8), (41.7, 59.4), (44.2, 58.2), (43.8, 52.4), (33.0, 53.2),
             (20.3, 55.8), (-10.6, 56.1)])
    ms += ruin_walls(mt, 1.8, 0.0, 1.2, 4.0, 41, c=RESTORED)
    ms.append(extrude(mt[:-1], -1.0, 0.5, RUBBLE))
    for pts, seed in (([(-5.0, 62.0), (5.0, 61.5), (6.0, 86.0), (-4.0, 86.5)], 42),
                      ([(17.0, 63.0), (33.0, 62.0), (34.0, 85.0), (18.0, 86.0)], 43)):
        ms += ruin_walls(PR(pts), 1.4, 0.0, 1.0, 3.0, seed, c=RESTORED)
    # the serdab (way 1245222267), leaning against the north face
    sx, sz = P(47.0, 55.1)
    face_z = -(STEPS[0][2] - DZ)
    sb = Mesh(*_serdab(), RESTORED_L)
    ms.append(sb.T(sx, 0.0, face_z))
    # Houses of the South and of the North (ways 1244915114, 1245222266), the ruin east of the pyramid
    hs = PR([(131.5, 49.7), (129.1, -6.8), (114.4, -6.2), (115.4, 16.5), (90.9, 17.5), (92.4, 51.4)])
    ms += ruin_block(hs, 2.5, 6.5, 51, fill_h=2.0)
    hn = PR([(107.1, 74.5), (90.4, 75.4), (92.3, 106.8), (109.0, 105.9)])
    ms += ruin_block(hn, 2.5, 6.0, 52, fill_h=2.0)
    ms += ruin_block(PR([(68.1, -9.4), (69.3, 9.4), (81.4, 8.6), (80.1, -10.2)]), 1.0, 2.5, 53)
    return ms


def _serdab():
    """A box 5.6 × 4.2 m leaning against the pyramid face at z = 0 (towards −z), sloping top."""
    w, d = 5.6, 4.2
    P8 = [(-w / 2, -1.0, 0.8), (w / 2, -1.0, 0.8), (w / 2, -1.0, -d), (-w / 2, -1.0, -d),
          (-w / 2, 5.4, 0.8), (w / 2, 5.4, 0.8), (w / 2, 4.0, -d), (-w / 2, 4.0, -d)]
    quads = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    V, F = [], []
    for q in quads:
        o = len(V); V += [P8[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    V = np.array(V); F = np.array(F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ctr = V.mean(0)
    out = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - ctr) < 0
    F[out] = F[out][:, ::-1]
    return V, F


# ── Sand of the courts ───────────────────────────────────────────────────────
def sand_floor():
    x0, x1, z0, z1 = XW - 6.0, XE + 6.0, ZN - 6.0, ZS + 6.0
    m = grid(x0, x1, z0, z1, 24, 46, lambda X, Z: np.full_like(X, 0.12), SAND)
    n = fbm(m.v, 0.012, 77, 3)
    n2 = fbm(m.v, 0.05, 78, 2)
    m.c = np.array(SAND) * (0.9 + 0.14 * n + 0.05 * n2)[:, None]
    skirt = []
    ring = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    from meshkit import walls
    skirt.append(walls(ring, -3.0, 0.12, SAND_D))
    return merge([m] + skirt)


FOOTPRINT = [(XW - 8.0, ZN - 8.0), (XE + 8.0, ZN - 8.0), (XE + 8.0, ZS + 8.0), (XW - 8.0, ZS + 8.0)]


def build():
    return [("pyramid", pyramid()), ("enclosure", enclosure()), ("colonnade", colonnade()),
            ("heb_sed", heb_sed()), ("south_tomb", south_tomb()),
            ("ruins", merge(court_details() + north_side())), ("sand", sand_floor())]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q192418"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in parts:
        if name != "sand":
            k = 0.95 + 0.07 * fbm(m.v, 0.08, 7, 2)
            m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.93)
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [[round(x, 1), round(z, 1)] for x, z in FOOTPRINT]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
