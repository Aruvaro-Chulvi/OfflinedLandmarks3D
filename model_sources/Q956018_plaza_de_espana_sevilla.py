"""
Plaza de España, Seville (Q956018) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The work: Aníbal González (1876–1929), 1914–1929, for the Ibero-American Exposition of 1929; the ceramic decoration
of the benches and the central fountain by Vicente Traver (1888–1966), who directed the Exposition works from 1926.
Public domain (see meta.json).

Measurements (see meta.json for the sources), in the model axes (origin on the centre of the fountain):
- OpenStreetMap relation 4468922 (the building, with 70 building:parts): the two towers at x = ±122.4, z = 53.6,
  symmetric about the axis through the fountain to 0.2 m, so the axis of the square points to 244.3° (WSW, «hacia
  poniente y abierta al parque»): that is the heading, the inner façades look to +Z.
- The half-ellipse wings, fitted to the OSM outline (±1.3 m): inner face (the arcade) a = 136.1, b = 119.5 m,
  outer face a = 163.0, b = 145.2 m, both centred 27.75 m in front of the fountain. Central building x ±44,
  z −84 … −173; the Puertas de Aragón and Navarra half way along each wing; the towers on the 20 × 20 m blocks at
  the ends, and the end buildings (the old Museums) 30 × 27 m beyond them.
- Heights: OSM building:part heights (towers 74 m with their stages at 30, 40, 60, 68 m; central building 20–27 m;
  Puertas 20–21 m; end buildings 14–20 m), checked on photographs (Wikimedia Commons) for the wings, which come out
  taller than their OSM 14 m: arcade on a 1.5 m plinth with arches to 7.9 m, upper floor to the cornice at 12 m and
  the ridge of the glazed tile roof at 15.5 m.
- The canal (OSM way 40670356, water=basin): 15 m wide, its edges fitted by ellipses (outer a = 107.3, b = 87.8;
  inner a = 93.5, b = 73.0, centres 26 and 25 m in front of the fountain), with its two straight arms along the open
  side; the four humpbacked bridges from OSM (ways 670452050/51/58/61), 8.2–8.8 m wide, 15 steps up each side.
- The Traver fountain (OSM way 1269126342): a round basin 23 m across.
Brick, white marble columns, blue, yellow and white ceramic, roofs of grey tiles with stripes of blue and white
glazed tiles. The 48 tiled benches of the provinces (four runs of 12) stand in front of the arcade, with a panel of
Seville at the start of each run. Around it, a moderate ring of trees of the Parque de María Luisa.

Axes (docs/MODEL_SPEC.md): +Y up, the square opens to +Z (heading 244.3°), +X to 154.3°; origin on the ground at
the centre of the fountain.

    python model_sources/Q956018_plaza_de_espana_sevilla.py   -> models/Q956018/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, tube, quad, cap, walls, extrude, offset, crumple, noise3,  # noqa: E402
                     triangulate, normals, write_glb)

rng = np.random.default_rng(1929)

BRICK = np.array((0.76, 0.52, 0.40))
BRICK_D = (0.60, 0.40, 0.31)
DARK = (0.17, 0.13, 0.11)
SHADE = (0.42, 0.30, 0.24)
MARBLE = (0.92, 0.90, 0.86)
STONE = (0.86, 0.80, 0.70)
BLUE = (0.22, 0.36, 0.62)
YELLOW = (0.86, 0.68, 0.26)
WHITE_T = (0.90, 0.89, 0.84)
TILE = (0.55, 0.49, 0.45)
TILE_B = (0.34, 0.43, 0.62)
TILE_W = (0.70, 0.70, 0.68)
PAVE = (0.71, 0.53, 0.45)
PAVE_IN = (0.80, 0.76, 0.69)
WATER = (0.22, 0.37, 0.37)
PINK = (0.88, 0.76, 0.71)
GREEN_DOME = (0.42, 0.55, 0.50)
IRON = (0.12, 0.12, 0.13)
FOUND = -3.8
PL = 1.3                         # the square stands this much above the lowest ground of the footprint (MDT05)

CB = 27.75                       # centre of the building ellipses (z)
IN_A, IN_B = 136.1, 119.5        # inner face of the wings (arcade)
OUT_A, OUT_B = 163.0, 145.2      # outer face
CO_A, CO_B, CO_C = 107.3, 87.8, 26.0   # canal, edge on the building side
CI_A, CI_B, CI_C = 93.5, 73.0, 25.0    # canal, edge on the square side
EAVE, RIDGE = 12.0, 15.5
PLINTH = 1.5


def brick(k=1.0):
    return tuple(np.clip(BRICK * k * (1 + rng.normal(0, 0.025)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def both_x(ms):
    ms = [m for m in ms if m is not None and len(m.v)]
    return ms + [mirror_x(m) for m in ms]


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def frustum(ax, az, y0, bx, bz, y1, c, top=True):
    """A roof from a rectangle ±ax × ±az at y0 up to ±bx × ±bz at y1 (bx or bz may be 0: a ridge)."""
    lo = [(-ax, y0, -az), (ax, y0, -az), (ax, y0, az), (-ax, y0, az)]
    hi = [(-bx, y1, -bz), (bx, y1, -bz), (bx, y1, bz), (-bx, y1, bz)]
    V = lo + hi
    F = []
    for i in range(4):
        j = (i + 1) % 4
        F += [(i, 4 + j, j), (i, 4 + i, 4 + j)]
    if top and bx > 0 and bz > 0:
        F += [(4, 6, 5), (4, 7, 6)]
    return Mesh(V, F, c)


def quad4(P, c, want):
    """A quad from four 3D points, turned so that its normal points along want."""
    P = np.asarray(P, float)
    m = Mesh(P, [(0, 1, 2), (0, 2, 3)], c)
    n = np.cross(P[1] - P[0], P[2] - P[0])
    if np.dot(n, want) < 0:
        m.f = m.f[:, ::-1]
    return m


def poly_v(P, c, want):
    """A convex planar polygon (fan) from 3D points, facing want."""
    P = np.asarray(P, float)
    F = [(0, i, i + 1) for i in range(1, len(P) - 1)]
    m = Mesh(P, F, c)
    n = np.cross(P[1] - P[0], P[2] - P[0])
    if np.dot(n, want) < 0:
        m.f = m.f[:, ::-1]
    return m


def place(m, ox, oz, U, W, oy=0.0):
    """Local (u, y, w) -> world: x/z = o + u·U + w·W (U, W unit vectors in the ground plane)."""
    v = m.v
    X = ox + v[:, 0] * U[0] + v[:, 2] * W[0]
    Z = oz + v[:, 0] * U[1] + v[:, 2] * W[1]
    n = Mesh(np.stack([X, v[:, 1] + oy, Z], 1), m.f.copy(), m.c.copy())
    if U[0] * W[1] - W[0] * U[1] < 0:
        n.f = n.f[:, ::-1]
    return n


def placeall(ms, ox, oz, U, W, oy=0.0):
    return [place(m, ox, oz, U, W, oy) for m in ms if m is not None and len(m.v)]


def prism_xy(poly, z0, z1, c):
    """A prism from an outline drawn in the (x, y) plane, from z0 to z1."""
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    ring = [tuple(p) for p in pts]
    area = sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))
    side = []
    for i in range(n):
        j = (i + 1) % n
        (xa, ya), (xb, yb) = ring[i], ring[j]
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
        f = [(0, 1, 2), (0, 2, 3)] if area > 0 else [(0, 2, 1), (0, 3, 2)]
        side.append(Mesh(q, f, c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris if area > 0 else tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris[:, ::-1] if area > 0 else tris, c)
    return merge(side + [cap0, cap1])


def arch_block(x0, x1, ys, ytop, z0, z1, c, seg=10):
    """The wall over a semicircular arch: both faces (rectangle minus the half circle) and the soffit."""
    r, xc = (x1 - x0) / 2, (x0 + x1) / 2
    arc = [(xc + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, 0, seg + 1)]
    out = []
    for z, flip in ((z0, True), (z1, False)):
        V = [(x, y, z) for x, y in arc] + [(x0, ytop, z), (x1, ytop, z)]
        TL, TR, h = seg + 1, seg + 2, seg // 2
        F = [(TL, i, i + 1) for i in range(h)] + [(TL, h, TR)] + [(TR, i, i + 1) for i in range(h, seg)]
        F = np.array(F)
        out.append(Mesh(V, F if not flip else F[:, ::-1], c))
    V, F = [], []
    for x, y in arc:
        V += [(x, y, z0), (x, y, z1)]
    for i in range(seg):
        a = 2 * i; F += [(a, a + 3, a + 1), (a, a + 2, a + 3)]
    out.append(Mesh(V, F, SHADE))
    return merge(out)


def fq(cu, cy, zf, w, h, nrm, c):
    """A flat rectangle on an axis-aligned face: cu along the face, zf the plane of the face (x for '±x', z for '±z')."""
    if nrm in ("+x", "-x"):
        return quad(zf, cy, cu, w, h, nrm, c)
    return quad(cu, cy, zf, w, h, nrm, c)


def arch_win(cx, y0, w, h, zf, nrm, c=DARK, seg=6):
    """A dark round-headed opening on an axis-aligned face ('+x', '-x', '+z', '-z'): a rectangle and a half disc."""
    hr = h - w / 2
    out = [fq(cx, y0 + hr / 2, zf, w, hr, nrm, c)]
    s = {"+x": (1, 0), "-x": (-1, 0), "+z": (0, 1), "-z": (0, -1)}[nrm]
    eps = 0.04
    pts = [(w / 2 * math.cos(a), y0 + hr + w / 2 * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    if nrm in ("+z", "-z"):
        P = [(cx, y0 + hr, zf + s[1] * eps)] + [(cx + u, y, zf + s[1] * eps) for u, y in pts]
        want = (0, 0, s[1])
    else:
        P = [(zf + s[0] * eps, y0 + hr, cx)] + [(zf + s[0] * eps, y, cx + u) for u, y in pts]
        want = (s[0], 0, 0)
    out.append(poly_v(P, c, want))
    return out


def win_row(x0, x1, n, y0, w, h, zf, nrm, arched=True, c=DARK):
    out = []
    for k in range(n):
        cx = x0 + (x1 - x0) * (k + 0.5) / n
        out += arch_win(cx, y0, w, h, zf, nrm, c) if arched else [fq(cx, y0 + h / 2, zf, w, h, nrm, c)]
    return out


def dome(r, h, c, seg=12):
    prof = [(r * math.cos(t), h * math.sin(t)) for t in np.linspace(0, math.pi / 2, 6)]
    prof[-1] = (0.0, h)
    return lathe(prof, c, seg)


def finial(y, h, c=STONE):
    return lathe([(0.0, 0), (0.18, 0), (0.12, h * 0.3), (0.22, h * 0.5), (0.05, h * 0.85), (0.0, h)], c, 6).T(0, y, 0)


# ── Ellipses ─────────────────────────────────────────────────────────────────
def r_ell(phi, a, b):
    return a * b / math.hypot(b * math.cos(phi), a * math.sin(phi))


def P_ell(phi, a, b, c=CB):
    r = r_ell(phi, a, b)
    return np.array([r * math.cos(phi), c - r * math.sin(phi)])


def phi_at_x(x, a, b, c=CB):
    lo, hi = 0.0, math.pi / 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if P_ell(mid, a, b, c)[0] > x:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def phi_at_z(z, a, b, c=CB):
    lo, hi = -0.5, 0.2
    for _ in range(60):
        mid = (lo + hi) / 2
        if P_ell(mid, a, b, c)[1] > z:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def arc(a, b, c, p0, p1, n):
    return [tuple(P_ell(p, a, b, c)) for p in np.linspace(p0, p1, n)]


# ── The ground: paving, canal, inner square ─────────────────────────────────
def canal_outer_pts(n=90):
    pts = arc(CO_A, CO_B, CO_C, 0.0, math.pi, n)
    return [(x, max(z, -60.4)) for x, z in pts]


def canal_poly():
    o = canal_outer_pts()
    i = arc(CI_A, CI_B, CI_C, math.pi, 0.0, 80)
    P = [(15.5, 60.6), (88.9, 60.6), (88.9, 65.6), (112.4, 65.6), (112.4, 41.8), (107.3, 41.8)]
    P += o
    P += [(-107.3, 41.8), (-112.4, 41.8), (-112.4, 65.6), (-88.9, 65.6), (-88.9, 60.6), (-15.5, 60.6),
          (-15.5, 46.4), (-88.5, 46.4), (-88.5, 41.7), (-93.5, 41.7)]
    P += i
    P += [(93.5, 41.7), (88.5, 41.7), (88.5, 46.4), (15.5, 46.4)]
    return P


def canal_region():
    """Everything inside the canal's outer edge (the canal and the square it encloses)."""
    o = canal_outer_pts()
    return ([(107.3, 41.8)] + o + [(-107.3, 41.8), (-112.4, 41.8), (-112.4, 65.6), (-88.9, 65.6), (-88.9, 60.6),
                                    (-15.5, 60.6), (15.5, 60.6), (88.9, 60.6), (88.9, 65.6), (112.4, 65.6), (112.4, 41.8)])


def inner_square():
    i = arc(CI_A, CI_B, CI_C, 0.0, math.pi, 80)
    return ([(93.5, 41.7)] + i + [(-93.5, 41.7), (-88.5, 41.7), (-88.5, 46.4), (-15.5, 46.4), (-15.5, 60.6),
                                   (15.5, 60.6), (15.5, 46.4), (88.5, 46.4), (88.5, 41.7)])


def base_poly():
    p_end = phi_at_z(40.0, OUT_A - 1, OUT_B - 1)
    p_c = phi_at_x(40.0, OUT_A - 1, OUT_B - 1)
    right = arc(OUT_A - 1, OUT_B - 1, CB, p_end, p_c, 50)
    P = [(170.5, 67.3), (170.5, 40.0)] + right + [(40.0, -140.0), (16.5, -140.0), (16.5, -172.0)]
    left = [(-x, z) for x, z in reversed(P)]
    return P + left


def ground():
    out = []
    bp = base_poly()
    out.append(cap(bp, 0.0, PAVE, holes=[canal_region()]))
    out.append(walls(bp, FOUND, 0.0, STONE))
    out.append(cap(inner_square(), 0.0, PAVE_IN))
    cp = canal_poly()
    out.append(cap(cp, -1.2, WATER))
    out.append(walls(cp, -1.9, 0.0, (0.66, 0.60, 0.53), hole=True))
    # a ceramic edge along the water (the coping stone)
    return out


# ── Balustrades ──────────────────────────────────────────────────────────────
def seg_prism(p, q, y0, y1, w, c):
    """A thin straight bar from p to q (x/z), w wide, from y0 to y1 — four faces, no ends."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = np.linalg.norm(d)
    if L < 1e-6:
        return None
    u = d / L; n = np.array([-u[1], u[0]]) * w / 2
    a, b, cc, dd = p - n, p + n, q + n, q - n
    V = [(a[0], y0, a[1]), (b[0], y0, b[1]), (cc[0], y0, cc[1]), (dd[0], y0, dd[1]),
         (a[0], y1, a[1]), (b[0], y1, b[1]), (cc[0], y1, cc[1]), (dd[0], y1, dd[1])]
    F = [(0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2)]
    m = Mesh(V, F, c)
    return m


def post(x, z, y0, y1, w, c, cap_c=None):
    out = [B(x - w / 2, x + w / 2, y0, y1, z - w / 2, z + w / 2, c)]
    out.append(B(x - w / 2 - 0.06, x + w / 2 + 0.06, y1, y1 + 0.1, z - w / 2 - 0.06, z + w / 2 + 0.06, cap_c or c))
    return out


def balustrade(pts, c, post_c=None, h=1.0, post_every=4.5, bal_every=1.1, y0=0.0):
    """Along a polyline [(x, z), …]: base and top rails, posts and balusters."""
    out = []
    pts = [np.asarray(p, float) for p in pts]
    acc_p, acc_b = 0.0, 0.0
    out += post(pts[0][0], pts[0][1], y0, y0 + h + 0.1, 0.42, post_c or c)
    for k in range(len(pts) - 1):
        p, q = pts[k], pts[k + 1]
        L = float(np.linalg.norm(q - p))
        if L < 1e-6:
            continue
        out.append(seg_prism(p, q, y0, y0 + 0.2, 0.36, c))
        out.append(seg_prism(p, q, y0 + h - 0.14, y0 + h, 0.3, c))
        s = 0.0
        while True:
            nb = bal_every - acc_b
            np_ = post_every - acc_p
            step = min(nb, np_)
            if s + step > L:
                acc_b += L - s; acc_p += L - s
                break
            s += step; acc_b += step; acc_p += step
            x, z = p + (q - p) * s / L
            if acc_p >= post_every - 1e-6:
                out += post(x, z, y0, y0 + h + 0.1, 0.42, post_c or c)
                acc_p = 0.0; acc_b = 0.0
            elif acc_b >= bal_every - 1e-6:
                out.append(B(x - 0.09, x + 0.09, y0 + 0.2, y0 + h - 0.14, z - 0.09, z + 0.09, c))
                acc_b = 0.0
    out += post(pts[-1][0], pts[-1][1], y0, y0 + h + 0.1, 0.42, post_c or c)
    return [m for m in out if m is not None]


BRIDGES = [  # centre x, z, axis (unit, from the building side to the square), length, width
    (12.35, -52.9, (0.0, 1.0), 19.0, 8.2),
    (-12.35, -52.9, (0.0, 1.0), 19.0, 8.2),
    (82.55, -17.9, (-0.786, 0.615), 18.7, 8.8),
    (-82.55, -17.9, (0.786, 0.615), 18.7, 8.8),
]


def in_bridge(x, z, grow=0.7):
    for bx, bz, (ax, az), L, W in BRIDGES:
        dx, dz = x - bx, z - bz
        s = dx * ax + dz * az; w = -dx * az + dz * ax
        if abs(s) <= L / 2 + grow and abs(w) <= W / 2 + grow:
            return True
    return False


def densify(P, step=2.5, closed=True):
    out = []
    n = len(P)
    for i in range(n if closed else n - 1):
        p, q = np.asarray(P[i], float), np.asarray(P[(i + 1) % n], float)
        L = np.linalg.norm(q - p)
        k = max(1, int(math.ceil(L / step)))
        for j in range(k):
            out.append(tuple(p + (q - p) * j / k))
    if not closed:
        out.append(tuple(P[-1]))
    return out


def canal_balustrades():
    ring = offset(canal_poly(), 0.45)
    pts = densify(ring, 2.5)
    keep = [not in_bridge(x, z) and not (abs(x) < 9.2 and z < -58.5) for x, z in pts]
    # runs of kept points (the ring is closed: rotate so that it starts at a gap)
    n = len(pts)
    start = next(i for i in range(n) if not keep[i])
    pts = pts[start:] + pts[:start]; keep = keep[start:] + keep[:start]
    runs, cur, cur_f = [], [], None
    for p, k in zip(pts, keep):
        f = p[1] > 59.5
        if k and (cur_f is None or f == cur_f or not cur):
            cur.append(p); cur_f = f
        elif k:                                  # front / inside changes: close the run, start a new one here
            runs.append((cur, cur_f)); cur = [cur[-1], p]; cur_f = f
        elif cur:
            runs.append((cur, cur_f)); cur = []; cur_f = None
    if cur:
        runs.append((cur, cur_f))
    out = []
    for r, front in runs:
        if len(r) < 2:
            continue
        if front:                          # the outer, front balustrades kept their ceramic (restored 2009)
            out += balustrade(r, WHITE_T, BLUE)
        else:                              # the ones inside the square: red marble since 1946
            out += balustrade(r, PINK, (0.80, 0.62, 0.57))
    return out


# ── Bridges ──────────────────────────────────────────────────────────────────
def bridge(bx, bz, axis, L, W):
    H, S = 2.3, 10.0
    top = [(s, H * (1 - (2 * s / L) ** 2)) for s in np.linspace(-L / 2, L / 2, 17)]
    archp = [(S / 2 * math.cos(a), -1.9 + 3.3 * math.sin(a)) for a in np.linspace(0, math.pi, 13)]
    poly = top + [(L / 2, -1.9), (S / 2 + 0.01, -1.9)] + archp[1:-1] + [(-S / 2 - 0.01, -1.9), (-L / 2, -1.9)]
    body = prism_xy(poly, -W / 2, W / 2, YELLOW)
    nn = normals(body)
    cols = np.where(nn[:, 1:2] > 0.45, np.array(PAVE), np.where(np.abs(nn[:, 2:3]) > 0.7, np.array(YELLOW),
                                                                 np.array(SHADE)))
    body.c = cols
    out = [body]
    # blue ceramic band and white archivolt on both faces
    for side in (-1, 1):
        zf = side * (W / 2 + 0.03)
        band = [(s, y - 0.55) for s, y in top]
        V = [(s, y, zf) for s, y in top] + [(s, y, zf) for s, y in band]
        n = len(top)
        F = []
        for i in range(n - 1):
            F += [(i, i + 1, n + i + 1), (i, n + i + 1, n + i)]
        m = Mesh(V, F, BLUE)
        if side < 0:
            m.f = m.f[:, ::-1]
        out.append(m)
        ring = [(s * 1.12, -1.9 + (y + 1.9) * 1.1) for s, y in archp]
        V = [(s, y, zf) for s, y in archp] + [(s, y, zf) for s, y in ring]
        n = len(archp)
        F = []
        for i in range(n - 1):
            F += [(i, n + i, n + i + 1), (i, n + i + 1, i + 1)]
        m = Mesh(V, F, WHITE_T)
        if side > 0:
            m.f = m.f[:, ::-1]
        out.append(m)
        # the balustrade on the deck, following its curve
        rail = [(s, y) for s, y in top]
        for i in range(len(rail) - 1):
            (s0, y0), (s1, y1) = rail[i], rail[i + 1]
            for yy, hh in ((0.0, 0.18), (0.88, 0.12)):
                V = [(s0, y0 + yy, zf - side * 0.4), (s1, y1 + yy, zf - side * 0.4), (s1, y1 + yy + hh, zf - side * 0.4),
                     (s0, y0 + yy + hh, zf - side * 0.4)]
                out.append(quad4(V, WHITE_T, (0, 0, side)))
                V2 = [(s0, y0 + yy + hh, zf - side * 0.4), (s1, y1 + yy + hh, zf - side * 0.4),
                      (s1, y1 + yy + hh, zf - side * 0.75), (s0, y0 + yy + hh, zf - side * 0.75)]
                out.append(quad4(V2, WHITE_T, (0, 1, 0)))
            for t in np.linspace(0.15, 0.85, 3):
                s = s0 + (s1 - s0) * t; y = y0 + (y1 - y0) * t
                out.append(B(s - 0.08, s + 0.08, y + 0.18, y + 0.88, zf - side * 0.65 - 0.08, zf - side * 0.65 + 0.08,
                             WHITE_T))
        for s, y in (rail[0], rail[4], rail[8], rail[12], rail[16]):
            z0 = zf - side * 0.58
            out.append(B(s - 0.24, s + 0.24, y, y + 1.12, z0 - 0.24, z0 + 0.24, BLUE))
            out.append(B(s - 0.3, s + 0.3, y + 1.12, y + 1.22, z0 - 0.3, z0 + 0.3, WHITE_T))
        for s in (-L / 2, L / 2):                              # lamp posts at the ends of the bridge
            z0 = zf - side * 0.58
            out.append(cyl(0.09, 0.07, 4.6, IRON, 6).T(s, 0.0, z0))
            out.append(cyl(0.28, 0.12, 0.6, IRON, 6).T(s, 4.6, z0))
    # local (s along the axis, y, w across) -> world: U = axis, W = the axis turned
    ax, az = axis
    U = (ax, az); Wv = (-az, ax)
    # in prism_xy the first coordinate is s (local x) and the third the width (local z)
    return placeall(out, bx, bz, U, Wv)


# ── Fountain (Vicente Traver) ────────────────────────────────────────────────
def fountain():
    out = []
    R = 11.4
    out.append(lathe([(R - 0.6, 0.0), (R, 0.0), (R + 0.15, 0.25), (R, 0.75), (R - 0.6, 0.75), (R - 0.6, 0.35)],
                     BLUE, 48))
    out.append(lathe([(R - 0.62, 0.8), (R + 0.02, 0.8), (R + 0.02, 0.9), (R - 0.62, 0.9)], WHITE_T, 48))
    out.append(cyl(R - 0.6, R - 0.6, 0.35, (0.30, 0.48, 0.50), 48))
    # the central island with its steps and the bowls
    out.append(lathe([(0.0, 0.3), (5.2, 0.3), (5.2, 0.7), (4.4, 0.7), (4.4, 1.1), (3.6, 1.1), (3.6, 1.5), (0.0, 1.5)],
                     STONE, 32))
    out.append(lathe([(0.0, 1.5), (2.7, 1.5), (3.0, 1.75), (2.95, 2.0), (2.6, 2.0), (2.6, 1.85), (0.0, 1.85)],
                     YELLOW, 24))
    out.append(cyl(0.6, 0.45, 1.8, STONE, 10).T(0, 1.85, 0))
    out.append(lathe([(0.0, 3.6), (1.6, 3.65), (1.75, 3.95), (1.5, 4.05), (0.0, 3.95)], BLUE, 16))
    out.append(cyl(0.25, 0.18, 1.0, STONE, 8).T(0, 4.0, 0))
    out.append(sphere(0.35, YELLOW, 8, 5).T(0, 5.2, 0))
    # jets: a ring of arcs and the central plume (white water)
    JET = (0.90, 0.94, 0.96)
    for k in range(16):
        a = k * 2 * math.pi / 16
        p0 = np.array([5.6 * math.cos(a), 0.35, 5.6 * math.sin(a)])
        pts = [p0 + np.array([-2.0 * t * math.cos(a), 3.2 * t * (1 - t) * 1.6, -2.0 * t * math.sin(a)]) for t in np.linspace(0, 1, 5)]
        out.append(tube(pts, 0.12, JET, 4))
    out.append(cyl(0.35, 0.05, 3.2, JET, 8).T(0, 5.4, 0))
    return out


# ── Wings ────────────────────────────────────────────────────────────────────
def bench(L, seville=False):
    """A tiled bench of a province in front of the plinth (local: u along the façade from 0 to L, w towards the
    square): the picture panel with the coat of arms, two ceramic bookcases, the seat and the tiled map."""
    out = []
    c0 = L / 2
    pal = [(0.30, 0.45, 0.70), (0.86, 0.70, 0.30), (0.40, 0.58, 0.45), (0.80, 0.50, 0.32), (0.88, 0.86, 0.78)]
    col = pal[int(rng.integers(0, len(pal)))]
    out.append(B(c0 - 2.1, c0 + 2.1, 0.0, 1.4, 0.0, 0.3, WHITE_T))                           # dado
    out.append(B(c0 - 1.8, c0 + 1.8, 1.4, 2.6, 0.0, 0.2, col))                               # picture panel
    out.append(B(c0 - 0.45, c0 + 0.45, 2.6, 3.3, 0.0, 0.25, YELLOW))                         # coat of arms
    if seville:
        return out
    for s in (-1, 1):
        out.append(B(c0 + s * 2.1 - 0.35, c0 + s * 2.1 + 0.35, 0.0, 1.35, 0.0, 2.5, BLUE))   # bookcases
    out.append(B(c0 - 1.75, c0 + 1.75, 0.0, 0.48, 0.3, 0.85, WHITE_T))                       # seat
    out.append(B(c0 - 1.75, c0 + 1.75, 0.0, 0.03, 0.85, 2.5, (0.55, 0.62, 0.70)))           # map on the floor
    return out


def wing_section(pin0, pin1, pout0, pout1, nb, benches=True, first_cap=True, last_cap=True):
    """A curved stretch of the wing, nb bays: an arcade on white paired columns over a plinth, the upper floor with
    its windows, a gabled roof of glazed tiles, the outer brick façade with two rows of windows."""
    out = []
    pin = np.linspace(pin0, pin1, nb + 1)
    pout = np.linspace(pout0, pout1, nb + 1)
    P = [P_ell(p, IN_A, IN_B) for p in pin]
    Q = [P_ell(p, OUT_A, OUT_B) for p in pout]
    for i in range(nb):
        p0, p1, q0, q1 = P[i], P[i + 1], Q[i], Q[i + 1]
        d = p1 - p0; L = float(np.linalg.norm(d)); U = d / L
        Wv = np.array([-U[1], U[0]])
        if np.dot(Wv, np.array([0.0, CB]) - (p0 + p1) / 2) < 0:
            Wv = -Wv
        loc = []
        bc = brick()
        loc.append(B(0, L, FOUND, PLINTH, -0.9, 0.0, BRICK_D))                    # plinth
        loc.append(quad(L / 2, 0.85, 0.0, L - 0.4, 0.5, "+z", BLUE))               # ceramic band on the plinth
        loc.append(B(0, L, PLINTH - 0.01, PLINTH, -5.5, -0.9, (0.72, 0.62, 0.55))) # gallery floor
        loc.append(B(0, L, PLINTH, 7.8, -5.9, -5.5, SHADE))                       # back wall of the gallery
        loc += arch_win(L / 2, PLINTH, 1.6, 3.6, -5.5, "+z")                       # door
        loc.append(quad(L / 2, 7.79, -3.2, L, 4.6, "+y", SHADE).R(0, 0, 0))
        loc[-1].f = loc[-1].f[:, ::-1]                                             # gallery ceiling, facing down
        for u in (-0.27, 0.27):                                                    # paired marble columns
            loc.append(B(u - 0.19, u + 0.19, PLINTH, 5.3, -0.65, -0.27, MARBLE))
        loc.append(B(-0.65, 0.65, 5.3, 8.4, -0.9, 0.0, bc))                        # pier above the capitals
        loc.append(arch_block(0.65, L - 0.65, 5.7, 8.4, -0.9, 0.0, bc))
        loc.append(B(0.65, L - 0.65, 5.3, 5.7, -0.9, -0.1, MARBLE))               # imposts / lintel band
        loc.append(B(0, L, 8.4, EAVE, -0.6, 0.0, bc))                               # upper floor
        loc.append(quad(L / 2, 8.65, 0.0, L, 0.35, "+z", BLUE))
        loc.append(quad(0.0, 7.6, 0.0, 0.9, 0.9, "+z", BLUE))                     # medallion in the spandrel
        loc += arch_win(L * 0.3, 9.2, 0.8, 1.9, 0.0, "+z") + arch_win(L * 0.7, 9.2, 0.8, 1.9, 0.0, "+z")
        loc.append(B(-0.05, L + 0.05, EAVE, EAVE + 0.45, -0.6, 0.45, STONE))       # cornice
        if benches:
            loc += bench(L, seville=(i == 0 or i == nb - 1))
        out += placeall(loc, p0[0], p0[1], U, Wv)
        # outer façade, roof (world coordinates)
        Wq = Wv
        out.append(quad4([(q0[0], FOUND, q0[1]), (q1[0], FOUND, q1[1]), (q1[0], EAVE, q1[1]), (q0[0], EAVE, q0[1])],
                         bc, (-Wq[0], 0, -Wq[1])))
        for f0, f1 in ((0.2, 0.42), (0.58, 0.8)):
            for y0, y1, c in ((2.4, 5.2, DARK), (7.6, 10.2, DARK)):
                a, b = q0 + (q1 - q0) * f0 - Wq * 0.05, q0 + (q1 - q0) * f1 - Wq * 0.05
                out.append(quad4([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], c,
                                 (-Wq[0], 0, -Wq[1])))
        out.append(quad4([(q0[0], 6.2, q0[1]), (q1[0], 6.2, q1[1]), (q1[0], 6.6, q1[1]), (q0[0], 6.6, q0[1])],
                         BLUE, (-Wq[0], 0, -Wq[1])) .T(-Wq[0] * 0.04, 0, -Wq[1] * 0.04))
        out.append(quad4([(q0[0] - Wq[0] * 0.4, EAVE, q0[1] - Wq[1] * 0.4), (q1[0] - Wq[0] * 0.4, EAVE, q1[1] - Wq[1] * 0.4),
                          (q1[0] - Wq[0] * 0.4, EAVE + 0.45, q1[1] - Wq[1] * 0.4),
                          (q0[0] - Wq[0] * 0.4, EAVE + 0.45, q0[1] - Wq[1] * 0.4)], STONE, (-Wq[0], 0, -Wq[1])))
        m0, m1 = (p0 + q0) / 2, (p1 + q1) / 2
        e0, e1 = p0 + Wv * 0.45, p1 + Wv * 0.45
        o0, o1 = q0 - Wq * 0.45, q1 - Wq * 0.45
        for f0, f1, c in ((0.0, 0.44, TILE), (0.44, 0.5, TILE_B), (0.5, 0.56, TILE_W), (0.56, 1.0, TILE)):
            for A0, A1, want in ((e0, e1, (Wv[0], 1, Wv[1])), (o0, o1, (-Wq[0], 1, -Wq[1]))):
                a0 = A0 + (A1 - A0) * f0; a1 = A0 + (A1 - A0) * f1
                b0 = m0 + (m1 - m0) * f0; b1 = m0 + (m1 - m0) * f1
                out.append(quad4([(a0[0], EAVE + 0.45, a0[1]), (a1[0], EAVE + 0.45, a1[1]), (b1[0], RIDGE, b1[1]),
                                  (b0[0], RIDGE, b0[1])], c, want))
        if i % 3 == 1:                                     # dormer on the outer slope
            t = 0.5
            c_ = q0 + (q1 - q0) * t; m_ = m0 + (m1 - m0) * t
            dpos = c_ + (m_ - c_) * 0.3
            Ud = U
            dm = [B(-0.9, 0.9, 12.5, 14.4, -1.2, 1.2, bc), frustum(1.05, 1.3, 14.4, 0.0, 1.3, 15.2, TILE).T(0, 0, 0),
                  quad(0.0, 13.4, -1.2, 0.7, 1.1, "-z", DARK)]
            out += placeall(dm, dpos[0], dpos[1], Ud, Wv)
    # the end walls of the stretch
    for k, cap_on in ((0, first_cap), (nb, last_cap)):
        if not cap_on:
            continue
        p, q = P[k], Q[k]
        m = (p + q) / 2
        d = (P[1] - P[0]) if k == 0 else (P[nb] - P[nb - 1])
        want = (-d[0], 0, -d[1]) if k == 0 else (d[0], 0, d[1])
        out.append(poly_v([(p[0], FOUND, p[1]), (q[0], FOUND, q[1]), (q[0], EAVE, q[1]), (m[0], RIDGE, m[1]),
                           (p[0], EAVE, p[1])], brick(0.95), want))
    # the last pair of columns at the end of the stretch
    p0, p1 = P[nb - 1], P[nb]
    d = p1 - p0; L = float(np.linalg.norm(d)); U = d / L
    Wv = np.array([-U[1], U[0]])
    if np.dot(Wv, np.array([0.0, CB]) - (p0 + p1) / 2) < 0:
        Wv = -Wv
    loc = [B(L + u - 0.19, L + u + 0.19, PLINTH, 5.3, -0.65, -0.27, MARBLE) for u in (-0.27, 0.27)]
    loc.append(B(L - 0.65, L + 0.65, 5.3, 8.4, -0.9, 0.0, brick()))
    out += placeall(loc, p0[0], p0[1], U, Wv)
    return out


# ── Puertas de Aragón and Navarra ────────────────────────────────────────────
PHI_P = math.radians(31.7)       # the right one (Puerta de Navarra on the south side); mirrored for the other
DPHI_P = math.radians(3.9)


def puerta():
    r_in = r_ell(PHI_P, IN_A, IN_B)
    R = np.array([math.cos(PHI_P), -math.sin(PHI_P)])           # outwards from the centre of the square
    T = np.array([R[1], -R[0]])
    o = np.array([0.0, CB]) + R * r_in
    Wv = -R                                                     # local w towards the square
    U = np.array([-Wv[1], Wv[0]])
    loc = []
    bc = brick()
    # porch with the monumental stair arch
    loc.append(B(-7.8, 7.8, FOUND, 14.0, -6.0, 0.0, bc))
    loc.append(B(-8.1, 8.1, 13.6, 14.2, -6.3, 0.3, STONE))
    loc += [m.T(0, 0, 0) for m in balustrade([(-7.6, 0.1), (7.6, 0.1)], STONE, None, 1.0, 3.0, 0.6, 14.2)]
    loc += arch_win(0.0, 0.0, 6.0, 10.5, 0.0, "+z")
    loc.append(quad(0.0, 12.3, 0.0, 7.5, 1.6, "+z", BLUE))
    loc.append(quad(0.0, 12.3, 0.02, 1.6, 1.6, "+z", YELLOW))
    # corner turrets (pyramidal roofs, 21–22 m)
    for s in (-1, 1):
        loc.append(B(s * 7.8 - 2.0, s * 7.8 + 2.0, FOUND, 18.0, -3.5, 0.5, brick(1.02)))
        loc.append(B(s * 7.8 - 2.2, s * 7.8 + 2.2, 17.6, 18.2, -3.7, 0.7, STONE))
        loc.append(frustum(2.2, 2.2, 18.2, 0.0, 0.0, 22.0, TILE_B).T(s * 7.8, 0, -1.5))
        loc.append(finial(22.0, 1.0).T(s * 7.8, 0, -1.5))
        loc += arch_win(s * 7.8, 14.6, 1.0, 2.2, 0.5, "+z")
    # main body, hipped roof
    loc.append(B(-9.8, 9.8, FOUND, 17.5, -21.4, -6.0, bc))
    loc.append(B(-10.1, 10.1, 17.2, 17.8, -21.7, -5.7, STONE))
    loc.append(frustum(10.2, 8.0, 17.8, 5.0, 0.0, 21.5, TILE).T(0, 0, -13.7))
    loc += win_row(-8.0, 8.0, 4, 14.8, 1.1, 2.0, -6.0, "+z")
    for s, nrm in ((-1, "-x"), (1, "+x")):
        loc += [m for m in win_row(-20.0, -7.0, 3, 13.5, 1.1, 2.4, s * 9.8, nrm)]
    # back part
    loc.append(B(-9.8, 9.8, FOUND, 14.0, -27.2, -21.4, bc))
    loc.append(frustum(10.0, 3.1, 14.0, 9.0, 0.0, 15.5, TILE).T(0, 0, -24.3))
    loc += win_row(-8.0, 8.0, 4, 3.0, 1.2, 2.6, -27.2, "-z") + win_row(-8.0, 8.0, 4, 8.5, 1.2, 2.6, -27.2, "-z")
    return placeall(loc, o[0], o[1], U, Wv)


# ── The ends: tower, its block, the end building ─────────────────────────────
TX, TZ = 122.25, 53.3


def tower():
    out = []
    bc = brick()
    # the block 19.5 × 20.4 m up to 20.5 m
    out.append(B(-9.75, 9.75, FOUND, 20.5, -10.2, 10.2, bc))
    out.append(B(-10.15, 10.15, 20.0, 20.8, -10.6, 10.6, STONE))
    for nrm, zf, along in (("-x", -9.75, "z"), ("+z", 10.2, "x"), ("-z", -10.2, "x"), ("+x", 9.75, "z")):
        out += arch_win(0.0, 0.0, 4.2, 8.5, zf, nrm)
        out += win_row(-7.5, 7.5, 3, 11.0, 1.3, 3.0, zf, nrm)
        out += win_row(-7.5, 7.5, 3, 15.8, 1.0, 2.2, zf, nrm)
        out.append(fq(0.0, 9.6, zf, 16.0, 0.4, nrm, BLUE))
    for (x0, z0, x1, z1) in ((-9.9, -10.3, 9.9, -10.3), (9.9, -10.3, 9.9, 10.3), (9.9, 10.3, -9.9, 10.3),
                             (-9.9, 10.3, -9.9, -10.3)):
        out += balustrade([(x0, z0), (x1, z1)], STONE, None, 0.9, 3.3, 0.7, 20.8)
    # the square shaft 11.2 m with its four domed corner turrets, 20.5–35.5 m
    out.append(B(-5.6, 5.6, 20.5, 35.2, -5.6, 5.6, brick(1.03)))
    for nrm, zf in (("-x", -5.6), ("+x", 5.6), ("-z", -5.6), ("+z", 5.6)):
        out += arch_win(0.0, 27.5, 1.6, 4.0, zf, nrm)
        out.append(fq(0.0, 24.0, zf, 2.4, 2.4, nrm, BLUE))
        out += arch_win(0.0, 31.6, 1.2, 2.4, zf, nrm)
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = sx * 5.6, sz * 5.6
            out.append(cyl(1.75, 1.75, 6.5, brick(0.98), 8).T(x, 20.5, z))
            out.append(cyl(1.95, 1.95, 0.4, STONE, 8).T(x, 27.0, z))
            out.append(dome(1.7, 1.9, TILE_B, 8).T(x, 27.4, z))
            out.append(finial(29.3, 1.3).T(x, 0, z))
    out.append(B(-6.1, 6.1, 35.0, 35.8, -6.1, 6.1, STONE))
    for (x0, z0, x1, z1) in ((-5.9, -5.9, 5.9, -5.9), (5.9, -5.9, 5.9, 5.9), (5.9, 5.9, -5.9, 5.9), (-5.9, 5.9, -5.9, -5.9)):
        out += balustrade([(x0, z0), (x1, z1)], STONE, None, 0.8, 3.0, 0.6, 35.8)
    # belfry with white columns, 35.8–43.5 m
    out.append(B(-3.3, 3.3, 35.8, 42.6, -3.3, 3.3, DARK))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(B(sx * 4.3 - 0.55, sx * 4.3 + 0.55, 35.8, 42.6, sz * 4.3 - 0.55, sz * 4.3 + 0.55, bc))
    for u in (-1.6, 1.6):
        for x, z in ((u, -4.1), (u, 4.1), (-4.1, u), (4.1, u)):
            out.append(B(x - 0.22, x + 0.22, 35.8, 42.6, z - 0.22, z + 0.22, MARBLE))
    out.append(B(-4.9, 4.9, 42.6, 43.6, -4.9, 4.9, STONE))
    # upper stage with pinnacles, 43.6–47 m
    out.append(B(-3.6, 3.6, 43.6, 47.0, -3.6, 3.6, brick(1.04)))
    for nrm, zf in (("-x", -3.6), ("+x", 3.6), ("-z", -3.6), ("+z", 3.6)):
        out.append(fq(0.0, 45.3, zf, 1.6, 1.6, nrm, BLUE))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(finial(43.6, 2.6, STONE).T(sx * 4.4, 0, sz * 4.4))
    out.append(cyl(3.9, 3.9, 0.4, STONE, 8).T(0, 47.0, 0))
    # octagonal drum, round stage with its balconies, ceramic dome, lantern and spire
    out.append(cyl(3.3, 3.1, 4.0, brick(1.02), 8).T(0, 47.4, 0))
    out.append(cyl(3.5, 3.5, 0.4, STONE, 12).T(0, 51.0, 0))
    out.append(cyl(2.6, 2.6, 7.0, brick(1.0), 12).T(0, 51.4, 0))
    for k in range(6):
        a = k * math.pi / 3 + math.pi / 6
        out.append(B(-0.35, 0.35, 53.0, 56.5, -0.05, 0.05, DARK).R(0, math.pi / 2 - a, 0).T(2.62 * math.cos(a), 0, 2.62 * math.sin(a)))
    out.append(cyl(3.3, 3.3, 0.35, STONE, 12).T(0, 58.4, 0))
    out.append(lathe([(3.0, 0.0), (2.95, 1.2), (2.6, 2.6), (1.9, 3.8), (1.0, 4.6), (0.0, 4.9)], GREEN_DOME, 12).T(0, 58.75, 0))
    out.append(cyl(0.95, 0.85, 3.2, MARBLE, 8).T(0, 63.4, 0))
    out.append(dome(1.05, 1.2, GREEN_DOME, 8).T(0, 66.6, 0))
    out.append(lathe([(0.32, 0.0), (0.22, 1.5), (0.12, 3.0), (0.03, 6.2), (0.0, 6.2)], IRON, 6).T(0, 67.8, 0))
    out.append(sphere(0.3, YELLOW, 6, 4).T(0, 69.6, 0))
    return [m.T(TX, 0, TZ) for m in out]


def end_buildings():
    out = []
    bc = brick()
    # connecting body between the tower block and the end building
    out.append(B(131.9, 141.2, FOUND, 15.0, 40.8, 66.4, bc))
    out.append(frustum(4.9, 13.0, 15.0, 0.0, 12.5, 17.5, TILE).T(136.55, 0, 53.6))
    out += win_row(133.0, 140.0, 2, 3.0, 1.2, 2.8, 66.4, "+z") + win_row(133.0, 140.0, 2, 9.0, 1.1, 2.4, 66.4, "+z")
    # the end building (the old Museum), 30 × 27 m
    x0, x1, z0, z1 = 141.0, 170.8, 40.1, 66.8
    xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
    out.append(B(x0, x1, FOUND, 15.0, z0, z1, bc))
    out.append(B(x0 - 0.4, x1 + 0.4, 14.6, 15.4, z0 - 0.4, z1 + 0.4, STONE))
    out.append(frustum(15.3, 13.75, 15.4, 8.0, 6.5, 18.6, TILE).T(xc, 0, zc))
    out.append(frustum(8.0, 6.5, 18.6, 0.0, 0.0, 19.6, TILE_B, top=False).T(xc, 0, zc))
    for nrm, zf, a0, a1, n in (("+z", z1, x0 + 5, x1 - 5, 5), ("-z", z0, x0 + 5, x1 - 5, 5),
                               ("+x", x1, z0 + 5, z1 - 5, 4)):
        out += win_row(a0, a1, n, 2.6, 1.4, 3.2, zf, nrm) + win_row(a0, a1, n, 8.6, 1.2, 2.8, zf, nrm)
        mid = (a0 + a1) / 2
        out.append(fq(mid, 7.2, zf, a1 - a0, 0.45, nrm, BLUE))
    out += arch_win(xc, 0.0, 3.4, 6.5, z1, "+z")
    for cx in (145.0, 167.0):
        for cz in (43.35, 63.95):
            out.append(B(cx - 2.3, cx + 2.3, FOUND, 18.0, cz - 2.3, cz + 2.3, brick(1.03)))
            out.append(B(cx - 2.55, cx + 2.55, 17.6, 18.3, cz - 2.55, cz + 2.55, STONE))
            out.append(cyl(1.6, 1.6, 0.8, brick(1.0), 8).T(cx, 18.3, cz))
            out.append(dome(1.6, 1.9, TILE_B, 8).T(cx, 19.1, cz))
            out.append(finial(21.0, 1.2).T(cx, 0, cz))
            for nrm, zf, cc in (("+z", cz + 2.3, cx), ("-z", cz - 2.3, cx), ("+x", cx + 2.3, cz), ("-x", cx - 2.3, cz)):
                out += arch_win(cc, 15.6, 0.9, 1.8, zf, nrm)
    return out


# ── Central building ─────────────────────────────────────────────────────────
def central():
    out = []
    # side blocks (24 m), right half; mirrored below
    half = []
    bc = brick()
    half.append(B(8.0, 41.0, FOUND, 20.5, -140.3, -90.8, bc))
    half.append(B(7.6, 41.4, 20.1, 20.9, -140.7, -90.4, STONE))
    half.append(frustum(16.9, 25.0, 20.9, 9.0, 17.0, 24.5, TILE).T(24.5, 0, -115.55))
    half += win_row(11.0, 30.0, 4, 9.5, 1.3, 3.0, -90.8, "+z") + win_row(11.0, 30.0, 4, 15.0, 1.2, 2.8, -90.8, "+z")
    half += win_row(-136.0, -116.0, 4, 13.0, 1.2, 2.8, 41.0, "+x") + win_row(-136.0, -116.0, 4, 16.8, 1.0, 2.2, 41.0, "+x")
    half += win_row(11.0, 38.0, 5, 3.0, 1.3, 3.0, -140.3, "-z") + win_row(11.0, 38.0, 5, 9.0, 1.3, 3.0, -140.3, "-z")
    half += win_row(11.0, 38.0, 5, 15.0, 1.1, 2.6, -140.3, "-z")
    half.append(quad(24.5, 13.0, -90.8, 30.0, 0.5, "+z", BLUE))
    # the arcade of the central building towards the square, ground floor (like the wings, straight)
    for k in range(5):
        u0 = 9.0 + k * 6.0
        half.append(B(u0 - 0.3, u0 + 0.3, PLINTH, 5.6, -90.6, -90.1, MARBLE))
        half.append(arch_block(u0 + 0.5, u0 + 5.5, 5.6, 8.0, -90.8, -90.0, bc, 8))
        half += arch_win(u0 + 3.0, PLINTH, 4.2, 5.6, -90.84, "+z", SHADE)
    half.append(B(8.0, 41.0, FOUND, PLINTH, -90.8, -89.8, BRICK_D))
    # front corner turrets at x = ±34 (to 31 m)
    half.append(B(31.0, 37.0, FOUND, 24.0, -95.7, -89.7, brick(1.03)))
    half.append(B(30.7, 37.3, 23.6, 24.3, -96.0, -89.4, STONE))
    half.append(cyl(2.2, 2.2, 2.5, brick(1.0), 8).T(34.0, 24.3, -92.7))
    half.append(dome(2.2, 2.6, TILE_B, 8).T(34.0, 26.8, -92.7))
    half.append(finial(29.4, 1.6).T(34.0, 0, -92.7))
    half += arch_win(34.0, 19.0, 1.2, 2.8, -89.7, "+z")
    # back turrets (to 29 m)
    half.append(B(7.4, 13.6, FOUND, 26.0, -172.5, -165.9, brick(1.02)))
    half.append(dome(2.0, 2.2, TILE_B, 8).T(10.5, 26.0, -169.2))
    half.append(finial(28.2, 1.2).T(10.5, 0, -169.2))
    out += both_x(half)
    # middle part and the front body (26 m) with the portal and its loggia
    out.append(B(-8.0, 8.0, FOUND, 21.5, -127.5, -91.8, bc))
    out.append(frustum(8.3, 17.9, 21.5, 2.0, 14.0, 23.5, TILE).T(0, 0, -109.65))
    out.append(B(-9.1, 9.1, FOUND, 26.0, -92.0, -84.0, brick(1.04)))
    out.append(B(-9.5, 9.5, 25.6, 26.4, -92.4, -83.6, STONE))
    out += balustrade([(-9.2, -83.8), (9.2, -83.8)], STONE, None, 1.0, 3.0, 0.6, 26.4)
    out.append(lathe([(0.0, 0.0), (2.6, 0.0), (2.6, 1.6), (0.0, 3.4)], STONE, 4).R(0, math.pi / 4, 0).S(1.4, 1, 0.3).T(0, 26.4, -84.3))
    for s in (-1, 1):
        out.append(finial(26.4, 2.4).T(s * 8.6, 0, -84.4))
    out += arch_win(0.0, 9.5, 5.0, 9.0, -84.0, "+z")
    out.append(quad(0.0, 20.5, -84.0, 7.0, 2.6, "+z", BLUE))
    out.append(quad(0.0, 20.5, -83.96, 2.4, 2.4, "+z", YELLOW))
    out += win_row(-7.0, 7.0, 3, 22.8, 1.0, 2.0, -84.0, "+z")
    # the great hall (hipped, 27 m) and the back body with the octagon (pyramid, 28 m)
    out.append(B(-9.2, 9.2, FOUND, 24.0, -140.0, -127.5, bc))
    out.append(frustum(9.6, 6.6, 24.0, 3.0, 0.0, 27.5, TILE).T(0, 0, -133.75))
    out.append(B(-17.0, 17.0, FOUND, 20.0, -172.5, -139.0, bc))
    out.append(B(-17.4, 17.4, 19.6, 20.3, -172.9, -138.6, STONE))
    out.append(frustum(17.2, 16.9, 20.3, 12.0, 11.5, 22.3, TILE).T(0, 0, -155.75))
    out.append(cyl(9.0, 9.0, 3.6, brick(1.02), 8).R(0, math.pi / 8, 0).T(0, 20.0, -158.7))
    out.append(cyl(9.6, 0.0, 5.0, TILE, 8).R(0, math.pi / 8, 0).T(0, 23.6, -158.7))
    out.append(finial(28.6, 1.6).T(0, 0, -158.7))
    out += win_row(-15.0, 15.0, 6, 3.0, 1.3, 3.0, -172.5, "-z") + win_row(-15.0, 15.0, 6, 10.0, 1.3, 3.0, -172.5, "-z")
    out += arch_win(0.0, 0.0, 4.0, 7.0, -172.54, "-z")
    # the loggia in front of the portal, between the two central bridges
    LZ0, LZ1 = -84.0, -60.4
    out.append(B(-8.6, 8.6, 7.4, 8.4, LZ0, LZ1, STONE))
    out.append(B(-8.4, 8.4, 0.0, 0.05, LZ0, LZ1, (0.70, 0.60, 0.52)))
    out += balustrade([(-8.3, LZ0 + 0.3), (-8.3, LZ1 - 0.3), (8.3, LZ1 - 0.3), (8.3, LZ0 + 0.3)], STONE, None, 1.0, 4.7, 0.6, 8.4)
    n = 5
    bay = (LZ1 - LZ0) / n
    for s in (-1, 1):
        for k in range(n + 1):
            z = LZ0 + k * bay
            out.append(B(s * 8.1 - 0.4, s * 8.1 + 0.4, 0.0, 4.6, z - 0.4, z + 0.4, MARBLE))
        for k in range(n):
            z0 = LZ0 + k * bay
            a = arch_block(z0 + 0.4, z0 + bay - 0.4, 4.6, 7.4, -0.4, 0.4, bc, 8)
            # arch_block runs along x: turn it to run along z at x = ±8.1
            a.v = np.stack([a.v[:, 2] + s * 8.1, a.v[:, 1], a.v[:, 0]], 1); a.f = a.f[:, ::-1]
            out.append(a)
    for k, (u0, u1) in enumerate(((-8.1, -3.0), (-3.0, 3.0), (3.0, 8.1))):
        out.append(arch_block(u0 + 0.4, u1 - 0.4, 4.6, 7.4, LZ1 - 0.4, LZ1 + 0.4, bc, 8))
    for x in (-3.0, 3.0):
        out.append(B(x - 0.4, x + 0.4, 0.0, 4.6, LZ1 - 0.4, LZ1 + 0.4, MARBLE))
    out.append(B(-8.5, 8.5, 4.6, 7.4, LZ0 - 0.4, LZ0 + 0.4, bc))
    # flower vases of the steps (OSM nodes)
    for x in (-17.0, -8.9, 8.0, 16.3):
        out.append(lathe([(0.0, 0.0), (0.35, 0.0), (0.25, 0.4), (0.5, 0.9), (0.4, 1.3), (0.0, 1.3)], BLUE, 8).T(x, 0.0, -43.4))
    return out


# ── Trees of the Parque de María Luisa around it ─────────────────────────────
def blob(cx, cy, cz, r, flat, col, seed, seg=7, rings=5):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.3, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def broadleaf(x, z, h, crown, seed):
    rr = np.random.default_rng(seed)
    BK = (0.40, 0.34, 0.27)
    FOL = (0.24, 0.36, 0.17) if seed % 3 else (0.28, 0.38, 0.19)
    out = [tube([(x, -1.0, z), (x + rr.normal(0, 0.2), h * 0.5, z + rr.normal(0, 0.2))], 0.32, BK, 6)]
    cy, rxz, ry = h * 0.62, crown / 2, h * 0.3
    for k in range(7):
        u = rr.normal(size=3); u /= np.linalg.norm(u)
        u[1] = abs(u[1]) * 0.8 - 0.2
        out.append(blob(x + u[0] * rxz * 0.55, cy + u[1] * ry * 0.7, z + u[2] * rxz * 0.55,
                        crown * (0.30 + 0.06 * rr.random()), 0.8, FOL, seed + k))
    return out


def palm(x, z, h, seed):
    rr = np.random.default_rng(seed)
    lean = rr.normal(0, 0.35, 2)
    top = np.array((x + lean[0], h, z + lean[1]))
    out = [tube([(x, -1.0, z), (x + lean[0] * 0.4, h * 0.5, z + lean[1] * 0.4), tuple(top)], 0.28, (0.47, 0.40, 0.31), 6)]
    out.append(blob(top[0], top[1] + 0.1, top[2], 1.0, 0.8, (0.26, 0.36, 0.16), seed, 7, 4))
    for k in range(10):
        a = k * 2 * math.pi / 10 + rr.normal(0, 0.2)
        mid = top + np.array((1.8 * math.cos(a), 0.6, 1.8 * math.sin(a)))
        tip = top + np.array((3.6 * math.cos(a), -1.2, 3.6 * math.sin(a)))
        out.append(tube([tuple(top), tuple(mid), tuple(tip)], 0.35, (0.30, 0.42, 0.18), 4))
    return out


def tree_spots():
    pts = []
    rr = np.random.default_rng(7)
    for k in range(8):                                          # the garden strip of the Avenida Isabel la Católica
        x = 30 + 18 * k
        for s in (-1, 1):
            pts.append((s * x + rr.normal(0, 1.5), 85 + rr.normal(0, 1.5), "b"))
    for z0, xs in ((118, [38, 64, 90, 116, 142, 168]), (146, [44, 70, 96, 122, 150, 178, 204])):
        for x in xs:
            for s in (-1, 1):
                pts.append((s * x + rr.normal(0, 3), z0 + rr.normal(0, 4), "b"))
    for z in (-95, -70, -45, -20, 5, 30, 55):                   # the park on both sides, beyond the streets
        for s in (-1, 1):
            x = 200 + 18 * rr.random() if z > -60 else 175 + 15 * rr.random()
            pts.append((s * x, z + rr.normal(0, 3), "b"))
    for x, z in ((108, 100), (124, 105), (140, 100), (154, 106)):   # palms by the towers
        for s in (-1, 1):
            pts.append((s * x + rr.normal(0, 1), z + rr.normal(0, 1), "p"))
    return pts


def trees():
    out = []
    for i, (x, z, k) in enumerate(tree_spots()):
        if k == "p":
            out += palm(x, z, 11 + 3 * ((i * 7) % 5) / 4, 300 + i)
        else:
            out += broadleaf(x, z, 11 + (i * 13 % 7), 8.5 + (i * 5 % 4), 100 + i)
    return out


# ── Assembly ─────────────────────────────────────────────────────────────────
def wings():
    out = []
    pin_c = phi_at_x(39.5, IN_A, IN_B)
    pout_c = phi_at_x(39.5, OUT_A, OUT_B)
    pin_e = phi_at_z(41.5, IN_A, IN_B)
    pout_e = phi_at_z(41.5, OUT_A, OUT_B)
    a = PHI_P + DPHI_P
    b = PHI_P - DPHI_P
    half = []
    half += wing_section(pin_c, a, pout_c, a, 14)
    half += wing_section(b, pin_e, b, pout_e, 14)
    half += puerta()
    half += tower()
    half += end_buildings()
    out += both_x(half)
    return out


def main():
    parts = {
        "ground": ground(),
        "canal_balustrades": canal_balustrades(),
        "bridges": sum((bridge(*b) for b in BRIDGES), []),
        "fountain": fountain(),
        "wings": wings(),
        "central_building": central(),
        "trees": trees(),
    }
    out_dir = ROOT / "models" / "Q956018"
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes = [(k, merge(v)) for k, v in parts.items()]
    for k, m in meshes:
        if k != "trees":
            m.T(0, PL, 0)
    for k, m in meshes:
        print(f"{k:20s} {m.tris:7d} tris")
    allv = np.vstack([m.v for _, m in meshes])
    print("extent x %.1f..%.1f y %.1f..%.1f z %.1f..%.1f" % (allv[:, 0].min(), allv[:, 0].max(), allv[:, 1].min(),
                                                           allv[:, 1].max(), allv[:, 2].min(), allv[:, 2].max()))
    tris, size = write_glb(out_dir / "model.glb", meshes, roughness=0.85)
    print(f"model.glb: {tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
