"""
Puente de San Martín, Toledo (Q1518670) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: medieval bridge over the Tagus on the west side of Toledo, first built in the 13th century, burnt
about 1355 and damaged in 1368, rebuilt about 1390 by archbishop Pedro Tenorio, who made the great central arch
and the two crenellated gate-towers at its ends; the approaches widened under Carlos II, the outer tower and the
inner face of the city tower bear 16th-century arms (Charles V's imperial eagle between two seated kings).
Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 19735463 (man_made=bridge): the deck 126.6 m long between the towers and 6.4 m wide,
  axis at 42.4° (the footway, way 23495005); the piers seen from above: the big pier on the city side of the main
  arch (x −33.0 to −20.4, 12.6 m) with its two rounded buttresses (3.3 m out downstream, 4.2 m upstream), and the
  two rectangular buttresses of the piers at x 20.1–25.4 and −51.3 to −46.6 (1–1.6 m out). So the main arch
  spans 40.5 m (Wikipedia: 40 m). Way 257932774: the city (north-east) tower, an irregular hexagon of 15 × 17 m
  with the gate house on the bridge axis; way 257932776: the outer (south-west) tower, 13 × 17 m.
- IGN MDT05 (tools/terrain.py -> terrain.json): the Tagus at 443.0 m; the road beyond the outer tower at
  464–465 m (+21.5 m), the street along the city tower at 467–468 m (+24.5 m). So the deck runs from +21.5 m at
  the outer tower up to +24.5 m at the city tower.
- Photos on Commons (heights by proportion, ±10 %): the pointed central arch rises about 21 m over the water
  from springings just above it, the deck about 24–25 m; on the south-west side a stilted semicircular arch of
  about 17 m and a small one of about 7 m next to the tower; on the city side two semicircular arches of about
  13.6 and 10 m, also stilted; the outer tower about 16 m over the deck, with a pointed horseshoe arch, a statue
  niche, a gallery of seven small arches and pyramid-capped merlons; the city tower about 22 m over the street,
  the gate house on its bridge side about 13.5 m to the eaves with a hipped tiled roof.

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the river (443.0 m); the bridge runs along X (+X to the south-west,
222.4°, towards the outer tower), the downstream (north-west) elevation faces +Z (312.4°); origin on the water
under the middle of the main arch, on the line x = 0 across the deck (deck centre at z = 0.2).

    python model_sources/Q1518670_puente_de_san_martin_toledo.py   -> models/Q1518670/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import damkit as K  # noqa: E402
import toledokit as T  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, merge, box, cyl, lathe, extrude, triangulate, fbm, normals, offset, write_glb  # noqa: E402

GRANITE = np.array((0.87, 0.82, 0.73))
SPANDREL = np.array((0.86, 0.80, 0.70))
TOWER = np.array((0.84, 0.785, 0.69))
PLASTER = np.array((0.83, 0.755, 0.64))
COURSE = np.array((0.84, 0.725, 0.60))
TILE = np.array((0.60, 0.35, 0.25))
LIGHT = np.array((0.84, 0.81, 0.74))
PAVING = np.array((0.62, 0.61, 0.59))
DARK = np.array((0.15, 0.13, 0.12))
IRON = (0.12, 0.11, 0.10)

ZC, W = 0.2, 3.2                           # deck centre line and half width (OSM z −3.0 to 3.4)
X_NE, X_SW = -65.3, 60.9                   # the bridge faces of the city tower and of the outer tower

# MDT05 ground along the axis (lowest across the deck), metres above the river (443.0 m)
GROUND = [(-96, 27.2), (-88, 24.0), (-84, 22.2), (-80, 20.0), (-76, 17.7), (-72, 15.2), (-68, 12.3), (-64, 9.5),
          (-60, 6.9), (-56, 4.4), (-52, 2.0), (-48, 1.0), (-44, 0.4), (-40, 0.0), (32, 0.0), (36, 0.5), (40, 1.6),
          (44, 4.0), (48, 6.2), (52, 8.9), (56, 10.5), (60, 12.3), (64, 14.5), (68, 16.7), (72, 18.5), (76, 19.9),
          (80, 20.7), (84, 21.1), (88, 21.5)]
DECK = [(-80.0, 24.5), (X_NE, 24.5), (0.0, 24.4), (X_SW, 22.0), (78.0, 21.5)]

# arches from the city to the outer tower: (west end, east end, springing, kind)
MAIN = (-20.4, 20.1, 1.0, 21.0)            # pointed: xa, xb, springing, radius of the two arcs (rise 21 m)
ARCHES = [(-61.3, -51.3, 17.4), (-46.6, -33.0, 15.6), (25.4, 42.4, 12.6), (46.4, 53.4, 17.1)]


def ground(x):
    xs, ys = zip(*GROUND)
    return float(np.interp(x, xs, ys))


def deck(x):
    xs, ys = zip(*DECK)
    return float(np.interp(x, xs, ys))


def tint(c, v, seed, amp=0.10, freq=0.35):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.10):
    m.c = tint(c, m.v, seed, amp)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def prism_xy(poly, z0, z1, c):
    """A prism from an outline drawn in the (x, y) plane (an elevation), from z0 to z1."""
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


def prism_zy(poly, x0, x1, c):
    """The same with the outline in the (z, y) plane, extruded along x (a wall across the bridge axis)."""
    m = prism_xy(poly, x0, x1, c)
    m.v = m.v[:, [2, 1, 0]]
    m.f = m.f[:, ::-1]
    return m


def semi(xa, xb, ys, n=24, extra=0.0):
    xc, r = (xa + xb) / 2, (xb - xa) / 2 + extra
    return [(xc + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, 0, n + 1)]


def pointed(xa, xb, ys, R, n=16, extra=0.0):
    """Intrados (or, with extra, extrados) of a pointed arch of two arcs of radius R, left to right."""
    xm = (xa + xb) / 2
    cl, cr, r = xa + R, xb - R, R + extra
    at = math.acos(max(-1.0, min(1.0, (xm - cl) / r)))
    left = [(cl + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, at, n + 1)]
    right = [(cr + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi - at, 0, n + 1)]
    return left + right[1:]


def ring_prism(outer, inner, z0, z1, c):
    return prism_xy(outer + inner[::-1], z0, z1, c)


def clip(P, lo=None, hi=None):
    """Sutherland–Hodgman: the part of polygon P (x, z) with lo <= z <= hi."""
    def cut(P, keep, zc):
        out = []
        for i in range(len(P)):
            a, b = P[i - 1], P[i]
            ia, ib = keep(a[1]), keep(b[1])
            if ia != ib:
                t = (zc - a[1]) / (b[1] - a[1])
                out.append((a[0] + t * (b[0] - a[0]), zc))
            if ib:
                out.append(b)
        return out
    if lo is not None:
        P = cut(P, lambda z: z >= lo, lo)
    if hi is not None and P:
        P = cut(P, lambda z: z <= hi, hi)
    return P


def edge_box(p0, p1, t0, t1, y0, y1, d0, d1, c):
    """A box lying along the edge p0 -> p1 (x, z) of a plan, between fractions t0..t1 of it, from y0 to y1, and
    from d0 to d1 metres off the edge (positive to the left of the edge direction)."""
    (xa, za), (xb, zb) = p0, p1
    L = math.hypot(xb - xa, zb - za)
    ux, uz = (xb - xa) / L, (zb - za) / L
    nx, nz = -uz, ux
    tm, dm = (t0 + t1) / 2, (d0 + d1) / 2
    ang = math.atan2(-uz, ux)
    m = box(L * (t1 - t0), y1 - y0, abs(d1 - d0), c).R(0, ang, 0)
    return m.T(xa + ux * L * tm + nx * dm, y0, za + uz * L * tm + nz * dm)


def merlons_ring(P, y0, c, w=0.75, h=1.0, t=0.55, gap=0.6, inset=0.3, caps=True):
    """Merlons with little pyramid caps all along a closed plan P (x, z), set inset metres inside its edge."""
    Q = offset(P, -inset)
    out = []
    for i in range(len(Q)):
        (xa, za), (xb, zb) = Q[i], Q[(i + 1) % len(Q)]
        L = math.hypot(xb - xa, zb - za)
        n = max(1, int((L + gap) / (w + gap)))
        ang = math.atan2(-(zb - za), xb - xa)
        for k in range(n):
            s = (k + 0.5) / n
            x, z = xa + (xb - xa) * s, za + (zb - za) * s
            out.append(box(w, h, t, c).R(0, ang, 0).T(x, y0, z))
            if caps:
                out.append(cyl(w * 0.62, 0.0, 0.32, c, 4).R(0, ang + math.pi / 4, 0).T(x, y0 + h, z))
    return out


def parapet_ring(P, y0, y1, t, c):
    return extrude(P, y0, y1, c, holes=[offset(P, -t)])


def hip_roof(P, y0, h, c, over=0.45):
    """A hipped roof over a convex-ish plan: every eave edge rises to a ridge along the long axis."""
    Q = np.array(offset(P, over))
    cen = Q.mean(0)
    d = Q - cen
    cov = d.T @ d
    w, v = np.linalg.eigh(cov)
    ax = v[:, 1]
    proj = d @ ax
    across = d @ v[:, 0]
    half = max(0.0, (proj.max() - proj.min()) / 2 - (across.max() - across.min()) / 2)
    mid = cen + ax * (proj.max() + proj.min()) / 2
    R0, R1 = mid - ax * half, mid + ax * half
    V, F = [], []
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]
        ra = R0 if np.dot(a - mid, ax) < 0 else R1
        rb = R0 if np.dot(b - mid, ax) < 0 else R1
        o = len(V)
        V += [(a[0], y0, a[1]), (b[0], y0, b[1]), (rb[0], y0 + h, rb[1])]
        F.append((o, o + 2, o + 1))
        if not np.allclose(ra, rb):
            o = len(V)
            V += [(a[0], y0, a[1]), (rb[0], y0 + h, rb[1]), (ra[0], y0 + h, ra[1])]
            F.append((o, o + 2, o + 1))
    m = Mesh(V, F, c)
    a, b, cc = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, cc - a)[:, 1] < 0                    # wind every face upwards
    m.f[down] = m.f[down][:, ::-1]
    return m


def passage_block(P, y0, y1, zlo, zhi, spring, c, seed):
    """A tower body from plan P (x, z) between y0 and y1, pierced along x by an arched passage zlo..zhi
    (semicircular, springing at spring, floor at y0)."""
    parts = []
    for part in (clip(P, hi=zlo), clip(P, lo=zhi)):
        if len(part) >= 3:
            parts.append(paint(extrude(part, y0, y1, c), c, seed))
    mid = clip(P, lo=zlo, hi=zhi)
    xs = [p[0] for p in mid]
    x0, x1 = min(xs), max(xs)
    r = (zhi - zlo) / 2
    zc = (zlo + zhi) / 2
    arch = [(zlo, y1), (zlo, spring)] + [(zc - r * math.cos(a), spring + r * math.sin(a)) for a in np.linspace(0, math.pi, 13)][1:-1] + \
           [(zhi, spring), (zhi, y1)]
    parts.append(paint(prism_zy(arch, x0, x1, c), c, seed + 1))
    parts.append(B(x0, x1, y0 - 0.02, y0 + 0.02, zlo, zhi, PAVING))
    return parts, (x0, x1)


def shape(zc, y0, w, h, top):
    """Outline of an opening or panel, from its bottom-left corner up and over to its bottom-right corner."""
    pts = [(zc - w / 2, y0)]
    if top == "round":
        r = w / 2
        pts += [(zc + r * math.cos(a), y0 + h - r + r * math.sin(a)) for a in np.linspace(math.pi, 0, 11)]
    elif top == "pointed":
        R = w * 0.8
        pts += pointed(zc - w / 2, zc + w / 2, y0 + h - math.sqrt(R ** 2 - (R - w / 2) ** 2), R, 6)
    else:
        pts += [(zc - w / 2, y0 + h), (zc + w / 2, y0 + h)]
    pts.append((zc + w / 2, y0))
    return pts


def x_plate(xf, sg, zc, y0, w, h, c, d=0.06, top="round", hole=None):
    """A thin plate on a face normal to x (sg = +1 for a +x face): an opening, a panel, an arched niche; with
    hole = (w, h, top) it becomes a frame around an opening that reaches its foot (a gate)."""
    pts = shape(zc, y0, w, h, top)
    if hole:
        pts += shape(zc, y0, *hole)[::-1]
    xa, xb = sorted((xf, xf + sg * d))
    return prism_zy(pts, xa, xb, c)


def curved_wall(pts, y0, y1, t, c):
    return merge([edge_box(p0, p1, 0.0, 1.0, y0, y1, -t / 2, t / 2, c) for p0, p1 in zip(pts[:-1], pts[1:])])


# ── The bridge body ──────────────────────────────────────────────────────────
def ring_cap(P, y, tip, c):
    """The sloping stones on top of a cutwater: from its plan at y to one point."""
    V, F = [], []
    for a, b in zip(P, P[1:] + P[:1]):
        o = len(V)
        V += [(a[0], y, a[1]), (b[0], y, b[1]), tip]
        n = np.cross(np.subtract(V[o + 1], V[o]), np.subtract(V[o + 2], V[o]))
        F.append((o, o + 1, o + 2) if n[1] > 0 else (o, o + 2, o + 1))
    return Mesh(V, F, c)


def body():
    parts = []
    top = [(x, deck(x)) for x in np.linspace(X_NE, X_SW, 32)]
    b = []

    def down_to_ground(x0, x1, n=3):
        for x in np.linspace(x0, x1, n):
            b.append((x, min(ground(x) - 2.5, -3.0) if ground(x) < 0.3 else ground(x) - 2.5))

    down_to_ground(X_SW, 53.4)
    a1 = ARCHES[3]
    b.append((53.4, a1[2])); b += semi(a1[0], a1[1], a1[2], 14)[::-1][1:-1]; b.append((46.4, a1[2]))
    down_to_ground(46.4, 42.4, 2)
    a2 = ARCHES[2]
    b.append((42.4, a2[2])); b += semi(a2[0], a2[1], a2[2], 24)[::-1][1:-1]; b.append((25.4, a2[2]))
    b += [(25.4, -3.0), (20.1, -3.0), (20.1, MAIN[2])]
    b += pointed(MAIN[0], MAIN[1], MAIN[2], MAIN[3], 18)[::-1][1:-1]
    b += [(-20.4, MAIN[2]), (-20.4, -3.0), (-33.0, -3.0)]
    a4 = ARCHES[1]
    b.append((-33.0, a4[2])); b += semi(a4[0], a4[1], a4[2], 20)[::-1][1:-1]; b.append((-46.6, a4[2]))
    down_to_ground(-46.6, -51.3, 2)
    a5 = ARCHES[0]
    b.append((-51.3, a5[2])); b += semi(a5[0], a5[1], a5[2], 16)[::-1][1:-1]; b.append((-61.3, a5[2]))
    down_to_ground(-61.3, X_NE, 2)
    m = prism_xy(top + b, ZC - W, ZC + W, SPANDREL)
    n = normals(m)
    paint(m, SPANDREL, 3)
    up = n[:, 1] > 0.8
    m.c[up] = tint(PAVING, m.v[up], 4, 0.06)
    parts.append(m)

    # voussoirs and imposts
    z0, z1 = ZC - W - 0.07, ZC + W + 0.07
    parts.append(paint(ring_prism(pointed(*MAIN, 18, 1.6), pointed(*MAIN, 18), z0, z1, GRANITE), GRANITE, 5))
    for k, (xa, xb, ys) in enumerate(ARCHES):
        t = 1.2 if xb - xa > 12 else 0.95
        parts.append(paint(ring_prism(semi(xa, xb, ys, 18, t), semi(xa, xb, ys, 18), z0, z1, GRANITE), GRANITE, 6 + k))
        for x0, x1 in ((xa - 0.5, xa), (xb, xb + 0.5)):
            parts.append(B(x0, x1, ys - 0.4, ys, z0 - 0.05, z1 + 0.05, GRANITE * 1.05))
    # the piers in ashlar (lighter than the spandrels)
    for xa, xb in ((-51.3, -46.6), (-33.0, -20.4), (20.1, 25.4), (42.4, 46.4)):
        yb = -3.0 if ground((xa + xb) / 2) < 0.3 else ground((xa + xb) / 2) - 2.5
        top_y = {(-51.3): 17.4, (-33.0): 15.6, 20.1: 12.6, 42.4: 12.6}[xa]
        parts.append(paint(B(xa, xb, yb, top_y, z0 + 0.03, z1 - 0.03, GRANITE * 0.98), GRANITE * 0.98, 15))

    # the big pier on the city side: rounded buttresses, stepped upstream, a round balcony downstream
    xc, ax = -26.7, 6.3
    yd = deck(xc)

    def half_ellipse(zb, bz, a=ax, n=14):
        s = 1 if bz > 0 else -1
        return [(xc + a * math.cos(t), zb + bz * math.sin(t)) for t in np.linspace(0, math.pi, n + 1)][::s]

    up_b = half_ellipse(ZC + W, 3.3)
    parts.append(paint(extrude(up_b, -3.0, yd, GRANITE, top_c=PAVING), GRANITE, 20))
    for k, (y1, gr) in enumerate(((3.0, 1.6), (7.0, 0.8))):
        parts.append(paint(extrude(half_ellipse(ZC + W, 3.3 + gr, ax + gr * 0.6), -3.0, y1, GRANITE * 0.96), GRANITE * 0.96, 21 + k))
    parts.append(paint(curved_wall(half_ellipse(ZC + W, 3.05, ax - 0.25, 18), yd, yd + 1.0, 0.45, GRANITE * 1.02),
                       GRANITE * 1.02, 23))
    parts.append(paint(extrude(half_ellipse(ZC + W, 3.55, ax + 0.25), yd - 0.9, yd - 0.4, GRANITE * 1.06), GRANITE * 1.06, 24))
    zs = ZC - W                                                           # the great stepped cutwater, upstream (orthophoto, photographs)
    for k in range(9):
        y1, f = 3.6 + 2.15 * k, 1 - k / 9.5
        g = [(-20.45, zs + 0.3), (-20.45, zs - 4.0 - 6.0 * f), (-21.6, zs - 5.0 - 9.0 * f), (-26.0 - 4.0 * f, zs - 3.0 - 3.6 * f), (-27.5 - 5.3 * f, zs + 0.3)]
        parts.append(paint(extrude(g, -3.0 if k == 0 else y1 - 2.3, y1, GRANITE * (0.94 + 0.03 * (k % 2))), GRANITE * 0.96, 30 + k))
    toe = [(-33.2, ZC + W - 0.3), (-30.2, ZC + W + 9.0), (-29.0, ZC + W + 9.0), (-20.6, ZC + W - 0.3)]      # and the pointed one downstream
    parts.append(paint(extrude(toe, -3.0, 9.0, GRANITE * 0.96), GRANITE * 0.96, 39))
    parts.append(paint(ring_cap(toe, 9.0, (-28.0, 15.5, ZC + W + 1.0), GRANITE), GRANITE, 39))
    parts.append(paint(extrude(half_ellipse(ZC - W, -4.2), -3.0, yd, GRANITE, top_c=PAVING), GRANITE, 40))
    parts.append(paint(curved_wall(half_ellipse(ZC - W, -3.95, ax - 0.25, 18), yd, yd + 1.0, 0.45, GRANITE * 1.02),
                       GRANITE * 1.02, 41))

    # rectangular buttresses (OSM) with pilaster strips; corbelled refuges at the top
    for xa, xb, out_n, out_s in ((20.1, 25.4, 1.2, 1.1), (-51.3, -46.6, 1.4, 1.6)):
        ybot = -3.0 if ground(xa) < 0.3 else ground(xb) - 2.5
        yd = deck((xa + xb) / 2)
        for s, o in ((1, out_n), (-1, out_s)):
            zf = ZC + s * W
            parts.append(paint(B(xa, xb, ybot, yd - 1.3, *sorted((zf, zf + s * o)), GRANITE), GRANITE, 42))
            for xp in (xa + 0.9, xb - 0.9):
                parts.append(B(xp - 0.35, xp + 0.35, ybot + 4, yd - 1.3, *sorted((zf + s * o, zf + s * (o + 0.18))), GRANITE * 1.04))
            parts.append(B(xa - 0.3, xb + 0.3, yd - 0.55, yd, *sorted((zf, zf + s * (o + 0.6))), GRANITE * 1.04))
            for xp in np.linspace(xa, xb, 5):
                parts.append(B(xp - 0.22, xp + 0.22, yd - 1.3, yd - 0.55, *sorted((zf + s * o, zf + s * (o + 0.5))), GRANITE))
            parts.append(B(xa - 0.3, xb + 0.3, yd, yd + 1.0, *sorted((zf + s * (o + 0.15), zf + s * (o + 0.6))), GRANITE * 1.02))
            for x0 in (xa - 0.3, xb - 0.15):
                parts.append(B(x0, x0 + 0.45, yd, yd + 1.0, *sorted((zf, zf + s * (o + 0.6))), GRANITE * 1.02))

    # cornice band, parapets with coping, balls on pedestals, lamps
    gaps = [(-33.0, -20.4), (-51.3, -46.6), (20.1, 25.4)]
    for s in (-1, 1):
        zf = ZC + s * W
        runs = [(X_NE, -51.3), (-46.6, -33.0), (-20.4, 20.1), (25.4, X_SW)]
        for xa, xb in runs:
            xs = np.linspace(xa, xb, max(3, int((xb - xa) / 6)))
            band = [(x, deck(x) - 0.6) for x in xs] + [(x, deck(x) - 0.3) for x in xs[::-1]]
            parts.append(prism_xy(band, *sorted((zf, zf + s * 0.14)), GRANITE * 1.03))
            wall = [(x, deck(x) - 0.05) for x in xs] + [(x, deck(x) + 0.9) for x in xs[::-1]]
            parts.append(paint(prism_xy(wall, *sorted((zf - s * 0.5, zf)), GRANITE * 1.03), GRANITE * 1.03, 44))
            cope = [(x, deck(x) + 0.9) for x in xs] + [(x, deck(x) + 1.08) for x in xs[::-1]]
            parts.append(prism_xy(cope, *sorted((zf - s * 0.56, zf + s * 0.06)), LIGHT * 0.95))
            for x in np.arange(xa + 3.0, xb - 2.0, 8.0):
                zb = zf - s * 0.25
                parts.append(B(x - 0.22, x + 0.22, deck(x) + 1.08, deck(x) + 1.35, zb - 0.22, zb + 0.22, LIGHT))
                parts.append(sphere(0.3, LIGHT, 10, 6).T(x, deck(x) + 1.63, zb))
        for x in (-40.0, -8.0, 12.0, 34.0, 50.0) if s > 0 else ():
            zl = zf - 0.25
            parts.append(cyl(0.07, 0.05, 3.3, IRON, 6).T(x, deck(x) + 1.08, zl))
            parts.append(B(x - 0.18, x + 0.18, deck(x) + 4.35, deck(x) + 4.9, zl - 0.18, zl + 0.18, IRON))
    return parts


# ── The gate-towers ───────────────────────────────────────────────────────────────
def slit(u, y, h=1.2, w=0.18):
    return T.op("flat", u, w, y, y + h)


def slits(i, a, b, L, *ys):
    return [slit((0.0 if k % 2 else L * 0.18), y) for k, y in enumerate(ys)] if L > 3.4 else []


def jambs(ring, ops, c):
    for i, (a, b, L) in enumerate(A.sides(ring)):
        with A.side(a, b):
            for o in ops(i, a, b, L):
                if o["P"][0][1] < 0.5:
                    T.reveal("arenisca", o, 0.7, c * 0.8, DARK)


def tower_foot(ring, base, D, out=0.35):
    g = A.grow(ring, out)
    for a, b, L in A.sides(g):
        with A.side(a, b):
            T.wall(-L / 2, L / 2, base, D - 0.4, TOWER * 0.93, None, (), mat="mamposter", course=0)
    A.mould("arenisca", ring, [(out, D - 0.4), (0.0, D)], GRANITE)


SW_PLAN = [(X_SW, -8.6), (72.4, -9.1), (73.8, -7.8), (73.8, 2.6), (69.0, 7.6), (X_SW, 7.9)]
SW_BASTION = [(73.8, -7.8), (77.2, -4.6), (77.0, -1.5), (73.8, -1.7)]


def sw_tower():
    """The outer tower: ashlar up to the string course, rubble and brick above, with the gallery of seven little arches; the great
    pointed horseshoe arch towards the bridge with St Ildephonsus's niche in it, the gate, the arms under their hood."""
    D, base = deck(X_SW), ground(X_SW) - 3.0
    MID, HEAD = D + 9.2, D + 14.9
    P = SW_PLAN
    tower_foot(P, base, D)
    faces = {}

    def low(i, a, b, L):
        m = np.add(a, b) / 2
        if abs(a[0] - b[0]) < 0.1 and L > 8:
            sg = 1 if a[1] > b[1] else -1
            u = sg * (m[1] - ZC)
            river = m[0] < 65
            o = T.op("pshoe", u, 3.75, D, D + 8.3, 7) if river else T.op("pointed", u, 3.7, D, D + 7.2, 7)
            faces[river] = (a, b, L, u, o)
            return [o, slit(u + 5.0 * (1 if river else -1), D + 3.9)] if river else [o]
        return slits(i, a, b, L, D + 4.0)

    def high(i, a, b, L):
        m = np.add(a, b) / 2
        if abs(a[0] - b[0]) < 0.1 and L > 8:
            u = (1 if a[1] > b[1] else -1) * (m[1] - ZC)
            n = 7 if m[0] < 65 else 5
            return [T.op("round", u + (k - (n - 1) / 2) * 1.62, 0.8, D + 11.0, D + 12.35, 4) for k in range(n) if abs(u + (k - (n - 1) / 2) * 1.62) < L / 2 - 0.8]
        return slits(i, a, b, L, D + 10.6)
    T.tower(P, D, MID, TOWER * 1.03, None, low, mat="arenisca", course=0)
    A.mould("arenisca", P, [(0.0, MID - 0.25), (0.16, MID - 0.1), (0.16, MID + 0.05), (0.0, MID + 0.12)], GRANITE * 0.92)
    T.tower(P, MID, HEAD, TOWER, COURSE, high, step=0.9, course=0.18, quoin=0.0)
    T.crown(P, HEAD, COURSE, h=1.15, wd=0.85, gap=0.75)
    jambs(P, low, TOWER)
    for i, (a, b, L) in enumerate(A.sides(P)):
        with A.side(a, b):
            for o in high(i, a, b, L):
                if o["P"][0][1] > 0.3:
                    T.reveal("ladrill", o, 0.9, COURSE * 0.85, TOWER * 0.33)
                    T.arch("ladrill", o, 0.22, COURSE * 1.05, 0.03)
                else:
                    T.reveal("ladrill", o, 0.6, COURSE * 0.8, DARK)
    # the bridge face: the recess of the great arch closed by the wall with the horseshoe gate
    a, b, L, u, o = faces[True]
    with A.side(a, b):
        T.reveal("arenisca", o, 1.1, GRANITE * 0.95, None, sill=PAVING)
        T.arch("arenisca", o, 0.62, GRANITE * 1.05, 0.05, edge=0.05)
        g = T.op("shoe", u, 2.75, D, D + 4.75, 8)
        T.wall(u - 2.25, u + 2.25, D, D + 8.4, TOWER * 1.03, None, [g], w=-1.1, mat="arenisca", course=0)
        T.arch("arenisca", g, 0.5, GRANITE * 1.04, -1.05, edge=0.05)
        T.reveal("arenisca", g, 5.4, GRANITE * 0.9, None, w=-1.1, sill=PAVING)
        for k in (-1, 1):                                                                       # imposts of both arches
            A.bx("arenisca", *sorted((u + k * 1.55, u + k * 2.35)), D + 4.95, D + 5.3, -1.0, 0.12, GRANITE, "xXZYy")
        with A.at(0, u, 0.0, 0.0):                                                              # the niche of the saint
            y = D + 5.35
            A.bx("arenisca", -0.75, 0.75, y, y + 2.75, -1.1, -0.85, GRANITE * 1.06, "xXZYy")
            A.flat("arenisca", T.outline(T.op("round", 0.0, 0.72, y + 0.35, y + 1.75)), GRANITE * 0.62, -0.84)
            for k in (-1, 1):
                A.bx("arenisca", k * 0.55 - 0.09, k * 0.55 + 0.09, y + 0.25, y + 1.95, -0.85, -0.68, GRANITE * 1.08, "xXZ")
            A.bx("arenisca", -0.85, 0.85, y + 1.95, y + 2.15, -0.85, -0.58, GRANITE * 1.08, "xXZYy")
            A.bx("arenisca", -0.8, 0.8, y + 0.1, y + 0.3, -0.85, -0.55, GRANITE * 1.08, "xXZYy")
            A.person("arenisca", 0.0, y + 0.3, -0.72, 1.25, np.array((0.78, 0.66, 0.50)))
        # the arms of Toledo under a round hood, between two little candelabra
        y = D + 9.35
        t = np.linspace(math.pi, 0, 11)
        A.flat("arenisca", [(u + 1.75 * math.cos(q), y + 0.05 + 1.5 * math.sin(q)) for q in t], TOWER * 1.12, 0.1)
        A.strip("arenisca", [(u + 1.75 * math.cos(q), y + 0.05 + 1.5 * math.sin(q)) for q in t], [(u + 2.05 * math.cos(q), y + 0.05 + 1.8 * math.sin(q)) for q in t], GRANITE * 1.04, 0.26)
        for k0, k1 in zip(t, t[1:]):
            A.add("arenisca", [(u + 2.05 * math.cos(q), y + 0.05 + 1.8 * math.sin(q), w) for q, w in ((k0, 0.26), (k1, 0.26), (k1, 0.0), (k0, 0.0))], GRANITE, (math.cos((k0 + k1) / 2), math.sin((k0 + k1) / 2), 0))
        A.bx("arenisca", u - 2.3, u + 2.3, y - 0.3, y + 0.05, 0.0, 0.3, GRANITE * 1.05, "xXZYy")
        A.flat("arenisca", [(u - 0.4, y + 1.2), (u - 0.4, y + 0.5), (u, y + 0.2), (u + 0.4, y + 0.5), (u + 0.4, y + 1.2)], LIGHT, 0.22)
        for k in (-1, 1):
            A.person("arenisca", u + k * 0.95, y + 0.08, 0.2, 0.95, LIGHT * 0.93, 0.0, "sit")
            A.lat("arenisca", [(0.0, y - 1.5), (0.16, y - 1.2), (0.16, y - 0.35), (0.22, y - 0.3), (0.22, y + 0.1), (0.12, y + 0.3), (0.2, y + 0.8), (0.1, y + 1.2), (0.17, y + 1.5), (0.0, y + 1.7)], GRANITE * 1.05, 8, u + k * 2.3, 0.2)
    # the side of the road: the pointed arch and the arms
    a, b, L, u, o = faces[False]
    with A.side(a, b):
        T.reveal("arenisca", o, 1.0, GRANITE * 0.95, None, sill=PAVING)
        T.arch("arenisca", o, 0.55, GRANITE * 1.05, 0.05, edge=0.05)
        g = T.op("round", u, 2.75, D, D + 4.6, 8)
        T.wall(u - 1.95, u + 1.95, D, D + 7.3, TOWER * 1.03, None, [g], w=-1.0, mat="arenisca", course=0)
        T.reveal("arenisca", g, 5.6, GRANITE * 0.9, None, w=-1.0, sill=PAVING)
        A.bx("arenisca", u - 0.9, u + 0.9, D + 7.55, D + 9.0, 0.0, 0.15, LIGHT * 0.95, "xXZYy")
        A.flat("arenisca", [(u - 0.45, D + 8.8), (u - 0.45, D + 8.1), (u, D + 7.75), (u + 0.45, D + 8.1), (u + 0.45, D + 8.8)], LIGHT, 0.25)
    for a, b, L in A.sides(SW_BASTION):
        if min(a[0], b[0]) > 74 or abs(a[0] - b[0]) > 0.5:
            with A.side(a, b):
                T.wall(-L / 2, L / 2, base, D + 1.0, TOWER * 0.97, COURSE)
    T.crown(SW_BASTION, D + 1.0, COURSE, h=0.9, drop=0.9, skip=[i for i, (a, b, L) in enumerate(A.sides(SW_BASTION)) if max(a[0], b[0]) < 74])


NE_KEEP = [(-65.3, -2.4), (-70.6, -0.1), (-78.2, 1.4), (-79.5, -5.4), (-76.6, -8.8), (-69.7, -10.0), (-66.7, -7.9)]
NE_GATE = [(-65.3, -2.4), (-64.7, 1.0), (-64.8, 3.9), (-65.2, 5.1), (-69.0, 7.1), (-70.0, 2.8), (-70.6, -0.1)]
HOUSE = [(-64.7, -2.7), (-64.7, 5.1), (-69.4, 5.1), (-69.4, -1.0)]


def ne_tower():
    """The city tower: the hexagonal keep of rubble, and against it the gate house with the Emperor's arms, the kings and the tablets,
    the balcony window and the tiled eaves; the stretch of the city wall that goes up from it."""
    D, base = deck(X_NE), ground(X_NE) - 3.0
    HEAD = D + 19.0
    tower_foot(NE_KEEP, base, D - 1.5)

    def ops(i, a, b, L):
        return [slit(0.0, D + 6.0), slit(L * 0.15, D + 12.0)] + [slit(k * 0.45, D + 16.0, 0.9, 0.3) for k in (-1, 1)] if L > 3.4 and a[0] < 90 else []
    T.tower(NE_KEEP, D - 1.5, HEAD, TOWER * 1.02, COURSE, ops, step=2.1, course=0.16, mat="sillares", quoin=0.0, bmat="mamposter")
    T.crown(NE_KEEP, HEAD, COURSE * 1.02, h=1.35, wd=0.9, gap=0.85, th=0.6, cap_h=0.5)
    jambs(NE_KEEP, ops, TOWER)
    # the gate house
    EAVES, MID = D + 13.0, D + 9.4
    g = A.grow(HOUSE, 0.3)
    for a, b, L in A.sides(g):
        with A.side(a, b):
            T.wall(-L / 2, L / 2, base, D, TOWER * 0.93, None, (), course=0)
    for a, b, L in A.sides(HOUSE):
        m = np.add(a, b) / 2
        with A.side(a, b):
            O, W_ = [], []
            if abs(a[0] - b[0]) < 0.1:
                sg = 1 if a[1] > b[1] else -1
                u = sg * (m[1] - ZC)
                O = [T.op("round", u, 2.8, D, D + 4.7, 8)]
                if sg > 0:
                    W_ = [T.op("flat", u - 0.2, 1.35, MID + 0.75, MID + 2.75)]
            elif m[1] > 3:
                O = [T.op("round", 0.0, 1.9, D + 5.3, D + 8.3, 6)]
                W_ = [T.op("flat", 0.0, 1.3, MID + 0.8, MID + 2.7)]
            T.wall(-L / 2, L / 2, D, MID, TOWER * 1.04, None, O, mat="arenisca", course=0)
            T.wall(-L / 2, L / 2, MID, EAVES, PLASTER, None, W_, mat="stucco", course=0)
            for o in O:
                if o["P"][0][0] < D + 1:
                    T.reveal("arenisca", o, 2.6, GRANITE * 0.9, None, sill=PAVING)
                    T.arch("arenisca", o, 0.5, GRANITE * 1.05, 0.06, edge=0.06)
                else:
                    T.reveal("arenisca", o, 1.2, PLASTER * 0.9, TOWER * 0.4)
                    A.bx("arenisca", -1.4, 1.4, D + 5.0, D + 5.25, 0.0, 0.5, GRANITE, "xXZYy")
                    for q in np.linspace(-1.3, 1.3, 14):
                        A.bx("hierro", q - 0.02, q + 0.02, D + 5.25, D + 6.2, 0.42, 0.46, IRON, "xXzZ")
                    A.bx("hierro", -1.35, 1.35, D + 6.2, D + 6.26, 0.4, 0.48, IRON, "zZYy")
            for o in W_:
                T.reveal("madera", o, 0.3, (0.36, 0.22, 0.16), (0.14, 0.15, 0.16))
                q, y = o["u"], o["P"][0][0]
                for x0, x1 in ((q - 0.68, q - 0.56), (q - 0.05, q + 0.05), (q + 0.56, q + 0.68)):
                    A.bx("madera", x0, x1, y, y + 2.0, -0.3, -0.18, (0.40, 0.24, 0.17), "xXZ")
                A.bx("arenisca", q - 0.9, q + 0.9, y - 0.15, y, 0.0, 0.25, GRANITE, "xXZYy")
                for t in np.linspace(-0.8, 0.8, 9):
                    A.bx("hierro", q + t - 0.018, q + t + 0.018, y, y + 0.75, 0.16, 0.2, IRON, "xXzZ")
                A.bx("hierro", q - 0.85, q + 0.85, y + 0.75, y + 0.8, 0.14, 0.22, IRON, "zZYy")
            A.bx("arenisca", -L / 2 - 0.08, L / 2 + 0.08, MID - 0.12, MID + 0.1, 0.0, 0.14, GRANITE, "xXZYy")
            if abs(a[0] - b[0]) < 0.1 and a[1] > b[1]:                                      # Charles V's arms towards the bridge
                y = D + 5.45
                with A.at(0, u, 0.0, 0.0):
                    A.flat("arenisca", T.outline(T.op("round", 0.0, 2.3, y, y + 3.6, 7)), TOWER * 1.1, 0.06)
                    for k in (-1, 1):
                        A.flat("arenisca", [(k * 0.2, y + 0.8), (k * 0.65, y + 0.5), (k * 1.0, y + 1.0), (k * 1.05, y + 2.1), (k * 0.6, y + 2.4), (k * 0.25, y + 2.1)][::k], LIGHT * 0.93, 0.18)
                        A.ball("arenisca", k * 0.22, y + 2.55, 0.15, 0.2, LIGHT, 8, (1, 1, 0.6))
                        A.rect("arenisca", k * 2.45 - 0.62, k * 2.45 + 0.62, y - 1.75, y - 0.3, LIGHT * 1.04, 0.08)
                        A.bx("arenisca", k * 2.45 - 0.6, k * 2.45 + 0.6, y + 0.15, y + 0.35, 0.0, 0.3, GRANITE * 1.05, "xXZYy")
                        A.flat("arenisca", T.outline(T.op("round", k * 2.45, 1.0, y + 0.35, y + 2.0, 5)), TOWER * 0.68, 0.05)
                        A.person("arenisca", k * 2.45, y + 0.35, 0.18, 1.5, LIGHT * 0.94, 0.0, "sit")
                    A.flat("arenisca", [(-0.5, y + 1.95), (-0.5, y + 1.0), (0.0, y + 0.45), (0.5, y + 1.0), (0.5, y + 1.95)], LIGHT, 0.27)
                    A.bx("arenisca", -0.4, 0.4, y + 2.75, y + 3.15, 0.05, 0.28, LIGHT, "xXZYy")
    A.mould("arenisca", HOUSE, [(0.0, EAVES - 0.3), (0.2, EAVES - 0.15), (0.2, EAVES)], GRANITE)
    r = A.grow(HOUSE, 0.65)
    A.hip("teja", [(-64.05, 5.75), (-70.0, 5.75), (-70.0, -3.2), (-64.05, -3.2)][1:] + [(-64.05, 5.75)], EAVES, 1.9, TILE, (2.6, 0.0), 0.3)
    # the city wall up the hill (its line on the orthophoto) and the tower where it turns
    TH = terrain_height("Q1518670")
    gy = lambda x, z: float(np.asarray(TH(x, z)).ravel()[0])  # noqa: E731
    a, b = np.array((-75.6, -9.4)), np.array((-78.2, -27.5))
    n = 6
    e = (b - a) / np.linalg.norm(b - a)
    nn = np.array((e[1], -e[0]))                                                           # towards the river (+x)
    nn = nn if nn[0] > 0 else -nn
    for k in range(n):
        p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
        h = [gy(*(v + nn * s)) for v in (p, q) for s in (-1.0, 0.0, 1.0)]
        top, lo = max(h) + 6.3, min(h) - 2.0
        R_ = [tuple(p + nn), tuple(q + nn), tuple(q - nn), tuple(p - nn)]
        for i, (u, v, L) in enumerate(A.sides(R_)):
            with A.side(u, v):
                T.wall(-L / 2, L / 2, lo, top, TOWER, COURSE, step=1.6, course=0.16, bmat="mamposter")
                if L > 2.2:
                    A.merlons("mamposter", -L / 2, L / 2, top, 0.95, 0.75, 0.7, 0.45, TOWER * 1.02, 0.0, 0.35)
        A.deck("suelo", R_, top, TOWER * 0.8)
    c = b + e * 2.2
    R_ = [tuple(c + e * i * 2.9 + nn * j * 2.9) for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    h = [gy(*v) for v in R_]
    T.tower(R_, min(h) - 2.0, max(h) + 8.5, TOWER, COURSE, None, step=1.4, course=0.16)
    T.crown(R_, max(h) + 8.5, COURSE, h=1.0)


def main():
    b = body()
    pave = ("losas", PAVING * 1.12)
    T.solid("sillares", b[0], K.weathered(SPANDREL, 3, 24.4, 0.0, 0.6, 0.3, 9, wet=1.8), 5.5, pave)
    for m in b[1:]:
        c = np.asarray(m.c).mean(0)
        k = "hierro" if c.max() < 0.2 else "arenisca"
        big = k == "arenisca" and np.ptp(m.v, axis=0).max() > 6 and len(m.f) < 400
        T.solid(k, m, K.weathered(c, 5, 24.4, 0.0, 0.5, 0.3, 8, wet=1.8) if big else None, 6.5 if big else 0, pave if big and m.v[:, 1].max() > 21 and np.ptp(m.v[:, 1]) > 5 else None)
    sw_tower()
    ne_tower()
    A.save("Q1518670", vary=0.06, freq=0.12)


if __name__ == "__main__":
    main()
