"""
Ponte Vecchio (Q208633), Florence — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the old bridge over the Arno, rebuilt in stone after the flood of 1333 and finished in 1345 (attributed
by Vasari to Taddeo Gaddi, by modern historians to Neri di Fioravante): three segmental arches on two piers, the first
large segmental arches in the West. Rows of shops on both sides of the street (goldsmiths since 1593), with their
back rooms (retrobotteghe, 17th century) overhanging the river on wooden brackets; in the middle the street opens on
both sides: downstream a terrace with the monument to Benvenuto Cellini (Raffaello Romanelli, 1900), upstream a
loggia of three arches under the Vasari Corridor (Giorgio Vasari, 1565), which runs on top of the upstream row of
shops, along the Lungarno degli Archibusieri on an arcade towards the Uffizi, and round the Torre dei Mannelli at the
south end on stone corbels. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 5342094 (man_made=bridge), retail rows (relation 2302812), the pedestrian area of the
  street (relation 2302813), the corridor (relations 21744598, 21744599, 21744601, 2302811, 21745400, way
  1570365121), Torre dei Mannelli (way 306692132), the Cellini monument's railing (way 159476010), the terrace wall
  (way 115602524), the retaining walls and parapets of the banks (ways 370354363, 482701219, 1023665113, 159394655):
  all in model axes with heading 295.5° (the downstream face) and the origin at the centroid of the bridge outline.
  The bridge outline is 107 × 29 m with its overhangs; the street 7.5–8 m wide at the north end and 9.5 m at the
  south end; the upstream (corridor) face at z −13.8 (north end) to −9.6 (south end), the downstream face at +9.2.
- Wikipedia (en/it): three segmental arches, the middle one of 30 m, the side ones of 27 m, rise 3.5–4.4 m.
- Photo «Ponte Vecchio from Ponte alle Grazie.jpg» (Wikimedia Commons, near-frontal view of the upstream face, scaled
  by the 30 m of the middle arch, ±5 %): piers 6.4 m wide, springing 3.6 m over the summer water, the middle arch's
  crown 7.9 m, the street in the middle at 9.2 m and about 6.5 m at the banks, the loggia's three arches 5.9 m wide
  with their crowns at 15.8 m, the corridor's windows at 16.5–18.3 m, its eaves at 20.9 m and ridge at 22 m, the
  back rooms hanging from 8.3 m up to 15.5–17.5 m.

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the river (summer level); the bridge runs along X (+X to 205.5°, towards the
Oltrarno), the downstream face faces +Z (295.5°), the upstream face −Z (115.5°); origin at the centroid of the OSM
outline, on the water under the middle of the bridge.

    python model_sources/Q208633_ponte_vecchio.py   -> models/Q208633/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, extrude, triangulate, fbm, normals, write_glb  # noqa: E402

rng = np.random.default_rng(1345)

STONE = np.array((0.66, 0.60, 0.50))      # pietra forte of the bridge
STONE_D = np.array((0.52, 0.48, 0.41))    # wet and older, low down
RING = np.array((0.72, 0.66, 0.55))       # voussoirs and string courses
PAVING = np.array((0.56, 0.53, 0.49))
CORR = np.array((0.90, 0.80, 0.60))       # the corridor's yellowish plaster
SERENA = np.array((0.46, 0.46, 0.43))     # pietra serena frames and corbels
ROOF = np.array((0.64, 0.37, 0.26))
WOOD = np.array((0.30, 0.20, 0.14))
DARK = np.array((0.11, 0.10, 0.09))
BANK = np.array((0.63, 0.59, 0.51))
BRICK = np.array((0.70, 0.46, 0.33))
TOWER = np.array((0.60, 0.55, 0.46))
MARBLE = np.array((0.86, 0.85, 0.82))
BRONZE = np.array((0.24, 0.22, 0.17))
SHOPS = [np.array(c) for c in ((0.93, 0.75, 0.38), (0.92, 0.84, 0.66), (0.90, 0.58, 0.34), (0.92, 0.67, 0.50),
                               (0.95, 0.85, 0.52), (0.86, 0.71, 0.49), (0.82, 0.48, 0.32), (0.93, 0.79, 0.56),
                               (0.88, 0.76, 0.62), (0.80, 0.62, 0.42))]
SHUTTERS = [np.array(c) for c in ((0.29, 0.40, 0.30), (0.42, 0.27, 0.21), (0.36, 0.46, 0.36), (0.55, 0.45, 0.33))]

FOUND = -3.5
YS = 3.6                                   # springing of the arches over the summer water
Y_ST = 6.5                                 # the lungarni and the ends of the bridge
Y_CF, Y_CE, Y_CR = 16.2, 20.8, 22.0        # corridor floor, eaves, ridge
XC = -1.0                                  # middle of the central arch
ARCHES = [(-49.4, -22.4, 3.4), (-16.0, 14.0, 4.3), (20.4, 47.4, 3.4)]       # springings and rise
PIERS = [(-22.4, -16.0), (14.0, 20.4)]
DECK = [(-75, Y_ST), (-49.4, 6.7), (-35, 8.0), (-19, 8.9), (-1, 9.2), (17, 8.9), (33, 8.0), (47.4, 6.7), (75, Y_ST)]
Z_W = 9.2                                  # downstream face of the bridge
X_N, X_S = -58.0, 56.0                     # ends of the masonry (abutments under the lungarni)


def interp(tab, x):
    xs, ys = zip(*tab)
    return float(np.interp(x, xs, ys))


def deck(x):
    return interp(DECK, x)


ZC = [(-60, -13.9), (-50, -13.8), (-11.2, -12.1), (45.1, -9.6), (56, -9.2)]          # upstream (corridor) face
ZS_E = [(-60, -6.8), (-50, -6.8), (-11.6, -5.6), (8.4, -5.0), (37.5, -4.1), (37.6, -2.4), (50.8, -1.4), (56, -1.3)]
ZS_W = [(-60, 0.9), (-52.1, 0.9), (-11.1, 2.5), (8.2, 2.2), (23.3, 2.6), (23.4, 3.8), (31.1, 4.0), (33.2, 6.0),
        (40.1, 6.1), (56, 5.8)]


def zc(x):
    return interp(ZC, x)


def zs_e(x):
    return interp(ZS_E, x)


def zs_w(x):
    return interp(ZS_W, x)


def tint(c, v, seed, amp=0.10, freq=0.3):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.10, freq=0.3):
    m.c = tint(c, m.v, seed, amp, freq)
    return m


def wet(m):
    """Darker near the water."""
    k = np.clip(0.80 + 0.05 * m.v[:, 1], 0.80, 1.0)[:, None]
    m.c = np.clip(m.c * k, 0, 1)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    x0, x1 = sorted((x0, x1)); z0, z1 = sorted((z0, z1))
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def hexa(P, c):
    """A box with any 8 corners, ordered like meshkit.box: (-x,y0,-z) (+x,y0,-z) (+x,y1,-z) (-x,y1,-z), then +z."""
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 4, 7, 3), (1, 2, 6, 5), (3, 7, 6, 2), (0, 1, 5, 4)]
    v, f = [], []
    for q in quads:
        o = len(v); v += [P[k] for k in q]; f += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    return Mesh(v, f, c)


def qz(x0, x1, y0, y1, z, out, c):
    """A flat rectangle at z, facing +z (out > 0) or −z, slightly in front of the wall."""
    z = z + 0.04 * out
    v = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
    f = [(0, 1, 2), (0, 2, 3)] if out > 0 else [(0, 2, 1), (0, 3, 2)]
    return Mesh(v, f, c)


def qx(z0, z1, y0, y1, x, out, c):
    x = x + 0.04 * out
    v = [(x, y0, z0), (x, y0, z1), (x, y1, z1), (x, y1, z0)]
    f = [(0, 2, 1), (0, 3, 2)] if out > 0 else [(0, 1, 2), (0, 2, 3)]
    return Mesh(v, f, c)


def prism_xy(poly, z0, z1, c):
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


def by_normal(m, sel, c, seed=0, amp=0.06):
    """Recolour the vertices whose normal passes sel(n)."""
    n = normals(m)
    k = sel(n)
    if k.any():
        m.c[k] = tint(c, m.v[k], seed, amp)
    return m


def roof_tiles(m):
    """Tiles: a little noise and darker rows."""
    m.c = np.clip(m.c * (0.9 + 0.2 * fbm(m.v, (0.6, 2.0, 0.6), 7, 2))[:, None], 0, 1)
    return m


def up_faces(m):
    """Turn every face of a sheet (a roof) to face up."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    ny = np.cross(b - a, c - a)[:, 1]
    m.f[ny < 0] = m.f[ny < 0][:, ::-1]
    return m


def sheet(rows, c):
    """Triangles between consecutive polylines of points (a roof surface)."""
    v, f = [], []
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(len(r0) - 1):
            o = len(v)
            v += [r0[i], r0[i + 1], r1[i + 1], r1[i]]
            f += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    return up_faces(Mesh(v, f, c))


def seg_arc(xa, xb, ys, rise, n=20, extra=0.0):
    """Segmental arc from xa to xb springing at ys with the given rise (offset outwards by extra)."""
    s = xb - xa
    R = (s * s / 4 + rise * rise) / (2 * rise)
    cx, cy = (xa + xb) / 2, ys + rise - R
    t0 = math.asin((s / 2) / R)
    return [(cx + (R + extra) * math.sin(t), cy + (R + extra) * math.cos(t)) for t in np.linspace(-t0, t0, n + 1)]


def warp_z(m, za, zb):
    """Mesh built with z in −1..1: put −1 on za(x) and +1 on zb(x)."""
    x = m.v[:, 0]
    a = np.array([za(t) for t in x]); b = np.array([zb(t) for t in x])
    m.v[:, 2] = (a + b) / 2 + m.v[:, 2] * (b - a) / 2
    return m


def zw(x):
    return Z_W


# ── The stone bridge: arches, piers with cutwaters, string course ───────────
def bridge():
    parts = []
    top = [(x, deck(x)) for x in np.arange(X_N, X_S, 2.0)] + [(X_S, deck(X_S))]
    bot = [(X_S, FOUND)]
    for xa, xb, r in reversed(ARCHES):
        bot += [(xb, FOUND), (xb, YS)] + seg_arc(xa, xb, YS, r)[::-1][1:-1] + [(xa, YS), (xa, FOUND)]
    bot.append((X_N, FOUND))
    m = prism_xy(top + bot, -1.0, 1.0, STONE)
    paint(m, STONE, 3, 0.12, 0.25)
    by_normal(m, lambda n: n[:, 1] > 0.8, PAVING, 4)
    parts.append(wet(warp_z(m, zc, zw)))
    # voussoir rings, a little proud of both faces
    for k, (xa, xb, r) in enumerate(ARCHES):
        ring = seg_arc(xa, xb, YS, r, 24, 1.05) + seg_arc(xa, xb, YS, r, 24)[::-1]
        parts.append(warp_z(paint(prism_xy(ring, -1.012, 1.012, RING), RING, 10 + k), zc, zw))
    # string course at the level of the street
    xs = np.arange(X_N + 6, X_S - 6 + 0.01, 2.0)
    for s in (-1, 1):
        band = [(x, deck(x) - 0.75) for x in xs] + [(x, deck(x) - 0.45) for x in xs[::-1]]
        parts.append(warp_z(prism_xy(band, *sorted((s * 1.0, s * 1.02)), RING), zc, zw))
    # the piers: pointed cutwaters on both faces, up to the brackets of the shops
    for k, (pa, pb) in enumerate(PIERS):
        px, hw = (pa + pb) / 2, (pb - pa) / 2
        for s, zf in ((-1, zc(px)), (1, Z_W)):
            P = [(pa, zf - s * 0.3), (pb, zf - s * 0.3), (px, zf + s * 3.4)]
            c = STONE * 0.97
            parts.append(wet(paint(extrude(P, FOUND, 7.4, c, top=False), c, 40 + k)))
            parts.append(paint(extrude(P, 7.1, 7.4, RING, top=False), RING, 50 + k))
            parts.append(loft(P, 7.4, 8.3, 0.25, STONE))
    return parts


def loft(P, y0, y1, k, c):
    """A cap over the plan P from y0 up to y1, shrinking towards its centre to the scale k."""
    P = np.asarray(P, float)
    cen = P.mean(0)
    Q = cen + (P - cen) * k
    n = len(P)
    V, F = [], []
    for i in range(n):
        j = (i + 1) % n
        o = len(V)
        V += [(P[i][0], y0, P[i][1]), (P[j][0], y0, P[j][1]), (Q[j][0], y1, Q[j][1]), (Q[i][0], y1, Q[i][1])]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    pts, tris = triangulate([tuple(q) for q in Q])
    m = merge([Mesh(V, F, c), Mesh([(p[0], y1, p[1]) for p in pts], tris, c)])
    a, b, cc = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    nr = np.cross(b - a, cc - a)
    ctr = (a + b + cc) / 3 - np.array([cen[0], y0, cen[1]])
    inward = np.einsum("ij,ij->i", nr, ctr) < 0
    m.f[inward] = m.f[inward][:, ::-1]
    return m


# ── Shops ───────────────────────────────────────────────────────────────────
def windows(x0, x1, y0, y1, z, out, shut, n_floor):
    """Windows with open shutters on a face at z between x0..x1, storeys from y0 to y1."""
    ms = []
    w = x1 - x0
    nw = 1 if w < 3.2 else 2
    hs = (y1 - y0) / max(1, n_floor)
    for fl in range(n_floor):
        yc = y0 + hs * (fl + 0.55)
        for i in range(nw):
            xc = x0 + w * (i + 0.5) / nw
            ms.append(qz(xc - 0.9, xc + 0.9, yc - 0.65, yc + 0.65, z, out, shut))
            ms.append(qz(xc - 0.42, xc + 0.42, yc - 0.65, yc + 0.65, z + 0.03 * out, out, DARK))
    return ms


def brackets(x0, x1, zf, zo, y_top, side):
    """Wooden struts (beccatelli) under an overhanging back room."""
    ms = []
    d = abs(zo - zf)
    if d < 0.5:
        return ms
    n = max(2, int(round((x1 - x0) / 1.7)) + 1)
    for x in np.linspace(x0 + 0.3, x1 - 0.3, n):
        ms.append(tube([(x, y_top - min(2.6, 1.2 + d), zf), (x, y_top - 0.1, zo - side * 0.25)], 0.11, WOOD * 1.2, 4))
    ms.append(B(x0, x1, y_top - 0.35, y_top, zf, zo, WOOD))                   # the floor beams
    return ms


def shop_row(xa, xb, side, blocks, seed):
    """side = +1: the downstream row (outer face +z); −1: the upstream row (under the corridor).
    blocks: [(x0, x1, outer z or None, (top_min, top_max) or None)]"""
    r = np.random.default_rng(seed)
    parts = []
    for b0, b1, zo_blk, tops in blocks:
        L = b1 - b0
        n = max(1, int(round(L / r.uniform(3.4, 4.2))))
        cuts = b0 + L * np.arange(1, n) / n + r.uniform(-0.2, 0.2, n - 1) * (L / n)
        edges = [b0] + list(cuts) + [b1]
        for i in range(len(edges) - 1):
            x0, x1 = edges[i], edges[i + 1]
            xm = (x0 + x1) / 2
            yd = deck(xm)
            col = SHOPS[r.integers(len(SHOPS))]
            shut = SHUTTERS[r.integers(len(SHUTTERS))]
            if side > 0:
                zs, zf = zs_w(xm), Z_W
                zo = zo_blk if zo_blk is not None else Z_W + r.uniform(0.8, 1.9)
                zo = zo - r.uniform(0, 0.6) if zo_blk is not None and zo_blk > zf + 1 else zo
                lo, hi = tops if tops else (5.6, 8.4)
                top = yd + r.uniform(lo, hi)
                if zo <= zf + 0.3:                                    # on land: no overhang
                    zf = zo
                body = paint(B(x0, x1, yd - 0.3, top, zs, zf, col), col, seed + i, 0.06)
                parts.append(body)
                nfl = max(2, int((top - yd) / 2.9))
                if zo > zf + 0.3:
                    yb = yd - 1.1
                    ov = paint(B(x0 + 0.05, x1 - 0.05, yb, top, zf - 0.1, zo, col * r.uniform(0.95, 1.03)),
                               col * r.uniform(0.95, 1.03), seed + 50 + i, 0.06)
                    parts.append(ov)
                    parts += brackets(x0 + 0.1, x1 - 0.1, zf, zo, yb, 1)
                    parts += windows(x0 + 0.2, x1 - 0.2, yb + 0.4, ov.v[:, 1].max(), zo, 1, shut, nfl)
                    zr = zo
                else:
                    parts += windows(x0 + 0.2, x1 - 0.2, yd + 0.4, top, zf, 1, shut, nfl)
                    zr = zf
                # lean-to roof falling to the river, eaves out 0.5 m
                yh = top + 0.9
                parts.append(roof_tiles(hexa([(x0 - 0.1, yh, zs - 0.4), (x1 + 0.1, yh, zs - 0.4), (x1 + 0.1, yh + 0.22, zs - 0.4),
                                              (x0 - 0.1, yh + 0.22, zs - 0.4), (x0 - 0.1, top - 0.25, zr + 0.5),
                                              (x1 + 0.1, top - 0.25, zr + 0.5), (x1 + 0.1, top - 0.03, zr + 0.5),
                                              (x0 - 0.1, top - 0.03, zr + 0.5)], ROOF * r.uniform(0.92, 1.06))))
                parts.append(hexa([(x0, top, zs), (x1, top, zs), (x1, yh, zs), (x0, yh, zs),
                                   (x0, top, zr), (x1, top, zr), (x1, top, zr), (x0, top, zr)], col))   # under the roof
                street_front(parts, x0, x1, yd, top, zs, -1, col, shut)
            else:
                zs, zf = zs_e(xm), zc(xm)
                body = paint(B(x0, x1, yd - 0.3, Y_CF, zs, zf, col), col, seed + i, 0.06)
                by_normal(body, lambda n: n[:, 2] < -0.8, CORR, 5)
                parts.append(body)
                street_front(parts, x0, x1, yd, Y_CF, zs, 1, col, shut, floors=2)
                if zo_blk is not None and x0 >= -60:
                    d = zo_blk if zo_blk > 0 else r.uniform(0.9, 2.1)
                    if r.random() < 0.12:
                        d = 0.0
                    if d > 0:
                        zo = zf - d
                        yb = yd - 1.1
                        top = r.uniform(14.9, 16.1)
                        parts.append(paint(B(x0 + 0.05, x1 - 0.05, yb, top, zo, zf + 0.1, col), col, seed + 50 + i, 0.06))
                        parts += brackets(x0 + 0.1, x1 - 0.1, zf, zo, yb, -1)
                        parts += windows(x0 + 0.2, x1 - 0.2, yb + 0.4, top, zo, -1, shut, 2)
                        yh = min(top + 1.0, Y_CF + 0.4)
                        parts.append(roof_tiles(hexa([(x0 - 0.1, top - 0.25, zo - 0.45), (x1 + 0.1, top - 0.25, zo - 0.45),
                                                      (x1 + 0.1, top - 0.03, zo - 0.45), (x0 - 0.1, top - 0.03, zo - 0.45),
                                                      (x0 - 0.1, yh, zf), (x1 + 0.1, yh, zf), (x1 + 0.1, yh + 0.22, zf),
                                                      (x0 - 0.1, yh + 0.22, zf)], ROOF * r.uniform(0.92, 1.06))))
                    else:
                        parts += windows(x0 + 0.3, x1 - 0.3, yd + 0.6, Y_CF - 0.5, zf, -1, shut, 2)
    return parts


def street_front(parts, x0, x1, yd, top, zs, out, col, shut, floors=None):
    """The street face: wooden shop shutters (the madielle) and windows above."""
    parts.append(qz(x0 + 0.35, x1 - 0.35, yd, yd + 3.0, zs, out, WOOD))
    parts.append(B(x0 + 0.25, x1 - 0.25, yd + 3.0, yd + 3.25, zs, zs + out * 0.35, WOOD * 0.8))   # small eave
    nfl = floors if floors else max(1, int((top - yd - 3.3) / 2.8))
    parts += windows(x0 + 0.3, x1 - 0.3, yd + 3.4, top - 0.2, zs, out, shut, nfl)


def shops():
    parts = []
    # downstream rows (from OSM: their outer edges, the bigger blocks at the ends)
    parts += shop_row(-53.1, -11.0, 1, [(-53.1, -47.4, 15.2, (10.0, 11.0)), (-47.4, -20.9, None, None),
                                         (-20.9, -17.5, 13.4, (7.4, 8.0)), (-17.5, -11.0, 10.5, None)], 11)
    parts += shop_row(7.7, 51.0, 1, [(7.7, 11.3, 11.8, None), (11.3, 17.3, 15.0, (6.5, 8.6)), (17.3, 19.5, 14.2, None),
                                      (19.5, 37.8, 13.8, None), (37.8, 46.7, 14.0, (8.0, 9.6)), (46.7, 51.0, 8.0, (8.5, 9.5))], 12)
    # upstream rows, under the corridor (back rooms 0.9–2.1 m out)
    parts += shop_row(-50.0, -11.6, -1, [(-50.0, -11.6, -1, None)], 13)
    parts += shop_row(8.4, 53.6, -1, [(8.4, 47.0, -1, None), (47.0, 53.6, None, None)], 14)
    # the downstream terrace: its parapet and the Cellini monument
    yd = deck(-1.5)
    parts.append(paint(B(-11.0, 7.7, yd - 0.2, yd + 1.0, Z_W - 0.55, Z_W, STONE * 1.03), STONE, 61))
    parts.append(B(-11.1, 7.8, yd + 1.0, yd + 1.15, Z_W - 0.65, Z_W + 0.08, RING * 1.04))
    parts += cellini(-2.45, yd, 6.3)
    return parts


def cellini(x, y, z):
    ms = [B(x - 1.45, x + 1.45, y, y + 0.3, z - 1.4, z + 1.4, MARBLE * 0.9)]
    for a, b, c, d in ((-1.35, 1.35, -1.35, -1.3), (-1.35, 1.35, 1.3, 1.35), (-1.35, -1.3, -1.35, 1.35), (1.3, 1.35, -1.35, 1.35)):
        ms.append(B(x + a, x + b, y + 0.3, y + 1.4, z + c, z + d, DARK * 1.5))            # the railing (padlocks)
    ms.append(B(x - 0.9, x + 0.9, y + 0.3, y + 0.9, z - 0.9, z + 0.9, MARBLE * 0.95))       # fountain basin
    ms.append(B(x - 0.55, x + 0.55, y + 0.9, y + 3.0, z - 0.55, z + 0.55, MARBLE))          # pedestal
    ms.append(B(x - 0.7, x + 0.7, y + 3.0, y + 3.25, z - 0.7, z + 0.7, MARBLE))
    bust = lathe([(0.45, 0.0), (0.42, 0.35), (0.3, 0.55), (0.14, 0.6), (0.14, 0.7), (0.2, 0.8), (0.22, 0.95),
                  (0.15, 1.1), (0.0, 1.15)], BRONZE, 10)
    ms.append(bust.S(1.0, 1.0, 0.7).T(x, y + 3.25, z))
    return ms


# ── The Vasari Corridor on the bridge, its loggia, round the tower ──────────
def roof_gable(xs, za, zb, ye, yr, over=0.5):
    """A gable roof along x between the lines za(x) and zb(x)."""
    rows = []
    for x in xs:
        a, b = za(x), zb(x)
        lo, hi = min(a, b) - over, max(a, b) + over
        rows.append([(x, ye - 0.25, lo), (x, yr, (lo + hi) / 2), (x, ye - 0.25, hi)])
    return roof_tiles(sheet(rows, ROOF))


def corridor_windows(x0, x1, step, zfn, out, y, big=False):
    ms = []
    for x in np.arange(x0, x1 + 0.01, step):
        z = zfn(x)
        if big:
            ms.append(qz(x - 1.05, x + 1.05, y - 1.45, y + 1.45, z, out, SERENA))
            ms.append(qz(x - 0.8, x + 0.8, y - 1.2, y + 1.2, z + 0.02 * out, out, DARK))
        else:
            ms.append(qz(x - 0.62, x + 0.62, y - 0.62, y + 0.62, z, out, SERENA))
            ms.append(qz(x - 0.45, x + 0.45, y - 0.45, y + 0.45, z + 0.02 * out, out, DARK))
    return ms


def corridor():
    parts = []
    xs = np.arange(-50.0, 53.61, 1.6)
    ring = [(x, zs_e(x)) for x in xs] + [(x, zc(x)) for x in xs[::-1]]
    parts.append(paint(extrude(ring, Y_CF, Y_CE, CORR, bottom=True), CORR, 70, 0.05))
    parts.append(paint(extrude([(x, zs_e(x) - 0.25) for x in xs] + [(x, zc(x) + 0.25) for x in xs[::-1]],
                               Y_CE - 0.35, Y_CE, CORR * 0.93), CORR, 71, 0.04))          # eaves cornice
    parts.append(roof_gable(np.arange(-50.0, 53.61, 2.0), zs_e, zc, Y_CE, Y_CR))
    parts.append(extrude([(x, zs_e(x) + 0.12) for x in xs] + [(x, zc(x) - 0.12) for x in xs[::-1]],
                         Y_CF - 0.3, Y_CF, SERENA * 1.1, bottom=True))                     # floor band
    # windows: the river face and the street face; the three big windows of 1860 over the loggia (street side)
    parts += corridor_windows(-47.0, 51.0, 4.6, zc, -1, 17.7)
    parts += corridor_windows(-47.0, -14.5, 4.6, zs_e, 1, 17.7)
    parts += corridor_windows(11.5, 51.0, 4.6, zs_e, 1, 17.7)
    parts += corridor_windows(-8.2, 5.8, 7.0, zs_e, 1, 18.2, big=True)
    parts += loggia()
    parts += round_the_tower()
    return parts


def loggia():
    """Three round arches on each side of the street under the corridor, in the middle of the bridge."""
    parts = []
    x0, x1, yb = -11.6, 8.4, deck(-1.6)
    pier = 1.0
    w = (x1 - x0 - 4 * pier) / 3
    ysp = 13.0
    poly = [(x1, Y_CF), (x0, Y_CF), (x0, yb)]
    for k in range(3):
        a = x0 + pier + k * (w + pier)
        poly += [(a, yb), (a, ysp)]
        poly += [(a + w / 2 - w / 2 * math.cos(t), ysp + w / 2 * math.sin(t)) for t in np.linspace(0, math.pi, 13)[1:-1]]
        poly += [(a + w, ysp), (a + w, yb)]
    poly.append((x1, yb))
    for zf, sgn in ((zc, 1), (zs_e, -1)):
        zm = zf((x0 + x1) / 2)
        z0, z1 = sorted((zm, zm + sgn * 0.8))
        parts.append(paint(prism_xy(poly[::-1], z0, z1, CORR), CORR, 80 + sgn, 0.05))
        for k in range(4):                                     # imposts and capitals
            a = x0 + k * (w + pier)
            parts.append(B(a - 0.1, a + pier + 0.1, ysp - 0.3, ysp, z0 - 0.08, z1 + 0.08, SERENA))
            parts.append(B(a + 0.05, a + pier - 0.05, yb, ysp - 0.3, z0 - 0.05, z1 + 0.05, SERENA * 1.05))
        for k in range(3):                                     # archivolts
            a = x0 + pier + k * (w + pier)
            arc = [(a + w / 2 - (w / 2 + e) * math.cos(t), ysp + (w / 2 + e) * math.sin(t))
                   for e in (0.0,) for t in np.linspace(0, math.pi, 13)]
            arc2 = [(a + w / 2 - (w / 2 + 0.35) * math.cos(t), ysp + (w / 2 + 0.35) * math.sin(t)) for t in np.linspace(math.pi, 0, 13)]
            parts.append(prism_xy(arc + arc2, z0 - 0.06, z1 + 0.06, SERENA))
    # the river parapet between the piers
    zr = zc(-1.6)
    parts.append(paint(B(x0, x1, yb - 0.2, yb + 1.0, zr, zr + 0.55, STONE * 1.03), STONE, 85))
    return parts


def round_the_tower():
    """The corridor round the Torre dei Mannelli on stone corbels, then on along Via de' Guicciardini."""
    parts = []
    za, zb = -3.0, -0.3
    parts.append(paint(B(50.8, 64.4, 15.6, Y_CE, za, zb, CORR), CORR, 90, 0.05))
    parts.append(paint(B(62.7, 64.4, 15.6, Y_CE, -6.2, zb, CORR), CORR, 91, 0.05))
    parts.append(paint(B(63.5, 72.6, 12.6, Y_CE, -11.8, -6.0, CORR), CORR, 92, 0.05))
    parts.append(roof_tiles(sheet([[(x, Y_CE - 0.25, za - 0.5), (x, Y_CR - 0.4, (za + zb) / 2), (x, Y_CE - 0.25, zb + 0.5)]
                                   for x in (53.6, 64.9)], ROOF)))
    parts.append(roof_tiles(sheet([[(x, Y_CE - 0.25, -12.3), (x, Y_CR, -8.9), (x, Y_CE - 0.25, -5.5)]
                                   for x in (63.0, 72.6)], ROOF)))
    parts.append(B(50.6, 64.6, Y_CE - 0.35, Y_CE, za - 0.25, zb + 0.25, CORR * 0.93))
    for x in (55.0, 57.6, 60.2, 62.8):                               # the corbels and the small arches between them
        parts.append(tube([(x, 10.6, -2.6), (x, 15.4, -0.7)], 0.32, SERENA, 4))
        parts.append(B(x - 0.45, x + 0.45, 15.0, 15.6, -3.0, -0.3, SERENA))
    parts.append(B(50.8, 64.4, 15.35, 15.6, za, zb, SERENA * 1.1))
    for x in (56.3, 58.9, 61.5):
        parts.append(qz(x - 0.4, x + 0.4, 18.0, 18.8, zb, 1, DARK))                   # round windows (as squares)
    parts += corridor_windows(66.0, 71.0, 4.6, lambda x: -11.8, -1, 17.7)
    parts += corridor_windows(66.0, 71.0, 4.6, lambda x: -6.0, 1, 17.7)
    return parts


# ── Torre dei Mannelli (13th century) ───────────────────────────────────────
def mannelli():
    parts = []
    P = [(53.6, -2.9), (62.7, -2.1), (63.0, -6.0), (63.5, -11.6), (54.4, -12.4), (54.1, -8.6)]
    parts.append(paint(extrude(P, FOUND, 26.0, TOWER, top=False), TOWER, 100, 0.14, 0.5))
    parts.append(paint(extrude(P, 26.0, 31.4, BRICK), BRICK, 101, 0.12, 0.8))
    cen = np.mean(P, 0)
    big = [tuple(cen + (np.array(p) - cen) * 1.18) for p in P]
    parts.append(paint(extrude(big, 31.4, 31.65, WOOD * 1.4), WOOD, 102))
    parts.append(roof_tiles(loft(big, 31.65, 33.6, 0.12, ROOF)))
    # arched windows of the upper floors on the free faces (south and east) and the doors
    for y in (23.0, 28.3):
        for x in (56.8, 60.6):
            parts.append(qz(x - 0.55, x + 0.55, y - 0.9, y + 0.9, -12.1, -1, DARK))
    for z in (-4.8, -9.4):
        for y in (23.0, 28.3):
            parts.append(qx(z - 0.55, z + 0.55, y - 0.9, y + 0.9, 63.3, 1, DARK))
    parts.append(qx(-9.6, -7.4, Y_ST, Y_ST + 3.2, 63.3, 1, WOOD))
    return parts


# ── The corridor along the Lungarno degli Archibusieri, on its loggia ──────
LUNG = [(-53.0, -7.0), (-50.8, -72.3), (-49.6, -104.0)]


def along(m, p0, p1):
    """Mesh built with x = distance along p0→p1 and z = offset towards the river (+X side): put it there."""
    d = np.array(p1, float) - np.array(p0, float)
    L = np.linalg.norm(d); d /= L
    nrm = np.array([-d[1], d[0]])
    if nrm[0] < 0:
        nrm = -nrm
    u, w = m.v[:, 0].copy(), m.v[:, 2].copy()
    m.v[:, 0] = p0[0] + u * d[0] + w * nrm[0]
    m.v[:, 2] = p0[1] + u * d[1] + w * nrm[1]
    if d[0] * nrm[1] - nrm[0] * d[1] < 0:                       # mirrored: keep the faces outwards
        m.f = m.f[:, ::-1]
    return m


def lungarno_corridor():
    parts = []
    hw = 3.0
    for k in range(len(LUNG) - 1):
        p0, p1 = LUNG[k], LUNG[k + 1]
        L = math.dist(p0, p1)
        ms = []
        u0 = 7.0 if k == 0 else 0.0                     # the first 7 m cross over the street at the bridge's end
        u1 = L + (0.3 if k == 0 else 0.0)
        ms.append(paint(B(0, u1, Y_CF, Y_CE, -hw, hw, CORR), CORR, 110 + k, 0.05))
        ms.append(B(-0.2, u1 + 0.2, Y_CE - 0.35, Y_CE, -hw - 0.25, hw + 0.25, CORR * 0.93))
        ms.append(roof_tiles(sheet([[(u, Y_CE - 0.25, -hw - 0.5), (u, Y_CR - 0.3, 0.0), (u, Y_CE - 0.25, hw + 0.5)]
                                    for u in (-0.3, u1 + 0.3)], ROOF)))
        if k == 0:
            ms.append(B(0, u0, Y_CF - 1.2, Y_CF, -hw, hw, CORR * 0.97))
            ms.append(B(0.0, u0, Y_CF - 1.45, Y_CF - 1.2, -hw - 0.1, hw + 0.1, SERENA))
        # the loggia: a back wall, and the arcade towards the river
        ms.append(paint(B(u0, u1, Y_ST - 0.2, Y_CF, -hw, -hw + 0.7, CORR), CORR, 120 + k, 0.05))
        ms.append(B(u0, u1, Y_ST - 0.3, Y_ST, -hw, hw, PAVING))
        bay = 5.2
        nb = max(1, int((u1 - u0) / bay))
        bay = (u1 - u0) / nb
        pier = 1.3
        w = bay - pier
        ysp = Y_ST + 5.6
        poly = [(u1, Y_CF), (u0, Y_CF), (u0, Y_ST)]
        for i in range(nb):
            a = u0 + i * bay + pier / 2
            poly += [(a, Y_ST), (a, ysp)]
            poly += [(a + w / 2 - w / 2 * math.cos(t), ysp + w / 2 * math.sin(t)) for t in np.linspace(0, math.pi, 11)[1:-1]]
            poly += [(a + w, ysp), (a + w, Y_ST)]
        poly.append((u1, Y_ST))
        ms.append(paint(prism_xy(poly[::-1], hw - 0.7, hw, CORR), CORR, 130 + k, 0.05))
        for i in range(nb + 1):
            a = u0 + i * bay
            ms.append(B(a - 0.75, a + 0.75, ysp - 0.3, ysp, hw - 0.75, hw + 0.06, SERENA))
            ms.append(B(a - 0.55, a + 0.55, Y_ST, ysp - 0.3, hw - 0.75, hw + 0.04, SERENA * 1.06))
        for i in range(nb):
            a = u0 + i * bay + bay / 2
            ms.append(qz(a - 0.62, a + 0.62, 17.1, 18.3, hw, 1, SERENA))
            ms.append(qz(a - 0.45, a + 0.45, 17.25, 18.15, hw + 0.02, 1, DARK))
            ms.append(qz(a - 0.62, a + 0.62, 17.1, 18.3, -hw, -1, SERENA))
            ms.append(qz(a - 0.45, a + 0.45, 17.25, 18.15, -hw - 0.02, -1, DARK))
        ms.append(B(u0, u1, Y_CF - 0.3, Y_CF, -hw - 0.08, hw + 0.08, SERENA * 1.1))
        parts.append(along(merge(ms), p0, p1))
    return parts


# ── The embankments of the Arno and the lungarni ────────────────────────────
def wall_along(line, y0, y1, thick, c, seed, top_c=None, inland=-1):
    """A wall whose river face follows the polyline (x, z), thick metres inland (inland = −1: towards −X)."""
    ms = []
    for k in range(len(line) - 1):
        p0, p1 = line[k], line[k + 1]
        L = math.dist(p0, p1)
        m = B(0, L, y0, y1, -thick, 0.0, c) if inland < 0 else B(0, L, y0, y1, 0.0, thick, c)
        m = along(m, p0, p1)
        paint(m, c, seed + k, 0.14, 0.35)
        if top_c is not None:
            by_normal(m, lambda n: n[:, 1] > 0.8, top_c, seed + 10 + k)
        ms.append(wet(m))
    return ms


def embankments():
    parts = []
    # north bank, upstream: the wall under the corridor's loggia (Lungarno degli Archibusieri), to the Uffizi
    parts += wall_along([(-47.3, -13.0), (-47.6, -72.3), (-46.4, -104.0)], FOUND, Y_ST - 0.2, 3.0, BANK, 140)
    # north bank, downstream: Lungarno degli Acciaiuoli, its wall, parapet and pavement
    nd = [(-51.4, 15.5), (-52.0, 80.0), (-52.7, 150.0)]
    parts += wall_along(nd, FOUND, Y_ST, 5.0, BANK, 150, top_c=PAVING)
    parts += [paint(m, BANK * 1.06, 155) for m in wall_along(nd, Y_ST, Y_ST + 1.0, 0.55, BANK * 1.06, 156)]
    parts += wall_along([(p[0] - 0.05, p[1]) for p in nd], Y_ST + 1.0, Y_ST + 1.15, 0.7, RING, 157)
    # south bank: the stone footings of the houses of Borgo San Jacopo (downstream) and Via de' Bardi (upstream)
    sd = [(46.0, 14.0), (45.9, 80.0), (45.8, 126.0), (47.2, 150.0)]
    su = [(47.6, -12.5), (48.8, -110.0), (51.9, -150.0)]
    for line, seed in ((sd, 160), (su, 170)):
        parts += wall_along(line, FOUND, Y_ST - 0.6, 3.0, BANK * 0.97, seed, top_c=BANK * 0.9, inland=1)
        parts += wall_along([(x - 0.35, z) for x, z in line], FOUND, 1.2, 0.6, STONE_D, seed + 5, inland=1)   # the footing
    return parts


FOOTPRINT = [(-57.5, 16.5), (52.5, 16.5), (52.5, 0.5), (65.5, 0.5), (65.5, -5.5), (73.0, -5.5), (73.0, -12.5),
             (54.0, -13.0), (-46.0, -14.5), (-45.5, -104.5), (-57.0, -104.5), (-57.5, -14.5)]


def main():
    out = ROOT / "models" / "Q208633"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(bridge() + shops() + corridor() + mannelli() + lungarno_corridor() + embankments())
    tris, size = write_glb(out / "model.glb", [("ponte_vecchio", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
