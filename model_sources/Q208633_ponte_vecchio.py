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

import archkit as ak  # noqa: E402

rng = np.random.default_rng(1345)

STONE = np.array((0.78, 0.73, 0.655))      # pietra forte of the bridge
STONE_D = np.array((0.62, 0.585, 0.53))    # wet and older, low down
RING = np.array((0.85, 0.80, 0.72))       # voussoirs and string courses
PAVING = np.array((0.68, 0.66, 0.63))
CORR = np.array((0.94, 0.87, 0.74))       # the corridor's yellowish plaster
SERENA = np.array((0.60, 0.59, 0.56))     # pietra serena frames and corbels
ROOF = np.array((0.70, 0.47, 0.37))
WOOD = np.array((0.42, 0.29, 0.22))
DARK = np.array((0.11, 0.10, 0.09))
BANK = np.array((0.74, 0.70, 0.63))
BRICK = np.array((0.80, 0.60, 0.48))
TOWER = np.array((0.74, 0.70, 0.63))
MARBLE = np.array((0.86, 0.85, 0.82))
BRONZE = np.array((0.24, 0.22, 0.17))
GLASS = np.array((0.27, 0.32, 0.36))
WHITE = np.array((0.92, 0.91, 0.87))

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


# ── Faces ───────────────────────────────────────────────────────────────────
def face(x, z, s):
    """A façade plane at z looking to +z (s = 1) or −z (s = −1); u grows with x·s."""
    return ak.at(0 if s > 0 else 180, x, z)


def window(o, wall_mat, c, frame, shut=None, d=0.22, bars=True):
    """A window: the reveal, the glass with its glazing bars and, open against the wall, the shutters."""
    ak.recess(wall_mat, o, d, c, GLASS, pmat="glass")
    u, w, y0, y1 = o[:4]
    if bars:
        ak.rect("madera", u - 0.04, u + 0.04, y0, y1, frame, -d + 0.05)
        ak.rect("madera", u - w / 2, u + w / 2, y1 - 0.42 * (y1 - y0) - 0.03, y1 - 0.42 * (y1 - y0) + 0.03, frame, -d + 0.06)
    ak.bx("stone", u - w / 2 - 0.1, u + w / 2 + 0.1, y0 - 0.1, y0, 0, 0.12, SERENA * 1.25, "xXZYy")
    if shut is not None:
        sw = min(0.5, w * 0.5)
        for q in (-1, 1):
            a, b = sorted((u + q * (w / 2 + 0.03), u + q * (w / 2 + 0.03 + sw)))
            ak.bx("madera", a, b, y0 - 0.04, y1 + 0.04, 0, 0.07, shut, "xXZYy")


# The shops as they stand, read off near-frontal photographs of both faces (x along the bridge in metres):
# x0, x1, height of the eaves, how far the back room hangs out, colour, shutters, windows per floor, extras
CREAM, SAND, GREY = (0.95, 0.88, 0.70), (0.90, 0.83, 0.70), (0.83, 0.79, 0.72)
YELLOW, GOLD, ORANGE, SALMON = (0.95, 0.84, 0.56), (0.94, 0.77, 0.42), (0.91, 0.68, 0.44), (0.92, 0.70, 0.57)
PALE = (0.90, 0.90, 0.80)
GRN, BRN, RED, TEAL = (0.30, 0.44, 0.35), (0.45, 0.32, 0.26), (0.55, 0.28, 0.24), (0.42, 0.56, 0.52)
UPSTREAM = [(37.5, 44.2, 14.0, 1.4, CREAM, GRN, 2, ""), (34.1, 37.5, 13.6, 1.0, SAND, BRN, 1, "pots"), (30.7, 34.1, 13.9, 1.6, (0.93, 0.84, 0.62), GRN, 1, "awning"),
            (27.3, 30.7, 16.3, 1.3, GREY, TEAL, 1, ""), (23.5, 27.3, 14.4, 1.5, SAND, GRN, 1, "terrace"), (20.2, 23.5, 16.9, 1.7, ORANGE, BRN, 1, ""),
            (14.9, 20.2, 15.3, 2.6, CREAM, BRN, 2, "gable"), (13.1, 14.9, 14.9, 1.6, SAND, BRN, 1, ""), (9.0, 13.1, 16.3, 1.5, GREY, BRN, 1, ""),
            (-14.8, -11.3, 14.3, 1.6, YELLOW, BRN, 1, "terrace"), (-18.3, -14.8, 16.4, 1.4, YELLOW, BRN, 1, ""), (-21.9, -18.3, 16.3, 2.3, SALMON, SALMON, 1, "porch"),
            (-25.4, -21.9, 16.5, 1.7, SALMON, RED, 1, "loggia"), (-28.8, -25.4, 16.5, 1.4, GOLD, GRN, 1, ""), (-32.3, -28.8, 14.7, 1.6, SAND, TEAL, 1, ""),
            (-35.7, -32.3, 14.3, 1.3, GREY, GRN, 1, "terrace"), (-39.3, -35.7, 15.0, 1.7, GOLD, BRN, 1, ""), (-42.7, -39.3, 16.7, 1.4, GOLD, BRN, 1, ""),
            (-46.2, -42.7, 15.0, 1.7, GOLD, BRN, 1, "terrace"), (-50.4, -46.2, 13.8, 1.0, CREAM, BRN, 1, "")]
DOWNSTREAM = [(-58.0, -53.0, 19.6, 4.0, (0.94, 0.83, 0.64), BRN, 1, "land"), (-53.0, -49.0, 19.2, 3.6, (0.93, 0.79, 0.58), RED, 1, "land"),
              (-49.0, -45.0, 17.2, 2.0, (0.93, 0.81, 0.68), RED, 1, ""), (-45.0, -34.0, 16.9, 1.6, PALE, GRN, 4, "terrace"),
              (-34.0, -30.2, 17.6, 1.9, YELLOW, GRN, 1, ""), (-30.2, -22.9, 16.3, 1.5, (0.94, 0.90, 0.78), GRN, 3, "terrace"),
              (-22.9, -17.9, 18.0, 3.4, GOLD, BRN, 1, "porch"), (-17.9, -11.0, 17.2, 1.7, ORANGE, RED, 3, ""),
              (7.7, 17.0, 16.8, 2.4, GOLD, BRN, 3, "terrace"), (17.0, 21.0, 18.1, 4.2, YELLOW, BRN, 1, "gable"), (21.0, 25.2, 17.2, 2.4, YELLOW, BRN, 1, ""),
              (25.2, 29.4, 16.8, 2.8, GREY, BRN, 2, "awning"), (29.4, 33.5, 16.6, 2.2, SAND, BRN, 1, "porch"), (33.5, 40.6, 16.9, 2.6, (0.91, 0.83, 0.62), GRN, 2, ""),
              (40.6, 47.6, 16.7, 2.4, (0.89, 0.82, 0.66), TEAL, 2, "porch"), (47.6, 51.0, 16.7, 1.4, GREY, WHITE, 1, "")]


def shop(x0, x1, top, d, c, shut, nw, kind, s):
    """One shop: the back room hung over the river on its struts, the roof, and its front on the street."""
    xm, h = (x0 + x1) / 2, (x1 - x0) / 2
    yd = deck(xm)
    c, shut = np.asarray(c), np.asarray(shut)
    land = kind == "land"
    zf = Z_W if s > 0 else zc(xm)
    zs = zs_w(xm) if s > 0 else zs_e(xm)
    yb = Y_ST - 3.5 if land else yd - 1.0
    back = abs(zs - zf) if s > 0 else -0.12                   # downstream the house goes through to the street
    gable = kind == "gable"
    rise = 0.0 if gable else (1.0 if s > 0 else min(0.9, max(0.3, Y_CF + 0.9 - top)))
    flat_roof = kind == "terrace"
    if flat_roof:
        rise = 0.0
    with face(xm, zf + s * d, s):
        us = [-h + (i + 0.5) * 2 * h / nw for i in range(nw)]
        nfl = 2 if top - yd < 8.2 else 3
        fh = (top - yd + 1.0) / nfl
        ops = [ak.op(u, 1.15 if nw * 2.3 > 2 * h else 1.35, yd - 1.0 + fh * k + (1.05 if k == 0 else 0.95), yd - 1.0 + fh * k + 2.3, 0) for u in us for k in range(nfl)]
        if land:
            ops += [ak.op(0.0, 1.0, yb + 1.2, yb + 2.4, 0)]
        ak.wall("plaster", -h, h, yb, top, c, 0.0, ops, top=(lambda v: top + 1.0 * (1 - abs(v) / h)) if gable else None)
        for k, o in enumerate(ops):
            window(o, "plaster", c * 0.95, WHITE if k % 3 else WOOD, shut)
        D = d + back                                          # the side walls, closed up to the roof
        for q in (-1, 1):
            ak.add("plaster", [(q * h, yb, 0), (q * h, yb, -D), (q * h, top + rise, -D), (q * h, top, 0)], c * 0.97, (q, 0, 0))
        ak.add("madera", [(-h, yb, 0), (h, yb, 0), (h, yb, -d - 0.1), (-h, yb, -d - 0.1)], WOOD * 0.9, (0, -1, 0))
        if not land:                                          # floor beams and the struts (sporti) under the room
            ak.bx("madera", -h, h, yb - 0.22, yb + 0.02, -0.2, 0.07, WOOD, "xXzZYy")
            n = max(2, int(round(2 * h / 1.35)))
            for i in range(n + 1):
                u = -h + 0.15 + i * (2 * h - 0.3) / n
                ak.bx("madera", u - 0.08, u + 0.08, yb - 0.2, yb, -d, -0.1, WOOD * 0.85, "xXy")
                ak.slab("madera", [(0, 0)], 0, 0, WOOD) if False else None
                y0, w0, y1, w1 = yb - min(2.4, 0.9 + d), -d, yb - 0.15, -0.25
                for q in (-1, 1):
                    ak.add("madera", [(u + q * 0.09, y0, w0), (u + q * 0.09, y0 + 0.28, w0), (u + q * 0.09, y1, w1), (u + q * 0.09, y1, w1 - 0.28)], WOOD, (q, 0, 0))
                ak.add("madera", [(u - 0.09, y0, w0), (u + 0.09, y0, w0), (u + 0.09, y1, w1), (u - 0.09, y1, w1)], WOOD, (0, -1, 1))
        if gable:
            for q in (-1, 1):
                ak.add("teja", [(q * (h + 0.3), top - 0.1, 0.5), (0, top + 1.05, 0.5), (0, top + 1.05, -D), (q * (h + 0.3), top - 0.1, -D)], ROOF, (q * 0.3, 1, 0))
            ak.bx("stone", -1.2, 1.2, yb + 0.05, yb + 0.25, 0, 0.8, SERENA * 1.2, "xXZYy")          # the balcony with its creeper
            with ak.at(0, 0, 0.8):
                ak.balustrade("hierro", -1.2, 1.2, yb + 0.25, 0.9, (0.25, 0.25, 0.24), 0.0, 0.3, 0.05)
            for q in (-1, 1):
                ak.bx("jardin", q * 1.25 - 0.22, q * 1.25 + 0.22, yb + 0.6, yb + 3.5, 0, 0.16, (0.36, 0.46, 0.24), "xXZYy")
            ak.bx("jardin", -1.5, 1.5, yb + 3.2, yb + 3.75, 0, 0.2, (0.40, 0.50, 0.26), "xXZYy")
        elif flat_roof:                                       # a roof terrace with its railing
            ak.up("suelo", [(-h, top, 0), (h, top, 0), (h, top, -D), (-h, top, -D)], ROOF * 1.05)
            ak.bx("teja", -h - 0.05, h + 0.05, top - 0.12, top + 0.06, 0, 0.35, ROOF, "xXZYy")
            ak.balustrade("hierro", -h, h, top + 0.04, 1.0, (0.30, 0.29, 0.27), -0.12, 0.45, 0.06)
            for u in (-0.5 * h, 0.35 * h):
                ak.lat("jardin", [(0.18, top + 0.05), (0.42, top + 0.5), (0.0, top + 1.1)], (0.38, 0.48, 0.26), 6, u, -0.55)
        else:
            k = rise / D if D > 0 else 0
            ya = top - 0.45 * k + 0.02
            ak.up("teja", [(-h - 0.06, ya, 0.45), (h + 0.06, ya, 0.45), (h + 0.06, top + rise, -D), (-h - 0.06, top + rise, -D)], ROOF * (0.94 + 0.12 * ((x0 * 7.3) % 1)))
            ak.rect("teja", -h - 0.06, h + 0.06, ya - 0.14, ya, ROOF * 0.85, 0.45)
            ak.add("madera", [(-h, ya - 0.14, 0.45), (h, ya - 0.14, 0.45), (h, ya - 0.1, 0), (-h, ya - 0.1, 0)], WOOD, (0, -1, 0))
        if kind == "porch":
            y = yd - 1.0 + fh + 0.55
            ak.up("teja", [(-h * 0.8, y, 0.8), (h * 0.8, y, 0.8), (h * 0.8, y + 0.4, 0), (-h * 0.8, y + 0.4, 0)], ROOF)
            ak.add("madera", [(-h * 0.8, y - 0.05, 0.8), (h * 0.8, y - 0.05, 0.8), (h * 0.8, y + 0.3, 0), (-h * 0.8, y + 0.3, 0)], WOOD, (0, -1, 0))
        if kind == "awning":
            y = ops[0][3] + 0.1
            ak.add("tela", [(-0.9, y - 0.5, 0.75), (0.9, y - 0.5, 0.75), (0.9, y, 0.05), (-0.9, y, 0.05)], WHITE, (0, 1, 1))
        if kind == "pots":
            ak.bx("jardin", -0.8, 0.8, ops[0][2] - 0.25, ops[0][2] + 0.1, 0.05, 0.35, (0.44, 0.46, 0.26), "xXZYy")
        if kind == "loggia":
            ak.balustrade("madera", -h + 0.1, h - 0.1, top - 1.7, 0.8, SALMON, 0.12, 0.22, 0.06)
    # the street front: the wooden shutters (madielle) of the jewellers, their little roof, windows above
    st = -s
    yt = top + rise if s > 0 else Y_CF
    with face(xm, zs, st):
        ops = [ak.op(u, 0.95, y, y + 1.35, 0) for u in us[:max(1, nw)] for y in ((yd + 4.3,) if yt - yd < 9 else (yd + 4.3, yd + 7.0))]
        ak.wall("plaster", -h, h, yd - 0.3, yt, c, 0.0, ops)
        for o in ops:
            window(o, "plaster", c * 0.95, WOOD, shut)
        n = max(1, int(round(2 * h / 3.6)))
        for i in range(n):
            u, w = -h + (i + 0.5) * 2 * h / n, h / n - 0.25
            ak.bx("madera", u - w, u + w, yd - 0.2, yd + 3.0, 0, 0.16, WOOD * 0.8, "xXZY")
            ak.rect("glass", u - w + 0.2, u + w - 0.9, yd + 1.0, yd + 2.6, GLASS, 0.2)
            for q in (-1, 1):
                ak.bx("madera", u + q * w - 0.08, u + q * w + 0.08, yd - 0.2, yd + 3.1, 0.1, 0.3, WOOD, "xXZ")
        ak.up("teja", [(-h, yd + 3.15, 0.85), (h, yd + 3.15, 0.85), (h, yd + 3.6, 0), (-h, yd + 3.6, 0)], ROOF)
        ak.rect("madera", -h, h, yd + 3.0, yd + 3.15, WOOD, 0.85)
        ak.add("madera", [(-h, yd + 3.0, 0.85), (h, yd + 3.0, 0.85), (h, yd + 3.3, 0), (-h, yd + 3.3, 0)], WOOD, (0, -1, 0))


def shops():
    for it in UPSTREAM:
        shop(*it, -1)
    for it in DOWNSTREAM:
        shop(*it, 1)
    yd = deck(-1.5)                                           # the downstream terrace: its parapet and the Cellini monument
    ak.bx("sillares", -11.0, 7.7, yd - 0.4, yd + 1.0, Z_W - 0.5, Z_W, STONE * 1.03, "xXzZ")
    ak.bx("sillares", -11.0, 7.7, yd + 1.0, yd + 1.15, Z_W - 0.6, Z_W + 0.08, RING * 1.02, "xXzZYy")
    cellini(-2.45, yd, 6.3)
    # the paving of the street and of the two terraces
    xs = [-75.0, -58.0, -50.0, -44.0, -38.0, -32.0, -26.0, -20.0, -15.0, -11.4, -5.0, 1.0, 7.9, 14.0, 20.0, 26.0, 32.0, 38.0, 44.0, 50.0, 56.0]
    for a, b in zip(xs[1:-1], xs[2:]):
        t = -11.5 < (a + b) / 2 < 8.0
        z = lambda x: (zc(x) + 0.4 if t else zs_e(x) - 0.2, Z_W - 0.3 if t else zs_w(x) + 0.2)     # noqa: E731
        (a0, a1), (b0, b1) = z(a), z(b)
        ak.up("empedrado", [(a, deck(a) + 0.05, a0), (b, deck(b) + 0.05, b0), (b, deck(b) + 0.05, b1), (a, deck(a) + 0.05, a1)], PAVING)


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
    for m in ms[:5]:
        ak.mesh("marmol" if m is ms[0] else "hierro", m)
    for m in ms[5:-1]:
        ak.mesh("marmol", m)
    ak.mesh("bronce", ms[-1])


# ── The Vasari Corridor on the bridge, its loggia, round the tower ──────────
def grated(o, c, mat="plaster"):
    """The small square windows of the corridor: stone frame and iron grille."""
    ak.recess(mat, o, 0.25, c, GLASS, pmat="glass")
    ak.band("stone", o, 0.2, SERENA * 1.15, 0.06, foot=True)
    u, w, y0, y1 = o[:4]
    for k in (-1, 0, 1):
        ak.rect("hierro", u + k * w / 4 - 0.025, u + k * w / 4 + 0.025, y0, y1, DARK * 2, -0.04)
        ak.rect("hierro", u - w / 2, u + w / 2, (y0 + y1) / 2 + k * w / 4 - 0.025, (y0 + y1) / 2 + k * w / 4 + 0.025, DARK * 2, -0.03)


def roof_and_eaves(a, b, c_, d_, ye=Y_CE, yr=Y_CR, ends=(0.0, 0.0)):
    """The long gable roof between two opposite walls a-b (one side) and c_-d_ (the other), with its eaves."""
    a, b, c_, d_ = (np.array(p, float) for p in (a, b, c_, d_))
    u = (b - a) / np.linalg.norm(b - a)
    a, c_ = a - u * ends[0], c_ - u * ends[0]; b, d_ = b + u * ends[1], d_ + u * ends[1]
    for p, q, r, s in ((a, b, c_, d_), (c_, d_, a, b)):
        o1, o2 = (p - r) / np.linalg.norm(p - r) * 0.65, (q - s) / np.linalg.norm(q - s) * 0.65
        m1, m2 = (p + r) / 2, (q + s) / 2
        P, Q = p + o1, q + o2
        ak.up("teja", [(P[0], ye - 0.05, P[1]), (Q[0], ye - 0.05, Q[1]), (m2[0], yr, m2[1]), (m1[0], yr, m1[1])], ROOF)
        n = (o1[0], 0, o1[1])
        ak.add("teja", [(P[0], ye - 0.2, P[1]), (Q[0], ye - 0.2, Q[1]), (Q[0], ye - 0.05, Q[1]), (P[0], ye - 0.05, P[1])], ROOF * 0.85, n)
        ak.add("madera", [(P[0], ye - 0.2, P[1]), (Q[0], ye - 0.2, Q[1]), (q[0], ye - 0.12, q[1]), (p[0], ye - 0.12, p[1])], WOOD, (0, -1, 0))


def corridor():
    # the river face, bay by bay: the windows as on the photographs, small and square, over the shops
    wins = [42.3, 33.2, 26.5, 19.5, 12.7, 5.9, -0.9, -7.7, -14.4, -21.3, -28.1, -35.0, -41.8, -48.6]
    segs = [(-50.4, -11.6), (-11.6, 8.4), (8.4, 53.6)]
    x0, x1, yb = -11.6, 8.4, deck(-1.6)
    w = (x1 - x0 - 4.0) / 3
    arches = [ak.op((k - 1) * (w + 1.0), w, yb, 13.0 + w / 2, w / 2) for k in range(3)]
    for k, (a, b) in enumerate(segs):
        L = b - a
        A, B_ = (b, zc(b)), (a, zc(a))
        with ak.side(A, B_):
            H = math.dist(A, B_) / 2
            ops = [ak.op(((a + b) / 2 - x) * 2 * H / L, 0.95, 17.75, 18.8, 0) for x in wins if a < x < b]
            if k == 1:
                ops = [ak.op((q) * 6.8, 0.95, 17.75, 18.8, 0) for q in (-1, 0, 1)]
                ak.wall("plaster", -H, H, 16.6, Y_CE, CORR, 0.0, ops); ak.wall("plaster", -H, H, yb, 16.6, CORR, 0.0, arches, n=6)
            else:
                ak.wall("plaster", -H, H, 7.6, Y_CE, CORR, 0.0, ops)
                if k == 2:                                    # the shuttered windows of the southern end
                    for x in (42.6, 39.5, 36.2, 32.6):
                        u = ((a + b) / 2 - x) * 2 * H / L
                        ak.bx("madera", u - 0.5, u + 0.5, 14.6, 16.4, 0, 0.08, BRN, "xXZYy")
            for o in ops:
                grated(o, CORR)
            ak.cornice("plaster", -H, H, Y_CE - 0.35, 0.35, 0.2, CORR * 0.97)
            for x in (-11.6, 8.4, 33.9, -36.0):               # the rainwater pipes
                if a <= x <= b and not (k == 1):
                    u = ((a + b) / 2 - x) * 2 * H / L
                    ak.bx("hierro", u - 0.07, u + 0.07, 13.0, Y_CE - 0.4, 0, 0.14, (0.45, 0.36, 0.30), "xXZ")
    # the street face
    for k, (a, b) in enumerate([(-50.4, -11.6), (-11.6, 8.4), (8.4, 37.5), (37.6, 50.8)]):
        A, B_ = (a, zs_e(a)), (b, zs_e(b))
        with ak.side(A, B_):
            H = math.dist(A, B_) / 2
            if k == 1:                                        # the three big windows of the 19th century over the arches
                ops = [ak.op(q * (w + 1.0), 5.5, 17.3, 20.0, 0) for q in (-1, 0, 1)]
                ak.wall("plaster", -H, H, 16.6, Y_CE, CORR, 0.0, ops); ak.wall("plaster", -H, H, yb, 16.6, CORR, 0.0, arches, n=6)
                for o in ops:
                    ak.recess("plaster", o, 0.3, CORR, GLASS, pmat="glass"); ak.band("madera", o, 0.12, WOOD, 0.05, foot=True)
                    for i in range(1, 4):
                        u = o[0] - 2.75 + 5.5 * i / 4
                        ak.bx("madera", u - 0.07, u + 0.07, 17.3, 20.0, -0.3, -0.12, WOOD, "xXZ")
                    ak.rect("madera", o[0] - 2.75, o[0] + 2.75, 19.1, 19.2, WOOD, -0.15)
            else:
                ops = [ak.op(-H + (i + 0.5) * 2 * H / int(H / 2.4), 0.9, 17.75, 18.7, 0) for i in range(int(H / 2.4))]
                ak.wall("plaster", -H, H, Y_CF - 0.2, Y_CE, CORR, 0.0, ops)
                for o in ops:
                    grated(o, CORR)
            ak.cornice("plaster", -H, H, Y_CE - 0.35, 0.35, 0.2, CORR * 0.97)
    with ak.at(90, 50.8, (zc(50.8) + zs_e(50.8)) / 2):
        ak.rect("plaster", -4.2, 4.2, Y_CF, Y_CE, CORR)
    for a, b in ((-50.4, 8.4), (8.4, 37.5), (37.5, 53.6)):
        roof_and_eaves((a, zc(a)), (b, zc(b)), (a, zs_e(a) if a != 37.5 else zs_e(37.7)), (b, zs_e(b)))
    # inside the loggia: piers, imposts, the ceiling, the parapet to the river
    for z, s in ((zc, -1), (zs_e, 1)):
        A, B_ = ((x1, z(x1)), (x0, z(x0))) if s < 0 else ((x0, z(x0)), (x1, z(x1)))
        with ak.side(A, B_):
            H = math.dist(A, B_) / 2
            for o in arches:
                ak.recess("plaster", o, 0.9, CORR * 0.98, CORR, pane=False, n=6)
                ak.band("stone", o, 0.34, SERENA * 1.2, 0.08, n=6)
            for i in range(4):
                u = (i - 1.5) * (w + 1.0)
                ak.bx("stone", u - 0.5, u + 0.5, yb, 12.7, -0.93, 0.07, SERENA * 1.2, "xXzZ")
                ak.bx("stone", u - 0.65, u + 0.65, 12.7, 13.05, -1.05, 0.2, SERENA * 1.28, "xXzZYy")
            with ak.at(180, 0, -0.9):
                ak.wall("plaster", -H, H, yb, 16.6, CORR * 0.97, 0.0, [(-o[0],) + o[1:] for o in arches], n=6)
    ak.add("plaster", [(x0, 16.55, zc(x0)), (x1, 16.55, zc(x1)), (x1, 16.55, zs_e(x1)), (x0, 16.55, zs_e(x0))], CORR * 0.96, (0, -1, 0))
    for x, q in ((x0, 1), (x1, -1)):                          # the flank walls of the neighbouring shops
        with ak.at(90 * q, x, (zc(x) + zs_e(x)) / 2):
            h = abs(zc(x) - zs_e(x)) / 2
            ak.rect("plaster", -h, h, yb - 0.4, 16.6, CORR)
    zr = zc(-1.6)
    ak.bx("sillares", x0, x1, yb - 0.2, yb + 0.95, zr, zr + 0.55, STONE * 1.03, "zZY")
    round_the_tower()


def corbelled(a, b, y0=15.2):
    """The corridor's wall round the tower: small arches on the long stone brackets, round windows above."""
    with ak.side(a, b):
        L = math.dist(a, b); h = L / 2
        n = max(1, int(round(L / 2.9))); g = L / n
        ops = [ak.op(-h + (i + 0.5) * g, g - 0.6, y0, y0 + (g - 0.6) / 2 + 0.15, (g - 0.6) / 2) for i in range(n)]
        ak.wall("plaster", -h, h, y0, 17.2, CORR, 0.0, ops, n=4)
        rd = [ak.op(-h + (i + 0.5) * g, 0.9, 18.0, 18.9, 0.45) for i in range(n)]
        ak.rect("plaster", -h, h, 17.2, Y_CE, CORR)
        for o in ops:
            ak.recess("plaster", o, 1.2, CORR * 0.95, CORR, pane=False, n=4)
        for o in rd:
            ak.ring("stone", o[0], 18.6, 0.36, 0.6, SERENA * 1.15, 0.08, 10); ak.disc("glass", o[0], 18.6, 0.37, GLASS, 0.04, 10)
        for i in range(n + 1):
            u = -h + i * g
            P = [(11.0, -2.3), (11.9, -2.3), (y0 - 0.45, -0.1), (y0 - 0.45, -0.9)]
            for q in (-1, 1):
                ak.add("stone", [(u + q * 0.24, y, w) for y, w in P], SERENA * 1.1, (q, 0, 0))
            ak.add("stone", [(u - 0.24, 11.0, -2.3), (u + 0.24, 11.0, -2.3), (u + 0.24, y0 - 0.45, -0.1), (u - 0.24, y0 - 0.45, -0.1)], SERENA * 1.15, (0, -0.6, 1))
            ak.bx("stone", u - 0.42, u + 0.42, y0 - 0.5, y0, -1.0, 0.1, SERENA * 1.2, "xXZYy")
        ak.cornice("plaster", -h, h, Y_CE - 0.35, 0.35, 0.2, CORR * 0.97)


def round_the_tower():
    """The corridor round the Torre dei Mannelli on stone brackets, then on along Via de' Guicciardini."""
    corbelled((50.8, -0.3), (64.4, -0.3)); corbelled((64.4, -0.3), (64.4, -6.1))
    ak.add("plaster", [(50.8, 16.4, -0.3), (64.4, 16.4, -0.3), (64.4, 16.4, -3.2), (50.8, 16.4, -3.2)], CORR * 0.95, (0, -1, 0))
    ak.add("plaster", [(62.7, 16.4, -0.3), (64.4, 16.4, -0.3), (64.4, 16.4, -6.2), (62.7, 16.4, -6.2)], CORR * 0.95, (0, -1, 0))
    for a, b in (((72.6, -11.8), (63.5, -11.8)), ((64.4, -6.0), (72.6, -6.0)), ((72.6, -6.0), (72.6, -11.8))):
        with ak.side(a, b):
            h = math.dist(a, b) / 2
            ops = [ak.op(t * h, 0.95, 17.5, 18.5, 0) for t in ((-0.4, 0.4) if h > 3.5 else (0.0,))]
            ak.wall("plaster", -h, h, 12.6, Y_CE, CORR, 0.0, ops)
            for o in ops:
                grated(o, CORR)
    ak.add("plaster", [(63.5, 12.6, -11.8), (72.6, 12.6, -11.8), (72.6, 12.6, -6.0), (63.5, 12.6, -6.0)], CORR * 0.95, (0, -1, 0))
    roof_and_eaves((53.6, -3.2), (64.9, -3.2), (53.6, -0.3), (64.9, -0.3), Y_CE, Y_CR - 0.5)
    roof_and_eaves((63.0, -11.8), (72.6, -11.8), (63.0, -6.0), (72.6, -6.0), ends=(0, 0.4))


# ── Torre dei Mannelli (13th century) ───────────────────────────────────────
def mannelli():
    P = [(53.6, -2.9), (63.0, -2.1), (63.5, -11.6), (54.2, -12.4)]
    for a, b, L in ak.sides(P):
        with ak.side(a, b):
            h = L / 2
            lo = [ak.op(t * h, 1.2, 22.4, 24.7, 0.6) for t in (-0.42, 0.42)]
            hi = [ak.op(t * h, 1.4, 27.7, 29.9, 0.7) for t in (-0.42, 0.42)]
            ak.wall("mamposteria", -h, h, FOUND, 26.2, TOWER, 0.0, lo, n=4)
            ak.wall("ladrillo", -h, h, 26.2, 31.4, BRICK, 0.0, hi, n=4)
            for o, m, c in [(o, "mamposteria", TOWER) for o in lo] + [(o, "ladrillo", BRICK) for o in hi]:
                ak.recess(m, o, 0.35, c * 0.95, GLASS, pmat="glass", n=4); ak.band("ladrillo", o, 0.28, BRICK * 0.95, 0.06, n=4)
                ak.rect("madera", o[0] - 0.05, o[0] + 0.05, o[2], o[3] - 0.1, WOOD, -0.3)
            ak.flat("madera", ak.shape(ak.op(0.0, 2.2, Y_ST, Y_ST + 3.4, 1.1)), WOOD * 0.9, 0.06)
            ak.band("sillares", ak.op(0.0, 2.2, Y_ST, Y_ST + 3.4, 1.1), 0.45, STONE * 1.05, 0.1, n=5)
            ak.add("madera", [(-h - 1.1, 31.35, 1.1), (h + 1.1, 31.35, 1.1), (h, 31.45, 0), (-h, 31.45, 0)], WOOD, (0, -1, 0))
            ak.rect("madera", -h - 1.1, h + 1.1, 31.35, 31.55, WOOD * 1.1, 1.1)
            for i in range(8):
                u = -h + (i + 0.5) * L / 8
                ak.bx("madera", u - 0.08, u + 0.08, 31.2, 31.4, 0, 1.0, WOOD * 0.8, "xXZy")
    cen = np.mean(P, 0)
    Q = [tuple(cen + (np.array(p) - cen) * 1.235) for p in P]
    for i in range(4):
        a, b = Q[i], Q[(i + 1) % 4]
        ak.up("teja", [(a[0], 31.55, a[1]), (b[0], 31.55, b[1]), (cen[0], 33.9, cen[1])], ROOF)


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
    hw, LT = 3.0, CORR * 1.02
    for k in range(len(LUNG) - 1):
        p0, p1 = np.array(LUNG[k]), np.array(LUNG[k + 1])
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        nr = np.array([-d[1], d[0]])                          # towards the river (+x)
        nr = nr if nr[0] > 0 else -nr
        if k == 0:                                            # the first 7 m cross over the street at the bridge's end
            q = p0 + d * 7.0
            for s, (a, b) in ((1, (p0, q)), (-1, (q, p0))):
                with ak.side(tuple(a + nr * hw * s), tuple(b + nr * hw * s)):
                    o = ak.op(0.0, 0.95, 17.4, 18.4, 0)
                    ak.wall("plaster", -3.5, 3.5, Y_CF - 1.4, Y_CE, CORR, 0.0, [o]); grated(o, CORR)
            c = [p0 + nr * hw, q + nr * hw, q - nr * hw, p0 - nr * hw]
            ak.add("plaster", [(p[0], Y_CF - 1.4, p[1]) for p in c], CORR * 0.95, (0, -1, 0))
            with ak.side(tuple(p0 - nr * hw), tuple(p0 + nr * hw)):
                ak.rect("plaster", -hw, hw, Y_CF - 1.4, Y_CE, CORR)
            p0 = q
        L = float(np.linalg.norm(p1 - p0)); h = L / 2
        nb = int(round(L / 5.1)); g = L / nb
        ops = [ak.op(-h + (i + 0.5) * g, g - 1.25, Y_ST, Y_ST + 5.6 + (g - 1.25) / 2, (g - 1.25) / 2) for i in range(nb)]
        sq = [ak.op(-h + (i + 0.5) * g, 0.95, 17.35, 18.4, 0) for i in range(nb)]
        with ak.side(tuple(p0 + nr * hw), tuple(p1 + nr * hw)):
            ak.wall("plaster", -h, h, Y_ST - 0.3, 15.6, CORR, 0.0, ops, n=6); ak.wall("plaster", -h, h, 15.6, Y_CE, CORR, 0.0, sq)
            with ak.at(180, 0, -0.75):
                ak.wall("plaster", -h, h, Y_ST - 0.3, 15.6, CORR * 0.96, 0.0, [(-o[0],) + o[1:] for o in ops], n=6)
            for o, o2 in zip(ops, sq):
                ak.recess("plaster", o, 0.75, CORR * 0.97, CORR, pane=False, n=6); ak.band("stone", o, 0.3, SERENA * 1.25, 0.06, n=6); grated(o2, CORR)
            for i in range(nb + 1):
                u = -h + i * g
                ak.bx("stone", u - 0.6, u + 0.6, Y_ST - 0.3, Y_ST + 5.3, -0.78, 0.06, SERENA * 1.2, "xXzZ")
                ak.bx("stone", u - 0.75, u + 0.75, Y_ST + 5.3, Y_ST + 5.65, -0.9, 0.2, SERENA * 1.28, "xXzZYy")
                ak.bx("plaster", u - 0.45, u + 0.45, Y_ST + 5.65, Y_CE - 0.4, 0, 0.12, LT, "xXZ")
            ak.cornice("stone", -h, h, Y_CF - 0.3, 0.32, 0.18, SERENA * 1.25); ak.cornice("plaster", -h, h, Y_CE - 0.4, 0.4, 0.25, LT)
            ak.balustrade("hierro", -h, h, Y_ST, 1.0, (0.28, 0.28, 0.27), -0.4, 0.9, 0.07)
            ak.rect("plaster", -h, h, Y_ST, 15.6, CORR * 0.93, -2 * hw + 0.7)                          # the back wall inside
            for i in range(nb):                              # the cross vaults
                u0, u1, yy = -h + i * g, -h + (i + 1) * g, Y_ST + 5.65
                Q = [(u0, 0.0 - 0.75), (u1, -0.75), (u1, -2 * hw + 0.7), (u0, -2 * hw + 0.7)]
                for j in range(4):
                    a, b = Q[j], Q[(j + 1) % 4]
                    ak.add("plaster", [(a[0], yy, a[1]), ((a[0] + b[0]) / 2, yy + 1.9, (a[1] + b[1]) / 2), ((u0 + u1) / 2, yy + 2.2, -hw)], CORR * 0.95, (0, -1, 0))
                    ak.add("plaster", [(b[0], yy, b[1]), ((a[0] + b[0]) / 2, yy + 1.9, (a[1] + b[1]) / 2), ((u0 + u1) / 2, yy + 2.2, -hw)], CORR * 0.92, (0, -1, 0))
            ak.up("suelo", [(-h, Y_ST + 0.03, 0), (h, Y_ST + 0.03, 0), (h, Y_ST + 0.03, -2 * hw), (-h, Y_ST + 0.03, -2 * hw)], PAVING)
        with ak.side(tuple(p1 - nr * hw), tuple(p0 - nr * hw)):                                      # the side to the street
            bk = [ak.op(-o[0], 1.6, Y_ST, Y_ST + 3.2, 0.8) for o in ops[::2]]
            ak.wall("plaster", -h, h, Y_ST - 0.3, 15.6, CORR, 0.0, bk); ak.wall("plaster", -h, h, 15.6, Y_CE, CORR, 0.0, [(-o[0],) + o[1:] for o in sq])
            for o in bk:
                ak.recess("plaster", o, 0.3, CORR, WOOD, pmat="madera"); ak.band("stone", o, 0.25, SERENA * 1.2, 0.07)
            for o in sq:
                grated((-o[0],) + o[1:], CORR)
            ak.cornice("plaster", -h, h, Y_CE - 0.4, 0.4, 0.25, LT)
        A, B_ = np.array(LUNG[k]), p1
        roof_and_eaves(tuple(A + nr * hw), tuple(B_ + nr * hw), tuple(A - nr * hw), tuple(B_ - nr * hw), Y_CE, Y_CR - 0.1, (0.3, 0.3 if k else 0.0))
    with ak.side(tuple(p1 + nr * hw), tuple(p1 - nr * hw)):                                          # the end, towards the Uffizi
        ak.rect("plaster", -hw, hw, Y_ST - 0.3, Y_CE, CORR)
        ak.add("plaster", [(-hw, Y_CE, 0), (hw, Y_CE, 0), (0, Y_CR - 0.1, 0)], CORR, (0, 0, 1))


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
    for m in bridge():
        ak.mesh("sillares", m)
    shops()
    corridor()
    mannelli()
    lungarno_corridor()
    for m in embankments():
        ak.mesh("sillares", m)
    ak.save("Q208633", FOOTPRINT, vary=0.10, freq=0.10)


if __name__ == "__main__":
    main()
