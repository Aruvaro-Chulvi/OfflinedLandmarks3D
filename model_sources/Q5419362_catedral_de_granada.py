"""
Catedral de Granada (Q5419362), Santa Iglesia Catedral Metropolitana de la Encarnación, Granada (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: begun in 1523 to a late-Gothic plan by Enrique Egas (died 1534), redesigned in the Renaissance manner
by Diego de Siloé (died 1563) from 1528 — the round Capilla Mayor (rotunda) opening onto a five-aisled body — and
carried on by Juan de Maeda, Ambrosio de Vico and others; the west front by Alonso Cano (died 1667), designed in
1667 and finished by others in 1692. Public domain.

What is modelled:
- The five-aisled body: the high central nave, the two pairs of aisles with the hipped roofs over every bay, the
  chapels along the outer walls, the transverse nave in front of the head, the parapets with their finials.
- The head: the round Capilla Mayor with its drum (two tiers of round-arched windows between buttresses), the dome
  roof of glazed tiles with its ribs and the lantern; the ambulatory (girola) and the ring of chapels round it with
  the tall buttresses between them.
- Alonso Cano's west front: a triumphal arch of three huge recessed arches (the central one higher), the great
  piers with their finials, the doors, the oculi and medallions, the entablature between the two storeys, the
  platform with its steps and railings; the little Torre de San Miguel at its south-east end.
- The tower (Torremocha, the only one built of the two planned, 57 m) on the north-west corner of the front: three
  storeys (Doric, Ionic, Corinthian) with the bell openings, the balustrade and the corner finials.
- The side portals on Calle Cárcel Baja: the Puerta del Perdón and the Puerta de San Jerónimo (simplified).
- Not included: the Capilla Real (its own model, Q429192), the Sagrario church and the Lonja (separate buildings in
  OpenStreetMap, left to the map), the interior, sculpture detail.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 124069145 (outline, 8366 m²) and way 438126631 (the tower, 57 m) with the building:parts
  of the cathedral (ways 438126632 and 1525113054–1525113090, heights 16.5 / 26.5 / 34.5 / 40 / 45 m)
  (© OpenStreetMap contributors, ODbL), in model x/z for heading 227.2° (the long sides are at 47.2°). The wall
  shared with the Capilla Real and the Sagrario is made of the same OSM nodes in both models.
- es.wikipedia: 115.4 × 65 m, central nave 34.5 m, aisles 26.5 m, the rotunda 22 m across and 45 m high, the
  tower 57 m (81 m planned).
- Heights measured on Wikimedia Commons photographs scaled by the OSM widths (±10 %): the west front 59 m wide,
  lower entablature at 25 m, side arches to 40 m, central arch to 47 m, attic 50 m, cross 55 m; drum cornice
  41.5 m, dome 48.5 m, lantern to 55 m.
- Ground: IGN MDT05: y = 0 is the Plaza de las Pasiegas in front of the west front (682.0 m); the floor and the
  platform of the front are 1.5 m higher; the ground rises to 684 m along the sides and 687 m behind the head.

Axes (docs/MODEL_SPEC.md): +Y up, the west front faces +Z (heading 227.2°, south-west), +X points to 137.2°
(south-east, towards the Capilla Real). Origin at the centroid of the OSM outline, in the central nave.

    python model_sources/Q5419362_catedral_de_granada.py   -> models/Q5419362/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, extrude, cap, triangulate, ring_area, write_glb  # noqa: E402

rng = np.random.default_rng(1523)

STONE = (0.84, 0.77, 0.62)       # the golden calcarenite of Santa Pudia
STONE_L = (0.90, 0.85, 0.73)     # cornices, finials, the front
STONE_D = (0.70, 0.63, 0.50)
TOWER = (0.81, 0.73, 0.59)
TILE = (0.60, 0.47, 0.38)
TILE_D = (0.53, 0.42, 0.35)
DOME = (0.47, 0.55, 0.50)        # the glazed tiles of the dome roof
LEAD = (0.47, 0.48, 0.49)
DARK = (0.11, 0.10, 0.10)
GLASS = (0.17, 0.18, 0.20)
WOOD = (0.32, 0.20, 0.12)
IRON = (0.10, 0.10, 0.11)
PAVE = (0.66, 0.64, 0.60)
FOUND = -3.0
FL = 1.5                         # floor and platform level above the plaza

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 227.2°) ──────
OUTLINE = [(33.72, -46.23), (35.3, -38.68), (33.87, -36.54), (34.05, -29.27), (32.24, -29.32), (32.1, -28.44),
           (31.4, -28.22), (31.53, -17.31), (35.38, -17.35), (35.5, 10.5), (35.54, 18.75), (35.9, 41.21),
           (35.94, 53.85), (35.97, 55.91), (35.97, 58.64), (33.98, 60.51), (31.5, 60.48), (20.39, 60.39),
           (14.66, 60.35), (9.86, 60.37), (6.49, 60.24), (1.56, 60.18), (-3.46, 60.12), (-7.25, 60.08),
           (-16.77, 59.78), (-18.58, 59.72), (-28.53, 59.72), (-28.53, 58.77), (-27.55, 58.78), (-27.55, 56.27),
           (-28.58, 56.28), (-28.57, 52.97), (-28.4, 47.15), (-27.3, 47.16), (-27.26, 44.52), (-28.35, 44.5),
           (-28.33, 43.35), (-29.28, 43.34), (-29.26, 42.32), (-32.43, 42.27), (-32.44, 43.28), (-36.78, 43.23),
           (-36.59, -1.16), (-38.41, -1.4), (-38.41, -3.03), (-36.72, -3.04), (-36.69, -10.91), (-36.68, -14.83),
           (-38.54, -14.83), (-38.54, -17.12), (-36.77, -17.12), (-37.13, -18.56), (-37.38, -20.55), (-37.5, -23.54),
           (-37.46, -25.03), (-37.28, -27.02), (-36.81, -30.0), (-36.23, -32.94), (-35.76, -34.88), (-34.65, -38.73),
           (-32.93, -43.45), (-31.69, -46.19), (-30.2, -48.78), (-29.06, -50.43), (-28.14, -51.62), (-25.85, -54.28),
           (-23.36, -56.74), (-21.05, -58.66), (-18.56, -60.35), (-15.49, -62.05), (-12.75, -63.26), (-9.91, -64.27),
           (-7.98, -64.79), (-6.52, -65.1), (-4.54, -65.42), (-3.04, -65.58), (0.46, -65.78), (3.97, -65.69),
           (5.45, -65.55), (7.43, -65.28), (10.39, -64.65), (13.24, -63.76), (15.1, -63.01), (16.92, -62.16),
           (19.99, -60.5), (22.54, -58.87), (24.91, -57.05), (27.46, -54.63), (28.8, -53.15), (30.08, -51.63),
           (30.96, -50.42), (31.86, -49.22)]
TOWER_RING = [(-44.38, 43.12), (-43.28, 43.13), (-43.27, 42.19), (-40.21, 42.22), (-40.23, 43.18), (-36.78, 43.23),
              (-32.44, 43.28), (-32.43, 42.27), (-29.26, 42.32), (-29.28, 43.34), (-28.33, 43.35), (-28.35, 44.5),
              (-27.26, 44.52), (-27.3, 47.16), (-28.4, 47.15), (-28.57, 52.97), (-28.58, 56.28), (-27.55, 56.27),
              (-27.55, 58.78), (-28.53, 58.77), (-28.53, 59.72), (-29.59, 59.74), (-29.61, 60.62), (-32.59, 60.59),
              (-32.57, 59.69), (-40.51, 59.58), (-40.53, 60.52), (-43.45, 60.48), (-43.43, 59.53), (-44.62, 59.51),
              (-44.61, 58.41), (-45.82, 58.4), (-45.77, 55.77), (-44.6, 55.79), (-44.45, 47.09), (-45.54, 47.08),
              (-45.49, 44.13), (-44.39, 44.13)]
# the neighbours whose walls touch ours (Capilla Real relation 20774141, Lonja, Sagrario): no cornices into them
NEIGHBOURS = [
    [(54.58, 10.33), (35.5, 10.5), (35.38, -17.35), (31.53, -17.31), (31.4, -28.22), (32.1, -28.44), (32.24, -29.32),
     (34.05, -29.27), (33.87, -36.54), (35.3, -38.68), (38.39, -39.35), (69.75, -39.89), (69.65, -16.12),
     (57.39, -15.86), (57.66, 0.73), (54.41, 0.82)],
    [(54.52, 4.01), (71.69, 3.71), (72.02, 18.38), (35.54, 18.75), (35.5, 10.5), (54.58, 10.33)],
    [(72.02, 18.38), (72.78, 52.51), (70.89, 54.57), (35.94, 53.85), (35.9, 41.21), (35.54, 18.75)],
]

AX = 1.0                          # x of the nave axis
XN = (-8.0, 10.0)                 # central nave
XA = (-19.0, 21.0)                # inner aisles' outer walls (inner aisles −19..−8 and 10..21)
XB = (-29.0, 31.0)                # outer aisles' outer walls
XC = (-36.7, 35.4)                # outer walls of the chapels
ZT = (-20.0, -4.0)                # the transverse nave in front of the head
XT = 31.25                        # its south-east end (the Capilla Real begins at 31.4)
ZF = 53.0                         # back of the west front
BAYS = [ZT[1] + k * (ZF - ZT[1]) / 5 for k in range(6)]
C = (-1.5, -30.0)                 # centre of the rotunda
R_DRUM, R_AMB, R_CH = 14.0, 27.0, 36.5
Y_CH, Y_AI, Y_NA, Y_DRUM = 16.5 + FL, 26.5 + FL, 34.5 + FL, 40.0 + FL
A0, A1 = 2.86, 6.56               # the angles (around C, from +x towards +z) of the ring of the head


# ── Helpers ──────────────────────────────────────────────────────────────────
def tone(c, k=1.0, s=0.015):
    return tuple(np.clip(np.asarray(c) * k * (1 + rng.normal(0, s)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=8, rings=5):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ccw(ring):
    return list(ring) if ring_area(ring) > 0 else list(ring)[::-1]


def clip(P, axis, a, keep_low):
    """Sutherland–Hodgman: the part of a polygon with p[axis] <= a (keep_low) or >= a."""
    def ins(p):
        return p[axis] <= a if keep_low else p[axis] >= a
    out = []
    n = len(P)
    for i in range(n):
        p, q = P[i], P[(i + 1) % n]
        ip, iq = ins(p), ins(q)
        if ip:
            out.append(p)
        if ip != iq:
            t = (a - p[axis]) / (q[axis] - p[axis])
            out.append(tuple(p[k] + t * (q[k] - p[k]) for k in range(2)))
    clean = []
    for p in out:
        if not clean or math.dist(clean[-1], p) > 0.05:
            clean.append(p)
    return clean


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def shrink(p, q, d):
    """The segment p→q shortened by d at both ends (cornices stop short of the neighbours' walls)."""
    L = math.dist(p, q)
    k = min(d / L, 0.45) if L else 0.0
    return ((p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k), (q[0] + (p[0] - q[0]) * k, q[1] + (p[1] - q[1]) * k))


def inside(pt, P):
    x, z = pt
    c = False
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
            c = not c
    return c


def obox(p, q, y0, y1, w, c, shift=0.0):
    """A box along p→q (plan), w thick, from y0 to y1, moved by shift along the outward normal of a ccw ring."""
    (x0, z0), (x1, z1) = p, q
    L = math.hypot(x1 - x0, z1 - z0)
    a = math.atan2(-(z1 - z0), x1 - x0)
    nx, nz = (z1 - z0) / L, -(x1 - x0) / L
    return box(L, y1 - y0, w, c).R(0, a, 0).T((x0 + x1) / 2 + nx * shift, y0, (z0 + z1) / 2 + nz * shift)


def edges(ring, min_len=0.0):
    R = ccw(ring)
    out = []
    for i in range(len(R)):
        p, q = R[i], R[(i + 1) % len(R)]
        L = math.dist(p, q)
        if L < max(min_len, 1e-6):
            continue
        n = ((q[1] - p[1]) / L, -(q[0] - p[0]) / L)
        probes = [((p[0] + q[0]) / 2 + n[0] * 0.6, (p[1] + q[1]) / 2 + n[1] * 0.6)]
        for a, b in ((p, q), (q, p)):                   # the ends too: a cornice must not run into a neighbour
            k = 0.2 / L
            probes.append((a[0] + (b[0] - a[0]) * k + n[0] * 0.8, a[1] + (b[1] - a[1]) * k + n[1] * 0.8))
        out.append((p, q, n, not any(inside(m, N) for m in probes for N in NEIGHBOURS)))
    return out


def fr(p, n):
    nn = np.array([n[0], 0.0, n[1]], float)
    nn /= np.linalg.norm(nn)
    return np.array([p[0], 0.0, p[1]], float), np.array([nn[2], 0.0, -nn[0]]), nn


def poly_on(F, pts, eps, c):
    o, t, n = F
    pts2, tris = triangulate(pts)
    oo = o + n * eps
    V = np.array([oo + u * t + np.array([0, v, 0]) for u, v in pts2])
    m = Mesh(V, tris, c)
    if len(tris):
        a, b, cc = V[tris[0, 0]], V[tris[0, 1]], V[tris[0, 2]]
        if np.dot(np.cross(b - a, cc - a), n) < 0:
            m.f = m.f[:, ::-1]
    return m


def rect_on(F, s, y0, w, h, eps, c):
    return poly_on(F, [(s - w / 2, y0), (s + w / 2, y0), (s + w / 2, y0 + h), (s - w / 2, y0 + h)], eps, c)


def round_on(F, s, y0, w, h, eps, c, seg=8):
    ys = y0 + h - w / 2
    arc = [(s + w / 2 * math.cos(a), ys + w / 2 * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    return poly_on(F, [(s - w / 2, y0), (s + w / 2, y0)] + arc, eps, c)


def disc_on(F, s, y, r, eps, c, seg=12):
    return poly_on(F, [(s + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, seg, endpoint=False)], eps, c)


def hip(x0, x1, z0, z1, y0, y1, c):
    """Hipped roof over a rectangle (a pyramid when it is square)."""
    dx, dz = x1 - x0, z1 - z0
    if dx >= dz:
        h = dz / 2
        a, b = (x0 + h, y1, (z0 + z1) / 2), (x1 - h, y1, (z0 + z1) / 2)
        V = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), a, b]
        f = [(0, 4, 5), (0, 5, 1), (1, 5, 2), (2, 5, 4), (2, 4, 3), (3, 4, 0)]
    else:
        h = dx / 2
        a, b = ((x0 + x1) / 2, y1, z0 + h), ((x0 + x1) / 2, y1, z1 - h)
        V = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), a, b]
        f = [(0, 4, 1), (1, 4, 5), (1, 5, 2), (2, 5, 3), (3, 5, 4), (3, 4, 0)]
    m = Mesh(V, f, c)
    tri = m.v[m.f]
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    m.f[nn[:, 1] < 0] = m.f[nn[:, 1] < 0][:, ::-1]
    return m


def place(ms, x, z, ry, y=0.0):
    """Turn pieces built facing +Z at the origin to face another way (ry) and move them to (x, y, z)."""
    return [m.R(0, ry, 0).T(x, y, z) for m in ms]


def arch_block(x0, x1, ys, ytop, z0, z1, c, seg=16):
    """The wall over a round arch: both faces (rectangle minus the half circle) and the soffit."""
    r, xc = (x1 - x0) / 2, (x0 + x1) / 2
    arc = [(xc + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, 0, seg + 1)]
    out = []
    for z, flip in ((z0, True), (z1, False)):
        V = [(x, y, z) for x, y in arc] + [(x0, ytop, z), (x1, ytop, z)]
        TL, TR, h = seg + 1, seg + 2, seg // 2
        F = np.array([(TL, i, i + 1) for i in range(h)] + [(TL, h, TR)] + [(TR, i, i + 1) for i in range(h, seg)])
        out.append(Mesh(V, F if not flip else F[:, ::-1], c))
    V, F = [], []
    for x, y in arc:
        V += [(x, y, z0), (x, y, z1)]
    for i in range(seg):
        a = 2 * i
        F += [(a, a + 3, a + 1), (a, a + 2, a + 3)]
    out.append(Mesh(V, F, c))
    return merge(out)


def finial(x, z, y0, h, c=STONE_L, r=0.5):
    """A Renaissance finial: a pedestal, a vase or flame-like obelisk and a ball."""
    return merge([B(x - r, x + r, y0, y0 + h * 0.22, z - r, z + r, c),
                  cyl(r * 0.7, 0.08, h * 0.68, c, seg=4).R(0, math.pi / 4, 0).T(x, y0 + h * 0.22, z),
                  sphere(r * 0.32, c, 6, 4).T(x, y0 + h * 0.95, z)])


def vase(x, z, y0, s, c=STONE_L):
    prof = [(0.0, 0), (0.32, 0), (0.32, 0.15), (0.18, 0.25), (0.42, 0.6), (0.36, 0.95), (0.16, 1.1), (0.22, 1.2),
            (0.08, 1.45), (0.0, 1.6)]
    return lathe([(r * s, h * s) for r, h in prof], c, 8).T(x, y0, z)


def sector(r0, r1, a0, a1, n):
    """Plan of a ring sector around C (the head)."""
    A = np.linspace(a0, a1, n + 1)
    outer = [(C[0] + r1 * math.cos(a), C[1] + r1 * math.sin(a)) for a in A]
    inner = [(C[0] + r0 * math.cos(a), C[1] + r0 * math.sin(a)) for a in A[::-1]]
    return outer + inner


def reach(a, rmax):
    """How far from C the outline lets us go at the angle a (so nothing passes into the Capilla Real)."""
    d = np.array([math.cos(a), math.sin(a)])
    best = rmax
    R = OUTLINE
    for i in range(len(R)):
        p, q = np.array(R[i - 1], float), np.array(R[i], float)
        e = q - p
        den = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(den) < 1e-9:
            continue
        w = p - np.array(C)
        t = (w[0] * (-e[1]) - w[1] * (-e[0])) / den
        u = (d[0] * w[1] - d[1] * w[0]) / den
        if t > 0 and 0 <= u <= 1:
            best = min(best, t - 0.15)
    return best


def cone_strip(r0, y0, r1, y1, a0, a1, n, c):
    """A sloping roof band between two radii round C (a lean-to round the head), kept inside the outline."""
    A = np.linspace(a0, a1, n + 1)
    V, f = [], []
    for a in A:
        ra, rb = min(r0, reach(a, r0)), min(r1, reach(a, r1))
        V += [(C[0] + ra * math.cos(a), y0, C[1] + ra * math.sin(a)), (C[0] + rb * math.cos(a), y1, C[1] + rb * math.sin(a))]
    for i in range(n):
        k = 2 * i
        f += [(k, k + 1, k + 3), (k, k + 3, k + 2)]
    m = Mesh(V, f, c)
    tri = m.v[m.f]
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    m.f[nn[:, 1] < 0] = m.f[nn[:, 1] < 0][:, ::-1]
    return m


# ── The body ─────────────────────────────────────────────────────────────────
def body():
    S, D = [], []
    # the chapels: the whole outline up to the chapels' height (its walls are the real outline)
    S.append(extrude(clip(OUTLINE, 1, ZF, True), FOUND, Y_CH, tone(STONE), top_c=TILE_D))
    # aisles (outer and inner), the central nave, the transverse nave
    S.append(extrude(rect(XB[0], XB[1], ZT[1], ZF), Y_CH - 1, Y_AI, tone(STONE), top_c=TILE_D))
    S.append(extrude(rect(XN[0], XN[1], ZT[1], ZF), Y_AI - 1, Y_NA, tone(STONE, 1.01), top_c=TILE_D))
    S.append(extrude(rect(XC[0], XT, ZT[0], ZT[1]), Y_CH - 1, Y_NA, tone(STONE, 1.01), top_c=TILE_D))
    # roofs: a hipped roof over every bay of the aisles, the gabled nave, the transverse nave hipped at its ends
    for k in range(5):
        z0, z1 = BAYS[k], BAYS[k + 1]
        for x0, x1 in ((XB[0], XA[0]), (XA[0], XN[0]), (XN[1], XA[1]), (XA[1], XB[1])):
            S.append(hip(x0 + 0.3, x1 - 0.3, z0 + 0.3, z1 - 0.3, Y_AI, Y_AI + 3.2, tone(TILE, 1.0, 0.04)))
    S.append(hip(XN[0] - 0.2, XN[1] + 0.2, ZT[0] + 8.0, ZF, Y_NA, Y_NA + 5.0, tone(TILE)))
    S.append(hip(XC[0] - 0.1, XT, ZT[0] - 0.1, ZT[1] + 0.1, Y_NA, Y_NA + 5.0, tone(TILE, 0.97)))
    # the chapels' roofs: lean-tos against the aisle walls
    for x0, x1 in ((XC[0], XB[0]), (XB[1], XC[1])):
        lo, hi = (x0, x1) if x0 < 0 else (x1, x0)
        V = [(lo, Y_CH, ZT[1]), (lo, Y_CH, 43.0), (hi, Y_CH + 2.4, 43.0), (hi, Y_CH + 2.4, ZT[1])]
        m = Mesh(V, [(0, 1, 2), (0, 2, 3)], tone(TILE_D))
        if np.cross(np.subtract(V[1], V[0]), np.subtract(V[2], V[0]))[1] < 0:
            m.f = m.f[:, ::-1]
        S.append(m)
    # cornices and parapets
    for p, q, n, ext in edges(clip(OUTLINE, 1, ZF, True), 1.0):
        if ext and max(p[1], q[1]) < ZF - 0.5:
            D.append(obox(*shrink(p, q, 0.3), Y_CH - 0.8, Y_CH - 0.1, 0.6, tone(STONE_L), 0.3))
            D.append(obox(*shrink(p, q, 0.3), FOUND, 1.2 + FL, 0.4, tone(STONE_D), 0.2))
        D.append(obox(p, q, Y_CH, Y_CH + 1.0, 0.35, tone(STONE_L), -0.2))
    for ring, y in ((rect(XB[0], XB[1], ZT[1], ZF), Y_AI), (rect(XN[0], XN[1], ZT[1], ZF), Y_NA),
                    (rect(XC[0], XT, ZT[0], ZT[1]), Y_NA)):
        for p, q, n, ext in edges(ring, 1.0):
            if ext:
                D.append(obox(*shrink(p, q, 0.3), y - 0.9, y - 0.2, 0.7, tone(STONE_L), 0.3))
            D.append(obox(p, q, y, y + 1.1, 0.4, tone(STONE_L), -0.2))
    # finials on the parapets at every bay
    for z in BAYS[:-1] + [ZF - 0.3]:
        for x in (XB[0], XA[0], XN[0], XN[1], XA[1], XB[1]):
            y = Y_NA if x in XN else Y_AI
            if x in XA:
                continue
            D.append(finial(x, z, y + 1.1, 2.6))
        for x in (XC[0] + 0.2,):
            D.append(finial(x, z, Y_CH + 1.0, 2.0, r=0.4))
    for x in np.linspace(XC[0] + 1, XT - 0.8, 8):
        for z in ZT:
            D.append(finial(x, z, Y_NA + 1.1, 2.6))
    # windows: chapels (north-west side), the aisles' clerestory and the nave's oculi
    Fw = fr((XC[0], 0.0), (-1, 0))          # u runs along +z
    Fb = [fr((XB[0], 0.0), (-1, 0)), fr((XB[1], 0.0), (1, 0))]
    Fn = [fr((XN[0], 0.0), (-1, 0)), fr((XN[1], 0.0), (1, 0))]
    for k in range(5):
        zc = (BAYS[k] + BAYS[k + 1]) / 2
        if zc < 43:
            D.append(round_on(Fw, zc, 8.5, 2.8, 6.5, 0.06, tone(STONE_L, 0.97)))
            D.append(round_on(Fw, zc, 8.8, 2.1, 5.9, 0.1, GLASS))
            if BAYS[k + 1] < 43:                                       # buttress-pilasters of the chapels
                D.append(B(XC[0] - 1.0, XC[0] + 0.1, FOUND, Y_CH - 0.8, BAYS[k + 1] - 0.9, BAYS[k + 1] + 0.9, tone(STONE)))
            for d in (-1, 1):                                          # pilasters of the aisles and the nave
                D.append(B(XB[0] - 0.45, XB[0] + 0.1, Y_CH, Y_AI - 0.9, BAYS[k + 1 if d > 0 else k] - 0.7,
                           BAYS[k + 1 if d > 0 else k] + 0.7, tone(STONE, 1.03)))
                D.append(B(XB[1] - 0.1, XB[1] + 0.45, Y_CH, Y_AI - 0.9, BAYS[k + 1 if d > 0 else k] - 0.7,
                           BAYS[k + 1 if d > 0 else k] + 0.7, tone(STONE, 1.03)))
                for x in XN:
                    D.append(B(x - 0.4, x + 0.4, Y_AI + 0.6, Y_NA - 0.9, BAYS[k + 1 if d > 0 else k] - 0.6,
                               BAYS[k + 1 if d > 0 else k] + 0.6, tone(STONE, 1.03)))
        for F in Fb:
            u = zc if F[2][0] < 0 else -zc
            D.append(round_on(F, u, Y_CH + 1.6, 3.2, 6.6, 0.06, tone(STONE_L, 0.97)))
            D.append(round_on(F, u, Y_CH + 1.9, 2.5, 6.0, 0.1, GLASS))
        for F in Fn:
            u = zc if F[2][0] < 0 else -zc
            D.append(disc_on(F, u, Y_AI + 3.8, 1.9, 0.06, tone(STONE_L, 0.97)))
            D.append(disc_on(F, u, Y_AI + 3.8, 1.4, 0.1, GLASS))
    for x0, x1 in ((XC[0], XN[0]), (XN[1], XT)):                 # the transverse nave, on its back above the girola
        for xc in np.linspace(x0 + 5, x1 - 5, 2):
            F = fr((0.0, ZT[0]), (0, -1))
            D.append(round_on(F, -xc, Y_AI + 1.8, 3.0, 5.6, 0.06, GLASS))
    return S, [d for d in D if d is not None]


# ── The head: rotunda, ambulatory, chapels ───────────────────────────────────
def head():
    S, D = [], []
    n = 30
    # the ambulatory (girola) between the drum and the ring of chapels, and its lean-to roof
    S.append(extrude(sector(R_DRUM - 0.2, R_AMB, A0 + 0.12, A1 - 0.12, n), Y_CH - 1, Y_AI, tone(STONE)))
    S.append(cone_strip(R_AMB + 0.3, Y_AI, R_DRUM, Y_AI + 3.0, A0 + 0.12, A1 - 0.12, n, tone(TILE)))
    S.append(cone_strip(R_CH - 0.6, Y_CH + 0.2, R_AMB, Y_CH + 3.0, A0, A1, n, tone(TILE_D)))
    for a in np.linspace(A0 + 0.12, A1 - 0.12, n + 1)[::3]:          # cornice ring of the ambulatory, finials
        x, z = C[0] + (R_AMB + 0.2) * math.cos(a), C[1] + (R_AMB + 0.2) * math.sin(a)
        D.append(finial(x, z, Y_AI + 0.2, 2.2, r=0.4))
    D.append(extrude(sector(R_AMB - 0.1, R_AMB + 0.6, A0 + 0.12, A1 - 0.12, n), Y_AI - 0.8, Y_AI, tone(STONE_L)))
    # pilasters between the chapels on the outer ring and between the ambulatory windows
    for a in np.linspace(A0 + 0.14, A1 - 0.14, 10):
        for r, y0, y1 in ((R_CH, FOUND, Y_CH - 0.8), (R_AMB, Y_CH + 0.4, Y_AI - 0.8)):
            rr = min(r, reach(a, r))
            if rr < r - 0.5:
                continue
            m = B(rr - 0.2, rr + 0.45, y0, y1, -0.75, 0.75, tone(STONE, 1.03))
            m.R(0, -a, 0).T(C[0], 0, C[1])
            D.append(m)
    # the windows of the ambulatory over the chapels, and of the chapels
    for a in np.linspace(A0 + 0.3, A1 - 0.3, 9):
        for r, y0, w, h in ((R_AMB + 0.05, Y_CH + 3.4, 2.6, 5.0), (R_CH + 0.05, 7.0, 2.4, 6.0)):
            p = (C[0] + r * math.cos(a), C[1] + r * math.sin(a))
            if r > 30 and not inside((p[0] + 0.8 * math.cos(a), p[1] + 0.8 * math.sin(a)), OUTLINE) and p[0] > 31:
                continue
            F = fr(p, (math.cos(a), math.sin(a)))
            D.append(round_on(F, 0.0, y0, w, h, 0.1, GLASS))
    # the tall buttresses between the chapels, rising to the ambulatory
    for a in np.linspace(A0 + 0.15, A1 - 0.15, 10):
        ca, sa = math.cos(a), math.sin(a)
        m = B(R_AMB - 0.5, R_AMB + 3.0, Y_CH - 1, Y_AI + 0.6, -0.8, 0.8, tone(STONE))
        m.R(0, -a, 0).T(C[0], 0, C[1])
        S.append(m)
        D.append(finial(C[0] + (R_AMB + 1.3) * ca, C[1] + (R_AMB + 1.3) * sa, Y_AI + 0.6, 3.0, r=0.6))
    # the drum of the Capilla Mayor, its buttresses and two tiers of windows
    S.append(cyl(R_DRUM, R_DRUM, Y_DRUM - (Y_CH - 1), tone(STONE, 1.01), seg=40).T(C[0], Y_CH - 1, C[1]))
    S.append(cyl(R_DRUM + 0.7, R_DRUM + 0.7, 0.9, tone(STONE_L), seg=40).T(C[0], Y_DRUM - 0.9, C[1]))
    S.append(cyl(R_DRUM + 0.35, R_DRUM + 0.35, 0.5, tone(STONE_L), seg=40).T(C[0], Y_AI + 3.2, C[1]))
    for k in range(10):
        a = 2 * math.pi * (k + 0.5) / 10
        m = B(R_DRUM - 0.5, R_DRUM + 3.2, Y_AI, Y_DRUM, -0.9, 0.9, tone(STONE))
        m.R(0, -a, 0).T(C[0], 0, C[1])
        S.append(m)
        D.append(finial(C[0] + (R_DRUM + 1.5) * math.cos(a), C[1] + (R_DRUM + 1.5) * math.sin(a), Y_DRUM, 3.2, r=0.7))
        b = 2 * math.pi * k / 10
        p = (C[0] + R_DRUM * math.cos(b), C[1] + R_DRUM * math.sin(b))
        F = fr(p, (math.cos(b), math.sin(b)))
        D.append(round_on(F, 0.0, Y_AI + 4.0, 3.0, 4.4, 0.08, GLASS))
        D.append(round_on(F, 0.0, Y_AI + 9.4, 3.4, 4.8, 0.08, GLASS))
        D.append(round_on(F, 0.0, Y_AI + 9.0, 4.2, 5.6, 0.04, tone(STONE_L, 0.97)))
    # the dome roof of glazed tiles, its ribs, the lantern
    prof = [((R_DRUM + 0.3) * math.cos(t) ** 0.9, Y_DRUM + 5.6 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 8)]
    prof[-1] = (4.2, prof[-1][1] - 0.1)
    S.append(lathe(prof + [(0.0, prof[-1][1])], tone(DOME), 40).T(C[0], 0, C[1]))
    for k in range(10):
        a = 2 * math.pi * (k + 0.5) / 10
        pts = []
        for r, y in prof[:-1]:
            pts.append((r * math.cos(a), y, r * math.sin(a)))
        for i in range(len(pts) - 1):
            p0, p1 = np.array(pts[i]), np.array(pts[i + 1])
            d = p1 - p0
            L = float(np.linalg.norm(d))
            mm = B(-0.25, 0.25, 0.0, L, -0.25, 0.25, tone(STONE_L))
            ang = math.atan2(d[0] * math.cos(a) + d[2] * math.sin(a), d[1])
            mm.R(0, 0, -ang).R(0, -a, 0).T(C[0] + p0[0], p0[1] + 0.15, C[1] + p0[2])
            D.append(mm)
    yl = Y_DRUM + 5.5
    S.append(cyl(4.3, 4.3, 2.6, tone(STONE_L), seg=16).T(C[0], yl, C[1]))
    for k in range(8):
        b = 2 * math.pi * k / 8
        F = fr((C[0] + 4.3 * math.cos(b), C[1] + 4.3 * math.sin(b)), (math.cos(b), math.sin(b)))
        D.append(round_on(F, 0.0, yl + 0.4, 1.0, 1.8, 0.05, GLASS, 6))
    S.append(lathe([(4.6, 0), (4.6, 0.3), (4.0, 0.9), (3.0, 1.9), (1.6, 2.6), (0.0, 2.9)], tone(DOME, 1.05), 16).T(C[0], yl + 2.6, C[1]))
    D.append(vase(C[0], C[1], yl + 5.4, 1.2))
    D.append(B(C[0] - 0.08, C[0] + 0.08, yl + 7.2, yl + 9.0, C[1] - 0.08, C[1] + 0.08, IRON))
    D.append(B(C[0] - 0.55, C[0] + 0.55, yl + 8.2, yl + 8.35, C[1] - 0.08, C[1] + 0.08, IRON))
    return S, D


# ── The west front (Alonso Cano, 1667) ───────────────────────────────────────
PIERS = [(-28.5, -22.7), (-12.4, -6.2), (8.2, 14.4), (24.7, 30.5)]
BAYS_F = [(-22.7, -12.4, 40.0), (-6.2, 8.2, 47.0), (14.4, 24.7, 40.0)]     # x0, x1, crown of the arch
ZB, ZP = 56.4, 60.3                                                         # back wall of the bays, face of the piers


def front():
    S, D = [], []
    # the piers, full height, with their pilasters, entablature blocks and finials
    for i, (x0, x1) in enumerate(PIERS):
        top = 41.0 if i in (0, 3) else 48.0
        S.append(B(x0, x1, FOUND, top, ZF, ZP, tone(STONE_L)))
        S.append(B(x0 - 0.3, x1 + 0.3, FOUND, FL + 1.8, ZF, ZP + 0.4, tone(STONE_D)))     # pedestal
        for xa in (x0 + 0.9, x1 - 0.9):                                                   # pilasters
            S.append(B(xa - 0.7, xa + 0.7, FL + 1.8, 23.0, ZP, ZP + 0.35, tone(STONE_L, 1.03)))
            S.append(B(xa - 0.6, xa + 0.6, 25.6, top - 2.2, ZP, ZP + 0.3, tone(STONE_L, 1.03)))
        S.append(B(x0 - 0.4, x1 + 0.4, 23.0, 25.6, ZF, ZP + 0.8, tone(STONE_L, 1.05)))     # entablature block
        S.append(B(x0 - 0.4, x1 + 0.4, top - 1.6, top, ZF, ZP + 0.7, tone(STONE_L, 1.05)))  # cornice
        xm = (x0 + x1) / 2
        F = fr((0.0, ZP), (0, 1))
        D.append(disc_on(F, xm, 27.5, 1.3, 0.4, tone(STONE_L, 0.9), 10))                  # medallions
        D.append(rect_on(F, xm, 8.0, 2.6, 9.0, 0.38, tone(STONE_L, 0.94)))                 # relief panels
        D.append(finial(xm - 1.6, ZP - 1.2, top, 4.2 if top > 45 else 3.6, r=0.7))
        D.append(finial(xm + 1.6, ZP - 1.2, top, 4.2 if top > 45 else 3.6, r=0.7))
    # the three recessed bays: back wall, the great arch over each, the entablature, doors, oculi
    for x0, x1, crown in BAYS_F:
        r = (x1 - x0) / 2
        xm = (x0 + x1) / 2
        top = crown + (1.0 if crown < 45 else 3.0)
        S.append(B(x0, x1, FOUND, top, ZF, ZB, tone(STONE_L, 0.84)))                     # back wall (in shade)
        S.append(arch_block(x0, x1, crown - r, top, ZB, ZP, tone(STONE_L, 0.95)))          # the arch and its vault
        S.append(B(x0, x1, top - 1.2, top, ZB, ZP + 0.6, tone(STONE_L, 1.05)))            # cornice over the arch
        S.append(B(x0, x1, 23.0, 25.6, ZB, ZB + 1.1, tone(STONE_L, 1.04)))                # the entablature across the bay
        F = fr((0.0, ZB), (0, 1))
        dw, dh = (5.4, 9.3) if crown > 45 else (4.0, 8.0)
        D.append(round_on(F, xm, FL, dw + 1.4, dh + 0.9, 0.05, tone(STONE_L, 1.06), 10))
        D.append(round_on(F, xm, FL, dw, dh, 0.1, WOOD, 10))
        if crown > 45:
            D.append(disc_on(F, xm, 16.6, 2.4, 0.08, tone(STONE_L, 0.92), 16))            # the Annunciation medallion
            D.append(disc_on(F, xm, 31.0, 2.6, 0.08, tone(STONE_L, 1.06), 16))            # the great rose window
            D.append(disc_on(F, xm, 31.0, 2.1, 0.12, GLASS, 16))
            D.append(rect_on(F, xm, 37.0, 4.0, 1.4, 0.08, tone(STONE_L, 0.9)))             # relief over it
        else:
            D.append(disc_on(F, xm, 17.8, 1.3, 0.08, tone(STONE_L, 1.06), 12))
            D.append(disc_on(F, xm, 17.8, 0.95, 0.12, GLASS, 12))
            D.append(disc_on(F, xm, 29.5, 1.5, 0.08, tone(STONE_L, 1.06), 12))
            D.append(disc_on(F, xm, 29.5, 1.1, 0.12, GLASS, 12))
            D.append(rect_on(F, xm, 12.0, 2.6, 3.0, 0.07, tone(STONE_L, 0.9)))
        for dx in (-1, 1):                                                                 # seated figures on the entablature
            D.append(B(xm + dx * (r - 1.2) - 0.5, xm + dx * (r - 1.2) + 0.5, 25.6, 26.4, ZB + 0.2, ZB + 1.0, tone(STONE_L, 1.06)))
            D.append(cyl(0.4, 0.3, 1.2, tone(STONE_L, 1.06), 6).T(xm + dx * (r - 1.2), 26.4, ZB + 0.6))
            D.append(sphere(0.25, tone(STONE_L, 1.06), 6, 4).T(xm + dx * (r - 1.2), 27.85, ZB + 0.6))
        for dx in (-1, 1):                                                                 # statues beside the doors
            D.append(cyl(0.35, 0.28, 2.0, tone(STONE_L, 1.06), 6).T(xm + dx * (dw / 2 + 1.4), FL + 0.8, ZB + 0.5))
            D.append(sphere(0.22, tone(STONE_L, 1.06), 6, 4).T(xm + dx * (dw / 2 + 1.4), FL + 3.0, ZB + 0.5))
    # the attic over the central arch with its cross, and the walls joining the front to the aisles
    S.append(B(-6.6, 8.6, 48.0, 50.3, ZF, ZP - 0.4, tone(STONE_L)))
    S.append(B(-7.0, 9.0, 50.0, 50.6, ZF - 0.2, ZP, tone(STONE_L, 1.05)))
    D.append(B(AX - 0.15, AX + 0.15, 50.6, 55.0, ZP - 1.4, ZP - 1.1, IRON))
    D.append(B(AX - 0.9, AX + 0.9, 53.4, 53.65, ZP - 1.4, ZP - 1.1, IRON))
    D.append(sphere(0.35, IRON, 8, 4).T(AX, 50.9, ZP - 1.25))
    # the platform in front with its steps and railings
    S.append(B(-27.0, 30.0, FOUND, FL, ZP, ZP + 3.2, tone(PAVE)))
    for k in range(6):
        S.append(B(-27.0, 30.0, FOUND, FL - (k + 1) * FL / 6, ZP + 3.2 + k * 0.42, ZP + 3.62 + k * 0.42, tone(PAVE, 0.98)))
    for x0, x1 in ((-26.6, -10.0), (-4.0, 6.0), (12.0, 29.6)):
        n = int((x1 - x0) / 0.25)
        for i in range(n + 1):
            x = x0 + (x1 - x0) * i / n
            D.append(B(x - 0.02, x + 0.02, FL, FL + 1.6, ZP + 3.0, ZP + 3.04, IRON))
        D.append(B(x0, x1, FL + 1.5, FL + 1.6, ZP + 2.97, ZP + 3.07, IRON))
    # the Torre de San Miguel at the south-east end of the front (octagonal upper body, dome, statue)
    tx, tz = 33.2, 57.5
    S.append(B(30.5, 35.9, FOUND, 22.0, ZF, 60.4, tone(STONE)))
    S.append(B(30.3, 35.9, 21.6, 22.4, 53.8, 60.5, tone(STONE_L)))
    S.append(cyl(2.4, 2.4, 8.0, tone(STONE_L), seg=8).R(0, math.pi / 8, 0).T(tx, 22.4, tz))
    S.append(cyl(2.7, 2.7, 0.5, tone(STONE_L, 1.05), seg=8).R(0, math.pi / 8, 0).T(tx, 30.4, tz))
    S.append(lathe([(2.4, 0), (2.2, 1.1), (1.5, 2.2), (0.6, 2.8), (0.0, 2.9)], tone(STONE_L, 0.97), 8).T(tx, 30.9, tz))
    D.append(B(tx - 0.4, tx + 0.4, 33.8, 34.6, tz - 0.4, tz + 0.4, STONE_L))
    D.append(cyl(0.35, 0.25, 1.6, tone(STONE_L, 1.08), 6).T(tx, 34.6, tz))
    D.append(sphere(0.25, tone(STONE_L, 1.08), 6, 4).T(tx, 36.4, tz))
    for k in range(8):
        b = 2 * math.pi * k / 8
        F = fr((tx + 2.2 * math.cos(b), tz + 2.2 * math.sin(b)), (math.cos(b), math.sin(b)))
        D.append(round_on(F, 0.0, 24.5, 0.9, 3.2, 0.06, DARK, 6))
    return S, D


# ── The tower (Torremocha) ───────────────────────────────────────────────────
def tower():
    S, D = [], []
    x0, x1, z0, z1 = -45.0, -28.1, 43.2, 60.1
    xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
    S.append(extrude(TOWER_RING, FOUND, 26.0, tone(TOWER)))                                  # first storey (Doric)
    S.append(B(x0 - 0.5, x1 + 0.5, 24.0, 26.6, z0 - 0.5, z1 + 0.5, tone(STONE_L)))          # its entablature
    S.append(B(x0 + 0.5, x1 - 0.5, 26.6, 41.0, z0 + 0.5, z1 - 0.5, tone(TOWER, 1.02)))      # second (Ionic)
    S.append(B(x0, x1, 40.0, 41.8, z0, z1, tone(STONE_L)))
    S.append(B(x0 + 1.2, x1 - 1.2, 41.8, 55.0, z0 + 1.2, z1 - 1.2, tone(TOWER, 1.03)))      # third (Corinthian)
    S.append(B(x0 + 0.7, x1 - 0.7, 54.2, 55.6, z0 + 0.7, z1 - 0.7, tone(STONE_L)))
    S.append(cap(rect(x0 + 1.3, x1 - 1.3, z0 + 1.3, z1 - 1.3), 55.62, LEAD))
    for y0, y1, inset, n_open, w, h in ((26.6, 41.0, 0.5, 2, 3.0, 8.0), (41.8, 55.0, 1.2, 1, 5.0, 9.6)):
        for nrm in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            if nrm[0] == 0:
                p = (xm, (z1 - inset) if nrm[1] > 0 else (z0 + inset))
                half = (x1 - x0) / 2 - inset
            else:
                p = ((x1 - inset) if nrm[0] > 0 else (x0 + inset), zm)
                half = (z1 - z0) / 2 - inset
            F = fr(p, nrm)
            for s in ([-3.2, 3.2] if n_open == 2 else [0.0]):
                D.append(round_on(F, s, y0 + 2.4, w + 1.0, h + 0.6, 0.05, tone(STONE_L, 1.04), 10))
                D.append(round_on(F, s, y0 + 2.4, w, h, 0.1, DARK, 10))
            if n_open == 1:
                for s in (-5.2, 5.2):
                    D.append(disc_on(F, s, y0 + 9.0, 1.0, 0.08, DARK, 10))
            for s in (-half + 0.5, half - 0.5, -half / 2.6, half / 2.6) if n_open == 2 else (-half + 0.6, half - 0.6, -3.6, 3.6):
                D.append(rect_on(F, s, y0 + 0.6, 0.9, y1 - y0 - 1.8, 0.25, tone(STONE_L, 1.03)))   # pilasters
            if y0 < 30:
                F1 = fr(((x1 if nrm[0] > 0 else x0) if nrm[0] else xm, (z1 if nrm[1] > 0 else z0) if nrm[1] else zm), nrm)
                D.append(round_on(F1, 0.0, 12.0, 1.8, 3.6, 0.1, DARK, 8))                  # small windows of the base
    # balustrade and corner finials on the top
    for (ax, az), (bx, bz) in (((x0 + 1.2, z0 + 1.2), (x1 - 1.2, z0 + 1.2)), ((x1 - 1.2, z0 + 1.2), (x1 - 1.2, z1 - 1.2)),
                               ((x1 - 1.2, z1 - 1.2), (x0 + 1.2, z1 - 1.2)), ((x0 + 1.2, z1 - 1.2), (x0 + 1.2, z0 + 1.2))):
        D.append(obox((ax, az), (bx, bz), 55.6, 56.9, 0.4, tone(STONE_L), -0.2))
    for x, z in ((x0 + 1.4, z0 + 1.4), (x1 - 1.4, z0 + 1.4), (x0 + 1.4, z1 - 1.4), (x1 - 1.4, z1 - 1.4)):
        D.append(vase(x, z, 56.9, 1.3))
    for x, z in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
        D.append(finial(x + (0.6 if x == x0 else -0.6), z + (0.6 if z == z0 else -0.6), 41.8, 3.0, r=0.6))
    return S, D


# ── The side portals on Calle Cárcel Baja ────────────────────────────────────
def side_portal(h, w, statue=True):
    """A two-storey Renaissance portal facing +Z at the origin: pilasters, a round-arched door, an upper niche and a
    pediment."""
    ms = [B(-w / 2, w / 2, FOUND, h, 0.0, 1.0, tone(STONE_L, 1.02))]
    F = fr((0.0, 1.0), (0, 1))
    ms.append(round_on(F, 0.0, 0.0, w * 0.42, h * 0.5, 0.05, tone(STONE_L, 1.08), 10))
    ms.append(round_on(F, 0.0, 0.0, w * 0.32, h * 0.44, 0.1, WOOD, 10))
    for s in (-1, 1):
        ms.append(B(s * w * 0.36 - 0.45, s * w * 0.36 + 0.45, 0.0, h * 0.58, 1.0, 1.5, tone(STONE_L, 1.05)))
        ms.append(B(s * w * 0.3 - 0.35, s * w * 0.3 + 0.35, h * 0.62, h * 0.9, 1.0, 1.35, tone(STONE_L, 1.05)))
    ms.append(B(-w / 2 - 0.3, w / 2 + 0.3, h * 0.58, h * 0.62, 0.0, 1.7, tone(STONE_L, 1.08)))
    ms.append(round_on(F, 0.0, h * 0.64, w * 0.22, h * 0.22, 0.1, tone(STONE_D), 8))
    if statue:
        ms.append(cyl(0.35, 0.28, 1.9, tone(STONE_L, 1.08), 6).T(0, h * 0.64 + 0.2, 1.3))
        ms.append(sphere(0.22, tone(STONE_L, 1.08), 6, 4).T(0, h * 0.64 + 2.3, 1.3))
    V = [(-w / 2 - 0.3, h * 0.9, 1.4), (w / 2 + 0.3, h * 0.9, 1.4), (0.0, h * 0.9 + 1.8, 1.4)]
    ms.append(Mesh(V, [(0, 1, 2)], tone(STONE_L, 1.05)))
    ms.append(B(-w / 2 - 0.3, w / 2 + 0.3, h * 0.88, h * 0.92, 0.0, 1.5, tone(STONE_L, 1.08)))
    return ms


def portals():
    D = []
    D += place(side_portal(Y_CH + 3.0, 9.5), XC[0], 26.0, -math.pi / 2)        # Puerta del Perdón
    D += place(side_portal(Y_CH - 2.0, 7.0), -38.41, -9.0, -math.pi / 2)       # Puerta de San Jerónimo (transept)
    return D


def main():
    out = ROOT / "models" / "Q5419362"
    out.mkdir(parents=True, exist_ok=True)
    S, D = body()
    s2, d2 = head(); S += s2; D += d2
    s3, d3 = front(); S += s3; D += d3
    s4, d4 = tower(); S += s4; D += d4
    D += portals()
    m = merge(S + D)
    tris, size = write_glb(out / "model.glb", [("catedral_de_granada", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
