"""
St Paul's Cathedral, London (Q173882) — the cathedral and its churchyard, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Sir Christopher Wren (1632–1723), 1675–1710 (the west towers finished 1708, the dome 1710).
Public domain.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 369161987 (the whole outline, 156.6 m from the west steps of the portico to the apse,
  86.5 m across the transept porches) and its building:parts. The long sides of the nave, the transepts and the
  crossing all run at 84.0° / 264.0° (the min-rectangle of the outline says 73.2°, but that rectangle is skewed
  by the west towers; every long wall of the parts is at 84.0° ± 0.3°), so the west front faces 264.0°.
  The origin is the centre of the dome (the circle of the 32 mapped peristyle columns), 51.5137868 −0.0983105.
- The body: relation 9235275 (the outline of the two-storey walls, 31 m, with every projection of the paired
  pilasters), drawn symmetric about the axis from its south half (OSM is within ±0.7 m of symmetric).
  Behind its upper storey (a screen wall, as Wren built it to hide the buttresses) the aisle roofs at 22 m
  (ways 664669344…52); the nave and choir under a low lead roof 31–35 m (664642004) ending in the apse, the
  transepts 31–35 m (398708101), their pediments to 35.5 m (664647541/664646817), the semicircular porches of
  six columns (the 12 column parts 664648687… and 1147334230…, 0–15 m, r 6.5 m) with their half-domes to
  ~22 m (399171088/89) and steps (664646814/18).
- The west front: the two towers (ways 1221646873/74, 13.9 m square; parts 664630391/95/88/89/87: 41, 52, 61,
  65, 68 m), the portico of six pairs of Corinthian columns below (0–15 m, at 85.8 m from the dome) and four
  pairs of Composite columns above (0–30 m parts), the pediment to 36 m (664642006), the floor of the portico
  2.5 m (664659207) and the 14 steps down to the churchyard (ways 126465541 and 227235615), the side walls
  (664659180/85).
- The dome: the plain drum 31–41 m, r 20.5 m (61381786); the 32 columns of the peristyle 41–52 m at r 19.7 m
  with the 8 filled bays (the parts 664529613… and 664533509…); the entablature and the Stone Gallery 52–56 m,
  r 20.8 m (398708092); the attic 41–66 m, r 16.7 m (398708095); the lead dome 66–85 m, r 16.0 m (664613340);
  the Golden Gallery 83–86 m (664613341); the lantern 86–95 m (398708100), its little dome to 102 m
  (664613339), the finial (398708094), the golden ball and the cross to 111 m (664613338, 664534351).
  Wikipedia: the cross at 365 ft (111 m), the parapet of the walls about 110 ft (33.5 m), the Stone Gallery
  at 53 m and the Golden Gallery at 85 m.
- Heights of the orders measured on «St Pauls Cathedral from West - Feb 2007.jpg» (frontal, scaled by the
  54.8 m of the west front between the towers): plinth to 2.5 m, the lower order to 14.3 m, its entablature to
  17.2 m, the upper order to 28.6 m, the cornice at 31 m and the balustrade to 33 m; the pediment to 36.5 m.
- The churchyard: OpenStreetMap ways 1367424158 (St Paul's Churchyard), the lawns 1216264601…05, 1216260993,
  172652485, 1216009119/20, the railing 1373331437, Queen Anne's statue (way 629776387, the 1886 copy by
  Richard Belt of Francis Bird's group of 1712), St Paul's Cross (node 1163955070) and the mapped trees
  (London planes and other broadleaved trees; heights not mapped: 12–20 m from the photos).
Colours: Portland stone, lead roofs and dome, the gilded ball, cross and tower finials, the grey paving and the
grass of the churchyard.

Axes (docs/MODEL_SPEC.md): +Y up, the west front faces +Z (264.0°), +X points to 174.0° (south).
y = 0 is the churchyard at the foot of the west steps.

    python model_sources/Q173882_st_pauls_cathedral.py   -> models/Q173882/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, tube, walls, cap, extrude, offset, ring_area, crumple,  # noqa: E402
                     noise3, fbm, write_glb)

rng = np.random.default_rng(1710)

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = (0.84, 0.82, 0.76)          # Portland stone
STONE_L = (0.90, 0.88, 0.83)        # cornices, columns, balustrades
STONE_D = (0.70, 0.68, 0.63)        # plinths, steps
CARVE = (0.93, 0.91, 0.86)          # statues, reliefs
LEAD = (0.53, 0.56, 0.58)
LEAD_D = (0.44, 0.47, 0.50)
DOME = (0.62, 0.64, 0.66)
DARK = (0.11, 0.11, 0.13)
GILT = (0.80, 0.63, 0.24)
IRON = (0.08, 0.08, 0.09)
PAVE = (0.66, 0.64, 0.60)
PAVE_D = (0.58, 0.56, 0.53)
GRASS = (0.33, 0.50, 0.22)
MARBLE = (0.94, 0.93, 0.90)
CLOCK = (0.08, 0.09, 0.12)

FOUND = -3.0
Y_PL, Y_LC, Y_LE, Y_UB, Y_UC, Y_COR, Y_BAL = 2.5, 14.3, 17.2, 18.3, 28.6, 31.0, 33.0
Y_AISLE = 22.0


# ── Helpers ──────────────────────────────────────────────────────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    """A sphere centred on the origin."""
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def tint(c, k=0.012):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


def flat(pts, w, c):
    """A flat convex polygon [(x, y)] in the plane z = w, facing +z."""
    n = len(pts)
    m = Mesh([(u, y, w) for u, y in pts], [(0, i, i + 1) for i in range(1, n - 1)], c)
    if sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)) < 0:
        m.f = m.f[:, ::-1]
    return m


def prism(pts, w0, w1, c):
    """A convex profile [(x, y)] extruded along z from w0 to w1."""
    n = len(pts)
    if sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)) < 0:
        pts = pts[::-1]
    V = [(u, y, w) for w in (w0, w1) for u, y in pts]
    F = [(n, n + i, n + i + 1) for i in range(1, n - 1)] + [(0, i + 1, i) for i in range(1, n - 1)]
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i)]
    return Mesh(V, F, c)


def swap_xz(m):
    m.v = m.v[:, [2, 1, 0]]; m.f = m.f[:, ::-1]; return m


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def both_x(ms):
    m = merge(ms)
    return merge([m, mirror_x(m)])


def arch_pts(u, y0, ys, half, seg=8):
    return [(u - half, y0), (u + half, y0)] + [(u + half * math.cos(a), ys + half * math.sin(a))
                                                for a in np.linspace(0, math.pi, seg + 1)]


def rot_y(m, a, x=0.0, z=0.0):
    """Rotate about +y so that local +z points to the direction angle a (radians, in the x/z plane, from +x)."""
    c, s = math.cos(a), math.sin(a)
    X, Z = m.v[:, 0].copy(), m.v[:, 2].copy()
    m.v[:, 0] = X * s + Z * c + x
    m.v[:, 2] = -X * c + Z * s + z
    return m


def obox(p, q, y0, y1, w, c):
    """A box along the segment p -> q (x/z), w wide, from y0 to y1."""
    dx, dz = q[0] - p[0], q[1] - p[1]
    L = math.hypot(dx, dz)
    m = box(L, y1 - y0, w, c).R(0, -math.atan2(dz, dx), 0)
    return m.T((p[0] + q[0]) / 2, y0, (p[1] + q[1]) / 2)


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    return P if ring_area(P) > 0 else P[::-1]


def edges(ring):
    """(p, t, n, L) for every side of a counter-clockwise ring: start point, unit direction, outward normal, length."""
    out = []
    for i in range(len(ring)):
        p, q = np.array(ring[i]), np.array(ring[(i + 1) % len(ring)])
        L = float(np.linalg.norm(q - p))
        if L < 1e-6:
            continue
        t = (q - p) / L
        out.append((p, t, np.array([t[1], -t[0]]), L))
    return out


def on_edge(m, p, t, n):
    """A piece built in the frame of a wall (x along it from p, y up, z out of it) put in place."""
    v = m.v
    X = p[0] + v[:, 0] * t[0] + v[:, 2] * n[0]
    Z = p[1] + v[:, 0] * t[1] + v[:, 2] * n[1]
    m.v = np.stack([X, v[:, 1], Z], 1)
    m.f = m.f[:, ::-1]                           # the frame (t, n) is mirrored
    return m


def band(ring, y0, y1, d, c, back=0.4):
    """A moulding that stands d out of every side of the ring, from y0 to y1 (its front, top and underside; the
    ends are hidden by the neighbouring sides)."""
    out = []
    for p, t, n, L in edges(ring):
        a, b = -d, L + d
        V = [(a, y0, d), (b, y0, d), (b, y1, d), (a, y1, d),                 # front
             (a, y1, d), (b, y1, d), (b, y1, -back), (a, y1, -back),         # top
             (a, y0, -back), (b, y0, -back), (b, y0, d), (a, y0, d)]         # underside
        F = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (8, 9, 10), (8, 10, 11)]
        out.append(on_edge(Mesh(V, F, c), p, t, n))
    return merge(out)


def figure(h, c=CARVE, arm=1, depth=1.0):
    """A stylised standing figure (robe, head, an arm) on y = 0, facing +z."""
    prof = [(0.19 * h, 0), (0.17 * h, 0.35 * h), (0.14 * h, 0.6 * h), (0.15 * h, 0.74 * h), (0.06 * h, 0.8 * h), (0, 0.81 * h)]
    out = [lathe(prof, c, 7), sphere(0.075 * h, c, 6, 3).T(0, 0.885 * h, 0)]
    out.append(tube([(arm * 0.09 * h, 0.7 * h, 0), (arm * 0.22 * h, 0.72 * h, 0.06 * h)], 0.035 * h, c, 5))
    return merge(out).S(1, 1, depth)


def seated(h, c=CARVE):
    """A seated figure (a lap and a torso) facing +z."""
    return merge([B(-0.22 * h, 0.22 * h, 0, 0.35 * h, -0.2 * h, 0.35 * h, c),
                  lathe([(0.2 * h, 0), (0.17 * h, 0.3 * h), (0.07 * h, 0.4 * h), (0, 0.41 * h)], c, 7).T(0, 0.35 * h, -0.05 * h),
                  sphere(0.07 * h, c, 6, 3).T(0, 0.83 * h, -0.05 * h)])


def balusters(p, q, y0, h=2.0, pitch=0.55, w=0.5, c=STONE_L):
    """Plinth, rail and balusters along p -> q."""
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    if L < 0.6:
        return []
    out = [obox(p, q, y0, y0 + 0.3, w + 0.1, c), obox(p, q, y0 + h - 0.28, y0 + h, w + 0.14, c)]
    n = max(1, int(L / pitch))
    for i in range(1, n):
        x = p[0] + (q[0] - p[0]) * i / n
        z = p[1] + (q[1] - p[1]) * i / n
        out.append(cyl(0.15, 0.11, h - 0.58, c, 3, caps=False).T(x, y0 + 0.3, z))
    return out


def ring_balustrade(ring, y0, h=2.0, skip=lambda p, q: False, piers=True):
    out = []
    for i in range(len(ring)):
        p, q = ring[i], ring[(i + 1) % len(ring)]
        if skip(p, q):
            continue
        out += balusters(p, q, y0, h)
        if piers:
            out.append(B(p[0] - 0.38, p[0] + 0.38, y0, y0 + h + 0.08, p[1] - 0.38, p[1] + 0.38, STONE_L))
    return out


def pip(x, z, P):
    inside = False
    n = len(P)
    for i in range(n):
        (x0, z0), (x1, z1) = P[i], P[(i + 1) % n]
        if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
            inside = not inside
    return inside


# ── Plan (OpenStreetMap relation 9235275, its south half mirrored; model axes) ──
BODY_HALF = [
    (14.38, 77.45), (14.37, 73.85), (13.76, 73.86), (13.75, 70.56), (17.14, 70.54), (17.14, 71.16), (23.97, 71.13),
    (23.97, 70.52), (27.59, 70.5), (27.58, 54.06), (26.91, 54.04), (26.92, 53.51), (22.9, 53.45), (22.88, 53.9),
    (19.62, 53.86), (19.62, 53.32), (18.87, 53.32), (18.98, 46.77), (19.54, 46.78), (19.61, 42.58), (18.96, 42.57),
    (19.08, 35.76), (19.51, 35.77), (19.56, 32.49), (19.05, 32.48), (19.16, 25.55), (19.73, 25.58), (19.77, 24.81),
    (21.94, 24.91), (21.91, 25.61), (25.08, 25.75), (25.12, 24.9), (25.9, 24.93), (26.04, 21.66), (25.2, 21.63),
    (25.3, 19.41), (25.87, 19.44), (25.9, 18.67), (32.52, 18.96), (32.5, 19.39), (36.3, 19.56), (36.35, 18.6),
    (37.03, 18.64), (37.05, 17.98), (37.72, 18.01), (37.9, 13.82), (37.28, 13.79), (37.44, 9.09), (38.21, 9.1),
    (38.22, -9.39), (37.33, -9.39), (37.35, -13.66), (37.95, -13.66), (37.95, -18.15), (37.22, -18.14),
    (37.23, -18.58), (36.46, -18.59), (36.44, -18.92), (32.58, -18.92), (32.58, -18.26), (25.84, -18.25),
    (25.84, -19.03), (25.24, -19.04), (25.24, -20.94), (25.72, -20.95), (25.72, -24.6), (25.14, -24.61),
    (25.14, -25.22), (21.67, -25.22), (21.67, -24.57), (19.64, -24.56), (19.64, -25.29), (18.89, -25.29),
    (18.89, -32.08), (19.4, -32.08), (19.4, -35.7), (18.89, -35.69), (18.88, -42.77), (19.4, -42.77), (19.4, -46.38),
    (18.88, -46.37), (18.88, -52.85), (19.53, -52.85), (19.53, -56.48), (18.97, -56.48), (18.97, -59.02),
    (19.47, -59.02), (19.47, -62.97), (18.81, -62.97), (18.81, -63.25), (17.6, -63.25), (17.6, -63.63),
    (13.62, -63.63), (13.62, -62.88), (9.58, -62.88), (8.77, -63.58), (8.31, -65.23), (7.36, -66.69), (6.38, -67.63),
    (5.2, -68.6), (3.23, -69.6), (1.67, -69.85), (0.0, -69.9)]
BODY = ccw(BODY_HALF + [(-x, z) for x, z in reversed(BODY_HALF) if x > 0.01])

# the inner face of the screen walls (the main corners of the plan, 1.2 m in)
INNER_HALF = [(0.0, 77.0), (13.2, 77.0), (13.2, 69.9), (26.4, 69.9), (26.4, 52.3), (17.8, 52.3), (17.8, 26.7),
              (24.0, 26.7), (24.0, 17.6), (36.6, 17.6), (36.6, -17.5), (24.0, -17.5), (24.0, -24.0), (17.8, -24.0),
              (17.8, -61.8), (8.6, -61.8), (7.4, -64.3), (5.4, -66.6), (2.9, -68.2), (0.0, -68.7)]
INNER = ccw(INNER_HALF + [(-x, z) for x, z in reversed(INNER_HALF) if x > 0.01])

TOWER_S = [(13.8, 84.3), (17.4, 84.3), (17.4, 83.5), (24.0, 83.5), (24.1, 84.2), (27.7, 84.2), (27.7, 80.8),
           (27.0, 80.8), (27.0, 73.8), (27.6, 73.8), (27.6, 70.4), (24.0, 70.4), (24.0, 71.0), (17.2, 71.0),
           (17.2, 70.4), (13.8, 70.4), (13.8, 73.7), (14.4, 73.7), (14.4, 80.8), (13.8, 80.8)]
TOWER_C = (20.75, 77.4)


# ── The walls: two orders of paired pilasters, windows, cornices, balustrade ─
def pilaster(u, w, y0, y1, cap_h, d=0.14):
    return [B(u - w / 2 - 0.1, u + w / 2 + 0.1, y0, y0 + 0.5, 0, d + 0.1, STONE_L),
            B(u - w / 2, u + w / 2, y0 + 0.5, y1 - cap_h, 0, d, tint(STONE_L, 0.006)),
            B(u - w / 2 - 0.15, u + w / 2 + 0.15, y1 - cap_h, y1, 0, d + 0.2, CARVE)]


def bay_lower(u):
    out = [flat(arch_pts(u, 4.4, 9.4, 1.05, 8), 0.04, DARK)]
    out += [B(u - 1.45, u + 1.45, 4.0, 4.4, 0, 0.25, STONE_L),                 # sill
            B(u - 1.45, u - 1.05, 4.4, 9.4, 0, 0.12, STONE_L), B(u + 1.05, u + 1.45, 4.4, 9.4, 0, 0.12, STONE_L),
            B(u - 0.35, u + 0.35, 10.2, 10.9, 0, 0.3, CARVE),                   # keystone
            B(u - 1.6, u + 1.6, 11.4, 12.9, 0, 0.12, CARVE)]                    # carved panel of garlands
    return out


def bay_upper(u):
    out = [flat([(u - 0.95, 20.3), (u + 0.95, 20.3), (u + 0.95, 24.6), (u - 0.95, 24.6)], 0.04, DARK)]
    out += [B(u - 1.3, u + 1.3, 19.9, 20.3, 0, 0.3, STONE_L),
            B(u - 1.3, u - 0.95, 20.3, 24.6, 0, 0.15, STONE_L), B(u + 0.95, u + 1.3, 20.3, 24.6, 0, 0.15, STONE_L),
            B(u - 1.5, u + 1.5, 24.6, 25.1, 0, 0.35, STONE_L),
            prism([(u - 1.55, 25.1), (u + 1.55, 25.1), (u, 26.0)], 0.0, 0.35, STONE_L)]
    return out


def facade(ring, skip_lower=lambda p, n: False, skip_all=lambda p, n: False):
    """Pilasters on the projecting piers and windows in the bays of every side of a ring."""
    out = []
    for p, t, n, L in edges(ring):
        mid = p + t * L / 2
        if skip_all(mid, n):
            continue
        low = not skip_lower(mid, n)
        loc = []
        if 2.4 <= L < 4.8:                                     # a pier: a pair of pilasters
            w = min(1.05, L * 0.3)
            for u in (L * 0.27, L * 0.73):
                if low:
                    loc += pilaster(u, w, Y_PL, Y_LC, 1.1)
                loc += pilaster(u, w, Y_UB, Y_UC, 1.0)
        elif L >= 4.8:                                         # bays with windows
            nb = max(1, int(round(L / 7.0)))
            bw = L / nb
            for k in range(nb):
                u = bw * (k + 0.5)
                if low:
                    loc += bay_lower(u)
                loc += bay_upper(u)
                if k:
                    for uu in (bw * k - 0.75, bw * k + 0.75):
                        if low:
                            loc += pilaster(uu, 0.95, Y_PL, Y_LC, 1.1)
                        loc += pilaster(uu, 0.95, Y_UB, Y_UC, 1.0)
        if loc:
            out.append(on_edge(merge(loc), p, t, n))
    return merge(out)


def mouldings(ring, top=True):
    out = [band(ring, FOUND, Y_PL, 0.3, STONE_D),                                 # plinth
           band(ring, Y_LC, Y_LE - 0.6, 0.15, STONE_L),                            # architrave and frieze
           band(ring, Y_LE - 0.6, Y_LE, 0.65, STONE_L),                            # cornice
           band(ring, Y_LE, Y_UB, 0.1, STONE)]
    if top:
        out += [band(ring, Y_UC, Y_COR - 0.6, 0.15, STONE_L),
                band(ring, Y_COR - 0.6, Y_COR, 0.75, STONE_L)]
    return merge(out)


def body():
    out = []
    ring = BODY
    out.append(walls(ring, FOUND, Y_COR, STONE))
    out.append(walls(INNER, Y_AISLE - 0.5, Y_COR, STONE, hole=True))
    out.append(cap(ring, Y_COR, STONE_L, holes=[INNER]))
    out.append(cap(INNER, Y_AISLE, LEAD))                                       # the aisle roofs behind the screen
    out.append(mouldings(ring))
    west = lambda m, n: m[1] > 70.0                                             # noqa: E731  (portico, towers)
    tr_end = lambda m, n: abs(m[0]) > 37.5 and abs(m[1]) < 7.5                  # noqa: E731  (behind the porches)
    out.append(facade(ring, skip_lower=tr_end, skip_all=west))
    out += ring_balustrade(ring, Y_COR, skip=lambda p, q: p[1] > 70.0 and q[1] > 70.0)
    # the transept doors behind the porches and the door of the north/south aisles
    for s in (-1, 1):
        d = merge([B(-2.0, 2.0, Y_PL, 9.5, -0.05, 0.1, DARK), B(-2.6, 2.6, 9.5, 10.4, -0.05, 0.4, STONE_L)])
        out.append(rot_y(d, 0.0 if s > 0 else math.pi, s * 38.22, 0.0))
        w = merge([flat(arch_pts(0, 18.6, 25.5, 2.1, 8), 0.05, DARK), B(-2.6, 2.6, 18.2, 18.6, 0, 0.35, STONE_L)])
        out.append(rot_y(w, 0.0 if s > 0 else math.pi, s * 38.22, 0.0))
    # flying buttresses behind the screen walls (Wren's hidden ones), over the aisle roofs
    for z in (34.1, 44.7, -33.9, -44.6, -54.7):
        for s in (-1, 1):
            fb = prism([(8.0, Y_AISLE), (8.0, 29.5), (17.8, 25.0), (17.8, Y_AISLE)], z - 0.6, z + 0.6, STONE)
            out.append(fb if s > 0 else mirror_x(fb))
    return merge(out)


# ── Roofs of the high vessels ────────────────────────────────────────────────
def roofs():
    out = []
    # nave and choir: walls up to the cornice, a low lead roof (OSM 31–35 m)
    out.append(B(-8.2, 8.2, Y_AISLE - 0.5, Y_COR, -62.0, 77.0, STONE))
    out.append(B(-8.6, 8.6, Y_COR - 0.5, Y_COR + 0.2, -62.0, 77.0, STONE_L))
    out.append(prism([(-8.7, Y_COR + 0.2), (8.7, Y_COR + 0.2), (0.0, 35.0)], -62.0, 84.7, LEAD))
    # transepts
    out.append(B(-36.6, 36.6, Y_AISLE - 0.5, Y_COR, -8.1, 8.1, STONE))
    out.append(swap_xz(prism([(-8.5, Y_COR + 0.2), (8.5, Y_COR + 0.2), (0.0, 35.0)], -36.4, 36.4, LEAD)))
    # the apse: walls and a half cone of lead
    arc = [(x, z) for x, z in BODY_HALF if z < -62.5]
    arc = [(9.58, -62.0)] + arc + [(-x, z) for x, z in reversed(arc) if x > 0.01] + [(-9.58, -62.0)]
    out.append(extrude(ccw(arc), Y_AISLE - 0.5, Y_COR + 0.2, STONE, top_c=LEAD))
    apex = np.array([0.0, 35.0, -62.0])
    pts = [(8.7, -62.0)] + [(x * 0.97, z + 0.25) for x, z in arc[1:-1]] + [(-8.7, -62.0)]
    V = [apex] + [(x, Y_COR + 0.2, z) for x, z in pts]
    F = [(0, i + 1, i) for i in range(1, len(pts))]
    out.append(Mesh(V, F, LEAD))
    for i in range(1, len(pts) - 1, 2):                                        # lead rolls
        out.append(tube([apex + (0, -0.3, -0.3), (pts[i][0], Y_COR + 0.3, pts[i][1])], 0.1, LEAD_D, 4))
    # the crossing: a square block under the drum
    out.append(B(-23.7, 23.7, Y_AISLE - 0.5, Y_COR + 0.4, -23.7, 23.7, STONE))
    out.append(lathe([(33.5, 0), (20.6, 2.4)], LEAD, 4).R(0, math.pi / 4, 0).T(0, Y_COR + 0.4, 0))
    # the west bays (chapels of St Dunstan and All Souls) and the body between the towers
    west = [(26.4, 53.6), (26.4, 70.5), (13.6, 70.5), (13.6, 77.0), (-13.6, 77.0), (-13.6, 70.5), (-26.4, 70.5), (-26.4, 53.6)]
    out.append(extrude(ccw(west), Y_AISLE - 0.5, Y_COR + 0.3, STONE, top_c=LEAD))
    for s in (-1, 1):                                                          # their low gabled roofs (OSM 31–32 m)
        out.append(prism([(s * 14.5, Y_COR + 0.3), (s * 26.0, Y_COR + 0.3), (s * 20.25, 32.4)], 54.5, 69.8, LEAD))
    return merge(out)


# ── The dome ─────────────────────────────────────────────────────────────────
R_DRUM, R_COL, R_ATTIC, R_DOME = 20.5, 19.7, 16.7, 16.0
A_COL = [math.radians(5.625 + 11.25 * k) for k in range(32)]
A_BUT = [math.radians(22.5 + 45 * k) for k in range(8)]


def dome():
    out = []
    # the plain lower drum (OSM 31–41 m), with a string course and its cornice
    out.append(cyl(R_DRUM, R_DRUM, 41.0 - Y_COR, STONE, 72, caps=False).T(0, Y_COR, 0))
    out.append(cyl(R_DRUM + 0.25, R_DRUM + 0.25, 0.6, STONE_L, 72, caps=False).T(0, 36.0, 0))
    out.append(cyl(R_DRUM + 0.5, R_DRUM + 0.5, 0.8, STONE_L, 72).T(0, 40.2, 0))
    for a in A_BUT:                                                            # small windows of the lower drum
        for da in (-0.09, 0.09):
            b = a + da
            w = flat([(-0.7, 33.0), (0.7, 33.0), (0.7, 34.8), (-0.7, 34.8)], 0.05, DARK)
            out.append(rot_y(w, b, R_DRUM * math.cos(b), R_DRUM * math.sin(b)))
    # the peristyle: 32 columns, 8 bays filled with niches, the inner drum with its windows
    out.append(cyl(R_ATTIC, R_ATTIC, 53.6 - 41.0, STONE, 72, caps=False).T(0, 41.0, 0))
    for a in A_COL:
        x, z = R_COL * math.cos(a), R_COL * math.sin(a)
        out += [cyl(0.85, 0.8, 0.6, STONE_L, 10).T(x, 41.0, z),
                cyl(0.66, 0.57, 9.6, tint(STONE_L, 0.008), 10, caps=False).T(x, 41.6, z),
                lathe([(0.58, 0), (0.7, 0.5), (0.86, 0.95), (0.92, 1.0), (0, 1.01)], CARVE, 10).T(x, 51.0, z)]
    for k in range(32):                                                         # windows between the columns
        b = math.radians(11.25 * k)
        if any(abs((b - a + math.pi) % (2 * math.pi) - math.pi) < 0.05 for a in A_BUT):
            continue
        w = merge([flat(arch_pts(0.0, 43.0, 48.2, 0.85, 6), 0.06, DARK)])
        out.append(rot_y(w, b, R_ATTIC * math.cos(b), R_ATTIC * math.sin(b)))
    for a in A_BUT:                                                            # the filled bays
        blk = merge([B(-1.7, 1.7, 41.0, 52.0, R_ATTIC - 0.3, R_COL + 0.4, STONE),
                     flat(arch_pts(0.0, 43.5, 48.5, 0.75, 6), R_COL + 0.43, DARK),
                     B(-1.0, 1.0, 43.2, 43.5, R_COL + 0.3, R_COL + 0.7, STONE_L)])
        out.append(rot_y(blk, a))
    # the entablature over the columns and the Stone Gallery with its balustrade
    out.append(cyl(R_COL + 1.1, R_COL + 1.1, 1.4, STONE_L, 72).T(0, 52.0, 0))
    out.append(cyl(R_COL + 1.3, R_COL + 1.3, 0.25, STONE_L, 72).T(0, 53.4, 0))
    ring = [(20.4 * math.cos(a), 20.4 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 41)[:-1]]
    out += ring_balustrade(ring, 53.65, h=1.5, piers=False)
    for a in A_BUT:
        out.append(B(-0.4, 0.4, 53.6, 55.3, -0.4, 0.4, STONE_L).T(20.4 * math.cos(a), 0, 20.4 * math.sin(a)))
    # the attic: windows between flat pilasters, its cornice
    out.append(cyl(R_ATTIC, R_ATTIC, 64.3 - 53.6, STONE, 72, caps=False).T(0, 53.6, 0))
    out.append(cyl(R_ATTIC + 0.25, R_ATTIC + 0.25, 0.5, STONE_L, 72, caps=False).T(0, 55.8, 0))
    for k in range(32):
        a = math.radians(11.25 * k)
        w = flat([(-0.75, 58.0), (0.75, 58.0), (0.75, 60.3), (-0.75, 60.3)], 0.05, DARK)
        out.append(rot_y(w, a, R_ATTIC * math.cos(a), R_ATTIC * math.sin(a)))
        b = a + math.radians(5.625)
        out.append(rot_y(B(-0.5, 0.5, 56.3, 64.3, -0.1, 0.2, STONE_L), b, R_ATTIC * math.cos(b), R_ATTIC * math.sin(b)))
    out.append(cyl(R_ATTIC + 0.7, R_ATTIC + 0.7, 0.9, STONE_L, 72).T(0, 64.3, 0))
    out.append(cyl(R_ATTIC + 0.3, R_ATTIC + 0.3, 0.8, STONE_L, 72).T(0, 65.2, 0))
    # the lead dome (a little higher than a half sphere), 32 ribs, small dormers at its foot
    ys, Rd = 66.0, R_DOME
    bh = 19.0 / math.sqrt(1 - (4.1 / Rd) ** 2)
    ts = np.linspace(0, math.acos(4.1 / Rd), 22)
    prof = [(Rd * math.cos(t), ys + bh * math.sin(t)) for t in ts]
    out.append(lathe(prof + [(0.0, prof[-1][1])], DOME, 72))
    for k in range(32):
        a = math.radians(11.25 * k + 5.625)
        out.append(tube([((r + 0.1) * math.cos(a), y + 0.03, (r + 0.1) * math.sin(a)) for r, y in prof[:-1]], 0.17, LEAD_D, 4))
    for k in range(16):
        a = math.radians(22.5 * k)
        d = merge([B(-0.55, 0.55, 0.0, 1.3, -0.4, 0.4, DOME), prism([(-0.6, 1.3), (0.6, 1.3), (0, 1.9)], -0.4, 0.4, DOME),
                   flat([(-0.35, 0.2), (0.35, 0.2), (0.35, 1.1), (-0.35, 1.1)], 0.42, DARK)])
        r = Rd * 0.985
        out.append(rot_y(d, a, r * math.cos(a), r * math.sin(a)).T(0, ys + 1.4, 0))
    # the Golden Gallery and the lantern
    y0 = prof[-1][1]                                                           # ~85
    out += [cyl(4.6, 4.6, 0.5, STONE_L, 32).T(0, y0 - 0.3, 0)]
    gring = [(4.5 * math.cos(a), 4.5 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 17)[:-1]]
    out += ring_balustrade(gring, y0 + 0.2, h=1.1, piers=False)
    out.append(cyl(3.3, 3.3, 1.2, STONE, 24).T(0, y0, 0))
    yl = y0 + 1.2                                                              # lantern, lower stage
    out.append(cyl(2.6, 2.6, 6.2, STONE, 16, caps=False).T(0, yl, 0))
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        for da in (-0.22, 0.22):
            b = a + da
            out.append(cyl(0.24, 0.2, 5.6, STONE_L, 6).T(3.15 * math.cos(b), yl, 3.15 * math.sin(b)))
        c = a - math.pi / 4
        w = merge([flat(arch_pts(0.0, yl + 1.0, yl + 4.2, 0.6, 5), 0.05, DARK),
                   prism([(-1.4, yl + 5.6), (1.4, yl + 5.6), (0, yl + 6.4)], 0.0, 0.5, STONE_L)])
        out.append(rot_y(w, c, 2.6 * math.cos(c), 2.6 * math.sin(c)))
    out.append(cyl(3.5, 3.5, 0.8, STONE_L, 16).T(0, yl + 5.6, 0))
    yu = yl + 6.4                                                              # upper stage and its little dome
    out.append(cyl(2.0, 2.0, 2.3, STONE, 12).T(0, yu, 0))
    out.append(cyl(2.3, 2.3, 0.4, STONE_L, 12).T(0, yu + 2.3, 0))
    out.append(lathe([(2.1, 0), (2.05, 1.3), (1.7, 2.8), (1.05, 4.0), (0.45, 4.8), (0.0, 5.0)], DOME, 12).T(0, yu + 2.7, 0))
    yf = yu + 7.6                                                              # ~100.2: the finial, ball and cross
    out.append(lathe([(0.7, 0), (0.62, 1.5), (0.35, 3.0), (0.5, 4.2), (0.3, 5.4), (0.0, 5.6)], GILT, 10).T(0, yf, 0))
    out.append(sphere(0.98, GILT, 14, 8).T(0, 106.3, 0))
    out.append(B(-0.17, 0.17, 107.1, 111.0, -0.17, 0.17, GILT))
    out.append(B(-1.3, 1.3, 109.2, 109.65, -0.17, 0.17, GILT))
    return merge(out)


# ── The west front: towers and the two-storey portico ────────────────────────
def tower(s):
    """The south (s = 1) or north (s = -1) west tower."""
    out = []
    ring = ccw(TOWER_S)
    out.append(walls(ring, FOUND, Y_COR, STONE))
    out.append(cap(ring, Y_COR, STONE_L))
    out.append(mouldings(ring))
    out.append(facade(ring, skip_all=lambda m, n: n[0] < -0.5 or n[1] < -0.5))
    out += ring_balustrade(ring, Y_COR, skip=lambda p, q: p[0] < 14.0 and q[0] < 14.0)
    cx, cz = TOWER_C
    # clock stage (OSM to 41 m): coupled columns at the corners, the clock on the south tower
    out.append(B(cx - 5.5, cx + 5.5, Y_COR, 39.2, cz - 5.5, cz + 5.5, STONE))
    out.append(B(cx - 6.2, cx + 6.2, 39.2, 40.4, cz - 6.2, cz + 6.2, STONE_L))
    out.append(B(cx - 5.6, cx + 5.6, 40.4, 41.0, cz - 5.6, cz + 5.6, STONE_L))
    for sx in (-1, 1):
        for sz in (-1, 1):
            for dx, dz in ((0.9, 0.0), (0.0, 0.9), (0.0, 0.0)):
                x, z = cx + sx * (5.6 - dx), cz + sz * (5.6 - dz)
                out.append(cyl(0.38, 0.33, 7.6, STONE_L, 8).T(x, Y_COR + 0.4, z))
            out.append(figure(2.3, CARVE, sx).T(cx + sx * 6.6, Y_BAL + 0.1, cz + sz * 6.6))
    clock = s > 0
    for side in range(4):
        a = side * math.pi / 2
        if clock:
            disc = merge([cyl(2.35, 2.35, 0.12, GILT, 28).R(math.pi / 2, 0, 0), cyl(2.15, 2.15, 0.2, CLOCK, 28).R(math.pi / 2, 0, 0)])
        else:
            disc = merge([cyl(2.1, 2.1, 0.2, STONE_L, 24).R(math.pi / 2, 0, 0), cyl(1.4, 1.4, 0.26, DARK, 20).R(math.pi / 2, 0, 0)])
        disc.T(0, 35.6, 0)
        out.append(rot_y(disc, a, cx + 5.52 * math.cos(a), cz + 5.52 * math.sin(a)))
    # the belfry (to 52 m): an inner drum with four arches, a ring of columns, entablature and urns
    out.append(cyl(5.4, 5.4, 0.8, STONE_D, 24).T(cx, 41.0, cz))
    out.append(cyl(3.9, 3.9, 9.2, STONE, 20, caps=False).T(cx, 41.8, cz))
    for k in range(4):
        a = k * math.pi / 2
        w = flat(arch_pts(0.0, 43.0, 48.5, 1.1, 6), 0.06, DARK)
        out.append(rot_y(w, a, cx + 3.9 * math.cos(a), cz + 3.9 * math.sin(a)))
    for k in range(16):
        a = math.radians(22.5 * k + 11.25)
        x, z = cx + 4.9 * math.cos(a), cz + 4.9 * math.sin(a)
        out += [cyl(0.36, 0.31, 7.8, STONE_L, 8, caps=False).T(x, 41.8, z),
                cyl(0.5, 0.5, 0.6, CARVE, 8).T(x, 49.6, z)]
    out.append(cyl(5.6, 5.6, 1.6, STONE_L, 24).T(cx, 50.2, cz))
    out.append(cyl(4.6, 4.6, 1.2, STONE, 20).T(cx, 51.8, cz))
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        x, z = cx + 5.0 * math.cos(a), cz + 5.0 * math.sin(a)
        out.append(lathe([(0.45, 0), (0.3, 0.3), (0.6, 0.9), (0.5, 1.4), (0.15, 1.7), (0.0, 2.0)], CARVE, 8).T(x, 51.8, z))
    # upper stage (to ~57.5 m) with eight columns, the ogee cupola of lead and the gilded pineapple
    out.append(cyl(2.7, 2.7, 4.6, STONE, 16, caps=False).T(cx, 53.0, cz))
    for k in range(8):
        a = math.radians(45 * k + 22.5)
        out.append(cyl(0.24, 0.2, 4.4, STONE_L, 6).T(cx + 3.15 * math.cos(a), 53.0, cz + 3.15 * math.sin(a)))
        b = math.radians(45 * k)
        out.append(rot_y(flat(arch_pts(0.0, 53.6, 56.0, 0.5, 4), 0.05, DARK), b, cx + 2.7 * math.cos(b), cz + 2.7 * math.sin(b)))
    out.append(cyl(3.5, 3.5, 0.7, STONE_L, 16).T(cx, 57.3, cz))
    out.append(lathe([(3.3, 0), (3.1, 1.0), (2.5, 2.3), (1.5, 3.6), (0.75, 4.7), (0.55, 5.6), (0.5, 6.3), (0.0, 6.5)], LEAD, 16)
               .T(cx, 58.0, cz))
    out.append(lathe([(0.35, 0), (0.25, 0.6), (0.7, 1.3), (0.75, 2.0), (0.5, 2.7), (0.2, 3.2), (0.0, 3.4)], GILT, 10).T(cx, 64.4, cz))
    m = merge(out)
    return m if s > 0 else mirror_x(m)


def corinthian(x, z, y0, y1, r):
    return [B(x - r * 1.3, x + r * 1.3, y0, y0 + 0.4, z - r * 1.3, z + r * 1.3, STONE_L),
            cyl(r * 1.2, r * 1.12, 0.45, STONE_L, 12).T(x, y0 + 0.4, z),
            cyl(r, r * 0.86, y1 - y0 - 2.15, tint(STONE_L, 0.008), 14, caps=False).T(x, y0 + 0.85, z),
            lathe([(r * 0.88, 0), (r * 1.0, 0.45), (r * 1.25, 0.95), (r * 1.36, 1.05), (0, 1.06)], CARVE, 12).T(x, y1 - 1.3, z),
            B(x - r * 1.42, x + r * 1.42, y1 - 0.25, y1, z - r * 1.42, z + r * 1.42, STONE_L)]


PORT_X_LOW = (2.35, 4.13, 8.40, 10.23, 14.50, 16.41)     # OSM, both sides
PORT_X_UP = (2.35, 4.13, 8.40, 10.23)
Z_COL = 85.8
Z_WALL = 77.4


def portico():
    out = []
    # the floor and the 14 steps down to the churchyard (OSM steps 126465541 / 227235615, 86.2 -> 98.3 m)
    out.append(B(-17.4, 17.4, FOUND, Y_PL, Z_WALL, 87.0, STONE_D))
    nst = 14
    for k in range(nst):
        y1 = Y_PL - k * Y_PL / nst
        z0, z1 = 87.0 + k * 0.81, 87.0 + (k + 1) * 0.81
        hw = 16.9 if z0 < 91.0 else 24.5
        out.append(B(-hw, hw, FOUND, y1, z0 - 0.3, z1, tint(STONE_D, 0.01)))
    for s in (-1, 1):                                          # the side walls of the steps (OSM 664659180/85)
        out.append(B(s * 16.9 - 0.4, s * 16.9 + 0.4, FOUND, Y_PL + 1.1, 84.0, 91.0, STONE))
        out.append(B(s * 16.9 - 0.5, s * 16.9 + 0.5, Y_PL + 1.1, Y_PL + 1.4, 83.9, 91.1, STONE_L))
        for k in range(3):                                     # lamp posts on the steps
            x, z = s * (8.0 + 7.5 * k), 96.0 + 2.0 * (k == 2)
            out.append(cyl(0.12, 0.1, 4.0, IRON, 6).T(x, 0.0, z))
            out.append(cyl(0.3, 0.2, 0.7, (0.9, 0.85, 0.65), 6).T(x, 4.0, z))
    # the lower order: six pairs of Corinthian columns
    for s in (-1, 1):
        for x in PORT_X_LOW:
            out += corinthian(s * x, Z_COL, Y_PL, Y_LC, 0.66)
    out.append(B(-17.4, 17.4, Y_LC, Y_LC + 1.2, Z_WALL, 86.65, STONE_L))
    out.append(B(-17.4, 17.4, Y_LC + 1.2, Y_LE - 0.6, Z_WALL, 86.55, tint(STONE_L, 0.004)))
    out.append(B(-17.9, 17.9, Y_LE - 0.6, Y_LE, Z_WALL, 87.2, STONE_L))
    for x in np.arange(-15.0, 15.1, 3.0):                      # coffers of the portico ceiling
        out.append(B(x - 1.1, x + 1.1, Y_LC - 0.12, Y_LC, 80.0, 84.5, STONE_D))
    # the doors in the wall behind (the Great West Door and two side doors), reliefs above
    zw = Z_WALL + 0.05
    out.append(B(-2.6, 2.6, Y_PL, 11.5, zw - 0.1, zw + 0.06, DARK))
    out.append(B(-3.3, 3.3, 11.5, 12.6, zw - 0.1, zw + 0.5, CARVE))
    for s in (-1, 1):
        out.append(B(s * 11.4 - 1.4, s * 11.4 + 1.4, Y_PL, 8.6, zw - 0.1, zw + 0.06, DARK))
        out.append(B(s * 11.4 - 1.9, s * 11.4 + 1.9, 8.6, 9.3, zw - 0.1, zw + 0.4, STONE_L))
        out.append(B(s * 6.5 - 1.6, s * 6.5 + 1.6, 9.5, 12.6, zw - 0.1, zw + 0.2, CARVE))
    # the upper order: four pairs of Composite columns, the terraces at its sides
    for s in (-1, 1):
        for x in PORT_X_UP:
            out.append(B(s * x - 0.8, s * x + 0.8, Y_LE, Y_UB, Z_COL - 0.8, Z_COL + 0.8, STONE_L))
            out += corinthian(s * x, Z_COL, Y_UB, Y_UC, 0.58)
        out.append(B(min(s * 10.9, s * 13.8), max(s * 10.9, s * 13.8), Y_LE, Y_COR, Z_WALL, 84.0, STONE))
        w = merge(bay_upper(0.0))
        out.append(rot_y(w, math.pi / 2, s * 12.35, 84.0))
        out += balusters((s * 11.0, 86.3), (s * 16.9, 86.3), Y_LE, h=1.3)
        out += balusters((s * 17.0, 86.3), (s * 17.0, 84.2), Y_LE, h=1.3)
    out.append(B(-10.9, 10.9, Y_UC, Y_UC + 1.0, Z_WALL, 86.6, STONE_L))
    out.append(B(-10.9, 10.9, Y_UC + 1.0, Y_COR - 0.6, Z_WALL, 86.5, tint(STONE_L, 0.004)))
    out.append(B(-11.3, 11.3, Y_COR - 0.6, Y_COR, Z_WALL, 87.1, STONE_L))
    out.append(flat([(-2.2, 19.0), (2.2, 19.0), (2.2, 26.5), (-2.2, 26.5)], zw + 0.03, DARK))     # the west window
    # the pediment (OSM 664642006, to 36 m) with the Conversion of St Paul, statues of St Paul, St Peter, St James
    Y_PED = 36.4
    out.append(prism([(-11.3, Y_COR), (11.3, Y_COR), (0.0, Y_PED - 0.6)], 84.0, 86.3, STONE))
    for s in (-1, 1):
        p0, p1 = (s * 11.6, Y_COR), (0.0, Y_PED)
        q0, q1 = (s * 9.6, Y_COR), (0.0, Y_PED - 1.0)
        out.append(prism([p0, p1, q1, q0], 84.0, 87.1, STONE_L))
    for i, x in enumerate(np.arange(-7.5, 7.6, 1.5)):
        h = min(3.4, (Y_PED - 1.3 - Y_COR) * (1 - abs(x) / 10.0))
        if h > 0.9:
            out.append(figure(h * 0.9, CARVE, 1 if i % 2 else -1, 0.4).T(x, Y_COR + 0.1, 86.3))
    out.append(figure(3.8, CARVE, 1).T(0.0, Y_PED, 86.0))
    for s in (-1, 1):
        out.append(figure(3.4, CARVE, -s).T(s * 10.4, Y_COR + 0.05, 86.3))
    return merge(out)


# ── The transept porches: half-round porticoes of six columns ────────────────
def porch(s):
    out = []
    cx, xw = 36.0, 38.2
    def clamp(m):
        m.v[:, 0] = np.maximum(m.v[:, 0], xw - 0.3)
        return m
    for k, r in enumerate((7.4, 8.2, 9.0)):                    # floor and steps round it
        out.append(clamp(cyl(r, r, Y_PL - k * 0.8 - FOUND, STONE_D if k else tint(STONE_D, 0.01), 40).T(cx, FOUND, 0)))
    for a in (-68.0, -41.5, -14.8, 14.8, 41.5, 68.0):
        b = math.radians(a)
        out += corinthian(cx + 6.5 * math.cos(b), 6.5 * math.sin(b), Y_PL, Y_LC, 0.6)
    ent = lathe([(5.7, 0), (7.15, 0), (7.15, 1.2), (7.0, 1.2), (7.0, 2.3), (7.6, 2.3), (7.6, 2.9), (5.7, 2.9), (5.7, 0)], STONE_L, 40)
    out.append(clamp(ent.T(cx, Y_LC, 0)))
    hd = lathe([(7.2, 0)] + [(7.2 * math.cos(t), 4.6 * math.sin(t)) for t in np.linspace(0.15, math.pi / 2, 8)], LEAD, 40)
    out.append(clamp(hd.T(cx, Y_LC + 2.9, 0)))
    for k in range(-3, 4):                                     # lead rolls on the half-dome
        b = math.radians(k * 20)
        out.append(clamp(tube([(cx + 7.25 * math.cos(t) * math.cos(b), Y_LC + 2.9 + 4.65 * math.sin(t), 7.25 * math.cos(t) * math.sin(b))
                               for t in np.linspace(0.05, 1.45, 6)], 0.09, LEAD_D, 4)))
    # the pediment of the transept front (OSM to 35.5 m), three statues on it
    out.append(B(xw - 0.2, xw + 0.25, Y_COR, Y_COR + 0.3, -9.4, 9.4, STONE_L))
    g = prism([(-9.6, Y_COR), (9.6, Y_COR), (0.0, 35.5)], xw - 2.2, xw + 0.35, STONE_L)
    out.append(swap_xz(g))
    tym = prism([(-8.3, Y_COR + 0.4), (8.3, Y_COR + 0.4), (0.0, 34.6)], xw + 0.35, xw + 0.45, STONE)
    out.append(swap_xz(tym))
    for z, h in ((0.0, 3.4), (-9.2, 3.0), (9.2, 3.0)):
        f = rot_y(figure(h, CARVE, 1), 0.0, xw - 0.5, z)
        out.append(f.T(0, 35.4 if z == 0 else Y_COR + 0.25, 0))
    m = merge(out)
    return m if s > 0 else mirror_x(m)


# ── The churchyard ───────────────────────────────────────────────────────────
PRECINCT = [(-40.0, 121.0), (-20.0, 124.0), (10.0, 124.0), (27.0, 121.0), (31.4, 82.0), (36.0, 64.0), (44.0, 30.0),
            (44.0, -18.0), (42.3, -26.4), (39.3, -60.7), (41.0, -87.7), (19.6, -86.2), (-25.5, -84.9), (-23.6, -103.0),
            (-30.3, -97.5), (-37.9, -95.2), (-54.2, -93.7), (-56.9, -88.6), (-59.6, -88.5), (-61.2, -51.2),
            (-62.0, 14.9), (-45.0, 15.3), (-44.0, 60.0), (-43.0, 100.0)]
LAWNS = [
    # way/1216264604
    [(-18.4, -58.5), (-28.1, -58.5), (-30.5, -57.8), (-32.2, -56.1), (-34.8, -51.4), (-37.7, -49.4), (-37.6, -45.1),
     (-38.6, -43.0), (-41.5, -40.4), (-44.7, -39.7), (-46.7, -39.9), (-48.2, -37.0), (-49.1, -31.3), (-47.5, -12.8),
     (-42.3, -14.9), (-37.7, -14.9), (-37.7, -17.7), (-36.0, -18.3), (-36.0, -18.8), (-32.1, -18.7), (-32.1, -18.1),
     (-25.2, -18.0), (-25.2, -18.7), (-24.7, -18.7), (-24.6, -20.8), (-25.2, -20.8), (-25.0, -24.4), (-24.6, -24.4),
     (-24.6, -25.2), (-18.8, -24.6), (-18.8, -25.3), (-18.1, -25.3), (-18.2, -32.0), (-19.1, -32.0), (-19.1, -35.9),
     (-18.4, -35.9), (-18.5, -42.5), (-19.1, -42.5), (-19.1, -45.9), (-18.5, -45.9), (-18.5, -52.6), (-19.1, -52.6)],
    # way/1216264605
    [(-50.6, -14.8), (-50.9, 3.3), (-49.4, 8.6), (-45.2, 15.3), (-62.0, 14.9), (-61.2, -51.2), (-59.6, -88.5),
     (-56.9, -88.6), (-49.3, -80.0), (-47.9, -76.0), (-49.7, -70.1), (-50.8, -63.3), (-50.2, -58.9), (-48.4, -53.8),
     (-50.4, -52.2), (-51.8, -50.0), (-52.4, -47.5), (-52.0, -45.0), (-49.7, -41.6), (-51.4, -33.6), (-51.6, -27.8)],
    # way/1216264603
    [(-30.4, -71.3), (-29.6, -67.6), (-29.7, -61.9), (-32.4, -59.0), (-35.9, -53.7), (-38.8, -51.6), (-41.8, -54.0),
     (-46.0, -54.6), (-48.5, -62.1), (-48.6, -64.0), (-45.3, -77.1), (-46.2, -79.5), (-45.7, -80.5), (-44.0, -81.2),
     (-41.6, -80.4), (-33.2, -74.3)],
    # way/1216264602
    [(19.6, -68.6), (14.3, -70.0), (6.7, -74.4), (1.7, -75.7), (-4.8, -74.9), (-10.8, -71.6), (-17.1, -69.4),
     (-26.9, -69.0), (-32.1, -77.0), (-54.3, -90.5), (-54.2, -93.7), (-37.9, -95.2), (-30.3, -97.5), (-23.6, -103.0),
     (-25.5, -84.9), (19.6, -86.2)],
    # way/1216264601
    [(44.1, -24.0), (44.7, -18.7), (37.2, -18.1), (36.5, -18.9), (32.6, -18.9), (32.6, -18.2), (25.9, -18.2),
     (25.9, -19.0), (25.2, -19.0), (25.7, -24.6), (25.1, -24.6), (25.1, -25.2), (21.7, -25.2), (21.7, -24.5),
     (19.6, -24.5), (19.6, -25.2), (18.9, -25.2), (19.4, -35.6), (18.9, -35.6), (19.4, -46.3), (18.9, -46.3),
     (18.9, -52.7), (19.5, -52.7), (19.0, -58.9), (19.5, -58.9), (19.5, -62.5), (23.4, -61.0), (25.2, -59.5),
     (27.8, -55.8), (28.2, -53.3), (27.9, -48.0), (26.9, -39.9), (28.3, -34.4), (30.4, -31.6), (35.5, -26.7),
     (37.6, -25.5)],
    # way/1216260993
    [(42.3, -26.4), (38.5, -27.5), (33.0, -31.5), (31.6, -33.0), (29.2, -38.1), (29.0, -41.7), (30.4, -57.6),
     (31.3, -59.5), (33.7, -61.0), (37.9, -60.5)],
    # way/172652485
    [(22.0, -87.0), (21.7, -67.9), (29.3, -65.8), (38.7, -64.5), (41.0, -87.7)],
    # way/1216009119
    [(32.0, 40.3), (31.2, 45.0), (33.9, 46.5), (33.1, 47.8), (30.0, 46.3), (27.2, 48.7), (27.9, 51.5), (26.6, 51.9),
     (25.5, 49.0), (21.2, 48.5), (19.3, 50.9), (19.2, 52.1), (26.9, 52.2), (27.7, 52.6), (27.6, 53.5), (33.7, 54.4),
     (36.9, 32.2), (28.1, 31.0), (27.6, 34.4), (28.2, 34.4), (29.4, 32.5), (30.6, 33.1), (29.1, 35.6), (30.7, 38.7),
     (31.8, 39.0), (34.4, 38.3), (34.8, 39.7)],
    # way/1216009120
    [(23.6, 34.3), (23.2, 34.3), (22.4, 31.6), (21.2, 31.8), (21.8, 34.9), (20.0, 36.2), (20.1, 31.6), (19.6, 31.5),
     (19.6, 29.6), (24.0, 30.4)],
]
FLOWERBEDS = [
    [(42.3, -26.4), (43.7, -26.6), (40.9, -45.9), (39.3, -60.7), (37.9, -60.5), (39.6, -45.8)],      # way/1216260994
    [(43.5, 33.9), (41.3, 50.7), (39.8, 58.8), (37.4, 67.8), (32.9, 81.4), (32.5, 81.5), (33.8, 76.7), (33.6, 71.2),
     (34.1, 67.5), (35.2, 64.5), (36.6, 60.9), (38.1, 55.5), (39.4, 48.4), (40.6, 40.1), (41.7, 33.6)],  # way/60206800
]
RAILING = [(-38.4, 15.2), (-45.2, 15.3), (-50.5, 15.2), (-62.0, 14.9), (-62.2, 0.3), (-61.8, -15.0), (-61.2, -51.2),
           (-59.6, -88.5), (-56.9, -88.6), (-54.3, -90.5), (-54.2, -93.7), (-37.9, -95.2), (-30.3, -97.5),
           (-23.6, -103.0)]                                    # way/1373331437
TREES = [  # (x, z, kind) — OSM natural=tree nodes inside the churchyard
    (-52.0, -38.1, "b"), (-52.9, -23.5, "b"), (-54.1, -11.7, "b"), (-50.5, -64.6, "b"), (-54.9, -80.3, "b"),
    (-47.5, -93.5, "b"), (-38.3, -92.5, "b"), (-37.0, -98.5, "b"), (-33.6, -67.4, "n"), (-31.3, -39.4, "b"),
    (-34.0, -24.2, "b"), (-42.7, -20.0, "b"), (-19.0, -79.9, "b"), (-9.0, -79.5, "b"), (-2.3, -80.1, "b"),
    (-27.6, -101.1, "b"), (39.4, -56.1, "b"), (38.9, 57.5, "b"), (41.8, 39.3, "b"), (-40.7, 71.1, "p"),
    (-40.7, 90.2, "b"), (-39.5, 97.4, "b"), (-38.4, 109.7, "b"), (-35.3, 120.1, "b")]
QUEEN_ANNE = (0.0, 113.0)          # way/629776387, railing r 3.7 m
PAULS_CROSS = (-44.8, -47.3)       # node/1163955070


def blob(cx, cy, cz, r, flatk, col, seed, seg=7, rings=4):
    m = sphere(r, col, seg, rings).S(1, flatk, 1)
    crumple(m, r * 0.3, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flatk

    def shade(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flatk + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(shade)


def limb(p0, p1, r0, r1, col, seg=5, bend=0.0, n=2):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    pts = [p0 + (p1 - p0) * t + np.array([0, bend * math.sin(math.pi * t), 0]) for t in np.linspace(0, 1, n + 1)]
    return [tube([pts[k], pts[k + 1]], r0 + (r1 - r0) * (k + 0.5) / n, col, seg) for k in range(n)]


def broadleaf(x, z, y, h, crown, seed):
    """A London plane: a mottled trunk, a few big boughs and a broad, rounded crown of clumps."""
    rr = np.random.default_rng(seed)
    BK = (0.56, 0.53, 0.45)
    FOL = (0.26, 0.40, 0.16) if rr.random() < 0.6 else (0.30, 0.43, 0.18)
    fork = (x + rr.normal(0, 0.2), y + h * 0.36, z + rr.normal(0, 0.2))
    out = limb((x, y, z), fork, 0.3 + 0.012 * h, 0.26, BK, 6)
    cy, ry, rxz = y + h * 0.64, h * 0.3, crown / 2
    tops = []
    for j in range(4):
        a = j * math.pi / 2 + rr.normal(0, 0.3)
        tip = (x + rxz * 0.45 * math.cos(a), y + h * (0.62 + 0.1 * rr.random()), z + rxz * 0.45 * math.sin(a))
        out += limb(fork, tip, 0.2, 0.1, BK, 5, n=1)
        tops.append(tip)
    for k in range(12):
        u = rr.normal(size=3); u /= np.linalg.norm(u)
        u[1] = abs(u[1]) * 0.8 - 0.15
        f = 0.55 + 0.35 * rr.random()
        out.append(blob(x + u[0] * rxz * f, cy + u[1] * ry * f, z + u[2] * rxz * f, crown * (0.2 + 0.07 * rr.random()), 0.8, FOL, seed + k))
    out.append(blob(x, y + h * 0.86, z, crown * 0.24, 0.75, FOL, seed + 99))
    return out


def conifer(x, z, y, h, crown, seed):
    rr = np.random.default_rng(seed)
    BK = (0.38, 0.30, 0.24); FOL = (0.17, 0.29, 0.17)
    out = limb((x, y, z), (x, y + h * 0.85, z), 0.4, 0.15, BK, 6, n=2)
    for k in range(9):
        t = 0.3 + 0.62 * k / 8
        R = crown / 2 * (1.05 - t) * 1.2
        a = k * 2.2
        out.append(blob(x + 0.3 * R * math.cos(a), y + h * t, z + 0.3 * R * math.sin(a), max(0.8, R), 0.55, FOL, seed + k))
    out.append(blob(x, y + h * 0.95, z, 0.7, 1.3, FOL, seed + 50))
    return out


def railing_line(pts, y0=0.0, h=1.7, pitch=0.45, c=IRON, tips=None):
    out = []
    for p, q in zip(pts, pts[1:]):
        out.append(obox(p, q, y0, y0 + 0.45, 0.45, STONE_D))
        out.append(obox(p, q, y0 + 0.6, y0 + 0.66, 0.05, c))
        out.append(obox(p, q, y0 + h - 0.1, y0 + h - 0.04, 0.05, c))
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        n = max(1, int(L / pitch))
        for k in range(n):
            x = p[0] + (q[0] - p[0]) * k / n
            z = p[1] + (q[1] - p[1]) * k / n
            out.append(cyl(0.03, 0.03, h - 0.45, c, 3, caps=False).T(x, y0 + 0.45, z))
            if tips is not None and k % 2 == 0:
                out.append(cyl(0.06, 0.0, 0.2, tips, 3).T(x, y0 + h, z))
    return out


def churchyard():
    out = []
    P = ccw(PRECINCT)
    out.append(extrude(P, -1.5, 0.0, STONE_D, top_c=PAVE))
    for k, L in enumerate(LAWNS):
        g = cap(ccw(L), 0.05, GRASS)
        out.append(g.paint(lambda v: np.clip(np.outer(0.9 + 0.2 * fbm(v, 0.08, 31 + k, 2), GRASS), 0, 1)))
    for L in FLOWERBEDS:
        out.append(cap(ccw(L), 0.07, (0.36, 0.42, 0.20)))
    # the paved forecourt: a band of darker setts round the west steps
    out.append(cap([(-26.0, 85.0), (26.0, 85.0), (26.0, 101.0), (-26.0, 101.0)], 0.02, PAVE_D))
    out += railing_line(RAILING)
    # Queen Anne (Francis Bird 1712, copy 1886): railing, pedestal, four seated figures, the queen facing west
    qx, qz = QUEEN_ANNE
    ring = [(qx + 3.7 * math.cos(a), qz + 3.7 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)]
    out += railing_line(ring, 0.0, 1.8, 0.3, (0.86, 0.85, 0.80), GILT)
    out.append(cyl(2.9, 2.9, 0.6, STONE_L, 8).R(0, math.pi / 8, 0).T(qx, 0.0, qz))
    out.append(B(qx - 1.9, qx + 1.9, 0.6, 1.4, qz - 1.9, qz + 1.9, MARBLE))
    out.append(B(qx - 1.0, qx + 1.0, 1.4, 4.4, qz - 1.0, qz + 1.0, MARBLE))
    out.append(B(qx - 1.2, qx + 1.2, 4.4, 4.8, qz - 1.2, qz + 1.2, MARBLE))
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        f = seated(1.9, MARBLE)
        out.append(rot_y(f, a, qx + 1.75 * math.cos(a), qz + 1.75 * math.sin(a)).T(0, 1.4, 0))
    out.append(figure(2.6, MARBLE, 1).T(qx, 4.8, qz))
    out.append(cyl(0.05, 0.05, 1.6, GILT, 4).T(qx + 0.5, 5.6, qz + 0.3))
    # St Paul's Cross (1910): steps, pedestal, Doric column and the gilded statue of St Paul
    px, pz = PAULS_CROSS
    for k, (r, h) in enumerate(((2.6, 0.3), (2.2, 0.6), (1.8, 0.9))):
        out.append(cyl(r, r, h, STONE_L, 8).R(0, math.pi / 8, 0).T(px, 0.0, pz))
    out.append(B(px - 1.1, px + 1.1, 0.9, 4.2, pz - 1.1, pz + 1.1, STONE_L))
    out.append(B(px - 1.25, px + 1.25, 4.2, 4.6, pz - 1.25, pz + 1.25, STONE_L))
    out.append(cyl(0.6, 0.48, 7.4, STONE_L, 12).T(px, 4.6, pz))
    out.append(B(px - 0.8, px + 0.8, 12.0, 12.5, pz - 0.8, pz + 0.8, STONE_L))
    out.append(rot_y(figure(2.4, GILT, 1), math.pi / 2, px, pz).T(0, 12.5, 0))
    # trees
    for i, (x, z, kind) in enumerate(TREES):
        if not pip(x, z, P):
            continue
        rr = np.random.default_rng(900 + i)
        if kind == "n":
            out += conifer(x, z, 0.0, 12.0, 6.5, 900 + 13 * i)
        else:
            h = 20.0 if kind == "p" else 12.0 + 6.0 * rr.random()
            out += broadleaf(x, z, 0.0, h, h * (0.62 + 0.12 * rr.random()), 900 + 13 * i)
    return merge(out)


# ── Build ────────────────────────────────────────────────────────────────────
def build():
    return [("body", body()), ("roofs", roofs()), ("dome", dome()),
            ("west_front", merge([tower(1), tower(-1), portico()])),
            ("porches", merge([porch(1), porch(-1)])), ("churchyard", churchyard())]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q173882"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, m in parts:
        if name != "churchyard":
            k = 0.95 + 0.05 * fbm(m.v, 0.06, 11, 2)
            m.c = np.clip(m.c * k[:, None], 0, 1)
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.88)
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"{tris} triangles, {size / 1e6:.2f} MB, x {lo[0]:.1f}..{hi[0]:.1f} y {lo[1]:.1f}..{hi[1]:.1f} z {lo[2]:.1f}..{hi[2]:.1f}")
    for name, m in parts:
        print(f"  {name}: {len(m.f)}")
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
