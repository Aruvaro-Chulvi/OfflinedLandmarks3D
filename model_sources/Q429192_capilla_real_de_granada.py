"""
Capilla Real de Granada (Q429192), the Royal Chapel of the Catholic Monarchs, Granada (Spain) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the burial chapel of Isabel I and Fernando II, late Gothic (Isabelline), by Enrique Egas (died 1534),
1505–1517, with Juan Gil de Hontañón, Juan de Badajoz the Elder and Lorenzo Vázquez. Public domain.

What is modelled (the OpenStreetMap element relation 20774141, which holds the chapel and its sacristy):
- The chapel: the nave with the crossing (the transept arms, north against the cathedral and south towards the
  forecourt) and the head, its walls with the pinnacled buttresses, the pointed windows, the openwork cresting along
  the top and the tiled hipped roofs.
- The side chapels along the south of the nave, lower, with their own cresting and pinnacles, and in their wall the
  Gothic portal on the little forecourt beside the Lonja (Enrique Egas, 1517: the frontispiece with its statues and
  arms under a small tiled canopy).
- The old sacristy (the museum) on Calle Oficios, with its buttresses, pinnacles and hipped roof; the stair turret
  with its tall pinnacle on its west corner; the little patio between it and the nave.
- Not modelled: the Lonja (way 1524283511, mapped as a separate building in OpenStreetMap, so left to the map), the
  cathedral and the Sagrario (their own elements), interiors, sculpture detail.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 20774141 (outer way 152363088, patio way 1524283521) and its roof parts (ways
  1527514437–1527514441), in model x/z for heading 137.2° (python tools/osm.py relation 20774141 --origin
  37.17630,-3.59862 --heading 137.2) (© OpenStreetMap contributors, ODbL). The walls shared with the cathedral
  (way 124069145), the Lonja and the building to the north-east are the very same OSM nodes, so the neighbours fit.
- Heights: OSM height 25 m; the rest measured on Wikimedia Commons photographs scaled by the OSM widths (±10 %):
  nave walls 21.5 m to the cornice, cresting to 22.7 m, buttress pinnacles to 26.5 m, roof ridge 25 m; side chapels
  12.5 m (cresting to 13.4 m); sacristy 14 m (roof ridge 18 m); portal 9.6 m.
- Ground: IGN MDT05: y = 0 is the forecourt in front of the portal (684.3 m); the ground rises to 685.6 m at the
  north-east end; the walls go 3 m below y = 0.

Axes (docs/MODEL_SPEC.md): +Y up, the Calle Oficios side (forecourt, portal, sacristy) faces +Z (heading 137.2°),
+X points to 47.2° (north-east, the head of the chapel). Origin at 37.17630, -3.59862 (the stop of the guided
tour), inside the nave.

    python model_sources/Q429192_capilla_real_de_granada.py   -> models/Q429192/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, extrude, cap, triangulate, ring_area, write_glb  # noqa: E402

rng = np.random.default_rng(1505)

STONE = (0.83, 0.77, 0.64)       # the cream sandstone of the chapel
STONE_L = (0.89, 0.85, 0.75)     # cresting, pinnacles, portal
STONE_D = (0.70, 0.64, 0.53)
TILE = (0.58, 0.45, 0.37)
LEAD = (0.47, 0.48, 0.49)
DARK = (0.11, 0.10, 0.10)
GLASS = (0.17, 0.18, 0.20)
WOOD = (0.30, 0.19, 0.12)
PAVE = (0.62, 0.60, 0.56)
FOUND = -3.0

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes (heading 137.2°) ──────
OUTER = [(-28.85, 5.97), (-28.89, 1.7), (-29.02, -13.11), (-1.17, -13.23), (-1.21, -17.07), (9.7, -17.21),
         (9.92, -16.51), (10.8, -16.37), (10.76, -14.56), (18.02, -14.74), (20.16, -13.3), (20.84, -10.22),
         (21.39, 0.66), (21.39, 1.89), (21.39, 6.3), (21.39, 6.89), (21.38, 12.37), (21.39, 13.36), (21.38, 17.92),
         (21.38, 19.55), (21.37, 21.14), (-2.4, 21.04), (-2.39, 19.42), (-4.74, 19.48), (-4.8, 17.17),
         (-2.37, 17.11), (-2.66, 8.78), (-19.25, 9.05), (-19.34, 5.8), (-22.53, 5.91)]
PATIO = [(7.97, 6.29), (14.09, 6.26), (14.04, 1.88), (7.87, 1.83)]
NAVE = [(-28.89, 1.7), (-29.02, -13.11), (-1.17, -13.23), (-1.21, -17.07), (9.7, -17.21), (9.92, -16.51),
        (10.8, -16.37), (10.76, -14.56), (18.02, -14.74), (20.16, -13.3), (20.84, -10.22), (21.39, 0.66),
        (21.39, 1.89), (14.04, 1.88), (7.87, 1.83), (7.97, 6.29), (-2.7, 6.35), (-2.79, 1.41)]
CHAPELS = [(-2.66, 8.78), (-2.7, 6.35), (-2.79, 1.41), (-28.89, 1.7), (-28.85, 5.97), (-22.53, 5.91), (-19.34, 5.8),
           (-19.25, 9.05)]
SACRISTY = [(-2.4, 21.04), (-2.39, 19.42), (-2.37, 17.11), (-2.66, 8.78), (-2.7, 6.35), (7.97, 6.29), (14.09, 6.26),
            (21.39, 6.3), (21.38, 12.37), (21.38, 17.92), (21.37, 21.14)]
P4440 = [(14.09, 6.26), (14.04, 1.88), (21.39, 1.89), (21.39, 6.3)]
TURRET = [(-4.74, 19.48), (-4.8, 17.17), (-2.37, 17.11), (-2.39, 19.42)]
# the neighbours (their walls touch ours): cathedral, Lonja, the building on the north-east
NEIGHBOURS = [
    [(27.71, -14.89), (20.16, -13.3), (18.02, -14.74), (10.76, -14.56), (10.8, -16.37), (9.92, -16.51), (9.7, -17.21),
     (-1.21, -17.07), (-1.17, -13.23), (-29.02, -13.11), (-37.26, -13.07), (-77.16, -12.64), (-78.24, -77.14),
     (-17.12, -87.02), (47.26, -48.15), (30.7, -16.75)],
    [(-22.53, 5.91), (-22.41, 12.9), (-22.28, 20.13), (-22.23, 23.08), (-36.9, 23.42), (-37.26, -13.07),
     (-29.02, -13.11), (-28.89, 1.7), (-28.85, 5.97)],
    [(20.84, -10.22), (20.16, -13.3), (27.71, -14.89), (43.16, -9.84), (59.95, -3.82), (53.56, 14.63), (28.22, 6.42),
     (29.61, 2.35), (21.39, 0.66)],
]

Y_NAVE, Y_CHAP, Y_SAC, Y_RIDGE = 21.5, 12.5, 14.0, 25.0
BUTT_X = [-22.0, -15.0, -8.2]                      # buttresses between the four bays west of the crossing
TR = (-1.2, 10.8)                                  # the crossing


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


def obox(p, q, y0, y1, w, c, shift=0.0):
    """A box along the segment p→q (plan), w thick, from y0 to y1, moved by shift along its left normal."""
    (x0, z0), (x1, z1) = p, q
    L = math.hypot(x1 - x0, z1 - z0)
    a = math.atan2(-(z1 - z0), x1 - x0)
    nx, nz = (z1 - z0) / L, -(x1 - x0) / L
    return box(L, y1 - y0, w, c).R(0, a, 0).T((x0 + x1) / 2 + nx * shift, y0, (z0 + z1) / 2 + nz * shift)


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


def edges(ring, min_len=0.0, own=True):
    """(p, q, outward normal, exterior?) for the sides of a ring; exterior = no neighbour building against it (nor,
    with own, another body of the chapel)."""
    R = ccw(ring)
    out = []
    for i in range(len(R)):
        p, q = R[i], R[(i + 1) % len(R)]
        L = math.dist(p, q)
        if L < min_len or L < 1e-6:
            continue
        n = ((q[1] - p[1]) / L, -(q[0] - p[0]) / L)
        probes = [((p[0] + q[0]) / 2 + n[0] * 0.6, (p[1] + q[1]) / 2 + n[1] * 0.6)]
        for a in (p, q):                                # the ends too: a cornice must not run into a neighbour
            b = (q if a is p else p)
            k = 0.2 / L
            probes.append((a[0] + (b[0] - a[0]) * k + n[0] * 0.7, a[1] + (b[1] - a[1]) * k + n[1] * 0.7))
        ext = not any(inside(m, N) for m in probes for N in NEIGHBOURS) and not (own and inside(probes[0], OUTER))
        out.append((p, q, n, ext))
    return out


def fr(p, n):
    nn = np.array([n[0], 0.0, n[1]], float)
    nn /= np.linalg.norm(nn)
    return np.array([p[0], 0.0, p[1]], float), np.array([nn[2], 0.0, -nn[0]]), nn


def efr(p, q, hint):
    """A wall frame on the side p→q: origin p, u along the side, the normal outwards (towards hint)."""
    d = np.array([q[0] - p[0], 0.0, q[1] - p[1]])
    t = d / np.linalg.norm(d)
    n = np.array([-t[2], 0.0, t[0]])
    if n[0] * hint[0] + n[2] * hint[1] < 0:
        n = -n
    return np.array([p[0], 0.0, p[1]], float), t, n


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


def lancet_on(F, s, y0, w, h, eps, c, sharp=0.75, seg=4):
    R = sharp * w
    rise = math.sqrt(max(R * R - (R - w / 2) ** 2, 0.0))
    ys = y0 + h - rise
    cr = s + w / 2 - R
    amax = math.acos(max(-1.0, min(1.0, (s - cr) / R)))
    right = [(cr + R * math.cos(a), ys + R * math.sin(a)) for a in np.linspace(0, amax, seg + 1)]
    left = [(2 * s - u, v) for u, v in right[::-1]]
    return poly_on(F, [(s - w / 2, y0), (s + w / 2, y0)] + right + left[1:], eps, c)


def round_on(F, s, y0, w, h, eps, c, seg=8):
    ys = y0 + h - w / 2
    arc = [(s + w / 2 * math.cos(a), ys + w / 2 * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    return poly_on(F, [(s - w / 2, y0), (s + w / 2, y0)] + arc, eps, c)


def tent_roof(ring, ra, rb, y0, y1, c):
    """A hipped roof over an outline: every eave point rises to its nearest point on the ridge ra-rb."""
    R = ccw(ring)
    a, b = np.asarray(ra, float), np.asarray(rb, float)
    ab = b - a
    L2 = float(np.dot(ab, ab)) or 1.0

    def top(p):
        t = np.clip(np.dot(np.asarray(p) - a, ab) / L2, 0, 1)
        q = a + t * ab
        return (q[0], y1, q[1])
    V, f = [], []
    for i in range(len(R)):
        p, q = R[i], R[(i + 1) % len(R)]
        o = len(V)
        V += [(p[0], y0, p[1]), (q[0], y0, q[1]), top(q), top(p)]
        f += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    return Mesh(V, f, c)


def pinnacle(x, z, y0, h, r, c=STONE_L, seg=4, rot=math.pi / 4):
    """A Gothic pinnacle: a shaft with a little gable ring, a spirelet with crockets and a finial."""
    ms = [cyl(r, r, h * 0.35, c, seg=seg).R(0, rot, 0).T(x, y0, z),
          cyl(r * 1.18, r * 1.18, h * 0.04, c, seg=seg).R(0, rot, 0).T(x, y0 + h * 0.33, z),
          cyl(r, 0.03, h * 0.65, c, seg=seg).R(0, rot, 0).T(x, y0 + h * 0.35, z)]
    for j, t in enumerate((0.48, 0.68)):
        for k in range(seg):
            a = rot + 2 * math.pi * (k + 0.5 * j) / seg
            rr = r * (1.0 - (t - 0.35) / 0.65) + 0.1
            ms.append(cyl(0.09 * r / 0.3, 0.01, h * 0.1, c, seg=3).T(x + math.cos(a) * rr, y0 + h * t, z + math.sin(a) * rr))
    ms.append(sphere(r * 0.25, c, 5, 3).T(x, y0 + h * 0.98, z))
    return merge(ms)


def cresting(p, q, y, n, c=STONE_L, w=0.3, h=0.75, pitch=0.8, spike=0.5, inset=0.18):
    """The openwork Isabelline cresting: a pierced band (ring of letters F and Y) with fleurons, set in from the face."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.linalg.norm(q - p))
    k = max(1, int(L / pitch))
    ms = [obox(p, q, y, y + 0.12, w, c, -inset)]
    ms.append(obox(p, q, y + h - 0.1, y + h, w, c, -inset))
    off = np.array(n) * (-inset)
    for i in range(k):                                       # the piers of the openwork band and the fleurons on top
        t = (i + 0.5) / k
        x, z = p + (q - p) * t + off
        ms.append(cyl(0.11, 0.11, h - 0.2, c, seg=4).R(0, math.pi / 4, 0).T(x, y + 0.1, z))
        ms.append(cyl(0.17, 0.02, spike, c, seg=4).R(0, math.pi / 4, 0).T(x, y + h, z))
    return merge(ms)


# ── The chapel ───────────────────────────────────────────────────────────────
def chapel():
    S, D = [], []
    # walls of the four bodies
    S.append(extrude(NAVE, FOUND, Y_NAVE, tone(STONE), top_c=LEAD))
    S.append(extrude(CHAPELS, FOUND, Y_CHAP, tone(STONE, 0.99), top_c=LEAD))
    S.append(extrude(SACRISTY, FOUND, Y_SAC, tone(STONE, 0.98), top_c=TILE))
    S.append(extrude(P4440, FOUND, Y_SAC - 0.5, tone(STONE, 0.98), top_c=LEAD))
    S.append(extrude(TURRET, FOUND, 17.2, tone(STONE, 1.01)))
    S.append(cap(PATIO, 0.02, PAVE))                                       # the patio floor
    # roofs: the nave and head, the two arms of the transept, the sacristy
    S.append(tent_roof([(-28.85, -13.08), (20.1, -13.08), (20.1, 1.75), (-28.85, 1.75)], (-21.5, -5.65), (12.7, -5.65),
                       Y_NAVE, Y_RIDGE, tone(TILE)))
    S.append(tent_roof([(-1.1, -17.0), (9.6, -17.0), (9.6, -5.65), (-1.1, -5.65)], (4.25, -11.7), (4.25, -5.65),
                       Y_NAVE, Y_RIDGE, tone(TILE, 0.97)))
    S.append(tent_roof([(-2.6, -5.65), (7.85, -5.65), (7.85, 6.25), (-2.6, 6.25)], (2.6, -5.65), (2.6, 1.0),
                       Y_NAVE, Y_RIDGE, tone(TILE, 0.97)))
    S.append(tent_roof([(-2.3, 6.4), (21.3, 6.4), (21.3, 21.0), (-2.3, 21.0)], (5.0, 13.7), (14.0, 13.7),
                       Y_SAC, Y_SAC + 4.0, tone(TILE, 0.95)))
    # cornices (only on the faces that are not against a neighbour) and the cresting all along the tops
    for ring, y, big in ((NAVE, Y_NAVE, True), (CHAPELS, Y_CHAP, False), (SACRISTY, Y_SAC, False), (P4440, Y_SAC - 0.5, False)):
        for p, q, n, ext in edges(ring, 0.8, own=not big):
            if ext:
                D.append(obox(*shrink(p, q, 0.3), y - 0.7, y - 0.1, 0.5, tone(STONE_L), 0.25))     # moulded cornice
                D.append(obox(p, q, y - 3.2, y - 2.6, 0.24, tone(STONE_L, 0.97), 0.12))  # the band of the inscription
            if ring is SACRISTY and not ext:
                continue
            if math.dist(p, q) > 1.5 and (ext or y > 16):
                D.append(cresting(p, q, y, n, w=0.3, h=1.2 if big else 0.85, pitch=0.85 if big else 0.75,
                                  spike=0.65 if big else 0.5))
    # plinth
    for ring in (NAVE, CHAPELS, SACRISTY):
        for p, q, n, ext in edges(ring, 0.8):
            if ext:
                D.append(obox(*shrink(p, q, 0.3), FOUND, 0.9, 0.3, tone(STONE_D), 0.15))
    return S, D


def buttresses():
    D = []
    # on the nave: both long sides of the four western bays, the crossing corners, the head
    tops = []
    for x in BUTT_X + [-28.2]:
        tops.append((x, 1.0))                                   # south, rising from the side chapels
        tops.append((x, -12.5))                                 # north, over the cathedral chapels
    tops += [(-0.6, -16.4), (9.9, -15.8), (-2.1, 5.7), (7.3, 5.7), (19.6, -12.2), (20.4, -5.0), (20.7, 1.2),
             (14.6, -14.0)]
    for x, z in tops:
        D.append(B(x - 0.55, x + 0.55, Y_NAVE - 1.0, Y_NAVE + 0.4, z - 0.55, z + 0.55, tone(STONE_L)))
        D.append(pinnacle(x, z, Y_NAVE + 0.4, 4.6, 0.5, tone(STONE_L)))
    # the side chapels: shallow buttresses on the front with pinnacles over the cresting
    for x in BUTT_X:
        zf = 9.05 if x > -19.3 else 5.9
        x = max(x, -21.75)                                      # clear of the Lonja's wall
        D.append(B(x - 0.6, x + 0.6, FOUND, Y_CHAP + 0.3, zf - 0.2, zf + 0.7, tone(STONE)))
        D.append(pinnacle(x, zf + 0.25, Y_CHAP + 0.3, 3.4, 0.42, tone(STONE_L)))
    for x, z in ((-28.2, 5.4), (-21.9, 5.4), (-19.6, 8.7), (-3.0, 8.7)):
        D.append(pinnacle(x, z, Y_CHAP + 0.1, 3.4, 0.42, tone(STONE_L)))
    # the sacristy on Calle Oficios: buttresses with pinnacles
    for x in (3.5, 9.5, 15.5, 21.0):
        x0 = min(x, 20.6)
        D.append(B(x0 - 0.6, x0 + 0.6, FOUND, Y_SAC + 0.3, 21.1, 21.9, tone(STONE)))
        D.append(pinnacle(x0, 21.5, Y_SAC + 0.3, 3.6, 0.45, tone(STONE_L)))
    for z in (11.0, 16.0):
        D.append(B(21.4, 22.2, FOUND, Y_SAC + 0.3, z - 0.6, z + 0.6, tone(STONE)))
        D.append(pinnacle(21.8, z, Y_SAC + 0.3, 3.6, 0.45, tone(STONE_L)))
    # the stair turret on the west corner of the sacristy, with its tall pinnacle
    D.append(B(-4.95, -2.2, 16.9, 17.5, 16.95, 19.65, tone(STONE_L)))
    D.append(pinnacle(-3.57, 18.3, 17.5, 7.5, 0.95, tone(STONE_L)))
    for x, z in ((-4.6, 17.3), (-2.5, 17.3), (-4.6, 19.3), (-2.5, 19.3)):
        D.append(pinnacle(x, z, 17.5, 2.6, 0.25, tone(STONE_L)))
    return D


def windows():
    D = []
    # clerestory of the nave over the side chapels (south), and on the north over the cathedral chapels
    Fs = fr((0.0, 1.75), (0, 1))
    Fn = efr((-29.02, -13.11), (-1.17, -13.23), (0, -1))       # on the walls against the neighbours the frames follow
    for xa, xb in zip([-28.4] + BUTT_X, BUTT_X + [-1.6]):       # the OSM sides exactly, so nothing crosses them
        s = (xa + xb) / 2
        D.append(lancet_on(Fs, s, 14.2, 3.0, 5.6, 0.05, tone(STONE_L, 0.97)))
        D.append(lancet_on(Fs, s, 14.5, 2.3, 4.9, 0.09, GLASS))
        D.append(rect_on(Fs, s, 14.5, 0.14, 3.2, 0.11, STONE_L))
        D.append(lancet_on(Fn, s + 29.02, 17.2, 2.4, 3.6, 0.02, tone(STONE_L, 0.97)))
        D.append(lancet_on(Fn, s + 29.02, 17.4, 1.8, 3.1, 0.04, GLASS))
    # the transept ends and the head
    for F, s, y0, w, h in ((fr((0.0, 6.35), (0, 1)), 2.6, 14.0, 3.6, 6.2),
                           (efr((-1.21, -17.07), (9.7, -17.21), (0, -1)), 5.46, 17.0, 3.0, 3.8),
                           (efr((20.84, -10.22), (21.39, 0.66), (1, 0)), 5.2, 16.2, 3.0, 4.2)):
        D.append(lancet_on(F, s, y0, w, h, 0.02, tone(STONE_L, 0.97)))
        D.append(lancet_on(F, s, y0 + 0.3, w - 0.7, h - 0.6, 0.04, GLASS))
        D.append(rect_on(F, s, y0 + 0.3, 0.14, (h - 0.6) * 0.6, 0.04, STONE_L))
    Fw = efr((-29.02, -13.11), (-28.89, 1.7), (-1, 0))
    D.append(lancet_on(Fw, 7.46, 13.6, 3.2, 5.8, 0.02, tone(STONE_L, 0.97)))
    D.append(lancet_on(Fw, 7.46, 13.9, 2.5, 5.1, 0.04, GLASS))
    # the sacristy windows on Calle Oficios and on the north-east side
    Fo = fr((0.0, 21.12), (0, 1))
    for s in (0.5, 6.5, 12.5, 18.2):
        D.append(lancet_on(Fo, s, 7.8, 1.6, 3.6, 0.05, tone(STONE_L, 0.97)))
        D.append(lancet_on(Fo, s, 8.0, 1.2, 3.2, 0.09, GLASS))
        D.append(rect_on(Fo, s, 2.6, 0.9, 1.4, 0.06, DARK))
    Fe = fr((21.39, 0.0), (1, 0))
    for s in (-13.5, -18.5):
        D.append(lancet_on(Fe, s, 7.8, 1.6, 3.6, 0.05, tone(STONE_L, 0.97)))
        D.append(lancet_on(Fe, s, 8.0, 1.2, 3.2, 0.09, GLASS))
    # the forecourt side of the sacristy (its west face) and the window beside the portal
    Fx = fr((-2.6, 0.0), (-1, 0))
    D.append(lancet_on(Fx, 13.0, 7.6, 1.5, 3.4, 0.05, tone(STONE_L, 0.97)))
    D.append(lancet_on(Fx, 13.0, 7.8, 1.1, 3.0, 0.09, GLASS))
    Fc = fr((0.0, 9.0), (0, 1))
    D.append(lancet_on(Fc, -12.6, 6.0, 2.0, 4.4, 0.05, tone(STONE_L, 0.97)))
    D.append(lancet_on(Fc, -12.6, 6.25, 1.5, 3.9, 0.09, GLASS))
    D.append(rect_on(Fc, -12.6, 6.25, 0.12, 2.2, 0.11, STONE_L))
    D.append(lancet_on(Fc, -16.6, 2.0, 0.7, 1.6, 0.05, DARK))
    return D


def portal():
    """The Gothic portal on the forecourt (Enrique Egas, 1517): a frontispiece with buttress-piers and pinnacles,
    the round-arched door in a moulded arch, statues in niches over it, the arms, and the tiled canopy on top."""
    ms = []
    xc, zf = -7.2, 9.0
    F = fr((0.0, zf), (0, 1))
    u = xc                                                         # this frame's u runs along +x
    ms.append(B(xc - 2.5, xc + 2.5, FOUND, 9.0, zf, zf + 0.55, tone(STONE_L, 0.98)))       # frontispiece
    ms.append(B(xc - 2.7, xc + 2.7, 8.8, 9.2, zf, zf + 0.75, tone(STONE_L, 1.02)))
    for dx in (-2.35, 2.35):                                       # the flanking piers with their pinnacles
        ms.append(B(xc + dx - 0.3, xc + dx + 0.3, FOUND, 8.8, zf + 0.55, zf + 0.95, tone(STONE_L, 1.03)))
        ms.append(pinnacle(xc + dx, zf + 0.75, 8.8, 1.8, 0.24, tone(STONE_L)))
    ms.append(round_on(F, u, 0.0, 3.3, 5.0, 0.58, tone(STONE_L, 1.06), 10))                # the arch mouldings
    ms.append(round_on(F, u, 0.0, 2.6, 4.4, 0.62, WOOD, 10))                                # the door
    ms.append(rect_on(F, u, 0.0, 0.05, 2.8, 0.64, (0.2, 0.12, 0.07)))
    for k, du in enumerate((-1.4, -0.47, 0.47, 1.4)):              # the niches with statues over the door
        ms.append(round_on(F, u + du, 5.6, 0.75, 2.0, 0.57, tone(STONE_D), 6))
        ms.append(cyl(0.2, 0.15, 1.35, tone(STONE_L, 1.05), 6).T(xc + du, 5.7, zf + 0.7))
        ms.append(sphere(0.14, tone(STONE_L, 1.05), 6, 4).T(xc + du, 7.18, zf + 0.7))
    ms.append(rect_on(F, u, 7.8, 1.2, 0.9, 0.6, tone(STONE_L, 1.08)))                     # the arms
    # the little canopy of glazed tiles on wooden brackets
    V = [(xc - 2.9, 9.2, zf + 1.4), (xc + 2.9, 9.2, zf + 1.4), (xc + 2.9, 9.95, zf - 0.05), (xc - 2.9, 9.95, zf - 0.05)]
    ms.append(Mesh(V, [(0, 2, 1), (0, 3, 2)], tone(TILE, 0.9)))
    ms.append(Mesh([(xc - 2.9, 9.2, zf + 1.4), (xc - 2.9, 9.95, zf - 0.05), (xc - 2.9, 9.2, zf - 0.05)], [(0, 1, 2)], WOOD))
    ms.append(Mesh([(xc + 2.9, 9.2, zf + 1.4), (xc + 2.9, 9.2, zf - 0.05), (xc + 2.9, 9.95, zf - 0.05)], [(0, 1, 2)], WOOD))
    ms.append(B(xc - 3.0, xc + 3.0, -0.6, 0.15, zf, zf + 1.6, tone(PAVE)))                 # the step
    return ms


def main():
    out = ROOT / "models" / "Q429192"
    out.mkdir(parents=True, exist_ok=True)
    S, D = chapel()
    D += buttresses() + windows() + portal()
    m = merge(S + D)
    tris, size = write_glb(out / "model.glb", [("capilla_real", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
