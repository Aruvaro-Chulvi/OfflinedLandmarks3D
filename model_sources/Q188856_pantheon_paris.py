"""
Panthéon, Paris (Q188856) — the building and the place du Panthéon around it, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Jacques-Germain Soufflot (designed 1755–1757, works from 1758, died 1780), finished by Jean-Baptiste
Rondelet (died 1829) and Maximilien Brébion (died 1797) in 1790; the 39 windows walled up in 1791 when the church
became the Panthéon; pediment relief by Pierre-Jean David d'Angers (1831–1837, died 1856). Public domain.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 16407465 (outline 112.4 × 84.9 m, long axis 108.3°, so the portico faces 288.3°, down
  the rue Soufflot) and its building:parts: the arms of the Greek cross with their hipped slate roofs (ways
  1200917611/1200917612, walls to 26.4 m, ridge 32.4 m), the square base of the drum (1458108718, to 35 m), the
  podium of the colonnade (1200917616, 35–37 m), the 32 columns of the colonnade mapped one by one (1458108719…51,
  r 16.05 m round the centre, 37–48 m), the attic of the drum (1458108720), the dome (1200917615, Ø ~25 m,
  to 74.5 m) and the lantern (1200917614), the portico columns (1458328815…30), the portico floor (1458800705,
  1.8 m), the pediment (1458108752, to 31 m), the transept gables (1459051946/47, to 29.9 m), the rear gable
  (1459134828, 28.4 m), the two little towers of the chevet (1459051948/49, 27.1 m), the low rear annex
  (1202493344, 10.7 m) and the terraces at 19.5 m (1459623251…60). Drawn symmetric about the axis (OSM is within
  ±0.5 m of symmetric); the small steps of the outline under 1 m are left out.
- The place: OpenStreetMap ways 36729757 (Place du Panthéon, the wedge that opens on the rue Soufflot),
  36729758/36729759/36729760/75072630/75072635 (the paved place round the building) and 75072636 (the iron railing
  round the parvis); the statues of Corneille and Rousseau (nodes 4547863835 and 5362078866).
- Heights (y = 0 = the place at the foot of the portico steps): portico floor 1.8 m (OSM), Corinthian columns
  1.8–20.4 m, entablature to 23.6 m, pediment apex 31.0 m (OSM 31; 29.8 m measured on «Paris 75005 Place du Panthéon
  20161111 Panthéon facade west.jpg» from the 41.4 m between the outer columns, with perspective). Body: walls with the
  frieze of garlands to 18.0 m, cornice to 19.5 m (the OSM terraces), balustrade to 20.9 m. Drum and dome measured
  on «Le tambour et le dôme du Panthéon, Paris 2021.jpg» (telephoto, side view) scaled by the 33.4 m across the
  mapped colonnade: columns 37–48 m (OSM 37–48), entablature to 50.6 m, balustrade to 52.2 m, attic with its
  windows to 59.8 m, dome to 72.8 m, lantern to 80.8 m, its cupola to 83.6 m, ball and cross to 89.5 m. Wikipedia
  gives the Panthéon «83 m» high: that is about the top of the lantern; the cross on top brings it to ~89–90 m
  (OSM: 90 m), which the photo confirms.
Colours: the pale limestone (Bagneux, Conflans) of the walls, the slate of the hipped roofs, lead for the dome,
the lantern and the portico roof, zinc for the terraces, grey setts for the place, black iron for the railing.

Axes (docs/MODEL_SPEC.md): +Y up, the portico faces +Z (288.3°, west-north-west), +X points to 198.3°. Origin on
the ground at the centre of the dome (the centre of the circle of the 32 mapped colonnade columns).

    python model_sources/Q188856_pantheon_paris.py   -> models/Q188856/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, extrude, walls, cap, offset, fbm, write_glb  # noqa: E402

rng = np.random.default_rng(1790)

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = (0.86, 0.82, 0.72)           # limestone walls
STONE_L = (0.91, 0.88, 0.80)         # cornices, columns, balustrades
STONE_D = (0.74, 0.70, 0.62)         # plinths, steps
CARVE = (0.93, 0.91, 0.85)           # reliefs, statues
SLATE = (0.33, 0.36, 0.40)
LEAD = (0.55, 0.58, 0.60)
LEAD_D = (0.46, 0.49, 0.52)
ZINC = (0.60, 0.61, 0.61)
DARK = (0.10, 0.10, 0.11)
BRONZE = (0.26, 0.25, 0.20)
GILT = (0.66, 0.54, 0.26)
IRON = (0.08, 0.08, 0.09)
SETT = (0.50, 0.48, 0.45)            # setts of the place
PAVE = (0.68, 0.65, 0.59)            # the parvis inside the railing

FOUND = -3.0
Y_FRIEZE, Y_COR, Y_TERR = 15.8, 18.0, 19.5      # body: frieze, cornice, terrace
Y_ARM, Y_ARM_COR, Y_RIDGE = 25.0, 26.4, 32.4    # arms of the cross
Y_PORT, Y_CAPT, Y_ENT = 1.8, 20.4, 23.6          # portico floor, top of the columns, top of the entablature
Y_PED = 31.0


def tint(c, k=0.012):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg).T(0, r, 0)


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


def orient_out(m):
    """Flip every face whose normal points towards the centre of the (convex) mesh."""
    ctr = m.v.mean(0)
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    bad = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - ctr) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def sym(half):
    """A ring symmetric about x = 0 from its half x >= 0, given from the front (z max) round to the back."""
    return [(-x, z) for x, z in reversed(half)] + [(x, z) for x, z in half if x != 0.0] if False else \
        half + [(-x, z) for x, z in reversed(half) if x != 0.0]


def figure(h, c=CARVE, arm=1, depth=1.0):
    """A stylised standing figure (robe, head, an arm) on y = 0, facing +z; depth < 1 flattens it into a relief."""
    prof = [(0.19 * h, 0), (0.17 * h, 0.35 * h), (0.14 * h, 0.6 * h), (0.15 * h, 0.74 * h), (0.06 * h, 0.8 * h), (0, 0.81 * h)]
    out = [lathe(prof, c, 7), sphere(0.075 * h, c, 6, 3).T(0, 0.81 * h, 0)]
    out.append(tube([(arm * 0.09 * h, 0.7 * h, 0), (arm * 0.22 * h, 0.72 * h, 0.06 * h)], 0.035 * h, c, 5))
    return merge(out).S(1, 1, depth)


# ── Plan (OpenStreetMap way 16407465, symmetrised, model axes) ───────────────
BODY_HALF = [(0.0, 45.4), (17.2, 45.4), (17.2, 39.4), (19.0, 39.4), (19.0, 33.7), (17.9, 33.7), (17.9, 20.5),
             (20.8, 17.8), (34.8, 17.8), (34.8, 18.9), (39.5, 18.9), (39.5, 10.1), (42.4, 10.1), (42.4, -10.2),
             (39.5, -10.2), (39.5, -19.1), (34.8, -19.1), (34.8, -18.0), (20.7, -18.0), (18.0, -20.8),
             (18.0, -34.0), (25.6, -34.0), (25.6, -43.8), (0.0, -43.8)]
BODY = sym(BODY_HALF)
NAVE = (12.3, -44.1, 45.4)              # half width, z0, z1
TRANSEPT = (34.8, -12.2, 11.5)          # half length, z0, z1
DRUM_BASE = sym([(0.0, 17.3), (12.0, 17.3), (17.3, 12.0), (17.3, -12.0), (12.0, -17.3), (0.0, -17.3)])
PORTICO_COLS = [(-16.9, 59.6), (-10.7, 59.6), (-3.5, 59.6), (3.5, 59.6), (10.4, 59.6), (16.7, 59.6),
                (-19.6, 56.6), (-16.8, 56.6), (-10.5, 56.6), (10.5, 56.6), (16.8, 56.6), (19.6, 56.6),
                (-19.6, 50.8), (-16.8, 50.8), (16.8, 50.8), (19.6, 50.8),
                # six more of the 22 (not in OSM): the corner groups against the wall, the middle of the 2nd row
                (-19.6, 47.2), (-16.8, 47.2), (16.8, 47.2), (19.6, 47.2), (-3.5, 56.6), (3.5, 56.6)]

# the place (OSM ways 36729757 … 75072636), in model axes
PLACE = [(4.3, 119.9), (38.3, 86.0), (38.2, 81.1), (39.4, 80.3), (41.2, 79.1), (41.8, 76.2), (49.8, 74.8),
         (52.2, 73.6), (53.8, 72.1), (55.2, 69.1), (55.6, 26.3), (52.3, 22.9), (52.3, -23.7), (54.6, -26.0),
         (54.9, -61.1), (41.7, -61.1), (41.2, -62.2), (40.6, -62.9), (39.8, -63.3), (-40.3, -63.2), (-41.2, -62.9),
         (-42.0, -62.1), (-42.8, -60.4), (-55.6, -60.1), (-54.9, -26.0), (-53.8, -23.4), (-53.7, 23.1),
         (-57.7, 26.4), (-58.3, 61.1), (-58.1, 65.3), (-55.8, 69.3), (-53.3, 71.5), (-43.1, 79.6), (-40.9, 81.1),
         (-39.9, 82.3), (-39.1, 86.0), (-4.7, 119.8)]
FENCE = [(37.9, 74.1), (37.7, 21.3), (48.3, 21.2), (48.2, -21.8), (37.6, -21.8), (37.6, -59.5), (-38.1, -59.3),
         (-38.0, -21.6), (-48.7, -21.5), (-48.7, 21.4), (-38.0, 21.5), (-38.1, 74.1)]
STATUES = [(-47.8, 42.4), (46.7, 41.9)]          # Corneille (north side), Rousseau (south side)


# ── Balustrades ──────────────────────────────────────────────────────────────
def balustrade(p, q, y0, h=1.4, w=0.42, pitch=0.42, c=STONE_L):
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    if L < 0.8:
        return []
    out = [obox(p, q, y0, y0 + 0.2, w + 0.06, c), obox(p, q, y0 + h - 0.2, y0 + h, w + 0.1, c)]
    n = max(1, int(L / pitch))
    t = np.array([(q[0] - p[0]) / L, (q[1] - p[1]) / L])
    for i in range(1, n):
        x, z = p[0] + t[0] * L * i / n, p[1] + t[1] * L * i / n
        out.append(cyl(0.12, 0.09, h - 0.4, c, 4, caps=False).T(x, y0 + 0.2, z))
    for e in (p, q):
        out.append(B(e[0] - 0.33, e[0] + 0.33, y0, y0 + h + 0.05, e[1] - 0.33, e[1] + 0.33, c))
    return out


def ring_balustrade(ring, y0, skip=lambda p, q: False, **kw):
    out = []
    for i in range(len(ring)):
        p, q = ring[i], ring[(i + 1) % len(ring)]
        if not skip(p, q):
            out += balustrade(p, q, y0, **kw)
    return out


# ── The body: blind walls, frieze of garlands, cornice, terraces ─────────────
def garlands(ring, y, skip=lambda p, q: False):
    out = []
    P = ring
    area = sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))
    sgn = 1 if area > 0 else -1
    for i in range(len(P)):
        p, q = np.array(P[i]), np.array(P[(i + 1) % len(P)])
        L = float(np.linalg.norm(q - p))
        if L < 4.0 or skip(tuple(p), tuple(q)):
            continue
        t = (q - p) / L
        n = np.array([t[1], -t[0]]) * sgn                      # outward normal (for a counter-clockwise ring)
        k = int(L / 3.2)
        for j in range(k):
            a = p + t * (L * (j + 0.12) / k); b = p + t * (L * (j + 0.88) / k)
            pts = []
            for s in np.linspace(0, 1, 7):
                c = a + (b - a) * s + n * 0.18
                pts.append((c[0], y - 0.9 * math.sin(math.pi * s), c[1]))
            out.append(tube(pts, 0.16, CARVE, 5))
            for e in (a, b):                                   # the knots and hanging ribbons
                c = e + n * 0.18
                out.append(B(c[0] - 0.12, c[0] + 0.12, y - 0.8, y + 0.15, c[1] - 0.12, c[1] + 0.12, CARVE))
    return out


def body():
    out = []
    ring = BODY
    out.append(extrude(ring, FOUND, Y_COR, STONE, top=False))
    out.append(walls(offset(ring, 0.04), Y_FRIEZE, Y_COR - 0.2, tint(STONE_L, 0.005)))
    out.append(extrude(offset(ring, 0.35), FOUND, 1.1, STONE_D))                       # plinth
    out.append(extrude(offset(ring, 0.15), 1.1, 1.4, STONE_D))
    out.append(extrude(offset(ring, 0.35), Y_COR - 0.2, Y_COR + 0.4, STONE_L))         # cornice in two steps
    out.append(extrude(offset(ring, 0.75), Y_COR + 0.4, Y_TERR, STONE_L, top_c=ZINC))
    under_portico = lambda p, q: p[1] > 44 and q[1] > 44                               # noqa: E731
    out += garlands(offset(ring, 0.04), Y_FRIEZE + 1.6)
    out += ring_balustrade(offset(ring, 0.25), Y_TERR, skip=under_portico)
    # the doors on the ends of the transept and in the chevet
    for s in (-1, 1):
        x = s * 42.45
        d = merge([B(-1.6, 1.6, 0.0, 6.5, -0.05, 0.08, BRONZE), B(-2.2, 2.2, 6.5, 7.2, -0.05, 0.35, STONE_L)])
        out.append(rot_y(d, 0.0 if s > 0 else math.pi, x, 0.0))
    out.append(B(-1.4, 1.4, 0.0, 5.0, -51.5, -51.38, BRONZE))
    return merge(out)


def hip(x0, x1, z0, z1, y0, y1, c=SLATE):
    """Hipped roof over a rectangle, the ridge along the longer side."""
    if (x1 - x0) >= (z1 - z0):
        h = (z1 - z0) / 2; zc = (z0 + z1) / 2
        V = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (x0 + h, y1, zc), (x1 - h, y1, zc)]
        F = [(0, 1, 5), (0, 5, 4), (2, 3, 4), (2, 4, 5), (1, 2, 5), (3, 0, 4)]
    else:
        h = (x1 - x0) / 2; xc = (x0 + x1) / 2
        V = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (xc, y1, z0 + h), (xc, y1, z1 - h)]
        F = [(1, 2, 5), (1, 5, 4), (3, 0, 4), (3, 4, 5), (0, 1, 4), (2, 3, 5)]
    m = Mesh(V, F, c)
    return orient_out(m)


def arms():
    out = []
    hw, z0, z1 = NAVE
    hl, t0, t1 = TRANSEPT
    for x0, x1, a, b in ((-hw, hw, z0, z1), (-hl, hl, t0, t1)):
        out.append(B(x0, x1, Y_TERR - 0.5, Y_ARM, a, b, STONE))
        out.append(B(x0 - 0.15, x1 + 0.15, Y_ARM - 1.0, Y_ARM - 0.2, a - 0.15, b + 0.15, tint(STONE_L, 0.005)))
        out.append(B(x0 - 0.5, x1 + 0.5, Y_ARM, Y_ARM_COR, a - 0.5, b + 0.5, STONE_L))
        out.append(B(x0 - 0.3, x1 + 0.3, Y_TERR, Y_TERR + 0.5, a - 0.3, b + 0.3, STONE_D))
        out.append(hip(x0 - 0.4, x1 + 0.4, a - 0.4, b + 0.4, Y_ARM_COR, Y_RIDGE))
    # a few skylights on the slate (seen in the photos), as dark panes on the slopes
    for z in (-34.0, -26.0, 24.0, 32.0):
        for s in (-1, 1):
            m = B(-0.8, 0.8, 0.0, 0.12, -1.0, 1.0, DARK).R(0, 0, s * math.atan2(6.0, 12.7)).T(s * 6.4, 29.4, z)
            out.append(m)
    # transept gables (OSM 1459051946/47): avant-corps 2.9 m deep to 25.7 m and a pediment to 29.9 m
    for s in (-1, 1):
        x0, x1 = sorted((s * 39.5, s * 42.4))
        out.append(B(x0, x1, FOUND, 24.9, -10.2, 10.1, STONE))
        out.append(B(x0 - 0.4, x1 + 0.4, 24.9, 25.7, -10.6, 10.5, STONE_L))
        g = prism([(-10.6, 25.7), (10.5, 25.7), (0.0, 29.9)], -0.4, 3.3, STONE_L).R(0, math.pi / 2, 0)
        g.v[:, 0] = g.v[:, 0] * s + s * 39.1        # local z (−0.4 … 3.3) -> outwards
        if s < 0:
            g.f = g.f[:, ::-1]
        out.append(g)
        out.append(B(x0 - 0.2, x1 + 0.2, 1.4, 2.0, -10.4, 10.3, STONE_D))
    # rear gable of the nave (OSM 1459134828) and the low annex of the chevet (1202493344)
    out.append(B(-9.6, 9.6, FOUND, 23.6, -48.4, -43.0, STONE))
    out.append(B(-10.0, 10.0, 23.6, 24.3, -48.8, -43.0, STONE_L))
    out.append(prism([(-10.0, 24.3), (10.0, 24.3), (0.0, 28.4)], -48.8, -43.0, STONE_L))
    out.append(extrude([(-16.2, -43.8), (16.2, -43.8), (16.2, -51.4), (-16.2, -51.4)], FOUND, 9.2, STONE, top_c=ZINC))
    out.append(extrude([(-16.6, -43.4), (16.6, -43.4), (16.6, -51.8), (-16.6, -51.8)], 9.2, 9.9, STONE_L, top_c=ZINC))
    # the two little towers of the chevet (1459051948/49)
    for s in (-1, 1):
        cx, cz = s * 20.8, -39.0
        out.append(B(cx - 3.9, cx + 3.9, Y_TERR - 0.5, 25.6, cz - 4.0, cz + 4.0, STONE))
        out.append(B(cx - 4.2, cx + 4.2, 25.6, 26.3, cz - 4.3, cz + 4.3, STONE_L))
        out.append(orient_out(Mesh([(cx - 4.0, 26.3, cz - 4.1), (cx + 4.0, 26.3, cz - 4.1), (cx + 4.0, 26.3, cz + 4.1),
                                    (cx - 4.0, 26.3, cz + 4.1), (cx, 27.4, cz)],
                                   [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], ZINC)))
        for k in range(4):                                         # louvred openings
            a = k * math.pi / 2
            w = merge([B(-1.0, 1.0, 21.2, 24.4, -0.05, 0.06, DARK)])
            out.append(rot_y(w, a, cx + 3.92 * math.cos(a), cz + 3.92 * math.sin(a)))
    return merge(out)


# ── The portico ──────────────────────────────────────────────────────────────
def corinthian(x, z, y0, y1, r=0.92):
    h = y1 - y0
    return [B(x - r * 1.3, x + r * 1.3, y0, y0 + 0.4, z - r * 1.3, z + r * 1.3, STONE_L),
            cyl(r * 1.2, r * 1.12, 0.45, STONE_L, 14).T(x, y0 + 0.4, z),
            cyl(r, r * 0.86, h - 3.05, tint(STONE_L, 0.008), 16, caps=False).T(x, y0 + 0.85, z),
            lathe([(r * 0.88, 0), (r * 1.0, 0.8), (r * 1.22, 1.7), (r * 1.32, 1.85), (0, 1.86)], CARVE, 14).T(x, y1 - 2.2, z),
            B(x - r * 1.42, x + r * 1.42, y1 - 0.36, y1, z - r * 1.42, z + r * 1.42, STONE_L)]


INSCRIPTION = "AUX GRANDS HOMMES LA PATRIE RECONNAISSANTE"


def portico():
    out = []
    X0, Z0, Z1 = 21.1, 44.0, 61.0
    # floor and the steps in front (11 steps to the 1.8 m floor)
    out.append(B(-X0, X0, FOUND, Y_PORT, Z0, Z1, STONE_D))
    for k in range(9):
        y1 = Y_PORT - k * 0.2
        out.append(B(-X0 - 0.2, X0 + 0.2, FOUND, y1, Z1, Z1 + 0.6 * (k + 1), tint(STONE_D, 0.01)))
    for x, z in PORTICO_COLS:
        out += corinthian(x, z, Y_PORT, Y_CAPT)
    # antae where the portico meets the body
    for s in (-1, 1):
        x0, x1 = sorted((s * 17.2, s * 21.1))
        out.append(B(x0, x1, Y_PORT, Y_CAPT, Z0, 46.0, STONE))
    # entablature: architrave, frieze with the inscription, cornice
    out.append(B(-X0 + 0.15, X0 - 0.15, Y_CAPT, 21.7, Z0, Z1 - 0.3, STONE_L))
    out.append(B(-X0 + 0.05, X0 - 0.05, 21.7, 22.8, Z0, Z1 - 0.2, tint(STONE_L, 0.004)))
    out.append(B(-X0 - 0.5, X0 + 0.5, 22.8, Y_ENT, Z0, Z1 + 0.5, STONE_L))
    xs = np.linspace(-13.5, 13.5, len(INSCRIPTION))
    for x, ch in zip(xs, INSCRIPTION):
        if ch != " ":
            out.append(B(x - 0.18, x + 0.18, 22.0, 22.5, Z1 - 0.2, Z1 - 0.15, BRONZE))
    # the soffit of the portico, a little lighter, with coffers
    for x in np.arange(-15.0, 15.1, 5.0):
        for z in (49.0, 54.0):
            out.append(B(x - 1.8, x + 1.8, Y_CAPT - 0.12, Y_CAPT, z - 1.8, z + 1.8, STONE_D))
    # pediment: the gable over the portico (lead roof), the tympanum, the raking cornices
    out.append(prism([(-X0 - 0.5, Y_ENT), (X0 + 0.5, Y_ENT), (0.0, Y_PED)], Z0, Z1 - 1.0, LEAD))
    out.append(prism([(-X0, Y_ENT), (X0, Y_ENT), (0.0, Y_PED - 0.6)], Z1 - 1.05, Z1 - 0.3, STONE))
    for s in (-1, 1):
        p0, p1 = (s * (X0 + 0.5), Y_ENT), (0.0, Y_PED + 0.15)
        q0 = (s * (X0 + 0.5 - 2.6), Y_ENT)
        q1 = (0.0, Y_PED - 0.85)
        out.append(prism([p0, p1, q1, q0], Z1 - 1.05, Z1 + 0.5, STONE_L))
    # David d'Angers' relief (1837): La Patrie between Liberty and History, the great men on both sides
    zt = Z1 - 0.3
    out.append(figure(4.6, CARVE, 1, 0.4).T(0.0, Y_ENT + 0.25, zt))
    for s in (-1, 1):
        for i, x in enumerate(np.arange(1.6, 18.6, 1.15)):
            hmax = (Y_PED - 0.9 - Y_ENT) * (1 - (x + 0.6) / X0)
            h = min(3.9, hmax * 0.92)
            if h < 0.8:
                continue
            seated = (i % 3 == 2)
            hh = h * (0.72 if seated else 1.0) * (0.9 + 0.2 * rng.random())
            f = figure(hh, CARVE, s if i % 2 else -s, 0.4).S(0.9 + 0.6 * rng.random(), 1, 1)
            f.R(0, 0, s * 0.08 * rng.normal())
            out.append(f.T(s * (x + 0.25 * rng.normal()), Y_ENT + 0.25, zt))
    out.append(B(-1.2, 1.2, Y_ENT + 0.2, Y_ENT + 0.9, zt - 0.05, zt + 0.25, CARVE))   # the altar before La Patrie
    # the wall behind the columns (the body front at z 45.4): doors and five reliefs
    zw = 45.45
    out.append(B(-2.3, 2.3, Y_PORT, 11.0, zw - 0.1, zw + 0.06, BRONZE))
    out.append(B(-3.0, 3.0, 11.0, 12.0, zw - 0.1, zw + 0.5, STONE_L))
    for s in (-1, 1):
        x = s * 10.4
        out.append(B(x - 1.5, x + 1.5, Y_PORT, 8.6, zw - 0.1, zw + 0.06, BRONZE))
        out.append(B(x - 2.0, x + 2.0, 8.6, 9.4, zw - 0.1, zw + 0.4, STONE_L))
    for x in (-13.8, -6.9, 0.0, 6.9, 13.8):
        out.append(B(x - 2.2, x + 2.2, 12.6, 15.2, zw - 0.1, zw + 0.18, CARVE))
    return merge(out)


# ── Drum, colonnade, dome, lantern ───────────────────────────────────────────
R_COL, R_DRUM, R_ATTIC = 16.05, 13.4, 12.9


def dome():
    out = []
    # the square base with cut corners (OSM 1458108718)
    out.append(extrude(DRUM_BASE, Y_TERR - 0.5, 34.0, STONE))
    out.append(extrude(offset(DRUM_BASE, 0.5), 34.0, 35.0, STONE_L, top_c=ZINC))
    out.append(walls(offset(DRUM_BASE, 0.05), 31.6, 33.6, tint(STONE_L, 0.005)))
    # podium of the colonnade, inner drum with its tall windows
    out.append(cyl(17.7, 17.7, 0.9, STONE_D, 64).T(0, 35.0, 0))
    out.append(cyl(17.4, 17.4, 1.1, STONE_L, 64).T(0, 35.9, 0))
    out.append(cyl(R_DRUM, R_DRUM, 48.0 - 35.0, STONE, 64, caps=False).T(0, 35.0, 0))
    a0 = math.pi / 2 + math.pi / 32                       # columns on both sides of the axis (OSM)
    for k in range(32):
        a = a0 + 2 * math.pi * k / 32
        x, z = R_COL * math.cos(a), R_COL * math.sin(a)
        out += [cyl(0.78, 0.74, 0.5, STONE_L, 10).T(x, 37.0, z),
                cyl(0.62, 0.54, 9.3, tint(STONE_L, 0.008), 10, caps=False).T(x, 37.5, z),
                lathe([(0.55, 0), (0.66, 0.6), (0.82, 1.1), (0.86, 1.2), (0, 1.21)], CARVE, 10).T(x, 46.8, z)]
        if k % 2 == 0:                                    # a window of the inner drum every other bay
            b = a + math.pi / 32
            w = merge([flat([(-1.0, 38.6), (1.0, 38.6), (1.0, 45.6), (-1.0, 45.6)], 0.06, DARK),
                       B(-1.3, 1.3, 45.6, 46.1, -0.1, 0.25, STONE_L)])
            out.append(rot_y(w, b, R_DRUM * math.cos(b), R_DRUM * math.sin(b)))
    # entablature and balustrade of the colonnade
    out.append(cyl(16.95, 16.95, 1.4, STONE_L, 64).T(0, 48.0, 0))
    out.append(cyl(17.05, 17.05, 0.6, tint(STONE_L, 0.004), 64, caps=False).T(0, 49.4, 0))
    out.append(cyl(17.55, 17.55, 0.6, STONE_L, 64).T(0, 50.0, 0))
    n = 220
    for k in range(n):
        a = 2 * math.pi * k / n
        out.append(cyl(0.12, 0.09, 1.0, STONE_L, 4, caps=False).T(17.0 * math.cos(a), 50.8, 17.0 * math.sin(a)))
    out.append(cyl(17.0, 17.0, 0.2, STONE_L, 64, caps=False).T(0, 50.6, 0))
    out.append(lathe([(16.75, 0), (17.25, 0), (17.25, 0.25), (16.75, 0.25), (16.75, 0)], STONE_L, 64).T(0, 51.8, 0))
    for k in range(32):
        a = a0 + 2 * math.pi * k / 32
        x, z = 17.0 * math.cos(a), 17.0 * math.sin(a)
        out.append(B(x - 0.35, x + 0.35, 50.6, 52.15, z - 0.35, z + 0.35, STONE_L))
    # attic of the drum with its arched windows, cornice
    out.append(cyl(R_ATTIC, R_ATTIC, 58.8 - 50.6, STONE, 64, caps=False).T(0, 50.6, 0))
    out.append(cyl(R_ATTIC + 0.25, R_ATTIC + 0.25, 0.5, STONE_L, 64, caps=False).T(0, 52.4, 0))
    for k in range(16):
        a = a0 + 2 * math.pi * k / 16 + math.pi / 16
        w = merge([flat(arch_pts(0.0, 53.6, 56.4, 0.75, 6), 0.06, DARK),
                   B(-1.05, 1.05, 53.3, 53.6, -0.1, 0.3, STONE_L)])
        out.append(rot_y(w, a, R_ATTIC * math.cos(a), R_ATTIC * math.sin(a)))
        b = a + math.pi / 16                              # flat pilaster strips between them
        out.append(rot_y(B(-0.45, 0.45, 52.9, 58.8, -0.1, 0.18, STONE_L), b, R_ATTIC * math.cos(b), R_ATTIC * math.sin(b)))
    out.append(cyl(R_ATTIC + 0.6, R_ATTIC + 0.6, 0.6, STONE_L, 64).T(0, 58.8, 0))
    out.append(cyl(R_ATTIC + 0.9, R_ATTIC + 0.9, 0.4, STONE_L, 64).T(0, 59.4, 0))
    # the dome: lead, 16 ribs
    ys, Rd, Hd = 59.8, 12.5, 13.0
    ts = np.linspace(0, math.acos(3.0 / Rd), 18)
    prof = [(Rd * math.cos(t), ys + Hd * math.sin(t)) for t in ts]
    out.append(lathe(prof + [(0.0, prof[-1][1] + 0.05)], LEAD, 64))
    for k in range(16):
        a = a0 + 2 * math.pi * k / 16
        out.append(tube([((r + 0.12) * math.cos(a), y + 0.05, (r + 0.12) * math.sin(a)) for r, y in prof[:-1]], 0.16, LEAD_D, 4))
    yt = prof[-1][1]                                     # ~72.8
    # lantern
    out += [cyl(3.9, 3.9, 0.7, STONE_L, 24).T(0, yt - 0.2, 0),
            cyl(2.4, 2.4, 6.2, STONE, 20).T(0, yt + 0.5, 0)]
    for k in range(48):
        a = 2 * math.pi * k / 48
        out.append(cyl(0.07, 0.06, 0.8, STONE_L, 4, caps=False).T(3.65 * math.cos(a), yt + 0.5, 3.65 * math.sin(a)))
    out.append(lathe([(3.55, 0), (3.75, 0), (3.75, 0.15), (3.55, 0.15), (3.55, 0)], STONE_L, 24).T(0, yt + 1.3, 0))
    for k in range(8):
        a = 2 * math.pi * k / 8 + math.pi / 8
        out.append(cyl(0.2, 0.17, 4.9, STONE_L, 6).T(2.75 * math.cos(a), yt + 0.9, 2.75 * math.sin(a)))
        b = a + math.pi / 8
        out.append(rot_y(flat(arch_pts(0.0, yt + 1.4, yt + 4.4, 0.55, 5), 0.05, DARK), b, 2.4 * math.cos(b), 2.4 * math.sin(b)))
    y2 = yt + 6.7
    out += [cyl(3.15, 3.15, 0.8, STONE_L, 20).T(0, y2, 0),
            lathe([(2.9, 0), (2.7, 0.9), (2.1, 1.9), (1.2, 2.6), (0.4, 2.85), (0.0, 2.9)], LEAD, 20).T(0, y2 + 0.8, 0)]
    y3 = y2 + 3.6                                        # ~83.6, the top of the lantern
    out += [cyl(0.45, 0.32, 0.9, LEAD_D, 8).T(0, y3, 0),
            sphere(0.45, BRONZE, 10, 6).T(0, y3 + 0.85, 0),
            cyl(0.12, 0.08, 1.4, BRONZE, 6).T(0, y3 + 1.7, 0),
            B(-0.11, 0.11, y3 + 3.0, 89.5, -0.11, 0.11, BRONZE),
            B(-0.75, 0.75, 87.75, 88.0, -0.11, 0.11, BRONZE)]
    return merge(out)


# ── The place ────────────────────────────────────────────────────────────────
def place():
    out = []
    out.append(extrude(PLACE, -1.2, 0.05, STONE_D, holes=[FENCE], top_c=SETT))
    out.append(extrude(FENCE, -1.2, 0.12, STONE_D, top_c=PAVE))
    # a band of pale stone on the axis of the rue Soufflot, as on the place
    out.append(cap([(-4.0, 74.6), (4.0, 74.6), (4.0, 119.5), (-4.0, 119.5)], 0.07, (0.62, 0.60, 0.56)))
    # the railing round the parvis: low stone curb, iron bars with gilt tips
    ring = FENCE
    for i in range(len(ring)):
        p, q = ring[i], ring[(i + 1) % len(ring)]
        out.append(obox(p, q, 0.0, 0.5, 0.5, STONE_D))
        out.append(obox(p, q, 0.6, 0.66, 0.06, IRON))
        out.append(obox(p, q, 2.1, 2.16, 0.06, IRON))
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        n = int(L / 0.36)
        for k in range(n):
            x = p[0] + (q[0] - p[0]) * k / n
            z = p[1] + (q[1] - p[1]) * k / n
            out.append(cyl(0.025, 0.025, 1.9, IRON, 3, caps=False).T(x, 0.5, z))
            if k % 6 == 0:
                out.append(cyl(0.06, 0.0, 0.22, GILT, 4).T(x, 2.4, z))
        for e in (p,):                                       # stone piers at the corners
            out.append(B(e[0] - 0.4, e[0] + 0.4, 0.0, 2.5, e[1] - 0.4, e[1] + 0.4, STONE_L))
    # the statues of Corneille and Rousseau on their pedestals
    for x, z in STATUES:
        out.append(B(x - 1.0, x + 1.0, 0.0, 0.5, z - 1.0, z + 1.0, STONE_D))
        out.append(B(x - 0.75, x + 0.75, 0.5, 2.5, z - 0.75, z + 0.75, CARVE))
        out.append(B(x - 0.85, x + 0.85, 2.5, 2.7, z - 0.85, z + 0.85, CARVE))
        st = figure(2.9, CARVE, 1)
        out.append(rot_y(st, 0.0 if x > 0 else math.pi, x, z).T(0, 2.7, 0))
    return merge(out)


# ── Build ────────────────────────────────────────────────────────────────────
def build():
    return [("body", body()), ("arms_roofs", arms()), ("portico", portico()), ("dome", dome()), ("place", place())]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q188856"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, m in parts:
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
