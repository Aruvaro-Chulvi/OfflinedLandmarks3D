"""
Corral del Carbón (Q954839), Granada — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: al-Funduq al-Ŷadīda, the «New Alhóndiga», the only Nasrid caravanserai (inn, warehouse and wholesale
market for merchants) kept whole in the Iberian Peninsula, built before 1336 near the Alcaicería and the Great Mosque;
later an inn for charcoal burners (hence its name), a playhouse and a tenement; restored by Leopoldo Torres Balbás
(1933) and Rafael Soler Márquez (1992). A square block round a courtyard with three floors of galleries — stone
pillars, wooden beams and carved brackets (zapatas), brick parapets — and a stone trough with two spouts in the
middle; on the street, the monumental brick portal: a great horseshoe arch (slightly pointed) with a lobed
archivolt and its alfiz, plasterwork and a Kufic inscription band, a twin window above, a wide eave on wooden
corbels; the arch opens into a porch vaulted with muqarnas, with the lintelled door and another twin window at its
back. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 2788286 (outline with the courtyard as its inner ring, 3 levels) and its parts way
  1492534283 (2 levels, the back annex) and relation 20372439: the main block 25.9 × 30.5 m, the courtyard
  14.3 × 16.1 m, the portal standing 2.5 m out of the front and 9.1 m wide. The front runs along 33.2°/213.2° and
  faces 303.2° (the Calle Mariana Pineda). The PNOA orthophoto shows the same courtyard (green with the vine on
  its wires), the tiled roofs round it, the portal's hipped roof.
- Portal measured on «Corral del Carbón-Granada (1).jpg» (near-frontal, scaled by its 9.1 m width, ±7 %): the arch
  5.4 m between the jambs, springing at 4.6 m, crown 8.9 m; the alfiz to about 9.8 m, the inscription band 10.0–
  10.6 m, the twin window 11.6–13.3 m, wall head 14.6 m, eave 1.3 m deep. The door at the back of the porch 2.1 ×
  3.9 m.
- Courtyard (photos «Granada-Corral del Carbón-1.JPG», «Corral del Carbon de Granada 01.jpg»…): ground floor of
  stone pillars about 4 m, two upper galleries of about 3.1 m with brick parapets, eaves about 10.8 m; seven bays
  across, eight along. The trough about 1.9 × 1.1 m.

Axes (docs/MODEL_SPEC.md): +Y up, the portal faces +Z (303.2°), +X to the south-south-west (213.2°); origin at the
centroid of relation 2788286, y = 0 the floor of the courtyard and of the street at the portal.

    python model_sources/Q954839_corral_del_carbon.py   -> models/Q954839/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, triangulate, extrude, cap, walls, fbm, write_glb  # noqa: E402

BRICK = np.array((0.70, 0.46, 0.34))
PLASTER = np.array((0.86, 0.81, 0.71))     # yesería
STONE = np.array((0.80, 0.76, 0.68))
WOOD = np.array((0.30, 0.20, 0.13))
TILE = np.array((0.62, 0.38, 0.27))
WHITE = np.array((0.93, 0.92, 0.88))
RENDER = np.array((0.86, 0.79, 0.68))      # the outer walls
COBBLE = np.array((0.47, 0.45, 0.41))
DARK = np.array((0.12, 0.10, 0.09))
WATER = np.array((0.36, 0.46, 0.44))
FOUND = -3.0

# plans (model axes, from OSM)
X0, X1, Z0, Z1 = -14.6, 11.3, -12.35, 18.2        # main block
CX0, CX1, CZ0, CZ1 = -6.5, 7.8, -5.6, 10.5        # the courtyard (open to the sky)
GAL = 2.3                                          # depth of the galleries
PX0, PX1, PZ = -3.9, 5.2, 20.73                   # the portal block and its front
EAVE, RIDGE = 10.8, 12.6
F1, F2, F3 = 4.0, 7.2, 10.4                        # beams of the three gallery floors


def tint(c, v, seed, amp=0.10, freq=0.5):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.10):
    m.c = tint(c, m.v, seed, amp)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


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


def quad(p0, p1, p2, p3, c):
    """A flat quad p0-p1-p2-p3, facing the side from which it is counter-clockwise; drawn both ways."""
    return Mesh([p0, p1, p2, p3], [(0, 1, 2), (0, 2, 3)], c)


def tiles(m, c, seed):
    return paint(m, c, seed, 0.14)


def hip_roof(x0, x1, z0, z1, y0, h, c, seed, over=0.4):
    """A hipped roof over a rectangle, the ridge along its longer side."""
    x0 -= over; x1 += over; z0 -= over; z1 += over
    w, d = x1 - x0, z1 - z0
    yr = y0 + h
    if w >= d:
        r = d / 2
        a, b = (x0 + r, (z0 + z1) / 2), (x1 - r, (z0 + z1) / 2)
        faces = [quad((x0, y0, z1), (x1, y0, z1), (b[0], yr, b[1]), (a[0], yr, a[1]), c),
                 quad((x1, y0, z0), (x0, y0, z0), (a[0], yr, a[1]), (b[0], yr, b[1]), c),
                 Mesh([(x0, y0, z0), (x0, y0, z1), (a[0], yr, a[1])], [(0, 1, 2)], c),
                 Mesh([(x1, y0, z1), (x1, y0, z0), (b[0], yr, b[1])], [(0, 1, 2)], c)]
    else:
        r = w / 2
        a, b = ((x0 + x1) / 2, z0 + r), ((x0 + x1) / 2, z1 - r)
        faces = [quad((x1, y0, z0), (x1, y0, z1), (b[0], yr, b[1]), (a[0], yr, a[1]), c),
                 quad((x0, y0, z1), (x0, y0, z0), (a[0], yr, a[1]), (b[0], yr, b[1]), c),
                 Mesh([(x1, y0, z0), (a[0], yr, a[1]), (x0, y0, z0)], [(0, 1, 2)], c),
                 Mesh([(x0, y0, z1), (b[0], yr, b[1]), (x1, y0, z1)], [(0, 1, 2)], c)]
    m = merge(faces)
    m.f = m.f[:, ::-1] if _down(m) else m.f
    under = Mesh(m.v - np.array([0, 0.1, 0]), m.f[:, ::-1], WOOD)
    return [tiles(m, c, seed), under]


def _down(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    return float(np.cross(b - a, c - a)[:, 1].sum()) < 0


def ring_roof():
    """The roof round the courtyard: from the outer eaves and the inner eaves (over the galleries) up to a ridge
    running round the middle of the wings."""
    o = [(X0 - 0.45, Z0 - 0.45), (X1 + 0.45, Z0 - 0.45), (X1 + 0.45, Z1 + 0.45), (X0 - 0.45, Z1 + 0.45)]
    i = [(CX0 + 0.5, CZ0 + 0.5), (CX1 - 0.5, CZ0 + 0.5), (CX1 - 0.5, CZ1 - 0.5), (CX0 + 0.5, CZ1 - 0.5)]
    r = [((X0 + CX0) / 2, (Z0 + CZ0) / 2), ((X1 + CX1) / 2, (Z0 + CZ0) / 2), ((X1 + CX1) / 2, (Z1 + CZ1) / 2), ((X0 + CX0) / 2, (Z1 + CZ1) / 2)]
    faces = []
    for k in range(4):
        j = (k + 1) % 4
        faces.append(quad((o[k][0], EAVE, o[k][1]), (o[j][0], EAVE, o[j][1]), (r[j][0], RIDGE, r[j][1]), (r[k][0], RIDGE, r[k][1]), TILE))
        faces.append(quad((r[k][0], RIDGE, r[k][1]), (r[j][0], RIDGE, r[j][1]), (i[j][0], EAVE - 0.2, i[j][1]), (i[k][0], EAVE - 0.2, i[k][1]), TILE))
    m = merge(faces)
    # each quad must face up
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    flip = np.cross(b - a, c - a)[:, 1] < 0
    m.f[flip] = m.f[flip][:, ::-1]
    under = Mesh(m.v - np.array([0, 0.12, 0]), m.f[:, ::-1], WOOD)
    parts = [tiles(m, TILE, 1), under]
    # ridge tiles and the tile courses on the slopes (thin darker lines)
    for k in range(4):
        j = (k + 1) % 4
        (xa, za), (xb, zb) = r[k], r[j]
        parts.append(B(min(xa, xb) - 0.12, max(xa, xb) + 0.12, RIDGE - 0.05, RIDGE + 0.12, min(za, zb) - 0.12, max(za, zb) + 0.12, TILE * 0.85))
    return parts


def block():
    """The four wings round the courtyard: outer walls up to the eaves, the rooms behind the galleries."""
    parts = []
    outer = [(X0, Z0), (X1, Z0), (X1, Z1), (X0, Z1)]
    back = [(CX0 - GAL, CZ0 - GAL), (CX1 + GAL, CZ0 - GAL), (CX1 + GAL, CZ1 + GAL), (CX0 - GAL, CZ1 + GAL)]
    court = [(CX0, CZ0), (CX1, CZ0), (CX1, CZ1), (CX0, CZ1)]
    parts.append(paint(extrude(outer, FOUND, EAVE, RENDER, holes=[back], top=False), RENDER, 2, 0.06))
    # the walls at the back of the galleries: whitewashed on the ground floor, brick above
    parts.append(paint(walls(back, 0.0, F1, WHITE, hole=True), WHITE, 3, 0.04))
    parts.append(paint(walls(back, F1, EAVE, BRICK * 1.05, hole=True), BRICK, 4, 0.12))
    # doors and windows on the gallery walls (ground floor doors, small windows above)
    for (x0, x1, z, s) in ((CX0 - GAL, CX1 + GAL, CZ0 - GAL, 1), (CX0 - GAL, CX1 + GAL, CZ1 + GAL, -1)):
        for k, x in enumerate(np.linspace(x0 + 1.6, x1 - 1.6, 7)):
            if s < 0 and abs(x - 0.65) < 1.2:
                continue
            parts.append(B(x - 0.55, x + 0.55, 0.0, 2.4, *sorted((z, z + s * 0.05)), WOOD if k % 2 else DARK))
            for y in (F1 + 1.3, F2 + 1.3):
                parts.append(B(x - 0.4, x + 0.4, y, y + 1.0, *sorted((z, z + s * 0.05)), DARK))
    for (z0, z1, x, s) in ((CZ0 - GAL, CZ1 + GAL, CX0 - GAL, 1), (CZ0 - GAL, CZ1 + GAL, CX1 + GAL, -1)):
        for k, z in enumerate(np.linspace(z0 + 1.6, z1 - 1.6, 8)):
            parts.append(B(*sorted((x, x + s * 0.05)), 0.0, 2.4, z - 0.55, z + 0.55, WOOD if k % 2 else DARK))
            for y in (F1 + 1.3, F2 + 1.3):
                parts.append(B(*sorted((x, x + s * 0.05)), y, y + 1.0, z - 0.4, z + 0.4, DARK))
    # the gallery floors (under the upper galleries) and the ground floor
    for y in (F1 + 0.25, F2 + 0.25):
        parts.append(paint(extrude(back, y - 0.25, y, WOOD, holes=[court], top=True, bottom=True, top_c=BRICK * 0.9), WOOD, 5, 0.06))
    parts.append(paint(extrude(back, FOUND, 0.0, STONE, holes=[court], top=True, top_c=STONE * 0.95), STONE, 6, 0.08))
    # the ceiling of the top gallery (under the roof)
    parts.append(paint(extrude(back, F3 + 0.1, F3 + 0.3, WOOD, holes=[court], top=False, bottom=True), WOOD, 7, 0.05))
    # small windows on the outer front, either side of the portal
    for x in (-12.0, -8.5, 7.5, 9.8):
        for y in (5.0, 8.2):
            parts.append(B(x - 0.4, x + 0.4, y, y + 1.1, Z1, Z1 + 0.05, DARK))
    return parts


def galleries():
    """Pillars, beams with their brackets and the brick parapets round the courtyard, on three floors."""
    parts = []
    sides = [((CX0, CZ0), (CX1, CZ0), 7), ((CX1, CZ0), (CX1, CZ1), 8), ((CX1, CZ1), (CX0, CZ1), 7), ((CX0, CZ1), (CX0, CZ0), 8)]
    posts = set()
    for (a, b, n) in sides:
        for k in range(n + 1):
            f = k / n
            posts.add((round(a[0] + (b[0] - a[0]) * f, 3), round(a[1] + (b[1] - a[1]) * f, 3)))
    for i, (x, z) in enumerate(sorted(posts)):
        # ground floor: stone pillar with a stone base; upper floors: brick pillars
        parts.append(paint(B(x - 0.3, x + 0.3, 0.0, F1 - 0.35, z - 0.3, z + 0.3, STONE), STONE, 10 + i, 0.08))
        parts.append(B(x - 0.38, x + 0.38, 0.0, 0.3, z - 0.38, z + 0.38, STONE * 0.92))
        for y0, y1 in ((F1 + 0.25, F2 - 0.3), (F2 + 0.25, F3 - 0.3)):
            parts.append(paint(B(x - 0.24, x + 0.24, y0, y1, z - 0.24, z + 0.24, BRICK), BRICK, 40 + i, 0.12))
        # the carved wooden brackets (zapatas) on top of each pillar, along the beams
        for y in (F1 - 0.35, F2 - 0.3, F3 - 0.3):
            parts.append(B(x - 0.75, x + 0.75, y, y + 0.22, z - 0.18, z + 0.18, WOOD))
            parts.append(B(x - 0.18, x + 0.18, y, y + 0.22, z - 0.75, z + 0.75, WOOD))
    for (a, b, n) in sides:
        (xa, za), (xb, zb) = a, b
        lo_x, hi_x, lo_z, hi_z = min(xa, xb), max(xa, xb), min(za, zb), max(za, zb)
        for y in (F1 - 0.13, F2 - 0.08, F3 - 0.08):
            parts.append(B(lo_x - 0.2, hi_x + 0.2, y, y + 0.33, lo_z - 0.2, hi_z + 0.2, WOOD))
        # brick parapets (petos) on the two upper floors, with a wooden handrail
        for y in (F1 + 0.25, F2 + 0.25):
            parts.append(paint(B(lo_x - 0.12, hi_x + 0.12, y, y + 1.0, lo_z - 0.12, hi_z + 0.12, BRICK), BRICK, 60, 0.12))
            parts.append(B(lo_x - 0.16, hi_x + 0.16, y + 1.0, y + 1.08, lo_z - 0.16, hi_z + 0.16, WOOD))
        # the ends of the floor joists along the beam (a row of dark notches)
        L = math.hypot(xb - xa, zb - za)
        for t in np.arange(0.25, L, 0.5):
            px, pz = xa + (xb - xa) * t / L, za + (zb - za) * t / L
            for y in (F1 + 0.2, F2 + 0.2):
                parts.append(B(px - 0.06, px + 0.06, y - 0.03, y + 0.03, pz - 0.06, pz + 0.06, DARK))
    return parts


def courtyard():
    parts = []
    court = [(CX0, CZ0), (CX1, CZ0), (CX1, CZ1), (CX0, CZ1)]
    parts.append(paint(extrude(court, FOUND, 0.0, COBBLE, top=True, top_c=COBBLE), COBBLE, 70, 0.18))
    # the stone trough with its two spouts, on a stone slab, a little off the middle (as on the photos)
    cx, cz = (CX0 + CX1) / 2, (CZ0 + CZ1) / 2 - 1.0
    parts.append(paint(B(cx - 1.7, cx + 1.7, 0.0, 0.08, cz - 1.2, cz + 1.2, STONE), STONE, 71, 0.08))
    parts.append(paint(B(cx - 0.95, cx + 0.95, 0.08, 0.75, cz - 0.55, cz + 0.55, STONE * 1.02), STONE, 72, 0.08))
    parts.append(B(cx - 0.78, cx + 0.78, 0.66, 0.68, cz - 0.4, cz + 0.4, WATER))
    for s in (-1, 1):
        parts.append(paint(B(cx + s * 0.95 - 0.25, cx + s * 0.95 + 0.25, 0.08, 1.15, cz - 0.3, cz + 0.3, STONE), STONE, 73 + s, 0.08))
        parts.append(cyl(0.18, 0.15, 0.35, STONE, 8).T(cx + s * 0.95, 1.15, cz))
    # vines climbing some pillars (dark green, thin), as in the courtyard today
    green = np.array((0.26, 0.38, 0.18))
    for (x, z) in ((CX0, CZ0 + 4.0), (CX1, CZ0 + 6.0), (CX0 + 4.1, CZ1), (CX1 - 4.1, CZ0), (CX0, CZ1 - 2.0), (CX1, CZ1 - 4.0)):
        parts.append(cyl(0.08, 0.06, F3, WOOD, 5).T(x + 0.35 * np.sign(-x), 0.0, z + 0.35 * np.sign(-z + 2.4)))
        parts.append(paint(B(x - 0.5, x + 0.5, F3 - 0.3, F3 + 0.15, z - 0.5, z + 0.5, green), green, 75, 0.3))
    return parts


def horseshoe(w, R, yc, n=24):
    a = w / 2
    t0 = math.acos(a / R)
    arc = [(R * math.cos(t), yc + R * math.sin(t)) for t in np.linspace(math.pi + t0, -t0, n + 1)]
    return [(-a, 0.0)] + arc + [(a, 0.0)]


def portal():
    """The monumental portal: a brick block standing out of the front, the horseshoe arch with its lobed archivolt
    and alfiz, the plasterwork, the twin window, the eave on wooden corbels and its hipped roof; the porch behind
    the arch, vaulted with muqarnas, with the lintelled door and a twin window."""
    parts = []
    xc = (PX0 + PX1) / 2                             # 0.65
    HP = 14.6
    ZB = 17.2                                        # back of the porch (the door wall)
    W, R, YC = 5.4, 3.0, 5.9                         # the arch: 5.4 m between the jambs, springing 4.6, crown 8.9
    hole = [(x + xc, y) for x, y in horseshoe(W, R, YC)]
    poly = [(PX0, FOUND), (hole[0][0], FOUND), (hole[0][0], 0.0)] + hole[1:-1] + [(hole[-1][0], 0.0), (hole[-1][0], FOUND), (PX1, FOUND), (PX1, HP), (PX0, HP)]
    parts.append(paint(prism_xy(poly, ZB, PZ, BRICK), BRICK, 80, 0.14))
    # the solid behind the porch, into the front wing
    parts.append(paint(B(PX0, PX1, FOUND, HP, 15.8, ZB, BRICK), BRICK, 81, 0.14))
    # brick coursing (thin pale lines of mortar) on the front
    for y in np.arange(0.35, HP - 0.2, 0.35):
        for xa, xb in ((PX0, xc - W / 2 - 0.6), (xc + W / 2 + 0.6, PX1)) if y < 9.9 else ((PX0, PX1),):
            parts.append(B(xa, xb, y, y + 0.025, PZ, PZ + 0.01, PLASTER * 0.95))
    # corner pilasters standing out a little
    for xa, xb in ((PX0, PX0 + 0.9), (PX1 - 0.9, PX1)):
        parts.append(paint(B(xa, xb, 0.0, HP, PZ - 0.1, PZ + 0.12, BRICK * 1.03), BRICK, 82, 0.14))
    # the lobed archivolt: a brick ring with a scalloped outer edge, and a plaster ring inside it
    ring_o = []
    for t in np.linspace(math.pi + math.acos(2.7 / 3.0), -math.acos(2.7 / 3.0), 97):
        lobe = 0.12 * abs(math.sin(t * 11))
        rr = R + 0.55 + lobe
        ring_o.append((xc + rr * math.cos(t), YC + rr * math.sin(t)))
    ring_i = [(xc + R * math.cos(t), YC + R * math.sin(t)) for t in np.linspace(math.pi + math.acos(2.7 / 3.0), -math.acos(2.7 / 3.0), 97)]
    parts.append(paint(prism_xy(ring_o + ring_i[::-1], PZ + 0.0, PZ + 0.14, BRICK * 0.95), BRICK, 83, 0.15))
    # the alfiz: plaster spandrels inside a raised rectangular frame
    ay0, ay1, ax0, ax1 = 4.6, 9.85, xc - 3.45, xc + 3.45
    # the spandrels inside the frame: a top band and two side strips of plaster (the archivolt covers the rest)
    parts.append(paint(B(ax0, ax1, 9.2, ay1, PZ, PZ + 0.08, PLASTER), PLASTER, 84, 0.12))
    for s in (-1, 1):
        xa, xb = sorted((xc + s * 3.45, xc + s * 3.0))
        parts.append(paint(B(xa, xb, ay0, 9.2, PZ, PZ + 0.08, PLASTER), PLASTER, 85 + s, 0.12))
    for (x0, x1, y0, y1) in ((ax0 - 0.12, ax1 + 0.12, ay1, ay1 + 0.12), (ax0 - 0.12, ax0, ay0, ay1), (ax1, ax1 + 0.12, ay0, ay1)):
        parts.append(B(x0, x1, y0, y1, PZ, PZ + 0.16, BRICK * 0.9))
    # the stone imposts at the springing
    for s in (-1, 1):
        parts.append(B(xc + s * 2.7 - 0.3, xc + s * 2.7 + 0.3, 4.45, 4.7, PZ - 0.3, PZ + 0.06, STONE))
    # the Kufic inscription band, the brick panel, the gallery with the twin window and the lattice panels
    parts.append(paint(B(PX0 + 0.9, PX1 - 0.9, 10.0, 10.65, PZ, PZ + 0.1, PLASTER), PLASTER, 87, 0.2))
    for x in np.arange(PX0 + 1.1, PX1 - 1.0, 0.32):
        parts.append(B(x, x + 0.08, 10.12, 10.52, PZ + 0.1, PZ + 0.12, BRICK * 0.8))
    parts.append(paint(B(PX0 + 0.9, PX1 - 0.9, 10.8, 11.5, PZ, PZ + 0.18, BRICK * 1.05), BRICK, 88, 0.15))
    for s in (-1, 1):
        x = xc + s * 0.62
        win = [(x - 0.5, 11.65), (x + 0.5, 11.65)] + [(x + 0.5 * math.cos(t), 12.75 + 0.5 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
        parts.append(prism_xy(win, PZ + 0.0, PZ + 0.03, DARK))
    parts.append(cyl(0.06, 0.06, 1.1, PLASTER, 6).T(xc, 11.65, PZ + 0.06))
    for s in (-1, 1):
        x = xc + s * 2.7
        parts.append(paint(B(x - 0.9, x + 0.9, 11.6, 13.4, PZ, PZ + 0.07, PLASTER), PLASTER, 89 + s, 0.2))
        for k in range(5):
            parts.append(B(x - 0.75 + k * 0.36, x - 0.7 + k * 0.36, 11.8, 13.2, PZ + 0.07, PZ + 0.09, BRICK * 0.75))
    # the eave on wooden corbels (canes) and the hipped roof of the portal
    for x in np.arange(PX0 - 0.9, PX1 + 1.0, 0.45):
        parts.append(B(x - 0.08, x + 0.08, HP - 0.35, HP, 15.8, PZ + 1.2, WOOD))
    for z in np.arange(16.0, PZ + 1.0, 0.45):
        for x0 in (PX0 - 1.3, PX1 + 0.1):
            parts.append(B(x0, x0 + 1.2, HP - 0.35, HP, z - 0.08, z + 0.08, WOOD))
    parts.append(B(PX0 - 1.3, PX1 + 1.3, HP, HP + 0.12, 15.6, PZ + 1.3, WOOD))
    parts += hip_roof(PX0 - 1.3, PX1 + 1.3, 15.6, PZ + 1.3, HP + 0.12, 1.5, TILE, 90, over=0.0)
    # the porch: its side walls and floor, the muqarnas vault, the door wall
    parts.append(B(xc - 2.7, xc + 2.7, FOUND, 0.0, ZB, PZ, STONE * 0.9))
    parts.append(paint(B(xc - 2.7, xc + 2.7, 0.0, 0.04, ZB, PZ + 0.6, COBBLE), COBBLE, 91, 0.2))
    parts.append(paint(B(xc - 2.7, xc + 2.7, 0.0, 4.6, ZB - 0.02, ZB, PLASTER * 0.9), PLASTER, 92, 0.08))
    parts.append(B(xc - 1.05, xc + 1.05, 0.0, 3.9, ZB - 0.04, ZB + 0.01, DARK))                       # the door
    parts.append(paint(B(xc - 1.5, xc + 1.5, 3.9, 4.5, ZB - 0.02, ZB + 0.06, STONE), STONE, 93, 0.06))  # the lintel
    for s in (-1, 1):                                                                                  # twin window
        x = xc + s * 0.6
        win = [(x - 0.45, 5.3), (x + 0.45, 5.3)] + [(x + 0.45 * math.cos(t), 6.6 + 0.45 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
        parts.append(prism_xy(win, ZB + 0.0, ZB + 0.03, DARK))
    # muqarnas: tiers of small prisms stepping inwards and upwards under the crown of the arch
    rng = np.random.default_rng(1336)
    for tier in range(6):
        y = 6.9 + tier * 0.33
        half = 2.6 - tier * 0.38
        for x in np.arange(xc - half, xc + half + 1e-6, 0.42):
            if (x - xc) ** 2 / max(half, 0.1) ** 2 > 1.0:
                continue
            parts.append(B(x - 0.17, x + 0.17, y, y + 0.33, ZB + 0.02, ZB + 0.6 + tier * 0.45, PLASTER * (0.92 + 0.05 * (tier % 2))))
    # the passage (zaguán) from the door to the courtyard gallery: dark opening on the gallery side
    parts.append(B(xc - 1.05, xc + 1.05, 0.0, 3.6, CZ1 + GAL - 0.06, CZ1 + GAL - 0.01, DARK))
    return parts


def annexes():
    """The lower building behind (2 floors) and the strip on the south-west side (part of the same element)."""
    parts = []
    parts.append(paint(extrude([(-5.54, -12.35), (-5.74, -20.28), (11.49, -20.84), (11.74, -17.19), (11.99, -12.35)], FOUND, 7.4, RENDER, top=True), RENDER, 95, 0.06))
    parts += hip_roof(-5.7, 11.9, -20.7, -12.35, 7.4, 1.6, TILE, 96, over=0.3)
    parts.append(paint(extrude([(11.3, -13.6), (14.88, -13.52), (15.32, -7.2), (15.88, 1.38), (11.3, 1.3)], FOUND, EAVE - 0.8, RENDER, top=True), RENDER, 97, 0.06))
    parts += hip_roof(11.3, 15.6, -13.55, 1.35, EAVE - 0.8, 1.2, TILE, 98, over=0.3)
    for z in (-9.0, -4.0):
        for y in (4.8, 7.6):
            parts.append(B(15.5, 15.56, y, y + 1.0, z - 0.4, z + 0.4, DARK))
    return parts


def main():
    out = ROOT / "models" / "Q954839"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(block() + galleries() + courtyard() + ring_roof() + portal() + annexes())
    tris, size = write_glb(out / "model.glb", [("corral_del_carbon", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
