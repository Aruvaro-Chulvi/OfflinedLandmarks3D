"""
Galata Tower (Q91274), Istanbul — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the Genoese «Christea Turris» (Turris Sancte Crucis) of 1348–1349, the crowning tower of the walls of
Pera above the Golden Horn; repaired by the Ottomans after 1453 and after the 1509 earthquake (Mimar Hayreddin), its
top rebuilt after the fires of 1794 and 1831 (the arcaded pavilion and the balcony) and the cone, lost in a storm in
1875, rebuilt in its 1832 shape in the 1965–1967 restoration (Köksal Anadol). Public domain as a medieval building;
the 1960s cone is a reconstruction of the old one.

Measurements (see meta.json for the sources):
- OpenStreetMap way 23236783: a near circle 17.2 m across (the shaft is 16.45 m across at its foot, Wikipedia
  after Anadol); the tag height 62.59 m is taken as the tip of the cone, as the photos ask (see below).
- Wikipedia (en, the architecture section, after Anadol and Sağlam): brick bands at 13.20 and 17.17 m; fifth floor
  at 24.35 m with seven pointed windows and seven round cannon ports, sixth at 27.90 m with smaller pointed windows;
  the arcaded pavilion (seventh floor, 14 windows between masonry piers 1.2 × 2.25 m joined by arches) from
  32.60 m; the eighth floor from 40.04 m, narrower, with 14 arched windows, and around it a terrace 1.20 m wide
  with 14 posts carrying stone balls and iron railings 1.10 m high; the lead-clad cone with four dormers facing the
  cardinal points; the gilded bronze finial (6.75 m per Anadol; 4.3 m here, to the 66.90 m total); the entrance on the south axis, above the ground, with
  marble stairs on both sides.
- Heights measured on «Galata Tower, Istanbul.jpg» (Commons; a telephoto from across the Golden Horn, near-frontal,
  scaled by the 16.3 m of the top of the shaft, ±4 %): the corbelled cornice 33.6–35.4 m, the arcade to the
  balcony cornice at 41.1–42.0 m, the eaves of the cone at 46.4 m, the cone tip at 62.59 m (OSM, Wikipedia); the
  finial is shortened so the top is at 66.90 m with the ornament (Wikipedia, OSM note:height); the cone is about as
  high as it is wide.
- The site (OSM, photos): the tower stands on a small paved platform ringed by footways (ways 304103129,
  304103139); on the east the platform is held by a rough stone retaining wall above a small park (way
  1067285409) that ends at the stub of the Genoese city wall (way 708327981); around it the ring of houses on the
  Beyoğlu slope (OSM building outlines; heights from their storeys on the photos, ±2 m; tiled roofs simplified).

Axes (docs/MODEL_SPEC.md): +Y up, the entrance (south) faces +Z, +X to the east, origin at the centre of the tower;
y = 0 is the platform at the foot of the tower.

    python model_sources/Q91274_galata_tower.py   -> models/Q91274/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, tube, extrude, offset, triangulate, crumple, noise3, fbm,  # noqa: E402
                     write_glb, METAL)

rng = np.random.default_rng(1348)

# ── Colours ──────────────────────────────────────────────────────────────────
STONES = np.array([(0.64, 0.57, 0.44),      # dark yellow
                   (0.55, 0.47, 0.38),      # light brown
                   (0.50, 0.49, 0.46),      # dark grey
                   (0.45, 0.47, 0.50)])     # bluish
UPPER = np.array((0.64, 0.59, 0.51))        # the finer grey limestone above the first brick band
LIME = np.array((0.86, 0.83, 0.76))         # the pale limestone of the pavilion and cornices
BRICK = np.array((0.62, 0.36, 0.27))
LEAD = np.array((0.47, 0.50, 0.52))
GOLD = (0.86, 0.66, 0.22)
DARK = (0.09, 0.10, 0.11)
GLASS = (0.16, 0.19, 0.22)
MARBLE = (0.88, 0.87, 0.84)
IRON = (0.08, 0.08, 0.09)
PAVE = np.array((0.66, 0.63, 0.58))
RUBBLE = np.array((0.52, 0.48, 0.42))
GRASS = np.array((0.36, 0.45, 0.24))
IVY = np.array((0.22, 0.33, 0.16))
TILE = np.array((0.63, 0.34, 0.24))
FOUND = -6.0

# ── Levels (m above the platform) ────────────────────────────────────────────
R_FOOT, R_TOP = 8.25, 8.12        # the shaft: 16.45 m across at the foot, a slight batter
H_SHAFT = 33.6                    # foot of the corbelled cornice
H_ARC = 35.45                     # floor of the arcade (top of the cornice)
H_SPRING, ARCH_R = 39.1, 1.28     # springing of the arcade arches and their radius (crown 40.38)
H_BAND = 41.1                     # foot of the balcony cornice
H_BALC = 42.0                     # the balcony floor
H_EAVE = 46.0                     # top of the eighth-floor wall
H_TIP = 62.59                     # tip of the cone (OSM / Wikipedia)
H_TOP = 66.90                     # top of the finial (Wikipedia, OSM note:height)
R_PIER, R_BACK = 8.45, 7.0        # outer face of the piers, back wall of the arcade
R_DRUM, R_RAIL = 7.35, 8.62       # eighth-floor drum, balcony railing
N = 14                            # bays of the pavilion, windows of the drum


def jit(c, k=0.03):
    return tuple(np.clip(np.asarray(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def tint(m, c, seed, amp=0.10, freq=0.35):
    n = fbm(m.v, freq, seed, 3)
    m.c = np.clip(np.asarray(c, float)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)
    return m


def on_cyl(m, a, r, u=0.0):
    """Put a piece built facing +Z (its back at z = 0) on a round wall of radius r, its normal at angle a
    (atan2(z, x)), u metres to the right along the wall."""
    m.R(0, math.pi / 2 - a, 0)
    nx, nz = math.cos(a), math.sin(a)
    return m.T(nx * r - nz * u, 0, nz * r + nx * u)


def prism_xy(poly, z0, z1, c):
    """A prism from an outline in the (x, y) plane (a window, an arch), from z0 to z1."""
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    rg = [tuple(p) for p in pts]
    area = sum(rg[i][0] * rg[(i + 1) % n][1] - rg[(i + 1) % n][0] * rg[i][1] for i in range(n))
    side = []
    for i in range(n):
        j = (i + 1) % n
        (xa, ya), (xb, yb) = rg[i], rg[j]
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
        f = [(0, 1, 2), (0, 2, 3)] if area > 0 else [(0, 2, 1), (0, 3, 2)]
        side.append(Mesh(q, f, c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris if area > 0 else tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris[:, ::-1] if area > 0 else tris, c)
    return merge(side + [cap0, cap1])


def arch(w, y0, y1, n=7, pointed=False):
    """A round-headed (or slightly pointed) opening w wide from y0 to y1, outline in (x, y)."""
    r = w / 2
    if not pointed:
        yc = y1 - r
        return [(-r, y0)] + [(r * math.cos(t), yc + r * math.sin(t)) for t in np.linspace(math.pi, 0, n)] + [(r, y0)]
    yc = y1 - r * 1.25
    left = [(-r + r * (1 - math.cos(t)) * 0.5, yc + r * 1.25 * math.sin(t)) for t in np.linspace(0, math.pi / 2, n // 2 + 1)]
    left = [(-r, y0)] + [(x, y) for x, y in left]
    right = [(-x, y) for x, y in reversed(left)]
    return left[:-1] + [(0.0, y1)] + right[1:]


def plate(poly, d, c, a, r, u=0.0, z0=-0.08):
    return on_cyl(prism_xy(poly, z0, d, c), a, r, u)


def rect(w, y0, y1):
    return [(-w / 2, y0), (w / 2, y0), (w / 2, y1), (-w / 2, y1)]


def ring(r, y, seg=64):
    return [(r * math.cos(t), y, r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, seg + 1)]


# ── The shaft (Genoese masonry, 1348) ────────────────────────────────────────
def shaft():
    parts = []
    ys = np.concatenate([np.arange(FOUND, H_SHAFT, 0.42), [H_SHAFT]])
    prof = [(R_FOOT + (R_TOP - R_FOOT) * max(y, 0) / H_SHAFT, y) for y in ys]
    body = lathe(prof, UPPER, 72)

    def colour(v):
        # rough courses of mixed stones below the first brick band, finer grey limestone above it
        pick = fbm(v * np.array([1.0, 2.2, 1.0]), 0.9, 11, 2)
        idx = np.clip((pick * 4.8 - 0.9).astype(int), 0, 3)
        low = STONES[idx]
        n = fbm(v, 0.5, 12, 3)[:, None]
        hi = UPPER[None, :] * (0.88 + 0.22 * n)
        k = np.clip((v[:, 1] - 12.0) / 2.5, 0, 1)[:, None]
        course = 1.0 + 0.05 * np.where((np.round(v[:, 1] / 0.42) % 2) == 0, 1, -1)[:, None]
        c = (low * (1 - k) + hi * k) * course * (0.94 + 0.12 * fbm(v, 2.2, 13, 2)[:, None])
        foot = np.clip(1 - (v[:, 1] - 0) / 6.0, 0, 1)[:, None] * 0.12      # darker, damper foot
        return np.clip(c * (1 - foot), 0, 1)
    parts.append(body.paint(colour))
    # the two Ottoman brick bands
    for y in (13.2, 17.17):
        r = R_FOOT + (R_TOP - R_FOOT) * y / H_SHAFT + 0.03
        parts.append(tint(lathe([(r, y), (r, y + 0.32)], BRICK, 72), BRICK, 21, 0.12))
    # sixth floor (27.9 m): 14 small pointed windows high up under the cornice; fifth floor (24.35 m): seven pointed
    # windows with brick arches and seven round cannon ports between them
    for k in range(N):
        a = math.pi / 2 + (k + 0.5) * 2 * math.pi / N
        r = R_TOP + 0.01
        parts.append(plate(arch(0.95, 31.15, 32.9, 7, True), 0.06, BRICK, a, r))
        parts.append(plate(arch(0.62, 31.35, 32.6, 7, True), 0.10, GLASS, a, r))
    for k in range(7):
        a = math.pi / 2 + k * 2 * math.pi / 7
        r = R_FOOT + (R_TOP - R_FOOT) * 28.5 / H_SHAFT + 0.01
        parts.append(plate(arch(1.55, 28.0, 30.55, 9, True), 0.06, BRICK, a, r))
        parts.append(plate(arch(1.15, 28.1, 30.1, 9, True), 0.10, GLASS, a, r))
        b = a + math.pi / 7
        oc = [(0.32 * math.cos(t), 28.9 + 0.32 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
        parts.append(plate(oc, 0.06, BRICK, b, r))
        oc = [(0.18 * math.cos(t), 28.9 + 0.18 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        parts.append(plate(oc, 0.10, DARK, b, r))
    # small windows and slits of the lower floors (first floor 8.97 m, second 13.20, third 17.17, fourth 20.80)
    for y, n, w, h, seed in ((10.0, 5, 0.22, 0.75, 1), (14.4, 6, 0.24, 0.8, 2), (18.4, 6, 0.24, 0.8, 3),
                             (21.6, 7, 0.3, 0.7, 4), (25.2, 7, 0.22, 0.6, 5), (6.0, 3, 0.2, 0.7, 6)):
        rr = np.random.default_rng(seed)
        for k in range(n):
            a = math.pi / 2 + (k + rr.uniform(0.15, 0.85)) * 2 * math.pi / n
            r = R_FOOT + (R_TOP - R_FOOT) * y / H_SHAFT + 0.01
            parts.append(plate(rect(w, y, y + h), 0.07, DARK, a, r))
    # the vaulted channel opening over the entrance (4.2 m, 72 × 150 cm) and the 1953 plaque beside the door
    parts.append(plate(arch(0.95, 6.3, 7.9, 7), 0.05, BRICK, math.pi / 2, R_FOOT))
    parts.append(plate(arch(0.72, 6.4, 7.7, 7), 0.08, DARK, math.pi / 2, R_FOOT))
    parts.append(plate(rect(1.1, 1.6, 2.4), 0.05, (0.75, 0.73, 0.68), math.pi / 2, R_FOOT, -3.3))
    return parts


def entrance():
    """The raised marble door on the south axis, with its inscription of 1832 and the marble stairs on both sides."""
    parts = []
    a = math.pi / 2
    r = R_FOOT
    parts.append(plate(rect(2.7, 1.2, 5.3), 0.18, MARBLE, a, r))               # Empire-style frame
    parts.append(plate(rect(3.1, 5.3, 5.55), 0.28, MARBLE, a, r))              # its cornice
    parts.append(plate(rect(1.5, 1.25, 4.1), 0.24, (0.30, 0.22, 0.16), a, r))  # the door
    parts.append(plate(rect(3.4, 5.75, 7.0), 0.10, (0.90, 0.88, 0.82), a, r))  # the inscription panel (4 panels)
    for u in (-1.25, -0.42, 0.42, 1.25):
        parts.append(plate(rect(0.7, 5.9, 6.85), 0.13, (0.80, 0.78, 0.72), a, r, u))
    # landing in front of the door and the two flights down along the wall
    land_z = r + 1.4
    parts.append(B(-1.6, 1.6, FOUND / 2, 1.2, r - 0.6, land_z, MARBLE))
    for s in (-1, 1):
        for i in range(6):
            x0 = s * (1.6 + i * 0.32)
            x1 = x0 + s * 0.32
            parts.append(B(min(x0, x1), max(x0, x1), FOUND / 2, 1.2 - (i + 1) * 0.2, r - 0.9, land_z - 0.1, jit(MARBLE, 0.01)))
    # iron railings of the landing and the flights
    for s in (-1, 1):
        parts.append(tube([(s * 3.5, 1.0, land_z - 0.1), (s * 1.6, 2.2, land_z - 0.05), (s * 0.95, 2.2, land_z - 0.05)], 0.035, IRON, 5))
        for i in range(7):
            x = s * (0.95 + i * 0.4)
            y_top = 2.2 if abs(x) <= 1.6 else 2.2 - (abs(x) - 1.6) * 0.63
            y_bot = 1.2 if abs(x) <= 1.6 else 1.2 - (abs(x) - 1.6) * 0.63
            parts.append(B(x - 0.02, x + 0.02, y_bot, y_top, land_z - 0.08, land_z - 0.04, IRON))
    parts.append(tube([(-0.95, 2.2, land_z - 0.05), (0.95, 2.2, land_z - 0.05)], 0.035, IRON, 5))
    return parts


# ── The top: corbelled cornice, arcaded pavilion, balcony, drum, cone, finial ─
def pavilion():
    parts = []
    # the corbelled cornice under the pavilion: moulded rings stepping out
    cor = lathe([(R_TOP - 0.02, H_SHAFT - 0.1), (8.30, H_SHAFT + 0.05), (8.42, 33.9), (8.40, 34.05), (8.62, 34.3),
                 (8.78, 34.6), (8.76, 34.72), (8.92, 34.95), (9.02, 35.2), (9.02, H_ARC), (R_BACK, H_ARC)], LIME, 72)
    parts.append(tint(cor, LIME * 0.95, 31, 0.14, 0.4))
    # back wall of the arcade, its upper part the brick of the niche vaults
    back = lathe([(R_BACK, H_ARC), (R_BACK, H_SPRING), (R_BACK, H_SPRING + 0.15), (R_BACK, H_BAND + 0.1)], LIME, 56)
    back.paint(lambda v: np.where((v[:, 1] > H_SPRING + 0.05)[:, None], BRICK[None, :], LIME[None, :] * 0.92))
    parts.append(back)
    bay = 2 * math.pi / N
    chord = 2 * R_PIER * math.sin(bay / 2)
    apo = R_PIER * math.cos(bay / 2)
    depth = apo - R_BACK + 0.15
    for k in range(N):
        a = math.pi / 2 + k * bay
        # the window at the back of each niche
        parts.append(plate(arch(1.25, 36.3, 38.75, 9), 0.05, LIME * 0.85, a, R_BACK))
        parts.append(plate(arch(1.0, 36.4, 38.55, 9), 0.08, GLASS, a, R_BACK))
        # the spandrel over the arch, with its brick soffit
        sp = [(-chord / 2, H_SPRING)] + [(ARCH_R * math.cos(t), H_SPRING + ARCH_R * math.sin(t))
                                          for t in np.linspace(math.pi, 0, 13)] + [(chord / 2, H_SPRING), (chord / 2, H_BAND), (-chord / 2, H_BAND)]
        m = prism_xy(sp, -depth, 0.0, LIME)
        parts.append(on_cyl(tint(m, LIME, 40 + k, 0.10, 0.5), a, apo))
        soff = []
        for t0, t1 in zip(np.linspace(math.pi, 0, 13)[:-1], np.linspace(math.pi, 0, 13)[1:]):
            r2 = ARCH_R - 0.02
            p0 = (r2 * math.cos(t0), H_SPRING + r2 * math.sin(t0))
            p1 = (r2 * math.cos(t1), H_SPRING + r2 * math.sin(t1))
            soff.append(Mesh([(p0[0], p0[1], -depth), (p1[0], p1[1], -depth), (p1[0], p1[1], 0.01), (p0[0], p0[1], 0.01)],
                             [(0, 1, 2), (0, 2, 3)], BRICK * 0.95))
        parts.append(on_cyl(merge(soff), a, apo))
        # arch rim (voussoirs) in paler stone
        rim = [(ARCH_R * 1.14 * math.cos(t), H_SPRING + ARCH_R * 1.14 * math.sin(t)) for t in np.linspace(math.pi, 0, 13)]
        rim += [(ARCH_R * math.cos(t), H_SPRING + ARCH_R * math.sin(t)) for t in np.linspace(0, math.pi, 13)]
        parts.append(on_cyl(prism_xy(rim, -0.05, 0.06, LIME * 1.04), a, apo))
        # the pier between two bays, with its impost
        b = a + bay / 2
        pier = B(-0.6, 0.6, H_ARC, H_SPRING, -(R_PIER - R_BACK) - 0.1, 0.0, LIME)
        parts.append(on_cyl(tint(pier, LIME * 0.97, 60 + k, 0.10, 0.6), b, R_PIER))
        parts.append(on_cyl(B(-0.72, 0.72, H_SPRING - 0.22, H_SPRING + 0.02, -(R_PIER - R_BACK), 0.12, LIME * 1.03), b, R_PIER))
    # the balcony cornice and floor
    bc = lathe([(R_PIER - 0.15, H_BAND), (8.62, H_BAND + 0.15), (8.80, 41.45), (8.78, 41.55), (8.92, 41.75),
                (8.92, H_BALC), (R_DRUM, H_BALC)], LIME, 72)
    parts.append(tint(bc, LIME * 0.96, 70, 0.12, 0.5))
    # balcony: 14 posts with stone balls (35 cm) and iron railings 1.10 m high
    for k in range(N):
        b = math.pi / 2 + (k + 0.5) * bay
        px, pz = R_RAIL * math.cos(b), R_RAIL * math.sin(b)
        parts.append(B(px - 0.17, px + 0.17, H_BALC, H_BALC + 1.1, pz - 0.17, pz + 0.17, LIME * 0.98))
        parts.append(sphere(0.175, LIME, 8, 5).T(px, H_BALC + 1.1 + 0.17, pz))
        # balusters with a simple Empire pattern
        for j in range(1, 12):
            t = b + bay * j / 12
            x, z = R_RAIL * math.cos(t), R_RAIL * math.sin(t)
            parts.append(B(x - 0.015, x + 0.015, H_BALC + 0.08, H_BALC + 1.05, z - 0.015, z + 0.015, IRON))
    for y, r in ((H_BALC + 1.06, 0.035), (H_BALC + 0.1, 0.025), (H_BALC + 0.8, 0.02)):
        parts.append(tube(ring(R_RAIL, y, 112), r, IRON, 4))
    # the eighth-floor drum, with 14 arched windows between flat piers
    drum = lathe([(R_DRUM, H_BALC - 0.05), (R_DRUM, H_EAVE)], LIME, 64)
    parts.append(tint(drum, LIME * 0.97, 80, 0.10, 0.5))
    for k in range(N):
        a = math.pi / 2 + k * bay
        parts.append(plate(arch(1.4, H_BALC + 0.15, 44.85, 9), 0.06, LIME * 1.04, a, R_DRUM))
        parts.append(plate(arch(1.0, H_BALC + 0.25, 44.6, 9), 0.10, GLASS, a, R_DRUM))
        parts.append(plate(rect(1.05, H_BALC, H_EAVE - 0.3), 0.07, LIME * 0.93, a + bay / 2, R_DRUM))
    eave = lathe([(R_DRUM - 0.05, H_EAVE - 0.35), (7.5, H_EAVE - 0.2), (7.7, H_EAVE), (7.88, H_EAVE + 0.15),
                  (7.92, H_EAVE + 0.38), (7.0, H_EAVE + 0.38)], LIME, 72)
    parts.append(tint(eave, LIME, 90, 0.10, 0.5))
    return parts


def cone_r(y):
    """Radius of the lead cone at height y (a slight bell-cast kick at the eaves)."""
    y0 = H_EAVE + 0.3
    if y <= y0 + 0.9:
        return 7.95 - (y - y0) * (0.55 / 0.9)
    return 7.40 * (1 - (y - y0 - 0.9) / (H_TIP - y0 - 0.9))


def roof():
    parts = []
    y0 = H_EAVE + 0.3
    ys = [y0, y0 + 0.45, y0 + 0.9] + list(np.linspace(y0 + 0.9, H_TIP, 22)[1:])
    prof = [(max(cone_r(y), 0.0), y) for y in ys]
    seg = 112
    c = lathe(prof, LEAD, seg)
    # standing seams: every other column a little darker, the courses of lead sheets a little lighter
    j = np.arange(len(c.v)) % seg
    rows = np.arange(len(c.v)) // seg
    k = np.where(j % 4 == 0, 0.80, 1.0) * np.where(rows % 2 == 0, 1.0, 1.04)
    n = fbm(c.v, 0.25, 101, 2)
    c.c = np.clip(LEAD[None, :] * (k * (0.92 + 0.14 * n))[:, None], 0, 1)
    parts.append(c)
    # four dormers facing the cardinal points
    for a in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
        yb, yt = 49.6, 51.3
        r_out = cone_r(yb) + 0.35
        front = B(-0.62, 0.62, yb, yt, -2.4, 0.0, LIME * 0.95)
        win = prism_xy(arch(0.62, yb + 0.25, yt - 0.15, 7), -0.05, 0.05, GLASS)
        gab = prism_xy([(-0.78, yt), (0.78, yt), (0.0, yt + 0.75)], -2.6, 0.12, LEAD * 0.9)
        parts += [on_cyl(front, a, r_out), on_cyl(win, a, r_out), on_cyl(gab, a, r_out)]
    # the gilded bronze finial (4.3 m above the cone), with the small lantern and lightning rod
    fin = lathe([(0.42, H_TIP - 0.5), (0.36, H_TIP + 0.15), (0.16, H_TIP + 0.3), (0.16, H_TIP + 0.42),
                 (0.40, H_TIP + 0.62), (0.47, H_TIP + 0.95), (0.40, H_TIP + 1.28), (0.12, H_TIP + 1.48),
                 (0.11, H_TIP + 1.7), (0.22, H_TIP + 2.2), (0.27, H_TIP + 2.9), (0.22, H_TIP + 3.6), (0.09, H_TIP + 3.95),
                 (0.09, H_TIP + 4.2), (0.17, H_TIP + 4.45), (0.17, H_TIP + 4.8), (0.06, H_TIP + 5.05),
                 (0.035, H_TIP + 6.45), (0.0, H_TIP + 6.75)], GOLD, 14)
    k = (H_TOP - H_TIP) / 6.75                                   # shortened to the 66.90 m of the sources
    fin.v[:, 1] = np.where(fin.v[:, 1] > H_TIP, H_TIP + (fin.v[:, 1] - H_TIP) * k, fin.v[:, 1])
    parts.append(fin)
    return parts


# ── The site: platform, park, the stub of the Genoese wall, houses, trees ────
PLATFORM = [(4.6, 13.3), (10.0, 7.8), (12.1, 1.9), (11.8, -5.0), (6.9, -12.5), (2.2, -15.2), (-5.6, -11.5),
            (-11.2, -7.2), (-13.3, -0.5), (-11.2, 6.2), (-5.0, 9.0), (-1.5, 12.8)]
PARK = [(16.86, -20.46), (19.22, -19.46), (20.73, -18.82), (21.94, -16.69), (21.3, -14.49), (22.37, -11.5),
        (18.65, -3.97), (21.44, -1.77), (23.94, 0.22), (24.09, 3.84), (20.87, 5.33), (19.79, 6.76),
        (18.94, 11.72), (17.8, 13.64), (15.01, 12.3), (12.5, 9.0), (11.6, 2.0), (11.6, -5.0), (6.6, -12.4),
        (5.28, -23.59), (8.0, -22.59), (11.08, -19.25), (14.01, -20.38)]
PARK_Y = -3.6
CITY_WALL = [(24.43, -10.52), (22.36, -18.55), (18.1, -25.87), (9.41, -29.97), (0.57, -30.11)]
# OSM building outlines (model x, z) around the square, with storeys seen on the photos
HOUSES = [
    ("569933319 Anemon Hotel", [(-30.12, 3.6), (-14.23, -3.33), (-9.45, 9.26), (-19.13, 17.13), (-21.95, 19.26)], 6, (0.90, 0.88, 0.82)),
    ("165516439", [(-31.35, 1.87), (-15.52, -5.06), (-21.1, -12.06), (-32.02, -24.37), (-43.86, -15.19)], 4, (0.82, 0.74, 0.62)),
    ("546577738", [(-19.13, 17.13), (-9.56, 25.27), (-7.89, 20.94), (-7.82, 17.59), (-8.83, 10.12), (-9.45, 9.26)], 5, (0.86, 0.78, 0.66)),
    ("546577737", [(-27.87, 26.32), (-29.21, 24.75), (-21.95, 19.26), (-19.13, 17.13), (-9.56, 25.27), (-13.45, 31.02),
                   (-17.67, 33.7), (-19.37, 34.37), (-22.74, 31.58)], 5, (0.80, 0.80, 0.78)),
    ("569936660", [(6.87, 14.45), (1.17, 20.28), (7.26, 26.17), (11.97, 21.36), (12.97, 20.33)], 4, (0.88, 0.80, 0.70)),
    ("717055331", [(11.97, 21.36), (15.22, 24.14), (10.37, 29.39), (7.26, 26.17)], 4, (0.84, 0.70, 0.60)),
    ("546577739", [(-7.25, 29.49), (5.86, 40.96), (12.31, 32.9), (0.78, 20.98)], 5, (0.90, 0.86, 0.74)),
]


def slope(x, z):
    """Rough lie of the ground around the platform (from the SRTM terrain): falling east and south."""
    return float(np.clip(-0.035 * x - 0.10 * z, -4.0, 2.0))


def platform():
    parts = []
    pv = extrude(PLATFORM, FOUND, 0.0, RUBBLE)
    pv.paint(lambda v: np.where((v[:, 1] > -0.01)[:, None], PAVE[None, :] * (0.92 + 0.12 * fbm(v, 0.6, 7, 2)[:, None]),
                                RUBBLE[None, :] * (0.85 + 0.25 * fbm(v * np.array([1, 2.5, 1]), 0.8, 8, 3)[:, None])))
    parts.append(pv)
    # a low curb round the edge and an iron railing on the high sides (east and south, over the park and streets)
    curb = offset(PLATFORM, 0.0)
    for i in range(len(curb)):
        p, q = np.array(curb[i]), np.array(curb[(i + 1) % len(curb)])
        mid = (p + q) / 2
        if mid[0] > 2 or mid[1] > 8:
            L = np.linalg.norm(q - p)
            nseg = max(2, int(L / 1.6))
            pts = [(p + (q - p) * t) for t in np.linspace(0, 1, nseg + 1)]
            parts.append(tube([(x, 1.05, z) for x, z in pts], 0.03, IRON, 4))
            for x, z in pts:
                parts.append(B(x - 0.03, x + 0.03, 0.0, 1.05, z - 0.03, z + 0.03, IRON))
    parts.append(extrude(offset(PLATFORM, 0.15), -0.4, 0.18, PAVE * 0.85, holes=[offset(PLATFORM, -0.35)]))
    return parts


def park():
    parts = []
    g = extrude(PARK, FOUND - 2, PARK_Y, RUBBLE)
    g.paint(lambda v: np.where((v[:, 1] > PARK_Y - 0.01)[:, None], GRASS[None, :] * (0.85 + 0.3 * fbm(v, 0.3, 17, 3)[:, None]),
                               RUBBLE[None, :] * (0.85 + 0.25 * fbm(v * np.array([1, 2.5, 1]), 0.8, 18, 3)[:, None])))
    parts.append(g)
    # ivy on the retaining wall of the platform above the park (photos from Fırçacı Sokağı)
    for x, z in ((11.9, -3.0), (11.5, 3.5), (9.0, -9.5)):
        m = sphere(1.6, IVY, 8, 5).S(0.35, 1.3, 1.6).T(x + 0.2, PARK_Y + 1.6, z)
        parts.append(tint(crumple(m, 0.3, 1.0, int(abs(x * 10 + z))), IVY, 19, 0.3, 0.8))
    # a gravel path and two benches
    parts.append(extrude([(13.5, -12.0), (15.0, -12.0), (16.0, 8.0), (14.5, 8.0)], PARK_Y - 0.1, PARK_Y + 0.04, (0.72, 0.66, 0.56)))
    for z in (-6.0, 2.0):
        parts.append(B(16.3, 16.8, PARK_Y, PARK_Y + 0.45, z - 0.9, z + 0.9, (0.38, 0.26, 0.17)))
    return parts


def city_wall():
    """The stub of the Genoese wall of Pera north-east of the tower: rough rubble 2.4 m thick, ruinous top, ivy."""
    pts = np.array(CITY_WALL)
    line = [pts[0]]
    for p, q in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.linalg.norm(q - p) / 1.5))
        line += [p + (q - p) * t for t in np.linspace(0, 1, n + 1)[1:]]
    line = np.array(line)
    left, right = [], []
    for i in range(len(line)):
        d = line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)]
        d = d / np.linalg.norm(d)
        nrm = np.array([-d[1], d[0]])
        left.append(tuple(line[i] + nrm * 1.2)); right.append(tuple(line[i] - nrm * 1.2))
    outline = left + right[::-1]
    top = PARK_Y + 4.2
    m = extrude(outline, FOUND - 3, top, RUBBLE)
    hi = m.v[:, 1] > top - 0.01
    m.v[hi, 1] += (fbm(m.v[hi] * np.array([1, 0, 1]), 0.18, 41, 3) - 0.5) * 2.4
    m.v[hi, 1] += np.maximum(0.0, -0.17 * (m.v[hi, 2] + 10.0))       # the ground rises to the north, behind it

    def col(v):
        c = RUBBLE[None, :] * (0.78 + 0.34 * fbm(v * np.array([1, 2.4, 1]), 0.9, 30, 3)[:, None])
        ivy = (fbm(v, 0.22, 33, 2) > 0.58)[:, None]
        return np.where(ivy, IVY[None, :] * (0.9 + 0.2 * fbm(v, 1.3, 34, 2)[:, None]), c)
    return [m.paint(col)]


def hip_roof(P, y, rise, over=0.45):
    """A simple tiled roof over an outline: the eaves ring joined to a shrunken ridge ring, capped flat."""
    eave = offset(P, over)
    w = min(np.ptp(np.array(P)[:, 0]), np.ptp(np.array(P)[:, 1]))
    inner = offset(P, -min(0.42 * w, 4.5))
    from meshkit import ring_area
    if ring_area(inner) * ring_area(P) <= 0:
        inner = offset(P, -0.3 * w)
    E = np.array(eave); I = np.array(inner)
    if ring_area(E) < 0:
        E = E[::-1]; I = I[::-1]
    out = []
    n = len(E)
    for i in range(n):
        j = (i + 1) % n
        v = [(E[i][0], y, E[i][1]), (E[j][0], y, E[j][1]), (I[j][0], y + rise, I[j][1]), (I[i][0], y + rise, I[i][1])]
        out.append(Mesh(v, [(0, 2, 1), (0, 3, 2)], TILE))
    from meshkit import cap
    out.append(cap([tuple(p) for p in I], y + rise, TILE * 0.95))
    m = merge(out)
    return tint(m, TILE, 200 + n, 0.18, 0.6)


def houses():
    parts = []
    for i, (name, P, floors, col) in enumerate(HOUSES):
        base = min(slope(x, z) for x, z in P)
        h = floors * 3.15 + 0.6
        top = base + h
        body = extrude(P, base - 8.0, top, col)
        parts.append(tint(body, col, 300 + i, 0.08, 0.15))
        parts.append(extrude(offset(P, 0.25), top - 0.35, top, np.asarray(col) * 0.9))           # cornice
        parts.append(hip_roof(P, top, 2.2))
        # windows on every façade, storey by storey
        for a_, b_ in zip(P, P[1:] + P[:1]):
            a_, b_ = np.array(a_), np.array(b_)
            L = float(np.linalg.norm(b_ - a_))
            if L < 3.0:
                continue
            d = (b_ - a_) / L
            from meshkit import ring_area
            sgn = 1 if ring_area(P) > 0 else -1
            nrm = np.array([d[1], -d[0]]) * sgn                       # outward normal
            nw = int(L / 2.6)
            for f in range(floors):
                y0 = base + 1.0 + f * 3.15 if f else base + 0.6
                hh = 1.75 if f else 2.4
                for w_ in range(nw):
                    c_ = a_ + d * L * (w_ + 0.5) / nw + nrm * 0.04
                    x0, z0 = c_ - d * 0.55, c_ + d * 0.55
                    v = [(x0[0], y0, x0[1]), (z0[0], y0, z0[1]), (z0[0], y0 + hh, z0[1]), (x0[0], y0 + hh, x0[1])]
                    parts.append(Mesh(v, [(0, 1, 2), (0, 2, 3)], GLASS if f else (0.25, 0.20, 0.16)))
    return parts


def tree(x, z, y, h, crown, seed, col=(0.30, 0.42, 0.20)):
    rr = np.random.default_rng(seed)
    out = []
    bk = (0.36, 0.30, 0.24)
    tr = 0.12 + 0.012 * h
    out.append(tube([(x, y - 0.3, z), (x + rr.normal(0, 0.2), y + h * 0.45, z + rr.normal(0, 0.2))], tr, bk, 6))
    for k in range(7):
        a = rr.uniform(0, 2 * math.pi)
        d = rr.uniform(0.2, 0.75) * crown
        cy = y + h * rr.uniform(0.55, 0.85)
        r = crown * rr.uniform(0.42, 0.6)
        m = sphere(r, col, 9, 5).S(1, 0.8, 1)
        crumple(m, r * 0.3, 1.3 / r, seed + k)
        m.T(x + d * math.cos(a), cy, z + d * math.sin(a))
        lo = cy - r

        def shade(v, lo=lo, r=r, k=k):
            t = np.clip((v[:, 1] - lo) / (2 * r), 0, 1)
            kk = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed + k) - 0.5)
            return np.clip(np.outer(kk, col), 0, 1)
        out.append(m.paint(shade))
    return out


def palm(x, z, y, h, seed):
    rr = np.random.default_rng(seed)
    out = [tube([(x, y - 0.3, z), (x + 0.2, y + h * 0.5, z + 0.1), (x + 0.1, y + h, z)], 0.28, (0.45, 0.38, 0.30), 7)]
    for k in range(14):
        a = k * 2 * math.pi / 14 + rr.uniform(-0.1, 0.1)
        L = rr.uniform(2.6, 3.3)
        p0 = (x + 0.1, y + h, z)
        p1 = (x + 0.1 + L * 0.6 * math.cos(a), y + h + 0.8, z + L * 0.6 * math.sin(a))
        p2 = (x + 0.1 + L * math.cos(a), y + h - 0.6, z + L * math.sin(a))
        out.append(tube([p0, p1, p2], 0.22, (0.30, 0.44, 0.20), 3).S(1, 1, 1))
    return out


def trees():
    parts = []
    # on the platform at the foot of the tower (ailanthus, plane and lime trees in the photos), clear of the entrance
    for x, z, h, cr, s in ((-10.0, -4.0, 9.5, 3.4, 1), (-9.4, 3.8, 8.0, 3.0, 2), (-3.5, -12.2, 9.0, 3.2, 3),
                           (4.5, -12.0, 8.5, 3.0, 4), (10.2, -2.5, 8.0, 2.8, 5), (9.0, 5.5, 7.5, 2.8, 6),
                           (-5.5, 10.0, 6.5, 2.4, 7)):
        parts += tree(x, z, 0.0, h, cr, 500 + s)
    parts += palm(5.0, 11.3, 0.0, 6.5, 77)
    # in the park below
    for x, z, h, cr, s in ((15.5, -15.0, 11.0, 4.0, 11), (19.0, -7.0, 10.0, 3.8, 12), (17.0, 4.5, 11.5, 4.2, 13),
                           (21.0, 1.5, 9.0, 3.4, 14), (13.8, 10.5, 8.5, 3.2, 15), (10.5, -17.0, 9.5, 3.4, 16)):
        parts += tree(x, z, PARK_Y, h, cr, 600 + s, (0.28, 0.40, 0.19))
    # a cypress by the park, as on the photos
    m = sphere(1.0, (0.18, 0.30, 0.16), 9, 7).S(1.0, 5.5, 1.0)
    crumple(m, 0.25, 1.4, 900)
    parts.append(m.T(19.5, PARK_Y + 5.5, -12.0))
    return parts


def main():
    out = ROOT / "models" / "Q91274"
    out.mkdir(parents=True, exist_ok=True)
    tower = merge(shaft() + entrance() + pavilion())
    r = roof()
    cone, finial = merge(r[:-1]), r[-1]
    site = merge(platform() + park() + city_wall() + houses() + trees())
    parts = [("galata_tower", tower), ("cone", cone), ("finial", finial, {"material": "gilt"}), ("site", site)]
    tris, size = write_glb(out / "model.glb", parts, roughness=0.9, materials={"gilt": METAL})
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
