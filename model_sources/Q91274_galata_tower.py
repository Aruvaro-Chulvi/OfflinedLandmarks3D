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
import archkit as A  # noqa: E402
import townkit as K  # noqa: E402
from archkit import add, at, bx, deck, limb, op, save, up  # noqa: E402
from meshkit import crumple, lathe, noise3  # noqa: E402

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


# ── Drawing with archkit ─────────────────────────────────────────────────────
C3 = lambda *c: np.array(c, float)                              # noqa: E731
RN = np.random.default_rng(1348)
STN = C3(0.66, 0.62, 0.54)                                      # the mixed rubble of the shaft
LIME, LIME_D = C3(0.80, 0.77, 0.70), C3(0.62, 0.59, 0.53)
BRK, LED = C3(0.60, 0.37, 0.28), C3(0.50, 0.545, 0.57)
GLS, GD, IRN = C3(0.16, 0.24, 0.32), C3(0.88, 0.68, 0.25), C3(0.12, 0.12, 0.13)
MRB, PAV, RUB = C3(0.87, 0.86, 0.82), C3(0.60, 0.58, 0.54), C3(0.50, 0.46, 0.39)
TILE_ = C3(0.60, 0.34, 0.24)
SEG = 56


def rad(y):
    return R_FOOT + (R_TOP - R_FOOT) * max(y, 0) / H_SHAFT


def facet(a, r):
    """Local axes on the round wall: a in degrees from the south door, w = 0 on the radius r."""
    return at(a, r * math.sin(math.radians(a)), r * math.cos(math.radians(a)))


def shaft():
    """The rubble courses: every block row a little different, darker and rougher below the first brick band."""
    ys = np.concatenate([[FOUND], np.arange(0, H_SHAFT, 1.12), [H_SHAFT]])
    q = np.random.default_rng(5)
    for j, (y0, y1) in enumerate(zip(ys, ys[1:])):
        for i in range(SEG):
            a, b = 2 * math.pi * i / SEG, 2 * math.pi * (i + 1) / SEG
            r0, r1 = rad(y0), rad(y1)
            c = STN * q.uniform(0.95, 1.05) * (0.80 + 0.16 * min(1, y0 / 13.5) if y0 < 13 else 1.0)
            c = c * (C3(1.02, 1.0, 0.97) if q.random() < 0.3 else C3(0.985, 1.0, 1.015) if q.random() < 0.3 else 1.0)
            m = (a + b) / 2
            add("mamposteria", [(r0 * math.sin(a), y0, r0 * math.cos(a)), (r0 * math.sin(b), y0, r0 * math.cos(b)), (r1 * math.sin(b), y1, r1 * math.cos(b)), (r1 * math.sin(a), y1, r1 * math.cos(a))], c, (math.sin(m), 0, math.cos(m)))
    for y in (13.2, 17.17, 6.2):                                # the brick bands of the repairs
        r = rad(y) + 0.05
        A.lat("ladrillo", [(r - 0.08, y), (r, y + 0.02), (r, y + 0.34), (r - 0.08, y + 0.36)], BRK * 0.95, SEG)

    def win(a, w, y0, y1, r, brick=0.2, lights=True):
        with facet(a, r * math.cos(math.pi / SEG)):
            o = op(0, w, y0, y1, w * 0.62)
            if brick:
                A.strip("ladrillo", A.shape(o, brick, 5)[1:], A.shape(o, 0, 5)[1:], BRK, 0.12)
                bx("piedra", -w / 2 - 0.2, w / 2 + 0.2, y0 - 0.2, y0, -0.1, 0.2, LIME, "xXyYZ")
            A.flat("glass", A.shape(o, 0.0, 5), GLS, 0.09)
            if lights:
                bx("madera", -0.03, 0.03, y0, y1 - 0.05, 0.05, 0.14, C3(0.3, 0.22, 0.16), "xXZ"); bx("madera", -w / 2, w / 2, y1 - w * 0.62 - 0.04, y1 - w * 0.62 + 0.03, 0.05, 0.14, C3(0.3, 0.22, 0.16), "yYZ")
    for k in range(N):
        win((k + 0.5) * 360 / N, 0.72, 31.2, 32.55, rad(31.8))
    for k in range(7):
        win(k * 360 / 7, 1.25, 27.9, 30.25, rad(29))
        with facet((k + 0.5) * 360 / 7, rad(28.9) * math.cos(math.pi / SEG)):
            A.disc("ladrillo", 0, 28.9, 0.38, BRK, 0.08, 12); A.disc("hierro", 0, 28.9, 0.22, IRN, 0.11, 10)
    for y, n, w, h, seed in ((9.8, 5, 0.32, 0.95, 1), (14.4, 6, 0.36, 1.0, 2), (18.5, 6, 0.36, 1.0, 3), (21.7, 7, 0.42, 0.85, 4), (25.0, 7, 0.34, 0.75, 5), (5.0, 3, 0.3, 0.9, 6)):
        rr = np.random.default_rng(seed)
        for k in range(n):
            with facet((k + rr.uniform(0.2, 0.8)) * 360 / n, rad(y) * math.cos(math.pi / SEG)):
                bx("piedra", -w / 2 - 0.16, w / 2 + 0.16, y + h, y + h + 0.22, 0, 0.1, LIME * 0.9, "xXyYZ"); A.rect("hierro", -w / 2, w / 2, y, y + h, IRN, 0.06)


def entrance():
    """The raised marble door on the south axis, its inscription of 1832 and the stairs on both sides."""
    with facet(0, R_FOOT - 0.12):
        o = op(0, 1.55, 1.2, 4.2, 0)
        bx("marmol", -1.45, 1.45, 1.2, 5.35, 0, 0.3, MRB, "xXZ"); A.rect("madera", -0.78, 0.78, 1.2, 4.2, C3(0.30, 0.20, 0.13), 0.33); A.band("marmol", o, 0.22, MRB * 1.04, 0.38)
        for u in (-1.18, 1.18):
            bx("marmol", u - 0.2, u + 0.2, 1.2, 5.0, 0.3, 0.45, MRB * 1.03, "xXyYZ")
        for u in (-0.4, 0.4):
            for y in (1.5, 2.9):
                A.rect("madera", u - 0.26, u + 0.26, y, y + 1.1, C3(0.38, 0.26, 0.17), 0.345)
        A.cornice("marmol", -1.75, 1.75, 5.3, 0.4, 0.4, MRB, 0.25, ends=True)
        bx("marmol", -1.9, 1.9, 5.85, 7.15, 0, 0.24, MRB * 0.95, "xXyYZ")
        for u in (-1.35, -0.45, 0.45, 1.35):
            A.rect("gilt", u - 0.38, u + 0.38, 6.0, 7.0, GD * 0.9, 0.26); A.rect("piedra", u - 0.34, u + 0.34, 6.04, 6.96, C3(0.16, 0.24, 0.20), 0.28)
            for y in (6.2, 6.42, 6.64, 6.84):
                A.bar("gilt", (u - 0.27, y - 0.03), (u + 0.27, y + 0.03), 0.06, GD, 0.30)
        o = op(0, 0.9, 7.9, 9.3, 0.45)
        A.band("ladrillo", o, 0.24, BRK, 0.2); A.flat("hierro", A.shape(o), IRN, 0.17)
        bx("marmol", -1.7, 1.7, -0.5, 1.2, 0, 1.9, MRB, "xXZY")
        for s in (-1, 1):
            for i in range(6):
                bx("marmol", *sorted((s * (1.7 + 0.34 * i), s * (2.04 + 0.34 * i))), -0.5, 1.0 - 0.2 * i, -0.3, 1.8, MRB * (0.97 if i % 2 else 1.0), "xXZY")
            limb("hierro", (s * 3.8, 1.0, 1.75), (s * 1.7, 2.25, 1.75), 0.04, 0.04, IRN, 4); limb("hierro", (s * 1.7, 2.25, 1.75), (s * 0.9, 2.25, 1.8), 0.04, 0.04, IRN, 4)
            for i in range(9):
                u = 0.9 + 0.36 * i
                yb = 1.2 if u < 1.7 else 1.2 - (u - 1.7) * 0.59
                bx("hierro", s * u - 0.02, s * u + 0.02, yb, yb + 1.04, 1.73, 1.77, IRN, "xXzZ")


def top():
    """The corbelled cornice, the arcade of 14 deep niches with brick vaults, the balcony, the drum and the lead cone."""
    A.lat("piedra", [(R_TOP - 0.02, 33.2), (8.24, 33.3), (8.24, 33.55), (8.36, 33.6), (8.36, 33.85), (8.9, 34.75), (8.9, 34.95), (9.06, 35.05), (9.06, H_ARC), (R_BACK - 0.1, H_ARC)], LIME * 0.95, SEG)
    for i in range(SEG):                                        # the row of little corbels
        with facet((i + 0.5) * 360 / SEG, 8.3):
            bx("piedra", -0.16, 0.16, 33.9, 34.6, 0, 0.42, LIME_D, "xXyZ")
    bay_ = 2 * math.pi / N
    ch, apo = 2 * 8.45 * math.sin(bay_ / 2), 8.45 * math.cos(bay_ / 2)
    for k in range(N):
        with facet(k * 360 / N, apo):
            o = op(0, 2 * ARCH_R, H_ARC, H_SPRING + ARCH_R, ARCH_R)
            A.wall("piedra", -ch / 2, ch / 2, H_ARC, H_BAND, LIME, 0, [o], 6)
            d = apo - R_BACK
            A.recess("ladrillo", o, d, BRK * 1.05, LIME * 0.9, 0, pane=True, pmat="piedra", n=6)
            for s in (-1, 1):                                   # the piers are stone up to the imposts, the vaults brick
                add("piedra", [(s * ARCH_R * 0.995, H_ARC, 0), (s * ARCH_R * 0.995, H_ARC, -d), (s * ARCH_R * 0.995, H_SPRING - 0.1, -d), (s * ARCH_R * 0.995, H_SPRING - 0.1, 0)], LIME * 0.94, (-s, 0, 0))
                bx("piedra", *sorted((s * (ARCH_R - 0.1), s * ch / 2)), H_SPRING - 0.3, H_SPRING - 0.04, -0.5, 0.12, LIME * 1.03, "xXyYZ")
            A.band("ladrillo", o, 0.24, BRK * 1.1, 0.03, n=6); A.band("piedra", op(0, 2 * ARCH_R + 0.48, H_ARC, H_SPRING + ARCH_R + 0.24, ARCH_R + 0.24), 0.12, LIME * 1.05, 0.07, n=6)
            w = op(0, 1.15, 36.2, 38.75, 0.575)
            A.flat("glass", A.shape(w, 0, 5), GLS * RN.uniform(0.9, 1.3), -d + 0.05); A.band("piedra", w, 0.18, LIME * 1.02, -d + 0.09, n=5); bx("madera", -0.035, 0.035, 36.2, 38.7, -d + 0.04, -d + 0.1, C3(0.32, 0.25, 0.2), "xXZ"); A.rect("madera", -0.57, 0.57, 38.1, 38.17, C3(0.32, 0.25, 0.2), -d + 0.095)
            bx("piedra", -0.1, 0.1, 40.3, 40.75, 0, 0.16, LIME, "xXyYZ")
    A.lat("piedra", [(8.42, H_BAND - 0.25), (8.55, H_BAND - 0.2), (8.55, H_BAND), (8.9, 41.5), (8.9, 41.62), (9.05, 41.7), (9.05, H_BALC), (R_DRUM - 0.1, H_BALC)], LIME * 0.97, SEG)
    for i in range(SEG):
        with facet((i + 0.5) * 360 / SEG, 8.45):
            bx("piedra", -0.13, 0.13, H_BAND, 41.55, 0, 0.42, LIME_D, "xXyZ")
    for k in range(N):                                          # posts with stone balls and the iron railing
        a = (k + 0.5) * 360 / N
        with facet(a, 8.72):
            bx("piedra", -0.2, 0.2, H_BALC, H_BALC + 1.12, -0.2, 0.2, LIME, "xXzZY"); A.ball("piedra", 0, H_BALC + 1.32, 0, 0.22, LIME * 1.05, 8)
        with facet(k * 360 / N, 8.72 * math.cos(bay_ / 2)):
            h = 8.72 * math.sin(bay_ / 2)
            for y, t in ((H_BALC + 1.02, 0.07), (H_BALC + 0.12, 0.05), (H_BALC + 0.8, 0.04)):
                bx("hierro", -h, h, y, y + t, -0.03, 0.03, IRN, "yYzZ")
            for j in range(11):
                u = -h + 2 * h * (j + 1) / 12
                bx("hierro", u - 0.02, u + 0.02, H_BALC + 0.12, H_BALC + 1.05, -0.02, 0.02, IRN, "xXzZ")
    dr = 2 * R_DRUM * math.sin(bay_ / 2)
    for k in range(N):
        with facet(k * 360 / N, R_DRUM * math.cos(bay_ / 2)):
            o = op(0, 1.3, H_BALC + 0.1, 45.0, 0.65)
            A.wall("piedra", -dr / 2, dr / 2, H_BALC, H_EAVE, LIME, 0, [o], 5); A.recess("piedra", o, 0.3, LIME * 0.85, GLS, 0, pane=True, pmat="glass", n=5); A.band("piedra", o, 0.2, LIME * 1.05, 0.07, n=5)
            bx("madera", -0.04, 0.04, H_BALC + 0.1, 44.9, -0.28, -0.2, C3(0.32, 0.25, 0.2), "xXZ"); A.rect("madera", -0.65, 0.65, 44.25, 44.33, C3(0.32, 0.25, 0.2), -0.24)
            bx("piedra", -dr / 2, -dr / 2 + 0.32, H_BALC, H_EAVE - 0.3, 0, 0.1, LIME * 1.03, "XZ"); bx("piedra", dr / 2 - 0.32, dr / 2, H_BALC, H_EAVE - 0.3, 0, 0.1, LIME * 1.03, "xZ")
    q = np.random.default_rng(9)
    for i in range(26):                                         # the visitors on the balcony
        a = q.uniform(0, 360)
        with facet(a, 8.25):
            person_(0, H_BALC, 0, q)
    A.lat("piedra", [(R_DRUM - 0.15, 45.6), (7.55, 45.75), (7.55, 45.9), (7.9, 46.15), (8.0, 46.2), (8.0, 46.42)], LIME, SEG)
    y0 = H_EAVE + 0.42                                          # the cone, sheet by sheet between its seams
    ys = [y0, y0 + 0.85] + list(np.linspace(y0 + 0.85, H_TIP, 9)[1:])
    r = lambda y: 8.12 - 0.62 * (y - y0) / 0.85 if y < y0 + 0.85 else 7.5 * (H_TIP - y) / (H_TIP - y0 - 0.85)              # noqa: E731
    A.lat("lead", [(7.9, y0 - 0.02), (8.12, y0)], LED * 0.7, SEG)
    for j, (a0, a1) in enumerate(zip(ys, ys[1:])):
        for i in range(SEG):
            t0, t1 = 2 * math.pi * i / SEG, 2 * math.pi * (i + 1) / SEG
            P = [(r(a0) * math.sin(t0), a0, r(a0) * math.cos(t0)), (r(a0) * math.sin(t1), a0, r(a0) * math.cos(t1)), (r(a1) * math.sin(t1), a1, r(a1) * math.cos(t1)), (r(a1) * math.sin(t0), a1, r(a1) * math.cos(t0))]
            add("lead", P if r(a1) > 0.01 else P[:3], LED * q.uniform(0.86, 1.13), (math.sin((t0 + t1) / 2), 0.5, math.cos((t0 + t1) / 2)))
    for i in range(0, SEG, 2):
        t = 2 * math.pi * i / SEG
        P = [(r(y) * math.sin(t), y, r(y) * math.cos(t)) for y in (y0, y0 + 0.85, H_TIP - 1.5)]
        for a, b in zip(P, P[1:]):
            limb("lead", a, b, 0.055, 0.045, LED * 0.8, 3)
    for a in (0, 90, 180, 270):                                 # four dormers to the cardinal points
        with facet(a, 0):
            yb, yt = 49.3, 51.1
            z = r(yb) + 0.12
            bx("lead", -0.72, 0.72, yb - 0.3, yt, z - 2.6, z, LED * 0.92, "xXZ"); o = op(0, 0.75, yb + 0.2, yt - 0.15, 0.375)
            A.flat("glass", A.shape(o, 0, 4), GLS, z + 0.03); A.band("piedra", o, 0.12, LIME, z + 0.05, n=4)
            for s in (-1, 1):
                add("lead", [(s * 0.92, yt - 0.05, z + 0.2), (0, yt + 0.8, z + 0.2), (0, yt + 0.8, z - 3.6), (s * 0.92, yt - 0.05, z - 3.0)], LED, (s, 1, 0))
            add("lead", [(-0.9, yt, z + 0.15), (0.9, yt, z + 0.15), (0, yt + 0.76, z + 0.15)], LED * 0.95, (0, 0, 1))
    k = (H_TOP - H_TIP) / 6.75
    A.lat("gilt", [(rr, H_TIP + (y * k if y > 0 else y)) for rr, y in ((0.55, -0.8), (0.42, 0.15), (0.18, 0.4), (0.44, 0.7), (0.58, 1.05), (0.44, 1.4), (0.14, 1.65), (0.3, 2.3), (0.36, 3.0), (0.28, 3.6), (0.1, 4.0), (0.22, 4.5), (0.2, 4.85), (0.07, 5.1), (0.04, 6.45), (0.0, 6.75))], GD, 10)


def person_(x, y, z, q, mat="tela"):
    C = (C3(0.22, 0.26, 0.36), C3(0.55, 0.20, 0.20), C3(0.82, 0.80, 0.76), C3(0.16, 0.16, 0.18), C3(0.35, 0.45, 0.42), C3(0.72, 0.52, 0.30), C3(0.45, 0.36, 0.30))
    h = q.uniform(0.92, 1.06)
    limb(mat, (x, y, z), (x, y + 0.85 * h, z), 0.13, 0.16, C[int(q.integers(7))] * 0.7, 4); limb(mat, (x, y + 0.85 * h, z), (x, y + 1.46 * h, z), 0.2, 0.18, C[int(q.integers(7))], 4); A.ball(mat, x, y + 1.62 * h, z, 0.13, C3(0.70, 0.54, 0.44), 4)


# ── The site ─────────────────────────────────────────────────────────────────
def rough_wall(P, y0, y1, c, mat="mamposteria", hole=False):
    P = K.ccw(P)
    for a, b, L in A.sides(P):
        with A.side(a, b):
            n = max(1, int(L / 2.5))
            for i in range(n):
                A.rect(mat, -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n, y0, y1, c * RN.uniform(0.88, 1.1), 0)


def platform():
    rough_wall(PLATFORM, FOUND, 0.02, RUB)
    ring_ = [(8.0 * math.sin(t), 8.0 * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 25)[:-1]]
    deck("empedrado", K.ccw(PLATFORM), 0.02, PAV, holes=[ring_])
    A.mould("piedra", K.ccw(PLATFORM), [(0.12, -0.35), (0.12, 0.2), (-0.3, 0.2), (-0.3, 0.0)], LIME * 0.85)
    for a, b, L in A.sides(K.ccw(PLATFORM)):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if m[0] < 2 and m[1] < 8 or m[1] > 9 and m[0] < 5:
            continue
        with A.side(a, b):
            for y in (0.55, 1.12):
                bx("hierro", -L / 2, L / 2, y, y + 0.06, -0.12, -0.06, IRN, "yYzZ")
            for i in range(int(L / 0.3) + 1):
                u = -L / 2 + L * i / int(L / 0.3)
                bx("hierro", u - 0.02, u + 0.02, 0.2, 1.15, -0.11, -0.07, IRN, "xXzZ")
    q = np.random.default_rng(3)
    for i in range(46):                                         # the queue and the people of the square
        x, z = (q.uniform(-3.5, 4.0), q.uniform(10.3, 12.4)) if i < 20 else (RN.uniform(8.9, 11.0) * math.sin(6.28 * i / 46), RN.uniform(8.9, 10.2) * math.cos(6.28 * i / 46))
        if K.in_poly(x, z, PLATFORM):
            person_(x, 0.02, z, q)
    for x, z in ((-7.5, 8.0), (8.6, 7.4), (10.6, -6.0), (-10.8, -5.2)):
        limb("hierro", (x, 0, z), (x, 3.6, z), 0.07, 0.05, IRN, 5); A.ball("piedra", x, 3.85, z, 0.24, C3(0.95, 0.93, 0.85), 7)


def park():
    rough_wall(PARK, FOUND - 2, PARK_Y, RUB); deck("cesped", K.ccw(PARK), PARK_Y, C3(0.33, 0.44, 0.21))
    deck("empedrado", [(13.5, -12.0), (15.0, -12.0), (16.0, 8.0), (14.5, 8.0)][::-1], PARK_Y + 0.04, C3(0.66, 0.60, 0.51))
    for z in (-6.0, 2.0):
        bx("madera", 16.3, 16.8, PARK_Y + 0.38, PARK_Y + 0.46, z - 0.9, z + 0.9, C3(0.42, 0.28, 0.18)); bx("madera", 16.75, 16.82, PARK_Y + 0.5, PARK_Y + 0.95, z - 0.9, z + 0.9, C3(0.42, 0.28, 0.18)); bx("hierro", 16.4, 16.7, PARK_Y, PARK_Y + 0.38, z - 0.7, z + 0.7, IRN)
    for i, (x, z) in enumerate(((12.0, -3.0), (11.9, 3.5), (9.4, -9.5), (12.1, 0.4), (11.0, -6.4))):
        A.clump(x + 0.4, PARK_Y + 1.6, z, 1.3, C3(0.20, 0.32, 0.14), i + 4, 7, 1.3)


def city_wall():
    """The stub of the Genoese wall: rough rubble, a broken top, ivy."""
    P = [np.array(p, float) for p in CITY_WALL]
    q = np.random.default_rng(12)
    L = [P[0]]
    for a, b in zip(P, P[1:]):
        n = max(1, int(np.linalg.norm(b - a) / 1.7))
        L += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    T = []
    for i, p in enumerate(L):
        d = L[min(i + 1, len(L) - 1)] - L[max(i - 1, 0)]
        d = d / np.linalg.norm(d)
        m = np.array((-d[1], d[0]))
        y = PARK_Y + 4.4 + q.uniform(-1.1, 1.0) + max(0, -0.17 * (p[1] + 10))
        T.append((p + m * 1.1, p - m * 1.1, y, m))
    for (a, b, y0, m), (c, d, y1, _) in zip(T, T[1:]):
        for p, r, s in ((a, c, 1), (b, d, -1)):
            add("mamposteria", [(p[0], FOUND - 3, p[1]), (r[0], FOUND - 3, r[1]), (r[0], y1, r[1]), (p[0], y0, p[1])], RUB * q.uniform(0.85, 1.12), (s * m[0], 0, s * m[1]))
        up("mamposteria", [(a[0], y0, a[1]), (c[0], y1, c[1]), (d[0], y1, d[1]), (b[0], y0, b[1])], RUB * 0.95)
    for t, s in ((T[0], -1), (T[-1], 1)):
        a, b, y, m = t
        add("mamposteria", [(a[0], FOUND - 3, a[1]), (b[0], FOUND - 3, b[1]), (b[0], y, b[1]), (a[0], y, a[1])], RUB, (-s * -m[1], 0, s * -m[0]))
    for i in range(2, len(T), 4):
        a, b, y, m = T[i]
        A.clump(a[0], y - 0.4, a[1], 1.1, C3(0.21, 0.33, 0.15), i, 6, 1.0)


def houses():
    """The houses of the square: plastered fronts of four to six storeys, bays on brackets, balconies, shops below."""
    for i, (_, P, floors, col) in enumerate(HOUSES):
        P = K.simplify(K.ccw(P), 0.15, 1.2, 0.5)
        q = np.random.default_rng(70 + i)
        base = max(slope(x, z) for x, z in P)
        g, h = 3.9, 3.2
        top_ = base + g + h * (floors - 1) + 0.5
        col, trim = np.array(col) * 0.92, C3(0.92, 0.90, 0.85)
        for a, b, L in A.sides(P):
            with A.side(a, b):
                n = max(1, int(L / 2.7))
                us = [-L / 2 + L * (k + 0.5) / n for k in range(n)]
                party = L < 3.2
                sh = [] if party else [op(u, min(2.0, L / n - 0.6), base + 0.35, base + 3.1, 0) for u in us]
                A.wall("plaster", -L / 2, L / 2, base - 8, base + g, col * 0.86, 0, sh)
                for o in sh:
                    A.recess("madera", o, 0.35, C3(0.25, 0.2, 0.17), GLS * 0.9, 0, pane=True, pmat="glass")
                    if q.random() < 0.45:                       # the awnings of the shops
                        c = (C3(0.62, 0.16, 0.14), C3(0.85, 0.80, 0.68), C3(0.18, 0.32, 0.27), C3(0.22, 0.22, 0.25))[int(q.integers(4))]
                        for s_, w in ((1, c), (-1, c * 0.6)):
                            add("tela", [(o[0] - 1.1, base + 3.3, 0.02), (o[0] + 1.1, base + 3.3, 0.02), (o[0] + 1.1, base + 2.7, 1.4), (o[0] - 1.1, base + 2.7, 1.4)], w, (0, s_, 0.4 * s_))
                A.cornice("plaster", -L / 2, L / 2, base + g - 0.35, 0.35, 0.3, trim, 0, ends=True)
                for f in range(1, floors):
                    y = base + g + h * (f - 1)
                    al = [] if party else [op(u, 1.15, y + 0.75, y + 2.75, 0.18 if f < floors - 1 else 0.575) for u in us]
                    A.wall("plaster", -L / 2, L / 2, y, y + h if f < floors - 1 else top_, col, 0, al, 3)
                    for k, o in enumerate(al):
                        A.recess("plaster", o, 0.22, col * 0.8, GLS * q.uniform(0.7, 1.4), 0, pane=True, pmat="glass", n=3)
                        A.band("plaster", o, 0.16, trim, 0.06, n=3); bx("plaster", o[0] - 0.8, o[0] + 0.8, o[2] - 0.16, o[2], 0, 0.2, trim, "xXyYZ"); A.rect("plaster", o[0] - 0.03, o[0] + 0.03, o[2], o[3] - 0.03, trim, -0.18)
                        if f in (1, 2, 3) and (k * 7 + i + f * 3) % 5 == 0:
                            bx("piedra", o[0] - 1.0, o[0] + 1.0, y + 0.5, y + 0.66, 0, 0.85, trim * 0.9, "xXyYZ")
                            for v in np.linspace(-0.95, 0.95, 9):
                                bx("hierro", o[0] + v - 0.02, o[0] + v + 0.02, y + 0.66, y + 1.6, 0.78, 0.82, IRN, "xXzZ")
                            bx("hierro", o[0] - 1, o[0] + 1, y + 1.58, y + 1.65, 0.75, 0.84, IRN, "xXyYzZ")
                    if f < floors - 1:
                        A.rect("plaster", -L / 2, L / 2, y + h - 0.12, y + h + 0.12, trim, 0.05)
                if L > 9 and i % 2 == 0:                        # the closed bay of the Beyoğlu houses
                    y0, y1 = base + g + 0.1, base + g + h * (floors - 2)
                    c = us[len(us) // 2]
                    bx("plaster", c - 1.5, c + 1.5, y0, y1, 0, 1.0, col * 1.06, "xXyYZ")
                    for f in range(1, floors - 1):
                        y = base + g + h * (f - 1)
                        for u in (-0.85, 0, 0.85):
                            A.rect("glass", c + u - 0.34, c + u + 0.34, y + 0.8, y + 2.6, GLS, 1.03)
                        A.cornice("plaster", c - 1.55, c + 1.55, y + 2.85, 0.25, 0.15, trim, 1.0)
                A.cornice("plaster", -L / 2 - 0.1, L / 2 + 0.1, top_ - 0.55, 0.55, 0.5, trim, 0, ends=True)
        for Q, m, d in K.hipped(P, (), 0.45):
            up("teja", [(p[0], top_ + (float(np.dot(m, p)) - d) * 0.42, p[1]) for p in Q], TILE_ * q.uniform(0.9, 1.1))
        cx, cz = np.mean(P, 0)
        for k in range(3):
            K.chimney(cx + q.uniform(-3, 3), cz + q.uniform(-3, 3), top_ + 2.0, q)


def tree(x, z, y0, h, r, seed, c=C3(0.24, 0.36, 0.16)):
    q = np.random.default_rng(seed)
    c = c * q.uniform(0.88, 1.12)
    lean = q.uniform(-0.4, 0.4, 2)
    A.limb("madera", (x, y0 - 1.0, z), (x + lean[0], y0 + h * 0.5, z + lean[1]), 0.24, 0.16, C3(0.34, 0.28, 0.22), 6)
    for i in range(5):
        a = 2.4 * i + q.uniform(-0.3, 0.3)
        rr = r * q.uniform(0.5, 0.68)
        d = r * (0.5 if i < 4 else 0.0)
        y = y0 + h * (0.58 + 0.07 * i)
        limb("madera", (x + lean[0], y0 + h * 0.42, z + lean[1]), (x + d * math.cos(a), y, z + d * math.sin(a)), 0.12, 0.05, C3(0.34, 0.28, 0.22), 4)
        m = lathe([(rr * 0.5, -rr * 0.7), (rr, -rr * 0.15), (rr * 0.85, rr * 0.5), (0.0, rr * 0.92)], c, 9)
        crumple(m, rr * 0.32, 1.3 / rr, seed + i)
        m.T(x + d * math.cos(a), y, z + d * math.sin(a))
        t = np.clip((m.v[:, 1] - y0 - h * 0.4) / (h * 0.55), 0, 1)
        m.c = np.clip(np.outer(0.66 + 0.5 * t + 0.25 * (noise3(m.v, 1.0, seed) - 0.5), c), 0, 1)
        A.mesh("jardin", m)


def trees():
    for x, z, h, cr, s in ((-10.6, -4.6, 9.5, 3.2, 1), (-9.9, 4.2, 8.0, 2.8, 2), (-3.9, -12.2, 9.0, 3.2, 3), (4.5, -12.4, 8.5, 3.0, 4), (10.6, -3.2, 8.0, 2.6, 5), (9.6, 5.9, 7.0, 2.4, 6)):
        tree(x, z, 0.0, h, cr, 500 + s)
    for x, z, h, cr, s in ((15.5, -15.0, 11.0, 4.0, 11), (19.0, -7.0, 10.0, 3.8, 12), (17.0, 4.5, 10.5, 4.0, 13), (21.0, 1.5, 9.0, 3.4, 14), (13.8, 10.5, 8.5, 3.0, 15), (10.5, -17.0, 9.5, 3.4, 16)):
        tree(x, z, PARK_Y, h, cr, 600 + s, C3(0.22, 0.345, 0.15))
    A.lat("jardin", [(0.35, 0.3), (1.05, 2.2), (1.0, 5.0), (0.62, 9.0), (0.0, 12.2)], C3(0.13, 0.225, 0.11), 9, 19.5, -12.0, PARK_Y)
    x, z, h = 5.6, 11.3, 6.2                                    # the palm by the entrance
    limb("madera", (x, -0.2, z), (x + 0.2, h, z), 0.3, 0.22, C3(0.43, 0.35, 0.27), 7)
    for k in range(16):
        a, L = k * 2 * math.pi / 16, 2.9 if k % 2 else 2.3
        u, v = math.cos(a), math.sin(a)
        p = [(x + 0.2, h, z), (x + 0.2 + 0.5 * L * u, h + (0.9 if k % 2 else 1.4), z + 0.5 * L * v), (x + 0.2 + L * u, h - (0.9 if k % 2 else -0.3), z + L * v)]
        for (a0, w0), (a1, w1) in zip(zip(p, (0.1, 0.42)), zip(p[1:], (0.42, 0.03))):
            for s in (1, -1):
                add("jardin", [(a0[0] - v * w0, a0[1] - 0.1, a0[2] + u * w0), (a1[0] - v * w1, a1[1] - 0.1, a1[2] + u * w1), (a1[0] + v * w1, a1[1] - 0.1, a1[2] - u * w1), (a0[0] + v * w0, a0[1] - 0.1, a0[2] - u * w0)], C3(0.27, 0.40, 0.17) * (1 if s > 0 else 0.7), (0, s, 0))


def main():
    shaft(); entrance(); top(); platform(); park(); city_wall(); houses(); trees()
    save("Q91274", None, vary=0.08, freq=0.12, plain=("gilt", "glass", "tela"), join={"tela": "plaster", "marmol": "piedra", "hierro": "madera", "ladrillo": "piedra", "empedrado": "mamposteria", "cesped": "jardin"})


if __name__ == "__main__":
    main()
