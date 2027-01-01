"""
Angkor Thom (Q223665), Siem Reap, Cambodia — the South Gate of the city, its causeway across the moat and the city
wall on both sides, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Angkor Thom, the walled capital of King Jayavarman VII (died c. 1218), late 12th – early 13th
century, Bayon style; the face towers of the gates are a later addition of the same reign. The builders are not
known. Public domain.

The Wikidata item covers the whole city (3 × 3 km); this model is the part a pilot recognises: the South Gate.
The Bayon, 1.5 km north inside the city, is a model of its own (Q654024) and is not drawn here.

What is modelled:
- The gate: the corbelled passage with its wooden beams, the porches with what is left of their gables, the three towers
  with the four faces and the praying figures between them, the three-headed elephants of the corners, the wings.
- The causeway with the two rows of 54 giants, gods on one side and demons on the other, who hold the serpent, and its
  nine-headed hoods at the end.
- The moat with its stepped laterite banks, the city wall with its niched coping, 780 m of it, the embankment behind and the
  forest; visitors and tuk-tuks.
- Not modelled: the other gates, the wall beyond, the temples of the corners; the giants repeat two types.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap — the gate (way 471873115: central body 10.8 × 14.4 m, wings 8.8 × 6.2 m, 28.4 m in all),
  the causeway (way 995497132 and its walls 995497133/4: from z = 12.9 to 114.1, 15.4–16 m wide), the city wall
  (ways 476283317 and 476283318, laterite, height 7 m), the moat (ways 19727850 and 19835348: water from about 5 m
  in front of the wall, 13 m in front of the gate, to 114 m out).
- Heights: Wikipedia — the towers 23 m, the walls 8 m, the passages 3.5 × 7 m. From photographs scaled by the
  3.5 m passage (Commons, see meta.json): wings 6.6 m to the eaves and 9 m to the ridge, the central body 10.5 m,
  the faces about 3–3.4 m tall between 12 and 15.5 m, the side turrets 19 m, the figures of the causeway about
  2.3 m, the naga hoods 4.5 m, the moat banks 2.2 m above the water.
- Water: in the game the ground inside the footprint is levelled flat and the moat's water is drawn on it, so
  y = 0 is the water and every land surface of the model (berm, causeway, gate, outer bank) is raised by
  G = 2.2 m, about what the banks stand above the water in the photographs; the embankment, the road behind the
  gate and the outer bank slope back down to y = 0 at the edge of the model.

Axes (docs/MODEL_SPEC.md): +Y up, the outer (south) front of the gate faces +Z (heading 179.4°, from the city wall
and the causeway in OSM), +X points east. Origin at the centre of the gate (OSM way 471873115).

    python model_sources/Q223665_angkor_thom_south_gate.py   -> models/Q223665/model.glb (+ triangles, footprint)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import egyptkit as E  # noqa: E402
import khmerkit as H  # noqa: E402
import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, fbm  # noqa: E402

QID = "Q223665"
LAWN = (0.43, 0.54, 0.27)
LAWN_D = (0.33, 0.42, 0.21)
EARTH = (0.60, 0.47, 0.34)             # red earth of the road and the paths
ROAD = (0.58, 0.52, 0.43)
G = 2.2                                 # land above the moat's water (y = 0), see the docstring
XW = 390.0                              # the wall is modelled from the gate to ±XW
XL = 415.0                              # the berm and the embankment slope down to y = 0 at ±XL
NZ, NZ_G, NX_G = 5.5, 13.0, 26.0        # north edge of the water: 5.5 m out, 13 m in front of the gate (|x| < 26)
SZ = 114.0                              # south edge of the water
CW = 8.0                                # half-width of the causeway
STEP_D = 3.3                            # depth of the stepped laterite bank
def h_north(X, Z):
    """The land north of the moat: the lawn before the gate, the berm, the embankment behind the wall, the road."""
    ax = np.abs(X)
    H = np.full_like(X, G)
    # water side: under the steps the field drops below the water
    notch = (ax <= NX_G - STEP_D + 0.4) & (Z <= NZ_G - STEP_D + 0.4)
    wet = (Z > NZ - STEP_D + 0.4) & ~notch
    # the embankment: top at G + 7 for 12 m behind the wall, then down to the forest floor (y = 0) at z = -40
    bank = np.where(Z >= -16.0, G + 7.0, G + 7.0 - (-16.0 - Z) * (G + 7.0) / 24.0)
    bank = np.where(Z > -4.2, G, bank)
    road = np.where(Z >= -16.0, G, np.maximum(0.0, G - (-16.0 - Z) * G / 24.0))
    side = road + np.maximum(0.0, ax - 7.5) * 0.65
    bank = np.where(Z <= -4.2, np.minimum(bank, side), bank)
    H = np.where(Z <= -0.6, bank, H)
    H = np.where(Z <= -0.6, np.maximum(H, np.where(Z >= -16.0, G, road)), H)
    H = H * np.clip((XL - ax) / (XL - XW - 2.0), 0, 1)
    H = np.where(wet & (Z > -0.6), -1.0, H)
    return H


def c_north(v):
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    n = fbm(v, 0.05, 31, 3)
    col = np.array(LAWN)[None, :] * (1 - n[:, None] * 0.4) + np.array(LAWN_D)[None, :] * (n[:, None] * 0.4)
    wood = (z < -4.0) & (np.abs(x) > 9.0)
    col[wood] = col[wood] * 0.45 + np.array(LAWN_D) * 0.35 + np.array(EARTH) * 0.2
    path = (np.abs(x) < 6.0) & (z < -0.5)
    col[path] = np.array(ROAD) * (0.95 + 0.1 * n[path, None])
    walk = (z < -5.0) & (z > -12.0) & (np.abs(x) > 14.0)
    col[walk] = col[walk] * 0.5 + np.array(EARTH) * 0.5
    return col


def h_south(X, Z):
    ax = np.abs(X)
    H = np.where(Z >= SZ + STEP_D - 0.4, G, -1.0)
    H = np.where(Z > 120.0, np.maximum(0.0, G - (Z - 120.0) * G / 12.0), H)
    road = np.where(Z > 120.0, np.maximum(0.05, G + 0.12 - (Z - 120.0) * (G + 0.07) / 14.0), G + 0.12)
    H = np.where((ax < CW) & (Z >= SZ + STEP_D - 0.4), road, H)
    H = np.where((ax >= CW) & (ax < CW + 4.0) & (Z > 120.0), np.maximum(H, road - (ax - CW) * 0.5), H)
    t = np.clip((XL - ax) / (XL - XW - 2.0), 0, 1)
    return np.where(H < 0, H, H * t)


def c_south(v):
    x, z = v[:, 0], v[:, 2]
    n = fbm(v, 0.05, 37, 3)
    col = np.array(LAWN)[None, :] * (1 - n[:, None] * 0.4) + np.array(LAWN_D)[None, :] * (n[:, None] * 0.4)
    road = np.abs(x) < 6.3
    col[road] = np.array(ROAD) * (0.95 + 0.1 * n[road, None])
    return col


FOOTPRINT = [(-XL, -43.0), (XL, -43.0), (XL, 135.0), (-XL, 135.0)]


H.RNG = np.random.default_rng(1181)
H.STONE = np.array((0.56, 0.52, 0.44))
H.LIGHT = np.array((0.66, 0.605, 0.50))
WARM = np.array((0.66, 0.55, 0.41))
GREY = H.STONE
S, LAT = "sillares", H.LATERITE
WATER = (0.25, 0.30, 0.22)
XB, ZB = 5.4, 7.2                                            # half size of the central body
C = GREY * 0.55 + WARM * 0.45


def land():
    """The berm, the embankment behind the wall, the road and the outer bank, as height fields."""
    def field(xs, zs, hf, cf):
        X, Z = np.meshgrid(np.array(xs, float), np.array(zs, float))
        V = np.stack([X.ravel(), hf(X, Z).ravel(), Z.ravel()], 1)
        n = len(xs)
        F = [f for j in range(len(zs) - 1) for i in range(n - 1) for q in [j * n + i] if max(V[q, 1], V[q + 1, 1], V[q + n, 1], V[q + n + 1, 1]) > -0.9 for f in ((q, q + n, q + 1), (q + 1, q + n, q + n + 1))]
        A.mesh("suelo", Mesh(V, F, np.clip(cf(V) * np.array((0.96, 0.94, 0.86)), 0, 1)))
    xs = sorted(set([round(float(x), 2) for x in np.arange(-XL, XL + 0.1, 9.0)] + [s * v for s in (-1, 1) for v in (6.0, 7.5, 9.0, 12.0, 14.2, NX_G - STEP_D + 0.4, NX_G - STEP_D + 0.9, NX_G, XW, XW + 2.0)]))
    zn = [-42.0, -38.0, -32.0, -26.0, -20.0, -16.0, -11.0, -4.2, -0.6, NZ - STEP_D + 0.4, NZ - STEP_D + 0.9, NZ, 8.0, NZ_G - STEP_D + 0.4, NZ_G - STEP_D + 0.9, NZ_G]
    field(xs, zn, h_north, c_north)
    field(xs, [SZ, SZ + STEP_D - 0.9, SZ + STEP_D - 0.4, 120.0, 124.0, 128.0, 132.0, 134.0], h_south, c_south)
    for s in (-1, 1):                                          # the water and its stepped banks
        x0, x1 = sorted((s * CW, s * (XW + 2)))
        n = 8
        for i in range(n):
            a, b = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            for z0, z1 in ((NZ - 3, 40.0), (40.0, 78.0), (78.0, SZ + 3)):
                A.add("water", [(a, 0.14, z0), (b, 0.14, z0), (b, 0.14, z1), (a, 0.14, z1)], WATER, (0, 1, 0))
        def bank(p, q):
            L = math.dist(p, q)
            n = max(1, int(L / 11))
            with A.side(p, q):                                  # seen from the water
                for i in range(n):
                    u0, u1 = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n
                    for k, (w, y0, y1) in enumerate(((0.0, -1.0, 0.6), (-0.8, 0.6, 1.15), (-1.6, 1.15, 1.7), (-2.4, 1.7, G))):
                        c = H.tone(LAT if k < 3 else GREY * 0.9, 0.12)
                        A.rect("mamposteria", u0, u1, y0, y1, c, w)
                        A.add("mamposteria", [(u0, y1, w), (u1, y1, w), (u1, y1, w - (0.8 if k < 3 else 1.1)), (u0, y1, w - (0.8 if k < 3 else 1.1))], c * 1.12, (0, 1, 0))
        pts = [(CW, NZ_G), (NX_G, NZ_G), (NX_G, NZ), (XW + 2, NZ)]
        for p, q in zip(pts, pts[1:]):
            bank((s * p[0], p[1]), (s * q[0], q[1])) if s > 0 else bank((s * q[0], q[1]), (s * p[0], p[1]))
        bank((s * (XW + 2), SZ), (s * CW, SZ)) if s > 0 else bank((s * CW, SZ), (s * (XW + 2), SZ))


def city_wall():
    """The laterite wall of the city with its coping of arched niches, 375 m on each side."""
    for s in (-1, 1):
        n = 40
        for i in range(n):
            a, b = 14.0 + (XW - 14) * i / n, 14.0 + (XW - 14) * (i + 1) / n
            x0, x1 = sorted((s * a, s * b))
            c = H.tone(LAT * 0.5 + GREY * 0.42, 0.14)
            A.add("mamposteria", [(x0, 0.2, 0.9), (x1, 0.2, 0.9), (x1, G + 6.6, 0.45), (x0, G + 6.6, 0.45)], c, (0, 0, 1))
            A.add("mamposteria", [(x0, G + 3, -1.0), (x1, G + 3, -1.0), (x1, G + 6.6, -1.0), (x0, G + 6.6, -1.0)], c, (0, 0, -1))
            bx("mamposteria", x0, x1, G + 6.6, G + 7.0, -1.25, 0.75, GREY, "zZyY")
            broken = H.RNG.random() < 0.3
            m = 6
            for k in range(m):                                  # the niches of the coping
                if broken and H.RNG.random() < 0.6:
                    continue
                u0, u1 = x0 + (x1 - x0) * (k + 0.12) / m, x0 + (x1 - x0) * (k + 0.88) / m
                P = [(u0, G + 7.0), (u1, G + 7.0), (u1, G + 7.55), ((u0 + u1) / 2, G + 8.15), (u0, G + 7.55)]
                c2 = H.tone(GREY * 0.92, 0.1)
                A.flat("mamposteria", P, c2, 0.25)
                with at(180):
                    A.flat("mamposteria", [(-u, y) for u, y in P], c2, 0.25)
                A.add("mamposteria", [(u1, G + 7.55, 0.25), (u1, G + 7.55, -0.25), ((u0 + u1) / 2, G + 8.15, -0.25), ((u0 + u1) / 2, G + 8.15, 0.25)], c2 * 1.08, (1, 1, 0))
                A.add("mamposteria", [(u0, G + 7.55, 0.25), (u0, G + 7.55, -0.25), ((u0 + u1) / 2, G + 8.15, -0.25), ((u0 + u1) / 2, G + 8.15, 0.25)], c2 * 1.08, (-1, 1, 0))
        with at(90 * s, s * XW, 0):
            A.rect("mamposteria", -0.9, 1.25, 0.2, G + 6.6, LAT, 0.0)


def arch(z, c):
    """The mouth of the passage on the plane z: corbelled stones closing in steps to a narrow top."""
    L = [(1.75, 0.0), (1.75, 4.1), (1.55, 4.1), (1.55, 4.8), (1.28, 4.8), (1.28, 5.5), (0.98, 5.5), (0.98, 6.2), (0.65, 6.2), (0.65, 6.85), (0.30, 6.85), (0.30, 7.4), (0, 7.4)]
    return L


def gate():
    y0, yt = 0.0, 10.2
    L = arch(0, C)
    for a in (0, 180):
        with at(a):
            for s in (-1, 1):                                     # the front of the body, opened by the passage
                A.flat(S, [(s * u, y) for u, y in L] + [(0, yt), (s * XB, yt), (s * XB, 0)], C, ZB)
                x0, x1 = sorted((s * 1.9, s * 3.3))                 # the porch: two piers and what is left of its gable
                bx(S, x0, x1, 0, 6.3, ZB, ZB + 2.0, H.tone(C * 1.05), "xXZY")
                bx(S, x0 - 0.12, x1 + 0.12, 0, 0.9, ZB, ZB + 2.15, H.tone(C * 0.92), "xXZY"); bx(S, x0 - 0.15, x1 + 0.15, 5.6, 6.3, ZB, ZB + 2.2, H.tone(C * 1.1), "xXZYy")
                H.pillar(s * 4.3, ZB + 1.3, 0, 4.9, 0.34, C * 1.08)
                A.slab(S, [(s * 3.5, 6.3), (s * 3.3, 7.2), (s * 2.5, 7.9), (s * 1.9, 8.7), (s * 0.7, 9.7), (0, 10.5), (0, 8.9), (s * 0.5, 8.3), (s * 1.2, 7.2), (s * 1.8, 6.3)], ZB + 0.9, ZB + 1.6, C * 1.08)
                A.slab(S, [(s * 3.3, 6.25), (s * 4.5, 6.2), (s * 4.9, 7.2), (s * 4.3, 7.9), (s * 3.5, 7.1)], ZB + 1.0, ZB + 1.7, C)
                for k in range(3):                                   # the corbels seen under the gable
                    bx(S, *sorted((s * (1.55 - 0.42 * k), s * (2.1 - 0.42 * k))), 6.3 + 0.75 * k, 7.1 + 0.75 * k, ZB, ZB + 1.2, H.tone(C * 0.95), "xXZYy")
            for y, h, d in ((0, 0.55, 0.45), (0.55, 0.4, 0.25), (8.2, 0.35, 0.25), (8.55, 0.4, 0.5), (9.6, 0.6, 0.35)):
                for s in (-1, 1):
                    bx(S, *sorted((s * (4.9 if y < 1 else 0 if y > 9 else 4.9), s * (XB + d))), y, y + h, ZB - 0.2, ZB + d, C * (1.06 if y > 1 else 0.95), "xXZYy")
    for s in (-1, 1):                                             # inside the passage
        for (u, y), (v, q) in zip(L, L[1:]):
            if y == q:
                A.add(S, [(s * u, y, -ZB), (s * v, y, -ZB), (s * v, y, ZB), (s * u, y, ZB)], C * 0.5, (0, -1, 0))
            else:
                A.add(S, [(s * u, y, -ZB), (s * u, q, -ZB), (s * u, q, ZB), (s * u, y, ZB)], C * 0.55, (-s, 0, 0))
        with at(90 * s, s * XB, 0):                                # the flanks over the wings
            A.rect(S, -ZB, ZB, 0, yt, C * 0.97, 0)
            bx(S, -ZB, ZB, 8.55, 8.95, 0, 0.5, C * 1.06, "xXZYy"); bx(S, -ZB, ZB, 9.6, 10.2, 0, 0.35, C, "xXZYy")
        bx("madera", *sorted((s * 1.5, s * 1.72)), 0, 6.0, -0.2, 0.15, (0.36, 0.27, 0.19), "xXzZ")
    bx("madera", -1.72, 1.72, 4.1, 4.4, -0.2, 0.15, (0.36, 0.27, 0.19), "zZyY")
    A.rect(S, -XB, XB, 0, 0, C, 0)
    A.add(S, [(-XB, yt, -ZB), (XB, yt, -ZB), (XB, yt, ZB), (-XB, yt, ZB)], C * 0.9, (0, 1, 0))
    for s in (-1, 1):                                             # the wings with their vaults
        H.plinth([(x, z) for x, z in H.rring(*sorted((s * (XB - 0.5), s * 14.6)), -3.5, 3.5, 4)], 0, 0.9, prof=H.PLINTH, k=0.7)
        H.arm(90 * s, 0, 0, 0.9, XB, 14.2, 3.1, 5.7, 8.7, GREY, windows=False, rib=0.8)
        with at(0, s * 9.8, 0):
            for t in (0, 180):
                with at(t):
                    for u in (-2.6, 0.0, 2.6):
                        H.window(u, 1.3, 2.0, 2.2, 3.1, blind=True)
    # the three towers: two slender ones with a face to the east and the west, and the high one between them
    R = H.RNG
    for s in (-1, 1):
        x = s * 4.9
        H.skin(S, [(H.star(3.0, x, 0, 0.6, 0.8), yt - 0.6), (H.star(3.0, x, 0, 0.6, 0.8), yt + 0.5), (H.star(2.7, x, 0, 0.6, 0.8), yt + 0.7), (H.star(2.55, x, 0, 0.6, 0.8), yt + 1.5)], [C, C * 1.1, C * 0.9], C)
        with at(90 * s, x, 0, yt + 1.3):
            with at(0, 0, 2.15):
                H.face(3.9, 3.7, C * 1.02, 2)
        H.skin(S, [(H.star(2.5, x, 0, 0.62, 0.82), yt + 1.4), (H.star(2.4, x, 0, 0.62, 0.82), yt + 4.1), (H.star(2.75, x, 0, 0.6, 0.8), yt + 4.4), (H.star(2.6, x, 0, 0.6, 0.8), yt + 4.8)], [C * 0.95, C * 1.1, C], C)
        H.prasat(x, 0, yt + 4.8, yt + 10.3, 2.3, 5, c=C, trunc=0.4, worn=0.07, peds=False, leaf=0.35)
        for t in (0, 180):                                          # the praying figures between the towers
            with at(t, 0, 0):
                for u in (2.9, 3.7, 4.6):
                    k = H.tone(C * 1.06, 0.1)
                    A.limb(S, (s * u, yt + 0.3, 2.9), (s * u, yt + 3.2, 2.65), 0.42, 0.34, k, 6); A.ball(S, s * u, yt + 3.65, 2.7, 0.38, k, 6, (1, 1.25, 1))
                    A.lat(S, [(0.33, 0), (0.28, 0.25), (0.0, 0.7)], k, 6, s * u, 2.7, yt + 4.0)
    w = 3.75
    H.skin(S, [(H.star(w * 1.12, a=0.66, m=0.84), yt - 0.6), (H.star(w * 1.12, a=0.66, m=0.84), yt + 0.5), (H.star(w, a=0.66, m=0.84), yt + 0.8), (H.star(w * 0.95, a=0.66, m=0.84), yt + 4.3), (H.star(w * 1.08, a=0.6, m=0.82), yt + 4.7), (H.star(w, a=0.58, m=0.8), yt + 5.3)],
           [C, C * 1.1, C * 0.9, C, C * 1.1], C)
    for a in (0, 180):
        with at(a, 0, 0, yt + 0.7):
            with at(0, 0, 3.25):
                H.face(4.5, 4.3, C * 1.04, 2)
    H.prasat(0, 0, yt + 5.1, 24.0, w * 0.98, 7, prof=lambda t: (1 - t ** 1.2) ** 0.85, c=C, worn=0.05, peds=True, leaf=0.32, dark=False)
    for sx in (-1, 1):
        for sz in (-1, 1):
            elephant(sx, sz)
    E.rocks(S, 26, lambda q: (q.choice([-1, 1]) * q.uniform(6, 15), -0.1, q.choice([-1, 1]) * q.uniform(4.6, 9.5)), 0.9, GREY, 3)


def elephant(sx, sz):
    """A three-headed elephant in the corner of body and wing: trunks like columns pulling up lotuses, a god on its back."""
    c = H.tone(C * 1.04, 0.05)
    with at(0 if sz > 0 else 180, sx * 7.5, sz * 3.3):
        for u, ang, k in ((-1.35, -32, 0.9), (0.0, 0, 1.0), (1.35, 32, 0.9)):
            with at(ang, u * 0.85, 0.55):
                A.ball(S, 0, 4.3, 0.2, 0.92 * k, c, 8, (0.95, 1.1, 1.0))
                P = [(0, 4.2, 0.75), (0, 3.2, 1.2), (0, 1.9, 1.15), (0, 0.9, 1.05), (0, 0.15, 1.15)]
                for i, (a, b) in enumerate(zip(P, P[1:])):
                    A.limb(S, a, b, (0.48, 0.40, 0.34, 0.30)[i] * k, (0.40, 0.34, 0.30, 0.36)[i] * k, c * (0.95 if i % 2 else 1.03), 7)
                for q in (-1, 1):
                    A.slab(S, [(q * 0.7, 5.0), (q * 1.35, 4.9), (q * 1.45, 4.1), (q * 1.05, 3.3), (q * 0.7, 3.7)], 0.0, 0.14, c * 0.94)
                    A.limb(S, (q * 0.36, 3.75, 0.85), (q * 0.42, 3.2, 1.55), 0.12, 0.05, H.LIGHT * 1.1, 4)
        bx(S, -2.2, 2.2, 0, 0.6, 0, 2.1, c * 0.9, "xXZY"); bx(S, -1.5, 1.5, 0.6, 4.6, -0.4, 0.7, c * 0.85, "xXZY")
        H.giant(0, 0.4, 5.1, 0, 0.95, False, c)


def causeway():
    """The causeway: laterite retaining walls, the road, and the two rows of giants who churn the ocean with the serpent."""
    R = H.RNG
    z0, z1 = NZ_G - 3.0, SZ + STEP_D
    n = 22
    for i in range(n):
        a, b = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
        for s in (-1, 1):
            c = H.tone(LAT * 1.08, 0.1)
            x = s * CW
            A.add("mamposteria", [(x * 1.03, -1.0, a), (x * 1.03, -1.0, b), (x, G - 0.4, b), (x, G - 0.4, a)], c, (s, 0, 0))
            bx("mamposteria", *sorted((s * (CW - 2.3), s * (CW + 0.3))), G - 0.4, G + 0.5, a, b, H.tone(GREY * 1.02, 0.1), "xXYy")
        for p, q, c, d in ((-4.3, 4.3, (0.40, 0.385, 0.36), 0.0), (-5.7, -4.3, (0.66, 0.50, 0.35), 0.03), (4.3, 5.7, (0.66, 0.50, 0.35), 0.03)):
            A.add("suelo", [(p, G + 0.13 + d, a), (q, G + 0.13 + d, a), (q, G + 0.13 + d, b), (p, G + 0.13 + d, b)], H.tone(c, 0.05), (0, 1, 0))
    m = 54
    for s in (-1, 1):
        for i in range(m):
            z = 17.5 + (109.5 - 17.5) * i / (m - 1)
            new = R.random() < 0.25
            H.giant(s * 6.85, z, G + 0.5, s * 6, 1.16 * R.uniform(0.94, 1.05), s > 0, H.LIGHT * 1.08 if new else None, headless=R.random() < 0.12, naga_y=1.0)
        H.naga([(s * 6.25, 14.5), (s * 6.25, 113.0)], G + 0.5, H.LIGHT * 0.95, heads=(False, False), h=1.35, r=0.33, step=12)
        with at(0, s * 6.5, 115.2, G + 0.4):                       # the rearing serpent at the head of the row
            bx(S, -1.5, 1.5, -0.6, 0.55, -1.9, 1.6, H.STONE)
            A.limb(S, (0, 0.8, -1.9), (0, 1.5, -0.3), 0.45, 0.72, H.LIGHT, 8); A.limb(S, (0, 0.6, 0.2), (0, 3.0, 0.1), 0.95, 0.8, H.LIGHT, 8)
            with at(0, 0, 0.25, 0.9):
                H.hood(3.7, 4.0, H.LIGHT * 0.98, heads=9, t=0.55)
            for q in (-1, 1):
                A.limb(S, (q * 1.0, 0.5, 0.3), (q * 0.5, 2.6, 0.55), 0.22, 0.16, H.LIGHT * 0.95, 5)


def life():
    R = np.random.default_rng(31)
    k = 0
    def hN(x, z):
        return float(h_north(np.array([[float(x)]]), np.array([[float(z)]]))[0, 0])
    for z, step in ((-11.0, 10.5), (-20.0, 11.5), (-31.0, 12.5)):
        for x in np.arange(-XW + 4, XW, step):
            p, q = x + R.uniform(-3.5, 3.5), z + R.uniform(-2.5, 2.5)
            if abs(p) < 15:
                continue
            H.jungle(p, q, hN(p, q) - 0.2, R.uniform(15, 27), R.uniform(6.5, 9.5), k, n=4, leaves=5); k += 1
    for x in (-120, -66, -33, 30, 58, 101, 160, -210, 240):        # on the berm by the water
        H.jungle(x + R.uniform(-4, 4), 3.0, G - 0.2, R.uniform(9, 17), R.uniform(5, 7.5), k, n=5, leaves=6); k += 1
    for x, z, h, sd in ((-24, -9, 33, 1), (37, -12, 35, 2), (-58, 2.6, 30, 3), (19, 3.2, 20, 4)):
        H.spung(x, z, hN(x, z) - 0.2, h, sd, crown=8.5 if h > 25 else 5, fins=6, fin=2.0)
    for s in (-1, 1):
        for x in np.arange(24, XW, 26.0):
            A.clump(s * (x + R.uniform(-8, 8)), G + 0.9, 3.4, R.uniform(1.4, 3.0), np.array((0.27, 0.38, 0.15)) * R.uniform(0.8, 1.2), k, 6, 0.8); k += 1
            H.jungle(s * (x + R.uniform(-8, 8)), 126 + R.uniform(-2, 3), 0.6, R.uniform(9, 16), R.uniform(5, 7.5), k, n=4, leaves=5); k += 1
    for i in range(30):
        O.visitor(R.choice([-1, 1]) * R.uniform(3.6, 5.4), G + 0.14, R.uniform(16, 113), R)
    for x, z, a, c in ((-2.1, 44, 180, (0.16, 0.30, 0.50)), (1.9, 70, 0, (0.55, 0.12, 0.10)), (2.0, 24, 0, (0.14, 0.38, 0.24))):       # tuk-tuks
        with at(a, x, z, G + 0.14):
            bx("tela", -0.75, 0.75, 0.45, 0.95, -1.3, 0.9, c); bx("tela", -0.85, 0.85, 2.05, 2.2, -1.5, 1.0, np.array(c) * 1.1)
            for u in (-0.72, 0.72):
                for w in (-1.3, 0.85):
                    bx("tela", u - 0.04, u + 0.04, 0.9, 2.1, w - 0.04, w + 0.04, (0.7, 0.7, 0.68), "xXzZ")
                with at(90, u * 1.05, -0.3, 0.32):
                    A.lat("tela", [(0.0, -0.07), (0.33, -0.07), (0.33, 0.07), (0.0, 0.07)], (0.08, 0.08, 0.08), 8)
            bx("tela", -0.14, 0.14, 0.5, 1.0, 1.1, 2.6, (0.12, 0.12, 0.14)); O.visitor(0, 0.5, 1.7, R); O.visitor(-0.3, 0.55, -0.5, R)


def main():
    with at(0, 0, 0, G):
        gate()
    causeway()
    H.lichen(0.72, mats=(S, H.MROOF), moss=(0.42, 0.42, 0.27), moss_k=0.16)
    city_wall()
    land()
    H.lichen(0.5, mats=("mamposteria",))
    life()
    A.save(QID, FOOTPRINT, vary=0.1, freq=0.06, join={"tela": "madera"})


if __name__ == "__main__":
    main()
