"""
Banteay Srei (Q790099), near Phnom Dei, Siem Reap, Cambodia — the pink sandstone temple of Shiva, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: consecrated on 22 April 967, built for the courtiers Yajnavaraha and Vishnukumara, counsellors of
King Rajendravarman II (died 968); enlarged in the 11th century; the architects are not known. Public domain.

What is modelled:
- The three sanctuary towers on their T-shaped platform, with devatas in the corner piers, false doors and tiers with
  antefixes; the mandapa; the kneeling guardians with heads of monkey, lion and garuda.
- The two libraries and the gopuras with their piled pediments: borders of leaves, scrolls, a god on its mount and the naga
  heads at the ends, carved in simple relief.
- The ruined long galleries, the brick and laterite walls, the moat with its steps and water lilies, the causeway with its
  boundary posts, the corridors of pillars and gopura IV.
- The trees round the clearing, visitors and monks. Built with tools/khmerkit.py.
- Not modelled: the scenes of the pediments one by one, the lintels, the interiors, the visitor centre.

Measurements (see meta.json for the sources):
- Plan: Wikipedia (en, fr): third enclosure 95 × 110 m and 2 m high, second enclosure 38 × 42 m, first
  enclosure 24 × 24 m, causeway 67 m, T platform 0.9 m. Positions and proportions from OpenStreetMap — ways
  461139311/461139312 (the wall of the second enclosure), 227968457 (the sanctuary area), 40667927/40667928
  (the two halves of the moat), 40667929 and 40667925 (the paths round the moat and the third enclosure),
  227968458 (the temple), 14622226 (the causeway) and node 2686167137 (the main entrance) — and from the plan
  File:Sreiplan01.png on Wikimedia Commons (moat, galleries, libraries, towers, outer galleries). The OSM
  outlines are traced roughly from imagery; the published sizes were used, centred on the OSM features.
- Heights estimated on photographs (±15–25 %): the towers, the mandapa (roof 5.6 m), the libraries (pediments
  to 6.8 m), the gopuras (5–7 m), the walls of the second enclosure (2.2 m), the ruined galleries (1.5–2.8 m).
- Ground: the site is flat. Inside the third enclosure the lawns and the island are set 0.6 m above the plain so
  that the moat's laterite steps show above the water the game draws at the level of the ground.
Pink sandstone (the temple, the pediments, the posts), laterite (red-brown: walls, galleries, banks), brick
(the first enclosure), with dark weathering.

Axes (docs/MODEL_SPEC.md): +Y up, the main (east) front faces +Z (heading 89.6°, from the OSM wall of the second
enclosure, the moat and the causeway), +X points north. Origin at the centre of the central sanctuary tower.

    python model_sources/Q790099_banteay_srei.py   -> models/Q790099/model.glb (+ triangles and footprint in meta.json)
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
import townkit as K  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q790099"
G = 0.6                                 # lawns inside the third enclosure above the plain (see the docstring)
E3X, E3Z0, E3Z1 = 47.5, -43.5, 66.5     # third enclosure wall (centre line): 95 × 110 m
MOX, MOZ0, MOZ1 = 40.0, -37.5, 59.5     # outer edge of the moat
ISX, ISZ0, ISZ1 = 25.0, -22.0, 33.5     # island (inner edge of the moat)
CWX = 4.25                              # half-width of the causeways across the moat
E2X, E2Z0, E2Z1 = 19.0, -14.5, 27.5     # second enclosure wall: 38 × 42 m
E1X, E1Z0, E1Z1 = 12.0, -8.0, 16.0      # first enclosure (brick): 24 × 24 m
G4Z = 137.0                             # gopura IV (67 m of causeway from gopura III)
PLAT = 0.9                              # T platform
FOOTPRINT = [(-E3X - 2, E3Z0 - 2), (E3X + 2, E3Z0 - 2), (E3X + 2, 66.0), (40.0, 66.0), (40.0, G4Z + 7.5),
             (-40.0, G4Z + 7.5), (-40.0, 66.0), (-E3X - 2, 66.0)]


H.LITE, H.RIB = False, 1.0
H.STONE = np.array((0.68, 0.43, 0.32))
H.LIGHT = np.array((0.77, 0.52, 0.39))
H.ROOF = np.array((0.50, 0.34, 0.27))
H.RNG = np.random.default_rng(967)
S, M, PINK, RED = "sillares", "mamposteria", H.STONE, np.array((0.62, 0.36, 0.26))
LAT, BRICK = np.array((0.55, 0.35, 0.25)), np.array((0.62, 0.32, 0.22))
GRASS, EARTH = np.array((0.41, 0.50, 0.24)), np.array((0.68, 0.48, 0.31))


_ped = H.pediment


def carved(hw, y, h, w, c=None, mat=None, deep=0.35, **kw):
    """A pediment of Banteay Srei: leaves standing along its border, scrolls of foliage round a god on its mount, and a fan of
    naga heads at each end."""
    c = H.STONE if c is None else np.asarray(c)
    _ped(hw, y, h, w, c, mat, deep, naga=False)
    mat = mat or S
    O_, I_, J_ = (H.flame(hw * k, h * q, y + e) for k, q, e in ((0.98, 0.99, 0), (0.78, 0.78, 0), (0.60, 0.60, 0.04 * h)))
    n = len(O_)
    for i in range(1, n - 1):                                          # the leaves of the border
        (x, v), (a, b) = O_[i], I_[i]
        m = ((x + a) / 2, (v + b) / 2)
        t = np.array((O_[i + 1][0] - O_[i - 1][0], O_[i + 1][1] - O_[i - 1][1]), float)
        t = t / max(np.hypot(*t), 1e-6) * hw * 0.085
        q = [(a, b, w), (m[0] - t[0], m[1] - t[1], w), (x, v, w), (m[0] + t[0], m[1] + t[1], w)]
        for j in range(4):
            A.add(mat, [q[j], q[(j + 1) % 4], (m[0], m[1], w + 0.07)], c * (1.12 if j < 2 else 0.96), (0, 0, 1))
    for i in range(2, n - 2, 2):                                       # the scrolls of the tympanum
        x, v = J_[i]
        r = hw * 0.09
        P = [(x + r * math.cos(k * math.pi / 3), v + r * math.sin(k * math.pi / 3), w - 0.1) for k in range(6)]
        for j in range(6):
            A.add(mat, [P[j], P[(j + 1) % 6], (x, v, w + 0.02)], c * (1.1 if j % 2 else 0.85), (0, 0, 1))
    r = hw * 0.13                                                      # the god and the animal that carries it
    A.ball(mat, 0, y + h * 0.17, w - 0.05, r * 1.2, c * 1.1, 6, (1.5, 0.8, 0.6)); A.ball(mat, 0, y + h * 0.31, w - 0.04, r * 0.85, c * 1.16, 6, (1, 1.25, 0.7)); A.ball(mat, 0, y + h * 0.42, w - 0.03, r * 0.5, c * 1.18, 6)
    for s in (-1, 1):                                                  # the nagas
        A.slab(mat, [(s * hw * 0.88, y), (s * hw * 1.18, y + 0.02 * h), (s * hw * 1.32, y + 0.2 * h), (s * hw * 1.16, y + 0.26 * h), (s * hw * 0.98, y + 0.16 * h)], w - deep * 0.8, w + 0.03, c * 0.97)
        for k, (g, l) in enumerate(((20, 0.30), (48, 0.38), (74, 0.42), (100, 0.34))):
            g = math.radians(g)
            d, e = np.array((s * math.cos(g), math.sin(g))), np.array((-s * math.sin(g), math.cos(g)))
            o, L = np.array((s * hw * 1.2, y + 0.16 * h)), l * h * 0.8
            A.slab(mat, [tuple(o + e * 0.06 * h), tuple(o + d * L * 0.65 + e * 0.085 * h), tuple(o + d * L), tuple(o + d * L * 0.65 - e * 0.085 * h), tuple(o - e * 0.06 * h)], w - deep * 0.7 + 0.02 * k, w + 0.02 + 0.02 * k, c * (1.02 + 0.03 * (k % 2)))


H.pediment = carved


def ruin(p, q, t, y, lo, hi, c, seed, gap=0.06):
    E.ruin(M, [p, q], t, y, lo, hi, c, seed, seg=2.4, found=0.15, gap=gap)


def tower(cx, cz, y0, top, w, seed):
    """A sanctuary tower: moulded foot, redented body with a guardian in every corner pier, doors and false doors under their
    pediments, and the receding tiers with their little antefixes."""
    h = (top - y0) * 0.36
    c = PINK * 0.55 + RED * 0.45
    H.shrine(cx, cz, y0, y0 + h, w, c, false=(1, 2, 3), dw=w * 0.5, dh=h * 0.56, a=0.5, m=0.78)
    for d in range(4):
        with at(90 * d, cx, cz):
            for s in (-1, 1):                                   # the devatas in their niches
                u = s * w * 0.64
                A.rect(S, u - 0.14, u + 0.14, y0 + h * 0.24, y0 + h * 0.7, c * 0.6, w * 0.8 + 0.03)
                A.limb(S, (u, y0 + h * 0.25, w * 0.8 + 0.06), (u, y0 + h * 0.55, w * 0.8 + 0.06), 0.09, 0.07, H.LIGHT, 5); A.ball(S, u, y0 + h * 0.61, w * 0.8 + 0.07, 0.075, H.LIGHT, 5)
            H.pediment(w * 0.52, y0 + h * 0.64, h * 0.62, w + 0.34, c * 1.05, deep=0.3)
    H.prasat(cx, cz, y0 + h, top, w * 0.95, 4, prof=lambda t: (1 - t ** 1.35) ** 0.72, c=c, worn=0.02, leaf=0.3, peds=False)


def guardian(x, z, ang, kind):
    """A kneeling guardian, one knee up, with the head of a monkey, a lion or a garuda."""
    c = H.tone(H.LIGHT, 0.06)
    with at(ang, x, z):
        bx(S, -0.36, 0.36, 0, 0.5, -0.36, 0.36, PINK, "xXzZ"); bx(S, -0.42, 0.42, 0.5, 0.62, -0.42, 0.42, H.LIGHT, "xXzZY")
        with at(0, 0, 0, 0.62):
            A.limb(S, (-0.17, 0.1, -0.2), (-0.2, 0.1, 0.28), 0.11, 0.09, c, 6); A.limb(S, (0.17, 0.1, -0.2), (0.2, 0.42, 0.2), 0.11, 0.09, c, 6); A.limb(S, (0.2, 0.42, 0.2), (0.2, 0.0, 0.26), 0.08, 0.06, c, 5)
            A.limb(S, (0, 0.12, -0.12), (0, 0.62, -0.05), 0.17, 0.2, c, 7); A.ball(S, 0, 0.86, 0, 0.16, c, 7, (1, 1.1, 1))
            for s in (-1, 1):
                A.limb(S, (s * 0.21, 0.62, -0.05), (s * 0.26, 0.38, 0.08), 0.06, 0.05, c, 5); A.limb(S, (s * 0.26, 0.38, 0.08), (s * 0.12, 0.38, 0.26), 0.05, 0.04, c, 5)
            if kind == 0:
                A.ball(S, 0, 0.82, 0.14, 0.09, c * 1.05, 6)
            elif kind == 1:
                A.lat(S, [(0.19, 0), (0.24, 0.12), (0.12, 0.3)], c * 0.9, 8, 0, -0.07, 0.72)
            else:
                A.limb(S, (0, 0.85, 0.1), (0, 0.78, 0.3), 0.07, 0.015, c, 5)
            A.lat(S, [(0.13, 0), (0.1, 0.1), (0.05, 0.18), (0.0, 0.3)], H.LIGHT, 7, 0, 0, 1.0)


def hall(x, z, y, L, hw, ye, yr, c, d0=-1, d1=1, windows=2):
    """A small vaulted hall along z: walls, windows with balusters and the crested roof."""
    with at(0, x, z):
        for s in (-1, 1):
            with at(90 * s, s * hw, 0):
                A.rect(S, -L, L, y, ye, c, 0); bx(S, -L, L, y, y + 0.3, 0, 0.14, c * 0.94, "ZY"); bx(S, -L, L, ye - 0.3, ye + 0.03, 0, 0.18, c * 1.08, "Zy")
                for i in range(windows):
                    H.window(-L + 2 * L * (i + 0.5) / windows, 0.95, (ye - y) * 0.46, y + (ye - y) * 0.28, 0, c * 1.1)
        H.vault(hw, ye, yr, -L, L, rib=0.55, over=0.22)


def sanctuary():
    T = [(-9, -4), (9, -4), (9, 4), (4.5, 4), (4.5, 12.8), (-4.5, 12.8), (-4.5, 4), (-9, 4)]
    H.plinth(T, 0, PLAT, PINK, top=H.LIGHT * 0.85, k=0.55, prof=H.PLINTH, found=0.5)
    tower(0, 0, PLAT, 10.4, 1.95, 1)
    for s in (-1, 1):
        tower(s * 6.0, 0, PLAT, 9.0, 1.66, 2 + s)
        H.steps(0, s * 6.0, 0, 0, PLAT, 4.1, 1.1, 1.5); H.steps(180, s * 6.0, 0, 0, PLAT, 4.1, 1.1, 1.5)
        H.steps(90 * s, 0, 0, 0, PLAT, 9.1, 1.1, 1.5)
    H.steps(0, 0, 0, 0, PLAT, 12.9, 1.1, 1.6); H.steps(180, 0, 0, 0, PLAT, 4.1, 1.1, 1.5)
    c = PINK * 0.5 + RED * 0.5
    H.plinth([(-2.2, 2.6), (2.2, 2.6), (2.2, 9.7), (-2.2, 9.7)], PLAT, PLAT + 0.42, PINK, k=0.35, found=0.05)
    hall(0, 2.9, PLAT, 0.9, 1.15, 3.2, 4.1, c, windows=0)              # the passage from the tower
    hall(0, 6.5, PLAT + 0.42, 2.9, 1.75, 3.75, 5.3, c, windows=2)      # the mandapa
    with at(0):
        H.gable(1.75, PLAT + 0.42, 3.75, 5.3, 9.42, c); H.pediment(2.0, 3.55, 2.9, 9.66, H.LIGHT * 0.95); H.pediment(1.35, 3.2, 1.9, 9.98, H.LIGHT)
        H.door(0, 0.95, 1.7, PLAT + 0.44, 9.5)
        H.steps(0, 0, 0, PLAT, PLAT + 0.42, 9.7, 0.6, 1.4, cheek=False)
    for s in (-1, 1):
        with at(90 * s, 0, 6.5):
            H.door(0, 0.8, 1.6, PLAT + 0.44, 1.78); H.pediment(1.0, 3.0, 1.5, 2.0, H.LIGHT * 0.95, deep=0.25)
    k = 0
    for x, z, a in ((-1.45, 13.7, 0), (1.45, 13.7, 0), (-7.3, 4.8, 0), (-4.9, 5.0, 0), (4.9, 5.0, 0), (7.3, 4.8, 0), (9.8, -1.3, 90), (9.8, 1.3, 90), (-9.8, -1.3, 270), (-9.8, 1.3, 270)):
        guardian(x, z, a, k % 3); k += 1


def library(cx, cz):
    """A library: walls of laterite and sandstone, two false storeys of vaults, and the famous pediments piled at both ends."""
    c = RED * 0.6 + PINK * 0.4
    H.plinth([(cx - 2.6, cz - 3.8), (cx + 2.6, cz - 3.8), (cx + 2.6, cz + 3.8), (cx - 2.6, cz + 3.8)], 0, 0.6, PINK, k=0.5, prof=H.PLINTH, found=0.4)
    hall(cx, cz, 0.6, 3.4, 2.15, 3.3, 4.6, c, windows=0)
    with at(0, cx, cz):
        for s in (-1, 1):
            with at(90 * s, s * 1.4, 0):
                A.rect(S, -3.2, 3.2, 4.0, 5.1, c, 0); bx(S, -3.2, 3.2, 4.95, 5.15, 0, 0.16, c * 1.1, "ZYy")
                for u in (-2.0, 0, 2.0):
                    H.window(u, 0.7, 0.5, 4.35, 0.0, blind=True)
        H.vault(1.4, 5.1, 6.1, -3.2, 3.2, rib=0.55, over=0.2)
        for a in (0, 180):
            with at(a):
                A.rect(S, -2.15, 2.15, 0.6, 4.1, c, 3.4); A.rect(S, -1.4, 1.4, 4.0, 5.4, c, 3.2)
                bx(S, -2.15, 2.15, 3.0, 3.33, 3.4, 3.6, c * 1.08, "xXZYy"); bx(S, -2.15, 2.15, 0.6, 0.95, 3.4, 3.55, c * 0.95, "xXZY")
                H.pediment(1.55, 4.95, 2.1, 3.55, H.LIGHT * 0.92); H.pediment(2.0, 3.35, 2.5, 3.8, H.LIGHT * 0.98)     # the pediments, each in front of the other
                for s in (-1, 1):
                    bx(S, *sorted((s * 0.72, s * 1.25)), 0.6, 2.8, 3.4, 4.1, c * 1.05, "xXZ"); A.limb(S, (s * 0.62, 0.6, 4.2), (s * 0.62, 2.35, 4.2), 0.09, 0.09, H.LIGHT, 8)
                bx(S, -1.3, 1.3, 2.35, 2.85, 3.5, 4.25, H.LIGHT, "xXZYy"); H.pediment(1.3, 2.8, 1.7, 4.3, H.LIGHT * 1.04, deep=0.3)
                H.door(0, 0.9, 1.7, 0.62, 4.02, false=a == 0)
        H.steps(180, 0, 0, 0, 0.6, 4.3, 0.8, 1.1, cheek=False)


def gopura(x, z, ang, hw, L, ye, yr, wing, c, y=0.45, porch=(1, 1), peds=True, high=1.9, roof=True):
    """A small gatehouse across the axis: a passage under a steep gable, pillared porches with their great pointed pediments, and
    low wings left and right with a window and a side door."""
    with at(ang, x, z):
        H.plinth(H.cross(0, 0, wing + 0.3, L + 2.2, hw + 0.45, 1.5 + 0.3), 0, y, LAT, top=H.LIGHT * 0.85, k=0.4, found=0.8, mat=M)
        if roof:
            hall(0, 0, y, L, hw, ye, yr, c, windows=0)
        for a in (0, 180):
            with at(a):
                H.gable(hw, y, ye, yr, L, c)
                if peds:
                    H.pediment(hw + 0.35, ye - 0.15, (yr - ye) + high, L + 0.3, H.LIGHT * 0.95)
                if porch[a // 180]:
                    for s in (-1, 1):
                        for w in (L + 0.75, L + 1.75):
                            H.pillar(s * (hw - 0.3), w, y, ye - 0.7, 0.2, H.LIGHT)
                        bx(S, *sorted((s * (hw - 0.55), s * (hw - 0.05))), ye - 0.7, ye - 0.32, L, L + 2.0, c * 1.06, "xXyZY")
                    if peds:
                        H.pediment(hw + 0.1, ye - 0.4, (yr - ye) * 0.8 + high * 0.72, L + 2.05, H.LIGHT, deep=0.3)
                H.steps(0, 0, 0, 0, y, L + 2.3, 0.7, hw * 1.5, cheek=False)
        for s in (-1, 1):                                             # the wings
            with at(90 * s):
                for t in (-1, 1):
                    with at(0 if t > 0 else 180, 0, 0):
                        pass
                e = ye * 0.82
                for t in (0, 180):
                    with at(-90 * s + t):
                        u0, u1 = sorted((s * hw, s * wing)) if t == 0 else sorted((-s * hw, -s * wing))
                        A.rect(S, u0, u1, y, e, c, 1.45); bx(S, u0, u1, e - 0.28, e + 0.05, 1.45, 1.66, c * 1.08, "xXZYy"); bx(S, u0, u1, y, y + 0.3, 1.45, 1.6, c * 0.94, "xXZY")
                        m, W = (u0 + u1) / 2, u1 - u0
                        H.window(m - (W * 0.18 if W > 3 else 0) * (1 if m > 0 else -1), min(1.3, W * 0.42), 1.1, y + 0.85, 1.46, c * 1.1)
                        if W > 3:
                            H.door(m + W * 0.3 * (1 if m > 0 else -1), 0.75, 1.75, y, 1.46, lintel=False)
                A.rect(S, -1.45, 1.45, y, e, c, wing)
                H.door(0, 0.8, 1.7, y, wing + 0.02)
                H.vault(1.45, e, e + 0.95, hw, wing, rib=0.6, over=0.2, lost=0.0 if roof else 0.7)
                if peds:
                    H.pediment(1.45, e - 0.1, 2.0, wing + 0.2, H.LIGHT * 0.95, deep=0.3)


def gallery(p, q, w, h, seed):
    """A long laterite gallery without its roof: ruined walls with sandstone doorways on a low base."""
    (x0, z0), (x1, z1) = p, q
    along = abs(x1 - x0) > abs(z1 - z0)
    L = math.dist(p, q)
    with at(90 if along else 0, (x0 + x1) / 2, (z0 + z1) / 2):          # its length along the frame's w
        H.plinth(H.rring(-w / 2 - 0.3, w / 2 + 0.3, -L / 2 - 0.3, L / 2 + 0.3, 5), 0, 0.42, LAT, top=(LAT + EARTH) * 0.5, k=0.3, mat=M, found=0.4)
        a, b = w / 2 - 0.25, L / 2 - 0.25
        for s in (-1, 1):
            ruin((s * a, -b), (s * a, -0.8), 0.5, 0.42, 0.5, h, LAT, seed + s, 0.1); ruin((s * a, 0.8), (s * a, b), 0.5, 0.42, 0.5, h, LAT, seed + 2 + s, 0.1)
            ruin((-a, s * b), (a, s * b), 0.5, 0.42, h * 0.6, h, LAT, seed + 5 + s, 0)
            with at(90 * s, s * a, 0, 0.42):
                for t in (-1, 1):
                    bx(S, *sorted((t * 0.5, t * 0.8)), 0, 2.0, -0.3, 0.3, H.LIGHT, "xXzZ")
                bx(S, -0.95, 0.95, 2.0, 2.35, -0.32, 0.32, H.LIGHT)
    E.rocks(M, int(L * 0.7), lambda R: (R.uniform(min(x0, x1) - 2, max(x0, x1) + 2), G if z0 < 60 else 0, R.uniform(min(z0, z1) - 2, max(z0, z1) + 2)), 0.5, LAT, seed + 9)


def walls():
    """The laterite walls of the second and third enclosures with their rounded coping."""
    def wall(p, q, y0, h, t):
        L = math.dist(p, q)
        n = max(1, round(L / 4.5))
        with A.side(p, q):
            for i in range(n):
                u0, u1 = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n
                c, d = H.tone(LAT, 0.13), H.RNG.uniform(-0.07, 0.03)
                bx(M, u0, u1, y0 - 0.5, y0 + 0.3, -t - 0.12, t + 0.12, c * 0.92, "zZY"); bx(M, u0, u1, y0 + 0.3, y0 + h - 0.45, -t, t, c, "zZ")
                bx(M, u0, u1, y0 + h - 0.45, y0 + h - 0.2 + d, -t - 0.14, t + 0.14, c * 1.06, "xXzZyY"); bx(M, u0, u1, y0 + h - 0.2 + d, y0 + h + d, -t * 0.55, t * 0.55, c * 0.9, "xXzZY")
    for X, Z0, Z1, y, h, t, g0, g1 in ((E2X, E2Z0, E2Z1, G, 2.2, 0.4, 3.6, 4.6), (E3X, E3Z0, E3Z1, 0.3, 2.3, 0.45, 3.6, 7.2)):
        for p, q in (((-X, Z1), (-g1, Z1)), ((g1, Z1), (X, Z1)), ((X, Z1), (X, Z0)), ((X, Z0), (g0, Z0)), ((-g0, Z0), (-X, Z0)), ((-X, Z0), (-X, Z1))):
            wall(p, q, y, h, t)


def ground():
    """Lawns, trodden earth and the moat with its laterite steps."""
    Z = lambda x, z: EARTH if (abs(x) < 2.6 or (abs(x) < 21 and -17 < z < 31)) else GRASS          # noqa: E731
    R = np.random.default_rng(4)
    def patch(x0, x1, z0, z1, y, s=4.2):
        nx, nz = max(1, round((x1 - x0) / s)), max(1, round((z1 - z0) / s))
        for i in range(nx):
            for j in range(nz):
                a, b, e, f = x0 + (x1 - x0) * i / nx, x0 + (x1 - x0) * (i + 1) / nx, z0 + (z1 - z0) * j / nz, z0 + (z1 - z0) * (j + 1) / nz
                C = [np.clip(Z(p, q) * R.uniform(0.9, 1.08) * 0.8 + (EARTH if R.random() < 0.3 else GRASS) * 0.2, 0, 1) for p, q in ((a, e), (b, e), (b, f), (a, f))]
                A.add("suelo", [(a, y, e), (b, y, e), (b, y, f), (a, y, f)], np.array(C), (0, 1, 0))
    patch(-E3X, E3X, E3Z0, MOZ0, G); patch(-E3X, E3X, MOZ1, E3Z1, G); patch(-E3X, -MOX, MOZ0, MOZ1, G); patch(MOX, E3X, MOZ0, MOZ1, G)
    patch(-ISX, ISX, ISZ0, ISZ1, G); patch(-CWX, CWX, MOZ0, ISZ0, G); patch(-CWX, CWX, ISZ1, MOZ1, G)
    for s in (-1, 1):                                                  # the two halves of the moat
        P = [(s * CWX, MOZ0), (s * MOX, MOZ0), (s * MOX, MOZ1), (s * CWX, MOZ1), (s * CWX, ISZ1), (s * ISX, ISZ1), (s * ISX, ISZ0), (s * CWX, ISZ0)]
        P = np.array(K.ccw(P), float)
        for i, (y0, y1) in enumerate(((0.3, G), (0.02, 0.3), (-0.3, 0.02))):
            a, b = H.grown(P, -0.75 * i), H.grown(P, -0.75 * (i + 1))
            for j in range(len(P)):
                k = (j + 1) % len(P)
                n = max(1, round(math.dist(a[j], a[k]) / 9))
                e = a[k] - a[j]; out = (-e[1] * 1.0, 0, e[0] * 1.0)
                for t in range(n):
                    f = lambda Q, w, y: (Q[j][0] + (Q[k][0] - Q[j][0]) * w, y, Q[j][1] + (Q[k][1] - Q[j][1]) * w)          # noqa: E731,B023
                    c = H.tone(LAT if i else PINK * 0.9, 0.12)
                    A.add(M, [f(a, t / n, y0), f(a, (t + 1) / n, y0), f(a, (t + 1) / n, y1), f(a, t / n, y1)], c, out)
                    A.add(M, [f(a, t / n, y0), f(a, (t + 1) / n, y0), f(b, (t + 1) / n, y0), f(b, t / n, y0)], c * 1.1, (0, 1, 0))
        for x0, x1, z0, z1 in ((ISX, MOX, MOZ0, MOZ1), (CWX, ISX, MOZ0, ISZ0), (CWX, ISX, ISZ1, MOZ1)):
            a, b = sorted((s * (x0 + 1.55 - (1.55 + 1.55 if x0 == ISX and False else 0)), s * (x1 - (1.55 if x1 == MOX else -1.55))))
            lo, hi = z0 + 1.55, z1 - 1.55
            A.add("water", [(a, -0.1, lo), (b, -0.1, lo), (b, -0.1, hi), (a, -0.1, hi)], (0.27, 0.31, 0.20), (0, 1, 0))
    for _ in range(90):                                                # water lilies
        s, x, z = R.choice([-1, 1]), R.uniform(28, 38), R.uniform(-34, 56)
        r, t = R.uniform(0.3, 0.8), R.uniform(0, 6)
        A.add("jardin", [(s * x + r * math.cos(t + k * 1.257), 0.02, z + r * math.sin(t + k * 1.257)) for k in range(5)], np.array((0.32, 0.48, 0.20)) * R.uniform(0.8, 1.2), (0, 1, 0))


def causeway():
    z0, z1 = E3Z1 + 7.2, G4Z - 6.8
    n = 20
    for i in range(n):
        a, b = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
        for x0, x1, c, y in ((-3.2, -2.5, LAT, 0.34), (-2.5, 0, EARTH * 1.05, 0.28), (0, 2.5, EARTH, 0.28), (2.5, 3.2, LAT, 0.34)):
            bx(M if c is LAT else "suelo", x0, x1, -0.3, y, a, b, H.tone(c, 0.08), "xXY" if abs(x0) > 2.6 or abs(x1) > 2.6 else "Y")
        for s in (-1, 1):
            for z in (a + 0.8, (a + b) / 2 + 0.8):
                if H.RNG.random() < 0.12:
                    continue
                c = H.tone(PINK, 0.12)
                with at(H.RNG.uniform(-6, 6), s * 3.75, z):
                    bx(S, -0.2, 0.2, -0.1, 0.9, -0.2, 0.2, c, "xXzZ"); A.lat(S, [(0.27, 0), (0.3, 0.08), (0.2, 0.18), (0.24, 0.3), (0.0, 0.62)], c * 1.1, 4, 0, 0, 0.9)
    for s in (-1, 1):                                                  # the corridors beside it: pillars that lost their roof
        H.plinth([(s * 6 - 1.4, 108), (s * 6 + 1.4, 108), (s * 6 + 1.4, 130), (s * 6 - 1.4, 130)], 0, 0.45, LAT, mat=M, k=0.3, top=(LAT + EARTH) * 0.5)
        for z in np.arange(109.0, 130.0, 2.2):
            h = H.RNG.uniform(0.5, 2.1)
            H.pillar(s * 5.1, z, 0.45, 0.45 + h, 0.2, PINK, base=h > 1.2)
        ruin((s * 7.1, 108.3), (s * 7.1, 129.7), 0.45, 0.45, 0.5, 1.7, LAT, 70 + s, 0.1)
    for p, q, w, h, k in (((5.0, 73.7), (17.8, 73.7), 3.6, 2.2, 81), ((-5.0, 73.7), (-17.6, 73.7), 3.6, 2.2, 82), ((11.5, 103.5), (31.0, 103.5), 4.6, 2.5, 83), ((-12.0, 103.0), (-38.5, 103.0), 5.6, 2.5, 84),
                          ((-16.4, 91.0), (-35.0, 91.0), 3.8, 2.0, 85), ((-16.4, 117.0), (-35.0, 117.0), 3.8, 2.0, 86)):
        gallery(p, q, w, h, k)
    for s in (-1, 1):
        ruin((s * 6.0, G4Z), (s * 15.0, G4Z), 0.9, 0.0, 0.4, 1.5, LAT, 90 + s)


def life():
    R = np.random.default_rng(12)
    k, done = 0, []
    for _ in range(1600):
        x, z = R.uniform(-54, 54), R.uniform(-52, 148)
        if abs(x) < E3X + 3.5 and z < E3Z1 + 6 or abs(x) < 10 or z > G4Z - 9 and abs(x) < 16 or 68 < z and ((3 < x < 34 and 69 < z < 109) or (-41 < x < -3 and 69 < z < 121)) or any(math.dist((x, z), q) < 7.2 for q in done):
            continue
        done.append((x, z))
        H.jungle(x, z, 0, R.uniform(15, 27), R.uniform(5, 8), k, n=6, leaves=6, bark=(0.55, 0.50, 0.42)); k += 1
    for x, z, h in ((44, -40.5, 24), (-44.5, -30, 27), (44, 30, 21), (-44, 48, 25), (43.5, 62.5, 20), (-22.5, 29, 15), (22.5, -18, 17), (-43.7, 8, 19)):
        H.jungle(x, z, G, h, h * 0.27, k, n=7, leaves=7, bark=(0.62, 0.57, 0.48)); k += 1
    for s in (-1, 1):
        for z in range(-45, 68, 9):
            A.clump(s * (48.6 + R.uniform(0, 0.4)), 0.9, z + R.uniform(-3, 3), R.uniform(1.0, 1.9), np.array((0.27, 0.38, 0.15)) * R.uniform(0.8, 1.2), k, 6, 0.8); k += 1
    for i in range(44):
        q = i % 3
        O.visitor(R.uniform(-2, 2), 0.3 if q == 0 else G, R.uniform(76, 126) if q == 0 else R.uniform(36, 60), R) if q < 2 else O.visitor(R.choice([-1, 1]) * R.uniform(13, 18), G, R.uniform(-5, 21), R)
    H.monk(1.2, 33.5, G); H.monk(2.0, 34.1, G)
    E.rocks(M, 50, lambda q: (q.uniform(-18, 18), G, q.uniform(-13, 26)), 0.35, LAT, 3)
    E.rocks(S, 40, lambda q: (q.choice([-1, 1]) * q.uniform(5, 30), 0, q.uniform(76, 130)), 0.6, PINK, 5)


def main():
    c = PINK * 0.6 + RED * 0.4
    with at(0, 0, 0, G):
        sanctuary()
        for s in (-1, 1):
            library(s * 8.4, 10.0)
        gopura(0, E1Z1 + 1.2, 0, 1.05, 1.2, 2.7, 3.7, 2.5, c, 0.35, porch=(0, 0), high=1.2)
        gopura(0, E2Z1, 0, 1.35, 1.5, 3.2, 4.5, 4.4, c, 0.45)
        gopura(0, E2Z0, 0, 1.2, 1.4, 3.0, 4.1, 3.4, c, 0.45, porch=(0, 1))
        H.plinth([(-2, -9.6), (2, -9.6), (2, -6.4), (-2, -6.4)], 0, 0.4, LAT, mat=M, k=0.3)                     # the brick shrine on the west
        H.shrine(0, -8.0, 0.4, 2.9, 1.4, BRICK, M, doors=(0, 2), dw=0.8, dh=1.6)
        H.prasat(0, -8.0, 2.9, 6.0, 1.35, 3, c=BRICK, mat=M, trunc=0.6, worn=0.08)
        for i, (p, q) in enumerate((((-E1X, E1Z0), (-E1X, E1Z1)), ((E1X, E1Z0), (E1X, E1Z1)), ((-E1X, E1Z1), (-2.9, E1Z1)), ((2.9, E1Z1), (E1X, E1Z1)), ((-E1X, E1Z0), (-2.3, E1Z0)), ((2.3, E1Z0), (E1X, E1Z0)))):
            ruin(p, q, 0.8, 0.0, 0.4, 1.7, BRICK, 20 + i)
        for s in (-1, 1):
            gallery((s * 15.6, -7.5), (s * 15.6, 15.5), 3.4, 2.3, 61 + s); gallery((s * 5.6, 23.3), (s * 16.9, 23.3), 3.0, 2.1, 63 + s); gallery((s * 4.4, -11.4), (s * 16.9, -11.4), 2.8, 2.1, 65 + s)
    with at(0, 0, 0, 0.3):
        gopura(0, E3Z1, 0, 1.9, 2.6, 3.7, 5.3, 6.8, c, 0.7, peds=False, roof=False)
        gopura(0, E3Z0, 0, 1.4, 1.6, 3.1, 4.2, 3.5, c, 0.6, peds=False, roof=False)
    gopura(0, G4Z, 0, 1.7, 2.3, 3.7, 5.2, 5.2, c * 1.04, 0.6)
    causeway(); walls()
    H.lichen(0.5, mats=(S, H.MROOF), moss=(0.40, 0.42, 0.30), moss_k=0.1); H.lichen(0.5, mats=(M,))
    ground(); life()
    A.save(QID, FOOTPRINT, vary=0.1, freq=0.12, join={"tela": "madera"})


if __name__ == "__main__":
    main()
