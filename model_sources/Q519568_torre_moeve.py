"""
Torre Moeve (Q519568; former Torre Repsol, Torre Caja Madrid and Torre Cepsa), Cuatro Torres Business Area, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Norman Foster (1935, Foster + Partners) with Gonzalo Martínez-Pita, 2004–2009 — protected.

Measurements (see meta.json for the sources):
- OpenStreetMap way 188396764 and its 15 building:part ways: plan 53.3 × 42.9 m, two cores of 13.3 × 23.5 m, 248.3 m high; office
  blocks at 25.6–81.9, 92.1–153.5 and 163.7–220 m, set back at the two platforms between them; frame above 240.4 m.
- Photographs: 11, 12 and 11 office floors (34 in all), each a band of blue glass over a band of dark louvres; the platforms closed
  with dark louvres; the end faces with a sunken ribbed strip between two bands of steel plates; the edge of the great opening at
  the top is rounded, like a tube, along the beam and the two cores.
Estimated: the radius of that rounded edge (4.2 m) and the entrance hall. Left out: the sign and the wind turbines.

Axes (docs/MODEL_SPEC.md): +Y up, the south façade faces +Z (heading 191.6°), +X points east; origin = centroid of the OSM outline.

    python model_sources/Q519568_torre_moeve.py   -> models/Q519568/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, rect, save, side, up  # noqa: E402

ST = np.array((0.80, 0.81, 0.82))         # stainless steel plates
JT = ST * 0.86
RB = np.array((0.55, 0.55, 0.54))         # ribbed strip of the end faces
DK = np.array((0.13, 0.14, 0.16))         # dark louvres
GL = np.array((0.27, 0.36, 0.48))
FND, TOP = -6.0, 248.3
CX0, CX1, CZ = 13.35, 26.65, 11.77
XB, ZO, XM, ZM, ZS = 16.3, 21.45, 14.38, 18.8, 11.70
BLOCKS = [(25.6, 81.9, 11), (92.1, 153.5, 12), (163.7, 220.0, 11)]
XO, YO, RD = CX0 + 4.2, 244.6, 4.2        # where the rounded edge of the opening starts, and its radius
Y3 = 220.0
rng = np.random.default_rng(5)


def joints(u0, u1, y0, y1, w, step=4.68):
    """The horizontal joints between the steel plates."""
    for k in range(int(math.ceil(y0 / step)), int(y1 / step) + 1):
        if y0 + 0.2 < k * step < y1 - 0.2:
            rect("steel", u0, u1, k * step - 0.07, k * step + 0.07, JT, w + 0.05)


def core():
    """The east core; the west one is the same, turned half a circle."""
    with at(90):                                                       # end face: u from -CZ to CZ, w = x
        for s in (-1, 1):
            a, b = sorted((s * 7.15, s * CZ))
            rect("steel", a, b, FND, TOP, ST, CX1)
            joints(a, b, 0, TOP, CX1)
            bx("steel", *sorted((s * 7.15, s * 7.2)), FND, TOP, CX1 - 0.8, CX1, JT, "x" if s > 0 else "X")
        rect("steel", -7.15, 7.15, FND, TOP, RB, CX1 - 0.8)
        for k in range(29):                                            # ribs
            u = -7.0 + 0.5 * k
            rect("steel", u - 0.08, u + 0.08, 0, TOP, RB * 1.28, CX1 - 0.62)
        for k in range(1, 54):
            rect("hierro", -7.15, 7.15, k * 4.68 - 0.1, k * 4.68 + 0.1, (0.30, 0.30, 0.30), CX1 - 0.56)
    for t in (0, 180):                                                 # broad faces
        s = 1 if t == 0 else -1
        a, b = (CX0, CX1) if t == 0 else (-CX1, -CX0)
        o0, o1 = (XO, CX1) if t == 0 else (-CX1, -XO)
        with at(t):
            rect("steel", a, b, FND, Y3, ST, CZ)
            joints(*((XB, CX1) if t == 0 else (-CX1, -XB)), 0, Y3, CZ)
            rect("steel", o0, o1, Y3, TOP, ST, CZ)
            joints(o0, o1, Y3, TOP, CZ)
    with at(-90):                                                      # inner face, seen above the offices
        rect("steel", -CZ + RD, CZ - RD, Y3, YO - RD, ST * 0.95, -CX0)
        rect("steel", -CZ, CZ, FND, 30, ST * 0.8, -CX0)
    up("steel", [(CX0, TOP, -CZ), (CX1, TOP, -CZ), (CX1, TOP, CZ), (CX0, TOP, CZ)], ST * 0.92)
    up("steel", [(CX0, Y3, -CZ), (XO, Y3, -CZ), (XO, Y3, CZ), (CX0, Y3, CZ)], ST * 0.8)


def frame():
    """The beam between the cores and the rounded edge that runs along it and down the cores, on both faces."""
    n = 6
    prof = [(RD * math.sin(i / n * math.pi / 2), -RD * (1 - math.cos(i / n * math.pi / 2))) for i in range(n + 1)]
    for t in (0, 180):
        with at(t):
            rect("steel", -XO, XO, YO, TOP, ST, CZ)
            for k in range(-7, 8):
                rect("steel", k * 2.3 - 0.05, k * 2.3 + 0.05, YO, TOP, JT, CZ + 0.05)
            for (d0, w0), (d1, w1) in zip(prof, prof[1:]):
                x0, x1, y0, y1 = XO - d0, XO - d1, YO - d0, YO - d1
                z0, z1 = CZ + w0, CZ + w1
                m = (d0 + d1) / 2 / RD
                c = ST * (1.05 - 0.22 * m)
                add("steel", [(-x0, y0, z0), (x0, y0, z0), (x1, y1, z1), (-x1, y1, z1)], c, (0, -(z0 - z1), d1 - d0))
                for s in (-1, 1):
                    add("steel", [(s * x0, Y3, z0), (s * x0, y0, z0), (s * x1, y1, z1), (s * x1, Y3, z1)], ST * (1.02 - 0.1 * m), (-s * (z0 - z1), 0, d1 - d0))
    b = CZ - RD
    add("steel", [(-CX0, YO - RD, -b), (CX0, YO - RD, -b), (CX0, YO - RD, b), (-CX0, YO - RD, b)], ST * 0.78, (0, -1, 0))
    up("steel", [(-CX0, TOP, -CZ), (CX0, TOP, -CZ), (CX0, TOP, CZ), (-CX0, TOP, CZ)], ST * 0.92)
    for x in (-20, 20):
        bx("lead", x - 3, x + 3, TOP, TOP + 1.6, -4, 4, (0.52, 0.53, 0.54), "xXzZY")


def ring(xw, zf):
    """Half a storey beyond the cores, south side: from the core out to zf and back."""
    return [(-xw, ZS), (-xw, zf), (xw, zf), (xw, ZS)]


def walls(R):
    for a, b in zip(R, R[1:]):
        yield a, b, math.dist(a, b)


def offices():
    for y0, y1, n in BLOCKS:
        h = (y1 - y0 - 0.9) / n
        for a, b, L in walls(ring(XB, ZO)):
            with side(a, b):
                rect("hierro", -L / 2, L / 2, y0, y1, DK)
                m = max(4, round(L / 1.63))
                for f in range(n):
                    y = y0 + 1.7 + f * h
                    k = 0
                    while k < m:                                       # runs of panes of slightly different tone
                        j = min(m, k + int(rng.integers(2, 7)))
                        rect("glass", -L / 2 + 0.08 + (L - 0.16) * k / m, -L / 2 + 0.08 + (L - 0.16) * j / m, y, y + h * 0.63, GL * rng.choice((0.86, 1.0, 1.0, 1.12, 1.3)), 0.06)
                        k = j
                for k in range(1, m):
                    u = -L / 2 + 0.08 + (L - 0.16) * k / m
                    rect("hierro", u - 0.05, u + 0.05, y0 + 1.7, y1 - 0.9, DK * 1.3, 0.11)
        r = [(-XB, y1, ZS), (XB, y1, ZS), (XB, y1, ZO), (-XB, y1, ZO)]
        up("lead", r, (0.36, 0.37, 0.38))
        add("hierro", [(x, y0, z) for x, _, z in r], DK * 0.9, (0, -1, 0))
    # set-back storeys: over the hall and the two platforms, closed with louvres
    for y0, y1 in ((15.3, 25.6), (81.9, 92.1), (153.5, 163.7)):
        for a, b, L in walls(ring(XM, ZM)):
            with side(a, b):
                rect("hierro", -L / 2, L / 2, y0, y1, DK * 0.75)
                for k in range(9):
                    y = y0 + 0.6 + k * (y1 - y0 - 0.8) / 9
                    rect("hierro", -L / 2, L / 2, y, y + 0.42, DK * 1.9, 0.12)
    add("hierro", [(-XM, 15.3, ZS), (XM, 15.3, ZS), (XM, 15.3, ZM), (-XM, 15.3, ZM)], DK, (0, -1, 0))
    # the entrance hall between the cores
    rect("glass", -CX0, CX0, FND, 15.3, (0.36, 0.44, 0.49), 11.1)
    for k in range(-5, 6):
        bx("steel", k * 2.4 - 0.07, k * 2.4 + 0.07, 0, 15.3, 11.1, 11.3, ST * 0.8, "xXZ")
    for y in (4.2, 9.7):
        rect("steel", -CX0, CX0, y, y + 0.2, ST * 0.8, 11.22)


for t in (0, 180):
    with at(t):
        core(); offices()
frame()
up("lead", [(-CX0, Y3, -ZS), (CX0, Y3, -ZS), (CX0, Y3, ZS), (-CX0, Y3, ZS)], (0.36, 0.37, 0.38))
bx("lead", -8, 8, Y3, Y3 + 3.0, -5, 5, (0.46, 0.47, 0.48), "xXzZY")
save("Q519568", vary=0.05, look={"glass": {"roughness": 0.2}, "steel": {"roughness": 0.45}})
