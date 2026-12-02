"""
Castillo de Pedraza (Q15108264), at the end of the rocky spur of the walled village of Pedraza, Segovia (Spain) —
built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: a castle of the 13th century, rebuilt in the 15th (García Herrera) and reformed in the early 16th by
the Fernández de Velasco, dukes of Frías and Constables of Castile, who added the great wall joined to the keep and the
outer wall (barrera) with gun ports and a drawbridge (now gone). The sons of Francis I of France were held there
in 1528–1530. Bought by the painter Ignacio Zuloaga in 1926 and heavily restored (his studio and museum are in it).
Public domain (medieval and Renaissance work; the 20th-century restoration rebuilt the old forms).

What is modelled:
- The keep (torre del homenaje), about 10.5 × 10 m and 25 m high from the front courtyard, with its windows,
  merlons and the low tiled roof inside the parapet seen on the orthophoto.
- The great wall joined to the keep (about 14 m high) with its corbelled band and small merlons and the ruined
  turret at its east end; the front courtyard between it and the barrera (paving, lawn, the stepped cross base).
- The barrera: the low outer wall of the front with its half-round cubos, the gate between two cubos (the arch,
  the stone frame and the arms panel), the gun ports, the round corner tower on the east, the diagonal wall down
  the south-west side with its cubo and the round tower at the west corner.
- The rock-cut moat in front and along the south-west side (OSM), the stone causeway that replaced the
  drawbridge, its parapets with stone balls, the counterscarp and a strip of the esplanade in front.
- The inner enclosure on the edge of the cliff: north, east and west walls, the second, lower crenellated tower at
  the north-west corner, the west range (Zuloaga's house) with its tiled roof, the east tower and the outer east
  wall, the garden with its paths, a few trees and the pool, the annexes in the west bailey.
- The rock of the spur: the cliffs under the walls down to the real slopes (IGN MDT05), the esplanade in front.
- Not modelled: the village (houses, the walls of Pedraza), interiors, railings, the small details of the masonry.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 105318164 (castle outline), 819375747 (moat), 819375749/50/52/53/54 (cubos)
  (© OpenStreetMap contributors, ODbL) and the PNOA orthophoto (IGN, CC BY 4.0) for the keep, the great wall,
  the ranges, the walls on the cliff and the garden.
- Heights: measured on Wikimedia Commons photographs scaled by the widths of the orthophoto (±10 %): keep 25 m
  above the front courtyard, great wall 14 m, barrera 6 m above the esplanade (cubos 7.5–8.5 m).
- Ground: IGN MDT05 (5 m): y = 0 is the esplanade in front of the gate (1067.5 m); the courtyard of the front
  about 1.5 m lower, the garden 4–8 m lower, the slopes under the cliffs down to about 1030 m.

Axes (docs/MODEL_SPEC.md): +Y up, the gate front (south-east, towards the esplanade and the village) faces +Z
(heading 134.6°, square to the long axis of the OSM outline), +X points to 44.6°. Origin at the centroid of OSM way
105318164.

    python model_sources/Q15108264_castillo_de_pedraza.py   -> models/Q15108264/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, cap, walls, extrude, offset, ring_area, fbm, noise3,  # noqa: E402
                     crumple, tube, write_glb)

HEADING = 134.6

STONE = (0.78, 0.60, 0.38)       # the golden limestone and sandstone masonry
STONE_L = (0.86, 0.71, 0.48)     # dressed stone, copings, frames
STONE_D = (0.66, 0.49, 0.30)
KEEP_C = (0.76, 0.56, 0.35)
TILE = (0.60, 0.33, 0.22)
TILE_D = (0.50, 0.27, 0.18)
DARK = (0.10, 0.08, 0.07)
DOOR = (0.28, 0.18, 0.11)
PAVING = (0.80, 0.72, 0.58)
GRAVEL = (0.80, 0.76, 0.66)
GRASS = (0.42, 0.48, 0.24)
GRASS_D = (0.36, 0.41, 0.22)
ROCK = (0.66, 0.57, 0.43)
ROCK_D = (0.53, 0.46, 0.35)
EARTH = (0.58, 0.50, 0.37)
SCRUB = (0.33, 0.38, 0.22)
WATER = (0.30, 0.55, 0.70)
WHITE = (0.82, 0.82, 0.80)

# IGN MDT05 (CC BY 4.0), metres above y = 0 (1067.5 m) on a 5 m grid in the model axes: rows z0.., columns x0..
DEM = json.loads(r"""{"x0":-100.0,"z0":-100.0,"step":5,"h":[[-66.4,-65.0,-63.9,-63.1,-61.8,-60.8,-59.8,-59.0,-57.9,-56.9,-56.2,-55.6,-55.1,-54.6,-54.5,-54.3,-53.7,-53.4,-53.2,-52.5,-52.4,-52.4,-52.4,-52.4,-52.4,-52.4,-52.6,-52.6,-53.3,-53.7,-54.4,-55.2,-55.9,-57.1,-59.3,-61.4,-63.6,-65.5,-67.4,-68.8,-70.2],[-64.3,-63.3,-62.0,-61.0,-59.6,-58.6,-57.5,-56.3,-55.5,-54.8,-54.1,-53.4,-52.7,-52.4,-51.7,-51.5,-50.9,-50.5,-50.4,-50.1,-49.8,-49.5,-49.5,-49.4,-49.1,-49.5,-49.5,-49.6,-49.6,-49.6,-50.3,-51.0,-52.2,-53.9,-56.5,-59.1,-61.2,-63.5,-65.3,-67.1,-69.0],[-62.5,-61.2,-59.9,-58.8,-57.5,-56.5,-55.6,-54.3,-53.4,-52.7,-51.9,-51.2,-50.5,-49.9,-49.2,-48.7,-48.5,-47.8,-47.7,-47.6,-47.1,-46.7,-46.7,-46.6,-46.4,-46.7,-46.7,-46.7,-46.7,-46.9,-47.5,-48.3,-49.5,-51.0,-53.6,-56.4,-59.1,-61.8,-63.6,-65.6,-67.6],[-60.9,-59.5,-58.2,-56.8,-55.5,-54.4,-53.6,-52.1,-51.2,-50.5,-49.5,-48.7,-48.0,-47.3,-46.8,-46.3,-45.7,-45.0,-44.9,-44.8,-44.7,-44.1,-43.9,-43.8,-43.8,-43.8,-43.9,-44.2,-44.2,-44.7,-45.0,-45.7,-47.2,-49.3,-51.2,-54.1,-56.9,-59.6,-61.6,-64.2,-66.4],[-58.9,-57.5,-56.3,-55.1,-53.7,-52.4,-51.2,-50.0,-49.1,-48.0,-46.7,-46.0,-45.3,-44.6,-44.0,-43.4,-43.0,-42.7,-42.1,-42.0,-41.8,-41.8,-41.1,-40.9,-40.4,-41.0,-41.3,-41.9,-42.0,-42.0,-42.4,-43.1,-45.0,-47.4,-49.8,-52.5,-55.4,-58.1,-60.1,-62.8,-65.0],[-57.2,-55.7,-54.4,-53.0,-51.3,-50.1,-48.9,-47.7,-46.6,-45.3,-44.6,-43.9,-43.0,-42.1,-41.2,-40.6,-40.3,-40.1,-39.6,-39.2,-38.7,-38.3,-38.2,-38.1,-38.0,-38.2,-38.4,-39.1,-39.2,-39.5,-40.1,-40.9,-42.4,-45.2,-47.9,-50.8,-53.9,-56.7,-58.8,-61.1,-63.3],[-55.4,-53.8,-52.3,-50.9,-49.2,-47.9,-46.7,-45.4,-43.9,-43.2,-42.5,-41.5,-40.2,-39.3,-38.5,-38.1,-37.6,-37.3,-36.9,-36.2,-35.7,-35.3,-35.3,-35.2,-35.0,-35.1,-35.5,-35.6,-35.6,-36.6,-37.4,-38.9,-40.7,-43.1,-45.8,-48.7,-51.8,-54.7,-57.2,-59.5,-61.9],[-53.5,-52.0,-50.5,-48.9,-47.4,-46.0,-44.6,-43.3,-42.1,-41.0,-40.1,-38.7,-37.3,-36.4,-35.7,-35.0,-34.5,-33.8,-33.5,-32.6,-32.5,-32.3,-31.8,-30.5,-29.5,-29.4,-29.4,-29.1,-29.5,-31.3,-33.9,-36.8,-38.8,-41.3,-44.4,-47.2,-50.0,-52.7,-55.8,-58.6,-60.4],[-52.1,-50.5,-48.8,-46.9,-45.3,-43.9,-42.5,-41.3,-40.1,-38.8,-37.3,-35.9,-34.8,-33.9,-33.2,-31.7,-30.2,-28.4,-27.4,-27.2,-28.1,-27.3,-26.4,-24.2,-23.9,-23.9,-24.0,-23.7,-23.7,-24.4,-28.6,-33.0,-35.8,-38.8,-42.4,-45.3,-47.9,-50.1,-53.2,-56.6,-59.1],[-50.5,-48.8,-46.9,-45.2,-43.8,-42.3,-40.8,-39.4,-38.0,-36.7,-35.1,-33.1,-32.0,-30.3,-28.6,-26.4,-24.9,-23.6,-23.1,-23.1,-23.8,-23.3,-22.5,-21.8,-21.5,-21.5,-21.6,-21.5,-22.1,-22.8,-23.7,-28.4,-32.6,-36.7,-40.5,-43.4,-46.0,-48.8,-51.6,-54.5,-57.5],[-49.0,-47.2,-45.2,-43.8,-42.3,-40.3,-38.7,-37.3,-35.8,-34.0,-31.5,-28.8,-27.2,-25.6,-24.4,-23.0,-21.7,-21.2,-21.1,-20.9,-21.0,-20.8,-20.0,-19.7,-19.3,-19.3,-19.4,-19.8,-20.9,-21.7,-22.8,-24.0,-30.4,-35.5,-39.1,-41.9,-44.0,-46.9,-50.1,-52.5,-55.3],[-47.5,-46.0,-44.1,-42.3,-40.2,-38.2,-36.6,-35.7,-32.9,-30.3,-27.4,-25.4,-24.4,-23.2,-21.9,-20.8,-19.6,-19.1,-19.0,-18.5,-18.1,-18.0,-17.3,-17.3,-17.1,-17.1,-17.5,-18.2,-19.0,-20.2,-21.6,-23.3,-25.5,-31.4,-36.4,-40.4,-42.6,-44.9,-47.5,-50.8,-53.7],[-46.1,-44.3,-42.5,-40.5,-38.1,-36.0,-34.6,-32.1,-29.3,-27.0,-25.1,-23.7,-22.3,-21.0,-19.8,-18.7,-17.5,-16.8,-16.3,-16.2,-15.6,-15.3,-15.2,-15.1,-14.8,-14.7,-15.4,-16.2,-17.3,-18.7,-20.3,-22.2,-24.0,-25.6,-32.7,-38.4,-41.6,-43.1,-45.9,-49.1,-52.2],[-45.1,-43.0,-40.8,-38.9,-36.5,-34.5,-32.3,-29.9,-27.4,-25.3,-23.2,-21.7,-20.3,-19.3,-17.7,-16.2,-15.3,-14.6,-13.9,-13.5,-13.4,-12.8,-12.5,-12.5,-12.5,-12.6,-13.3,-14.0,-15.6,-17.4,-19.4,-21.5,-23.1,-25.1,-29.7,-36.3,-40.1,-42.2,-44.3,-47.4,-51.1],[-44.2,-41.9,-39.6,-36.8,-34.8,-32.9,-30.6,-28.3,-25.6,-23.5,-21.3,-19.7,-18.2,-16.9,-14.8,-13.7,-12.9,-12.4,-11.6,-11.4,-11.3,-10.7,-10.6,-10.3,-10.4,-10.5,-11.6,-12.8,-13.6,-16.2,-18.4,-20.7,-22.1,-23.8,-26.7,-33.7,-38.1,-40.8,-43.1,-46.3,-50.1],[-42.9,-40.5,-38.2,-35.4,-33.2,-31.4,-29.0,-26.8,-24.2,-22.0,-19.8,-17.8,-15.8,-14.1,-12.1,-10.8,-10.1,-9.4,-9.2,-9.2,-9.3,-9.1,-9.1,-8.8,-8.7,-8.8,-10.5,-12.0,-12.9,-14.8,-16.9,-19.2,-21.2,-23.3,-25.3,-29.2,-36.7,-39.8,-42.6,-45.6,-48.9],[-42.1,-39.5,-36.7,-34.0,-31.5,-29.3,-27.3,-25.2,-22.8,-20.5,-18.0,-15.7,-13.6,-11.5,-9.5,-7.9,-7.2,-7.1,-7.4,-7.8,-8.3,-8.4,-8.4,-8.4,-8.0,-8.1,-9.5,-11.1,-11.9,-13.4,-16.2,-18.3,-20.5,-22.6,-24.2,-27.2,-33.6,-38.9,-41.9,-44.8,-47.6],[-41.0,-37.7,-34.7,-32.5,-29.8,-27.3,-25.2,-23.3,-21.1,-18.3,-15.7,-13.7,-11.8,-9.7,-8.2,-6.4,-5.7,-5.6,-6.3,-7.0,-7.6,-7.7,-7.7,-7.7,-7.5,-7.5,-8.3,-9.4,-10.3,-12.4,-14.8,-17.6,-19.7,-21.9,-23.6,-25.2,-30.8,-37.3,-40.8,-44.1,-46.8],[-39.6,-36.2,-33.0,-30.5,-28.2,-25.8,-23.7,-21.4,-18.7,-15.8,-13.6,-11.6,-10.1,-8.3,-6.9,-6.0,-5.3,-5.0,-5.5,-6.2,-6.9,-7.4,-7.4,-7.2,-7.0,-7.5,-7.5,-8.0,-9.5,-11.6,-13.9,-16.8,-18.5,-21.0,-22.9,-24.5,-28.3,-35.9,-40.5,-43.4,-46.2],[-38.2,-34.9,-31.6,-29.1,-26.8,-24.1,-21.9,-19.0,-15.8,-13.6,-11.4,-9.2,-8.3,-7.4,-6.2,-5.3,-4.6,-4.9,-5.5,-5.5,-6.2,-6.7,-6.7,-6.7,-6.5,-7.0,-7.5,-8.0,-9.1,-11.1,-13.2,-16.0,-18.2,-20.3,-22.6,-24.3,-27.3,-34.9,-39.7,-42.5,-45.2],[-37.0,-33.5,-30.7,-27.8,-25.4,-22.7,-19.8,-17.0,-14.0,-11.3,-8.6,-6.1,-6.1,-6.0,-5.3,-4.6,-4.5,-4.5,-5.1,-5.5,-5.5,-6.0,-5.9,-6.0,-6.4,-7.0,-7.5,-8.0,-8.7,-10.6,-13.3,-15.4,-17.6,-19.7,-21.8,-24.0,-26.8,-32.4,-38.7,-41.4,-43.8],[-36.2,-32.6,-29.7,-26.8,-24.1,-21.7,-19.0,-15.5,-11.2,-8.1,-5.5,-4.8,-4.8,-4.5,-4.6,-4.5,-4.1,-3.6,-4.3,-4.6,-4.6,-4.8,-4.8,-5.0,-5.7,-6.4,-7.1,-8.0,-9.3,-10.3,-12.6,-14.9,-17.0,-19.2,-21.3,-23.3,-25.5,-30.5,-37.2,-40.7,-43.3],[-34.9,-31.5,-28.5,-25.5,-23.2,-20.7,-17.2,-11.8,-6.3,-4.1,-4.6,-4.5,-4.5,-3.5,-3.6,-4.1,-3.4,-2.8,-2.8,-3.2,-3.3,-3.8,-4.5,-4.4,-4.6,-5.6,-6.4,-7.6,-8.8,-9.9,-12.1,-14.7,-17.1,-19.2,-21.3,-23.3,-25.0,-29.4,-34.8,-39.8,-43.1],[-33.7,-30.6,-27.8,-24.8,-22.3,-19.2,-14.0,-7.4,-2.6,-2.0,-3.3,-3.9,-4.4,-4.4,-3.9,-3.5,-2.8,-2.2,-1.9,-1.9,-2.4,-3.1,-3.8,-3.8,-3.4,-4.4,-5.6,-6.4,-8.2,-9.9,-11.9,-14.7,-16.9,-18.7,-21.2,-23.4,-25.5,-27.4,-32.2,-38.1,-42.3],[-33.1,-29.8,-27.0,-24.8,-21.7,-18.2,-12.0,-3.9,-1.8,-1.1,-0.8,-2.2,-3.8,-4.5,-4.3,-3.6,-3.2,-2.2,-1.6,-1.5,-1.9,-2.6,-3.4,-3.4,-2.7,-3.5,-4.7,-6.1,-8.1,-10.2,-12.3,-14.5,-16.8,-18.9,-21.0,-23.2,-25.6,-27.8,-30.4,-37.4,-41.4],[-32.7,-29.4,-26.6,-23.9,-20.8,-17.4,-10.5,-3.3,-1.1,-0.5,-0.5,-0.7,-2.7,-3.7,-3.8,-3.5,-3.5,-3.0,-2.0,-2.0,-2.5,-3.2,-3.5,-3.5,-3.5,-4.1,-4.7,-6.0,-8.1,-10.1,-12.0,-13.7,-16.5,-19.2,-20.9,-22.7,-26.1,-29.2,-32.6,-37.4,-40.9],[-31.3,-28.7,-25.7,-22.8,-20.0,-15.7,-7.4,-2.7,-1.3,-0.6,-0.5,-0.4,0.1,-1.5,-2.2,-3.5,-3.5,-3.5,-3.0,-2.5,-2.5,-3.0,-3.5,-3.5,-3.8,-4.2,-4.4,-5.6,-8.0,-10.1,-12.1,-13.7,-16.7,-19.4,-21.5,-23.2,-26.2,-30.3,-33.5,-37.4,-40.3],[-29.8,-27.5,-25.0,-21.8,-18.2,-9.4,-4.4,-2.5,-1.5,-0.8,-0.5,-0.5,-0.2,0.4,-0.4,-1.9,-3.4,-2.6,-1.8,-1.6,-1.7,-1.8,-2.1,-2.5,-3.0,-3.2,-3.6,-4.5,-7.7,-10.1,-12.1,-14.1,-17.3,-20.0,-21.9,-23.4,-26.7,-29.9,-33.4,-36.9,-39.6],[-28.5,-26.4,-24.0,-20.5,-13.7,-6.3,-3.3,-2.5,-1.6,-1.0,-0.5,-0.5,-0.2,0.4,0.4,0.2,-1.0,-0.7,0.2,-0.1,-0.4,-0.5,-0.5,-1.0,-1.7,-2.4,-3.2,-4.4,-7.1,-10.0,-12.2,-14.5,-17.4,-20.1,-21.9,-24.1,-26.9,-29.7,-33.2,-36.4,-39.2],[-27.8,-25.6,-23.3,-18.9,-11.2,-5.1,-3.0,-2.3,-1.5,-1.5,-1.0,-0.5,-0.5,0.2,0.5,0.5,0.5,0.3,0.5,0.4,0.1,-0.2,-0.5,-0.6,-1.3,-2.1,-3.3,-4.1,-6.8,-9.7,-12.0,-14.3,-16.8,-20.2,-22.5,-24.4,-26.8,-29.1,-32.5,-36.1,-39.0],[-27.4,-24.9,-22.0,-17.7,-9.7,-4.5,-3.5,-2.7,-2.1,-1.5,-1.1,-0.5,-0.5,-0.5,0.2,0.5,0.5,0.5,0.4,-0.3,-0.5,-0.5,-0.5,-0.6,-1.3,-2.2,-3.2,-3.5,-6.0,-8.4,-11.6,-14.2,-16.5,-19.5,-22.6,-24.4,-26.8,-29.0,-31.3,-35.0,-38.3],[-27.1,-24.2,-21.1,-16.2,-7.8,-4.5,-3.4,-2.7,-2.5,-1.8,-1.4,-0.7,-0.5,-0.5,-0.3,0.3,0.5,0.4,-0.3,-0.5,-0.5,-0.5,-0.5,-0.7,-1.3,-2.0,-3.0,-3.5,-4.2,-6.4,-9.9,-13.6,-16.5,-19.1,-21.8,-24.1,-26.2,-28.0,-29.8,-33.4,-36.9],[-25.9,-23.0,-20.1,-14.7,-7.4,-4.5,-3.5,-3.2,-2.5,-1.8,-1.5,-0.9,-0.5,-0.5,-0.4,0.0,0.1,-0.3,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-1.0,-2.0,-2.8,-3.4,-3.8,-5.0,-9.1,-13.3,-16.0,-18.1,-20.7,-23.7,-25.7,-27.2,-28.8,-30.7,-34.9]]}""")
DEM_H = np.array(DEM["h"], float)


def dem(x, z):
    """The real ground (m relative to y = 0) at model points (arrays), bilinear on the MDT05 grid."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    fi = (x - DEM["x0"]) / DEM["step"]
    fj = (z - DEM["z0"]) / DEM["step"]
    ni, nj = DEM_H.shape[1], DEM_H.shape[0]
    i0 = np.clip(np.floor(fi).astype(int), 0, ni - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, nj - 2)
    u, v = np.clip(fi - i0, 0, 1), np.clip(fj - j0, 0, 1)
    return (DEM_H[j0, i0] * (1 - u) * (1 - v) + DEM_H[j0, i0 + 1] * u * (1 - v) + DEM_H[j0 + 1, i0] * (1 - u) * v
            + DEM_H[j0 + 1, i0 + 1] * u * v)


# ── Helpers ──────────────────────────────────────────────────────────────────
def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    if len(P) > 1 and math.dist(P[0], P[-1]) < 1e-6:
        P = P[:-1]
    return P if ring_area(P) > 0 else P[::-1]


def inside(x, z, P):
    ins = False
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def inside_v(X, Z, P):
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    ins = np.zeros(X.shape, bool)
    n = len(P)
    for i in range(n):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        cond = (zi > Z) != (zj > Z)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = (xj - xi) * (Z - zi) / (zj - zi) + xi
        ins ^= cond & (X < xc)
    return ins


def circ(cx, cz, r, n=24):
    return [(cx + r * math.cos(2 * math.pi * k / n), cz + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def flip_up(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, c - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    return m


def sphere(r, c, seg=10, rings=5):
    prof = [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    return lathe(prof, c, seg)


def dome(r, h, c, seg=14, rings=4):
    prof = [(r * math.cos(math.pi / 2 * k / rings), h * math.sin(math.pi / 2 * k / rings)) for k in range(rings + 1)]
    return lathe(prof, c, seg)


class Face:
    """Pieces on a wall: local (u along the wall, y up, w outwards)."""

    def __init__(self, a, t, n):
        self.a, self.t, self.n = np.asarray(a, float), np.asarray(t, float), np.asarray(n, float)

    def P(self, u, y, w):
        p = self.a + self.t * u + self.n * w
        return (p[0], y, p[1])

    def poly(self, pts, c, w=0.05):
        V = [self.P(u, y, w) for u, y in pts]
        F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
        m = Mesh(V, F, c)
        a, b, cc = np.array(V[0]), np.array(V[1]), np.array(V[2])
        nn = np.cross(b - a, cc - a)
        if np.dot([nn[0], nn[2]], self.n) < 0:
            m.f = m.f[:, ::-1]
        return m

    def slab(self, u0, u1, y0, y1, w0, w1, c):
        P = [self.P(u, y, w) for w in (w0, w1) for y in (y0, y1) for u in (u0, u1)]
        quads = [(4, 5, 7, 6), (1, 0, 2, 3), (0, 4, 6, 2), (5, 1, 3, 7), (6, 7, 3, 2), (0, 1, 5, 4)]
        V, F = [], []
        for q in quads:
            o = len(V); V += [P[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        m = Mesh(V, F, c)
        ctr = np.mean(np.array(P), 0)
        for k in range(0, len(F), 2):
            a, b, cc = (np.array(V[i]) for i in F[k])
            if np.dot(np.cross(b - a, cc - a), (a + b + cc) / 3 - ctr) < 0:
                m.f[k] = m.f[k][::-1]; m.f[k + 1] = m.f[k + 1][::-1]
        return m


def seg_face(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / L
    return Face(a, t, np.array([t[1], -t[0]])), L


def arch_pts(u, y0, ys, half, seg=6):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)[1:-1]]
    return pts


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


# ── Plan (model metres; OSM way 105318164 and the PNOA orthophoto) ───────────
# the outline of the castle: the barrera of the front, the diagonal barrera of the south-west, the walls on the cliff
OUT = ccw([(36.5, 27.6), (-19.0, 27.7), (-51.5, -0.5), (-42.0, -11.4), (-24.5, -21.0), (-12.5, -25.0),
           (29.0, -18.5), (30.5, -2.5), (41.0, -2.5), (40.5, 23.0)])
# the moat (OSM way 819375747): its outer edge, from the west end to the corner tower on the east
MOAT_EDGE = [(-56.73, 7.38), (-45.6, 16.94), (-35.86, 25.44), (-32.42, 27.93), (-23.11, 35.57), (-15.36, 38.25),
             (-14.28, 38.24), (-6.3, 37.5), (-1.1, 37.0), (4.51, 36.47), (8.19, 35.97), (10.82, 36.5), (14.05, 36.55),
             (16.62, 37.14), (34.48, 35.7), (35.5, 31.0)]
MOAT = ccw(MOAT_EDGE + [(36.5, 27.6), (-19.0, 27.7), (-51.5, -0.5)])
KEEP = (-23.0, -12.5, 13.3, 23.3)                     # x0, x1, z0, z1
GREAT_WALL = (-12.5, 29.6, 11.7, 14.2)
FRONT_YARD = rect(-12.5, 29.6, 14.2, 25.1)
WEST_RANGE = (-22.25, -16.5, -13.5, 13.3)
NW_TOWER = (-24.3, -17.6, -21.6, -14.6)
Y_YARD = -1.5                                         # the front courtyard
Y_MOAT = -6.0
BAR_TOP = 6.0                                         # the barrera of the front
GATE_X = -5.3


def floor_at(x, z):
    """The ground inside the castle: the real ground (MDT05, a little smoothed), the front courtyard level."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    h = sum(dem(x + dx, z + dz) for dx in (-3, 0, 3) for dz in (-3, 0, 3)) / 9.0
    h = np.minimum(h, -1.0)
    yard = (x > -12.6) & (x < 29.7) & (z > 14.0) & (z < 27.8)
    return np.where(yard, Y_YARD, h)


def fl(x, z):
    return float(floor_at(np.array([x]), np.array([z]))[0])


# ── Walls ────────────────────────────────────────────────────────────────────
def wall_run(a, b, th, top, found, c=STONE, coping=True, piece=6.0, merlons=False, inner_side=+1):
    """A wall from a to b, th thick on its inner side (the left of a→b for the ccw outline). top: ('abs', y) or
    ('rel', h above the floor inside). Long runs are split so a 'rel' top steps down with the ground."""
    f, L = seg_face(a, b)
    k = max(1, int(math.ceil(L / piece)))
    out = []
    for j in range(k):
        u0, u1 = L * j / k, L * (j + 1) / k
        um = (u0 + u1) / 2
        if top[0] == "abs":
            y1 = top[1]
        else:
            p = f.a + f.t * um - f.n * (th + 1.5)
            y1 = fl(p[0], p[1]) + top[1]
        e0 = -0.02 if j else 0.0
        out.append(f.slab(u0 + e0, u1, found, y1, -th, 0.0, c))
        if coping:
            out.append(f.slab(u0 + e0, u1, y1, y1 + 0.3, -th - 0.05, 0.12, STONE_L))
        if merlons:
            n = max(1, int((u1 - u0) / 2.4))
            for i in range(n):
                um2 = u0 + (i + 0.5) * (u1 - u0) / n
                out.append(f.slab(um2 - 0.6, um2 + 0.6, y1 + 0.3, y1 + 1.4, -0.6, 0.0, STONE_L))
    return out


def edges(P):
    for i in range(len(P)):
        yield P[i], P[(i + 1) % len(P)]


def round_tower(cx, cz, r, y0, y1, c=STONE, domed=True, seg=18, embrasure=None):
    out = [cyl(r, r, y1 - y0, c, seg, caps=False).T(cx, y0, cz),
           cyl(r + 0.12, r + 0.12, 0.35, STONE_L, seg, caps=False).T(cx, y1 - 0.35, cz)]
    if domed:
        out.append(dome(r + 0.12, min(1.1, r * 0.45), STONE_L, seg, 4).T(cx, y1, cz))
    else:
        out.append(cap(circ(cx, cz, r + 0.12, seg), y1, STONE_L))
    if embrasure is not None:
        for th, y in embrasure:
            nn = np.array([math.cos(th), math.sin(th)])
            f = Face(np.array([cx, cz]) + nn * r, np.array([-nn[1], nn[0]]), nn)
            out.append(f.poly([(-0.35, y), (0.35, y), (0.35, y + 0.9), (-0.35, y + 0.9)], DARK, 0.06))
    return out


def outer_walls():
    """The barrera (front and south-west) and the walls on the edge of the cliff (the outline OUT)."""
    out = []
    P = OUT
    for a, b in edges(P):
        key = (round(a[0], 1), round(a[1], 1))
        if key == (36.5, 27.6):                                # the barrera of the front (east → west)
            out += wall_run(a, b, 2.5, ("abs", BAR_TOP), Y_MOAT - 1.5, piece=60)
        elif key == (-19.0, 27.7):                             # the diagonal barrera of the south-west
            out += wall_run(a, b, 2.2, ("abs", 5.0), Y_MOAT - 3.5, piece=60)
        elif key in ((-51.5, -0.5), (-42.0, -11.4)):           # the outer walls of the west bailey
            out += wall_run(a, b, 1.6, ("rel", 2.4), -26.0)
        elif key in ((-24.5, -21.0), (-12.5, -25.0), (29.0, -18.5)):   # the inner enclosure on the cliff
            out += wall_run(a, b, 2.0, ("rel", 3.0), -28.0)
        else:                                                  # the outer east wall
            out += wall_run(a, b, 1.6, ("rel", 2.4), -24.0)
    # the gun ports of the barrera and of the diagonal wall (arched niches)
    fr, L = seg_face((36.5, 27.6), (-19.0, 27.7))
    for x in (26.0, 21.0, 8.5, -12.5):
        u = 36.5 - x
        out.append(fr.poly(arch_pts(u, 1.0, 1.9, 0.75, 5), STONE_L, 0.04))
        out.append(fr.poly(arch_pts(u, 1.25, 1.85, 0.42, 5), DARK, 0.07))
        out.append(fr.poly(arch_pts(u, -3.0, -2.4, 0.4, 4), DARK, 0.06))
    sw, L2 = seg_face((-19.0, 27.7), (-51.5, -0.5))
    for u in (6.0, 21.0, 32.0):
        out.append(sw.poly(arch_pts(u, 0.3, 1.1, 0.6, 5), STONE_L, 0.04))
        out.append(sw.poly(arch_pts(u, 0.5, 1.05, 0.35, 5), DARK, 0.07))
    # cubos of the front (OSM ways 819375750/52/53/54, round towers)
    out += round_tower(-17.2, 29.55, 2.45, Y_MOAT - 1.5, 7.8, embrasure=[(1.2, 1.2), (2.2, 1.2)])
    out += round_tower(-8.3, 28.75, 1.75, Y_MOAT - 1.0, 8.4)
    out += round_tower(-2.4, 28.55, 1.75, Y_MOAT - 1.0, 8.4)
    out += round_tower(15.2, 28.4, 2.25, Y_MOAT - 1.0, 7.4, embrasure=[(1.57, 1.2)])
    out += round_tower(33.8, 28.45, 3.3, Y_MOAT - 2.0, 8.6, seg=22, embrasure=[(0.9, 1.4), (2.0, 1.4)])
    # cubo of the diagonal wall (OSM way 819375749) and the towers at the west corner and in the west wall
    out += round_tower(-31.3, 17.5, 1.9, Y_MOAT - 3.0, 6.6, embrasure=[(2.4, 1.0)])
    out += round_tower(-53.0, -0.5, 2.6, -26.0, fl(-49.0, -1.0) + 4.4, embrasure=[(3.0, fl(-49, -1) + 1.5)])
    out += round_tower(-42.0, -11.6, 2.1, -26.0, fl(-40.0, -9.0) + 4.0)
    # the gate: the raised block between the cubos, the arch and its frame, the panel of the arms
    g, _ = seg_face((-2.4, 27.65), (-8.3, 27.7))
    gu = 2.95
    out.append(g.slab(0.9, 5.0, BAR_TOP - 0.5, 8.0, -2.5, 0.0, STONE))
    out.append(g.slab(0.85, 5.05, 8.0, 8.3, -2.6, 0.12, STONE_L))
    out.append(g.poly(arch_pts(gu, -0.05, 2.9, 1.55, 8), STONE_L, 0.04))
    out.append(g.poly(arch_pts(gu, 0.0, 2.7, 1.15, 8), DOOR, 0.08))
    out.append(g.slab(gu - 0.7, gu + 0.7, 4.6, 6.2, -0.05, 0.18, STONE_L))
    return out


def inner_walls():
    out = []
    # the west wall of the inner enclosure, the east wall, the garden wall (spur) and the east tower
    out += wall_run((-23.75, 13.3), (-23.75, -20.6), 1.5, ("rel", 4.5), -12.0, inner_side=-1)
    out += wall_run((29.6, 11.7), (30.4, -2.5), 1.6, ("rel", 4.0), -12.0)
    out += wall_run((-12.5, -24.5), (-12.5, -11.0), 2.0, ("rel", 2.6), -14.0)
    out.append(extrude(rect(29.8, 33.0, -3.0, 1.8), -16.0, fl(31.0, -0.5) + 6.5, STONE, top_c=STONE_L))
    # the walk between the barrera and the yard: the east wall of the front courtyard
    out += wall_run((29.6, 25.1), (29.6, 14.2), 1.6, ("abs", 4.0), -8.0)
    return out


def keep():
    x0, x1, z0, z1 = KEEP
    P = rect(x0, x1, z0, z1)
    TOP = 19.6
    out = [extrude(P, -6.0, TOP, KEEP_C, top_c=TILE_D)]
    # a slight string course, the parapet and the merlons
    O = offset(P, 0.25)
    out.append(merge([walls(O, TOP - 0.35, TOP + 0.9, STONE_L), cap(O, TOP - 0.35, STONE_L, holes=[P], up=False)]))
    I = offset(P, -0.5)
    out.append(merge([walls(I, TOP - 0.3, TOP + 0.9, STONE_L, hole=True), cap(O, TOP + 0.9, STONE_L, holes=[I])]))
    for a, b in edges(ccw(O)):
        f, L = seg_face(a, b)
        n = max(2, int(L / 2.3))
        for j in range(n):
            u = (j + 0.5) * L / n
            out.append(f.slab(u - 0.55, u + 0.55, TOP + 0.9, TOP + 1.9, -0.75, 0.0, STONE_L))
    # the low tiled roof inside the parapet (seen on the orthophoto)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    hx, hz = (x1 - x0) / 2 - 0.5, (z1 - z0) / 2 - 0.5
    V = [(cx - hx, TOP - 0.3, cz - hz), (cx + hx, TOP - 0.3, cz - hz), (cx + hx, TOP - 0.3, cz + hz),
         (cx - hx, TOP - 0.3, cz + hz), (cx, TOP + 1.6, cz)]
    out.append(flip_up(Mesh(V, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], TILE)))
    # windows: the front (+z) with the barred window high up and the balcony window, the sides and the back
    fr = Face((x0, z1), (1, 0), (0, 1))
    W = x1 - x0
    for u, y, w, h in ((W * 0.55, 13.4, 1.0, 1.4), (W * 0.55, 7.6, 1.1, 1.8)):
        out.append(fr.slab(u - w / 2 - 0.25, u + w / 2 + 0.25, y - 0.25, y + h + 0.25, -0.05, 0.08, STONE_L))
        out.append(fr.poly([(u - w / 2, y), (u + w / 2, y), (u + w / 2, y + h), (u - w / 2, y + h)], DARK, 0.1))
    for f, L in ((Face((x1, z1), (0, -1), (1, 0)), z1 - z0), (Face((x0, z0), (0, 1), (-1, 0)), z1 - z0),
                 (Face((x1, z0), (-1, 0), (0, -1)), W)):
        for u, y in ((L * 0.5, 15.0), (L * 0.35, 9.0)):
            out.append(f.poly([(u - 0.5, y), (u + 0.5, y), (u + 0.5, y + 1.4), (u - 0.5, y + 1.4)], DARK, 0.05))
    return out


def great_wall():
    """The great wall joined to the keep (early 16th century): corbelled band, small merlons, the turret."""
    x0, x1, z0, z1 = GREAT_WALL
    TOP = 11.4
    out = [extrude(rect(x0, x1, z0, z1), -10.0, TOP, STONE, top_c=STONE_L)]
    for zf, nz in ((z1, 1), (z0, -1)):
        f = Face((x0, zf), (1, 0), (0, nz))
        L = x1 - x0
        out.append(f.slab(0.0, L, TOP - 0.9, TOP, 0.0, 0.45, STONE_L))          # the corbelled band
        n = int(L / 1.0)
        for j in range(n):
            u = (j + 0.5) * L / n
            out.append(f.slab(u - 0.16, u + 0.16, TOP - 1.5, TOP - 0.9, 0.0, 0.38, STONE_L))
        out.append(f.slab(0.0, L, TOP, TOP + 0.6, -0.1, 0.45, STONE))           # the parapet
        n = int(L / 1.25)
        for j in range(n):
            u = (j + 0.5) * L / n
            out.append(f.slab(u - 0.32, u + 0.32, TOP + 0.6, TOP + 1.25, -0.1, 0.45, STONE_L))
        if nz > 0:
            for u in (9.0, 22.0, 34.0):
                out.append(f.poly([(u - 0.45, 6.0), (u + 0.45, 6.0), (u + 0.45, 7.3), (u - 0.45, 7.3)], DARK, 0.05))
            out.append(f.poly(arch_pts(5.0, Y_YARD, Y_YARD + 1.9, 0.75, 6), DOOR, 0.05))
    # the ruined turret (garita) at the east end
    out.append(extrude(rect(x1 - 3.4, x1, z0 - 0.3, z1 + 0.3), TOP, TOP + 2.8, STONE, top_c=STONE_L))
    out.append(Face((x1 - 3.4, z1 + 0.3), (1, 0), (0, 1)).poly([(1.2, TOP + 0.9), (2.2, TOP + 0.9), (2.2, TOP + 2.2),
                                                                 (1.2, TOP + 2.2)], DARK, 0.05))
    return out


def tower_block(x0, x1, z0, z1, y0, top, c=STONE, wins=()):
    P = rect(x0, x1, z0, z1)
    out = [extrude(P, y0, top, c, top_c=STONE_L)]
    for a, b in edges(ccw(offset(P, 0.15))):
        f, L = seg_face(a, b)
        out.append(f.slab(0.0, L, top, top + 0.7, -0.6, 0.0, STONE_L))
        n = max(2, int(L / 2.2))
        for j in range(n):
            u = (j + 0.5) * L / n
            out.append(f.slab(u - 0.5, u + 0.5, top + 0.7, top + 1.6, -0.6, 0.0, STONE_L))
    for a, b in edges(ccw(P)):
        f, L = seg_face(a, b)
        for y in wins:
            out.append(f.poly([(L / 2 - 0.5, y), (L / 2 + 0.5, y), (L / 2 + 0.5, y + 1.4), (L / 2 - 0.5, y + 1.4)],
                              DARK, 0.05))
    return out


def gable_roof(x0, x1, z0, z1, eave, pitch, c=TILE, over=0.4):
    """A tiled gable roof with its ridge along the longer side."""
    along_z = (z1 - z0) >= (x1 - x0)
    x0, x1, z0, z1 = x0 - over, x1 + over, z0 - over, z1 + over
    if along_z:
        hw = (x1 - x0) / 2
        rh = hw * math.tan(math.radians(pitch))
        xm = (x0 + x1) / 2
        V = [(x0, eave, z0), (x0, eave, z1), (xm, eave + rh, z1), (xm, eave + rh, z0),
             (x1, eave, z0), (x1, eave, z1)]
        F = [(0, 1, 2), (0, 2, 3), (4, 3, 2), (4, 2, 5)]
        G = [(x0 + over, eave, z0 + over), (x1 - over, eave, z0 + over), (xm, eave + rh - over * 0.5, z0 + over),
             (x0 + over, eave, z1 - over), (x1 - over, eave, z1 - over), (xm, eave + rh - over * 0.5, z1 - over)]
    else:
        hw = (z1 - z0) / 2
        rh = hw * math.tan(math.radians(pitch))
        zm = (z0 + z1) / 2
        V = [(x0, eave, z0), (x1, eave, z0), (x1, eave + rh, zm), (x0, eave + rh, zm),
             (x0, eave, z1), (x1, eave, z1)]
        F = [(0, 1, 2), (0, 2, 3), (4, 3, 2), (4, 2, 5)]
        G = [(x0 + over, eave, z0 + over), (x0 + over, eave, z1 - over), (x0 + over, eave + rh - over * 0.5, zm),
             (x1 - over, eave, z0 + over), (x1 - over, eave, z1 - over), (x1 - over, eave + rh - over * 0.5, zm)]
    out = [flip_up(Mesh(V, F, c))]
    out.append(Mesh(G, [(0, 1, 2), (0, 2, 1), (3, 4, 5), (3, 5, 4)], STONE))
    return out


def hip_roof(x0, x1, z0, z1, eave, pitch, c=TILE, over=0.4):
    x0, x1, z0, z1 = x0 - over, x1 + over, z0 - over, z1 + over
    w, d = x1 - x0, z1 - z0
    hw = min(w, d) / 2
    rh = hw * math.tan(math.radians(pitch))
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    if w >= d:
        r1, r2 = (x0 + hw, cz), (x1 - hw, cz)
    else:
        r1, r2 = (cx, z0 + hw), (cx, z1 - hw)
    V = [(x0, eave, z0), (x1, eave, z0), (x1, eave, z1), (x0, eave, z1), (r1[0], eave + rh, r1[1]),
         (r2[0], eave + rh, r2[1])]
    if w >= d:
        F = [(0, 1, 5), (0, 5, 4), (2, 3, 4), (2, 4, 5), (3, 0, 4), (1, 2, 5)]
    else:
        F = [(1, 2, 5), (1, 5, 4), (3, 0, 4), (3, 4, 5), (0, 1, 4), (2, 3, 5)]
    return [flip_up(Mesh(V, F, c))]


def buildings():
    out = []
    # the west range (Zuloaga's house) against the west wall of the inner enclosure
    x0, x1, z0, z1 = WEST_RANGE
    eave = 3.6
    out.append(extrude(rect(x0, x1, z0, z1), -12.0, eave, STONE, top_c=TILE_D))
    out += gable_roof(x0, x1, z0, z1, eave, 32)
    f = Face((x1, z1), (0, -1), (1, 0))
    L = z1 - z0
    for k in range(5):
        u = 2.5 + k * (L - 5.0) / 4
        y0 = fl(x1 + 1.5, z1 - u)
        out.append(f.poly([(u - 0.5, y0 + 1.0), (u + 0.5, y0 + 1.0), (u + 0.5, y0 + 2.6), (u - 0.5, y0 + 2.6)], DARK, 0.05))
        out.append(f.poly([(u - 0.5, eave - 2.6), (u + 0.5, eave - 2.6), (u + 0.5, eave - 1.2), (u - 0.5, eave - 1.2)],
                          DARK, 0.05))
    # the second, lower crenellated tower at the north-west corner
    out += tower_block(*NW_TOWER, -24.0, 10.8, wins=(4.0, 7.5))
    # the annexes in the west bailey: the tiled house and the light-roofed shed
    yb = fl(-36.0, -10.6)
    out.append(extrude(rect(-39.6, -32.6, -12.9, -8.3), yb - 6.0, yb + 3.6, STONE, top_c=TILE_D))
    out += hip_roof(-39.6, -32.6, -12.9, -8.3, yb + 3.6, 28)
    yb2 = fl(-29.0, -7.3)
    out.append(extrude(rect(-32.6, -25.2, -11.7, -3.0), yb2 - 6.0, yb2 + 3.0, STONE_L, top_c=WHITE))
    return out


def bridge_and_moat():
    out = []
    # the stone causeway where the drawbridge was, its parapets with stone balls
    bx0, bx1 = GATE_X - 1.55, GATE_X + 1.55
    out.append(box(bx1 - bx0, -Y_MOAT + 0.5 + 0.0, 10.4, STONE).T((bx0 + bx1) / 2, Y_MOAT - 0.5, 32.7))
    out.append(cap(rect(bx0 + 0.3, bx1 - 0.3, 27.6, 37.9), 0.02, PAVING))
    for x in (bx0 + 0.2, bx1 - 0.2):
        out.append(box(0.4, 0.75, 10.0, STONE_L).T(x, 0.0, 32.8))
        for z in (28.3, 37.4):
            out.append(box(0.65, 1.0, 0.65, STONE_L).T(x, 0.0, z))
            out.append(sphere(0.33, STONE_L, 10, 5).T(x, 1.33, z))
    # the counterscarp: the rock-cut outer side of the moat with a stone coping
    for a, b in zip(MOAT_EDGE[:-1], MOAT_EDGE[1:]):
        f, L = seg_face(b, a)                  # outwards = away from the castle
        if f.n[1] < 0 and abs(f.n[1]) > abs(f.n[0]) * 0.3 and a[1] > 30:
            f, L = seg_face(a, b)
        ctr = np.array([0.0, 10.0])
        mid = (np.array(a) + np.array(b)) / 2
        if np.dot(f.n, mid - ctr) < 0:
            f, L = seg_face(a, b)
        out.append(f.slab(-0.1, L + 0.1, Y_MOAT - 0.6, -0.05, -0.2, 2.4, ROCK))
        out.append(f.slab(-0.1, L + 0.1, -0.05, 0.12, -0.3, 0.6, STONE_L))
    return out


def yard_things():
    out = []
    # the stepped base of the cross in the front courtyard
    cx, cz = 20.4, 17.9
    for k, s in enumerate((4.4, 3.4, 2.4)):
        out.append(box(s, 0.3, s, STONE_L).T(cx, Y_YARD + 0.3 * k, cz))
    out.append(box(0.6, 1.4, 0.6, STONE_L).T(cx, Y_YARD + 0.9, cz))
    # paving of the terrace by the keep
    out.append(cap(rect(-12.4, 0.5, 14.3, 25.0), Y_YARD + 0.04, PAVING))
    # the pool of the garden
    P = ccw([(26.36, -11.4), (27.27, -1.98), (23.52, -1.5), (22.51, -10.98)])
    y = fl(24.9, -6.5) + 0.15
    out.append(extrude(offset(P, 0.6), y - 1.2, y, STONE_L, holes=[P]))
    out.append(cap(P, y - 0.15, WATER))
    return out


# ── Trees (the garden, the courtyard, the moat; species unrecorded) ──────────
def blob(cx, cy, cz, r, flat, col, seed, seg=9, rings=5):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.32, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def limb(p0, p1, r0, r1, col, seg=6, n=2):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = []
    pts = [p0 + (p1 - p0) * t for t in np.linspace(0, 1, n + 1)]
    for k in range(n):
        r = r0 + (r1 - r0) * (k + 0.5) / n
        out.append(tube([pts[k], pts[k + 1]], r, col, seg))
    return out


def broadleaf(x, z, y, h, crown, seed):
    rr = np.random.default_rng(seed)
    BK = (0.36, 0.30, 0.24); FOL = (0.22, 0.33, 0.16)
    out = limb((x, y - 0.5, z), (x, y + h * 0.5, z), 0.3, 0.18, BK, 6)
    cy, rxz, ry = y + h * 0.62, crown / 2, h * 0.32
    for k in range(9):
        u = rr.normal(size=3); u /= np.linalg.norm(u)
        u[1] = abs(u[1]) * 0.8 - 0.2
        p = (x + u[0] * rxz * 0.6, cy + u[1] * ry * 0.7, z + u[2] * rxz * 0.6)
        out.append(blob(*p, crown * (0.30 + 0.06 * rr.random()), 0.8, FOL, seed + k))
    return out


def cypress(x, z, y, h, crown, seed):
    FOL = (0.17, 0.27, 0.15)
    out = [cyl(0.25, 0.2, 1.5, (0.35, 0.28, 0.22), 6).T(x, y - 0.5, z)]
    m = lathe([(0.0, 0.0), (crown * 0.42, h * 0.12), (crown * 0.5, h * 0.35), (crown * 0.38, h * 0.65),
               (crown * 0.16, h * 0.9), (0.0, h)], FOL, 10).T(x, y + 0.6, z)
    crumple(m, crown * 0.12, 1.2, seed)
    out.append(m)
    return out


TREES = [  # (x, z, kind, height, crown) — crowns on the orthophoto, heights guessed from the photographs
    (-5.8, -7.5, broadleaf, 11, 8), (-1.7, -3.3, broadleaf, 10, 7), (-10.0, -6.0, broadleaf, 9, 6),
    (13.3, -10.0, broadleaf, 10, 7), (17.5, -1.5, broadleaf, 10, 7), (12.5, 0.5, broadleaf, 8, 5),
    (-8.5, -16.5, cypress, 13, 3.2), (6.5, -14.5, cypress, 12, 3.0),
    (7.5, 21.5, cypress, 14, 4.2),                         # the tall conifer behind the barrera (photographs)
    (22.5, 34.0, broadleaf, 7, 6), (-14.6, 33.6, broadleaf, 6, 5),   # in the moat
]


def trees():
    out = []
    for x, z, fn, h, cr in TREES:
        y = Y_MOAT if inside(x, z, MOAT) else fl(x, z)
        out += fn(x, z, y, h, cr, int(abs(x * 31 + z * 7)) + 5)
    return out


# ── The rock of the spur, the floors, the moat and the esplanade ─────────────
def nearest_on(X, Z, P, closed=True):
    """Distance from the points to the polyline P and the nearest point on it."""
    P = np.asarray(P, float)
    A = P if closed else P[:-1]
    B = np.roll(P, -1, 0) if closed else P[1:]
    pts = np.stack([X.ravel(), Z.ravel()], 1)
    d = np.full(len(pts), np.inf)
    near = np.zeros_like(pts)
    for a, b in zip(A, B):
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        q = a + t[:, None] * ab
        dd = np.linalg.norm(pts - q, axis=1)
        m = dd < d
        d[m] = dd[m]; near[m] = q[m]
    return d.reshape(X.shape), near[:, 0].reshape(X.shape), near[:, 1].reshape(X.shape)


ESP = [(-70.0, 3.0)] + MOAT_EDGE[:-1] + [(44.0, 35.0), (44.0, 50.0), (-70.0, 50.0)]


def ground():
    step = 2.0
    xs = np.arange(-98.0, 76.1, step)
    zs = np.arange(-96.0, 50.1, step)
    X, Z = np.meshgrid(xs, zs)
    real = dem(X, Z)
    ins = inside_v(X, Z, OUT)
    moat = inside_v(X, Z, MOAT) & ~ins
    esp = inside_v(X, Z, ESP) & ~ins & ~moat
    d, nx_, nz_ = nearest_on(X, Z, OUT)
    T = floor_at(X, Z)
    # the cliffs: from a little below the foot of the walls down to the real slopes
    rim = floor_at(nx_, nz_) - 2.5
    nz = fbm(np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1), 0.11, 21, 3).reshape(X.shape) - 0.5
    # MDT05 rounds the crest off: a rock face of about 9 m under the walls, then the slope back to the real ground
    face = rim - 9.0 * np.clip(d / 2.5, 0, 1) ** 0.6 + nz * np.minimum(d, 4.0) * 1.2
    w = np.clip((d - 2.5) / 16.0, 0, 1)
    sk = np.minimum(face, real - 1.0) * (1 - w) + (real - 1.0) * w
    sk = np.where(d < 2.5, np.minimum(face, real - 1.0), sk)
    sk = np.maximum(sk, real - 2.6)          # never more than a few metres under the real ground
    T = np.where(ins, T, sk)
    # the moat: a level rock-cut floor, falling at its open west end
    dm, _, _ = nearest_on(X, Z, MOAT_EDGE, closed=False)
    mf = np.where(X < -42.0, Y_MOAT - (-42.0 - X) * 0.35, Y_MOAT)
    T = np.where(moat, mf, T)
    # the esplanade: the real ground, held up to the coping of the counterscarp next to the moat
    T = np.where(esp, np.maximum(real, -0.1 - 0.35 * dm) + nz * 0.15, T)
    keep_v = ins | moat | esp | (d < 34.0)
    keep_v &= (T > -48.0)
    pad = np.pad(keep_v, 1, constant_values=False)
    edge = keep_v & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    T = np.where(edge & ~ins & ~esp, np.maximum(real - 2.5, -50.0), T)
    T = np.where(edge & esp, real - 0.6, T)
    nxx = len(xs)
    V = np.stack([X.ravel(), T.ravel(), Z.ravel()], 1)
    F = []
    kv = keep_v.ravel()
    for j in range(len(zs) - 1):
        for i in range(nxx - 1):
            a, b, c, e = j * nxx + i, j * nxx + i + 1, (j + 1) * nxx + i, (j + 1) * nxx + i + 1
            if kv[[a, b, c, e]].all():
                F += [(a, c, b), (b, c, e)]
    m = flip_up(Mesh(V, F, ROCK))
    # colours: grass in the castle and the moat, gravel on the esplanade and the paths, rock on the steep, scrub
    gz, gx = np.gradient(T, zs, xs)
    slope = np.hypot(gx, gz).ravel()
    g = fbm(V, 0.15, 5, 2)
    col = np.tile(np.array(ROCK), (len(V), 1))
    col[g > 0.55] = ROCK_D
    gentle = slope < 0.75
    col[gentle] = np.where((g[gentle] > 0.48)[:, None], np.array(SCRUB), np.array(EARTH))
    Xr, Zr = X.ravel(), Z.ravel()
    insr, moatr, espr = ins.ravel(), moat.ravel(), esp.ravel()
    col[insr] = np.where((g[insr] > 0.5)[:, None], np.array(GRASS), np.array(GRASS_D))
    path = insr & (((Xr > -9) & (Xr < 9.5) & (Zr > -15.0) & (Zr < -10.5)) | ((np.abs(Xr - 3.5) < 1.6) & (Zr > -11) & (Zr < -4))
                   | ((Xr > -12.5) & (Xr < 1.0) & (Zr > 14.0) & (Zr < 25.5)))
    col[path] = GRAVEL
    col[moatr] = np.where((g[moatr] > 0.5)[:, None], np.array(GRASS_D), np.array(EARTH))
    col[espr] = np.where((g[espr] > 0.62)[:, None], np.array(GRASS), np.array(GRAVEL))
    m.c = col
    used = np.unique(m.f)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    return [Mesh(m.v[used], remap[m.f], m.c[used])]


def build():
    parts = {
        "keep": keep(),
        "great_wall": great_wall(),
        "walls": outer_walls() + inner_walls(),
        "buildings": buildings() + yard_things(),
        "bridge_moat": bridge_and_moat(),
        "trees": trees(),
        "rock": ground(),
    }
    return [(k, merge(v)) for k, v in parts.items()]


def main():
    out_dir = ROOT / "models" / "Q15108264"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for name, m in build():
        if name not in ("rock", "trees"):
            k = 0.94 + 0.09 * fbm(m.v, 0.13, 7, 2)
            m.c = np.clip(m.c * k[:, None], 0, 1)
        named.append((name, m))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.9)
    allv = np.vstack([m.v for _, m in named])
    print(f"model.glb: {tris} triangles, {size / 1e6:.2f} MB; x {allv[:, 0].min():.1f}..{allv[:, 0].max():.1f}, "
          f"y {allv[:, 1].min():.1f}..{allv[:, 1].max():.1f}, z {allv[:, 2].min():.1f}..{allv[:, 2].max():.1f}")


if __name__ == "__main__":
    main()
