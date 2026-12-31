"""
Schloss Neuschwanstein (Q4152), Hohenschwangau, Bavaria — the castle on its rock spur, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: designed by the stage painter Christian Jank (died 1888) and the architects Eduard Riedel (died
1885), Georg von Dollmann (died 1895) and Julius Hofmann (died 1896) for King Ludwig II; built 1869–1892
(gatehouse 1869–1873, Palas 1869–1884, Kemenate finished 1892), never completed (the 90 m keep in the upper
courtyard was not built). Public domain.

What is modelled: the storeys of round-headed windows in groups, the two-storeyed loggia of the Throne Hall, the courtyard front with its two painted figures and balconies, dormers, corner turrets, Wintergarten, the galleries on brackets of the towers, the Bower on its rough substructure with the grotto arch, the brick gatehouse with its crow-stepped gables, the courtyards, stairs and curtain wall, the round forecourt. The crag is invented where the photographs show only trees. Not modelled: interiors, the Marienbrücke, the access road.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap ways 221599090 (Palas), 223311650 (Ritterhaus), 221599087 (Kemenate), 221599096
  (Torbau), 221599098 (Viereckturm), 221600217/221600218 (lower and upper courtyards), 221599101 (the
  courtyard platform), 221599099 (castle wall), 221599104 (retaining wall), 221601969 (the castle's area on the
  rock), and ~40 building:part ways with their heights, levels and roof shapes (© OpenStreetMap contributors,
  ODbL). The castle is ~150 m long (de.wikipedia: "rund 150 Meter"); the long axis of the courtyard buildings
  runs at 66.6°/246.6° (length-weighted histogram of the edges).
- Heights: de.wikipedia gives 65 m for the Treppenturm and 45 m for the Viereckturm, counted from their feet on the
  rock (the photographs from the north show it), not from the courtyard. Above the upper courtyard, read on the
  photographs (±1 m): Palas 24 m (eaves) and 37 m (ridge), Treppenturm 60 m, south tower 43.5 m, Viereckturm 22.8 m
  (platform) and 37.6 m, Knights' House 12.5 m, Bower 11.5 m (eaves); the gatehouse from the lower courtyard.
- Ground: EU-DEM 25 m (Copernicus, via OpenTopoData) gives ≈949 m in the upper courtyard, ≈940 m at the lower
  courtyard and ≈934–936 m in front of the gatehouse; the 25 m model smooths the rock, so the levels of the
  castle are: y = 0 the upper courtyard; the lower courtyard 6 m lower (y = −6, the 6 m of the OSM courtyard
  platform 221599101; estimate ±2 m); the ledge of rock around the walls at y = −7.5; the rock cliff falls to
  y = −42, flaring out, so that no gap shows where the terrain is lower (it is ~15 m lower at the gatehouse).
- Materials (de.wikipedia): brick structure faced with white limestone (Alter Schrofen quarry), the courtyard
  façades in yellowish limestone, the gatehouse in red brick, portals and oriels in sandstone, slate roofs
  (dark blue-grey), gilded finials.

Axes (docs/MODEL_SPEC.md): +Y up, the west front of the Palas faces +Z (heading 246.6°, towards the
Alpsee/Pöllat side: the Throne Hall end of the castle), +X points to 156.6° (the south side seen from the
Marienbrücke). The famous view from the Marienbrücke (OSM way 41720896, ~290 m due south, bearing ≈184°) is
at azimuth ≈63° from the +Z front: it shows the west front and the south side. Origin on the ground (y = 0 =
upper courtyard) at the centroid of OSM way 221601969.

    python model_sources/Q4152_schloss_neuschwanstein.py   -> models/Q4152/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, fbm, offset, ring_area  # noqa: E402

# OpenStreetMap © OpenStreetMap contributors, ODbL; metres in the model axes
DATA = json.loads(r"""{"upper":[[21.96,-21.09],[13.32,-21.1],[13.33,-25.76],[9.35,-25.77],[6.02,-29.36],[0.98,-29.29],[-2.71,-25.73],[-5.75,-25.8],[-5.75,-21.46],[-6.95,-21.45],[-6.93,5.47],[-6.99,23.38],[-6.07,23.37],[-5.22,23.38],[-3.45,23.36],[6.98,23.34],[8.1,23.33],[8.02,15.95],[9.99,15.99],[11.97,16.02],[11.97,12.31],[10.71,12.31],[10.72,6.99],[11.99,7.0],[12.02,-0.89],[16.73,-0.89],[16.73,-2.63],[20.43,-2.63],[20.74,-10.8],[21.8,-11.53]],"lower":[[28.1,-35.49],[28.08,-40.1],[31.25,-40.11],[31.26,-43.26],[28.09,-43.27],[28.17,-49.96],[27.83,-51.04],[26.85,-51.94],[25.69,-52.33],[21.5,-52.29],[21.5,-51.47],[21.48,-48.32],[10.82,-48.36],[10.81,-47.35],[3.89,-47.38],[-3.32,-47.42],[-3.31,-48.33],[-7.07,-48.35],[-8.64,-48.36],[-10.59,-48.38],[-10.58,-32.51],[-10.59,-30.46],[-5.75,-30.46],[-5.75,-25.8],[-2.71,-25.73],[0.98,-29.29],[6.02,-29.36],[9.35,-25.77],[13.33,-25.76],[23.42,-25.72],[23.39,-35.46],[25.75,-35.48]],"curtain":[[20.43,-2.63],[20.74,-10.8],[21.8,-11.53],[21.96,-21.09],[28.15,-21.13],[28.1,-35.49],[28.08,-40.1],[31.25,-40.11],[31.26,-43.26],[28.09,-43.27],[28.17,-49.96],[27.83,-51.04],[26.85,-51.94],[25.69,-52.33],[21.5,-52.29]],"w3":[[-7.07,-48.35],[-7.03,-35.65],[-7.03,-34.43]]}""")
LIME = (0.87, 0.855, 0.815)          # white limestone (Alter Schrofen)
LIME_Y = (0.82, 0.785, 0.71)       # the yellowish stone of the courtyard fronts
LIGHT = (0.9, 0.885, 0.85)        # mouldings, columns
SHADE = (0.66, 0.645, 0.605)
SAND = (0.75, 0.695, 0.595)          # sandstone: loggia, gate front, corner towers
BRICK = (0.55, 0.325, 0.265)
SLATE = (0.205, 0.225, 0.265)
COPPER = (0.27, 0.40, 0.385)        # green sheet roofs of the Bower and the gatehouse
RUBBLE = (0.58, 0.56, 0.52)
GLASS, DARK = (0.11, 0.12, 0.14), (0.08, 0.08, 0.085)
WOOD, GOLD = (0.36, 0.20, 0.10), (0.70, 0.54, 0.24)
PAVING = (0.55, 0.535, 0.5)
ROCK, ROCK_D, GRASS = (0.50, 0.48, 0.43), (0.40, 0.385, 0.345), (0.265, 0.315, 0.185)
MA, SL, CU = "sillares", "pizarra", "cobre"

UP, LOW = 0.0, -6.0                 # the two courtyards
BASE = -11.0                        # foot of the walls, in the rock

EAST = [(-7.03, 23.35), (8.12, 23.35), (8.12, 56.9), (-7.03, 56.9)]                          # Palas, main block
WEST = [(-10.18, 56.75), (12.03, 56.6), (16.25, 76.56), (-5.2, 81.17)]                       # Palas, Throne Hall block
OCC = []                            # (plan, top) of every volume: what hides a window or a wall


def inside(x, z, P):
    r = False
    for (xi, zi), (xj, zj) in zip(P, P[-1:] + P[:-1]):
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            r = not r
    return r


def hidden(a, b, L, u, y, me):
    """Is the point u, y of the wall a-b covered by another volume?"""
    t = np.subtract(b, a) / L
    p = np.add(a, b) / 2 + t * u + np.array((-t[1], t[0])) * 0.35
    return any(P is not me and y < h and inside(p[0], p[1], P) for P, h in OCC)


def group(u, sill, h, w, k):
    """k round-headed lights side by side."""
    g = w + 0.24
    return [op(round(u + (i - (k - 1) / 2) * g, 4), w, sill, sill + h, w / 2) for i in range(k)]


def dress(gr, big, c):
    """What goes round a group of lights: jambs, glass, columns, sill and the relieving arch."""
    for o in gr:
        recess(MA, o, 0.34, np.array(LIGHT) * 0.95, GLASS, k=0.94, n=2)
        if not big:
            band(MA, o, 0.13, LIGHT, 0.09, n=2)
    u0, u1 = gr[0][0] - gr[0][1] / 2, gr[-1][0] + gr[-1][1] / 2
    s, t = gr[0][2], gr[0][3]
    bx(MA, u0 - 0.2, u1 + 0.2, s - 0.22, s, 0, 0.2, LIGHT, "ZYxX")
    if big:
        W = u1 - u0 + 0.5
        o = op((u0 + u1) / 2, W, s, t + 0.42 * W, W / 2 if len(gr) > 1 else W / 2)
        band(MA, o, 0.26, LIGHT, 0.14, n=5)


def storeys(P, rows, step=4.2, c=LIME, y0=BASE, court=None, skip=()):
    """The walls of a volume: a strip per storey, rows = (bottom, top, sill, height, width, lights, relieving arch)."""
    top = rows[-1][1]
    for i, (a, b, L) in enumerate(sides(P)):
        if i in skip:
            continue
        cc = c if court is None or not court(a, b) else LIME_Y
        with side(a, b):
            us = np.linspace(-L / 2 + 0.3, L / 2 - 0.3, max(3, int(L / 1.5)))
            if any(not hidden(a, b, L, u, 0, P) for u in us):
                rect(MA, -L / 2, L / 2, y0, rows[0][0], cc)
            n = int((L - 1.0) // step) if L > step + 1 else (1 if L > 2.6 else 0)
            for y0_, y1, sill, h, w, k, big in rows:
                if all(hidden(a, b, L, u, (y0_ + y1) / 2, P) for u in us):
                    continue
                G = []
                for j in range(n):
                    u = (j - (n - 1) / 2) * L / n
                    kk = k if L / n > k * (w + 0.24) + 0.8 else 1
                    e = kk * (w + 0.24) / 2
                    if h and not any(hidden(a, b, L, u + q, y, P) for q in (-e, e) for y in (sill, sill + h)):
                        G.append(group(u, sill, h, w, kk))
                wall(MA, -L / 2, L / 2, y0_, y1, cc, 0.0, [o for g in G for o in g], n=2)
                for g in G:
                    dress(g, big, cc)
                cornice(MA, -L / 2, L / 2, y0_ - 0.2, 0.34, 0.16, LIGHT) if y0_ > -1 else None
            cornice(MA, -L / 2 - 0.1, L / 2 + 0.1, top - 0.6, 0.6, 0.42, LIGHT)


def gable(a, b, y, h, c, over=0.0, mat=MA):
    """The triangle of a gable with its raking moulding."""
    L = math.dist(a, b)
    with side(a, b):
        flat(mat, [(-L / 2, y), (L / 2, y), (0, y + h)], c)
        for s in (-1, 1):
            slab(MA, [(s * L / 2, y), (0, y + h), (0, y + h + 0.6), (s * (L / 2 + 0.35), y + 0.1)], -0.5, 0.28, LIGHT)


def rod(x, z, y, h=1.8, r=0.16):
    prism("gilt", 0.05, 0.02, y - 0.3, y + h, GOLD, 4, x, z, caps=""); prism("gilt", 0.03, r, y + 0.2 * h, y + 0.2 * h + r, GOLD, 6, x, z, ""); prism("gilt", r, 0.03, y + 0.2 * h + r, y + 0.2 * h + 2 * r, GOLD, 6, x, z, "")


def crown(x, z, r, y, out, h, c=LIME, n=18, cren=True, seg=24, par=1.0):
    """The corbelled gallery of a round tower: brackets with little arches, floor and parapet."""
    prism(MA, r + 0.02, r + 0.02, y - 0.35, y, LIGHT, seg, x, z)
    R = r + out
    for i in range(n):
        with at(360 * i / n, x, z):
            w = R * math.pi / n * 0.42
            add(MA, [(-w, y, r - 0.05), (w, y, r - 0.05), (w, y + h * 0.75, R), (-w, y + h * 0.75, R)], c, (0, -0.5, 1))
            for s in (-1, 1):
                add(MA, [(s * w, y, r - 0.05), (s * w, y + h * 0.75, R), (s * w, y + h * 0.75, r - 0.05)], np.array(c) * 0.93, (s, 0, 0))
    prism(MA, r + 0.03, r + 0.03, y, y + h * 0.75, np.array(c) * 0.72, seg, x, z, "")
    lat(MA, [(r, y + h * 0.75), (R, y + h * 0.75), (R, y + h), (R + 0.12, y + h), (R + 0.12, y + h + 0.2), (R, y + h + 0.2), (R, y + h + 0.2 + par * (0.45 if cren else 1)), (R - 0.4, y + h + 0.2 + par * (0.45 if cren else 1)), (R - 0.4, y + h)], c, seg, x, z)
    if cren:
        m = n * 2 // 3
        for i in range(m):
            with at(360 * i / m, x, z):
                w = R * math.pi / m * 0.55
                bx(MA, -w, w, y + h + 0.2 + par * 0.45, y + h + 0.2 + par, R - 0.4, R, c)
    return y + h + 0.2 + par


def slits(x, z, r, rows, faces, w=0.6, turn=0.0):
    """Small round-headed windows round a tower: rows = (sill, height)."""
    for i in range(faces):
        with at(360 * i / faces + turn, x, z):
            for s, h in rows:
                o = op(0.0, w, s, s + h, w / 2)
                flat(MA, shape(o, 0, 2), GLASS, r + 0.05); band(MA, o, 0.16, LIGHT, r + 0.11, n=2); bx(MA, -w, w, s - 0.18, s, r - 0.1, r + 0.2, LIGHT, "ZYxX")


def cone(x, z, y, r, h, seg=20, mat=SL, c=SLATE, rd=1.8):
    lat(mat, [(r + 0.25, y - 0.12), (r * 0.8, y + 0.17 * h), (r * 0.42, y + 0.52 * h), (0.0, y + h)], c, seg, x, z)
    prism(mat, r + 0.25, r + 0.25, y - 0.3, y - 0.1, np.array(c) * 0.8, seg, x, z, "")
    rod(x, z, y + h, rd)


def corner(x, z, y0, y1, h, r=0.95):
    """A slim corbelled turret on the corner of a gable."""
    lat(MA, [(0.1, y0 - 2.2), (r * 0.6, y0 - 1.1), (r + 0.12, y0 - 0.1), (r + 0.12, y0 + 0.15), (r, y0 + 0.15), (r, y1 - 0.4), (r + 0.18, y1 - 0.2), (r + 0.18, y1)], LIME, 10, x, z)
    slits(x, z, r * 0.97, [(y1 - 2.6, 1.6)], 5, 0.42)
    cone(x, z, y1 + 0.1, r + 0.05, h, 10, rd=1.2)


def dormer(u, w, y, c=LIME, s=1.0):
    """The tall stone dormer standing on the eaves, with its gablet and pinnacle."""
    a = 0.8 * s
    bx(MA, u - a, u + a, y - 0.2, y + 3.0 * s, w - 2.4 * s, w + 0.12, c, "xXZ")
    o = op(u, 0.62 * s, y + 0.7 * s, y + 2.3 * s, 0.31 * s)
    flat(MA, shape(o, 0, 2), GLASS, w + 0.15); band(MA, o, 0.14, LIGHT, w + 0.2, n=2)
    bx(MA, u - a - 0.14, u + a + 0.14, y + 3.0 * s, y + 3.25 * s, w - 2.6 * s, w + 0.28, LIGHT, "xXZYy")
    slab(MA, [(u - a, y + 3.25 * s), (u + a, y + 3.25 * s), (u, y + 4.5 * s)], w - 1.9 * s, w + 0.1, c)
    pinnacle(MA, u, w - 0.6, y + 4.2 * s, 0.2 * s, 1.9 * s, LIGHT, gab=False)


def eyes(u, y, w, s=0.42):
    """A little roof hatch."""
    slab(SL, [(u - s, y), (u + s, y), (u, y + 1.7 * s)], w - 1.4, w + 0.1, np.array(SLATE) * 0.9, back=False); flat(MA, [(u - s * 0.7, y + 0.06), (u + s * 0.7, y + 0.06), (u, y + 1.3 * s)], DARK, w + 0.13)


# ── The Palas ────────────────────────────────────────────────────────────────
RP = [(0.0, 4.1, 1.0, 2.0, 0.78, 2, False), (4.1, 8.2, 5.1, 1.9, 0.78, 2, False), (8.2, 13.3, 9.3, 2.5, 0.85, 3, True),
      (13.3, 19.0, 14.4, 2.7, 0.9, 2, True), (19.0, 24.0, 20.2, 2.3, 0.72, 3, False)]
EAVE, RIDGE = 24.0, 37.3


def volumes():
    for P, h in ((EAST, 24), (WEST, 24), (NPROJ, 25), (WINTER, 21.5), (ANNEX, 17.6), (JOIN, 24), (KH, 12.5), (KH2, 11.5), (KH3, 11.5), (KH4, 10.5), (GAL, 10.0), (KA, 11.5),
                 (KBAY, 11.5), (KSM, 10.0), (KTW, 13.0), (SQ, 23)):
        OCC.append((P, h))
    for x, z, r, h in ((-11.05, 60.99, 3.9, 36), (10.4, 54.3, 2.8, 30), (-16.77, -0.77, 2.0, 20)):
        OCC.append(([(x + r * math.cos(t), z + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 13)[:-1]], h))


NPROJ = [(-13.08, 34.33), (-1.95, 34.33), (-1.95, 38.77), (-13.08, 38.77)]
WINTER = [(-10.86, 25.39), (-7.0, 25.39), (-7.0, 34.34), (-10.86, 34.34)]
ANNEX = [(8.11, 27.94), (11.94, 27.94), (11.94, 38.69), (8.11, 38.69)]
JOIN = [(-10.33, 52.45), (-1.13, 52.45), (-1.13, 56.95), (-10.33, 56.95)]


def palas():
    court = lambda a, b: abs(a[1] - 23.35) < 0.3 and abs(b[1] - 23.35) < 0.3                       # noqa: E731
    storeys(EAST, RP, 4.2, court=court); storeys(WEST, RP, 4.6)
    hip(SL, [(-7.5, 23.2), (-7.5, 57.2), (8.6, 57.2), (8.6, 23.2)], EAVE, RIDGE - EAVE, SLATE, (0, 0))
    a, b, c, d = (np.array(p) for p in (WEST[1], WEST[2], WEST[3], WEST[0]))
    e = (b - a) / np.linalg.norm(b - a) * 0.3
    s = (d - a) / np.linalg.norm(d - a) * 0.45
    hip(SL, [d + s, c + s + e, b - s + e, a - s], EAVE, RIDGE - EAVE, SLATE, (0, 0))
    add(SL, [(WEST[0][0], EAVE, 56.7), (WEST[1][0], EAVE, 56.7), (0.92, RIDGE, 56.7)], np.array(SLATE) * 0.9, (0, 0, -1))
    # the courtyard gable
    A, B = [(p, q) for p, q, _ in sides(EAST) if abs(p[1] - 23.35) < 0.1 and abs(q[1] - 23.35) < 0.1][0]
    gable(A, B, EAVE, RIDGE - EAVE + 0.2, LIME_Y)
    with side(A, B):
        g = group(0, 26.4, 2.2, 0.8, 3)
        for o in g:
            flat(MA, shape(o, 0, 2), GLASS, 0.04); band(MA, o, 0.15, LIGHT, 0.12, n=2)
        for u, h in ((-3.4, 26.2), (3.4, 26.2), (0, 30.4), (-1.9, 29.0), (1.9, 29.0)):
            o = op(u, 0.85, h, h + 2.2, 0.42)
            flat(MA, shape(o, 0, 2), SHADE, 0.04); band(MA, o, 0.14, LIGHT, 0.10, n=2)
        cornice(MA, -7.4, 7.4, 23.8, 0.6, 0.6, LIGHT)
        for u, col in ((-2.55, (0.45, 0.27, 0.20)), (2.55, (0.36, 0.33, 0.35))):         # Saint George, the Patroness of Bavaria
            rect(MA, u - 0.75, u + 0.75, 19.4, 23.3, SAND, 0.05); lat(MA, [(0.0, 19.6), (0.6, 19.7), (0.55, 21.2), (0.3, 22.2), (0.22, 22.8), (0, 23.1)], col, 5, u, 0.02)
        for y, w in ((13.3, 6.4), (19.0, 2.6)):                                           # balconies
            bx(MA, -w / 2, w / 2, y - 0.35, y, 0, 1.5, LIGHT, "xXZYy"); balustrade(MA, -w / 2, w / 2, y, 1.0, SAND, 1.45, 0.8, 0.16)
            for s in (-1, 1):
                for u in np.linspace(-w / 2 + 0.4, w / 2 - 0.4, 3 if w > 4 else 2):
                    slab(MA, [(u - 0.18, y - 1.5), (u + 0.18, y - 1.5), (u + 0.18, y - 0.35), (u - 0.18, y - 0.35)], 0, 0.8, LIGHT, back=False)
                    break
        o = op(4.6, 1.7, 0.0, 3.4, 0.85)                                                   # the portal
        bx(MA, 3.2, 6.0, 0, 4.0, 0, 0.35, SAND, "xXZY"); flat(MA, shape(o, 0, 4), WOOD, 0.4); band(MA, o, 0.4, LIGHT, 0.5)
    for x in (-6.95, 7.85):
        corner(x, 23.5, 20.6, 26.4, 6.6)
    # the west gable and the two-storeyed loggia of the Throne Hall
    A, B = [(p, q) for p, q, _ in sides(WEST) if min(p[1], q[1]) > 70][0]
    gable(A, B, EAVE, RIDGE - EAVE + 0.2, LIME)
    LW = math.dist(A, B)
    with side(A, B):
        bx(MA, -5.45, 5.45, 8.3, 20.0, 0, 1.55, SAND, "xX")
        for y in (8.3, 14.1):
            al = [op(round((i - 2) * 1.95, 3), 1.45, y + 1.5, y + 4.7, 0.72) for i in range(5)]
            wall(MA, -5.45, 5.45, y, y + 5.9, SAND, 1.55, al, n=3)
            for o in al:
                recess(MA, o, 0.35, LIGHT, DARK, w0=1.55, n=3, pane=False); flat(MA, shape(o, 0.03, 3), DARK, 0.62); band(MA, o, 0.18, LIGHT, 1.65, n=3)
            bx(MA, -5.6, 5.6, y - 0.1, y + 0.3, 1.5, 1.75, LIGHT, "xXZYy"); bx(MA, -5.6, 5.6, y + 1.1, y + 1.45, 1.5, 1.72, LIGHT, "xXZYy")
        up(SL, [(-5.7, 20.0, 1.9), (5.7, 20.0, 1.9), (5.7, 21.0, 0), (-5.7, 21.0, 0)], SLATE)
        for i in range(6):                                                                   # the arches that carry it
            u = (i - 2.5) * 2.0
            add(MA, [(u - 0.32, 4.4, 0), (u + 0.32, 4.4, 0), (u + 0.32, 7.6, 1.5), (u - 0.32, 7.6, 1.5)], SAND, (0, -0.5, 1))
            for s in (-1, 1):
                add(MA, [(u + s * 0.32, 4.4, 0), (u + s * 0.32, 7.6, 1.5), (u + s * 0.32, 7.6, 0)], np.array(SAND) * 0.9, (s, 0, 0))
        bx(MA, -5.45, 5.45, 7.4, 8.3, 0, 1.55, SAND, "xXZy")
        cornice(MA, -LW / 2, LW / 2, 23.7, 0.7, 0.7, LIGHT)
        for i in range(24):
            u = -LW / 2 + (i + 0.5) * LW / 24
            bx(MA, u - 0.2, u + 0.2, 23.1, 23.8, 0, 0.4, LIGHT, "xXZy")
        o = op(0, 2.6, 26.0, 28.9, 1.3)
        flat(MA, shape(o, 0, 4), GLASS, 0.04); band(MA, o, 0.35, LIGHT, 0.18)
        for v in (-0.45, 0.45):
            bar(MA, (v, 26.0), (v, 28.6), 0.16, LIGHT, 0.1)
        for u, h in ((-3.0, 27.5), (3.0, 27.5), (-5.0, 25.2), (5.0, 25.2), (0, 31.0), (-1.7, 30.0), (1.7, 30.0)):    # the stepped blind arches
            o = op(u, 1.5, h, h + 2.0, 0.75)
            band(MA, o, 0.24, LIGHT, 0.15, n=3); rect(MA, u - 0.75, u + 0.75, h, h + 0.2, LIGHT, 0.1)
        for s in (-1, 1):                                                                   # battered corner piers
            slab(MA, [(s * LW / 2, BASE), (s * (LW / 2 + 1.6), BASE), (s * LW / 2, 3.0)], -1.5, 0.0, LIME); add(MA, [(s * LW / 2, BASE, 1.8), (s * (LW / 2 - 2.0), BASE, 1.8), (s * (LW / 2 - 2.0), 6.0, 0.02), (s * LW / 2, 6.0, 0.02)], LIME, (0, 0.2, 1))
        pinnacle(MA, 0, -0.1, RIDGE + 0.5, 0.45, 3.2, LIGHT, gab=False)
    for P in (WEST[2], WEST[3]):
        corner(P[0], P[1], 21.6, 26.6, 6.4)
    lat("bronce", [(0.35, RIDGE + 0.3), (0.45, RIDGE + 1.0), (0.3, RIDGE + 1.9), (0.0, RIDGE + 2.6)], (0.33, 0.36, 0.32), 6, 0.55, 23.4)   # the lion
    # dormers on the eaves and roof hatches
    for P, i0, us in ((EAST, None, (-10.0, -4.5, 1.0, 6.5, 12.0)), (WEST, None, (-4.5, 5.0))):
        for a, b, L in sides(P):
            if abs(a[1] - b[1]) < 10:
                continue
            with side(a, b):
                hw = 7.55 if P is EAST else 11.1
                for u in us:
                    if not any(hidden(a, b, L, u + q, 23, P) for q in (-1.3, 0, 1.3)):
                        dormer(u, 0.0, EAVE)
                for k, f in ((0, 0.36), (1, 0.6)):
                    for u in np.linspace(-L / 2 + 3, L / 2 - 3, 5 if P is EAST else 3)[k:]:
                        eyes(u, EAVE + (RIDGE - EAVE) * f, -hw * f)
    # north projection with its steep hipped roof, Wintergarten, junction, south annex
    storeys(NPROJ, RP[:4] + [(19.0, 25.0, 20.6, 2.6, 0.8, 1, True)], 4.0)
    hip(SL, [(-13.5, 33.9), (-1.5, 33.9), (-1.5, 39.2), (-13.5, 39.2)], 25.0, 8.0, SLATE); rod(-10.8, 36.5, 32.8)
    storeys(WINTER, RP[:3] + [(13.3, 17.2, 14.4, 2.0, 0.7, 2, False)], 4.0)
    for a, b, L in sides(WINTER):
        with side(a, b):
            if abs(a[0] + 7) > 0.2 or abs(b[0] + 7) > 0.2:
                rect(MA, -L / 2, L / 2, 17.2, 21.4, GLASS)
                for u in np.linspace(-L / 2, L / 2, max(3, int(L / 0.9))):
                    bx(MA, u - 0.07, u + 0.07, 17.2, 21.4, 0, 0.12, LIGHT, "xXZ")
                bx(MA, -L / 2, L / 2, 17.0, 17.4, 0, 0.3, LIGHT, "ZYy"); bx(MA, -L / 2, L / 2, 21.0, 21.5, 0, 0.3, LIGHT, "ZYy"); bx(MA, -L / 2, L / 2, 19.6, 19.75, 0, 0.13, LIGHT, "ZYy")
    up(SL, [(-11.2, 21.5, 25.0), (-11.2, 21.5, 34.5), (-6.9, 23.4, 34.5), (-6.9, 23.4, 25.0)], SLATE)
    storeys(ANNEX, RP[:3] + [(13.3, 17.6, 14.3, 2.4, 0.85, 2, False)], 4.6)
    up(SL, [(12.4, 17.6, 27.5), (12.4, 17.6, 39.1), (8.0, 19.6, 39.1), (8.0, 19.6, 27.5)], SLATE)
    for z in (27.6, 39.0):
        add(MA, [(8.0, 17.6, z), (11.94, 17.6, z), (8.0, 19.4, z)], LIME, (0, 0, -1 if z < 30 else 1))
    storeys(JOIN, RP, 4.0); hip(SL, [(-10.8, 52.0), (-1, 52.0), (-1, 57.2), (-10.8, 57.2)], EAVE, 4.5, SLATE)


def stair_tower():
    x, z = -11.05, 60.99
    prism(MA, 5.4, 3.95, -16.0, 1.0, LIME, 8, x, z, ""); prism(MA, 3.95, 3.7, 1.0, 34.2, LIME, 8, x, z, "")
    for y in (1.0, 12.4, 28.2):
        prism(MA, 4.15, 4.15, y - 0.2, y + 0.2, LIGHT, 8, x, z, "t")
    slits(x, z, 3.86, [(y, 1.9) for y in (4.0, 9.0, 15.0, 20.5)], 8, 0.7); slits(x, z, 3.72, [(24.5, 1.8), (31.0, 2.2)], 8, 0.7)
    t = crown(x, z, 3.75, 34.2, 1.15, 3.0, SAND, 20, False, par=1.1)
    deck(MA, [(x + 4.8 * math.cos(a), z + 4.8 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 17)[:-1]], 37.3, SHADE)
    prism(MA, 3.1, 3.05, 37.2, 44.2, LIME, 24, x, z, ""); slits(x, z, 3.08, [(39.6, 1.9)], 6, 0.6, 20)
    crown(x, z, 3.05, 43.6, 0.8, 1.8, SAND, 18, True, par=1.1)
    prism(MA, 2.65, 2.6, 45.4, 48.8, LIME, 20, x, z, ""); slits(x, z, 2.62, [(46.5, 1.5)], 8, 0.55)
    prism(MA, 2.85, 2.85, 48.4, 48.8, LIGHT, 20, x, z, "")
    cone(x, z, 48.9, 2.75, 11.4, 20, rd=4.2)
    for a in (0, 120, 240):
        with at(a, x, z):
            eyes(0, 51.4, 2.05, 0.4)
    q = 2.7
    lat(MA, [(0.1, 40.4), (0.7, 41.8), (1.05, 42.8), (1.05, 51.6), (1.25, 51.8), (1.25, 52.1)], LIME, 12, x + q * 0.8, z + q * 0.6)
    slits(x + q * 0.8, z + q * 0.6, 1.03, [(49.6, 1.3)], 6, 0.45); cone(x + q * 0.8, z + q * 0.6, 52.2, 1.1, 5.2, 12, rd=1.4)


def south_tower():
    x, z = 10.4, 54.3
    prism(MA, 3.6, 2.75, BASE, 1.0, LIME, 20, x, z, ""); prism(MA, 2.75, 2.7, 1.0, 27.4, LIME, 20, x, z, "")
    for y in (4.1, 13.3, 19.0):
        prism(MA, 2.9, 2.9, y - 0.2, y + 0.15, LIGHT, 20, x, z)
    slits(x, z, 2.74, [(y, 1.7) for y in (1.6, 5.4, 10.0, 15.0, 21.0)], 6, 0.6, 30); slits(x, z, 2.7, [(24.4, 1.8)], 8, 0.6)
    crown(x, z, 2.7, 26.8, 0.7, 2.2, LIME, 16, True)
    prism(MA, 2.2, 2.15, 29.0, 33.6, LIME, 18, x, z, ""); slits(x, z, 2.18, [(31.0, 1.7)], 8, 0.5); prism(MA, 2.4, 2.4, 33.2, 33.6, LIGHT, 18, x, z, "")
    cone(x, z, 33.7, 2.35, 9.8, 18, rd=2.6)


# ── The upper courtyard: Knights' House, gallery, Square Tower, Bower ────────
KH = [(-19.94, 0.56), (-10.82, 0.56), (-10.82, 10.58), (-19.94, 10.58)]
KH2 = [(-18.56, 10.58), (-10.83, 10.58), (-10.83, 14.31), (-18.56, 14.31)]
KH3 = [(-15.37, -6.03), (-10.81, -6.03), (-10.81, 0.55), (-15.37, 0.55)]
KH4 = [(-15.87, 14.31), (-10.83, 14.31), (-10.83, 20.52), (-15.87, 20.52)]
GAL = [(-10.81, -21.45), (-6.97, -21.45), (-6.99, 25.38), (-10.81, 25.38)]
SQ = [(-15.05, -30.45), (-5.75, -30.45), (-5.75, -21.45), (-15.05, -21.45)]
KA = [(11.96, -2.63), (21.7, -2.63), (21.7, 21.2), (11.96, 21.2)]
KBAY = [(21.6, 7.0), (22.81, 6.98), (24.17, 8.48), (24.16, 11.07), (22.84, 12.41), (21.6, 12.32)]
KSM = [(11.94, 21.2), (16.68, 21.2), (16.68, 27.92), (11.94, 27.92)]
KTW = [(16.68, 18.5), (22.25, 18.5), (22.25, 23.85), (16.68, 23.85)]
RK = [(0.0, 4.1, 1.0, 2.0, 0.75, 2, False), (4.1, 8.0, 5.0, 1.9, 0.75, 3, False), (8.0, 11.5, 8.7, 1.8, 0.7, 2, False)]


def knights_house():
    storeys(KH, RK[:2] + [(8.0, 12.5, 8.8, 2.1, 0.75, 3, True)], 3.9)
    hip(SL, [(-20.3, 0.1), (-10.4, 0.1), (-10.4, 11.0), (-20.3, 11.0)], 12.5, 6.0, SLATE, (0, 0))
    for a, b, L in sides(KH):
        if abs(a[0] - b[0]) < 0.1:
            gable(a, b, 12.5, 6.1, LIME)
            with side(a, b):
                for u, h in ((0, 13.6), (-1.7, 13.2), (1.7, 13.2)):
                    o = op(u, 0.7, h, h + 1.6, 0.35)
                    flat(MA, shape(o, 0, 2), GLASS, 0.04); band(MA, o, 0.14, LIGHT, 0.1, n=2)
        else:
            with side(a, b):
                dormer(0.0, 0.0, 12.4, s=0.75)
    for P, h in ((KH2, 11.5), (KH3, 11.5), (KH4, 10.5)):
        storeys(P, RK[:2] + [(8.0, h, 8.6, 1.6, 0.65, 2, False)], 3.4)
        deck(MA, P, h, SHADE)
        for a, b, L in sides(P):
            if not hidden(a, b, L, 0, h - 0.5, P):
                with side(a, b):
                    merlons(MA, -L / 2, L / 2, h, 0.8, 0.8, 0.55, 0.4, LIGHT, 0.2)
    x, z = -16.77, -0.77
    prism(MA, 2.6, 2.0, BASE, 1.0, LIME, 18, x, z, ""); prism(MA, 2.0, 2.0, 1.0, 17.0, LIME, 18, x, z, ""); slits(x, z, 2.0, [(4.6, 1.5), (9.0, 1.5), (13.4, 1.6)], 6, 0.5)
    crown(x, z, 2.0, 16.4, 0.45, 1.5, LIME, 14, True, 18, 1.0); cone(x, z, 18.9, 1.95, 4.2, 16)
    storeys(GAL, [(0.0, 4.2, 0.7, 2.7, 1.3, 1, False), (4.2, 10.0, 5.4, 2.6, 0.8, 3, True)], 3.6, court=lambda a, b: a[0] > -8 and b[0] > -8)
    hip(SL, [(-11.2, -21.6), (-11.2, 25.6), (-6.5, 25.6), (-6.5, -21.6)], 10.0, 2.6, SLATE, (0, 0))
    for a, b, L in sides(GAL):
        if L > 20 and a[0] > -8:
            with side(a, b):
                for i in range(7):
                    dormer((i - 3) * 6.2, -0.3, 9.9, LIME_Y, 0.5)


def square_tower():
    x0, x1, z0, z1 = -15.05, -5.75, -30.45, -21.45
    for a, b, L in sides(SQ):
        with side(a, b):
            h = L / 2
            rect(MA, -h, h, -14.0, 17.2, LIME)
            for y, k in ((-3.0, 2), (2.6, 1), (7.0, 1), (11.0, 1)):
                for u in ((0.0,) if k == 2 else (-1.9, 1.9)):
                    for o in group(u, y, 1.7, 0.62, k):
                        flat(MA, shape(o, 0, 2), GLASS, 0.04); band(MA, o, 0.15, LIGHT, 0.1, n=2)
            for y in (0.0,):
                cornice(MA, -h, h, y, 0.35, 0.18, LIGHT)
            H, d = h + 0.8, 0.8                                                         # the deep pointed machicolation
            g = 2 * H / 4
            al = [op(round((i - 1.5) * g, 3), g * 0.66, 16.6, 20.6, g * 0.42) for i in range(4)]
            wall(MA, -H, H, 16.6, 22.8, LIME, d, al, n=4)
            for o in al:
                recess(MA, o, d - 0.02, np.array(LIME) * 0.88, np.array(LIME) * 0.66, w0=d, n=4)
            for i in range(5):
                u = min(max((i - 2) * g, -H + g * 0.17), H - g * 0.17)
                w = g * 0.17
                v0, v1 = max(u - w, -h), min(u + w, h)
                add(MA, [(v0, 12.6, 0.02), (v1, 12.6, 0.02), (u + w, 16.6, d), (u - w, 16.6, d)], LIME, (0, -0.4, 1))
                for s, v, q in ((-1, v0, u - w), (1, v1, u + w)):
                    add(MA, [(v, 12.6, 0.0), (q, 16.6, d), (q, 16.6, 0.0)], np.array(LIME) * 0.9, (s, 0, 0))
            cornice(MA, -H, H, 21.5, 0.5, 0.25, LIGHT, w=d, ends=True); rect(MA, -H, H, 21.0, 22.8, LIME, d - 0.45) if False else None
            add(MA, [(-H, 22.8, d), (H, 22.8, d), (H - 0.5, 22.8, d - 0.5), (-H + 0.5, 22.8, d - 0.5)], LIGHT, (0, 1, 0)); add(MA, [(-H + 0.5, 21.8, d - 0.5), (H - 0.5, 21.8, d - 0.5), (H - 0.5, 22.8, d - 0.5), (-H + 0.5, 22.8, d - 0.5)], LIME, (0, 0, -1))
    deck(MA, [(x0 - 0.4, z0 - 0.4), (x1 + 0.4, z0 - 0.4), (x1 + 0.4, z1 + 0.4), (x0 - 0.4, z1 + 0.4)], 21.85, SHADE)
    x, z = -10.5, -25.9
    prism(MA, 3.35, 3.3, 21.8, 28.4, LIME, 24, x, z, ""); slits(x, z, 3.32, [(24.2, 1.6)], 6, 0.6); prism(MA, 3.45, 3.45, 26.6, 26.9, LIGHT, 24, x, z)
    crown(x, z, 3.3, 27.6, 0.55, 1.7, LIME, 18, False, par=0.9)
    prism(MA, 3.45, 3.45, 30.0, 32.4, DARK, 24, x, z, "")                                 # the open loft under the cone
    for i in range(14):
        with at(360 * i / 14, x, z):
            bx(MA, -0.42, 0.42, 30.3, 32.4, 3.4, 3.8, LIME, "xXZ")
    prism(MA, 3.9, 3.9, 32.0, 32.5, LIGHT, 24, x, z, "")
    cone(x, z, 32.6, 3.75, 5.0, 24)


def kemenate():
    R = [(0.0, 3.6, 0.9, 1.7, 0.7, 2, False), (3.6, 7.4, 4.5, 1.9, 0.75, 2, True), (7.4, 11.5, 8.3, 1.9, 0.7, 3, False)]
    ct = lambda a, b: a[0] < 12.2 and b[0] < 12.2                                          # noqa: E731
    storeys(KA, R, 3.6, court=ct, y0=-1.0); storeys(KBAY, R, 2.2, y0=-1.0)
    storeys(KTW, R[:2] + [(7.4, 13.0, 8.3, 2.2, 0.75, 2, True)], 3.6, y0=-1.0); storeys(KSM, R[:2] + [(7.4, 10.0, 7.9, 1.3, 0.6, 2, False)], 3.2, court=ct, y0=-1.0)
    hip(CU, [(11.5, -3.0), (11.5, 21.4), (22.1, 21.4), (22.1, -3.0)], 11.5, 4.4, COPPER, (0, None))
    A, B = [(a, b) for a, b, _ in sides(KA) if max(a[1], b[1]) < 0][0]
    gable(A, B, 11.5, 4.5, LIME)
    hip(CU, [(10.9, 6.6), (22.0, 6.6), (22.0, 12.7), (10.9, 12.7)], 11.5, 4.2, COPPER, (0, 0))
    gable((11.5, 6.9), (11.5, 12.4), 11.5, 4.2, LIME_Y)
    for a, b in ((KBAY[i], KBAY[i + 1]) for i in range(5)):
        up(CU, [(a[0] + 0.3, 11.5, a[1]), (b[0] + 0.3, 11.5, b[1]), (21.4, 15.6, 9.65)], COPPER)
    fan(CU, [(16.3, 18.1), (22.65, 18.1), (22.65, 24.2), (16.3, 24.2), (16.3, 18.1)], 13.0, (19.2, 18.2, 21.2), COPPER); rod(19.2, 21.2, 18.0)
    hip(CU, [(11.6, 21.0), (11.6, 28.3), (17.0, 28.3), (17.0, 21.0)], 10.0, 2.6, COPPER, (0, None))
    # its substructure of rough masonry, battered, with the grotto arch
    for P in (KA, KTW, KBAY, KSM):
        for a, b, L in sides(P):
            if not all(hidden(a, b, L, u, 0, P) for u in (-L * 0.4, 0, L * 0.4)) and not (a[0] < 12.2 and b[0] < 12.2):
                with side(a, b):
                    add("mamposteria", [(-L / 2 - 0.9, -17.0, 1.7), (L / 2 + 0.9, -17.0, 1.7), (L / 2, -0.9, 0.12), (-L / 2, -0.9, 0.12)], RUBBLE, (0, 0.1, 1)); bx(MA, -L / 2, L / 2, -1.05, -0.75, 0, 0.3, LIGHT, "ZYy")
    with side(*[(a, b) for a, b, _ in sides(KA) if a[0] > 21 and b[0] > 21][0]):
        for u in (-5.6,):
            if not hidden((21.7, 21.2), (21.7, -2.63), 23.83, u, 0, KA):
                o = op(u, 3.0, -9.5, -3.6, 1.5)
                flat("mamposteria", shape(o, 0, 5), DARK, 1.35); band("mamposteria", o, 0.5, np.array(RUBBLE) * 1.1, 1.45, n=5)


# ── The gatehouse and the lower courtyard ────────────────────────────────────
def quoins(u, y0, y1, w=0.0, s=1):
    for i, y in enumerate(np.arange(y0, y1 - 0.4, 0.8)):
        d = 0.8 if i % 2 else 0.5
        rect(MA, *sorted((u, u + s * d)), y, y + 0.42, SAND, w + 0.05)


def bwall(a, b, y0, y1, rows, step, cren=True, quoin=True, ex=()):
    """A brick wall with sandstone string courses, framed windows and battlements."""
    L = math.dist(a, b)
    with side(a, b):
        n = max(1, int(round(L / step)))
        G = [(u, s, h, w, k) for s, h, w, k in rows for u in ((j - (n - 1) / 2) * L / n for j in range(n))]
        rect("ladrillo", -L / 2, L / 2, y0, y1, BRICK); rect(MA, -L / 2, L / 2, y0 - 6, y0 + 1.2, LIGHT, 0.12); bx(MA, -L / 2, L / 2, y0 + 1.1, y0 + 1.3, 0, 0.22, LIGHT, "ZY")
        for u, s, h, w, k in G:
            g = group(u, s, h, w, k)
            for o in g:
                flat(MA, shape(o, 0, 2), GLASS, 0.05); band(MA, o, 0.22, SAND, 0.13, n=2)
            if k > 1:
                W = k * (w + 0.24) + 0.4
                band(MA, op(u, W, s, s + h + 0.75, W / 2), 0.26, SAND, 0.1, n=4)
        if quoin:
            quoins(-L / 2, y0 + 1.4, y1); quoins(L / 2, y0 + 1.4, y1, s=-1)
        bx(MA, -L / 2 - 0.1, L / 2 + 0.1, y1 - 0.5, y1, -0.1, 0.35, SAND, "xXZYy")
        if cren:
            merlons(MA, -L / 2, L / 2, y1, 0.95, 0.95, 0.6, 0.45, SAND, 0.3)


def stepped(a, b, y, h, n=6):
    """A crow-stepped gable of brick edged with sandstone."""
    L = math.dist(a, b)
    with side(a, b):
        for i in range(n):
            w = L / 2 * (1 - i / n)
            y0 = y + i * h / n
            bx("ladrillo", -w, w, y0, y0 + h / n, -0.6, 0.05, BRICK, "xXzZ")
            for s in (-1, 1):
                bx(MA, *sorted((s * w, s * (w - L / 2 / n - 0.15))), y0 + h / n, y0 + h / n + 0.3, -0.75, 0.2, SAND, "xXzZYy")
        pinnacle(MA, 0, -0.3, y + h, 0.3, 2.2, SAND, gab=False)
        for u, s in ((-0.75, y + 1.2), (0.75, y + 1.2)):
            o = op(u, 0.8, s, s + 1.9, 0.4)
            flat(MA, shape(o, 0, 2), GLASS, 0.1); band(MA, o, 0.24, SAND, 0.17, n=2)


def gatehouse():
    y0 = LOW
    W = [(LOW + 2.2, 1.5, 0.75, 1), (LOW + 6.6, 1.8, 0.8, 2)]
    for x0, x1 in ((-13.8, -3.3), (10.85, 21.5)):
        bwall((x1, -54.55), (x0, -54.55), y0, LOW + 11.2, W, 3.4); bwall((x0, -48.35), (x1, -48.35), y0, LOW + 11.2, W, 3.4)
        for a, b in (((x0, -54.55), (x0, -48.35)), ((x1, -48.35), (x1, -54.55))):
            bwall(a, b, y0, LOW + 11.2, W[:0], 6)
        hip(CU, [(x0 + 0.6, -54.0), (x1 - 0.6, -54.0), (x1 - 0.6, -48.9), (x0 + 0.6, -48.9)], LOW + 11.0, 1.7, COPPER)
    xa, xb, za, zb = -3.32, 10.86, -55.2, -47.4
    top = LOW + 16.4
    bwall((xb, za), (xa, za), y0, top, [], 4, cren=False); bwall((xa, zb), (xb, zb), y0, top, [(LOW + 2.4, 1.6, 0.8, 1), (LOW + 7.0, 2.0, 0.8, 2), (LOW + 12.2, 2.0, 0.8, 2)], 4.4, cren=False)
    for a, b in (((xa, za), (xa, zb)), ((xb, zb), (xb, za))):
        bwall(a, b, y0, top, [(LOW + 13.0, 1.7, 0.8, 1)], 3.6)
    stepped((xb - 2.0, za), (xa + 2.0, za), top, 7.0); stepped((xa + 2.0, zb), (xb - 2.0, zb), top, 7.0)
    hip(CU, [(xa + 1.2, za + 0.4), (xa + 1.2, zb - 0.4), (xb - 1.2, zb - 0.4), (xb - 1.2, za + 0.4)], top + 0.3, 6.0, COPPER, (0, 0))
    deck(MA, [(xa, za), (xb, za), (xb, zb), (xa, zb)], top - 0.05, SHADE)
    # the gate front of sandstone with its two bartizans
    with side((7.56, -56.5), (-0.04, -56.5)):
        o = op(0.0, 3.3, LOW, LOW + 5.0, 1.65)
        wall(MA, -3.8, 3.8, LOW - 6, LOW + 12.4, SAND, 0.0, [o], n=6)
        recess(MA, o, 0.9, np.array(SAND) * 0.9, WOOD, n=6); band(MA, o, 0.55, LIGHT, 0.2, n=6)
        bx(MA, -3.8, 3.8, LOW - 6, LOW + 12.4, -1.3, 0, SAND, "xXY")
        cornice(MA, -3.8, 3.8, LOW + 11.3, 0.6, 0.35, LIGHT); merlons(MA, -3.0, 3.0, LOW + 12.4, 0.95, 0.9, 0.6, 0.45, SAND, 0.2)
        rect(MA, -0.95, 0.95, LOW + 7.4, LOW + 9.8, LIGHT, 0.1); rect(MA, -0.55, 0.55, LOW + 7.7, LOW + 9.4, SHADE, 0.14)      # the arms of Bavaria
        bx(MA, -1.8, 1.8, LOW + 5.9, LOW + 6.4, 0, 0.35, LIGHT, "xXZYy")
        for s in (-1, 1):
            lat(MA, [(0.1, LOW + 7.8), (0.6, LOW + 8.6), (1.15, LOW + 9.8), (1.15, LOW + 12.9), (0.85, LOW + 12.9), (0.85, LOW + 12.4), (0, LOW + 12.4)], SAND, 12, s * 3.6, 0.1)
            for k in range(6):
                with at(60 * k, s * 3.6, 0.1):
                    bx(MA, -0.3, 0.3, LOW + 12.9, LOW + 13.6, 0.85, 1.12, SAND)
            slab(MA, [(s * 3.8, LOW - 6), (s * 2.6, LOW - 6), (s * 2.6, LOW + 4.6), (s * 3.8, LOW + 4.6)], 0, 0.5, SAND, back=False); up(MA, [(s * 2.6, LOW + 4.6, 0.5), (s * 3.8, LOW + 4.6, 0.5), (s * 3.8, LOW + 5.3, 0), (s * 2.6, LOW + 5.3, 0)], SAND)
    with side((-0.05, -47.35), (7.5, -47.35)):
        o = op(0.0, 3.3, LOW, LOW + 4.8, 1.65)
        flat(MA, shape(o, 0, 6), DARK, 0.1); band(MA, o, 0.5, SAND, 0.25, n=6)
    for x, z in ((-14.0, -54.7), (21.7, -55.0)):                                             # the round corner towers
        prism(MA, 2.7, 2.2, -16.0, LOW + 1.0, LIGHT, 20, x, z, "t"); prism(MA, 2.12, 2.05, LOW + 1.0, LOW + 17.0, SAND, 20, x, z, "")
        slits(x, z, 2.1, [(LOW + 4.0, 1.3), (LOW + 9.0, 1.3), (LOW + 13.4, 1.3)], 6, 0.45)
        crown(x, z, 2.05, LOW + 16.3, 0.45, 1.6, SAND, 14, True, 20, 1.1); deck(MA, [(x + 2.1 * math.cos(a), z + 2.1 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)[:-1]], LOW + 18.0, SHADE)
        cone(x, z, LOW + 18.4, 1.7, 3.4, 16)
    # the covered walk on the north side of the lower courtyard
    N = [(-13.85, -48.35), (-10.59, -48.35), (-10.59, -30.45), (-13.85, -30.45)]
    storeys(N, [(LOW, LOW + 5.2, LOW + 1.0, 2.6, 1.3, 1, False), (LOW + 5.2, LOW + 9.6, LOW + 6.2, 1.5, 0.55, 1, False)], 3.2, y0=-14.0)
    hip(SL, [(-14.3, -48.4), (-14.3, -30.4), (-10.1, -30.4), (-10.1, -48.4)], LOW + 9.6, 2.2, SLATE, (0, 0))


def lines(R, y0, y1, th, c, mat=MA, mer=0.0, cop=True):
    """A free wall along a line, th thick, with its coping."""
    for a, b in zip(R, R[1:]):
        L = math.dist(a, b)
        if L < 0.1:
            continue
        with side(a, b):
            bx(mat, -L / 2 - 0.05, L / 2 + 0.05, y0, y1, -th / 2, th / 2, c, "xXzZ" + ("" if cop else "Y"))
            if cop:
                bx(MA, -L / 2 - 0.1, L / 2 + 0.1, y1, y1 + 0.2, -th / 2 - 0.12, th / 2 + 0.12, LIGHT, "xXzZYy")
            if mer:
                merlons(MA, -L / 2, L / 2, y1 + 0.2, mer, 0.9, 0.6, 0.45, LIGHT, th / 2)


def courts():
    U, B_ = DATA["upper"], DATA["lower"]
    deck("empedrado", U, UP, PAVING); deck("empedrado", B_, LOW, PAVING); deck("empedrado", [(8, -36), (24, -36), (24, -22), (8, -22)], LOW - 0.06, PAVING)
    for a, b, L in sides(U):
        with side(a, b):
            if not all(hidden(a, b, L, u, -1, U) for u in (-L / 2 + 0.1, 0, L / 2 - 0.1)):
                rect("mamposteria", -L / 2, L / 2, -12.0, UP, RUBBLE)
                if L > 1.5 and max(a[1], b[1]) < -20:                                        # the retaining wall of the never-built keep
                    for u in np.linspace(-L / 2 + 0.4, L / 2 - 0.4, max(2, int(L / 2.6))):
                        bx("mamposteria", u - 0.35, u + 0.35, LOW, UP - 0.6, 0, 0.4, np.array(RUBBLE) * 1.1, "xXZY")
                    balustrade(MA, -L / 2, L / 2, UP, 1.0, LIGHT, 0.0, 1.3, 0.25)
    T = [(-3.45, 6.0), (8.02, 6.0), (8.02, 23.3), (-3.45, 23.3)]
    # the grand stair up to the Palas along the gallery
    for i in range(14):
        bx(MA, -6.9, -3.5, -0.3, 0.3 * (i + 1), 5.5 + i * 0.75, 23.3, SHADE if i % 2 else LIGHT, "Xz"); bx(MA, -6.9, -3.5, 0.3 * i, 0.3 * (i + 1), 5.5 + i * 0.75, 6.25 + i * 0.75, LIGHT, "Y")
    bx(MA, -6.9, -3.5, 4.0, 4.2, 16.0, 23.3, LIGHT, "Y")
    lines([(-3.3, 23.3), (-3.3, 15.8)], 0, 5.1, 0.35, LIME_Y)
    for i in range(12):                                                                      # the stair between the courtyards
        bx(MA, 23.4, 28.0, -12.0, UP - 0.5 * i, -22.7 - 1.13 * i, -21.6 - 1.13 * i, LIGHT if i % 2 else SHADE, "xXzY")
    lines(DATA["curtain"][::-1] if DATA["curtain"][0][1] > DATA["curtain"][-1][1] else DATA["curtain"], -16.0, LOW + 1.6, 0.9, LIME, mer=0.8)
    lines(DATA["w3"], LOW - 1, LOW + 2.2, 0.6, LIME)
    # the round forecourt with the drive
    c = [(5.0 + 10.5 * math.cos(t), -57.0 - 9.0 * math.sin(t)) for t in np.linspace(0, math.pi, 13)]
    deck("empedrado", c, LOW - 0.05, np.array(PAVING) * 0.85)
    lines(c, -20.0, LOW + 0.9, 0.6, RUBBLE, "mamposteria")


# ── The crag ────────────────────────────────────────────────────────────────
TOP = [(-8, 85), (19, 80), (15.5, 60), (14.5, 42), (18.5, 31), (25, 26), (27, 8), (25, -4.5), (31, -7), (34, -16), (34, -50), (27, -60), (16.5, -65), (5, -68), (-7, -65), (-19, -59),
       (-19, -22), (-22.5, -4), (-22.5, 13), (-17.5, 24), (-16, 44), (-17.5, 56), (-18, 66), (-12, 72)]


GROUND = terrain_height("Q4152")


def rock():
    P = TOP if ring_area(TOP) > 0 else TOP[::-1]
    top = []
    for a, b in zip(P, P[1:] + P[:1]):
        n = max(1, int(math.dist(a, b) / 2.2))
        top += [tuple(np.array(a) + (np.array(b) - a) * i / n) for i in range(n)]
    RG = [(0.0, -8.0), (0.9, -10.5), (2.4, -15.0), (4.4, -21.0), (7.0, -28.0), (10.0, -35.0), (13.0, -42.0)]
    n = len(top)
    T = np.array(top)
    t = np.roll(T, -1, 0) - np.roll(T, 1, 0)
    N = np.stack([t[:, 1], -t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]
    V, F, C = [], [], []
    for k, (d, y) in enumerate(RG):
        O = T + N * d
        q = np.stack([O[:, 0], np.full(n, y), O[:, 1]], 1)
        j = (fbm(q, 0.10, 11 + k, 3) - 0.5) * (0 if k == 0 else 3.2)
        jy = (fbm(q, 0.13, 31 + k, 2) - 0.5) * (0 if k == 0 else 3.0)
        g = fbm(q, 0.12, 5, 3)
        for i in range(n):
            V.append((O[i, 0] + N[i, 0] * j[i], y + jy[i], O[i, 1] + N[i, 1] * j[i]))
            south = O[i, 0] > 8 and O[i, 1] > -12
            C.append(GRASS if g[i] > (0.56 if south else 0.40) else (ROCK if g[i] > 0.42 else ROCK_D))
    # where a column reaches the real slope it stops flaring and goes straight down: with the foot of the rock spread
    # under the ground, Offlined hid the terrain over it and a ditch was left all round
    V = np.array(V)
    Q = V.reshape(len(RG), n, 3)
    gap = Q[:, :, 1] - (np.asarray(GROUND(Q[:, :, 0], Q[:, :, 2]), float) - 0.8)
    for i in range(n):
        k = next((k for k in range(len(RG)) if gap[k, i] < 0), None)
        if k is None:
            continue
        if k > 0:
            f = gap[k - 1, i] / (gap[k - 1, i] - gap[k, i])
            Q[k, i] = Q[k - 1, i] + (Q[k, i] - Q[k - 1, i]) * max(f, 0.05)
        for h in range(k + 1, len(RG)):
            Q[h, i] = Q[k, i] - (0, 0.8 * (h - k), 0)
    for k in range(len(RG) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            F += [(a, a + n, b + n), (a, b + n, b)]
    m = Mesh(np.array(V), np.array(F), np.array(C))
    tr = m.v[m.f]
    nn = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
    out = np.stack([N[:, 0], np.full(n, 0.4), N[:, 1]], 1)[m.f[:, 0] % n]
    fl = (nn * out).sum(1) < 0
    m.f[fl] = m.f[fl][:, ::-1]
    mesh("rock", m); deck("rock", top, -8.0, GRASS)


def main():
    volumes()
    for f in (palas, stair_tower, south_tower, knights_house, square_tower, kemenate, gatehouse, courts, rock):
        f()
    save("Q4152", footprint=offset(TOP if ring_area(TOP) > 0 else TOP[::-1], 3.0), freq=0.09)


if __name__ == "__main__":
    main()
