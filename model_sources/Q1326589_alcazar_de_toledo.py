"""
Alcázar de Toledo (Q1326589), Toledo — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the fortress-palace on the highest point of Toledo, rebuilt for Charles V from 1535: the north façade
and the courtyard by Alonso de Covarrubias (with Francisco de Villalpando, the staircase), the south façade by Juan
de Herrera (1570s), the east façade with its medieval round turrets; burnt in 1710, 1810 and 1887, destroyed in the
siege of 1936 and rebuilt as it was (1939–1961). Today the Museo del Ejército (whose modern building, 2010, is a
separate building north and east of it and is not included). Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 83998985 (6506 m², the four corner towers and the ranges as building:parts), in model x/z for
  heading 1.6° (python tools/osm.py way 83998985 --heading 1.6): the main body 68 × 89.5 m between the façades, the
  four towers (ways 1173930253–56, about 12 × 12 m, 48 m with their slate roofs, the needles 60 m: ways 1552714420,
  1552714601–03), the courtyard (way 194447882, 30.5 × 38.8 m, paved), the ranges round it (way 1552568908), the
  staircase range (way 1552568907) and the south range (way 1552568906), the three round turrets of the east façade
  (ways 1552710873–75).
- What is modelled: the north front by Covarrubias (rusticated top storey with arched windows, balustrade and pyramids,
  pedimented windows with balconies, the portal with the imperial arms and the kings of arms), the south front by
  Herrera (brick panels between banded piers), the masonry west and east fronts, the crenellated walk on arches
  between the round turrets of the east side, the four towers with their slate roofs, lanterns and needles, and the
  courtyard with its two floors of arches and its terrace. Not modelled: the building of the Museo del Ejército (2010).
- Heights above the north esplanade, read on Wikimedia Commons photographs scaled with the OSM widths and checked with
  the building heights of the IGN (mdsn_e025, LiDAR), ±0.5–1 m: eaves 27.4 m (north cornice 25.6 m), ridge 30.5 m,
  terrace of the courtyard 20.5 m, tower eaves 33 m, foot of the lanterns 40.5 m, tip of the needles 56 m. The heights of
  the two floors of the courtyard are estimated.
- PNOA orthophoto (IGN): the esplanade in front of the north façade, the walk between the west towers above the
  Cuesta de Carlos V, the terrace on the east side (car park) above the gardens, the street along the south façade.
- Terrain: IGN MDT05. y = 0 is the north esplanade and the courtyard (ground_at, about 546.5 m); the ground falls to
  about −8 m on the west (Cuesta de Carlos V), −10 m on the south (Cuesta de los Capuchinos) and −10.5 to −13 m on the
  east (car park and gardens): every wall goes down to 1.5 m below the real ground under it.

Axes (docs/MODEL_SPEC.md): +Y up, the north façade faces +Z (heading 1.6°), +X points to 271.6° (west), origin at the
centroid of the OSM outline (in the courtyard).

    python model_sources/Q1326589_alcazar_de_toledo.py   -> models/Q1326589/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403

ST, RB, BR, TE, SL, GL = "sillares", "mamposteria", "ladrillo", "teja", "pizarra", "glass"
ASH = (0.80, 0.765, 0.70)                 # pale limestone and granite
LIGHT = (0.86, 0.83, 0.765)
SHADE = (0.66, 0.63, 0.575)
RUB = (0.70, 0.61, 0.505)                 # Toledo masonry
BRICK = (0.665, 0.43, 0.335)
TILE, TILE_D = (0.60, 0.42, 0.33), (0.54, 0.38, 0.30)
SLATE, SLATE_L = (0.27, 0.285, 0.315), (0.34, 0.355, 0.385)
LEAD = (0.47, 0.48, 0.49)
GLASS, DARK, WOOD = (0.13, 0.14, 0.16), (0.07, 0.07, 0.075), (0.25, 0.16, 0.10)
IRON, PAVE, BRONZE = (0.08, 0.08, 0.09), (0.74, 0.72, 0.67), (0.28, 0.25, 0.20)

# ── OpenStreetMap (osm.py way 83998985 --heading 1.6), model metres ──────────
T_NE = [(-27.94, 43.84), (-27.94, 40.66), (-34.02, 40.60), (-36.42, 40.55), (-40.34, 40.45), (-40.35, 52.21), (-29.16, 52.22), (-27.94, 52.22)]
T_NW = [(34.31, 41.14), (28.32, 41.20), (28.46, 43.89), (28.45, 48.52), (28.45, 52.00), (32.49, 52.00), (39.75, 52.01), (39.64, 48.10), (39.52, 40.99)]
T_SE = [(-33.13, -34.73), (-27.47, -34.55), (-27.02, -45.79), (-26.97, -47.01), (-38.96, -47.45), (-39.47, -35.00), (-35.84, -34.84)]
T_SW = [(25.30, -45.47), (25.12, -33.25), (27.95, -33.10), (34.12, -33.05), (34.63, -33.07), (38.83, -33.07), (39.06, -46.19), (25.36, -46.36)]
TOWERS = [T_NE, T_NW, T_SE, T_SW]
CUBO_N = [(-33.96, 35.62), (-35.48, 36.00), (-36.64, 37.13), (-37.09, 38.70), (-36.68, 40.28), (-36.42, 40.55), (-34.02, 40.60)]
CUBO_S = [(-33.19, -30.05), (-33.13, -34.73), (-35.84, -34.84), (-35.90, -34.79), (-36.34, -33.22), (-35.94, -31.64), (-34.80, -30.48), (-33.23, -30.05)]
CUBO_M = [(-33.65, 8.91), (-33.57, 2.65), (-35.15, 3.05), (-36.31, 4.19), (-36.76, 5.75), (-36.35, 7.32), (-35.22, 8.48)]
BODY = [(-33.13, -45.75), (25.30, -45.47), (34.55, -45.40), (34.31, 43.89), (-27.94, 43.84), (-33.98, 43.84)]
COURT = [(15.80, -13.90), (15.60, 24.85), (-14.95, 24.75), (-14.35, -14.20)]          # the open courtyard
GAL = [(21.16, -18.81), (20.30, 29.87), (-20.12, 29.55), (-19.09, -19.24)]            # outer edge of its galleries

XW, XE, ZN, ZS = 34.4, -33.6, 43.87, -45.6           # the four fronts
EAVES, RIDGE, CORN, TOWER, WALK = 27.4, 30.5, 25.6, 33.0, 11.4
DEEP = -15.0                                          # walls go down under the real ground


# ── Pieces ───────────────────────────────────────────────────────────────────
def rop(u, w, y0, y1, r=0.0):
    return op(u, w, y0, y1, r)


def frame(o, ped=0.0, sill=True, t=0.28, d=0.5, mat=ST, pane=GLASS, c=LIGHT, w0=0.0):
    """Jambs, glass, moulding, sill and (ped) a pediment that high."""
    recess(ST, o, d, SHADE, pane, w0, 1.0, True, GL, n=3)
    u, w, y0, y1, r = o
    if r < 0.01:
        for s in (-1, 1):
            rect(ST, u + s * (w / 2 + t / 2) - t / 2, u + s * (w / 2 + t / 2) + t / 2, y0, y1 + t, c, w0 + 0.06)
        rect(ST, u - w / 2, u + w / 2, y1, y1 + t, c, w0 + 0.06)
    else:
        band(ST, o, t, c, w0 + 0.06, n=3)
    if sill:
        bx(ST, u - w / 2 - t, u + w / 2 + t, y0 - 0.22, y0, w0, w0 + 0.22, c, "xXZYy")
    rect("steel", u - 0.05, u + 0.05, y0, y1 - (0.05 if r else 0), (0.34, 0.32, 0.29), w0 - d + 0.05)
    if ped:
        k = w / 2 + t + 0.3
        bx(ST, u - k, u + k, y1 + t, y1 + t + 0.22, w0, w0 + 0.35, c, "xXZYy")
        slab(ST, [(u - k, y1 + t + 0.22), (u + k, y1 + t + 0.22), (u, y1 + t + 0.22 + ped)], w0, w0 + 0.3, c, back=False, skip=(0,))


def balcony(u, w, y, w0=0.0, d=0.85):
    bx(ST, u - w / 2, u + w / 2, y - 0.25, y, w0, w0 + d, LIGHT, "xXZYy")
    for a, b, z0, z1, f in ((-w / 2, w / 2, d - 0.09, d - 0.03, "zZY"), (-w / 2, -w / 2 + 0.06, 0, d, "xXY"), (w / 2 - 0.06, w / 2, 0, d, "xXY")):
        bx("hierro", u + a, u + b, y + 0.92, y + 1.0, w0 + z0, w0 + z1, IRON, f)
    n = max(4, int(w / 0.34))
    for i in range(n + 1):
        x = u - w / 2 + 0.03 + (w - 0.06) * i / n
        bx("hierro", x - 0.025, x + 0.025, y, y + 0.92, w0 + d - 0.08, w0 + d - 0.04, IRON, "zZ")


def pilaster(u, y0, y1, w=0.55, d=0.2, c=LIGHT, w0=0.0):
    bx(ST, u - w / 2, u + w / 2, y0, y1, w0, w0 + d, c, "xXZ")
    for a, b in ((y0, y0 + 0.3), (y1 - 0.35, y1)):
        bx(ST, u - w / 2 - 0.1, u + w / 2 + 0.1, a, b, w0, w0 + d + 0.1, c, "xXZYy")


def shield(u, y, s, w0=0.0):
    pts = [(u + 0.42 * s * math.sin(t), y - 0.62 * s * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 11)[:-1]]
    slab(ST, pts, w0, w0 + 0.16, LIGHT, back=False)


# ── The north front (Covarrubias) ────────────────────────────────────────────
def north():
    a, b = (-27.95, ZN), (28.45, ZN)
    with side(a, b):
        H = (b[0] - a[0]) / 2
        P = 2 * H / 9
        ax = [(i - 4) * P for i in range(9)]
        bay = [u for i, u in enumerate(ax) if i != 4]
        low = [rop(u, 1.8, 3.5, 6.5) for u in bay]
        gate = rop(0.0, 3.0, 0.0, 5.9, 1.5)
        wall(ST, -H, H, 0.0, 10.4, ASH, 0.0, low + [gate], n=6)
        rect(ST, -H, H, DEEP, 0.0, SHADE)
        mid = [rop(u, 1.6, 12.0, 15.0) for u in bay]
        wall(ST, -H, H, 10.4, 19.0, ASH, 0.0, mid)
        top = [rop(u, 1.75, 21.3, 24.1, 0.875) for u in ax]
        wall(ST, -H, H, 19.0, CORN, SHADE, 0.0, top, n=3)
        for o in low:
            frame(o)
            shield(o[0], 7.75, 1.3)
            for y in np.arange(3.9, 6.4, 0.5):                        # the grilles
                rect("hierro", o[0] - 0.9, o[0] + 0.9, y, y + 0.05, IRON, -0.12)
            for x in np.linspace(-0.6, 0.6, 4):
                rect("hierro", o[0] + x - 0.03, o[0] + x + 0.03, 3.5, 6.5, IRON, -0.11)
        for o in mid:
            frame(o, 1.0, sill=False)
            balcony(o[0], 2.9, 12.0)
        for o in top:
            frame(o, sill=False, t=0.25)
            u = o[0]
            balustrade(ST, u - 0.87, u + 0.87, 21.0, 1.0, LIGHT, 0.12, 0.35, 0.14)
            for s in (-1.55, 1.55):
                pilaster(u + s, 19.5, 25.0, 0.4, 0.28)
        for i in range(8):
            u = (ax[i] + ax[i + 1]) / 2
            shield(u, 22.9, 1.25)
            for y in (20.2, 21.2, 22.2, 23.2, 24.2):                  # rustication of the top storey
                for s in (-1, 1):
                    rect(ST, u + s * 1.15 - 0.38, u + s * 1.15 + 0.38, y, y + 0.5, ASH, 0.07)
        cornice(ST, -H, H, 10.2, 0.75, 0.45, LIGHT)
        cornice(ST, -H, H, 18.6, 0.95, 0.75, LIGHT)
        cornice(ST, -H, H, 25.0, 0.6, 0.6, LIGHT)
        balustrade(ST, -H, H, CORN, 1.0, LIGHT, 0.45, 0.8, 0.2)
        for i in range(18):
            u = -H + (i + 0.5) * P / 2
            bx(ST, u - 0.24, u + 0.24, CORN, CORN + 1.1, 0.12, 0.6, LIGHT, "xXzZ")
            prism(ST, 0.24, 0.0, CORN + 1.1, CORN + 2.5, LIGHT, 4, u, 0.36)
        # the portal
        recess(ST, gate, 1.2, SHADE, DARK, 0.0, 1.0, True, "madera", n=6)
        rect("madera", -1.5, 0.0, 0.0, 4.4, WOOD, -0.5)
        band(ST, gate, 1.1, LIGHT, 0.12, n=6)
        for s in (-1, 1):
            u = s * 3.45
            bx(ST, u - 0.75, u + 0.75, 0.0, 3.0, 0.0, 1.25, LIGHT, "xXZY")
            prism(ST, 0.46, 0.40, 3.0, 8.0, LIGHT, 10, u, 0.68)
            bx(ST, u - 0.6, u + 0.6, 8.0, 8.5, 0.0, 1.25, LIGHT, "xXZYy")
            bx(ST, u - 0.7, u + 0.7, 8.5, 10.95, 0.0, 1.3, LIGHT, "xXZYy")
            disc(ST, s * 2.35, 6.9, 0.5, (0.72, 0.52, 0.43), 0.14, 10)
            lat(ST, [(0.45, 10.95), (0.5, 11.9), (0.36, 13.0), (0.52, 14.2), (0.2, 14.7), (0.27, 15.1), (0.0, 15.5)], LIGHT, 8, u, 0.66)
            prism(ST, 0.09, 0.09, 10.95, 15.0, LIGHT, 5, u - s * 0.85, 0.6)
        bx(ST, -2.4, 2.4, 10.95, 16.5, 0.0, 0.25, LIGHT, "xXZY")
        for s in (-1, 1):
            pilaster(s * 2.1, 10.95, 16.4, 0.5, 0.3, w0=0.25)
        slab(ST, [(1.45 * math.cos(t), 13.7 + 2.2 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)[:-1]], 0.25, 0.5, SHADE, back=False)
        shield(0.0, 13.7, 2.1, 0.5)
        bx(ST, -2.8, 2.8, 16.5, 17.0, 0.0, 0.75, LIGHT, "xXZYy")
        slab(ST, [(-2.8, 17.0), (2.8, 17.0), (0.0, 18.4)], 0.0, 0.65, LIGHT, back=False, skip=(0,))


# ── The south front (Herrera) ────────────────────────────────────────────────
def south():
    with side((25.35, ZS), (-27.0, ZS)):
        H = (25.35 + 27.0) / 2
        P = 2 * H / 10
        ax = [(i - 4.5) * P for i in range(10)]
        base = [(-6.2, -3.9), (-1.6, 0.4), (3.2, 5.1), (7.2, 9.0)]
        wall(BR, -H, H, -8.0, 11.2, BRICK, 0.0, [rop(u, 1.35, a, b) for u in ax for a, b in base])
        rect(ST, -H, H, DEEP, -8.0, SHADE, 0.12)
        up(ST, [(-H, -8.0, 0.12), (H, -8.0, 0.12), (H, -8.0, 0.0), (-H, -8.0, 0.0)], SHADE)
        noble = [rop(u, 1.65, 11.75, 14.8) for u in ax]
        small = [rop(u, 1.35, 16.9, 18.7) for u in ax]
        wall(BR, -H, H, 11.2, 19.6, BRICK, 0.0, noble + small)
        gal = [rop(u, 1.6, 21.9, 24.4, 0.8) for u in ax]
        wall(ST, -H, H, 19.6, CORN, ASH, 0.0, gal, n=3)
        rect(BR, -H, H, CORN, 27.0, (0.76, 0.60, 0.52), 0.0)
        for u in ax:
            for a, b in base:
                frame(rop(u, 1.35, a, b), t=0.24)
            frame(rop(u, 1.65, 11.75, 14.8), t=0.3, sill=False)
            balcony(u, 2.5, 11.7, 0.0, 0.6)
            frame(rop(u, 1.35, 16.9, 18.7), t=0.3)
            frame(rop(u, 1.6, 21.9, 24.4, 0.8), t=0.26)
            for s in (-1, 1):
                rect(BR, u + s * 1.55 - 0.3, u + s * 1.55 + 0.3, 21.9, 24.4, BRICK, 0.05)
        for i in range(11):
            u = -H + i * P
            u = min(max(u, -H + 0.45), H - 0.45)
            y = -8.0
            while y < 10.9:                                          # banded piers of the lower storeys
                bx(ST, u - 0.7, u + 0.7, y, y + 0.72, 0.0, 0.26, LIGHT, "xXZYy")
                bx(ST, u - 0.42, u + 0.42, y + 0.72, y + 1.2, 0.0, 0.14, ASH, "xXZ")
                y += 1.2
            pilaster(u, 11.8, 19.6, 0.8, 0.25)
            pilaster(u, 21.4, 25.0, 0.6, 0.25)
        for y, h, d in ((5.9, 0.4, 0.2), (10.95, 0.55, 0.4), (19.6, 0.6, 0.4), (21.0, 0.4, 0.3), (25.0, 0.6, 0.6), (26.95, 0.45, 0.6)):
            cornice(ST, -H, H, y, h, d, LIGHT)


# ── West and east fronts: masonry ────────────────────────────────────────────
def west():
    a, b = (XW, 41.0), (XW, -33.1)
    with side(a, b):
        H = 74.1 / 2
        U = lambda px: (px - 1480.5) / 9.45                             # noqa: E731  (read on a photograph)
        big = [U(p) for p in (1180, 1308, 1436, 1536, 1655, 1778)]
        tiny = [U(p) for p in (1180, 1245, 1308, 1372, 1436, 1487, 1536, 1597, 1655, 1716, 1778)]
        wall(RB, -H, H, 0.0, 10.4, RUB, 0.0, [rop(u, 1.5, 4.2, 6.7) for u in big])
        rect(ST, -H, H, DEEP, 0.0, SHADE, 0.1)
        wall(RB, -H, H, 10.4, 19.0, RUB, 0.0, [rop(u, 1.0, 11.2, 12.4) for u in tiny] + [rop(u, 1.5, 13.8, 16.5) for u in big])
        ro = [U(1180 + 33.2 * i) for i in range(19)]
        wall(RB, -H, H, 19.0, 25.0, RUB, 0.0, [rop(u, 1.15, 21.6, 23.2) for u in ro])
        rect(RB, -H, H, 25.0, 27.0, RUB)
        for u in big:
            frame(rop(u, 1.5, 4.2, 6.7), 0.8)
            frame(rop(u, 1.5, 13.8, 16.5), 0.8)
        for u in tiny:
            frame(rop(u, 1.0, 11.2, 12.4), t=0.2)
        for u in ro:
            frame(rop(u, 1.15, 21.6, 23.2), t=0.24)
        cornice(ST, -H, H, 24.9, 0.5, 0.35, LIGHT)
        cornice(ST, -H, H, 26.85, 0.55, 0.65, LIGHT)
        for i in range(27):                                          # brackets under the eaves
            u = -H + 1.3 + i * (2 * H - 2.6) / 26
            bx(ST, u - 0.14, u + 0.14, 25.4, 26.9, 0.0, 0.3, ASH, "xXZ")


def east():
    a, b = (XE, -34.7), (XE, 40.5)
    with side(a, b):
        H = 75.2 / 2
        ax = [-H + 5.2 + i * (2 * H - 9.5) / 8 for i in range(9)]
        wall(RB, -H, H, DEEP, WALK, RUB, 0.0, [rop(u, 1.2, 4.6, 6.6) for u in ax] + [rop(u, 0.9, -2.2, -0.8) for u in ax])
        wall(RB, -H, H, WALK, 27.0, RUB, 0.0, [rop(u, 1.4, 12.4, 14.6) for u in ax] + [rop(u, 1.6, 18.2, 21.6) for u in ax])
        for u in ax:
            frame(rop(u, 1.2, 4.6, 6.6))
            frame(rop(u, 0.9, -2.2, -0.8), t=0.2)
            frame(rop(u, 1.4, 12.4, 14.6), 0.8)
            frame(rop(u, 1.6, 18.2, 21.6), 0.9, sill=False)
            balcony(u, 2.3, 18.1, 0.0, 0.6)
        for i in range(10):                                           # thin vertical strips between the windows
            u = min(max(ax[0] - (ax[1] - ax[0]) / 2 + i * (ax[1] - ax[0]), -H + 0.4), H - 0.4)
            rect(ST, u - 0.14, u + 0.14, WALK, 26.2, LIGHT, 0.06)
        cornice(ST, -H, H, 26.0, 1.0, 0.7, LIGHT)
        # the crenellated walk on its row of small arches
        d, n = 1.7, 40
        u0, u1 = -H + 2.8, H - 3.0
        g = (u1 - u0) / n
        up(ST, [(u0, WALK, 0.0), (u1, WALK, 0.0), (u1, WALK, d), (u0, WALK, d)], PAVE)
        for i in range(n):
            u = u0 + (i + 0.5) * g
            arc = [(u + 0.38 * g * math.cos(t), 9.5 + 0.38 * g * math.sin(t)) for t in np.linspace(0, math.pi, 7)]
            flat(ST, [(u - g / 2, 9.5)] + arc[::-1] + [(u + g / 2, 9.5), (u + g / 2, 10.6), (u - g / 2, 10.6)], ASH, d)
            for (x0, y0), (x1, y1) in zip(arc, arc[1:]):
                add(ST, [(x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, d), (x0, y0, d)], SHADE, (0, -1, 0))
            for s in (-1, 1):                                         # the corbels, three courses
                add(ST, [(u + s * 0.38 * g, 9.5, d), (u + s * 0.38 * g, 9.5, 0), (u + s * 0.38 * g, 7.9, 0)], SHADE, (-s, 0, 0))
            c = u - g / 2
            add(ST, [(c - 0.12 * g, 7.9, 0), (c + 0.12 * g, 7.9, 0), (c + 0.12 * g, 9.5, d), (c - 0.12 * g, 9.5, d)], ASH, (0, -1, 1))
        rect(BR, u0, u1, 10.6, WALK + 0.55, BRICK, d)
        with at(180):
            rect(BR, -u1, -u0, WALK, WALK + 0.55, BRICK, -(d - 0.4))
        merlons(BR, u0, u1, WALK + 0.55, 0.75, 0.95, 0.75, 0.4, BRICK, d, 0.25)
    for R, top in ((CUBO_N, WALK + 0.3), (CUBO_S, WALK + 0.3), (CUBO_M, 1.4)):
        x, z = {id(CUBO_N): (-34.0, 38.3), id(CUBO_S): (-33.3, -32.4), id(CUBO_M): (-33.6, 5.8)}[id(R)]
        r = 3.2
        prism(RB, r, r, DEEP, top - 0.6, RUB, 14, x, z, "")
        prism(ST, r + 0.25, r + 0.25, top - 0.6, top, ASH, 14, x, z, "tb")
        for i in range(14):
            with at(360 / 14 * i, x, z):
                bx(BR, -0.42, 0.42, top, top + 0.9, r - 0.2, r + 0.22, BRICK, "xXzZY")


# ── The towers ───────────────────────────────────────────────────────────────
def tower(cx, cz, w, d, north):
    hw, hd = w / 2, d / 2
    for k, (ang, L, off) in enumerate(((0, w, hd), (90, d, hw), (180, w, hd), (270, d, hw))):
        with at(ang, cx, cz):
            h = L / 2
            if north:
                a, b = rop(0.0, 1.5, 3.6, 6.4), rop(0.0, 1.5, 15.4, 18.4)
                q = 1.9                                              # quoins of ashlar, masonry between
                wall(RB, -h + q, h - q, 0.0, CORN, RUB, off, [a, b])
                rect(RB, -h + q, h - q, DEEP, 0.0, RUB, off)
                for s in (-1, 1):
                    rect(ST, s * h - (q if s > 0 else 0), s * h + (0 if s > 0 else q), DEEP, CORN, LIGHT, off)
                frame(a, 0.9, w0=off)
                frame(b, 0.9, sill=False, w0=off)
                balcony(0.0, 2.3, 15.4, off, 0.6)
                pair = [rop(s * 2.1, 1.25, 27.4, 29.9, 0.62) for s in (-1, 1)]
                wall(ST, -h, h, CORN, TOWER, ASH, off, pair, n=3)
                for o in pair:
                    frame(o, w0=off, t=0.22)
                cornice(ST, -h, h, CORN - 0.2, 0.5, 0.25, LIGHT, off, True)
            else:
                W = [(3.2, 5.5, 0.9, 0), (12.3, 14.8, 0.9, 0), (20.2, 23.8, 0, 1), (26.1, 29.5, 0, 1)]
                ops = [rop(0.0, 1.5, y0, y1) for y0, y1, _, _ in W]
                wall(ST, -h, h, 0.0, TOWER, ASH, off, ops)
                rect(ST, -h, h, DEEP, 0.0, ASH, off)
                for o, (y0, y1, p, bal) in zip(ops, W):
                    frame(o, p, w0=off, sill=not bal)
                    if bal:
                        balcony(0.0, 2.2, y0, off, 0.5)
                for y in (-6.5, 1.0, 9.6, 18.4, CORN):
                    cornice(ST, -h, h, y, 0.45, 0.25, LIGHT, off, True)
            cornice(ST, -h, h, TOWER - 0.9, 1.0, 0.75, LIGHT, off, True)
            n = 14
            for i in range(n):                                        # brackets of the cornice
                u = -h + (i + 0.5) * L / n
                bx(ST, u - 0.13, u + 0.13, TOWER - 1.2, TOWER - 0.55, off, off + 0.4, LIGHT, "xXZy")
    # slate: a pyramid a little hollow, four dormers, the lantern, the bulb and the needle
    P = [(hw + 0.8, hd + 0.8, TOWER + 0.1), (hw * 0.62, hd * 0.62, 35.9), (hw * 0.36, hd * 0.36, 38.7), (1.75, 1.75, 40.5)]
    for (a, b, y), (a1, b1, y1) in zip(P, P[1:]):
        for s in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            q = [(-1, 1), (1, 1)] if s[0] == 0 else [(1, 1), (1, -1)]
            if s in ((0, -1), (-1, 0)):
                q = [(-i, -j) for i, j in q]
            up(SL, [(cx + q[0][0] * a, y, cz + q[0][1] * b), (cx + q[1][0] * a, y, cz + q[1][1] * b),
                    (cx + q[1][0] * a1, y1, cz + q[1][1] * b1), (cx + q[0][0] * a1, y1, cz + q[0][1] * b1)], SLATE)
    for i, off in enumerate((hd, hw, hd, hw)):
        with at(90 * i, cx, cz):
            z = off * 0.80
            bx(SL, -0.75, 0.75, 34.0, 35.9, z - 2.4, z, SLATE_L, "xXZ")
            rect(GL, -0.4, 0.4, 34.5, 35.6, GLASS, z + 0.03)
            for s in (-1, 1):
                up(SL, [(s * 1.0, 35.8, z + 0.3), (0, 36.7, z + 0.3), (0, 36.7, z - 2.6), (s * 1.0, 35.8, z - 2.6)], SLATE)
            flat(SL, [(-0.95, 35.8), (0.95, 35.8), (0, 36.65)], SLATE_L, z + 0.25)
            prism(SL, 0.08, 0.02, 36.6, 37.5, SLATE_L, 4, 0, z)
    for i in range(4):
        with at(45 + 90 * i, cx, cz):
            r = math.hypot(hw, hd) + 0.6
            lat(SL, [(0.0, 33.1), (0.26, 33.4), (0.0, 34.0)], SLATE_L, 5, 0, r)
    prism(SL, 2.0, 2.0, 40.4, 40.9, SLATE_L, 8, cx, cz, "tb")
    prism(SL, 1.35, 1.35, 40.9, 44.0, SLATE, 8, cx, cz, "")
    for i in range(8):
        with at(45 * i, cx, cz):
            rect(GL, -0.32, 0.32, 41.6, 43.4, GLASS, 1.38)
            bx(SL, -0.32, 0.32, 41.5, 41.62, 1.35, 1.6, SLATE_L, "xXZY")
        with at(45 * i + 22.5, cx, cz):
            prism(SL, 0.13, 0.13, 40.9, 44.0, SLATE_L, 4, 0, 1.6, "")
            prism(SL, 0.12, 0.0, 44.6, 45.5, SLATE_L, 4, 0, 1.75, "")
    prism(SL, 1.9, 1.9, 44.0, 44.6, SLATE_L, 8, cx, cz, "tb")
    lat(SL, [(1.5, 44.6), (1.25, 45.2), (0.65, 45.8), (0.6, 46.1), (0.95, 46.5), (0.62, 46.9), (0.42, 48.6), (0.2, 51.6), (0.09, 52.6)], SLATE, 8, cx, cz)
    for y, r in ((51.2, 0.34), (52.6, 0.26), (53.6, 0.18)):
        lat(SL, [(0.0, y - r), (r, y), (0.0, y + r)], SLATE_L, 7, cx, cz)
    prism("hierro", 0.04, 0.015, 52.6, 56.0, IRON, 4, cx, cz)
    bx("hierro", cx, cx + 0.8, 54.4, 54.75, cz - 0.01, cz + 0.01, IRON, "zZ")


def towers():
    for R, n in ((T_NE, True), (T_NW, True), (T_SE, False), (T_SW, False)):
        x, z = [p[0] for p in R], [p[1] for p in R]
        tower((min(x) + max(x)) / 2, (min(z) + max(z)) / 2, max(x) - min(x), max(z) - min(z), n)


# ── Roofs of the four ranges ─────────────────────────────────────────────────
IX0, IX1, IZ0, IZ1 = -20.1, 21.0, -28.5, 29.7                          # inner eaves
RX0, RX1, RZ0, RZ1 = -26.8, 27.7, -37.0, 36.9                          # ridges


def roofs():
    o = 0.65
    x0, x1, z0, z1 = XE - o, XW + o, ZS - o, ZN - 0.35
    e, r, i, n = EAVES, RIDGE, 25.6, CORN + 0.1
    up(TE, [(x0, e, z0), (x1, e, z0), (RX1, r, RZ0), (RX0, r, RZ0)], TILE)
    up(TE, [(x0, n, z1), (x1, n, z1), (RX1, r, RZ1), (RX0, r, RZ1)], TILE)
    up(TE, [(x0, e, z0), (x0, e, 41.5), (RX0, r, RZ1), (RX0, r, RZ0)], TILE)
    up(TE, [(x1, e, z0), (x1, e, 41.5), (RX1, r, RZ1), (RX1, r, RZ0)], TILE)
    up(TE, [(IX0, i, IZ0), (IX1, i, IZ0), (RX1, r, RZ0), (RX0, r, RZ0)], TILE_D)
    up(TE, [(IX0, i, IZ1), (IX1, i, IZ1), (RX1, r, RZ1), (RX0, r, RZ1)], TILE_D)
    up(TE, [(IX0, i, IZ0), (IX0, i, IZ1), (RX0, r, RZ1), (RX0, r, RZ0)], TILE_D)
    up(TE, [(IX1, i, IZ0), (IX1, i, IZ1), (RX1, r, RZ1), (RX1, r, RZ0)], TILE_D)
    for a, b in (((RX0, RZ0), (RX1, RZ0)), ((RX0, RZ1), (RX1, RZ1)), ((RX0, RZ0), (RX0, RZ1)), ((RX1, RZ0), (RX1, RZ1))):
        with side(a, b):
            L = math.dist(a, b) / 2
            bx(TE, -L, L, r - 0.1, r + 0.16, -0.17, 0.17, TILE_D, "zZY")
    # the staircase range: a lead roof with its skylight, down to the terrace
    up("lead", [(IX0, i - 0.1, IZ0), (IX1, i - 0.1, IZ0), (IX1, 21.6, -17.6), (IX0, 21.6, -17.6)], LEAD)
    with side((IX0, -17.6), (IX1, -17.6)):
        rect(ST, -20.6, 20.6, TERR, 21.6, ASH)
    for k in range(1, 20):
        x = IX0 + k * (IX1 - IX0) / 20
        up("lead", [(x - 0.06, i - 0.03, IZ0), (x + 0.06, i - 0.03, IZ0), (x + 0.06, 21.67, -17.6), (x - 0.06, 21.67, -17.6)], (0.40, 0.41, 0.42))
    bx(GL, -5.0, 7.5, 25.0, 26.6, -29.6, -26.6, (0.66, 0.70, 0.72), "xXzZY")


# ── The courtyard ────────────────────────────────────────────────────────────
F1, TERR = 9.8, 20.5


def court():
    deck("empedrado", COURT, 0.12, PAVE)
    C = [(-14.65, -14.0), (15.7, -14.0), (15.7, 24.8), (-14.65, 24.8)]
    G = [(IX0, -19.0), (IX1, -19.0), (IX1, IZ1), (IX0, IZ1)]
    for y in (0.16, F1, TERR):
        for (a, b), (e, f) in zip(zip(C, C[1:] + C[:1]), zip(G, G[1:] + G[:1])):
            up("empedrado", [(a[0], y, a[1]), (b[0], y, b[1]), (f[0], y, f[1]), (e[0], y, e[1])], PAVE)
    for b, a, L in sides(C):                                          # turned round: they face the middle
        n = 9 if L > 35 else 7
        g = L / n
        with side(a, b):
            for y0, ys, y1 in ((0.0, 6.6, F1), (F1, 16.2, TERR - 0.1)):
                for i in range(n):
                    u = -L / 2 + (i + 0.5) * g
                    k = g / 2 - 0.36
                    arc = [(u + k * math.cos(t), ys + k * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
                    pts = [(u - g / 2, ys), *arc[::-1], (u + g / 2, ys), (u + g / 2, y1), (u - g / 2, y1)]
                    slab(ST, pts, -0.62, 0.0, ASH, skip=(0, len(pts) - 1, len(pts) - 2, len(pts) - 3))
                    strip(ST, arc, [(u + (k + 0.25) * math.cos(t), ys + (k + 0.25) * math.sin(t)) for t in np.linspace(0, math.pi, 9)], LIGHT, 0.04)
                    if y0:
                        balustrade(ST, u - g / 2 + 0.3, u + g / 2 - 0.3, F1, 1.05, LIGHT, -0.2, 0.55, 0.2)
                for i in range(n + 1):
                    u = -L / 2 + i * g
                    prism(ST, 0.34, 0.29, y0 + 0.35, ys - 0.55, LIGHT, 8, u, -0.31, "")
                    bx(ST, u - 0.45, u + 0.45, y0, y0 + 0.35, -0.76, 0.14, LIGHT, "xXzZY")
                    bx(ST, u - 0.43, u + 0.43, ys - 0.55, ys, -0.74, 0.12, LIGHT, "xXzZy")
            cornice(ST, -L / 2, L / 2, F1 - 0.65, 0.65, 0.35, LIGHT)
            cornice(ST, -L / 2, L / 2, TERR - 0.75, 0.75, 0.45, LIGHT)
            balustrade(ST, -L / 2, L / 2, TERR, 1.0, LIGHT, 0.0, 0.9, 0.22)
    for b, a, L in sides(G):
        with side(a, b):
            s = abs(a[1] - b[1]) < 1 and a[1] < 0
            n = 8 if L > 45 else 7
            ax = [-L / 2 + (i + 0.5) * L / n for i in range(n)]
            wall(ST, -L / 2, L / 2, 0.0, TERR, ASH, 0.0, [rop(u, 1.4, y, y + 3.2) for u in ax for y in (0.2, F1 + 0.1)])
            for u in ax:
                for y in (0.2, F1 + 0.1):
                    recess(ST, rop(u, 1.4, y, y + 3.2), 0.4, SHADE, DARK, 0.0, 1.0, True, "madera")
            if not s:
                up_ = [rop(u, 1.25, 22.0, 23.9) for u in ax]
                wall(ST, -L / 2, L / 2, TERR, 25.6, ASH, 0.0, up_)
                for o in up_:
                    frame(o)
                cornice(ST, -L / 2, L / 2, 25.0, 0.65, 0.4, LIGHT)
    # Charles V and the Fury, on the pedestal
    x, z = 0.5, 5.4
    for r, y0, y1 in ((2.0, 0.1, 0.45), (1.6, 0.45, 0.8), (0.95, 0.8, 3.3), (1.15, 3.3, 3.6)):
        prism(ST, r, r, y0, y1, LIGHT, 4, x, z, "t", False)
    lat("bronce", [(0.5, 3.6), (0.62, 4.1), (0.34, 4.6), (0.30, 5.2), (0.42, 5.9), (0.16, 6.2), (0.2, 6.45), (0.0, 6.7)], BRONZE, 8, x, z)
    prism("bronce", 0.04, 0.03, 4.0, 7.0, BRONZE, 4, x + 0.6, z + 0.2)


# ── The esplanades, terraces and retaining walls round it ────────────────────
def terrace(ring, y, c, mat=RB, floor=PAVE, rail=(), iron=False):
    deck("empedrado", ring, y, floor)
    for a, b, L in sides(ring):
        with side(a, b):
            rect(mat, -L / 2, L / 2, DEEP - 2.0, y, c)
    for a, b in rail:
        with side(a, b):
            L = math.dist(a, b)
            if iron:
                bx("hierro", -L / 2, L / 2, y + 1.02, y + 1.1, -0.35, -0.29, IRON, "zZY")
                for i in range(int(L / 1.2) + 1):
                    u = -L / 2 + i * L / int(L / 1.2)
                    bx("hierro", u - 0.03, u + 0.03, y, y + 1.05, -0.35, -0.29, IRON, "xXzZ")
            else:
                balustrade(ST, -L / 2, L / 2, y, 1.0, LIGHT, -0.1, 0.9, 0.24)


def terraces():
    terrace([(-46.0, 43.8), (46.0, 43.8), (46.0, 64.0), (-46.0, 64.0)], 0.0, RUB,
            rail=(((46.0, 64.0), (-46.0, 64.0)), ((46.0, 52.5), (46.0, 64.0)), ((-46.0, 64.0), (-46.0, 52.5))))
    for x in np.linspace(-20, 20, 5):
        prism("hierro", 0.16, 0.10, 0.0, 0.9, IRON, 6, x, 56.0)
        prism("hierro", 0.07, 0.05, 0.9, 3.7, IRON, 6, x, 56.0)
        prism(GL, 0.16, 0.26, 3.7, 4.35, (0.78, 0.76, 0.66), 6, x, 56.0)
        prism("hierro", 0.30, 0.02, 4.35, 4.75, IRON, 6, x, 56.0)
    terrace([(34.3, -33.1), (39.6, -33.1), (39.6, 41.0), (34.3, 41.0)], 0.0, RUB, rail=(((39.6, -33.1), (39.6, 41.0)),), iron=True)
    terrace([(-60.0, -47.5), (-33.6, -47.5), (-33.6, 40.0), (-60.0, 40.0)], -10.3, RUB, rail=(((-60.0, 40.0), (-60.0, -47.5)),), iron=True)
    terrace([(-39.0, -54.0), (39.0, -54.0), (39.0, -45.4), (-39.0, -45.4)], -9.6, RUB)


def main():
    for f in (north, south, west, east, towers, roofs, court, terraces):
        f()
    save("Q1326589")


if __name__ == "__main__":
    main()
