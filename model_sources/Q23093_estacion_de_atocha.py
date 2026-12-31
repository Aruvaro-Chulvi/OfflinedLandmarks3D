"""
Estación de Atocha (Q23093), Madrid — the historic station of 1892 with its tropical garden, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Alberto de Palacio (1856–1939), with the engineer Henri Saint-James, 1888–1892: an iron and glass
shed 152 m long, 48 m in span and 27 m high, between brick buildings, the north front on the Glorieta del
Emperador Carlos V. Converted by Rafael Moneo (living) in 1985–1992, when the platforms were replaced by a tropical
garden and the clock tower was built at the south-east corner; the new terminal and platforms (also Moneo) are
separate OpenStreetMap buildings and are not included. Because of Moneo's parts the model is «protected»; the
1892 building alone is in the public domain since 2020.

Measurements (see meta.json for the sources):
- OpenStreetMap way 255246387 «Atocha (Histórica)» (outline 164.2 × 89.2 m, long axis 150.7°) and its building:part
  ways: shed, ridge lantern, side buildings, pavilions, porch and clock tower (© OpenStreetMap contributors, ODbL).
- es.wikipedia: 152 m long, 27 m high, 48 m span. IGN surface model (MDS05) for the profile of the vault, the side
  buildings (8 m at the eaves, 10.5 m against the shed) and the pavilions (parapet 15.5 m).
- Photographs (Wikimedia Commons) for the fronts: the two storeys of the pavilions with their paired windows, corbelled
  cornice, urns and curved zinc roofs with the iron cresting; the glazed gable with its mullions and lozenges, the
  painted arch, the clock with the crown, the griffins and the globe; the canopies; Moneo's tower with its square
  white dials. Storeys and openings ±0.5 m. PNOA orthophoto for the roofs.

Axes (docs/MODEL_SPEC.md): +Y up, the north front faces +Z, +X points to 240.7° (west-south-west, towards the
Calle de Méndez Álvaro side), origin on the ground at the centroid of the outline.

    python model_sources/Q23093_estacion_de_atocha.py   -> models/Q23093/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from archkit import op  # noqa: E402

BK, ST, ZN, TI, GL, FE, BR, ME = "ladrillo", "stone", "lead", "teja", "glass", "hierro", "bronce", "metal"
BRICK, BRICK_D, MONEO = (0.73, 0.42, 0.33), (0.62, 0.35, 0.275), (0.72, 0.43, 0.345)
STONE, STONE_L, GRAN = (0.89, 0.775, 0.70), (0.93, 0.845, 0.77), (0.70, 0.685, 0.66)
ZINC, ZINC_D, SHED, SHED_D = (0.40, 0.425, 0.45), (0.30, 0.32, 0.345), (0.40, 0.435, 0.425), (0.345, 0.38, 0.375)
TILE, RED, GREY_I, IRON = (0.70, 0.44, 0.355), (0.60, 0.26, 0.21), (0.52, 0.53, 0.54), (0.16, 0.165, 0.175)
PANE, PANE_G, SHUT, DOOR = (0.13, 0.15, 0.17), (0.25, 0.29, 0.31), (0.27, 0.17, 0.15), (0.40, 0.13, 0.13)
DIAL, GREEN = (0.93, 0.93, 0.91), (0.24, 0.40, 0.21)
F = -3.0

# ── OpenStreetMap way 255246387 and its building:parts (© OpenStreetMap contributors, ODbL), heading 330.7 ─────
OUTLINE = [(-40.03, -82.67), (-40.03, -78.85), (-40.03, -75.07), (-40.05, -73.07), (-39.97, -69.27), (-40.0, 5.16),
           (-39.97, 60.73), (-42.42, 60.76), (-44.52, 60.78), (-44.6, 80.91), (-25.33, 80.91), (-22.08, 80.92),
           (-18.99, 80.92), (18.51, 80.91), (24.79, 80.91), (44.56, 80.94), (44.52, 61.67), (40.21, 61.66),
           (39.89, -46.39), (39.82, -69.53), (39.8, -74.16), (39.76, -82.96), (24.64, -82.85), (15.25, -83.24),
           (8.21, -83.22), (-9.4, -83.02), (-24.53, -82.91), (-32.42, -82.63)]
SIDES = [[(-25.28, 60.72), (-39.97, 60.73), (-40.0, 5.16), (-39.97, -69.27), (-24.69, -69.4)],      # 12 m + tiles
         [(24.35, -69.46), (24.74, 60.59), (40.21, 61.66), (39.89, -46.39), (39.82, -69.53)]]
PAVS = [[(44.52, 61.67), (44.56, 80.94), (24.79, 80.91), (24.74, 60.59), (40.21, 61.66)],          # 17 m + roof
        [(-44.6, 80.91), (-44.52, 60.78), (-39.97, 60.73), (-25.28, 60.72), (-25.33, 80.91)]]
PORCH = [(24.79, 80.91), (24.76, 69.48), (-25.3, 69.21), (-25.33, 80.91)]                          # 8 m
SOUTH = [[(-32.42, -82.63), (-24.53, -82.91), (-24.69, -69.4), (-39.97, -69.27), (-40.03, -82.67)],  # 10 m
         [(39.82, -69.53), (24.35, -69.46), (24.64, -82.85), (39.76, -82.96)]]
TOWER = [(-40.03, -82.67), (-40.03, -75.07), (-32.47, -75.15), (-32.42, -82.63)]                   # 35 m (Moneo)

HW, Z0, Z1 = 24.6, -83.1, 69.3            # the shed: half span, south and north ends
SPRING, CROWN = 13.0, 27.0                # walls, crown of the vault
LANT = 7.0                                # half width of the glazed ridge lantern
R = (HW ** 2 + (CROWN - SPRING) ** 2) / (2 * (CROWN - SPRING))     # radius of the circular arch
YC = CROWN - R




def oph(u, w, y, h, rise):
    return shape(op(u, w, y, y + h, rise))


def arc(x):
    return YC + math.sqrt(max(R * R - x * x, 0.0))


def crossband(u0, u1, y0, y1, w=0.05):
    """The stone band with its pierced X panels."""
    rect(ST, u0, u1, y0, y1, STONE, w)
    n = max(1, round((u1 - u0) / 1.35))
    g = (u1 - u0) / n
    for k in range(n):
        u = u0 + (k + 0.5) * g
        for s in (-1, 1):
            bar(ST, (u - 0.42, (y0 + y1) / 2 - s * 0.24), (u + 0.42, (y0 + y1) / 2 + s * 0.24), 0.1, (0.62, 0.45, 0.37), w + 0.04)


def corbels(u0, u1, y, d, step=0.8):
    n = max(1, round((u1 - u0) / step))
    for k in range(n):
        u = u0 + (k + 0.5) * (u1 - u0) / n
        bx(ST, u - 0.13, u + 0.13, y - 0.55, y, 0.0, d, STONE_L, "xXZy")


# ── The pavilions of the north front ─────────────────────────────────────────
def pavilion(x0, x1, z0, z1, s):
    ring_ = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    E = 14.6
    for a, b, L in sides(ring_):
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        inner = abs(abs(mid[0]) - 25.0) < 1.5
        back = abs(mid[1] - z0) < 0.5
        with side(a, b):
            rect(BK, -L / 2, L / 2, 0.9, E, BRICK)
            bx("sillares", -L / 2 - 0.1, L / 2 + 0.1, F, 0.9, -0.2, 0.16, GRAN, "xXZY")
            bx(ST, -L / 2 - 0.05, L / 2 + 0.05, 6.55, 7.0, 0.0, 0.22, STONE_L, "xXZYy")
            crossband(-L / 2, L / 2, 7.2, 8.05)
            bx(ST, -L / 2 - 0.1, L / 2 + 0.1, 8.05, 8.3, 0.0, 0.3, STONE_L, "xXZYy")
            rect(ST, -L / 2, L / 2, 12.6, 13.2, STONE, 0.06)
            corbels(-L / 2, L / 2, 14.1, 0.5)
            cornice(ST, -L / 2 - 0.6, L / 2 + 0.6, 14.05, 0.6, 0.85, STONE_L, ends=True)
            bx(ST, -L / 2, L / 2, E, 15.6, -0.4, 0.05, (0.80, 0.69, 0.56), "zZY")
            n = 5
            g = L / n
            for k in range(n + 1):                                     # banded stone pilasters with carved capitals
                u = min(max(-L / 2 + k * g, -L / 2 + 0.55), L / 2 - 0.55)
                w = 0.62 if k in (0, n) else 0.45
                for y0, y1 in ((0.9, 6.5), (8.3, 11.7)):
                    bx(ST, u - w, u + w, y0, y1, 0.0, 0.26, STONE, "xXZ")
                    for i in range(int((y1 - y0) / 0.75)):
                        rect(ST, u - w, u + w, y0 + 0.66 + i * 0.75, y0 + 0.74 + i * 0.75, (0.66, 0.49, 0.41), 0.28)
                bx(ST, u - w - 0.14, u + w + 0.14, 11.7, 12.6, 0.0, 0.42, STONE_L, "xXZYy")
                if not back:                                           # carved urns over the parapet
                    bx(ST, u - 0.42, u + 0.42, E, 15.8, -0.5, 0.25, STONE_L, "xXzZY")
                    lat(ST, [(0.30, 15.8), (0.50, 16.15), (0.46, 16.7), (0.22, 16.95), (0.0, 17.15)], (0.80, 0.60, 0.49), 8, u, -0.12)
            for k in range(n):
                u = -L / 2 + (k + 0.5) * g
                if not (back or inner):                                # ground floor: segmental arches with red doors
                    o = oph(u, 2.55, 0.05, 5.6, 0.28)
                    rect(BK, u - 1.45, u + 1.45, 5.65, 6.2, BRICK_D, 0.03)
                    flat(GL, o, PANE_G, 0.05)
                    rect("madera", u - 1.27, u + 1.27, 0.05, 1.5, DOOR, 0.09)
                    rect("madera", u - 1.27, u + 1.27, 2.7, 3.5, DOOR, 0.09)
                    for v in (-1.24, -0.03, 1.18):
                        rect("madera", u + v, u + v + 0.07, 1.5, 5.5, DOOR, 0.1)
                if not back:                                           # paired windows with little columns
                    rect(ST, u - 1.45, u + 1.45, 8.3, 8.5, STONE_L, 0.1)
                    for v in (-0.62, 0.62):
                        rect(ST, u + v - 0.62, u + v + 0.62, 10.3, 10.75, STONE_L, 0.05)
                        flat("madera", oph(u + v, 0.86, 8.5, 3.1, 0.1), SHUT, 0.09)
                        for i in range(5):
                            rect("madera", u + v - 0.36, u + v + 0.36, 8.75 + i * 0.52, 8.98 + i * 0.52, (0.36, 0.24, 0.21), 0.11)
                    for v in (-1.2, 0.0, 1.2):
                        prism(ST, 0.10, 0.09, 8.5, 10.1, STONE_L, 6, u + v, 0.16, "")
                        bx(ST, u + v - 0.17, u + v + 0.17, 10.1, 10.45, 0.0, 0.32, STONE_L, "xXZYy")
    # the curved zinc roof with its strip of windows and the iron cresting
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    hx, hz = (x1 - x0) / 2 - 0.9, (z1 - z0) / 2 - 0.9
    deck(ZN, ring_, E + 0.05, ZINC_D)
    prof = [(0.0, 14.7), (0.02, 15.7), (0.0, 16.3), (0.7, 17.4), (1.7, 18.3), (3.1, 19.0), (4.6, 19.45)]
    Q = lambda d, y: [(cx - hx + d, y, cz - hz + d), (cx + hx - d, y, cz - hz + d), (cx + hx - d, y, cz + hz - d), (cx - hx + d, y, cz + hz - d)]
    for (d0, y0), (d1, y1) in zip(prof, prof[1:]):
        A, B = Q(d0, y0), Q(d1, y1)
        for i in range(4):
            j_ = (i + 1) % 4
            n = [(0, 0, -1), (1, 0, 0), (0, 0, 1), (-1, 0, 0)][i]
            add(ZN, [A[i], A[j_], B[j_], B[i]], ZINC, (n[0], 0.6, n[2]))
    top = [(p[0], p[2]) for p in Q(4.6, 0)]
    deck(ZN, top, 19.45, ZINC)
    for a, b, L in sides([(p[0], p[2]) for p in Q(0.0, 0)]):
        with side(a, b):
            for k in range(5):
                u = (k - 2) * L / 5
                rect(GL, u - 1.05, u + 1.05, 15.75, 16.35, PANE, 0.04)
                for v in (-0.38, 0.34):
                    rect(ST, u + v, u + v + 0.05, 15.75, 16.35, STONE, 0.06)
    for a, b, L in sides(top):                                         # cresting: rails, letters suggested, spikes
        with side(a, b):
            for y in (19.6, 20.45):
                bx(FE, -L / 2, L / 2, y, y + 0.08, -0.04, 0.04, IRON, "zZY")
            m = int(L / 0.5)
            for i in range(m + 1):
                u = -L / 2 + i * L / m
                rect(FE, u - 0.04, u + 0.04, 19.45, 21.0 if i % 2 else 20.5, IRON, 0.0)
                rect(FE, u - 0.04, u + 0.04, 19.45, 21.0 if i % 2 else 20.5, IRON, -0.01)
                if i < m:
                    bar(FE, (u + 0.08, 19.7), (u + L / m - 0.08, 20.4), 0.07, IRON, 0.02)
    for x, z in top:
        prism(FE, 0.09, 0.02, 19.45, 25.5 if (x - cx) * s > 0 and z > cz else 22.4, IRON, 4, x, z)


# ── The porch and the glazed gable ───────────────────────────────────────────
def griffin(x, z, y, s):
    """A winged griffin sitting on the end of the crest, looking outwards."""
    G = (0.33, 0.36, 0.35)
    with at(0, x, z):
        slab(BR, [(-0.9 * s, y), (0.75 * s, y), (0.8 * s, y + 0.5), (0.55 * s, y + 1.3), (0.75 * s, y + 2.0), (1.15 * s, y + 2.25), (0.85 * s, y + 2.75), (0.3 * s, y + 2.75), (0.05 * s, y + 1.9), (-0.6 * s, y + 1.0)], -0.42, 0.42, G)
        for w in (-0.55, 0.55):
            slab(BR, [(0.1 * s, y + 1.1), (0.25 * s, y + 1.9), (-0.9 * s, y + 3.2), (-1.7 * s, y + 3.3), (-1.35 * s, y + 2.2), (-0.8 * s, y + 1.2)], w - 0.07, w + 0.07, (0.40, 0.43, 0.42))


def front():
    x0, x1 = -25.3, 24.8
    zf = 80.91
    with side((x0, zf), (x1, zf)):
        L = x1 - x0
        rect(BK, -L / 2, L / 2, 0.9, 6.55, BRICK)
        bx("sillares", -L / 2, L / 2, F, 0.9, -0.2, 0.14, GRAN, "ZY")
        rect(ST, -L / 2, L / 2, 6.55, 7.2, STONE, 0.04)
        bx(ST, -L / 2, L / 2, 6.55, 7.0, 0.0, 0.22, STONE_L, "ZYy")
        crossband(-L / 2, L / 2, 7.2, 8.05)
        bx(ST, -L / 2, L / 2, 8.05, 8.3, -0.35, 0.3, STONE_L, "zZYy")
        n = 15
        g = L / n
        for k in range(n):
            u = -L / 2 + (k + 0.5) * g
            flat(GL, oph(u, 1.5, 0.05, 5.4, 0.18), PANE_G, 0.05)
            rect("madera", u - 0.75, u + 0.75, 0.05, 3.3, DOOR if k in (6, 7, 8) else (0.31, 0.12, 0.12), 0.09)
            rect(GL, u - 0.58, u + 0.58, 0.9, 2.8, PANE, 0.11)
            rect(BK, u - 0.95, u + 0.95, 5.45, 5.95, BRICK_D, 0.03)
            v = u + g / 2
            if k < n - 1:
                bx(ST, v - 0.42, v + 0.42, 0.9, 2.2, 0.0, 0.1, STONE, "xXZY")
                rect(ST, v - 0.42, v + 0.42, 4.9, 5.4, STONE_L, 0.05)
        for y in (8.8, 9.35):                                          # railing of the terrace
            bx(FE, -L / 2, L / 2, y, y + 0.06, -0.12, -0.06, GREY_I, "zZY")
        for i in range(51):
            u = -L / 2 + i * L / 50
            bx(FE, u - 0.04, u + 0.04, 8.3, 9.4, -0.14, -0.06, GREY_I, "xXzZ")
    deck("suelo", PORCH, 7.6, (0.62, 0.58, 0.54))
    gable(Z1, 7.6, True)
    # the crest: a pediment-like entablature with garlands, two griffins, the globe and the flagstaff
    C = [(-6.2, 25.3), (6.2, 25.3), (6.2, 27.5), (0.0, 29.2), (-6.2, 27.5)]
    with at(0, 0, Z1):
        slab(FE, C, -0.9, 0.55, GREY_I)
        for s in (-1, 1):
            slab(FE, [(s * 6.7, 27.4), (s * 6.7, 27.95), (0, 29.8), (0, 29.2)], -1.1, 0.8, (0.60, 0.61, 0.62))
            for k in range(4):
                u = s * (0.75 + 1.5 * k)
                y = 28.55 - abs(u) * 0.27
                strip(BR, [(u - 0.65, y), (u, y - 0.6), (u + 0.65, y)], [(u - 0.65, y - 0.22), (u, y - 0.9), (u + 0.65, y - 0.22)], (0.36, 0.38, 0.37), 0.6)
    for s in (-1, 1):
        griffin(s * 5.6, Z1 - 0.15, 27.9, s)
    prism(FE, 0.75, 0.5, 29.5, 30.3, GREY_I, 8, 0, Z1 - 0.15)
    lat(BR, [(1.35 * math.sin(t), 31.55 - 1.35 * math.cos(t)) for t in np.linspace(0, math.pi, 9)], (0.52, 0.50, 0.42), 14, 0, Z1 - 0.15)
    prism(FE, 0.08, 0.05, 32.8, 39.0, (0.75, 0.75, 0.75), 5, 0, Z1 - 0.15)
    with at(0, 1.35, Z1 - 0.15):
        for y0, y1, c in ((36.9, 37.35, (0.72, 0.12, 0.13)), (37.35, 38.25, (0.93, 0.74, 0.18)), (38.25, 38.7, (0.72, 0.12, 0.13))):
            bx("tela", -1.25, 1.25, y0, y1, -0.02, 0.02, c, "zZ")
    # the clock with its carved frame and crown
    with at(0, 0, Z1):
        body_ = [(-4.6, 8.0), (4.6, 8.0), (4.4, 9.1), (3.0, 9.7), (2.45, 11.1), (2.2, 13.2), (1.3, 14.1), (-1.3, 14.1), (-2.2, 13.2), (-2.45, 11.1), (-3.0, 9.7), (-4.4, 9.1)]
        slab(FE, body_, 0.3, 1.0, GREY_I, back=False)
        for s in (-1, 1):
            ring(FE, s * 3.5, 9.15, 0.35, 0.75, (0.62, 0.63, 0.63), 1.08, 12)
        disc(FE, 0, 11.7, 1.75, (0.62, 0.63, 0.63), 1.08, 20)
        disc(ST, 0, 11.7, 1.4, DIAL, 1.14, 20)
        bar(FE, (0, 11.7), (0, 12.85), 0.12, IRON, 1.18); bar(FE, (0, 11.7), (0.75, 11.4), 0.12, IRON, 1.18)
        for i in range(12):
            t = i * math.pi / 6
            bar(FE, (1.12 * math.sin(t), 11.7 + 1.12 * math.cos(t)), (1.3 * math.sin(t), 11.7 + 1.3 * math.cos(t)), 0.1, IRON, 1.18)
        slab("gilt", [(-1.3, 14.1), (1.3, 14.1), (1.7, 15.3), (0.95, 14.9), (0.6, 15.6), (0, 15.0), (-0.6, 15.6), (-0.95, 14.9), (-1.7, 15.3)], 0.35, 0.85, (0.62, 0.56, 0.36))


def gable(z, y0, north):
    """The glazed end of the shed: slender mullions with round heads, lozenges between them, the painted arch."""
    n = 1 if north else -1
    with at(0 if north else 180, 0, z):
        xs = np.linspace(-HW + 0.4, HW - 0.4, 25)
        flat(GL, [(-HW, y0), (HW, y0)] + [(x, arc(x) - 0.3) for x in xs[::-1]], PANE_G, 0.0)
        N = 20
        g = (2 * HW - 2.4) / N
        for k in range(N + 1):
            u = -HW + 1.2 + k * g
            yt = arc(u) - 1.6
            if yt > y0 + 1:
                bx(FE, u - 0.13, u + 0.13, y0, yt, 0.0, 0.42, (0.50, 0.35, 0.32), "xXZ")
            if k == N:
                break
            c = u + g / 2
            yt = arc(abs(c) + g / 2) - 1.7
            r = g / 2 - 0.13
            if yt - r < y0 + 1.5:
                continue
            t = np.linspace(0, math.pi, 7)
            strip(FE, [(c + r * math.cos(q), yt - r + r * math.sin(q)) for q in t], [(c + (r + 0.2) * math.cos(q), yt - r + (r + 0.2) * math.sin(q)) for q in t], GREY_I, 0.2)
            y, h = y0 + 0.2, 3.0
            m = max(1, int((yt - r - y0) / h))
            h = (yt - r - y0) / m
            for i in range(m):
                ya = y0 + i * h
                bar(FE, (c - r, ya), (c + r, ya + h), 0.085, GREY_I, 0.12)
                bar(FE, (c + r, ya), (c - r, ya + h), 0.085, GREY_I, 0.14)
                if i:
                    disc(FE, c, ya + h / 2, 0.16, (0.62, 0.63, 0.63), 0.18, 6)
        X = np.linspace(-1, 1, 33)
        A = math.asin(HW / R)
        P = lambda r: [(r * math.sin(A * q), YC + r * math.cos(A * q)) for q in X]
        for r0, r1, w, c in ((R - 1.7, R - 0.25, 0.5, RED), (R - 0.45, R + 0.15, 0.75, GREY_I), (R - 1.85, R - 1.6, 0.6, GREY_I)):
            strip(FE, P(r0), P(r1), c, w)
        for i in range(48):                                            # rivetted panels of the arch
            q = A * (-1 + (i + 0.5) / 24)
            r = R - 1.0
            bar(FE, ((r - 0.45) * math.sin(q), YC + (r - 0.45) * math.cos(q)), ((r + 0.4) * math.sin(q), YC + (r + 0.4) * math.cos(q)), 0.5, (0.70, 0.36, 0.30), 0.55)
        V = [(x, y, 0.75) for x, y in P(R + 0.15)] + [(x, y, -0.4) for x, y in P(R + 0.15)]
        for i in range(32):                                            # top of the arch, a little over the roof
            up(FE, [V[i], V[i + 1], V[33 + i + 1], V[33 + i]], GREY_I)


# ── The shed ─────────────────────────────────────────────────────────────────
def shed():
    A = math.asin(HW / R)
    ts = np.linspace(-A, A, 23)
    ls = math.asin(LANT / R)
    zl0, zl1 = -66.0, 51.0
    zs = np.linspace(Z0, Z1 - 0.3, 65)
    for k, (za, zb) in enumerate(zip(zs, zs[1:])):                      # the metal sheets, seen as alternating strips
        c = SHED if k % 2 else SHED_D
        cut = za > zl0 - 0.5 and zb < zl1 + 0.5
        T = [t for t in ts if not cut or abs(t) > ls + 0.02]
        for part in ([T] if not cut else [[t for t in T if t < 0] + [-ls], [ls] + [t for t in T if t > 0]]):
            for t0, t1 in zip(part, part[1:]):
                up(ME, [(R * math.sin(t0), YC + R * math.cos(t0), za), (R * math.sin(t1), YC + R * math.cos(t1), za), (R * math.sin(t1), YC + R * math.cos(t1), zb), (R * math.sin(t0), YC + R * math.cos(t0), zb)], c)
    for t0, t1 in zip(ts[::2], ts[2::2]):                              # its dark underside, seen through the lantern
        r = R - 0.5
        if min(abs(t0), abs(t1)) < ls * 0.9:
            continue
        add(ME, [(r * math.sin(t0), YC + r * math.cos(t0), Z0), (r * math.sin(t1), YC + r * math.cos(t1), Z0), (r * math.sin(t1), YC + r * math.cos(t1), Z1 - 0.5), (r * math.sin(t0), YC + r * math.cos(t0), Z1 - 0.5)], (0.30, 0.32, 0.31), (0, -1, 0))
    yl = YC + R * math.cos(ls)
    for s in (-1, 1):                                                  # the ridge lantern
        a, b = ((LANT, zl1), (LANT, zl0)) if s > 0 else ((-LANT, zl0), (-LANT, zl1))
        L = zl1 - zl0
        with side(a, b):
            bx(FE, -L / 2, L / 2, yl - 0.4, yl + 0.35, -0.25, 0.15, RED, "zZY")
            rect(GL, -L / 2, L / 2, yl + 0.35, yl + 1.25, (0.30, 0.36, 0.38), -0.1)
            bx(FE, -L / 2, L / 2, yl + 1.25, yl + 1.45, -0.3, 0.2, IRON, "zZYy")
            for i in range(60):
                u = -L / 2 + (i + 0.5) * L / 60
                bx(FE, u - 0.08, u + 0.08, yl + 0.35, yl + 1.25, -0.1, 0.05, IRON, "xXZ")
        n = 78
        for i in range(n):                                             # panes with gaps, so that the garden shows
            z = zl0 + i * L / n
            up(GL, [(s * LANT, yl + 1.45, z), (0, 27.6, z), (0, 27.6, z + 0.95), (s * LANT, yl + 1.45, z + 0.95)], (0.34, 0.42, 0.47))
        up(FE, [(s * 3.6, (yl + 1.45 + 27.6) / 2 + 0.12, zl0), (s * 3.3, (yl + 1.45 + 27.6) / 2 + 0.17, zl0), (s * 3.3, (yl + 1.45 + 27.6) / 2 + 0.17, zl1), (s * 3.6, (yl + 1.45 + 27.6) / 2 + 0.12, zl1)], IRON)
    bx(FE, -0.3, 0.3, 27.5, 27.8, zl0, zl1, IRON, "xXY")
    for z, n in ((zl0, 180), (zl1, 0)):
        with at(n, 0, z):
            flat(GL, [(-LANT, yl), (LANT, yl), (LANT, yl + 1.4), (0, 27.6), (-LANT, yl + 1.4)], PANE_G, 0.0)
    for z in (-34.5, 16.0):
        for s in (-1, 1):
            up(FE, [(s * LANT, yl + 1.55, z), (0, 27.7, z), (0, 27.7, z + 0.4), (s * LANT, yl + 1.55, z + 0.4)], (0.72, 0.70, 0.68))
    # the walls that carry it: a brick clerestory with stone corbels over the side roofs
    for s in (-1, 1):
        a, b = ((HW + 0.5, Z1), (HW + 0.5, Z0)) if s > 0 else ((-HW - 0.5, Z0), (-HW - 0.5, Z1))
        L = Z1 - Z0
        with side(a, b):
            rect(BK, -L / 2, L / 2, F, 12.6, (0.80, 0.62, 0.50))
            for y in (11.0, 11.55):
                bx(ST, -L / 2, L / 2, y, y + 0.2, 0.0, 0.12, STONE_L, "ZYy")
            corbels(-L / 2, L / 2, 12.55, 0.4, 1.5)
            bx(FE, -L / 2, L / 2, 12.55, 13.0, -0.6, 0.6, RED, "zZYy")
            for i in range(14):
                u = -L / 2 + (i + 0.5) * L / 14
                bx(FE, u - 0.12, u + 0.12, 10.0, 12.6, 0.0, 0.3, IRON, "xXZ")
    # the garden: a noisy canopy and some palms under the lantern
    rng = np.random.default_rng(1892)
    nx, nz = 9, 41
    X, Z = np.linspace(-22, 22, nx), np.linspace(-70, 60, nz)
    H = 12.5 + 2.6 * rng.random((nx, nz)) + 2.0 * np.cos(X / 14)[:, None]
    for i in range(nx - 1):
        for k in range(nz - 1):
            c = tuple(np.array(GREEN) * rng.uniform(0.75, 1.2))
            up("jardin", [(X[i], H[i, k], Z[k]), (X[i + 1], H[i + 1, k], Z[k]), (X[i + 1], H[i + 1, k + 1], Z[k + 1]), (X[i], H[i, k + 1], Z[k + 1])], c)
    for k in range(22):
        x, z, y = rng.uniform(-6, 6), -62 + k * 5.2, rng.uniform(18.5, 22.0)
        lat("jardin", [(2.6, y - 0.9), (1.7, y), (0.0, y + 0.7)], (0.30, 0.47, 0.24), 7, x, z)
    gable(Z0, 0.5, False)


# ── The side buildings, the south end and Moneo's tower ──────────────────────
def sides_():
    for s in (-1, 1):
        xo, z0, z1 = s * 40.0, -69.3, 61.0
        a, b = ((xo, z1), (xo, z0)) if s > 0 else ((xo, z0), (xo, z1))
        L = z1 - z0
        with side(a, b):
            rect(BK, -L / 2, L / 2, 0.9, 7.6, BRICK)
            bx("sillares", -L / 2, L / 2, F, 0.9, -0.2, 0.14, GRAN, "ZY")
            crossband(-L / 2, L / 2, 7.05, 7.75)
            bx(ST, -L / 2, L / 2, 7.75, 8.1, -0.3, 0.45, STONE_L, "ZYy")
            n = 27
            g = L / n
            for k in range(n):
                u = -L / 2 + (k + 0.5) * g
                flat(GL, oph(u, 2.6, 0.05, 3.9, 0.25), PANE, 0.04)
                rect("madera", u - 0.06, u + 0.06, 0.05, 3.9, DOOR, 0.08)
                rect("madera", u - 1.3, u + 1.3, 2.7, 2.85, DOOR, 0.08)
                rect(ST, u - 1.05, u + 1.05, 5.2, 6.85, STONE, 0.03)
                flat(GL, oph(u, 1.55, 5.35, 1.3, 0.12), PANE, 0.07)
                rect("madera", u - 0.05, u + 0.05, 5.35, 6.6, SHUT, 0.1)
                bx(BK, u + g / 2 - 0.35, u + g / 2 + 0.35, 0.9, 7.0, 0.0, 0.14, BRICK_D, "xXZ")
            # the long iron canopy
            y = 4.45
            add(ME, [(-L / 2, y + 0.35, 0.1), (L / 2, y + 0.35, 0.1), (L / 2, y, 4.4), (-L / 2, y, 4.4)], (0.66, 0.47, 0.42), (0, 1, 0))
            add(ME, [(-L / 2, y + 0.25, 0.1), (L / 2, y + 0.25, 0.1), (L / 2, y - 0.1, 4.4), (-L / 2, y - 0.1, 4.4)], (0.42, 0.30, 0.28), (0, -1, 0))
            bx(FE, -L / 2, L / 2, y - 0.2, y + 0.05, 4.35, 4.45, DOOR, "zZY")
            for k in range(n + 1):
                u = -L / 2 + 0.2 + k * (L - 0.4) / n
                bx(FE, u - 0.09, u + 0.09, 0.0, y, 3.95, 4.13, DOOR, "xXzZ")
        xi = s * (HW + 0.5)
        up(TI, [(xo + s * 0.4, 8.1, z0), (xo + s * 0.4, 8.1, z1), (xi, 10.7, z1), (xi, 10.7, z0 + 3)], TILE)
        with side(*(((xo, z0), (xi, z0)) if s > 0 else ((xi, z0), (xo, z0)))):
            add(TI, [(-7.5, 8.1, 0.0), (7.5, 8.1, 0.0), (7.5 * (-s), 10.7, -3.0)], TILE, (0, 1, 1))
        # south corner block with its terrace
        R0 = [(s * 25.1, -83.0), (s * 40.0, -83.0), (s * 40.0, -69.3), (s * 25.1, -69.3)]
        for a, b, L in sides(R0):
            with side(a, b):
                rect(BK, -L / 2, L / 2, F, 9.0, MONEO)
                cornice(ST, -L / 2, L / 2, 8.6, 0.4, 0.15, GRAN)
                if L > 5:
                    rect(GL, -L / 2 + 1.5, L / 2 - 1.5, 3.4, 6.2, PANE, 0.04)
                    for i in range(5):
                        u = -L / 2 + 1.5 + i * (L - 3) / 4
                        bx(BK, u - 0.3, u + 0.3, 3.4, 6.2, 0.0, 0.1, MONEO, "xXZ")
                for y in (9.5, 10.0):
                    bx(FE, -L / 2, L / 2, y, y + 0.06, -0.15, -0.1, GREY_I, "zZY")
        deck("suelo", R0, 9.0, (0.62, 0.60, 0.57))


def tower():
    T0 = [(-40.05, -82.65), (-32.45, -82.65), (-32.45, -75.1), (-40.05, -75.1)]
    cx, cz, h = -36.25, -78.88, 3.8
    for a, b, L in sides(T0):
        with side(a, b):
            rect(BK, -L / 2, L / 2, F, 28.4, MONEO)
            for y in range(4, 28, 4):                                  # construction joints
                rect(BK, -L / 2, L / 2, y, y + 0.1, BRICK_D, 0.02)
            for q in (-1, 1):
                rect(BK, *sorted((q * (L / 2 - 0.7), q * L / 2)), 28.4, 35.0, MONEO, 0.0)
            rect(BK, -L / 2, L / 2, 34.6, 35.0, MONEO, 0.0)
            rect(ST, -L / 2 + 0.35, L / 2 - 0.35, 28.6, 34.85, DIAL, 0.12)
            for i in range(12):
                t = i * math.pi / 6
                k = 2.5 / max(abs(math.sin(t)), abs(math.cos(t)))
                p, q = (k * math.sin(t), 31.72 + k * math.cos(t) * 0.92), (k * 0.86 * math.sin(t), 31.72 + k * 0.86 * math.cos(t) * 0.92)
                bar(FE, p, q, 0.12, IRON, 0.16)
            bar(FE, (0, 31.72), (1.05, 32.5), 0.2, IRON, 0.18); bar(FE, (0.0, 31.72), (-0.35, 33.9), 0.15, IRON, 0.18)
            bx(FE, -L / 2 - 0.9, L / 2 + 0.9, 26.9, 27.0, 0.0, 1.0, IRON, "xXzZYy")   # the gangway with its lamps
            for y in (27.5, 27.95):
                bx(FE, -L / 2 - 0.9, L / 2 + 0.9, y, y + 0.06, 0.92, 0.98, IRON, "zZY")
            for i in range(5):
                u = (i - 2) * 1.7
                bx(FE, u - 0.25, u + 0.25, 27.3, 27.7, 1.0, 1.4, (0.30, 0.30, 0.31), "xXzZYy")
                add(FE, [(u - 0.05, 26.0, 0.02), (u + 0.05, 26.0, 0.02), (u + 0.05, 26.9, 0.9), (u - 0.05, 26.9, 0.9)], IRON, (0, 0, 1))
            rect(GL, -0.35, 0.35, 27.1, 28.1, PANE, 0.03)
    deck(FE, [(cx - h - 0.1, cz - h - 0.1), (cx + h + 0.1, cz - h - 0.1), (cx + h + 0.1, cz + h + 0.1), (cx - h - 0.1, cz + h + 0.1)], 35.15, IRON)
    with at(0, cx, cz):
        bx(FE, -h - 0.1, h + 0.1, 35.0, 35.15, -h - 0.1, h + 0.1, IRON, "xXzZ")


def main():
    pavilion(24.8, 44.55, 60.9, 80.92, 1)
    pavilion(-44.6, -25.3, 60.8, 80.92, -1)
    for f in (front, shed, sides_, tower):
        f()
    save("Q23093", None, vary=0.07, freq=0.05)


if __name__ == "__main__":
    main()
