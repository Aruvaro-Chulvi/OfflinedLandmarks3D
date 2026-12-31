"""
Banco de España (Q4889526), Madrid — the headquarters at Cibeles, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Eduardo Adaro (1848–1906) and Severiano Sainz de la Lastra (died 1884), 1884–1891; extended along
Alcalá by José Yárnoz Larrosa (1927–1934, died 1966), along Paseo del Prado / Los Madrazo by José Yárnoz Orcoyen
(1969–1975), and closed at Alcalá / Marqués de Cubas by Rafael Moneo (2003–2006, living), all keeping the lines of
the 1891 building. Because of the later architects the whole is still under copyright (status «protected»).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 2614014 (outline and courtyards). The Cibeles corner is a 12.4 m chamfer whose normal
  points to 44.3° (+Z); Calle de Alcalá on +X, Paseo del Prado on −X.
- Heights: «Banco de España (Madrid) 06.jpg» scaled on that chamfer (29.5 px/m): string course 9.8 m, cornice 21.6,
  balustrade 22.9, clock 25, gilded globe 30; they agree with the IGN surface model (roofs 25–29 m, inner block 32).
  The earlier version was a fifth too low (cornice at 17 m).
- Layout of the fronts: corner, triple bay with caryatids, nine arches, central pavilion 23 m wide with its slate
  pyramid, nine arches, triple bay, corner pavilion (photos 01, 02, 06 and the PNOA orthophoto, where the masks on the
  parapet can be told apart). The earlier version had one round dome, in a place where there is none.

Axes (docs/MODEL_SPEC.md): +Y up, the Cibeles chamfer faces +Z, +X points north-west (along Alcalá), origin on
the ground at the centroid of the OSM outline.

    python model_sources/Q4889526_banco_de_espana.py   -> models/Q4889526/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, balustrade, ball, bar, bx, deck, disc, fan, flat, grow, lat, letters, limb, mould, op, person,  # noqa: E402
                     recess, rect, ring, save, side, sides, slab, strip, wall)

ST = np.array((0.87, 0.85, 0.81))          # white marble-like limestone
GN = np.array((0.74, 0.74, 0.73))          # grey granite
OR = ST * 1.05                             # carving
SL = np.array((0.43, 0.46, 0.50))          # slate
LD = np.array((0.60, 0.62, 0.63))          # lead roofs
IR = np.array((0.20, 0.21, 0.22))
GL = (0.27, 0.33, 0.35)
FND = -5.0
S1, S2, CO, TOP, BAL = 9.8, 16.2, 20.2, 21.6, 22.9
# simplified OSM outline: the corners of the pavilions, without steps under a metre
A = [(64.6, -39.3), (78.1, -26.05), (79.9, -12.7), (48.78, 42.08), (37.06, 61.1), (9.16, 102.73), (-3.24, 102.73),
     (-88.96, -32.75), (-57.61, -52.77), (-53.55, -46.6), (-48.02, -50.23), (-50.3, -54.7), (-7.55, -82.9), (3.3, -82.8)]
COURTS = [
    [(-21.70, -51.94), (-17.31, -45.00), (-24.50, -40.50), (-23.89, -39.37), (-27.01, -37.38), (-26.32, -36.28), (-27.48, -35.58),
     (-19.09, -22.48), (-18.05, -23.13), (-17.44, -22.08), (-17.36, -21.93), (-18.60, -21.05), (-17.40, -19.07), (-12.71, -22.03),
     (-13.23, -22.98), (-6.34, -27.40), (-7.02, -28.36), (-6.91, -28.44), (4.64, -24.28), (-8.51, -0.02), (-16.03, 4.77),
     (-36.69, -27.72), (-37.81, -28.91), (-39.94, -29.95), (-42.59, -30.35), (-45.41, -29.47), (-47.18, -27.41), (-48.20, -24.33),
     (-50.41, -24.81), (-55.76, -33.22), (-49.95, -36.85), (-49.56, -36.53), (-48.36, -37.23), (-48.38, -37.76), (-49.03, -38.78),
     (-49.44, -38.71), (-49.77, -39.23), (-43.49, -43.28), (-41.30, -40.12), (-39.97, -39.98)],
    [(-3.84, -30.44), (-6.42, -34.53), (-6.72, -35.01), (-8.40, -37.66), (-3.57, -40.76), (-2.49, -39.28), (-1.86, -38.98),
     (-1.06, -38.94), (-0.23, -39.21), (0.45, -39.91), (0.73, -40.85), (0.51, -41.56), (-2.90, -47.16), (-3.45, -47.93),
     (-4.16, -48.42), (-4.99, -48.53), (-5.81, -48.47), (-6.50, -47.91), (-6.96, -47.04), (-6.78, -46.27), (-6.66, -45.74),
     (-6.14, -44.78), (-10.91, -41.69), (-13.54, -45.86), (-13.97, -45.65), (-19.07, -53.69), (-7.41, -61.25), (-5.61, -59.84),
     (-4.50, -59.81), (0.21, -59.66), (2.36, -60.98), (52.61, -24.39), (47.60, -16.36), (16.66, -33.82), (14.71, -34.06),
     (12.36, -33.82), (10.23, -32.99), (8.11, -30.85), (6.09, -26.89)],
    [(6.20, 24.06), (-0.83, 13.53), (-7.79, 17.80), (1.40, 32.36)],
    [(-8.89, 54.38), (-10.01, 53.59), (-14.88, 56.64), (-9.83, 64.48), (-8.96, 64.22)],
    [(21.46, 56.75), (16.48, 53.54), (15.67, 53.96), (15.64, 64.17), (16.38, 64.52)],
    [(-6.19, 50.27), (-2.83, 48.09), (-5.54, 43.60), (-9.01, 45.66)],
]
HALL = [(10.16, 8.91), (27.51, 18.61), (35.23, 16.49), (44.82, -0.92), (42.72, -8.70), (25.30, -18.21), (17.57, -16.07), (7.93, 1.30)]
SKY = [[(-27.61, 17.60), (-35.88, 4.78), (-47.73, 12.45), (-39.46, 25.27)],
       [(-10.58, 43.91), (-18.85, 31.10), (-30.70, 38.76), (-22.43, 51.58)],
       [(10.82, 75.76), (-4.96, 76.02), (-5.19, 57.96), (10.60, 57.72)]]


def bal(u0, u1, y, w, step=0.34, h=1.0):
    balustrade("marmol", u0, u1, y, h, OR, w, step, 0.2)


# ── Bays (local u, y, w on a front) ──────────────────────────────────────────
def arcade(u0, u1, rich=True):
    """Paired granite piers and tall windows below, arches between engaged columns, paired windows above."""
    n = max(1, round((u1 - u0) / 4.12)); p = (u1 - u0) / n
    us = [u0 + (k + 0.5) * p for k in range(n)]
    lo = [op(u, 1.1, 0.9, 2.5, 0) for u in us]; mid = [op(u, 2.0, 3.9, 8.4, 0) for u in us]
    arch = [op(u, 2.0, 10.8, 15.0, 1.0) for u in us]; up2 = [op(u + s * 0.86, 0.95, 17.2, 19.5, 0) for u in us for s in (-1, 1)]
    rect("sillares", u0, u1, FND, 0.4, GN); wall("sillares", u0, u1, 0.4, 3.2, GN, 0, lo); wall("sillares", u0, u1, 3.2, S1, GN * 1.02, 0, mid)
    wall("marmol", u0, u1, S1, S2, ST, 0, arch); wall("marmol", u0, u1, S2, CO, ST, 0, up2)
    for o in lo:
        recess("sillares", o, 0.3, GN * 0.9, GL, 0, 1, True, "glass")
    for o in mid + up2:
        recess("sillares" if o[2] < 9 else "marmol", o, 0.4, GN * 0.92 if o[2] < 9 else ST * 0.93, GL, 0, 1, True, "glass")
    for o in arch:
        recess("marmol", o, 0.5, ST * 0.93, GL, 0, 1, True, "glass")
    bx("sillares", u0, u1, 3.15, 3.5, 0, 0.18, GN * 1.05, "ZYy"); bx("sillares", u0, u1, 8.75, 9.05, 0, 0.35, GN * 1.05, "ZYy")
    for u in us:
        rect("hierro", u - 0.05, u + 0.05, 3.9, 8.4, IR, -0.33); rect("hierro", u - 1.0, u + 1.0, 7.1, 7.2, IR, -0.33); rect("hierro", u - 0.05, u + 0.05, 10.8, 14.9, IR, -0.42)
        bal(u - 0.95, u + 0.95, 9.85, 0.36, 0.45); bal(u - 1.5, u + 1.5, 16.25, 0.22, 0.6, 0.9)
        if rich:
            ball("glass", u, 13.0, 0.35, 0.17, (0.93, 0.92, 0.88), 5); bx("marmol", u - 0.18, u + 0.18, 14.75, 15.4, 0, 0.2, OR)
    for k in range(n + 1):
        u = u0 + k * p; c = u0 if k == 0 else u1
        a, b = max(u0, u - 0.62), min(u1, u + 0.62)
        bx("sillares", a, b, 0.4, 3.15, 0, 0.14, GN, "xXZ"); bx("sillares", a, b, 3.5, 8.2, 0, 0.22, GN, "xXZ"); bx("sillares", a, b, 8.2, 8.75, 0, 0.34, GN * 1.05, "xXZy")
        bx("marmol", a, b, S1, 10.85, 0, 0.45, ST, "xXZY"); bx("marmol", a, b, S2, 17.15, 0, 0.32, ST, "xXZY")
        if 0 < k < n:
            lat("marmol", [(0.36, 10.85), (0.36, 11.0), (0.27, 11.15), (0.26, 14.6), (0.24, 14.62), (0.42, 15.15), (0.42, 15.3)], OR, 8, u, 0.12)
        bx("marmol", max(a, u - 0.36), min(b, u + 0.36), 17.15, 19.75, 0, 0.16, OR, "xXZ")
    for u in us:
        bx("marmol", u - 0.3, u + 0.3, 17.15, 19.75, 0, 0.1, OR, "xXZ")
    bx("marmol", u0, u1, 19.75, 20.0, 0, 0.2, OR, "ZYy"); bal(u0, u1, TOP + 0.02, -0.15, 0.7, 1.25)
    for k in range(0, 2 * n + 1):
        u = u0 + k * p / 2; bx("marmol", max(u0, u - 0.2), min(u1, u + 0.2), TOP, BAL + 0.03, -0.42, -0.1, OR, "xXzZY")
    dormers(u0, u1, n, p)


def dormers(u0, u1, n, p):
    """Slate mansard windows: a large one every other bay, small ones between."""
    for k in range(n):
        u = u0 + (k + 0.5) * p
        if k % 2 == 0:
            bx("pizarra", u - 1.05, u + 1.05, 22.6, 24.9, -4.4, -1.75, SL * 1.25, "xXZ"); rect("glass", u - 0.55, u + 0.55, 23.0, 24.6, GL, -1.69)
            for q in (-1, 1):
                bx("pizarra", u + q * 0.8 - 0.16, u + q * 0.8 + 0.16, 22.8, 24.9, -1.75, -1.6, SL * 1.4, "xXZ")
                add("lead", [(u, 25.95, -1.4), (u, 25.95, -5.0), (u + q * 1.4, 24.95, -4.4), (u + q * 1.4, 24.95, -1.4)], LD, (q * 0.6, 1, 0))
            flat("pizarra", [(u - 1.4, 24.85), (u + 1.4, 24.85), (u, 25.9)], SL * 1.35, -1.45)
        else:
            bx("pizarra", u - 0.45, u + 0.45, 23.4, 24.4, -3.4, -2.1, SL * 1.2, "xXZ"); rect("glass", u - 0.28, u + 0.28, 23.6, 24.3, GL, -2.05)
            flat("pizarra", [(u - 0.65, 24.35), (u + 0.65, 24.35), (u, 24.95)], SL * 1.3, -2.0)
            for q in (-1, 1):
                add("lead", [(u, 24.98, -1.95), (u, 24.98, -3.7), (u + q * 0.68, 24.38, -3.3), (u + q * 0.68, 24.38, -1.95)], LD, (q * 0.6, 1, 0))


def mask(u, w=-0.2, y=TOP):
    """Pedestal with a carved head and its shell."""
    bx("marmol", u - 0.85, u + 0.85, y, y + 1.45, w - 0.7, w + 0.6, ST); bx("marmol", u - 0.98, u + 0.98, y + 1.45, y + 1.65, w - 0.8, w + 0.72, OR, "xXzZYy")
    T = np.linspace(-0.15, math.pi + 0.15, 9)
    P = []
    for i, t in enumerate(T):
        P.append((u + 1.05 * math.cos(t), y + 2.45 + 1.05 * math.sin(t)))
        if i < 8:
            m = (t + T[i + 1]) / 2; P.append((u + 0.86 * math.cos(m), y + 2.45 + 0.86 * math.sin(m)))
    slab("marmol", P, w - 0.45, w - 0.1, OR)
    ball("marmol", u, y + 2.4, w + 0.12, 0.52, OR, 8, (0.9, 1.1, 0.8)); bx("marmol", u - 0.7, u + 0.7, y + 1.65, y + 2.0, w - 0.4, w + 0.5, OR, "xXZY")
    for q in (-1, 1):
        ball("marmol", u + q * 0.72, y + 2.15, w + 0.12, 0.33, OR * 0.97, 6)


def modillions(u0, u1, w):
    n = max(1, round((u1 - u0) / 1.0)); g = (u1 - u0) / n
    for k in range(n):
        u = u0 + (k + 0.5) * g; bx("marmol", u - 0.16, u + 0.16, CO + 0.32, CO + 0.78, w, w + 0.6, OR, "xXZy")


def panel(u, w, y0=11.4, y1=19.2, hw=0.62):
    """The tall carved panels: sunk field, scrolls, head and trophy."""
    rect("marmol", u - hw, u + hw, y0, y1, ST * 0.86, w + 0.04)
    n = 5
    for k in range(n):
        y = y0 + 0.55 + k * 0.82
        for q in (-1, 1):
            ring("marmol", u + q * 0.3, y, 0.12, 0.29, OR, w + 0.12, 8)
        ball("marmol", u, y + 0.4, w + 0.06, 0.17, OR, 5)
    bx("marmol", u - hw * 0.8, u + hw * 0.8, y0 + 4.3, y0 + 4.55, w, w + 0.16, OR); ball("marmol", u, y0 + 5.3, w + 0.1, 0.4, OR, 7, (0.9, 1.15, 0.7))
    for q in (-1, 0, 1):
        limb("marmol", (u, y0 + 5.9, w + 0.08), (u + q * 0.42, y1 - 0.15, w + 0.1), 0.2, 0.07, OR, 4)


def blank(u0, u1, w=0.0):
    rect("sillares", u0, u1, FND, S1, GN, w); rect("marmol", u0, u1, S1, CO, ST, w); joints(u0, u1, w); parapet(u0, u1, w)


def joints(u0, u1, w, gaps=()):
    """Rustication of the ground floor: dark joints."""
    e = [u0] + [x for g in gaps for x in g] + [u1]
    for a, b in zip(e[::2], e[1::2]):
        if b - a > 0.05:
            for y in np.arange(1.6, 9.0, 0.95):
                rect("sillares", a, b, y, y + 0.07, GN * 0.72, w + 0.025)


def parapet(u0, u1, w=0.0):
    bx("marmol", u0, u1, TOP, BAL, w - 0.6, w - 0.15, ST, "xXzZY"); bx("marmol", u0, u1, BAL - 0.12, BAL + 0.12, w - 0.7, w - 0.05, OR, "xXzZYy")


def trio(u0, u1, door=True):
    """The wide bay beside the corners: arched door, triple window between paired columns, another with caryatids."""
    m, W = (u0 + u1) / 2, 0.55; h = (u1 - u0) / 2
    d = op(m, 2.7, -0.6, 7.2, 1.35)
    wall("sillares", u0, u1, FND, S1, GN, W, [op(m, 2.7, FND, 7.2, 1.35)]); recess("sillares", d, 0.8, GN * 0.88, (0.28, 0.30, 0.31), W, 1, True, "hierro")
    a, b = op(m, 4.9, 10.8, 15.1, 0), op(m, 4.9, 17.1, 19.7, 0)
    wall("marmol", u0, u1, S1, S2, ST, W, [a]); wall("marmol", u0, u1, S2, CO, ST, W, [b])
    for o in (a, b):
        recess("marmol", o, 0.75, ST * 0.92, GL, W, 1, True, "glass")
        for q in (-1, 1):
            limb("arenisca", (m + q * 0.95, o[2], W - 0.1), (m + q * 0.95, o[3], W - 0.1), 0.11, 0.09, OR, 6)
        bx("arenisca", m - 2.45, m + 2.45, o[3] - 0.5, o[3], W - 0.2, W - 0.05, OR * 0.97, "Zy")
        for v in (-1.7, 0, 1.7):
            ball("glass", m + v, (o[2] + o[3]) / 2 + 0.3, W + 0.1, 0.18, (0.93, 0.92, 0.88), 5); rect("hierro", m + v - 0.03, m + v + 0.03, o[2], o[3] - 0.5, IR, W - 0.68)
    bal(m - 2.5, m + 2.5, 9.85, W + 0.35, 0.46); bal(m - 2.5, m + 2.5, 16.2, W + 0.3, 0.46, 0.95)
    for x0, x1 in ((u0, u0 + 0.02), (u1 - 0.02, u1)):
        bx("marmol", x0, x1, S1, CO, 0, W, ST, "xX"); bx("sillares", x0, x1, FND, S1, 0, W, GN, "xX")
    joints(u0, u1, W, [(m - 1.4, m + 1.4)]); bx("arenisca", m - 0.35, m + 0.35, 7.2, 8.4, W, W + 0.35, OR)
    for q in (-1, 1):
        c = m + q * (h - 1.15)
        ring("arenisca", c, 6.3, 0.5, 0.75, OR, W + 0.08, 12); ball("arenisca", c, 6.3, W, 0.45, OR, 8, (1, 1.1, 0.6))
        bx("marmol", c - 1.05, c + 1.05, S1, 10.85, W, W + 0.5, ST, "xXZY"); bx("marmol", c - 1.05, c + 1.05, S2, 17.0, W, W + 0.5, ST, "xXZY")
        panel_small(c, W)
        for v in (-0.72, 0.72):
            lat("marmol", [(0.36, 10.85), (0.36, 11.05), (0.27, 11.2), (0.25, 14.7), (0.42, 15.3), (0.42, 15.45)], OR, 8, c + v, W + 0.22)
            person("marmol", c + v, 17.0, W + 0.25, 2.75, OR, 0)
        bx("marmol", c - 1.1, c + 1.1, 15.45, 16.1, W, W + 0.6, OR, "xXZYy"); bx("marmol", c - 1.1, c + 1.1, 19.75, CO, W, W + 0.6, OR, "xXZy")
        mask(c, W - 0.4)
    parapet(u0, u1, W)
    for k in range(9):                                       # brackets under the balcony
        u = u0 + 0.6 + k * (u1 - u0 - 1.2) / 8; bx("sillares", u - 0.18, u + 0.18, 8.75, 9.4, W, W + 0.42, GN * 1.04, "xXZy")
    bx("pizarra", m - 1.6, m + 1.6, 22.9, 25.2, -5.5, -1.4, SL * 1.25, "xXZ"); rect("glass", m - 0.8, m + 0.8, 23.2, 24.8, GL, -1.35)
    P = [(m + 2.0 * math.cos(t), 25.1 + 1.3 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
    flat("pizarra", P, SL * 1.35, -1.1)
    for a, b in zip(P, P[1:]):
        add("lead", [(a[0], a[1], -1.1), (b[0], b[1], -1.1), (b[0], b[1], -6.0), (a[0], a[1], -6.0)], LD, (a[0] + b[0] - 2 * m, 1, 0))


def panel_small(c, W):
    rect("marmol", c - 0.4, c + 0.4, 11.2, 15.0, ST * 0.87, W + 0.03)
    for k in range(4):
        ring("marmol", c, 11.7 + k * 0.9, 0.12, 0.32, OR, W + 0.1, 8)


def big_window(m, w, W, r=2.3, sill=10.9, apex=18.7, glassy=GL):
    """The great arched window with its archivolt, iron tracery, engaged columns and balcony."""
    o = op(m, 2 * r, sill, apex, r); y = apex - r
    recess("marmol", o, 1.0, ST * 0.92, glassy, W, 0.96, True, "glass")
    T = np.linspace(0, math.pi, 15)
    for r0, r1, z, c in ((r, r + 0.55, 0.22, OR), (r + 0.55, r + 0.85, 0.34, ST)):
        strip("marmol", [(m + r0 * math.cos(t), y + r0 * math.sin(t)) for t in T], [(m + r1 * math.cos(t), y + r1 * math.sin(t)) for t in T], c, W + z)
        for a, b in zip(T, T[1:]):
            k = (a + b) / 2; add("marmol", [(m + r1 * math.cos(a), y + r1 * math.sin(a), W), (m + r1 * math.cos(b), y + r1 * math.sin(b), W), (m + r1 * math.cos(b), y + r1 * math.sin(b), W + z), (m + r1 * math.cos(a), y + r1 * math.sin(a), W + z)], c, (math.cos(k), math.sin(k), 0))
    g = W - 0.9
    ring("hierro", m, y, 0.75, 0.86, IR, g, 14); ring("hierro", m, y, r * 0.86, r * 0.92, IR, g, 18)
    for t in np.linspace(0, math.pi, 8):
        bar("hierro", [(m + 0.85 * math.cos(t), y + 0.85 * math.sin(t)), (m + r * 0.9 * math.cos(t), y + r * 0.9 * math.sin(t))], 0.05, 0.03, IR, g) if False else limb("hierro", (m + 0.85 * math.cos(t), y + 0.85 * math.sin(t), g), (m + r * 0.9 * math.cos(t), y + r * 0.9 * math.sin(t), g), 0.04, 0.04, IR, 3)
    for v in (-0.85, 0.85):
        rect("hierro", m + v - 0.05, m + v + 0.05, sill, y - 0.3, IR, g)
    for v in (sill + 1.3, y - 1.9):
        rect("hierro", m - r, m + r, v - 0.05, v + 0.05, IR, g)
    for q in (-1, 1):
        ring("hierro", m + q * 1.55, y - 1.1, 0.5, 0.58, IR, g, 12); c = m + q * (r + 0.42)
        lat("marmol", [(0.38, sill), (0.38, sill + 0.2), (0.28, sill + 0.35), (0.26, y - 0.95), (0.44, y - 0.4), (0.44, y - 0.25)], OR, 9, c, W + 0.3)
        bx("marmol", c - 0.5, c + 0.5, y - 0.25, y + 0.1, W, W + 0.8, OR, "xXZYy"); ball("marmol", m + q * (r + 0.75), apex - 0.2, W + 0.05, 0.42, OR, 6, (1, 1, 0.4))
    bx("marmol", m - 0.4, m + 0.4, apex - 0.35, apex + 1.0, W, W + 0.65, OR); bal(m - r - 0.6, m + r + 0.6, 9.85, W + 0.65, 0.33)


def crest(m, W, clock):
    """Cherubs and scrolls round the clock (or the shield)."""
    bx("marmol", m - 3.0, m + 3.0, TOP, TOP + 1.1, W - 1.0, W - 0.1, ST); yc = TOP + 3.35
    flat("marmol", [(m - 3.0, TOP + 1.1), (m + 3.0, TOP + 1.1), (m + 1.0, TOP + 3.2), (m - 1.0, TOP + 3.2)], OR * 0.95, W - 0.35); flat("marmol", [(m + 3.0, TOP + 1.1), (m - 3.0, TOP + 1.1), (m - 1.0, TOP + 3.2), (m + 1.0, TOP + 3.2)][::1], OR * 0.95, W - 0.37)
    with at(0, m, W - 0.25, yc):
        T = np.linspace(0, 2 * math.pi, 21)[:-1]
        slab("marmol", [(1.38 * math.cos(t), 1.38 * math.sin(t)) for t in T], -0.45, 0.3, OR)
        if clock:
            ring("marmol", 0, 0, 0.75, 1.22, (0.95, 0.94, 0.91), 0.34, 20)
            for k in range(12):
                t = k * math.pi / 6; limb("hierro", (1.0 * math.sin(t), 1.0 * math.cos(t), 0.36), (1.18 * math.sin(t), 1.18 * math.cos(t), 0.36), 0.05, 0.05, IR, 3)
            limb("hierro", (0, 0, 0.4), (0.85, 0.3, 0.4), 0.06, 0.03, IR, 3); limb("hierro", (0, 0, 0.4), (-0.35, 0.5, 0.4), 0.07, 0.04, IR, 3)
        else:
            for k in range(9):
                t = math.pi * k / 8; limb("marmol", (0.35 * math.cos(t), 0.35 * math.sin(t), 0.33), (1.1 * math.cos(t), 1.1 * math.sin(t), 0.33), 0.1, 0.14, ST, 4)
            ball("marmol", 0, 0, 0.3, 0.4, OR, 7)
    for q in (-1, 1):
        person("marmol", m + q * 1.9, TOP + 1.5, W - 0.4, 2.0, OR, q * 25, "sit", 0, True, False)
        for x, y, r in ((0.7, 1.5, 0.45), (1.5, 1.35, 0.35), (2.6, 1.45, 0.42)):
            ring("marmol", m + q * x, TOP + y, r * 0.4, r, OR, W - 0.05, 9)
    ball("marmol", m, TOP + 1.4, W - 0.1, 0.55, OR, 7)


def corner(L, clock):
    """The chamfered corner pavilion: rusticated base with its doorway, the great window, carved panels, the crest."""
    W = 0.35; h = L / 2
    wall("sillares", -h, h, FND, S1, GN, W, [op(0, 4.6, FND, 8.4, 0)]); recess("sillares", op(0, 4.6, -0.6, 8.4, 0), 1.3, GN * 0.88, (0.27, 0.29, 0.30), W, 1, True, "hierro")
    for q in (-1, 1):                                        # returns to the wall behind
        bx("sillares", q * h - 0.02, q * h + 0.02, FND, S1, -0.5, W, GN, "xX"); bx("marmol", q * h - 0.02, q * h + 0.02, S1, BAL, -0.5, W, ST, "xX")
    for v in np.linspace(-2.2, 2.2, 9):
        rect("hierro", v - 0.04, v + 0.04, -0.4, 6.2, IR * 1.7, W - 1.24)
    for y in (0.6, 3.2, 6.2):
        rect("hierro", -2.3, 2.3, y, y + 0.14, IR * 1.7, W - 1.22)
    disc("gilt", 0, 7.3, 0.45, (0.75, 0.6, 0.35), W - 1.2, 10)
    for q in (-1, 1):
        lat("sillares", [(0.6, FND), (0.6, 1.6), (0.42, 1.8), (0.38, 7.6), (0.55, 7.8), (0.55, 8.1)], GN * 1.05, 10, q * 2.75, W - 0.1)
        c = q * (h - 1.55); ring("arenisca", c, 6.1, 0.52, 0.8, OR, W + 0.45, 12); ball("arenisca", c, 6.1, W + 0.35, 0.48, OR, 8, (1, 1.1, 0.6))
        bx("sillares", c - 1.55, c + 1.55, FND, S1, W, W + 0.35, GN, "xXZ"); bx("marmol", c - 1.55, c + 1.55, S1, CO, W, W + 0.35, ST, "xXZ")
        bx("marmol", c - 1.3, c + 1.3, S1, 10.7, W + 0.35, W + 0.5, ST, "xXZY"); panel(c, W + 0.38); mask(c, W + 0.1)
        for y in np.arange(1.6, 9.0, 0.95):
            rect("sillares", c - 1.55, c + 1.55, y, y + 0.07, GN * 0.72, W + 0.375)
        for v in (-1.1, -0.37, 0.37, 1.1):
            bx("sillares", c + v - 0.2, c + v + 0.2, 8.7, 9.4, W + 0.35, W + 0.8, GN * 1.04, "xXZy")
        lat("marmol", [(0.6, TOP), (0.6, 24.0), (0.36, 24.3), (0.42, 24.9), (0.03, 27.0), (0, 27.0)], OR, 4, q * (h - 1.5), W - 3.2)
    wall("marmol", -h, h, S1, CO, ST, W, [op(0, 4.6, 10.9, 18.7, 2.3)]); big_window(0, 4.6, W, glassy=(0.33, 0.45, 0.50) if clock else (0.20, 0.36, 0.30))
    bx("arenisca", -0.35, 0.35, 8.5, 9.8, W, W + 0.7, OR); parapet(-h, h, W); crest(0, W, clock)
    if clock:                                                # iron tower with the gilded globe
        for x in (-1, 1):
            for z in (-1, 1):
                limb("hierro", (x * 0.75, 22.5, -2.2 + z * 0.75), (x * 0.42, 27.9, -2.2 + z * 0.42), 0.09, 0.07, IR, 4)
        for y, r in ((24.0, 0.68), (25.4, 0.6), (26.8, 0.5)):
            bx("hierro", -r, r, y, y + 0.14, -2.2 - r, -2.2 + r, IR)
        for y0, y1, r0, r1 in ((24.1, 25.4, 0.66, 0.58), (25.5, 26.8, 0.58, 0.48)):
            for a in range(4):
                with at(90 * a, 0, -2.2):
                    limb("hierro", (-r0, y0, r0), (r1, y1, r1), 0.04, 0.04, IR, 3); limb("hierro", (r0, y0, r0), (-r1, y1, r1), 0.04, 0.04, IR, 3)
        bx("hierro", -0.55, 0.55, 27.9, 28.6, -2.75, -1.65, IR)
        for a in range(4):
            with at(90 * a, 0, -2.2):
                letters("BANCO", 28.06, 0.62, 0.032, (0.8, 0.65, 0.35), "gilt")
        lat("hierro", [(0.55, 28.6), (0.8, 28.9), (0.74, 28.95), (0.4, 28.65)], IR, 10, 0, -2.2); ball("gilt", 0, 29.5, -2.2, 0.68, (0.92, 0.72, 0.34), 14)


def central(L):
    """Central pavilion of the long fronts: arch between two end piers, crest, flag; slate pyramid behind."""
    W = 0.55; h = L / 2; s = 7.0
    ops = [op(q * s, 1.7, 3.6, 8.2, 0) for q in (-1, 1)] + [op(0, 3.8, FND, 8.2, 0)]
    wall("sillares", -h, h, FND, S1, GN, W, ops); joints(-h, h, W, [(-7.9, -6.1), (-2.4, 2.4), (6.1, 7.9)])
    for o in ops[:2]:
        recess("sillares", o, 0.4, GN * 0.9, GL, W, 1, True, "glass")
    recess("sillares", op(0, 3.8, -0.6, 8.2, 0), 1.0, GN * 0.88, (0.28, 0.30, 0.31), W, 1, True, "hierro")
    a = [op(q * s, 1.7, 10.8, 14.9, 0) for q in (-1, 1)]; b = [op(q * s, 1.7, 17.0, 19.4, 0) for q in (-1, 1)]
    # the arch goes through both storeys: the wall in three strips
    for x0, x1, al in ((-h, -4.2, [a[0], b[0]]), (4.2, h, [a[1], b[1]])):
        wall("marmol", x0, x1, S1, S2, ST, W, al[:1]); wall("marmol", x0, x1, S2, CO, ST, W, al[1:])
    wall("marmol", -4.2, 4.2, S1, CO, ST, W, [op(0, 4.0, 10.9, 18.6, 2.0)]); big_window(0, 4.0, W, r=2.0, apex=18.6)
    for o in a + b:
        recess("marmol", o, 0.45, ST * 0.92, GL, W, 1, True, "glass"); bal(o[0] - 1.1, o[0] + 1.1, 9.85 if o[2] < 12 else 16.2, W + 0.3, 0.46, 0.95)
    for q in (-1, 1):
        bx("sillares", q * h - 0.01, q * h + 0.01, FND, S1, 0, W, GN, "xX"); bx("marmol", q * h - 0.01, q * h + 0.01, S1, CO, 0, W, ST, "xX")
        c = q * (h - 1.3); bx("marmol", c - 1.1, c + 1.1, S1, CO, W, W + 0.4, ST, "xXZ"); bx("sillares", c - 1.1, c + 1.1, FND, S1, W, W + 0.4, GN, "xXZ"); panel(c, W + 0.42, hw=0.55); mask(c, W)
        bx("marmol", q * 4.3 - 0.55, q * 4.3 + 0.55, S1, CO, W, W + 0.3, OR, "xXZ")
        person("marmol", q * 5.45, 17.0, W + 0.3, 2.7, OR, 0); bx("marmol", q * 5.45 - 0.4, q * 5.45 + 0.4, 16.1, 17.0, W, W + 0.7, ST)
        lat("sillares", [(0.5, FND), (0.5, 1.2), (0.38, 1.4), (0.34, 7.6), (0.5, 7.9), (0.5, 8.2)], GN * 1.05, 9, q * 2.4, W + 0.35)
    bx("sillares", -3.0, 3.0, 8.2, 9.0, W, W + 0.9, GN * 1.04, "xXZYy"); parapet(-h, h, W); crest(0, W, False)
    limb("steel", (0, 24.5, -1.8), (0, 33.5, -1.8), 0.09, 0.05, (0.85, 0.85, 0.85), 5)
    for k, c in enumerate(((0.76, 0.20, 0.18), (0.88, 0.72, 0.30), (0.76, 0.20, 0.18))):
        y1 = (33.3, 32.85, 31.95)[k]; y0 = (32.85, 31.95, 31.5)[k]
        for z in (-1.76, -1.84):
            with at(0):
                (rect("tela", 0.05, 2.6, y0, y1, c, z) if z > -1.8 else add("tela", [(0.05, y0, z), (2.6, y0, z), (2.6, y1, z), (0.05, y1, z)], c, (0, 0, -1)))
    # the slate pyramid with its glazed belt, cresting, lantern and spire
    K = lambda a, b0, b1, y: [(-a, y, b1), (a, y, b1), (a, y, b0), (-a, y, b0)]  # noqa: E731
    lv = [(9.0, -13.4, -1.6, 22.6), (8.2, -12.6, -2.4, 25.6), (8.2, -12.6, -2.4, 26.8), (1.9, -9.1, -5.9, 30.3)]
    for (p, q, r, y0), (p1, q1, r1, y1), m, c in zip(lv, lv[1:], ("pizarra", "pizarra", "lead"), (SL, SL * 1.3, SL * 1.15)):
        A_, B_ = K(p, q, r, y0), K(p1, q1, r1, y1)
        for i, n in enumerate(((0, 0.3, 1), (1, 0.3, 0), (0, 0.3, -1), (-1, 0.3, 0))):
            j = (i + 1) % 4; add(m, [A_[i], A_[j], B_[j], B_[i]], c, n)
    for z in (-2.35, -12.65):
        for x in np.arange(-7.6, 7.7, 0.95):
            add("glass", [(x - 0.32, 25.75, z), (x + 0.32, 25.75, z), (x + 0.32, 26.6, z), (x - 0.32, 26.6, z)], GL, (0, 0, 1 if z > -5 else -1))
    cresting([(-8.2, -2.4), (8.2, -2.4), (8.2, -12.6), (-8.2, -12.6)], 26.8)
    bx("pizarra", -1.8, 1.8, 30.2, 31.6, -9.0, -6.0, SL * 1.2); bx("lead", -2.1, 2.1, 31.6, 31.85, -9.3, -5.7, LD); cresting([(-1.9, -5.9), (1.9, -5.9), (1.9, -9.1), (-1.9, -9.1)], 31.85)
    lat("lead", [(0.7, 31.8), (0.35, 32.3), (0.25, 33.0), (0.4, 33.2), (0.12, 33.5), (0.05, 35.2), (0, 35.2)], SL * 1.1, 6, 0, -7.5); ball("lead", 0, 34.6, -7.5, 0.22, SL, 6)


def cresting(P, y, closed=True, h=0.55):
    """Iron cresting along a line: rail and spikes in one flat strip per side."""
    n = len(P)
    for i in range(n if closed else n - 1):
        a, b = np.array(P[i], float), np.array(P[(i + 1) % n], float); L = np.linalg.norm(b - a); d = (b - a) / L; m = np.array([-d[1], d[0]])
        k = max(1, round(L / 0.8))
        for s in (-1, 1):
            nn = (s * m[0], 0, s * m[1])
            p = lambda t, yy: (a[0] + d[0] * t + s * m[0] * 0.02, yy, a[1] + d[1] * t + s * m[1] * 0.02)  # noqa: E731
            add("hierro", [p(0, y + 0.18), p(L, y + 0.18), p(L, y + 0.27), p(0, y + 0.27)], IR, nn)
            for j in range(k):
                t = (j + 0.5) * L / k; add("hierro", [p(t - 0.1, y), p(t + 0.1, y), p(t, y + h)], IR, nn)


# ── Fronts, from left to right as seen from the street ───────────────────────
def front(L, prog):
    """prog: [(kind, width)] (one width None = the rest)."""
    rest = L - sum(w for _, w in prog if w); u = -L / 2
    for kind, w in prog:
        w = w or rest
        if kind == "a":
            arcade(u, u + w)
        elif kind == "p":
            arcade(u, u + w, False)
        elif kind == "t":
            trio(u, u + w); modillions(u, u + w, 0.55 + 0.25)
        elif kind == "b":
            blank(u, u + w)
        if kind != "t":
            modillions(u, u + w, 0.25)
        u += w


P_ = {0: [("b", 4.4), ("t", 10.0), ("b", None)],                      # Cubas: beside the Alcalá corner
      1: "corner", 2: [("b", None), ("t", 11.0), ("a", 38.0)], 3: "central", 4: [("a", None), ("t", 10.2), ("b", 3.6)], 5: "clock",
      6: "paseo", 7: [("p", None)], 8: [("b", None)], 9: [("b", None)], 10: [("b", None)], 11: [("p", None), ("b", 2.4)], 12: [("b", None)], 13: [("b", 2.4), ("p", None)]}
for a, b, L in sides(A):
    i = next(k for k in range(len(A)) if {A[k], A[(k + 1) % len(A)]} == {a, b})
    pr = P_[i]
    with side(a, b):
        if pr in ("corner", "clock"):
            corner(L, pr == "clock"); modillions(-L / 2, L / 2, 0.6)
        elif pr == "central":
            central(L); modillions(-L / 2, L / 2, 0.8)
        elif pr != "paseo":
            if i == 2:                                       # Alcalá, west wing: from the pavilion to the corner
                pr = pr[::-1]
            if i == 4:
                pr = pr[::-1]
            front(L, pr)
    if pr == "paseo":
        e = (np.array(b) - np.array(a)) / L; q = lambda t: tuple(np.array(a) + e * t)  # noqa: E731
        with side(a, q(70.0)):
            front(70.0, [("b", 3.6), ("t", 10.2), ("a", None)])
        with side(q(70.0), q(93.0)):
            central(23.0); modillions(-11.5, 11.5, 0.8)
        with side(q(93.0), b):
            front(L - 93.0, [("a", None), ("t", 10.2), ("b", 3.6)])

# string courses and the great cornice all round
mould("marmol", A, [(0.0, 9.05), (0.3, 9.3), (0.62, 9.4), (0.62, 9.75), (0.0, 9.86)], GN * 1.06)
mould("marmol", A, [(0.0, 15.45), (0.12, 15.5), (0.12, 15.8), (0.55, 15.95), (0.55, 16.15), (0.0, 16.25)], OR)
mould("marmol", A, [(0.0, 20.0), (0.25, 20.1), (0.25, CO + 0.8), (0.9, CO + 0.85), (1.0, 21.3), (1.15, 21.35), (1.15, 21.58), (-0.5, TOP)], OR)
# roofs: slate slope behind the parapet, lead above, cresting, inner decks round the courtyards
mould("pizarra", A, [(-0.5, TOP), (-1.4, 21.65), (-2.3, 24.9), (-2.6, 25.1)], [LD, SL, SL * 1.3])
R = grow(A, -5.6)
mould("lead", A, [(-2.6, 25.1), (-5.6, 26.9)], LD); cresting(R, 26.9)
deck("lead", R, 26.88, LD, COURTS)


def court(ringp, y1, holes=True):
    """Plain inner walls with rows of windows."""
    for a, b, L in sides(ringp):
        if L < 0.4:
            continue
        with side(b, a) if holes else side(a, b):
            rect("plaster", -L / 2, L / 2, 0.0, y1, ST * 0.97); n = int(L / 3.4)
            for k in range(n):
                u = -L / 2 + (k + 0.5) * L / n
                for y in np.arange(2.5, y1 - 2.5, 4.6):
                    rect("glass", u - 0.7, u + 0.7, y, y + 2.4, GL, 0.05)


for c in COURTS:
    court(c, 26.88); deck("suelo", c, 0.02, (0.66, 0.65, 0.63))
IN = [(-27.0, -37.4), (-17.4, -19.1), (-5.7, -29.2), (-13.5, -45.9)]
for a, b, L in sides(IN):
    with side(a, b):
        rect("plaster", -L / 2, L / 2, 0.0, 32.4, CRM := np.array((0.90, 0.89, 0.86)))
        for k in range(int(L / 2.6)):
            u = -L / 2 + (k + 0.5) * L / int(L / 2.6)
            for y in np.arange(2.5, 30, 4.1):
                rect("glass", u - 0.7, u + 0.7, y, y + 2.3, GL, 0.05)
mould("plaster", IN, [(0.0, 32.0), (0.3, 32.1), (0.3, 32.9), (-0.2, 32.95), (-0.25, 32.4)], CRM); deck("lead", grow(IN, -0.2), 32.4, LD * 1.1)
c0 = np.mean(IN, 0)
for x, z, w, d, h in ((-4, -3, 4, 3, 2.0), (3, 2, 5, 3, 2.4), (-1, 5, 3, 3, 1.6), (4, -4, 3, 3, 1.5)):
    with at(32, c0[0], c0[1]):
        bx("metal", x - w / 2, x + w / 2, 32.4, 32.4 + h, z - d / 2, z + d / 2, (0.80, 0.81, 0.81))

for x, z, a, w, d, h in ((26, -14.5, 30, 8, 3, 1.4), (38, -9.5, 30, 7, 3, 1.4), (7, 2, -58, 11, 3, 1.6), (12, 20.5, 30, 7, 3, 1.3), (21, 24, 30, 7, 3, 1.3), (30, 27.5, 30, 6, 3, 1.3),
                         (45, 13, -58, 14, 3.6, 1.6), (41, 25, -58, 7, 3.5, 1.3), (47, -5, 30, 6, 6, 1.5), (54, -13, 30, 7, 5, 1.6), (15, 68, 0, 5, 7, 1.4), (-60, -13, -32, 7, 6, 1.8),
                         (-6, -66, 0, 9, 14, 2.6), (7.5, -58, 32, 6, 5, 2.2), (-14, -58, -32, 7, 5, 2.4), (32, -37, 32, 7, 6, 1.8), (-41, -38, -32, 9, 5, 2.4)):
    with at(-a, x, z):                                       # plant rooms and machinery round the glazed halls
        bx("metal", -w / 2, w / 2, 26.88, 26.88 + h, -d / 2, d / 2, (0.78, 0.79, 0.79)); bx("steel", -w / 2 + 0.3, w / 2 - 0.3, 26.88 + h, 27.0 + h, -d / 2 + 0.3, d / 2 - 0.3, (0.52, 0.54, 0.55))


def skylight(P, y0, y1, ins, y2, n=4):
    """A glazed pyramid: kerb, slopes with their bars, small top."""
    mould("plaster", P, [(0.5, 26.8), (0.5, y0), (0.0, y0 + 0.1)], ST); T = grow(P, -ins); T0 = [(x, y0 + 0.1, z) for x, z in P]; T1 = [(x, y1, z) for x, z in T]
    c = np.mean(P, 0)
    for i in range(len(P)):
        j = (i + 1) % len(P); m = (np.array(P[i]) + np.array(P[j])) / 2 - c
        add("glass", [T0[i], T0[j], T1[j], T1[i]], (0.56, 0.66, 0.66), (m[0], 6, m[1])); add("glass", [T1[i], T1[j], (c[0], y2, c[1])], (0.60, 0.70, 0.69), (m[0], 9, m[1]))
        for k in range(n + 1):
            f = k / n; a = np.array(T0[i]) * (1 - f) + np.array(T0[j]) * f; b = np.array(T1[i]) * (1 - f) + np.array(T1[j]) * f
            if k < n:
                limb("steel", a, b, 0.08, 0.08, LD * 1.2, 3)
        limb("steel", T1[i], (c[0], y2, c[1]), 0.1, 0.1, LD * 1.2, 3); limb("steel", T1[i], T1[j], 0.08, 0.08, LD * 1.2, 3)


skylight(HALL, 28.0, 31.0, 7.0, 33.4, 5)
skylight(SKY[0], 27.4, 29.4, 3.0, 30.6); skylight(SKY[1], 27.4, 29.4, 3.0, 30.6); skylight(SKY[2], 27.4, 29.2, 3.0, 30.0)
save("Q4889526", footprint=None)
