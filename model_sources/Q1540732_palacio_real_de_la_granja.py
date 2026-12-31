"""
Palacio Real de La Granja de San Ildefonso (Q1540732), Real Sitio de San Ildefonso (Segovia) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Teodoro Ardemans (first palace and Real Colegiata, 1721–1724, died 1726), enlarged by Andrea
Procaccini and Sempronio Subisati (the two open courtyards, 1727–1737) and with the garden façade designed by
Filippo Juvarra (died 1736) and built by Giovanni Battista Sacchetti (died 1764), 1736–1739. Public domain.

What is modelled: the palace round its inner courtyard, the Real Colegiata de la Santísima Trinidad in the
middle of the town front (its central dome with lantern and spire, the two bell towers with their slate cupolas
and spires, the curved front), the two open courtyards of the town front — the Patio de la Herradura (west of the
Colegiata, closed by the horseshoe-shaped bay that gives it its name) and the Patio de Coches (east), both with
their paved floors and the railings that close them — and the garden façade towards the parterre with Juvarra's
giant order of fluted Corinthian columns and pilasters, its balustrade and the attic with the royal arms and
statues, plus the paved terrace in front of it. Not modelled: the gardens, the Casa de Oficios, the Casa de
Canónigos, the Antigua Casa de las Damas and the other buildings of the town.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 1253415 and way 83805660: the outlines of the palace, its inner courtyard, its wings and the
  Colegiata, read as the walls of the model (© OpenStreetMap contributors, ODbL), and the direction of the long axis,
  38.84°: the garden front faces 128.84°, the town front 308.84°.
- IGN building heights (MDSnE, 2.5 m) for the eaves and ridges: wings 12 and 17 m, inner wings 13.5, belvederes beside the
  garden front 21, stair pavilions 18 and 24 without the spire, transept 16, dome and lantern above 38 m; PNOA orthophoto
  for the roofs, the lantern of the east block and the clock tower over the Patio de la Herradura.
- Photographs (Wikimedia Commons) for the fronts: Juvarra's centre with its giant order, attic, clocks, arms and
  trophies; the wings with two orders, pediments, balconies and round-hooded dormers; the horseshoe bay with its clock
  tower between two pavilions with oval windows; the arcaded front of the Patio de Coches; the towers, the drum with its
  ribs and the tall lantern of the Colegiata. Heights of the spires scaled from them (±1.5 m).

Axes (docs/MODEL_SPEC.md): +Y up, the garden façade faces +Z (heading 128.84°), +X to the north-east (Patio de
Coches); origin on the ground at the centroid of the OSM outline of the palace.

    python model_sources/Q1540732_palacio_real_de_la_granja.py   -> models/Q1540732/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from archkit import op  # noqa: E402

PL, GR, ST, SL, LE, GL, FE, WD = "plaster", "sillares", "stone", "pizarra", "lead", "glass", "hierro", "madera"
OCHRE, PINK, YELLOW = (0.89, 0.805, 0.70), (0.885, 0.765, 0.68), (0.89, 0.80, 0.65)
GRAN, GRAN_L, GRAN_D = (0.78, 0.755, 0.705), (0.855, 0.83, 0.775), (0.64, 0.62, 0.58)
SLATE, SLATE_D, LEAD = (0.335, 0.345, 0.37), (0.265, 0.275, 0.30), (0.50, 0.52, 0.545)
PANE, SHUT, IRON, WOOD = (0.13, 0.14, 0.16), (0.87, 0.87, 0.855), (0.12, 0.12, 0.13), (0.24, 0.17, 0.11)
SETTS, SAND, BRICK = (0.70, 0.67, 0.61), (0.76, 0.70, 0.60), (0.60, 0.33, 0.24)
F0 = -3.5


def shutters(u, y, w, h, d=0.05, arch=False):
    """White louvred shutters in two leaves with their frame."""
    if arch:
        flat(WD, [(u - w / 2, y), (u + w / 2, y), (u + w / 2, y + h - w / 2)] + [(u + w / 2 * math.cos(t), y + h - w / 2 + w / 2 * math.sin(t)) for t in (0.8, 1.57, 2.34)] + [(u - w / 2, y + h - w / 2)], SHUT, d)
    else:
        rect(WD, u - w / 2, u + w / 2, y, y + h, SHUT, d)
    for s in (-1, 1):
        rect(WD, *sorted((u + s * 0.12 * w, u + s * 0.42 * w)), y + 0.10 * h, y + 0.46 * h, (0.70, 0.70, 0.69), d + 0.02)
        rect(WD, *sorted((u + s * 0.12 * w, u + s * 0.42 * w)), y + 0.53 * h, y + (0.80 if arch else 0.92) * h, (0.70, 0.70, 0.69), d + 0.02)


def frame(u, y, w, h, t=0.26, d=0.10, c=GRAN):
    rect(ST, u - w / 2 - t, u + w / 2 + t, y - 0.12, y + h + t, c, 0.03)


def balcony(u, y, w):
    bx(ST, u - w / 2, u + w / 2, y - 0.24, y, 0.0, 0.62, GRAN_L, "xXZYy")
    for v in (0.12, 0.92):
        bx(FE, u - w / 2 + 0.05, u + w / 2 - 0.05, y + v, y + v + 0.06, 0.52, 0.58, IRON, "ZY")
    n = max(4, int(w / 0.32))
    for i in range(n + 1):
        x = u - w / 2 + 0.05 + (w - 0.16) * i / n
        rect(FE, x, x + 0.05, y + 0.15, y + 0.93, IRON, 0.56)


def pediment(u, y, w, curved, h=0.62, d=0.36):
    top = [(u + w / 2 * math.cos(t), y + h * math.sin(t)) for t in (0.7, 1.57, 2.44)] if curved else [(u, y + h)]
    slab(ST, [(u - w / 2, y - 0.16), (u + w / 2, y - 0.16), (u + w / 2, y)] + top + [(u - w / 2, y)], 0.0, d, GRAN_L, back=False, skip=())


def pilaster(u, y0, y1, w=0.62, d=0.20, cap_=True):
    bx(ST, u - w / 2, u + w / 2, y0, y1, 0.0, d, GRAN, "xXZ")
    if cap_:
        bx(ST, u - w / 2 - 0.12, u + w / 2 + 0.12, y1 - 0.42, y1, 0.0, d + 0.13, GRAN_L, "xXZy")
        bx(ST, u - w / 2 - 0.09, u + w / 2 + 0.09, y0, y0 + 0.32, 0.0, d + 0.09, GRAN, "xXZY")


def dormer(u, y, w0, s=1.0, round_=True):
    """A slate dormer with its little window and the round hood of the palace; w0 = its face."""
    bx(SL, u - 0.72 * s, u + 0.72 * s, y - 0.5, y + 1.25 * s, w0 - 1.9 * s, w0, SLATE_D, "xXZ")
    rect(WD, u - 0.52 * s, u + 0.52 * s, y + 0.28 * s, y + 1.12 * s, SHUT, w0 + 0.03)
    for v in (-0.25, 0.25):
        rect(GL, u + v * s - 0.19 * s, u + v * s + 0.19 * s, y + 0.36 * s, y + 1.04 * s, PANE, w0 + 0.05)
    if round_:
        P = [(u - 0.95 * s, y + 1.2 * s), (u + 0.95 * s, y + 1.2 * s), (u + 0.62 * s, y + 1.68 * s), (u, y + 1.86 * s), (u - 0.62 * s, y + 1.68 * s)]
        slab(SL, P, w0 - 2.4 * s, w0 + 0.3 * s, SLATE_D, back=False)
        prism(LE, 0.10 * s, 0.0, y + 1.8 * s, y + 2.45 * s, LEAD, 4, u, w0 - 0.4 * s)
    else:
        slab(SL, [(u - 0.9 * s, y + 1.2 * s), (u + 0.9 * s, y + 1.2 * s), (u, y + 2.0 * s)], w0 - 2.4 * s, w0 + 0.2 * s, SLATE_D, back=False)


def urn(u, y, w, s=1.0, mat=ST, c=GRAN_L):
    lat(mat, [(0.24 * s, y), (0.15 * s, y + 0.22 * s), (0.36 * s, y + 0.62 * s), (0.30 * s, y + 0.88 * s), (0.10 * s, y + 1.02 * s), (0.0, y + 1.38 * s)], c, 7, u, w)


def body(L, E, c, y1=None):
    rect(PL, -L / 2, L / 2, 0.8, E, c)
    bx(GR, -L / 2 - 0.12, L / 2 + 0.12, F0, 0.8, -0.2, 0.18, GRAN_D, "xXZY")


def eave(L, E, d=0.55, h=0.7):
    cornice(ST, -L / 2 - d * 0.8, L / 2 + d * 0.8, E - h, h, d, GRAN_L, ends=True)


def wing(a, b, E=12.0, step=4.75, c=OCHRE, dorm=True, arches=False, rise=5.0, half=6.0):
    """The two-order wings of the garden side: pilasters, pediments and balconies, a blind attic and the dormers."""
    L = math.dist(a, b)
    with side(a, b):
        body(L, E, c)
        n = max(1, round(L / step))
        g = L / n
        for k in range(n + 1):
            u = min(max(-L / 2 + k * g, -L / 2 + 0.5), L / 2 - 0.5)
            pilaster(u, 0.8, 4.75)
            pilaster(u, 5.35, 10.0)
            bx(ST, u - 0.42, u + 0.42, 10.0, E - 0.55, 0.0, 0.16, GRAN, "xXZ")
        cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, 4.75, 0.6, 0.42, GRAN_L, ends=True)
        cornice(ST, -L / 2 - 0.4, L / 2 + 0.4, 10.0, 0.75, 0.50, GRAN_L, ends=True)
        eave(L, E, 0.45, 0.4)
        for k in range(n):
            u = -L / 2 + (k + 0.5) * g
            if arches:
                rect(ST, u - 1.35, u + 1.35, 0.8, 4.0, GRAN, 0.03)
                shutters(u, 0.95, 1.7, 2.9, 0.07, arch=True)
            else:
                frame(u, 1.1, 1.45, 2.6)
                rect(GL, u - 0.72, u + 0.72, 1.1, 3.7, PANE, 0.05)
                for v in (-0.36, 0.0, 0.36):
                    rect(FE, u + v - 0.03, u + v + 0.03, 1.1, 3.7, IRON, 0.10)
                bx(ST, u - 1.15, u + 1.15, 4.0, 4.2, 0.0, 0.24, GRAN_L, "xXZYy")
            frame(u, 5.45, 1.5, 3.15)
            shutters(u, 5.45, 1.5, 3.1)
            balcony(u, 5.38, 2.5)
            pediment(u, 9.05, 2.5, k % 2 == 1)
            rect(ST, u - 1.35, u + 1.35, 10.95, E - 0.6, tuple(np.array(GRAN) * 0.97), 0.02)
            if dorm:
                dormer(u, E + 0.55, -0.35 * half * 0.35 - 0.2)


def court_front(a, b, E=10.6, step=5.0, c=PINK, dorm=True, open_=(), plain=False, attic=False, oval=False):
    """The fronts of the courtyards and the town: a granite ground floor with arches and gates, balconies above."""
    L = math.dist(a, b)
    with side(a, b):
        body(L, E, c)
        n = max(1, round(L / step))
        g = L / n
        if not plain:
            rect(GR, -L / 2, L / 2, 0.8, 4.55, GRAN)
        for k in range(n + 1):
            u = min(max(-L / 2 + k * g, -L / 2 + 0.42), L / 2 - 0.42)
            if plain:
                if k in (0, n):
                    rect(ST, u - 0.42, u + 0.42, 0.8, E - 0.5, GRAN, 0.05)
            else:
                pilaster(u, 0.8, 4.55, 0.55, 0.16)
                pilaster(u, 5.2, 9.1, 0.55, 0.18)
        cornice(ST, -L / 2, L / 2, 4.55, 0.55, 0.32, GRAN_L)
        if attic:
            cornice(ST, -L / 2, L / 2, 9.3, 0.5, 0.34, GRAN_L)
        eave(L, E)
        for k in range(n):
            u = -L / 2 + (k + 0.5) * g
            if k in open_:                                             # a deep gate
                w = 2.5
                o = [(u - w / 2, 0.0), (u + w / 2, 0.0), (u + w / 2, 2.6), (u + 0.88, 3.48), (u, 3.85), (u - 0.88, 3.48), (u - w / 2, 2.6)]
                flat(ST, [(x + (x - u) * 0.28, y * 1.07) for x, y in o], GRAN_L, 0.05)
                flat(GL, o, (0.09, 0.085, 0.08), 0.08)
            else:
                frame(u, 1.2, 1.25, 2.1)
                rect(GL, u - 0.62, u + 0.62, 1.2, 3.3, PANE, 0.06)
                for v in (-0.3, 0.0, 0.3):
                    rect(FE, u + v - 0.03, u + v + 0.03, 1.2, 3.3, IRON, 0.10)
            frame(u, 5.35, 1.4, 2.9)
            shutters(u, 5.35, 1.4, 2.85)
            balcony(u, 5.25, 2.2)
            if attic:
                frame(u, 10.15, 1.3, 0.75, 0.2)
                rect(GL, u - 0.65, u + 0.65, 10.15, 10.9, PANE, 0.06)
            if dorm and k % 2 == (n // 2) % 2:
                dormer(u, E + 0.5, -0.9, 0.95)


def roof(x0, x1, z0, z1, E, h, inset=(None, None), c=SLATE, over=0.5):
    """A hipped slate roof on a rectangle, the ridge along the longer side."""
    x0, x1, z0, z1 = x0 - over, x1 + over, z0 - over, z1 + over
    if x1 - x0 >= z1 - z0:
        Q = [(x0, z1), (x1, z1), (x1, z0), (x0, z0)]
    else:
        Q = [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]
    r = hip(SL, Q, E, h, c, inset=inset)
    if r is not None:
        a, b = r
        tube_ridge(a, b, E + h)


def tube_ridge(a, b, y):
    L = math.dist(a, b)
    if L > 0.5:
        for p, q in ((a, b), (b, a)):
            with side(p, q):
                add(LE, [(-L / 2, y - 0.12, 0.2), (L / 2, y - 0.12, 0.2), (L / 2, y + 0.1, 0.0), (-L / 2, y + 0.1, 0.0)], LEAD, (0, 1, 1))


def chimney(x, z, y0, y1, s=0.55):
    with at(0, x, z):
        bx("ladrillo", -s, s, y0, y1, -s * 0.7, s * 0.7, BRICK, "xXzZ")
        bx(ST, -s - 0.12, s + 0.12, y1, y1 + 0.25, -s * 0.7 - 0.12, s * 0.7 + 0.12, GRAN_D, "xXzZYy")


# ── The garden side ──────────────────────────────────────────────────────────
def garden():
    """Juvarra's centre, x -27 to 36: the giant order, the entablature with its balustrade, and the raised attic."""
    E = 13.2
    for (xa, xb, z, n) in ((-27.0, -3.0, 29.1, 5), (-3.0, 12.6, 30.3, 3), (12.6, 36.3, 29.1, 5)):
        L = xb - xa
        mid = n == 3
        with side((xa, z), (xb, z)):
            body(L, E, OCHRE)
            g = (L - (0 if mid else 1.2)) / n
            sh = 0 if mid else (-0.6 if xa < 0 else 0.6)
            us = [sh - g * n / 2 + g * k for k in range(n + 1)]
            for k, u in enumerate(us):
                u = min(max(u, -L / 2 + 0.7), L / 2 - 0.7)
                if mid:                                                # engaged columns
                    prism(ST, 0.62, 0.52, 1.0, 10.1, GRAN, 12, u, 0.45, "")
                    bx(ST, u - 0.85, u + 0.85, 0.0, 1.0, 0, 1.3, GRAN_D, "xXZY")
                    lat(ST, [(0.55, 10.0), (0.62, 10.4), (0.92, 11.0), (0.92, 11.25)], GRAN_L, 12, u, 0.45)
                    bx(ST, u - 0.9, u + 0.9, 11.2, E, 0, 1.25, GRAN, "xXZ")
                else:
                    pilaster(u, 0.9, 11.2, 1.1, 0.36, False)
                    bx(ST, u - 0.72, u + 0.72, 10.0, 11.2, 0.0, 0.55, GRAN_L, "xXZy")
                    bx(ST, u - 0.7, u + 0.7, 0.8, 1.3, 0.0, 0.5, GRAN_D, "xXZY")
                    bx(ST, u - 0.6, u + 0.6, 11.2, 12.4, 0.0, 0.42, GRAN, "xXZ")
            w = 0.95 if mid else 0.0
            bx(ST, -L / 2, L / 2, 11.2, 11.75, 0, 0.22 + w * 0.5, GRAN, "xXZy")
            rect(ST, -L / 2, L / 2, 11.75, 12.4, GRAN, 0.16)
            cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, 12.3, 0.9, 0.95 + w, GRAN_L, ends=True)
            for k in range(n):
                u = (us[k] + us[k + 1]) / 2
                frame(u, 0.9, 1.7, 3.3, 0.3)
                rect(GL, u - 0.85, u + 0.85, 0.9, 4.2, PANE, 0.06)
                for s in (-1, 1):
                    rect(WD, *sorted((u + s * 0.06, u + s * 0.12)), 0.9, 4.2, SHUT, 0.09)
                rect(WD, u - 0.85, u + 0.85, 3.1, 3.2, SHUT, 0.09)
                frame(u, 5.9, 1.7, 3.3, 0.3)
                shutters(u, 5.9, 1.7, 3.3, 0.07)
                balcony(u, 5.75, 2.7 if not mid else 3.0)
                bx(ST, u - 1.3, u + 1.3, 9.5, 9.75, 0.0, 0.34, GRAN_L, "xXZYy")
                bar(ST, (u - 0.9, 5.2), (u + 0.9, 5.2), 0.3, GRAN_L, 0.08)
            if not mid:                                                # balustrade with urns
                bx(ST, -L / 2, L / 2, E, E + 0.3, -0.5, 0.35, GRAN, "zZY")
                balustrade(ST, -L / 2, L / 2, E + 0.3, 1.0, GRAN_L, 0.25, 0.62, 0.3)
                for u in us:
                    u = min(max(u, -L / 2 + 0.6), L / 2 - 0.6)
                    bx(ST, u - 0.55, u + 0.55, E + 0.3, E + 1.4, -0.2, 0.42, GRAN_L, "xXzZY")
                    urn(u, E + 1.4, 0.1, 1.25)
            else:                                                      # the attic: clocks, arms and trophies
                A = 18.6
                bx(ST, -L / 2 + 0.2, L / 2 - 0.2, E, E + 0.55, -6.0, 0.9, GRAN, "xXZY")
                bx(ST, -L / 2 + 0.6, L / 2 - 0.6, E + 0.5, A - 0.6, -6.0, 0.0, OCHRE, "xXzZ")
                cornice(ST, -L / 2 + 0.3, L / 2 - 0.3, A - 0.8, 0.8, 0.75, GRAN_L, ends=True)
                deck(LE, [(-L / 2 + 0.6, -6.0), (L / 2 - 0.6, -6.0), (L / 2 - 0.6, 0.0), (-L / 2 + 0.6, 0.0)], A, LEAD)
                for u in us:
                    u = min(max(u, -L / 2 + 1.1), L / 2 - 1.1)
                    bx(ST, u - 0.6, u + 0.6, E + 0.5, A - 0.7, 0.0, 0.45, GRAN, "xXZ")
                    lat(ST, [(0.40, E + 0.7), (0.52, E + 1.9), (0.40, E + 3.1), (0.26, E + 3.5), (0.32, E + 3.8), (0.0, E + 4.1)], GRAN_L, 8, u, 0.75)
                    bx(ST, u - 0.6, u + 0.6, A, A + 1.2, -0.7, 0.35, GRAN_L, "xXzZY")
                    lat(ST, [(0.62, A + 1.2), (0.72, A + 1.8), (0.42, A + 2.6), (0.22, A + 2.8), (0.28, A + 3.15), (0.0, A + 3.45)], GRAN_L, 8, u, -0.15)
                balustrade(ST, -L / 2 + 0.6, L / 2 - 0.6, A, 1.0, GRAN_L, 0.2, 0.62, 0.3)
                for s in (-1, 1):
                    disc(ST, s * g, E + 2.6, 1.15, GRAN_L, 0.10)
                    disc(ST, s * g, E + 2.6, 0.85, (0.86, 0.84, 0.79), 0.14)
                slab(ST, [(-1.3, E + 1.2), (-0.7, E + 0.8), (0.7, E + 0.8), (1.3, E + 1.2), (1.55, E + 3.0), (0.9, E + 4.1), (0, E + 4.6), (-0.9, E + 4.1), (-1.55, E + 3.0)], 0, 0.42, GRAN_L, back=False)
                disc(ST, 0, E + 2.5, 0.78, GRAN_D, 0.45, 10)
    roof(-26.5, 35.8, 14.6, 28.6, E + 0.25, 4.9, (6.5, 6.5), over=0.0)
    for x0, x1 in ((-21.5, -12.5), (21.8, 30.8)):                      # the belvederes with their balustrades
        R = [(x0, 13.0), (x1, 13.0), (x1, 22.0), (x0, 22.0)]
        for a, b, L in sides(R):
            with side(a, b):
                rect(SL, -L / 2, L / 2, 12.5, 19.6, SLATE)
                cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, 19.6, 0.6, 0.4, GRAN_L, ends=True)
                balustrade(ST, -L / 2, L / 2, 20.2, 1.0, GRAN_L, 0.0, 0.7, 0.28)
                for u in (-L / 2 + 0.35, 0.0, L / 2 - 0.35):
                    bx(ST, u - 0.35, u + 0.35, 20.2, 21.35, -0.4, 0.1, GRAN_L, "xXzZY")
        deck(LE, R, 20.2, (0.56, 0.46, 0.38))
    for x, z in ((-19, 25), (31.5, 21), (5.0, 17.0)):
        chimney(x, z, 14.0, 20.2)
    # the two long wings and the pavilion that closes the west one
    wing((-71.5, 28.7), (-27.0, 28.7), step=4.95, arches=False)
    wing((36.3, 28.9), (81.8, 28.9), step=5.05)
    wing((81.8, 28.9), (81.8, 17.4), step=5.7, half=5.0)
    court_front((81.8, 17.4), (41.0, 17.3), 12.0, 5.1, OCHRE, attic=True, open_=(1, 2, 3, 4, 5, 6))
    roof(36.0, 81.8, 17.4, 28.9, 12.0, 4.6, (0.02, None))
    roof(-71.5, -26.5, 14.0, 28.7, 12.0, 4.8, (6.5, 0.02))
    roof(-71.5, -56.4, 7.8, 28.6, 12.02, 5.2)


# ── The Patio de la Herradura ────────────────────────────────────────────────
def pavilion_front(a, b):
    """The end pavilions seen from the west gardens: two bays of windows and two of ovals, in pairs of pilasters."""
    L = math.dist(a, b)
    E = 12.0
    with side(a, b):
        body(L, E, OCHRE)
        n = 4
        g = L / n
        for k in range(n + 1):
            for d in ((-0.5, 0.5) if 0 < k < n else ((0.45, 1.35) if k == 0 else (-0.45, -1.35))):
                u = -L / 2 + k * g + d
                pilaster(u, 0.8, 4.75, 0.55)
                pilaster(u, 5.35, 10.0, 0.55)
        cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, 4.75, 0.6, 0.42, GRAN_L, ends=True)
        cornice(ST, -L / 2 - 0.4, L / 2 + 0.4, 10.0, 0.75, 0.50, GRAN_L, ends=True)
        eave(L, E, 0.45, 0.4)
        flip = 1 if (a[1] + b[1]) / 2 > 0 else -1                      # ovals towards the courtyard
        for k in range(n):
            u = -L / 2 + (k + 0.5) * g
            oval = (k > 1) if flip < 0 else (k < 2)
            if oval:
                frame(u, 1.3, 1.5, 1.0); rect(GL, u - 0.75, u + 0.75, 1.3, 2.3, PANE, 0.06)
                rect(ST, u - 1.15, u + 1.15, 2.9, 5.0, GRAN_L, 0.03)
                shutters(u, 2.7, 1.6, 3.4, 0.3, arch=True); balcony(u, 2.7, 2.2)
                P = lambda r, d: [(u + r * 1.15 * math.cos(t), 8.2 + r * 0.85 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 13)[:-1]]
                flat(ST, P(1.05, 0), GRAN_L, 0.05); flat(GL, P(0.68, 0), PANE, 0.09)
                pediment(u, 9.2, 2.0, True, 0.6)
            else:
                frame(u, 1.1, 1.5, 2.6); rect(GL, u - 0.75, u + 0.75, 1.1, 3.7, PANE, 0.06)
                for v in (-0.36, 0.0, 0.36):
                    rect(FE, u + v - 0.03, u + v + 0.03, 1.1, 3.7, IRON, 0.10)
                frame(u, 5.45, 1.5, 3.15); shutters(u, 5.45, 1.5, 3.1); balcony(u, 5.38, 2.4); pediment(u, 9.05, 2.4, k % 2 == 1)
        for u in (-L / 5, L / 5):
            dormer(u, E + 0.7, -1.4)


def horseshoe():
    pavilion_front((-71.5, 7.8), (-71.5, 28.7))
    pavilion_front((-71.6, -29.3), (-71.6, -10.3))
    court_front((-56.4, 7.8), (-71.5, 7.8), 12.0, 5.0, OCHRE, dorm=False, open_=())
    court_front((-71.6, -10.3), (-56.4, -10.2), 12.0, 5.0, OCHRE, dorm=False)
    for a, b in (((-56.4, 13.8), (-56.4, 7.8)), ((-56.4, -10.2), (-56.4, -14.7))):
        with side(a, b):
            body(math.dist(a, b), 12.0, OCHRE); eave(math.dist(a, b), 12.0, 0.45, 0.4)
    court_front((-31.6, 13.8), (-56.4, 13.8), 11.0, 4.96, OCHRE, open_=())
    court_front((-56.4, -14.7), (-31.6, -14.6), 11.0, 4.96, OCHRE, open_=())
    with side((-56.4, -14.7), (-31.6, -14.6)):                          # small roofs that lift the lower eaves to the ridge
        add(SL, [(-12.4, 11.0, 0.4), (12.4, 11.0, 0.4), (12.4, 12.6, -2.2), (-12.4, 12.6, -2.2)], SLATE, (0, 1, 1))
    roof(-71.6, -56.4, -29.3, -10.2, 12.02, 5.2)
    roof(-71.5, -26.9, -29.2, -14.9, 12.0, 4.8, (6.5, 6.5))
    # the concave bay: an arc in five flats, two orders of columns, arched windows
    C = [(-31.6, -14.6), (-31.6, -7.7), (-28.6, -5.0), (-27.2, -1.2), (-27.2, 0.6), (-28.6, 4.2), (-31.6, 6.7), (-31.6, 13.8)]
    for k, (a, b) in enumerate(zip(C, C[1:])):
        L = math.dist(a, b)
        with side(a, b):
            body(L, 10.6, (0.79, 0.745, 0.665))
            cornice(ST, -L / 2, L / 2, 4.75, 0.6, 0.42, GRAN_L)
            cornice(ST, -L / 2, L / 2, 9.7, 0.9, 0.55, GRAN_L)
            for s in (-1, 1):
                for y0, y1 in ((0.8, 4.75), (5.35, 9.75)):
                    prism(ST, 0.27, 0.24, y0, y1, GRAN_L, 8, s * (L / 2 - 0.45), 0.25, "")
            if L > 2.5:
                for y, h, sh in ((0.9, 3.3, False), (5.5, 3.6, True)):
                    o = [(-0.95, y), (0.95, y), (0.95, y + h - 0.95), (0.62, y + h - 0.3), (0, y + h), (-0.62, y + h - 0.3), (-0.95, y + h - 0.95)]
                    flat(ST, [(x * 1.35, y + (v - y) * 1.09) for x, v in o], GRAN_L, 0.04)
                    if sh:
                        shutters(0, y, 1.8, h, 0.08, arch=True)
                    else:
                        flat(GL, o, PANE, 0.08)
                balcony(0, 5.4, 2.3)
        up(SL, [(a[0] - 0.4, 10.6, a[1]), (b[0] - 0.4, 10.6, b[1]), (-24.0, 13.6, b[1] * 0.93), (-24.0, 13.6, a[1] * 0.93)], SLATE)
    with side((-27.6, -3.0), (-27.6, 3.0)):                             # the scrolled gable over the middle
        slab(ST, [(-1.9, 10.6), (1.9, 10.6), (1.7, 11.7), (1.0, 12.6), (0, 13.1), (-1.0, 12.6), (-1.7, 11.7)], -0.3, 0.35, GRAN_L)
        disc(GL, 0, 11.7, 0.6, PANE, 0.38, 12)
    # the attic behind it and the clock tower
    for a, b in (((-24.0, -10.5), (-24.0, 12.8)),):
        L = math.dist(a, b)
        with side(a, b):
            rect(ST, -L / 2, L / 2, 13.0, 16.2, GRAN)
            cornice(ST, -L / 2, L / 2, 15.8, 0.5, 0.35, GRAN_L)
            for u in (-8.2, 8.2):
                bx(ST, u - 1.6, u + 1.6, 13.0, 16.8, 0, 0.35, GRAN_L, "xXZY")
            for u in (-5.6, 5.6):
                rect(ST, u - 1.2, u + 1.2, 13.8, 15.4, GRAN_D, 0.04)
    deck(LE, [(-24.0, -10.5), (-13.0, -10.5), (-13.0, 12.8), (-24.0, 12.8)], 16.0, LEAD)
    R = [(-25.0, -4.6), (-19.6, -4.6), (-19.6, 1.8), (-25.0, 1.8)]
    for a, b, L in sides(R):
        with side(a, b):
            rect(ST, -L / 2, L / 2, 12.5, 19.6, GRAN)
            for s in (-1, 1):
                bx(ST, *sorted((s * (L / 2 - 0.9), s * L / 2)), 13.0, 19.4, 0, 0.18, GRAN_L, "xXZ")
            cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, 19.4, 0.6, 0.45, GRAN_L, ends=True)
            disc(ST, 0, 18.2, 1.0, GRAN_L, 0.08); disc(WD, 0, 18.2, 0.82, (0.88, 0.87, 0.83), 0.12)
            bar(FE, (0, 18.2), (0, 18.85), 0.08, IRON, 0.15); bar(FE, (0, 18.2), (0.45, 18.2), 0.08, IRON, 0.15)
            rect(GL, -0.6, 0.6, 13.6, 16.2, PANE, 0.06)
    cx, cz = -22.3, -1.4
    prev = None
    for hx, hz, y in ((2.9, 3.4, 20.0), (2.7, 3.2, 20.9), (2.1, 2.6, 21.6), (0.9, 1.1, 22.0), (0.0, 0.0, 22.1)):
        q = [(cx - hx, y, cz - hz), (cx + hx, y, cz - hz), (cx + hx, y, cz + hz), (cx - hx, y, cz + hz)]
        if prev:
            for i in range(4):
                up(LE, [prev[i], prev[(i + 1) % 4], q[(i + 1) % 4], q[i]] if hx else [prev[i], prev[(i + 1) % 4], q[0]], LEAD)
        prev = q
    for i in range(4):                                                 # iron belfry
        with at(45 + 90 * i, cx, cz):
            bx(FE, -0.06, 0.06, 22.0, 24.4, 0.75, 0.87, IRON, "xXzZ")
            add(FE, [(-0.06, 24.4, 0.87), (0.06, 24.4, 0.87), (0.06, 25.3, 0.05), (-0.06, 25.3, 0.05)], IRON, (0, 1, 1))
    lat("bronce", [(0.42, 22.8), (0.28, 23.2), (0.2, 23.7), (0.0, 23.8)], (0.30, 0.26, 0.18), 8, cx, cz)
    prism(FE, 0.09, 0.02, 25.2, 28.6, IRON, 4, cx, cz)
    lat(FE, [(0, 25.9), (0.2, 26.1), (0, 26.3)], IRON, 6, cx, cz)


# ── The middle: inner courtyard, stair towers, east block ────────────────────
def inner():
    ring_ = [(-3.1, -2.5), (12.5, -2.5), (12.5, 13.1), (-3.1, 13.1)]
    out = [(-6.0, -5.2), (15.2, -5.2), (15.2, 16.0), (-6.0, 16.0)]
    deck("empedrado", out, 0.05, SETTS)
    for a, b, L in sides(ring_):                                       # the gallery round the court (faces look inwards)
        with side(b, a):
            n = 5
            g = L / n
            for k in range(n):
                u = -L / 2 + (k + 0.5) * g
                o = [(u - 1.05, 0.0), (u + 1.05, 0.0), (u + 1.05, 2.7), (u + 0.74, 3.44), (u, 3.75), (u - 0.74, 3.44), (u - 1.05, 2.7)]
                flat(GR, [(u - g / 2, 0.0), o[0], o[6], o[5], o[4], (u, 4.6), (u - g / 2, 4.6)], GRAN, 0.0)
                flat(GR, [(u + g / 2, 0.0), (u + g / 2, 4.6), (u, 4.6), o[4], o[3], o[2], o[1]], GRAN, 0.0)
                bx(ST, u - g / 2 - 0.25, u - g / 2 + 0.25, 0, 4.4, 0, 0.18, GRAN_L, "xXZ")
            cornice(ST, -L / 2, L / 2, 4.4, 0.5, 0.3, GRAN_L)
    for (a, b, L), (c, d, _) in zip(sides(ring_), sides(out)):
        q = [(a[0], 4.9, a[1]), (b[0], 4.9, b[1]), (d[0], 5.6, d[1]), (c[0], 5.6, c[1])]
        up(SL, q, SLATE)
    for a, b, L in sides(out):
        E = 13.2 if a[1] > 15 and b[1] > 15 else 10.2
        with side(b, a):
            rect(PL, -L / 2, L / 2, 0.0, E, PINK)
            eave(L, E, 0.4, 0.5)
            for k in range(5):
                u = (k - 2) * L / 5
                frame(u, 6.0, 1.4, 2.8); shutters(u, 6.0, 1.4, 2.75)
    # the four wings round it
    for x0, x1, z0, z1, E, h, ins in ((-13.0, 22.0, -12.0, -5.2, 10.2, 3.4, (3.6, 3.6)), (-13.0, -6.0, -12.0, 16.0, 10.2, 3.4, (3.6, 0.02)), (15.2, 22.4, -12.0, 16.0, 10.2, 3.6, (3.6, 0.02))):
        roof(x0, x1, z0, z1, E, h, ins, over=0.15)
    for a, b in (((-13.0, 13.0), (-13.0, -12.0)), ((22.4, -12.0), (-13.0, -12.0))):
        L = math.dist(a, b)
        with side(b, a) if a[0] == b[0] else side(a, b):
            rect(PL, -L / 2, L / 2, 0.0, 10.2, YELLOW)
            for k in range(int(L / 5)):
                u = -L / 2 + (k + 0.5) * L / int(L / 5)
                rect(GL, u - 0.6, u + 0.6, 6.0, 8.4, PANE, 0.05)
    # stair towers with their stepped slate spires
    for x0, x1 in ((-22.0, -13.1), (22.1, 31.0)):
        R = [(x0, -23.2), (x1, -23.2), (x1, -14.2), (x0, -14.2)]
        cx, cz = (x0 + x1) / 2, -18.7
        for a, b, L in sides(R):
            with side(a, b):
                rect(PL, -L / 2, L / 2, 0.0, 18.0, (0.80, 0.74, 0.64))
                for s in (-1, 1):
                    for i in range(9):
                        w = 0.85 if i % 2 else 0.6
                        rect(ST, *sorted((s * (L / 2 - w), s * L / 2)), 9.0 + i, 9.94 + i, GRAN, 0.04)
                cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, 17.3, 0.8, 0.6, GRAN_L, ends=True)
                for u in (-1.6, 1.6):
                    for y, h in ((10.6, 1.8), (13.6, 1.9)):
                        frame(u, y, 1.15, h); rect(GL, u - 0.57, u + 0.57, y, y + h, PANE, 0.06)
                        rect(WD, u - 0.05, u + 0.05, y, y + h, SHUT, 0.08)
                    disc(GL, u, 16.5, 0.36, PANE, 0.05, 8)
                dormer(0.0, 18.9, -0.35, 0.9, False)
        with at(0, cx, cz):
            prism(SL, 5.0, 1.55, 18.05, 24.3, SLATE, 4, 0, 0, "")
            for r0, r1, y0, y1, c in ((1.95, 2.05, 24.2, 24.7, LEAD), (1.75, 1.05, 24.7, 25.9, SLATE_D), (1.35, 1.4, 25.9, 26.3, LEAD), (1.2, 0.55, 26.3, 27.4, SLATE_D), (0.9, 0.95, 27.4, 27.7, LEAD), (0.62, 0.30, 27.7, 29.2, SLATE_D), (0.30, 0.10, 29.2, 32.2, SLATE_D)):
                prism(SL if c is SLATE_D else LE, r0, r1, y0, y1, c, 4 if r0 > 0.7 else 8, 0, 0, "t")
        finial(cx, cz, 32.0, 0.34)
    # lower blocks between the towers and the Colegiata
    court_front((-5.7, -28.7), (-26.9, -29.2), 9.6, 5.2, YELLOW, dorm=False, plain=True)
    roof(-26.9, -5.7, -29.2, -23.2, 9.6, 2.6, (0.02, 0.02))
    up(SL, [(-26.9, 9.6, -23.2), (-5.7, 9.6, -23.2), (-5.7, 12.0, -12.0), (-26.9, 12.0, -12.0)], SLATE)
    court_front((36.4, -28.8), (15.8, -28.8), 9.6, 5.1, YELLOW, dorm=False, plain=True)
    roof(15.8, 36.4, -28.8, -23.2, 9.6, 2.6, (0.02, 0.02))
    up(SL, [(15.0, 9.6, -23.2), (41.0, 9.6, -23.2), (41.0, 11.8, -11.0), (15.0, 11.8, -11.0)], SLATE)
    # east block on the Patio de Coches with the lead-topped lantern
    court_front((41.0, 17.3), (41.0, -16.2), 10.6, 4.79, PINK, open_=(2, 3, 4, 6))
    up(SL, [(41.5, 10.6, 17.3), (41.5, 10.6, -16.2), (35.5, 13.6, -10.5), (35.5, 13.6, 14.0)], SLATE)
    for a, b, L in sides([(22.4, -10.5), (35.5, -10.5), (35.5, 14.0), (22.4, 14.0)]):
        with side(a, b):
            rect(PL, -L / 2, L / 2, 10.0, 15.0, OCHRE)
            cornice(ST, -L / 2 - 0.2, L / 2 + 0.2, 14.6, 0.5, 0.35, GRAN_L, ends=True)
    roof(22.4, 35.5, -10.5, 14.0, 15.1, 3.1)
    cx, cz = 28.9, 2.0
    prism(ST, 3.0, 2.8, 16.6, 17.6, GRAN, 8, cx, cz, "")
    prism(ST, 2.6, 2.6, 17.6, 21.0, (0.80, 0.77, 0.71), 8, cx, cz, "")
    for i in range(8):
        with at(45 * i, cx, cz):
            rect(WD, -0.62, 0.62, 18.6, 20.2, SHUT, 2.63); rect(GL, -0.5, 0.5, 18.7, 20.1, PANE, 2.66)
    lat(LE, [(2.9, 20.9), (3.1, 21.1), (3.1, 21.4), (2.6, 21.7), (2.2, 22.7), (1.3, 23.6), (0.5, 24.0), (0.42, 24.5), (0.62, 24.7), (0.3, 25.0), (0.0, 26.6)], LEAD, 16, cx, cz)


def finial(x, z, y, r=0.35, h=2.6):
    lat(LE, [(0.0, y), (r * 0.8, y + r * 0.35), (r, y + r), (r * 0.7, y + r * 1.75), (0.0, y + 2 * r)], (0.28, 0.29, 0.31), 8, x, z)
    prism(FE, 0.06, 0.04, y + 1.8 * r, y + h, IRON, 4, x, z)
    with at(0, x, z):
        bx(FE, -0.45, 0.45, y + h * 0.72, y + h * 0.72 + 0.1, -0.04, 0.04, IRON, "zZYyxX")


# ── The town side ────────────────────────────────────────────────────────────
def town():
    court_front((-26.9, -29.2), (-52.0, -29.2), 12.0, 5.0, OCHRE, attic=True, open_=(1, 2, 3))
    court_front((-60.0, -29.3), (-71.6, -29.3), 12.0, 5.8, OCHRE, attic=True)
    court_front((82.0, -28.6), (36.4, -28.9), 12.0, 5.07, OCHRE, attic=True, open_=(3, 4, 5))
    court_front((36.4, -16.2), (82.0, -16.1), 12.0, 5.07, OCHRE, attic=True, open_=(1, 2, 3, 4, 5, 6, 7))
    wing((82.0, -16.1), (82.0, -28.6), step=6.2)
    roof(36.4, 82.0, -28.8, -16.1, 12.0, 4.8)
    # the link to the outbuildings on the west
    court_front((-52.0, -29.2), (-52.1, -50.5), 9.0, 5.3, YELLOW, plain=True, open_=(2,))
    court_front((-60.0, -50.4), (-60.0, -29.3), 9.0, 5.3, YELLOW, plain=True, open_=(1,))
    with side((-52.1, -50.5), (-60.0, -50.4)):
        body(8.0, 9.0, YELLOW); eave(8.0, 9.0)
    roof(-60.0, -52.0, -50.5, -28.0, 9.0, 4.0, (None, 0.02))


def church():
    """The Colegiata: transept, nave and aisles, the two towers with the bowed front between them, the great dome."""
    P = PINK
    def plain(a, b, E, y0=0.0, q=True, base=True):
        L = math.dist(a, b)
        with side(a, b):
            rect(PL, -L / 2, L / 2, y0, E, P)
            if base:
                bx(GR, -L / 2 - 0.1, L / 2 + 0.1, F0, 0.9, -0.2, 0.16, GRAN_D, "xXZY")
            if q:
                for s in (-1, 1):
                    for i in range(int((E - y0 - 1) / 0.95)):
                        w = 1.0 if i % 2 else 0.7
                        rect(ST, *sorted((s * (L / 2 - w), s * L / 2)), y0 + 0.9 + i * 0.95, y0 + 1.8 + i * 0.95, GRAN, 0.04)
            cornice(ST, -L / 2 - 0.3, L / 2 + 0.3, E - 0.7, 0.7, 0.45, GRAN_L, ends=True)
        return L
    for s, x in ((-1, -6.5), (1, 15.8)):                               # transept arms with their tall blank walls
        a, b = ((x, -40.4), (x, -28.7)) if s < 0 else ((x, -28.7), (x, -40.4))
        plain(a, b, 14.2)
        with side(a, b):
            frame(0, 9.6, 1.3, 2.3); rect(GL, -0.65, 0.65, 9.6, 11.9, PANE, 0.06)
        # the little domed porches
        px = x + s * 1.4
        R = [(px - 1.4, -36.7), (px + 1.4, -36.7), (px + 1.4, -32.5), (px - 1.4, -32.5)]
        for c, d, L in sides(R):
            with side(c, d):
                rect(ST, -L / 2, L / 2, F0, 4.6, GRAN)
                cornice(ST, -L / 2 - 0.2, L / 2 + 0.2, 4.2, 0.5, 0.3, GRAN_L, ends=True)
        with side(a, b):
            flat(ST, [(-1.9, 4.7), (1.9, 4.7), (0, 5.8)], GRAN_L, 2.95)
            rect(GL, -0.75, 0.75, 0.1, 3.0, (0.2, 0.17, 0.14), 2.85)
            bx(ST, -1.1, 1.1, 3.0, 3.3, 2.8, 3.0, GRAN_L, "xXZYy")
        lat(SL, [(1.9, 4.7), (1.75, 5.6), (1.2, 6.5), (0.4, 7.0), (0.0, 7.4)], SLATE_D, 12, px, -34.6)
        # aisles in three storeys
        xa = -6.2 if s < 0 else 15.4
        a, b = ((xa, -49.9), (xa, -40.4)) if s < 0 else ((xa, -40.4), (xa, -49.9))
        L = plain(a, b, 10.3, q=False)
        with side(a, b):
            cornice(ST, -L / 2, L / 2, 4.3, 0.4, 0.25, GRAN_L)
            cornice(ST, -L / 2, L / 2, 7.5, 0.4, 0.25, GRAN_L)
            for u in (-3.1, 0.0, 3.1):
                frame(u, 1.4, 1.1, 1.5, 0.2); rect(GL, u - 0.55, u + 0.55, 1.4, 2.9, PANE, 0.06)
                frame(u, 4.9, 1.2, 2.3, 0.2); rect(GL, u - 0.6, u + 0.6, 4.9, 7.2, PANE, 0.06); rect(WD, u - 0.05, u + 0.05, 4.9, 7.2, SHUT, 0.09)
                frame(u, 8.2, 1.2, 0.9, 0.2); rect(GL, u - 0.6, u + 0.6, 8.2, 9.1, PANE, 0.06)
        q = [(xa + s * 0.5, 10.3, -49.9), (xa + s * 0.5, 10.3, -40.4), (4.65 + s * 6.25, 13.0, -40.4), (4.65 + s * 6.25, 13.0, -49.9)]
        up(SL, q, SLATE)
        with side(a, b):
            dormer(0, 11.0, -0.9, 0.8)
    for a, b in (((15.8, -40.4), (-6.5, -40.4)), ((-6.5, -28.7), (15.8, -28.7))):
        plain(a, b, 14.2)
    for s, x in ((-1, -1.6), (1, 10.9)):
        for z0, z1 in ((-51.0, -40.4), (-28.7, -12.2)):
            a, b = ((x, z0), (x, z1)) if s < 0 else ((x, z1), (x, z0))
            plain(a, b, 14.0, 8.0, q=False, base=False)
    roof(-6.5, 15.8, -40.4, -28.7, 14.2, 3.0)
    roof(-1.6, 10.9, -52.0, -40.0, 14.0, 2.8, (0.02, 0.02))
    roof(-1.6, 10.9, -28.7, -12.4, 14.0, 2.8, (0.02, None))
    # the great dome
    cx, cz = 4.65, -34.7
    prism(PL, 6.3, 6.3, 14.0, 20.6, P, 8, cx, cz, "")
    for i in range(8):
        with at(45 * i, cx, cz):
            frame(0, 16.2, 1.5, 2.5); rect(GL, -0.75, 0.75, 16.2, 18.7, (0.30, 0.36, 0.38), 6.36)
            rect(ST, -1.0, 1.0, 16.0, 19.0, GRAN_L, 6.33)
            for s in (-1, 1):
                bx(ST, *sorted((s * 1.75, s * 2.6)), 15.4, 19.7, 6.3, 6.62, GRAN, "xXZ")
            cornice(ST, -2.75, 2.75, 19.6, 1.0, 0.75, GRAN_L, 6.3)
        with at(45 * i + 22.5, cx, cz):
            urn(0, 20.6, 7.1, 1.0)
    prism(ST, 7.05, 7.05, 20.5, 20.62, GRAN_L, 8, cx, cz)
    prev = (6.55, 20.62)
    for r, y in ((6.35, 21.9), (5.7, 23.4), (4.6, 24.8), (3.3, 25.8), (2.5, 26.2)):
        prism(SL, prev[0], r, prev[1], y, SLATE, 8, cx, cz, "")
        prev = (r, y)
    prism(ST, 2.75, 2.75, 26.1, 26.7, GRAN_L, 8, cx, cz)
    prism(ST, 2.05, 2.0, 26.7, 31.8, (0.82, 0.755, 0.655), 8, cx, cz, "")
    for i in range(8):
        with at(45 * i, cx, cz):
            rect(GL, -0.42, 0.42, 27.4, 30.0, PANE, 2.08)
            rect(ST, -0.6, 0.6, 30.3, 31.1, GRAN_L, 2.07)
        with at(45 * i + 22.5, cx, cz):
            bx(ST, -0.24, 0.24, 26.7, 31.4, 1.95, 2.5, GRAN, "xXZ")
    prism(ST, 2.35, 2.6, 31.4, 32.0, GRAN_L, 8, cx, cz)
    for (r0, y0), (r1, y1), m in (((2.35, 32.0), (1.5, 33.0), SL), ((1.5, 33.0), (0.75, 33.9), SL), ((0.55, 33.9), (0.55, 34.5), LE), ((0.85, 34.5), (0.8, 34.8), LE), ((0.6, 34.8), (0.42, 35.8), SL), ((0.42, 35.8), (0.12, 40.4), SL)):
        prism(m, r0, r1, y0, y1, SLATE_D if m == SL else LEAD, 8, cx, cz)
    finial(cx, cz, 40.3, 0.55, 3.8)
    # the towers
    for s, x0, x1 in ((-1, -6.5, 0.2), (1, 9.1, 15.8)):
        cx, cz = (x0 + x1) / 2, -53.3
        R = [(x0, -56.6), (x1, -56.6), (x1, -50.0), (x0, -50.0)]
        for a, b, L in sides(R):
            with side(a, b):
                rect(PL, -L / 2, L / 2, F0, 17.0, P)
                rect(GR, -L / 2, L / 2, F0, 4.2, GRAN, 0.05)
                for y0, y1 in ((0.0, 4.2), (4.6, 7.6), (7.9, 10.5), (11.0, 16.0)):
                    for q in (-1, 1):
                        bx(ST, *sorted((q * (L / 2 - 1.35), q * (L / 2 - 0.05))), y0, y1, 0.0, 0.28, GRAN, "xXZ")
                for y, d in ((4.2, 0.4), (7.5, 0.35), (10.5, 0.6), (16.0, 0.6)):
                    cornice(ST, -L / 2 - d * 0.6, L / 2 + d * 0.6, y, 0.55, d, GRAN_L, ends=True)
                for y, h in ((1.4, 1.9), (5.1, 2.0), (8.5, 1.1)):
                    frame(0, y, 1.2, h, 0.25); rect(GL, -0.6, 0.6, y, y + h, PANE, 0.09)
                o = [(-0.85, 11.4), (0.85, 11.4), (0.85, 13.9), (0.6, 14.5), (0, 14.75), (-0.6, 14.5), (-0.85, 13.9)]
                flat(ST, [(u * 1.35, 11.4 + (y - 11.4) * 1.12) for u, y in o], GRAN_L, 0.05)
                flat(GL, o, (0.10, 0.09, 0.08), 0.09)
                lat("bronce", [(0.42, 12.2), (0.3, 12.7), (0.22, 13.3), (0.0, 13.4)], (0.33, 0.27, 0.17), 8, 0, 0.0)
                slab(ST, [(-1.7, 16.5), (1.7, 16.5), (1.2, 17.1), (0, 17.5), (-1.2, 17.1)], -0.3, 0.45, GRAN_L)
        deck(ST, R, 16.6, GRAN)
        prism(ST, 2.85, 2.85, 16.6, 18.0, P, 8, cx, cz, "")
        prism(ST, 3.0, 3.2, 18.0, 18.5, GRAN_L, 8, cx, cz)
        prev = (2.9, 18.5)
        for r, y in ((2.75, 19.4), (2.2, 20.5), (1.3, 21.3), (0.65, 21.7)):
            prism(SL, prev[0], r, prev[1], y, SLATE, 8, cx, cz, "")
            prev = (r, y)
        for r0, r1, y0, y1 in ((0.75, 0.7, 21.6, 22.0), (0.45, 0.42, 22.0, 22.6), (0.6, 0.5, 22.6, 22.85), (0.30, 0.08, 22.85, 25.6)):
            prism(LE if r0 > 0.32 else SL, r0, r1, y0, y1, LEAD if r0 > 0.32 else SLATE_D, 8, cx, cz)
        finial(cx, cz, 25.5, 0.32, 2.3)
    # the bowed front between them
    F = [(9.1, -56.2), (7.4, -57.7), (5.6, -58.3), (3.7, -58.3), (1.9, -57.7), (0.2, -56.2)]
    for k, (a, b) in enumerate(zip(F, F[1:])):
        L = math.dist(a, b)
        with side(a, b):
            rect(PL, -L / 2, L / 2, F0, 13.4, P)
            rect(GR, -L / 2, L / 2, F0, 4.2, GRAN, 0.05)
            for s in (-1, 1):
                rect(ST, *sorted((s * (L / 2 - 0.3), s * L / 2)), 0, 13.0, GRAN, 0.1)
            for y, d in ((4.2, 0.4), (7.5, 0.35), (10.5, 0.5), (13.0, 0.6)):
                cornice(ST, -L / 2 - 0.15, L / 2 + 0.15, y, 0.5, d, GRAN_L)
            if k % 2 == 0:
                for y, h in (((1.0, 2.6), (5.0, 2.0), (8.4, 1.3)) if k != 2 else ((0.1, 3.4), (5.0, 2.2), (8.4, 1.4))):
                    frame(0, y, 1.0, h, 0.2); rect(GL, -0.5, 0.5, y, y + h, PANE, 0.08)
        up(SL, [(a[0], 13.4, a[1]), (b[0], 13.4, b[1]), (4.65, 15.0, -52.5)], SLATE)


def filling():
    """The flat valleys under the roofs, on the mapped outlines, so that no gap is left between one roof and the next."""
    D = json.loads(Path(__file__).with_name("Q1540732_osm.json").read_text("utf-8"))
    deck(SL, D["palace"]["outline"][0], 8.85, SLATE_D, holes=[[(-6.0, -5.2), (15.2, -5.2), (15.2, 16.0), (-6.0, 16.0)]])
    deck(SL, D["colegiata"]["outline"][0], 8.85, SLATE_D)


def grounds():
    deck("empedrado", [(-71.4, -14.4), (-24.5, -14.4), (-24.5, 13.8), (-71.4, 13.8)], 0.05, SETTS)
    deck("empedrado", [(41.0, -16.1), (82.0, -16.1), (82.0, 17.4), (41.0, 17.4)], 0.05, SETTS)
    for k in range(5):                                                 # pale lines of the paving
        z = -10.0 + 5.2 * k
        add("suelo", [(43.0, 0.09, z), (80.0, 0.09, z), (80.0, 0.09, z + 0.5), (43.0, 0.09, z + 0.5)], (0.80, 0.77, 0.70), (0, 1, 0))
        if abs(z) < 9:
            add("suelo", [(-69.0, 0.09, z), (-34.0, 0.09, z), (-34.0, 0.09, z + 0.5), (-69.0, 0.09, z + 0.5)], (0.80, 0.77, 0.70), (0, 1, 0))
    T = [(-71.5, 28.5), (82.0, 28.5), (82.0, 38.0), (-71.5, 38.0)]
    deck("suelo", T, 0.06, SAND)
    for a, b, L in sides(T):
        with side(a, b):
            rect(GR, -L / 2, L / 2, F0, 0.06, GRAN_D)
    with side((-3.0, 31.6), (12.6, 31.6)):                              # steps before the middle doors
        for i in range(3):
            bx(GR, -8.6 - 0.4 * i, 8.6 + 0.4 * i, 0.0, 0.5 - 0.16 * i, 0.4 * i - 1.0, 0.4 * (i + 1), GRAN, "xXZY")
    for x, z0, z1 in ((-71.4, -10.0, 7.6), (81.8, -16.0, 17.2)):       # the railings of the two open courtyards
        a, b = ((x, z0), (x, z1)) if x < 0 else ((x, z1), (x, z0))
        L = math.dist(a, b)
        with side(a, b):
            bx(GR, -L / 2, L / 2, 0.0, 0.7, -0.3, 0.3, GRAN, "zZY")
            for y in (0.95, 2.7):
                bx(FE, -L / 2, L / 2, y, y + 0.08, -0.04, 0.04, (0.10, 0.16, 0.13), "zZY")
            for i in range(int(L / 0.45)):
                u = -L / 2 + 0.2 + i * 0.45
                rect(FE, u, u + 0.05, 0.7, 3.0, (0.10, 0.16, 0.13), 0.0)
            for i in range(5):
                u = -L / 2 + 0.6 + i * (L - 1.2) / 4
                bx(GR, u - 0.55, u + 0.55, 0, 3.3, -0.55, 0.55, GRAN_L, "xXzZ")
                bx(ST, u - 0.7, u + 0.7, 3.3, 3.6, -0.7, 0.7, GRAN_L, "xXzZYy")
                urn(u, 3.6, 0, 1.1)


def main():
    for f in (garden, horseshoe, inner, town, church, filling, grounds):
        f()
    save("Q1540732", None, vary=0.07, freq=0.05)


if __name__ == "__main__":
    main()
