"""
Florence Cathedral — Cattedrale di Santa Maria del Fiore (Q191739), with Giotto's Campanile and the Baptistery of
San Giovanni on the Piazza del Duomo and Piazza San Giovanni, Florence — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monuments: the cathedral by Arnolfo di Cambio (begun 1296, died 1302), Francesco Talenti and the commission of
1364–1367 (tribunes), Filippo Brunelleschi (dome 1420–1436, lantern finished 1461, died 1446), the neo-Gothic
façade by Emilio De Fabris (1876–1887, died 1883); the campanile by Giotto, Andrea Pisano and Francesco Talenti
(1334–1359); the baptistery (11th–12th c.). Public domain.

What is modelled: Dome on its pointed «quarto acuto» profile, springing at 55 m, with its eight marble ribs and the lantern, ball and cross to 114.5 m; drum with its splayed round windows, the bare band of pietra forte and the one finished stretch of gallery (south-east); the three tribunes with their chapels, blind arches, sloping buttresses and half-domes; the four exedrae; the nave with its windows and bracketed gallery; the 19th-century front with portals, rose, gallery of the apostles and piers; the Campanile (84.7 m) with its storeys and windows; the Baptistery with its doors, arches, white roof and scarsella. The marble facing (white, green and pink) is real geometry, a few centimetres proud.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 43768260 (outline) and its building:parts 397848200 (dome, octagon 52.7 m across the
  faces), 756472868 (drum), 398015279 (lantern), 358335221 + 756472867 (central nave, 21.6 m wide),
  398010693–398010699 (tribune cores and the four exedrae, Ø 13.6 m); way 251650632 (campanile, 14.6 × 14.3 m,
  with its top part 251650638 and the balustrade 303998609 at 80 m); way 166821303 (baptistery, 34 m across the
  faces) with its parts 252113556–252113558; relations 310421 (Piazza del Duomo) and 310423 (Piazza San Giovanni).
- Heights: it.wikipedia — the dome springs at about 55 m, drum 13 m, external diameter 54.8 m, lantern 21 m, total
  114.5 m (en.wikipedia), terrace at the foot of the lantern 91 m; nave vaults springing at 23 m, extrados ≈ 45 m
  (OSM ridge 45 m); campanile 84.7 m, 14.45 m square. Storeys of the campanile, the levels of the tribunes,
  exedrae, clerestory and façade (central gable ≈ 50 m, aisle sections ≈ 33.5 m) and of the baptistery (orders
  at 11, 20.5 and 26 m, roof to 31 m, lantern to 36.8 m) were estimated on Wikimedia Commons photos scaled by the
  OSM widths (±10 %).

Axes (docs/MODEL_SPEC.md): +Y up, +Z points to heading 271.4° (the façade of the cathedral faces west, 1.4° north of
it), +X to 181.4° (south: the campanile stands at +X). Origin on the ground under the centre of the dome
(the centre of the lantern of OSM part 398015279); the façade is at z = 108, the baptistery centred at z = 152.7.

    python model_sources/Q191739_santa_maria_del_fiore.py   -> models/Q191739/model.glb (+ triangles in meta.json)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403


WHITE = (0.88, 0.862, 0.82)       # Carrara marble, weathered
LIGHT = (0.91, 0.895, 0.86)       # cornices, ribs, lantern
SHADE = (0.68, 0.66, 0.615)
GREEN = (0.235, 0.30, 0.265)       # Prato serpentine
PINK = (0.72, 0.55, 0.5)          # Maremma marble
TILE = (0.56, 0.37, 0.285)
TILE_D = (0.49, 0.335, 0.265)
FORTE = (0.50, 0.42, 0.33)         # bare pietra forte under the dome
GLASS, DARK = (0.12, 0.13, 0.15), (0.09, 0.09, 0.09)
GOLD, BRONZE = (0.74, 0.57, 0.24), (0.21, 0.255, 0.21)
WOOD, MOSAIC = (0.30, 0.18, 0.105), (0.62, 0.50, 0.30)
MA, TE = "marmol", "teja"

FOOT = -3.0
XC, AW, NW = -0.5, 22.1, 10.8                       # nave axis; half widths of the aisles and of the clerestory
Z0, Z1 = 26.0, 106.4                               # nave from the octagon to the front
A8, D8 = 26.3, 25.9                                 # apothems of the crossing octagon and of the drum
T8 = math.tan(math.pi / 8)


# ── The marble facing ────────────────────────────────────────────────────────
def frame(u0, u1, y0, y1, t=0.26, w=0.04, gem=True, inner=None):
    """A green frame on the white wall, with a small pink lozenge in the middle."""
    rect(MA, u0, u1, y0, y0 + t, GREEN, w); rect(MA, u0, u1, y1 - t, y1, GREEN, w)
    rect(MA, u0, u0 + t, y0 + t, y1 - t, GREEN, w); rect(MA, u1 - t, u1, y0 + t, y1 - t, GREEN, w)
    if inner is not None:
        rect(MA, u0 + t, u1 - t, y0 + t, y1 - t, inner, w)
    if gem:
        m, n, h = (u0 + u1) / 2, (y0 + y1) / 2, min(0.42, (u1 - u0) * 0.2)
        flat(MA, [(m - h, n), (m, n - h * 1.6), (m + h, n), (m, n + h * 1.6)], PINK, w)


def frames(u0, u1, y0, y1, n, gap=0.45, **k):
    g = (u1 - u0) / n
    for i in range(n):
        frame(u0 + i * g + gap / 2, u0 + (i + 1) * g - gap / 2, y0, y1, **k)


def bands(u0, u1, Y, w=0.05):
    for y, h, c in Y:
        rect(MA, u0, u1, y, y + h, c, w)


def corbels(u0, u1, y, d=1.0, h=1.7, step=1.15, par=1.15, ends=0.0):
    """The gallery on brackets that runs round the whole church: brackets with little arches between, the walk and its
    pierced parapet."""
    u0, u1 = u0 - ends, u1 + ends
    n = max(2, int(round((u1 - u0) / step)))
    g = (u1 - u0) / n
    rect(MA, u0, u1, y - 0.3, y + h, SHADE, 0.05)
    for i in range(n + 1):
        u = min(max(u0 + i * g, u0 + 0.16), u1 - 0.16)
        add(MA, [(u - 0.16, y, 0.05), (u + 0.16, y, 0.05), (u + 0.16, y + h, d), (u - 0.16, y + h, d)], LIGHT, (0, -0.5, 1))
        for q in (-1, 1):
            add(MA, [(u + q * 0.16, y, 0.05), (u + q * 0.16, y + h, d), (u + q * 0.16, y + h, 0.05)], np.array(LIGHT) * 0.92, (q, 0, 0))
    bx(MA, u0, u1, y + h, y + h + 0.35, 0.0, d + 0.18, LIGHT, "ZYyxX")
    y += h + 0.35
    bx(MA, u0, u1, y, y + par, d - 0.12, d + 0.08, WHITE, "ZzYxX")
    m = max(2, int(round((u1 - u0) / 0.95)))
    for i in range(m):
        u = u0 + (i + 0.5) * (u1 - u0) / m
        flat(MA, [(u - 0.27, y + par / 2), (u, y + par / 2 - 0.36), (u + 0.27, y + par / 2), (u, y + par / 2 + 0.36)], GREEN, d + 0.11)
    return y + par


def arch(u, w, y0, y1, t=0.34, d=0.32, fill=True):
    """A blind round arch on pilasters, the tympanum with its framed panel."""
    o = op(u, w, y0, y1, w / 2)
    P, Q = shape(o, 0, 5), shape(o, t, 5)
    a, b = P[1:] + P[:1], Q[1:] + Q[:1]
    strip(MA, a, b, LIGHT, d)
    for p, q in zip(a, a[1:]):                                              # its soffit
        add(MA, [(p[0], p[1], 0.0), (q[0], q[1], 0.0), (q[0], q[1], d), (p[0], p[1], d)], WHITE, (u - (p[0] + q[0]) / 2, -0.3 if p[1] > y1 - w / 2 else 0, 0))
    if fill:
        r = w / 2
        yc = y1 - r
        P, Q = [(u + (r - 0.25) * math.cos(t_), yc + (r - 0.25) * math.sin(t_)) for t_ in np.linspace(0, math.pi, 9)], [(u + (r - 0.62) * math.cos(t_), yc + (r - 0.62) * math.sin(t_)) for t_ in np.linspace(0, math.pi, 9)]
        strip(MA, P, Q, GREEN, 0.05)
        rect(MA, u - r + 0.25, u + r - 0.25, yc - 0.3, yc, GREEN, 0.05)
        if w > 2.4:
            frame(u - 0.75, u + 0.75, yc + 0.25, yc + r * 0.62, 0.16, 0.06)


def gothic(u, w, y0, y1, g=3.2, door=False):
    """A tall two-light window in its splayed frame under a crocketed gable."""
    o = op(u, w, y0, y1, 0.85 * w)
    recess(MA, o, 0.9, LIGHT, GLASS, k=0.72, n=4)
    b = op(u, w * 0.72, y0, y1 - w * 0.14, 0.61 * w)
    if door:
        rect(MA, u - w * 0.36, u + w * 0.36, y0, y1 - 0.85 * w, WOOD, -0.85); flat(MA, [p for p in curve(w * 0.72, y1 - w * 0.14, 0.61 * w, u, 4)], MOSAIC, -0.84)
    else:
        tracery(MA, b, LIGHT, -0.8, 2, 0.13, n=3)
    band(MA, o, 0.4, LIGHT, 0.14); band(MA, op(u, w + 0.8, y0, y1 + 0.42, 0.85 * w + 0.34), 0.18, PINK, 0.12)
    h = w / 2 + 0.85
    for q in (-1, 1):
        slab(MA, [(u + q * h, y1 - 0.3), (u + q * (h - 0.42), y1 - 0.3), (u, y1 + g - 0.75), (u, y1 + g)], 0.0, 0.5, LIGHT)
        pinnacle(MA, u + q * (h + 0.1), 0.25, y1 - 2.0, 0.24, 4.4, LIGHT, fin=False)
    flat(MA, [(u - h + 0.5, y1 + 0.1), (u + h - 0.5, y1 + 0.1), (u, y1 + g - 0.9)], WHITE, 0.10); ring(MA, u, y1 + 0.32 * g + 0.2, 0.22, 0.46, PINK, 0.16, 8)
    pinnacle(MA, u, 0.25, y1 + g - 0.2, 0.16, 1.5, LIGHT, gab=False, fin=False)


def facing(L, al, y1=19.9, cols=None, holes=()):
    """The lower order of the church, the same all round: striped plinth, two tiers of panels, pilasters."""
    wall(MA, -L / 2, L / 2, FOOT, y1, WHITE, 0.0, al, n=4)
    N = max(1, int(round(L / 6.2))) if cols is None else cols
    g = L / N
    free = lambda a, b: all(b < o[0] - o[1] / 2 - 1.0 or a > o[0] + o[1] / 2 + 1.0 for o in al)              # noqa: E731
    for y, h, c in ((0.0, 0.7, GREEN), (4.7, 0.5, GREEN), (5.6, 0.22, PINK), (6.2, 0.5, GREEN), (12.0, 0.35, GREEN)):
        x = -L / 2
        for o in sorted(al):
            if o[2] < y + h:
                rect(MA, x, o[0] - o[1] / 2 - 0.45, y, y + h, c, 0.05); x = o[0] + o[1] / 2 + 0.45
        rect(MA, x, L / 2, y, y + h, c, 0.05)
    cornice(MA, -L / 2, L / 2, 6.9, 0.4, 0.28, LIGHT) if not al else None
    for i in range(N):
        a = -L / 2 + i * g + 0.75
        k = max(1, int(round((g - 1.5) / 1.65)))
        d = (g - 1.5) / k
        for j in range(k):
            u = a + j * d
            if free(u, u + d):
                frame(u + 0.16, u + d - 0.16, 7.6, 11.7); frame(u + 0.16, u + d - 0.16, 12.7, 15.9)
                if y1 > 21.5:
                    frame(u + 0.16, u + d - 0.16, 16.7, 20.3)
        m = 2
        for j in range(m):
            u = a + j * (g - 1.5) / m
            if free(u, u + (g - 1.5) / m):
                frame(u + 0.25, u + (g - 1.5) / m - 0.25, 1.1, 4.2, 0.42, gem=False)
    for i in range(N + 1):                                                    # pilasters with their slim green panels
        u = min(max(-L / 2 + i * g, -L / 2 + 0.55), L / 2 - 0.55)
        if free(u - 0.55, u + 0.55):
            bx(MA, u - 0.55, u + 0.55, FOOT, 16.6 if y1 < 21 else y1 - 0.4, 0, 0.32, WHITE, "xXZ")
            for a, b in ((1.0, 4.4), (7.4, 11.6), (12.6, 15.8)):
                rect(MA, u - 0.25, u + 0.25, a, b, GREEN, 0.36)
            for y in (0.0, 4.7, 6.2):
                rect(MA, u - 0.55, u + 0.55, y, y + 0.5, GREEN, 0.37)
    return N, g


# ── Nave ────────────────────────────────────────────────────────────────────
def nave():
    L = Z1 - Z0
    zc = (Z0 + Z1) / 2
    bay = L / 4
    for s in (-1, 1):
        f = lambda z: -s * (z - zc)                                             # noqa: E731
        with at(90 * s, XC + s * AW, zc):
            al, g_ = [], []
            for k in range(4):
                z = Z0 + (k + 0.5) * bay
                al.append(op(round(f(z), 3), 2.7, 8.2, 17.4, 2.3)); g_.append((f(z), 2.7, 8.2, 17.4, 3.4, False))
            for z, w in ((Z0 + 5.2, 3.6), (Z1 - 5.0, 3.2)):
                al.append(op(round(f(z), 3), w, 0.0, 8.2, 0.85 * w)); g_.append((f(z), w, 0.0, 8.2, 4.4, True))
            facing(L, al, 22.4, cols=13)
            for q in g_:
                gothic(*q)
            frames(-L / 2 + 0.5, L / 2 - 0.5, 17.0, 20.3, 30, gem=False, t=0.2) if False else None
            bands(-L / 2, L / 2, ((21.0, 0.35, GREEN), (21.7, 0.25, PINK)))
            y = corbels(-L / 2, L / 2, 22.4)
            rect(MA, -L / 2, L / 2, 22.4, 26.2, WHITE, 0.0)
        x0, x1 = XC + s * (AW + 0.1), XC + s * NW
        up(TE, [(x0, 25.6, Z0), (x0, 25.6, Z1), (x1, 29.4, Z1), (x1, 29.4, Z0)], TILE)
        with at(90 * s, XC + s * NW, zc):
            wall(MA, -L / 2, L / 2, 27.5, 39.4, WHITE)
            for k in range(4):
                u = f(Z0 + (k + 0.5) * bay)
                for r0, r1, w, c in ((1.55, 2.05, 0.10, SHADE), (2.05, 2.75, 0.24, LIGHT), (2.75, 3.05, 0.12, GREEN)):
                    ring(MA, u, 34.0, r0, r1, c, w, 16)
                disc(MA, u, 34.0, 1.6, GLASS, 0.06, 16)
                for q in (-1, 1):
                    frames(u + q * 6.1 - 2.6, u + q * 6.1 + 2.6, 30.6, 33.6, 3); frames(u + q * 6.1 - 2.6, u + q * 6.1 + 2.6, 34.2, 37.2, 3)
                buttress(MA, u + bay / 2, 0.6, [(0.6, 28.0, 38.0)], WHITE) if k < 3 else None
            bands(-L / 2, L / 2, ((30.0, 0.35, GREEN), (37.6, 0.35, GREEN)))
            corbels(-L / 2, L / 2, 38.0, 0.8, 1.2, 1.5, 0.5)
        up(TE, [(XC + s * (NW + 0.9), 40.0, Z0 - 2), (XC + s * (NW + 0.9), 40.0, Z1), (XC, 45.6, Z1), (XC, 45.6, Z0 - 2)], TILE)


# ── West front ───────────────────────────────────────────────────────────────
def facade():
    P = [(-20.7, 1.75, 31.2), (-10.4, 1.75, 46.6), (10.4, 1.75, 46.6), (20.7, 1.75, 31.2)]       # the four piers
    with at(0, XC, 107.2):
        W0 = 0.0
        sil = [(-22.0, FOOT), (22.0, FOOT), (22.0, 31.0), (12.0, 31.0), (12.0, 44.5), (0, 49.6), (-12.0, 44.5), (-12.0, 31.0), (-22.0, 31.0)]
        flat(MA, sil[::-1], WHITE, -1.6)                                         # its back, over the roofs
        bx(MA, -22.0, 22.0, 30.9, 31.0, -1.6, 0, LIGHT, "Y"); bx(MA, -22.0, 22.0, FOOT, 31.0, -1.6, 0, WHITE, "xX"); bx(MA, -12.1, 12.1, 31.0, 44.6, -1.6, 0, WHITE, "xX")
        for q in (-1, 1):
            add(MA, [(q * 12.6, 44.4, 0.6), (0, 49.9, 0.6), (0, 49.9, -1.6), (q * 12.6, 44.4, -1.6)], LIGHT, (q, 2, 0))
        doors = [(0.0, 7.4, 13.0, 5.2, 21.6), (-15.55, 4.6, 9.4, 3.2, 15.4), (15.55, 4.6, 9.4, 3.2, 15.4)]
        al = [op(u, w, 0.0, h, w * 0.6) for u, w, h, _, _ in doors]
        wall(MA, -22.0, 22.0, FOOT, 31.0, WHITE, W0, al, n=6)
        flat(MA, [(-12.0, 31.0), (12.0, 31.0), (12.0, 44.5), (0, 49.6), (-12.0, 44.5)], WHITE, W0)
        for (u, w, h, dw, ga), o in zip(doors, al):                            # portals: splay in steps, mosaic, door, gable
            for k in range(4):
                f, g = 1 - 0.11 * k, 1 - 0.11 * (k + 1)
                p, q = op(u, w * f, 0, h - 0.11 * w * k * 0.6, w * 0.6 * f), op(u, w * g, 0, h - 0.11 * w * (k + 1) * 0.6, w * 0.6 * g)
                recess(MA, p, 0.4, np.array(WHITE) * (1 - 0.05 * k), SHADE, -0.4 * k, pane=False, n=6)
                a, b = shape(p, 0, 6), shape(q, 0, 6)
                strip(MA, a[1:] + a[:1], b[1:] + b[:1], (LIGHT, PINK, LIGHT, SHADE)[k], -0.4 * (k + 1))
            q = op(u, w * 0.56, 0, h - 0.264 * w, w * 0.336)
            flat(MA, shape(q, 0, 6), MOSAIC, -1.6)
            rect(MA, u - w * 0.28, u + w * 0.28, 0, dw + 1.0, WHITE, -1.55); rect(MA, u - w * 0.21, u + w * 0.21, 0, dw + 0.4, BRONZE if u == 0 else WOOD, -1.5)
            H = w / 2 + (1.5 if u == 0 else 1.0)
            y0 = h - w * 0.42
            for s in (-1, 1):
                slab(MA, [(u + s * H, y0), (u + s * (H - 0.8), y0), (u, ga - 1.4), (u, ga)], 0.0, 0.9, LIGHT)
                for i in range(6):
                    t = (i + 0.5) / 6
                    slab(MA, [(u + s * H * (1 - t) - 0.22, y0 + (ga - y0) * t), (u + s * H * (1 - t) + 0.22, y0 + (ga - y0) * t), (u + s * (H * (1 - t) + 0.3), y0 + (ga - y0) * t + 0.75)], 0.3, 0.6, LIGHT)
                bx(MA, u + s * (H + 0.35) - 0.55, u + s * (H + 0.35) + 0.55, FOOT, y0 + 0.3, 0, 1.1, WHITE, "xXZY")
                for a, b in ((1.0, y0 * 0.45), (y0 * 0.5, y0 - 0.4)):
                    rect(MA, u + s * (H + 0.35) - 0.3, u + s * (H + 0.35) + 0.3, a, b, GREEN, 1.13)
                pinnacle(MA, u + s * (H + 0.35), 0.55, y0 + 0.3, 0.5, 6.5 if u == 0 else 4.2, LIGHT, crock=1)
            flat(MA, [(u - H + 0.9, y0 + 0.4), (u + H - 0.9, y0 + 0.4), (u, ga - 1.6)], np.array(WHITE) * 0.97, 0.12) if False else None
            flat(MA, [(u - 0.28 * w, h + 0.7), (u + 0.28 * w, h + 0.7), (u, h + 0.7 + (ga - h) * 0.55)], PINK if u else MOSAIC, 0.08)
            pinnacle(MA, u, 0.45, ga - 0.2, 0.22, 1.8, LIGHT, gab=False, fin=False)
        # panels, storey by storey
        for s in (-1, 1):
            for a, b in ((6.1, 8.4),):
                a, b = sorted((s * a, s * b))
                for y0, y1 in ((1.2, 4.6), (7.6, 12.4), (13.2, 18.6)):
                    frames(a, b, y0, y1, 1, 0.3)
            for v in (-3.35, 3.35):
                for y0, y1 in ((1.2, 4.6), (13.0, 16.4), (16.9, 20.0)):
                    frame(s * 15.55 + v - 0.55, s * 15.55 + v + 0.55, y0, y1, 0.2)
            u = s * 15.55                                                        # the side oculi
            for r0, r1, w, c in ((1.45, 1.9, 0.10, SHADE), (1.9, 2.35, 0.2, LIGHT), (2.35, 2.65, 0.14, PINK)):
                ring(MA, u, 18.4, r0, r1, c, w, 16)
            rose(MA, u, 18.4, 1.5, LIGHT, GLASS, 0.05, 8, 0.12, 0.42, 16)
        bands(-22, 22, ((4.9, 0.35, GREEN), (6.4, 0.3, PINK), (21.4, 0.4, GREEN), (22.2, 0.25, PINK)), 0.045) if False else None
        for a, b in ((-18.9, -12.2), (-8.6, 8.6), (12.2, 18.9)):
            rect(MA, a, b, 21.6, 22.0, GREEN, 0.05); cornice(MA, a, b, 22.1, 0.6, 0.45, LIGHT); rect(MA, a, b, 22.8, 23.1, PINK, 0.05)
            n = 3 if b - a < 10 else 7                                         # the gallery of the apostles
            g = (b - a) / n
            for i in range(n):
                u = a + (i + 0.5) * g
                big = n == 7 and i == 3
                o = op(u, g * (0.78 if big else 0.62), 23.4, 29.3 if big else 27.6, g * 0.55)
                flat(MA, shape(o, 0, 3), DARK, 0.05); band(MA, o, 0.2, LIGHT, 0.35, n=3)
                k = 1.25 if big else 1.0
                lat(MA, [(0.42 * k, 23.4), (0.4 * k, 24.8), (0.3 * k, 25.7 + (k - 1) * 4), (0.12, 25.9 + (k - 1) * 4), (0.2 * k, 26.2 + (k - 1) * 4), (0, 26.6 + (k - 1) * 4)], LIGHT, 5, u, 0.4)
                slab(MA, [(u - g * 0.46, o[3] - 0.7), (u + g * 0.46, o[3] - 0.7), (u, o[3] + (2.9 if big else 1.5))], 0.05, 0.3, LIGHT)
            if n == 3:
                corbels(a, b, 28.4, 1.0, 1.6)
        # the rose in its deep splayed ring, inside a square of inlay
        yr = 34.6
        for r0, r1, w, c in ((2.9, 3.4, 0.08, SHADE), (3.4, 3.9, 0.14, LIGHT), (3.9, 4.4, 0.22, SHADE), (4.4, 4.95, 0.34, LIGHT), (4.95, 5.2, 0.2, PINK)):
            ring(MA, 0, yr, r0, r1, c, w, 28)
        rose(MA, 0, yr, 3.0, LIGHT, GLASS, 0.05, 16, 0.14, 0.4, 28)
        frame(-5.9, 5.9, yr - 5.7, yr + 5.6, 0.4, 0.05, False)
        for s in (-1, 1):
            frames(min(s * 6.1, s * 8.5), max(s * 6.1, s * 8.5), 30.2, 34.2, 1, 0.3); frames(min(s * 6.1, s * 8.5), max(s * 6.1, s * 8.5), 35.0, 39.6, 1, 0.3)
        cornice(MA, -8.7, 8.7, 40.4, 0.5, 0.4, LIGHT); rect(MA, -8.7, 8.7, 41.0, 42.6, PINK, 0.05)
        for i in range(9):                                                    # the busts of the artists
            bx(MA, (i - 4) * 1.85 - 0.65, (i - 4) * 1.85 + 0.65, 41.15, 42.45, 0.05, 0.16, WHITE, "Z"); disc(MA, (i - 4) * 1.85, 41.8, 0.42, SHADE, 0.2, 8)
        cornice(MA, -8.7, 8.7, 42.7, 0.5, 0.5, LIGHT)
        disc(MA, 0, 45.2, 1.05, MOSAIC, 0.08, 12); ring(MA, 0, 45.2, 1.0, 1.4, LIGHT, 0.2, 12)
        for s in (-1, 1):                                                     # the raking gallery of the pediment
            n = 11
            for i in range(n + 1):
                u = s * 8.9 * i / n
                y = 48.0 - 0.42 * abs(u)
                add(MA, [(u - 0.15, y - 1.3, 0.05), (u + 0.15, y - 1.3, 0.05), (u + 0.15, y, 0.9), (u - 0.15, y, 0.9)], LIGHT, (0, -0.5, 1))
                for q in (-1, 1):
                    add(MA, [(u + q * 0.15, y - 1.3, 0.05), (u + q * 0.15, y, 0.9), (u + q * 0.15, y, 0.05)], WHITE, (q, 0, 0))
            slab(MA, [(0, 48.0), (s * 9.0, 44.2), (s * 9.0, 45.6), (0, 49.5)], 0.0, 1.05, LIGHT)
            for i in range(9):
                u = s * (0.6 + i * 0.95)
                flat(MA, [(u - 0.25, 48.8 - 0.42 * abs(u)), (u, 48.4 - 0.42 * abs(u)), (u + 0.25, 48.8 - 0.42 * abs(u)), (u, 49.2 - 0.42 * abs(u))], GREEN, 1.08)
        prism("gilt", 0.08, 0.06, 49.6, 52.0, GOLD, 4, 0, 0.5); bx("gilt", -0.55, 0.55, 51.1, 51.25, 0.44, 0.56, GOLD, "xXzZYy")
        for u, h, top in P:
            bx(MA, u - h, u + h, FOOT, top - 1.9, -1.8, 1.3, WHITE, "xXZz")
            for y in (4.9, 6.4, 13.0, 21.6, 29.0) + ((36.0, 41.2) if top > 40 else ()):
                bx(MA, u - h - 0.12, u + h + 0.12, y, y + 0.35, 0, 1.45, LIGHT, "xXZYy"); rect(MA, u - h, u + h, y - 0.45, y - 0.12, GREEN if y != 13.0 else PINK, 1.34)
            with at(0, 0, 1.3):
                for y0, y1 in ((1.3, 4.2), (14.0, 17.0), (17.6, 20.7), (23.4, 28.2)) + (((30.2, 32.9), (33.4, 35.6), (37.0, 40.4)) if top > 40 else ()):
                    for q in (-1, 1):
                        o = op(u + q * 0.72, 0.8, y0, y1, 0.65)
                        flat(MA, shape(o, 0, 2), GREEN, 0.04); band(MA, o, 0.14, LIGHT, 0.08, n=2)
                o = op(u, 1.9, 7.2, 11.4, 1.3)                                   # the tabernacles with bishops
                flat(MA, shape(o, 0, 3), DARK, 0.04); band(MA, o, 0.22, LIGHT, 0.45, n=3); slab(MA, [(u - 1.4, 10.9), (u + 1.4, 10.9), (u, 12.9)], 0.05, 0.5, LIGHT)
                lat(MA, [(0.5, 7.2), (0.45, 8.6), (0.3, 9.6), (0.14, 9.8), (0.22, 10.1), (0, 10.5)], LIGHT, 5, u, 0.4)
                corbels(u - h, u + h, top - 3.6, 0.7, 1.5, 0.95, 1.3, 0.6)
            with at(90, u + h, -0.3):
                corbels(-1.6, 1.6, top - 3.6, 0.6, 1.5, 0.95, 1.3)
            with at(-90, u - h, -0.3):
                corbels(-1.6, 1.6, top - 3.6, 0.6, 1.5, 0.95, 1.3)
            bx(MA, u - h, u + h, top - 2.0, top - 1.2, -1.8, 1.3, SHADE, "Yz")


# ── The head: octagon, tribunes, dead tribunes ───────────────────────────────
def spur(a, b, ya, yb):
    """The sloping buttress over the lean-to roofs, tiled on top."""
    L = math.dist(a, b)
    with side(a, b):
        slab(MA, [(-L / 2, ya - 1.5), (L / 2, ya - 1.5), (L / 2, yb), (-L / 2, ya + 0.6)], -0.55, 0.55, WHITE)
        add(TE, [(-L / 2, ya + 0.7, -0.75), (L / 2, yb + 0.1, -0.75), (L / 2, yb + 0.1, 0.75), (-L / 2, ya + 0.7, 0.75)], TILE_D, (0, 1, 0))
        bx(MA, -L / 2 - 0.9, -L / 2 + 0.5, ya - 1.5, ya + 1.5, -0.85, 0.85, WHITE, "xXzZ"); bx(MA, -L / 2 - 1.1, -L / 2 + 0.7, ya + 1.5, ya + 1.8, -1.05, 1.05, LIGHT, "xXzZYy")


def tribune(ang):
    R = [(-18.4, 24.0), (-18.4, 37.4), (-7.8, 48.6), (7.8, 48.6), (18.4, 37.4), (18.4, 24.0)]
    C = [(-10.9, 24.0), (-10.9, 34.2), (-4.7, 40.2), (4.7, 40.2), (10.9, 34.2), (10.9, 24.0)]
    with at(ang, 0, 0):
        for i, (a, b) in enumerate(zip(R, R[1:])):
            L = math.dist(a, b)
            with side(a, b):
                win = 0 < i < 4
                al = [op(0.0, 2.3, 7.8, 16.0, 1.95)] if win else []
                N, g = facing(L, al, 21.0, cols=3 if win else 2)
                if win:
                    gothic(0.0, 2.3, 7.8, 16.0, 2.6)
                for k in range(N):
                    arch(-L / 2 + (k + 0.5) * g, g - 1.0, 16.4, 16.4 + min((g - 1.0) / 2 + 0.9, 3.9), fill=not (win and k == 1))
                bands(-L / 2, L / 2, ((16.2, 0.3, GREEN),), 0.03) if not win else None
                cornice(MA, -L / 2, L / 2, 20.6, 0.9, 0.6, LIGHT)
        for i, (a, b) in enumerate(zip(C, C[1:])):
            L = math.dist(a, b)
            with side(a, b):
                win = 0 < i < 4
                al = [op(0.0, 1.9, 24.8, 29.4, 1.4)] if win else []
                wall(MA, -L / 2, L / 2, 20.0, 32.0, WHITE, 0.0, al, n=3)
                for o in al:
                    window(MA, o, 0.6, LIGHT, GLASS, 2, 0.12, 0.26, 0.85, n=3)
                w = min(L - 1.4, 6.4)
                arch(0.0, w, 24.4, 24.4 + w / 2 + 3.0, fill=False)
                for q in (-1, 1):
                    if w > 5 and win:
                        frame(q * 2.05 - 0.6, q * 2.05 + 0.6, 24.9, 27.9, 0.2)
                bands(-L / 2, L / 2, ((23.7, 0.35, GREEN),))
                corbels(-L / 2, L / 2, 31.0, 1.0, 1.6, 1.1, 1.1, 0.4)
        for i in range(5):
            up(TE, [(R[i][0], 21.4, R[i][1]), (R[i + 1][0], 21.4, R[i + 1][1]), (C[i + 1][0], 25.2 if 0 < i + 1 < 5 else 25.2, C[i + 1][1]), (C[i][0], 25.2, C[i][1])], TILE)
        for i in (1, 2, 3, 4):
            spur(R[i], C[i], 21.6, 28.2)
        # the half dome: five gores of tiles
        n = 8
        c0 = np.array((0.0, 24.6))
        B_ = [np.array(p) for p in C]
        for j in range(n):
            t0, t1 = (0.5 * math.pi * (j + q) / n * 0.97 for q in (0, 1))
            for a, b in zip(B_, B_[1:]):
                P = []
                for t, p in ((t0, a), (t0, b), (t1, b), (t1, a)):
                    q = c0 + (p - c0) * math.cos(t) * 0.97
                    P.append((q[0], 32.9 + 7.6 * math.sin(t), q[1]))
                m = (np.array(P[0]) + P[2]) / 2 - (0, 28.0, 24.6)
                k = 0.97 + 0.05 * (j % 2)
                add(TE, P[:3], np.array(TILE) * k, m); add(TE, [P[0], P[2], P[3]], np.array(TILE) * k, m)
        lat(MA, [(0.8, 40.2), (0.5, 41.4), (0.0, 42.6)], LIGHT, 8, 0, 25.4)


def octagon():
    h = A8 * T8
    for k in range(8):
        with at(45 * k, 0, 0):
            with at(0, 0, A8):
                if k % 2:                                                      # diagonal faces: chapels' order, arches, gallery, exedra
                    N, g = facing(2 * h, [], 21.0, cols=3)
                    for i in range(3):
                        arch(-h + (i + 0.5) * g, g - 1.2, 16.4, 20.2, fill=True)
                    cornice(MA, -h, h, 20.6, 0.9, 0.6, LIGHT)
                    rect(MA, -h, h, 21.0, 33.0, WHITE)
                    for y0, y1 in ((22.4, 25.4),):
                        frames(-h + 0.4, h - 0.4, y0, y1, 12)
                    for i in range(3):
                        arch(-h + (i + 0.5) * g, g - 1.2, 26.4, 31.2, fill=True)
                    bands(-h, h, ((21.7, 0.35, GREEN), (25.8, 0.35, GREEN)))
                    corbels(-h, h, 31.4, 1.2, 1.6, 1.1, 1.1, 0.4)
                    # the exedra: five deep shell niches between paired half columns under a half cone of tiles
                    r = 6.8
                    for i in range(5):
                        a = -72 + 36 * i
                        t = r * math.tan(math.radians(18))
                        with at(a, 0, -0.4):
                            with at(0, 0, r):
                                o = op(0, 2.3, 34.8, 39.2, 1.15)
                                wall(MA, -t, t, 32.5, 40.4, LIGHT, 0.0, [o], n=4); recess(MA, o, 1.1, WHITE, SHADE, k=0.8, n=4)
                                cornice(MA, -t, t, 40.2, 0.9, 0.6, LIGHT); cornice(MA, -t, t, 34.0, 0.4, 0.25, LIGHT)
                        with at(a + 18, 0, -0.4):
                            for u in (-0.42, 0.42):
                                prism(MA, 0.3, 0.27, 34.4, 40.2, LIGHT, 6, u, r / math.cos(math.radians(18)) - 0.1, caps="")
                    E_ = [(7.9 * math.sin(math.radians(a)), -0.4 + 7.9 * math.cos(math.radians(a))) for a in range(-90, 91, 18)]
                    fan(TE, E_, 41.1, (0, 44.4, -0.3), TILE)
                else:
                    rect(MA, -h, h, 20.0, 41.0, WHITE)
                    frames(-h + 0.4, h - 0.4, 36.4, 39.6, 9) if k != 0 else None
                cornice(MA, -h - 0.2, h + 0.2, 40.4, 0.8, 0.6, LIGHT)
    deck(MA, [(A8 / math.cos(math.pi / 8) * math.sin(math.pi * (k + 0.5) / 4), A8 / math.cos(math.pi / 8) * math.cos(math.pi * (k + 0.5) / 4)) for k in range(8)], 41.2, SHADE)
    # drum
    d = D8 * T8
    for k in range(8):
        with at(45 * k, 0, 0):
            with at(0, 0, D8):
                o = op(0.0, 7.0, 43.4, 50.4, 3.5)
                yc = 46.9
                N = 24
                A_ = [2 * math.pi * i / N for i in range(N + 1)]
                C_ = lambda r: [(r * math.cos(a), yc + r * math.sin(a)) for a in A_]                       # noqa: E731
                flat(MA, [(-d, 41.0), (d, 41.0), (d, 52.6), (-d, 52.6)], WHITE, 0.0, holes=[C_(3.5)[:-1]])
                for p, q, p2, q2 in zip(C_(3.5), C_(3.5)[1:], C_(2.35), C_(2.35)[1:]):                    # splayed ring and glass
                    m = (p[0] + q[0], p[1] + q[1] - 2 * yc)
                    add(MA, [(p[0], p[1], 0), (q[0], q[1], 0), (q2[0], q2[1], -1.7), (p2[0], p2[1], -1.7)], np.array(WHITE) * 0.92, (-m[0], -m[1], 4))
                disc(MA, 0, yc, 2.4, GLASS, -1.7, N); ring(MA, 0, yc, 3.45, 4.0, LIGHT, 0.25, N); ring(MA, 0, yc, 4.0, 4.3, GREEN, 0.06, N)
                bar(MA, (-2.3, yc), (2.3, yc), 0.16, SHADE, -1.65); bar(MA, (0, yc - 2.3), (0, yc + 2.3), 0.16, SHADE, -1.65)
                for q in (-1, 1):
                    a, b = sorted((q * 4.7, q * (d - 1.5)))
                    frames(a, b, 42.2, 46.4, 3, 0.35, t=0.3, gem=False); frames(a, b, 47.2, 51.4, 3, 0.35, t=0.3, gem=False)
                    bx(MA, *sorted((q * d, q * (d - 1.3))), 41.0, 55.0, -0.5, 0.45, WHITE, "xXZ"); rect(MA, *sorted((q * (d - 0.35), q * (d - 0.95))), 42.0, 51.6, GREEN, 0.49)
                frames(-3.6, 3.6, 51.3, 52.3, 4, 0.3, t=0.2, gem=False)
                cornice(MA, -d - 0.2, d + 0.2, 52.4, 0.8, 0.7, LIGHT)
                rect("mamposteria", -d + 1.3, d - 1.3, 53.0, 55.2, FORTE, 0.0)
                for u in np.linspace(-d + 2.4, d - 2.4, 9):
                    bx("mamposteria", u - 0.2, u + 0.2, 53.9, 54.4, 0, 0.7, np.array(FORTE) * 0.85, "xXZYy")
                if k == 3:                                                     # the one finished stretch of the gallery
                    rect(MA, -d + 1.0, d - 1.0, 53.0, 56.6, DARK, 0.25)
                    n = 14
                    g = (2 * d - 2.0) / n
                    al = [op(round(-d + 1.0 + (i + 0.5) * g, 4), g * 0.66, 53.9, 55.9, g * 0.33) for i in range(n)]
                    wall(MA, -d + 1.0, d - 1.0, 53.0, 56.6, LIGHT, 1.3, al, n=3)
                    cornice(MA, -d, d, 56.2, 0.7, 0.5, LIGHT, w=1.3, ends=True); bx(MA, -d, d, 53.0, 56.9, 0.1, 1.3, LIGHT, "xXYy")
                cornice(MA, -d - 0.3, d + 0.3, 54.9, 0.6, 0.55, LIGHT)


def cupola():
    D = 54.8
    cx, Rr, y0 = -D / 4, 3 * D / 4, 55.3
    tm = math.acos((3.1 - cx) / Rr)
    n = 16
    T = np.linspace(0, tm, n + 1)
    r = [cx + Rr * math.cos(t) for t in T]                                      # at the corners
    y = [y0 + Rr * math.sin(t) for t in T]
    ca, sa = math.cos(math.pi / 8), math.sin(math.pi / 8)
    for k in range(8):
        with at(45 * k, 0, 0):
            for j in range(n):
                c = np.array(TILE) * (0.96 + 0.07 * ((j * 7 + k * 3) % 5) / 4)
                add(TE, [(-r[j] * sa, y[j], r[j] * ca), (r[j] * sa, y[j], r[j] * ca), (r[j + 1] * sa, y[j + 1], r[j + 1] * ca), (-r[j + 1] * sa, y[j + 1], r[j + 1] * ca)], c, (0, math.sin(T[j]) + 0.05, 1))
            for j, m in ((3, 3), (7, 3), (11, 1)):                               # the small round openings of the shell
                for i in range(m):
                    u = (i - (m - 1) / 2) * r[j] * sa * 0.62
                    e = 0.32
                    p, q = np.array((u, y[j], r[j] * ca)), np.array((u, y[j + 1], r[j + 1] * ca))
                    v = (q - p) / np.linalg.norm(q - p)
                    nn = np.cross((1, 0, 0), v); nn = nn if nn[2] > 0 else -nn
                    P = [p + nn * 0.06 + np.array((a, 0, 0)) + v * b for a, b in ((-e, 0), (e, 0), (e, 2 * e), (-e, 2 * e))]
                    add(TE, P, DARK, nn)
        with at(45 * k + 22.5, 0, 0):                                             # the marble ribs
            for j in range(n):
                w0, w1 = 1.15 - 0.5 * j / n, 1.15 - 0.5 * (j + 1) / n
                h0, h1 = 0.75 - 0.25 * j / n, 0.75 - 0.25 * (j + 1) / n
                P = lambda i, h: (r[i] + h * math.cos(T[i]), y[i] + h * math.sin(T[i]))                   # noqa: E731
                (a, b), (c, d_) = P(j, h0), P(j + 1, h1)
                nn = (0, math.sin(T[j]), math.cos(T[j]))
                add(MA, [(-w0 * 0.75, b, a), (w0 * 0.75, b, a), (w1 * 0.75, d_, c), (-w1 * 0.75, d_, c)], LIGHT, nn)
                for q in (-1, 1):
                    (a2, b2), (c2, d2) = P(j, -0.5), P(j + 1, -0.5)
                    add(MA, [(q * w0 * 1.15, b2, a2), (q * w0 * 0.75, b, a), (q * w1 * 0.75, d_, c), (q * w1 * 1.15, d2, c2)], np.array(LIGHT) * 0.94, (q, 0.2, 0.2))
    # lantern
    yl = y[-1]
    prism(MA, 3.6, 4.0, yl - 0.6, yl + 0.4, LIGHT, 8); balus = 4.0 * T8
    for k in range(8):
        with at(45 * k, 0, 0):
            balustrade(MA, -balus, balus, yl + 0.4, 1.0, LIGHT, 4.0, 0.7, 0.18)
            with at(0, 0, 2.7):
                t = 2.7 * T8
                o = op(0, 1.15, yl + 1.6, yl + 8.8, 0.57)
                wall(MA, -t, t, yl + 0.4, yl + 10.2, LIGHT, 0.0, [o], n=3); recess(MA, o, 0.5, WHITE, GLASS, n=3)
                cornice(MA, -t - 0.35, t + 0.35, yl + 9.8, 1.0, 0.8, LIGHT)
        with at(45 * k + 22.5, 0, 0):                                             # buttress with its volute and shell niche
            with at(-90, 0, 0):
                slab(MA, [(2.8, yl + 0.4), (4.9, yl + 0.4), (4.9, yl + 4.2), (4.5, yl + 5.2), (3.9, yl + 5.6), (3.6, yl + 6.8), (3.2, yl + 7.6), (2.8, yl + 8.0)], -0.36, 0.36, LIGHT)
            pinnacle(MA, 0, 3.6, yl + 10.6, 0.26, 2.0, LIGHT, gab=False)
    lat(MA, [(2.7, yl + 10.7), (2.1, yl + 12.4), (1.3, yl + 14.6), (0.7, yl + 16.4), (0.42, yl + 17.6)], LIGHT, 16)
    for k in range(16):
        with at(22.5 * k, 0, 0):
            add(MA, [(0, yl + 10.8, 2.6), (0, yl + 11.2, 2.95), (0, yl + 17.4, 0.6), (0, yl + 17.2, 0.4)], LIGHT, (1, 0, 0)); add(MA, [(0, yl + 10.8, 2.6), (0, yl + 11.2, 2.95), (0, yl + 17.4, 0.6), (0, yl + 17.2, 0.4)], LIGHT, (-1, 0, 0))
    G = "gilt"
    yb = yl + 18.7
    lat(G, [(0.45, yb - 1.3)] + [(1.17 * math.sin(t), yb - 1.17 * math.cos(t)) for t in np.linspace(0.35, math.pi, 8)], GOLD, 14)
    prism(G, 0.13, 0.09, yb + 1.0, 114.5, GOLD, 4); bx(G, -0.75, 0.75, 113.3, 113.55, -0.09, 0.09, GOLD, "xXzZYy")


# ── Giotto's campanile ───────────────────────────────────────────────────────
def campanile():
    cx, cz, H = 32.6, 100.15, 6.65
    LV = [0.0, 10.4, 18.6, 26.6, 40.0, 53.2, 76.6]
    for k in range(4):
        with at(90 * k, cx, cz):
            with at(0, 0, H):
                a = H - 1.2
                bif = [op(q * 2.35, 2.5, y + 3.2, y + 9.4, 1.9) for y in (LV[3], LV[4]) for q in (-1, 1)]
                tri = [op(0.0, 4.9, 57.4, 70.4, 3.4)]
                wall(MA, -H, H, FOOT, 53.2, WHITE, 0.0, bif, n=4); wall(MA, -H, H, 53.2, 77.0, WHITE, 0.0, tri, n=5)
                for o in bif:
                    window(MA, o, 0.9, LIGHT, DARK, 2, 0.16, 0.25, 0.84)
                    h = 1.95
                    for q in (-1, 1):
                        slab(MA, [(o[0] + q * h, o[3] - 0.3), (o[0] + q * (h - 0.35), o[3] - 0.3), (o[0], o[3] + 1.9), (o[0], o[3] + 2.5)], 0, 0.35, LIGHT)
                    frame(o[0] - 1.95, o[0] + 1.95, o[2] - 0.6, o[3] + 2.9, 0.22, 0.04, False)
                    bx(MA, o[0] - 1.3, o[0] + 1.3, o[2], o[2] + 1.1, -0.75, -0.55, LIGHT, "ZY")
                o = tri[0]
                window(MA, o, 1.0, LIGHT, DARK, 3, 0.18, 0.4, 0.86); bx(MA, -2.4, 2.4, 57.4, 58.7, -0.75, -0.55, LIGHT, "ZY")
                for q in (-1, 1):
                    slab(MA, [(q * 3.7, 69.6), (q * 3.2, 69.6), (0, 74.6), (0, 75.6)], 0, 0.45, LIGHT)
                    for y0, y1 in ((54.6, 60.2), (61.0, 66.4), (67.2, 72.0)):
                        frame(q * 4.45 - 0.75, q * 4.45 + 0.75, y0, y1, 0.22, gem=True)
                    frame(q * 0.0 + q * 4.6 - 0.55, q * 4.6 + 0.55, 28.6, 38.6, 0.2) ; frame(q * 4.6 - 0.55, q * 4.6 + 0.55, 41.8, 51.8, 0.2)
                frame(-3.6, 3.6, 56.2, 76.0, 0.3, 0.035, False); disc(MA, 0, 72.4, 0.7, PINK, 0.08, 8)
                for i in range(7):                                              # hexagons, then lozenges
                    u = (i - 3) * 1.5
                    rect(MA, u - 0.66, u + 0.66, 2.2, 4.9, PINK, 0.04); flat(MA, [(u + 0.5 * math.cos(t), 3.55 + 0.62 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]], LIGHT, 0.09)
                    rect(MA, u - 0.66, u + 0.66, 6.3, 9.3, GREEN if i % 2 else PINK, 0.04); flat(MA, [(u - 0.48, 7.8), (u, 6.8), (u + 0.48, 7.8), (u, 8.8)], LIGHT, 0.09)
                bands(-a, a, ((0.0, 0.8, GREEN), (1.4, 0.3, PINK), (5.3, 0.35, GREEN), (9.6, 0.35, PINK), (19.4, 0.4, GREEN), (25.6, 0.4, GREEN), (27.4, 0.35, PINK), (40.8, 0.35, PINK), (53.9, 0.35, GREEN)))
                for i in range(4):
                    u = (i - 1.5) * 2.45
                    o = op(u, 1.35, 11.8, 16.4, 0.95)
                    flat(MA, shape(o, 0, 3), DARK, 0.05); band(MA, o, 0.2, LIGHT, 0.12, n=3); frame(u - 1.0, u + 1.0, 11.4, 17.7, 0.16, 0.04, False)
                    lat(MA, [(0.4, 11.8), (0.35, 13.0), (0.13, 13.9), (0.2, 14.2), (0, 14.6)], LIGHT, 5, u, 0.15)
                    frame(u - 0.9, u + 0.9, 20.2, 25.2, 0.2)
                for y in LV[1:]:
                    cornice(MA, -H, H, y - 0.6, 0.75, 0.5, LIGHT)
                frames(-H + 0.6, H - 0.6, 74.9, 76.0, 9, 0.3, t=0.16, gem=False) if False else None
        with at(90 * k, cx, cz):
            prism(MA, 1.3, 1.25, FOOT, 77.2, WHITE, 8, H - 0.45, H - 0.45)
            for y in LV[1:]:
                prism(MA, 1.6, 1.6, y - 0.4, y + 0.15, LIGHT, 8, H - 0.45, H - 0.45)
            for i in (0, 1, 7):
                with at(45 * i + 45 - 45, H - 0.45, H - 0.45):
                    pass
            for i in range(-1, 4):
                with at(45 * i, H - 0.45, H - 0.45):
                    for y0, y1 in zip(LV, LV[1:]):
                        m = 1 if y1 - y0 < 9 else (2 if y1 - y0 < 15 else 4)
                        for j in range(m):
                            p, q = y0 + 0.7 + (y1 - y0 - 1.2) * j / m, y0 + 0.4 + (y1 - y0 - 1.2) * (j + 1) / m
                            rect(MA, -0.3, 0.3, p, q, PINK if (j + i) % 2 else GREEN, 1.34)
    for k in range(4):
        with at(90 * k, cx, cz):
            with at(0, 0, H + 0.75):
                corbels(-H - 0.75, H + 0.75, 77.4, 1.1, 2.4, 1.05, 1.5, 0.9)
            bx(MA, -H - 0.75, H + 0.75, 76.6, 81.0, H, H + 0.75, WHITE, "Zz")
    deck(MA, [(cx - H - 1.7, cz - H - 1.7), (cx + H + 1.7, cz - H - 1.7), (cx + H + 1.7, cz + H + 1.7), (cx - H - 1.7, cz + H + 1.7)], 80.2, SHADE)
    P = [(cx - 6.4, cz - 6.4), (cx + 6.4, cz - 6.4), (cx + 6.4, cz + 6.4), (cx - 6.4, cz + 6.4)]
    fan(TE, P + P[:1], 80.4, (cx, 83.6, cz), TILE); prism("gilt", 0.08, 0.04, 83.4, 92.0, (0.35, 0.35, 0.35), 4, cx, cz)


# ── The baptistery ───────────────────────────────────────────────────────────
def baptistery():
    bx_, bz, A = 0.7, 152.7, 17.0
    h = A * T8
    for k in range(8):
        with at(45 * k, bx_, bz):
            with at(0, 0, A):
                g = (2 * h - 3.0) / 3
                door = k in (2, 4, 6)
                rect(MA, -h, h, FOOT, 26.0, WHITE)
                for s in (-1, 1):                                               # striped corner piers
                    a, b = sorted((s * h, s * (h - 1.5)))
                    bx(MA, a, b, FOOT, 25.6, 0, 0.35, WHITE, "xXZ")
                    for y in np.arange(0.0, 25.0, 1.1):
                        rect(MA, a, b, y, y + 0.55, GREEN, 0.39)
                for y in (10.9, 20.3, 25.5):
                    cornice(MA, -h - 0.1, h + 0.1, y, 0.8, 0.6, LIGHT)
                bands(-h + 1.5, h - 1.5, ((0.0, 0.8, GREEN), (10.3, 0.35, GREEN), (19.7, 0.35, GREEN)))
                for i in range(3):
                    u = (i - 1) * g
                    if door and i == 1:
                        bx(MA, u - 2.5, u + 2.5, 0, 8.6, 0, 0.7, WHITE, "xXZY"); frame(u - 2.3, u + 2.3, 0, 8.3, 0.4, 0.74, False)
                        rect(MA, u - 1.55, u + 1.55, 0, 6.6, MOSAIC if k == 4 else BRONZE, 0.76); cornice(MA, u - 2.7, u + 2.7, 8.2, 0.6, 0.4, LIGHT, w=0.7, ends=True)
                        for v in (-1.0, 0, 1.0):
                            lat(MA, [(0.35, 8.8), (0.3, 10.0), (0.12, 10.5), (0.2, 10.8), (0, 11.2)], BRONZE, 5, u + v * 1.3, 0.9)
                    else:
                        frame(u - g / 2 + 0.5, u + g / 2 - 0.5, 1.4, 5.6, 0.42, 0.05, False); frame(u - g / 2 + 0.5, u + g / 2 - 0.5, 6.2, 9.8, 0.42, 0.05, False); rect(MA, u - 0.45, u + 0.45, 7.4, 8.6, GREEN, 0.05)
                    for y0, y1 in ((0.0, 10.4),):
                        if i:
                            prism(MA, 0.36, 0.33, y0, y1, GREEN, 6, u - g / 2, 0.25, caps="")
                    arch(u, g - 0.7, 11.8, 19.3, 0.34, 0.4, False)               # the round arches, each with its window
                    o = op(u, 1.3, 13.6, 16.2, 0.65)
                    flat(MA, shape(o, 0, 3), GLASS, 0.05); band(MA, o, 0.28, LIGHT, 0.14, n=3); slab(MA, [(u - 1.15, 16.6), (u + 1.15, 16.6), (u, 17.6)], 0, 0.3, LIGHT)
                    for q in (-1, 1):
                        frame(u + q * 1.3 - 0.4, u + q * 1.3 + 0.4, 12.2, 15.8, 0.18, 0.05, False)
                    frames(u - g / 2 + 0.15, u + g / 2 - 0.15, 21.4, 25.0, 3, 0.3, t=0.26, gem=False)
    r = [(17.9 / math.cos(math.pi / 8) * math.sin(math.pi * (k + 0.5) / 4) + bx_, 17.9 / math.cos(math.pi / 8) * math.cos(math.pi * (k + 0.5) / 4) + bz) for k in range(9)]
    fan(MA, r, 26.3, (bx_, 32.0, bz), np.array(WHITE) * 0.96)
    for k in range(8):
        with at(45 * k + 22.5, bx_, bz):
            add(MA, [(-0.28, 26.45, 19.2), (0.28, 26.45, 19.2), (0.28, 31.4, 1.6), (-0.28, 31.4, 1.6)], SHADE, (0, 1, 0))
    prism(MA, 1.7, 1.7, 30.8, 34.2, LIGHT, 8, bx_, bz)
    for k in range(8):
        with at(45 * k, bx_, bz):
            flat(MA, shape(op(0, 0.75, 31.6, 33.6, 0.37), 0, 2), DARK, 1.74)
    prism(MA, 2.0, 2.0, 34.0, 34.4, LIGHT, 8, bx_, bz); prism(MA, 1.8, 0.1, 34.4, 36.2, WHITE, 8, bx_, bz)
    G = "gilt"
    prism(G, 0.05, 0.35, 36.0, 36.4, GOLD, 6, bx_, bz); prism(G, 0.35, 0.05, 36.4, 36.8, GOLD, 6, bx_, bz); prism(G, 0.06, 0.05, 36.7, 38.2, GOLD, 4, bx_, bz)
    # the scarsella
    x0, x1, z1 = -5.0, 6.4, 174.6
    for a, b in (((x0, 169.0), (x0, z1)), ((x0, z1), (x1, z1)), ((x1, z1), (x1, 169.0))):
        L = math.dist(a, b)
        with side(a, b):
            rect(MA, -L / 2, L / 2, FOOT, 13.0, WHITE)
            n = max(1, int(round(L / 4)))
            frames(-L / 2 + 0.9, L / 2 - 0.9, 1.4, 5.8, n, 0.6, t=0.4, gem=False); frames(-L / 2 + 0.9, L / 2 - 0.9, 6.6, 12.0, n, 0.6, t=0.4, gem=False)
            for s in (-1, 1):
                for y in np.arange(0.0, 12.4, 1.1):
                    rect(MA, *sorted((s * L / 2, s * (L / 2 - 0.8))), y, y + 0.55, GREEN, 0.05)
            cornice(MA, -L / 2, L / 2, 12.6, 0.6, 0.4, LIGHT, ends=True)
    xm = (x0 + x1) / 2
    for s, x in ((-1, x0 - 0.4), (1, x1 + 0.4)):
        up(MA, [(x, 13.1, 169.0), (x, 13.1, z1 + 0.4), (xm, 15.0, z1 + 0.4), (xm, 15.0, 169.0)], np.array(WHITE) * 0.96)
    add(MA, [(x0 - 0.4, 13.1, z1 + 0.4), (x1 + 0.4, 13.1, z1 + 0.4), (xm, 15.0, z1 + 0.4)], WHITE, (0, 0, 1))


def sagrato():
    """The marble platform and steps before the front."""
    for i in range(4):
        e = 1.5 - 0.45 * i
        bx(MA, XC - AW - 1.0 - e, XC + AW + 1.0 + e, FOOT if i == 0 else 0.0, 0.18 * (i + 1), 104.0, 114.0 + e, np.array(WHITE) * 0.9, "xXZY")


def main():
    for f in (nave, facade, octagon, cupola, campanile, baptistery, sagrato):
        f()
    for a in (90, 180, -90):
        tribune(a)
    save("Q191739", freq=0.08)


if __name__ == "__main__":
    main()
