"""
Palacio Real de Riofrío (Q1972987), Real Sitio de San Ildefonso (Segovia) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Virgilio (Vigilio) Rabaglio (died 1800), 1752–1759, for Elisabeth Farnese, exterior decoration by
Pedro Sermini; left unfinished, used as a hunting lodge. Public domain.

What is modelled: the square palace (≈ 85 m a side) round its square courtyard, three storeys, the pink render
with granite pilasters, plinth, string course, window frames with alternating pediments, balconies, the heavy
cornice and the stone balustrade with urns, the arms of Elisabeth Farnese over the entrance, the slate roofs
(hipped over the north and south ranges, falling to the courtyard behind flat lead terraces over the east and
west ranges) with their chimneys, the courtyard with its arcaded ground floor and paved
floor, the four light wells and the skylights in the roofs, the paved forecourt (the Explanada) south of the palace
with its granite bands and its two exedras, the Casa de Oficios along its east side (the curved range of granite
arches with its pink upper floor, the blocks behind it, simplified), and the east court with its trees and low wall.
Not modelled: the forest.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 11279244: outline 84.8 × 85.5 m with the four corner pavilions (17.5 m wide) standing
  out ≈ 1.2 m on the east and west sides; sides at 73.4° / 163.4°, so the entrance façade on the forecourt faces
  163.4° (south-south-east). The four small light wells are at the corners of the ridges.
- PNOA orthophoto (IGN): the courtyard, 36 m square inside its walls (OpenStreetMap draws it smaller and off
  centre: the orthophoto is used), the roofs (the ridges of the north and south ranges ≈ 29 m from the centre,
  the flat terraces of the east and west ranges), the forecourt (≈ 96 × 84 m in front of the south façade, without its east side by the Casa de Oficios).
- Heights measured on a near-frontal photo of the south façade (Wikimedia Commons «Riofrio - Palacio Real
  01.JPG», scaled by the 84.8 m of the outline, ±5 %): ground floor to the string course 6.3 m, main floor windows
  7.4–11.0 m, upper windows 14.0–16.6 m, cornice at 20 m, balustrade to 21.3 m, urns to 22.6 m, the arms to ≈ 26 m;
  19 bays on each front (3 + 13 + 3); checked with the surface model of the IGN (MDS05): parapet about 22 m, ridges
  about 24.5 m, the Casa de Oficios about 10 m.
Colours: pink render, grey granite of the Guadarrama, dark slate, pale green shutters.

Axes (docs/MODEL_SPEC.md): +Y up, the entrance (south) façade faces +Z (heading 163.4°), +X to the east-north-east;
origin on the ground at the centroid of the OSM outline.

    python model_sources/Q1972987_palacio_real_de_riofrio.py   -> models/Q1972987/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import damkit as K  # noqa: E402
import toledokit as T  # noqa: E402
import villakit as V  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q1972987"
rng = np.random.default_rng(1752)
arr = np.array
PINK = arr((0.97, 0.845, 0.80))
ROSE = arr((0.92, 0.785, 0.745))                # the deeper pink of the Casa de Oficios
CREAM = arr((0.90, 0.83, 0.69))
GRAN = arr((0.80, 0.745, 0.65))
GREY = arr((0.80, 0.785, 0.75))
SLATE = arr((0.42, 0.45, 0.50))
TILE = arr((0.70, 0.47, 0.37))
SHUT = arr((0.76, 0.86, 0.79))
WHITE = arr((0.88, 0.89, 0.86))
GLASS = arr((0.20, 0.25, 0.28))
IRON = arr((0.13, 0.14, 0.14))
GOLD = arr((0.85, 0.745, 0.57))
PAVE = arr((0.77, 0.75, 0.71))
BAND = arr((0.66, 0.63, 0.58))
S, P_ = "arenisca", "stucco"

FOUND = -3.0
E = 20.0                                       # top of the cornice
C = 18.0                                       # half side of the courtyard
Y1, Y2, Y3 = 1.35, 7.4, 14.3                   # plinth, main floor, upper floor
W_ = 24.9                                      # where the corner pavilions begin
OUT_ = [(42.4, 42.55), (W_, 42.55), (W_, 41.6), (-W_, 41.6), (-W_, 42.55), (-42.35, 42.55), (-42.35, W_), (-41.15, W_), (-41.15, -W_), (-42.35, -W_),
        (-42.35, -42.7), (-W_, -42.7), (-W_, -41.55), (W_, -41.55), (W_, -42.7), (42.4, -42.7), (42.4, -W_), (41.1, -W_), (41.1, W_), (42.4, W_)]
COURT = [(-C, -C), (C, -C), (C, C), (-C, C)]


# ── Windows ──────────────────────────────────────────────────────────────────────
def frame(u, w, y0, y1, t=0.27, d=0.07, c=GRAN):
    for a, b in ((u - w / 2 - t, u - w / 2), (u + w / 2, u + w / 2 + t)):
        A.bx(S, a, b, y0, y1 + t, 0.0, d, c, "xXZ")
    A.bx(S, u - w / 2, u + w / 2, y1, y1 + t, 0.0, d, c * 1.02, "ZyY")


def leaves(u, w, y0, y1, c, d=0.16):
    """Two closed wooden shutters with their peepholes."""
    for k in (-1, 1):
        a, b = sorted((u + k * 0.02, u + k * w / 2))
        A.rect("madera", a, b, y0, y1, c * rng.uniform(0.95, 1.04), -d)
        m = u + k * 0.24
        A.rect("vidrio", m - 0.08, m + 0.08, y0 + (y1 - y0) * 0.33, y0 + (y1 - y0) * 0.33 + 0.36, GLASS, -d + 0.02)
    A.rect("madera", u - 0.02, u + 0.02, y0, y1, c * 0.55, -d)


def half_open(u, w, y0, y1, c, d=0.16):
    A.rect("vidrio", u - w / 2, u + w / 2, y0, y1, GLASS * 0.7, -d)
    for k in (-1, 1):
        a, b = sorted((u + k * w * 0.27, u + k * w / 2))
        A.rect("madera", a, b, y0, y1, c, -d + 0.03)


def crown(u, y, w, round_, c=GRAN):
    """The pediment of a main-floor window: segmental or triangular."""
    h = w / 2 + 0.55
    A.bx(S, u - h, u + h, y, y + 0.17, 0.0, 0.34, c * 1.03, "xXZYy")
    if round_:
        t = np.linspace(0, math.pi, 8)
        P = [(u - h * math.cos(a), y + 0.17 + 0.78 * math.sin(a) ** 0.85) for a in t]
    else:
        P = [(u - h, y + 0.17), (u, y + 1.05), (u + h, y + 0.17)]
    A.flat(S, P, c * 0.95, 0.08)
    I = [(u + (x - u) * 0.84, y + 0.17 + (q - y - 0.17) * 0.78) for x, q in P]
    A.strip(S, I, P, c * 1.05, 0.34)
    for a, b in zip(P, P[1:]):
        A.add(S, [(a[0], a[1], 0.0), (b[0], b[1], 0.0), (b[0], b[1], 0.34), (a[0], a[1], 0.34)], c * 1.02, (0, 1, 0))
    for a, b in zip(I, I[1:]):
        A.add(S, [(a[0], a[1], 0.08), (b[0], b[1], 0.08), (b[0], b[1], 0.34), (a[0], a[1], 0.34)], c * 0.8, (0, -1, 0))


def balcony(u0, u1, y, n=2, d=0.85):
    A.bx(S, u0, u1, y - 0.24, y, 0.0, d, GRAN * 0.96, "xXZYy")
    for k in range(n):
        u = u0 + 0.35 + (u1 - u0 - 0.7) * k / (n - 1)
        A.slab(S, [(u - 0.13, y - 0.6), (u + 0.13, y - 0.6), (u + 0.13, y - 0.24), (u - 0.13, y - 0.24)], 0.0, 0.55, GRAN)
    V.rail(u0 + 0.05, u1 - 0.05, y, d - 0.06, 1.0, IRON, 0.19, t=0.018, back=False)
    for u, s in ((u0 + 0.05, -1), (u1 - 0.05, 1)):
        for q in (0.2, 0.42, 0.64):
            A.bx("hierro", u - 0.018, u + 0.018, y, y + 1.0, q - 0.018, q + 0.018, IRON, "xX")
        A.bx("hierro", u - 0.025, u + 0.025, y + 0.95, y + 1.0, 0.0, d - 0.05, IRON, "xXY")


# ── The fronts ───────────────────────────────────────────────────────────────────
def front(L, us, door=False, first=0):
    """One stretch of an outer front, with its bays at us."""
    o1 = [T.op("flat", u, 1.42, 1.65, 4.75) for u in us if not (door and abs(u) < 1)]
    if door:
        o1.append(T.op("round", 0.0, 2.75, 0.0, 5.55, 9))
    o2 = [T.op("flat", u, 1.5, Y2, 11.15) if not (door and abs(u) < 1) else T.op("round", u, 1.6, Y2, 11.5, 7) for u in us]
    o3 = [T.op("flat", u, 1.32, 14.55, 16.95) for u in us]
    T.wall(-L / 2, L / 2, FOUND, Y1, GRAN * 0.95, None, [o for o in o1 if o["P"][0][0] < 1], w=0.16, mat=S, course=0)
    A.bx(S, -L / 2 - 0.16, L / 2 + 0.16, Y1 - 0.02, Y1 + 0.1, 0.0, 0.2, GRAN * 1.04, "ZY")
    T.wall(-L / 2, L / 2, Y1, Y2 - 0.3, PINK, None, o1, mat=P_, course=0)
    A.rect(P_, -L / 2, L / 2, Y2 - 0.3, Y2, PINK, 0.0)
    A.bx(S, -L / 2 - 0.12, L / 2 + 0.12, Y2 - 0.3, Y2 - 0.02, 0.0, 0.14, GRAN, "ZYy")
    T.wall(-L / 2, L / 2, Y2, Y3, PINK, None, o2, mat=P_, course=0)
    A.bx(S, -L / 2 - 0.12, L / 2 + 0.12, Y3 - 0.22, Y3 + 0.03, 0.0, 0.14, GRAN, "ZYy")
    T.wall(-L / 2, L / 2, Y3, E, PINK, None, o3, mat=P_, course=0)
    for o in o1 + o2 + o3:
        T.reveal(S, o, 0.2, GRAN * 0.93, None)
    for k, u in enumerate(us):
        c = door and abs(u) < 1
        if not c:
            frame(u, 1.42, 1.65, 4.75)
            A.bx(S, u - 1.05, u + 1.05, 1.47, 1.65, 0.0, 0.22, GRAN * 1.04, "xXZYy")
            leaves(u, 1.42, 1.65, 4.75, WHITE if k % 3 else SHUT)
            A.bx(S, u - 1.0, u + 1.0, 5.02, 5.36, 0.0, 0.1, GRAN * 0.98, "xXZ")
            A.bx(S, u - 1.28, u + 1.28, 5.36, 5.56, 0.0, 0.33, GRAN * 1.05, "xXZYy")
            A.add(S, [(u - 0.75, 5.56, 0.12), (u + 0.75, 5.56, 0.12), (u + 0.3, 6.0, 0.12), (u - 0.3, 6.0, 0.12)], GRAN, (0, 0, 1))
        if c:
            T.arch(S, o2[k], 0.3, GRAN * 1.03, 0.08, edge=0.08)
            A.flat("madera", T.outline(o2[k]), SHUT, -0.17)
            A.rect("madera", u - 0.02, u + 0.02, Y2, 10.7, SHUT * 0.55, -0.15)
            A.bx(S, u - 1.5, u + 1.5, 11.95, 12.1, 0.0, 0.3, GRAN * 1.03, "xXZYy")
            crown(u, 11.95, 1.9, True)
        else:
            frame(u, 1.5, Y2, 11.15)
            (half_open if (k * 7 + first) % 9 == 4 else leaves)(u, 1.5, Y2, 11.15, SHUT)
            A.bx(S, u - 1.02, u + 1.02, 11.42, 11.72, 0.0, 0.1, GRAN * 0.97, "xXZ")
            crown(u, 11.72, 1.5, (k + first) % 2 == 1)
        if not (door and abs(u) < 5):
            balcony(u - 1.3, u + 1.3, Y2)
        frame(u, 1.32, 14.55, 16.95, 0.3)
        A.rect("vidrio", u - 0.66, u + 0.66, 14.55, 16.95, GLASS, -0.19)
        for q in (-0.61, -0.05, 0.05, 0.61):
            A.rect("madera", u + q - 0.05, u + q + 0.05, 14.55, 16.95, SHUT * 0.9, -0.15)
        for q in (14.6, 16.2, 16.9):
            A.rect("madera", u - 0.62, u + 0.62, q - 0.05, q + 0.05, SHUT * 0.9, -0.14)
        V.rail(u - 0.64, u + 0.64, 14.55, 0.0, 0.85, IRON, 0.16, t=0.014, back=False)


def quoins(u, w=1.5):
    """The rusticated granite pilaster at the corners of the pavilions."""
    n = 28
    for k in range(n):
        y0, y1 = Y1 + (18.45 - Y1) * k / n, Y1 + (18.45 - Y1) * (k + 1) / n
        A.bx(S, u - w / 2, u + w / 2, y0 + 0.03, y1 - 0.03, 0.0, 0.17, GRAN * rng.uniform(0.94, 1.05), "xXZ")
    A.rect(S, u - w / 2, u + w / 2, Y1, 18.45, GRAN * 0.72, 0.1)


def urn(x, z, y):
    """A stone vase full of flowers on its die."""
    A.lat(S, [(0.0, 0.0), (0.27, 0.0), (0.15, 0.14), (0.13, 0.26), (0.38, 0.52), (0.42, 0.8), (0.3, 0.98), (0.44, 1.1), (0.38, 1.22), (0.0, 1.45)],
          GOLD * 0.95, 8, x, z, y)


def parapet(L, us):
    """The balustrade: dies with vases over every pier, balusters between them."""
    q = [-L / 2 + 0.45] + [(a + b) / 2 for a, b in zip(us, us[1:])] + [L / 2 - 0.45]
    A.bx(S, -L / 2, L / 2, E, E + 0.28, -0.42, 0.0, GRAN * 0.97, "zZY")
    A.bx(S, -L / 2 - 0.05, L / 2 + 0.05, E + 1.1, E + 1.32, -0.47, 0.06, GRAN * 1.04, "zZYy")
    for u in q:
        A.bx(S, u - 0.42, u + 0.42, E + 0.28, E + 1.1, -0.44, 0.03, GRAN, "xXzZ")
    for a, b in zip(q, q[1:]):
        n = max(3, int((b - a - 0.9) / 0.34))
        for k in range(n):
            u = a + 0.45 + (b - a - 0.9) * (k + 0.5) / n
            A.bx(S, u - 0.085, u + 0.085, E + 0.28, E + 1.1, -0.3, -0.13, GRAN * 1.03, "xXzZ")
    return q


def arms():
    """The arms of Elisabeth Farnese over the door, with two cherubs and the crown."""
    y = E + 0.35
    A.bx(S, -2.6, 2.6, E, E + 1.32, -0.5, 0.12, GRAN, "xXzZY")
    sh = [(0.0, 0.0), (0.7, 0.25), (1.3, 1.0), (1.95, 1.7), (1.9, 2.5), (1.35, 2.75), (1.95, 3.35), (1.8, 3.95), (0.95, 3.75), (0.5, 4.1)]
    P = [(x, y + h) for x, h in sh] + [(-x, y + h) for x, h in sh[:0:-1]]
    A.slab(S, P, -0.25, 0.32, GOLD)
    for k in (-1, 1):
        ov = [(k * 0.68 + 0.58 * math.cos(a), y + 2.25 + 0.95 * math.sin(a) * (1.0 if math.sin(a) > 0 else 1.15)) for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)]
        A.slab(S, ov, 0.3, 0.46, GOLD * 1.1)
        if k < 0:
            A.rect(S, -0.72, -0.64, y + 1.4, y + 3.0, GOLD * 0.7, 0.48)
            A.rect(S, -1.15, -0.2, y + 2.2, y + 2.28, GOLD * 0.7, 0.48)
        else:
            for a, h in ((0.45, 2.75), (0.9, 2.75), (0.45, 2.25), (0.9, 2.25), (0.68, 1.75)):
                A.disc(S, a, y + h, 0.13, GOLD * 0.72, 0.48, 6)
        A.limb(S, (k * 1.2, y + 0.6, 0.3), (k * 1.75, y + 1.7, 0.4), 0.16, 0.13, GOLD * 1.05)
        A.person(S, k * 2.55, E + 1.32, -0.15, 1.75, GOLD * 0.92, -k * 25.0, "sit")
    A.ball(S, 0.0, y + 3.65, 0.35, 0.28, GOLD, 8)
    A.lat(S, [(0.0, 4.05), (0.52, 4.05), (0.55, 4.35), (0.85, 4.85), (0.72, 5.2), (0.25, 5.45), (0.0, 5.5)], GOLD * 1.03, 10, 0.0, 0.05, y)
    A.ball(S, 0.0, y + 5.65, 0.05, 0.2, GOLD, 6)
    A.bx("hierro", -0.02, 0.02, y + 5.8, y + 6.3, 0.03, 0.07, IRON)
    A.bx("hierro", -0.17, 0.17, y + 6.05, y + 6.09, 0.03, 0.07, IRON)


def portal():
    """The granite doorway: rusticated piers, the arch, the long iron balcony on its brackets."""
    for k in (-1, 1):
        for j in range(9):
            y0, y1 = 0.0 + 0.62 * j, 0.62 * (j + 1)
            A.bx(S, *sorted((k * 1.72, k * 2.75)), y0 + 0.03, y1 - 0.03, 0.0, 0.5 if j else 0.62, GRAN * rng.uniform(0.95, 1.05), "xXZYy")
        A.rect(S, *sorted((k * 1.72, k * 2.75)), 0.0, 5.6, GRAN * 0.7, 0.4)
        A.bx(S, *sorted((k * 1.62, k * 2.9)), 5.6, 5.95, 0.0, 0.65, GRAN * 1.05, "xXZYy")
        A.bx(S, *sorted((k * 1.72, k * 2.75)), 5.95, 6.75, 0.0, 0.5, GRAN, "xXZ")
    A.bx(S, -3.0, 3.0, 6.75, Y2 - 0.24, 0.0, 0.8, GRAN * 1.05, "xXZYy")
    A.rect(S, -1.72, 1.72, 5.95, 6.75, GRAN * 0.97, 0.3)
    o = T.op("round", 0.0, 2.75, 0.0, 5.55, 9)
    T.wall(-1.75, 1.75, 0.0, 5.95, GRAN * 0.98, None, [o], w=0.3, mat=S, course=0)
    T.reveal(S, o, 0.45, GRAN * 0.9, None, 0.3, sill=PAVE)
    T.arch(S, o, 0.3, GRAN * 1.05, 0.34, edge=0.04)
    A.flat("madera", T.outline(o), SHUT * 0.96, -0.15)
    A.bx("madera", -1.37, 1.37, 4.1, 4.3, -0.15, -0.08, SHUT * 0.85, "ZYy")
    A.rect("madera", -0.03, 0.03, 0.0, 4.1, SHUT * 0.5, -0.12)
    for k in (-1, 1):
        for y0, y1 in ((0.35, 1.3), (1.6, 3.85)):
            A.bx("madera", *sorted((k * 0.2, k * 1.2)), y0, y1, -0.15, -0.1, SHUT * 1.03, "xXZYy")


def bays(L):
    if L > 40:
        st = (L - 1.0) / 13
        return [st * (k - 6) for k in range(13)]
    return [-5.05, 0.0, 5.05] if L > 10 else []


def palace():
    for a, b, L in A.sides(OUT_):
        n = arr((-(b[1] - a[1]), b[0] - a[0])) / L
        south = n[1] > 0.9
        with A.side(a, b):
            if L < 3:                                                    # the little returns of the pavilions
                A.rect(S, -L / 2, L / 2, FOUND, E, GRAN * 0.96, 0.0)
                A.bx(S, -L / 2, L / 2, E, E + 1.32, -0.4, 0.0, GRAN, "ZY")
                continue
            us = bays(L)
            main = south and L > 40
            front(L, us, main, 0 if L > 40 else 1)
            if L < 40:
                for u in (-L / 2 + 0.72, L / 2 - 0.72):
                    quoins(u)
            q = parapet(L, us)
            for u in q:
                if not (main and abs(u) < 3.0):
                    urn(u, -0.2, E + 1.32)
            if main:
                portal()
                balcony(-4.95, 4.95, Y2, 4, 1.0)
                arms()
    A.mould(S, OUT_, [(0.0, 18.45), (0.14, 18.6), (0.14, 18.95), (0.3, 19.1), (0.34, 19.3), (0.85, 19.55), (0.92, 19.8), (0.92, 19.92), (0.0, E)], GRAN)
    roofs()
    court()


def court():
    """The courtyard: nine arches of granite on each side, the main floor with its balconies, the upper floor."""
    y1, y2 = 6.4, 13.4
    for a, b, L in A.sides(COURT):
        with A.side(b, a):
            st = L / 9
            us = [st * (k - 4) for k in range(9)]
            o1 = [T.op("round", u, 2.75, 0.0, 5.2, 7) for u in us]
            T.wall(-L / 2, L / 2, -0.6, y1, GREY, None, o1, mat=S, course=0)
            for u, o in zip(us, o1):
                T.reveal(S, o, 0.9, GREY * 0.93, None, sill=PAVE * 0.8)
                T.arch(S, o, 0.32, GREY * 1.05, 0.05, edge=0.05)
                A.rect(P_, u - st / 2, u + st / 2, 0.0, 5.6, PINK * 0.55, -3.4)
                A.rect("madera", u - 0.75, u + 0.75, 0.0, 3.2, SHUT * 0.55, -3.36)
                A.add("losas", [(u - st / 2, 0.03, -0.9), (u + st / 2, 0.03, -0.9), (u + st / 2, 0.03, -3.4), (u - st / 2, 0.03, -3.4)], PAVE * 0.7, (0, 1, 0))
            for k in range(10):
                u = st * (k - 4.5)
                a0, a1 = max(-L / 2, u - 0.62), min(L / 2, u + 0.62)
                A.bx(S, a0, a1, 3.5, 3.85, 0.0, 0.16, GREY * 1.06, "xXZYy")
            A.bx(S, -L / 2, L / 2, y1 - 0.2, y1 + 0.12, 0.0, 0.25, GREY * 1.05, "ZYy")
            o2 = [T.op("flat", u, 1.4, y1 + 0.6, y1 + 4.1) for u in us]
            o3 = [T.op("flat", u, 1.25, y2 + 0.5, y2 + 2.8) for u in us]
            T.wall(-L / 2, L / 2, y1, y2, PINK, None, o2, mat=P_, course=0)
            T.wall(-L / 2, L / 2, y2, E, PINK, None, o3, mat=P_, course=0)
            A.bx(S, -L / 2, L / 2, y2 - 0.2, y2, 0.0, 0.13, GREY, "ZYy")
            for k, (u, p, q) in enumerate(zip(us, o2, o3)):
                T.reveal(S, p, 0.2, GREY, None)
                T.reveal(S, q, 0.2, GREY, None)
                frame(u, 1.4, y1 + 0.6, y1 + 4.1, 0.25, 0.06, GREY)
                frame(u, 1.25, y2 + 0.5, y2 + 2.8, 0.25, 0.06, GREY)
                leaves(u, 1.4, y1 + 0.6, y1 + 4.1, SHUT)
                leaves(u, 1.25, y2 + 0.5, y2 + 2.8, SHUT)
                A.bx(S, u - 1.05, u + 1.05, y1 + 4.5, y1 + 4.68, 0.0, 0.25, GREY * 1.05, "xXZYy")
                V.rail(u - 0.7, u + 0.7, y1 + 0.6, 0.08, 0.95, IRON, 0.2, t=0.016, back=False)
            A.bx(S, -L / 2, L / 2, 18.7, 19.4, 0.0, 0.25, GREY, "Zy")
            A.bx(S, -L / 2, L / 2, 19.4, E, 0.0, 0.7, GREY * 1.05, "ZYy")
    A.deck("losas", COURT, 0.04, PAVE * arr((1.04, 1.0, 0.94)))
    A.bx("losas", -0.9, 0.9, 0.04, 0.09, -C + 0.5, C - 0.5, BAND, "Y")
    A.bx("losas", -C + 0.5, C - 0.5, 0.04, 0.08, -0.9, 0.9, BAND, "Y")


def roofs():
    """A ring of slate: up from the parapet to the ridge and down to the courtyard, with the wells, the skylights and the chimneys."""
    H = 24.7
    O, M, I = 40.6, 30.0, C - 0.6
    ring = lambda h: [(-h, -h), (h, -h), (h, h), (-h, h)]  # noqa: E731
    A.deck("lead", OUT_, E + 0.02, GREY * 0.9, [ring(O - 0.3)])
    for p, q, y0, y1 in ((O, M, E + 0.35, H), (M, I, H, E + 0.1)):
        a, b = ring(p), ring(q)
        for k in range(4):
            j = (k + 1) % 4
            n = arr((0.0, 1.0, 0.0))
            for i in range(6):                                          # strips, so that the slate has some life
                f = lambda s, t: tuple(arr((a[k][0], y0, a[k][1])) * (1 - s) * (1 - t) + arr((a[j][0], y0, a[j][1])) * s * (1 - t)  # noqa: E731
                                       + arr((b[k][0], y1, b[k][1])) * (1 - s) * t + arr((b[j][0], y1, b[j][1])) * s * t)
                A.add("pizarra", [f(i / 6, 0), f((i + 1) / 6, 0), f((i + 1) / 6, 1), f(i / 6, 1)], SLATE * rng.uniform(0.94, 1.07), n)
    for k in range(4):                                                   # lead ridges and hips
        with A.at(90 * k):
            A.bx("lead", -M, M, H - 0.02, H + 0.14, M - 0.16, M + 0.16, GREY * 0.95, "zZY")
            A.add("lead", [(O - 0.15, E + 0.42, O + 0.15), (O + 0.15, E + 0.42, O - 0.15), (M + 0.15, H + 0.12, M - 0.15), (M - 0.15, H + 0.12, M + 0.15)], GREY, (0, 1, 0))
    for x, z in ((25.3, -27.6), (-23.8, -27.3), (26.7, 29.0), (-25.9, 28.7)):     # the light wells (OpenStreetMap, orthophoto)
        hx, hz = 3.3 + 0.9 * (z > 0), 2.8
        R = [(x - hx, z - hz), (x + hx, z - hz), (x + hx, z + hz), (x - hx, z + hz)]
        for a, b, L in A.sides(R):
            with A.side(a, b):
                A.rect(P_, -L / 2, L / 2, 21.0, 25.1, CREAM, 0.0)
                A.bx(S, -L / 2, L / 2, 25.1, 25.35, -0.45, 0.1, GREY, "zZYy")
            with A.side(b, a):
                A.rect(P_, -L / 2, L / 2, 21.0, 25.1, CREAM * 0.5, -0.45 + 0.0)
        A.deck("suelo", R, 22.6, arr((0.10, 0.10, 0.11)))
    sky = [(sx * 25.5, z, 90) for sx in (-1, 1) for z in (-13.5, 14.0)] + [(-13.0, -26.5, 0), (13.8, -26.5, 0)]
    for x, z, t in sky:                                                  # the dormer-like skylights on the inner slopes
        s = arr((math.copysign(1, x), 0.0)) if t else arr((0.0, -1.0))
        with A.at({(1, 0): 270, (-1, 0): 90, (0, -1): 0}[(int(s[0]), int(s[1]))], x, z):
            A.bx(P_, -2.2, 2.2, 21.5, 24.6, -2.5, 1.2, CREAM * 0.95, "xXZ")
            A.rect("vidrio", -1.7, 1.7, 23.0, 24.35, GLASS * 1.6, 1.22)
            for q in (-0.85, 0.0, 0.85):
                A.rect("madera", q - 0.05, q + 0.05, 23.0, 24.35, WHITE, 1.25)
            for k in (-1, 1):
                A.add("pizarra", [(k * 2.5, 24.5, -3.0), (k * 2.5, 24.5, 1.5), (0.0, 25.5, 1.5), (0.0, 25.5, -3.0)], SLATE, (k * 0.4, 1, 0))
            A.add(P_, [(-2.5, 24.5, 1.45), (2.5, 24.5, 1.45), (0.0, 25.5, 1.45)], CREAM, (0, 0, 1))
    line = [-35.0, -30.0, -19.0, -14.5, -5.5, 8.0, 17.0, 22.0, 32.5]     # the chimneys, on the outer slopes (orthophoto)
    for k in range(4):
        with A.at(90 * k):
            for u in line:
                d = 34.8 if abs(u) < 34 else 36.5
                y = E + 0.35 + (H - E - 0.35) * (O - max(d, abs(u))) / (O - M)
                A.bx(P_, u - 0.62, u + 0.62, y - 0.6, y + 2.7, d - 0.42, d + 0.42, PINK * 0.95, "xXzZ")
                A.bx(S, u - 0.75, u + 0.75, y + 2.7, y + 2.92, d - 0.55, d + 0.55, GRAN, "xXzZYy")
                for q in (-0.3, 0.3):
                    A.bx("ladrill", u + q - 0.15, u + q + 0.15, y + 2.92, y + 3.35, d - 0.15, d + 0.15, TILE, "xXzZY")


# ── The Casa de Oficios, along the east side of the forecourt ────────────────────
LINE = [(53.0, 43.0 + 33.0 * k / 8) for k in range(8)] + [(53.0, 76.0), (56.3, 78.9), (58.7, 82.6), (59.9, 86.8), (60.3, 91.0), (60.3, 95.4), (59.9, 99.6), (58.7, 103.8), (56.3, 107.5)]
LINE += [(53.0, 110.4 + 34.0 * k / 8) for k in range(9)]
BACK = [(65.3, z) for z in np.linspace(43.0, 74.0, 8)] + [(65.3, 74.0), (67.3, 77.5), (68.8, 81.5), (69.8, 86.0), (70.2, 91.0), (70.2, 95.4), (69.8, 100.4), (68.8, 104.9), (67.3, 108.9)]
BACK += [(65.3, 112.4 + 32.0 * k / 8) for k in range(9)]
EO, RO = 8.6, 11.6                            # its eaves and its ridge


def arcade():
    for i, (a, b) in enumerate(zip(LINE, LINE[1:])):
        A_, B_ = arr(a), arr(b)
        p, q = arr(BACK[i]), arr(BACK[i + 1])
        L = float(np.linalg.norm(B_ - A_))
        slate = i < 21
        mat, col = ("pizarra", SLATE) if slate else ("teja", TILE)
        with A.side(a, b):
            w = L - 1.15
            o = T.op("round", 0.0, w, 0.0, 4.95, 8)
            T.wall(-L / 2, L / 2, -1.6, 5.55, GREY, None, [o], mat="arenisca", course=0)
            T.reveal(S, o, 0.95, GREY * 0.95, None)
            T.arch(S, o, 0.34, GREY * 1.05, 0.05, edge=0.05)
            for k in (-1, 1):
                A.bx(S, *sorted((k * (L / 2 - 0.68), k * L / 2)), 3.0, 3.35, -0.95, 0.12, GREY * 1.06, "xXZYy")
                A.bx(S, *sorted((k * (L / 2 - 0.66), k * L / 2)), -0.2, 0.55, -0.98, 0.1, GREY * 0.93, "xXZY")
            A.bx(S, -L / 2 - 0.06, L / 2 + 0.06, 5.45, 5.72, 0.0, 0.17, GREY * 1.05, "ZYy")
            x = T.op("flat", 0.0, 0.85, 6.35, 7.5)
            T.wall(-L / 2, L / 2, 5.55, EO, ROSE, None, [x], mat=P_, course=0)
            T.reveal(P_, x, 0.22, CREAM, GLASS, 0.0, "vidrio")
            for s0, s1, y0, y1 in ((-0.85, -0.43, 5.95, 7.9), (0.43, 0.85, 5.95, 7.9), (-0.43, 0.43, 5.95, 6.35), (-0.43, 0.43, 7.5, 7.9)):
                A.rect(P_, s0, s1, y0, y1, CREAM, 0.03)
            for s in (-0.38, 0.0, 0.38):
                A.rect("madera", s - 0.035, s + 0.035, 6.35, 7.5, SHUT, -0.18)
            for s in (6.75, 7.12):
                A.rect("madera", -0.42, 0.42, s - 0.025, s + 0.025, SHUT, -0.17)
            A.rect(P_, -L / 2, L / 2, 7.9, EO, CREAM, 0.04)
            A.bx(P_, -L / 2 - 0.1, L / 2 + 0.1, EO - 0.32, EO, 0.0, 0.32, CREAM * 1.02, "ZYy")
            # the wall at the back of the portico, with its cream panels
            A.rect(P_, -L / 2 - 0.5, L / 2 + 0.5, -0.5, 5.2, ROSE * 0.72, -3.9)
            for k in (-1, 1):
                A.rect(P_, *sorted((k * 0.95, k * 1.25)), 0.0, 3.0, CREAM * 0.75, -3.86)
            A.rect(P_, -1.25, 1.25, 3.0, 3.3, CREAM * 0.75, -3.86)
            if i % 4 == 1:
                A.rect("madera", -0.95, 0.95, 0.0, 3.0, SHUT * 0.6, -3.84)
            A.add(P_, [(-L / 2 - 0.5, 5.2, -0.9), (L / 2 + 0.5, 5.2, -0.9), (L / 2 + 0.5, 5.2, -3.9), (-L / 2 - 0.5, 5.2, -3.9)], CREAM * 0.6, (0, -1, 0))
            A.add("losas", [(-L / 2 - 0.5, 0.08, 0.3), (L / 2 + 0.5, 0.08, 0.3), (L / 2 + 0.5, 0.08, -3.9), (-L / 2 - 0.5, 0.08, -3.9)], PAVE * 0.85, (0, 1, 0))
        # the roof: up to the ridge, and down to the back
        n = arr((-(B_ - A_)[1], (B_ - A_)[0])) / L
        ea, eb = A_ + n * 0.55, B_ + n * 0.55
        ma, mb = A_ * 0.45 + p * 0.55, B_ * 0.45 + q * 0.55
        up = lambda v, y: (v[0], y, v[1])  # noqa: E731
        c = col * rng.uniform(0.95, 1.06)
        A.add(mat, [up(ea, EO), up(eb, EO), up(mb, RO), up(ma, RO)], c, (0, 1, 0))
        A.add(mat, [up(ma, RO), up(mb, RO), up(q, EO + 0.4), up(p, EO + 0.4)], c * 0.97, (0, 1, 0))
        with A.side(q, p):
            Lq = float(np.linalg.norm(q - p))
            A.rect(P_, -Lq / 2, Lq / 2, -1.6, EO + 0.4, ROSE, 0.0)
    for (a, p, sg) in ((LINE[0], BACK[0], -1), (LINE[-1], BACK[-1], 1)):          # the two ends
        s = (p, a) if sg < 0 else (a, p)
        with A.side(*s):
            L = abs(p[0] - a[0])
            A.rect(P_, -L / 2, L / 2, -1.6, EO, ROSE, 0.0)
            A.add(P_, [(-L / 2, EO, 0.0), (L / 2, EO, 0.0), (0.0, RO, 0.0)], ROSE, (0, 0, 1))
            A.rect(S, -L / 2, L / 2, -1.6, 0.7, GREY, 0.05)
            for u in (-3.2, 0.0, 3.2):
                A.rect(P_, u - 0.85, u + 0.85, 5.95, 7.9, CREAM, 0.03)
                A.rect("vidrio", u - 0.42, u + 0.42, 6.35, 7.5, GLASS, 0.05)


def block(x0, x1, z0, z1, e, h, roof, col, walls="xXzZ", mat="pizarra"):
    """A plain block of the services: pink walls with small windows and a hipped roof."""
    R_ = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    for a, b, L in A.sides(R_):
        n = (-(b[1] - a[1]) / L, (b[0] - a[0]) / L)
        k = "X" if n[0] > 0.5 else "x" if n[0] < -0.5 else "Z" if n[1] > 0 else "z"
        if k not in walls:
            continue
        with A.side(a, b):
            m = max(1, int(L / 4.6))
            us = [L * ((j + 0.5) / m - 0.5) for j in range(m)]
            ops = [T.op("flat", u, 0.95, y, y + 1.5) for u in us for y in ((1.7, 5.6) if e > 7 else (1.6,))]
            T.wall(-L / 2, L / 2, -2.2, e, ROSE, None, ops, mat=P_, course=0)
            A.rect(S, -L / 2, L / 2, -2.2, 0.6, GREY, 0.04)
            for o in ops:
                u, y = o["u"], o["P"][0][0]
                T.reveal(P_, o, 0.2, CREAM, GLASS, 0.0, "vidrio")
                for s0, s1, q0, q1 in ((-0.78, -0.475, y - 0.3, y + 1.8), (0.475, 0.78, y - 0.3, y + 1.8), (-0.475, 0.475, y - 0.3, y), (-0.475, 0.475, y + 1.5, y + 1.8)):
                    A.rect(P_, u + s0, u + s1, q0, q1, CREAM, 0.03)
                A.rect("madera", u - 0.04, u + 0.04, y, y + 1.5, SHUT, -0.17)
            A.bx(P_, -L / 2, L / 2, e - 0.3, e, 0.0, 0.3, CREAM, "ZYy")
    if roof:
        V.hiproof(x0, x1, z0, z1, e, h, col, (6, 4), mat, 0, 0.45, False)


def oficios():
    arcade()
    block(65.3, 72.0, 30.5, 56.0, 8.8, 2.6, True, SLATE, "xXz")
    # the main block round its covered court
    x0, x1, z0, z1, e = 65.4, 95.0, 55.5, 110.0, 9.0
    block(x0, x1, z0, z1, e, 0, False, SLATE, "XzZ")
    a, b = (z1 - z0) / 2 + 0.45, (x1 - x0) / 2 + 0.45
    with A.at(0, (x0 + x1) / 2, 0.0):
        zc = 74.0
        O = [(-b, z0 - 0.45), (b, z0 - 0.45), (b, 93.0), (-b, 93.0)]
        I = [(-7.2, zc - 6.4), (5.2, zc - 6.4), (5.2, zc + 6.4), (-7.2, zc + 6.4)]
        for k in range(4):
            j = (k + 1) % 4
            m0, m1 = [(O[t][0] * 0.5 + I[t][0] * 0.5, O[t][1] * 0.5 + I[t][1] * 0.5) for t in (k, j)]
            for p, q, y0, y1 in ((O[k], O[j], e, 12.4), (I[k], I[j], 10.4, 12.4)):
                A.add("pizarra", [(p[0], y0, p[1]), (q[0], y0, q[1]), (m1[0], y1, m1[1]), (m0[0], y1, m0[1])], SLATE * rng.uniform(0.95, 1.06), (0, 1, 0))
        for k in range(4):                                               # the glazed pyramid over the court
            j = (k + 1) % 4
            A.add("lead", [(I[k][0], 10.45, I[k][1]), (I[j][0], 10.45, I[j][1]), (-1.0, 12.6, zc)], WHITE * rng.uniform(0.97, 1.04), (0, 1, 0))
        for z_, w0, w1 in ((93.0, e, e),):                               # and the hipped roof to the south of it
            r0, r1 = -b + 8.0, b - 6.0
            zr = (93.0 + z1) / 2 - 1.0
            A.add("pizarra", [(-b, e, 80.0), (b, e, 80.0), (r1, 13.4, zr), (r0, 13.4, zr)], SLATE, (0, 1, -0.4))
            A.add("pizarra", [(-b, e, z1 + 0.45), (b, e, z1 + 0.45), (r1, 13.4, zr), (r0, 13.4, zr)], SLATE * 1.04, (0, 1, 0.4))
            for k, r in ((-1, r0), (1, r1)):
                A.add("pizarra", [(k * b, e, 80.0), (k * b, e, z1 + 0.45), (r, 13.4, zr)], SLATE * 0.97, (k * 0.5, 1, 0))
    block(65.4, 95.0, 118.5, 134.0, 8.6, 3.6, True, TILE, "XzZ", "teja")
    block(88.5, 95.0, 109.5, 119.0, 7.6, 1.6, True, TILE, "xX", "teja")
    block(65.4, 72.0, 133.5, 146.0, 8.0, 2.4, True, TILE, "XZ", "teja")
    block(88.0, 94.0, 32.0, 54.0, 3.4, 1.4, True, TILE, "xXzZ", "teja")
    for a, b in (((72.0, 31.0), (88.0, 31.0)), ((94.8, 134.0), (94.8, 145.5)), ((94.8, 145.5), (72.0, 145.5))):
        wall_line([a, b], 2.4)
    # the little tower with its slate cap at the corner by the palace
    x, z = 56.4, 39.0
    block(x - 2.9, x + 2.9, z - 2.9, z + 2.9, 9.8, 0, False, SLATE)
    A.hip("pizarra", [(x - 3.3, z + 3.3), (x + 3.3, z + 3.3), (x + 3.3, z - 3.3), (x - 3.3, z - 3.3)], 9.8, 2.8, SLATE, (3.2, 0.0), 0.2)
    A.ball("lead", x, 12.8, z, 0.28, GREY, 6)
    for z_ in (47.0, 58.0, 73.0, 88.0, 121.0, 138.0):                    # chimneys
        A.bx(P_, 66.6, 67.5, 9.5, 12.9, z_ - 0.4, z_ + 0.4, CREAM, "xXzZ")
        A.bx(S, 66.45, 67.65, 12.9, 13.1, z_ - 0.55, z_ + 0.55, GREY, "xXzZYy")


TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


def wall_line(P, h, c=GREY, t=0.3):
    """A garden wall of rubble with its coping, following the ground."""
    for a, b in zip(P, P[1:]):
        L = math.dist(a, b)
        n = max(1, int(L / 6))
        for k in range(n):
            p, q = [tuple(arr(a) + (arr(b) - arr(a)) * s / n) for s in (k, k + 1)]
            y = max(gy(*p), gy(*q))
            with A.side(p, q):
                A.bx("mamposter", -L / n / 2, L / n / 2, y - 2.0, y + h, -t, t, c, "xXzZ")
                A.bx(S, -L / n / 2, L / n / 2, y + h, y + h + 0.16, -t - 0.08, t + 0.08, c * 1.08, "xXzZYy")


def grounds():
    # the paved strip round the palace
    s = [(-46.3, -46.3), (46.3, -46.3), (46.3, 44.5), (-46.3, 44.5)]
    hole = [(x * 0.99, z * 0.99) for x, z in OUT_]
    A.deck("losas", s, 0.03, PAVE * 1.02, [hole])
    for a, b, L in A.sides(s):
        with A.side(a, b):
            A.rect("losas", -L / 2, L / 2, -1.2, 0.03, BAND, 0.0)
    # the forecourt with its rounded corners, its bands and the two exedras
    arc = lambda x, z, r, a0, a1: [(x + r * math.cos(math.radians(a)), z + r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, 6)]  # noqa: E731
    fc = [(-46.3, 44.5), (52.95, 44.5)] + [q for q in LINE[8:18]] + [(52.95, 143.0)] + arc(46.0, 141.5, 7.0, 13, 90) + arc(-46.0, 141.0, 7.5, 90, 180)
    fc += [(-53.5, 110.4)] + [(-x - 0.3, z) for x, z in LINE[8:18]][::-1] + [(-53.5, 76.0)] + arc(-46.0, 52.0, 7.5, 180, 255)
    A.deck("losas", fc, 0.03, PAVE)
    for a, b, L in A.sides(fc):
        with A.side(a, b):
            A.rect("losas", -L / 2, L / 2, -1.6, 0.03, BAND, 0.0)
    for x in (-46.0, -33.0, -13.0, 12.5, 23.0, 32.5, 46.0):
        A.bx("losas", x - 0.35, x + 0.35, 0.03, 0.07, 52.0, 146.0, BAND, "Y")
    for z in (54.5, 64.0, 79.0, 88.5, 100.0, 109.5, 126.0, 136.0):
        for a, b in ((-52.5, -13.5), (13.0, 52.0)):
            A.bx("losas", a, b, 0.03, 0.065, z - 0.35, z + 0.35, BAND, "Y")
    A.bx("losas", -5.0, 5.0, 0.03, 0.06, 54.0, 148.0, PAVE * 0.93, "Y")
    A.bx("losas", -12.5, 12.5, 0.03, 0.055, 46.0, 54.5, PAVE * 1.06, "Y")
    for k, x in enumerate((-46.0, -36.5, -26.0, -16.0, 19.0, 28.5, 39.0)):   # the row of young trees before the palace
        young(x, 51.0, k)
    for k, z in enumerate((60.0, 67.5, 75.5, 113.0, 122.0, 131.5, 141.0)):
        young(-46.8, z, 20 + k)
        young(48.0, z, 40 + k)
    K.oak(-12.5, 123.5, 0.03, 7.2, 5, (0.24, 0.33, 0.17), 16)
    # the east court: its wall, the planes and the clipped cones
    wall_line([(55.5, -44.0), (109.0, -44.0), (109.0, 30.0)], 0.9)
    wall_line([(109.0, 30.0), (95.0, 30.0)], 0.9)
    for k, (x, z, r) in enumerate(((58.5, -8.0, 6.0), (59.0, 2.0, 5.5), (72.0, -12.0, 5.0), (80.5, -11.0, 4.0), (92.5, -13.0, 5.0), (107.0, -14.0, 6.5), (94.5, -2.0, 5.2), (110.0, -1.0, 5.6))):
        K.oak(x, z, gy(x, z), r, 60 + k, (0.25, 0.36, 0.17), 14)
    for z in (-37.0, -33.0, -29.0, -25.0, -21.0, 10.0, 13.5, 17.5, 21.5):
        x = 60.3
        A.lat("jardin", [(0.0, -0.1), (0.95, 0.05), (1.0, 0.4), (0.05, 3.3), (0.0, 3.3)], arr((0.20, 0.31, 0.16)) * rng.uniform(0.92, 1.08), 8, x, z, gy(x, z))
    for a, b in ((-38.0, -20.0), (9.0, 23.0)):
        y = min(gy(59.0, a), gy(59.0, b))
        A.bx("jardin", 58.7, 59.4, y - 0.5, y + 0.75, a, b, arr((0.24, 0.35, 0.18)), "xXzZY")


def young(x, z, seed):
    A.bx(S, x - 0.75, x + 0.75, 0.02, 0.1, z - 0.75, z + 0.75, BAND * 0.8, "Y")
    A.prism("madera", 0.08, 0.06, 0.03, 2.4, (0.42, 0.35, 0.28), 6, x, z)
    for k in range(3):
        r = np.random.default_rng(seed * 7 + k)
        A.clump(x + r.uniform(-0.35, 0.35), 2.7 + 0.5 * k, z + r.uniform(-0.35, 0.35), 0.95 - 0.13 * k, arr((0.30, 0.40, 0.21)) * r.uniform(0.9, 1.1), seed * 5 + k, 6, 0.75)


def main():
    palace()
    oficios()
    grounds()
    A.save(QID, footprint=[(-54.0, -47.0), (55.0, -47.0), (55.0, 29.0), (96.0, 29.0), (96.0, 147.0), (-54.0, 148.0)], vary=0.05, freq=0.12)


if __name__ == "__main__":
    main()
