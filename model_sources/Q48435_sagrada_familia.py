"""
Basílica de la Sagrada Família (Q48435), Barcelona — the basilica as it stands in late 2026, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Francisco de Paula del Villar (crypt, 1882), Antoni Gaudí (1883–1926, died 1926), then his
successors (Domènec Sugrañes, Francesc Quintana, Isidre Puig i Boada, Lluís Bonet i Garí, Jordi Bonet i
Armengol, Jordi Faulí i Oller and the team of the Junta Constructora). Still being built: protected (see
meta.json).

What is modelled (late 2026):
- The Latin-cross church: the five-aisled nave (5 bays of 7.5 m) with its stepped section (outer aisles,
  clerestory, steep central roof with a row of lanterns), the three-aisled transept, the crossing, the apse
  with its ring of seven chapels and their neo-Gothic pinnacles, the cloister ring round the apse, the west
  sacristy with its ribbed cupola, the cloister on both sides.
- The 14 finished towers: the Tower of Jesus Christ (172.5 m, finished on 20 February 2026, with its white
  four-armed cross), the Tower of the Virgin Mary (138 m, with its 12-pointed glass star, 2021), the four
  towers of the Evangelists (135 m, 2022, with their symbols on top), the four bell towers of the Nativity
  façade (north-east) and the four of the Passion façade (south-west), with their spiral openings and their
  coloured Venetian-glass mosaic finials (mitre, balls, cross).
- The Nativity façade (Gaudí's, the richest sculpture): three portals with sculpted reliefs, the green
  cypress with its white doves over the Portal of Charity, the two columns on turtles. The Passion façade:
  the porch on six leaning bone-like columns, the frieze of bones, the bridge with the Risen Christ between
  the central towers.
- The Glory façade (south-east, the main one, still being built): the end wall of the nave and the grey
  concrete structure of its portico, simplified; the four Glory towers and the great stair do not exist yet.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 9194723 (wikidata Q48435), its outline (441 points, simplified to 258 within
  0.25 m) and building:parts: the bell towers (ways 661321474, 1207779425–1207779428, 1207779447/48/69), the
  Evangelists (relations 16329171–16329174), the Virgin Mary (way 1207779418), the Jesus Christ tower (way
  359084982 and its stages 359084980/83/90/91/93), the crossing stages (ways 359084987, 359084975, relation
  16329175), the west sacristy (relation 16329170), the cloister wing (relation 16329178), the portico columns
  (the small rings of the outline). In model x/z for heading 134.0°: the rows of four bell towers on each
  façade run at 313.3–314.7° (Passion and Nativity), the nave walls at 314.4°: the axis is 314.0°/134.0°.
- es/en.wikipedia and sagradafamilia.org: 90 m long and 60 m wide inside, nave 45 m wide (five aisles,
  7.5 m grid), central nave vault 45 m, side vaults 30 m, crossing 60 m, apse vault 75 m, main floor ~4 m
  above the street; Tower of Jesus Christ 172.5 m (final piece 20 Feb 2026, blessed 10 Jun 2026), cross 17 m
  tall and 13.5 m wide; Virgin Mary 138 m with a 7 m star; Evangelists 135 m; the bell towers 98–112 m
  (OSM: Nativity 98/107/107/98, Passion 107/112/112/107).
- Read on photographs (±5–10 %): outer aisle walls 31 m, clerestory 45 m, nave and transept ridges 64.5 m, apse
  pinnacles 56 m, sacristy 41.6 m, the Nativity portals and the Passion porch.
- Ground: the Eixample is nearly flat here (~1–2 m down to the south-east): default levelling, foundations
  to −3 m.
Colours: warm ochre Montjuïc sandstone, darkened, on the Nativity façade and the apse (the oldest parts);
lighter beige-grey stone on the Passion façade and the nave; grey newer stone and white glazed ceramic on the
central towers; red, gold and white mosaic finials; green cypress; grey concrete on the Glory works.

Axes (docs/MODEL_SPEC.md): +Y up, the main (Glory, south-east, towards Carrer de Mallorca) façade faces +Z
(heading 134.0°), +X points to 44° (the Nativity façade, Carrer de la Marina), −X to the Passion façade
(Carrer de Sardenya), −Z to the apse (Carrer de Provença). Origin on the ground under the centre of the Tower
of Jesus Christ (the crossing).

    python model_sources/Q48435_sagrada_familia.py   -> models/Q48435/model.glb (--footprint prints the footprint)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403
from meshkit import fbm  # noqa: E402

# ── OpenStreetMap (relation 9194723, heading 134.0°, origin 41.4035891, 2.1743496) ──
OUTLINE = [(-40.16, 19.53), (-40.09, 16.41), (-43.07, 14.28), (-42.21, 11.62), (-42.01, 7.98), (-43.19, 7.67), (-43.74,
           6.73), (-41.78, 4.83), (-41.8, 3.22), (-41.45, 2.76), (-40.43, 2.61), (-39.73, -0.13), (-40.21, -0.94), (-39.7,
           -1.19), (-40.31, -4.21), (-41.48, -4.31), (-41.79, -6.27), (-43.68, -8.13), (-43.45, -8.76), (-41.89, -9.46),
           (-42.26, -13.85), (-42.82, -15.08), (-40.36, -16.9), (-40.09, -47.44), (-39.65, -47.47), (-40, -49.89), (-40.75,
           -50.35), (-40.72, -50.78), (-39.83, -50.89), (-39.35, -51.44), (-39.81, -52.43), (-39.41, -52.86), (-38.74,
           -52.86), (-38.32, -52.35), (-37.71, -52.67), (-37.8, -53.21), (-37.39, -53.57), (-36.69, -53.01), (-33.9,
           -52.59), (-33.89, -53.38), (-19.96, -53.22), (-19.77, -44.68), (-19.08, -44.1), (-18.24, -44.85), (-16.26,
           -44.9), (-14.83, -43.43), (-14.78, -41.41), (-16.25, -39.92), (-18.31, -39.86), (-19.01, -40.69), (-19.63,
           -40.12), (-19.5, -37.79), (-20.28, -37.72), (-24.4, -33.27), (-29.15, -33), (-32.57, -33.3), (-32.69, -17.67),
           (-31.05, -16.29), (-28.79, -16.4), (-28.29, -15.68), (-22.87, -15.58), (-22.86, -16.52), (-21.72, -16.55),
           (-22.73, -17.76), (-23.8, -17.56), (-24.03, -18.47), (-22.94, -18.78), (-22.91, -20.39), (-23.89, -20.84),
           (-23.52, -21.73), (-22.63, -21.4), (-21.64, -22.73), (-22.5, -23.71), (-21.53, -24.55), (-20.71, -23.58),
           (-18.75, -24.12), (-20.18, -26.35), (-21.39, -26.23), (-21.47, -27.11), (-20.33, -27.23), (-19.93, -29.25),
           (-20.86, -30.11), (-20.21, -30.92), (-19.19, -30.05), (-17.32, -31.26), (-17.8, -31.8), (-17.46, -32.41),
           (-16.69, -32.58), (-16.81, -34.68), (-18.03, -35.01), (-17.8, -36.1), (-16.48, -35.82), (-15.33, -37.12),
           (-16.04, -38.58), (-15.14, -38.98), (-14.43, -37.68), (-12.29, -37.95), (-12.38, -38.61), (-11.8, -39.13),
           (-11.05, -38.84), (-10.32, -40.75), (-11.4, -41.78), (-10.69, -42.62), (-9.7, -41.67), (-7.96, -42.45), (-7.93,
           -43.92), (-6.89, -43.98), (-6.82, -42.38), (-4.85, -41.83), (-4.54, -42.55), (-3.95, -42.7), (-3.26, -42.12),
           (-1.71, -43.57), (-2.34, -44.83), (-1.45, -45.34), (-0.72, -44.02), (1, -43.93), (1.83, -45.23), (2.64, -44.73),
           (2.02, -43.36), (3.56, -42), (4.23, -42.8), (5, -42.56), (5.2, -41.67), (7.15, -42.35), (7.25, -43.69), (8.17,
           -43.63), (8.14, -42.17), (9.67, -41.39), (10.93, -42.26), (11.59, -41.52), (10.47, -40.48), (11.31, -38.6),
           (11.97, -38.85), (12.55, -38.32), (12.46, -37.54), (14.52, -37.37), (15.45, -38.62), (16.29, -38.11), (15.53,
           -36.64), (16.77, -35.23), (18.04, -35.59), (18.25, -34.83), (16.96, -34.4), (16.81, -32.14), (17.58, -32.08),
           (17.89, -31.47), (17.38, -30.79), (18.99, -29.65), (20.29, -30.52), (20.88, -29.65), (19.76, -28.6), (20.19,
           -26.91), (21.56, -26.71), (21.48, -25.78), (20.01, -25.93), (18.7, -23.75), (20.64, -22.86), (21.49, -23.88),
           (22.37, -23.25), (21.55, -22.3), (22.39, -20.97), (23.51, -21.27), (23.79, -20.37), (22.81, -19.9), (22.83,
           -18.31), (24.05, -17.85), (23.74, -17.05), (22.6, -17.35), (21.62, -15.98), (22.6, -16.02), (22.67, -14.7),
           (29.4, -14.64), (32.64, -18.08), (32.55, -19.26), (39.55, -19.5), (39.57, -13.24), (38.44, -13.13), (37.67,
           -12.19), (37.76, -8.45), (38.71, -7.58), (39.64, -7.6), (39.63, -6.25), (38.57, -6.23), (35.67, -3.32), (35.71,
           4.68), (38.22, 7.36), (39.29, 7.49), (39.31, 8.36), (38.2, 8.46), (37.7, 9.14), (37.53, 13.87), (38.32, 14.82),
           (39.43, 14.84), (39.4, 20.74), (32.41, 20.32), (32.25, 19.15), (29.36, 16.03), (23.24, 16.01), (23.19, 21.47),
           (24.41, 22.21), (24.44, 22.8), (23.22, 23.71), (23.24, 28.83), (24.42, 29.57), (24.44, 30.2), (23.62, 31),
           (23.15, 30.96), (23.13, 36.28), (24.34, 36.97), (24.35, 37.67), (23.42, 38.6), (23.01, 38.57), (23.32, 52.24),
           (21.29, 53.71), (19.38, 54.4), (17.79, 53.04), (15.72, 52.99), (14.12, 54.13), (9.98, 54.08), (8.25, 52.9),
           (6.39, 52.92), (2.48, 55.02), (1.74, 54.72), (-1.07, 55.06), (-2.69, 54.7), (-3.45, 54.9), (-7.62, 52.48),
           (-9.37, 52.69), (-11.13, 54.07), (-14.57, 54.05), (-16.77, 52.51), (-18.87, 52.82), (-20.63, 53.97), (-23.57,
           52.37), (-23.79, 38.12), (-25.02, 37.25), (-25.15, 36.63), (-24.22, 35.74), (-23.63, 35.74), (-23.65, 30.58),
           (-24.99, 29.82), (-25.07, 29.1), (-24.15, 28.22), (-23.61, 28.24), (-23.71, 23.23), (-24.88, 22.42), (-24.98,
           21.81), (-24.17, 20.91), (-23.52, 20.94), (-23.43, 15.64), (-28.8, 15.68), (-28.95, 16.48), (-30.03, 17.17),
           (-31.51, 15.72), (-32.85, 17.05), (-33.27, 45.34), (-40.78, 45.21)]
CROSS80 = [(14.1, 7.45), (15.84, 9.28), (15.6, 13.43), (12.99, 15.93), (8.82, 16.02), (7.07, 14.21), (1.67, 19.39), (-2.44,
           19.3), (-7.87, 13.66), (-9.7, 15.41), (-13.68, 15.28), (-16.27, 12.6), (-16.2, 8.65), (-14.36, 6.88), (-19.58,
           1.47), (-19.5, -2.77), (-14.15, -7.89), (-15.91, -9.71), (-15.64, -13.88), (-13.04, -16.37), (-8.88, -16.47),
           (-7.12, -14.65), (-4.55, -17.12), (5.25, -16.38), (7.46, -14.06), (9.29, -15.83), (13.28, -15.7), (15.82,
           -13.06), (15.78, -9.06), (13.96, -7.31), (19.69, -1.34), (19.45, 2.31)]
CROSS60 = [(15.75, 7.49), (17.04, 8.84), (16.73, 13.96), (13.48, 17.09), (8.33, 17.21), (7.04, 15.86), (2.13, 20.58),
           (-2.96, 20.46), (-7.9, 15.31), (-9.23, 16.6), (-14.2, 16.44), (-17.45, 13.06), (-17.35, 8.14), (-16.02, 6.85),
           (-20.75, 1.93), (-20.66, -3.27), (-15.8, -7.94), (-17.11, -9.27), (-16.79, -14.41), (-13.53, -17.54), (-8.38,
           -17.65), (-7.09, -16.31), (-5, -18.33), (5.77, -17.51), (7.49, -15.73), (8.83, -17.01), (13.8, -16.86), (17,
           -13.52), (16.95, -8.56), (15.61, -7.27), (20.89, -1.78), (20.58, 2.85)]
MARY_BASE = [(-8.74, -23.69), (-7.81, -19.12), (-5.4, -16.63), (-2.13, -15.1), (1.5, -15.1), (5.44, -16.33), (7.62, -19.02),
             (8.71, -23.32), (8.1, -27.09), (5.58, -30.3), (1.88, -31.88), (-1.85, -31.97), (-5.35, -30.4), (-7.7, -27.58)]
SACRISTY = [(-19.81, -46.11), (-19.96, -53.22), (-20.34, -52.99), (-24.43, -53.29), (-28.8, -53.1), (-28.81, -53.37),
            (-29.41, -53.38), (-29.41, -53.17), (-33.44, -53.15), (-33.89, -53.38), (-33.9, -52.59), (-35.64, -53.07),
            (-36.69, -53.01), (-36.91, -53.46), (-37.39, -53.57), (-37.8, -53.21), (-37.71, -52.67), (-38.32, -52.35),
            (-38.74, -52.86), (-39.41, -52.86), (-39.81, -52.43), (-39.78, -51.84), (-39.35, -51.44), (-39.83, -50.89),
            (-40.3, -51.07), (-40.72, -50.78), (-40.75, -50.35), (-40, -49.89), (-39.65, -47.47), (-40.09, -47.44), (-40.25,
            -33.58), (-29.15, -33), (-29.11, -33.23), (-24.81, -33.03), (-24.4, -33.27), (-24.46, -33.52), (-20.28, -37.72),
            (-19.5, -37.79), (-19.63, -40.12), (-19.01, -40.69), (-18.31, -39.86), (-16.25, -39.92), (-14.78, -41.41),
            (-14.83, -43.43), (-16.26, -44.9), (-18.24, -44.85), (-19.08, -44.1), (-19.77, -44.68)]
CROSS100 = [(-7.17, -12.46), (-3.98, -15.52), (4.55, -14.88), (7.42, -11.87), (9.9, -14.26), (12.6, -14.17), (14.26,
            -12.45), (14.23, -9.74), (11.76, -7.36), (18.1, -0.76), (17.93, 1.61), (11.9, 7.4), (14.25, 9.85), (14.08,
            12.73), (12.35, 14.39), (9.45, 14.46), (7.1, 12.01), (1.05, 17.83), (-1.78, 17.76), (-7.83, 11.46), (-10.31,
            13.84), (-13.01, 13.75), (-14.71, 12), (-14.66, 9.32), (-12.17, 6.94), (-18.01, 0.86), (-17.96, -2.08), (-11.96,
            -7.85), (-14.31, -10.3), (-14.14, -13.17), (-12.4, -14.84), (-9.53, -14.9)]
CLOISTER_W = [(-32.84, 19.7), (-40.16, 19.53), (-40.78, 45.21), (-33.27, 45.34)]
COLUMN_FEET = [(-50.08, -9.54), (-48.07, -17.15), (-45.22, -22.76), (-48.35, 16.01), (-50.29, 8.37), (-45.54, 21.72), (40.42, -6.76), (40.20, 7.94)]   # 6 Passion portico columns (16-point stars), 2 Nativity columns (hexagons)

JESUS = (-0.30, 0.20)
MARY = (0.58, -23.07)
EVANGELISTS = [(10.85, 10.45, "Joan"), (-10.83, 10.62, "Mateu"), (-10.90, -10.98, "Marc"), (10.50, -11.09, "Lluc")]
# bell towers: (x, z, height, radius, name) from the OSM parts
PASSION_TOWERS = [(-36.10, 13.75, 107, 4.2, "Felip"), (-36.08, 6.58, 112, 4.2, "Tomàs"),
                  (-36.49, -7.53, 112, 4.2, "Bartomeu"), (-36.46, -14.71, 107, 4.2, "Jaume el Menor")]
NATIVITY_TOWERS = [(34.26, 16.23, 98, 3.6, "Bernabeu"), (34.09, 8.90, 107, 3.6, "Simó"),
                   (34.10, -6.45, 107, 3.6, "Judes Tadeu"), (34.63, -13.99, 98, 3.6, "Maties")]


FOOT, POD = -3.0, 4.5
NEW = (0.718, 0.663, 0.586)        # the newest stone, warm: nave and central towers
PASS_ = (0.72, 0.668, 0.594)       # Passion front and its towers
OLD = (0.502, 0.441, 0.38)         # Nativity front, a century of dust
APSE = (0.537, 0.482, 0.418)
BONE = (0.735, 0.72, 0.68)        # the pale stone of the Passion pediment and the porphyry-topped sacristy
ROOF = (0.623, 0.591, 0.54)
WHITE = (0.86, 0.85, 0.82)
RED, GOLD, ORANGE = (0.62, 0.20, 0.13), (0.76, 0.58, 0.22), (0.74, 0.40, 0.17)
GREEN = (0.27, 0.40, 0.26)
STAR = (0.36, 0.47, 0.46)
DARK, GLASS = (0.10, 0.09, 0.085), (0.13, 0.14, 0.16)
CONC = (0.60, 0.59, 0.565)
ST, MO = "arenisca", "mosaic"
FRUIT = [RED, GOLD, ORANGE, (0.45, 0.50, 0.20), (0.42, 0.22, 0.34), GOLD]


def ball(x, y, z, r, c, mat=MO, n=6):
    prism(mat, 0.0, r * 0.9, y - r, y, c, n, x, z, caps=""); prism(mat, r * 0.9, 0.0, y, y + r, c, n, x, z, caps="")


def limb(mat, pts, c, n=8):
    """A tapering limb through [(x, y, z, r)] with horizontal rings."""
    for (x0, y0, z0, r0), (x1, y1, z1, r1) in zip(pts, pts[1:]):
        for i in range(n):
            a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            m_ = (a + b) / 2
            P = [(x0 + r0 * math.sin(a), y0, z0 + r0 * math.cos(a)), (x0 + r0 * math.sin(b), y0, z0 + r0 * math.cos(b)),
                 (x1 + r1 * math.sin(b), y1, z1 + r1 * math.cos(b)), (x1 + r1 * math.sin(a), y1, z1 + r1 * math.cos(a))]
            add(mat, P[:3], c, (math.sin(m_), 0, math.cos(m_))); add(mat, [P[0], P[2], P[3]], c, (math.sin(m_), 0, math.cos(m_)))


def fruit(x, y, z, s, k):
    """The baskets of fruit in Venetian glass on the gables of the nave."""
    ball(x, y + 0.9 * s, z, 0.95 * s, FRUIT[k % 6]); ball(x, y + 2.2 * s, z, 0.6 * s, FRUIT[(k + 2) % 6], n=5)


def spike(x, z, y, r, h, c, n=6, top=None, mat=ST):
    """A slender stone pinnacle with a knob."""
    lat(mat, [(r, y), (r * 0.95, y + 0.3 * h), (r * 1.25, y + 0.32 * h), (r * 0.7, y + 0.42 * h), (r * 0.16, y + 0.93 * h), (r * 0.42, y + 0.96 * h), (0.0, y + h)], c, n, x, z)
    if top is not None:
        ball(x, y + h, z, r * 0.7, top, n=5)


# ── The towers of the centre ─────────────────────────────────────────────────
def lattice(x, z, n, prof, rows, c, turn=0.0, w=0.62, ribs=0.3, cols=1, y0=None, y1=None, dots=None, rib_c=None):
    """A many-sided stone tower whose faces are pierced by triangular windows, one row pointing up and the next down,
    with ribs on the edges. prof = [(apothem, y)]."""
    ys, rs = [p[1] for p in prof], [p[0] for p in prof]
    R = lambda y: float(np.interp(y, ys, rs))                                                # noqa: E731
    t = math.tan(math.pi / n)
    for i in range(n):
        with at(360.0 * i / n + turn, x, z):
            for (ra, ya), (rb, yb) in zip(prof, prof[1:]):
                add(ST, [(-ra * t, ya, ra), (ra * t, ya, ra), (rb * t, yb, rb), (-rb * t, yb, rb)], c, (0, 0.05, 1))
            y, k = y0 if y0 is not None else ys[0] + 1, i % 2
            while y + rows < (y1 or ys[-1]):
                for q in range(cols):
                    r0, r1 = R(y) + 0.05, R(y + rows * 0.86) + 0.05
                    f = 2 * R(y + rows / 2) * t / cols
                    m_ = (q + 0.5) * f - f * cols / 2
                    h = f * w / 2
                    if (k + q) % 2:
                        P = [(m_ - h, y, r0), (m_ + h, y, r0), (m_, y + rows * 0.86, r1)]
                    else:
                        P = [(m_, y, r0), (m_ + h, y + rows * 0.86, r1), (m_ - h, y + rows * 0.86, r1)]
                    add(ST, P, DARK, (0, 0, 1))
                    yy = y - 0.12 * rows if (k + q) % 2 else y + rows * 0.86
                    rr = R(yy) + 0.02                                                           # the sloping stone lip
                    add(ST, [(m_ - h * 1.2, yy + 0.14 * rows, rr), (m_ + h * 1.2, yy + 0.14 * rows, rr), (m_ + h * 0.9, yy, rr + 0.38), (m_ - h * 0.9, yy, rr + 0.38)], np.array(c) * 1.06, (0, 1, 1))
                    if dots is not None and h > 0.7:
                        s_ = 0.17 * h
                        for v in (-1, 1):
                            u, yv = m_ + v * h * 0.95, y + rows * (0.62 if (k + q) % 2 else 0.24)
                            add(MO, [(u - s_, yv, R(yv) + 0.1), (u, yv - s_, R(yv) + 0.1), (u + s_, yv, R(yv) + 0.1), (u, yv + s_, R(yv) + 0.1)], dots, (0, 0, 1))
                y += rows; k += 1
        if ribs:
            a = math.radians(360.0 * (i + 0.5) / n + turn)
            kk = 1 / math.cos(math.pi / n)
            with at(math.degrees(a), x, z):
                for (ra, ya), (rb, yb) in zip(prof, prof[1:]):
                    ra, rb = ra * kk, rb * kk
                    b0, b1 = ribs * max(0.5, ra / rs[0]), ribs * max(0.4, rb / rs[0])
                    for q in (-1, 1):
                        add(ST, [(q * b0 * 1.3, ya, ra - 0.3), (0, ya, ra + b0), (0, yb, rb + b1), (q * b1 * 1.3, yb, rb - 0.3)], rib_c or np.array(c) * 1.05, (q, 0.1, 1))


def jesus():
    x, z = JESUS
    # the drum over the crossing: tall windows between ribs, then the paraboloid of triangular windows
    n = 12
    R0, t = 10.4, math.tan(math.pi / 12)
    for i in range(n):
        with at(30.0 * i, x, z):
            with at(0, 0, R0):
                o = op(0.0, 2.0, 66.0, 81.0, 1.7)
                wall(ST, -R0 * t, R0 * t, 58.0, 85.0, NEW, 0.0, [o], n=2)
                recess(ST, o, 0.6, NEW, GLASS, n=2)
                for y in (71.0, 76.0):
                    rect(ST, -1.0, 1.0, y, y + 0.5, NEW, -0.35)
                cornice(ST, -R0 * t, R0 * t, 84.2, 0.8, 0.5, NEW)
        with at(30.0 * i + 15, x, z):
            r = R0 / math.cos(math.pi / 12)
            bx(ST, -0.5, 0.5, 58.0, 85.0, r - 0.4, r + 0.55, NEW, "xXZY")
            pinnacle(ST, 0, r + 0.1, 85.0, 0.42, 5.0, NEW, fin=False)
    lattice(x, z, 12, [(10.1, 85.0), (9.8, 100.0), (9.0, 114.0), (7.7, 127.0), (6.1, 138.0), (4.4, 147.0), (2.9, 153.5), (2.1, 156.0)], 3.35, NEW, ribs=0.55, w=0.6, dots=WHITE, y0=86.5, y1=152.5)
    # the cross: four arms that flare towards their ends, in white glazed ceramic
    yc = 164.2
    lat(MO, [(2.3, 155.6), (1.7, 158.0), (1.15, yc - 1.4)], WHITE, 4, x, z)

    def arm(k, L, a, b, e):
        """Local +w along the arm: square section a at the root, waist b, end e."""
        S = [(a, 0.9), (b, L * 0.42), (e, L)]
        for (h0, w0), (h1, w1) in zip(S, S[1:]):
            for j in range(4):
                c_, s_ = [(1, 1), (-1, 1), (-1, -1), (1, -1)], None
                p, q = c_[j], c_[(j + 1) % 4]
                k((p[0] * h0, p[1] * h0, w0), (q[0] * h0, q[1] * h0, w0), (q[0] * h1, q[1] * h1, w1), (p[0] * h1, p[1] * h1, w1), ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, 0))
        k((-e, -e, L), (e, -e, L), (e * 0.0, e * 0.0, L - 0.5), None, (0, 0, 1)); k((e, -e, L), (e, e, L), (0, 0, L - 0.5), None, (0, 0, 1))
        k((e, e, L), (-e, e, L), (0, 0, L - 0.5), None, (0, 0, 1)); k((-e, e, L), (-e, -e, L), (0, 0, L - 0.5), None, (0, 0, 1))

    def horiz(p0, p1, p2, p3, nn):
        P = [p for p in (p0, p1, p2, p3) if p is not None]
        add(MO, [(p[0], yc + p[1], p[2]) for p in P[:3]], WHITE, nn)
        if len(P) > 3:
            add(MO, [(p[0], yc + p[1], p[2]) for p in (P[0], P[2], P[3])], np.array(WHITE) * 0.95, nn)

    def vert(p0, p1, p2, p3, nn):
        P = [p for p in (p0, p1, p2, p3) if p is not None]
        nn = (nn[0], nn[2], nn[1])
        add(MO, [(p[0], yc + p[2], p[1]) for p in P[:3]], WHITE, nn)
        if len(P) > 3:
            add(MO, [(p[0], yc + p[2], p[1]) for p in (P[0], P[2], P[3])], np.array(WHITE) * 0.95, nn)
    for k in range(4):
        with at(90.0 * k, x, z):
            arm(horiz, 6.75, 1.0, 0.95, 1.9)
    with at(0, x, z):
        arm(vert, 8.3, 1.0, 1.0, 1.95)
        bx(MO, -1.15, 1.15, yc - 1.4, yc + 1.2, -1.15, 1.15, WHITE, "xXzZYy")


def mary():
    x, z = MARY
    lattice(x, z, 12, [(8.7, 47.0), (8.5, 70.0), (7.9, 84.0), (6.7, 97.0), (5.1, 109.0), (3.4, 118.0), (2.0, 123.0)], 3.3, np.array(NEW) * 0.96, ribs=0.5, dots=WHITE, y0=62.0, y1=119.0)
    lat(MO, [(2.1, 122.6), (1.1, 126.5), (0.62, 129.5), (0.5, 132.5)], WHITE, 8, x, z)
    for i in range(6):                                                           # the crown of small points under the stem
        a = math.pi * i / 3
        spike(x + 2.3 * math.sin(a), z + 2.3 * math.cos(a), 120.0, 0.35, 5.0, NEW, 4)
    g = (1 + 5 ** 0.5) / 2
    yc = 134.5
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            for d in ((0, s1, s2 * g), (s1, s2 * g, 0), (s2 * g, 0, s1)):
                d = np.array(d, float); d /= np.linalg.norm(d)
                e = np.cross(d, (0.3, 0.9, 0.2)); e /= np.linalg.norm(e); f = np.cross(d, e)
                T = np.array((x, yc, z)) + d * 3.5
                B_ = [np.array((x, yc, z)) + d * 0.95 + 0.75 * (e * math.cos(q) + f * math.sin(q)) for q in (0, 2.0944, 4.18879)]
                for i in range(3):
                    p, q = B_[i], B_[(i + 1) % 3]
                    add(MO, [p, q, T], np.array(STAR) * (0.85 + 0.15 * i), (p + q) / 2 - np.array((x, yc, z)) - d * 0.9)


def evangelists():
    for k, (x, z, _) in enumerate(EVANGELISTS):
        a0 = math.degrees(math.atan2(x, z))
        lattice(x, z, 8, [(4.5, 47.0), (4.5, 76.0), (4.2, 90.0), (3.5, 102.0), (2.5, 112.0), (1.55, 119.0)], 3.0, NEW, ribs=0.42, w=0.58, dots=WHITE, y0=64.0, y1=116.5)
        lat(MO, [(1.6, 118.8), (2.1, 120.6), (1.5, 122.4), (1.0, 123.4)], WHITE, 8, x, z)
        ball(x, 124.4, z, 1.35, GOLD, n=8)
        with at(a0, x, z):                                                         # the winged figure
            lat(MO, [(0.9, 125.2), (1.25, 127.2), (0.8, 129.6), (0.55, 130.2), (0.7, 131.0), (0.0, 131.9)], WHITE, 6)
            for q in (-1, 1):
                slab(MO, [(q * 0.5, 126.2), (q * 2.5, 128.0), (q * 3.1, 131.5), (q * 2.6, 135.0), (q * 1.5, 132.6), (q * 0.7, 130.0)], -0.75, -0.3, WHITE)


# ── The bell towers ──────────────────────────────────────────────────────────
def bell(x, z, H, r, c, sgn, k):
    """Masonry shaft, a zone of tall slots, and the spire: twelve ribs with sloping stone louvres winding up between
    them; on top the finial of Venetian glass (mitre, ring and staff of the bishop)."""
    hs, yb = H - 20.0, 44.0
    c = np.array(c)
    lat(ST, [(r * 1.08, FOOT), (r * 1.05, 28.0), (r * 1.12, 28.6), (r * 1.02, 29.6), (r, yb - 1.4), (r * 1.10, yb - 0.6), (r * 1.10, yb), (r * 0.9, yb)], c, 12, x, z)
    R = lambda y: r * (1 - 0.68 * ((y - yb) / (hs - yb)) ** 1.55) if y > yb else r             # noqa: E731
    Y = np.linspace(yb, hs, 9)
    lat(ST, [(R(y) - 0.42, y) for y in Y], DARK, 12, x, z)
    n = 12
    rows = [(yb, yb + 0.9), (yb + 6.8, yb + 8.0), (yb + 14.2, yb + 15.6)]
    y = yb + 17.2
    while y < hs - 1.2:
        rows.append((y, y + 1.05)); y += 2.05
    for i in range(n):
        a = 360.0 * i / n
        with at(a, x, z):                                                          # ribs
            for ya, yb_ in zip(Y, Y[1:]):
                ra, rb = R(ya) + 0.12, R(yb_) + 0.12
                ha, hb = 0.12 + ra * 0.085, 0.12 + rb * 0.085
                add(ST, [(-ha, ya, ra), (ha, ya, ra), (hb, yb_, rb), (-hb, yb_, rb)], c, (0, 0.1, 1))
                for q in (-1, 1):
                    add(ST, [(q * ha, ya, ra - 0.55), (q * ha, ya, ra), (q * hb, yb_, rb), (q * hb, yb_, rb - 0.55)], c * 0.9, (q, 0, 0))
        with at(a + 15.0, x, z):                                                   # louvres
            for j, (ya, yt) in enumerate(rows):
                d = 0.0 if j < 3 else ((i / n) * 2.05)
                if yt + d > hs:
                    continue
                r0, r1 = (R(ya + d) - 0.02) * 0.966, (R(yt + d) - 0.36) * 0.966
                h = r0 * 0.26
                add(ST, [(-h, ya + d, r0), (h, ya + d, r0), (h, yt + d, r1), (-h, yt + d, r1)], c * (1.02 if j % 2 else 0.97), (0, 0.6, 1))
    lat(ST, [(R(hs) + 0.25, hs - 0.2), (R(hs) + 0.35, hs + 0.5), (R(hs) * 0.95, hs + 1.0)], c * 1.05, 6, x, z)
    # windows and the seated apostle on the shaft
    with at(90.0 * sgn, x, z):
        w = r * 1.03
        for y0, w_, h_ in ((12.0, 0.8, 4.2), (20.0, 0.8, 4.2), (32.5, 0.9, 5.0)):
            flat(ST, shape(op(0.0, w_, y0, y0 + h_, 0.6), 0, 3), DARK, w + 0.05)
        for a in (-30, 30):
            with at(a):
                flat(ST, shape(op(0.0, 0.8, 34.5, 39.5, 0.6), 0, 3), DARK, w + 0.05)
        prism(ST, 0.9, 1.5, 28.4, 30.6, c, 6, 0, w + 0.4); lat(ST, [(1.0, 30.6), (0.75, 32.4), (0.35, 33.4), (0.45, 34.0), (0.0, 34.6)], c * 1.08, 6, 0, w + 0.5)
    # finial
    e = R(hs) * 0.95
    T = [(hs + 1.0, e, WHITE), (hs + 4.0, e * 0.86, RED), (hs + 5.6, e * 0.80, WHITE), (hs + 7.4, e * 0.74, ORANGE), (hs + 9.0, e * 0.70, GOLD), (hs + 10.8, e * 0.92, RED), (hs + 12.6, e * 0.62, GOLD), (hs + 14.6, e * 0.5, GOLD)]
    for (y0, r0, cc), (y1, r1, _) in zip(T, T[1:]):
        prism(MO, r0, r1, y0, y1, cc, 6, x, z, caps="")
    for q in range(3):
        ball(x + e * math.sin(q * 2.094), hs + 9.6, z + e * math.cos(q * 2.094), 0.55, WHITE, n=4)
    with at(90.0, x, z):                                                           # the mitre: a disc with white balls round it
        yc, R1 = H - 2.6, 1.75
        slab(MO, [(R1 * math.sin(t), yc + R1 * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 11)[:-1]], -0.4, 0.4, ORANGE if k % 2 else RED)
        for w_ in (-0.45, 0.45):
            m_ = [(R1 * 0.55 * math.sin(t), yc + R1 * 0.55 * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]]
            add(MO, [(p[0], p[1], w_) for p in m_], GOLD, (0, 0, w_))
        for t in np.linspace(-2.4, 2.4, 9):
            ball((R1 + 0.35) * math.sin(t), yc + (R1 + 0.35) * math.cos(t), 0, 0.42, WHITE, n=4)
        lat(MO, [(0.9, H - 5.8), (0.7, H - 4.9), (0.8, H - 4.0)], GOLD, 6)


# ── Nave and transept ────────────────────────────────────────────────────────
def arm(w0, w1, half, nb, c, end=True, low=POD):
    """A nave with its aisles running along +w: storeys of windows, gables with circles over every bay, the aisle roofs, the
    clerestory with its steep gables, and the roof."""
    CL, YA, YC, YT, RIDGE = 9.4, 31.0, 45.0, 60.5, 64.5
    g = (w1 - w0) / nb
    for s in (-1, 1):
        for i in range(nb):
            a, b = w0 + i * g, w0 + (i + 1) * g
            sq = (lambda u: ((u, b), (u, a))) if s > 0 else (lambda u: ((u, a), (u, b)))
            with side(*sq(s * half)):
                lo = [op(q * 1.55, 1.7, 7.5, 13.5, 1.3) for q in (-1, 1)]
                hi = [op(round(q * 1.55, 4), 1.35, 21.0, 27.6 + (0.9 if q == 0 else 0), 1.0) for q in (-1, 0, 1)]
                top = lambda u: YA + 7.0 * max(0.0, 1 - abs(u) / (g / 2 - 0.3))                    # noqa: E731
                wall(ST, -g / 2, g / 2, low, 20.0, c, 0.0, lo, n=2)
                wall(ST, -g / 2, g / 2, 20.0, YA, c, 0.0, hi, n=2)
                for o in lo + hi:
                    recess(ST, o, 0.55, c, GLASS, n=2)
                disc(ST, 0, 16.6, 1.75, GLASS, 0.05, 12); ring(ST, 0, 16.6, 1.65, 2.1, np.array(c) * 1.06, 0.12, 12); ring(ST, 0, 16.6, 0.45, 0.75, c, 0.10, 8)
                cornice(ST, -g / 2, g / 2, 19.4, 0.6, 0.45, np.array(c) * 1.05)
                slab(ST, [(-g / 2 + 0.3, YA), (g / 2 - 0.3, YA), (0, YA + 7.0)], -0.7, 0.0, c)
                for u, y, r in ((0, YA + 3.9, 0.7), (-1.15, YA + 1.5, 0.75), (1.15, YA + 1.5, 0.75)):
                    disc(ST, u, y, r, DARK, 0.05, 8); disc(ST, u, y, r, DARK, -0.75, 8)
                for q in (-1, 1):                                                  # raking mouldings
                    strip(ST, [(q * g / 2, YA), (0, YA + 7.6)], [(q * (g / 2 - 0.6), YA), (0, YA + 6.7)], np.array(c) * 1.08, 0.14)
                fruit(0, YA + 7.0, -0.35, 0.95, i * 2 + (s > 0))
            with side(*sq(s * CL)):
                o = [op(round(q * 2.0, 4), 1.5, 37.0, 43.4, 1.1) for q in (-1, 0, 1)]
                wall(ST, -g / 2, g / 2, YA + 1.5, YC, c, 0.0, o, n=2)
                for o_ in o:
                    recess(ST, o_, 0.5, c, GLASS, n=2)
                flat(ST, [(-g / 2, YC), (g / 2, YC), (0, YT)], np.array(c) * 1.02, 0.0)
                for u, y, r in ((0, YC + 9.0, 0.55), (0, YC + 5.6, 1.0), (-1.35, YC + 2.0, 0.95), (1.35, YC + 2.0, 0.95)):
                    disc(ST, u, y, r, GLASS, 0.05, 8); ring(ST, u, y, r, r + 0.22, np.array(c) * 1.08, 0.1, 8)
                for q in (-1, 1):
                    slab(ST, [(q * g / 2, YC - 0.4), (q * (g / 2 - 0.75), YC - 0.4), (0, YT - 1.2), (0, YT + 0.6)], -0.3, 0.55, np.array(c) * 1.06, skip=(1,))
                spike(0, 0.1, YT - 0.4, 0.5, 4.6, c, 5, WHITE)
            # roofs
            add(ST, [(s * half, YA - 0.1, a), (s * half, YA - 0.1, b), (s * CL, YA + 3.4, b), (s * CL, YA + 3.4, a)], ROOF, (0, 1, 0))
            m_ = (a + b) / 2
            x_ = s * CL * (1 - (YT - YC) / (RIDGE - YC))
            add(ST, [(s * CL, YC, a), (s * CL, YT, m_), (x_, YT, m_)], ROOF, (0, 1, -1)); add(ST, [(s * CL, YC, b), (s * CL, YT, m_), (x_, YT, m_)], ROOF, (0, 1, 1))
            add(ST, [(s * CL, YC, a), (x_, YT, m_), (0, RIDGE, a)], ROOF, (s, 1, 0)); add(ST, [(s * CL, YC, b), (x_, YT, m_), (0, RIDGE, b)], ROOF, (s, 1, 0))
            add(ST, [(x_, YT, m_), (0, RIDGE, a), (0, RIDGE, b)], ROOF, (s, 1, 0))
        for i in range(nb + 1):
            w = w0 + i * g
            with at(90 * s, s * half, w):
                buttress(ST, 0, 0.62, [(1.7, FOOT, 20.0), (1.0, 20.0, YA + 1.5)], c)
                spike(0, 0.5, YA + 1.2, 0.62, 6.4, c, 5, FRUIT[(i + (s > 0)) % 6])
            with at(90 * s, s * CL, w):
                bx(ST, -0.5, 0.5, YA + 2, YC + 0.6, 0, 0.9, c, "xXZY"); spike(0, 0.45, YC + 0.6, 0.45, 4.6, c, 5, WHITE)
    if end:
        flat_end = [(-half, low), (half, low), (half, YA), (CL, YA + 3.4), (CL, YC), (0, RIDGE), (-CL, YC), (-CL, YA + 3.4), (-half, YA)]
        flat(ST, flat_end, c, w1)
    for i in range(nb):                                                            # lanterns on the ridge
        lat(ST, [(1.5, RIDGE - 2.2), (1.3, RIDGE + 1.5), (0.0, RIDGE + 6.0)], np.array(c) * 1.04, 6, 0, w0 + (i + 0.5) * g)


def nave():
    arm(15.0, 52.4, 22.6, 5, NEW)
    with at(0, 0, 52.4):                                                           # the end wall towards the Glory front, still in works
        for u in (-16.0, 16.0):
            o = op(u, 4.2, 14.0, 27.0, 3.4)
            flat(ST, shape(o, 0, 4), GLASS, 0.06); band(ST, o, 0.5, np.array(NEW) * 1.06, 0.12)
        o = op(0.0, 8.0, 34.0, 52.0, 7.0)
        flat(ST, shape(o, 0, 5), GLASS, 0.06); tracery(ST, o, NEW, 0.12, 4, 0.3); band(ST, o, 0.6, np.array(NEW) * 1.06, 0.14)
        wall(ST, -22.6, 22.6, FOOT, 21.0, CONC, 2.3, [op(u, 3.4, POD, 14.0, 2.2) for u in (-19.0, -12.6, -6.2, 0.0, 6.2, 12.6, 19.0)], n=2)
        for u in (-19.0, -12.6, -6.2, 0.0, 6.2, 12.6, 19.0):
            recess(ST, op(u, 3.4, POD, 14.0, 2.2), 1.2, CONC, DARK, 2.3, n=2)
        bx(ST, -22.6, 22.6, FOOT, 21.0, 0.0, 2.3, CONC, "xXY")
        for u in (-21.4, -9.4, 9.4, 21.4):                                         # the starts of the four towers of the Glory front
            prism(ST, 2.3, 2.2, FOOT, 27.0, CONC, 10, u, 1.4)


def transept():
    with at(-90, 0, 0):
        arm(15.0, 32.8, 15.6, 2, PASS_)
    with at(90, 0, 0):
        arm(15.0, 30.6, 15.6, 2, np.array(NEW) * 0.94)


def crossing():
    c = np.array(NEW) * 0.97
    for P, y0, y1 in ((CROSS60, POD, 55.0), (CROSS80, 55.0, 62.0)):
        for a, b, L in sides(P):
            with side(a, b):
                rect(ST, -L / 2, L / 2, y0, y1, c)
                if y0 > 50 and L > 3:
                    flat(ST, shape(op(0.0, min(2.0, 0.42 * L), y0 + 1.2, y1 - 0.6, 1.0), 0, 2), GLASS, 0.05)
                    slab(ST, [(-L / 2 + 0.2, y1), (L / 2 - 0.2, y1), (0, y1 + 0.95 * L)], -0.4, 0.0, c)
                    disc(ST, 0, y1 + 0.28 * L, 0.14 * L, GLASS, 0.05, 8)
        deck(ST, P, y1, ROOF)


# ── Apse ─────────────────────────────────────────────────────────────────────
def apse():
    cx, cz = 0.4, -22.0
    c = np.array(APSE)
    n, R0, R1 = 7, 21.5, 14.6
    ang = [math.pi * k / n for k in range(n + 1)]
    P0 = [(cx - R0 * math.cos(a), cz - R0 * math.sin(a)) for a in ang]
    P1 = [(cx - R1 * math.cos(a), cz - R1 * math.sin(a)) for a in ang]
    P0, P1 = [(P0[0][0], -15.0)] + P0 + [(P0[-1][0], -15.0)], [(P1[0][0], -15.0)] + P1 + [(P1[-1][0], -15.0)]
    for i in range(len(P0) - 1):
        for P, y0, y1, main_ in ((P0, FOOT, 25.0, True), (P1, 25.0, 41.0, False)):
            a, b = P[i + 1], P[i]
            L = math.dist(a, b)
            with side(a, b):
                if L < 7.5 and main_ or L < 5.5:
                    rect(ST, -L / 2, L / 2, y0, y1, c); continue
                q = 1.75 if main_ else 1.3
                al = [op(round(v * q, 4), 1.7 if main_ else 1.5, 9.0 if main_ else 29.5, 18.5 if main_ else 37.5, 1.5) for v in (-1, 1)]
                wall(ST, -L / 2, L / 2, y0, y1, c, 0.0, al, n=3)
                for o in al:
                    recess(ST, o, 0.6, c, GLASS, n=3); bar(ST, (o[0], o[2]), (o[0], o[3] - 0.8), 0.16, c, -0.45)
                    band(ST, o, 0.25, c * 1.12, 0.06, n=3)
                h = 9.0 if main_ else 8.5
                slab(ST, [(-L * 0.36, y1 - 3), (L * 0.36, y1 - 3), (0, y1 + h)], -0.5, 0.25, c * 1.04)
                disc(ST, 0, y1 - 0.2, 0.95, GLASS, 0.3, 10); ring(ST, 0, y1 - 0.2, 0.9, 1.25, c * 1.12, 0.36, 10)
                spike(0, -0.1, y1 + h - 0.6, 0.35, 4.0, c * 1.05, 4)
                cornice(ST, -L / 2, L / 2, y1 - 0.6, 0.6, 0.4, c * 1.06)
        up(ST, [(P0[i][0], 25.0, P0[i][1]), (P0[i + 1][0], 25.0, P0[i + 1][1]), (P1[i + 1][0], 29.0, P1[i + 1][1]), (P1[i][0], 29.0, P1[i][1])], ROOF)
        up(ST, [(P1[i][0], 41.0, P1[i][1]), (P1[i + 1][0], 41.0, P1[i + 1][1]), (cx + (P1[i + 1][0] - cx) * 0.6, 52.0, cz + (P1[i + 1][1] - cz) * 0.6), (cx + (P1[i][0] - cx) * 0.6, 52.0, cz + (P1[i][1] - cz) * 0.6)], ROOF)
    for k in range(n + 1):                                                        # the buttress turrets with their tall spires
        a = ang[k]
        x, z = cx - (R0 + 0.5) * math.cos(a), cz - (R0 + 0.5) * math.sin(a)
        for r0, r1, y0, y1 in ((1.55, 1.5, FOOT, 25.5), (1.35, 1.25, 25.5, 37.0)):
            prism(ST, r0, r1, y0, y1, c, 8, x, z)
        for y in (13.0, 25.5, 36.4):
            prism(ST, 1.75, 1.75, y, y + 0.5, c * 1.08, 8, x, z)
        for i in range(4):
            with at(math.degrees(math.atan2(-math.cos(a), -math.sin(a))) + 90 * i + 45, x, z):
                rect(ST, -0.3, 0.3, 28.0, 35.0, DARK, 1.36)
        lat(ST, [(1.35, 37.0), (0.95, 41.0), (1.15, 41.4), (0.75, 45.0), (0.9, 45.4), (0.22, 53.0), (0.5, 53.6), (0.45, 55.0), (0.0, 56.0)], c * 1.03, 8, x, z)
        x, z = cx - (R1 + 0.3) * math.cos(a), cz - (R1 + 0.3) * math.sin(a)
        prism(ST, 0.8, 0.8, 25.0, 43.0, c, 6, x, z); spike(x, z, 43.0, 0.75, 9.0, c * 1.03, 6)


# ── Cloister and sacristy ────────────────────────────────────────────────────
def cloister(a, b, n, depth, c=NEW, y=12.0, h=5.6):
    """A run of the cloister from a to b (seen from outside, left to right): each bay a gable pierced by a triangle of round
    holes over three square windows, with its own roof across."""
    L = math.dist(a, b)
    g = L / n
    with side(a, b):
        for i in range(n):
            u = -L / 2 + (i + 0.5) * g
            for back in (False, True):
                with at(180 if back else 0, u, -depth if back else 0):
                    al = [op(round(q * g * 0.27, 4), g * 0.2, 5.6, 9.0, 0.0) for q in (-1, 0, 1)]
                    wall(ST, -g / 2, g / 2, FOOT, y - 1.5, c, 0.0, al, n=1)
                    for o in al:
                        recess(ST, o, 0.4, c, GLASS, n=1)
                    flat(ST, [(-g / 2, y - 1.5), (g / 2, y - 1.5), (g / 2, y), (0, y + h), (-g / 2, y)], c, 0.0)
                    r = 0.115 * g
                    for j, m_ in enumerate((3, 2, 1)):
                        for k in range(m_):
                            disc(ST, (k - (m_ - 1) / 2) * 2.5 * r, y - 0.2 + j * 2.15 * r, r, DARK, 0.05, 6)
                    for q in (-1, 1):
                        strip(ST, [(q * g / 2, y + 0.25), (0, y + h + 0.3)], [(q * g / 2, y - 0.7), (0, y + h - 0.65)], BONE, 0.16)
            for q in (-1, 1):
                add(ST, [(u + q * g / 2, y, 0), (u, y + h, 0), (u, y + h, -depth), (u + q * g / 2, y, -depth)], ROOF, (q, 1, 0))
            spike(u, -0.3, y + h - 0.2, 0.3, 2.4, BONE, 4)
        for i in range(n + 1):
            u = -L / 2 + i * g
            bx(ST, u - 0.4, u + 0.4, FOOT, y, 0, 0.55, c, "xXZY"); spike(u, 0.2, y, 0.42, 4.6, c, 5)
        for q in (-1, 1):
            add(ST, [(q * L / 2, FOOT, 0), (q * L / 2, y, 0), (q * L / 2, y, -depth), (q * L / 2, FOOT, -depth)], c, (q, 0, 0))


def sacristy():
    x, z = -30.2, -43.4
    n = 10
    R, t = 9.9, math.tan(math.pi / 10)
    for i in range(n):
        with at(36.0 * i, x, z):
            with at(0, 0, R):
                h = R * t
                al = [op(round(q * h * 0.55, 4), h * 0.4, 5.6, 9.0, 0.0) for q in (-1, 0, 1)]
                wall(ST, -h, h, FOOT, 11.0, NEW, 0.0, al, n=1)
                for o in al:
                    recess(ST, o, 0.4, NEW, GLASS, n=1)
                flat(ST, [(-h, 11.0), (h, 11.0), (h, 12.5), (0, 18.6), (-h, 12.5)], NEW, 0.0)
                for j, m_ in enumerate((3, 2, 1)):
                    for k in range(m_):
                        disc(ST, (k - (m_ - 1) / 2) * 1.75, 12.2 + j * 1.5, 0.72, DARK, 0.05, 6)
                for q in (-1, 1):
                    strip(ST, [(q * h, 12.8), (0, 18.9)], [(q * h, 11.8), (0, 17.9)], BONE, 0.16)
                    add(ST, [(q * h, 12.5, 0), (0, 18.6, 0), (0, 18.6, -3.0)], ROOF, (q, 1, 0))
            r = 8.6
            disc(ST, 0, 20.6, 1.75, GLASS, r + 0.12, 12)
            with at(0, 0, 0):
                ring(ST, 0, 20.6, 1.7, 2.15, BONE, r + 0.2, 12)
        with at(36.0 * i + 18, x, z):
            r = R / math.cos(math.pi / n)
            spike(0, r, 12.0, 0.6, 7.0, NEW, 6)
    prof = [(8.6, 12.0), (8.6, 22.0), (8.1, 25.0), (7.0, 29.0), (5.4, 33.0), (3.5, 36.6), (2.0, 38.6)]
    lattice(x, z, 10, prof, 2.55, np.array(NEW) * 1.03, cols=2, w=0.72, ribs=0.75, y0=23.0, y1=37.0, rib_c=(0.52, 0.42, 0.39))
    lat(MO, [(2.0, 38.4), (1.1, 40.0), (1.3, 41.2), (0.0, 41.6)], WHITE, 6, x, z)
    for i in range(4):
        a = math.pi * i / 2 + 0.4
        with at(math.degrees(a), x, z):
            add(MO, [(-0.6, 40.6, 0.6), (0.6, 40.6, 0.6), (0, 43.4, 1.9)], WHITE, (0, 0.2, 1)); add(MO, [(-0.6, 40.6, 0.6), (0.6, 40.6, 0.6), (0, 43.4, 1.9)], WHITE, (0, -0.2, -1))
    prism(MO, 0.1, 0.06, 41.0, 46.0, (0.3, 0.3, 0.3), 4, x, z)


def cloisters():
    cloister((-40.6, 21.0), (-40.8, 45.2), 5, 7.6)                               # Passion side, to the Glory corner
    cloister((-40.3, -33.4), (-40.3, -17.4), 3, 7.4)
    cloister((39.8, 45.0), (39.8, 21.6), 5, 7.4)                                 # Nativity side: the Rosary portal's cloister
    cloister((39.6, -20.4), (39.6, -35.0), 3, 6.6)
    deck(ST, [(-33.0, 21.0), (-33.0, 45.2), (-24.4, 45.2), (-24.4, 21.0)], POD, ROOF); deck(ST, [(24.4, 21.6), (24.4, 45.0), (32.4, 45.0), (32.4, 21.6)], POD, ROOF)


# ── The Nativity front ───────────────────────────────────────────────────────
def nativity():
    """One sculpted sheet of stone: three steep portals that melt upwards between the towers."""
    xb, xf = 31.0, 38.2
    Z = np.linspace(-20.4, 21.4, 60)
    Y = np.concatenate([np.linspace(FOOT, 6.0, 3), np.linspace(7.0, 60.0, 62)])
    por = [(1.2, 6.4, 57.0, 39.9, 3.5, 19.0), (-10.6, 5.2, 41.0, 39.2, 2.1, 14.0), (13.0, 5.2, 41.0, 39.2, 2.1, 14.0)]    # axis, half width, top, front, opening
    ZZ, YY = np.meshgrid(Z, Y)
    P = np.stack([np.full(ZZ.size, 0.0), YY.ravel(), ZZ.ravel()], 1)
    n1 = fbm(P + 11, 0.34, 5, 3).reshape(ZZ.shape); n2 = fbm(P * (1, 0.28, 1) + 40, 0.75, 9, 2).reshape(ZZ.shape)
    X = np.full(ZZ.shape, xb)
    wall_top = 30.0 + 3.0 * n2
    X = np.where(YY < wall_top, xf - 2.0, X)
    D_ = np.zeros(ZZ.shape)
    for zc, hw, top, front, ow, oy in por:
        u = np.abs(ZZ - zc) / hw
        crown = 24.0 + (top - 24.0) * np.clip(1 - u, 0, 1) ** 1.05
        inside = np.clip((crown - YY) / 2.5, 0, 1) * np.clip((1 - u) * 3, 0, 1)
        lean = front - 0.075 * np.clip(YY - 12, 0, None)
        X = np.maximum(X, xb + (lean - xb) * inside)
        # the archivolts: stepped rings round the door, and the door itself
        uo = np.abs(ZZ - zc) / ow
        ya = 4.5 + oy * np.clip(1 - np.clip(uo, 0, 1) ** 2.0, 0, 1) ** 0.75
        deep = np.clip((ya - YY) / 1.6, 0, 1) * (uo < 1.0) * (YY > POD - 0.2)
        D_ = np.maximum(D_, deep)
    body = np.clip((X - xb) / 4.0, 0, 1)
    X = X + (3.4 * (n1 - 0.5) + 2.6 * (n2 - 0.5)) * body * (YY > POD) - 3.6 * D_
    ledge = np.exp(-((YY - 20.5) / 0.7) ** 2) * (D_ < 0.1)
    X = X + 0.7 * ledge * body
    h, w = ZZ.shape
    V = np.stack([X.ravel(), YY.ravel(), ZZ.ravel()], 1)
    sh = 0.60 + 0.42 * n1 + 0.38 * n2
    C = np.array(OLD)[None, None, :] * sh[..., None]
    C = np.where((D_ > 0.75)[..., None], np.array(DARK) * 1.4, C)
    F, flatx = [], X <= xb + 0.05
    for j in range(h - 1):
        for i in range(w - 1):
            a = j * w + i
            if flatx[j, i] and flatx[j + 1, i] and flatx[j, i + 1] and flatx[j + 1, i + 1]:
                continue                                                          # nothing but the plane behind: leave it out
            F += [(a, a + w, a + 1), (a + 1, a + w, a + w + 1)]
    mesh(ST, Mesh(V, np.array(F), C.reshape(-1, 3)))
    for q, z in ((-1, Z[0]), (1, Z[-1])):
        add(ST, [(xb - 1, FOOT, z), (xf - 0.8, FOOT, z), (xf - 1.6, 30.0, z), (xb - 1, 33.0, z)], np.array(OLD) * 0.95, (0, 0, q))
    # stalagmites on the portals
    rg = np.random.default_rng(3)
    for zc, hw, top, front, *_ in por:
        for f in (-0.9, -0.62, -0.34, 0.34, 0.62, 0.9):
            y = 24 + (top - 24) * (1 - abs(f))
            spike(front - 2.0 - 0.06 * (y - 24), zc + f * hw, y - 3.0, 0.62, 7.5 + 2.5 * rg.random(), np.array(OLD) * 1.08, 5)
        spike(front - 0.075 * (top - 12) - 1.0, zc, top - 4, 0.8, 9.0 if hw < 6 else 5.0, np.array(OLD) * 1.1, 6, GOLD if hw < 6 else None)
    # the star of Bethlehem, the pelican's plinth and the cypress with its doves
    x, z = 35.2, 1.2
    lat("jardin", [(0.5, 56.0), (1.7, 57.4), (2.15, 60.0), (1.9, 63.5), (1.25, 67.0), (0.5, 69.5), (0.0, 70.4)], GREEN, 9, x, z)
    for j in range(14):
        a, y = j * 2.4, 57.6 + (j % 7) * 1.6
        r = float(np.interp(y, [57, 60, 64, 68, 70], [1.7, 2.2, 1.9, 1.1, 0.5]))
        ball(x + r * math.sin(a), y, z + r * math.cos(a), 0.34, WHITE, n=4)
    bx(MO, x - 0.18, x + 0.18, 70.0, 73.4, z - 0.18, z + 0.18, RED, "xXzZY"); bx(MO, x - 0.18, x + 0.18, 71.8, 72.2, z - 1.1, z + 1.1, RED, "xXzZYy")
    for y in (50.0, 62.0):                                                          # bridges between the middle towers
        bx(ST, 32.6, 35.4, y, y + 1.3, -4.0, 6.4, np.array(OLD) * 1.05, "xXYy")
    for x_, z_ in COLUMN_FEET[6:]:
        prism(ST, 0.42, 0.36, 0.4, 11.0, np.array(OLD) * 1.1, 6, x_, z_); prism(ST, 1.1, 0.7, FOOT, 0.5, OLD, 6, x_, z_)
    # the terrace in front of it
    P = [(38.0, -21.0), (43.5, -21.0), (43.5, -7.0), (48.0, -5.5), (48.0, 8.0), (43.5, 9.5), (43.5, 22.0), (38.0, 22.0)]
    deck(ST, P, 1.0, np.array(ROOF) * 1.05)
    for a, b, L in sides(P):
        with side(a, b):
            rect(ST, -L / 2, L / 2, FOOT, 1.0, OLD)


# ── The Passion front ────────────────────────────────────────────────────────
def passion():
    c, B_ = np.array(PASS_), np.array(BONE)
    with at(-90, 0, 0):                                                            # u = z, w = −x
        al = [op(-10.4, 5.4, POD, 21.0, 4.6), op(0.0, 7.6, POD, 25.5, 6.0), op(10.4, 5.4, POD, 21.0, 4.6)]
        top = lambda u: 29.5 - 0.30 * abs(u)                                        # noqa: E731
        with at(0, 0, 40.2):
            wall(ST, -19.4, 19.4, FOOT, 0, c, 0.0, al, n=4, top=top)
            for o in al:
                recess(ST, o, 2.8, c, c * 0.72, k=0.82, n=4)
                q = o[1] * 0.42
                rect(ST, o[0] - q / 2, o[0] + q / 2, POD, 10.5, DARK, -2.7)
                for y, w_, d in ((13.2, 0.62, 0.9), (17.0, 0.42, 0.7)):              # the groups of figures on their ledges
                    if y + 3 < o[3]:
                        bx(ST, o[0] - o[1] * w_ / 2, o[0] + o[1] * w_ / 2, y - 0.5, y, -2.8, -2.8 + d, c, "xXZYy")
                        for m_ in range(3):
                            lat(ST, [(0.42, y), (0.36, y + 1.1), (0.16, y + 1.45), (0.22, y + 1.75), (0.0, y + 2.0)], c * 1.1, 5, o[0] + (m_ - 1) * o[1] * w_ * 0.3, -2.3)
            for u in (-5.6, 5.6):                                                  # sculpture between the doors
                bx(ST, u - 1.1, u + 1.1, POD, 7.4, 0, 1.2, c, "xXZY"); lat(ST, [(0.8, 7.4), (0.6, 9.6), (0.25, 10.3), (0.35, 10.9), (0.0, 11.4)], c * 1.1, 6, u, 0.6)
        add(ST, [(-19.4, top(19.4), 40.2), (0, top(0), 40.2), (0, top(0), 32.6), (-19.4, top(19.4), 32.6)], ROOF, (0, 1, 0))
        add(ST, [(19.4, top(19.4), 40.2), (0, top(0), 40.2), (0, top(0), 32.6), (19.4, top(19.4), 32.6)], ROOF, (0, 1, 0))
        for q in (-1, 1):
            add(ST, [(q * 19.4, FOOT, 40.2), (q * 19.4, top(19.4), 40.2), (q * 19.4, top(19.4), 32.6), (q * 19.4, FOOT, 32.6)], c, (q, 0, 0))
        # the porch: lower slab folded upwards, the colonnade of bones, the crested roof
        lo = lambda u: 29.0 - 11.5 * (abs(u) / 23.0) ** 0.9                          # noqa: E731
        hi = lambda u: 38.5 - 14.0 * abs(u) / 24.0                                 # noqa: E731
        U = np.linspace(-23.0, 23.0, 13)
        for a, b in zip(U, U[1:]):
            for y0, y1, nn, w0, w1 in ((0.0, 0.0, 1, 40.0, 48.2), (-1.0, -1.6, -1, 40.0, 48.2)):
                add(ST, [(a, lo(a) + y0, w1), (b, lo(b) + y0, w1), (b, lo(b) + y1, w0), (a, lo(a) + y1, w0)], B_ if nn > 0 else c * 0.95, (0, nn, 0))
            add(ST, [(a, lo(a) - 1.0, 48.2), (b, lo(b) - 1.0, 48.2), (b, lo(b), 48.2), (a, lo(a), 48.2)], B_, (0, 0, 1))
        for q in (-1, 1):
            add(ST, [(q * 23, lo(23) - 1.0, 48.2), (q * 23, lo(23), 48.2), (q * 23, lo(23), 40.0), (q * 23, lo(23) - 1.6, 40.0)], B_, (q, 0, 0))
        m_ = 24
        for i in range(m_):                                                         # the crests, one small ridge after another
            a, b = -24.0 + 48.0 * i / m_, -24.0 + 48.0 * (i + 1) / m_
            u, e = (a + b) / 2, 1.5
            for p, r_ in ((a, -1), (b, 1)):
                add(ST, [(p, hi(p), 48.8), (u, hi(u) + e, 48.8), (u, hi(u) + e, 43.0), (p, hi(p), 43.0)], B_ * 1.03, (r_, 1, 0))
                add(ST, [(p, hi(p) - 0.9, 48.4), (u, hi(u) - 0.9, 48.4), (u, hi(u) - 0.9, 43.0), (p, hi(p) - 0.9, 43.0)], B_ * 0.8, (0, -1, 0))
            add(ST, [(a, hi(a) - 0.9, 48.6), (b, hi(b) - 0.9, 48.6), (b, hi(b), 48.8), (u, hi(u) + e, 48.8), (a, hi(a), 48.8)], B_ * 1.03, (0, 0, 1))
            add(ST, [(a, hi(a) - 0.9, 43.0), (b, hi(b) - 0.9, 43.0), (b, hi(b), 43.0), (u, hi(u) + e, 43.0), (a, hi(a), 43.0)], B_ * 0.9, (0, 0, -1))
        for i in range(18):
            u = -21.6 + 43.2 * i / 17
            y0, y1 = lo(u) - 0.1, hi(u) - 0.8
            h = y1 - y0
            for w in (47.3, 44.2):
                lat(ST, [(0.75, y0), (0.36, y0 + 0.22 * h), (0.32, y0 + 0.6 * h), (0.55, y0 + 0.82 * h), (1.0, y1)], B_, 6, u, w)
        bx(MO, -0.28, 0.28, 39.5, 47.0, 46.2, 46.8, WHITE, "xXzZY"); bx(MO, -1.8, 1.8, 44.0, 44.6, 46.2, 46.8, WHITE, "xXzZYy")
        for u in (-1.6, 1.6):
            lat(ST, [(0.6, 39.0), (0.5, 41.0), (0.2, 41.6), (0.3, 42.0), (0, 42.4)], B_, 5, u, 46.4)
        # wall between the middle towers, with its window, and the bridge of the Ascension
        o = op(0.0, 4.0, 37.0, 50.0, 3.4)
        with at(0, 0, 33.4):
            wall(ST, -8, 8, 28.0, 55.0, c, 0.0, [o], n=3); recess(ST, o, 0.6, c, GLASS, n=3); band(ST, o, 0.4, B_, 0.08, n=3)
        bx(ST, -7.0, 6.0, 60.0, 61.6, 34.6, 37.6, B_, "zZYy"); lat("gilt", [(0.55, 61.6), (0.7, 63.4), (0.3, 64.4), (0.45, 65.0), (0, 65.6)], (0.62, 0.50, 0.24), 6, 0, 36.2)
    for (x, z), zt, r in zip(COLUMN_FEET[:6], (-5.0, -9.6, -14.6, 9.6, 5.0, 14.6), (1.5, 1.4, 1.4, 1.4, 1.5, 1.4)):
        yt = lo(zt) - 1.2
        P, q = np.array((x, FOOT, z)), np.array((-45.6, yt, zt))
        limb(ST, [(*(P + (q - P) * f), r * g) for f, g in ((0.0, 1.35), (0.14, 1.1), (0.5, 0.72), (0.85, 0.85), (1.0, 1.5))], B_ * 0.97, 8)


def podium():
    for a, b, L in sides(OUTLINE):
        with side(a, b):
            rect(ST, -L / 2, L / 2, FOOT, POD, np.array(NEW) * 0.92)
    deck(ST, OUTLINE, POD, ROOF)


def main():
    podium(); nave(); transept(); crossing(); apse(); cloisters(); sacristy(); nativity(); passion(); jesus(); mary(); evangelists()
    for i, (x, z, H, r, _) in enumerate(PASSION_TOWERS):
        bell(x, z, H, r, PASS_, -1, i)
    for i, (x, z, H, r, _) in enumerate(NATIVITY_TOWERS):
        bell(x, z, H, r, np.array(OLD) * 1.12, 1, i)
    save("Q48435", freq=0.08)


if __name__ == "__main__":
    main()
