"""
Panthéon, Paris (Q188856) — the building and the place du Panthéon around it, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Jacques-Germain Soufflot (designed 1755–1757, works from 1758, died 1780), finished by Jean-Baptiste
Rondelet (died 1829) and Maximilien Brébion (died 1797) in 1790; the 39 windows walled up in 1791 when the church
became the Panthéon; pediment relief by Pierre-Jean David d'Angers (1831–1837, died 1856). Public domain.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 16407465 (outline 112.4 × 84.9 m, long axis 108.3°, so the portico faces 288.3°, down
  the rue Soufflot) and its building:parts: the arms of the Greek cross with their hipped slate roofs (ways
  1200917611/1200917612, walls to 26.4 m, ridge 32.4 m), the square base of the drum (1458108718, to 35 m), the
  podium of the colonnade (1200917616, 35–37 m), the 32 columns of the colonnade mapped one by one (1458108719…51,
  r 16.05 m round the centre, 37–48 m), the attic of the drum (1458108720), the dome (1200917615, Ø ~25 m,
  to 74.5 m) and the lantern (1200917614), the portico columns (1458328815…30), the portico floor (1458800705,
  1.8 m), the pediment (1458108752, to 31 m), the transept gables (1459051946/47, to 29.9 m), the rear gable
  (1459134828, 28.4 m), the two little towers of the chevet (1459051948/49, 27.1 m), the low rear annex
  (1202493344, 10.7 m) and the terraces at 19.5 m (1459623251…60). Drawn symmetric about the axis (OSM is within
  ±0.5 m of symmetric); the small steps of the outline under 1 m are left out.
- The place: OpenStreetMap ways 36729757 (Place du Panthéon, the wedge that opens on the rue Soufflot),
  36729758/36729759/36729760/75072630/75072635 (the paved place round the building) and 75072636 (the iron railing
  round the parvis); the statues of Corneille and Rousseau (nodes 4547863835 and 5362078866).
- Heights (y = 0 = the place at the foot of the portico steps): portico floor 1.8 m (OSM), Corinthian columns
  1.8–20.4 m, entablature to 23.6 m, pediment apex 31.0 m (OSM 31; 29.8 m measured on «Paris 75005 Place du Panthéon
  20161111 Panthéon facade west.jpg» from the 41.4 m between the outer columns, with perspective). Body: the entablature
  of the portico runs round the whole building at the same height (photographs), so the walls have the garlands at the
  level of the capitals (17.9–20.4 m), the cornice at 23.6 m and the balustrade to 26.0 m; the terraces of OSM (19.5 m)
  are the sunk ones behind it. Drum and dome measured
  on «Le tambour et le dôme du Panthéon, Paris 2021.jpg» (telephoto, side view) scaled by the 33.4 m across the
  mapped colonnade: columns 37–48 m (OSM 37–48), entablature to 50.6 m, balustrade to 52.2 m, attic with its
  windows to 59.8 m, dome to 72.8 m, lantern to 80.8 m, its cupola to 83.6 m, ball and cross to 89.5 m. Wikipedia
  gives the Panthéon «83 m» high: that is about the top of the lantern; the cross on top brings it to ~89–90 m
  (OSM: 90 m), which the photo confirms.
Colours: the pale limestone (Bagneux, Conflans) of the walls, the slate of the hipped roofs, lead for the dome,
the lantern and the portico roof, zinc for the terraces, grey setts for the place, black iron for the railing.

Axes (docs/MODEL_SPEC.md): +Y up, the portico faces +Z (288.3°, west-north-west), +X points to 198.3°. Origin on
the ground at the centre of the dome (the centre of the circle of the 32 mapped colonnade columns).

    python model_sources/Q188856_pantheon_paris.py   -> models/Q188856/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403

ST, SC, SL, PB, IR, GR, GL = "stone", "plaster", "pizarra", "lead", "hierro", "losas", "glass"
STONE, LIGHT, SHADE, DEEP = (0.80, 0.745, 0.63), (0.85, 0.80, 0.695), (0.70, 0.645, 0.54), (0.55, 0.50, 0.41)
CARVE, FIELD = (0.83, 0.785, 0.69), (0.60, 0.555, 0.46)
SLATE, LEAD, LEAD_D, ZINC = (0.29, 0.32, 0.37), (0.60, 0.62, 0.635), (0.50, 0.525, 0.545), (0.60, 0.605, 0.60)
IRON, BRONZE, PANE, GOLD = (0.12, 0.13, 0.13), (0.20, 0.25, 0.21), (0.20, 0.23, 0.26), (0.74, 0.60, 0.33)
SETT, PAVE = (0.50, 0.48, 0.455), (0.66, 0.635, 0.585)
FOUND = -3.0
Y_PORT, Y_CAP, Y_ENT, Y_BAL = 1.8, 20.4, 23.6, 26.0
X0, Z0, Z1 = 21.1, 44.0, 61.0

# ── Plan (OpenStreetMap way 16407465, symmetrised, model axes) ───────────────
BODY_HALF = [(0.0, 45.4), (17.2, 45.4), (17.2, 39.4), (19.0, 39.4), (19.0, 33.7), (17.9, 33.7), (17.9, 20.5),
             (20.8, 17.8), (34.8, 17.8), (34.8, 18.9), (39.5, 18.9), (39.5, 10.1), (42.4, 10.1), (42.4, -10.2),
             (39.5, -10.2), (39.5, -19.1), (34.8, -19.1), (34.8, -18.0), (20.7, -18.0), (18.0, -20.8),
             (18.0, -34.0), (25.6, -34.0), (25.6, -43.8), (0.0, -43.8)]
BODY = BODY_HALF[1:-1] + [(-x, z) for x, z in reversed(BODY_HALF[1:-1])]
PORTICO_COLS = [(-16.9, 59.6), (-10.7, 59.6), (-3.5, 59.6), (3.5, 59.6), (10.4, 59.6), (16.7, 59.6),
                (-19.6, 56.6), (-16.8, 56.6), (-10.5, 56.6), (10.5, 56.6), (16.8, 56.6), (19.6, 56.6),
                (-19.6, 50.8), (-16.8, 50.8), (16.8, 50.8), (19.6, 50.8),
                # six more of the 22 (not in OSM): the corner groups against the wall, the middle of the 2nd row
                (-19.6, 47.2), (-16.8, 47.2), (16.8, 47.2), (19.6, 47.2), (-3.5, 56.6), (3.5, 56.6)]

# the place (OSM ways 36729757 … 75072636), in model axes
PLACE = [(4.3, 119.9), (38.3, 86.0), (38.2, 81.1), (39.4, 80.3), (41.2, 79.1), (41.8, 76.2), (49.8, 74.8),
         (52.2, 73.6), (53.8, 72.1), (55.2, 69.1), (55.6, 26.3), (52.3, 22.9), (52.3, -23.7), (54.6, -26.0),
         (54.9, -61.1), (41.7, -61.1), (41.2, -62.2), (40.6, -62.9), (39.8, -63.3), (-40.3, -63.2), (-41.2, -62.9),
         (-42.0, -62.1), (-42.8, -60.4), (-55.6, -60.1), (-54.9, -26.0), (-53.8, -23.4), (-53.7, 23.1),
         (-57.7, 26.4), (-58.3, 61.1), (-58.1, 65.3), (-55.8, 69.3), (-53.3, 71.5), (-43.1, 79.6), (-40.9, 81.1),
         (-39.9, 82.3), (-39.1, 86.0), (-4.7, 119.8)]
FENCE = [(37.9, 74.1), (37.7, 21.3), (48.3, 21.2), (48.2, -21.8), (37.6, -21.8), (37.6, -59.5), (-38.1, -59.3),
         (-38.0, -21.6), (-48.7, -21.5), (-48.7, 21.4), (-38.0, 21.5), (-38.1, 74.1)]
STATUES = [(-47.8, 42.4), (46.7, 41.9)]          # Corneille (north side), Rousseau (south side)



R = np.random.default_rng(1790)


# ── Ornament ─────────────────────────────────────────────────────────────────
def garland(u, y, w, wd):
    """A festoon between two ribbons."""
    P = [(u - wd / 2 + wd * t, y - 0.95 * math.sin(math.pi * t), w + 0.12 + 0.12 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 7)]
    skin(SC, P, [0.13, 0.2, 0.27, 0.31, 0.27, 0.2, 0.13], CARVE, 5)
    for s in (-1, 1):
        x = u + s * wd / 2
        ball(SC, x, y + 0.05, w + 0.12, 0.24, CARVE, 6, (1, 1, 0.6))
        limb(SC, (x + s * 0.05, y, w + 0.08), (x + s * 0.18, y - 1.15, w + 0.06), 0.1, 0.16, CARVE, 4)


def entablature(ring_, y0=Y_CAP, y1=Y_ENT, out=1.05, skip=()):
    h = y1 - y0
    mould(ST, ring_, [(0.0, y0), (0.10, y0), (0.10, y0 + 0.17 * h), (0.18, y0 + 0.19 * h), (0.18, y0 + 0.36 * h), (0.3, y0 + 0.4 * h), (0.08, y0 + 0.4 * h), (0.08, y0 + 0.66 * h),
                      (0.3, y0 + 0.7 * h), (0.3, y0 + 0.76 * h), (out * 0.86, y0 + 0.8 * h), (out * 0.86, y0 + 0.88 * h), (out, y0 + 0.95 * h), (out, y1), (0.0, y1 + 0.05)],
          [SHADE, LIGHT, LIGHT, STONE, LIGHT, SHADE, STONE, SHADE, SHADE, SHADE, LIGHT, LIGHT, LIGHT, SHADE], skip=skip)
    for i, (a, b, L) in enumerate(sides(ring_)):
        if L < 1.5:
            continue
        with side(a, b):                                                       # modillions
            n = int(L / 0.95)
            for k in range(n):
                x = -L / 2 + (k + 0.5) * L / n
                bx(SC, x - 0.2, x + 0.2, y0 + 0.69 * h, y0 + 0.795 * h, 0.3, out * 0.8, LIGHT, "xXZy")


def parapet(L, y0, y1, w=0.1, bal=True):
    """The parapet over the cornice: solid piers and stretches of balusters."""
    if L < 5 or not bal:
        bx(ST, -L / 2, L / 2, y0, y1 - 0.3, w - 0.7, w, STONE, "zZ"); bx(ST, -L / 2, L / 2, y1 - 0.3, y1, w - 0.8, w + 0.12, LIGHT, "zZYy"); return
    n = max(1, int(round(L / 8.0))); g = L / n
    bx(ST, -L / 2, L / 2, y0, y0 + 0.5, w - 0.7, w, SHADE, "zZY"); bx(ST, -L / 2, L / 2, y1 - 0.3, y1, w - 0.8, w + 0.12, LIGHT, "zZYy")
    for i in range(n):
        a = -L / 2 + i * g
        for p in ((a, a + 0.75), (a + g - 0.75, a + g)):
            bx(ST, p[0], p[1], y0 + 0.5, y1 - 0.3, w - 0.62, w - 0.02, STONE, "xXzZ")
        m = int((g - 1.5) / 0.5)
        for k in range(m):
            x = a + 0.75 + (k + 0.5) * (g - 1.5) / m
            prism(ST, 0.1, 0.1, y0 + 0.5, y1 - 0.3, LIGHT, 4, x, w - 0.35, caps="")
            prism(ST, 0.17, 0.08, y0 + 0.65, y0 + 1.25, LIGHT, 4, x, w - 0.35, caps="")


# ── The body ─────────────────────────────────────────────────────────────────
def body():
    mould(ST, BODY, [(0.55, FOUND), (0.55, 1.2), (0.4, 1.35), (0.4, 1.9), (0.15, 2.2), (0.15, 2.5), (0.0, 2.6)], [SHADE, SHADE, STONE, LIGHT, LIGHT, SHADE])
    for a, b, L in sides(BODY):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        front = m[1] > 44 and abs(m[0]) < 17
        chev = m[1] < -34.5 and L > 7                                            # the blocks of the chevet keep their windows
        with side(a, b):
            al = []
            if chev:
                if abs(m[1] + 43.8) < 0.1:                                      # the back, between the two blocks
                    al = [op(s * 21.0, 2.3, 9.4, 14.6, 1.15) for s in (-1, 1)] + [op(s * 21.0, 1.4, 1.9, 5.4, 0) for s in (-1, 1)]
                else:
                    al = [op(0, 2.3, 9.4, 14.6, 1.15), op(0, 1.4, 1.9, 5.4, 0)]
            wall(ST, -L / 2, L / 2, 2.6, Y_CAP, STONE, 0.0, al)
            for o in al:
                recess(ST, o, 0.55, SHADE, PANE, pmat=GL); band(ST, o, 0.34, LIGHT, 0.12, foot=True)
                if o[4]:
                    for q in (-0.38, 0.38):
                        rect(IR, o[0] + q - 0.04, o[0] + q + 0.04, o[2], o[3] - 0.25, IRON, -0.5)
                    for y in np.arange(o[2] + 0.8, o[3] - 0.9, 0.8):
                        rect(IR, o[0] - 1.15, o[0] + 1.15, y - 0.03, y + 0.03, IRON, -0.49)
            if L < 1.6:
                continue
            bx(ST, -L / 2, L / 2, 17.35, 17.65, 0, 0.16, LIGHT, "ZYy")            # the astragal under the garlands
            if not front:
                for s in (-1, 1):                                              # the corner piers with their flat capitals
                    if L > 5:
                        x = s * (L / 2 - 1.05)
                        bx(ST, x - 0.95, x + 0.95, 2.6, 17.35, 0, 0.22, STONE, "xXZ")
                        for k in range(5):
                            bx(SC, x - 0.8 + 0.36 * k, x - 0.62 + 0.36 * k, 17.8, 20.2, 0, 0.26, LIGHT, "xXZ")
                e = 4.6 if L > 9 else 2.4
                n = max(1, int(round((L - e) / 3.9))) if L > 4 else 0
                for k in range(n):
                    garland((k + 0.5) * (L - e) / n - (L - e) / 2, 19.7, 0.0, min(2.5, 0.68 * (L - e) / n))
            for k in range(1, 16):                                             # the fine lines of the courses
                if L > 5 and not al and not front:
                    rect(ST, -L / 2 + 2.1, L / 2 - 2.1, 2.6 + 0.92 * k, 2.63 + 0.92 * k, SHADE, 0.012)
    F = [i for i, (p, q) in enumerate(zip(BODY, BODY[1:] + BODY[:1])) if p[1] > 45 and q[1] > 45]
    entablature(BODY)
    for a, b, L in sides(BODY):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if m[1] > 44 and abs(m[0]) < 17:
            continue
        gable = abs(abs(m[0]) - 42.4) < 0.2
        with side(a, b):
            if not gable:
                parapet(L, Y_ENT, Y_BAL, 0.1, L > 5)
    # the sunk terraces behind the parapets
    B2 = grow(BODY, -0.65)
    loop(ST, B2, 20.2, B2, Y_ENT + 0.1, SHADE, "in")
    deck("zinc", [tuple(p) for p in B2], 20.2, ZINC)
    # doors at the ends of the transept, gables
    for s, x in ((90, 42.4), (270, 42.4)):
        with at(s, x if s == 90 else -x):
            rect("bronce", -1.5, 1.5, 0.0, 6.2, BRONZE, 0.42); bx(ST, -2.3, 2.3, 6.2, 7.0, 0, 0.75, LIGHT, "xXZYy")
            for q in (-1, 1):
                bx(ST, q * 1.9 - 0.4, q * 1.9 + 0.4, 0, 6.2, 0, 0.5, LIGHT, "xXZ")
            gab(11.3, 28.4, -3.4)
    # the back: the avant-corps with its windows, its gable and the low colonnade of the sacristy
    with at(180, 0, -43.8):
        bx(ST, -9.8, 9.8, FOUND, 2.6, 0, 4.6, SHADE, "xXZ")
        with at(0, 0, 4.6):
            al = [op(u, 1.7, 11.2, 14.8, 0.85) for u in (-6, 0, 6)] + [op(u, 1.7, 15.9, 17.0, 0) for u in (-6, 0, 6)]
            wall(ST, -9.8, 9.8, 2.6, Y_CAP, STONE, 0, al)
            for o in al:
                recess(ST, o, 0.5, SHADE, PANE, pmat=GL); band(ST, o, 0.28, LIGHT, 0.1)
            for u in (-9.0, -3.0, 3.0, 9.0):
                pilaster(ST, u, 10.4, Y_CAP, 1.5, 0.3, STONE, order="corinthian", cc=LIGHT)
            for u in (-6, 0, 6):
                garland(u, 19.7, 0, 2.4)
        for s in (-1, 1):
            with side((s * 9.8, 2.3 + 2.3 * s), (s * 9.8, 2.3 - 2.3 * s)):
                rect(ST, -2.3, 2.3, 2.6, Y_CAP, STONE)
        entablature([(-9.8, 0.0), (9.8, 0.0), (9.8, 4.6), (-9.8, 4.6)])
        with at(0, 0, 4.6):
            gab(10.85, 28.4, -4.6)
        W = 16.2
        bx(ST, -W, W, FOUND, 1.4, 0, 7.6, SHADE, "xXZY")
        for s in (-1, 1):
            bx(ST, *sorted((s * W, s * (W - 4.2))), 1.4, 8.4, 0, 7.4, STONE, "xXZ")
            with at(0, s * (W - 2.1), 7.4):
                rect("bronce", -0.9, 0.9, 1.4, 5.2, BRONZE, 0.05); band(ST, op(0, 1.8, 1.4, 5.2, 0), 0.3, LIGHT, 0.15)
        rect(ST, -W + 4.2, W - 4.2, 1.4, 8.4, SHADE, 4.62)
        for k in range(10):
            column(ST, -W + 5.2 + k * (2 * W - 10.4) / 9, 6.5, 1.4, 8.4, 0.42, LIGHT, "tuscan", 8)
        mould(ST, [(-W, 0.0), (W, 0.0), (W, 7.4), (-W, 7.4)], [(0, 8.4), (0.1, 8.4), (0.1, 9.2), (0.7, 9.4), (0.7, 9.8)], [SHADE, STONE, SHADE, LIGHT])
        hip("zinc", [(-W - 0.7, 8.1), (W + 0.7, 8.1), (W + 0.7, 0), (-W - 0.7, 0)], 9.8, 1.0, ZINC, (4, 4))


def gab(hw, top, back):
    """The pediment of an avant-corps standing on its cornice, with a zinc roof that runs back."""
    with at(0, 0, 0.0):
        pediment(ST, hw, Y_ENT, top, LIGHT, out=1.05, h=1.15, n=9, cmat=SC)
        for s in (-1, 1):
            add("zinc", [(s * hw, Y_ENT, 1.05), (0, top, 1.05), (0, top, back), (s * hw, Y_ENT, back)], ZINC, (s, 2, 0))
        add(ST, [(-hw, Y_ENT, back), (hw, Y_ENT, back), (0, top, back)], SHADE, (0, 0, -1))


def arms():
    """The attic walls and the slate roofs of the cross, seen over the parapets."""
    for P in ([(-12.3, -44.1), (12.3, -44.1), (12.3, -17), (-12.3, -17)], [(-12.3, 17), (12.3, 17), (12.3, 44.0), (-12.3, 44.0)],
              [(17, -12.2), (34.8, -12.2), (34.8, 11.5), (17, 11.5)], [(-34.8, -12.2), (-17, -12.2), (-17, 11.5), (-34.8, 11.5)]):
        mould(ST, P, [(0, 20.2), (0, 25.4), (0.4, 25.7), (0.4, 26.3), (0.0, 26.4)], [STONE, SHADE, LIGHT, LIGHT])
        xs, zs = [p[0] for p in P], [p[1] for p in P]
        x0, x1, z0, z1 = min(xs) - 0.4, max(xs) + 0.4, min(zs) - 0.4, max(zs) + 0.4
        if abs(x0 + x1) < 1:
            Q = [(x1, z0), (x1, z1), (x0, z1), (x0, z0)]
        else:
            Q = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
        hip(SL, Q, 26.35, 6.0, SLATE, (8, 8))
        n = 3
        for k in range(n):                                                     # skylights
            for s in (-1, 1):
                t = (k + 1) / (n + 1)
                if abs(x0 + x1) < 1:
                    z = z0 + 7 + (z1 - z0 - 14) * t; f = lambda u, v: (s * u, 26.42 + 6.0 * (12.7 - u) / 12.7, z + v)    # noqa: E731
                    n_ = (s, 2, 0)
                else:
                    x = x0 + 7 + (x1 - x0 - 14) * t; zc = (z0 + z1) / 2; f = lambda u, v: (x + v, 26.42 + 6.0 * (12.25 - u) / 12.25, zc + s * u)     # noqa: E731
                    n_ = (0, 2, s)
                add(GL, [f(6.2, -0.6), f(6.2, 0.6), f(8.0, 0.6), f(8.0, -0.6)], (0.5, 0.56, 0.6), n_)


# ── The portico ──────────────────────────────────────────────────────────────
def portico():
    bx(GR, -X0, X0, FOUND, Y_PORT, Z0, Z1, SHADE, "xXY")
    for k in range(11):
        y = Y_PORT * (1 - k / 11)
        bx(GR, -X0 - 0.1, X0 + 0.1, y - 0.24, y, Z1 - 0.01, Z1 + 0.42 * (k + 1), PAVE if k % 2 else LIGHT, "xXZY")
    for s in (-1, 1):
        bx(ST, *sorted((s * X0, s * (X0 + 1.4))), FOUND, 1.75, Z0 + 1.5, Z1 + 3.6, STONE, "xXzZY")
    for i, (x, z) in enumerate(PORTICO_COLS):
        column(ST, x, z, Y_PORT, Y_CAP, 0.92, STONE, "corinthian", 14, cmat=SC, cc=LIGHT, flutes=True)
    P = [(-X0 + 0.2, Z0), (X0 - 0.2, Z0), (X0 - 0.2, Z1 - 0.35), (-X0 + 0.2, Z1 - 0.35)]
    entablature(P)
    rect(ST, 0, 0, 0, 0, STONE)
    # soffit in coffers
    add(ST, [(-X0 + 0.2, Y_CAP, Z0), (X0 - 0.2, Y_CAP, Z0), (X0 - 0.2, Y_CAP, Z1 - 0.35), (-X0 + 0.2, Y_CAP, Z1 - 0.35)], SHADE, (0, -1, 0))
    for x in np.arange(-17.5, 17.6, 3.5):
        for z in (47.8, 51.2, 54.6, 58.0):
            for q, c, d in ((1.35, LIGHT, 0.03), (1.0, DEEP, 0.05), (0.35, CARVE, 0.07)):
                add(ST, [(x - q, Y_CAP - d, z - q), (x + q, Y_CAP - d, z - q), (x + q, Y_CAP - d, z + q), (x - q, Y_CAP - d, z + q)], c, (0, -1, 0))
    with at(0, 0, Z1 - 0.35):
        letters("AUX GRANDS HOMMES LA PATRIE RECONNAISSANTE", 22.0, 0.14, 0.112, GOLD, "gilt")
        pediment(ST, X0 + 0.85, Y_ENT, 31.2, LIGHT, out=1.05, h=1.5, n=17, cmat=SC)
        k = (31.2 - Y_ENT) / (X0 + 0.85)
        for s in (-1, 1):
            add(PB, [(s * (X0 + 0.85), Y_ENT, 1.05), (0, 31.2, 1.05), (0, 31.2, -17.2), (s * (X0 + 0.85), Y_ENT, -17.2)], LEAD, (s, 2, 0))
            for x in np.arange(3, X0, 3.0):                                    # the seams of the lead
                y = 31.2 - x * k + 0.03
                add(PB, [(s * x, y, 1.0), (s * (x + 0.14), y - 0.14 * k, 1.0), (s * (x + 0.14), y - 0.14 * k, -17), (s * x, y, -17)], LEAD_D, (s, 2, 0))
        add(ST, [(-X0 - 0.85, Y_ENT, -17.2), (X0 + 0.85, Y_ENT, -17.2), (0, 31.2, -17.2)], SHADE, (0, 0, -1))
        relief()
    # the wall behind the columns: three doors and the reliefs over them
    with at(0, 0, 45.4):
        for u, w, h in ((0, 4.2, 9.2), (-10.4, 2.8, 6.4), (10.4, 2.8, 6.4)):
            rect("bronce", u - w / 2, u + w / 2, Y_PORT, Y_PORT + h, BRONZE, 0.05); band(ST, op(u, w, Y_PORT, Y_PORT + h, 0), 0.5, LIGHT, 0.2)
            cornice(ST, u - w / 2 - 0.9, u + w / 2 + 0.9, Y_PORT + h + 0.55, 0.6, 0.6, LIGHT, 0, True)
            for i in (-1, 1):
                for y in np.linspace(Y_PORT + 0.4, Y_PORT + h - 0.4, 5)[:-1]:
                    rect("bronce", u + i * w / 4 - w / 6, u + i * w / 4 + w / 6, y, y + (h - 0.8) / 4 - 0.3, np.array(BRONZE) * 1.35, 0.08)
        for u in (-10.4, 0, 10.4):
            rect(SC, u - 2.8, u + 2.8, 13.0, 16.2, FIELD, 0.05); band(ST, op(u, 5.6, 13.0, 16.2, 0), 0.25, LIGHT, 0.18, foot=True)
            for i in range(5):
                figure(SC, u - 2.1 + 1.05 * i, 13.0, 0.12, 2.8 - 0.3 * abs(i - 2) * 0.6, CARVE, 0, R.uniform(-8, 8), robe=i % 2 == 0, seg=4, flat_z=0.5)


def relief():
    """David d'Angers (1837): the Fatherland between Liberty and History hands out crowns to the great men."""
    y = Y_ENT + 0.12
    f = lambda u, h, yy=0.0, w=0.35, **k: figure(SC, u, y + yy, w, h, np.array(CARVE) * R.uniform(0.93, 1.04), **k)          # noqa: E731
    f(0, 5.0, 0.5, 0.45, robe=True, la=((0.22, 0.72, 0.1), (0.42, 0.70, 0.14)), ra=((-0.22, 0.72, 0.1), (-0.42, 0.70, 0.14)))
    bx(SC, -1.3, 1.3, y, y + 0.55, 0, 0.8, LIGHT, "xXZY")
    for s in (-1, 1):
        f(s * 2.4, 3.2, 0.1, 0.6, robe=True, lean=-s * 18, wings=0.75)
        for i, u in enumerate((4.4, 5.6, 6.9, 8.1, 9.3, 10.5, 11.7, 12.9, 14.1)):
            H = (31.2 - 1.6 - Y_ENT) - u * 0.346
            h = min(3.7, H * (1.0 if i % 2 else 0.86))
            arm = ((s * -0.24, 0.72, 0.08), (s * -0.40, 0.78, 0.12))
            f(s * u, h, 0, 0.3 + 0.25 * (i % 2), lean=s * R.uniform(-4, 12), robe=i % 3 != 1, helmet=s > 0 and i % 2 == 0,
              la=arm if s < 0 else None, ra=arm if s > 0 else None)
        f(s * 15.8, 2.6, -0.2, 0.4, lean=s * 62, robe=True); f(s * 17.6, 1.9, 0.0, 0.35, lean=s * 80, robe=False)


# ── Drum, colonnade, dome, lantern ───────────────────────────────────────────
A0 = 360 / 64


def circle(r, n=64):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def dome():
    Q = [(12.0, 17.3), (17.3, 12.0), (17.3, -12.0), (12.0, -17.3), (-12.0, -17.3), (-17.3, -12.0), (-17.3, 12.0), (-12.0, 17.3)]
    mould(ST, Q, [(0, 20.2), (0, 26.4), (0.25, 26.5), (0.25, 27.2), (0, 27.4), (0, 32.9), (0.55, 33.4), (0.55, 34.0), (0.0, 34.3)], [STONE, LIGHT, LIGHT, SHADE, STONE, SHADE, LIGHT, SHADE], top=ZINC)
    for a, b, L in sides(Q):
        with side(a, b):
            if L < 10:
                rect(GL, -0.7, 0.7, 28.6, 31.2, (0.12, 0.12, 0.13), 0.03); band(ST, op(0, 1.4, 28.6, 31.2, 0), 0.25, LIGHT, 0.12, foot=True)
    # stepped podium, inner drum
    lat(ST, [(18.0, 34.0), (18.0, 34.9), (17.75, 34.95), (17.75, 35.8), (17.45, 35.9), (17.45, 37.0), (13.4, 37.0)], LIGHT, 64)
    lat(ST, [(13.4, 37.0), (13.4, 48.0)], STONE, 64)
    for k in range(32):
        a = A0 + 360 * k / 32
        with at(a):
            with at(0, 0, 16.05):
                column(ST, 0, 0, 37.0, 48.0, 0.62, LIGHT, "corinthian", 10, cmat=SC, cc=LIGHT)
        with at(a + A0):
            with at(0, 0, 13.35):
                rect(GL if k % 2 == 0 else SC, -0.8, 0.8, 38.6, 45.4, PANE if k % 2 == 0 else SHADE, 0.05); band(ST, op(0, 1.6, 38.6, 45.4, 0), 0.24, LIGHT, 0.14, foot=True)
                if k % 2 == 0:
                    rect(IR, -0.04, 0.04, 38.6, 45.4, IRON, 0.07)
                    for y in (40.3, 42.0, 43.7):
                        rect(IR, -0.8, 0.8, y, y + 0.07, IRON, 0.075)
    lat(ST, [(13.4, 47.9), (16.8, 48.0), (16.8, 48.75), (16.95, 48.8), (16.95, 49.5), (17.2, 49.6), (17.2, 49.8), (17.95, 50.0), (17.95, 50.6), (16.2, 50.65)], LIGHT, 64)
    for k in range(96):
        with at(360 * k / 96):
            bx(SC, -0.17, 0.17, 49.55, 49.98, 17.1, 17.75, LIGHT, "xXZy")
    lat(ST, [(17.35, 50.6), (17.35, 50.95), (16.75, 50.95)], SHADE, 64); lat(ST, [(16.7, 52.05), (17.4, 52.05), (17.4, 52.35), (16.7, 52.35), (16.7, 52.05)], LIGHT, 64)
    for k in range(32):
        with at(A0 + 360 * k / 32):
            bx(ST, -0.45, 0.45, 50.9, 52.1, 16.75, 17.33, STONE, "xXzZ")
        for j in range(5):
            with at(A0 + 360 * (k + (j + 1) / 6) / 32):
                bx(ST, -0.12, 0.12, 50.9, 52.1, 16.95, 17.18, LIGHT, "xXzZ")
    # the attic with its sixteen windows
    n = 16
    H = 12.9 * math.tan(math.pi / 32)
    for k in range(32):
        with at(360 * k / 32 + (0 if n else 0)):
            with at(0, 0, 12.9):
                w = k % 2 == 0
                o = op(0, 1.5, 53.7, 57.0, 0.75)
                wall(ST, -H, H, 50.6, 58.7, STONE, 0, [o] if w else [])
                if w:
                    recess(ST, o, 0.4, SHADE, PANE, pmat=GL); band(ST, o, 0.28, LIGHT, 0.12, foot=True)
                    rect(IR, -0.04, 0.04, 53.7, 56.9, IRON, -0.37); rect(IR, -0.75, 0.75, 55.3, 55.37, IRON, -0.37)
                else:
                    bx(ST, -0.75, 0.75, 53.0, 58.7, 0, 0.16, STONE, "xXZ")
                    bx(ST, -0.42, 0.42, 53.9, 56.8, 0.16, 0.2, SHADE, "Z")
    lat(ST, [(12.95, 52.5), (13.3, 52.6), (13.3, 52.95), (12.95, 53.0)], LIGHT, 64)
    lat(ST, [(12.95, 58.5), (13.15, 58.6), (13.15, 58.9), (13.8, 59.15), (13.8, 59.6), (13.0, 59.75), (13.0, 60.3), (12.65, 60.4)], LIGHT, 64)
    # the lead dome: sheets between the ribs
    ys, Rd, Hd = 60.2, 12.55, 12.8
    ts = np.linspace(0, math.acos(3.4 / Rd), 15)
    P = [(Rd * math.cos(t), ys + Hd * math.sin(t)) for t in ts]
    for i, (p, q) in enumerate(zip(P, P[1:])):
        lat(PB, [p, q], np.array(LEAD) * (1.0 + 0.045 * (-1) ** i), 64)
    for k in range(32):
        a = 2 * math.pi * k / 32
        wd = 0.26 if k % 2 == 0 else 0.1
        for (r0, y0), (r1, y1) in zip(P[::2], P[2::2]):
            c, s = math.cos(a), math.sin(a)
            q = lambda r, e, d: ((r + d) * c - e * s, 0, (r + d) * s + e * c)       # noqa: E731
            w1 = wd * (0.45 + 0.55 * r1 / Rd); w0 = wd * (0.45 + 0.55 * r0 / Rd)
            A = [np.array(q(r0, -w0, 0.16)) + (0, y0, 0), np.array(q(r0, w0, 0.16)) + (0, y0, 0), np.array(q(r1, w1, 0.16)) + (0, y1 + 0.05, 0), np.array(q(r1, -w1, 0.16)) + (0, y1 + 0.05, 0)]
            add(PB, A, LEAD_D, (c, 0.5, s))
    # the lantern
    yt = P[-1][1]
    lat(ST, [(3.4, yt - 0.3), (3.5, yt + 0.3), (4.0, yt + 0.7), (4.0, yt + 1.1), (2.5, yt + 1.1)], LIGHT, 32)
    lat(ST, [(3.65, yt + 1.95), (3.95, yt + 1.95), (3.95, yt + 2.15), (3.65, yt + 2.15), (3.65, yt + 1.95)], LIGHT, 32)
    for k in range(32):
        with at(360 * k / 32):
            bx(ST, -0.09, 0.09, yt + 1.1, yt + 1.95, 3.7, 3.88, LIGHT, "xXzZ")
    G = 2.35 * math.tan(math.pi / 8)
    for k in range(8):
        with at(45 * k):
            with at(0, 0, 2.35):
                o = op(0, 1.05, yt + 2.0, yt + 5.6, 0.52)
                wall(ST, -G, G, yt + 1.1, yt + 6.9, STONE, 0, [o]); recess(ST, o, 0.35, SHADE, PANE, pmat=GL)
        with at(45 * k + 22.5):
            column(ST, 0, 2.72, yt + 1.1, yt + 6.7, 0.24, LIGHT, "tuscan", 8)
    lat(ST, [(2.5, yt + 6.65), (3.05, yt + 6.7), (3.05, yt + 7.1), (3.45, yt + 7.3), (3.45, yt + 7.6), (2.9, yt + 7.7)], LIGHT, 24)
    y = yt + 7.7
    lat(PB, [(2.95, y), (2.7, y + 0.7), (1.9, y + 1.5), (1.1, y + 2.2), (0.7, y + 3.0), (0.45, y + 3.7), (0.6, y + 3.8), (0.3, y + 4.1)], LEAD, 16)
    ball("bronce", 0, y + 4.55, 0, 0.5, BRONZE, 10); prism("bronce", 0.14, 0.1, y + 4.9, y + 6.2, BRONZE, 6)
    bx("bronce", -0.12, 0.12, y + 6.1, 89.5, -0.12, 0.12, BRONZE); bx("bronce", -0.8, 0.8, 87.8, 88.05, -0.12, 0.12, BRONZE)


# ── The place ────────────────────────────────────────────────────────────────
def lamp(x, z):
    lat(IR, [(0.35, 0.0), (0.3, 0.6), (0.14, 0.9), (0.08, 3.9), (0.2, 4.1)], IRON, 6, x, z)
    lat(GL, [(0.16, 4.1), (0.32, 4.75)], (0.80, 0.80, 0.74), 6, x, z); lat(IR, [(0.36, 4.75), (0.12, 5.05), (0.0, 5.4)], IRON, 6, x, z)


def place():
    deck("empedrado", PLACE, 0.05, SETT, [FENCE]); deck(GR, FENCE, 0.12, PAVE)
    loop(ST, PLACE, -4.0, PLACE, 0.05, SHADE, "out")
    up(GR, [(-4.0, 0.07, 74.6), (4.0, 0.07, 74.6), (4.0, 0.07, 113.0), (-4.0, 0.07, 113.0)], (0.62, 0.60, 0.56))
    for a, b, L in sides(FENCE):
        with side(a, b):
            bx(ST, -L / 2, L / 2, 0, 0.7, -0.5, 0, SHADE, "zZY"); bx(ST, -L / 2, L / 2, 0.7, 0.85, -0.56, 0.06, LIGHT, "zZYy")
            for y in (0.98, 2.35):
                bx(IR, -L / 2, L / 2, y, y + 0.06, -0.28, -0.22, IRON, "zZY")
            n = int(L / 0.42)
            for k in range(n):
                x = -L / 2 + (k + 0.5) * L / n
                for q in (0, 1):
                    P = [(x - 0.03, 0.85, -0.25), (x + 0.03, 0.85, -0.25), (x + 0.02, 2.75, -0.25), (x - 0.02, 2.75, -0.25)]
                    add(IR, P, IRON, (0, 0, 1 - 2 * q))
            bx(ST, -L / 2 - 0.4, -L / 2 + 0.4, 0, 2.9, -0.65, 0.15, STONE); bx(ST, -L / 2 - 0.5, -L / 2 + 0.5, 2.9, 3.15, -0.75, 0.25, LIGHT, "xXzZYy")
    for x, z in STATUES:
        s = 1 if x > 0 else -1
        with at(90 * s, x, z):
            bx(ST, -1.1, 1.1, 0.05, 0.6, -1.1, 1.1, SHADE, "xXzZY"); bx(ST, -0.8, 0.8, 0.6, 2.8, -0.8, 0.8, LIGHT, "xXzZ"); bx(ST, -0.95, 0.95, 2.8, 3.05, -0.95, 0.95, LIGHT, "xXzZYy")
            figure("bronce", 0, 3.05, 0, 3.0, BRONZE, robe=True, la=((0.18, 0.62, 0.1), (0.05, 0.66, 0.18)))
    for x, z in ((-44, 68), (44, 68), (-20, 92), (20, 92), (-52, 10), (52, 10), (-51, -40), (51, -40), (-46.5, 31), (46, 31), (0, 108)):
        lamp(x, z)
    for i, (x, z) in enumerate(((51.0, -6), (51.0, -14), (50.8, 3), (-51.4, -6), (-51.4, -15), (-51.4, 4), (44.5, -32), (44.0, -44), (-45, -33), (-45, -46))):
        bx(IR, x - 1.0, x + 1.0, 0.05, 1.05, z - 1.0, z + 1.0, (0.24, 0.25, 0.26), "xXzZY")          # the trees in planters round the building
        leafy(x, z, 1.0, 5.5 + (i % 3), 1.7, np.array((0.28, 0.40, 0.18)) * (0.9 + 0.08 * (i % 4)), i, 14, 0.12)
    for i in range(14):                                                        # stone benches
        x = -46 + 92 * (i % 7) / 6; z = 80 if i < 7 else 77
        if abs(x) < 38 and abs(x) > 5:
            bx(ST, x - 0.9, x + 0.9, 0.05, 0.5, z - 0.3, z + 0.3, SHADE, "xXzZY")


def main():
    body(); arms(); portico(); dome(); place()
    save("Q188856", vary=0.11, freq=0.06, join={"empedrado": "losas", "bronce": IR, "gilt": IR, "zinc": IR, "lead": IR, "pizarra": IR})


if __name__ == "__main__":
    main()
