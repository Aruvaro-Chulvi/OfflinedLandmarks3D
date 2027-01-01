"""
Arch of Constantine / Arco di Costantino (Q5786), Rome — the triple arch, its order, attic, sculpture and the fenced
paved area around it, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: dedicated by the Roman Senate to Constantine the Great in AD 315 (built 312–315), architect unknown;
much of its sculpture re-used from monuments of Trajan, Hadrian and Marcus Aurelius. Public domain.

What is modelled:
- The body: three bays through four marble piers, 25.7 m wide (it.wikipedia; 25.9 m with the projecting cornice,
  en.wikipedia), wall faces 7.2 m apart (7.4 m deep with the mouldings; OpenStreetMap traces the attic at 6.94 m);
  the central bay 6.5 m wide and 11.45 m high, the side bays 3.4 m wide and 7.4 m high, with their archivolts,
  impost mouldings and keystones.
- The order on each long face: four free-standing fluted Corinthian columns of giallo antico on tall pedestals
  (with their relief panels: Victories and prisoners), pilasters behind them, and the entablature (architrave,
  frieze, cornice) breaking forward over every column.
- The attic: the inscription panel in the middle of each long face (seven lines of letter sockets), the two pairs
  of Aurelian relief panels beside it, the eight Dacian prisoners (pavonazzetto statues) standing on the forward
  breaks over the columns, the long Trajanic relief panels on the short sides, the attic cornice and the roof.
- The Hadrianic roundels (tondi), two over each side bay on both long faces and one on each short side; the
  porphyry backing still left behind the western pair of the north face; the Constantinian frieze (a narrow band of
  small figures over the side bays and round the short sides); the Victories in the spandrels of the central bay;
  the Great Trajanic Frieze panels on the walls of the central passage. The relief is carved out of the
  panels with stylised figures (as seen from a few dozen metres), not a copy of each scene. The inscription is spelt out.
- The paved area inside the low iron railing (OpenStreetMap way 683585709, 34.1 × 19.8 m) with its kerb.
- Not modelled: the streets and the cobbled square around, the Meta Sudans foundations, the Colosseum (its own
  model, Q10285), the lamp posts and bollards, the medieval damage and missing heads in detail.

Measurements (see meta.json for the sources):
- Plan and orientation: OpenStreetMap way 23590989 (25.43 × 6.94 m, long axis 102.9°), so the north face (towards
  the Colosseum and the Via Sacra) faces 12.9° and the south face (towards the Via di San Gregorio) 192.9°.
- Heights measured on a near-frontal photograph of the south face (Wikimedia Commons, «Arch of Constantine (Rome)
  - South side, from Via triumphalis.jpg»), scaled by the 25.7 m width and the 21 m height (±5 %): pedestals
  0–4.4 m, column shafts to 12.0 m, capitals to 13.1 m, entablature 13.1–15.2 m, attic 15.2–20.1 m, attic cornice
  to 21.0 m; inscription panel 8.6 m wide, 16.3–19.7 m; roundels 2.36 m across, centred at 10.4 m; Constantinian
  frieze 8.1–9.1 m; Dacians about 3 m tall on plinths at 17.0 m; columns on the axes x = ±5.05 and ±11.85 m.

Colours: weathered white Proconnesian/Luna marble (warm grey-cream), giallo antico columns (pale ochre), the Dacians
in pavonazzetto (white with violet veins), red-purple porphyry, dark sockets of the lost bronze letters.

Axes (docs/MODEL_SPEC.md): +Y up, the north face faces +Z (heading 12.9°), +X points to 282.9° (west-north-west,
towards the Palatine), origin on the ground at the centre of the central bay.

    python model_sources/Q5786_arch_of_constantine.py   -> models/Q5786/model.glb (+ triangles, footprint in meta.json)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, caps_horse, caps_man, column, crowd, flat, letters, limb, op, person, pilaster, recess, rect, relief, save, tondo, up, wall  # noqa: E402

R = np.random.default_rng(315)
MAR, MAR_L, MAR_D = (0.80, 0.765, 0.69), (0.87, 0.84, 0.77), (0.64, 0.60, 0.53)
SOOT, REL = (0.42, 0.38, 0.33), (0.84, 0.80, 0.72)
GIALLO, PAVO, PORPH = (0.82, 0.76, 0.63), (0.88, 0.86, 0.84), (0.36, 0.20, 0.22)
IRON, SLAB, KERB = (0.50, 0.51, 0.52), (0.71, 0.68, 0.62), (0.66, 0.63, 0.57)
FOUND = -3.0

# ── Dimensions ───────────────────────────────────────────────────────────────
W2, D2, DA = 12.85, 3.6, 3.5                                 # half length, wall faces, attic faces
CENTRAL, SIDE = op(0, 6.5, 0.0, 11.45, 3.25), 8.1
COLS, CZ = (-11.85, -5.05, 5.05, 11.85), 0.95                 # column axes; how far in front of the wall
Y_PED, Y_CAP, Y_ENT, Y_ATT, Y_TOP = 4.4, 13.1, 15.2, 20.1, 21.0
FENCE = [(17.2, 9.7), (17.3, -10.1), (-16.7, -10.1), (-16.8, 9.7)]      # OpenStreetMap way 683585709


def run(prof, cs, u0, u1, ends=0.0):
    """Mouldings along the wall [(y, w)]; ends = 1: they turn the corner (mitred)."""
    for i, ((ya, wa), (yb, wb)) in enumerate(zip(prof, prof[1:])):
        c = cs[i] if isinstance(cs, list) else cs
        add("stone", [(u0 - ends * wa, ya, wa), (u1 + ends * wa, ya, wa), (u1 + ends * wb, yb, wb), (u0 - ends * wb, yb, wb)], c, (0, -(wb - wa), yb - ya + 1e-4))


ENT = [(13.1, 0.06), (13.35, 0.06), (13.35, 0.12), (13.62, 0.12), (13.62, 0.18), (13.8, 0.26), (13.8, 0.08), (14.38, 0.08), (14.38, 0.2), (14.5, 0.24)]
ENT_C = [MAR, MAR_D, MAR, MAR_D, MAR_L, MAR_D, MAR, SOOT, MAR_L]


def corona(u0, u1, w, broken):
    """Dentils, modillions and the corona, gnawed by time."""
    n = max(2, int((u1 - u0) / 0.24))
    for i in range(n):
        u = u0 + (i + 0.5) * (u1 - u0) / n
        bx("stone", u - 0.07, u + 0.07, 14.5, 14.66, w + 0.24, w + 0.36, MAR_L, "xXZy")
    rect("stone", u0, u1, 14.5, 14.66, SOOT, w + 0.24)
    n = max(2, int((u1 - u0) / 0.48)); g = (u1 - u0) / n
    for i in range(n):
        a = u0 + i * g
        bx("stone", a + g * 0.3, a + g * 0.7, 14.66, 14.86, w + 0.2, w + 0.66, MAR_L, "xXZy")
        e = 0.78 - (R.uniform(0, 0.32) if broken and R.random() < 0.6 else 0)
        t = Y_ENT - (R.uniform(0, 0.16) if e < 0.72 else 0)
        add("stone", [(a, 14.86, w), (a + g, 14.86, w), (a + g, 14.86, w + e), (a, 14.86, w + e)], SOOT, (0, -1, 0))
        rect("stone", a, a + g, 14.86, t, MAR_L if e > 0.6 else MAR_D, w + e)
        up("stone", [(a, t, w - 0.1), (a + g, t, w - 0.1), (a + g, t, w + e), (a, t, w + e)], MAR_D)
        for q, n_ in ((a, -1), (a + g, 1)):
            add("stone", [(q, 14.86, w + 0.4), (q, 14.86, w + e), (q, t, w + e), (q, t, w + 0.4)], MAR_D, (n_, 0, 0))
    rect("stone", u0, u1, 14.66, 14.86, SOOT, w + 0.2)


def spandrel(q, seed):
    """A flying Victory with a trophy, and a season at her feet, between the arch and the entablature."""
    c = caps_man(q * 3.75, 9.55, 2.35, q * -0.62, 0.0, 2, wing=q) + caps_man(q * 4.05, 8.35, 0.95, 0, -0.2, 1) + [(q * 1.6, 12.1, q * 2.5, 12.75, 0.16, 0.22, 0), (q * 4.0, 12.0, q * 4.2, 10.7, 0.2, 0.1, -0.2)]
    a, b = sorted((q * 0.75, q * 4.45))
    relief("stone", a, b, 8.35, 13.0, 0.0, REL, c, 0.2, 0.13, lambda u, y: np.hypot(u, np.maximum(y - 8.2, 0)) > 3.84)


def pedestal(x, w, seed):
    with at(0, x, w):
        z1 = CZ + 0.85
        for a, y0, y1, g, c in ((0.95, FOUND, 0.45, 0.14, MAR_D), (0.90, 0.45, 0.62, 0.08, MAR_L), (0.86, 0.62, 0.8, 0.04, MAR), (0.82, 0.8, 3.75, 0.0, MAR), (0.88, 3.75, 3.95, 0.06, MAR_L), (0.97, 3.95, Y_PED, 0.15, MAR_L)):
            bx("stone", -a, a, y0, y1, -0.05, z1 + g, c, "xXZYy")
        relief("stone", -0.74, 0.74, 0.95, 3.65, z1, REL, caps_man(0, 1.75, 1.75, 0, 0, 2, 1) + caps_man(0, 1.75, 1.75, 0, 0, 2, -1) + caps_man(-0.42, 0.98, 1.05, 0.1, -0.1, 4) + caps_man(0.42, 0.98, 1.05, -0.1, -0.1, 7), 0.14, 0.095)
        for q in (-1, 1):
            with at(90 * q, q * 0.82, 0.95):
                relief("stone", -0.72, 0.72, 0.95, 3.65, 0.0, REL, crowd(-0.7, 0.7, 1.0, 3.5, seed + q, 0), 0.12, 0.12)


def dacian(x, z, k):
    """A captive Dacian in pavonazzetto on his plinth."""
    with at(R.uniform(-9, 9), x, z):
        bx("marmol", -0.46, 0.46, 17.0, 17.2, -0.4, 0.4, PAVO, "xXZY")
        person("marmol", 0, 17.2, 0, 2.95, PAVO, 0)
        for q in (-1, 1):
            limb("marmol", (q * 0.33, 19.4, -0.1), (q * 0.36, 17.5, -0.05), 0.16, 0.2, np.array(PAVO) * 0.94, 5)
        A.ball("marmol", 0, 19.86, 0.02, 0.24, PAVO, 7, (0.95, 0.8, 1.0))
        limb("marmol", (0, 19.42, 0.16), (0, 19.18, 0.2), 0.14, 0.05, PAVO, 5)


TEXT = ["IMP CAES FL CONSTANTINO MAXIMO", "P F AUGUSTO S P Q R", "QUOD INSTINCTU DIVINITATIS MENTIS", "MAGNITUDINE CUM EXERCITU SUO",
        "TAM DE TYRANNO QUAM DE OMNI EIUS", "FACTIONE UNO TEMPORE IUSTIS", "REM PUBLICAM ULTUS EST ARMIS", "ARCUM TRIUMPHIS INSIGNEM DICAVIT"]


def long_face(seed, votis, porphyry):
    with at(0, 0, D2):
        sides_ = [op(q * SIDE, 3.4, 0.0, 7.4, 1.7) for q in (-1, 1)]
        for a, b, o in ((-W2, -4.8, sides_[0]), (-4.8, 4.8, CENTRAL), (4.8, W2, sides_[1])):
            wall("stone", a, b, 0, Y_CAP, MAR, 0.0, [o], 8)
            recess("stone", o, D2, np.array(MAR) * 0.93, None, pane=False, n=8)
        band("stone", CENTRAL, 0.42, MAR_L, 0.10, n=8)
        band("stone", op(0, 7.34, 0, 11.87, 3.67), 0.3, MAR_L, 0.2, n=8)
        bx("stone", -0.42, 0.42, 11.35, 12.7, 0, 0.46, MAR_L, "xXZYy")
        person("stone", 0, 11.45, 0.5, 1.15, REL)
        for q in (-1, 1):
            spandrel(q, seed)
            bx("stone", *sorted((q * 3.1, q * 4.25)), 7.72, 7.95, 0, 0.16, MAR_L, "xXZYy")
            bx("stone", *sorted((q * 3.1, q * 4.32)), 7.95, 8.2, 0, 0.32, MAR_L, "xXZYy")
            o = sides_[0 if q < 0 else 1]
            band("stone", o, 0.34, MAR_L, 0.10, n=6)
            band("stone", op(o[0], 4.08, 0, 7.74, 2.04), 0.18, MAR_L, 0.17, n=6)
            bx("stone", o[0] - 0.28, o[0] + 0.28, 7.3, 8.02, 0, 0.32, MAR_L, "xXZYy")
            for e in (-1, 1):
                x = o[0] + e * 1.7
                bx("stone", *sorted((x - e * 0.12, x + e * 0.62)), 5.32, 5.7, 0, 0.2, MAR_L, "xXZYy")
                a, b = sorted((o[0] + e * 0.4, o[0] + e * 2.45))
                relief("stone", a, b, 5.75, 8.02, 0.0, REL, caps_man(o[0] + e * 2.0, 5.9, 1.9, -e * 0.75, 0, 1) + [(o[0] + e * 2.3, 6.0, o[0] + e * 2.35, 7.7, 0.16, 0.1, -0.2)], 0.12, 0.13,
                       lambda u, y, m=o[0]: np.hypot(u - m, np.maximum(y - 5.7, 0)) > 2.1)
            a, b = sorted((q * 5.68, q * 11.25))
            relief("stone", a, b, 8.12, 9.05, 0.02, REL, crowd(a, b, 8.12, 9.05, seed + 20 + q, 0.12, gap=0.32), 0.13, 0.085)
            run([(9.05, 0.0), (9.05, 0.16), (9.2, 0.18), (9.2, 0.0)], [MAR_D, MAR_L, MAR_L], a, b)
            run([(8.02, 0.0), (8.02, 0.12), (8.12, 0.14), (8.12, 0.0)], [MAR_D, MAR_L, MAR_L], a, b)
            if porphyry and q > 0:
                bx("stone", 5.68, 11.25, 9.2, 11.85, 0, 0.04, PORPH, "xXZY")
            for k, u in enumerate((q * 6.77, q * 9.43)):
                cp = caps_horse(u + 0.05, 9.72, 0.92, q, 0, 0.35) + caps_man(u - q * 0.75, 9.6, 1.3, 0.1, -0.2, 3) if (k + q + seed) % 2 else sum((caps_man(u + g, 9.55, 1.5, g * -0.1, -0.1 * abs(g), 3 * i + 2) for i, g in enumerate((-0.6, 0.0, 0.6))), [])
                tondo("stone", u, 10.5, 1.16, 0.05 if porphyry and q > 0 else 0.0, REL, cp, 0.2)
            letters(votis[0 if q < 0 else 1], 12.35, 0.03, 0.045, (0.42, 0.38, 0.33), "stone", q * SIDE)
        # the order
        for i, x in enumerate(COLS):
            pedestal(x, 0.0, seed + 50 + i)
            column("marmol", x, CZ, Y_PED, Y_CAP, 0.47, GIALLO if i else MAR, "corinthian", 14, cc=MAR_L, flutes=True)
            pilaster("stone", x, Y_PED, Y_CAP, 0.96, 0.14, MAR, 0.0, "corinthian", cc=MAR_L)
            w1 = CZ + 0.62
            with at(0, x):
                b = 0.66
                with at(0, 0, w1):
                    run(ENT, ENT_C, -b, b, 1)
                for q in (-1, 1):
                    with at(90 * q, q * b):
                        run([(y, w) for y, w in ENT], ENT_C, -w1 if q > 0 else 0.0, 0.0 if q > 0 else w1, 1)
                bx("stone", -b, b, Y_CAP, 14.5, 0, w1 - 0.02, MAR_D, "y")
                bx("stone", -b - 0.06, b + 0.06, 14.38, 14.68, 0, w1 + 0.2, MAR_L, "xXZ")
                corona(-b - 0.3, b + 0.3, w1, True)
                for q in (-1, 1):
                    bx("stone", *sorted((q * (b + 0.1), q * (b + 0.72))), 14.86, Y_ENT - 0.04, 0, w1 + 0.42, MAR_L, "xXZYy")
                bx("stone", -0.72, 0.72, Y_ENT, 16.72, -0.1, w1 - 0.04, MAR, "xXZ")
                bx("stone", -0.82, 0.82, 16.72, 17.0, -0.1, w1 + 0.06, MAR_L, "xXZYy")
                bx("stone", -0.78, 0.78, Y_ENT, Y_ENT + 0.24, -0.1, w1 + 0.03, MAR_L, "xXZY")
                dacian(0, CZ - 0.02, i)
        run(ENT, ENT_C, -W2, W2, 1)
        e = [-W2 - 0.24] + [v for x in COLS for v in (x - 1.0, x + 1.0)] + [W2 + 0.24]
        for a, b in zip(e[2::2], e[3::2]):
            corona(a, b, 0.0, True)
    with at(0, 0, DA):                                            # the attic
        rect("stone", -W2, W2, Y_ENT, Y_ATT, MAR, 0.0)
        run([(Y_ENT, 0.3), (15.5, 0.3), (15.62, 0.12), (15.75, 0.12), (15.8, 0.0)], [MAR, MAR_L, MAR, MAR_L], -W2, W2, 1)
        run([(20.0, 0.0), (20.1, 0.14), (20.3, 0.2), (20.36, 0.46), (20.62, 0.52), (20.72, 0.62), (Y_TOP, 0.66), (Y_TOP, -0.6)], [SOOT, MAR_L, SOOT, MAR_L, MAR_L, MAR_L, MAR_D], -W2, W2, 1)
        bx("stone", -4.46, 4.46, 16.1, 19.9, 0, 0.12, MAR_L, "xXZY")
        rect("stone", -4.3, 4.3, 16.22, 19.78, np.array(MAR) * 0.97, 0.135)
        for i, t in enumerate(TEXT):
            letters(t, 19.5 - i * 0.415, 0.15, 0.0405, (0.50, 0.46, 0.40), "stone")
        for q in (-1, 1):
            for u in (q * 7.2, q * 9.7):
                bx("stone", u - 1.22, u + 1.22, 16.05, 19.85, 0, 0.1, MAR_L, "xXZY")
                relief("stone", u - 1.1, u + 1.1, 16.2, 19.7, 0.1, REL, crowd(u - 1.05, u + 1.05, 16.25, 19.6, seed + int(u * 7), 0.12, 2), 0.2, 0.115)
            for x in (q * 6.0, q * 10.95):
                bx("stone", x - 0.12, x + 0.12, 16.0, 19.95, 0, 0.16, MAR, "xXZ")
        for u in (-4.0, 6.05):                                       # openings of the chamber in the attic
            rect("stone", u - 0.24, u + 0.24, 15.82, 16.12, (0.10, 0.09, 0.09), 0.03)


def short_face(seed):
    with at(0, 0, W2):
        rect("stone", -D2, D2, 0, Y_CAP, MAR, 0)
        for q in (-1, 1):
            pilaster("stone", q * (D2 - 0.5), Y_PED, Y_CAP, 0.9, 0.12, MAR, 0.0, "corinthian", cc=MAR_L)
        run([(3.95, 0.0), (4.0, 0.14), (4.3, 0.18), (Y_PED, 0.12), (Y_PED, 0.0)], MAR_L, -D2, D2, 1)
        relief("stone", -D2 + 1.0, D2 - 1.0, 8.12, 9.05, 0.02, REL, crowd(-2.6, 2.6, 8.12, 9.05, seed, 0.25, gap=0.32), 0.13, 0.085)
        run([(9.05, 0.0), (9.05, 0.16), (9.2, 0.18), (9.2, 0.0)], [MAR_D, MAR_L, MAR_L], -2.6, 2.6)
        run([(8.02, 0.0), (8.02, 0.12), (8.12, 0.14), (8.12, 0.0)], [MAR_D, MAR_L, MAR_L], -2.6, 2.6)
        tondo("stone", 0, 10.7, 1.2, 0.0, REL, caps_horse(-0.35, 9.9, 0.75, 1, 0, 0.2) + caps_horse(0.45, 9.8, 0.75, 1, -0.2, 0.3), 0.2)
        run(ENT, ENT_C, -D2, D2, 1)
        corona(-D2 - 0.24, D2 + 0.24, 0.0, True)
        rect("stone", -DA, DA, Y_ENT, Y_ATT, MAR, 0)
        run([(Y_ENT, 0.3), (15.5, 0.3), (15.62, 0.12), (15.75, 0.12), (15.8, 0.0)], [MAR, MAR_L, MAR, MAR_L], -DA, DA, 1)
        run([(20.0, 0.0), (20.1, 0.14), (20.3, 0.2), (20.36, 0.46), (20.62, 0.52), (20.72, 0.62), (Y_TOP, 0.66), (Y_TOP, -0.6)], [SOOT, MAR_L, SOOT, MAR_L, MAR_L, MAR_L, MAR_D], -DA, DA, 1)
        bx("stone", -2.95, 2.95, 16.0, 19.85, 0, 0.1, MAR_L, "xXZY")
        relief("stone", -2.8, 2.8, 16.15, 19.7, 0.1, REL, crowd(-2.75, 2.75, 16.2, 19.6, seed + 5, 0.35, 2), 0.2, 0.125)


with at(0):
    long_face(100, ("VOTIS X", "VOTIS XX"), True)                      # north, towards the Colosseum
with at(180):
    long_face(200, ("SIC X", "SIC XX"), False)                         # south
with at(90):
    short_face(300)
with at(-90):
    short_face(400)
for q in (-1, 1):                                                    # the Great Trajanic Frieze in the central passage, the imposts
    with at(-90 * q, q * 3.25):
        bx("stone", -2.95, 2.95, 3.4, 7.65, 0, 0.1, MAR_L, "xXZYy")
        relief("stone", -2.8, 2.8, 3.55, 7.5, 0.1, REL, crowd(-2.75, 2.75, 3.6, 7.4, 70 + q, 0.35, 2), 0.2, 0.125)
        bx("stone", -D2 - 0.3, D2 + 0.3, 7.95, 8.2, 0, 0.3, MAR_L, "ZYy"); bx("stone", -D2 - 0.15, D2 + 0.15, 7.72, 7.95, 0, 0.15, MAR_L, "Zy")
        bx("stone", -D2, D2, 0.0, 0.6, 0, 0.14, MAR_D, "xXZY")
    for e in (-1, 1):
        with at(-90 * e, q * SIDE + e * 1.7):
            bx("stone", -D2 - 0.18, D2 + 0.18, 5.32, 5.7, 0, 0.18, MAR_L, "ZYy")
for x, r, ys, na in ((0.0, 3.25, 8.2, 7), (-SIDE, 1.7, 5.7, 5), (SIDE, 1.7, 5.7, 5)):              # coffered vaults
    for i in range(na):
        for j in range(8):
            a0, a1 = (i + 0.16) * math.pi / na, (i + 0.84) * math.pi / na
            z0, z1 = -D2 + 0.25 + j * 0.8875 + 0.1, -D2 + 0.25 + (j + 1) * 0.8875 - 0.1
            for p, q in ((a0, (a0 + a1) / 2), ((a0 + a1) / 2, a1)):
                k = r - 0.05
                add("stone", [(x + k * math.cos(t), ys + k * math.sin(t), z) for t, z in ((p, z0), (q, z0), (q, z1), (p, z1))], np.array(MAR_D) * 0.86, (-math.cos((p + q) / 2), -math.sin((p + q) / 2), 0))
up("stone", [(-W2 + 0.5, Y_TOP, -DA + 0.5), (W2 - 0.5, Y_TOP, -DA + 0.5), (W2 - 0.5, Y_TOP, DA - 0.5), (-W2 + 0.5, Y_TOP, DA - 0.5)], (0.60, 0.57, 0.51))
for a in range(4):                                                   # foundations, base course
    with at(90 * a, 0, 0):
        l, w = (W2, D2) if a % 2 == 0 else (D2, W2)
        with at(0, 0, w):
            for u0, u1 in (((-l, l),) if a % 2 else ((-l, -9.8), (-6.4, -3.25), (3.25, 6.4), (9.8, l))):
                bx("stone", u0, u1, 0.0, 0.55, 0, 0.12, MAR_D, "xXZY")

# ── The paved area, its railing and people ───────────────────────────────────
xs, zs = np.linspace(-16.7, 17.2, 15), np.linspace(-10.1, 9.7, 10)
for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
    for j, (z0, z1) in enumerate(zip(zs, zs[1:])):
        up("suelo", [(x0, 0.03, z0), (x1, 0.03, z0), (x1, 0.03, z1), (x0, 0.03, z1)], np.array(SLAB) * R.uniform(0.90, 1.06))
for a, b, L in A.sides(FENCE):
    with A.side(a, b):
        bx("suelo", -L / 2, L / 2, FOUND, 0.42, -0.4, 0.25, KERB, "zZY")
        bx("suelo", -L / 2 - 0.55, L / 2 + 0.55, FOUND, 0.2, 0.25, 0.6, KERB, "xXZY")
        n = int(L / 0.2)
        for k in range(n + 1):
            u = -L / 2 + L * k / n
            p = k % 12 == 0
            t = 0.05 if p else 0.018
            bx("hierro", u - t, u + t, 0.42, 2.75 if p else 2.6 + 0.0, -0.1 - t, -0.1 + t, IRON, "xXzZ")
        for y in (0.75, 2.2):
            bx("hierro", -L / 2, L / 2, y, y + 0.06, -0.13, -0.07, IRON, "zZYy")
CLO = [(0.86, 0.86, 0.84), (0.75, 0.25, 0.2), (0.25, 0.4, 0.62), (0.88, 0.74, 0.35), (0.2, 0.22, 0.26), (0.45, 0.58, 0.45)]
for i in range(9):                                                    # sitting on the step
    with at(0, R.uniform(-15, 15), 9.7 + 0.42):
        c = CLO[i % 6]
        bx("tela", -0.22, 0.22, 0.42, 0.98, -0.32, -0.08, c, "xXzZY"); bx("tela", -0.2, 0.2, 0.42, 0.58, -0.1, 0.32, (0.25, 0.27, 0.34), "xXZY")
        bx("tela", -0.18, 0.18, 0.2, 0.44, 0.2, 0.32, (0.25, 0.27, 0.34), "xXzZ"); bx("tela", -0.1, 0.1, 0.98, 1.24, -0.28, -0.08, (0.72, 0.54, 0.42), "xXzZY")

if __name__ == "__main__":
    save("Q5786", [(18.3, 10.7), (18.3, -11.1), (-17.8, -11.1), (-17.8, 10.7)], vary=0.16, freq=0.35, join={"tela": "hierro"})
