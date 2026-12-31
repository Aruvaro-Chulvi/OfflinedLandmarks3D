"""
Palacio Real de Madrid (Q171517) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Filippo Juvarra (design 1735, died 1736), Giovanni Battista Sacchetti (built 1738–1755/1764,
died 1764), Ventura Rodríguez, Francesco Sabatini (south-east wing «de San Gil», died 1797); the galleries
closing the Plaza de la Armería by Enrique María Repullés (1890s). Public domain.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 30399 (Q171517) squared to the axes of the building (4.6° from north); the San Gil wing,
  the porticoes, the roofs and the dome from the PNOA orthophoto and the IGN surface model.
- Heights: «Plaza de la Armeria - Palacio Real - Madrid 01.jpg» scaled on the 85.5 m between the corner pavilions
  (13.4 px/m): granite base 10.3 m, giant order to 23.1, cornice 26.1, balustrade 28.7, clock attic 35.1, bell frame
  43.4; IGN: ridges 32–33 m, dome 43, San Gil wing as tall as the palace, porticoes 10–11 m.
- The earlier version drew the San Gil wing as a low gallery, the porticoes 2 m too tall and the dome 9 m too far south.
- West and north: the ground lies about 5 m lower at the foot of the walls (IGN MDT05) and the north terrace drops 7 m more.

Axes (docs/MODEL_SPEC.md): +Y up, the south façade (Plaza de la Armería) faces +Z (heading 184.6°), +X points east.
Origin on the ground at the centroid of the palace block, y = 0 at the level of the Plaza de la Armería.

    python model_sources/Q171517_palacio_real.py   -> models/Q171517/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, balustrade, ball, bx, deck, disc, flat, grow, hip, lat, limb, mould, op, person, recess, rect,  # noqa: E402
                     ring, save, side, sides, slab, up, wall)

GN = np.array((0.80, 0.78, 0.75))          # Guadarrama granite
GW = np.array((0.80, 0.775, 0.73))         # wall between the orders
WH = np.array((0.91, 0.885, 0.83))         # Colmenar stone of the orders
RF = np.array((0.60, 0.57, 0.56))          # weathered slate and lead
LD = np.array((0.60, 0.63, 0.65))
IR = np.array((0.20, 0.20, 0.21))
GL = (0.27, 0.31, 0.34)
SH = (0.88, 0.87, 0.84)                    # white shutters
FND = -15.0
B1, C0, C1, CO, BAL = 10.3, 10.9, 23.1, 26.1, 28.7
PAL = [(-65.1, -65.1), (-41.6, -65.1), (-41.6, -59.7), (-16.8, -59.7), (-16.8, -65.1), (16.1, -65.1), (16.1, -59.7), (40.9, -59.7),
       (40.9, -65.1), (64.5, -65.1), (64.5, -39.6), (58.2, -39.6), (58.2, 41.7), (64.9, 41.7), (64.9, 63.9), (42.8, 63.9),
       (42.8, 62.9), (-42.7, 62.9), (-42.7, 63.9), (-65.0, 63.9), (-65.0, 42.2), (-58.2, 42.2), (-58.2, -39.1), (-65.1, -39.1)]
GIL = [(60.5, 63.9), (82.0, 63.9), (82.0, 114.0), (60.5, 114.0), (60.5, 78.0), (55.0, 78.0), (55.0, 63.9)]
CX = (-25.8, 25.4, -29.7, 21.3)            # Patio del Príncipe
SB = (-32.4, 32.0, -36.4, 27.9)            # the set-back walls above its terrace


# ── Pieces (local u, y, w) ───────────────────────────────────────────────────
def frame(u, w, y0, y1, z, t=0.26, d=0.16, sill=True, c=WH):
    h = w / 2
    bx("marmol", u - h - t, u - h, y0, y1 + t, z, z + d, c, "xXZ"); bx("marmol", u + h, u + h + t, y0, y1 + t, z, z + d, c, "xXZ"); bx("marmol", u - h, u + h, y1, y1 + t, z, z + d, c, "Zy")
    if sill:
        bx("marmol", u - h - t - 0.08, u + h + t + 0.08, y0 - 0.22, y0, z, z + d + 0.08, c, "xXZYy")


def rail(u0, u1, y, w, h=1.0):
    for a in (y + 0.08, y + h - 0.09):
        rect("hierro", u0, u1, a, a + 0.09, IR, w)
    n = max(2, int((u1 - u0) / 0.45))
    for k in range(n + 1):
        u = u0 + (u1 - u0) * k / n; rect("hierro", u - 0.035, u + 0.035, y, y + h, IR, w)


def bay(u, k, low=0.0, blind=False, z=0.0, door=False):
    """One window axis from the ground to the cornice."""
    if low < -3:
        rect("glass", u - 0.75, u + 0.75, -1.9, 0.1, GL, z + 0.05); frame(u, 1.5, -1.9, 0.1, z, 0.2, 0.1, False, GN * 1.06)
    elif not door:
        rect("hierro", u - 0.65, u + 0.65, 0.5, 1.35, IR, z + 0.05)
    if door:
        arch_door(u, z)
    else:
        rect("glass" if k % 3 else "madera", u - 0.75, u + 0.75, 2.5, 5.5, GL if k % 3 else SH, z + 0.05); frame(u, 1.5, 2.5, 5.5, z, 0.3, 0.2, True, WH * 0.97)
        rect("marmol", u - 1.2, u + 1.2, 5.85, 6.05, WH, z + 0.3); up("marmol", [(u - 1.2, 6.05, z), (u + 1.2, 6.05, z), (u + 1.2, 6.05, z + 0.3), (u - 1.2, 6.05, z + 0.3)], WH)
        for q in (-0.38, 0.38):
            rect("madera", u + q - 0.04, u + q + 0.04, 2.5, 5.5, SH, z + 0.07)
        rect("madera", u - 0.75, u + 0.75, 4.5, 4.58, SH, z + 0.07)
        rect("glass", u - 0.65, u + 0.65, 7.5, 8.45, GL, z + 0.05); frame(u, 1.3, 7.5, 8.45, z, 0.16, 0.1, False, GN * 1.05)
    a = op(u, 1.9, C0, 15.0, 0); b = op(u, 1.35, 20.0, 22.0, 0)
    recess("marmol", a, 0.45, WH * 0.95, GL if k % 4 == 1 else SH, z, 1, True, "glass" if k % 4 == 1 else "madera"); recess("marmol", b, 0.4, WH * 0.95, GL, z, 1, True, "glass")
    rect("madera", u - 0.05, u + 0.05, C0, 15.0, np.array(SH) * 0.9, z - 0.41); rect("glass", u - 0.85, u + 0.85, 13.6, 14.8, GL, z - 0.40); rect("madera", u - 0.06, u + 0.06, 13.6, 14.8, SH, z - 0.36)
    frame(u, 1.9, C0, 15.0, z, 0.36, 0.22, False); frame(u, 1.35, 20.0, 22.0, z, 0.3, 0.14)
    if k % 2:
        P = [(u - 1.75, 15.75), (u + 1.75, 15.75), (u + 1.75, 16.0), (u, 16.95), (u - 1.75, 16.0)]
    else:
        P = [(u - 1.75, 15.75)] + [(u + 1.75 * math.sin(t), 15.95 + 0.85 * math.cos(t) ** 0.8) for t in np.linspace(math.pi / 2 - 0.02, -math.pi / 2 + 0.02, 8)]
        P = [(u - 1.75, 15.75), (u + 1.75, 15.75)] + P[1:]
    slab("marmol", P, z, z + 0.55, WH, back=False); ball("marmol", u, 16.15, z + 0.55, 0.26, WH * 0.95, 5, (1.3, 0.9, 0.5))
    rect("marmol", u - 0.85, u + 0.85, 17.75, 18.5, GW * 0.9 if k % 5 else GL, z + 0.05); frame(u, 1.7, 17.75, 18.5, z, 0.2, 0.13, False)
    bx("marmol", u - 1.6, u + 1.6, B1 + 0.35, C0 - 0.02, z, z + 0.85, WH, "xXZYy"); rail(u - 1.55, u + 1.55, C0, z + 0.8); rail(u - 0.7, u + 0.7, 19.9, z + 0.25, 0.75)
    return [a, b]


def arch_door(u, z, w=3.0):
    o = op(u, w, 0, 8.6, w / 2)
    recess("sillares", o, 0.5, GN, SH, z, 1, True, "madera") if False else None
    T = np.linspace(0, math.pi, 11); r = w / 2; y = 7.0
    flat("madera", [(u - r, 0), (u + r, 0)] + [(u + r * math.cos(t), y + r * math.sin(t)) for t in T], np.array(SH) * 0.97, z + 0.06)
    flat("hierro", [(u + (r - 0.15) * math.cos(t), y + 0.1 + (r - 0.15) * math.sin(t)) for t in T], (0.42, 0.42, 0.42), z + 0.11)
    for t in T[1:-1:2]:
        limb("madera", (u, y + 0.1, z + 0.13), (u + (r - 0.15) * math.cos(t), y + 0.1 + (r - 0.15) * math.sin(t), z + 0.13), 0.05, 0.05, SH, 3)
    ring_half(u, y, r, r + 0.45, z)
    for q in (-1, 1):
        a, b = sorted((u + q * r, u + q * (r + 0.45))); bx("sillares", a, b, 0, y, z, z + 0.2, GN * 1.06, "xXZ")
    for v in (0.9, 3.6, 6.6):
        rect("madera", u - r, u + r, v, v + 0.1, np.array(SH) * 0.86, z + 0.09)
    rect("madera", u - 0.06, u + 0.06, 0, y, np.array(SH) * 0.75, z + 0.09)


def ring_half(u, y, r0, r1, z):
    from archkit import strip
    T = np.linspace(0, math.pi, 11)
    strip("sillares", [(u + r0 * math.cos(t), y + r0 * math.sin(t)) for t in T], [(u + r1 * math.cos(t), y + r1 * math.sin(t)) for t in T], GN * 1.06, z + 0.2)


def col(u, z=0.0, r=0.78, y0=C0, y1=C1):
    """Giant engaged column with an Ionic capital."""
    bx("marmol", u - 1.05, u + 1.05, B1 + 0.35, y0 + 0.35, z, z + 1.75, WH, "xXZY")
    lat("marmol", [(1.0, y0 + 0.35), (1.0, y0 + 0.6), (0.82, y0 + 0.8), (r, y0 + 1.0), (r, y0 + 4.5), (r * 0.86, y1 - 1.15)], WH, 12, u, z + 0.72)
    bx("marmol", u - 0.8, u + 0.8, y1 - 1.15, y1 - 0.65, z, z + 1.5, WH * 1.02, "xXZy"); bx("marmol", u - 0.98, u + 0.98, y1 - 0.3, y1, z, z + 1.65, WH, "xXZy"); bx("marmol", u - 0.75, u + 0.75, y1 - 0.65, y1 - 0.3, z, z + 1.45, WH * 0.96, "xXZ")
    for q in (-1, 1):
        disc("marmol", u + q * 0.76, y1 - 0.72, 0.36, WH * 1.03, z + 1.56, 8)


def pil(u, z=0.0):
    bx("marmol", u - 0.95, u + 0.95, B1 + 0.35, C0 + 0.9, z, z + 0.6, WH, "xXZY"); bx("marmol", u - 0.76, u + 0.76, C0 + 0.9, C1 - 0.75, z, z + 0.42, WH, "xXZ")
    bx("marmol", u - 0.92, u + 0.92, C1 - 0.75, C1, z, z + 0.62, WH * 1.02, "xXZy")


def urn(u, w, y=BAL):
    bx("marmol", u - 0.5, u + 0.5, y, y + 0.45, w - 0.5, w + 0.5, WH)
    lat("marmol", [(0.3, 0), (0.22, 0.25), (0.5, 0.75), (0.55, 1.2), (0.3, 1.45), (0.36, 1.6), (0.0, 1.95)], WH * 1.02, 8, u, w, y + 0.45)


def shield(u, y, w, s=1.0):
    """Royal arms with crown and trophies."""
    T = np.linspace(0, 2 * math.pi, 15)[:-1]
    slab("marmol", [(u + 1.15 * s * math.cos(t), y + 1.4 * s * math.sin(t)) for t in T], w - 0.25, w + 0.2, WH, back=True); ball("marmol", u, y, w + 0.2, 0.7 * s, WH * 1.03, 8, (1, 1.25, 0.4))
    lat("marmol", [(0.55 * s, 0), (0.75 * s, 0.3 * s), (0.4 * s, 0.75 * s), (0, 0.8 * s)], WH * 1.03, 8, u, w, y + 1.35 * s)
    for q in (-1, 1):
        limb("marmol", (u + q * 1.0 * s, y + 0.8 * s, w), (u + q * 1.9 * s, y - 1.2 * s, w), 0.32 * s, 0.4 * s, WH, 6)


def front(L, kind, low=0.0, doors=(), top=True, skip=lambda u: False, z=0.0):
    """kind: 'c' giant columns, 'p' pilasters with a column at each end, 'q' only pilasters, 's' a short return."""
    h = L / 2
    if kind == "s" or L < 4:
        rect("sillares", -h, h, FND, B1, GN, z); rect("marmol", -h, h, B1, C1, GW, z); rustic(-h, h, low, z)
        if L > 5:
            rect("glass", -0.8, 0.8, C0 + 0.5, 15.0, GL, z + 0.05); frame(0, 1.6, C0 + 0.5, 15.0, z); rect("glass", -0.7, 0.7, 20, 22, GL, z + 0.05); frame(0, 1.4, 20, 22, z); rect("glass", -0.7, 0.7, 2.5, 5.5, GL, z + 0.05); frame(0, 1.4, 2.5, 5.5, z)
        bal(-h, h, z, [])
        return []
    e = 1.25; n = max(1, round((L - 2 * e) / 5.8)); S = [-h + e + k * (L - 2 * e) / n for k in range(n + 1)]
    us = [(a + b) / 2 for a, b in zip(S, S[1:])]
    al = []
    for k, u in enumerate(us):
        if not skip(u):
            al += bay(u, k + (n % 2), low, z=z, door=k in doors)
    rect("sillares", -h, h, FND, B1, GN, z); rustic(-h, h, low, z, [(us[k] - 2.0, us[k] + 2.0) for k in doors])
    wall("marmol", -h, h, B1, 17.0, GW, z, [o for o in al if o[2] < 15]); wall("marmol", -h, h, 17.0, C1, GW, z, [o for o in al if o[2] > 15])
    for y in (17.2, 19.2):
        rect("marmol", -h, h, y, y + 0.22, WH, z + 0.06)
    for k, u in enumerate(S):
        if skip(u):
            continue
        if kind == "c" or (kind == "p" and k in (0, n)):
            col(u, z)
        else:
            pil(u, z)
    bal(-h, h, z, S)
    return us


def rustic(u0, u1, low, z, gaps=()):
    e = [u0] + sorted(x for g in gaps for x in g) + [u1]
    for y in np.arange(-3.6 if low < -3 else 1.6, 9.6, 1.0):
        for a, b in zip(e[::2], e[1::2]):
            rect("sillares", a, b, y, y + 0.08, GN * 0.76, z + 0.02)
    if low < -3:
        bx("sillares", u0, u1, 0.45, 0.8, z, z + 0.2, GN * 1.06, "ZYy")


def bal(u0, u1, z, S):
    """Parapet: plinth with its small vents, balusters between pedestals over the supports."""
    rect("marmol", u0, u1, CO, 27.2, WH * 0.97, z - 0.1); add("marmol", [(u1, CO, z - 0.7), (u0, CO, z - 0.7), (u0, 27.2, z - 0.7), (u1, 27.2, z - 0.7)], WH, (0, 0, -1)); up("marmol", [(u0, 27.2, z - 0.7), (u1, 27.2, z - 0.7), (u1, 27.2, z - 0.1), (u0, 27.2, z - 0.1)], WH)
    P = [u0 + 0.6] + [u for u in S if u0 + 1.6 < u < u1 - 1.6] + [u1 - 0.6]
    for u in P:
        bx("marmol", u - 0.6, u + 0.6, CO, BAL + 0.02, z - 0.8, z + 0.02, WH, "xXzZY")
    for a, b in zip(P, P[1:]):
        if b - a > 1.6:
            balustrade("marmol", a + 0.6, b - 0.6, 27.2, 1.5, WH, z - 0.15, 0.62, 0.42); rect("hierro", (a + b) / 2 - 0.7, (a + b) / 2 + 0.7, 26.5, 26.85, IR, z - 0.05)


# ── The palace block ─────────────────────────────────────────────────────────
for a, b, L in sides(PAL):
    mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    n, w, e, s = mz < -55 and a[1] == b[1], mx < -55 and a[0] == b[0], mx > 55 and a[0] == b[0], mz > 60 and a[1] == b[1]
    low = -5 if n or w or mz < -45 else 0.0
    with side(a, b):
        if s and L > 60:                                     # south: 1 + 5 bays, three doors between columns, 5 + 1 bays
            for x0, x1 in ((-42.75, -10.2), (10.2, 42.75)):
                with at(0, (x0 + x1) / 2):
                    us = front(x1 - x0, "p", doors=(2,) if x0 < 0 else (3,))
                    for k in range(1, 6):
                        urn(-16.275 + 1.25 + k * 5.01, -0.4)
        elif L > 60:                                         # west and east: a central body with four columns
            for x0, x1, k in ((-L / 2, -9.6, "q"), (-9.6, 9.6, "m"), (9.6, L / 2, "q")):
                with at(0, (x0 + x1) / 2):
                    if k == "q":
                        front(x1 - x0, "q", low)
                    else:
                        front(19.2, "c", low, z=0.6, doors=(1,) if e else ())
                        shield(0, BAL + 0.9, 0.2, 1.3); bx("marmol", -9.4, 9.4, B1 - 0.2, C0, 0.6, 2.1, WH, "xXZYy"); balustrade("marmol", -9.3, 9.3, C0, 1.0, WH, 2.05, 0.5, 0.3)
                        for q in (-1, 1):
                            bx("sillares", q * 9.6 - 0.015, q * 9.6 + 0.015, FND, B1, -0.4, 0.6, GN, "xX"); bx("marmol", q * 9.6 - 0.015, q * 9.6 + 0.015, B1, BAL, -0.4, 0.6, GW, "xX")
        elif L > 20:
            sk = (lambda u: u > 1.5) if s and mx > 0 else (lambda u: False)
            front(L, "c" if n or s or w or e else "q", low, skip=sk)
            if L < 27 and (n or s and mx < 0):
                bx("marmol", -2.6, 2.6, CO, BAL + 0.3, -1.0, 0.1, WH); shield(0, BAL + 1.6, -0.4, 1.0)
            if n and L > 27:                                  # the chapel front: arms above
                bx("marmol", -5.5, 5.5, CO, BAL + 0.1, -1.0, 0.1, WH)
        else:
            front(L, "s", low)
for x, z, a in ((-64.4, 63.2, 45), (-64.4, -64.4, 135), (63.8, -64.4, -135), (64.2, 63.2, 0), (-42.4, 63.3, 0), (43.4, 63.3, 0), (-41.9, -64.4, 180), (41.2, -64.4, 180)):
    if x < 60 or z < 0:
        person("marmol", x, BAL, z, 2.6, WH, a); person("marmol", x + 0.9 * math.sin(math.radians(a)), B1 + 0.6, z + 1.0 * math.cos(math.radians(a)), 3.0, WH, a)


def entabl(P):
    mould("sillares", P, [(0.0, 9.2), (0.12, 9.25), (0.12, 9.5), (0.0, 9.55)], GN * 1.05)
    mould("marmol", P, [(0.0, B1 - 0.45), (0.45, B1 - 0.1), (0.7, B1), (0.7, B1 + 0.35), (0.0, B1 + 0.42)], WH)
    mould("marmol", P, [(0.0, C1), (0.55, C1), (0.6, 23.9), (0.45, 23.95), (0.45, 24.9), (0.75, 25.0), (0.85, 25.3), (1.5, 25.5), (1.6, 26.0), (1.6, CO), (-0.9, CO + 0.05)], WH)


entabl(PAL)
R = grow(PAL, -0.75)
deck("lead", R, 27.0, RF * 0.95, [[(SB[0], SB[2]), (SB[1], SB[2]), (SB[1], 45.5), (SB[0], 45.5)]])


def plane(P, c, mat="pizarra"):
    a, b, d = (np.array(P[i], float) for i in (0, 1, 2)); n = np.cross(b - a, d - a); add(mat, P, c, n if n[1] > 0 else -n)


def seams(p0, p1, q0, q1, st=1.9):
    p0, p1, q0, q1 = (np.array(v, float) for v in (p0, p1, q0, q1)); n = int(np.linalg.norm(p1 - p0) / st)
    for k in range(1, n):
        a, b = p0 + (p1 - p0) * k / n, q0 + (q1 - q0) * k / n; a[1] += 0.02; b[1] += 0.02; limb("lead", a, b, 0.06, 0.06, RF * 1.12, 3)


# roofs of the four wings, with the corner pavilions and the chapel body hipped on them
yr, ye = 32.6, 27.05
xw, xe, zn, zs = -45.8, 44.8, -49.5, 54.0
O = [(-57.4, ye, -58.8), (57.4, ye, -58.8), (57.4, ye, 62.1), (-57.4, ye, 62.1)]; K = [(xw, yr, zn), (xe, yr, zn), (xe, yr, zs), (xw, yr, zs)]
I = [(SB[0] - 0.6, 27.6, SB[2] - 0.6), (SB[1] + 0.6, 27.6, SB[2] - 0.6), (SB[1] + 0.6, 27.6, 46.0), (SB[0] - 0.6, 27.6, 46.0)]
for i in range(4):
    j = (i + 1) % 4; c = RF * (0.97 + 0.03 * i)
    plane([O[i], O[j], K[j], K[i]], c); plane([I[i], I[j], K[j], K[i]], c * 1.03); seams(O[i], O[j], K[i], K[j]); seams(I[i], I[j], K[i], K[j])
for x0, x1, z0, z1 in ((-64.3, -42.4, -64.3, -40.0), (41.7, 63.7, -64.3, -40.4), (-64.2, -42.4, 43.0, 63.1), (42.8, 64.1, 42.5, 63.1), (-16.0, 15.3, -64.3, -45.0)):
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    hip("pizarra", P if x1 - x0 >= z1 - z0 else P[1:] + P[:1], ye, 5.6, RF * 1.02, ((min(x1 - x0, z1 - z0)) / 2 - 0.5,) * 2)
rs = np.random.default_rng(5)
for x, z in [(xw + d, z) for z in range(-34, 44, 6) for d in (0.0, 7.0)] + [(xe + d, z) for z in range(-34, 44, 6) for d in (0.0, -7.0)] + [(x, zn + 1.5) for x in range(-36, 40, 9) if abs(x) > 10] + [(x, zs - 2) for x in range(-34, 40, 9) if abs(x) > 9]:
    x += rs.uniform(-1.5, 1.5); z += rs.uniform(-1.5, 1.5); h = 33.6 + rs.uniform(-0.3, 0.7)
    bx("ladrillo", x - 0.5, x + 0.5, 29.0, h, z - 0.9, z + 0.9, (0.72, 0.64, 0.58)); bx("hierro", x - 0.35, x + 0.35, h, h + 0.35, z - 0.7, z + 0.7, IR * 1.5)
for x, z, w, d in ((-51, 5, 1.6, 2.2), (-51, -22, 1.6, 2.2), (39, 14, 1.8, 1.8), (50, 24, 1.6, 2.2), (50, -12, 1.6, 2.2), (-39, 22, 1.8, 2.4)):
    bx("glass", x - w, x + w, 29.0, 31.6, z - d, z + d, (0.50, 0.58, 0.60))

# between the south wing and the court: flat lead and the three hipped roofs of the staircases and the hall
deck("lead", [(SB[0] - 0.3, SB[3]), (SB[1] + 0.3, SB[3]), (SB[1] + 0.3, 46.2), (SB[0] - 0.3, 46.2)], 23.6, RF)
for x0, x1, z0, z1, h in ((-31.6, -10.5, 29.0, 44.0, 4.2), (-8.2, 8.6, 28.5, 45.0, 4.6), (10.9, 31.4, 29.0, 44.0, 4.2)):
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    for a, b, L in sides(P):
        with side(a, b):
            rect("plaster", -L / 2, L / 2, 23.6, 25.4, WH * 0.95)
            for u in np.arange(-L / 2 + 1.6, L / 2 - 1, 2.6):
                rect("glass", u - 0.7, u + 0.7, 24.1, 25.0, GL, 0.05)
    hip("pizarra", grow(P, 0.4), 25.4, h, RF * 1.03, (7.0, 7.0))
for x, q in ((SB[0] - 0.3, 1), (SB[1] + 0.3, -1)):
    add("plaster", [(x, 23.6, SB[3]), (x, 23.6, 46.2), (x, 27.7, 46.2), (x, 27.7, SB[3])], WH * 0.93, (q, 0, 0))
add("plaster", [(SB[0] - 0.3, 23.6, 46.15), (SB[1] + 0.3, 23.6, 46.15), (SB[1] + 0.3, 27.7, 46.15), (SB[0] - 0.3, 27.7, 46.15)], WH * 0.93, (0, 0, -1))

# ── Patio del Príncipe ───────────────────────────────────────────────────────
Q = [(CX[0], CX[2]), (CX[1], CX[2]), (CX[1], CX[3]), (CX[0], CX[3])]
for a, b, L in sides(Q):
    with side(b, a):
        n = 9; p = (L - 2.4) / n; us = [-L / 2 + 1.2 + (k + 0.5) * p for k in range(n)]
        A_ = [op(u, 3.4, 0, 7.6, 1.7) for u in us]; B_ = [op(u, 2.6, 11.0, 15.4, 1.3) for u in us]
        wall("sillares", -L / 2, L / 2, 0, 9.6, GN, 0, A_); wall("marmol", -L / 2, L / 2, 9.6, 17.0, GW, 0, B_)
        for o in A_:
            recess("sillares", o, 1.4, GN * 0.88, (0.30, 0.29, 0.28), 0, 1, True)
        for o in B_:
            recess("marmol", o, 0.6, WH * 0.92, GL, 0, 1, True, "glass"); rect("madera", o[0] - 0.05, o[0] + 0.05, 11, 15.3, SH, -0.55); rect("madera", o[0] - 1.3, o[0] + 1.3, 13.9, 14.0, SH, -0.55)
        for k in range(n + 1):
            u = -L / 2 + 1.2 + k * p; bx("sillares", u - 0.65, u + 0.65, 0, 9.0, 0, 0.3, GN * 1.04, "xXZ")
            lat("marmol", [(0.7, 10.0), (0.7, 10.5), (0.52, 10.7), (0.46, 16.0), (0.7, 16.3), (0.7, 16.8)], WH, 9, u, 0.2)
            bx("marmol", u - 0.45, u + 0.45, 18.0, 19.5, -0.7, 0.05, WH, "xXzZY")
            if k < n:
                balustrade("marmol", u + 0.45, u + p - 0.45, 18.0, 1.4, WH, -0.1, 0.7, 0.4)
for y0, y1, d in ((9.0, 9.35, 0.45), (9.35, 9.9, 0.75), (16.8, 17.4, 0.5), (17.4, 18.02, 1.0)):
    q = grow(Q, -d); mat = "sillares" if y0 < 9.2 else "marmol"
    for a, b, L in sides(q):
        with side(b, a):
            rect(mat, -L / 2, L / 2, y0, y1, WH); add(mat, [(-L / 2 - d, y0, -d), (L / 2 + d, y0, -d), (L / 2, y0, 0), (-L / 2, y0, 0)], WH * 0.93, (0, -1, 0)); add(mat, [(-L / 2 - d, y1, -d), (L / 2 + d, y1, -d), (L / 2, y1, 0), (-L / 2, y1, 0)], WH, (0, 1, 0))
S_ = [(SB[0], SB[2]), (SB[1], SB[2]), (SB[1], SB[3]), (SB[0], SB[3])]
deck("suelo", S_, 18.0, (0.80, 0.76, 0.69), [Q]); deck("empedrado", Q, 0.06, (0.80, 0.76, 0.69))
for a, b, L in sides(S_):
    with side(b, a):
        t = 25.4 if a[1] == b[1] == SB[3] else 27.7
        rect("marmol", -L / 2, L / 2, 18.0, t, WH * 0.96); bx("marmol", -L / 2, L / 2, t - 0.6, t, 0, 0.6, WH, "ZYy")
        for k in range(11):
            u = (k - 5) * L / 11.5; rect("glass", u - 0.75, u + 0.75, 19.4, 22.4, GL, 0.05); frame(u, 1.5, 19.4, 22.4, 0, 0.25, 0.14)
            bx("marmol", u + L / 23 - 0.5, u + L / 23 + 0.5, 18.0, t - 0.6, 0, 0.25, WH, "xXZ") if k < 10 else None

# ── South front: doors, balcony, clock attic and bell frame ──────────────────
with at(0, 0.05, 62.9):
    X = (-8.95, -3.0, 3.0, 8.95)
    al = []
    for k, u in enumerate((-5.95, 0, 5.95)):
        al += [op(u, 2.2, C0, 16.6, 1.1), op(u, 1.35, 20.0, 22.0, 0)] if k != 1 else [op(u, 2.2, C0, 16.6, 1.1)]
        arch_door(u, 0.0, 3.8 if k == 1 else 3.2)
    rect("sillares", -10.2, 10.2, FND, B1, GN); rustic(-10.2, 10.2, 0, 0, [(-9.9, 9.9)])
    wall("marmol", -10.2, 10.2, B1, 17.4, GW, 0, [o for o in al if o[2] < 15]); wall("marmol", -10.2, 10.2, 17.4, C1, GW, 0, [o for o in al if o[2] > 15])
    for o in al:
        recess("marmol", o, 0.45, WH * 0.95, SH if o[2] < 15 else GL, 0, 1, True, "madera" if o[2] < 15 else "glass")
        frame(o[0], o[1], o[2], o[3] if o[2] > 15 else 15.5, 0, 0.32, 0.18, False)
        if o[2] < 15:
            rect("glass", o[0] - 0.8, o[0] + 0.8, 13.0, 14.6, GL, -0.4)
    shield(0, 20.2, 0.5, 1.25); [bx("marmol", q * 5.95 - 0.9, q * 5.95 + 0.9, 17.6, 18.6, 0, 0.15, WH) for q in (-1, 1)]
    for u in X:
        col(u)
        lat("sillares", [(1.0, FND), (1.0, 0.8), (0.72, 1.0), (0.66, 8.6), (0.95, 9.0), (0.95, 9.4)], GN * 1.04, 12, u, 1.9)
    bx("marmol", -10.3, 10.3, 9.4, C0, 0, 3.0, WH, "xXZYy"); balustrade("marmol", -10.2, 10.2, C0, 1.05, WH, 2.95, 0.5, 0.3)
    for u in X:
        bx("marmol", u - 0.5, u + 0.5, C0, C0 + 1.1, 2.55, 3.0, WH)
    mould("marmol", [(-10.2, -2.0), (10.2, -2.0), (10.2, 0.0), (-10.2, 0.0)], [(0.9, C1), (1.0, 23.9), (0.9, 23.95), (0.9, 24.9), (1.3, 25.0), (2.0, 25.5), (2.1, 26.0), (2.1, CO), (0.0, CO + 0.1)], WH)
    # attic
    bx("marmol", -9.7, 9.7, CO, 33.0, -6.5, 0.5, GW * 1.03, "xXzZY")
    mould("marmol", [(-9.7, -6.5), (9.7, -6.5), (9.7, 0.5), (-9.7, 0.5)], [(0.0, 32.2), (0.25, 32.4), (0.7, 32.8), (0.75, 33.3), (-0.4, 33.35)], WH, top=RF)
    for u in (-9.0, -3.1, 3.1, 9.0):
        bx("marmol", u - 0.75, u + 0.75, CO, 32.3, 0.5, 0.95, WH, "xXZ"); person("marmol", u, 27.4, 1.35, 3.0, WH * 1.02, 0); bx("marmol", u - 0.6, u + 0.6, CO, 27.4, 0.9, 1.9, WH)
        bx("marmol", u - 0.55, u + 0.55, 33.3, 35.15, -0.5, 0.6, WH); urn(u, 0.05, 35.1)
    for a, b in ((-8.45, -3.65), (3.65, 8.45)):
        balustrade("marmol", a, b, 33.35, 1.75, WH, 0.35, 0.5, 0.36); m = (a + b) / 2
        rect("marmol", m - 1.9, m + 1.9, 27.4, 31.8, GW * 0.92, 0.55)
        for t in np.linspace(0.25, math.pi - 0.25, 8):        # sunburst reliefs
            limb("marmol", (m, 27.8, 0.6), (m + 1.75 * math.cos(t), 27.8 + 3.6 * math.sin(t), 0.65), 0.08, 0.26, WH, 4)
    bx("marmol", -2.35, 2.35, 27.0, 32.3, 0.5, 0.75, WH, "xXZ")
    disc("marmol", 0, 30.4, 1.75, (0.93, 0.90, 0.83), 0.85, 24); ring("marmol", 0, 30.4, 1.7, 2.05, WH, 0.98, 24); ring("gilt", 0, 30.4, 1.15, 1.5, (0.80, 0.68, 0.42), 0.9, 24)
    limb("hierro", (0, 30.4, 0.98), (0.1, 31.5, 0.98), 0.07, 0.03, IR, 3); limb("hierro", (0, 30.4, 0.98), (-0.05, 29.6, 0.98), 0.08, 0.04, IR, 3)
    slab("marmol", [(-3.0, 33.3), (3.0, 33.3), (2.4, 35.4), (1.5, 36.7), (0, 37.2), (-1.5, 36.7), (-2.4, 35.4)], -1.2, 0.4, WH); shield(0, 34.9, 0.6, 1.0)
    for a in range(4):
        with at(90 * a + 45, 0, -0.4):
            P = [(0, 37.0, 1.35), (0, 39.4, 1.25), (0, 40.4, 0.8), (0, 41.0, 0.15)]
            for p, q in zip(P, P[1:]):
                limb("hierro", p, q, 0.1, 0.08, IR, 4)
            limb("hierro", (0, 38.0, 1.3), (0, 38.7, 1.75), 0.06, 0.05, IR, 3)
    lat("hierro", [(1.35, 39.2), (1.35, 39.4), (1.2, 39.4)], IR, 12, 0, -0.4); lat("bronce", [(0.62, 37.6), (0.45, 38.0), (0.34, 38.7), (0.0, 39.0)], (0.45, 0.40, 0.30), 10, 0, -0.4)
    lat("hierro", [(0.25, 41.0), (0.4, 41.3), (0.12, 41.6), (0.06, 43.4), (0, 43.4)], IR, 6, 0, -0.4); rect("hierro", -0.6, 0.6, 42.6, 42.72, IR, -0.38); ball("gilt", 0, 41.9, -0.4, 0.2, (0.8, 0.65, 0.35), 6)
    for u in (-9.0, 9.0):
        limb("steel", (u, 37.0, -0.6), (u, 45.2, -0.6), 0.09, 0.05, (0.88, 0.88, 0.88), 5)
    for y0, y1, c in ((44.55, 45.0, (0.76, 0.2, 0.18)), (43.65, 44.55, (0.88, 0.72, 0.3)), (43.2, 43.65, (0.76, 0.2, 0.18))):
        rect("tela", -11.6, -9.05, y0, y1, c, -0.56); add("tela", [(-11.6, y0, -0.64), (-9.05, y0, -0.64), (-9.05, y1, -0.64), (-11.6, y1, -0.64)], c, (0, 0, -1))
    for q in (-1, 1):
        for u in (14.2, 17.8, 38.0):
            lat("sillares", [(0.55, 0), (0.55, 0.3), (0.42, 0.4), (0.42, 2.0), (0.55, 2.15), (0.2, 2.6), (0, 2.6)], GN * 1.04, 8, q * u, 2.4)

# ── Royal chapel dome ────────────────────────────────────────────────────────
with at(180, -0.3, -54.0):
    P = [(8.2 * math.cos(t), 8.2 * math.sin(t)) for t in np.linspace(math.pi / 8, 2 * math.pi + math.pi / 8, 9)[:-1]]
    for a, b, L in sides(P):
        with side(a, b):
            rect("marmol", -L / 2, L / 2, 28.0, 34.6, WH * 0.97); recess("marmol", op(0, 2.3, 30.4, 33.8, 1.15), 0.02, WH, GL, 0.05, 1, True, "glass"); [bx("marmol", q * (L / 2 - 0.5) - 0.45, q * (L / 2 - 0.5) + 0.45, 28, 34.6, 0, 0.25, WH, "xXZ") for q in (-1, 1)]
    mould("marmol", P, [(0.2, 34.4), (0.4, 34.6), (0.9, 35.0), (0.9, 35.4), (-0.6, 35.5)], WH, top=RF)
    for x, z in P:
        lat("marmol", [(0.4, 35.4), (0.3, 35.8), (0.45, 36.4), (0.1, 37.2), (0, 37.2)], WH, 6, x * 0.98, z * 0.98)
    t = np.linspace(0, math.pi / 2 - 0.2, 9)
    lat("lead", [(7.5 * math.cos(a), 35.5 + 7.4 * math.sin(a)) for a in t], np.array((0.47, 0.52, 0.57)), 24)
    for k in range(8):
        with at(45 * k + 22.5):
            for a, b in zip(t, t[1:]):
                limb("lead", (0, 35.5 + 7.45 * math.sin(a), 7.55 * math.cos(a)), (0, 35.5 + 7.45 * math.sin(b), 7.55 * math.cos(b)), 0.24, 0.24, LD * 1.2, 4)
    lat("marmol", [(1.9, 42.5), (1.9, 43.0), (1.3, 43.2), (1.2, 45.2), (1.6, 45.4), (1.5, 45.6), (0.7, 46.4), (0.25, 47.0)], WH, 10); ball("gilt", 0, 47.5, 0, 0.62, (0.90, 0.70, 0.32), 10)
    limb("hierro", (0, 48.0, 0), (0, 50.6, 0), 0.08, 0.06, IR, 4); limb("hierro", (-0.7, 49.7, 0), (0.7, 49.7, 0), 0.07, 0.07, IR, 4)
    with at(0, 0, 8.6):                                       # the arms on the garden side
        slab("marmol", [(-4.2, 28.5), (4.2, 28.5), (4.0, 32.0), (2.4, 34.2), (0, 35.6), (-2.4, 34.2), (-4.0, 32.0)], -1.2, 0.3, WH); shield(0, 32.0, 0.5, 1.5)

# ── San Gil wing (Sabatini), as tall as the palace ───────────────────────────
for a, b, L in sides(GIL):
    if a[1] == b[1] == 63.9:
        with side(a, b):                                     # only the end past the corner pavilion is seen
            front(L, "s") if L < 8 else (rect("sillares", -L / 2, L / 2, FND, B1, GN), rect("marmol", -L / 2, L / 2, B1, C1, GW), bal(-L / 2, L / 2, 0, []))
        continue
    with side(a, b):
        front(L, "q" if L > 30 else "c" if L > 12 else "s")
        if L > 45:
            shield(0, BAL + 1.4, -0.4, 1.2)
entabl(GIL)
deck("lead", grow(GIL, -0.75), 27.0, RF)
hip("pizarra", [(81.0, 64.5), (81.0, 113.2), (61.4, 113.2), (61.4, 64.5)], 27.05, 4.8, RF, (9.0, 9.0)); hip("pizarra", [(55.8, 65.0), (70.0, 65.0), (70.0, 77.2), (55.8, 77.2)], 27.05, 3.6, RF * 1.03, (6.0, 1.0))
for x, z in ((68, 82), (74, 90), (69, 98), (74, 106)):
    bx("ladrillo", x - 0.5, x + 0.5, 29.0, 32.6, z - 0.8, z + 0.8, (0.72, 0.64, 0.58))


# ── Porticoes and buildings round the Plaza de la Armería ────────────────────
def gallery(a, b, solid=False, top=True):
    """Arches between Doric pilasters, cornice at the level of the main string course, balustrade."""
    L = math.dist(a, b)
    with side(a, b):
        n = max(1, round(L / 5.6)); p = L / n; us = [-L / 2 + (k + 0.5) * p for k in range(n)]
        o = [op(u, 3.6, 0, 7.7, 1.8) for u in us]
        if solid:
            rect("sillares", -L / 2, L / 2, FND, 10.0, GN)
            for u in us:
                recess("sillares", op(u, 1.7, 2.4, 5.6, 0), 0.02, GN, GL, 0.05, 1, True, "glass"); frame(u, 1.7, 2.4, 5.6, 0)
        else:
            rect("sillares", -L / 2, L / 2, FND, 0, GN); wall("sillares", -L / 2, L / 2, 0, 9.4, GN, 0, o)
            for q in o:
                recess("sillares", q, 0.9, GN * 0.92, GL, 0, 1, False); ring_half(q[0], 5.9, 1.8, 2.15, 0)
        for k in range(n + 1):
            u = -L / 2 + k * p; c, d = max(u - 0.55, -L / 2), min(u + 0.55, L / 2)
            bx("sillares", c, d, 0, 8.9, 0, 0.3, GN * 1.05, "xXZ"); bx("sillares", c, d, 8.9, 9.4, 0, 0.45, GN * 1.08, "xXZy")
            if top:
                bx("marmol", c, d, 10.25, 11.55, -0.6, 0.05, WH, "xXzZY")
        if top:
            for u in us:
                balustrade("marmol", u - p / 2 + 0.55, u + p / 2 - 0.55, 10.25, 1.2, WH, -0.1, 0.62, 0.36)


def box_plan(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


CN = [(0.0, 9.35), (0.2, 9.4), (0.2, 9.7), (0.6, 9.85), (0.7, 10.2), (-0.5, 10.25)]
# east: portico before San Gil, then the low building down to the gate
gallery((55.0, 114.0), (55.0, 78.0)); gallery((54.4, 209.0), (54.4, 114.0)); gallery((54.4, 209.0), (81.8, 209.0), True); gallery((81.8, 209.0), (81.8, 114.0), True)
bx("plaster", 60.0, 60.5, 0, 9.4, 78, 114, GN * 0.97, "x"); bx("plaster", 60.0, 60.4, 0, 9.4, 114, 208.5, GN * 0.97, "x")
mould("marmol", box_plan(55.0, 60.4, 78.0, 114.0), CN, WH, top=RF); mould("marmol", box_plan(54.4, 81.8, 114.0, 209.0), CN, WH, top=RF)
hip("pizarra", [(81.0, 115.0), (81.0, 208.2), (60.0, 208.2), (60.0, 115.0)], 10.3, 3.0, RF, (9.0, 9.0)); bx("glass", 68.8, 72.2, 12.3, 13.9, 170, 199, (0.50, 0.58, 0.60))
# west: portico, open on both sides at the lookout; the two buildings behind
gallery((-54.4, 64.0), (-54.4, 209.0)); gallery((-62.2, 164.0), (-62.2, 124.5)); mould("marmol", box_plan(-62.2, -54.4, 63.9, 209.0), CN, WH, top=RF)
for z0, z1 in ((64.5, 124.5), (164.0, 209.0)):
    P = box_plan(-82.0, -62.2, z0, z1); bx("plaster", -62.0, -61.6, 0, 9.4, z0, z1, GN * 0.97, "X")
    for a, b, L in sides(P):
        if not a[0] == b[0] == -62.2:
            gallery(a, b, True)
    mould("marmol", P, CN, WH, top=RF); hip("pizarra", [(-81.2, z1 - 1), (-81.2, z0 + 1), (-62.4, z0 + 1), (-62.4, z1 - 1)], 10.3, 3.6, RF, (9.0, 9.0))
up("suelo", [(-61.9, 0.08, 64.2), (-54.6, 0.08, 64.2), (-54.6, 0.08, 208.8), (-61.9, 0.08, 208.8)], GN); up("suelo", [(54.6, 0.08, 78.2), (60.2, 0.08, 78.2), (60.2, 0.08, 208.8), (54.6, 0.08, 208.8)], GN)
# the square: granite slabs with its pattern of white panels
Y = 0.05
up("suelo", [(-54.4, Y, 62.9), (54.4, Y, 62.9), (54.4, Y, 210.0), (-54.4, Y, 210.0)], (0.76, 0.75, 0.73))
DK, WT = (0.62, 0.61, 0.60), (0.89, 0.87, 0.84)
panel = lambda x0, x1, z0, z1, y, c: up("suelo", [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], c)  # noqa: E731
for x0, x1, z0, z1 in ((-46.5, 46.5, 80.0, 81.6), (-46.5, 46.5, 191.0, 192.6), (-46.5, -44.9, 81.6, 191.0), (44.9, 46.5, 81.6, 191.0)):
    panel(x0, x1, z0, z1, Y + 0.05, DK)
for x0, x1 in ((-40.5, -13.0), (-9.5, 9.5), (13.0, 40.5)):
    for z0, z1 in ((86.0, 122.0), (127.0, 145.0), (149.5, 186.0)):
        panel(x0, x1, z0, z1, Y + 0.05, DK); mx, mz, g = (x0 + x1) / 2, (z0 + z1) / 2, 1.6
        for a, b in ((x0 + g, mx - g / 2), (mx + g / 2, x1 - g)):
            for c, d in ((z0 + g, mz - g / 2), (mz + g / 2, z1 - g)):
                panel(a, b, c, d, Y + 0.1, WT)
        if x1 - x0 < 20 or z1 - z0 < 20:
            w, h = (x1 - x0) * 0.21, (z1 - z0) * 0.16; panel(mx - w - g, mx + w + g, mz - h - g, mz + h + g, Y + 0.14, DK); panel(mx - w, mx + w, mz - h, mz + h, Y + 0.18, WT)
        else:
            lat("suelo", [(3.6, Y + 0.14), (0, Y + 0.14)], np.array(DK), 18, mx, mz); lat("sillares", [(1.5, 0), (1.5, 0.5), (0.7, 0.7), (0.5, 1.6), (0.6, 1.7)], GN, 8, mx, mz)
            lat("bronce", [(0.25, 1.7), (0.13, 2.4), (0.11, 7.0), (0.3, 7.2), (0.05, 8.6)], (0.36, 0.34, 0.26), 6, mx, mz)
            for k in range(4):
                with at(90 * k, mx, mz):
                    limb("bronce", (0, 6.4, 0), (0, 6.6, 1.2), 0.06, 0.05, (0.36, 0.34, 0.26), 3); ball("glass", 0, 7.0, 1.2, 0.3, (0.93, 0.92, 0.88), 6)
for x0, x1 in ((-50.0, -14.5), (14.5, 50.0)):
    panel(x0, x1, 74.0, 79.0, Y + 0.05, WT); panel(x0, x1, 193.6, 198.6, Y + 0.05, WT)
for q in (-1, 1):
    a, b = sorted((q * 47.5, q * 52.5)); panel(a, b, 80.0, 192.6, Y + 0.05, WT)
# railing of the gate
with at(0, 0, 209.4):
    for u in np.linspace(-54, 54, 19):
        if abs(u) > 1:
            bx("sillares", u - 0.5, u + 0.5, -1, 4.2, -0.5, 0.5, GN * 1.04); lat("marmol", [(0.5, 4.2), (0.25, 4.5), (0.4, 5.0), (0, 5.5)], WH, 6, u, 0)
    for s in (1, -1):
        with at(0 if s > 0 else 180):
            for y in (0.5, 3.0):
                rect("hierro", -54, 54, y, y + 0.1, IR, 0.03)
            for u in np.arange(-53.7, 54, 0.75):
                rect("hierro", u - 0.05, u + 0.05, 0, 3.7, IR, 0.03)
# north terrace over the Sabatini gardens
with at(180, 0, -76.6):
    bx("sillares", -69, 71, FND, -4.6, -0.8, 0, GN * 0.96, "xXzZY"); bx("sillares", -69, 71, -5.0, -4.6, -0.9, 0.2, GN * 1.05); balustrade("sillares", -69, 71, -4.6, 1.1, GN * 1.05, -0.2, 1.2, 0.35)
    for u in np.arange(-64, 70, 8.9):
        recess("sillares", op(u, 2.0, -11.0, -7.4, 1.0), 0.02, GN, (0.42, 0.40, 0.38), 0.05, 1, True); ring_half(u, -8.4, 1.0, 1.35, 0)
save("Q171517", footprint=[(-66.0, -78.0), (65.5, -78.0), (65.5, 62.0), (83.0, 62.0), (83.0, 210.5), (-83.0, 210.5), (-83.0, 62.0), (-66.0, 62.0)])  # with the square: no trees on it
