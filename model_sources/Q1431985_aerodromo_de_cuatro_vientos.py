"""
Aeródromo de Cuatro Vientos (Q1431985), Madrid — its landmark buildings, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The aerodrome (1911, the oldest in Spain) has no building with its own Wikidata item; the model carries the four that tell it
from the air, each at its real place, and nothing else (runways and the other buildings come from the map):
1. The hangar of the Real Aero Club (1949), by the engineer Eduardo Torroja; today the air unit of the Policía Nacional.
2. The terminal with its yellow control tower, and 3. the white control tower that replaced it.
4. The Torre de Señales (1920), 1.2 km to the north-west, by Leopoldo Jiménez García and Enrique Sierra.

Measurements (see meta.json for the sources):
- OpenStreetMap ways 394043499 (hangar) and 23680708 (terminal), nodes 13660627930/31 (control towers), 13654243055 (Torre de
  Señales). PNOA orthophoto: the hangar really stands between x = −24 and 30 (54 m, the span given by the Torroja archive),
  with a hipped back and a row of skylights; base and terrace of the 1920 tower.
- IGN lidar surface: hangar 14 m at the ridge, 6.5 m at the eaves; yellow tower 19 m; white tower 27 m, 31 m with its aerials;
  terminal 7–8 m, its wing 4 m. Torre de Señales: 16.86 m (published).
- Wikimedia Commons photographs of the towers and the terminal; the 1935 one for the Torre de Señales.

Axes (docs/MODEL_SPEC.md): +Y up, the hangar doors face +Z (28.3°), +X points to 298.3°. Origin = centre of OSM way 394043499,
y = 0 the apron.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, deck, limb, loop, prism, rect, save, sides, side  # noqa: E402

FND = -2.5
SH = np.array((0.80, 0.80, 0.79))
WL = np.array((0.88, 0.86, 0.82))
YL = np.array((0.80, 0.665, 0.43))
RD = np.array((0.56, 0.13, 0.12))
WH = np.array((0.90, 0.885, 0.86))
GL = np.array((0.22, 0.29, 0.31))
GR = np.array((0.42, 0.43, 0.43))
IR = np.array((0.24, 0.24, 0.25))
FP = []


def note(P):
    """Corners of a box in the frame in use, for the footprint."""
    from archkit import put
    FP.append([(p[0], p[2]) for p in put(np.array([(x, 0, z) for x, z in P]))])


def rail(P, y, h=1.0, c=RD, closed=True):
    """A light railing along the plan P."""
    P = [np.array(p, float) for p in P]
    for a, b in zip(P, P[1:] + (P[:1] if closed else [])):
        d = b - a
        L = np.hypot(*d)
        n = max(1, round(L / 1.6))
        v = np.array((d[1], -d[0])) / L
        for yy, t in ((y + h - 0.08, 0.08), (y + h * 0.5, 0.05)):
            for s in (-1, 1):
                add("hierro", [(a[0], yy, a[1]), (b[0], yy, b[1]), (b[0], yy + t, b[1]), (a[0], yy + t, a[1])], c, (s * v[0], 0, s * v[1]))
        for i in range(n):
            p = a + d * i / n
            bx("hierro", p[0] - 0.04, p[0] + 0.04, y, y + h, p[1] - 0.04, p[1] + 0.04, c, "xXzZ")


def sq(r, z=0.0):
    return [(-r, z - r), (r, z - r), (r, z + r), (-r, z + r)]


def poly(r, n=8, x=0.0, z=0.0, turn=0.5):
    return [(x + r * math.sin(2 * math.pi * (k + turn) / n), z + r * math.cos(2 * math.pi * (k + turn) / n)) for k in range(n)]


# ── 1. The hangar ──────────────────────────────────────────────────────────────────────────────────────────────────
XA, XB, ZA, ZB, ZH = -24.2, 30.2, -23.5, 22.6, -18.0
XC = (XA + XB) / 2
PR = [(-27.2, 6.5), (-22, 8.6), (-16.5, 11.0), (-11, 12.7), (-5.5, 13.7), (0, 14.0)]
PR = PR + [(-x, y) for x, y in PR[-2::-1]]
with at(0, XC, 0):
    note([(-28, ZA - 0.6), (28, ZA - 0.6), (28, ZB + 0.8), (-28, ZB + 0.8)])
    bx("plaster", -27.2, 27.2, FND, 6.5, ZA, ZB, WL, "xX")
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(PR, PR[1:])):
        m = 4
        for k in range(m):
            z0, z1 = ZH + (ZB + 0.5 - ZH) * k / m, ZH + (ZB + 0.5 - ZH) * (k + 1) / m
            add("steel", [(x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)], SH * (1.02 if i % 2 else 0.99), (0, 1, 0))
        h0, h1 = min(y0, 11.6), min(y1, 11.6)                        # the hip at the back
        add("steel", [(x0, 6.5, ZA), (x1, 6.5, ZA), (x1, h1, ZH), (x0, h0, ZH)], SH * 0.94, (0, 1, -0.3))
        if y0 > 11.6 or y1 > 11.6:
            add("glass", [(x0, h0, ZH - 0.02), (x1, h1, ZH - 0.02), (x1, y1, ZH - 0.02), (x0, y0, ZH - 0.02)], GL, (0, 0, -1))
        add("plaster", [(x0, 5.9, ZB), (x1, 5.9, ZB), (x1, y1, ZB), (x0, y0, ZB)], WL, (0, 0, 1))
        add("steel", [(x0, y0 - 0.45, ZB + 0.5), (x1, y1 - 0.45, ZB + 0.5), (x1, y1, ZB + 0.5), (x0, y0, ZB + 0.5)], SH * 0.85, (0, 0, 1))
        n = 3                                                        # glazed tympanum between slim posts
        for k in range(n):
            a, b = x0 + (x1 - x0) * (k + 0.06) / n, x0 + (x1 - x0) * (k + 0.94) / n
            ya, yb = (np.interp(t, [x0, x1], [y0, y1]) - 0.9 for t in (a, b))
            if min(ya, yb) > 7.6:
                add("glass", [(a, 7.2, ZB + 0.06), (b, 7.2, ZB + 0.06), (b, yb, ZB + 0.06), (a, ya, ZB + 0.06)], GL * 1.05, (0, 0, 1))
    bx("plaster", -27.2, 27.2, FND, 6.5, ZA, ZA + 0.1, WL * 0.96, "z")
    bx("steel", -27.2, 27.2, 5.9, 6.6, ZB, ZB + 0.35, SH * 0.75, "xXZyY")
    for s in (-1, 1):                                                # corner posts beside the doors
        bx("plaster", s * 26.8 - 0.45, s * 26.8 + 0.45, FND, 6.5, ZB - 0.6, ZB + 0.4, WL, "xXzZ")
    n = 10
    for k in range(n):                                               # sliding leaves on two rails
        u0 = -26.4 + 52.8 * k / n
        w = 0.24 if k % 2 else 0.08
        rect("steel", u0, u0 + 5.28, 0, 5.9, SH * (0.80 if k % 2 else 0.88), ZB + w)
        rect("glass", u0 + 0.6, u0 + 4.68, 3.6, 5.2, GL, ZB + w + 0.04)
        rect("steel", u0 + 2.6, u0 + 2.68, 0, 5.9, SH * 0.6, ZB + w + 0.05)
    for z in np.arange(ZA + 4, ZB - 2, 5.2):
        for s in (-1, 1):
            add("glass", [(s * 27.25, 3.0, z - 1.3), (s * 27.25, 3.0, z + 1.3), (s * 27.25, 4.8, z + 1.3), (s * 27.25, 4.8, z - 1.3)], GL, (s, 0, 0))
        for s in (-1, 1):
            bx("plaster", s * 27.2 - 0.3, s * 27.2 + 0.3, FND, 6.5, z + 2.3, z + 2.9, WL * 0.93, "xXzZ")

# ── 2. The terminal and its yellow tower ───────────────────────────────────────────────────────────────────────────
A24 = 24.2
with at(A24, 236.3, -26.4):
    note([(-56, -24), (44, -15), (44, 1.5), (4.8, 4.8), (-56, 4.8)])

    def block(u0, u1, w0, w1, h, c, roof, over=0.4):
        bx("plaster", u0, u1, FND, h, w0, w1, c, "xXzZ")
        bx("lead", u0 - over, u1 + over, h, h + 0.35, w0 - over, w1 + over, roof, "xXzZYy")
    block(-55, -24, -17, 0.7, 6.8, WL * 0.95, SH * 0.92)             # the hall on the left
    block(-55, -24, -23, -17, 4.8, WL * 0.9, SH, 0.1)
    for u in np.arange(-52.5, -25, 5.0):
        rect("steel", u - 1.9, u + 1.9, 0, 4.4, SH * 0.72, 0.74)
        rect("glass", u - 1.9, u + 1.9, 4.8, 6.0, GL, 0.74)
    block(-23.6, -3.4, -17, -6, 7.0, YL * 0.95, GR, 0.2)
    block(-22, -3.4, -6, 3.0, 7.1, YL, np.array((0.60, 0.28, 0.22)))
    for y0, y1 in ((0.9, 3.0), (4.3, 6.4)):                          # two glazed floors in red frames
        rect("glass", -21.4, -4.0, y0, y1, GL * 1.25, 3.05)
        for u in np.linspace(-21.4, -4.0, 9):
            bx("metal", u - 0.09, u + 0.09, y0, y1, 3.0, 3.16, RD, "xXZ")
        for y in (y0, (y0 + y1) / 2 + 0.3, y1):
            bx("metal", -21.4, -4.0, y - 0.07, y + 0.07, 3.0, 3.18, RD, "ZyY")
    bx("metal", -22, -3.4, 3.35, 3.95, 3.0, 3.2, RD, "ZyYxX")
    block(3.4, 11.5, -8, -0.6, 3.6, YL * 0.9, np.array((0.60, 0.28, 0.22)))
    block(11.5, 42.6, -7, -0.6, 3.7, WL * 0.93, np.array((0.50, 0.57, 0.56)))
    block(8, 23, -14.5, -7, 4.2, WL * 0.88, GR, 0.2)
    for u in np.arange(13.4, 41.5, 3.6):
        rect("glass", u - 1.4, u + 1.4, 1.0, 3.0, GL * 1.2, -0.55)
    rect("glass", 4.2, 10.8, 0.6, 2.9, GL * 0.8, -0.55)
    # the tower
    b = 3.3
    bx("plaster", -b, b, FND, 15.2, -b, b, YL, "xXzZ")
    for x in (-b, b):
        for z in (-b, b):
            bx("plaster", x - 0.42, x + 0.42, FND, 9.0, z - 0.42, z + 0.42, RD * 0.75, "xXzZ")
    for k in range(4):
        with at(k * 90.0):
            for y in (1.4, 4.4, 7.2, 10.6, 13.3):
                rect("steel", -0.95, 0.95, y - 0.12, y + 1.22, WH, b + 0.03)
                rect("glass", -0.8, 0.8, y, y + 1.1, GL, b + 0.06)
    for y, r in ((9.1, 4.35), (15.2, 4.0)):                          # balconies
        loop("plaster", sq(r), y, sq(r), y + 0.35, YL * 0.75, "out")
        deck("plaster", sq(r), y + 0.35, WL * 0.8)
        loop("plaster", sq(b), y, sq(r), y, YL * 0.55, "down")
        rail(sq(r - 0.05), y + 0.35)
    loop("plaster", sq(2.9), 15.55, sq(2.9), 16.2, WH * 0.9, "out")
    loop("glass", sq(2.9), 16.2, sq(3.35), 18.0, GL * 1.1, "out")
    for k in range(4):
        with at(k * 90.0):
            for t in (-1, -0.34, 0.34, 1):
                limb("steel", (t * 2.9, 16.2, 2.92), (t * 3.35, 18.0, 3.37), 0.07, 0.07, IR, 4)
    loop("plaster", sq(3.6), 18.0, sq(3.6), 18.95, WH, "out")
    loop("plaster", sq(3.3), 18.0, sq(3.6), 18.0, WH * 0.7, "down")
    deck("plaster", sq(3.6), 18.95, WL * 0.8)
    rail(sq(3.5), 18.95)
    limb("hierro", (0, 18.9, 0), (0, 22.6, 0), 0.12, 0.05, RD, 5)
    limb("hierro", (3.2, 18.9, -3.0), (3.2, 24.5, -3.0), 0.06, 0.03, IR, 4)
    for s in (-0.3, 0.3):                                            # ladder on the side
        bx("hierro", b + 0.35, b + 0.42, 0.5, 18.9, s - 0.03, s + 0.03, RD, "xXzZ")
    for y in np.arange(1, 18.9, 0.9):
        bx("hierro", b + 0.36, b + 0.41, y, y + 0.05, -0.3, 0.3, RD, "XY")

# ── 3. The white tower ─────────────────────────────────────────────────────────────────────────────────────────────
with at(22.0, 291.0, -79.0):
    note([(-11.5, -9.3), (11.5, -9.3), (11.5, 9.3), (-11.5, 9.3)])
    B0 = [(-10.6, -8.3), (10.6, -8.3), (10.6, 8.3), (-10.6, 8.3)]
    loop("plaster", B0, FND, B0, 9.0, WH, "out")
    deck("plaster", B0, 8.6, WL * 0.78)
    loop("plaster", [(x * 0.975, z * 0.97) for x, z in B0], 8.6, [(x * 0.975, z * 0.97) for x, z in B0], 9.0, WH * 0.9, "in")
    loop("plaster", [(x * 0.975, z * 0.97) for x, z in B0], 9.0, B0, 9.0, WH, "up")
    rail([(x * 0.985, z * 0.98) for x, z in B0], 9.0)
    for a, b_, L in sides(B0):
        with side(a, b_):
            for u in np.arange(-L / 2 + 2.2, L / 2 - 1.5, 2.9):
                for y in (1.4, 5.4):
                    rect("glass", u - 0.55, u + 0.55, y, y + 1.3, GL, 0.04)
                    rect("steel", u - 0.65, u + 0.65, y - 0.12, y, WH * 0.8, 0.06)
    with at(0, -0.5, -2.2):
        prism("plaster", 3.3, 3.3, 8.6, 15.6, WH, 8, 0, 0, caps="")
        for k in range(8):                                           # ribs and red strips of the shaft
            with at(k * 45.0):
                bx("plaster", -0.95, 0.95, 8.6, 15.6, 3.0, 3.75, WH, "xXZ")
                rect("metal", -0.22, 0.22, 9.4, 15.0, RD, 3.79)
        for r0, r1, y0, y1, m, c in ((3.4, 6.3, 15.0, 15.7, "plaster", WH * 0.75), (6.3, 6.3, 15.7, 16.9, "plaster", WH), (6.05, 6.05, 16.9, 18.0, "glass", GL * 0.8),
                                     (6.3, 6.3, 18.0, 19.6, "plaster", WH), (4.7, 4.7, 19.6, 21.6, "plaster", WH), (5.1, 5.1, 21.6, 22.1, "plaster", WH),
                                     (4.2, 4.9, 22.1, 25.3, "glass", GL), (5.2, 5.0, 25.3, 27.0, "metal", RD * 1.15)):
            loop(m, poly(r0), y0, poly(r1), y1, c, "out")
        for r0, r1, y, n in ((6.3, 6.05, 16.9, "up"), (6.05, 6.3, 18.0, "down"), (6.3, 4.6, 19.6, "up"), (4.7, 5.1, 21.6, "down"), (5.1, 4.1, 22.1, "up"), (4.8, 5.2, 25.3, "down")):
            loop("plaster", poly(r0), y, poly(r1), y, WH * (0.9 if n == "up" else 0.55), n)
        deck("plaster", poly(5.0), 26.8, WL * 0.8)
        for x, z in poly(1.0):
            limb("steel", (x * 4.22, 22.1, z * 4.22), (x * 4.92, 25.3, z * 4.92), 0.09, 0.09, WH, 4)
        rail(poly(5.0), 22.1)
        for k in range(8):
            a = k * math.pi / 4
            limb("hierro", (4.5 * math.sin(a), 26.8, 4.5 * math.cos(a)), (4.5 * math.sin(a), 29.0, 4.5 * math.cos(a)), 0.05, 0.03, WH, 4)
        limb("hierro", (0, 26.8, 0), (0, 31.0, 0), 0.13, 0.05, RD, 5)

# ── 4. The Torre de Señales of 1920 ────────────────────────────────────────────────────────────────────────────────
G4 = 3.6                                                          # the ground there
with at(-(151.0 - 28.3), 1167.8, 323.2, G4):
    def base(d, z1=0.0):
        return [(-6.8 - d, -5.6 - d), (5.4 + d, -5.6 - d), (5.4 + d, 7.0 + d - 1.2), (4.2 + d, 7.0 + d), (-4.6 - d, 7.0 + d), (-6.8 - d, 4.8 + d)]
    note([(-8.2, -7), (6.8, -7), (6.8, 8.4), (-8.2, 8.4)])
    loop("stone", base(0.25), -2.5, base(0.25), 0.6, WH * 0.88, "out")
    loop("stone", base(0.25), 0.6, base(0), 0.7, WH * 0.95, "up")
    loop("stone", base(-0.06), 0.7, base(-0.06), 3.18, WH * 0.6, "out")
    for k in range(4):                                               # rusticated courses
        loop("stone", base(0.0), 0.7 + k * 0.62, base(0.0), 1.24 + k * 0.62, WH, "out")
    loop("stone", base(0.2), 3.18, base(0.2), 3.42, WH, "out")
    loop("stone", base(0.0), 3.18, base(0.2), 3.18, WH * 0.6, "down")
    deck("teja", base(0.2), 3.42, (0.62, 0.44, 0.37))
    for a, b_, L in sides(base(0.1)):
        with side(a, b_):
            n = max(3, round(L / 0.42))
            for i in range(n):
                u = -L / 2 + L * (i + 0.5) / n
                if i % 7 == 0:
                    bx("stone", u - 0.18, u + 0.18, 3.42, 4.4, -0.3, 0.04, WH, "xXzZ")
                else:
                    bx("stone", u - 0.08, u + 0.08, 3.6, 4.2, -0.22, -0.06, WH, "xXzZ")
            bx("stone", -L / 2, L / 2, 4.2, 4.38, -0.32, 0.06, WH, "zZYy")
            bx("stone", -L / 2, L / 2, 3.42, 3.6, -0.3, 0.02, WH, "zZY")
            for u in np.arange(-L / 2 + 2, L / 2 - 1.5, 2.8):
                rect("glass", u - 0.45, u + 0.45, 1.3, 2.7, GL, 0.0)
    prism("stone", 2.9, 2.7, 3.42, 6.0, WH, 8, 0, 0, caps="")
    loop("stone", poly(3.3), 6.0, poly(3.3), 6.3, WH, "out")
    loop("stone", poly(2.7), 6.0, poly(3.3), 6.0, WH * 0.6, "down")
    loop("stone", poly(3.3), 6.3, poly(1.3), 6.8, WH * 0.95, "up")
    for k in range(4):
        with at(k * 90.0):
            rect("hierro", -0.5, 0.5, 3.5, 5.5, IR, 2.72)
    S16 = lambda r: poly(r, 16)  # noqa: E731
    for y0, y1 in ((6.6, 8.15), (8.27, 9.85), (9.97, 11.55), (11.67, 12.7)):
        loop("stone", S16(1.12), y0, S16(1.08), y1, WH, "out")
        loop("stone", S16(1.2), y1, S16(1.2), y1 + 0.12, WH * 0.8, "out")
        loop("stone", S16(1.2), y1 + 0.12, S16(1.05), y1 + 0.12, WH, "up")
    rect("hierro", -0.16, 0.16, 7.0, 7.7, IR, 1.16)
    loop("stone", S16(1.1), 12.6, S16(1.75), 13.1, WH * 0.8, "down")
    loop("stone", S16(1.75), 13.1, S16(1.75), 13.3, WH, "out")
    loop("stone", S16(1.75), 13.3, S16(0.8), 13.3, WH * 0.85, "up")
    rail(poly(1.72, 12), 13.3, 1.0, IR)
    loop("glass", poly(0.85), 13.3, poly(0.85), 15.0, GL * 1.2, "out")
    for x, z in poly(0.88):
        bx("steel", x - 0.05, x + 0.05, 13.3, 15.0, z - 0.05, z + 0.05, WH, "xXzZ")
    for (r0, y0), (r1, y1) in zip([(1.05, 15.0), (0.95, 15.5), (0.65, 16.2), (0.2, 16.7)], [(0.95, 15.5), (0.65, 16.2), (0.2, 16.7), (0.02, 16.86)]):
        loop("lead", S16(r0), y0, S16(r1), y1, (0.50, 0.53, 0.54), "up")
    limb("hierro", (0, 16.8, 0), (0, 19.0, 0), 0.05, 0.03, IR, 5)
    limb("tela", (0.1, 18.7, 0), (1.1, 18.5, 0.3), 0.2, 0.1, (0.86, 0.45, 0.22), 6)


def ccw(P):
    a = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(P, P[1:] + P[:1]))
    return P if a > 0 else P[::-1]


# one ring round the four pieces, joined by slits 0.1 m wide
F = [ccw([tuple(map(float, p)) for p in f]) for f in FP]
ring = F[0]
for f in F[1:]:
    i, j = min(((i, j) for i in range(len(ring)) for j in range(len(f))), key=lambda t: math.dist(ring[t[0]], f[t[1]]))
    a, b = np.array(ring[i]), np.array(f[j])
    v = np.array((-(b - a)[1], (b - a)[0])) / np.linalg.norm(b - a) * 0.05
    ring = ring[:i] + [tuple(a - v), tuple(b - v)] + f[j + 1:] + f[:j] + [tuple(b + v), tuple(a + v)] + ring[i + 1:]
save("Q1431985", footprint=ring, vary=0.06, look={"steel": {"metallic": 0.1, "roughness": 0.6}})
