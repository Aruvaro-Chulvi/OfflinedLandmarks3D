"""
Depósito elevado de Chamberí (Q5803317), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the first elevated water tank of the Canal de Isabel II, Calle de Santa Engracia 125, 1907–1911, by Luis Moya
Idígoras; exhibition hall since 1986 (Antonio Lopera and Javier Alau).

Measurements (see meta.json for the sources):
- OpenStreetMap way 48238313: a circle 24 m across, the twelve-sided plinth at the foot.
- IGN: ground 693 m, lidar surface 727 m on the roof of the tank, so 34 m to the ring on top of the dome.
- 1911 photograph of the Canal (Wikimedia Commons, «CYII (1911-1912) 85.jpg») for the proportions between those two heights,
  «Depósito elevado de Chamberí (Madrid) 01.jpg» for the foot and «…, Madrid.jpg» for the gallery and the tank.
- PNOA orthophoto: the pavilions at bearings of about 26° + 30°·k, so one side faces 191°.

Axes (docs/MODEL_SPEC.md): +Y up, the side with the door faces +Z (191°), origin on the ground at the centre.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, disc, limb, loop, rect, save  # noqa: E402

BR = np.array((0.60, 0.335, 0.235))
BD = BR * 0.80
PAN = np.array((0.76, 0.69, 0.57))
GR = np.array((0.62, 0.60, 0.56))
SL = np.array((0.33, 0.34, 0.36))
TI = np.array((0.68, 0.31, 0.20))
ZN = np.array((0.50, 0.53, 0.55))
DK = (0.09, 0.08, 0.08)
FND = -2.5
T15 = math.tan(math.radians(15))
A = lambda y: 10.55 - 0.118 * (y - 6.0)  # noqa: E731   apothem of the wall between the piers


def ring(a, n=12, off=15.0):
    """Corners of the n-sided plan of apothem a (one side facing +Z)."""
    r = a / math.cos(math.pi / n)
    return [(r * math.sin(math.radians(off + k * 360 / n)), r * math.cos(math.radians(off + k * 360 / n))) for k in range(n)]


def circ(r, n=36):
    return [(r * math.sin(2 * math.pi * k / n), r * math.cos(2 * math.pi * k / n)) for k in range(n)]


def quad(mat, y0, y1, u0, u1, d0, d1, c):
    """A leaning panel on the side in use, d metres in front of the wall."""
    add(mat, [(u0, y0, A(y0) + d0), (u1, y0, A(y0) + d0), (u1, y1, A(y1) + d1), (u0, y1, A(y1) + d1)], c, (0, 0.1, 1))


# ── The foot: socle, walls, slate lean-to roofs, pavilions ─────────────────────────────────────────────────────────
loop("stone", ring(12.0), FND, ring(12.0), 1.3, GR, "out")
loop("stone", ring(12.0), 1.3, ring(11.7), 1.5, GR * 1.08, "up")
loop("stone", ring(11.7), 1.5, ring(11.3), 1.5, GR, "up")
loop("ladrillo", ring(11.3), 1.5, ring(11.3), 4.3, BR, "out")
loop("slate", ring(11.75), 4.2, ring(A(8.0)), 8.0, SL, "up")
loop("slate", ring(11.75), 4.05, ring(11.75), 4.2, SL * 0.7, "out")
loop("slate", ring(11.3), 4.3, ring(11.75), 4.05, SL * 0.5, "down")
for k in range(12):
    with at(k * 30.0):
        if k == 0:                                                   # the door
            rect("hierro", -1.15, 1.15, 0.0, 2.7, DK, 12.03)
            disc("hierro", 0, 2.7, 1.15, DK, 12.03, 14)
            for s in (-1, 1):
                bx("ladrillo", s * 1.5 - 0.35, s * 1.5 + 0.35, 0, 3.9, 11.0, 12.15, BD, "xXZY")
            bx("ladrillo", -1.85, 1.85, 3.85, 4.15, 11.0, 12.2, BD, "xXZYy")
        else:
            rect("glass", -1.5, 1.5, 1.7, 3.9, (0.17, 0.20, 0.21), 11.33)
            for u in (-0.5, 0.5):
                bx("hierro", u - 0.05, u + 0.05, 1.7, 3.9, 11.3, 11.4, DK, "xXZ")
    with at(k * 30.0 + 15.0):
        z0, z1 = 10.2, 12.75
        bx("ladrillo", -1.15, 1.15, FND, 6.6, z0, z1, BR, "xXZ")     # pavilion in front of the pier
        bx("stone", -1.22, 1.22, FND, 1.3, z0, z1 + 0.07, GR, "xXZY")
        rect("hierro", -0.42, 0.42, 1.5, 2.9, DK, z1 + 0.03)
        disc("hierro", 0, 2.9, 0.42, DK, z1 + 0.03, 10)
        for u in (-0.75, 0, 0.75):                                   # corbels under the gable
            bx("ladrillo", u - 0.17, u + 0.17, 5.7, 6.5, z1, z1 + 0.18, BD, "xXZy")
        bx("ladrillo", -1.3, 1.3, 6.5, 6.8, z0, z1 + 0.22, BD, "xXZy")
        add("ladrillo", [(-1.3, 6.8, z1 + 0.2), (1.3, 6.8, z1 + 0.2), (0, 7.85, z1 + 0.2)], BR, (0, 0, 1))
        for s in (-1, 1):
            add("teja", [(s * 1.45, 6.75, z1 + 0.4), (s * 1.45, 6.75, 9.8), (0, 8.0, 9.8), (0, 8.0, z1 + 0.4)], TI, (s * 0.6, 0.8, 0))
            add("ladrillo", [(s * 1.45, 6.6, z1 + 0.4), (0, 7.85, z1 + 0.4), (0, 8.0, z1 + 0.4), (s * 1.45, 6.75, z1 + 0.4)], TI * 0.8, (0, 0, 1))

# ── The shaft: battered wall, bays of three lights on four floors, stepped piers ───────────────────────────────────
TOP = 20.6
loop("ladrillo", ring(A(4)), 4.0, ring(A(TOP)), TOP, BR, "out")
FL = [8.6, 11.35, 14.0, 16.6, 19.1]
for k in range(12):
    with at(k * 30.0):
        w = 1.22
        quad("hierro", FL[0], FL[-1], -w, w, 0.02, 0.02, np.array(DK) * 1.6)
        for f0, f1 in zip(FL, FL[1:]):
            for u in (-0.82, 0.0, 0.82):
                quad("plaster", f0 + 0.18, f1 - 0.42, u - 0.27, u + 0.27, 0.05, 0.05, PAN)
            y = f1 - 0.36                                            # bowed transom
            for u0, u1, d0, d1 in ((-w, -0.45, 0.10, 0.34), (-0.45, 0.45, 0.34, 0.34), (0.45, w, 0.34, 0.10)):
                a = A(y)
                add("ladrillo", [(u0, y, a + d0), (u1, y, a + d1), (u1, y + 0.36, a + d1), (u0, y + 0.36, a + d0)], BR * 1.06, (0, 0, 1))
                add("ladrillo", [(u0, y + 0.36, a + d0), (u1, y + 0.36, a + d1), (u1, y + 0.36, a - 0.1), (u0, y + 0.36, a - 0.1)], BR * 1.1, (0, 1, 0))
        for u in (-0.41, 0.41):
            quad("ladrillo", FL[0], FL[-1], u - 0.12, u + 0.12, 0.16, 0.16, BR)
        for s in (-1, 1):                                            # jambs
            quad("ladrillo", FL[0] - 0.4, FL[-1], *sorted((s * w, s * (w + 0.55))), 0.30, 0.30, BR * 0.96)
            y0, y1 = FL[0] - 0.4, FL[-1]
            add("ladrillo", [(s * w, y0, A(y0)), (s * w, y0, A(y0) + 0.3), (s * w, y1, A(y1) + 0.3), (s * w, y1, A(y1))], BD, (-s, 0, 0))
        P = [(-w - 0.55, 19.0), (-w * 0.55, 19.55), (0, 19.75), (w * 0.55, 19.55), (w + 0.55, 19.0)]
        a = A(19.4)                                                  # hood over the bay
        for (u0, y0), (u1, y1) in zip(P, P[1:]):
            add("ladrillo", [(u0, y0, a + 0.62), (u1, y1, a + 0.62), (u1, y1 + 0.42, a + 0.62), (u0, y0 + 0.42, a + 0.62)], BR * 1.05, (0, 0, 1))
            add("ladrillo", [(u0, y0 + 0.42, a + 0.62), (u1, y1 + 0.42, a + 0.62), (u1, y1 + 0.8, a - 0.1), (u0, y0 + 0.8, a - 0.1)], BR * 1.1, (0, 1, 0))
            add("ladrillo", [(u0, y0, a + 0.62), (u1, y1, a + 0.62), (u1, y1, a - 0.1), (u0, y0, a - 0.1)], BD * 0.8, (0, -1, 0))
    with at(k * 30.0 + 15.0):
        for hw, d, yt in ((1.05, 0.35, 19.4), (0.72, 0.72, 20.4)):   # the pier in two steps, up to the gallery
            r0, r1 = A(4) / math.cos(math.radians(15)) + d, A(yt) / math.cos(math.radians(15)) + d
            for s in (-1, 1):
                add("ladrillo", [(s * hw, 4, r0), (s * hw, 4, r0 - 1.3), (s * hw, yt, r1 - 1.3), (s * hw, yt, r1)], BD * 1.08, (s, 0, 0))
            add("ladrillo", [(-hw, 4, r0), (hw, 4, r0), (hw, yt, r1), (-hw, yt, r1)], BR, (0, 0.1, 1))
            add("ladrillo", [(-hw, yt, r1), (hw, yt, r1), (hw, yt + 0.5, r1 - 0.6), (-hw, yt + 0.5, r1 - 0.6)], BR * 1.1, (0, 1, 0.4))

# ── The gallery of slits and its cornice ───────────────────────────────────────────────────────────────────────────
G0, G1, AG = TOP, 24.3, 9.05
loop("ladrillo", ring(AG), G0 - 0.4, ring(AG), G1, BR, "out")
loop("ladrillo", ring(AG + 0.3), G0, ring(AG + 0.3), G0 + 0.35, BR * 1.05, "out")
loop("ladrillo", ring(AG + 0.3), G0 + 0.35, ring(AG), G0 + 0.4, BR * 1.1, "up")
loop("ladrillo", ring(A(TOP) - 0.1), G0 - 0.05, ring(AG + 0.3), G0, BD, "down")
for a, y0, y1 in ((AG + 0.18, G1 - 0.65, G1 - 0.3), (AG + 0.42, G1 - 0.3, G1)):
    loop("ladrillo", ring(a), y0, ring(a), y1, BR * 1.05, "out")
    loop("ladrillo", ring(a - 0.3), y0, ring(a), y0, BD * 0.8, "down")
loop("ladrillo", ring(AG + 0.42), G1, ring(8.4), G1 + 0.1, BR, "up")
for k in range(12):
    with at(k * 30.0):
        for j in range(6):
            u = -1.45 + 0.58 * j
            rect("hierro", u - 0.15, u + 0.15, G0 + 0.75, G0 + 2.15, DK, AG + 0.03)
            if j < 5:                                                # brick crosses between the heads
                rect("hierro", u + 0.29 - 0.08, u + 0.29 + 0.08, G0 + 2.3, G0 + 2.8, DK, AG + 0.03)
                rect("hierro", u + 0.29 - 0.2, u + 0.29 + 0.2, G0 + 2.47, G0 + 2.63, DK, AG + 0.035)
    with at(k * 30.0 + 15.0):
        r = AG / math.cos(math.radians(15))
        bx("ladrillo", -0.62, 0.62, G0 - 0.3, 25.4, r - 1.1, r + 0.55, BR, "xXZz")
        bx("ladrillo", -0.72, 0.72, 25.4, 25.75, r - 1.2, r + 0.65, BR * 1.08, "xXzZYy")
        rect("ladrillo", -0.22, 0.22, G0 + 0.6, 25.0, BD, r + 0.58)

# ── The tank: zinc drum, cornice, ribbed dome and its ring ─────────────────────────────────────────────────────────
RT = 9.15
SC = [ZN * (1.03 if i % 2 else 0.97) for i in range(36)]
loop("lead", circ(RT), G1, circ(RT), 26.2, np.array(SC), "out")
loop("lead", circ(RT + 0.08), 26.2, circ(RT + 0.08), 26.4, ZN * 0.85, "out")
loop("lead", circ(RT), 26.4, circ(RT), 28.4, np.array(SC[::-1]), "out")
for r, y0, y1, c in ((RT + 0.16, 28.4, 28.75, 0.9), (RT + 0.3, 28.75, 29.35, 1.0), (RT + 0.5, 29.35, 29.7, 1.1)):
    loop("lead", circ(r), y0, circ(r), y1, ZN * c, "out")
    loop("lead", circ(r - 0.25), y0, circ(r), y0, ZN * 0.6, "down")
D = [(RT + 0.5, 29.7), (RT + 0.1, 30.1), (8.6, 31.2), (7.5, 32.3), (6.0, 33.15), (4.5, 33.6)]
for (r0, y0), (r1, y1) in zip(D, D[1:]):
    loop("lead", circ(r0), y0, circ(r1), y1, ZN * 1.08, "up")
for i in range(36):                                                  # standing seams
    with at(i * 10.0):
        for (r0, y0), (r1, y1) in zip(D[1:], D[2:]):
            for s in (-1, 1):
                add("lead", [(s * 0.06, y0 - 0.02, r0), (s * 0.06, y0 + 0.12, r0 + 0.06), (s * 0.06, y1 + 0.12, r1 + 0.04), (s * 0.06, y1 - 0.02, r1)], ZN * 0.8, (s, 0, 0))
            add("lead", [(-0.06, y0 + 0.12, r0 + 0.06), (0.06, y0 + 0.12, r0 + 0.06), (0.06, y1 + 0.12, r1 + 0.04), (-0.06, y1 + 0.12, r1 + 0.04)], ZN * 1.15, (0, 1, 0.6))
loop("hierro", circ(4.4), 33.5, circ(4.4), 33.95, DK, "out")
loop("lead", circ(4.4), 33.9, circ(4.8), 33.9, ZN * 0.5, "down")
loop("lead", circ(4.8), 33.9, circ(4.8), 34.05, ZN * 0.95, "out")
loop("lead", circ(4.8), 34.05, circ(0.4), 34.75, ZN * 0.9, "up")
limb("steel", (0, 34.5, 0), (0, 35.6, 0), 0.4, 0.16, ZN, 8)
limb("steel", (0, 35.6, 0), (0, 38.0, 0), 0.07, 0.03, ZN * 0.8, 5)
for k in range(12):
    with at(k * 30.0):
        for u in (-0.85, 0.85):                                      # a pair of round windows on every side
            z = math.sqrt(RT * RT - u * u) + 0.06
            disc("lead", u, 25.35, 0.52, ZN * 1.15, z + 0.03, 14)
            disc("hierro", u, 25.35, 0.37, DK, z + 0.08, 14)
    with at(k * 30.0 + 15.0):                                        # ladders of straps over the piers
        for u in (-0.5, 0.5):
            bx("lead", u - 0.05, u + 0.05, 25.7, 28.4, RT - 0.1, RT + 0.12, ZN * 0.8, "xXZ")
        for y in (26.9, 27.6):
            bx("lead", -0.5, 0.5, y, y + 0.09, RT - 0.1, RT + 0.1, ZN * 0.8, "ZYy")
save("Q5803317", footprint=ring(13.2), vary=0.10)
