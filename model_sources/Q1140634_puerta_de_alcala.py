"""
Puerta de Alcalá (Q1140634), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Francesco Sabatini (1716–1797), 1769–1778, public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 174805987: 43.1 × 12.4 m, long axis at 350.6°, so the exterior (east) façade faces 80.6°.
- Two photographs taken square to each façade (Wikimedia Commons, «Madrid Puerta de Alcala east side.jpg» and
  «… west side.jpg»), scaled with the length of the outline (41.3 px/m on the side bodies, 43.8 on the central one):
  arches 4.95 m wide at 0 and ±10.95 m, square openings 3.2 m at ±17.75, columns at ±3.9, 5.5, 7.3, 15.0 and 20.7 on
  the east face, only ±4.0 on the west one, the rest pilasters; openings 6.0 m high, arches 9.4–9.7, capitals
  10.35–11.3, cornice 12.5–13.9, parapet 14.95, attic cornice 18.8–19.4, top of the pediment 21.95 (published height).
- East face: ten Ionic columns, satyr masks, garlands, children (the cardinal virtues) with trophies, and in the broken
  segmental pediment the royal arms held by Fame and a Genius. West face: pilasters, lion masks, crossed cornucopias,
  suits of armour, and a triangular pediment in front of the segmental one.
Sculpture is stylised (volumes and silhouettes, as seen from a few dozen metres up).

Axes (docs/MODEL_SPEC.md): +Y up, the exterior (east) façade faces +Z, the gate runs along X (+X to the north-north-west),
origin on the ground in the middle of the central arch.

    python model_sources/Q1140634_puerta_de_alcala.py   -> models/Q1140634/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, bar, bx, column, curve, deck, disc, flat, grow, limb, mould, op, person, pilaster, recess,  # noqa: E402
                     rect, ring, save, slab, strip, wall)

G = np.array((0.89, 0.865, 0.825))        # grey granite
G2 = G * 0.93
S = (0.93, 0.905, 0.85)                   # Colmenar limestone
M = (0.97, 0.955, 0.92)                   # sculpture
LEAD = (0.50, 0.53, 0.56)
INK = (0.24, 0.22, 0.20)
FND = -3.0
XE, DS, DC, XC = 21.2, 3.0, 4.95, 6.15    # end of the side bodies, half depths of side and centre, half width of the centre
CAP = 11.3

FONT = {  # 5×7 block letters, rows from the top
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "V": ["10001", "10001", "10001", "10001", "01010", "01010", "00100"],
}


def letters(text, y, w, px):
    width = (sum(4 if ch == " " else 6 for ch in text) - 1) * px
    x = -width / 2
    for ch in text:
        if ch == " ":
            x += 4 * px; continue
        for r, row in enumerate(FONT[ch]):
            run = 0
            for k, b in enumerate(row + "0"):
                if b == "1":
                    run += 1; continue
                if run:
                    rect("plaster", x + (k - run) * px, x + k * px, y - (r + 1) * px, y - r * px, INK, w)
                run = 0
        x += 6 * px


# ── Sculpture ────────────────────────────────────────────────────────────────
def flag(x, y, z, a, L):
    """A furled flag on its staff, leaning a degrees outwards."""
    s, c = math.sin(math.radians(a)), math.cos(math.radians(a))
    limb("marmol", (x, y, z), (x + s * L, y + c * L, z), 0.04, 0.03, M, 4)
    t, m, b = (x + s * L * 0.97, y + c * L * 0.97), (x + s * L * 1.05, y + c * L * 0.45), (x + s * L * 0.25, y + c * L * 0.25)
    for n in (1, -1):
        add("marmol", [(t[0], t[1], z), (m[0], m[1], z + 0.18), (b[0], b[1], z)], M, (0, 0, n))


def helmet(x, y, z, r):
    ball("marmol", x, y, z, r, M, 8, (0.85, 1.05, 1))
    slab("marmol", [(x - 0.1, y + r * 0.7), (x + r * 1.3, y + r * 0.2), (x + r * 1.5, y + r * 1.3), (x + r * 0.6, y + r * 2.1), (x - r * 0.6, y + r * 2.0), (x - r * 0.9, y + r * 1.2)], z - 0.07, z + 0.07, M)


def armour(x, y, z, h):
    """An empty cuirass with its helmet, shield and flags."""
    with at(0, x, z, y):
        from archkit import lat
        lat("marmol", [(0.55, 0), (0.42, 0.35), (0.36, 0.55), (0.5, 1.05), (0.42, 1.3), (0.16, 1.45)], M, 9)
        helmet(0, 1.75, 0, 0.3)
        for q in (-1, 1):
            limb("marmol", (q * 0.45, 1.2, 0), (q * 0.72, 0.75, 0.15), 0.19, 0.12, M)
            for a, L in ((38, h * 0.95), (62, h * 0.85)):
                flag(q * 0.2, 0.2, -0.25, q * a, L)
        limb("marmol", (-1.2, 0.12, 0.35), (1.1, 0.22, 0.35), 0.14, 0.14, M, 6)
        disc("marmol", 0.62, 0.45, 0.42, M, 0.62, 10); ring("marmol", 0.62, 0.45, 0.32, 0.45, M, 0.66, 10)


def child(x, y, z, arm):
    person("marmol", x, y + 0.42, z, 1.9, M, 0, "sit", arm)
    bx("marmol", x - 0.45, x + 0.45, y, y + 0.5, z - 0.5, z + 0.15, M)
    for q in (-1, 1):
        for a, L in ((48, 1.9), (70, 1.7)):
            flag(x + q * 0.15, y + 0.15, z - 0.55, q * a, L)


def arms():
    """The royal arms with Fame blowing her trumpet and a Genius (z = 0 is the face they lean on)."""
    P = [(0, 0), (0.55, 0.35), (0.95, 1.0), (1.0, 1.9), (0.85, 2.5), (0.95, 3.0), (0.4, 3.15), (-0.4, 3.15), (-0.95, 3.0), (-0.85, 2.5), (-1.0, 1.9), (-0.95, 1.0), (-0.55, 0.35)]
    slab("marmol", P, 0.0, 0.55, M)
    slab("marmol", [(u * 0.7, 0.45 + y * 0.72) for u, y in P], 0.5, 0.72, np.array(M) * 0.93, back=False)
    from archkit import lat
    lat("marmol", [(0.62, 3.2), (0.7, 3.55), (0.85, 3.75), (0.78, 4.05), (0.4, 4.35), (0.1, 4.45)], M, 10, 0, 0.2)
    ball("marmol", 0, 4.55, 0.2, 0.16, M, 6)
    bx("marmol", -0.05, 0.05, 4.65, 5.2, 0.15, 0.25, M); bx("marmol", -0.2, 0.2, 4.92, 5.02, 0.15, 0.25, M)
    person("marmol", -1.45, 1.35, 0.35, 2.9, M, 20, "sit", 1, wings=True)
    limb("marmol", (-1.9, 0.2, 0.3), (-0.9, 1.5, 0.45), 0.5, 0.45, M, 6)
    person("marmol", 1.35, 0.5, 0.45, 1.9, M, -20, "sit", -1)
    for a, b in (((0.9, 2.7), (1.75, 2.2)), ((1.75, 2.2), (2.05, 1.3)), ((2.05, 1.3), (1.5, 0.4)), ((1.5, 0.4), (0.5, 0.15))):
        limb("marmol", (a[0], a[1], 0.15), (b[0], b[1], 0.2), 0.24, 0.24, M, 5)


def garland(u, y, w):
    rect("marmol", u - 1.6, u + 1.6, y - 0.95, y + 0.95, S, w)
    p = [(u + 1.15 * math.cos(t), y + 0.35 - 0.75 * math.sin(t)) for t in np.linspace(0, math.pi, 7)]
    for a, b in zip(p, p[1:]):
        limb("marmol", (a[0], a[1], w + 0.1), (b[0], b[1], w + 0.1), 0.2, 0.2, M, 5)
    for q in (-1, 1):
        limb("marmol", (u + q * 1.15, y + 0.7, w + 0.08), (u + q * 1.2, y - 0.6, w + 0.08), 0.12, 0.2, M, 5)


def cornucopia(u, y, w):
    rect("marmol", u - 1.55, u + 1.55, y - 1.25, y + 1.25, S, w)
    for q in (-1, 1):
        limb("marmol", (u - q * 0.95, y - 0.85, w + 0.08), (u + q * 0.55, y + 0.35, w + 0.14), 0.06, 0.3, M, 6)
        for a, b, r in ((0.55, 0.5, 0.3), (0.95, 0.65, 0.24), (0.45, 0.9, 0.22), (0.85, 0.25, 0.2)):
            ball("marmol", u + q * a, y + b, w + 0.12, r, M, 6)


def mask(u, y, w, lion):
    ball("marmol", u, y, w + 0.2, 0.42 if lion else 0.34, M, 8, (0.95, 1.15, 0.8))
    if lion:
        for i in range(9):
            t = 2 * math.pi * i / 9
            ball("marmol", u + 0.42 * math.cos(t), y + 0.46 * math.sin(t), w + 0.12, 0.17, M, 6)
        ball("marmol", u, y - 0.12, w + 0.5, 0.17, M, 6)
    else:
        for q in (-1, 1):
            limb("marmol", (u + q * 0.15, y + 0.3, w + 0.2), (u + q * 0.42, y + 0.45, w + 0.1), 0.09, 0.03, M, 4)
        limb("marmol", (u, y - 0.2, w + 0.3), (u, y - 0.42, w + 0.2), 0.24, 0.12, M, 5)


# ── The gate ─────────────────────────────────────────────────────────────────
A0, AS, SQ = op(0, 4.95, 0, 9.7, 2.475), 9.4, 6.0


def ped(u0, u1, w0, w1, west=False):
    """Pedestal: white foot, die and white cap."""
    f = "xXZ"
    bx("sillares", u0, u1, FND, 1.35, w0, w1, G, f)
    bx("marmol", u0 - 0.06, u1 + 0.06, FND, 0.38, w0, w1 + 0.06, S, f + "Y")
    bx("marmol", u0 - 0.08, u1 + 0.08, 1.35, 1.72, w0, w1 + 0.08, S, f + "Yy")


def face(east):
    """One façade; w = 0 is the middle plane of the gate."""
    # walls
    for q in (-1, 1):
        a, b = sorted((q * XC, q * XE))
        wall("sillares", a, b, FND, CAP, G, DS, [op(q * 10.95, 4.95, FND, AS, 2.475), op(q * 17.75, 3.2, FND, SQ, 0)], n=8)
        bx("sillares", *sorted((q * (XC - 0.01), q * XC)), FND, CAP, DS, DC, G, "X" if q > 0 else "x")
        # square opening: cornice over the lintel and the relief
        u = q * 17.75
        bx("marmol", u - 2.0, u + 2.0, 6.75, 7.05, DS, DS + 0.16, S, "xXZYy"); bx("marmol", u - 2.0, u + 2.0, 7.05, 7.3, DS, DS + 0.3, S, "xXZYy")
        (garland if east else cornucopia)(u, 8.75, DS + 0.08)
    wall("sillares", -XC, XC, FND, CAP, G, DC, [op(0, 4.95, FND, 9.7, 2.475)], n=8)
    # arches: archivolt, imposts, keystone with its mask, white spandrels on the west
    for u, ap, w, half in ((0, 9.7, DC, 0.62), (-10.95, AS, DS, 0.6), (10.95, AS, DS, 0.6)):
        o = (u, 4.95, ap - 2.475, ap, 2.475)
        for t, dw in ((half, 0.08), (half * 0.45, 0.14)):
            strip("sillares", curve(4.95, ap, 2.475, u, 8), curve(4.95 + 2 * t, ap + t, 2.475 + t, u, 8), G * 1.05, w + dw)
        for q in (-1, 1):
            a, b = sorted((u + q * 2.35, u + q * (2.475 + half + 0.1)))
            bx("marmol", a, b, ap - 2.475 - 0.32, ap - 2.475, w - 0.5, w + 0.2, S, "xXZYy")
        slab("marmol", [(u - 0.3, ap - 0.05), (u + 0.3, ap - 0.05), (u + 0.42, CAP - 0.1), (u - 0.42, CAP - 0.1)], w, w + 0.3, S, back=False)
        mask(u, ap + 0.75, w + 0.28, not east)
        if not east:
            for q in (-1, 1):
                P = [(u + q * 2.95, ap - 0.9), (u + q * 2.95, CAP - 0.15), (u + q * 0.62, CAP - 0.15), (u + q * 0.62, ap + 0.78), (u + q * 1.5, ap + 0.38), (u + q * 2.3, ap - 0.18)]
                flat("marmol", P, S, w + 0.05)
        elif u == 0 or True:                                   # fanned voussoirs of the east arches
            for t in (-58, -38, -19, 19, 38, 58):
                r = math.radians(t)
                c, s = math.cos(r), math.sin(r)
                bar("sillares", (u + 3.1 * s, ap - 2.475 + 3.1 * c), (u + 4.1 * s, min(CAP - 0.1, ap - 2.475 + 4.1 * c)), 0.05, G * 0.62, w + 0.02)
    # orders
    col = lambda u, w: column("sillares", u, w, 1.72, CAP, 0.56, G, "ionic", 12, "marmol", S)  # noqa: E731
    for q in (-1, 1):
        for u in (7.35, 15.0, 20.55):
            if east:
                col(q * u, DS + 0.28); ped(q * u - 0.85, q * u + 0.85, DS, DS + 1.1)
            else:
                ped(q * u - 0.78, q * u + 0.78, DS, DS + 0.4)
                pilaster("sillares", q * u, 1.72, CAP, 1.2, 0.25, G, DS, "ionic", "marmol", S)
        if east:
            for u in (3.95, 5.45):
                col(q * u, DC + 0.3)
            ped(min(q * 3.1, q * 6.25), max(q * 3.1, q * 6.25), DC, DC + 1.15)
        else:
            col(q * 4.0, DC + 0.3); ped(q * 4.0 - 0.85, q * 4.0 + 0.85, DC, DC + 1.15)
            ped(min(q * 4.85, q * 6.2), max(q * 4.85, q * 6.2), DC, DC + 0.4)
            pilaster("sillares", q * 5.5, 1.72, CAP, 1.15, 0.25, G, DC, "ionic", "marmol", S)


def coffers(u, ys, d):
    """The barrel of an arch: transverse ribs and the coffers between them, a little lighter."""
    r = 2.475
    T = np.linspace(0.12, math.pi - 0.12, 8)
    zs = np.linspace(-d + 0.7, d - 0.7, max(3, int(d * 0.85)) + 1)
    for z0, z1 in zip(zs, zs[1:]):
        for a, b in zip(T, T[1:]):
            a, b, e = a + 0.05, b - 0.05, r - 0.03
            m = (a + b) / 2
            P = [(u + e * math.cos(t), ys + e * math.sin(t), z) for t, z in ((a, z0 + 0.14), (a, z1 - 0.14), (b, z1 - 0.14), (b, z0 + 0.14))]
            add("sillares", P, G * 0.8, (-math.cos(m), -math.sin(m), 0))


def body():
    face(True)
    with at(180):
        face(False)
    # through the openings
    recess("sillares", op(0, 4.95, FND, 9.7, 2.475), 2 * DC, G * 0.95, G, DC, 1.0, False, n=8)
    coffers(0, 9.7 - 2.475, DC)
    for q in (-1, 1):
        recess("sillares", op(q * 10.95, 4.95, FND, AS, 2.475), 2 * DS, G * 0.95, G, DS, 1.0, False, n=8)
        coffers(q * 10.95, AS - 2.475, DS)
        recess("sillares", op(q * 17.75, 3.2, FND, SQ, 0), 2 * DS, G * 0.95, G, DS, 1.0, False)
        with at(90 * q, q * XE):                              # the ends: a tall blind panel between pilasters
            rect("sillares", -DS, DS, FND, CAP, G)
            for u in (-2.3, 2.3):
                ped(u - 0.72, u + 0.72, 0, 0.35); pilaster("sillares", u, 1.72, CAP, 1.2, 0.2, G, 0, "ionic", "marmol", S)
            rect("sillares", -1.2, 1.2, 7.6, 10.3, G2, 0.03); bx("marmol", -1.45, 1.45, 6.75, 7.2, 0, 0.18, S, "xXZYy")
    # entablature: one plan with a break over every column of the east face
    E, W = DS + 0.42, DS + 0.3
    half = [(XE + 0.25, -W), (XE + 0.25, E + 0.35), (19.8, E + 0.35), (19.8, E), (15.75, E), (15.75, E + 0.35), (14.25, E + 0.35), (14.25, E), (8.1, E), (8.1, E + 0.35), (6.45, E + 0.35), (6.45, DC + 0.75),
            (3.2, DC + 0.75), (3.2, DC + 0.3)]
    west = [(-4.85, -DC - 0.75), (-4.85, -DC - 0.3), (-6.45, -DC - 0.3), (-6.45, -W)]
    ent = half + [(-x, z) for x, z in half[::-1]] + [(x, z) for x, z in west[::-1]] + [(-x, z) for x, z in west]
    mould("sillares", ent, [(-0.12, CAP), (-0.12, CAP + 0.3), (-0.05, CAP + 0.32), (-0.05, CAP + 0.55), (0.06, CAP + 0.62), (0.06, CAP + 0.72), (-0.08, CAP + 0.74), (-0.08, 12.5),
                            (0.15, 12.75), (0.28, 12.95), (0.72, 13.15), (0.78, 13.5), (0.95, 13.72), (0.95, 13.9)], G)
    deck("lead", grow(ent, 0.95), 13.9, LEAD)
    under = [(x, z) for x, z in grow(ent, -0.12)]
    with at(0):
        from archkit import Mesh, cap
        m = cap(under, -CAP, tuple(G * 0.8)); m.v[:, 1] *= -1; m.f = m.f[:, ::-1]
        from archkit import mesh
        mesh("sillares", m)


def parapets():
    for q in (-1, 1):
        a, b = sorted((q * 7.0, q * XE))
        R = [(a, -2.75), (b, -2.75), (b, 2.95), (a, 2.95)]
        mould("sillares", R, [(0, 13.9), (0, 14.75), (0.1, 14.8), (0.1, 14.97)], G)
        deck("lead", grow(R, 0.1), 14.97, LEAD)
        for x in (15.0, 20.4):
            bx("sillares", q * x - 0.75, q * x + 0.75, 13.9, 15.05, 2.9, 3.35, G); bx("sillares", q * x - 0.75, q * x + 0.75, 13.9, 15.05, -3.15, -2.7, G)
            child(q * x, 15.05, 2.6, 1 if x > 18 else -q)
            with at(180, q * x, -2.55, 15.05):
                armour(0, 0, 0, 2.3)


ZA, YA, YB, YC = 4.55, 13.9, 18.75, 19.45
PA, PS = 6.35, 2.5
PR = (PA * PA + PS * PS) / (2 * PS)


def arc(x):
    return YC + PS - PR + math.sqrt(PR * PR - x * x)


def attic():
    H = [(5.95, 0), (5.95, ZA + 0.3), (3.0, ZA + 0.3), (3.0, ZA)]
    B = [(5.95, -ZA), (5.3, -ZA), (5.3, -ZA - 0.3), (3.85, -ZA - 0.3), (3.85, -ZA)]
    R = H + [(-x, z) for x, z in H[::-1]][:-1] + [(-x, z) for x, z in B] + [(x, z) for x, z in B[::-1]]
    mould("sillares", R, [(0.25, YA), (0.25, 15.45), (0.0, 15.6), (0.0, YB)], G)
    mould("sillares", R, [(0.0, YB), (0.18, YB + 0.18), (0.42, YB + 0.3), (0.5, YB + 0.5), (0.5, YC)], G * 1.03)
    deck("lead", grow(R, 0.5), YC, LEAD)
    for q in (-1, 1):                                          # scrolls at the ends
        P = [(5.95, YA), (7.65, YA), (7.75, 14.6), (7.5, 15.15), (7.0, 15.35), (6.6, 15.75), (6.35, 16.5), (6.3, 17.2), (5.95, 17.3)]
        for z0, z1 in ((2.9, ZA + 0.25), (-ZA - 0.25, -2.9)):
            slab("sillares", [(q * x, y) for x, y in P], z0, z1, G)
        with at(90 * q, q * 5.95):
            for u in (-3.6, 3.6):
                rect("sillares", u - 0.75, u + 0.75, 15.6, YB, G * 1.04, 0.12)
    # east face
    w = ZA + 0.3
    for q in (-1, 1):
        for x in (3.75, 5.2):                                  # fluted pilasters with their guttae
            u = q * x
            rect("sillares", u - 0.5, u + 0.5, 15.6, YB, G * 0.7, w + 0.04)
            for k in (-0.36, 0, 0.36):
                bx("sillares", u + k - 0.13, u + k + 0.13, 15.6, YB - 0.55, w, w + 0.16, G * 1.05, "xXZY")
                rect("marmol", u + k - 0.1, u + k + 0.1, 15.75, 16.75, S, w + 0.18)
                disc("marmol", u + k, YB - 0.28, 0.11, S, w + 0.12, 6)
        person("marmol", q * 2.6, 16.6, ZA + 0.15, 1.35, M, 0, "stand", 0, wings=True)
    plaque(ZA, 0.12)
    p = [(-1.4, 15.35), (-0.7, 15.2), (0, 15.15), (0.7, 15.2), (1.4, 15.35)]
    for a, b in zip(p, p[1:]):
        limb("marmol", (a[0], a[1], ZA + 0.3), (b[0], b[1], ZA + 0.3), 0.2, 0.2, M, 6)
    # west face
    with at(180):
        plaque(ZA, 0.12)
        for q in (-1, 1):
            u = q * 4.58
            rect("marmol", u - 0.38, u + 0.38, 15.75, 17.35, S, ZA + 0.36)
            bx("sillares", u - 0.5, u + 0.5, 17.4, YB, ZA + 0.3, ZA + 0.42, G * 1.05, "xXZy")
            for k in (-0.3, 0, 0.3):
                bx("marmol", u + k - 0.1, u + k + 0.1, 17.6, 18.4, ZA + 0.42, ZA + 0.5, S, "xXZYy")
            bx("marmol", q * 2.35 - 0.45, q * 2.35 + 0.45, 15.5, 15.7, ZA, ZA + 0.2, S, "xXZYy")
    # segmental pediment: whole on the west and behind, broken on the east round the arms
    N = 16
    X = np.linspace(-PA, PA, N + 1)
    top = [(x, arc(x)) for x in X]
    zb, zf = -ZA - 0.45, ZA + 0.35
    for (a, ya), (b, yb) in zip(top, top[1:]):                 # lead barrel with its ribs
        add("lead", [(a, ya, zb), (b, yb, zb), (b, yb, zf), (a, ya, zf)], LEAD, (0, 1, 0))
    for z in np.linspace(zb + 0.9, zf - 0.9, 7):
        for (a, ya), (b, yb) in zip(top, top[1:]):
            add("lead", [(a, ya + 0.07, z - 0.06), (b, yb + 0.07, z - 0.06), (b, yb + 0.07, z + 0.06), (a, ya + 0.07, z + 0.06)], np.array(LEAD) * 1.12, (0, 1, 0))
    flat("sillares", [(-PA, YC)] + [(PA, YC)] + top[::-1][1:-1], G2, zf - 0.02)
    with at(180):
        flat("sillares", [(-PA, YC)] + [(PA, YC)] + top[::-1][1:-1], G2, -zb - 0.02)
        rake([(x, y) for x, y in top], -zb, 0.25)
        tri = [(-5.25, YC), (0, 21.45), (5.25, YC)]
        slab("sillares", tri, -zb, -zb + 0.35, G2, back=False)
        rake([(-5.45, YC), (0, 21.6), (5.45, YC)], -zb + 0.35, 0.3)
        for q in (-1, 1):
            with at(0, q * 2.9, ZA - 0.35, 20.75):
                armour(0, 0, 0, 2.0)
                limb("marmol", (q * 0.3, 0.2, 0.3), (q * 1.9, -0.75, 0.3), 0.4, 0.2, M, 6)
    for q in (-1, 1):
        xs = np.linspace(2.75, PA + 0.05, 7)
        up_ = [(q * x, arc(min(x, PA)) + 0.12) for x in xs]
        slab("sillares", [(q * 2.75, YC)] + up_ + [(q * (PA + 0.05), YC)], zf - 0.3, zf + 0.25, G2)
        rake(up_, zf + 0.25, 0.3, back=0.6)
    with at(0, 0, zf + 0.05, 19.75):
        arms()


def rake(pts, w, d, back=0.0):
    """The raking cornice along a line of points."""
    if pts[0][0] > pts[-1][0]:
        pts = pts[::-1]
    for (a, ya), (b, yb) in zip(pts, pts[1:]):
        L = math.hypot(b - a, yb - ya)
        nx, ny = (ya - yb) / L, (b - a) / L
        lo = lambda x, y, t: (x - nx * t, y - ny * t)          # noqa: E731
        (a1, y1), (b1, z1) = lo(a, ya, 0.42), lo(b, yb, 0.42)
        add("sillares", [(a1, y1, w), (b1, z1, w), (b, yb - 0.2, w + d), (a, ya - 0.2, w + d)], G * 1.0, (0, -0.5, 1))
        add("sillares", [(a, ya - 0.2, w + d), (b, yb - 0.2, w + d), (b, yb + 0.04, w + d), (a, ya + 0.04, w + d)], G * 1.05, (0, 0, 1))
        add("lead", [(a, ya + 0.04, w + d), (b, yb + 0.04, w + d), (b, yb + 0.04, w - 0.3 - back), (a, ya + 0.04, w - 0.3 - back)], LEAD, (nx, ny, 0))


def plaque(w, d):
    bx("marmol", -2.15, 2.15, 16.0, 17.85, w, w + d, S, "xXZYy")
    for t, y, px in (("REGE CAROLO III", 17.72, 0.05), ("ANNO", 17.16, 0.05), ("MDCCLXXVIII", 16.6, 0.055)):
        letters(t, y, w + d + 0.012, px)


body(); parapets(); attic()
# the paving the gate stands on (also the floor of the five passages)
bx("suelo", -XE - 2.2, XE + 2.2, -1.6, 0.06, -DC - 2.4, DC + 2.4, (0.80, 0.78, 0.735), "xXzZY")
save("Q1140634", look={"lead": {"roughness": 0.6}})
