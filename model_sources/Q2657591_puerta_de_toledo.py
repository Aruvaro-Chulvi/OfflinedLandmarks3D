"""
Puerta de Toledo (Q2657591), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Antonio López Aguado (1764–1831), 1817–1827, sculpture designed by José Ginés and carved by Ramón Barba and
Valeriano Salvatierra; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 335232793 and its building:parts: outline 28.5 × 6.9 m; roundabout island: way 95565004.
- Heights: the cameras of «Puerta de Toledo - Sur (2011).JPG» and «Puerta de Toledo - Norte (2011).JPG» solved together from
  the plan (47 points, 6 px of error): lintels of the side openings 7.5 m, springing of the arch 8.15 m, crown 10.8 m, end
  buttresses 9.4 m, main cornice 15.0 m, cornice of the attic 20.2 m, foot of the sculpture 21.9 m, top ~26.5 m (±0.7 m).
- The south face has two fluted half-columns beside the arch and pilasters at the ends; the north face only pilasters.
The sculpture is stylised. The island falls about 2.6 m from north to south (IGN MDT05) and the model follows it.

Axes (docs/MODEL_SPEC.md): +Y up, the south façade faces +Z, +X to the east-south-east, origin on the ground in the middle of
the central arch.

    python model_sources/Q2657591_puerta_de_toledo.py   -> models/Q2657591/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import (add, at, ball, bx, cap, column, curve, disc, grow, lat, letters, limb, mesh, mould, op, person, pilaster,  # noqa: E402
                     recess, rect, ring, save, side, sides, slab, strip, wall)

G = np.array((0.84, 0.825, 0.80))         # grey granite
S = np.array((0.94, 0.925, 0.885))        # limestone: panels, strings, capitals
M = np.array((0.97, 0.96, 0.93))          # sculpture
IRON = (0.17, 0.17, 0.18)
FND = -3.5
DS, DC, DB = 2.95, 3.25, 2.05             # half depths: side bodies, centre, end buttresses
XC, XE, XB = 5.35, 12.3, 14.25
CAP, ENT = 12.85, 15.0
SLOPE = -0.07


def flutes(u, w, wd, y0, y1):
    for k in range(5):
        x = u + (k - 2) * wd / 5.6
        rect("sillares", x - wd * 0.045, x + wd * 0.045, y0, y1, G * 0.72, w)


def ped(u, hw, w0, w1):
    bx("sillares", u - hw, u + hw, FND, 2.55, w0, w1, G, "xXZ")
    bx("sillares", u - hw - 0.07, u + hw + 0.07, FND, 0.45, w0, w1 + 0.07, G * 0.96, "xXZY")
    bx("marmol", u - hw - 0.1, u + hw + 0.1, 2.55, 2.95, w0, w1 + 0.1, S, "xXZYy")


def face(south):
    arch, sq = op(0, 5.5, FND, 10.8, 2.75), 7.5
    for q in (-1, 1):
        a, b = sorted((q * XC, q * XE))
        wall("sillares", a, b, FND, CAP, G, DS, [op(q * 7.5, 3.2, FND, sq, 0)])
        bx("sillares", *sorted((q * (XC - 0.01), q * XC)), FND, CAP, DS, DC, G, "X" if q > 0 else "x")
        u = q * 7.5
        bx("marmol", u - 1.95, u + 1.95, 8.15, 8.45, DS, DS + 0.1, S, "xXZYy"); bx("marmol", u - 2.0, u + 2.0, 8.45, 8.75, DS, DS + 0.24, S, "xXZYy")
        rect("marmol", u - 1.65, u + 1.65, 9.3, 12.2, S * 0.97, DS + 0.05)
        for k in (0, 1):
            rect("sillares", u - 1.65, u + 1.65, 10.22 + k, 10.25 + k, G * 0.8, DS + 0.07)
        ped(q * 10.65, 0.95, DS, DS + 0.4)
        pilaster("sillares", q * 10.65, 2.95, CAP, 1.35, 0.28, G * 1.03, DS, "ionic", "marmol", S); flutes(q * 10.65, DS + 0.3, 1.35, 3.6, 11.9)
        if south:
            ped(q * 4.35, 1.15, DC, DC + 1.05); column("sillares", q * 4.35, DC + 0.3, 2.95, CAP, 0.68, G * 1.03, "ionic", 16, "marmol", S, flutes=True)
        else:
            ped(q * 4.35, 1.0, DC, DC + 0.4)
            pilaster("sillares", q * 4.35, 2.95, CAP, 1.4, 0.28, G * 1.03, DC, "ionic", "marmol", S); flutes(q * 4.35, DC + 0.3, 1.4, 3.6, 11.9)
    wall("sillares", -XC, XC, FND, CAP, G, DC, [arch], n=10)
    for t, dw in ((0.75, 0.08), (0.36, 0.15)):
        strip("sillares", curve(5.5, 10.8, 2.75, 0, 10), curve(5.5 + 2 * t, 10.8 + t, 2.75 + t, 0, 10), G * 1.05, DC + dw)
    for q in (-1, 1):
        bx("marmol", *sorted((q * 2.6, q * 3.45)), 7.72, 8.08, DC - 0.6, DC + 0.2, S, "xXZYy")


def body():
    face(True)
    with at(180):
        face(False)
    recess("sillares", op(0, 5.5, FND, 10.8, 2.75), 2 * DC, G * 0.95, G, DC, 1.0, False, n=10)
    for q in (-1, 1):
        recess("sillares", op(q * 7.5, 3.2, FND, 7.5, 0), 2 * DS, G * 0.95, G, DS, 1.0, False)
        with at(90 * q, q * XE):
            rect("sillares", -DS, DS, FND, CAP, G)
        # the end buttresses with their white string
        x0, x1 = sorted((q * (XE - 0.2), q * XB))
        bx("sillares", x0, x1, FND, 9.4, -DB, DB, G, "xXzZY"); bx("marmol", x0, x1 + 0 if q < 0 else x1 + 0.12, 8.1, 8.4, -DB - 0.12, DB + 0.12, S, "xXzZYy")
        a, b = sorted((q * (XE - 0.2), q * (XB + 0.26)))
        bx("marmol", a, b, 8.4, 8.65, -DB - 0.26, DB + 0.26, S, "xXzZYy"); bx("sillares", *sorted((q * XE, q * (XB + 0.08))), FND, 0.45, -DB - 0.08, DB + 0.08, G * 0.95)
        # iron rail with spikes under the arch
    for y in (8.0, 8.35):
        bx("hierro", -2.75, 2.75, y - 0.04, y + 0.04, -0.04, 0.04, IRON)
    for k in range(-16, 17):
        x = k * 0.165
        bx("hierro", x - 0.025, x + 0.025, 7.95, 8.62, -0.02, 0.02, IRON, "xXzZ")
    # entablature, breaking forward over the centre (more on the south, over the half-columns)
    R = [(-XE, -DS), (-XC, -DS), (-XC, -DC - 0.05), (XC, -DC - 0.05), (XE - 6.95, -DS), (XE, -DS), (XE, DS), (XC, DS), (XC, DC + 0.55), (-XC, DC + 0.55), (-XC, DS), (-XE, DS)]
    mould("sillares", R, [(-0.1, CAP), (0.05, CAP), (0.05, CAP + 0.28), (0.12, CAP + 0.3), (0.12, CAP + 0.6), (0.2, CAP + 0.68), (0.02, CAP + 0.72), (0.02, 14.1), (0.22, 14.2), (0.22, 14.42), (0.6, 14.55), (0.62, 14.8), (0.75, ENT), (-0.6, ENT + 0.06)], G, top=G * 0.95)
    m = cap(R, -CAP, tuple(G * 0.85)); m.v[:, 1] *= -1; m.f = m.f[:, ::-1]; mesh("sillares", m)
    P = grow(R, 0.22)
    for a, b, L in sides(P):                                    # dentils
        if L < 2:
            continue
        with side(a, b):
            n = int(L / 0.42)
            for k in range(n):
                u = -L / 2 + (k + 0.5) * L / n
                bx("sillares", u - 0.1, u + 0.1, 14.22, 14.42, 0, 0.12, G * 1.05, "xXZy")


def attics():
    for q in (-1, 1):
        a, b = sorted((q * 4.9, q * 11.9))
        bx("sillares", a, b, ENT, 16.05, -2.6, 2.6, G); bx("sillares", *sorted((q * 4.9, q * 10.0)), 16.05, 17.05, -1.85, 1.85, G); bx("sillares", *sorted((q * 4.9, q * 10.08)), 16.85, 17.05, -1.93, 1.93, G * 1.05)
        trophy(q * 7.55, 17.05)
    A = 4.85
    R = [(-A, -3.0), (A, -3.0), (A, 3.0), (-A, 3.0)]
    mould("sillares", R, [(0.12, ENT), (0.12, 15.75), (0.0, 15.85), (0.0, 19.35), (0.12, 19.4), (0.16, 19.6), (0.45, 19.75), (0.5, 20.2), (-0.5, 20.25)], G, top=G)
    for hx, hz, y0, y1 in ((3.75, 2.5, 20.2, 20.85), (3.35, 2.2, 20.85, 21.4), (3.0, 1.95, 21.4, 21.9)):
        bx("sillares", -hx, hx, y0, y1, -hz, hz, G)
    for ang in (0, 180):
        with at(ang):
            bx("marmol", -3.55, 3.55, 16.45, 19.15, 3.0, 3.08, S, "xXZYy")
            for t, y in (("FERNANDO VII R. H. OPTATISSIMO REDVCI", 18.92), ("TYRANNIDE GALLORVM EXCVSSA", 18.44), ("ORDO MATRITENSVM", 17.96), ("FIDEI VICTORIAE LAETITIAE MONVMENTVM D", 17.48), ("ANN M DCCC XX VII", 17.0)):
                letters(t, y, 3.1, 0.0275)


def flag(x, y, z, a, L, lean=0.0):
    s, c = math.sin(math.radians(a)), math.cos(math.radians(a))
    e = (x + s * L, y + c * L, z + lean)
    limb("marmol", (x, y, z), e, 0.05, 0.03, M, 4); ball("marmol", *e, 0.07, M, 5)
    t, m, b = (x + s * L * 0.96, y + c * L * 0.96), (x + s * L * 1.02 + 0.25 * (1 if a > 0 else -1), y + c * L * 0.4), (x + s * L * 0.2, y + c * L * 0.2)
    for n in (1, -1):
        add("marmol", [(t[0], t[1], z + lean), (m[0], m[1], z + lean * 0.6 + 0.2), (b[0], b[1], z)], M * 0.98, (0, 0, n))


def helmet(x, y, z, r):
    ball("marmol", x, y, z, r, M, 8, (0.9, 1.05, 1)); lat("marmol", [(r * 1.1, 0), (r * 1.15, r * 0.2), (r * 0.8, r * 0.5)], M, 8, x, z, y)
    lat("marmol", [(r * 0.35, 0), (r * 0.7, r * 0.6), (r * 0.8, r * 0.9), (r * 0.3, r * 1.1)], M, 7, x, z, y + r * 0.9)


def trophy(x, y):
    """Armour with its plumed helmet between flags, shield, drum, cannon and shot; the same on both faces."""
    with at(0, x, 0, y):
        lat("marmol", [(1.9, 0), (1.6, 0.25), (1.0, 0.5), (0.4, 0.6)], M * 0.97, 8)
        lat("marmol", [(0.62, 0.5), (0.45, 0.95), (0.42, 1.2), (0.62, 1.75), (0.5, 2.05), (0.18, 2.2)], M, 10); helmet(0, 2.5, 0, 0.33)
        for q in (-1, 1):
            limb("marmol", (q * 0.55, 1.9, 0), (q * 0.95, 1.2, 0.1), 0.22, 0.13, M)
            for z in (-0.35, 0.35):
                for a, L in ((24, 2.6), (45, 2.5), (64, 2.3)):
                    flag(q * 0.3, 0.3, z, q * a, L, z * 0.8)
        for s in (1, -1):
            disc_(0.75 * s, 0.8, 0.95 * s, 0.6, s)
            limb("marmol", (-0.6 * s, 0.35, 0.95 * s), (-2.2 * s, 0.62, 1.1 * s), 0.24, 0.17, M, 8)
            limb("marmol", (1.75 * s, 0.05, 1.0 * s), (1.95 * s, 0.6, 1.15 * s), 0.3, 0.34, M, 8)
            for u, v in ((-0.2, 0.2), (0.15, 0.2), (-0.02, 0.5)):
                ball("marmol", u * s, v, 1.45 * s, 0.18, M, 6)


def disc_(x, y, z, r, s, k=1.0):
    with at(0 if s > 0 else 180, x, z):
        lat_ = [(u * k, y + v) for u, v in ((r * math.cos(t), r * 1.25 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 14)[:-1])]
        slab("marmol", lat_, 0.0, 0.16, M); ring("marmol", 0, y, r * 0.5, r * 0.62, M * 0.92, 0.18, 10)


def crown():
    y = 21.9
    lat("marmol", [(2.5, 0), (2.2, 0.3), (1.3, 0.6), (0.3, 0.75)], M * 0.97, 9, 0, 0, y)
    # south: Spain standing with her spear by a shield on two hemispheres, between the provinces and the arts
    person("marmol", -0.35, y + 0.6, 0.45, 3.55, M, 0, "stand", 0); helmet(-0.35, y + 4.15, 0.55, 0.24)
    limb("marmol", (-0.95, y + 0.9, 0.85), (-1.0, y + 4.55, 0.85), 0.05, 0.03, M, 4)
    disc_(0.65, y + 2.35, 0.9, 0.72, 1)
    for x in (0.25, 0.95):
        ball("marmol", x, y + 1.05, 1.15, 0.5, M, 10)
    person("marmol", 1.95, y + 0.75, 0.6, 3.1, M, 20, "sit", 0); person("marmol", -1.95, y + 0.75, 0.6, 3.1, M, -20, "sit", 1)
    ball("marmol", -0.75, y + 0.65, 1.45, 0.42, M, 8, (1, 0.9, 1.1)); limb("marmol", (-1.6, y + 0.35, 1.3), (-0.8, y + 0.55, 1.4), 0.35, 0.3, M, 7)
    # north: the arms of Madrid between two children, banners and arms
    disc_(0.0, y + 2.0, -0.95, 0.85, -1); lat("marmol", [(0.5, 0), (0.58, 0.18), (0.62, 0.5), (0.5, 0.52)], M, 10, 0, -0.95, y + 3.05)
    for q in (-1, 1):
        person("marmol", q * 1.15, y + 0.8, -1.05, 1.75, M, 180 - 15 * q, "stand", 0, robe=False)
        for a, L in ((34, 2.6), (52, 2.8), (70, 2.7)):
            flag(q * 0.4, y + 0.9, -0.6, q * a, L, -0.4)


# ── The island ───────────────────────────────────────────────────────────────
ISLAND = [(-16.8, -7.1), (-17.8, -3.2), (-17.9, 0.8), (-17.1, 4.7), (-15.5, 8.4), (-13.1, 11.6), (-9.9, 14.3),
          (-6.2, 16.2), (-2.2, 17.2), (2.0, 17.3), (6.1, 16.4), (9.9, 14.6), (13.2, 12.1), (15.8, 8.8), (17.6, 5.1),
          (18.5, 1.0), (18.5, -3.1), (17.5, -7.2), (15.6, -10.9), (13.1, -13.9), (9.9, -16.4), (6.3, -18.1),
          (2.3, -18.9), (-1.7, -18.9), (-5.6, -18.0), (-9.3, -16.3), (-12.4, -13.8), (-15.0, -10.7)]


def tilt(mat, R, top, c, skirt=0.0, sc=None, smat=None):
    m = cap(R, 0.0, tuple(c)); m.v[:, 1] = SLOPE * m.v[:, 2] + top; mesh(mat, m)
    if skirt:
        A = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(R, R[1:] + R[:1]))
        for a, b in zip(R, R[1:] + R[:1]):
            n = (b[1] - a[1], 0, -(b[0] - a[0]))
            n = n if A > 0 else (-n[0], 0, -n[2])
            ya, yb = SLOPE * a[1] + top, SLOPE * b[1] + top
            add(smat or mat, [(a[0], ya - skirt, a[1]), (b[0], yb - skirt, b[1]), (b[0], yb, b[1]), (a[0], ya, a[1])], sc if sc is not None else c, n)


def island():
    tilt("suelo", ISLAND, 0.05, S * 0.86, 2.0)
    south, north = [], []
    inner = [(x * 0.975, z * 0.975) for x, z in ISLAND]
    south = [p for p in inner if p[1] > 5.5]
    north = [p for p in inner if p[1] < -5.5]
    xs = lambda z: (-16.4 if z > 0 else -16.9, 16.9 if z > 0 else 17.2)  # noqa: E731
    south = [(xs(1)[0], 5.0)] + south + [(xs(1)[1], 5.0)]
    north = [(xs(-1)[1], -5.0)] + north[: 0] + sorted([p for p in inner if p[1] < -5.5], key=lambda p: math.atan2(p[1], p[0]), reverse=True) + [(xs(-1)[0], -5.0)]
    grass, red, soil = (0.46, 0.58, 0.32), (0.80, 0.36, 0.33), (0.45, 0.36, 0.28)
    for R in (south, north):
        tilt("cesped", R, 0.12, grass)
    for s in (1, -1):                                           # flower beds: a segment of the circle, as on the orthophoto
        Q = [(-10.6, s * 6.0)] + [(10.6 * math.sin(t), s * (6.0 + 6.4 * math.cos(t))) for t in np.linspace(-1.35, 1.35, 13)] + [(10.6, s * 6.0)]
        tilt("cesped", Q, 0.42, red, 0.4, soil)


body(); attics(); crown(); island()
save("Q2657591", look={"lead": {"roughness": 0.6}})
