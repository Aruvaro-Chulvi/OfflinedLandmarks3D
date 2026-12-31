"""
Temple of Debod (Q1140249), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: a Nubian temple begun about 200 BC by King Adikhalamani of Meroë and enlarged by the Ptolemies; given by Egypt
to Spain and rebuilt in Madrid between 1970 and 1972 by Martín Almagro Basch. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap (relation 6432785, gateways, terrace and pools) and the PNOA orthophoto: temple 12.6 × 20.0 m, annex (mammisi)
  5.9 × 4.5 m, terrace 31 × 35 m, stone causeway 14–16 m wide and 53 m long in the middle of a pool of 41 × 68 m, two gateways
  of 3.6–3.9 × 2.4–3.1 m, and behind the temple a second pool of 26 × 40 m with a round end.
- Heights: the cameras of «Debod temple and gates.jpg» and «Temple of Debod 187.jpg» solved together from the
  plan (36 points, 9 px of error): temple 6.2 m above its terrace, annex 3.7 m, both gateways 5.9 m, doorway 4.5 m.
- «Debod Fachada 01.JPG», «Debod Fachada 04.JPG»: four columns with two kinds of composite capitals, screen walls with a small
  cavetto between them, the tall doorway in the middle, roll moulding and cavetto cornice along the façade.
Not modelled: the inner chapels and their reliefs.

Axes (docs/MODEL_SPEC.md): +Y up, the entrance of the temple faces +Z (heading 77.6°), origin on the ground at the centroid of
the OSM outline of the temple; y = 0 is the walk around the pools.

    python model_sources/Q1140249_templo_de_debod.py   -> models/Q1140249/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, ball, bx, cap, disc, grow, lat, limb, mould, person, rect, save, side, up  # noqa: E402
from meshkit import Mesh, offset  # noqa: E402,F401

rng = np.random.default_rng(200)
SA = np.array((0.90, 0.835, 0.745))       # sandstone
SD = np.array((0.84, 0.765, 0.68))        # the more weathered gateways
GR = np.array((0.78, 0.775, 0.755))       # granite
PV = np.array((0.80, 0.785, 0.75))        # paving
BED = np.array((0.42, 0.45, 0.42))
WA = (0.30, 0.38, 0.37)
DK = (0.17, 0.14, 0.12)
FND = -4.0
AX, WL, CW0, CW1, LT, PT, TOP, AN = 0.9, 0.1, 0.35, 0.8, 0.85, 1.15, 7.4, 4.9
TEMPLE = [(-5.4, -10.6), (7.2, -10.6), (7.2, 9.4), (-5.4, 9.4)]
ANNEX = [(-11.3, 3.8), (-5.2, 3.8), (-5.2, 8.3), (-11.3, 8.3)]
TERR = [(-13.5, -16.4), (15.3, -16.4), (17.6, 14.8), (-15.2, 14.8)]
LAND = [(-15.2, 14.8), (17.6, 14.8), (17.9, 18.7), (-15.6, 18.7)]
CAUSE = [(-5.9, 18.7), (7.8, 18.7), (9.2, 72.3), (-7.0, 72.3)]
POOL = [(-15.6, 18.7), (17.9, 18.7), (21.6, 87.0), (-19.6, 87.0)]
REAR = [(-11.7, -28.2), (13.6, -28.2), (11.3, -57.0)] + [(0.7 + 10.6 * math.cos(t), -57.0 - 10.2 * math.sin(t)) for t in np.linspace(0, math.pi, 13)[1:-1]] + [(-9.9, -57.0)]
BAT = 0.055                               # batter of the walls, metres per metre


def wall_course(a, b, y0, y1, c, t0=0.0, t1=0.0, rough=0.0, h=0.5):
    """A battered wall in courses: side(a, b); t0/t1 give the batter at the ends (corners). Every course a little apart."""
    L = math.dist(a, b)
    n = max(1, round((y1 - y0) / h))
    with side(a, b):
        for k in range(n):
            p, q = y0 + (y1 - y0) * k / n, y0 + (y1 - y0) * (k + 1) / n
            wp, wq = -BAT * (p - y0), -BAT * (q - y0)
            m = max(1, int(L / 1.25)) if rough else 1
            E = np.linspace(0, 1, m + 1)
            if m > 1:
                E[1:-1] += rng.uniform(-0.12, 0.12, m - 1) + (0.25 / m if k % 2 else -0.25 / m)
            for i in range(m):
                e = rng.uniform(0, rough) if rough else 0.0
                xs = [(-L / 2 - t0 * wp) + (L + (t0 + t1) * wp) * E[i], (-L / 2 - t0 * wp) + (L + (t0 + t1) * wp) * E[i + 1]]
                xt = [(-L / 2 - t0 * wq) + (L + (t0 + t1) * wq) * E[i], (-L / 2 - t0 * wq) + (L + (t0 + t1) * wq) * E[i + 1]]
                cc = c * rng.uniform(0.94, 1.05)
                add("sillares", [(xs[0], p, wp + e), (xs[1], p, wp + e), (xt[1], q, wq + e), (xt[0], q, wq + e)], cc, (0, 0, 1))


def cornice_run(a, b, y, c, ov=0.55, torus=True):
    """Roll moulding, cavetto and fillet along a wall whose face at height y is the segment a-b."""
    L = math.dist(a, b)
    with side(a, b):
        P = [(0, 0), (0.09, 0.03), (0.12, 0.1), (0.09, 0.17), (0.0, 0.2), (0.02, 0.4), (0.14, 0.6), (ov * 0.75, 0.75), (ov, 0.78), (ov, 0.98), (-0.3, 1.0)]
        for (w0, y0), (w1, y1) in zip(P, P[1:]):
            n = (0, w0 - w1 + 1e-6, y1 - y0)
            add("sillares", [(-L / 2 - max(w0, 0), y + y0, w0), (L / 2 + max(w0, 0), y + y0, w0), (L / 2 + max(w1, 0), y + y1, w1), (-L / 2 - max(w1, 0), y + y1, w1)], c, n)


def ring_at(R, d):
    return [tuple(p) for p in grow(R, d)][::-1]


def temple():
    yb = TOP - 1.0                                              # top of the battered wall, under the roll
    B = -BAT * (yb - PT)
    a, b, c, d = TEMPLE                                         # rear left, rear right, front right, front left
    wall_course(b, a, PT, yb, SA, 1, 1); wall_course(c, b, PT, yb, SA, 1, 1); wall_course(a, d, PT, yb, SA, 1, 1)
    q = [(a[0] - B, a[1] - B), (b[0] + B, b[1] - B), (c[0] + B, c[1] + B), (d[0] - B, d[1] + B)]
    for i, j in ((1, 0), (2, 1), (0, 3), (3, 2)):
        cornice_run(q[i], q[j], yb, SA * 1.02)
    # the front with its wide opening
    zf = d[1]
    x0, x1, yo = AX - 4.45, AX + 4.45, 5.75
    f = lambda y: zf - BAT * (y - PT)                           # noqa: E731
    e = lambda y, s: (d[0] - (-BAT) * (y - PT)) if s < 0 else (c[0] - BAT * (y - PT))  # noqa: E731
    for s, xi in ((-1, x0), (1, x1)):
        for k in range(9):
            p, r = PT + (yo - PT) * k / 9, PT + (yo - PT) * (k + 1) / 9
            add("sillares", [(e(p, s), p, f(p)), (xi, p, f(p)), (xi, r, f(r)), (e(r, s), r, f(r))], SA * rng.uniform(0.95, 1.05), (0, 0, 1))
        add("sillares", [(xi, PT, f(PT)), (xi, PT, 6.4), (xi, yo, 6.4), (xi, yo, f(yo))], SA * 0.93, (-s, 0, 0))
    add("sillares", [(e(yo, -1), yo, f(yo)), (e(yo, 1), yo, f(yo)), (e(yb, 1), yb, f(yb)), (e(yb, -1), yb, f(yb))], SA, (0, 0, 1))
    add("sillares", [(x0, yo, f(yo)), (x1, yo, f(yo)), (x1, yo, 6.4), (x0, yo, 6.4)], SA * 0.85, (0, -1, 0))
    add("sillares", [(x0, PT, 6.4), (x1, PT, 6.4), (x1, yo, 6.4), (x0, yo, 6.4)], SA * 0.62, (0, 0, 1))
    up("suelo", [(x0, PT + 0.02, 6.4), (x1, PT + 0.02, 6.4), (x1, PT + 0.02, zf), (x0, PT + 0.02, zf)], PV * 0.8)
    rect("madera", AX - 0.65, AX + 0.65, PT, PT + 3.0, DK, 6.42)
    zc = zf - 0.75
    C = [AX - 3.3, AX - 1.2, AX + 1.2, AX + 3.3]
    for k, x in enumerate(C):
        lat("sillares", [(0.47, PT), (0.46, PT + 0.2), (0.43, PT + 1.8), (0.40, 4.35)], SA * 0.97, 14, x, zc)
        for i in range(5):
            lat("sillares", [(0.41, 4.35 + 0.07 * i), (0.44, 4.385 + 0.07 * i), (0.41, 4.42 + 0.07 * i)], SA * 0.97, 12, x, zc)
        lat("sillares", [(0.41, 4.7), (0.5, 4.95), (0.62, 5.2), (0.72, 5.42), (0.7, 5.48), (0.3, 5.5)], SA, 8 if k in (0, 3) else 16, x, zc)
        for j in range(8):                                      # leaves of the composite capital
            t = math.radians(45 * j + (22.5 if k in (0, 3) else 0))
            ball("sillares", x + 0.55 * math.sin(t), 5.27, zc + 0.55 * math.cos(t), 0.2, SA * 1.02, 5, (1, 1.15, 1))
            t += math.radians(22.5)
            ball("sillares", x + 0.47 * math.sin(t), 4.95, zc + 0.47 * math.cos(t), 0.13, SA, 4, (1, 1.2, 1))
        bx("sillares", x - 0.4, x + 0.4, 5.48, yo + 0.02, zc - 0.4, zc + 0.4, SA * 0.95, "xXzZ")
    for u0, u1 in ((x0, C[0] - 0.3), (C[0] + 0.3, C[1] - 0.45), (C[2] + 0.45, C[3] - 0.3), (C[3] + 0.3, x1)):
        bx("sillares", u0, u1, PT, 3.0, zc - 0.25, zc + 0.3, SA, "zZ"); bx("sillares", u0, u1, 3.0, 3.1, zc - 0.3, zc + 0.36, SA, "yZz")
        add("sillares", [(u0, 3.1, zc + 0.3), (u1, 3.1, zc + 0.3), (u1, 3.42, zc + 0.52), (u0, 3.42, zc + 0.52)], SA * 1.02, (0, -0.5, 1)); bx("sillares", u0, u1, 3.42, 3.52, zc - 0.3, zc + 0.52, SA * 1.02, "ZzYy")
        rect("sillares", u0 + 0.15, u1 - 0.15, 1.6, 2.8, SA * 0.95, zc + 0.32)
    for s in (-1, 1):                                           # the doorway between the middle columns
        u0, u1 = sorted((AX + s * 0.62, AX + s * 1.12))
        bx("sillares", u0, u1, PT, 3.95, zc - 0.3, zc + 0.62, SA, "xXzZ"); bx("sillares", *sorted((AX + s * 0.42, AX + s * 1.2)), 3.95, 4.2, zc - 0.35, zc + 0.75, SA * 1.02, "xXzZyY")
        rect("glass", *sorted((AX + s * 0.05, AX + s * 0.62)), PT, 3.7, (0.24, 0.24, 0.23), zc - 0.1)
    disc("sillares", AX, TOP - 0.45, 0.24, SA * 0.9, zf + BAT * (PT - TOP) + 0.42, 12)
    bx("sillares", AX - 0.35, AX + 0.35, 6.55, 7.1, zf - 0.5, zf - 0.12, SA * 0.95, "xXZy")
    # the modern roof
    q = [(p[0] * 0.965 + 0.03, p[1] * 0.965) for p in q]
    up("lead", [(x, TOP - 0.12, z) for x, z in q], (0.66, 0.67, 0.66))
    for x in np.linspace(-4.4, 6.2, 12):
        bx("lead", x - 0.04, x + 0.04, TOP - 0.12, TOP - 0.04, -9.8, 8.4, (0.72, 0.73, 0.72), "xXY")
    for z in (-6.6, -0.3):
        bx("glass", AX - 0.9, AX + 0.9, TOP - 0.12, TOP + 0.2, z - 0.35, z + 0.35, (0.74, 0.79, 0.80), "xXzZY")


def annex():
    a, b, c, d = ANNEX
    yb = AN - 0.35
    B = BAT * (yb - PT)
    wall_course(b, a, PT, yb, SA * 0.98, 0, 1); wall_course(a, d, PT, yb, SA * 0.98, 1, 1); wall_course(d, c, PT, yb, SA * 0.98, 1, 0)
    q = [(a[0] + B, a[1] + B), (b[0], b[1] + B), (c[0], c[1] - B), (d[0] + B, d[1] - B)]
    mould("sillares", q, [(0.0, yb), (0.1, yb + 0.04), (0.1, yb + 0.16), (0.02, yb + 0.2), (0.12, AN), (-0.3, AN), (-0.3, AN - 0.15)], SA, top=np.array((0.68, 0.69, 0.68)))


def gate(x0, x1, z0, z1, y, broken):
    """A gateway: battered rough walls, a through passage, the roll and cavetto cornice, in ruins on some sides."""
    H, ow, oh = 5.9, 1.45, 4.45
    xc = (x0 + x1) / 2
    ys = y + 4.75
    B = BAT * (ys - y)
    for s in (-1, 1):                                           # long outer sides, rough
        x = x0 if s < 0 else x1
        a, b = ((x, z0), (x, z1)) if s < 0 else ((x, z1), (x, z0))
        wall_course(a, b, y, ys, SD, 1, 1, 0.11, 0.42)
    for s, z in ((1, z1), (-1, z0)):                            # the faces with the doorway
        n = 11
        for k in range(n):
            p, r = y + (ys - y) * k / n, y + (ys - y) * (k + 1) / n
            fp, fr = z - s * BAT * (p - y), z - s * BAT * (r - y)
            for q in (-1, 1):
                ex = lambda t: (x0 + BAT * (t - y)) if q < 0 else (x1 - BAT * (t - y))  # noqa: E731,B023
                if p < y + oh - 0.01:
                    r2 = min(r, y + oh)
                    f2 = z - s * BAT * (r2 - y)
                    add("sillares", [(ex(p), p, fp), (xc + q * ow / 2, p, fp), (xc + q * ow / 2, r2, f2), (ex(r2), r2, f2)], SD * rng.uniform(0.93, 1.07), (0, 0, s))
        f1, f2 = z - s * BAT * oh, z - s * BAT * (ys - y)
        add("sillares", [(x0 + BAT * oh, y + oh, f1), (x1 - BAT * oh, y + oh, f1), (x1 - B, ys, f2), (x0 + B, ys, f2)], SD * 1.05, (0, 0, s))
    za, zb = z0, z1
    for q in (-1, 1):                                           # the passage, wider inside
        x = xc + q * ow / 2
        for u, v, dx in ((za, za + 0.75, 0), (za + 0.75, zb - 0.75, 0.3), (zb - 0.75, zb, 0)):
            i0, i1 = u + (BAT * oh if u == za else 0), v - (BAT * oh if v == zb else 0)
            add("sillares", [(x + q * dx, y, u), (x + q * dx, y, v), (x + q * dx, y + oh, i1), (x + q * dx, y + oh, i0)], SD * 0.95, (-q, 0, 0))
        for u, s in ((za + 0.75, 1), (zb - 0.75, -1)):
            add("sillares", [(x, y, u), (x + q * 0.3, y, u), (x + q * 0.3, y + oh, u), (x, y + oh, u)], SD * 0.9, (0, 0, s))
    add("sillares", [(xc - 1.05, y + oh, za + 0.2), (xc + 1.05, y + oh, za + 0.2), (xc + 1.05, y + oh, zb - 0.2), (xc - 1.05, y + oh, zb - 0.2)], SD * 0.8, (0, -1, 0))
    p0, p1, w0, w1 = x0 + B, x1 - B, z0 + B, z1 - B
    if broken:                                                  # cornice only partly left
        bx("sillares", p0, p1, ys, ys + 0.62, w0, w1, SD, "xXzZY"); cornice_run((p0, w0), (p0, w0 + 1.1), ys, SD * 0.98, 0.5); bx("sillares", p0 + 0.02, p0 + 1.5, ys + 0.6, ys + 0.98, w0 + 0.1, w0 + 1.1, SD, "XzZY")
        for x in (p1 - 1.0, p1 - 0.3):
            bx("sillares", x - 0.3, x + 0.33, ys + 0.6, ys + rng.uniform(0.78, 0.95), w0 + 0.1, w1 - 0.15, SD * rng.uniform(0.95, 1.05), "xXzZY")
    else:
        bx("sillares", p0, p1, ys, ys + 0.55, w0, w1, SD, "xXzZ")
        for (a, b, h) in (((p0, w1), (p1, w1), 0), ((p1, w0), (p0, w0), 0), ((p0, w0), (p0, w1 - 1.2), -0.02)):
            cornice_run(a, b, ys, SD * rng.uniform(0.97, 1.04), 0.6)
        up("sillares", [(p0, y + H - 0.15, w0), (p1, y + H - 0.15, w0), (p1, y + H - 0.15, w1), (p0, y + H - 0.15, w1)], SD * 0.9); bx("sillares", p1 - 0.35, p1 - 0.02, ys + 0.5, y + H - 0.15, w0, w1, SD * 0.95, "X")
        bx("sillares", xc - 0.38, xc + 0.38, ys + 0.3, ys + 0.72, w1, w1 + 0.24, SD * 1.03, "xXyYZ")


def prism(ring, y0, y1, c, ct, mat="sillares", cap_mat="suelo"):
    mould(mat, ring, [(0, y0), (0, y1)], c)
    cap(cap_mat, ring, y1, ct) if False else up(cap_mat, [(x, y1, z) for x, z in ring], ct)


def basin(ring, w=0.9, skip=False):
    """Pool: granite kerb, sloping stone bed and the sheet of water."""
    O = [tuple(p) for p in grow(ring, w)]
    I = [tuple(p) for p in grow(ring, 0)]
    n = len(I)
    for i in range(n):
        j = (i + 1) % n
        if skip and abs(I[i][1] - 18.7) < 0.1 and abs(I[j][1] - 18.7) < 0.1:
            continue
        a, b, c, d = I[i], I[j], O[j], O[i]
        up("sillares", [(a[0], 0.4, a[1]), (b[0], 0.4, b[1]), (c[0], 0.4, c[1]), (d[0], 0.4, d[1])], GR)
        with side(*((d, c) if True else (c, d))):
            L = math.dist(d, c)
            for s in (1,):
                rect("sillares", -L / 2, L / 2, FND, 0.4, GR * 0.95)
        L = math.dist(a, b)
        with side(b, a):
            rect("sillares", -L / 2, L / 2, -0.4, 0.4, GR * 0.8)
    up("empedrado", [(x, -0.25, z) for x, z in I], BED)
    up("water", [(x, WL, z) for x, z in I], WA)


temple(); annex()
prism(TERR, FND, PT, GR, PV)
bx("sillares", -15.3, 17.7, LT, LT + 0.15, 14.75, 15.15, GR, "xXZY")
prism(LAND, FND, LT, GR, PV)
# the causeway climbs a little towards the temple
(ax, az), (bx_, bz), (cx, cz), (dx, dz) = CAUSE
up("suelo", [(ax, CW1, az), (bx_, CW1, bz), (cx, CW0, cz), (dx, CW0, dz)], PV)
for (x0, z0, y0), (x1, z1, y1), n in (((ax, az, CW1), (dx, dz, CW0), (-1, 0, 0)), ((cx, cz, CW0), (bx_, bz, CW1), (1, 0, 0)), ((dx, dz, CW0), (cx, cz, CW0), (0, 0, 1))):
    add("sillares", [(x0, FND, z0), (x1, FND, z1), (x1, y1, z1), (x0, y0, z0)], GR, n)
hy = lambda z: CW0 + (CW1 - CW0) * (72.3 - z) / 53.6            # noqa: E731
gate(-0.7, 2.9, 37.6, 40.3, hy(39) - 0.03, True)
gate(-0.85, 3.1, 57.9, 61.0, hy(59.5) - 0.03, False)
basin(POOL, 0.9, True); basin(REAR, 0.9)
for x, z, a, c in ((5.6, 46, 200, (0.4, 0.45, 0.6)), (-3.4, 50, 160, (0.7, 0.35, 0.3)), (4.4, 24, 190, (0.8, 0.78, 0.72)), (-9.5, 16.8, 170, (0.35, 0.4, 0.38)), (11, 11.5, 215, (0.62, 0.5, 0.36))):
    person("tela", x, hy(z) if z > 19 else LT if z > 15 else PT, z, 1.72, np.array(c), a)

F = [(-16.9, 17.6), (-14.6, -17.0), (-12.8, -27.0), (-11.0, -57.2)] + [(0.7 + 11.7 * math.cos(t), -57.0 - 11.3 * math.sin(t)) for t in np.linspace(math.pi, 0, 9)[1:-1]] + [(12.4, -57.2), (14.8, -27.0), (16.4, -17.0), (19.0, 17.6), (22.8, 88.1), (-20.8, 88.1)]
save("Q1140249", footprint=F)
