"""
Casita del Infante, or Casita de Arriba (Q953919), San Lorenzo de El Escorial — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Juan de Villanueva (1739–1811), 1771–1773, for the Infante Gabriel de Borbón; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 315210758: a square block 16.98 × 14.48 m with a central body 7.45 m wide standing out
  1.07 m on both long façades (total depth 16.61 m); long sides at 58.3°, so the façades face 328.3° and 148.3°.
- The PNOA orthophoto (IGN) shows the road and the entrance gate on the north-west and the boxwood parterre with
  its round fountain on the south-east: the entrance façade, with the porch and the sphinxes, faces 328.3°.
- Heights measured on near-frontal photos of both façades (Wikimedia Commons, «Casita de Arriba.jpg» and
  «Casa del Infante Don Gabriel-Escorial-II.JPG», scaled by the OSM widths, ±5 %): walls and granite frieze up
  to the cornice at 5.45 m, the granite attic of the central body to 6.6 m, slate-and-lead mansard roofs with
  dormers on the side bodies, the hipped roof of the central body to 7.8 m and the lantern with its oculus to
  about 9.1 m, weather vane to 10.2 m.
- Entrance (north-west): a recessed porch with two columns and an iron grille, an arched door on each side, a
  round plaque on the attic, steps up to the floor (0.8 m) between two Egyptian-style sphinxes on pedestals.
- Garden (south-east): granite central body with the arched door under a small pediment and two windows;
  one window with its granite lintel on each side body.
Granite (the stone of El Escorial) for the plinth, the central bodies, corners, frieze and cornice; the walls of
the side bodies are rendered in a pale pink; roofs of slate and lead.

Axes (docs/MODEL_SPEC.md): +Y up, the entrance façade faces +Z, +X to the north-east (heading − 90°),
origin on the ground in the middle of the building; y = 0 is the ground in front of the entrance steps.

    python model_sources/Q953919_casita_del_infante.py   -> models/Q953919/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, quad, extrude, offset, crumple, noise3, write_glb  # noqa: E402
import archkit as A  # noqa: E402
from archkit import add, at, ball, bx, disc, flat, limb as rod, op, prism, rect, recess, ring, side, sides, up, wall  # noqa: E402

rng = np.random.default_rng(1771)

GRANITE = np.array((0.77, 0.74, 0.68))
STUCCO = (0.87, 0.775, 0.70)
SLATE = (0.33, 0.32, 0.34)
LEAD = (0.45, 0.43, 0.42)
SHUTTER = (0.93, 0.93, 0.90)
DOOR = (0.80, 0.80, 0.78)
GLASS = (0.13, 0.15, 0.17)
IRON = (0.10, 0.10, 0.11)
SCULPT = (0.74, 0.70, 0.63)
FOUND = -2.5

XW, ZW = 8.49, 7.24          # half-size of the square block
XC, ZC = 3.72, 8.30          # half-width of the central bodies, and how far they reach
FLOOR = 0.8                  # floor of the house above the ground at the entrance
EAVE = 5.45                  # top of the cornice
ATTIC = 6.6                  # top of the granite attic of the central body


def granite(k=1.0):
    return tuple(np.clip(GRANITE * k * (1 + rng.normal(0, 0.02)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def mirror_z(m):
    n = m.copy(); n.v[:, 2] *= -1; n.f = n.f[:, ::-1]; return n


def both_x(ms):
    ms = [m for m in ms if m is not None]
    return ms + [mirror_x(m) for m in ms]


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def frustum(ax, az, y0, bx, bz, y1, c, top=True):
    """A roof from a rectangle ±ax × ±az at y0 up to ±bx × ±bz at y1 (bx or bz may be 0: a ridge)."""
    lo = [(-ax, y0, -az), (ax, y0, -az), (ax, y0, az), (-ax, y0, az)]
    hi = [(-bx, y1, -bz), (bx, y1, -bz), (bx, y1, bz), (-bx, y1, bz)]
    V = lo + hi
    F = []
    for i in range(4):
        j = (i + 1) % 4
        F += [(i, 4 + j, j), (i, 4 + i, 4 + j)]
    if top and bx > 0 and bz > 0:
        F += [(4, 6, 5), (4, 7, 6)]
    return Mesh(V, F, c)


def rect_ring(x, z):
    return [(-x, -z), (x, -z), (x, z), (-x, z)]


# the plan: square block with the two central bodies standing out
PLAN = [(-XW, -ZW), (-XC, -ZW), (-XC, -ZC), (XC, -ZC), (XC, -ZW), (XW, -ZW),
        (XW, ZW), (XC, ZW), (XC, ZC), (-XC, ZC), (-XC, ZW), (-XW, ZW)]


# ── The house (from photographs of its four sides; y = 0 is the terrace) ─────────────────────────────────────────
GN, PK, LD = np.array((0.70, 0.66, 0.58)), np.array((0.90, 0.79, 0.70)), np.array((0.47, 0.41, 0.40))
LB, WH, GS = np.array((0.42, 0.44, 0.48)), np.array((0.92, 0.92, 0.90)), np.array((0.15, 0.17, 0.19))
E, AT, SL1, UC, TOP = 5.0, 6.2, 7.3, 7.65, 8.55           # eaves, attic, foot and cornice of the upper tier, its ridge
UX, UZ = 3.45, 3.3                                       # the upper tier
hr = np.random.default_rng(1771)


def louvres(u, w, y, h, d=-0.12, head=0.0):
    """Two white louvred leaves at the back of an opening."""
    for t in (-1, 1):
        a, b = sorted((u + t * 0.02, u + t * w / 2))
        rect("madera", a, b, y, y + h, WH * 0.80, d)
        for x0, x1 in ((a, a + 0.07), (b - 0.07, b)):
            bx("madera", x0, x1, y, y + h, d, d + 0.05, WH, "xXZ")
        n = max(6, int(h / 0.14))
        for k in range(n):
            q = y + 0.06 + (h - 0.12) * k / n
            add("madera", [(a + 0.07, q, d + 0.045), (b - 0.07, q, d + 0.045), (b - 0.07, q + 0.09, d + 0.005), (a + 0.07, q + 0.09, d + 0.005)], WH, (0, 0.4, 1))


def win(u, y, w, h, hood=False, fr=0.22):
    o = op(u, w, y, y + h, 0)
    recess("arenisca", o, 0.14, GN * 0.95, GS)
    louvres(u, w, y, h)
    for a, b in ((u - w / 2 - fr, u - w / 2), (u + w / 2, u + w / 2 + fr)):
        bx("arenisca", a, b, y - 0.1, y + h + fr, 0, 0.05, GN * 1.03, "xXZY")
    bx("arenisca", u - w / 2, u + w / 2, y + h, y + h + fr, 0, 0.05, GN * 1.03, "ZyY")
    bx("arenisca", u - w / 2 - fr - 0.1, u + w / 2 + fr + 0.1, y - 0.24, y - 0.05, 0, 0.17, GN * 1.05, "xXZYy")
    if hood:
        bx("arenisca", u - w / 2 - fr, u + w / 2 + fr, y + h + fr, y + h + 0.52, 0, 0.09, GN, "xXZ")
        bx("arenisca", u - w / 2 - 0.42, u + w / 2 + 0.42, y + h + 0.52, y + h + 0.66, 0, 0.28, GN * 1.06, "xXZYy")
        bx("arenisca", u - w / 2 - 0.5, u + w / 2 + 0.5, y + h + 0.66, y + h + 0.76, 0, 0.36, GN * 1.08, "xXZYy")
    return o


def lantern_(u, y):
    bx("hierro", u - 0.13, u + 0.13, y, y + 0.32, 0.1, 0.34, LB * 0.7, "xXZ")
    add("hierro", [(u - 0.17, y + 0.32, 0.38), (u + 0.17, y + 0.32, 0.38), (u, y + 0.52, 0.22)], LB * 0.6, (0, 1, 1))


def courses(*a, **k):
    """The game draws the joints of the ashlar."""


def pink(L, al, corners=(True, True)):
    """A rendered wall between granite plinth, corners and frieze."""
    wall("plaster", -L / 2, L / 2, 0.85, 3.95, PK, 0, al, n=6)
    bx("arenisca", -L / 2, L / 2, FOUND, 0.85, 0, 0.09, GN * 0.93, "xXZY")
    for s_, on in zip((-1, 1), corners):
        if on:
            a, b = sorted((s_ * L / 2, s_ * (L / 2 - 0.72)))
            bx("arenisca", a, b, 0.85, 3.95, 0, 0.05, GN, "xXZ")


def octagon(w, h):
    """The lead dormer with its big round pane, on the axis of the upper tier."""
    out = [(-w, 0), (w, 0), (w * 0.98, h * 0.28), (w * 0.78, h * 0.55)] + [(w * 0.62 * math.cos(t), h * 0.55 + h * 0.45 * math.sin(t)) for t in np.linspace(0.35, math.pi - 0.35, 7)] + [(-w * 0.78, h * 0.55), (-w * 0.98, h * 0.28)]
    A.slab("lead", out, -0.9, 0.0, LB * 1.12)
    disc("glass", 0, h * 0.52, 0.42, GS * 1.6, 0.05, 18)
    ring("lead", 0, h * 0.52, 0.42, 0.54, LB * 1.35, 0.06, 18)
    for t in np.linspace(0, 2 * math.pi, 9)[:-1]:
        A.bar("lead", (0.54 * math.cos(t), h * 0.52 + 0.54 * math.sin(t)), (0.74 * math.cos(t), h * 0.52 + 0.74 * math.sin(t)), 0.03, LB * 0.75, 0.02)


def seams(P, Q, n, c, mat="lead"):
    """The standing seams of a lead slope between its lower edge P and its upper edge Q."""
    P, Q = np.array(P, float), np.array(Q, float)
    for k in range(1, n):
        a, b = P[0] + (P[1] - P[0]) * k / n, Q[0] + (Q[1] - Q[0]) * k / n
        rod(mat, a + (0, 0.02, 0), b + (0, 0.02, 0), 0.028, 0.028, c, 3)


def slope4(x0, z0, y0, x1, z1, y1, c, n=(10, 8), mat="lead", skip=()):
    R0 = [(-x0, z0), (x0, z0), (x0, -z0), (-x0, -z0)]; R1 = [(-x1, z1), (x1, z1), (x1, -z1), (-x1, -z1)]
    for i, nn in enumerate(((0, 1, 1), (1, 1, 0), (0, 1, -1), (-1, 1, 0))):
        if i in skip:
            continue
        j = (i + 1) % 4
        a, b, e, f = (R0[i][0], y0, R0[i][1]), (R0[j][0], y0, R0[j][1]), (R1[j][0], y1, R1[j][1]), (R1[i][0], y1, R1[i][1])
        m = n[i % 2]
        for k in range(m):                                          # sheets of slightly different tone
            L_ = lambda p, q, t: np.array(p) + (np.array(q) - np.array(p)) * t  # noqa: E731
            add(mat, [L_(a, b, k / m), L_(a, b, (k + 1) / m), L_(f, e, (k + 1) / m), L_(f, e, k / m)], c * hr.uniform(0.92, 1.08), nn)
        seams((a, b), (f, e), m, c * 0.8, mat)


def sphinx(x, y, z):
    c = GN * 1.02
    ball("stone", x, y + 0.34, z - 0.12, 0.3, c, 8, (0.9, 0.95, 1.7))
    prism("stone", 0.24, 0.17, y, y + 0.72, c, 6, x, z + 0.22)
    ball("stone", x, y + 0.98, z + 0.24, 0.17, c * 1.04, 8, (1, 1.2, 1))
    A.lat("stone", [(0.30, y + 0.62), (0.27, y + 0.95), (0.17, y + 1.16), (0, y + 1.2)], c * 0.95, 8, x, z + 0.16)
    for s_ in (-1, 1):
        bx("stone", x + s_ * 0.15 - 0.07, x + s_ * 0.15 + 0.07, y, y + 0.15, z + 0.2, z + 0.62, c, "xXZY")


def house():
    LS = XW - XC                                                      # the rendered side bays of the long fronts
    for sg in (1, -1):
        for t in (-1, 1):
            with at(0 if sg > 0 else 180, t * (XC + LS / 2) * 1, sg * ZW):
                tt = t * sg
                u0 = tt * 0.0
                pink(LS, [win(u0, 1.45, 1.2, 1.75, True)], (tt < 0, tt > 0))
                bx("arenisca", *sorted((-tt * LS / 2, -tt * (LS / 2 - 0.12))), 0.85, 3.95, 0, 0.05, GN, "xXZ")
    for sx in (-1, 1):                                                # the short fronts: a door between four windows
        with at(90 * sx, sx * XW, 0):
            d = op(0, 1.35, 0.35, 3.1, 0)
            pink(2 * ZW, [win(u, 1.45, 0.85, 1.4) for u in (-5.4, -2.6, 2.6, 5.4)] + [(d[0], d[1], 0.85, d[3], 0)])
            recess("arenisca", (0, 1.35, 0.85, 3.1, 0), 0.14, GN * 0.95, GS)
            louvres(0, 1.35, 0.85, 2.25)
            rect("madera", -0.67, 0.67, 0.3, 0.86, WH, 0.1)
            for a, b in ((-1.0, -0.675), (0.675, 1.0)):
                bx("arenisca", a, b, 0.3, 3.4, 0, 0.12, GN * 1.03, "xXZY")
            bx("arenisca", -0.675, 0.675, 3.1, 3.4, 0, 0.12, GN * 1.03, "Zy")
            bx("arenisca", -1.1, 1.1, 3.4, 3.6, 0, 0.2, GN, "xXZ")
            bx("arenisca", -1.35, 1.35, 3.6, 3.78, 0, 0.42, GN * 1.07, "xXZYy")
            for u in (-4.0, 4.0):
                lantern_(u, 2.75)
            for k in range(2):
                bx("arenisca", -1.7, 1.7, FOUND, 0.3 - 0.15 * k, 0.09, 0.45 + 0.35 * k, GN * 1.05, "xXZY")
            for t in (-1, 1):
                bx("arenisca", t * 2.05 - 0.32, t * 2.05 + 0.32, FOUND, 0.55, 0.1, 0.9, GN, "xXZY")
                A.lat("stone", [(0.13, 0.55), (0.1, 0.65), (0.27, 0.95), (0.28, 1.12), (0.16, 1.2), (0.24, 1.3), (0.0, 1.32)], GN * 0.9, 9, t * 2.05, 0.5)
    # the central bodies: the garden front
    with at(180, 0, -ZC):
        o = op(0, 1.4, 0.18, 2.95, 0.7)
        al = [o] + [win(u, 1.4, 0.95, 1.5) for u in (-2.35, 2.35)]
        wall("arenisca", -XC, XC, 0.18, 3.95, GN, 0, al, n=6)
        recess("arenisca", o, 0.35, GN, GS, n=6)
        for t in (-1, 1):                                            # glazed leaves inside, louvred ones folded open
            rect("madera", *sorted((t * 0.03, t * 0.66)), 0.2, 0.95, WH, -0.28)
            for a, b in ((0.03, 0.13), (0.56, 0.68)):
                rect("madera", *sorted((t * a, t * b)), 0.95, 2.2, WH, -0.28)
            rect("madera", *sorted((t * 0.03, t * 0.68)), 2.1, 2.28, WH, -0.27)
            add("madera", [(t * 0.72, 0.2, 0.04), (t * 1.38, 0.2, 0.3), (t * 1.38, 2.2, 0.3), (t * 1.2, 2.65, 0.23), (t * 0.72, 2.9, 0.04)], WH, (-t * 0.3, 0, 1))
            add("madera", [(t * 0.72, 0.2, 0.03), (t * 1.38, 0.2, 0.29), (t * 1.38, 2.2, 0.29), (t * 1.2, 2.65, 0.22), (t * 0.72, 2.9, 0.03)], WH * 0.8, (t * 0.3, 0, -1))
            bx("arenisca", t * 0.92 - 0.1, t * 0.92 + 0.1, 3.0, 3.35, 0, 0.3, GN * 0.98, "xXZy")
        A.band("arenisca", o, 0.14, GN * 1.05, 0.04, n=6)
        bx("arenisca", -1.25, 1.25, 3.33, 3.47, 0, 0.42, GN * 1.07, "xXZYy")     # the small pediment
        flat("arenisca", [(-1.1, 3.47), (1.1, 3.47), (0, 3.92)], GN * 0.95, 0.2)
        for t in (-1, 1):
            q = [(t * 1.28, 3.45), (0, 3.98), (0, 4.13), (t * 1.36, 3.58)]
            add("arenisca", [(a, b, 0.45) for a, b in q], GN * 1.05, (0, 0, 1))
            add("arenisca", [(q[3][0], q[3][1], 0.45), (0, 4.13, 0.45), (0, 4.13, 0), (q[3][0], q[3][1], 0)], GN * 1.08, (t, 2, 0))
            lantern_(t * 1.92, 3.25)
        courses(-XC, XC, 0.18, 3.95, gaps=[(-1.4, 1.4, 0, 4.2)] + [(u - 0.72, u + 0.72, 1.1, 3.2) for u in (-2.35, 2.35)])
        bx("arenisca", -XC, XC, FOUND, 0.18, 0, 0.06, GN * 0.9, "xXZY")
        bx("arenisca", -1.6, 1.6, FOUND, 0.14, 0, 0.6, GN * 1.05, "xXZY")
    # the entrance front: two granite blocks and the porch between them
    PW, FL = 1.28, 0.55
    with at(0, 0, ZC):
        for t in (-1, 1):
            c0, hw = t * (PW + XC) / 2, (XC - PW) / 2
            d = op(c0, 1.05, FL + 0.12, 2.75, 0.525)
            wall("arenisca", c0 - hw, c0 + hw, FL, 3.95, GN, 0, [d], n=6)
            recess("arenisca", d, 0.16, GN, WH * 0.85, pmat="madera", n=6)
            louvres(c0, 1.05, FL + 0.45, 1.6, -0.13)
            bx("arenisca", c0 - hw, c0 + hw, FOUND, FL + 0.02, 0, 0.05, GN * 0.9, "xXZY")
            courses(c0 - hw, c0 + hw, FL, 3.95, gaps=[(c0 - 0.56, c0 + 0.56, 0, 2.9)])
            bx("arenisca", c0 - 0.5, c0 + 0.5, 2.98, 3.8, 0, 0.035, GN * 1.06, "xXZYy")
            lantern_(c0, 3.15)
            add("arenisca", [(t * PW, FL, 0), (t * PW, 3.95, 0), (t * PW, 3.95, -1.1), (t * PW, FL, -1.1)], GN * 0.95, (-t, 0, 0))
            A.column("arenisca", t * 0.98, -0.32, FL, 3.95, 0.21, GN * 1.05, order="ionic", seg=12)
        rect("plaster", -PW, PW, FL, 3.95, PK * 0.75, -1.1)
        rect("madera", -0.62, 0.62, FL, 2.9, WH * 0.85, -1.06)
        up("losas", [(-PW, FL, 0), (PW, FL, 0), (PW, FL, -1.1), (-PW, FL, -1.1)], GN * 1.05)
        add("arenisca", [(-PW, 3.95, 0), (PW, 3.95, 0), (PW, 3.95, -1.1), (-PW, 3.95, -1.1)], GN * 0.8, (0, -1, 0))
        for k in range(13):                                          # the white iron grille
            x = -0.72 + 1.44 * k / 12
            q = 0.035 if k % 4 == 0 else 0.017
            bx("hierro", x - q, x + q, FL, 3.9, -0.5, -0.46, WH * 0.96, "xXZz")
        for y in (FL + 0.06, 1.35, 2.75, 3.84):
            bx("hierro", -0.75, 0.75, y, y + 0.06, -0.51, -0.45, WH * 0.96, "yYZz")
        bx("arenisca", -XC + 0.0, XC, FOUND, FL - 0.02, 0.05, 1.5, GN * 1.02, "xXY")
        for k in range(3):                                           # the landing and its steps
            bx("arenisca", -XC, XC, FOUND, FL - 0.02 - 0.17 * k, 1.5, 1.5 + 0.36 * (k + 1), GN * (1.0 + 0.03 * k), "xXZY")
        for t in (-1, 1):
            bx("arenisca", t * 4.35 - 0.5, t * 4.35 + 0.5, FOUND, 1.2, 1.5, 2.5, GN * 0.96, "xXzZY")
            bx("arenisca", t * 4.35 - 0.56, t * 4.35 + 0.56, 1.2, 1.36, 1.44, 2.56, GN * 1.06, "xXzZYy")
            sphinx(t * 4.35, 1.36, 1.95)
    for t in (-1, 1):                                                 # the returns of the central bodies
        for sg in (1, -1):
            rect_ = [(t * XC, FOUND, sg * ZW), (t * XC, FOUND, sg * ZC), (t * XC, 3.95, sg * ZC), (t * XC, 3.95, sg * ZW)]
            add("arenisca", rect_, GN * 0.97, (t, 0, 0))
    A.mould("arenisca", PLAN, [(0.0, 3.95), (0.05, 3.95), (0.05, 4.2), (0.1, 4.2), (0.1, 4.28), (0.04, 4.28), (0.04, 4.62), (0.16, 4.68), (0.16, 4.74), (0.38, 4.84), (0.42, 5.0)], GN * 1.02, top=LD)
    # roofs: the bell-shaped skirt, the slope, the tier with its four round panes
    x_, z_ = XW + 0.4, ZW + 0.4
    slope4(x_, z_, E, x_ - 0.42, z_ - 0.42, E + 0.3, LB * 0.9 + LD * 0.25, (34, 28))
    slope4(x_ - 0.42, z_ - 0.42, E + 0.3, x_ - 0.8, z_ - 0.8, E + 0.95, LB * 0.85 + LD * 0.2, (34, 28))
    slope4(x_ - 0.65, z_ - 0.65, E + 1.02, UX, UZ, SL1, LD, (20, 17))
    A.mould("lead", rect_ring(x_ - 0.8, z_ - 0.8), [(0, E + 0.9), (0.16, E + 0.95), (0.16, E + 1.04), (0.0, E + 1.06)], LB * 1.05)
    A.mould("arenisca", rect_ring(UX - 0.1, UZ - 0.1), [(0, SL1 - 0.1), (0, UC - 0.18), (0.14, UC - 0.12), (0.2, UC)], GN * 1.02, top=LD)
    slope4(UX + 0.12, UZ + 0.12, UC, 0.5, 0.5, TOP, LD, (9, 9))
    up("lead", [(-0.5, TOP, -0.5), (0.5, TOP, -0.5), (0.5, TOP, 0.5), (-0.5, TOP, 0.5)], LB)
    for k in range(4):
        with at(90 * k, *((0, UZ - 0.25), (UX - 0.25, 0), (0, -UZ + 0.25), (-UX + 0.25, 0))[k], UC):
            octagon(0.95, 1.45)
    A.lat("lead", [(0.62, TOP - 0.1), (0.6, TOP + 0.25), (0.42, TOP + 0.5), (0.0, TOP + 0.6)], np.array((0.62, 0.50, 0.40)), 12)
    rod("hierro", (0, TOP + 0.5, 0), (0, TOP + 1.7, 0), 0.03, 0.02, GS, 4)
    for a, b in (((-0.3, TOP + 1.25, 0), (0.3, TOP + 1.25, 0)), ((0, TOP + 1.05, -0.25), (0, TOP + 1.05, 0.25))):
        rod("hierro", a, b, 0.02, 0.02, GS, 3)
    for n in ((0, 0, 1), (0, 0, -1)):
        add("hierro", [(0.0, TOP + 1.5, 0), (0.42, TOP + 1.48, 0), (0.32, TOP + 1.62, 0), (0.0, TOP + 1.58, 0)], GS, n)
    for sg in (1, -1):                                                # small lead dormers of the skirt
        for u in (-5.9, 5.9):
            with at(0 if sg > 0 else 180, u, sg * (z_ - 0.42)):
                dorm()
    for sx in (-1, 1):
        with at(90 * sx, sx * (x_ - 0.42), 0):
            dorm()
    # the granite attics
    with at(180, 0, -ZC + 0.12):
        al = [op(u, 0.72, E + 0.3, E + 0.78, 0) for u in (-2.35, 0, 2.35)]
        wall("arenisca", -XC, XC, E, AT, GN, 0, al)
        for o in al:
            recess("arenisca", o, 0.14, GN, GS)
            for a, b in ((-0.34, -0.27), (-0.035, 0.035), (0.27, 0.34)):
                bx("madera", o[0] + a, o[0] + b, E + 0.3, E + 0.78, -0.12, -0.06, WH if o[0] == 0 else GN * 0.9, "Z")
            A.band("arenisca", o, 0.12, GN * 1.05, 0.03, True)
        bx("arenisca", -XC - 0.08, XC + 0.08, AT - 0.1, AT, -0.3, 0.14, GN * 1.07, "xXZYy")
    with at(0, 0, ZC - 0.12):
        rect("arenisca", -XC, XC, E, AT, GN, 0)
        for t in (-1, 1):
            bx("arenisca", t * 2.55 - 0.7, t * 2.55 + 0.7, E + 0.3, AT - 0.35, 0, 0.03, GN * 1.05, "xXZYy")
            bx("arenisca", *sorted((t * 1.4, t * XC)), E, AT, 0, 0.08, GN, "xXZ")
        disc("stone", 0, (E + AT) / 2, 0.44, GN * 1.22, 0.06, 20)
        ring("arenisca", 0, (E + AT) / 2, 0.44, 0.5, GN * 0.9, 0.065, 20)
        bx("arenisca", -XC - 0.08, XC + 0.08, AT - 0.1, AT, -0.3, 0.2, GN * 1.07, "xXZYy")
        for t in (-1, 1):                                            # the rendered upper storey: wings and a set-back middle
            c0, hw = t * 2.6, 1.15
            o = op(c0, 0.62, AT + 0.12, AT + 0.8, 0.31)
            wall("plaster", c0 - hw, c0 + hw, AT, SL1 - 0.05, PK, -0.7, [o], n=5)
            recess("plaster", o, 0.12, PK, GS, -0.7, n=5)
            A.band("plaster", o, 0.12, PK * 1.06, -0.67, n=5)
            for e, n in ((c0 - hw, -1), (c0 + hw, 1)):
                add("plaster", [(e, AT, -0.7), (e, SL1 - 0.05, -0.7), (e, SL1 - 0.05, -4.9), (e, AT, -4.9)], PK * 0.95, (n, 0, 0))
            bx("arenisca", c0 - hw - 0.1, c0 + hw + 0.1, SL1 - 0.05, SL1 + 0.07, -4.9, -0.55, GN * 1.05, "xXZy")
            up("lead", [(c0 - hw - 0.1, SL1 + 0.07, -0.55), (c0 + hw + 0.1, SL1 + 0.07, -0.55), (c0 + hw + 0.1, SL1 + 0.3, -4.9), (c0 - hw - 0.1, SL1 + 0.3, -4.9)], LB * 1.1)
        rect("plaster", -1.5, 1.5, AT, SL1 + 0.1, PK, -1.7)
        up("lead", [(-1.5, SL1 + 0.1, -1.6), (1.5, SL1 + 0.1, -1.6), (1.5, SL1 + 0.3, -4.9), (-1.5, SL1 + 0.3, -4.9)], LB)
        up("lead", [(-XC, AT, -0.3), (XC, AT, -0.3), (XC, AT, -1.75), (-XC, AT, -1.75)], LB)
        with at(0, 0, -1.7):
            lantern_(0, AT + 0.35)
    # the garden side: the long lead slope of the central body
    a, b, e, f = (-XC, AT, -ZC + 0.05), (XC, AT, -ZC + 0.05), (UX + 0.25, SL1 + 0.05, -UZ), (-UX - 0.25, SL1 + 0.05, -UZ)
    for k in range(9):
        L_ = lambda p, q, t: np.array(p) + (np.array(q) - np.array(p)) * t  # noqa: E731
        add("lead", [L_(a, b, k / 9), L_(a, b, (k + 1) / 9), L_(f, e, (k + 1) / 9), L_(f, e, k / 9)], LD * hr.uniform(0.93, 1.07), (0, 1, -1))
    seams((a, b), (f, e), 9, LD * 0.8)
    for t in (-1, 1):
        add("arenisca", [(t * XC, E, -ZC + 0.12), (t * XC, AT, -ZC + 0.12), (t * (UX + 0.25), SL1, -UZ), (t * XC, E + 0.9, -UZ)], GN * 0.95, (t, 0, 0))
        add("arenisca", [(t * XC, E, ZC - 0.12), (t * XC, AT, ZC - 0.12), (t * XC, AT, UZ), (t * XC, E + 0.9, UZ)], GN * 0.95, (t, 0, 0))


def dorm():
    """A little lead dormer with a white two-leaf window."""
    y, w, h = E + 0.32, 0.8, 0.62
    bx("lead", -w / 2 - 0.12, w / 2 + 0.12, y - 0.05, y + h + 0.1, -1.0, 0.1, LB, "xXZ")
    rect("glass", -w / 2 + 0.08, w / 2 - 0.08, y + 0.08, y + h - 0.04, GS, 0.13)
    for a, b in ((-w / 2, -w / 2 + 0.1), (-0.05, 0.05), (w / 2 - 0.1, w / 2)):
        bx("madera", a, b, y, y + h, 0.1, 0.16, WH, "xXZ")
    for q in (y, y + h - 0.08):
        bx("madera", -w / 2, w / 2, q, q + 0.1, 0.1, 0.16, WH, "ZyY")
    up("lead", [(-w / 2 - 0.2, y + h + 0.1, 0.24), (w / 2 + 0.2, y + h + 0.1, 0.24), (w / 2 + 0.2, y + h + 0.22, -1.1), (-w / 2 - 0.2, y + h + 0.22, -1.1)], LB * 1.15)


# ── The gardens ──────────────────────────────────────────────────────────────
# Italian terraced gardens, in model metres. The grid of paths, the round fountains, the walls of the central
# terrace, the steps and the trees come from OpenStreetMap (ways 315210748, 905236755/58, 9052367xx, 1010227xxx;
# tree nodes 9220720713–16, 93210859xx, 93223483xx); the shape of the parterres from the PNOA orthophoto; the
# levels of the terraces from the IGN MDT05 (central terrace 0, side terraces −1, the upper ones −2).
SAND = (0.84, 0.78, 0.66)
PAVE = (0.80, 0.77, 0.71)
BOX = (0.19, 0.31, 0.14)          # boxwood hedges
BOX_D = (0.15, 0.26, 0.12)
GRASS = (0.40, 0.50, 0.25)
FLOWER = (0.62, 0.30, 0.30)
WATER = (0.22, 0.36, 0.42)
BARK = (0.36, 0.27, 0.20)
GFOUND = -6.0

# terraces: (x0, x1, z0, z1, level)
TERRACES = [
    (-17.7, 16.9, -52.0, 14.0, 0.0),      # central terrace with the house
    (-17.7, 16.9, 14.0, 37.0, -1.0),      # entrance garden
    (-45.5, -17.7, -40.0, 22.0, -1.0),    # side terraces
    (16.9, 45.6, -40.0, 22.0, -1.0),
    (-45.5, -17.7, -70.4, -40.0, -2.0),   # upper terraces
    (-17.7, 16.9, -70.4, -52.0, -2.0),
    (16.9, 45.6, -70.4, -40.0, -2.0),
]


def level_at(x, z):
    for x0, x1, z0, z1, lv in TERRACES:
        if x0 <= x <= x1 and z0 <= z <= z1:
            return lv
    return -2.0


def ngon(cx, cz, r, n=20):
    return [(cx + r * math.cos(a), cz + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def chamfer_rect(x0, x1, z0, z1, ch=(1.6, 1.6, 1.6, 1.6)):
    """A rectangle with its corners cut (−x−z, +x−z, +x+z, −x+z)."""
    a, b, c, d = ch
    return [(x0 + a, z0), (x1 - b, z0), (x1, z0 + b), (x1, z1 - c), (x1 - c, z1), (x0 + d, z1), (x0, z1 - d), (x0, z0 + a)]


def notched_rect(x0, x1, z0, z1, ncx, ncz, nr, ch=1.4):
    """A rectangle whose +x edge has a round notch around the plaza centred at (ncx, ncz), radius nr."""
    hz = (z1 - z0) / 2
    cut_ = hz < math.sqrt(max(0.0, nr * nr - (ncx - x1) ** 2))      # the notch reaches the long sides before the short one
    t0 = math.asin(hz / nr) if cut_ else math.acos(min(1.0, (ncx - x1) / nr))
    arc = [(ncx - nr * math.cos(t), ncz + nr * math.sin(t)) for t in np.linspace(-t0, t0, 11)]
    return [(x0, z0 + ch), (x0 + ch, z0)] + ([] if cut_ else [(x1, z0)]) + arc + ([] if cut_ else [(x1, z1)]) + [(x0 + ch, z1), (x0, z1 - ch)]


def hedge_ring(ring, y, h=0.85, w=0.75, c=BOX):
    return extrude(ring, y - 0.05, y + h, c, holes=[offset(ring, -w)])


def parterre(ring, y, kind=0, seed=0):
    """A boxwood parterre: an outer hedge, an inner one behind a strip of sand, grass in the middle and a pattern.
    ring: the outline, or a function giving it drawn in by d metres."""
    r = np.random.default_rng(seed)
    at_ = ring if callable(ring) else (lambda d: offset(ring, -d) if d else ring)
    out = [extrude(at_(0), y - 0.05, y + 0.85, BOX, holes=[at_(0.75)]),
           extrude(at_(1.45), y - 0.05, y + 0.6, BOX_D, holes=[at_(1.95)])]
    inner = at_(1.95)
    out.append(extrude(inner, y - 0.05, y + 0.06, GRASS))
    xs = [p[0] for p in inner]; zs = [p[1] for p in inner]
    cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
    w, d = (max(xs) - min(xs)) / 2, (max(zs) - min(zs)) / 2
    if kind == 0:                                   # a clipped yew in the middle
        bush(cx, cz, y, 1.5, (0.26, 0.38, 0.18), seed)
    elif kind == 1:                                 # four little hedge knots (the cross pattern)
        for sx in (-1, 1):
            for sz in (-1, 1):
                k = ngon(cx + sx * w * 0.45, cz + sz * d * 0.45, min(w, d) * 0.32, 10)
                out.append(hedge_ring(k, y, h=0.35, w=0.25, c=BOX_D))
        out.append(extrude(ngon(cx, cz, 0.6, 8), y, y + 0.5, FLOWER))
    else:                                           # flower beds along a cross of hedge
        out.append(B(cx - 0.18, cx + 0.18, y, y + 0.4, cz - d * 0.8, cz + d * 0.8, BOX_D))
        out.append(B(cx - w * 0.8, cx + w * 0.8, y, y + 0.4, cz - 0.18, cz + 0.18, BOX_D))
        for sx in (-1, 1):
            for sz in (-1, 1):
                out.append(B(cx + sx * w * 0.5 - 0.6, cx + sx * w * 0.5 + 0.6, y, y + 0.15,
                             cz + sz * d * 0.5 - 0.9, cz + sz * d * 0.5 + 0.9, FLOWER if r.random() < 0.5 else (0.75, 0.62, 0.35)))
    return out


def fountain(cx, cz, y, r, bowl=True, pave=0.0, diamond=False):
    """A round basin (or, on the side terraces, a square one set diagonally) with its gadrooned bowl and a small jet."""
    out = []
    P = (lambda q: [(cx + q * 1.2, cz), (cx, cz + q * 1.2), (cx - q * 1.2, cz), (cx, cz - q * 1.2)]) if diamond else (lambda q: ngon(cx, cz, q, 24))
    if pave:
        out.append(extrude(ngon(cx, cz, pave, 28), y - 0.05, y + 0.02, PAVE))
    out.append(extrude(P(r), y, y + 0.5, granite(0.98), holes=[P(r - 0.35)]))
    out.append(extrude(P(r - 0.35), y - 0.05, y + 0.32, WATER))
    if bowl:
        out.append(lathe([(0.42, 0), (0.33, 0.25), (0.30, 0.85), (0.42, 1.0), (1.0, 1.2), (1.18, 1.38), (1.2, 1.5), (1.06, 1.52), (1.0, 1.44), (0.0, 1.44)], granite(0.92), 18).T(cx, y + 0.1, cz))
        out.append(cyl(0.05, 0.02, 0.9, (0.86, 0.91, 0.94), 5).T(cx, y + 1.5, cz))
    return out


def stairs(x0, x1, z0, z1, y_hi, y_lo, axis):
    """Steps going down from y_hi to y_lo, from z0 towards z1 (axis 'z') or from x0 towards x1 (axis 'x')."""
    out = []
    n = max(2, int(round((y_hi - y_lo) / 0.17)))
    for k in range(n):
        top = y_hi - (k + 1) * (y_hi - y_lo) / n
        if axis == "z":
            za, zb = z0 + (z1 - z0) * k / n, z0 + (z1 - z0) * (k + 1) / n
            out.append(B(x0, x1, GFOUND, top + (y_hi - y_lo) / n, *sorted((za, zb)), granite(1.03)))
        else:
            xa, xb = x0 + (x1 - x0) * k / n, x0 + (x1 - x0) * (k + 1) / n
            out.append(B(*sorted((xa, xb)), GFOUND, top + (y_hi - y_lo) / n, z0, z1, granite(1.03)))
    return out


def railing(pts, y, h=1.2, c=IRON):
    out = []
    for (xa, za), (xb, zb) in zip(pts, pts[1:]):
        L = math.hypot(xb - xa, zb - za)
        n = max(1, int(L / 2.5))
        for k in range(n + 1):
            x, z = xa + (xb - xa) * k / n, za + (zb - za) * k / n
            out.append(B(x - 0.04, x + 0.04, y, y + h, z - 0.04, z + 0.04, c))
        for yy in (y + 0.15, y + h - 0.1):
            out.append(tube([(xa, yy, za), (xb, yy, zb)], 0.025, c, 4))
    return out


# ── Trees (positions, heights and crowns from OpenStreetMap) ────────────────
# Each crown is built from many irregular clumps of foliage (spheres dented with 3D noise), darker underneath
# and lighter on top, carried by visible boughs, with the habit of each species.
def bush(x, z, y, r, c, seed):
    for k, (dx, dz, hh, q) in enumerate(((0, 0, 0.5, 0.9), (0.4, 0.2, 0.9, 0.6), (-0.35, -0.2, 1.05, 0.6), (0, 0.1, 1.5, 0.45))):
        A.clump(x + dx * r, y + hh * r, z + dz * r, r * q, c, seed + k, 7)


def sequoia(x, z, y, h, crown, seed):
    """Giant sequoia: a straight red trunk with a flared foot, short drooping boughs and a narrow spire."""
    prism("madera", 1.5, 0.8, y - 0.2, y + 2.4, (0.50, 0.29, 0.19), 9, x, z)
    A.fir(x, z, y, h, crown * 0.5, (0.22, 0.33, 0.18), seed, 20, 8, 0.12, 0.62, 0.55, (0.50, 0.29, 0.19))


def cedar(x, z, y, h, crown, seed):
    """Lebanon cedar: a massive trunk, great ascending limbs and wide flat tables of blue-green foliage."""
    r = np.random.default_rng(seed)
    bk = np.array((0.40, 0.34, 0.29))
    fork = (x, y + h * 0.2, z)
    rod("madera", (x, y - 0.3, z), fork, 1.25, 1.0, bk, 9)
    rod("madera", fork, (x, y + h * 0.92, z), 0.85, 0.15, bk, 7)
    for t, n, R in ((0.27, 7, 0.40), (0.38, 7, 0.38), (0.50, 7, 0.34), (0.61, 6, 0.29), (0.72, 5, 0.22), (0.83, 4, 0.14), (0.93, 2, 0.05)):
        for j in range(n):
            a = j * 2 * math.pi / n + t * 9 + r.normal(0, 0.2)
            d = crown * R * r.uniform(0.75, 1.1)
            p = np.array((x + d * math.cos(a), y + h * t + r.normal(0, 0.45), z + d * math.sin(a)))
            rod("madera", (x, y + h * (t - 0.09), z), p, 0.3 * (1.2 - t), 0.07, bk, 4)
            for q, w in ((1.0, 0.105), (0.72, 0.1), (0.42, 0.09)):
                A.pad(x + (p[0] - x) * q, p[1] + 0.25 - (1 - q) * 0.8, z + (p[2] - z) * q, crown * w * r.uniform(0.85, 1.15) * (1.15 - 0.45 * t), (0.26, 0.36, 0.29), int(r.integers(1 << 30)), 15, 0.13, 0.06, core=0.8)


def pine(x, z, y, h, crown, seed, kind="jeffrey"):
    r = np.random.default_rng(seed)
    sab = kind == "sabine"
    bk, c = (np.array((0.38, 0.34, 0.30)), (0.40, 0.46, 0.33)) if sab else (np.array((0.48, 0.32, 0.23)), (0.27, 0.38, 0.21))
    st = [((x, y - 0.3, z), (x, y + h * 0.95, z))]
    if sab:
        f = (x, y + h * 0.35, z)
        rod("madera", (x, y - 0.3, z), f, 0.6, 0.45, bk, 7)
        st = [(f, (x + crown * 0.18 * math.cos(k * 2.1 + 0.4), y + h * 0.93, z + crown * 0.18 * math.sin(k * 2.1 + 0.4))) for k in range(3)]
    for a, b in st:
        rod("madera", a, b, 0.42, 0.08, bk, 6)
    n = 30
    for k in range(n):
        t = 0.36 + 0.62 * k / n
        a, b = np.array(st[k % len(st)])
        v = min(1.0, max(0.0, (t * h + y - a[1]) / (b[1] - a[1])))
        o = a + (b - a) * v
        d = crown * 0.5 * (1.12 - t) * r.uniform(0.75, 1.25)
        g = k * 2.4
        p = o + (d * math.cos(g), d * 0.12, d * math.sin(g))
        rod("madera", o, p, 0.1, 0.04, bk, 3)
        A.pad(*p, crown * r.uniform(0.11, 0.17) * (1.25 - 0.5 * t), c, int(r.integers(1 << 30)), 8, 0.45, 0.3, core=0.62)


def sabine(x, z, y, h, crown, seed):
    pine(x, z, y, h, crown, seed, "sabine")


def conifer(x, z, y, h, crown, seed):
    A.fir(x, z, y, h, crown * 0.52, (0.21, 0.32, 0.20), seed, 15, 10, 0.1, 0.75, 0.35)


TREES = [  # (x, z, kind, height, crown)  — OSM nodes
    (26.0, -48.2, cedar, 27, 30),        # Cedro del Líbano de la Casita de Arriba
    (36.1, 11.6, sabine, 25, 17),        # Pino de Sabine de la Casita de Arriba I
    (23.7, -9.7, pine, 15, 8),           # Pino de Jeffrey I
    (46.4, -35.4, pine, 14, 8),          # Pino de Jeffrey II
    (5.0, 17.9, sequoia, 30, 9),         # sequoias (height not mapped: about 30 m on the photos)
    (15.2, 19.3, sequoia, 28, 8),
    (-14.0, 18.8, sequoia, 30, 9),
    (-14.8, 33.1, sequoia, 28, 8),
    (-8.0, -43.9, conifer, 20, 12),      # needle-leaved trees without species
    (21.6, 13.3, conifer, 16, 8),
    (-25.7, -49.7, conifer, 22, 16),
]


def garden():
    parts = []
    # Terraces: solid platforms of sand with granite retaining walls, down into the ground
    for x0, x1, z0, z1, lv in TERRACES:
        parts.append(extrude(rect_ring((x1 - x0) / 2, (z1 - z0) / 2), GFOUND, lv, granite(0.95), top_c=SAND)
                     .T((x0 + x1) / 2, 0, (z0 + z1) / 2))
    # Parapets (0.4 m) on the sides of the central terrace, with gaps for the steps
    for x in (-17.7, 16.9):
        gap = (-1.8, 0.6) if x < 0 else (2.7, 4.9)
        for za, zb in ((-52.0, gap[0]), (gap[1], 14.0)):
            parts.append(B(x - 0.25, x + 0.25, -0.05, 0.4, za, zb, granite(1.04)))
    parts.append(B(-17.7, -1.6, -0.05, 0.4, -52.25, -51.75, granite(1.04)))
    parts.append(B(1.6, 16.9, -0.05, 0.4, -52.25, -51.75, granite(1.04)))
    parts.append(B(-17.7, -2.2, -0.05, 0.4, 13.75, 14.25, granite(1.04)))
    parts.append(B(2.2, 16.9, -0.05, 0.4, 13.75, 14.25, granite(1.04)))
    # Steps between the terraces
    parts += stairs(-1.6, 1.6, -52.0, -56.8, 0.0, -2.0, "z")
    parts += stairs(-2.2, 2.2, 14.0, 16.2, 0.0, -1.0, "z")
    parts += stairs(-17.7, -20.0, -1.8, 0.6, 0.0, -1.0, "x")
    parts += stairs(16.9, 19.2, 2.7, 4.9, 0.0, -1.0, "x")
    for sx in (-1, 1):
        parts += stairs(sx * 30.7 - 1.5, sx * 30.7 + 1.5, -40.0, -42.0, -1.0, -2.0, "z")

    # Central terrace: the fountain plaza in front of the garden door, the upper fountain, six parterres
    parts.append(extrude(ngon(0.0, -16.5, 4.3, 28), -0.05, 0.02, PAVE))      # a bowl on a foot, four stone seats round it
    parts.append(lathe([(0.55, 0), (0.42, 0.2), (0.36, 0.7), (1.05, 0.9), (1.15, 1.02), (1.0, 1.04), (0.0, 0.98)], granite(0.88), 18).T(0, 0, -16.5))
    for k in range(4):
        a0 = math.pi / 4 + k * math.pi / 2
        parts.append(lathe([(0.42, 0), (0.34, 0.15), (0.34, 0.5), (0.5, 0.62), (0.5, 0.72), (0, 0.72)], granite(0.9), 8).T(1.55 * math.cos(a0), 0, -16.5 + 1.55 * math.sin(a0)))
    parts += fountain(0.0, -36.7, 0.0, 2.2, bowl=False, pave=3.0)
    parts.append(cyl(0.1, 0.05, 1.2, granite(1.08), 8).T(0, 0.3, -36.7))
    for sx in (-1, 1):
        rings = (lambda d: notched_rect(-14.6 + d, -2.0 - d, -21.6 + d, -11.6 - d, 0.0, -16.5, 5.0 + d),
                 chamfer_rect(-14.6, -2.0, -35.2, -24.6, (1.4, 3.6, 1.4, 1.4)),
                 chamfer_rect(-14.6, -2.0, -50.5, -40.8))
        for k, ring in enumerate(rings):
            if callable(ring):
                rg = lambda d, sx=sx, ring=ring: [(-sx * x, z) for x, z in ring(d)]  # noqa: E731
            else:
                rg = ring if sx < 0 else [(-x, z) for x, z in ring]
            parts += parterre(rg, 0.0, kind=(0, 0, 2)[k], seed=k + 10 * (sx + 1))
    # Side terraces: two columns of three parterres each side, round fountains and hedge rings at the crossings
    for sx in (-1, 1):
        cols = ((-43.2, -32.6), (-28.8, -19.6))
        rows = ((-35.3, -19.6), (-16.5, -2.2), (0.8, 19.2))
        for ci, (xa, xb) in enumerate(cols):
            for ri, (za, zb) in enumerate(rows):
                x0, x1 = (xa, xb) if sx < 0 else (-xb, -xa)
                ring = chamfer_rect(x0, x1, za, zb, (2.2, 2.2, 2.2, 2.2))
                parts += parterre(ring, -1.0, kind=1 if (ci + ri) % 2 == 0 else 2, seed=100 + ci * 7 + ri * 3 + sx)
        cx = sx * 30.7
        parts += fountain(cx, -0.5, -1.0, 1.9, bowl=True, pave=3.0, diamond=True)
        parts += fountain(cx, -36.7, -1.0, 1.9, bowl=True, pave=3.0, diamond=True)
        parts.append(hedge_ring(ngon(cx, -18.1, 2.4, 16), -1.0, h=0.6, w=0.45))
        parts.append(extrude(ngon(cx, -18.1, 1.95, 16), -1.05, -0.7, FLOWER))
        # upper terraces: a large lawn parterre each side, under the big trees
        x0, x1 = (-43.0, -21.0) if sx < 0 else (20.0, 43.0)
        ring = chamfer_rect(x0, x1, -62.0, -43.0, (2.5, 2.5, 2.5, 2.5))
        parts.append(hedge_ring(ring, -2.0))
        parts.append(extrude(offset(ring, -0.45), -2.05, -1.94, GRASS))
    # Entrance garden: the path to the gate and two small walled flower gardens
    parts.append(B(-1.6, 1.6, -1.05, -0.97, 16.2, 37.0, PAVE))
    for sx in (-1, 1):
        for xa, xb in ((4.5, 9.8), (10.8, 16.2)):
            x0, x1 = (xa, xb) if sx > 0 else (-xb, -xa)
            ring = chamfer_rect(x0, x1, 29.0, 36.5, (1.0, 1.0, 1.0, 1.0))
            parts += parterre(ring, -1.0, kind=2, seed=200 + int(xa) + sx)
        # iron fences beside the house front (OSM ways 1010227621/22)
        parts += railing([(sx * 8.45, 7.4), (sx * 8.45, 14.0)], 0.0)
    # The garden fence on its granite curb (OSM way 1010371116), simplified to the rectangle of the terraces
    fence = [(-45.5, 22.0), (-45.5, -70.4), (45.6, -70.4), (45.6, 22.0)]
    for (xa, za), (xb, zb) in zip(fence, fence[1:]):
        x0, x1 = sorted((xa, xb)); z0, z1 = sorted((za, zb))
        lv = -2.0 if max(z0, z1) <= -40 else -1.0
        if abs(x1 - x0) < 0.01:            # along z: two pieces at their two levels
            parts.append(B(x0 - 0.3, x0 + 0.3, GFOUND, -1.6, -70.4, -40.0, granite(0.98)))
            parts.append(B(x0 - 0.3, x0 + 0.3, GFOUND, -0.6, -40.0, 22.0, granite(0.98)))
            parts += railing([(x0, -70.4), (x0, -40.0)], -1.6)
            parts += railing([(x0, -40.0), (x0, 22.0)], -0.6)
        else:
            parts.append(B(x0, x1, GFOUND, lv + 0.4, z0 - 0.3, z0 + 0.3, granite(0.98)))
            parts += railing([(x0, z0), (x1, z0)], lv + 0.4)
    # Trees
    for i, (x, z, kind, h, crown) in enumerate(TREES):
        kind(x, z, level_at(x, z), h, crown, 500 + 37 * i)
    return merge(parts)


MATS = [("jardin", BOX), ("jardin", BOX_D), ("jardin", GRASS), ("jardin", FLOWER), ("suelo", SAND), ("losas", PAVE), ("water", WATER), ("hierro", IRON), ("arenisca", tuple(granite()))]


def lay(m):
    """Share the faces of the garden out among the materials, by their colour."""
    c = m.c[m.f].mean(1)
    green = (c[:, 1] > c[:, 0] * 1.05) & (c[:, 1] > c[:, 2] * 1.05)
    d = np.stack([np.abs(c - np.array(q)).sum(1) for _, q in MATS], 1)
    k = np.array([n for n, _ in MATS], object)[d.argmin(1)]
    brown = (c[:, 0] > c[:, 2] * 1.25) & (c.sum(1) < 1.35)
    k[green | brown | (d.min(1) > 0.6)] = "jardin"
    for n in set(k):
        f = m.f[k == n]
        u, inv = np.unique(f, return_inverse=True)
        A.mesh(n, Mesh(m.v[u], inv.reshape(-1, 3), m.c[u]))


def main():
    house()
    lay(garden())
    A.save("Q953919", vary=0.1)


if __name__ == "__main__":
    main()
