"""
Casita del Príncipe, or Casita de Abajo (Q3848635), El Escorial — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Juan de Villanueva (1739–1811), 1771–1775 for the Prince of Asturias, the future Carlos IV, enlarged
with the rear wing in 1781–1784; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 86425434 and its building:parts (891230443–50), plus way 891450370: a long block of 83.8 m,
  long axis at 6.6°, so the main façade faces 96.6° (east, towards the round fountain and the gate). The main
  block 28.7 m × 7.9 m (Wikipedia: «una fachada de 27 metros»), the portico 6.3 m (7.8 m measured on the photos)
  standing out 1.8 m, the rear wing 7.6 m wide reaching 18.2 m back with its porch to 20.2 m, low bridges of
  4 m over the passages to the rear garden, and the two long one-floor end wings (23.5 × 9 m).
- The PNOA orthophoto (IGN) confirms the plan, the two hipped roofs of the side bodies, the tower in the middle,
  the hipped roof of the rear wing, and shows the gardens.
- Heights measured on near-frontal photos (Wikimedia Commons «Casita del Príncipe 1.jpg» and «El Escorial - Casa
  del Príncipe Don Carlos (Casita del Príncipe) 04.jpg» for the main façade, «… 02.jpg» for the rear porch),
  scaled by the widths above, ±5–8 %: the floor of the house 1.0 m above the walk in front; ground-floor
  cornice 5.0 m above the floor, the low upper floor of the side bodies to an eave at 6.4 m; four Tuscan
  columns 4.3 m carrying the entablature and the balcony at 5.4 m; the central tower to its cornice at 9.1 m,
  its lead roof to 10.3 m and the spire with its ball and vane to about 14.8 m. End wings: eave about 4 m.
  Rear porch (west): two Tuscan columns in antis between broad piers, arched door, attic to 5.7 m.
Granite ashlar (the warm, pale stone of El Escorial) for all the house; the end wings rendered pale ochre with
granite plinth, pilasters and frames; roofs of slate, the tower roof and spire of lead; white louvred shutters;
the balcony railing of painted iron.

Axes (docs/MODEL_SPEC.md): +Y up, the main façade faces +Z (east), +X to the north (heading − 90° = 6.6°),
origin in the middle of the main block on the axis of the portico; y = 0 is the walk in front of the house.

The gardens: the front garden (east) with the round fountain and eight parterres between radiating paths; the
rear garden (west) with its grid of twelve parterres, the small fountain and the two boxwood broderie
parterres at the end of the axis. Hedges, paths, fountains and walls from OpenStreetMap, the planting of the
parterres from the PNOA orthophoto, the levels from the IGN MDT05: the rear garden and the floor of the house
1.0 m above the walk, the front garden going down to −1.0 m at the fountain and −2.2 m at its far end, the
broderie terrace rising to +2.6 m. Trees: only those mapped in OpenStreetMap, each with the habit of its species.

    python model_sources/Q3848635_casita_del_principe.py   -> models/Q3848635/model.glb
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
from archkit import add, at, bx, column, disc, limb as rod, mould, op, prism, rect as rc_, recess, up, wall  # noqa: E402
import villakit  # noqa: E402
from villakit import GS, WH, courses, frame4, hiproof, lantern, lerp, louvres, quoin, rail, sash, slope, win  # noqa: E402

rng = np.random.default_rng(1772)

GRANITE = np.array((0.80, 0.75, 0.64))
RENDER = (0.88, 0.81, 0.66)
SLATE = (0.36, 0.37, 0.40)
SLATE_L = (0.50, 0.51, 0.53)        # the paler roofs of the end wings
LEAD = (0.47, 0.48, 0.50)
SHUTTER = (0.94, 0.94, 0.91)
DOOR = (0.90, 0.90, 0.87)
GLASS = (0.13, 0.15, 0.17)
IRON = (0.10, 0.10, 0.11)
RAIL = (0.33, 0.43, 0.45)           # painted iron of the balcony
FOUND = -2.5

FLOOR = 1.0                          # floor of the house (and the rear garden) above the walk
XB, ZF, ZR = 14.4, 5.6, -2.3         # main block: half-width, front and rear façades
XT = 3.8                             # half-width of the central tower and of the rear wing
GF_CORN = 6.0                        # top of the ground-floor cornice
EAVE = 7.4                           # eave of the side bodies
T_CORN = 10.1                        # top of the cornice of the tower
ZW_END, ZW_PORCH = -18.2, -20.2      # rear wing and its porch
XE0, XE1, ZE_F = 18.4, 41.9, 6.7     # end wings
E_EAVE = 5.0


def granite(k=1.0):
    return tuple(np.clip(GRANITE * k * (1 + rng.normal(0, 0.02)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    x0, x1 = sorted((x0, x1)); z0, z1 = sorted((z0, z1)); y0, y1 = sorted((y0, y1))
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def rect_ring(x, z):
    return [(-x, -z), (x, -z), (x, z), (-x, z)]


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


# ── Openings ─────────────────────────────────────────────────────────────────
# ── The house (from the photographs of its fronts) ─────────────────────────────────────────────────────────────────
GN, OC = np.array((0.80, 0.745, 0.645)), np.array((0.87, 0.785, 0.67))
LD, LB = np.array((0.50, 0.49, 0.515)), np.array((0.44, 0.46, 0.49))
villakit.STONE, villakit.JOINTS = "arenisca", False            # the game draws the joints of the ashlar
F, G, AT, E = FLOOR, GF_CORN, 6.35, EAVE               # floor, ground-floor cornice, foot of the attic, its eave
GB = np.array((0.36, 0.47, 0.48))                       # the painted iron of the balcony


def ashlar(L, y0, y1, al, corners=(True, True), fl=F):
    """A granite wall with its plinth, joints and corner strips; al = the windows, already made."""
    wall("arenisca", -L / 2, L / 2, y0, y1, GN, 0, al)
    bx("arenisca", -L / 2, L / 2, FOUND, y0, 0, 0.1, GN * 0.92, "xXZY")
    courses(-L / 2, L / 2, y0, y1, GN, 0.40, gaps=[(o[0] - o[1] / 2 - 0.24, o[0] + o[1] / 2 + 0.24, o[2] - 0.25, o[3] + 0.8) for o in al])
    for t, on in zip((-1, 1), corners):
        if on:
            quoin(*sorted((t * L / 2, t * (L / 2 - 0.75))), y0, y1, GN * 1.02, 0.40)


def attic(L, us, y0=AT, y1=E - 0.2, w=1.1, h=0.75):
    al = [win(u, y0 + 0.08, w, h, GN, fr=0, sill=False, d=0.08) for u in us]
    wall("arenisca", -L / 2, L / 2, y0, y1, GN * 0.99, 0, al)


def body(s):
    """A side body: ground floor, cornice, low attic and hipped roof."""
    L = XB - XT
    cx = s * (XB + XT) / 2
    D = ZF - ZR
    for sg in (1, -1):
        with at(0 if sg > 0 else 180, cx, ZF if sg > 0 else ZR):
            o = s * sg                                        # +1: the outer end is on the right
            us = [o * v for v in ((-3.4, 0.1, 3.5) if sg > 0 else (-0.6, 3.0))]
            al = [win(u, F + 1.35, 1.15, 1.85, GN, True, shut=("louvre", "louvre", "open")[k % 3] if sg > 0 else "louvre") for k, u in enumerate(us)]
            if sg < 0:
                al.append(win(-o * 4.0, F + 1.7, 0.6, 1.2, GN, False))
            ashlar(L, F + 0.35, G - 0.6, al, (o < 0, o > 0))
    with at(90 * s, s * XB, (ZF + ZR) / 2):
        ashlar(D, F + 0.35, G - 0.6, [win(u, F + 1.35, 1.15, 1.85, GN, True) for u in ((-2.0, 2.0) if True else ())])
    P = [(s * XT, ZF), (s * XB, ZF), (s * XB, ZR), (s * XT, ZR)]
    mould("arenisca", P, [(0.0, G - 0.6), (0.06, G - 0.6), (0.06, G - 0.38), (0.02, G - 0.38), (0.02, G - 0.22), (0.3, G - 0.12), (0.34, G)], GN * 1.03)
    mould("lead", P, [(0.34, G), (0.0, AT)], LB)
    q = [(s * XT, ZF - 0.1), (s * (XB - 0.1), ZF - 0.1), (s * (XB - 0.1), ZR + 0.1), (s * XT, ZR + 0.1)]
    for sg in (1, -1):
        with at(0 if sg > 0 else 180, cx, (ZF - 0.1) if sg > 0 else (ZR + 0.1)):
            attic(L - 0.2, [s * sg * v for v in ((-3.4, 0.1, 3.5) if sg > 0 else (-0.6, 3.0))])
    with at(90 * s, s * (XB - 0.1), (ZF + ZR) / 2):
        attic(D - 0.2, (-2.0, 2.0))
    mould("arenisca", q, [(0.0, E - 0.24), (0.12, E - 0.2), (0.24, E - 0.08), (0.26, E)], GN * 1.05)
    x0, x1 = s * (XT - 0.3), s * (XB + 0.2)
    k = (D + 0.2) / 2
    zm, y1 = (ZF + ZR) / 2, E + 1.55
    a, b = (x0, E, ZF + 0.16), (x1, E, ZF + 0.16)
    slope((a, b), ((x0, y1, zm), (x1 - s * k, y1, zm)), LD, 11, (0, 1, 1), rows=4)
    slope(((x0, E, ZR - 0.16), (x1, E, ZR - 0.16)), ((x0, y1, zm), (x1 - s * k, y1, zm)), LD, 11, (0, 1, -1), rows=4)
    slope((b, (x1, E, ZR - 0.16)), ((x1 - s * k, y1, zm), (x1 - s * k, y1, zm)), LD, 7, (s, 1, 0), seam=False)
    for z in (ZF + 0.16, ZR - 0.16):
        rod("lead", (x1, E + 0.03, z), (x1 - s * k, y1 + 0.03, zm), 0.07, 0.07, LB, 4)
    rod("lead", (x0, y1 + 0.03, zm), (x1 - s * k, y1 + 0.03, zm), 0.08, 0.08, LB, 4)
    bx("arenisca", *sorted((s * 9.4, s * 10.4)), E + 0.6, E + 2.0, ZR + 0.9, ZR + 1.6, GN * 0.95)          # a chimney
    bx("lead", *sorted((s * 9.3, s * 10.5)), E + 2.0, E + 2.12, ZR + 0.8, ZR + 1.7, LB, "xXzZYy")
    bx("lead", *sorted((s * XT, s * 5.7)), E, E + 1.35, -0.6, 3.6, LD, "xXzZ")                             # the raised roofs beside the tower
    frame4(1.15, 2.3, E + 1.35, 0.75, 1.7, E + 1.65, LB, (3, 5), cx=s * 4.75, cz=1.5, seam=False)
    up("lead", [(s * 4.75 - 0.75, E + 1.65, -0.2), (s * 4.75 + 0.75, E + 1.65, -0.2), (s * 4.75 + 0.75, E + 1.65, 3.2), (s * 4.75 - 0.75, E + 1.65, 3.2)], LB * 1.05)


def tower():
    T, zt = T_CORN, 0.45                                       # the tower goes from the front back to the rear wing
    D = ZF - ZR
    # ground floor behind the portico
    with at(0, 0, ZF):
        d = op(0, 1.75, F + 0.02, F + 3.45, 0)
        al = [win(t * 2.3, F + 1.3, 1.05, 1.75, GN, False, shut="open" if t < 0 else "sash") for t in (-1, 1)]
        wall("arenisca", -XT, XT, F, G - 0.3, GN, 0, al + [d])
        recess("arenisca", d, 0.3, GN, GS)
        sash(0, 1.75, F + 0.02, 3.4, -0.28, WH, 4, 2)
        rc_("madera", -0.85, 0.85, F + 0.02, F + 0.95, WH, -0.2)
        for t in (-1, 1):
            bx("arenisca", t * 2.3 - 0.65, t * 2.3 + 0.65, F + 3.6, F + 4.05, 0, 0.05, GN * 1.05, "xXZYy")   # carved panels
            for k in (-0.35, 0.35):
                A.ring("arenisca", t * 2.3 + k, F + 3.82, 0.07, 0.14, GN * 0.8, 0.056, 10)
            rc_("arenisca", t * 2.3 - 0.15, t * 2.3 + 0.15, F + 3.79, F + 3.85, GN * 0.75, 0.056)
            rc_("arenisca", t * 2.3 - 0.03, t * 2.3 + 0.03, F + 3.67, F + 3.97, GN * 0.75, 0.056)
            bx("arenisca", t * 2.3 - 0.6, t * 2.3 + 0.6, F, F + 0.5, 0, 0.45, GN, "xXZY")
        # the portico
        PD, HW = 1.9, 3.75
        for x in (-3.3, -1.32, 1.32, 3.3):
            column("arenisca", x, PD - 0.45, F, F + 4.35, 0.32, GN * 1.02, order="tuscan", seg=14, flutes=False)
        bx("arenisca", -HW, HW, F + 4.35, F + 4.95, 0, PD - 0.1, GN, "xXZy")
        with at(0, 0, 0):
            mould("arenisca", [(-HW, PD - 0.1), (HW, PD - 0.1), (HW, 0), (-HW, 0)], [(0, F + 4.95), (0.05, F + 4.98), (0.28, F + 5.08), (0.32, F + 5.2)], GN * 1.05, top=GN * 0.95)
        for k in range(4):                                      # the steps on three sides
            q = 0.34 * k
            bx("arenisca", -HW - 0.1 - q, HW + 0.1 + q, FOUND, F - 0.02 - 0.2 * k, 0.05, PD + 0.1 + q, GN * (1.0 + 0.02 * k), "xXZY")
        yb = F + 5.2
        rail(-HW, HW, yb, PD + 0.12, 1.05, GB, 0.17)
        for t in (-1, 1):
            with at(90 * t, t * HW, PD / 2 + 0.06):
                rail(-PD / 2, PD / 2, yb, 0, 1.05, GB, 0.17)
            for x in (t * HW, t * 2.3):
                bx("hierro", x - 0.05, x + 0.05, yb, yb + 1.15, PD + 0.07, PD + 0.17, GB, "xXzZY")
            for k in range(7):
                A.ring("hierro", t * 3.45, yb + 0.16 + 0.12 * k, 0.04, 0.09, GB, PD + 0.135, 6)
    # the upper floor
    W = XT - 0.2
    with at(0, 0, ZF - 0.1):
        al = [win(t * 2.35, yb + 0.5, 1.0, 1.75, GN) for t in (-1, 1)]
        d = op(0, 2.3, yb - 0.05, yb + 2.45, 0)
        wall("arenisca", -W, W, yb - 0.2, T - 0.5, GN, 0, al + [d])
        recess("arenisca", d, 0.75, GN * 0.95, GS)
        louvres(0, 1.1, yb, 2.3, -0.7)
        for t in (-1, 1):
            louvres(t * 0.9, 0.4, yb, 2.3, -0.7)
            column("arenisca", t * 0.68, -0.22, yb, yb + 2.45, 0.17, GN * 1.03, order="ionic", seg=10)
            quoin(*sorted((t * W, t * (W - 0.55))), yb - 0.2, T - 0.5, GN * 1.02, 0.40)
            A.slab("arenisca", [(t * (W + 0.02), G + 0.35), (t * (W + 0.75), G + 0.35), (t * (W + 0.7), G + 0.75), (t * (W + 0.3), G + 0.95), (t * (W + 0.02), G + 1.5)], -0.35, 0.0, GN)
            A.ring("arenisca", t * (W + 0.42), G + 0.66, 0.07, 0.24, GN * 0.82, 0.012, 12)
    for s in (-1, 1):
        with at(90 * s, s * W, (ZF + ZR) / 2):
            rc_("arenisca", -D / 2 + 0.1, D / 2 - 0.1, E - 0.4, T - 0.5, GN, 0)
            courses(-D / 2 + 0.1, D / 2 - 0.1, E, T - 0.5, GN, 0.4)
    with at(180, 0, ZR + 0.1):
        al = [win(u, E + 0.65, w, 1.15, GN) for u, w in ((-2.6, 0.95), (-1.25, 0.6), (1.25, 0.6), (2.6, 0.95))]
        wall("arenisca", -W, W, E - 0.6, T - 0.5, GN, 0, al)
        A.slab("arenisca", [(0.75 * math.cos(t), T - 0.55 + 0.95 * math.sin(t)) for t in np.linspace(0, math.pi, 13)], -0.3, 0.16, GN * 1.04)
        disc("arenisca", 0, T - 0.2, 0.42, GN * 0.85, 0.17, 16)
    q = [(-W, ZF - 0.1), (W, ZF - 0.1), (W, ZR + 0.1), (-W, ZR + 0.1)]
    mould("arenisca", q, [(0, T - 0.5), (0.06, T - 0.48), (0.06, T - 0.3), (0.32, T - 0.12), (0.36, T)], GN * 1.05, top=LB)
    zc, h = (ZF + ZR) / 2, D / 2 - 0.1
    frame4(W + 0.3, h + 0.3, T, W + 0.02, h + 0.02, T + 0.28, LB, (26, 26), cz=zc)
    frame4(W + 0.12, h + 0.12, T + 0.3, W - 0.3, h - 0.3, T + 0.62, LB * 1.05, (26, 26), cz=zc)
    frame4(W - 0.3, h - 0.3, T + 0.62, W - 0.62, h - 0.62, T + 1.2, LB * 1.1, (26, 26), cz=zc)
    frame4(W - 0.62, h - 0.62, T + 1.2, 0.3, 0.3, T + 1.75, LD, (8, 8), cz=zc)
    y = T + 1.6                                                 # the spire
    prism("lead", 0.42, 0.42, y, y + 0.75, LB, 4, 0, zc)
    prism("lead", 0.5, 0.5, y + 0.75, y + 0.9, LB * 1.1, 4, 0, zc, caps="tb")
    prism("lead", 0.33, 0.13, y + 0.9, y + 3.1, LB * 1.05, 4, 0, zc)
    prism("lead", 0.17, 0.1, y + 3.1, y + 3.3, LB * 1.2, 4, 0, zc, caps="tb")
    rod("hierro", (0, y + 3.3, zc), (0, y + 4.5, zc), 0.025, 0.02, GS, 4)
    with at(0, 0, zc):
        A.ring("hierro", 0, y + 4.1, 0.13, 0.17, GS, 0.0, 12)
        for n in (1, -1):
            add("hierro", [(-0.45, y + 4.08, 0), (0.45, y + 4.08, 0), (0.45, y + 4.12, 0), (-0.45, y + 4.12, 0)], GS, (0, 0, n))


def rear():
    """The rear wing with its porch in antis."""
    L = ZR - ZW_END
    for s in (-1, 1):
        with at(90 * s, s * XT, (ZR + ZW_END) / 2):
            us = [-5.9, -2.4, 1.1, 5.0]
            al = [win(u * -s, F + 1.35, 1.1, 2.0, GN, True, shut="louvre" if k % 3 else "open") for k, u in enumerate(us)]
            ashlar(L, F + 0.35, G - 0.6, al, (s > 0, s < 0))
            quoin(-3.05 * s - 0.8 if s > 0 else 2.25, -3.05 * s + 0.8 if s > 0 else 3.85, F + 0.35, G - 0.6, GN * 1.02) if False else None
    P = [(-XT, ZR), (XT, ZR), (XT, ZW_END), (-XT, ZW_END)]
    mould("arenisca", P, [(0.0, G - 0.6), (0.06, G - 0.6), (0.06, G - 0.38), (0.02, G - 0.38), (0.02, G - 0.22), (0.3, G - 0.12), (0.34, G)], GN * 1.03, skip=(0, 2))
    zb, y1 = ZW_END - 0.1, G + 1.9
    for s in (-1, 1):
        slope(((s * (XT + 0.34), G, zb), (s * (XT + 0.34), G, ZR)), ((0, y1, zb), (0, y1, ZR + 0.2)), LD, 16, (s, 1, 0), rows=4)
        for z in (-15.5, -12, -8.5, -5):
            A.add("lead", [(s * 2.7, G + 0.62, z - 0.2), (s * 2.7, G + 0.62, z + 0.2), (s * 2.55, G + 1.0, z)], LB * 0.8, (s, 0.3, 0))
    rod("lead", (0, y1 + 0.03, zb), (0, y1 + 0.03, ZR), 0.09, 0.09, LB, 4)
    # the porch: broad piers, two Tuscan columns, arched door, attic
    dz = ZW_END - ZW_PORCH
    H = 5.15                                                      # soffit
    with at(180, 0, ZW_PORCH):
        for t in (-1, 1):
            a, b = sorted((t * 2.55, t * (XT + 0.15)))
            bx("arenisca", a, b, FOUND, H, -dz, 0, GN, "xXZ")
            courses(a, b, F, H, GN, 0.4)
            for x in (t * (XT + 0.15),):
                with at(90 * t, x, -dz / 2):
                    courses(-dz / 2, dz / 2, F, H, GN, 0.4)
            column("arenisca", t * 1.02, -0.35, F, H, 0.27, GN * 1.03, order="tuscan", seg=14)
        bx("arenisca", -2.55, 2.55, FOUND, F, -dz, 0.12, GN * 1.02, "ZY")
        rc_("arenisca", -2.55, 2.55, F, H, GN * 0.95, -dz)
        rc_("arenisca", 0, 0.001, F, F + 0.01, GN, -dz)
        d = op(0, 1.55, F, F + 3.35, 0.775)
        A.flat("madera", A.shape(d, 0, 6), WH, -dz + 0.05)
        A.band("arenisca", d, 0.16, GN * 1.05, -dz + 0.08, n=6)
        for t in (-1, 1):
            rc_("glass", *sorted((t * 0.12, t * 0.62)), F + 0.95, F + 2.4, GS * 2.2, -dz + 0.07)
            rc_("madera", *sorted((t * 0.02, t * 0.03)), F, F + 2.5, WH * 0.6, -dz + 0.07)
            louvres(t * 1.85, 1.15, F + 1.05, 1.75, -dz + 0.06)
        rc_("madera", -0.775, 0.775, F + 2.5, F + 2.62, WH * 0.9, -dz + 0.08)
        add("arenisca", [(-2.55, H, 0), (2.55, H, 0), (2.55, H, -dz), (-2.55, H, -dz)], GN * 0.85, (0, -1, 0))
        rc_("arenisca", -XT - 0.15, XT + 0.15, H, G - 0.3, GN, 0)
        for t in (-1, 1):
            with at(90 * t, t * (XT + 0.15), -dz / 2):
                rc_("arenisca", -dz / 2, dz / 2, H, G - 0.3, GN, 0)
        W2 = XT + 0.15
        mould("arenisca", [(-W2, 0), (W2, 0), (W2, -dz), (-W2, -dz)], [(0, G - 0.3), (0.3, G - 0.12), (0.36, G)], GN * 1.04)
        mould("lead", [(-W2, 0), (W2, 0), (W2, -dz), (-W2, -dz)], [(0.36, G), (0, G + 0.1)], LB)
        bx("arenisca", -W2 + 0.05, W2 - 0.05, G, G + 1.3, -dz, -0.05, GN, "xXzZ")
        courses(-W2 + 0.05, W2 - 0.05, G, G + 1.3, GN, 0.4, -0.04)
        bx("arenisca", -1.5, 1.5, G + 0.35, G + 0.95, -0.05, 0.0, GN * 1.06, "xXZYy")
        mould("arenisca", [(-W2 + 0.05, -0.05), (W2 - 0.05, -0.05), (W2 - 0.05, -dz), (-W2 + 0.05, -dz)], [(0, G + 1.3), (0.12, G + 1.38), (0.14, G + 1.45)], GN * 1.05)
        for t in (-1, 1):
            slope(((t * (W2 + 0.05), G + 1.45, 0.05), (t * (W2 + 0.05), G + 1.45, -dz - 0.3)), ((0, G + 1.95, 0.05), (0, G + 1.95, -dz - 0.3)), LD, 3, (t, 2, 0))
        add("lead", [(-W2, G + 1.45, 0.05), (W2, G + 1.45, 0.05), (0, G + 1.95, 0.05)], LB, (0, 0, 1))


def wing(s):
    """An end wing: one floor of ochre render on a granite plinth, its long slate-grey roof."""
    x0, x1 = sorted((s * XE0, s * XE1))
    L, D, cx, cz, H = x1 - x0, ZE_F - ZR, (x0 + x1) / 2, (ZE_F + ZR) / 2, 4.6
    for k, (ang, x, z, l) in enumerate(((0, cx, ZE_F, L), (180, cx, ZR, L), (90, x1, cz, D), (-90, x0, cz, D))):
        with at(ang, x, z):
            us = [-9.8, -6.9, -3.6, 3.6, 6.9, 9.8] if k < 2 else [-2.4, 2.4]
            al = [win(u, 1.95, 0.95, 1.35, GN, fr=0.0, sill=False, d=0.1) for u in us]
            if k < 2:
                d = op(0, 1.2, F if k else 0.12, 3.35, 0)
                recess("plaster", d, 0.14, OC, OC * 0.9)
                bx("madera", -0.58, 0.58, d[2], 3.3, -0.14, -0.1, OC * 0.82, "Z")
                A.band("arenisca", d, 0.2, GN, 0.05)
                al.append((d[0], d[1], 1.5, d[3], 0))
                for u in (-1.9, 1.9):
                    lantern(u, 2.6)
            wall("plaster", -l / 2, l / 2, 1.5, H - 0.25, OC, 0, al)
            for a, b in ((-l / 2, -0.6), (0.6, l / 2)) if k < 2 else ((-l / 2, l / 2),):
                bx("plaster", a, b, FOUND, 1.5, 0, 0.03, OC * 0.97, "Z")
                bx("arenisca", a, b, 1.5, 1.72, 0, 0.07, GN, "xXZYy")
            for t in (-1, 1):
                quoin(*sorted((t * l / 2, t * (l / 2 - 0.6))), 0, H - 0.25, GN, 0.4)
    P = [(x0, ZE_F), (x1, ZE_F), (x1, ZR), (x0, ZR)]
    mould("arenisca", P, [(0, H - 0.3), (0.05, H - 0.28), (0.25, H - 0.1), (0.28, H)], GN * 1.04)
    hiproof(x0, x1, ZR, ZE_F, H, 1.75, LD * 1.08, (20, 7), over=0.3, rows=4)
    a = (L + 0.6) / 2 - (D + 0.6) / 2
    rod("lead", (cx - a, H + 1.78, cz), (cx + a, H + 1.78, cz), 0.08, 0.08, LB, 4)
    # the covered passage to the house: a low lead roof on two columns
    p0, p1 = sorted((s * XB, s * XE0))
    m = (p0 + p1) / 2
    for z, sg in ((1.2, 1), (ZR + 0.1, -1)):
        column("arenisca", m, z - sg * 0.2, F, 3.75, 0.17, GN, order="tuscan", seg=10)
        with at(0 if sg > 0 else 180, m, z):
            bx("arenisca", -(p1 - p0) / 2, (p1 - p0) / 2, 3.75, 4.15, -0.4, 0, GN, "zZy")
            for k in (-1.0, 1.0):
                rail(k - 0.95, k + 0.95, F, -0.2, 2.1, (0.12, 0.13, 0.13), 0.2)
    for sg, z in ((1, 1.45), (-1, ZR - 0.15)):
        slope(((p0, 4.15, z), (p1, 4.15, z)), ((p0, 4.75, -0.5), (p1, 4.75, -0.5)), LB, 5, (0, 1, sg))
    for k in range(5):
        bx("arenisca", p0, p1, FOUND, 0.2 * (k + 1), 3.6 - 0.6 * (k + 1), 4.2 - 0.6 * (k + 1), GN * 1.03, "ZY")


def house():
    for s in (-1, 1):
        body(s)
        wing(s)
    tower()
    rear()


# ── The gardens ──────────────────────────────────────────────────────────────
SAND = (0.84, 0.79, 0.67)
PAVE = (0.80, 0.77, 0.70)
BOX = (0.19, 0.31, 0.14)          # boxwood hedges
BOX_D = (0.15, 0.26, 0.12)
GRASS = (0.40, 0.50, 0.25)
LAVENDER = (0.50, 0.50, 0.58)
FLOWER = (0.70, 0.36, 0.34)
FLOWER_Y = (0.86, 0.70, 0.32)
WATER = (0.22, 0.34, 0.38)
GFOUND = -5.0


def ngon(cx, cz, r, n=20, rz=None):
    rz = r if rz is None else rz
    return [(cx + r * math.cos(a), cz + rz * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def level(x, z):
    """Ground level of the gardens (MDT05): the walk 0, the rear garden FLOOR, the front garden going down."""
    if z < -90.0:
        return FLOOR + min(1.6, (-90.0 - z) * 0.05)
    if z <= 5.0:
        return FLOOR
    if z <= 16.5:
        return 0.0
    if z <= 33.5:
        return -0.5 * (z - 16.5) / 17.0
    if z <= 36.0:
        return -0.5 - 0.5 * (z - 33.5) / 2.5
    if z <= 58.0:
        return -1.0
    return -1.0 - 1.2 * min(1.0, (z - 58.0) / 16.0)


def inside(px, pz, ring):
    """Point in polygon (even–odd)."""
    P = np.asarray(ring, float)
    x, z = P[:, 0], P[:, 1]
    x2, z2 = np.roll(x, -1), np.roll(z, -1)
    px = np.asarray(px, float)[..., None]; pz = np.asarray(pz, float)[..., None]
    c = ((z > pz) != (z2 > pz)) & (px < (x2 - x) * (pz - z) / (z2 - z + 1e-12) + x)
    return (np.sum(c, axis=-1) % 2) == 1


def hedge_ring(ring, y, h=0.6, w=0.45, c=BOX):
    return extrude(ring, y - 0.3, y + h, c, holes=[offset(ring, -w)])


def hedge_line(pts, h=0.8, w=0.5, c=BOX, closed=True, lv=None, piece=3.0):
    """A clipped hedge along a polyline whose foot follows the ground (lv(x, z)), cut into short pieces."""
    lv = lv or level
    P = list(pts) + ([pts[0]] if closed else [])
    out = []
    for (xa, za), (xb, zb) in zip(P, P[1:]):
        L = math.hypot(xb - xa, zb - za)
        if L < 0.05:
            continue
        n = max(1, int(math.ceil(L / piece)))
        ux, uz = (xb - xa) / L, (zb - za) / L
        nx, nz = -uz * w / 2, ux * w / 2
        for k in range(n):
            t0, t1 = k / n, (k + 1) / n
            ax, az = xa + (xb - xa) * t0 - ux * w / 2, za + (zb - za) * t0 - uz * w / 2
            bx, bz = xa + (xb - xa) * t1 + ux * w / 2, za + (zb - za) * t1 + uz * w / 2
            y = level((ax + bx) / 2, (az + bz) / 2) if lv is level else lv((ax + bx) / 2, (az + bz) / 2)
            ring = [(ax - nx, az - nz), (bx - nx, bz - nz), (bx + nx, bz + nz), (ax + nx, az + nz)]
            m = extrude(ring, y - 0.35, y + h, c)
            out.append(m)
    return out


def shrub(x, z, y, r, h, c, seed):
    A.clump(x, y + h * 0.42, z, r * 1.05, c, seed, 4, 0.9)


def parterre(ring, y, fill, seed, hedge_h=0.6):
    """A parterre on flat ground: its box hedge and what grows inside (seen on the orthophoto)."""
    r = np.random.default_rng(seed)
    out = [hedge_ring(ring, y, h=hedge_h)]
    inner = offset(ring, -0.45)
    xs = [p[0] for p in inner]; zs = [p[1] for p in inner]
    x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
    if fill == "lavender":
        out.append(extrude(inner, y - 0.05, y + 0.08, (0.42, 0.44, 0.33)))
        for x in np.arange(x0 + 0.9, x1 - 0.5, 1.5):                 # rose bushes in rows
            for k, z in enumerate(np.arange(z0 + 0.9, z1 - 0.5, 1.35)):
                if inside(x, z, offset(inner, -0.4)):
                    A.pad(x + r.normal(0, 0.12), y + 0.42, z + r.normal(0, 0.12), r.uniform(0.42, 0.62), ((0.33, 0.42, 0.24), (0.40, 0.46, 0.28), (0.72, 0.68, 0.58))[int(r.integers(7)) // 3], seed + k, 5, 0.32, 0.5, core=0.7)
    else:
        out.append(extrude(inner, y - 0.05, y + 0.07, GRASS))
        if fill in ("shrubs", "trees"):
            step = 2.6 if fill == "shrubs" else 3.4
            for x in np.arange(x0 + step / 2, x1, step):
                for z in np.arange(z0 + step / 2, z1, step):
                    if inside(x, z, offset(inner, -0.6)):
                        if fill == "shrubs":
                            (shrub(x, z, y, 0.55, 1.1, (0.24, 0.36, 0.17), seed + int(x * 7 + z)))
                        else:
                            (shrub(x, z, y, 0.9, 2.2, (0.22, 0.34, 0.16), seed + int(x * 7 + z)))
        elif fill == "flowers":
            for k in range(6):
                cx, cz = r.uniform(x0 + 1.5, x1 - 1.5), r.uniform(z0 + 1.5, z1 - 1.5)
                if inside(cx, cz, inner):
                    out.append(extrude(ngon(cx, cz, 0.9, 8), y, y + 0.3, FLOWER if k % 2 else FLOWER_Y))
    return out


def fountain(cx, cz, y, r, finial=True):
    """A round granite basin with a thick rounded rim, its water, and the stone pine cone in the middle."""
    out = [lathe([(r - 0.45, 0.0), (r - 0.45, 0.5), (r - 0.35, 0.68), (r - 0.15, 0.72), (r, 0.6), (r + 0.05, 0.35),
                  (r, 0.0)], granite(1.0), 32).T(cx, y, cz)]
    out.append(cyl(r - 0.45, r - 0.45, 0.42, WATER, 32).T(cx, y, cz))
    if finial:
        out.append(B(cx - 0.3, cx + 0.3, y, y + 0.75, cz - 0.3, cz + 0.3, granite(1.02)))
        out.append(lathe([(0.0, 0.0), (0.3, 0.1), (0.36, 0.4), (0.3, 0.7), (0.16, 0.95), (0.0, 1.05)], granite(0.98), 10).T(cx, y + 0.75, cz))
    return out


def stairs_z(x0, x1, z0, z1, y_hi, y_lo):
    """Steps going down from y_hi at z0 to y_lo at z1."""
    out = []
    n = max(2, int(round(abs(y_hi - y_lo) / 0.16)))
    for k in range(n):
        za, zb = z0 + (z1 - z0) * k / n, z0 + (z1 - z0) * (k + 1) / n
        out.append(B(x0, x1, GFOUND, y_hi - k * (y_hi - y_lo) / n, za, zb, granite(1.03)))
    return out


def railing(pts, y, h=1.1, c=IRON):
    out = []
    for (xa, za), (xb, zb) in zip(pts, pts[1:]):
        L = math.hypot(xb - xa, zb - za)
        n = max(1, int(L / 2.5))
        for k in range(n + 1):
            x, z = xa + (xb - xa) * k / n, za + (zb - za) * k / n
            out.append(B(x - 0.04, x + 0.04, y, y + h, z - 0.04, z + 0.04, c))
        for yy in (y + 0.12, y + h - 0.08):
            out.append(tube([(xa, yy, za), (xb, yy, zb)], 0.025, c, 4))
    return out


def wall_line(pts, top_above, c_k=0.98, w=0.5, cap=True):
    """A granite garden wall along a polyline, its top `top_above` m over the ground inside, down to GFOUND."""
    out = []
    for (xa, za), (xb, zb) in zip(pts, pts[1:]):
        L = math.hypot(xb - xa, zb - za)
        n = max(1, int(math.ceil(L / 6.0)))
        ux, uz = (xb - xa) / L, (zb - za) / L
        nx, nz = -uz * w / 2, ux * w / 2
        for k in range(n):
            ax, az = xa + (xb - xa) * k / n, za + (zb - za) * k / n
            bx, bz = xa + (xb - xa) * (k + 1) / n, za + (zb - za) * (k + 1) / n
            y = max(level(ax, az), level(bx, bz)) + top_above
            ring = [(ax - nx, az - nz), (bx - nx, bz - nz), (bx + nx, bz + nz), (ax + nx, az + nz)]
            out.append(extrude(ring, GFOUND, y, granite(c_k)))
            if cap:
                ring2 = [(ax - nx * 1.4 - ux * 0.05, az - nz * 1.4 - uz * 0.05), (bx - nx * 1.4 + ux * 0.05, bz - nz * 1.4 + uz * 0.05),
                         (bx + nx * 1.4 + ux * 0.05, bz + nz * 1.4 + uz * 0.05), (ax + nx * 1.4 - ux * 0.05, az + nz * 1.4 - uz * 0.05)]
                out.append(extrude(ring2, y, y + 0.15, granite(1.07)))
    return out


def heightfield(x0, x1, z0, z1, step, colour_fn):
    """The ground of a sloping garden, its colour painted per vertex (gravel, lawn, flower beds)."""
    nx, nz = int(math.ceil((x1 - x0) / step)), int(math.ceil((z1 - z0) / step))
    xs, zs = np.linspace(x0, x1, nx + 1), np.linspace(z0, z1, nz + 1)
    X, Z = np.meshgrid(xs, zs)
    Y = np.vectorize(level)(X, Z)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    W = nx + 1
    F = []
    for j in range(nz):
        for i in range(nx):
            a = j * W + i
            F += [(a, a + W, a + 1), (a + 1, a + W, a + W + 1)]
    m = Mesh(V, F, SAND)
    m.c = np.asarray(colour_fn(V[:, 0], V[:, 2]), float)
    return m


# Front garden (east): OpenStreetMap ways 996507112–19 (hedges, 0.8 m), 231916287 (the fountain),
# 231916258 (its lawn ring), 231916268 and the radiating paths, 231916286 (wall), 231916327 (hedge).
FRONT_PARTERRES = [
    [(-3.0, 18.2), (-26.8, 18.1), (-5.9, 36.0), (-4.5, 35.0), (-2.8, 34.5)],
    [(-10.0, 40.9), (-42.1, 41.1), (-41.5, 18.0), (-32.4, 17.7), (-9.1, 37.6), (-9.9, 39.2)],
    [(3.4, 17.9), (4.3, 33.8), (6.0, 35.0), (25.1, 17.8)],
    [(41.7, 18.0), (29.8, 17.9), (7.9, 37.5), (8.9, 39.0), (9.5, 40.6), (42.0, 40.2)],
    [(-8.0, 46.8), (-8.8, 44.4), (-41.5, 45.0), (-39.8, 51.7), (-37.4, 57.9), (-34.3, 62.7), (-30.2, 66.6)],
    [(-2.9, 68.3), (-3.1, 51.8), (-4.5, 51.1), (-5.8, 49.9), (-27.0, 68.9)],
    [(28.9, 68.4), (1.3, 68.2), (1.7, 52.8), (4.3, 51.9), (6.6, 50.4)],
    [(42.2, 44.2), (9.9, 44.8), (9.8, 46.2), (9.1, 48.3), (31.6, 66.4), (36.0, 61.9), (39.6, 56.4), (41.6, 51.1)],
]
FOUNTAIN_F = (0.25, 43.3)
FRONT_EDGE = [(-31.0, 73.4), (-33.8, 69.4), (-40.3, 62.6), (-43.6, 57.9), (-45.5, 49.6), (-46.4, 42.4), (-45.6, 16.0),
              (-45.6, 5.6), (46.4, 5.6), (47.0, 10.9), (47.8, 35.1), (48.2, 44.9), (46.0, 55.1), (40.6, 64.3), (30.1, 73.2)]
WALK_HEDGES = [(-41.5, -29.6), (-29.0, -17.8), (-13.3, -3.2), (3.2, 13.3), (17.8, 29.0), (29.6, 41.5)]

# Rear garden (west): OSM hedges 891230428–39 and the fountain 891230440; planting from the orthophoto
REAR_PARTERRES = [
    ([(-16.5, -23.0), (-16.3, -6.2), (-39.7, -6.0), (-39.9, -22.9)], "shrubs"),
    ([(-7.0, -23.0), (-6.8, -6.1), (-14.7, -6.1), (-14.8, -23.0)], "lavender"),
    ([(7.1, -23.1), (7.5, -6.2), (15.3, -6.2), (15.2, -23.1)], "lavender"),
    ([(17.1, -23.0), (17.4, -5.8), (39.9, -6.5), (40.0, -23.1)], "shrubs"),
    ([(-16.5, -24.6), (-39.8, -24.7), (-39.8, -53.2), (-16.5, -53.4)], "grass"),
    ([(-14.8, -24.6), (-5.9, -24.7), (-5.3, -27.0), (-4.5, -28.4), (-3.5, -29.2), (-2.1, -29.5), (-2.1, -48.1),
      (-4.2, -48.7), (-5.8, -49.7), (-7.1, -51.5), (-7.8, -53.4), (-14.9, -53.4)], "lavender"),
    ([(15.1, -24.5), (6.2, -24.4), (5.7, -26.8), (4.9, -28.1), (3.8, -28.9), (2.5, -29.3), (2.6, -47.9), (4.5, -48.3),
      (6.3, -49.5), (7.8, -51.5), (8.1, -53.7), (14.9, -53.8)], "lavender"),
    ([(17.0, -24.7), (40.1, -25.1), (39.9, -54.3), (16.9, -54.0)], "flowers"),
    ([(-16.5, -58.6), (-39.4, -58.6), (-39.3, -86.9), (-16.5, -86.9)], "grass"),
    ([(-15.0, -87.0), (-14.9, -58.5), (-7.9, -58.5), (-7.0, -60.8), (-5.6, -62.8), (-3.8, -63.7), (-1.8, -64.2),
      (-2.0, -87.0)], "shrubs"),
    ([(15.0, -87.0), (15.0, -58.7), (8.1, -58.7), (7.7, -60.8), (6.0, -62.8), (4.1, -63.9), (2.3, -64.2), (2.1, -87.0)], "shrubs"),
    ([(17.0, -59.1), (39.9, -59.0), (40.0, -87.3), (17.2, -87.5)], "trees"),
]
FOUNTAIN_R = (0.0, -56.4)
BRODERIE = [  # OSM ways 996177394/95 (Buxus sempervirens, 0.6 m)
    [(-1.7, -116.4), (-1.4, -95.4), (-12.4, -95.0), (-11.5, -119.3), (-3.6, -119.2), (-3.0, -117.7)],
    [(12.2, -119.4), (12.2, -95.6), (1.6, -95.1), (1.5, -116.4), (3.3, -117.6), (4.3, -119.2)],
]


def front_colour(x, z):
    c = np.tile(np.array(SAND), (len(x), 1))
    for ring in FRONT_PARTERRES:
        m = inside(x, z, offset(ring, -0.3))
        c[m] = GRASS
    d = np.hypot(x - FOUNTAIN_F[0], z - FOUNTAIN_F[1])
    ring_m = (d > 3.2) & (d < 5.0)
    k = (np.floor(np.degrees(np.arctan2(z - FOUNTAIN_F[1], x - FOUNTAIN_F[0])) / 30) % 2) == 0
    c[ring_m & k] = FLOWER_Y
    c[ring_m & ~k] = FLOWER
    out = ~inside(x, z, FRONT_EDGE)
    c[out & (z > 5.0)] = GRASS
    return c


def broderie_colour(x, z):
    c = np.tile(np.array(SAND), (len(x), 1))
    for ring in BRODERIE:
        c[inside(x, z, offset(ring, -0.3))] = (0.66, 0.52, 0.40)       # red gravel under the box scrolls
    return c


def broderie(ring, seed):
    """The box embroidery of a broderie parterre: outer hedge, two long ovals, and scrolls around them."""
    out = hedge_line(ring, h=0.6, w=0.45, c=BOX)
    xs = [p[0] for p in ring]; zs = [p[1] for p in ring]
    cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
    w, d = (max(xs) - min(xs)) / 2 - 1.2, (max(zs) - min(zs)) / 2 - 1.2
    for sx in (-1, 1):                                    # two long ovals with a round eye
        ox = cx + sx * w * 0.45
        out += hedge_line(ngon(ox, cz, w * 0.42, 16, d * 0.85), h=0.4, w=0.3, c=BOX_D, piece=2.0)
        out += hedge_line(ngon(ox, cz, w * 0.18, 10, w * 0.18), h=0.4, w=0.3, c=BOX_D, piece=2.0)
        for sz in (-1, 1):                               # scrolls
            pts = [(ox + w * 0.25 * math.cos(a), cz + sz * d * (0.45 + 0.3 * math.sin(a))) for a in np.linspace(0.3, 2.8, 7)]
            out += hedge_line(pts, h=0.35, w=0.25, c=BOX, closed=False, piece=2.0)
    return out


# ── Trees (positions, heights and crowns from OpenStreetMap) ────────────────
def bush(x, z, y, r, c, seed):
    for k, (dx, dz, hh, q) in enumerate(((0, 0, 0.5, 0.9), (0.4, 0.2, 0.9, 0.6), (-0.35, -0.2, 1.05, 0.6), (0, 0.1, 1.5, 0.45))):
        A.clump(x + dx * r, y + hh * r, z + dz * r, r * q, c, seed + k, 7)


def giant_sequoia(x, z, y, h, crown, seed, girth=6.0):
    """Giant sequoia: a straight red trunk with a flared foot, short drooping boughs and a narrow spire."""
    prism("madera", girth / 5, girth / 10, y - 0.2, y + 2.6, (0.50, 0.29, 0.19), 9, x, z)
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


def abies_nordmanniana(x, z, y, h, crown, seed):
    A.fir(x, z, y, h, crown * 0.52, (0.18, 0.29, 0.18), seed, 17, 9, 0.06, 0.8, 0.3)


def abies_pinsapo(x, z, y, h, crown, seed):
    A.fir(x, z, y, h, crown * 0.52, (0.26, 0.36, 0.30), seed, 15, 9, 0.08, 0.8, 0.15)


def broad(x, z, y, h, crown, seed):
    A.leafy(x, z, y, h, crown * 0.55, np.array((0.27, 0.37, 0.18)) * np.random.default_rng(seed).uniform(0.85, 1.12), seed, 20)


TREES = [  # (x, z, kind, height, crown, girth)  — OSM nodes
    (7.1, 22.1, giant_sequoia, 39, 14, 8.55),            # Secuoya Gigante de la Casita del Príncipe I (7895989409)
    (-37.0, -61.4, giant_sequoia, 41.5, 20, 9.2),         # … II (7895989408)
    (20.3, 21.5, giant_sequoia, 34, 11, 6.0),             # sequoias without height (9201302787, 9201302786): ~34 m
    (-4.3, 65.3, giant_sequoia, 34, 12, 6.0),
    (-38.2, 38.2, abies_nordmanniana, 31, 10.5, 3.45),    # Abeto del Cáucaso I (7895989406)
    (-38.2, 25.8, abies_nordmanniana, 32, 9.5, 2.85),     # … II (7895989407)
    (32.4, 61.1, abies_pinsapo, 29, 13.5, 3.7),           # Pinsapo de la Casita del Príncipe (7895737867)
    # the big trees of the rear garden, from the orthophoto
    (-33.0, -38.0, cedar, 24, 23, 0), (9.0, -38.0, giant_sequoia, 32, 15, 6.0), (22.0, -30.0, broad, 17, 17, 0),
    (36.0, -17.5, broad, 15, 13, 0), (-39.5, -10.5, cedar, 19, 14, 0), (-14.0, 26.0, broad, 14, 15, 0),
]


def garden():
    parts = []
    # ── Ground ──
    # the rear garden and the house, on a platform at FLOOR with its retaining walls
    parts.append(extrude(rect(-44.6, 45.6, -90.0, ZR + 0.01), GFOUND, FLOOR, granite(0.95), top_c=SAND))
    # the walk in front of the house (and under the end wings), level 0
    parts.append(extrude(rect(-45.4, 46.4, ZR + 0.01, 16.5), GFOUND, 0.0, granite(0.95), top_c=PAVE))
    # the sloping front garden and the rising broderie terrace: height fields painted per vertex
    parts.append(heightfield(-46.5, 48.3, 16.5, 73.0, 1.2, front_colour))
    parts.append(heightfield(-16.0, 16.0, -122.0, -90.0, 1.6, broderie_colour))
    # skirts of the height fields down to GFOUND
    for x0, x1, z0, z1 in ((-46.5, 48.3, 16.5, 73.0), (-16.0, 16.0, -122.0, -90.0)):
        for zz in (z0, z1):
            xs = np.linspace(x0, x1, 40)
            V, F = [], []
            for i, x in enumerate(xs):
                V += [(x, GFOUND, zz), (x, level(x, zz + (0.01 if zz == z0 else -0.01)), zz)]
            for i in range(len(xs) - 1):
                a = 2 * i
                F += [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)] if zz == z1 else [(a, a + 1, a + 2), (a + 1, a + 3, a + 2)]
            parts.append(Mesh(V, F, granite(0.9)))
        for xx in (x0, x1):
            zs = np.linspace(z0, z1, 30)
            V, F = [], []
            for i, z in enumerate(zs):
                V += [(xx, GFOUND, z), (xx, level(xx, z), z)]
            for i in range(len(zs) - 1):
                a = 2 * i
                F += [(a, a + 1, a + 2), (a + 1, a + 3, a + 2)] if xx == x1 else [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)]
            parts.append(Mesh(V, F, granite(0.9)))

    # ── Front garden ──
    for i, ring in enumerate(FRONT_PARTERRES):
        parts += hedge_line(ring, h=0.8, w=0.5)
        xs = [p[0] for p in ring]; zs = [p[1] for p in ring]
        rr = np.random.default_rng(300 + i)
        for k in range(5):                                   # rose and flower beds inside (orthophoto)
            cx, cz = rr.uniform(min(xs), max(xs)), rr.uniform(min(zs), max(zs))
            if inside(cx, cz, offset(ring, -2.0)):
                parts.append(extrude(ngon(cx, cz, 1.1, 8), level(cx, cz) - 0.2, level(cx, cz) + 0.45,
                                     FLOWER if k % 2 else (0.80, 0.62, 0.62)))
    fx, fz = FOUNTAIN_F
    parts += fountain(fx, fz, -1.0, 3.0)
    parts += hedge_line(ngon(fx, fz, 5.1, 24), h=0.25, w=0.25, c=granite(0.95), piece=2.0)      # stone curb of the ring
    # the walk: low hedges along it, the steps on the axis and the side flights
    for xa, xb in WALK_HEDGES:
        parts.append(B(xa, xb, -0.3, 0.6, 13.4, 14.6, BOX))
    parts += stairs_z(-1.6, 1.6, 33.5, 36.0, -0.5, -1.0)
    # walls and hedges of the enclosure (OSM 231916286, 231916327), railing and gate at the east end
    parts += wall_line([(-46.4, 42.4), (-45.5, 49.6), (-43.6, 57.9), (-40.3, 62.6), (-33.8, 69.4), (-31.0, 73.4)], 1.3)
    parts += wall_line([(-45.8, 5.5), (-46.4, 42.4)], 1.3)
    parts += hedge_line([(47.0, 10.9), (47.8, 35.1), (48.2, 44.9), (46.0, 55.1), (40.6, 64.3), (30.1, 73.2)], h=2.2, w=1.2, closed=False)
    # the gate on the axis between the two lodges (separate buildings, not modelled): piers and iron gate
    for x in (-2.55, 1.75):
        y = level(x, 73.0)
        parts.append(B(x - 0.35, x + 0.35, GFOUND, y + 2.6, 72.4, 73.2, granite(1.03)))
        parts.append(sphere(0.3, granite(1.08), 10, 6).T(x, y + 2.9, 72.8))
    parts += railing([(-2.2, 72.8), (1.4, 72.8)], level(0, 72.8), h=2.2)
    # the gates at both ends of the walk, in the side walls (granite piers, iron gate)
    for x in (-45.8, 46.2):
        for z in (7.0, 12.5):
            parts.append(B(x - 0.45, x + 0.45, GFOUND, 2.6, z - 0.45, z + 0.45, granite(1.03)))
            parts.append(sphere(0.3, granite(1.08), 10, 6).T(x, 2.95, z))
        parts += railing([(x, 7.4), (x, 12.1)], 0.0, h=2.0)

    # ── Rear garden ──
    for i, (ring, fill) in enumerate(REAR_PARTERRES):
        parts += parterre(ring, FLOOR, fill, 400 + 17 * i)
    rx, rz = FOUNTAIN_R
    parts += fountain(rx, rz, FLOOR, 2.2, finial=False)
    parts.append(cyl(0.25, 0.15, 0.9, granite(1.05), 10).T(rx, FLOOR, rz))
    # steps at both ends of the walk, up to the rear garden beside the end wings
    for xa, xb in ((-44.9, -41.5), (42.3, 45.9)):
        parts += stairs_z(xa, xb, ZR - 1.4, ZR + 2.2, FLOOR, 0.0)
    # garden walls (OSM 231916286 south, 231916324 north), 1.4 m over the garden
    parts += wall_line([(-45.8, 5.5), (-44.6, -55.0), (-44.6, -122.0)], 1.4)
    parts += wall_line([(46.5, 5.5), (45.3, -89.4), (44.4, -92.5), (41.1, -93.8), (19.6, -93.9)], 1.4)
    # broderie terrace at the end of the axis: its two parterres and the cross paths
    for i, ring in enumerate(BRODERIE):
        parts += broderie(ring, 600 + i)
    # ── Trees ──
    for i, (x, z, kind, h, crown, girth) in enumerate(TREES):
        y = level(x, z)
        if kind is giant_sequoia:
            kind(x, z, y, h, crown, 700 + 37 * i, girth)
        else:
            kind(x, z, y, h, crown, 700 + 37 * i)
    return merge(parts)


MATS = [("jardin", BOX), ("jardin", BOX_D), ("jardin", GRASS), ("jardin", FLOWER), ("jardin", FLOWER_Y), ("jardin", (0.42, 0.44, 0.33)), ("jardin", (0.80, 0.62, 0.62)), ("suelo", SAND), ("losas", PAVE), ("water", WATER), ("hierro", IRON), ("arenisca", tuple(granite()))]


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
    A.save("Q3848635", vary=0.1)


if __name__ == "__main__":
    main()
