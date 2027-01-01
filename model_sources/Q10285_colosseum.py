"""
Colosseum — Colosseo, Amphitheatrum Flavium, Rome (Q10285) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: begun under Vespasian about 70–72 AD, inaugurated by Titus in 80 AD, finished under Domitian
(architects unknown). The two brick buttresses: Raffaele Stern (east end, 1806–1807, died 1820) and Giuseppe
Valadier (west end, 1823–1826, died 1839). Public domain.

The model shows the amphitheatre as it stands today, not as it was built.

Measurements (see meta.json for the sources):
- Plan: an ellipse of 188 × 156 m (Wikipedia en/it: 189 × 156 m; 187.75 × 155.6 m in the older surveys), the arena
  86 × 54 m, so the cavea is 51 m wide all round. The rings are drawn as offset curves of the outer ellipse
  (constant depth d from the outer face), which is how the building was laid out (rings of piers on the radial
  lines). Centre and axes from OpenStreetMap relation 1834818 (building:parts): an ellipse fitted to the low
  ring of the cavea (part 1834825, 12 m) gives 130.8 × 98.7 m, exactly the 188 × 156 ellipse offset by 28.6 m,
  long axis at 109.7°/289.7°. The OSM trace of the high outer wall lies 3–6 m inside that ellipse on the north
  (traced on the top of a 48 m wall that leans in the imagery), so the published size is used instead.
- Rings (depth d from the outer face, ±0.5 m, from the published plans): outer wall of travertine piers 0–2.4,
  outer ambulatory 2.4–7.7, second ring of travertine piers 7.7–10, then the inner ambulatories and the radial
  walls that carried the seats, a corridor (praecinctio) at d ≈ 28.6 m (the OSM ring), the podium at d = 51.
- 80 bays round the outer wall (bay 6.77 m on the 541.5 m perimeter), the four axial gates on the axes; arches
  4.2 m wide. The outer wall survives on the north side for the numbered arches XXIII–LIV plus the north axial
  gate (33 bays, model bays 4–36), with Valadier's buttress at the west end (bays 1–3, brick, the arcades
  repeated, stepping down) and Stern's at the east end (a sloping brick spur, the last arches walled up),
  together bays 1–39.9 as in the OSM part 1834827.
- Heights of the outer wall (published total 48–48.5 m, OSM height 48.5; the storeys measured from elevation
  drawings, ±5 %): Tuscan order to 10.6 m (arches 7.05 m high), Ionic 10.6–22.4, Corinthian 22.4–33.9 (arches
  6.45 m on a 1.6 m pedestal course), attic with Corinthian pilasters, small windows in every other bay and three
  corbels per bay for the velarium masts, 33.9–48.5. On the south side the outer wall is gone and the second
  ring stands as the outside of the building, to 26–34 m (OSM part 1834828: 36 m), with the stubs of the
  radial walls of the lost outer ambulatory in front. The north side inside: ambulatory vaults at each storey,
  the second ring to 39 m.
- Cavea: the seats are gone. Three ring walls with arches (d = 13.6, 28.2 and 41.2 m), a radial wall on every pier line
  and, where they still stand, the sloping vaults between them; which bays keep their vaults and the broken tops are
  read from aerial photographs and partly invented. The few marble seats put back in the 1930s are on the east side.
- Arena: the exposed hypogeum at its real depth (about 6 m), its walls from OSM part 3371742 (simplified to 0.25 m),
  their broken tops 0.7–2 m under the arena, and the wall of the ring corridor. The reconstructed wooden floor (2000)
  covers the east end and is cut where OSM part 19666835 cuts it (a line at x ≈ −21 m).
- Around it: the travertine paving ring, 10 m wide outside the outer wall (the Roman one was 17.5 m wide, with
  boundary stones; it survives only in part), and the paved floor where the outer ambulatory stood on the south.
Colours: travertine (warm cream, cleaned 2011–2016), brick and tufa for the ruins, buttresses and hypogeum.

Axes (docs/MODEL_SPEC.md): +Y up, the intact north side (the minor axis, north gate) faces +Z = heading 19.7°,
+X points along the long axis to the west-north-west (289.7°). Origin at the centre of the ellipse, y = 0 on the
paving and the arena level. Walls go down to −4 m.

    python model_sources/Q10285_colosseum.py   -> models/Q10285/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
from archkit import (add, at, band, bx, cap, column, deck, disc, flat, mesh, op, rect, recess, save, slab, triangulate, up, wall, Mesh, ring_area)  # noqa: E402,F401

R = np.random.default_rng(80)

# ── Colours ──────────────────────────────────────────────────────────────────
TRAV, TRAV_L, TRAV_D = (0.83, 0.77, 0.66), (0.89, 0.84, 0.74), (0.66, 0.59, 0.49)
SOOT, SHADE = (0.52, 0.47, 0.40), (0.42, 0.36, 0.30)
BRICK, BRICK_L, BRICK_D = (0.68, 0.53, 0.42), (0.74, 0.61, 0.49), (0.47, 0.36, 0.28)
TUFA, CONC, RUBBLE = (0.64, 0.55, 0.43), (0.66, 0.61, 0.53), (0.55, 0.45, 0.35)
SETTS, FLAG, EARTH, DECKC = (0.50, 0.48, 0.46), (0.74, 0.70, 0.62), (0.44, 0.37, 0.30), (0.80, 0.75, 0.66)

# ── Plan: everything round the ellipse is drawn straight (u along the outer face, y, w = −depth) and bent at the end ─
AX, BZ, NB = 94.0, 78.0, 80
_T = np.linspace(0, 2 * math.pi, 40001)
_sp = np.hypot(AX * np.sin(_T), BZ * np.cos(_T))
_S = np.concatenate([[0], np.cumsum((_sp[1:] + _sp[:-1]) / 2 * np.diff(_T))])
PER = float(_S[-1])
BAY = PER / NB
H = BAY / 2
FOUND = -4.0


def bend(v):
    """(u, y, w) with u = −distance along the outer face, w = −depth → model x, y, z."""
    v = np.asarray(v, float)
    t = np.interp(np.mod(-v[:, 0], PER), _S, _T)
    nx, nz = BZ * np.cos(t), AX * np.sin(t)
    ln = np.hypot(nx, nz)
    return np.stack([AX * np.cos(t) + v[:, 2] * nx / ln, v[:, 1], BZ * np.sin(t) + v[:, 2] * nz / ln], 1)


def bay(k, d=0.0):
    return at(0, x=-k * BAY, z=-d)


def ring_xz(d, n=160):
    p = bend(np.stack([-H - np.linspace(0, PER, n, endpoint=False), np.zeros(n), np.full(n, -d)], 1))
    return [(float(a), float(b)) for a, b in p[:, [0, 2]]]


def run(mat, prof, c, u0=-H, u1=H):
    """A moulding along one bay: profile [(y, w)] from bottom to top; c: a colour or one per strip."""
    for i, ((ya, wa), (yb, wb)) in enumerate(zip(prof, prof[1:])):
        cc = c[i] if isinstance(c, list) else c
        add(mat, [(u0, ya, wa), (u1, ya, wa), (u1, yb, wb), (u0, yb, wb)], cc, (0, -(wb - wa), (yb - ya) + 1e-4))


def ends(mat, prof, c, w_in, u0=-H, u1=H):
    """The two ends of a moulding where the wall stops."""
    P = prof + [(prof[-1][0], w_in), (prof[0][0], w_in)]
    for u, n in ((u0, -1), (u1, 1)):
        with at(90 * n, x=u):
            flat(mat, [(-n * w, y) for y, w in P], c)


def holes(mat, y0, y1, n, w=0.0, u0=-H, u1=H, avoid=()):
    """The pock marks left by the robbed iron clamps."""
    for _ in range(n):
        u, y, s = R.uniform(u0 + 0.3, u1 - 0.3), R.uniform(y0, y1), R.uniform(0.09, 0.17)
        if any(abs(u - a[0]) < a[1] / 2 + 0.6 and a[2] - 0.3 < y < a[3] + 0.6 for a in avoid):
            continue
        rect(mat, u - s, u + s, y - s, y + s, SHADE, w + 0.03)


def thick(mat, y0, y1, d, c, c_back, al=(), top=None, u0=-H, u1=H, jamb=None, cap_c=None, n=3, bmat=None):
    """A wall d thick with both faces, the jambs of its openings and its top; top = (left, middle, right) heights."""
    f = None if top is None else (lambda u: float(np.interp(u, (u0, (u0 + u1) / 2, u1), top)))
    wall(mat, u0, u1, y0, y1, c, 0.0, al, n, f)
    with at(180, z=-d):
        wall(bmat or mat, -u1, -u0, y0, y1, c_back, 0.0, [(-a[0],) + tuple(a[1:]) for a in al], n, None if f is None else (lambda u: f(-u)))
    for o in al:
        recess(mat, o, d, jamb or c_back, None, pane=False, n=n)
    T = (y1, y1, y1) if top is None else top
    us = (u0, (u0 + u1) / 2, u1)
    for a, b, ya, yb in zip(us, us[1:], T, T[1:]):
        add(mat, [(a, ya, 0), (b, yb, 0), (b, yb, -d), (a, ya, -d)], cap_c or c, (0, 1, 0))


# ── The outer wall ───────────────────────────────────────────────────────────
#          y0    y1    sill  spring entabl.
STOREYS = [(0.0, 10.6, 0.0, 4.95, 8.9), (10.6, 22.4, 12.2, 16.55, 20.8), (22.4, 33.9, 24.0, 28.35, 32.3)]
RA, D_OUT = 2.1, 2.4
ORDER, COL_R = ("tuscan", "ionic", "corinthian"), (0.50, 0.46, 0.44)


def storey(i, mat, c, orders, fill, last_l, last_r):
    y0, y1, yb, ys, ye = STOREYS[i]
    o = op(0, 2 * RA, yb, ys + RA, RA)
    thick(mat, y0, y1, D_OUT, c, BRICK_L if i else TUFA, [o], jamb=TRAV_D if mat == "stone" else BRICK_D, n=4)
    if fill:
        flat("ladrillo", A.shape(o, 0, 4), BRICK_L, -0.45)
    band("stone", o, 0.42, TRAV_L if orders else TRAV, 0.10, n=4)
    for q in (-1, 1):                                          # imposts of the arch
        bx("stone", *sorted((q * RA, q * (H - 0.5))), ys - 0.35, ys, 0, 0.16, TRAV_L, "ZYy")
    h = y1 - ye                                                 # architrave, frieze with its soot, cornice
    prof = [(ye, 0.0), (ye, 0.24), (ye + 0.30 * h, 0.30), (ye + 0.30 * h, 0.16), (ye + 0.62 * h, 0.16), (ye + 0.70 * h, 0.62), (y1 - 0.12, 0.86), (y1, 0.80), (y1, 0.0)]
    cs = [SOOT, TRAV_L, TRAV_L, TRAV, SOOT, TRAV_L, TRAV_L, TRAV_D]
    if not orders:
        cs = [SOOT, TRAV, TRAV, BRICK_L, SOOT, TRAV, TRAV, TRAV_D]
    run("stone", prof, cs)
    if i:                                                       # pedestal course under the upper arches
        p2 = [(y0, 0.30), (yb - 0.2, 0.30), (yb - 0.2, 0.42), (yb, 0.40), (yb, 0.0)]
        run("stone", p2, TRAV if orders else BRICK_L)
    for w in (([H] if last_r else []) + [-H]):                    # half-columns on the pier lines
        rr = COL_R[i]
        base = 0.15 if i == 0 else yb
        if orders:
            if i:
                bx("stone", w - 0.72, w + 0.72, y0, yb, 0.3, 0.75, TRAV_L, "xXZY")
            column("stone", w, 0.12, base, ye, rr, TRAV, ORDER[i], 8, cc=TRAV_L)
            bx("stone", w - 0.62, w + 0.62, ye, ye + 0.62 * h, 0.16, 0.62, TRAV_L, "xXZy")
        else:
            bx("ladrillo", w - 0.5, w + 0.5, y0 + (0.15 if i == 0 else 0.0), ye, 0, 0.28, BRICK, "xXZY")
            bx("stone", w - 0.6, w + 0.6, ye - 0.5, ye, 0, 0.42, TRAV_L, "xXZYy")
    if orders:
        holes("stone", y0 + 1.0, ye - 0.5, 9, avoid=[(0, 2 * RA + 1.0, yb, ys + RA)])
    if last_l:
        ends("stone", prof, TRAV, 0.0, -H, -H + 1e-3)


def attic(k, mat, c, orders, last_r):
    y0, yt = 33.9, float(R.choice([48.5, 48.5, 48.5, 47.7, 47.5]))
    lo = op(0, 1.15, 36.6, 38.5, 0) if k % 2 else op(0, 1.3, 40.6, 43.0, 0)
    thick(mat, y0, yt, 1.9, c, BRICK_L, [lo], jamb=TRAV_D, cap_c=TRAV_D, bmat="ladrillo")
    run("stone", [(y0, 0.35), (y0 + 1.7, 0.35), (y0 + 1.7, 0.5), (y0 + 2.0, 0.45), (y0 + 2.0, 0)], [TRAV, SOOT, TRAV_L, TRAV_L])
    if yt > 48:
        run("stone", [(46.6, 0.0), (46.75, 0.3), (47.3, 0.34), (47.6, 0.85), (48.2, 1.0), (48.5, 0.95), (48.5, -0.4)], [SOOT, TRAV_L, SOOT, TRAV_L, TRAV_L, TRAV_D])
        for q in range(8):
            u = -H + (q + 0.5) * BAY / 8
            bx("stone", u - 0.17, u + 0.17, 47.3, 47.72, 0.3, 0.72, TRAV, "xXZ")
    else:
        run("stone", [(46.6, 0.0), (46.75, 0.3), (yt, 0.34), (yt, 0.0)], [SOOT, TRAV_L, TRAV_D])
    for w in (([H] if last_r else []) + [-H]):
        bx("stone", w - 0.55, w + 0.55, y0 + 2.0, 45.2, 0, 0.26, TRAV_L if orders else TRAV, "xXZ")
        bx("stone", w - 0.7, w + 0.7, 45.2, 46.6, 0, 0.42, TRAV_L, "xXZYy")
        bx("stone", w - 0.7, w + 0.7, y0, y0 + 2.0, 0.35, 0.6, TRAV_L, "xXZY")
    for u in (-1.75, 0.0, 1.75):                                # corbels of the masts of the velarium
        bx("stone", u - 0.28, u + 0.28, 43.4, 44.1, 0, 0.6, TRAV_L, "xXZY")
        add("stone", [(u - 0.28, 43.4, 0.6), (u + 0.28, 43.4, 0.6), (u + 0.28, 42.8, 0), (u - 0.28, 42.8, 0)], SOOT, (0, -1, 0.5))
    holes("stone", 36.2, 45.0, 14, avoid=[lo[:4]])


KW, KE = 4, 36
for k in range(KW, KE + 1):                                     # travertine: bays 4 … 36
    with bay(k):
        for i in range(3):
            storey(i, "stone", TRAV, True, k >= KE - 1, k == KE, k == KW)
        attic(k, "stone", TRAV, True, k == KW)
        bx("stone", -H, H, FOUND, 0.15, -D_OUT, 0.35, TRAV_D, "ZzY")
for k, nst in ((3, 4), (2, 3), (1, 2)):                          # Valadier's buttress, brick, stepping down to the west
    with bay(k):
        for i in range(min(nst, 3)):
            storey(i, "ladrillo", BRICK, False, True if i == 0 else False, False, True)
        if nst == 4:
            attic(k, "ladrillo", BRICK, False, True)
        bx("stone", -H, H, FOUND, 0.15, -D_OUT, 0.35, TRAV_D, "ZzY")
        y1 = (STOREYS[nst - 1][1] if nst < 4 else 48.5); y0 = STOREYS[nst - 2][1] if nst > 2 else 0.0
        bx("ladrillo", H - 0.05, H + 0.6, y0, y1 - 0.5, -10, 0.3, BRICK, "xXzZ")
        up("stone", [(H - 0.05, y1 - 0.5, 0.45), (H + 0.7, y1 - 0.5, 0.45), (H + 0.7, y1 - 0.5, -10), (H - 0.05, y1 - 0.5, -10)], TRAV)
with bay(KE):                                                   # Stern's buttress, a sloping spur
    X = [0, 1.2, 4.6, 8.0, 11.4, 14.4]; Y = [48.5, 47.6, 36.3, 25.0, 13.7, 3.6]
    for a, b, ya, yb in zip(X, X[1:], Y, Y[1:]):
        u0, u1 = -H - b, -H - a
        flat("ladrillo", [(u0, FOUND), (u1, FOUND), (u1, ya), (u0, yb)], BRICK_L, 0.55)
        with at(180, z=-9.8):
            flat("ladrillo", [(-u1, FOUND), (-u0, FOUND), (-u0, yb), (-u1, ya)], BRICK, 0.0)
        for i in range(5):
            za, zb = 0.55 - i * 2.07, 0.55 - (i + 1) * 2.07
            add("ladrillo", [(u1, ya, za), (u0, yb, za), (u0, yb, zb), (u1, ya, zb)], BRICK_L, (0, 1, 0))
        add("stone", [(u1, ya + 0.12, 0.7), (u0, yb + 0.12, 0.7), (u0, yb + 0.12, 0.1), (u1, ya + 0.12, 0.1)], TRAV, (0, 1, 0))
        flat("stone", [(u0, yb - 0.5), (u1, ya - 0.5), (u1, ya + 0.12), (u0, yb + 0.12)], TRAV, 0.7)
    with at(-90, x=-H - 14.4):
        rect("ladrillo", -9.8, 0.55, FOUND, 3.6, BRICK)
    rect("marmol", -H - 6.4, -H - 4.2, 7.0, 8.6, (0.9, 0.88, 0.82), 0.62)   # the tablet of Pius VII


# ── Second ring: the outside of the building on the south ───────────────────────────────────────────────────
north = lambda k: 1 <= k <= 38                                 # noqa: E731
D2, D2T = 7.7, 2.3
edge = [32.4 + 0.9 * math.cos(k * 0.7) + R.uniform(-0.6, 0.6) - (2.6 if k in (47, 48, 66, 71) else 0) for k in range(NB)]
for k in range(NB):
    nst = {1: 2, 2: 3, 38: 3, 37: 4}.get(k, 4)
    with bay(k, D2):
        c = TRAV_D if north(k) else TRAV
        for i in (0, 1):
            y0, y1, yb, ys, ye = STOREYS[i]
            o = op(0, 3.9, yb if i == 0 else 11.4, ys + 1.95, 1.95)
            thick("stone", y0, y1, D2T, c, TUFA, [o], jamb=TRAV_D, bmat="mamposteria")
            if not north(k):
                band("stone", o, 0.5, TRAV_L, 0.07, n=3)
                run("stone", [(ys - 0.4, 0.0), (ys - 0.4, 0.12), (ys, 0.16), (ys, 0.0)], TRAV_L, -H, -1.95)
                run("stone", [(ys - 0.4, 0.0), (ys - 0.4, 0.12), (ys, 0.16), (ys, 0.0)], TRAV_L, 1.95, H)
                run("stone", [(y1 - 0.8, 0.0), (y1 - 0.7, 0.25), (y1 - 0.2, 0.35), (y1, 0.3), (y1, 0.0)], [SOOT, TRAV_L, TRAV_L, TRAV])
                bx("stone", -H - 0.75, -H + 0.75, y0 + 0.15, ye - 1.2 + R.uniform(-1.5, 0.6), 0, 0.5, TRAV_D, "xXZY")   # scar of the lost vaults
                holes("stone", y0 + 1, ye, 5, avoid=[(0, 4.8, yb, ys + 2)])
        if north(k):
            if nst >= 3:
                o = op(0, 3.4, 24.0, 29.0, 1.7)
                thick("ladrillo", 22.4, 33.9, D2T, BRICK, BRICK_L, [o], jamb=BRICK_D, cap_c=CONC)
            if nst == 4:
                o = op(0, 1.5, 35.2, 37.0, 0)
                t = 38.4 + R.uniform(-0.3, 0.3)
                thick("ladrillo", 33.9, t, D2T, BRICK, BRICK_L, [o], jamb=BRICK_D, cap_c=CONC)
        else:
            t = edge[k]
            al = [op(0, 1.5, 24.2, 26.6, 0)] + ([op(0, 1.1, 28.0, 29.2, 0)] if k % 3 else [])
            thick("ladrillo", 22.4, t, D2T, BRICK_L if k % 7 else TUFA, BRICK, al, top=((t + edge[(k + 1) % NB]) / 2, t, (t + edge[k - 1]) / 2), jamb=BRICK_D, cap_c=CONC)
        bx("stone", -H, H, FOUND, 0.15, -D2T, 0.4, TRAV_D, "Zz")

# ── Inside: corridors, ring walls and the radial walls that carried the seats ────────────────────────────────
AXIS = {0, 20, 40, 60}                                         # the four axial passages
for k in range(NB):
    N = north(k)
    hA = 33.6 if N else 23.6 + R.uniform(-1.4, 0.8)
    lA, lB = (24.8, 16.2) if N else (21.8, 15.0)                # top of the upper radial walls, outside and inside
    cov = (3 <= k <= 32 and k % 9 != 0) or k in (50, 51, 58, 63, 72, 73)          # vaults still in place
    with bay(k):
        if N:                                                  # vaults over the outer corridors, terraces on them
            for y in (10.2, 22.0, 33.5):
                if (k in (1, 38) and y > 11) or (k in (2, 37) and y > 23):
                    continue
                up("mamposteria", [(-H, y + 0.4, -2.4), (H, y + 0.4, -2.4), (H, y + 0.4, -D2), (-H, y + 0.4, -D2)], CONC)
                add("mamposteria", [(-H, y - 0.2, -2.4), (H, y - 0.2, -2.4), (H, y - 0.2, -D2), (-H, y - 0.2, -D2)], TUFA, (0, -1, 0))
        for y in ((10.6, 22.4, 33.4) if N else (10.6,) + ((22.4,) if k % 5 == 0 else ())):    # inner corridor
            up("mamposteria", [(-H, y, -10), (H, y, -10), (H, y, -13.6), (-H, y, -13.6)], CONC if y > 11 else FLAG)
            add("mamposteria", [(-H, y - 0.5, -10), (H, y - 0.5, -10), (H, y - 0.5, -13.6), (-H, y - 0.5, -13.6)], TUFA, (0, -1, 0))
    with bay(k, 13.6):                                          # ring wall A
        thick("mamposteria", 0, 10.6, 1.2, TUFA, RUBBLE, [op(0, 3.4, 0.15, 7.6, 1.7)], jamb=BRICK_D, n=2)
        o = op(0, 3.3, 11.2, 18.6, 1.65)
        thick("ladrillo", 10.6, 22.4, 1.2, BRICK, BRICK_L, [o], top=None if N else tuple(min(hA + R.uniform(-1.2, 0.4), 24) for _ in range(3)), jamb=BRICK_D, cap_c=CONC)
        if N:
            thick("ladrillo", 22.4, hA, 1.2, BRICK, BRICK_L, [op(0, 3.0, 25.6, 30.8, 1.5)], jamb=BRICK_D, cap_c=CONC)
    with at(90, x=-(k + 0.5) * BAY):                             # upper radial wall, its broken top
        ds = np.linspace(14.8, 28.2, 6)
        dy = -0.75 if cov else -R.uniform(0.2, 3.2)
        top = [lA + (lB - lA) * (d - 14.8) / 13.4 + dy + (R.uniform(-1.3, 0.6) if not cov else 0.35) for d in ds]
        slab("mamposteria", [(14.8, 0), (28.2, 0)] + list(zip(ds[::-1], top[::-1])), -0.75, 0.75, RUBBLE if k % 4 else BRICK, skip=(0,))
        a, b = 30.0, 41.2                                        # lower one
        t0, t1 = 11.6 + R.uniform(-1.6, 0.2), 7.0 + R.uniform(-1.0, 0.2)
        slab("mamposteria", [(a, 0), (b, 0), (b, t1), ((a + b) / 2, (t0 + t1) / 2 + R.uniform(-1.2, 0.3)), (a, t0)], -0.9, 0.9, RUBBLE, skip=(0,))
    with bay(k):
        us = (-H, 0.0, H)
        def slope(d0, d1, y0, y1, c, n, amp, mat="mamposteria"):
            """The bed of the seats between two radial walls."""
            ds = np.linspace(d0, d1, n + 1)
            Y = [[y0 + (y1 - y0) * i / n + (R.uniform(-amp, amp) if amp else 0) for _ in us] for i in range(n + 1)]
            for i in range(n):
                for j in range(2):
                    q = np.array(c) * R.uniform(0.93, 1.07)
                    add(mat, [(us[j], Y[i][j], -ds[i]), (us[j + 1], Y[i][j + 1], -ds[i]), (us[j + 1], Y[i + 1][j + 1], -ds[i + 1])], q, (0, 1, 0))
                    add(mat, [(us[j], Y[i][j], -ds[i]), (us[j + 1], Y[i + 1][j + 1], -ds[i + 1]), (us[j], Y[i + 1][j], -ds[i + 1])], q, (0, 1, 0))
        if cov:
            slope(14.8, 28.2, lA, lB, CONC, 4, 0.18)
            if k % 3 == 1:                                      # a vomitorium cut in the slope
                bx("ladrillo", -1.3, 1.3, lB + 2.4, lB + 4.7, -24.2, -22.6, BRICK, "xXzY")
                rect("ladrillo", -0.9, 0.9, lB + 2.4, lB + 4.2, SHADE, -22.55)
                with at(180, z=-24.25):
                    rect("ladrillo", -0.9, 0.9, lB + 2.0, lB + 4.2, SHADE)
        elif k not in AXIS:
            slope(14.8, 28.2, 9.8, 4.5, RUBBLE, 4, 1.2)
    with bay(k, 28.2):                                          # ring wall B: the arches that look on the arena
        w = 4.4 if k in AXIS else 3.6
        t = lB + (0.6 if cov else R.uniform(-1.6, 0.2))
        thick("ladrillo", 0, t, 1.8, BRICK, BRICK_L if k % 5 else CONC, [op(0, w, 0.15 if k in AXIS else 5.6, 11.4, w / 2)], top=(t, t + R.uniform(-0.5, 0.3), t), jamb=BRICK_D, cap_c=CONC)
    with bay(k):
        if k in AXIS:
            pass
        elif 36 <= k <= 39:                                     # the marble seats put back in the 1930s
            for i in range(9):
                d = 30 + i * 1.24; y = 11.2 - i * 0.5
                bx("marmol", -H, H, y - 0.9, y, -d - 1.24, -d, (0.86, 0.84, 0.79), "zY")
        elif k % 8 in (2, 5):
            slope(30.0, 41.2, 5.6, 4.0, RUBBLE, 2, 0.9)
        else:
            slope(30.0, 41.2, 11.0, 6.9, CONC if k % 3 else RUBBLE, 3, 0.3)
    with bay(k, 41.2):                                          # ring wall C and the terrace of the podium
        t = 7.1 + R.uniform(-0.9, 0.3)
        thick("ladrillo", 0, t, 1.6, BRICK, BRICK, [op(0, 4.4 if k in AXIS else 3.2, 0.15 if k in AXIS else 3.4, 5.6, 1.4 if k not in AXIS else 0.9)], top=(t, t + R.uniform(-0.8, 0.2), t), jamb=BRICK_D, cap_c=CONC, n=2)
    with bay(k):
        y = 0.15 if k in AXIS else 3.6
        up("mamposteria", [(-H, y, -42.8), (H, y, -42.8), (H, y, -49.8), (-H, y, -49.8)], FLAG if k % 4 else TUFA)
        if k in AXIS:                                           # the walls of the passage
            for q in (-1, 1):
                add("mamposteria", [(q * H, 0, -42.8), (q * H, 0, -50.6), (q * H, 4.6, -50.6), (q * H, 4.6, -42.8)], TUFA, (-q, 0, 0))
        if k not in AXIS:                                       # podium wall with its parapet; drums of columns on the terrace
            rect("ladrillo", -H, H, 3.6, 4.7, BRICK, -49.8)
            with at(180, z=-51.0):
                rect("ladrillo", -H, H, -6.0, 4.7, BRICK if k % 2 else BRICK_L)
                rect("mamposteria", -1.6, 1.6, 0.4, 2.4, SHADE, 0.03)
            up("stone", [(-H, 4.7, -49.8), (H, 4.7, -49.8), (H, 4.7, -51.0), (-H, 4.7, -51.0)], TRAV)
            if k % 5 == 1:
                mesh("marmol", A.cyl(0.45, 0.42, R.uniform(0.8, 3.0), (0.84, 0.81, 0.76), 8).T(R.uniform(-2, 2), 3.6, -46))
        else:
            with at(180, z=-51.0):
                rect("ladrillo", -H, H, -6.0, 0.15, BRICK_D)
            up("stone", [(-H, 0.15, -49.8), (H, 0.15, -49.8), (H, 0.15, -51.0), (-H, 0.15, -51.0)], FLAG)

# ── Ground: the flagged ring, the setts and, on the south, the plan of the lost outer ring ─────────────────────────────
for k in range(NB):
    with bay(k):
        for a, b, c in ((10.0, 9.4, FLAG), (9.4, 5.2, SETTS), (5.2, 0.0, FLAG if k % 2 else np.array(FLAG) * 0.94)):
            up("suelo", [(-H, 0.15, a), (H, 0.15, a), (H, 0.15, b), (-H, 0.15, b)], c)
        rect("suelo", -H, H, FOUND, 0.15, FLAG, 10.0)
        up("suelo", [(-H, 0.15, 0), (H, 0.15, 0), (H, 0.15, -D2), (-H, 0.15, -D2)], FLAG)
        for a, b in ((-10.0, -28.2), (-30.0, -42.8)):
            up("suelo", [(-H, 0.15, a), (H, 0.15, a), (H, 0.15, b), (-H, 0.15, b)], TUFA)
        if not north(k):
            if k not in (39, 40, 41):
                bx("stone", -H - 1.1, -H + 1.1, 0.15, 0.35 + (0.5 if k % 6 == 0 else 0), -2.3, -0.1, TRAV_L, "xXzZY")   # where the outer piers stood
            if k % 4 == 1:                                       # what is left of a radial vault wall
                ln, h = R.uniform(1.4, 3.6), R.uniform(4, 9)
                with at(90, x=-H):
                    slab("mamposteria", [(D2 - ln, 0.15), (D2, 0.15), (D2, h), (D2 - ln * 0.5, h * 0.75), (D2 - ln, h * 0.35)], -0.7, 0.7, TUFA, skip=(0,))
        if 28 <= k <= 32:                                       # the boundary stones on the east side
            bx("stone", -0.35, 0.35, 0.15, 1.9, 6.4, 7.0, TRAV, "xXzZY")


def visitor(x, z, y, c):
    a = R.uniform(0, 180)
    with at(a, x, z, y):
        bx("tela", -0.2, 0.2, 0, 0.82, -0.12, 0.12, (0.24, 0.27, 0.34), "xXzZ")
        bx("tela", -0.24, 0.24, 0.82, 1.45, -0.14, 0.14, c, "xXzZY")
        bx("tela", -0.1, 0.1, 1.45, 1.72, -0.1, 0.1, (0.72, 0.54, 0.42), "xXzZY")


CLO = [(0.86, 0.86, 0.84), (0.75, 0.25, 0.2), (0.25, 0.4, 0.62), (0.88, 0.74, 0.35), (0.2, 0.22, 0.26), (0.45, 0.58, 0.45)]
for i in range(120):
    k = R.uniform(0, NB)
    visitor(-k * BAY, R.uniform(1.6, 8.8), 0.15, CLO[i % 6])
for i in range(44):
    k = int(R.integers(0, NB))
    if k not in AXIS:
        visitor(-k * BAY + R.uniform(-2.6, 2.6), -R.uniform(47.5, 49.4), 3.6, CLO[i % 6])

# ── Bend all that ────────────────────────────────────────────────────────────
for V, _, _ in A.D.values():
    V[:] = [bend(v) for v in V]

# ── Arena: the cells and lifts under the floor, 6 m deep, and the floor put back over the east end ───────────────────────
HYPO = json.loads(
    '{"outer":[[[-6.8,17.9],[-1.8,18.0],[2.8,17.5],[8.8,16.8],[13.8,15.7],[21.1,12.7],[24.7,10.2],[24.1,9.7],[19.3,12.6],'
    '[15.7,14.1],[11.5,15.2],[2.2,16.6],[-6.9,17.2]],[[-7.1,18.8],[0.9,19.1],[9.7,18.4],[13.7,17.7],[20.8,15.1],[23.5,13.7],'
    '[27.6,10.3],[28.3,10.7],[23.9,14.2],[20.9,15.8],[14.2,18.4],[3.5,20.1],[-1.4,20.3],[-6.5,20.2],[-7.3,19.9]],[[27.4,8.2],'
    '[28.7,7.0],[29.7,5.1],[28.8,4.9],[28.1,6.3],[26.8,6.2],[26.7,7.9],[27.0,8.5]],[[33.3,-1.1],[32.0,-4.4],[28.4,-8.0],'
    '[24.8,-10.7],[18.6,-14.3],[10.1,-16.9],[6.5,-17.6],[-0.5,-18.0],[-6.0,-17.7],[-13.0,-16.7],[-20.7,-14.4],[-20.8,-13.6],'
    '[-10.7,-16.4],[-2.0,-17.2],[4.5,-17.1],[11.6,-15.8],[17.6,-13.9],[22.5,-11.2],[29.9,-5.1],[31.9,-2.4],[32.4,-0.4],'
    '[36.1,-0.5],[36.0,-1.2]],[[2.4,-4.4],[2.4,-2.2],[0.9,-2.2],[0.9,-4.6],[-1.1,-4.8],[-7.5,-4.7],[-7.7,-4.2],[-8.7,-4.2],'
    '[-8.7,-4.9],[-9.6,-4.9],[-9.7,-2.6],[-11.2,-2.6],[-11.1,-4.9],[-11.7,-5.0],[-11.8,-2.6],[-13.3,-2.7],[-13.2,-5.0],'
    '[-13.9,-5.0],[-14.0,-2.7],[-15.5,-2.8],[-15.4,-5.1],[-16.1,-5.1],[-16.1,-2.8],[-17.7,-2.8],[-17.6,-5.1],[-19.4,-5.2],'
    '[-19.4,-5.8],[-17.9,-5.9],[28.5,-4.7],[30.1,-0.9],[25.9,-0.6],[25.8,-1.5],[28.6,-1.7],[27.6,-4.0],[21.9,-4.0],'
    '[21.8,-1.6],[20.4,-1.6],[20.4,-4.1],[19.7,-4.1],[19.7,-1.6],[18.2,-1.7],[18.2,-4.1],[17.6,-4.1],[17.5,-1.7],[16.0,-1.8],'
    '[16.1,-4.2],[15.4,-4.2],[15.3,-1.8],[13.8,-1.8],[13.9,-4.2],[13.2,-4.2],[13.1,-1.9],[11.6,-1.9],[11.7,-4.2],[10.9,-4.2],'
    '[10.9,-1.9],[9.4,-2.0],[9.5,-4.3],[8.8,-4.3],[8.7,-2.0],[7.2,-2.0],[7.3,-4.3],[6.6,-4.3],[6.5,-2.0],[5.0,-2.1],[5.1,-4.3]],'
    '[[16.0,-10.3],[15.9,-8.9],[19.8,-8.9],[20.2,-9.6],[23.2,-9.1],[23.7,-8.7],[22.5,-8.0],[-15.3,-8.9],[-16.6,-8.6],'
    '[-18.3,-8.7],[-18.4,-9.3],[-16.6,-9.2],[-16.5,-9.7],[-15.4,-9.8],[-15.3,-10.3],[-14.8,-9.8],[-13.8,-9.8],[-13.8,-11.2],'
    '[-15.0,-11.3],[-14.9,-10.6],[-15.5,-10.8],[-16.5,-10.7],[-16.7,-11.2],[-20.9,-11.2],[-20.9,-11.8],[-19.4,-12.6],'
    '[-13.1,-14.7],[-5.6,-15.6],[2.1,-15.6],[7.5,-14.9],[12.1,-13.6],[14.8,-12.6],[15.0,-12.3],[14.4,-11.2],[16.2,-11.6],'
    '[16.6,-11.2],[19.5,-11.0],[21.8,-9.9],[22.4,-10.1],[22.5,-9.6],[22.0,-9.3],[20.1,-9.8],[19.4,-10.4]],[[-8.4,-19.1],'
    '[-8.5,-19.9],[-4.0,-20.5],[0.4,-20.6],[5.8,-20.2],[9.9,-19.3],[10.4,-19.8],[11.4,-19.4],[11.2,-18.7],[10.4,-18.8],'
    '[9.9,-18.2],[4.6,-19.4],[-0.1,-19.8]],[[-11.0,-18.8],[-11.1,-19.5],[-9.9,-19.7],[-9.8,-19.0]],[[-13.6,-18.4],'
    '[-13.7,-19.1],[-12.4,-19.3],[-12.3,-18.6]],[[-16.0,-17.9],[-16.1,-18.7],[-14.9,-18.9],[-14.8,-18.1]],[[-18.5,-17.4],'
    '[-18.7,-18.2],[-17.5,-18.5],[-17.3,-17.7]],[[15.8,5.6],[15.9,3.4],[17.3,3.5],[17.3,5.7],[17.9,5.7],[18.0,3.5],[19.5,3.5],'
    '[19.4,5.7],[20.2,5.8],[20.3,3.5],[21.7,3.6],[21.7,5.8],[22.3,5.8],[22.1,6.9],[2.2,5.5],[-15.3,5.5],[-18.3,5.9],[-18.4,5.2],'
    '[-17.3,4.8],[-17.3,2.5],[-16.5,2.5],[-16.6,4.7],[-16.0,4.7],[-16.0,2.5],[-14.5,2.6],[-14.5,4.8],[-13.9,4.8],[-13.8,2.6],'
    '[-12.3,2.6],[-12.4,4.8],[-11.7,4.8],[-11.6,2.7],[-10.2,2.7],[-10.2,4.9],[-9.6,4.9],[-9.5,2.7],[-8.0,2.8],[-8.1,4.9],'
    '[-7.4,4.9],[-7.3,2.8],[-5.8,2.8],[-5.9,5.0],[-5.3,5.0],[-5.2,2.8],[-3.7,2.9],[-3.7,5.0],[-3.0,5.0],[2.5,4.9],[3.1,4.2],'
    '[4.2,4.1],[4.1,5.1],[4.8,5.2],[4.8,3.1],[6.3,3.2],[6.2,5.2],[7.0,5.2],[7.0,3.2],[8.5,3.2],[8.5,5.3],[9.2,5.3],[9.3,3.2],'
    '[10.8,3.3],[10.7,5.4],[11.4,5.4],[11.5,3.3],[13.0,3.3],[12.9,5.5],[13.6,5.5],[13.7,3.4],[15.2,3.4],[15.1,5.6]],'
    '[[15.4,10.7],[15.3,12.0],[18.6,11.7],[17.2,12.2],[9.9,13.1],[3.3,13.3],[-18.0,12.4],[-18.1,11.9],[-12.0,11.6],[1.2,12.2],'
    '[1.2,10.7],[-18.5,10.2],[-18.2,9.6],[-14.9,9.4],[-1.2,10.2],[3.9,9.9],[14.3,10.1],[17.1,10.3],[17.3,10.9]]],'
    '"inner":[[[21.4,-3.6],[21.4,-2.1],[20.8,-2.1],[20.8,-3.6]],[[19.2,-3.6],[19.2,-2.1],[18.6,-2.2],[18.6,-3.6]],'
    '[[17.1,-3.7],[17.1,-2.2],[16.5,-2.2],[16.5,-3.7]],[[14.9,-3.7],[14.9,-2.2],[14.3,-2.2],[14.3,-3.7]],[[12.7,-3.8],'
    '[12.7,-2.4],[12.0,-2.4],[12.1,-3.9]],[[10.5,-3.9],[10.4,-2.4],[9.8,-2.4],[9.9,-3.9]],[[8.3,-3.9],[8.3,-2.4],[7.7,-2.4],'
    '[7.7,-3.9]],[[6.1,-4.0],[6.1,-2.5],[5.5,-2.5],[5.5,-4.0]],[[1.9,-4.3],[1.9,-2.8],[1.3,-2.8],[1.3,-4.3]],[[-10.1,-4.6],'
    '[-10.1,-3.1],[-10.7,-3.1],[-10.7,-4.6]],[[-12.2,-4.5],[-12.2,-3.0],[-12.8,-3.0],[-12.8,-4.5]],[[-14.4,-4.6],[-14.4,-3.1],'
    '[-15.0,-3.1],[-15.0,-4.6]],[[-16.5,-4.6],[-16.6,-3.1],[-17.2,-3.1],[-17.1,-4.6]],[[12.7,-11.3],[10.7,-11.3],[10.7,-11.6],'
    '[10.0,-11.7],[10.0,-11.3],[8.5,-11.5],[8.5,-11.9],[7.8,-12.0],[7.7,-11.5],[1.1,-11.7],[1.1,-12.2],[0.2,-12.2],[0.2,-11.6],'
    '[-1.8,-11.7],[-1.9,-12.2],[-2.7,-12.2],[-2.8,-11.8],[-14.0,-11.9],[-14.2,-12.3],[-16.6,-11.9],[-19.0,-11.9],[-18.9,-12.3],'
    '[-16.6,-12.8],[-12.7,-14.2],[-9.8,-14.6],[-3.4,-15.1],[2.5,-15.0],[7.2,-14.4],[12.5,-12.9],[12.9,-12.5]],[[-12.2,-10.8],'
    '[-12.2,-9.9],[-13.4,-10.0],[-13.3,-10.8]],[[-11.8,-11.1],[-11.8,-9.8],[-10.8,-9.7],[-10.7,-11.1]],[[-9.2,-10.7],'
    '[-9.2,-9.8],[-10.3,-9.8],[-10.3,-10.7]],[[-7.7,-11.0],[-8.8,-11.1],[-8.8,-9.7],[-7.8,-9.6]],[[-6.2,-10.6],[-6.2,-9.7],'
    '[-7.3,-9.8],[-7.3,-10.6]],[[1.8,-10.8],[-5.7,-11.0],[-5.8,-9.6],[-5.0,-9.5],[-4.8,-9.9],[-3.0,-10.0],[-2.9,-9.5],'
    '[1.8,-9.4]],[[3.4,-10.5],[3.3,-9.6],[2.2,-9.6],[2.2,-10.5]],[[4.9,-10.8],[3.8,-10.8],[3.8,-9.4],[4.8,-9.3]],[[6.4,-10.4],'
    '[6.4,-9.5],[5.3,-9.6],[5.3,-10.4]],[[7.9,-10.7],[6.8,-10.7],[6.8,-9.3],[7.9,-9.2]],[[9.5,-10.3],[9.4,-9.4],[8.3,-9.5],'
    '[8.3,-10.3]],[[9.9,-10.6],[9.8,-9.2],[10.9,-9.1],[11.0,-10.6]],[[12.6,-10.1],[12.5,-9.2],[11.4,-9.3],[11.4,-10.2]],'
    '[[13.0,-10.5],[12.9,-9.0],[13.9,-8.9],[14.0,-10.4]],[[15.5,-9.9],[15.5,-9.1],[14.4,-9.1],[14.4,-10.0]],[[-14.9,3.0],'
    '[-15.0,4.5],[-15.6,4.5],[-15.6,3.0]],[[-12.8,3.0],[-12.8,4.5],[-13.4,4.5],[-13.4,3.0]],[[-10.6,3.0],[-10.7,4.4],'
    '[-11.3,4.4],[-11.2,2.9]],[[-8.5,3.1],[-8.5,4.6],[-9.1,4.5],[-9.1,3.1]],[[-6.3,3.2],[-6.3,4.7],[-6.9,4.7],[-6.9,3.2]],'
    '[[-4.1,3.8],[-4.1,4.7],[-4.9,4.6],[-4.9,3.8]],[[5.8,3.4],[5.8,4.9],[5.2,4.9],[5.2,3.4]],[[8.1,3.5],[8.0,4.9],[7.4,4.9],'
    '[7.5,3.4]],[[10.3,3.6],[10.3,5.0],[9.7,5.0],[9.7,3.6]],[[12.5,3.8],[12.5,5.2],[11.9,5.2],[11.9,3.7]],[[14.7,3.8],'
    '[14.7,5.2],[14.1,5.2],[14.1,3.7]],[[16.9,3.8],[16.9,5.3],[16.3,5.2],[16.3,3.8]],[[19.0,4.0],[19.0,5.4],[18.4,5.4],'
    '[18.4,3.9]],[[21.3,4.1],[21.2,5.6],[20.6,5.6],[20.7,4.1]],[[14.9,11.0],[14.9,11.9],[13.8,11.8],[13.8,11.0]],'
    '[[13.3,12.1],[13.4,10.9],[12.4,11.0],[12.4,12.1]],[[12.0,11.1],[11.9,12.0],[10.8,11.9],[10.8,11.1]],[[10.4,11.0],'
    '[9.4,10.9],[9.3,12.2],[10.4,12.2]],[[9.0,11.1],[8.9,11.9],[7.8,11.9],[7.8,11.0]],[[6.3,10.7],[6.2,12.2],[7.3,12.3],'
    '[7.4,10.8]],[[5.8,11.1],[5.8,11.9],[4.7,11.9],[4.7,11.1]],[[3.2,10.6],[3.2,12.2],[4.2,12.2],[4.3,10.7]],[[2.8,11.1],'
    '[2.7,12.0],[1.6,11.9],[1.6,11.1]]]}')


def inside(p, P):
    x, z = p; c = False
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i - 1], P[i]
        if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
            c = not c
    return c


Y_PIT = -6.0
ARENA = ring_xz(51.0, 80)
deck("suelo", ARENA, Y_PIT, EARTH)
for j, o in enumerate(HYPO["outer"]):
    hs = [h for h in HYPO["inner"] if inside(h[0], o)]
    pts, tris = triangulate(o, hs)
    s = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]])
    tris = np.where((s > 0)[:, None], tris[:, ::-1], tris)
    f = lambda x, z: -0.7 - 1.3 * (0.5 + 0.5 * np.sin(x * 0.9 + j * 2.1) * np.cos(z * 0.7 + x * 0.21))       # noqa: E731
    mesh("ladrillo", Mesh(np.stack([pts[:, 0], f(pts[:, 0], pts[:, 1]), pts[:, 1]], 1), tris, TUFA))
    for ring_, out in [(o, True)] + [(h, False) for h in hs]:
        P = ring_ if (ring_area(ring_) > 0) == out else ring_[::-1]
        for (x0, z0), (x1, z1) in zip(P, P[1:] + P[:1]):
            add("ladrillo", [(x0, Y_PIT, z0), (x1, Y_PIT, z1), (x1, f(x1, z1), z1), (x0, f(x0, z0), z0)], BRICK if (x0 + z0) % 2 < 1 else TUFA, (z1 - z0, 0, -(x1 - x0)))
Q = ring_xz(48.4, 80)                                          # the wall of the ring corridor
for i, (a, b) in enumerate(zip(Q, Q[1:] + Q[:1])):
    if (a[0] + b[0]) / 2 < -20 or abs(a[0]) > 38:
        continue
    with A.side(a, b):
        L = math.dist(a, b) / 2
        t = -0.9 - 0.8 * math.sin(i * 1.3) ** 2
        slab("mamposteria", [(-L, Y_PIT), (L, Y_PIT), (L, t), (-L, t)], -0.6, 0, TUFA, skip=(0, 1, 3))
        rect("mamposteria", -0.6, 0.6, Y_PIT, -3.4, SHADE, 0.03)


def clip_half(P, a, b):
    """Keep the part of polygon P on the left of the line a -> b."""
    def side_(p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    out = []
    for i in range(len(P)):
        p, q = P[i - 1], P[i]
        sp, sq = side_(p), side_(q)
        if (sq >= 0) != (sp >= 0):
            t = sp / (sp - sq); out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        if sq >= 0:
            out.append(q)
    return out


FLOOR = clip_half(ARENA, (-20.52, -22.26), (-22.03, 21.51))     # OSM 19666835: the cut of the floor
deck("madera", FLOOR, 0.10, DECKC)
for a, b in zip(FLOOR, FLOOR[1:] + FLOOR[:1]):
    if max(a[0], b[0]) > -23 and min(a[0], b[0]) > -23:            # the cut edge, on posts, with its rail
        n = 12
        for i in range(n):
            p, q = [(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in (i, i + 1)]
            add("madera", [(p[0], -0.5, p[1]), (q[0], -0.5, q[1]), (q[0], 0.1, q[1]), (p[0], 0.1, p[1])], (0.5, 0.42, 0.34), (1, 0, 0))
            bx("madera", p[0] - 0.35, p[0] - 0.1, Y_PIT, -0.5, p[1] - 0.12, p[1] + 0.12, (0.45, 0.38, 0.3), "xXzZ")
            A.limb("hierro", (p[0] - 0.2, 1.1, p[1]), (q[0] - 0.2, 1.1, q[1]), 0.035, 0.035, (0.3, 0.3, 0.3), 3)
            A.limb("hierro", (p[0] - 0.2, 0.1, p[1]), (p[0] - 0.2, 1.1, p[1]), 0.03, 0.03, (0.3, 0.3, 0.3), 3)
for i in range(26):
    a, r = R.uniform(0, 2 * math.pi), math.sqrt(R.uniform(0, 1))
    x, z = -31 + 7 * r * math.cos(a), 13 * r * math.sin(a)
    if inside((x, z), FLOOR):
        visitor(x, z, 0.1, CLO[i % 6])

FOOTPRINT = ring_xz(-10.0, 64)
if __name__ == "__main__":
    save("Q10285", FOOTPRINT, join={"madera": "suelo", "hierro": "tela", "marmol": "stone"})
