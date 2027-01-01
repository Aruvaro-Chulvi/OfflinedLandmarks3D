"""
Torre de Madrid (Q1063195), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Julián Otamendi Machimbarrena (1889–1966) with his brother José María Otamendi (1885–1959, engineer), 1954–1957
(second phase 1960); façades restored 2010–2016. Rights: protected.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 4085065 and its building:part pieces (shaft with two cut corners, floor 34 set back, crown, two
  side wings and the podium).
- Heights: floors counted on «Torre de Madrid 2025.jpg» and «Madrid - Plaza de España, Torre de Madrid 1.jpg» (glazed base, 6 floors to the podium roof,
  6 more to the roof of the wings, 17 more to the cornice, a set-back floor and the crown) and the cameras of both photos solved
  from the plan: base 10.7 m, floors of 3.73 m, podium 34 m, wings 56.5 m. The IGN surface model (mds05) agrees: podium 35 m,
  wings 55–57 m, cornice 115–117 m and roof 126–127 m above the ground behind, which is ~2 m higher than the plaza. The usual
  «142 m» include the antenna.
- PNOA orthophoto: two swimming pools and wooden decks on the roofs of the wings, machinery on the crown.
Not modelled: the light wells behind the tower.

Axes (docs/MODEL_SPEC.md): +Y up, the front (Plaza de España, heading 143.7°) faces +Z, +X points to the north-east, origin on
the ground at the centroid of the OSM outline.

    python model_sources/Q1063195_torre_de_madrid.py   -> models/Q1063195/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, bar, bx, cols_for, grid, grow, limb, mould, person, rect, save, side, up  # noqa: E402
from meshkit import cap  # noqa: E402

S = np.array((0.93, 0.905, 0.85))         # cream stone cladding
SL = S * 1.03
RF = np.array((0.74, 0.73, 0.70))
DECK = np.array((0.72, 0.60, 0.48))
MT = np.array((0.62, 0.62, 0.60))
CG = (0.33, 0.42, 0.44)
FND = -6.0
BASE, H, N = 10.7, 3.73, 29
POD, WING, TOPS, SLAB, CROWN = BASE + 6 * H + 0.9, BASE + 12 * H + 0.9, BASE + N * H, BASE + 30 * H, 129.2
SETB = BASE + 22 * H                      # where the middle of the faces steps back

A, B, C, D, E, F = (-9.13, 27.69), (13.85, 27.69), (23.17, 19.41), (25.9, -3.2), (3.72, -6.24), (-9.07, 5.13)
SHAFT = [A, B, C, D, E, F]
W1 = [(-24.4, 6.8), (-9.1, 6.8), (-9.1, 25.1), (-24.4, 25.1)]
W2 = [(7.32, -21.2), (25.31, -18.81), (23.25, -3.57), (5.34, -6.02)]
POD1 = [(-31.17, 2.3), (-9.1, 3.2), (-9.13, 27.69), (-31.17, 27.69)]
POD2 = [(-15.65, -33.24), (19.87, -25.77), (20.46, -30.61), (29.22, -29.36), (25.9, -3.2), (3.72, -6.24), (-9.07, 5.13), (-9.1, 3.2), (-20.29, 2.74)]
seed = [0]


def rows(k0, k1):
    return [(BASE + k * H + 0.95, BASE + k * H + 2.75) for k in range(k0, k1)]


def face(a, b, y0, y1, k0, k1, n, m0=2.6, m1=2.6, ww=1.75, w=0.0, ribs=True, u0=None, u1=None, cols=None):
    """A stretch of façade with thin ribs between the window columns, from floor k0 to k1."""
    seed[0] += 1
    L = math.dist(a, b)
    u0, u1 = -L / 2 if u0 is None else u0, L / 2 if u1 is None else u1
    cols = cols if cols is not None else cols_for(u0 + m0, u1 - m1, n, ww)
    with side(a, b):
        grid("sillares", u0, u1, y0, y1, rows(k0, k1), cols, S, 0.28, w, CG, (0.72, 0.67, 0.59), 0.28, seed[0])
        if ribs and cols:
            x = [u for u, _ in cols]
            p = (x[1] - x[0]) if len(x) > 1 else 3.2
            for u in [x[0] - p / 2] + [(s + t) / 2 for s, t in zip(x, x[1:])] + [x[-1] + p / 2]:
                if u0 + 0.2 < u < u1 - 0.2:
                    bx("sillares", u - 0.17, u + 0.17, y0, y1 - 0.5, w, w + 0.3, SL, "xXZY")


def corner_doors(a, b, k0, k1, at_a=True, at_b=True):
    """The openings behind the corner balconies, close to the ends of the wall a-b."""
    L = math.dist(a, b)
    seed[0] += 1
    out = []
    if at_a:
        out.append((-L / 2 + 1.35, 1.7))
    if at_b:
        out.append((L / 2 - 1.35, 1.7))
    return out


def balcony(p, a, b, y):
    """A balcony round the corner p between the walls a-p and p-b (seen from outside, a on the left)."""
    p, a, b = (np.array(q, float) for q in (p, a, b))
    da, db = (a - p) / np.linalg.norm(a - p), (b - p) / np.linalg.norm(b - p)
    na, nb = np.array((-(p - a)[1], (p - a)[0])), np.array((-(b - p)[1], (b - p)[0]))
    na, nb = na / np.linalg.norm(na), nb / np.linalg.norm(nb)
    q = p + (na + nb) * 1.25 / (1 + na @ nb)
    P = [p + da * 2.55 - na * 0.05, p + da * 2.5 + na * 0.75, p + da * 2.0 + na * 1.2, q, p + db * 2.0 + nb * 1.2, p + db * 2.5 + nb * 0.75, p + db * 2.55 - nb * 0.05]
    for s, t in zip(P, P[1:]):
        L = math.dist(s, t)
        with side(s, t):
            rect("sillares", -L / 2, L / 2, y - 0.25, y + 0.62, SL)
            rect("hierro", -L / 2, L / 2, y + 0.9, y + 0.98, (0.45, 0.46, 0.46), -0.05)
    up("sillares", [(x, y + 0.6, z) for x, z in P + [p]], S * 0.80)
    add("sillares", [(x, y - 0.25, z) for x, z in P + [p]], S * 0.72, (0, -1, 0))


def shaft():
    R = SHAFT
    lo = {(A, B): 0, (B, C): 0, (C, D): 0, (D, E): 12, (E, F): 6, (F, A): 0}
    n = {(A, B): 5, (B, C): 2, (C, D): 5, (D, E): 5, (E, F): 3, (F, A): 5}
    for i in range(6):
        a, b = R[i], R[(i + 1) % 6]
        L, k0 = math.dist(a, b), lo[(a, b)]
        y0 = BASE + k0 * H
        cs = corner_doors(a, b, 0, 0) + cols_for(-L / 2 + 3.0, L / 2 - 3.0, n[(a, b)], 1.75)
        if n[(a, b)] == 5:                                      # the middle steps back for the last seven floors
            c5 = cs[2:]
            face(a, b, y0, SETB, k0, 22, 0, cols=sorted(cs), ribs=False)
            v0, v1 = c5[0][0] - 1.7, c5[3][0] + 1.7
            face(a, b, SETB, TOPS, 22, N, 0, cols=[cs[0]], ribs=False, u1=v0); face(a, b, SETB, TOPS, 22, N, 0, cols=sorted([cs[1], c5[4]]), ribs=False, u0=v1)
            face(a, b, SETB, TOPS, 22, N, 0, cols=c5[1:4], w=-1.0, u0=v0, u1=v1)
            with side(a, b):
                up("sillares", [(v0, SETB, 0), (v1, SETB, 0), (v1, SETB, -1.0), (v0, SETB, -1.0)], SL); bx("sillares", v0, v1, SETB - 0.25, SETB + 0.02, 0, 0.22, SL, "xXZyY")
                for v, s in ((v0, 1), (v1, -1)):
                    add("sillares", [(v, SETB, 0), (v, SETB, -1.0), (v, TOPS, -1.0), (v, TOPS, 0)], S * 0.95, (s, 0, 0))
                p = c5[1][0] - c5[0][0]
                for u in [c5[0][0] - p / 2] + [c[0] + p / 2 for c in c5]:
                    bx("sillares", u - 0.17, u + 0.17, y0, SETB - 0.25, 0, 0.3, SL, "xXZ")
        else:
            face(a, b, y0, TOPS, k0, N, 0, cols=sorted(cs), ribs=False)
            with side(a, b):
                for u in (-L / 6, L / 6):
                    bx("sillares", u - 0.17, u + 0.17, y0, TOPS, 0, 0.3, SL, "xXZ")
        with side(a, b):                                        # floor 34, set back, all windows
            seed[0] += 1
            m = max(3, int((L - 2) / 2.6))
            grid("sillares", -L / 2 + 0.8, L / 2 - 0.8, TOPS, SLAB, [(TOPS + 0.9, TOPS + 2.9)], cols_for(-L / 2 + 1.4, L / 2 - 1.4, m, 1.95), S, 0.2, -1.5, CG, share=0.2, seed=seed[0])
            rect("hierro", -L / 2, L / 2, TOPS + 1.05, TOPS + 1.13, (0.5, 0.5, 0.5), -0.1)
    up("sillares", [(x, TOPS, z) for x, z in R], S * 0.85)
    mould("sillares", R, [(0, TOPS - 0.35), (0.25, TOPS - 0.3), (0.25, TOPS + 0.05), (0, TOPS + 0.1)], SL)
    mould("sillares", R, [(-1.6, SLAB - 0.35), (0.55, SLAB + 0.25), (0.75, SLAB + 0.3), (0.75, SLAB + 1.0), (0.2, SLAB + 1.05)], SL, top=RF)
    k = {A: 0, B: 0, C: 0, D: 12, E: 6, F: 12}
    for i in range(6):
        p, a, b = R[i], R[i - 1], R[(i + 1) % 6]
        for j in range(k[p], N):
            if p == F and j < 12:
                continue
            balcony(p, a, b, BASE + j * H)
    # the round bay behind
    m, na = np.array((E[0] + F[0], E[1] + F[1])) / 2, np.array((-0.66, -0.75))
    from archkit import prism
    prism("sillares", 2.3, 2.3, POD, CROWN + 0.8, S, 14, m[0] + 0.5, m[1] + 0.5, caps="t")
    for j in range(6, 30):
        prism("glass", 2.33, 2.33, BASE + j * H + 1.2, BASE + j * H + 2.4, (0.36, 0.42, 0.44), 14, m[0] + 0.5, m[1] + 0.5, caps="")


def crown():
    P = [(2.68, -4.29), (7.43, -3.67), (7.24, -2.2), (21.88, -0.28), (19.58, 17.9), (12.85, 24.15), (-5.64, 24.18), (-5.73, 9.23), (-7.16, 9.23), (-7.21, 4.59)]
    y0, y1 = SLAB + 1.0, CROWN
    for a, b in zip(P, P[1:] + P[:1]):
        a, b = b, a
        L = math.dist(a, b)
        with side(a, b):
            seed[0] += 1
            if L < 4:
                rect("sillares", -L / 2, L / 2, y0, y1, S)
                continue
            m = max(2, int(L / 3.1))
            cs = cols_for(-L / 2 + 0.6, L / 2 - 0.6, m, 1.75)
            grid("sillares", -L / 2, L / 2, y0, y1, [(y0 + 1.1, y0 + 2.9)], cs, S, 0.25, 0, CG, share=0.3, seed=seed[0])
            for u, _ in cs[:-1]:
                u += (cs[1][0] - cs[0][0]) / 2
                bx("sillares", u - 0.17, u + 0.17, y0, y1 - 0.6, 0, 0.25, SL, "xXZY")
    mould("sillares", P, [(0, y1 - 0.35), (0.2, y1 - 0.3), (0.2, y1), (-0.5, y1), (-0.5, y1 - 0.9)], SL)
    cap_ = [(x, y1 - 0.8, z) for x, z in P]
    up("suelo", cap_, RF)
    G = [tuple(p) for p in grow(P, -0.8)]
    for a, b in zip(G, G[1:] + G[:1]):                          # metal screen round the roof
        L = math.dist(a, b)
        with side(b, a) if True else side(a, b):
            for s, w in ((1, 0.0), (-1, -0.06)):
                add("lead", [(-L / 2, y1 - 0.8, w), (L / 2, y1 - 0.8, w), (L / 2, y1 + 1.2, w), (-L / 2, y1 + 1.2, w)], np.array((0.76, 0.74, 0.69)), (0, 0, s))
            for i in range(int(L / 1.5) + 1):
                rect("lead", -L / 2 + i * 1.5, -L / 2 + i * 1.5 + 0.1, y1 - 0.8, y1 + 1.25, (0.62, 0.61, 0.58), 0.05)
    for x0, x1, z0, z1, h, c in ((2, 8, 4, 10, 3.4, S), (-2, 4, 12, 18, 2.3, MT), (9, 15, 13, 18, 2.0, MT * 0.9), (11, 17, 3, 9, 1.8, RF), (6, 8.5, 13, 21, 1.4, MT * 1.05), (-3.5, 0, 5.5, 9, 1.5, MT)):
        bx("sillares" if h > 3 else "lead", x0, x1, y1 - 0.8, y1 + h - 0.8, z0, z1, c, "xXzZY")
    limb("hierro", (5, y1 + 2.6, 7), (5, y1 + 10.0, 7), 0.28, 0.1, (0.80, 0.55, 0.50), 5)
    for x, z in ((3, 5), (7, 9), (12, 15)):
        limb("hierro", (x, y1 + 1, z), (x, y1 + 5.0, z), 0.06, 0.04, (0.6, 0.6, 0.6), 3)


def block(ring, y1, sides_, k1, roof, base=True):
    """A lower block: sides_ = [(a, b, columns, first floor)] of the walls that are seen."""
    for a, b, n, k0 in sides_:
        y0 = BASE + k0 * H
        L = math.dist(a, b)
        face(a, b, y0, y1, k0, k1, n, m0=min(1.6, L * 0.08), m1=min(1.6, L * 0.08), ribs=n > 1)
        with side(a, b):
            bx("sillares", -L / 2, L / 2, y1 - 0.45, y1 - 0.2, 0, 0.34, SL, "xXZyY"); rect("sillares", -L / 2, L / 2, y1 - 1.0, y1, S * 0.95, -0.3) if False else None
            rect("hierro", -L / 2, L / 2, y1 + 0.75, y1 + 0.83, (0.5, 0.5, 0.5), -0.25)
            for i in range(int(L / 2.5) + 1):
                rect("hierro", -L / 2 + 2.5 * i, -L / 2 + 2.5 * i + 0.06, y1, y1 + 0.8, (0.5, 0.5, 0.5), -0.25)
    up("suelo", [(x, y1, z) for x, z in ring], roof)


def base():
    """The glazed ground floors under the front, the podium and the cut corner."""
    P = [(-20.29, 2.6), (-31.17, 2.3), (-31.17, 27.69), A, B, C, D, (27.19, -13.39), (29.22, -29.36), (20.46, -30.61), (19.87, -25.77), (-15.65, -33.24)]
    for i, (a, b) in enumerate(zip(P, P[1:] + P[:1])):
        L = math.dist(a, b)
        with side(a, b):
            glazed = i in (1, 2, 3, 4, 5)
            rect("sillares", -L / 2, L / 2, FND, 0.3, S * 0.8)
            n = max(1, int(L / 3.6))
            if glazed:
                rect("glass", -L / 2, L / 2, 0.3, 4.9, (0.24, 0.27, 0.28), -0.35); rect("glass", -L / 2, L / 2, 5.5, BASE - 0.4, (0.42, 0.50, 0.50), 0.12)
                bx("lead", -L / 2, L / 2, 4.9, 5.5, -0.35, 0.5, (0.45, 0.45, 0.44), "xXZyY"); bx("sillares", -L / 2, L / 2, BASE - 0.4, BASE, 0, 0.35, SL, "xXZyY")
                for j in range(n * 2 + 1):
                    u = -L / 2 + j * L / (2 * n)
                    rect("hierro", u - 0.05, u + 0.05, 5.5, BASE - 0.4, (0.62, 0.64, 0.64), 0.17)
                    if j % 2 == 0:
                        bx("sillares", u - 0.4, u + 0.4, 0.3, 4.9, -0.35, 0.0, S * 0.85, "xXZ")
            else:
                seed[0] += 1
                grid("sillares", -L / 2, L / 2, 0.3, BASE, [(1.0, 4.4), (6.4, 8.9)], cols_for(-L / 2 + 0.5, L / 2 - 0.5, n, 2.0) if L > 4 else [], S * 0.95, 0.3, 0, CG, share=0.1, seed=seed[0])


def pool(x0, x1, z0, z1, y):
    bx("sillares", x0 - 0.3, x1 + 0.3, y, y + 0.35, z0 - 0.3, z1 + 0.3, SL, "xXzZY"); up("water", [(x0, y + 0.4, z0), (x1, y + 0.4, z0), (x1, y + 0.4, z1), (x0, y + 0.4, z1)], (0.36, 0.60, 0.70))


base(); shaft(); crown()
block(W1, WING, [((-24.4, 6.8), (-24.4, 25.1), 4, 6), ((-24.4, 25.1), (-9.1, 25.1), 4, 6), ((-9.1, 6.8), (-24.4, 6.8), 4, 6)], 12, DECK)
block(W2, WING, [(W2[1], W2[0], 5, 6), (W2[2], W2[1], 4, 6), (W2[0], W2[3], 4, 6)], 12, DECK)
block(POD1, POD, [((-31.17, 2.3), (-31.17, 27.69), 6, 0), ((-31.17, 27.69), A, 6, 0)], 6, RF)
block(POD2, POD, [((-15.65, -33.24), (-20.29, 2.6), 9, 0), ((19.87, -25.77), (-15.65, -33.24), 9, 0), ((20.46, -30.61), (19.87, -25.77), 1, 0), ((29.22, -29.36), (20.46, -30.61), 2, 0), (D, (29.22, -29.36), 7, 0)], 6, RF)
with side(D, E):                          # beside the back wing the shaft comes down to the podium roof (a slit showed the sky)
    u = math.dist(D, E) / 2
    rect("sillares", -u, 3.0 - u, POD - 1, BASE + 12 * H, S); rect("sillares", u - 2.0, u, POD - 1, BASE + 12 * H, S)
with side((-20.29, 2.6), (-31.17, 2.3)):
    seed[0] += 1
    grid("sillares", -5.4, 5.4, BASE, POD, rows(0, 6), cols_for(-5, 5, 3, 1.75), S, 0.28, 0, CG, seed=seed[0])
pool(-18, -13.8, 14, 18, WING); pool(-19.8, -15.8, 18.8, 22.6, WING); pool(16.3, 21.8, -16.5, -11, WING)
bx("sillares", -13.5, -10, WING, WING + 2.6, 7.5, 11, S, "xXzZY"); bx("sillares", 9, 12, WING, WING + 2.6, -18, -14, S, "xXzZY"); bx("lead", -11, 5, POD, POD + 2.4, -28, -20, MT, "xXzZY"); bx("glass", -10, -2, POD, POD + 1.2, -16, -6, (0.55, 0.62, 0.66), "xXzZY")
save("Q1063195", look={"suelo": {"roughness": 0.95}})
