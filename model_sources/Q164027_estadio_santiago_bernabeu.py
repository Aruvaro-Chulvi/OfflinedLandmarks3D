"""
Estadio Santiago Bernabéu (Q164027), Madrid — built by code, as renovated in 2019–2024.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Manuel Muñoz Monasterio and Luis Alemany Soler (1947), enlarged 1982 and 1992–94; renovation 2019–2024 by
gmp Architekten, L35 Arquitectos and Ribas & Ribas. Protected. No crest, name or sponsor is modelled.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 21041481: outer line of the skin 242.7 × 220.1 m; pitch 105.1 × 70.4 m.
- IGN terrain (MDT05): the pitch lies 9–10 m below the Paseo de la Castellana, 5–6 m below the street on the south and
  8–9 m below the one on the north. y = 0 is the pitch, so the streets stand at those heights on the skin.
- Total height 60 m (es/en.wikipedia). Profile of the skin on photos of December 2024 (Wikimedia Commons
  «M-estadio-santiago-bernabeu-diciembre-2024-a/b/c.jpg»): widest at a crease some 17 m over the Castellana, tucked in below
  it down to a dark fluted base, leaning in above it to a thin bright lip; open louvres on the straights, flat plates of
  uneven tone at the corners. Roof strips, opening and the folded moving roof at both ends from the IGN orthophoto.

Axes (docs/MODEL_SPEC.md): +Y up, the Castellana (west) façade faces +Z (274.2°), +X along the pitch to the south.
Origin = centre of the pitch, y = 0 the grass.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, football, limb, loop, save, side, up  # noqa: E402

OUTLINE = [(-67.31, 106.82), (-60.34, 107.43), (-42.85, 108.14), (-35.01, 108.17), (-28.56, 108.04), (-19.53, 107.94),
           (11.52, 107.40), (11.91, 107.39), (42.88, 106.76), (65.70, 106.21), (72.57, 105.76), (76.98, 105.30),
           (81.07, 104.12), (85.52, 102.56), (88.59, 100.53), (92.69, 97.67), (95.13, 95.72), (98.67, 91.44),
           (100.46, 88.81), (102.90, 84.51), (105.57, 77.40), (106.62, 70.90), (107.65, 64.01), (108.07, 57.76),
           (108.39, 49.40), (108.67, 41.89), (109.13, 19.32), (109.62, -17.34), (109.36, -73.56), (108.93, -79.45),
           (108.14, -83.55), (106.79, -87.35), (105.01, -90.99), (102.78, -94.33), (100.27, -97.05), (97.09, -99.70),
           (93.69, -101.96), (89.88, -103.62), (86.48, -104.57), (82.45, -105.36), (78.25, -106.21), (73.04, -107.09),
           (66.65, -107.99), (57.91, -108.99), (43.34, -112.49), (32.53, -115.68), (26.85, -118.80), (22.68, -124.55),
           (18.60, -127.44), (15.33, -128.87), (12.14, -130.27), (4.84, -132.24), (-3.46, -133.80), (-10.79, -134.63),
           (-21.85, -132.11), (-25.75, -130.37), (-38.75, -124.58), (-56.43, -115.97), (-73.94, -107.64),
           (-90.69, -99.45), (-98.17, -95.75), (-100.90, -94.38), (-103.46, -92.16), (-105.85, -89.52),
           (-106.90, -88.15), (-107.72, -85.75), (-108.91, -80.26), (-109.49, -66.52), (-110.04, -45.17),
           (-110.36, -19.04), (-110.41, 4.26), (-109.59, 31.22), (-108.36, 52.18), (-106.45, 69.33), (-105.72, 72.77),
           (-104.54, 76.54), (-102.57, 81.05), (-99.54, 86.62), (-95.75, 91.92), (-92.18, 95.38), (-88.36, 98.69),
           (-83.50, 101.70), (-76.42, 104.90), (-70.36, 106.36)]
N = 104
FND, BASE, CREASE, LIP, TOP = -6.0, 15.0, 25.5, 51.5, 60.0
SK = np.array((0.80, 0.77, 0.735))        # brushed steel louvres
RF = np.array((0.665, 0.675, 0.68))       # roof strips
DK = np.array((0.23, 0.22, 0.21))
CON = np.array((0.60, 0.59, 0.565))
SEAT = np.array((0.225, 0.29, 0.43))       # dark blue seats
BLUE = np.array((0.30, 0.40, 0.60))
rng = np.random.default_rng(1947)


def hit(P, u):
    """Distance from the centre to the plan P along u."""
    P = np.asarray(P, float); A = np.roll(P, 1, 0); d = P - A
    den = u[0] * d[:, 1] - u[1] * d[:, 0]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    t, s = (A[:, 0] * d[:, 1] - A[:, 1] * d[:, 0]) / den, (A[:, 0] * u[1] - A[:, 1] * u[0]) / den
    return t[(t > 0) & (s >= -1e-9) & (s <= 1 + 1e-9)].max()


def rrect(hx, hz, r, n=10):
    return [(cx + r * math.cos(math.radians(a)), cz + r * math.sin(math.radians(a))) for cx, cz, a0 in
            ((hx - r, hz - r, 0), (r - hx, hz - r, 90), (r - hx, r - hz, 180), (hx - r, r - hz, 270)) for a in np.linspace(a0, a0 + 90, n)]


# rays spread along the outline, closer together where it turns
P = np.array(OUTLINE + OUTLINE[:1])
s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
S = np.linspace(0, s[-1], 721)[:-1]
Q = np.stack([np.interp(S, s, P[:, k]) for k in (0, 1)], 1)
T = np.roll(Q, -6, 0) - np.roll(Q, 6, 0)
a_ = np.arctan2(T[:, 1], T[:, 0])
turn = np.abs((np.roll(a_, -6) - np.roll(a_, 6) + np.pi) % (2 * np.pi) - np.pi)
cum = np.concatenate([[0], np.cumsum(1 + 6 * np.minimum(turn, 0.35))])
I = np.interp(np.linspace(0, cum[-1], N, endpoint=False), cum, np.arange(721))
O = np.stack([np.interp(I, np.arange(721), np.append(Q[:, k], Q[0, k])) for k in (0, 1)], 1)
R = np.hypot(*O.T)
U = O / R[:, None]
T = np.roll(O, -1, 0) - np.roll(O, 1, 0)
nrm = np.stack([T[:, 1], -T[:, 0]], 1) / np.hypot(*T.T)[:, None]
nrm *= np.sign(np.sum(nrm * U, 1))[:, None]
CS = np.clip(np.sum(nrm * U, 1), 0.5, 1)
q = np.clip((2 * np.abs(U[:, 0] * U[:, 1]) - 0.5) / 0.4, 0, 1)
CORN = q * q * (3 - 2 * q)                                           # 1 at the corners
LEAN = CORN.copy()                                                   # the same, spread smoothly, for the lean of the skin
for _ in range(60):
    LEAN = (np.roll(LEAN, 1) + 2 * LEAN + np.roll(LEAN, -1)) / 4
LEAN = (LEAN - LEAN.min()) / (LEAN.max() - LEAN.min())
RI = np.array([hit(rrect(54.0, 36.5, 9.0), u) for u in U])           # opening of the roof
RP = np.array([hit(rrect(59.5, 41.0, 6.0), u) for u in U])           # first row
E = lambda d: U * (R + d / CS)[:, None]  # noqa: E731
V = lambda r: U * np.asarray(r)[:, None]  # noqa: E731


def inset(y):
    """How far the skin stands inside its widest line at the height y."""
    if y < CREASE:
        return -6.0 * ((CREASE - y) / (CREASE - BASE)) ** 1.5 * np.ones(N)
    t = (y - CREASE) / (LIP - CREASE)
    return -(4.5 + 3.5 * LEAN) * t ** 1.5


# ── The base and the skin ──────────────────────────────────────────────────────────────────────────────────────────
loop("hierro", E(-8.5), FND, E(-8.5), BASE + 0.6, DK * 1.25, "out")
for k in range(0, N):                                                # flutes of the base
    a, b = E(-8.5)[k], E(-8.5)[(k + 1) % N]
    a, b = (a, b) if (b[0] - a[0]) * (a[1] + b[1]) - (b[1] - a[1]) * (a[0] + b[0]) > 0 else (b, a)
    with side(a, b):
        for j in range(3):
            u = (-0.33 + 0.33 * j) * math.dist(a, b)
            bx("hierro", u - 0.12, u + 0.12, 0.5, BASE + 0.4, 0, 0.35, DK * 1.9, "xXZ")
loop("steel", E(-8.5), BASE + 0.5, E(inset(BASE)), BASE, SK * 0.95, "down")
LOW, UPP = np.linspace(BASE, CREASE, 9), np.linspace(CREASE, LIP, 18)
for ys, low in ((LOW, True), (UPP, False)):
    for k, (y0, y1) in enumerate(zip(ys, ys[1:])):
        h = y1 - y0
        g = 0.30 if not low else 0.26                                # the shadow under each louvre
        shut = CORN[:, None] if not low else 0.0
        patch = 1 + (rng.uniform(-0.13, 0.16, N)[:, None] * shut)
        d0, d1 = inset(y0), inset(y1)
        step = 0.55 * (1 - (CORN if not low else 0))
        loop("steel", E(d0 + 0.05), y0 + g * h, E(d1 + step * 0.4), y1, SK * patch * (1.03 if k % 2 else 0.98) * (1.3 if low else 1.0), "out")
        loop("steel", E(d0 + step * 0.4), y0, E(d0 - 0.35 * (1 - (CORN if not low else 0)) + 0.05), y0 + g * h, DK * (1 - shut) * 1.3 + SK * 0.86 * shut * patch if not low else DK * 1.3, "out")
loop("steel", E(inset(CREASE) + 0.25), CREASE - 0.15, E(inset(CREASE) + 0.25), CREASE + 0.2, SK * 1.35, "out")
# the bright lip and the shadow under the roof
lp = inset(LIP)
loop("steel", E(lp + 0.1), LIP, E(lp + 0.7), LIP + 0.15, SK * 0.8, "down")
loop("steel", E(lp + 0.7), LIP + 0.15, E(lp + 0.7), LIP + 0.8, (0.86, 0.86, 0.85), "out")
loop("steel", E(lp + 0.7), LIP + 0.8, E(lp - 1.0), LIP + 1.0, (0.80, 0.80, 0.79), "up")

# ── The roof: strips parallel to the edge, rising to the opening ───────────────────────────────────────────────────
n = 24
A, B = R + (lp - 1.0) / CS, RI + 1.5
for k in range(n):
    t0, t1 = k / n, (k + 1) / n
    y = lambda t: LIP + 1.0 + (TOP - LIP - 1.0) * (1 - (1 - t) ** 2.1)  # noqa: E731
    tone = RF * (1.05 if k % 2 else 0.93) * (1 + rng.uniform(-0.03, 0.03, N)[:, None])
    loop("steel", V(A + (B - A) * t0), y(t0) + 0.22, V(A + (B - A) * t1), y(t1), tone, "up")
    if k:
        loop("steel", V(A + (B - A) * t0), y(t0), V(A + (B - A) * t0), y(t0) + 0.22, RF * 0.6, "out")
loop("steel", V(RI + 1.5), TOP, V(RI), TOP - 0.2, RF * 1.1, "up")
loop("steel", V(RI), 53.5, V(RI), TOP - 0.2, RF * 0.72, "in")
MID, BK = RI + 0.55 * (R - 12 - RI), R - 12.0
loop("steel", V(RI), 53.5, V(MID), 51.0, (0.72, 0.73, 0.74), "down")
loop("steel", V(MID), 51.0, V(BK), 49.5, (0.60, 0.61, 0.62), "down")
# the moving roof, folded at both ends of the opening on its twin rails
for s_, x1, x0 in ((-1, 53.4, 44.5), (1, 53.4, 41.5)):
    m = 4
    for k in range(m):
        a, b = x0 + (x1 - x0) * k / m, x0 + (x1 - x0) * (k + 1) / m
        c = (a + b) / 2
        w = 36.3
        for p, q_, yp, yq in ((a, c, 57.2, 59.6), (c, b, 59.6, 57.2)):
            add("tela", [(s_ * p, yp, -w), (s_ * q_, yq, -w), (s_ * q_, yq, w), (s_ * p, yp, w)], (0.92, 0.92, 0.90) if p == a else (0.80, 0.81, 0.81), (0, 1, 0))
            add("tela", [(s_ * p, yp - 0.3, -w), (s_ * q_, yq - 0.3, -w), (s_ * q_, yq - 0.3, w), (s_ * p, yp - 0.3, w)], (0.70, 0.71, 0.71), (0, -1, 0))
    for z in np.linspace(-32, 32, 7):
        limb("steel", (s_ * x0, 56.6, z), (s_ * x1, 56.6, z), 0.25, 0.25, RF, 4)
    bx("steel", *sorted((s_ * (x0 - 0.5), s_ * x0)), 55.2, 57.4, -36.3, 36.3, RF * 0.9, "xXyYzZ")
# the video ring that hangs round the pitch
h = np.where(np.abs(U[:, 0]) > 0.85, 9.5, 6.5)
loop("glass", V(RI + 3.0), 45.0 - h + 6.5 - 1.0, V(RI + 4.0), 51.0, (0.13, 0.25, 0.42), "out")
loop("hierro", V(RI + 2.0), 45.0 - h + 6.5 - 1.0, V(RI + 3.0), 51.0, DK, "in")
loop("hierro", V(RI + 2.0), 44.0 - h + 6.5, V(RI + 3.0), 44.0 - h + 6.5, DK, "down")

# ── The stands ─────────────────────────────────────────────────────────────────────────────────────────────────────
def aisles(ra, ya, rb, yb, step, c, w=0.7):
    """Stairs up a tier: narrow strips on some of the rays, just over the rows."""
    for i in range(1, N, step):
        v = np.array((-U[i][1], U[i][0])) * w
        p, q_ = U[i] * ra[i], U[i] * rb[i]
        add("hormigon", [((p - v)[0], ya[i], (p - v)[1]), ((p + v)[0], ya[i], (p + v)[1]), ((q_ + v)[0], yb[i], (q_ + v)[1]), ((q_ - v)[0], yb[i], (q_ - v)[1])], c, (0, 1, 0))


prev = None
for f0, f1, y0, y1, rows in ((0.0, 0.33, 1.2, 12.5, 6), (0.29, 0.50, 16.5, 25.0, 4), (0.46, 0.70, 29.0, 38.0, 4), (0.66, 0.96, 40.5, 48.0, 4)):
    ra, rb = RP + f0 * (BK - RP), RP + f1 * (BK - RP)
    if prev is None:
        loop("hierro", V(RP), 0.0, V(RP), y0, BLUE * 0.7, "in")
    else:
        loop("hormigon", V(prev[0]), prev[1], V(ra + 3.5), prev[1], CON * 0.8, "up")
        loop("glass", V(ra + 3.5), prev[1], V(ra + 3.5), y0 - 1.4, (0.16, 0.19, 0.22), "in")
        loop("hormigon", V(ra + 3.5), y0 - 1.4, V(ra), y0 - 1.4, CON * 0.7, "down")
        loop("plaster", V(ra), y0 - 1.4, V(ra), y0 + 0.3, (0.82, 0.83, 0.84), "in")
    for k in range(rows):
        r0, r1 = ra + (rb - ra) * k / rows, ra + (rb - ra) * (k + 1) / rows
        a, b = y0 + (y1 - y0) * k / rows, y0 + (y1 - y0) * (k + 1) / rows
        tone = (BLUE if k == 0 else SEAT) * rng.uniform(0.95, 1.05, N)[:, None]
        loop("plaster", V(r0), a, V(r1), b - 0.35 * (b - a), tone, "up")
        loop("hormigon", V(r1), b - 0.35 * (b - a), V(r1), b, CON * 0.62, "in")
    aisles(ra, np.full(N, y0 + 0.75 * (y1 - y0) / rows), rb, np.full(N, y1 + 0.3), 3, CON * 0.9)
    prev = (rb, y1)
loop("hierro", V(BK), 48.0, V(BK), 49.5, DK, "in")
loop("hormigon", V(prev[0]), 48.0, V(BK), 48.0, CON * 0.8, "up")
up("cesped", [(x, 0.0, z) for x, z in V(RP)], (0.24, 0.40, 0.18))
football(0.04, 105.0, 68.0)
save("Q164027", vary=0.05, look={"steel": {"metallic": 0.1, "roughness": 0.5}, "glass": {"roughness": 0.3}})
