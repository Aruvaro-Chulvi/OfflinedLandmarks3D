"""
Estadio Metropolitano (Q1369687), Madrid — the Atlético de Madrid stadium, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Cruz y Ortiz Arquitectos (both alive): the athletics stadium «La Peineta» (1994) and its conversion 2011–2017
into the present football stadium; roof engineered by schlaich bergermann partner. Protected. No crest, name or sponsor.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 7525256: roof 287.0 × 249.1 m, its opening 141 × 101 m.
- IGN terrain (MDT05): the pitch lies 15.6 m below the esplanade round the stadium. y = 0 is the pitch; the street is at 15.6 m.
- Roof 45–57 m over the pitch (Atlético de Madrid, e-architect). IGN orthophoto: 48 ridges and 48 valleys, each valley
  drained at its two ends a few metres short of the rings, and a plain flap some 14 m wide outside the compression ring.
- IGN lidar surface: crest of the old La Peineta stand (west) 33 m over the street. West side measured with that scale on
  Wikimedia Commons «Madrid - Estadio Wanda Metropolitano 01.jpg»: rim of the roof 38 m over the street in the middle and
  10 m at the ends; blocks 20 m high for 124 m, 15.5 m to 82 m each side of the axis.

Axes (docs/MODEL_SPEC.md): +Y up, the west side (La Peineta) faces +Z (260.6°), +X along the pitch to the south.
Origin = centre of the pitch, y = 0 the grass.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, bx, football, loop, rect, save, side, up  # noqa: E402

OUTLINE = [(-115.57, 82.75), (-124.82, 71.43), (-135.21, 52.89), (-140.15, 39.69), (-143.12, 28.25), (-144.33, 14.64),
           (-145.05, -1.08), (-145.47, -14.36), (-142.38, -27.99), (-139.18, -42.93), (-135.10, -53.13), (-128.03, -64.88),
           (-120.32, -76.21), (-109.06, -88.51), (-96.09, -99.30), (-79.39, -109.06), (-67.44, -113.83), (-48.03, -117.95),
           (-32.51, -120.59), (-12.10, -122.38), (8.32, -122.26), (26.54, -121.65), (56.56, -117.15), (71.11, -112.65),
           (84.87, -106.55), (99.05, -97.44), (112.51, -84.12), (122.54, -72.35), (129.96, -60.89), (136.44, -47.52),
           (139.92, -34.24), (141.13, -21.43), (141.85, -7.74), (141.72, 8.85), (140.82, 22.47), (139.12, 33.54),
           (136.11, 44.89), (132.51, 55.01), (125.36, 66.76), (115.26, 80.95), (98.48, 96.78), (81.99, 107.82),
           (66.32, 114.69), (44.91, 121.47), (29.81, 124.52), (18.91, 125.73), (7.07, 126.22), (-3.76, 126.58),
           (-15.93, 126.35), (-31.98, 123.35), (-46.49, 120.66), (-69.43, 113.80), (-90.81, 104.27), (-105.69, 92.63)]
OPENING = [(59.66, 30.37), (64.39, 23.47), (69.00, 14.01), (71.26, 1.75), (70.62, -8.91), (66.31, -20.17), (60.61, -28.80),
           (54.39, -35.49), (47.32, -40.14), (32.95, -46.49), (21.88, -49.16), (1.54, -50.93), (-10.73, -49.93),
           (-19.88, -49.03), (-33.87, -45.00), (-42.24, -41.45), (-49.24, -37.62), (-53.82, -34.20), (-61.57, -25.19),
           (-67.54, -12.66), (-69.65, 2.81), (-66.41, 17.08), (-58.91, 29.70), (-52.62, 34.69), (-44.35, 40.59),
           (-31.19, 45.70), (-12.00, 49.42), (4.59, 50.19), (22.07, 48.08), (39.05, 44.11), (50.14, 38.49)]
N, ST = 96, 15.6
FND = 11.0
PT = np.array((0.90, 0.90, 0.885))        # white membrane
CREAM = np.array((0.83, 0.80, 0.72))      # the same from below
CON = np.array((0.91, 0.88, 0.84))       # pale precast concrete
CR = np.array((0.93, 0.905, 0.865))
SLIT = np.array((0.20, 0.19, 0.18))
GREY = np.array((0.42, 0.405, 0.385))
RED = np.array((0.68, 0.10, 0.12))
SEAT = np.array((0.52, 0.14, 0.14))
rng = np.random.default_rng(2017)


def hit(P, u):
    P = np.asarray(P, float); A = np.roll(P, 1, 0); d = P - A
    den = u[0] * d[:, 1] - u[1] * d[:, 0]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    t, s = (A[:, 0] * d[:, 1] - A[:, 1] * d[:, 0]) / den, (A[:, 0] * u[1] - A[:, 1] * u[0]) / den
    return t[(t > 0) & (s >= -1e-9) & (s <= 1 + 1e-9)].max()


def rrect(hx, hz, r, n=10):
    return [(cx + r * math.cos(math.radians(a)), cz + r * math.sin(math.radians(a))) for cx, cz, a0 in
            ((hx - r, hz - r, 0), (r - hx, hz - r, 90), (r - hx, r - hz, 180), (hx - r, r - hz, 270)) for a in np.linspace(a0, a0 + 90, n)]


# rays evenly spread along the opening; even = ridge, odd = valley
P = np.array(OPENING + OPENING[:1])
s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
q = np.linspace(0, s[-1], N, endpoint=False)
IN = np.stack([np.interp(q, s, P[:, k]) for k in (0, 1)], 1)
RI = np.hypot(*IN.T)
A0 = np.unwrap(np.arctan2(IN[:, 1], IN[:, 0]))
B0 = np.linspace(A0[0], A0[0] + np.sign(A0[-1] - A0[0]) * 2 * np.pi, N, endpoint=False)
A1 = 0.35 * A0 + 0.65 * B0                                           # the cables fan out: outer end of every ray
U0, U1 = np.stack([np.cos(A0), np.sin(A0)], 1), np.stack([np.cos(A1), np.sin(A1)], 1)
RO = np.array([hit(OUTLINE, u) for u in U1])
OUTP, INP = U1 * RO[:, None], U0 * RI[:, None]
T = np.roll(OUTP, -1, 0) - np.roll(OUTP, 1, 0)
nrm = np.stack([T[:, 1], -T[:, 0]], 1) / np.hypot(*T.T)[:, None]
nrm *= np.sign(np.sum(nrm * U1, 1))[:, None]
CMP = OUTP - nrm * 14.0                                              # compression ring
SIDE = U1[:, 1] ** 2
YC = 45.0 + 11.5 * SIDE
YI = 57.0
EDGE = lambda f: ST + np.interp(f, [0, 0.33, 0.63, 0.75, 0.88, 1], [10, 13, 25, 29.6, 34.5, 38])  # noqa: E731
YE = EDGE(SIDE)
VAL = np.arange(N) % 2                                                # 1 on the valleys
L = lambda t: INP + (CMP - INP) * np.broadcast_to(t, N)[:, None]  # noqa: E731
YL = lambda t: YI + (YC - YI) * t  # noqa: E731

# ── The roof ───────────────────────────────────────────────────────────────────────────────────────────────────────
PR = [(0.0, 0.0), (0.075, 1.0), (0.5, 1.15), (0.90, 1.0), (1.0, 0.0)]
tone = PT * np.where(np.arange(N) % 2 == 0, 1.0, 0.955)[:, None]
for (t0, d0), (t1, d1) in zip(PR, PR[1:]):
    # ridges run straight from ring to ring; the valleys sink 3 m between them
    loop("tela", L(t0), YL(t0) - 3.0 * d0 * VAL + 0.4 * math.sin(math.pi * t0) * (1 - VAL), L(t1), YL(t1) - 3.0 * d1 * VAL + 0.4 * math.sin(math.pi * t1) * (1 - VAL), tone, "up")
    loop("tela", L(t0), YL(t0) - 4.6 + 0.4 * d0 * VAL + 2.6 * d0 * (1 - VAL), L(t1), YL(t1) - 4.6 + 0.4 * d1 * VAL + 2.6 * d1 * (1 - VAL),
         CREAM * np.where(np.arange(N) % 2 == 0, 1.0, 0.9)[:, None], "down")
for i in range(0, N, 2):                                             # drains at both ends of the valleys
    j = i + 1
    for t in (0.075, 0.90):
        c, u = L(t)[j], U1[j]
        v = np.array((-u[1], u[0]))
        y = YL(t)[j] if np.ndim(YL(t)) else YL(t)
        e = -1 if t > 0.5 else 1
        add("steel", [((c + v * 0.35)[0], y - 2.75, (c + v * 0.35)[1]), ((c - v * 0.35)[0], y - 2.75, (c - v * 0.35)[1]),
                      ((c + u * 3 * e)[0], y - 2.72, (c + u * 3 * e)[1])], (0.45, 0.44, 0.42), (0, 1, 0))
# inner ring: a white walkway, and the ribbed grey drum with the floodlights at its foot
W = INP - U0 * 4.0
loop("tela", W, YI + 0.3, INP, YI + 0.3, PT * 1.03, "up")
loop("tela", INP, YI - 0.2, INP, YI + 0.3, PT * 0.8, "out")
loop("steel", W, YI - 6.0, W, YI + 0.3, np.where((np.arange(N) % 2 == 0)[:, None], (0.52, 0.55, 0.57), (0.47, 0.50, 0.52)), "in")
loop("plaster", W + U0 * 0.4, YI - 7.2, W, YI - 6.0, (0.92, 0.91, 0.86), "in")
loop("steel", W + U0 * 0.4, YI - 7.2, INP, YI - 4.6, (0.42, 0.42, 0.42), "down")
# the flap outside the compression ring, its red gutter and its dark underside with the white ribs
loop("tela", CMP, YC, CMP + nrm * 0.8, YC + 0.35, PT * 1.03, "up")
prev = (CMP + nrm * 0.8, YC + 0.35)
for t in (0.4, 0.75, 1.0):
    cur = (CMP + nrm * 14.0 * t, YC - (YC - YE) * t ** 1.25 + (0.3 if t < 1 else 0) * (1 - 2 * VAL))
    loop("tela", *prev, *cur, PT * np.where(np.arange(N) % 2 == 0, 0.985, 0.955)[:, None], "up")
    prev = cur
loop("metal", OUTP, YE - 1.3, OUTP, YE + 0.05, RED, "out")
IN2 = CMP - nrm * 2.0
loop("steel", OUTP, YE - 1.3, CMP + nrm * 5, YC - (YC - YE) * 0.36 - 2.2, GREY * 1.15, "down")
loop("steel", CMP + nrm * 5, YC - (YC - YE) * 0.36 - 2.2, IN2, YC - 4.6, GREY, "down")
for i in range(0, N, 2):
    a, m, b = OUTP[i], (CMP + nrm * 5)[i], IN2[i]
    v = np.array((-nrm[i][1], nrm[i][0])) * 0.22
    ya, ym, yb = YE[i] - 1.36, YC[i] - (YC[i] - YE[i]) * 0.36 - 2.5, YC[i] - 4.9
    for (p0, y0), (p1, y1) in (((a, ya), (m, ym)), ((m, ym), (b, yb))):
        add("steel", [((p0 - v)[0], y0, (p0 - v)[1]), ((p0 + v)[0], y0, (p0 + v)[1]), ((p1 + v)[0], y1, (p1 + v)[1]), ((p1 - v)[0], y1, (p1 - v)[1])], CR, (0, -1, 0))

# ── The stands ─────────────────────────────────────────────────────────────────────────────────────────────────────
def aisles(ra, ya, rb, yb, step, c, w=0.7):
    """Stairs up a tier: narrow strips on some of the rays, just over the rows."""
    for i in range(1, N, step):
        v = np.array((-U1[i][1], U1[i][0])) * w
        p, q_ = U1[i] * ra[i], U1[i] * rb[i]
        add("hormigon", [((p - v)[0], ya[i], (p - v)[1]), ((p + v)[0], ya[i], (p + v)[1]), ((q_ + v)[0], yb[i], (q_ + v)[1]), ((q_ - v)[0], yb[i], (q_ - v)[1])], c, (0, 1, 0))


RP = np.array([hit(rrect(58.5, 40.5, 10.0), u) for u in U1])
BK = np.hypot(*CMP.T) - 5.0
H = np.minimum(YC - 9.5, 30.0 + 16.5 * SIDE)
V = lambda r: U1 * np.asarray(r)[:, None]  # noqa: E731
prev = None
for f0, f1, y0, y1, rows in ((0.0, 0.37, np.full(N, 1.2), np.full(N, 13.4), 7), (0.40, 0.55, np.full(N, 16.0), 16.0 + 0.24 * (H - 13), 3), (0.57, 1.0, 19.0 + 0.24 * (H - 13), H, 6)):
    ra, rb = RP + f0 * (BK - RP), RP + f1 * (BK - RP)
    if prev is None:
        loop("hierro", V(RP), 0.0, V(RP), y0, (0.10, 0.13, 0.24), "in")
    else:
        loop("hormigon", V(prev[0]), prev[1], V(ra), prev[1], CON * 0.8, "up")
        loop("glass", V(ra), prev[1], V(ra), y0 - 1.0, (0.13, 0.13, 0.14), "in")
        loop("plaster", V(ra), y0 - 1.0, V(ra), y0 + 0.2, CON * 0.95, "in")
    for k in range(rows):
        r0, r1 = ra + (rb - ra) * k / rows, ra + (rb - ra) * (k + 1) / rows
        a, b = y0 + (y1 - y0) * k / rows, y0 + (y1 - y0) * (k + 1) / rows
        c = SEAT * rng.uniform(0.94, 1.07, N)[:, None]
        if k == 2:
            c = np.where((np.arange(N) % 6 == 0)[:, None], SLIT * 0.8, c)       # the doors into each tier
        loop("plaster", V(r0), a, V(r1), b - 0.3 * (b - a), c, "up")
        loop("hormigon", V(r1), b - 0.3 * (b - a), V(r1), b, SEAT * 0.62, "in")
    aisles(ra, y0 + 0.75 * (y1 - y0) / rows, rb, y1 + 0.3, 2, CON * 0.95)
    prev = (rb, y1)
loop("hormigon", V(BK), H, V(BK + 0.6), H + 1.0, CON, "in")
loop("hormigon", V(BK + 0.6), H - 3.0, V(BK + 0.6), H + 1.0, CON, "out")
up("cesped", [(x, 0.0, z) for x, z in V(RP)], (0.24, 0.40, 0.17))
football(0.04)

# ── West: the crest of La Peineta, its raking beams and the blocks under it ────────────────────────────────────────
zo = lambda x, d: hit(OUTLINE, (x / math.hypot(x, 115), 115 / math.hypot(x, 115))) * 115 / math.hypot(x, 115) - d  # noqa: E731
X = [-92.5, -94, -94, -90, -80, -70, -58, -46, -32, -16]
Y = [5.5, 12.0, 16.5, 20.5, 24.2, 26.6, 28.9, 30.6, 32.0, 32.8]
CRV = [(x, y) for x, y in zip(X, Y)] + [(0, 33.0)] + [(-x, y) for x, y in zip(X[::-1], Y[::-1])]
Z = [zo(x, 7.5 + 5.0 * min(max((abs(x) - 78) / 12, 0), 1)) for x, _ in CRV]   # its feet stand on the low wall
C = np.array([(x, y + ST, z) for (x, y), z in zip(CRV, Z)])
G = np.gradient(C, axis=0)[:, :2]
G /= np.hypot(*G.T)[:, None]
DN = np.stack([G[:, 1], -G[:, 0], 0 * G[:, 0]], 1) * 3.0              # down, square to the curve
LOWR = C + DN
IND = np.stack([C[:, 0] * 0.86, np.full(len(C), 13.0 + ST), C[:, 2] - 23.0], 1)
IND[:, 1] = np.minimum(IND[:, 1], LOWR[:, 1] - 1.0)
bk = np.array((0, 0, -4.0))
for i in (0, len(C) - 1):
    add("hormigon", [C[i], LOWR[i], LOWR[i] + bk, C[i] + bk], CR * 0.8, (0, -1, 0))
for i in range(len(C) - 1):
    j = i + 1
    add("hormigon", [C[i], C[j], LOWR[j], LOWR[i]], CR * 1.04, (0, 0, 1))
    add("hormigon", [C[i], C[j], C[j] + bk, C[i] + bk], CR, (-DN[i][0], -DN[i][1], 0))
    add("hormigon", [LOWR[i], LOWR[j], LOWR[j] + bk, LOWR[i] + bk], CR * 0.8, (DN[i][0], DN[i][1], 0))
    a, b, c, d = LOWR[i] + bk, LOWR[j] + bk, IND[j], IND[i]
    m = 5
    for k in range(m):                                               # the stepped underside of the upper tier
        p, q_, r, t = a + (d - a) * k / m, b + (c - b) * k / m, b + (c - b) * (k + 1) / m, a + (d - a) * (k + 1) / m
        add("hormigon", [p, q_, r, t], GREY * (1.25 if k % 2 else 1.5), (0, -0.5, 1))
    if 0 < i:
        for f in (0.0, 0.45) if i < len(C) - 2 else (0.0,):          # pairs of raking beams
            p, q_ = a + (b - a) * f, d + (c - d) * f
            w = np.array((0.45, 0, 0)); o = np.array((0, -0.5, 1.0))
            add("hormigon", [p - w + o, p + w + o, q_ + w + o, q_ - w + o], CR, (0, -0.5, 1))
            for e in (-1, 1):
                add("hormigon", [p + e * w, p + e * w + o, q_ + e * w + o, q_ + e * w], CR * 0.75, (e, 0, 0))


def slits(a, b, y0, y1, rows, skip=()):
    """Rows of narrow horizontal slits, staggered, on the wall from a to b."""
    Lw = math.dist(a, b)
    with side(a, b):
        for r in range(rows):
            y = y0 + (r + 0.75) * (y1 - y0) / (rows + 0.4)
            for u in np.arange(-Lw / 2 + 1.6 + (r % 2) * 1.7, Lw / 2 - 1.4, 3.4):
                if not any(p <= u <= q_ and c <= y <= d for p, q_, c, d in skip):
                    rect("hierro", u - 0.75, u + 0.75, y - 0.16, y + 0.16, SLIT, 0.04)


def wall(a, b, y0, y1, c, rows, depth=0.0, holes=()):
    Lw = math.dist(a, b)
    with side(a, b):
        rect("hormigon", -Lw / 2, Lw / 2, y0, y1, c)
        if depth:
            add("lead", [(-Lw / 2, y1, 0), (Lw / 2, y1, 0), (Lw / 2, y1, -depth), (-Lw / 2, y1, -depth)], CON * 0.8, (0, 1, 0))
        for p, q_, c0, d in holes:
            rect("hierro", p, q_, c0, d, SLIT * 0.7, 0.06)
    slits(a, b, max(y0, ST) + 0.3, y1, rows, holes)


XB = [-82, -62, -40, -20, 0, 20, 40, 62, 82]
for i in range(8):
    x0, x1 = XB[i], XB[i + 1]
    far = i in (0, 7)
    h = ST + (15.5 if far else 20.0)
    a, b = (x0, zo(x0, 16.5 + 1.5 * far)), (x1, zo(x1, 16.5 + 1.5 * far))
    Lw = math.dist(a, b)
    doors = [(u - 1.6, u + 1.6, ST, ST + 3.0) for u in np.linspace(-Lw / 2 + 4, Lw / 2 - 4, 3)]
    if i in (1, 6):
        doors += [(-3, 0, h - 8, h - 3)]
    if far:
        doors += [(-2, 3, h - 6.5, h - 3)]
    wall(a, b, FND, h, CON * (0.97 if far else 1.0), 5 if far else 7, 14.0, doors)
    if i in (0, 1, 6, 7):                                            # the red stair landings
        with side(a, b):
            bx("metal", -6, 2, h - 9.4, h - 8.2, 0, 2.2, RED, "xXZyY")
for x in (-82, -62, 62, 82):                                         # returns of the blocks
    e = 1 if x > 0 else -1
    z = zo(x, 16.5)
    h = ST + (15.5 if abs(x) > 70 else 20.0)
    a, b = ((x, z), (x, z - 16)) if e > 0 else ((x, z - 16), (x, z))
    wall(a, b, FND, h, CON * 0.93, 5)

# ── The rest: a low wall with slits, taller blocks behind it under the roof ────────────────────────────────────────
YU = YC - (YC - YE) * 0.36 - 2.2
west = np.array([zi > 60 and abs(xi) < 86 for xi, zi in OUTP])
LWALL, BLK = OUTP - nrm * 9.0, OUTP - nrm * 15.0
for i in range(0, N, 2):
    j = (i + 2) % N
    if west[i] and west[j]:
        continue
    f = lambda Q_: (tuple(Q_[i]), tuple(Q_[j]))  # noqa: E731
    pa, pb = f(LWALL)
    if (pb[0] - pa[0]) * (pa[1] + pb[1]) - (pb[1] - pa[1]) * (pa[0] + pb[0]) < 0:
        f = lambda Q_: (tuple(Q_[j]), tuple(Q_[i]))  # noqa: E731
        pa, pb = pb, pa
    qa, qb = f(BLK)
    Lw = math.dist(pa, pb)
    k = (i // 2) % 6
    wall(pa, pb, FND, ST + 6.6, CON * 0.98, 3, 10.5, [(-2.2, -0.4, ST, ST + 3.1), (0.4, 2.2, ST, ST + 3.1)] if k in (1, 4) else ())
    top = min(YU[i], YU[j]) + 0.5
    if k != 3:
        wall(qa, qb, ST + 6.0, min(top, ST + 21.0), CON * 0.92, 3, 0)
    else:                                                            # open gaps between the blocks
        with side(qa, qb):
            h_, y_ = math.dist(qa, qb) / 2, min(top, ST + 21.0)
            rect("hierro", -h_, h_, ST + 6.0, y_, GREY * 0.8, -4.0)
            for e in (-1, 1):
                add("hierro", [(e * h_, ST + 6.0, 0), (e * h_, ST + 6.0, -4), (e * h_, y_, -4), (e * h_, y_, 0)], GREY, (-e, 0, 0))
loop("hormigon", BLK, np.minimum(YU, ST + 21.0) - 0.2, V(BK + 0.6), H - 3.0, GREY * 1.2, "down")
save("Q1369687", vary=0.05, look={"tela": {"roughness": 0.6}, "glass": {"roughness": 0.3}})
