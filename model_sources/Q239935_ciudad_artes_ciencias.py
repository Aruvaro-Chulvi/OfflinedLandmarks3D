"""
Ciudad de las Artes y las Ciencias, Valencia (Q239935) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
Santiago Calatrava's white city in the old bed of the Turia: the Palau de les Arts under its feather, the eye of L'Hemisfèric in its pool, the
Science Museum, the arches of L'Umbracle, the Ágora and the Assut de l'Or bridge.

Plan: OpenStreetMap and the IGN orthophoto. Heights: IGN lidar. Axes: +Z = south-west (221°), along the old river +X.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q239935"
K.meta(Q, "Ciudad de las Artes y las Ciencias", 39.456149, -0.352339, 221, "https://www.openstreetmap.org/?mlat=39.45615&mlon=-0.35234", [("Santiago Calatrava", None), ("Félix Candela", 1997)], 2009,
       [("OpenStreetMap ways 23433774, 37523471 and 23433784 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/23433774"), ("IGN orthophoto and lidar (PNOA, CC BY 4.0 scne.es)", "https://pnoa.ign.es/"),
        ("Ciudad de las Artes y las Ciencias — Wikipedia (es)", "https://es.wikipedia.org/wiki/Ciudad_de_las_Artes_y_las_Ciencias")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The Oceanogràfic is not included.", keep=True, ground_at=[0, 0], seat_steps=False,
       status="protected", note="Modern work permanently placed on a public way (Spain, art. 35.2 LPI).")
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
WH, W2, GL, GD = np.array((0.95, 0.95, 0.93)), np.array((0.84, 0.85, 0.85)), np.array((0.46, 0.60, 0.64)), np.array((0.20, 0.28, 0.36))
WA, PV, BL = np.array((0.36, 0.66, 0.70)), np.array((0.86, 0.85, 0.82)), np.array((0.17, 0.27, 0.45))
P, WL = "encalado", 1.3


def pool(x0, x1, z0, z1, y=WL, holes=()):
    R = K.rc(x0, x1, z0, z1)
    A.deck("water", R, y, WA, holes=holes)
    for a, b, L in A.sides(R):
        with A.side(a, b):
            A.bx(P, -L / 2 - 0.8, L / 2 + 0.8, y - 2.5, y + 0.35, 0, 0.8, WH, "xXZY")
            A.rect(P, -L / 2, L / 2, y - 0.2, y + 0.35, WH, 0.0)
        with A.side(b, a):
            A.rect(P, -L / 2, L / 2, y - 0.2, y + 0.35, WH, 0.0)


# ── L'Hemisfèric: the eye ─────────────────────────────────────────────────────
CX, CZ, HL, HW, HH = -139.0, 42.3, 51.0, 23.5, 20.5
pool(-214, -50, -22, 102)
US = np.linspace(-1, 1, 25)


def eye(u, t, k=1.0):
    w = HW * (1 - abs(u) ** 2.1) * k
    return (CX + HL * u, WL + 0.2 + HH * (1 - abs(u) ** 2.4) * k * np.sin(t) ** 0.85, CZ + w * np.cos(t))


CEN = (CX, 0, CZ)
K.skin(P, [[eye(u, t) for t in np.linspace(0.96, 2.18, 8)] for u in US], WH, CEN, True, W2)                       # the lid
for s in (1, -1):
    for i, u in enumerate(np.linspace(-0.93, 0.93, 38)):
        q = [eye(u, np.pi / 2 - s * a) for a in (0.60, 1.0, 1.35, np.pi / 2)]
        for a, b in zip(q, q[1:]):
            A.limb(P, a, b, 0.24, 0.24, WH, 4)
K.skin("glass", [[eye(u, t, 0.97) for t in np.linspace(0.02, 0.98, 4)] for u in US], GL, CEN)                      # closed side
A.lat(P, [(0, -1.0), (9.5, -1.0), (11.5, 3.0), (11.8, 6.5), (10.4, 11.0), (7.0, 14.6), (3.0, 16.3), (0, 16.6)], WH, 20, CX, CZ, WL)   # the sphere
A.deck(P, [eye(u, 0.0)[::2] for u in US[1:-1]] + [eye(u, np.pi)[::2] for u in US[1:-1][::-1]], WL + 0.25, PV)
for s in (-1, 1):
    A.limb(P, (CX + s * 47, WL + 2.0, CZ), (CX + s * 62, WL + 0.3, CZ), 1.1, 0.5, WH, 6)
    A.bx(P, *sorted((CX + s * 46, CX + s * 92)), WL - 0.5, WL + 0.35, CZ - 3, CZ + 3, WH)

# ── The Science Museum ────────────────────────────────────────────────────────
X0, X1, NB = -33.0, 171.0, 14
B = (X1 - X0) / NB
pool(-60, 176, -62, -46, 0.6) if False else None
PN = [(-58.0, -2.0), (-57.0, 9.0), (-53.0, 21.0), (-47.5, 32.0), (-41.0, 42.0), (-33.5, 50.0), (-27.0, 53.0)]
for (z0, y0), (z1, y1) in zip(PN, PN[1:]):                    # the cascade of glass to the gardens
    n = (0, z1 - z0, -(y1 - y0))
    A.add("glass", [(X0, y0, z0), (X1, y0, z0), (X1, y1, z1), (X0, y1, z1)], GL, n)
    for i in range(2 * NB + 1):
        x = X0 + B * i / 2
        A.limb(P, (x, y0, z0 - 0.2), (x, y1, z1 - 0.2), 0.42 if i % 2 == 0 else 0.2, 0.42 if i % 2 == 0 else 0.2, WH, 4)
    A.limb(P, (X0, y1, z1 - 0.2), (X1, y1, z1 - 0.2), 0.22, 0.22, WH, 4)
for i in range(NB):                                           # the folded roof
    a, b = X0 + B * i, X0 + B * (i + 1)
    m = (a + b) / 2
    R0, R1 = [(a, 52.6, -27), (a, 44.0, 0), (a, 32.0, 25)], [(b, 52.6, -27), (b, 44.0, 0), (b, 32.0, 25)]
    C0 = [(m, 54.6, -28.5), (m, 47.4, 0), (m, 36.4, 27.5)]
    for k in range(2):
        for E, s in ((R0, -1), (R1, 1)):
            A.add(P, [E[k], E[k + 1], C0[k + 1], C0[k]], WH * (1.0 if s > 0 else 0.93), (s, 2, 0.3))
    for E in (R0, R1):
        A.add(P, [E[2], C0[2], (m, 30.0, 26), (E[2][0], 29.0, 25)], WH, (0, 0.2, 1))
    A.add(P, [R0[0], C0[0], R1[0]], WH, (0, 0.3, -1))
for i in range(NB + 1):                                       # the white trees of the south side
    x = X0 + B * i
    A.limb(P, (x, -1.5, 44.5), (x, 17.0, 41.5), 1.1, 0.75, WH, 6)
    A.limb(P, (x, 17.0, 41.5), (x, 31.5, 25.0), 0.75, 0.55, WH, 5)
    for s in (-1, 1):
        if 0 <= i + s <= NB:
            A.limb(P, (x, 11.5, 42.4), (x + s * B / 2, 24.0, 34.0), 0.45, 0.3, WH, 4)
            A.limb(P, (x + s * B / 2, 24.0, 34.0), (x + s * B / 4, 31.0, 25.5), 0.3, 0.25, WH, 4)
A.add("glass", [(X0, 17.6, 40.0), (X1, 17.6, 40.0), (X1, 31.0, 24.6), (X0, 31.0, 24.6)], GL, (0, 1, 1))
with A.side((X0, 40.0), (X1, 40.0)):
    L = X1 - X0
    A.rect("glass", -L / 2, L / 2, -1.5, 17.6, GL * 0.8)
    for y in (4.6, 9.4, 14.0):
        A.bx(P, -L / 2, L / 2, y, y + 0.5, 0, 0.5, WH, "ZYy")
    A.bx(P, -L / 2 - 3, L / 2 + 3, 17.2, 18.0, -1.0, 7.0, WH, "xXZYyz")
for s, x in ((-1, X0), (1, X1)):                              # the end walls and their leaning braces
    with A.at(0):
        E = [(z, y) for z, y in PN] + [(0, 46.0), (25, 33.0), (40, 18.0), (40, -1.5)]
        c = (x, np.mean([y for _, y in E]), np.mean([z for z, _ in E]))
        for a, b in zip(E, E[1:] + E[:1]):
            A.add(P, [(x, a[1], a[0]), (x, b[1], b[0]), c], W2, (s, 0, 0))
    for k, z in enumerate(np.linspace(-50, 34, 8)):
        y = np.interp(z, [p[0] for p in PN] + [0, 25, 40], [p[1] for p in PN] + [46, 33, 18]) - 1
        A.limb(P, (x + s * 0.6, y, z), (x + s * 17.0, -1.5, z - 5), 0.8, 0.9, WH, 5)
        A.limb(P, (x + s * 17.0, -1.5, z - 5), (x + s * 0.6, y * 0.45, z + 6), 0.5, 0.4, WH, 4)
        A.limb(P, (x + s * 0.5, -1.5, z), (x + s * 0.5, y, z), 0.5, 0.4, WH, 4)
A.deck("losas", K.rc(X0 - 18, X1 + 20, 40, 102), 1.3, PV)
for a, b, L in A.sides(K.rc(X0 - 18, X1 + 20, 40, 102)):
    with A.side(a, b):
        A.rect(P, -L / 2, L / 2, -2.5, 1.3, WH)

# ── L'Umbracle ────────────────────────────────────────────────────────────────
Z0, Z1, YB, YT = 122.0, 165.0, 7.4, 23.0
with A.side((-235, 115.0), (212, 115.0)):                     # the long wall of the promenade towards the pools
    pass
with A.side((212, 114.0), (-235, 114.0)):
    A.wall(P, -223.5, 223.5, -2.0, 8.4, WH, 0)
    for i in range(74):
        u = -219.5 + 6.0 * i
        q = A.op(u, 4.4, 0.6, 3.6, 2.2)
        A.flat("glass", A.shape(q, n=3), GD, 0.05)
    A.bx(P, -223.5, 223.5, 8.4, 9.4, -0.5, 0.3, WH, "zZY")
def para(t):
    return YB + (YT - YB) * (1 - t * t)
TS = np.linspace(-1, 1, 11)
ZM, ZH = (Z0 + Z1) / 2, (Z1 - Z0) / 2
for i in range(55):
    x = -166 + 268 * i / 54
    pts = [(x, para(t), ZM + ZH * t) for t in TS]
    for a, b in zip(pts, pts[1:]):
        A.limb(P, a, b, 0.24, 0.24, WH, 4)
    if i < 54:
        for a, b in zip(pts[2:-2], pts[3:-2]):
            A.limb(P, (a[0] + 2.48, a[1] - 0.5, a[2]), (b[0] + 2.48, b[1] - 0.5, b[2]), 0.13, 0.13, WH, 3)
for t in (-0.8, -0.45, 0, 0.45, 0.8):
    A.limb(P, (-166, para(t) - 0.2, ZM + ZH * t), (102, para(t) - 0.2, ZM + ZH * t), 0.2, 0.2, WH, 4)
for i, x in enumerate(np.linspace(-160, 96, 26)):
    z = ZM + (9 if i % 2 else -9)
    A.leafy(x, z, K.gy(x, z), 6.5 + (i * 7 % 5) * 0.6, 2.6, (0.30, 0.45, 0.22), seed=i, n=9)

# ── The Palau de les Arts ─────────────────────────────────────────────────────
PX, PZ, PL, PW, PH = -371.0, 43.0, 84.0, 44.0, 66.0
pool(-440, -300, -6, 92)


def hull(u, t, k=1.0, lift=0.0):
    a = abs(u)
    w = PW * (1 - a ** 2.0) ** 0.85 * k
    top = (PH - 26 * a ** 2.2) * k
    bot = WL + 24 * max(0.0, a - 0.45) ** 1.3
    s = np.sin(t)
    return (PX + PL * u, bot + (top - bot) * s ** 0.72 + lift, PZ + w * np.sign(np.cos(t)) * abs(np.cos(t)) ** 0.8)


UU = np.linspace(-0.985, 0.985, 25)
CP = lambda m: (m[0] * 0.55 + PX * 0.45, 8, PZ)
K.skin("glass", [[hull(u, t, 0.93) for t in np.linspace(0.0, np.pi, 15)] for u in UU], GD, CP)
for s in (1, -1):                                             # the two shells, cut in long curved openings
    for (a0, a1, e) in ((0.02, 0.30, 1.0), (0.62, 1.16, 0.98)):
        G = []
        for u in UU * e:
            k = 1 - 0.55 * abs(u) ** 2
            lo, hi = (a0, a1 * k + 0.02) if a0 < 0.1 else (a0 * (1 - 0.55 * abs(u) ** 1.5), a1 + 0.12 * abs(u))
            G.append([hull(u, (np.pi / 2 - s * (np.pi / 2 - t))) for t in np.linspace(lo, max(hi, lo + 0.05), 6)])
        K.skin(P, G, WH, CP, True, W2)
for y, k in ((14, 0.9), (21, 0.95), (28, 0.97), (35, 0.96)):  # the hanging terraces in the openings
    for s in (-1, 1):
        for u0, u1 in zip(np.linspace(-0.7, 0.7, 13), np.linspace(-0.7, 0.7, 13)[1:]):
            a, b = (PZ + s * PW * (1 - u * u) ** 0.85 * k * 0.98 for u in (u0, u1))
            A.add(P, [(PX + PL * u0, y, a), (PX + PL * u1, y, b), (PX + PL * u1, y + 1.1, b), (PX + PL * u0, y + 1.1, a)], WH, (0, 0, s))
            A.add(P, [(PX + PL * u0, y + 1.1, a), (PX + PL * u1, y + 1.1, b), (PX + PL * u1, y + 1.1, b - 3 * s), (PX + PL * u0, y + 1.1, a - 3 * s)], PV, (0, 1, 0))
F = np.array([(-474, 5.0), (-468, 17), (-460, 29), (-449, 41), (-436, 51), (-420, 59.5), (-402, 65.5), (-384, 69.0), (-366, 70.2), (-348, 69.0), (-331, 65.4), (-316, 60), (-303, 53), (-292, 45), (-284, 37.5)])
WD = [2.5, 3.6, 4.6, 5.6, 6.4, 7.0, 7.4, 7.6, 7.4, 7.0, 6.2, 5.2, 4.0, 2.6, 0.4]
for i in range(len(F) - 1):                                   # the feather
    (x0, y0), (x1, y1) = F[i], F[i + 1]
    w0, w1 = WD[i], WD[i + 1]
    n = np.array((-(y1 - y0), x1 - x0)); n = n / np.hypot(*n)
    T0, T1 = 1.0 + 1.6 * np.sin(np.pi * i / 14), 1.0 + 1.6 * np.sin(np.pi * (i + 1) / 14)
    a, b = (x0 + n[0] * T0, y0 + n[1] * T0), (x1 + n[0] * T1, y1 + n[1] * T1)
    for s in (-1, 1):
        A.add(P, [(a[0], a[1], PZ), (b[0], b[1], PZ), (x1, y1 + 0.4, PZ + s * w1), (x0, y0 + 0.4, PZ + s * w0)], WH, (n[0], n[1], 0.25 * s))
        A.add(P, [(x0, y0, PZ), (x1, y1, PZ), (x1, y1 + 0.4, PZ + s * w1), (x0, y0 + 0.4, PZ + s * w0)], W2, (-n[0], -n[1], 0.1 * s))
A.bx(P, -478, -470, -1, 6.0, PZ - 4, PZ + 4, WH, "xXzZY")

# ── The Ágora ─────────────────────────────────────────────────────────────────
GX, GZ, GL2, GW, GH = 331.0, 39.5, 52.5, 33.5, 66.0


def agora(v, t, k=1.0):
    a = abs(v)
    w = GW * (1 - a ** 2.1) * k
    c = np.cos(t)
    return (GX + w * np.sign(c) * abs(c) ** 0.9, 2.0 + (GH - 24 * a ** 2.4) * k * np.sin(t) ** 0.95 * (1 - 0.15 * a ** 6), GZ + GL2 * v)


VV = np.linspace(-0.99, 0.99, 21)
CA = lambda m: (GX, 5, m[2] * 0.5 + GZ * 0.5)
K.skin("glass", [[agora(v, t, 0.985) for t in np.linspace(0.0, np.pi, 15)] for v in VV], BL, CA)
for v in np.linspace(-0.94, 0.94, 49):
    for s in (1, -1):
        q = [agora(v, np.pi / 2 - s * a) for a in (0.22, 0.6, 0.95, 1.25, np.pi / 2)]
        for a, b in zip(q, q[1:]):
            A.limb(P, a, b, 0.20, 0.26, WH, 3)
K.skin(P, [[agora(v, t, 1.01) for t in np.linspace(np.pi / 2 - 0.24, np.pi / 2 + 0.24, 4)] for v in VV], WH, CA, True)
pool(290, 376, 97, 150, 2.4)
A.deck("losas", K.rc(284, 380, -24, 96), 2.35, PV) if False else None

# ── The Assut de l'Or bridge ──────────────────────────────────────────────────
ax = [(289, -208), (284, -170), (278, -120), (273, -70), (268, -20), (262, 30), (256, 75), (250, 112), (246, 138)]
yd = [max(K.gy(x, z) + 0.35, v) for (x, z), v in zip(ax, (4.3, 5.6, 7.2, 8.8, 10.0, 10.2, 9.4, 7.6, 5.6))]
for i in range(len(ax) - 1):
    (x0, z0), (x1, z1), y0, y1 = ax[i], ax[i + 1], yd[i], yd[i + 1]
    for o0, o1, c, m, dy in ((-17, -13.5, PV, P, 0.25), (-13.5, -3, (0.36, 0.36, 0.38), "asfalto", 0), (-3, 3, WH, P, 0.35), (3, 13.5, (0.36, 0.36, 0.38), "asfalto", 0), (13.5, 17, PV, P, 0.25)):
        A.add(m, [(x0 + o0, y0 + dy, z0), (x0 + o1, y0 + dy, z0), (x1 + o1, y1 + dy, z1), (x1 + o0, y1 + dy, z1)], c, (0, 1, 0))
    for s in (-17, 17):
        A.add(P, [(x0 + s, y0 - 2.6, z0), (x0 + s, y0 + 1.3, z0), (x1 + s, y1 + 1.3, z1), (x1 + s, y1 - 2.6, z1)], WH, (s, 0, 0))
        A.add(P, [(x0 + s, y0 + 0.25, z0), (x0 + s, y0 + 1.3, z0), (x1 + s, y1 + 1.3, z1), (x1 + s, y1 + 0.25, z1)], WH, (-s, 0, 0))
    A.add(P, [(x0 - 17, y0 - 2.6, z0), (x0 + 17, y0 - 2.6, z0), (x1 + 17, y1 - 2.6, z1), (x1 - 17, y1 - 2.6, z1)], W2, (0, -1, 0))
MZ, MY, MR = [92, 94, 98, 104, 112, 121, 131], [4, 30, 55, 78, 99, 114, 125], [2.9, 2.6, 2.3, 2.0, 1.6, 1.2, 0.8]
mx = lambda z: np.interp(z, [p[1] for p in ax], [p[0] for p in ax])
for i in range(6):
    A.limb(P, (mx(92), MY[i], MZ[i]), (mx(92), MY[i + 1], MZ[i + 1]), MR[i], MR[i + 1], WH, 8)
for i in range(24):
    f = i / 23
    y = 36 + 86 * f
    z = np.interp(y, MY, MZ)
    e = 66 - 122 * f
    A.limb("hierro", (mx(92), y, z), (mx(e), np.interp(e, [p[1] for p in ax], yd) + 0.3, e), 0.10, 0.10, (0.90, 0.90, 0.90), 3)
for i in range(6):
    y = 84 + 39 * i / 5
    for s in (-1, 1):
        A.limb("hierro", (mx(92), y, np.interp(y, MY, MZ)), (mx(136) + s * 13, 6.5, 137), 0.14, 0.14, (0.90, 0.90, 0.90), 3)
A.save(Q, footprint=[(-480, 36), (-442, -8), (-298, -8), (-282, 40), (-218, 40), (-216, -24), (-52, -26), (-36, -62), (190, -62), (192, 38), (250, 36), (270, -20), (278, -70), (300, -70), (286, 30), (330, -16), (368, 30), (378, 96), (378, 152), (288, 152), (286, 96), (270, 60), (262, 138), (232, 138), (236, 104), (214, 104), (212, 116), (104, 120), (104, 167), (-169, 167), (-170, 118), (-236, 116), (-216, 104), (-300, 94), (-440, 94)], freq=0.01, vary=0.03)
