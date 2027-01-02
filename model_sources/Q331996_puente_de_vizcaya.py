"""
Puente de Vizcaya (Q331996), Portugalete and Getxo — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The oldest transporter bridge in the world (1893): two pairs of iron towers of 61 m, the beam hung 45 m over the estuary from its
cables, and the gondola that carries cars and people across.

Plan: OpenStreetMap ways 560520765 and 27447931. Heights: OpenStreetMap and IGN lidar. Axes: the beam runs along X, +Z looks up the river (145.7°).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q331996"
K.meta(Q, "Puente de Vizcaya", 43.3232176, -3.0171417, 145.7, "https://www.openstreetmap.org/way/560520765 (middle of the beam)",
       [("Alberto de Palacio", 1939), ("Ferdinand Arnodin", 1924)], 1893,
       [("OpenStreetMap way 560520765 and the outlines of its towers (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/560520765"),
        ("Puente de Vizcaya — Wikipedia (es)", "https://es.wikipedia.org/wiki/Puente_de_Vizcaya")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. The lattice of the towers and the beam is drawn with fewer bars than the real one. Uncertain: where the back stays are anchored in the streets behind.",
       keep=True, ground_at=[-84, 0], ground_fit=False, seat_skip="only its towers touch the ground, on both quays: it stands as it is")
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
RED = np.array((0.47, 0.17, 0.14))
ST = np.array((0.72, 0.67, 0.58))
M = "hierro"


def bar(a, b, r=0.16):
    A.limb(M, a, b, r, r, RED, 3)


def lattice(P, Y, sub=1, r=0.13, R=0.34):
    """Four legs through the plans P at the levels Y, with crosses on every face."""
    for k in range(len(Y) - 1):
        for i in range(4):
            a, b = P[k][i], P[k + 1][i]
            bar((a[0], Y[k], a[1]), (b[0], Y[k + 1], b[1]), R)
            c, d = P[k][(i + 1) % 4], P[k + 1][(i + 1) % 4]
            bar((a[0], Y[k], a[1]), (d[0], Y[k + 1], d[1]), r)
            bar((c[0], Y[k], c[1]), (b[0], Y[k + 1], b[1]), r)
            bar((b[0], Y[k + 1], b[1]), (d[0], Y[k + 1], d[1]), r)


DY = 45.0
TOP = 61.0
LV = [3.0, 10.5, 18, 25.5, 33, 39.5, 45, 50, 55, 59.5]
for s in (-1, 1):
    tops = []
    for t in (-1, 1):
        cx, cz = s * 79.5, t * 7.0
        g = min(K.gy(cx + a, cz + b) for a in (-2.8, 2.8) for b in (-2.8, 2.8))
        A.bx("sillares", cx - 2.9, cx + 2.9, g - 4, 3.0, cz - 2.9, cz + 2.9, ST, "xXzZY")
        PL = []
        for y in LV:
            k = (y - 3.0) / (TOP - 3.0)
            h = 2.3 * (1 - k) + 0.75 * k
            z = cz - t * 1.6 * k
            PL.append([(cx - h, z - h), (cx + h, z - h), (cx + h, z + h), (cx - h, z + h)])
        lattice(PL, LV)
        z = cz - t * 1.6
        A.bx(M, cx - 1.3, cx + 1.3, 59.5, 60.3, z - 1.3, z + 1.3, RED, "xXzZYy")
        A.lat(M, [(0.9, 60.3), (0.5, 61.2), (0.55, 61.5), (0.0, 63.2)], RED, 8, cx, z)
        tops.append(z)
        for a, b in ((-3, -28), (3, -26)):                    # the stays back to the streets
            pass
        g2 = K.gy(s * 150, t * 9)
        bar((cx, 60, z), (s * 150, g2 + 0.5, t * 9.0), 0.13)
        bar((cx, 60, z + t * 0.5), (s * 149, g2 + 0.5, t * 10.0), 0.13)
        A.bx("sillares", s * 150 - 2, s * 150 + 2, g2 - 2, g2 + 2.0, t * 9.5 - 1.6, t * 9.5 + 1.6, ST, "xXzZY")
    for y0, y1 in ((18, 25.5), (45, 50), (55, 59.5)):         # the frames that tie each pair
        k0, k1 = [(y - 3.0) / (TOP - 3.0) for y in (y0, y1)]
        z0, z1 = [7.0 - 1.6 * k - (2.3 * (1 - k) + 0.75 * k) for k in (k0, k1)]
        for x in (s * 79.5 - 0.9, s * 79.5 + 0.9):
            bar((x, y0, -z0), (x, y0, z0)), bar((x, y1, -z1), (x, y1, z1))
            bar((x, y0, -z0), (x, y1, z1), 0.12), bar((x, y0, z0), (x, y1, -z1), 0.12)

# ── The beam: two trusses, the walk on top and its glass shelter ──────────────
N, X = 36, 78.0
xs = np.linspace(-X, X, N + 1)
for z in (-3.6, 3.6):
    for y in (DY - 3.2, DY):
        A.bx(M, -X, X, y - 0.22, y + 0.22, z - 0.2, z + 0.2, RED, "zZYy")
    for i, x in enumerate(xs):
        bar((x, DY - 3.2, z), (x, DY, z), 0.1)
        if i < N:
            bar((x, DY - 3.2 if i % 2 else DY, z), (xs[i + 1], DY if i % 2 else DY - 3.2, z), 0.1)
    A.add(M, [(-X, DY + 1.2, z), (X, DY + 1.2, z), (X, DY + 1.3, z), (-X, DY + 1.3, z)], RED, (0, 0, np.sign(z)))
for i, x in enumerate(xs):
    bar((x, DY - 3.2, -3.6), (x, DY - 3.2, 3.6), 0.1)
    if i < N:
        bar((x, DY - 3.2, -3.6 if i % 2 else 3.6), (xs[i + 1], DY - 3.2, 3.6 if i % 2 else -3.6), 0.1)
A.bx("madera", -X, X, DY - 0.1, DY + 0.12, -1.8, 1.8, (0.50, 0.40, 0.31), "YyzZ")
for i in range(0, N + 1, 3):
    for s in (-1, 1):
        bar((xs[i], DY, s * 1.8), (xs[i], DY + 2.6, s * 1.5), 0.06)
for s in (-1, 1):
    A.up(M, [(-X, DY + 2.5, s * 1.9), (X, DY + 2.5, s * 1.9), (X, DY + 3.1, 0), (-X, DY + 3.1, 0)], RED * 1.15)
    A.add(M, [(-X, DY + 2.48, s * 1.9), (X, DY + 2.48, s * 1.9), (X, DY + 3.08, 0), (-X, DY + 3.08, 0)], RED * 0.8, (0, -1, 0))

# ── The cables: the parabola in the middle, straight stays near the towers ────
for s in (-1, 1):
    Z = lambda x: s * (3.6 + 1.9 * (abs(x) / 79.5) ** 2)
    f = lambda x: 47.5 + 13.0 * (x / 79.5) ** 2
    u = np.linspace(-79.5, 79.5, 25)
    for o in (0.0, 0.45):
        for a, b in zip(u, u[1:]):
            bar((a, f(a) + o, Z(a)), (b, f(b) + o, Z(b)), 0.10)
    for x in np.linspace(-44, 44, 23):
        bar((x, DY, s * 3.6), (x, f(x), Z(x)), 0.05)
    for e in (-1, 1):
        for x in (72, 66, 60, 54, 48):
            bar((e * x, DY, s * 3.6), (e * 79.5, 60, s * 5.4), 0.07)

# ── The gondola ───────────────────────────────────────────────────────────────
GX, GY = -36.0, 0.6
A.bx(M, GX - 9, GX + 9, DY - 4.3, DY - 3.7, -3.9, 3.9, RED * 0.8, "xXzZYy")
A.bx(M, GX - 12.5, GX + 12.5, GY - 0.9, GY, -8.0, 8.0, (0.30, 0.31, 0.33), "xXzZy")
A.up("asfalto", [(GX - 12.5, GY, -3.4), (GX + 12.5, GY, -3.4), (GX + 12.5, GY, 3.4), (GX - 12.5, GY, 3.4)], (0.36, 0.36, 0.37))
RW = np.array((0.84, 0.82, 0.78))
for s in (-1, 1):
    A.up("losas", [(GX - 12.5, GY + 0.02, s * 3.4), (GX + 12.5, GY + 0.02, s * 3.4), (GX + 12.5, GY + 0.02, s * 8), (GX - 12.5, GY + 0.02, s * 8)], K.PAVE * 0.8)
    A.bx("plaster", GX - 10.5, GX + 10.5, GY, GY + 1.1, s * 5.9 - 1.7, s * 5.9 + 1.7, (0.62, 0.14, 0.13), "xXzZ")
    A.bx("glass", GX - 10.5, GX + 10.5, GY + 1.1, GY + 2.3, s * 5.9 - 1.68, s * 5.9 + 1.68, (0.28, 0.33, 0.37), "xXzZ")
    A.bx("plaster", GX - 10.9, GX + 10.9, GY + 2.3, GY + 2.7, s * 5.9 - 2.0, s * 5.9 + 2.0, RW, "xXzZYy")
    for x in np.linspace(-10.5, 10.5, 8):
        A.bx("plaster", GX + x - 0.1, GX + x + 0.1, GY + 1.1, GY + 2.3, s * 5.9 - 1.72, s * 5.9 + 1.72, RW, "zZ")
    for x in (-8, 0, 8):
        for e in (-3, 3):
            bar((GX + x, GY + 2.6, s * 3.9), (GX + x + e, DY - 4.2, s * 3.5), 0.045)
for x, c in ((-7, (0.75, 0.75, 0.77)), (-1, (0.18, 0.27, 0.45)), (5.5, (0.62, 0.15, 0.13))):   # cars
    A.bx("plaster", GX + x - 2.1, GX + x + 2.1, GY + 0.25, GY + 0.95, -2.4, -0.7, c, "xXzZY")
    A.bx("glass", GX + x - 1.2, GX + x + 1.3, GY + 0.95, GY + 1.5, -2.3, -0.8, (0.2, 0.23, 0.26), "xXzZY")

# ── The landings on both quays ────────────────────────────────────────────────
for s in (-1, 1):
    for z0, z1 in ((-29, -12), (12, 29)):
        g = min(K.gy(s * 76, z0), K.gy(s * 76, z1))
        A.bx("sillares", *sorted((s * 77, s * 71)), -6, 0.5, z0, z1, ST, "xXzZY")
        A.bx("plaster", *sorted((s * 76, s * 72)), 0.5, 3.2, z0 + 0.5, z1 - 0.5, RW, "xXzZY")
        A.bx("glass", *sorted((s * 76.05, s * 71.95)), 1.3, 2.6, z0 + 1.5, z1 - 1.5, (0.28, 0.33, 0.37), "xXzZ")
A.save(Q, footprint=K.rc(-83, 83, -10.5, 10.5))
