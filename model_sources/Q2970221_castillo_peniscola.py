"""
Castillo de Peñíscola (Q2970221) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The castle of the Templars and of Pope Luna on its rock over the sea: the long stone-vaulted halls, the parade terrace, the towers over the cliff,
the hermitage beside it and the lighthouse.

Plan: traced on the IGN orthophoto and OpenStreetMap ways 558642524 and 558642525. Heights: IGN lidar. Axes: +Z south, +X east.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2970221"
K.meta(Q, "Castillo de Peñíscola", 40.3588, 0.407926, 180, "https://www.openstreetmap.org/?mlat=40.3588&mlon=0.407926", [], 1307,
       [("IGN orthophoto and lidar (PNOA, CC BY 4.0 scne.es)", "https://pnoa.ign.es/"), ("OpenStreetMap ways 558642524 and 558642525 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/way/558642525"),
        ("Castillo de Peñíscola — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Pe%C3%B1%C3%ADscola")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0])
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT, WH = np.array((0.80, 0.72, 0.58)), np.array((0.87, 0.80, 0.67)), np.array((0.93, 0.92, 0.88))
M, MER = "sillares", (1.1, 0.95, 0.8)


def g0(R):
    return min(K.gy(*p) for p in R) - 1.5


def hall(a, b, w, y, n):
    """One of the great halls: smooth walls, merlons, and the striped stone back of its barrel vault."""
    L = np.hypot(b[0] - a[0], b[1] - a[1])
    with A.side(a, b):
        for i in range(n):                                    # ribs of the roof
            u0, u1 = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n
            q = 0.72 * (u1 - u0)
            A.add("losas", [(u0, y + 0.6, -0.6), (u0 + q, y + 0.6, -0.6), (u0 + q, y + 1.5, -w / 2), (u0, y + 1.5, -w / 2)], LT * 0.93, (0, 1, 0.2))
            A.add("losas", [(u0, y + 1.5, -w / 2), (u0 + q, y + 1.5, -w / 2), (u0 + q, y + 0.6, -w + 0.6), (u0, y + 0.6, -w + 0.6)], LT * 0.93, (0, 1, -0.2))
            A.add("losas", [(u0 + q, y + 0.35, -0.6), (u1, y + 0.35, -0.6), (u1, y + 1.2, -w / 2), (u0 + q, y + 1.2, -w / 2)], ST * 0.72, (0, 1, 0.2))
            A.add("losas", [(u0 + q, y + 1.2, -w / 2), (u1, y + 1.2, -w / 2), (u1, y + 0.35, -w + 0.6), (u0 + q, y + 0.35, -w + 0.6)], ST * 0.72, (0, 1, -0.2))


def body(R, y, wins=(), merl=MER, bands=()):
    K.tower(R, y, ST, M, merl=merl, para=0.9, y0=g0(R), wins=wins, bands=bands)


# ── The halls to the west and north ───────────────────────────────────────────
W = [(-24.4, -6.5), (-25.0, -18.7), (-20.2, -29.3), (-4.2, -45.7), (3.6, -36.6), (-11.0, -20.7), (-11.8, -11.0), (-0.4, 1.4), (-8.3, 11.8)]
body(W, 20.2)
hall((-25.0, -18.7), (-24.4, -6.5), 12.6, 20.2, 9)
hall((-4.6, -45.0), (-20.2, -29.3), 11.4, 20.2, 15)
hall((-24.0, -6.5), (-8.3, 11.4), 12.4, 20.2, 16)
for a, b, L in A.sides(W):
    with A.side(a, b):
        for u in np.arange(-L / 2 + 3, L / 2 - 2, 5.2):
            K.lights((u,), 13.0, 0.9, 2.0, LT, 0.5, 0.2, glass=K.DARK)
            K.slit(u + 1.6, 6.5, h=1.4)
# the gate, with the arms, on the west
with A.side((-25.0, -18.7), (-24.4, -6.5)):
    K.door(2.0, 2.6, 2.6, LT, y=K.gy(-26, -11) - 0.2, out=0.05, frame=0.7)
    A.flat("arenisca", [(0.9, 7.2), (3.1, 7.2), (3.1, 9.4), (0.9, 9.4)], LT * 1.05, 0.15)
# ── The parade terrace and the east range ─────────────────────────────────────
PL = [(-11.8, -11.0), (-11.0, -20.7), (3.6, -36.6), (16.8, -24.0), (22.4, -25.0), (17.8, -21.5), (23.6, -9.0), (16.5, 4.2), (7.0, 2.5), (-0.4, 1.4)]
PL = [(-11.8, -11.0), (-11.0, -20.7), (3.6, -36.6), (20.0, -31.5), (19.5, -21.5), (23.6, -9.0), (16.5, 4.2), (-0.4, 1.4)]
K.tower(PL, 9.0, ST, M, merl=MER, para=0.9, y0=-22, wins=[(s, u, 3.4, 1.0, 1.9, "round") for s in range(8) for u in (-4, 4)])
body([(3.6, -36.9), (13.4, -39.4), (15.2, -31.0), (4.6, -28.6)], 14.6, wins=[(s, 0, 10.5, 1.0, 1.9, "round") for s in range(4)])
K.tower([(15.0, -33.5), (21.8, -34.0), (23.6, -26.2), (16.0, -24.8)], 11.6, ST, M, merl=MER, para=0.9, y0=-24)
# ── The towers over the sea: the Pope's rooms ─────────────────────────────────
K.tower([(-1.8, 12.2), (2.6, 5.2), (9.2, 0.2), (19.0, 7.6), (16.6, 21.0), (4.0, 23.6)], 14.6, ST, M, merl=MER, para=0.9, y0=-12,
        wins=[(s, u, y, 1.1, 2.0, "round") for s in range(6) for u in (-2.2, 2.2) for y in (4.0, 9.4)], bands=(7.4,))
K.tower(K.turned(10.6, 14.0, 4.2, 4.2, 20), 18.0, ST, M, merl=MER, para=0.9, y0=10)
# ── The hermitage of the Virgen de la Ermitana ────────────────────────────────
EN = np.array((0.88, 0.82, 0.70))
ER = [(-32.7, -38.5), (-23.1, -27.5), (-1.7, -46.0), (-11.2, -56.7)]
E1 = [(-32.7, -38.5), (-23.1, -27.5), (-6.6, -41.8), (-16.1, -52.5)]
K.block(E1, 12.6, [K.row(7.0, 1.2, 2.2, 5.5)], EN, "sillares", LT, roof=3.2, y0=-3)
K.block([(-16.1, -52.5), (-6.6, -41.8), (-1.7, -46.0), (-11.2, -56.7)], 10.0, [K.row(5.0, 1.2, 2.0, 5.5)], EN, "sillares", LT, roof=1.6, y0=-6)
K.block(K.octagon(-10.8, -48.2, 3.9), 14.6, [K.row(12.0, 1.0, 1.6, 9, "round")], EN, "sillares", LT, roof=0, y0=9, quoin=False, plinth=0)
K.dome(-10.8, -48.2, 14.6, 3.9, 3.0, K.TILE, "teja", 8, LT, 16, 1.4, LT)
with A.side((-32.7, -38.5), (-23.1, -27.5)):
    K.door(0, 2.2, 2.8, LT, y=K.gy(-29, -31), out=0.1, kind="sq", frame=0.5)
    A.slab("arenisca", [(-7.4, 12.6), (7.4, 12.6), (4.5, 14.0), (2.4, 16.6), (0, 17.6), (-2.4, 16.6), (-4.5, 14.0)], -0.6, 0.2, EN)
    A.cornice("arenisca", -7.4, 7.4, 12.1, 0.5, 0.4, LT)
    A.ring("arenisca", 0, 9.4, 0.8, 1.15, LT, 0.15, 16)
    A.disc("glass", 0, 9.4, 0.8, K.DARK, 0.06, 16)
T = K.turned(-29.6, -38.2, 2.1, 2.1, -41)
K.tower(T, 18.6, EN, "sillares", merl=None, para=0.1, y0=-3, roof=2.6, wins=[(s, 0, 14.4, 1.2, 2.4, "round") for s in range(4)], bands=(13.0,))
# ── The lighthouse ────────────────────────────────────────────────────────────
K.block([(1.4, 39.8), (11.0, 32.3), (20.5, 43.5), (20.4, 45.1), (10.9, 51.8)], -1.6, [K.row(-5.6, 1.0, 1.8, 4.0)], WH, "encalado", LT, roof=0)
g = -7.5
A.prism("encalado", 2.1, 1.8, g, 3.6, WH, 8, 11.0, 42.0)
A.prism("encalado", 2.5, 2.5, 3.6, 4.0, WH, 8, 11.0, 42.0, caps="tb")
A.prism("glass", 1.2, 1.2, 4.0, 5.8, (0.55, 0.66, 0.70), 8, 11.0, 42.0)
A.lat("lead", [(1.5, 5.8), (1.1, 6.6), (0, 7.1)], (0.72, 0.74, 0.74), 8, 11.0, 42.0)
for k in range(8):
    with A.at(45 * k, 11.0, 42.0):
        A.rect("encalado", -0.96, 0.96, 4.0, 4.9, WH * 0.96, 2.3)
A.save(Q, footprint=[(-26.5, -5), (-26.5, -19), (-24.5, -26.5), (-34.3, -38.5), (-11.2, -58.5), (1, -46), (14.5, -41), (23, -35.5), (25, -26), (21, -21), (25.2, -9), (18, 5), (20.5, 7.5), (18, 22.5), (12, 31), (22, 43.5), (11, 53.5), (0, 40), (8, 31.5), (3, 25), (-4, 13), (-8.5, 13.8)])
