"""
Monasterio de San Juan de la Peña (Q1389060), the old monastery under its rock — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The pantheon of the first kings of Aragon, built between the 10th and the 12th centuries under a huge overhang of conglomerate.
What is modelled: the overhanging rock itself, the two blocks of the front, the open cloister between them and the chapel of San Voto.

Plan: OpenStreetMap relation 9692624. Ground: IGN relief; the overhang, which no map has, from its outline and photographs.
Axes: the front faces +Z (326.3°, north-west).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q1389060"
K.meta(Q, "Monasterio de San Juan de la Peña", 42.5075327, -0.6732169, 326.3, "https://www.openstreetmap.org/relation/9692624 (centre of the outline)",
       [], 1190,
       [("OpenStreetMap relation 9692624 (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/relation/9692624"),
        ("Monasterio de San Juan de la Peña — Wikipedia (es)", "https://es.wikipedia.org/wiki/Monasterio_de_San_Juan_de_la_Peña")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance. Uncertain: the depth of the hollow and the exact levels, which the lidar cannot see under the rock.",
       keep=True, ground_at=[-36, 22], seat_plinth=False, seat_steps=False)
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
# The model is drawn with y = 0 at 1169.7 m; it hangs in the game from the flat ground by the road (ground_at), because
# the edge of the cliff moves with every detail level. UP = what the model rises so that y = 0 is that ground.
import base64, json
_t = json.loads((A.ROOT / "models" / Q / "terrain.json").read_text(encoding="utf-8"))
_n = _t["n"]; _h = np.frombuffer(base64.b64decode(_t["h"]), "<i2").reshape(_n, _n) / 10 + _t["off"]
UP = 1169.7 - (_h[_n // 2, _n // 2] - K.gy(0, 0))
_g = K.TH[0]; K.TH[0] = lambda x, z: _g(x, z) - UP
ST = np.array((0.68, 0.60, 0.50))
PA = np.array((0.76, 0.69, 0.58))
SL = np.array((0.42, 0.41, 0.40))
M = "mamposteria"
T = -31.0                                                     # the level of the cloister
rng = np.random.default_rng(1071)

# ── The rock ──────────────────────────────────────────────────────────────────
X = np.linspace(-50, 36, 34)
HOLLOW = [(-15, None), (-8, None), (-2.0, 6.0), (4.0, 2.0), (3.2, -4.5), (-2.5, -11.5), (-9.0, -19.0), (-15.5, -28.0), (-17.5, -36.0), (-17.5, -42.0), (11.0, -42.0), (20.0, None)]
G = np.zeros((len(X), len(HOLLOW), 3))
for i, x in enumerate(X):
    w = np.clip(min((x + 48) / 14, (34 - x) / 14), 0, 1)
    w = w * w * (3 - 2 * w)
    for j, (z, y) in enumerate(HOLLOW):
        ze = np.linspace(-15, 21, len(HOLLOW))[j]
        ye = K.gy(x, ze) + 0.15
        yy = K.gy(x, z) + (0.15 if j < 2 else -0.3) if y is None else y
        n = rng.normal(0, 1, 3) * (0.9 if 1 < j < 10 else 0.15) * (0.4 + 0.6 * w)
        G[i, j] = (x + n[0] * 0.7, w * yy + (1 - w) * ye + n[1], w * z + (1 - w) * ze + n[2] * 0.7)
RED, GREY = np.array((0.60, 0.44, 0.34)), np.array((0.56, 0.52, 0.47))
for i in range(len(X) - 1):
    for j in range(len(HOLLOW) - 1):
        q = [G[i, j], G[i, j + 1], G[i + 1, j + 1], G[i + 1, j]]
        mix = np.clip(rng.normal(0.62 if 2 <= j <= 7 else 0.2, 0.18), 0, 1)
        c = (RED * mix + GREY * (1 - mix)) * rng.uniform(0.9, 1.08)
        for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            n = np.cross(t[1] - t[0], t[2] - t[0])
            want = np.array((0, 1, 0.6)) if j < 3 or j >= 9 else np.array((0, -0.5 if j < 7 else 0.1, 1.0))
            A.add("roca", [tuple(p) for p in t], c, n if n @ want > 0 else -n)

# ── The two blocks and the cloister terrace ───────────────────────────────────
LEFT = [(-27.0, -3.5), (-17.3, 9.5), (-11.6, 9.0), (-12.6, -12.5), (-23.0, -13.0)]
K.block(LEFT, -22.6, [], PA, M, PA * 1.04, "sillares", y0=-43, roof=3.2, rcol=SL, rmat="slate", over=0.5, plinth=0, corn=0.3)
with A.side(LEFT[0], LEFT[1]):
    for u, y, w, h in ((-3.5, -31, 1.2, 2.8), (3.6, -31, 1.2, 2.8), (-2.2, -26.5, 1.0, 2.0), (2.2, -26.5, 1.0, 2.0), (0, -36.5, 0.9, 1.7)):
        o = A.op(u, w, y, y + h, w / 2)
        A.flat("stone", A.shape(o), K.DARK, 0.06)
        A.band("arenisca", o, 0.28, PA * 1.06, 0.1, foot=True)
with A.side(LEFT[1], LEFT[2]):
    for y in (-27, -33):
        o = A.op(0, 1.0, y, y + 2.1, 0.5)
        A.flat("stone", A.shape(o), K.DARK, 0.06)
        A.band("arenisca", o, 0.28, PA * 1.06, 0.1, foot=True)
RIGHT = [(1.4, 8.1), (1.6, 10.4), (11.3, 9.6), (10.2, -14.0), (1.6, -13.0)]
K.block(RIGHT, -23.6, [], PA * 0.98, M, PA, "sillares", y0=-43, roof=3.6, rcol=SL, rmat="slate", over=0.5, plinth=0, corn=0.3)
with A.side(RIGHT[1], RIGHT[2]):
    K.door(0, 1.5, 2.6, PA * 1.05, y=-40.6)
    K.slit(-2.8, -29, 0, 1.5)
with A.at(3, 6.0, -2.0):                                      # the lantern of San Voto
    K.tower(K.rc(-1.3, 1.3, -1.3, 1.3), -18.0, PA * 1.03, "sillares", y0=-22, roof=1.4, rcol=SL, rmat="slate", over=0.3, wins=[(s, 0, -20.6, 0.9, 1.6, "round") for s in range(4)])
A.add(M, [(-12.0, -43, 8.9), (1.5, -43, 8.0), (1.5, T + 1, 8.0), (-12.0, T + 1, 8.9)], ST, (0, 0, 1))
A.add(M, [(-12.0, T, 8.3), (1.5, T, 7.4), (1.5, T + 1, 7.4), (-12.0, T + 1, 8.3)], ST, (0, 0, -1))
A.up(M, [(-12.0, T + 1, 8.9), (1.5, T + 1, 8.0), (1.5, T + 1, 7.4), (-12.0, T + 1, 8.3)], ST)
A.deck("losas", [(-12.4, -14.5), (1.6, -14.5), (1.5, 7.6), (-12.0, 8.4)], T, K.PAVE * 0.9)
A.bx("sillares", -2.0, 1.5, T - 8, T + 2.0, 4.6, 8.9, PA * 0.97, "xZzY")

# the cloister: low arcades on paired columns, open to the sky because the rock is its roof
C = [(-12.0, -2.4), (0.6, -3.2), (0.0, -11.4), (-11.9, -10.5)]
for a, b, L in A.sides(C):
    n = max(3, round(L / 1.55))
    w = L / n
    with A.side(a, b):
        al = [A.op(round(-L / 2 + w * (i + 0.5), 3), w * 0.72, T + 0.7, T + 2.9, w * 0.36) for i in range(n)]
        for f in (0, 1):
            with A.at(180 * f):
                A.wall("arenisca", -L / 2, L / 2, T, T + 3.5, PA * 1.04, 0 if not f else 0.5, [(-o[0], *o[1:]) for o in al][::-1] if f else al)
        for o in al:
            A.recess("arenisca", o, 0.5, PA, K.DARK, 0, pane=False)
            A.band("arenisca", o, 0.16, PA * 1.08, 0.07)
        A.bx("arenisca", -L / 2, L / 2, T + 3.5, T + 3.7, -0.6, 0.12, PA, "xXzZYy")
# the apse wall of the upper church closes the court at the back, its row of oculi under the rock
A.bx("sillares", -12.4, 1.6, T, -24.0, -14.6, -13.8, PA * 0.96, "Z")
with A.at(0, -5.4, -13.8):
    for u in (-5, -2.5, 0, 2.5, 5):
        o = A.op(u, 1.5, T + 4.9, T + 5.7, 0.75)
        A.flat("stone", A.shape(o), K.DARK, 0.05)
    for u in np.arange(-6.2, 6.3, 1.03):
        A.band("arenisca", A.op(u, 0.7, T + 1.4, T + 2.5, 0.35), 0.14, PA * 1.1, 0.08)
A.fold()
for _V, _F, _C in A.D.values():
    for _i, _v in enumerate(_V):
        _V[_i] = np.asarray(_v, float) + (0, UP, 0)
A.save(Q, footprint=[(-46, -14), (32, -14), (32, 19), (-46, 19)])
