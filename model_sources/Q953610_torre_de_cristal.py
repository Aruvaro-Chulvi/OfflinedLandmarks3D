"""
Torre de Cristal (Q953610), Cuatro Torres Business Area, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: César Pelli (1926–2019, Pelli Clarke Pelli) with Íñigo Ortiz and Enrique León, 2004–2008 — protected.

Measurements (see meta.json for the sources):
- OpenStreetMap way 979555466 and its 13 building:part ways (made symmetric within 8 cm): a rectangle of 32.5 × 49.5 m whose four
  corners are cut, from 12 m up, by sloping triangular facets that end in a pointed hexagon; one sloping top plane, 249 m over the
  east point and 220 m over the west one; a glass skirt round the foot (22 m against the tower, 12 m on the east) and an entrance
  pavilion in the middle of the east side.
- Photographs: at every floor (46 of offices) a spandrel between two light lines, thin mullions, a clearer crown over the last
  floor (the winter garden) and a dark, set-back foot under the skirt. PNOA orthophoto: solar panels on the south half of the
  sloping roof and an open steel grid on the north half.
Estimated: the division of the skirt and the height of its foot (2.4 m). Left out: the sign.

Axes (docs/MODEL_SPEC.md): +Y up, the east façade (Paseo de la Castellana) faces +Z (heading 101.9°), +X points north-north-east;
origin = centroid of the OSM outline.

    python model_sources/Q953610_torre_de_cristal.py   -> models/Q953610/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, bx, save, up  # noqa: E402

GL = np.array((0.30, 0.43, 0.53))         # glass that takes the colour of the sky
SP = np.array((0.35, 0.47, 0.55))         # spandrels
LN = np.array((0.70, 0.77, 0.79))         # floor lines
MU = np.array((0.42, 0.53, 0.60))
CR = np.array((0.48, 0.60, 0.62))         # the crown, clearer
SK = np.array((0.60, 0.69, 0.72))         # the skirt
WH = np.array((0.84, 0.86, 0.86))
FND = -6.0
XW, ZF, ZB, ZA, ZD = 16.27, 24.14, -25.35, 15.44, -14.49
YF, HF, HB, YC = 12.0, 249.0, 220.0, 208.0
OX, OF, OB = 18.95, 26.63, -26.89
P0, P1, PZ = -9.21, 9.41, 27.15
AXIS = np.array((0.0, 0.0, (ZF + ZB) / 2))
rng = np.random.default_rng(11)


def roof(z):
    return HB + (HF - HB) * (z - ZB) / (ZF - ZB)


def clip(P, n, d, keep):
    """The part of the convex polygon P where n·p - d has the sign of keep."""
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        s, t = (a @ n - d) * keep, (b @ n - d) * keep
        if s >= 0:
            out.append(a)
        if s * t < 0:
            out.append(a + (b - a) * s / (s - t))
    return out


def band(P, n, a, b):
    Q = clip(P, n, a, 1)
    return clip(Q, n, b, -1) if len(Q) > 2 else []


UP = np.array((0.0, 1.0, 0.0))


def face(pts, cols=6, step=1.55):
    """One flat side of the tower: glass in patches of varying tone, spandrels, floor lines and mullions."""
    P = [np.array(p, float) for p in pts]
    n = np.cross(P[1] - P[0], P[2] - P[0]); n /= np.linalg.norm(n)
    c = np.mean(P, axis=0)
    if n @ (c - (AXIS + (0, c[1], 0))) < 0:
        n = -n
    e = np.cross(UP, n); e /= np.linalg.norm(e)
    lo, hi = min(p[1] for p in P), max(p[1] for p in P)
    e0, e1 = min(p @ e for p in P), max(p @ e for p in P)
    ph = rng.uniform(0, 6, 4)

    def piece(mat, Q, col, w=0.0):
        if len(Q) > 2:
            add(mat, [q + n * w for q in Q], col, n)
    F = (YC - 22.0) / 46
    ys = [y for y in [FND] + [22.0 + k * F for k in range(0, 47, 2)] + [YC + 9 * k for k in range(1, 6)] if y < hi - 0.5] + [hi]
    for a, b in zip(ys, ys[1:]):
        if b <= lo:
            continue
        Q = band(P, UP, max(a, lo - 1), b)
        for k in range(cols):
            u0, u1 = e0 + (e1 - e0) * k / cols, e0 + (e1 - e0) * (k + 1) / cols
            m = (a + b) / 2
            t = 1 + 0.10 * math.sin(m / 23 + ph[0] + k * 0.7) + 0.08 * math.sin(m / 9.7 + ph[1] - k * 1.1) + rng.uniform(-0.03, 0.03)
            if len(Q) > 2:
                piece("glass", band(Q, e, u0, u1), (CR if a >= YC - 1 else GL) * t)
    for k in range(-2, 47):
        y = 22.0 + k * F
        if y > lo + 0.5:
            if k < 46:
                piece("glass", band(P, UP, y, y + 1.05), SP, 0.03)
            for q in (y - 0.09, y + 1.0):
                piece("steel", band(P, UP, q, q + 0.17), LN, 0.06)
    for k in range(1, 6):
        piece("steel", band(P, UP, YC + 7 * k, YC + 7 * k + 0.22), WH, 0.06)
    for k in range(math.ceil((e0 + 0.4) / step), int((e1 - 0.4) / step) + 1):
        piece("steel", band(P, e, k * step - 0.05, k * step + 0.05), MU, 0.045)


def bar3(a, b, r, c):
    """A thin square bar between two points."""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    s = np.cross(d, UP); s /= np.linalg.norm(s)
    t = np.cross(s, d)
    K = [s * r + t * r, -s * r + t * r, -s * r - t * r, s * r - t * r]
    for i in range(4):
        p, q = K[i], K[(i + 1) % 4]
        add("steel", [a + p, a + q, b + q, b + p], c, p + q)


at_ = lambda p, y: (p[0], y, p[1])                       # noqa: E731
top = lambda p: (p[0], roof(p[1]), p[1])                 # noqa: E731
C1, C2, C3, C4 = (XW, ZF), (-XW, ZF), (-XW, ZB), (XW, ZB)
EF, A, B, WB, D, G = (0.0, ZF), (XW, ZA), (XW, ZD), (0.0, ZB), (-XW, ZD), (-XW, ZA)
face([at_(C2, FND), at_(C1, FND), at_(C1, YF), top(EF), at_(C2, YF)], 4)
face([at_(C1, FND), at_(C4, FND), at_(C4, YF), top(B), top(A), at_(C1, YF)], 6)
face([at_(C4, FND), at_(C3, FND), at_(C3, YF), top(WB), at_(C4, YF)], 4)
face([at_(C3, FND), at_(C2, FND), at_(C2, YF), top(G), top(D), at_(C3, YF)], 6)
for t in ([at_(C1, YF), top(EF), top(A)], [at_(C2, YF), top(G), top(EF)], [at_(C3, YF), top(WB), top(D)], [at_(C4, YF), top(B), top(WB)]):
    face(t, 3)

# the sloping roof: solar panels to the south, an open steel grid to the north
H = [np.array(top(p)) for p in (EF, A, B, WB, D, G)]
nr = np.cross(H[1] - H[0], H[2] - H[0]); nr /= np.linalg.norm(nr); nr *= np.sign(nr[1])
X = np.array((1.0, 0, 0)); Z = np.array((0, 0, 1.0))
sink = -nr * 0.25
add("glass", [p + sink for p in clip(H, X, 0, -1)], (0.24, 0.34, 0.46), nr)
add("glass", [p + sink for p in clip(H, X, 0, 1)], (0.36, 0.42, 0.43), nr)
for k in range(1, 12):
    add("steel", [p - nr * 0.12 for p in band(H, X, -k * 1.36 - 0.07, -k * 1.36 + 0.07)], (0.62, 0.68, 0.72), nr)
for k in range(12):
    add("steel", [p + nr * 0.05 for p in band(H, X, k * 1.4 - 0.16, k * 1.4 + 0.16)], WH, nr)
for k in range(-8, 9):
    z = k * 2.9
    Q = band(H, Z, z - 0.13, z + 0.13)
    if len(Q) > 2:
        N = clip(Q, X, 0, 1); S = clip(Q, X, 0, -1)
        if len(N) > 2: add("steel", [p + nr * 0.10 for p in N], WH, nr)
        if len(S) > 2: add("steel", [p - nr * 0.10 for p in S], (0.62, 0.68, 0.72), nr)
for p, q in zip(H, H[1:] + H[:1]):
    bar3(p, q, 0.42, WH)

# the glass skirt and the entrance pavilion
o = {"ne": (OX, OF), "nw": (OX, OB), "sw": (-OX, OB), "se": (-OX, OF)}
t = {"ne": C1, "nw": C4, "sw": C3, "se": C2}
YS, YT_ = 2.4, 4.0


def pane(pts, col, k=0, mat="glass"):
    """A flat pane with k mullions between its left and right edges: pts = bottom left, bottom right, top right, top left."""
    P = [np.array(p, float) for p in pts]
    n = np.cross(P[1] - P[0], P[3] - P[0]); n /= np.linalg.norm(n)
    c = np.mean(P, 0)
    if n @ (c - (AXIS + (0, c[1], 0))) < 0:
        n = -n
    add(mat, P, col, n)
    for i in range(k + 1):
        s = i / max(k, 1)
        a, b = P[0] + (P[1] - P[0]) * s, P[3] + (P[2] - P[3]) * s
        w = (P[1] - P[0]) / np.linalg.norm(P[1] - P[0]) * 0.07
        add("steel", [a - w + n * 0.05, a + w + n * 0.05, b + w + n * 0.05, b - w + n * 0.05], WH, n)


for a, b, m in (("ne", "nw", 16), ("nw", "sw", 12), ("sw", "se", 16)):
    pane([at_(o[a], YS), at_(o[b], YS), at_(t[b], 22.0), at_(t[a], 22.0)], SK, m)
    q = [(x * 0.95, z * 0.96) for x, z in (o[a], o[b])]
    pane([at_(q[0], FND), at_(q[1], FND), at_(q[1], YS), at_(q[0], YS)], (0.20, 0.27, 0.28), m // 2)
for xa, xb in ((OX, P1), (P0, -OX)):
    ta, tb = (min(max(xa, -XW), XW), ZF), (min(max(xb, -XW), XW), ZF)
    pane([(xa, YS, OF), (xb, YS, OF), at_(tb, 12.0), at_(ta, 12.0)], SK * 1.05, 4)
    pane([(xa * 0.97, FND, OF - 1), (xb, FND, OF - 1), (xb, YS, OF - 1), (xa * 0.97, YS, OF - 1)], (0.20, 0.27, 0.28), 2)
for k, s in (("ne", 1), ("se", -1)):
    add("glass", [at_(t[k], 12.0), at_(t[k], 22.0), at_(o[k], YS)], SK * 0.95, (s, 0.4, 1))
add("glass", [(P0, 12.0, ZF), (P1, 12.0, ZF), (P1 - 2.2, 10.0, PZ), (P0 + 2.2, 10.0, PZ)], SK, (0, 1, 0.3))
pane([(P0, FND, PZ), (P1, FND, PZ), (P1 - 2.2, 10.0, PZ), (P0 + 2.2, 10.0, PZ)], (0.26, 0.42, 0.42), 8)
for x, x1, s in ((P0, P0 + 2.2, -1), (P1, P1 - 2.2, 1)):
    add("glass", [(x, FND, ZF), (x, FND, PZ), (x1, 10.0, PZ), (x, 12.0, ZF)], SK * 0.9, (s, 0.2, 0))
bx("steel", P0 + 1.6, P1 - 1.6, 3.4, 3.7, PZ, PZ + 1.6, WH, "xXZyY")
save("Q953610", vary=0.05, look={"glass": {"roughness": 0.18}, "steel": {"roughness": 0.5}})
