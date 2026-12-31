"""
Presa de Proserpina (Embalse de Proserpina), Mérida (Q1818061) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the dam of the Roman reservoir of Proserpina, 5 km north of Mérida, on the Arroyo de las Pardillas
(Roman in origin, raised and repaired in late-antique, medieval and 17th-century works); a masonry screen wall held
by an earth embankment on its downstream side. Public domain.

Measurements (see meta.json for the sources):
- The line of the wall, its nine buttresses, the two modern houses over the intake towers, the three excavated pits
  behind the wall, the paths, the decks and the planting are read from the PNOA orthophoto (IGN, CC BY 4.0) in the
  model's axes: about 412 m in three stretches, with the bend of 20° of the USBR plan at the middle buttress
  (227.9 m to the south of it on that plan) and a slight one further north.
- Wikipedia (es): 427.8 m long, 21.6 m high over the foundations; a screen wall of granite ashlar, stepped on the
  water side, nine buttresses of rectangular section, also stepped; a large earth embankment behind it.
- U.S. Bureau of Reclamation, «Proserpina Dam, plan and cross section» (Commons «Proserpina Dam.png»): 2.30 m thick
  at the top, the water face battered 1:10.
- Photographs on Wikimedia Commons: courses about 0.5 m high set back one over another, the top of rounded stones in
  mortar, the grass of the embankment about 0.4 m under it, the buttresses with their chamfered heads.
- IGN MDT05 (terrain.json): the water at 244.0 m, the top of the wall at about 245.6 m, the embankment falling to
  228 m at its foot; the ground of the model follows it as far as the wall that closes the gardens, 34 m behind.

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the ground at the origin (244.0 m: the top of the embankment, the point
given for the guided tour, 25 m behind the water face); +X north along the dam, +Z towards the water.

    python model_sources/Q1818061_presa_de_proserpina.py   -> models/Q1818061/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q1818061"
rng = np.random.default_rng(1609)
arr = np.array
YC = 1.65                              # the top of the wall
TOP = 2.3                              # its thickness
BACK = 34.0                            # the embankment modelled this far behind the water face
NODES = arr([(-200.5, -6.6), (27.3, 27.6), (133.0, 7.4), (206.5, -12.9)])
BUTT = (-22.4, 1.0, 13.6, 27.3, 40.2, 54.0, 67.4, 87.4, 133.6)
HOUSE = ((-47.8, 6.6, 6.2), (78.2, 5.4, 6.0))                     # x, length, depth of the houses of the towers
PITS = ((-130.0, -121.0, 3.4, 6.8, 2.6), (10.0, 45.4, 2.9, 8.2, 3.6), (151.6, 160.4, 3.3, 7.0, 2.6))   # x0, x1, d0, d1, depth
ASH = arr((0.86, 0.80, 0.69))
RUB = arr((0.79, 0.73, 0.63))
WET = arr((0.50, 0.49, 0.42))
GRASS = arr((0.80, 0.70, 0.51))
PATH = arr((0.90, 0.85, 0.76))
WOOD = arr((0.70, 0.66, 0.60))
CORT = arr((0.47, 0.32, 0.26))
METAL = arr((0.55, 0.56, 0.57))
OAK = arr((0.29, 0.35, 0.20))
PINK = arr((0.66, 0.41, 0.46))
SHRUB = arr((0.45, 0.45, 0.28))
TH = terrain_height(QID)

SEG = NODES[1:] - NODES[:-1]
LEN = np.linalg.norm(SEG, axis=1)
S0 = np.concatenate([[0], np.cumsum(LEN)])
L = float(S0[-1])
TAN = SEG / LEN[:, None]
NRM = np.stack([-TAN[:, 1], TAN[:, 0]], 1)                          # towards the water
MIT = [NRM[0]] + [(a + b) / np.dot(a + b, b) for a, b in zip(NRM, NRM[1:])] + [NRM[-1]]


def at(s, n):
    """Plan point at the chainage s, n metres towards the water from the top edge of the face."""
    s = min(max(float(s), 0), L)
    k = min(int(np.searchsorted(S0, s, side="right")) - 1, len(LEN) - 1)
    u = (s - S0[k]) / LEN[k]
    q = NODES[k] + SEG[k] * u + (MIT[k] * (1 - u) + MIT[k + 1] * u) * n
    return float(q[0]), float(q[1])


def sx(x):
    """The chainage of the face at x."""
    return float(np.interp(x, NODES[:, 0], S0))


def ang(s):
    t = TAN[min(int(np.searchsorted(S0, s, side="right")) - 1, len(LEN) - 1)]
    return math.degrees(math.atan2(-t[1], t[0]))


def dist(x, z):
    p, best = arr((x, z)), 1e9
    for a, t, n in zip(NODES, TAN, LEN):
        q = a + t * min(max(np.dot(p - a, t), 0), n)
        best = min(best, float(np.linalg.norm(p - q)))
    return best


def Y(x, z, d=None):
    """The top of the embankment: level behind the wall, then the ground of the MDT05."""
    d = dist(x, z) if d is None else d
    k = min(max((d - TOP) / 7.5, 0), 1)
    k = k * k * (3 - 2 * k)
    return (YC - 0.45) * (1 - k) + min(float(np.asarray(TH(x, z)).ravel()[0]), YC + 1.2) * k


def V(s, n, y):
    x, z = at(s, n)
    return x, y, z


# ── The wall ─────────────────────────────────────────────────────────────────
def wall():
    H, B = 0.5, 0.06
    st = sorted(set(np.round(np.concatenate([S0, np.arange(0, L, 1.6)]), 2)))
    st = [a for a, b in zip(st, st[1:] + [1e9]) if b - a > 0.3 or a in np.round(S0, 2)]
    for a, b in zip(st, st[1:]):
        m = (a + b) / 2
        k = np.argmax(S0 > m) - 1
        nx, nz = NRM[k]
        y1, n = YC - 0.12, 0.0
        lost = rng.random() < 0.10                                                     # a stone missing from the top course
        for i in range(5):
            y0 = y1 - H
            c = (ASH if y0 > -0.4 else ASH * 0.72) * rng.uniform(0.9, 1.08)
            if i == 0 and lost:
                A.add("mamposter", [V(a, -0.28, y0), V(b, -0.28, y0), V(b, -0.28, y1), V(a, -0.28, y1)], RUB * 0.9, (nx, 0, nz))
                A.up("sillares", [V(a, -0.28, y0), V(b, -0.28, y0), V(b, B, y0), V(a, B, y0)], ASH * 0.9)
            else:
                A.add("sillares", [V(a, n, y0), V(b, n, y0), V(b, n, y1), V(a, n, y1)], c, (nx, 0, nz))
                A.up("sillares", [V(a, n, y0), V(b, n, y0), V(b, n + B, y0), V(a, n + B, y0)], c * 1.03)
            y1, n = y0, n + B
        A.add("sillares", [V(a, n, -4.5), V(b, n, -4.5), V(b, n, y1), V(a, n, y1)], WET, (nx, 0, nz))
    # the top: rounded stones in mortar, uneven
    N = [0.0, -0.45, -1.15, -1.75, -TOP]
    R = []
    for i, s in enumerate(st):
        R.append([V(s, n, YC - 0.12 + (0 if j == 0 else rng.uniform(-0.05, 0.2) if j < 4 else -0.12)) for j, n in enumerate(N)])
    for P, Q in zip(R, R[1:]):
        for j in range(4):
            c = RUB * rng.uniform(0.92, 1.1)
            A.up("mamposter", [P[j], Q[j], Q[j + 1]], c); A.up("mamposter", [P[j], Q[j + 1], P[j + 1]], c * 0.98)
        a, b = P[4], Q[4]
        A.add("mamposter", [(a[0], YC - 1.3, a[2]), (b[0], YC - 1.3, b[2]), b, a], RUB * 0.95, (0, 0, -1))
    for s, d in ((0.0, -1), (L, 1)):
        k = 0 if d < 0 else -1
        A.add("mamposter", [V(s, -TOP, -4.5), V(s, 0.3, -4.5), V(s, 0.3, YC - 1.5), V(s, 0, YC - 0.12), V(s, -TOP, YC - 0.12)], RUB, (d * TAN[k][0], 0, d * TAN[k][1]))
    for i in range(150):
        s, n = rng.uniform(2, L - 2), -rng.uniform(0.5, 2.0)
        x, z = at(s, n)
        A.boulder("mamposter", x, YC - 0.12, z, rng.uniform(0.18, 0.36), RUB * rng.uniform(0.92, 1.15), i, 6, (1, 0.7, 1))
    for x_, r in ((-88, 0.75), (-31, 0.8), (96, 0.9), (118, 0.7), (171, 0.8), (-160, 0.7), (60.5, 0.75)):  # lumps of an older parapet
        x, z = at(sx(x_), -1.6)
        for q in range(3):
            A.boulder("mamposter", x + rng.uniform(-0.5, 0.5), YC - 0.2 + 0.35 * (q == 2), z + rng.uniform(-0.3, 0.3), r, RUB * rng.uniform(0.9, 1.05), 300 + q + int(x_), 8, (1, 0.95, 0.85))


def buttresses():
    for x_ in BUTT:
        s = sx(x_)
        x, z = at(s, 0)
        a = ang(s) if abs(x_ - 27.3) > 1 else 0.0
        with A.at(a, x, z):
            w, y1, out = 0.68, YC + 0.02, 1.05
            A.up("sillares", [(-w, y1, -0.3), (w, y1, -0.3), (w, y1 - 0.1, out - 0.35), (-w, y1 - 0.1, out - 0.35)], ASH * 1.04)
            A.add("sillares", [(-w, y1 - 0.1, out - 0.35), (w, y1 - 0.1, out - 0.35), (w, y1 - 0.42, out), (-w, y1 - 0.42, out)], ASH, (0, 1, 1))
            for k in (-1, 1):
                A.add("sillares", [(k * w, y1 - 0.42, -0.3), (k * w, y1 - 0.42, out), (k * w, y1 - 0.1, out - 0.35), (k * w, y1, -0.3)], ASH * 0.97, (k, 0, 0))
            y1 -= 0.42
            for i in range(5):
                h = 0.5 if i < 4 else 3.4
                A.bx("sillares", -w, w, y1 - h, y1, -0.3, out, (ASH if y1 > 0.2 else ASH * 0.72 if y1 > -0.5 else WET) * rng.uniform(0.92, 1.07), "xXZY")
                y1 -= h; out += 0.15; w += 0.03


# ── The embankment ───────────────────────────────────────────────────────────
def embankment():
    br = [0, L] + [sx(x) for p in PITS for x in p[:2]] + list(S0)
    br = sorted(set(round(b, 3) for b in br))
    S = []
    for a, b in zip(br, br[1:]):
        n = max(1, round((b - a) / 5.0))
        S += [a + (b - a) * i / n for i in range(n)]
    S.append(L)
    N = sorted({TOP, 2.9, 3.3, 3.4, 6.8, 7.0, 8.2, 10.0, 12.5, 15.5, 19, 23, 28, BACK, 5.0})
    pit = lambda s, d: any(sx(p[0]) < s < sx(p[1]) and p[2] < d < p[3] for p in PITS)   # noqa: E731
    P = [[(lambda q: (q[0], Y(*q, d) + 0.05 + (rng.uniform(-0.06, 0.06) if d > 3 else 0), q[1]))(at(s, -d)) for d in N] for s in S]
    for i in range(len(S) - 1):
        for j in range(len(N) - 1):
            if pit((S[i] + S[i + 1]) / 2, (N[j] + N[j + 1]) / 2):
                continue
            c = (GRASS if N[j] > TOP else arr((0.82, 0.70, 0.58))) * rng.uniform(0.95, 1.05)
            if N[j] >= 19:
                c = c * 0.75 + arr((0.62, 0.55, 0.36)) * 0.25
            a, b, q, r = P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]
            A.up("suelo", [a, b, q], c); A.up("suelo", [a, q, r], c)
    # the wall that closes the gardens
    for (i, a), b in zip(enumerate(P), P[1:]):
        x = a[-1][0]
        if -66 < x < -30 or x > 178:
            continue
        for e, f in ((a[-1], b[-1]),):
            t = arr((f[0] - e[0], f[2] - e[2])); n = arr((-t[1], t[0])) / np.linalg.norm(t) * 0.22
            y0, y1 = min(e[1], f[1]) - 1.0, max(e[1], f[1]) + rng.uniform(0.6, 0.8)
            c = RUB * rng.uniform(0.92, 1.05)
            for k in (1, -1):
                A.add("mamposter", [(e[0] + k * n[0], y0, e[2] + k * n[1]), (f[0] + k * n[0], y0, f[2] + k * n[1]), (f[0] + k * n[0], y1, f[2] + k * n[1]), (e[0] + k * n[0], y1, e[2] + k * n[1])], c, (k * n[0], 0, k * n[1]))
            A.up("mamposter", [(e[0] + n[0], y1, e[2] + n[1]), (f[0] + n[0], y1, f[2] + n[1]), (f[0] - n[0], y1, f[2] - n[1]), (e[0] - n[0], y1, e[2] - n[1])], c * 1.04)


def rail(P, y):
    """A metal railing along a line of plan points."""
    for (a, b) in zip(P, P[1:]):
        a, b = arr(a, float), arr(b, float)
        n = max(1, round(np.linalg.norm(b - a) / 1.5))
        for t in (0.55, 1.05):
            A.limb("hierro", (a[0], y + t, a[1]), (b[0], y + t, b[1]), 0.03, 0.03, METAL, 4)
        for i in range(n + 1):
            q = a + (b - a) * i / n
            A.bx("hierro", q[0] - 0.03, q[0] + 0.03, y - 0.1, y + 1.05, q[1] - 0.03, q[1] + 0.03, METAL, "xXzZ")


def pits():
    """The excavations that show the inner face of the wall, with their decks."""
    for x0, x1, d0, d1, dep in PITS:
        s0, s1 = sx(x0), sx(x1)
        cut = [s0] + [q for q in S0 if s0 < q < s1] + [s1]
        yt = YC - 0.42
        yb = yt - dep
        for a, b in zip(cut, cut[1:]):
            A.up("suelo", [V(a, -d0, yb), V(b, -d0, yb), V(b, -d1, yb), V(a, -d1, yb)], GRASS * 0.75)
            n = max(1, round((b - a) / 2.2))
            for i in range(n):
                u, v = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
                A.add("mamposter", [V(u, -d0, yb), V(v, -d0, yb), V(v, -d0, yt + 0.1), V(u, -d0, yt + 0.1)], RUB * rng.uniform(0.9, 1.05), (0, 0, -1))
                A.add("hormigon", [V(u, -d1, yb), V(v, -d1, yb), V(v, -d1, yt + 0.1), V(u, -d1, yt + 0.1)], (0.66, 0.62, 0.56), (0, 0, 1))
        for s, d in ((s0, 1), (s1, -1)):
            A.add("hormigon", [V(s, -d0, yb), V(s, -d1, yb), V(s, -d1, yt + 0.1), V(s, -d0, yt + 0.1)], (0.70, 0.66, 0.60), (d, 0, 0))
        if x1 - x0 > 20:                                                               # the inner buttresses
            for x_ in (13.4, 18.2, 23.0, 31.8, 36.6, 41.4):
                x, z = at(sx(x_), -d0)
                with A.at(ang(sx(x_)), x, z):
                    A.bx("mamposter", -0.95, 0.95, yb, yt - rng.uniform(0.1, 0.5), -2.0, 0.1, RUB * rng.uniform(0.95, 1.05), "xXzY")
        w = 5.4 if x1 - x0 > 20 else 1.3
        e = 1.2
        for a, b in zip(cut, cut[1:]):                                                 # the deck of planks
            a_, b_ = a - (e if a == s0 else 0), b + (e if b == s1 else 0)
            n = max(1, round((b_ - a_) / 1.6))
            for i in range(n):
                u, v = a_ + (b_ - a_) * i / n, a_ + (b_ - a_) * (i + 1) / n
                A.up("madera", [V(u, -d1, yt + 0.24), V(v, -d1, yt + 0.24), V(v, -d1 - w, yt + 0.24), V(u, -d1 - w, yt + 0.24)], WOOD * rng.uniform(0.93, 1.06))
                A.add("madera", [V(u, -d1 - w, yt - 1.6), V(v, -d1 - w, yt - 1.6), V(v, -d1 - w, yt + 0.24), V(u, -d1 - w, yt + 0.24)], WOOD * 0.8, (0, 0, -1))
        for s, k in ((s0, -1), (s1, 1)):
            q = [V(s, -d0, yt + 0.24), V(s + k * e, -d0, yt + 0.24), V(s + k * e, -d1, yt + 0.24), V(s, -d1, yt + 0.24)]
            A.up("madera", q, WOOD)
            A.add("madera", [V(s + k * e, -d0, yt - 0.6), V(s + k * e, -d1 - w, yt - 0.6), V(s + k * e, -d1 - w, yt + 0.24), V(s + k * e, -d0, yt + 0.24)], WOOD * 0.8, (k, 0, 0))
        rail([at(s0, -d0), at(s0, -d1)] + [at(q, -d1) for q in cut[1:-1]] + [at(s1, -d1), at(s1, -d0)], yt + 0.24)


def houses():
    """The two modern houses of weathered steel over the shafts of the intake towers."""
    for x_, w, dp in HOUSE:
        s = sx(x_)
        x, z = at(s, 0)
        with A.at(ang(s), x, z):
            z1 = -1.5
            z0 = z1 - dp
            h0, h1 = YC + 3.0, YC + 2.2
            q = w / 2
            for k in (-1, 1):
                A.add("hierro", [(k * q, YC - 3.5, z0), (k * q, YC - 3.5, z1), (k * q, h1, z1), (k * q, h0, z0)], CORT * (1.0 if k > 0 else 0.94), (k, 0, 0))
            for a, b, h, k in ((z0, z0, h0, -1), (z1, z1, h1, 1)):
                A.add("hierro", [(-q, YC - 3.5, a), (q, YC - 3.5, a), (q, h, a), (-q, h, a)], CORT, (0, 0, k))
            R = [(-q - 0.3, h0 + 0.12, z0 - 0.5), (q + 0.3, h0 + 0.12, z0 - 0.5), (q + 0.3, h1 + 0.02, z1 + 0.35), (-q - 0.3, h1 + 0.02, z1 + 0.35)]
            A.up("lead", [(a, b + 0.16, c) for a, b, c in R], (0.47, 0.44, 0.44))
            A.add("lead", R, (0.30, 0.26, 0.25), (0, -1, 0))
            for a, b in zip(R, R[1:] + R[:1]):
                m = arr(((a[0] + b[0]) / 2, 0, (a[2] + b[2]) / 2 - (z0 + z1) / 2))
                A.add("hierro", [a, b, (b[0], b[1] + 0.16, b[2]), (a[0], a[1] + 0.16, a[2])], CORT * 0.9, m)
            y = Y(*at(s, z0), -z0)
            with A.at(180, 0, z0):
                A.flat("vidrio", [(-0.6, y), (0.6, y), (0.6, y + 2.1), (-0.6, y + 2.1)], (0.13, 0.12, 0.12), 0.04)
                for u in np.arange(-q + 0.4, q, 0.8):
                    if abs(u) > 0.7:
                        A.bx("hierro", u - 0.03, u + 0.03, YC - 0.6, h0 - 0.1, 0, 0.06, CORT * 0.82, "xXZ")


# ── Paths and planting (from the orthophoto) ─────────────────────────────────
PATHS = [
    (1.9, [(-201, -14.6), (-176, -15.8), (-160, -16.6), (-143, -17), (-126, -15.6), (-111, -13), (-97, -9.2), (-83, -5), (-70, -0.6), (-58, 2), (-46, 4), (-36, 4.4), (-28, 3)]),
    (1.2, [(-174, -15), (-163, -10.6), (-150, -8.2), (-140, -6), (-131.5, -3.6)]), (1.2, [(-119.6, -2.2), (-106, 0.6), (-95, 3.4), (-82, 6.6)]),
    (0.8, [(-102, 1.4), (-99.4, -8.4)]), (1.2, [(-82, 6.6), (-70, 9), (-56, 11.4), (-52.6, 11.8)]), (0.8, [(-53, 11.6), (-52, 5)]),
    (1.1, [(-31, 6), (-28, 10.6), (-20, 14.6), (-11, 17), (-4, 16), (4, 13.8), (9, 13.4)]),
    (1.5, [(-28, 3), (-14, 1), (2, 0), (16, 1), (32, 0.2), (46, 0), (55, 1.8), (62, 5), (70, 5.4), (76, 4)]), (1.3, [(47, 12.4), (56, 8.6), (68, 5.6), (74, 4.8)]),
    (2.6, [(76.4, 9), (76.2, 2)]), (1.5, [(76, 4), (88, 0.6), (98, -7), (110, -12), (124, -16), (144, -19.2), (164, -21.8), (180, -24.4), (197, -24.6)]),
    (1.2, [(80, 2.4), (92, 0.6), (104, -1.6), (113, -2.6), (124, -1.4), (134, -1.2), (149, -3.8)]), (1.2, [(162.6, -7.8), (169, -11.4), (176, -15), (186, -16.8), (193, -20.4), (197, -23.6)]),
]
TREES = [(-201, -17, 3.2), (-187, -9, 4.2), (-184, -20, 3.4), (-177, -20.5, 3.0), (-167, -22.5, 4.2), (-104, -26, 3.8), (-94, -22, 5.0), (-79, 4, 4.6), (-70, -20, 3.6), (-60, -12, 4.2), (-55, -8, 3.6), (-42.6, -4, 3.6),
         (-34, 10, 3.6), (-20.4, 2, 4.4), (-5, -3, 4.2), (-29, -8, 3.4), (3, -4.4, 2.6), (15, -10.6, 4.4), (43, -17, 4.2), (50, -12.6, 5.0), (61, -4, 5.0), (68, -2.6, 5.2), (85, -9.4, 4.4), (92, -19, 4.6), (74, -20, 3.6),
         (108, -15.6, 3.6), (118, -18.6, 3.8), (139, -24, 4.4), (173, -26, 4.8), (162, -24.4, 3.0), (152, -25.6, 3.0)]
BUSH = [(x, z, 1.4, SHRUB) for x, z in ((-164, -12.8), (-155, -10.6), (-147, -11.4), (-139, -10.4), (-125, -10.2), (-119, -8.8), (-115.4, -4), (-105.6, -5.2), (-97, -4), (-86, 1.4), (-16, 13), (-9.6, 13),
                                            (7, 9.4), (27, 9), (47.4, 6), (102.6, -4), (126.6, -11.2), (138.6, -10.6), (131.6, -5.8), (152.6, -14.6), (110, -5))]
BUSH += [(x, z, 1.7, PINK) for x, z in ((-134, -8), (-124, -5.6), (-109, -2.6), (-92, 0), (-68, 6), (-64, 6.4), (-61, 7), (-22, 10), (-18.6, 7.4), (16, 8.6), (35.4, 7.6), (57, 5.8), (93.6, -1.2), (147.6, -9), (165.4, -13),
                                             (184, -17.6), (95, -11), (98.6, -13), (78, -7), (81, -4))]
BUSH += [(x, z, 2.0, PINK) for x, z in list(zip(np.arange(-160, -110, 4.2), -21.5 - 3 * np.abs(np.sin(np.arange(12))))) + [(x, -3.6 + (i % 2), ) for i, x in enumerate(np.arange(6, 54, 4.4))]]


def draped(w, pts, c, mat="losas"):
    P = [arr(pts[0], float)]
    for a, b in zip(pts, pts[1:]):
        a, b = arr(a, float), arr(b, float)
        n = max(1, round(np.linalg.norm(b - a) / 2.6))
        P += [a + (b - a) * (i + 1) / n for i in range(n)]
    E = []
    for i, p in enumerate(P):
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        n = arr((-d[1], d[0])) / np.linalg.norm(d) * w / 2
        y = max(Y(*(p + n)), Y(*(p - n)), Y(*p)) + 0.17
        E.append((p + n, p - n, y))
    for (a, b, y), (q, r, y2) in zip(E, E[1:]):
        c_ = c * rng.uniform(0.98, 1.02)
        A.up(mat, [(a[0], y, a[1]), (q[0], y2, q[1]), (r[0], y2, r[1]), (b[0], y, b[1])], c_)
        for u, v in ((a, q), (b, r)):
            m = (u - (a + b) / 2)
            A.add(mat, [(u[0], y - 0.5, u[1]), (v[0], y2 - 0.5, v[1]), (v[0], y2, v[1]), (u[0], y, u[1])], c_ * 0.85, (m[0], 0, m[1]))


def garden():
    for w, pts in PATHS:
        draped(w, pts, PATH)
    for i, (x, z, r) in enumerate(TREES):
        A.leafy(x, z, Y(x, z) - 0.1, r * 1.75, r, OAK * rng.uniform(0.9, 1.12), i, 9, 0.25, bark=(0.42, 0.36, 0.30))
    for i, (x, z, r, c) in enumerate(BUSH):
        y = Y(x, z)
        r *= rng.uniform(0.85, 1.15)
        A.clump(x, y + r * 0.75, z, r * 1.0, SHRUB * 0.85 if c is PINK else c, 50 + i)
        if c is PINK:
            A.clump(x + 0.2, y + r * 1.15, z, r * 0.82, c * rng.uniform(0.92, 1.1), 150 + i)
    for x, z in ((-109, -9), (8.6, 3), (47.6, 3.6), (86, 4), (115.4, -8), (191.6, -18)):    # lamp posts
        y = Y(x, z)
        A.limb("hierro", (x, y, z), (x, y + 4.2, z), 0.06, 0.05, METAL * 0.7, 6)
        A.bx("hierro", x - 0.25, x + 0.25, y + 4.2, y + 4.32, z - 0.12, z + 0.12, METAL * 0.6)


def main():
    import json
    import damkit as K
    face = lambda x: np.interp(x, NODES[:, 0], NODES[:, 1])                             # noqa: E731
    K.lower(QID, lambda x, z: (x > -198) & (x < 204) & (z > face(x) - 0.6) & (z < 60), 243.9)   # the relief blurs the wall over the water
    wall()
    buttresses()
    embankment()
    pits()
    houses()
    garden()
    fp = [at(s, 1.0) for s in S0] + [at(s, -BACK) for s in S0[::-1]]
    A.save(QID, vary=0.08, freq=0.25, footprint=[[round(a, 1), round(b, 1)] for a, b in fp])
    p = K.ROOT / "models" / QID / "meta.json"
    m = json.loads(p.read_text("utf-8"))
    if m.get("seat_plinth") is not False:
        m["seat_plinth"] = False
        p.write_bytes((json.dumps(m, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
